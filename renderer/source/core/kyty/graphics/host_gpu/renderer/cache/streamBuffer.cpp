#include "common/writeJournal.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.privateReadback.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/sarosGpuTrail.h"
#include "kernel/memory.h"

#include <array>
#include <chrono>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vk_mem_alloc.h>

#if defined(_WIN32)
extern "C" {
__declspec(dllimport) void* __stdcall GetCurrentProcess(void);
__declspec(dllimport) int __stdcall   ReadProcessMemory(void* process, const void* address, void* buffer,
                                                         unsigned long long size, unsigned long long* read);
}
#endif

namespace Libs::Graphics {

namespace {

constexpr size_t WATCHES_INITIAL_RESERVE = 0x4000;
constexpr size_t WATCHES_RESERVE_CHUNK   = 0x1000;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

}

bool PrivateReadback::Enabled() {
	static const bool on = [] {
		const auto* setting = std::getenv("KYTY_PRIVATE_MAPPED_READBACK");
		return setting && std::strcmp(setting, "1") == 0;
	}();
	return on;
}

void PrivateReadback::ReportAllocations() {
	std::fprintf(stderr, "[private-mapped] allocations=%" PRIu64 " live=%u fallback=%" PRIu64 " cap_fallback=%" PRIu64 "\n",
	             private_allocated.load(), private_live.load(), private_fallback.load(), private_at_cap.load());
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size, BufferRole role)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size        = size;
	buffer_info.usage       = flags;
	const std::array<uint32_t, 2> families {graphics.queue_family, graphics.readback_family};
	if (graphics.readback_family != static_cast<uint32_t>(-1)) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = 2;
		buffer_info.pQueueFamilyIndices   = families.data();
	}

	const bool with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags =
	    VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	auto result = vk::Result::eSuccess;
	if (PrivateReadback::Eligible(role, usage, size) && PrivateReadback::Enabled() &&
	    PrivateReadback::TryPrivateAllocation(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
	                         allocation_info, native_buffer, m_allocation, allocation_result)) {
		m_private_readback = true;
	} else {
		result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &allocation_info,
		    &native_buffer, &m_allocation, &allocation_result));
	}
	if (result == vk::Result::eErrorOutOfDeviceMemory) {
		LOGF("Buffer allocation ran out of device memory with budget enforcement: size=%" PRIu64
		     ", memory_usage=%u; retrying without the budget limit\n",
		     size, static_cast<unsigned>(usage));
		graphics.LogMemoryBudget();
		allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		result = static_cast<vk::Result>(
		    vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                    &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	}
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
		EXIT("Buffer allocation failed: %s, size=%" PRIu64 ", memory_usage=%u, flags=0x%x\n",
		     vk::to_string(result).c_str(), size, static_cast<unsigned>(usage),
		     static_cast<unsigned>(static_cast<VkBufferUsageFlags>(flags)));
	}

	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(graphics.allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
#if defined(ANYPS5_KYTY)
	m_device_local = (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
#endif
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
	SarosGpuTrail::NoteBuffer(m_device_address, size, cpu_address, "own");
}

#if defined(_WIN32)
namespace {

// The page a HostWalkStop holds read-only at the moment, or 0.
std::atomic<uintptr_t> g_walk_stop_page {0};
std::atomic<uint64_t>  g_walk_stop_faults {0};

[[nodiscard]] bool InBackingView(uintptr_t address) noexcept {
	const void* view        = nullptr;
	uint64_t    guest_bytes = 0, view_bytes = 0;
	if (!LibKernel::Memory::BackingViewRange(&view, &guest_bytes, &view_bytes)) {
		return false;
	}
	const auto base = reinterpret_cast<uintptr_t>(view);
	return address >= base && address - base < view_bytes;
}

// A write to the page a HostWalkStop holds waits for the stop to end and is then made again. Every page of the
// second view is either unmapped or writable, so a write fault there on a page that is writable by the time it is
// looked at can only have come from a stop.
LONG CALLBACK WalkStopFault(EXCEPTION_POINTERS* exception) noexcept {
	const auto& record = *exception->ExceptionRecord;
	if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 ||
	    record.ExceptionInformation[0] != 1 || !InBackingView(record.ExceptionInformation[1])) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	const auto page = record.ExceptionInformation[1] & ~uintptr_t {4095};
	for (;;) {
		while (g_walk_stop_page.load(std::memory_order_acquire) == page) {
			SwitchToThread();
		}
		MEMORY_BASIC_INFORMATION information {};
		if (VirtualQuery(reinterpret_cast<const void*>(page), &information, sizeof(information)) != 0 &&
		    information.State == MEM_COMMIT && information.Protect == PAGE_READWRITE) {
			g_walk_stop_faults.fetch_add(1, std::memory_order_relaxed);
			return EXCEPTION_CONTINUE_EXECUTION;
		}
		if (g_walk_stop_page.load(std::memory_order_acquire) != page) {
			return EXCEPTION_CONTINUE_SEARCH;
		}
	}
}

} // namespace

HostWalkStop::HostWalkStop(const uint8_t* page) noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_IMPORT_WALK_STOP");
		if (value != nullptr && value[0] == '0') {
			return false;
		}
		// Registered here, late, to stand before the handlers that treat an unexpected fault as fatal.
		return AddVectoredExceptionHandler(1, &WalkStopFault) != nullptr;
	}();
	const auto address = reinterpret_cast<uintptr_t>(page);
	if (!enabled || page == nullptr || (address & 4095) != 0 || !InBackingView(address)) {
		return;
	}
	g_walk_stop_page.store(address, std::memory_order_release);
	DWORD previous = 0;
	if (VirtualProtect(const_cast<uint8_t*>(page), 4096, PAGE_READONLY, &previous) == 0) {
		g_walk_stop_page.store(0, std::memory_order_release);
		return;
	}
	if (previous != PAGE_READWRITE) {
		// Not a plain page of the view: put it back and leave the walk alone.
		VirtualProtect(const_cast<uint8_t*>(page), 4096, previous, &previous);
		g_walk_stop_page.store(0, std::memory_order_release);
		return;
	}
	m_page = const_cast<uint8_t*>(page);
}

HostWalkStop::~HostWalkStop() {
	if (m_page != nullptr) {
		DWORD previous = 0;
		VirtualProtect(m_page, 4096, PAGE_READWRITE, &previous);
		g_walk_stop_page.store(0, std::memory_order_release);
	}
}

uint64_t HostWalkStop::Faults() noexcept {
	return g_walk_stop_faults.load(std::memory_order_relaxed);
}
#else
HostWalkStop::HostWalkStop(const uint8_t*) noexcept {}
HostWalkStop::~HostWalkStop() = default;
uint64_t HostWalkStop::Faults() noexcept {
	return 0;
}
#endif

HostChunk::~HostChunk() {
	if (memory != nullptr) {
		graphics->device.freeMemory(memory);
	}
}

void HostChunk::Import() noexcept {
	const uint64_t     host_align = std::max<uint64_t>(4096u, graphics->host_pointer_alignment);
	constexpr auto     Kind       = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
	vk::MemoryHostPointerPropertiesEXT host_properties {};
	if (!graphics->external_memory_host_enabled || host == nullptr || size == 0 ||
	    (reinterpret_cast<uintptr_t>(host) | size) % host_align != 0 ||
	    graphics->device.getMemoryHostPointerPropertiesEXT(Kind, host, &host_properties) != vk::Result::eSuccess ||
	    host_properties.memoryTypeBits == 0) {
		state.store(Failed, std::memory_order_release);
		return;
	}
	const uint32_t chosen_type = static_cast<uint32_t>(std::countr_zero(host_properties.memoryTypeBits));
	if (graphics->memory_budget_ext_enabled) {
		const auto heap = graphics->physical_device_memory_properties.memoryTypes[chosen_type].heapIndex;
		vk::PhysicalDeviceMemoryBudgetPropertiesEXT budgets {};
		vk::PhysicalDeviceMemoryProperties2         mem_props {.pNext = &budgets};
		graphics->physical_device.getMemoryProperties2(&mem_props);
		const uint64_t budget = budgets.heapBudget[heap];
		if (budget != 0) {
			constexpr uint64_t MinMargin = uint64_t {64} << 20u;
			const uint64_t     margin    = std::max(MinMargin, budget / 8u);
			const uint64_t     limit     = budget > margin ? budget - margin : 0u;
			const uint64_t     usage     = budgets.heapUsage[heap];
			if (usage > limit || size > limit - usage) {
				static std::atomic<bool> logged {false};
				if (!logged.exchange(true, std::memory_order_relaxed)) {
					Log::WriteToConsoleAndLog(fmt::format(
					    "[alias-import] memory heap {} uses {} of a {} byte budget; host imports past {} bytes are refused\n",
					    heap, usage, budget, limit));
				}
				state.store(Failed, std::memory_order_release);
				return;
			}
		}
	}
	vk::ImportMemoryHostPointerInfoEXT import_info {};
	import_info.handleType   = Kind;
	import_info.pHostPointer = host;
	vk::MemoryAllocateFlagsInfo flags_info {};
	flags_info.pNext = &import_info;
	flags_info.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;
	vk::MemoryAllocateInfo allocate_info {};
	allocate_info.pNext           = &flags_info;
	allocate_info.allocationSize  = size;
	allocate_info.memoryTypeIndex = chosen_type;
	const auto touched = std::chrono::steady_clock::now();
#if defined(_WIN32)
	// The driver pins the pages of the range while it holds what every queue submission needs. The range is a second
	// view of the guest's memory: pages the game touched through its own view are in memory, but this view's page
	// table entries are not valid until first use, and the pin resolved each one inside the driver at about 1.3 us a
	// page. Reading the range here resolves them on this thread first. ReadProcessMemory fails instead of faulting
	// if the range went away. KYTY_IMPORT_PRETOUCH=0 leaves it out.
	static const bool pretouch = [] {
		const char* value = std::getenv("KYTY_IMPORT_PRETOUCH");
		return value == nullptr || value[0] != '0';
	}();
	if (pretouch) {
		constexpr uint64_t Step = uint64_t {1} << 20;
		static thread_local std::vector<uint8_t> scratch(Step);
		for (uint64_t offset = 0; offset < size; offset += Step) {
			size_t read = 0;
			if (!ReadProcessMemory(GetCurrentProcess(), host + offset, scratch.data(),
			                       static_cast<size_t>(std::min<uint64_t>(Step, size - offset)), &read)) {
				break;
			}
		}
	}
#endif
	// KYTY_IMPORT_TIMING=1 logs each import with steady-clock times ([slow-submit] and [exec-op] use the same clock).
	static const bool timing = [] {
		const char* value = std::getenv("KYTY_IMPORT_TIMING");
		return value != nullptr && value[0] == '1';
	}();
	// KYTY_IMPORT_WALK_STOP_TEST=1: another thread writes to the stop's page during every import (the byte it finds
	// there, so guest data does not change) to exercise the wait for the stop.
	static const bool stop_test = [] {
		const char* value = std::getenv("KYTY_IMPORT_WALK_STOP_TEST");
		return value != nullptr && value[0] == '1';
	}();
	// KYTY_IMPORT_REPEAT=N (test): N more imports of the range, each freed at once, before the one that is kept. It
	// multiplies the chance that the kernel's write-back of a page's first byte meets a guest write.
	static const int repeat = [] {
		const char* value = std::getenv("KYTY_IMPORT_REPEAT");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	std::thread      writer;
	vk::DeviceMemory imported;
	auto             result  = vk::Result::eErrorUnknown;
	auto             started = touched;
	auto             ended   = touched;
	bool             stopped = false;
	bool             guarded = false;
	const auto       guard_from = std::chrono::steady_clock::now();
	{
		const LibKernel::Memory::ImportGuard guard(host, size);
		guarded = guard.Held();
		for (int again = 0; again < repeat; ++again) {
			vk::DeviceMemory extra;
			if (graphics->device.allocateMemory(&allocate_info, nullptr, &extra) != vk::Result::eSuccess) break;
			graphics->device.freeMemory(extra);
		}
		// The driver also walks the range with VirtualQuery, under the same lock, and one query runs on to the end of
		// the pages that share a state and protection: up to several GiB of the view past the range, at about 13 ms a
		// GiB of pages this process has touched (a 1 MiB import took up to 90 ms). The walk ends at the stop.
		// Only enabled by default on NVIDIA (0x10de), where this VirtualQuery walk happens; set KYTY_IMPORT_WALK_STOP=1 to force.
		static const char* const walk_stop_env = std::getenv("KYTY_IMPORT_WALK_STOP");
		const bool               use_walk_stop =
		    walk_stop_env != nullptr ? walk_stop_env[0] != '0'
		                             : graphics->physical_device_properties.vendorID == 0x10deu;
		const HostWalkStop stop(use_walk_stop ? host + size : nullptr);
		stopped = stop.Held();
		if (stop_test && stopped) {
			writer = std::thread([page = host + size] {
				auto* byte  = reinterpret_cast<volatile char*>(page);
				char  found = *byte;
				(void)__atomic_compare_exchange_n(byte, &found, found, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
			});
			std::this_thread::sleep_for(std::chrono::microseconds(300));
		}
		started = std::chrono::steady_clock::now();
		result  = graphics->device.allocateMemory(&allocate_info, nullptr, &imported);
		ended   = std::chrono::steady_clock::now();
	}
	const auto guard_until = std::chrono::steady_clock::now();
	if (writer.joinable()) {
		writer.join();
	}
	if (timing) {
		uint64_t guards = 0, guard_pages = 0, guard_waits = 0;
		LibKernel::Memory::ImportGuard::Counts(&guards, &guard_pages, &guard_waits);
		std::fprintf(stderr, "[alias-import] guard=%d held_ns=%lld guards=%llu guarded_pages=%llu guard_waits=%llu\n", guarded ? 1 : 0,
		             static_cast<long long>((guard_until - guard_from).count()), static_cast<unsigned long long>(guards),
		             static_cast<unsigned long long>(guard_pages), static_cast<unsigned long long>(guard_waits));
		std::fprintf(stderr, "[alias-import] bytes=%llu touch_ns=%lld stop=%d stop_faults=%llu start_ns=%lld end_ns=%lld ok=%d\n",
		             static_cast<unsigned long long>(size), static_cast<long long>((started - touched).count()),
		             stopped ? 1 : 0, static_cast<unsigned long long>(HostWalkStop::Faults()),
		             static_cast<long long>(started.time_since_epoch().count()),
		             static_cast<long long>(ended.time_since_epoch().count()), result == vk::Result::eSuccess ? 1 : 0);
	}
	if (result != vk::Result::eSuccess) {
		state.store(Failed, std::memory_order_release);
		return;
	}
	memory            = imported;
	memory_type_index = chosen_type;
	state.store(Ready, std::memory_order_release);
}

vk::Buffer Buffer::CreateInChunk(GraphicContext& graphics, const HostChunk& chunk, const uint8_t* host,
                                 vk::BufferUsageFlags flags, uint64_t size) {
	if (chunk.state.load(std::memory_order_acquire) != HostChunk::Ready || !chunk.Covers(host, size)) {
		return nullptr;
	}
	vk::ExternalMemoryBufferCreateInfo external_info {};
	external_info.handleTypes = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
	vk::BufferCreateInfo buffer_info {};
	buffer_info.pNext = &external_info;
	buffer_info.size  = size;
	buffer_info.usage = flags;
	const std::array<uint32_t, 2> families {graphics.queue_family, graphics.readback_family};
	if (graphics.readback_family != static_cast<uint32_t>(-1)) {
		buffer_info.sharingMode           = vk::SharingMode::eConcurrent;
		buffer_info.queueFamilyIndexCount = 2;
		buffer_info.pQueueFamilyIndices   = families.data();
	}
	vk::Buffer buffer;
	if (graphics.device.createBuffer(&buffer_info, nullptr, &buffer) != vk::Result::eSuccess) {
		return nullptr;
	}
	const auto offset       = static_cast<uint64_t>(host - chunk.host);
	const auto requirements = graphics.device.getBufferMemoryRequirements(buffer);
	if (requirements.size > size || (requirements.alignment != 0 && offset % requirements.alignment != 0) ||
	    (requirements.memoryTypeBits & (1u << chunk.memory_type_index)) == 0 ||
	    graphics.device.bindBufferMemory(buffer, chunk.memory, offset) != vk::Result::eSuccess) {
		graphics.device.destroyBuffer(buffer);
		return nullptr;
	}
	return buffer;
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, std::shared_ptr<HostChunk> chunk, vk::Buffer buffer,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(MemoryUsage::DeviceLocal), m_cpu_address(cpu_address),
      m_buffer(buffer), m_chunk(std::move(chunk)), m_size(size) {
	EXIT_IF(m_buffer == nullptr || m_chunk == nullptr || size == 0);
	if (flags & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}
	m_coherent = true;
	SarosGpuTrail::NoteBuffer(m_device_address, size, cpu_address, "shared");
	Common::WriteJournal::AddShared(Common::WriteJournal::Bits(static_cast<VkBuffer>(m_buffer)), cpu_address, size);
}

Buffer::~Buffer() {
	if (m_buffer != nullptr) SarosGpuTrail::ForgetBuffer(m_device_address);
	if (m_chunk != nullptr) {
		Common::WriteJournal::RemoveShared(Common::WriteJournal::Bits(static_cast<VkBuffer>(m_buffer)));
		m_graphics->device.destroyBuffer(m_buffer);
	} else if (m_buffer != nullptr) {
		vmaDestroyBuffer(m_graphics->allocator, m_buffer, m_allocation);
		if (HasPrivateReadbackMapping()) PrivateReadback::private_live.fetch_sub(1, std::memory_order_relaxed);
	}
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF((m_usage != MemoryUsage::Download && !HasPrivateReadbackMapping()) || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

std::span<const uint8_t> Buffer::WaitedPrivateBytes(uint64_t first, uint64_t end) {
	EXIT_IF(!HasPrivateReadbackMapping() || first >= end || end > Size());
	Invalidate(first, end - first);
	return m_mapped;
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || offset > Size() || size > Size() - offset) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || source_offset > source.Size() || size > source.Size() - source_offset ||
	    destination_offset > Size() || size > Size() - destination_offset) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const vk::BufferMemoryBarrier before[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
	                   vk::AccessFlagBits::eTransferRead),
	    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
	};
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 2, before, 0, nullptr);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	if (m_chunk != nullptr) {
		Common::WriteJournal::IntoShared(4, m_cpu_address + destination_offset, size);
	}
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, MEMORY_ACCESS),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	if (m_chunk != nullptr) {
		Common::WriteJournal::IntoShared(5, m_cpu_address + offset, size);
	}
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size),
      m_current_watches(WATCHES_INITIAL_RESERVE), m_previous_watches(WATCHES_INITIAL_RESERVE) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		m_lap++;
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor + 1 >= m_current_watches.size()) {
		m_current_watches.resize(m_current_watches.size() + WATCHES_RESERVE_CHUNK);
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
