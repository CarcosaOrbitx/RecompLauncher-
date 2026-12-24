#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "common/frameCensus.h"
#include "graphics/host_gpu/bdaSubmissionSync.h"
#include "loader/demonsSoulsTitle.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/emulatorConfig.h"
#include "common/hackNotice.h"
#include "common/releaseLabelHistory.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/bdaDirtyRegions.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/shader/recompiler/frontend/decode/RecordReach.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"
#include "libs/errno.h"
#include "loader/demonsSoulsPageFree.h"

#include <atomic>
#include <span>
#include <bit>
#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <unordered_set>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>

namespace {
uint32_t BdaSwitch(const char* name, uint32_t fallback) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] != 0 ? static_cast<uint32_t>(std::strtoul(value, nullptr, 0)) : fallback;
}
uint32_t BdaRegionsMode() {
	static const uint32_t mode = BdaSwitch("KYTY_BDA_REGIONS", Loader::DemonsSoulsTitle::IsSupportedGame() ? 1u : 0u);
	return mode;
}
uint32_t BdaDirtyRegionsMode() {
	static const uint32_t mode = BdaSwitch("KYTY_BDA_DIRTY_REGIONS", 1);
	return mode;
}
}

namespace Libs::Graphics {

namespace {

constexpr uint64_t VsharpBaseReach = uint64_t {32} << 20u;

}

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store)
    : m_graphics(graphics), m_render_executor(*this),
      m_command_scheduler(*this, graphics,
                          (Config::GpuPipelineStages() & Config::GPU_PIPELINE_RECORDING) != 0),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()),
      m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache, this),
      m_texture_cache(graphics, m_command_scheduler, m_page_manager, m_buffer_cache),
      m_image_heap(*this, m_page_manager), m_pipeline_cache(graphics, &m_image_heap, shader_store) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_ray_tracing = std::make_unique<RayTracing>(*this);
#if defined(ANYPS5_KYTY)
	m_pipeline_cache.SetRenderContext(this);
#endif
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	m_command_scheduler.Shutdown();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
}

void RenderContext::ShutdownGpu() {
	if (m_gpu != nullptr) {
        m_gpu->Shutdown();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
        m_command_scheduler.DrainPriorityOperations();
        m_video_out = nullptr;
    }
    // A final submission can call GetGpu while draining its frame updates.
    // The guest worker has stopped, but these callbacks still borrow the object.
    m_gpu.reset();
}

GuestGpu& RenderContext::GetGpu() const {
	if (!m_gpu) {
#ifdef _WIN32
        void* frames[18]{};
        const auto count=CaptureStackBackTrace(0,18,frames,nullptr);
        const auto base=reinterpret_cast<uintptr_t>(GetModuleHandleW(L"kyty_gpu.prx"));
        std::fprintf(stderr,"[late-gpu-use] count=%u",unsigned(count));
        for(unsigned i=0;i<count;++i) std::fprintf(stderr," %llx",(unsigned long long)(reinterpret_cast<uintptr_t>(frames[i])-base));
        std::fprintf(stderr,"\n");
#endif
    }
    EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	constexpr uint64_t fault_size = 1;
	struct FaultCensus {
		uint64_t started;
		bool     write;
		bool     gpu_thread;
		~FaultCensus() {
			if (started == 0) return;
			const auto ns = Common::FrameCensus::Now() - started;
			if (gpu_thread) Common::FrameCensus::NoteFault(write, ns);
			auto* slot = Common::FrameCensus::ThreadFaultSlot([](char* name, size_t size) {
#ifdef _WIN32
				PWSTR wide = nullptr;
				if (SUCCEEDED(GetThreadDescription(GetCurrentThread(), &wide)) && wide != nullptr && wide[0] != 0) {
					WideCharToMultiByte(CP_UTF8, 0, wide, -1, name, static_cast<int>(size) - 1, nullptr, nullptr);
				} else {
					std::snprintf(name, size, "thread %lu", GetCurrentThreadId());
				}
				if (wide != nullptr) LocalFree(wide);
#else
				std::snprintf(name, size, "unnamed thread");
#endif
			});
			if (slot == nullptr) return;
			(write ? slot->writes : slot->reads).fetch_add(1, std::memory_order_relaxed);
			(write ? slot->write_ns : slot->read_ns).fetch_add(ns, std::memory_order_relaxed);
			if (ns > slot->worst_ns.load(std::memory_order_relaxed)) slot->worst_ns.store(ns, std::memory_order_relaxed);
		}
	} fault_census {Common::FrameCensus::Enabled() ? Common::FrameCensus::Now() : 0, access == PageFaultAccess::Write,
	                GuestGpu::IsGpuThread()};
	if (access == PageFaultAccess::Execute && LibKernel::Memory::IsGuestExecutable(fault_vaddr) &&
	    m_page_manager.AllowExecute(fault_vaddr)) {
		return true;
	}
	if (!IsMapped(fault_vaddr, fault_size)) {
		if (!GuestRange {fault_vaddr, fault_size}.Valid() || !m_page_manager.IsWatched(fault_vaddr)) {
			return false;
		}
	}
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	if (access == PageFaultAccess::Write && GuestGpu::IsGpuThread()) {
		m_bda_generation++;
		BdaSubmissionSync::NoteEmulatorWrite(fault_vaddr, 1);
	}
	if (access == PageFaultAccess::Write) {
		const auto owner   = m_buffer_cache.InvalidateFaultedPage(fault_vaddr);
		const bool texture = m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		const bool heap    = m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
		if (heap) {
			// KYTY_IMAGE_HEAP_DIRTY_KIB=n (a power of two): a write into a watched image table opens the whole
			// n KiB block around it instead of one page.  The game rewrites these tables every frame; page by
			// page that is one write fault for each page and one protection call for each run of pages when
			// the table is read again, and the table is compared with its copy either way.
			static const uint64_t granule = [] {
				const char* value = std::getenv("KYTY_IMAGE_HEAP_DIRTY_KIB");
				const auto  kib   = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
				return kib != 0 && (kib & (kib - 1)) == 0 ? kib * 1024ull : 0ull;
			}();
			if (granule > TRACKER_PAGE_SIZE) {
				(void)m_image_heap.InvalidateMemory(Common::AlignDown(fault_vaddr, granule), granule);
			}
		}
		m_strict_watch.InvalidateMemory(fault_vaddr, fault_size);
		if (!GuestGpu::IsGpuThread() && !GuestGpu::IsCommandProcessorThread()) {
			m_page_manager.NoteWriteFault(fault_vaddr);
			BufferCache::CountWriteFault(owner, texture || heap);
		}
	} else {
		m_buffer_cache.ReadMemory(fault_vaddr, fault_size, false, true);
		m_texture_cache.FlushLazyReadback(fault_vaddr, fault_size);
	}
	return true;
}

void RenderContext::CollectHotPageWrites(uint64_t vaddr, uint64_t size) {
	m_page_manager.CollectHotPageWrites(
	    [](void* context, uint64_t begin, uint64_t end) {
		    auto& self = *static_cast<RenderContext*>(context);
		    self.m_buffer_cache.InvalidateMemory(begin, end - begin, true);
		    self.m_texture_cache.InvalidateMemory(begin, end - begin);
		    self.m_image_heap.InvalidateMemory(begin, end - begin);
		    self.m_strict_watch.InvalidateMemory(begin, end - begin);
	    },
	    this, vaddr, size);
}

static bool UrgentWriteBackWait() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_URGENT_WRITEBACK_WAIT");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		if (UrgentWriteBackWait() && !GuestGpu::IsCommandProcessorThread()) {
			GetGpu().SendUrgentCommandSync(
			    [this, tick] {
				    if (tick == m_command_scheduler.CurrentTick()) {
					    m_command_scheduler.Flush();
				    }
			    },
			    false);
			m_command_scheduler.GetMasterSemaphore().Wait(tick);
		} else {
			GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); }, false);
		}
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

void RenderContext::WriteFromCompletion(void* destination, const void* data,
                                        uint64_t size) noexcept {
	const auto vaddr = reinterpret_cast<uint64_t>(destination);
	if (GuestRange {vaddr, size}.Valid() && LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		const auto page_size = TRACKER_PAGE_SIZE;
		for (auto page = vaddr & ~(page_size - 1); page < vaddr + size; page += page_size) {
			if (m_page_manager.IsWatched(page)) {
				m_buffer_cache.InvalidateUnlessGpuModified(vaddr, size);
				m_texture_cache.InvalidateMemory(vaddr, size);
				m_image_heap.InvalidateMemory(vaddr, size);
				break;
			}
		}
		return;
	}
	if (size == sizeof(uint32_t)) {
		uint32_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		*static_cast<volatile uint32_t*>(destination) = value;
	} else if (size == sizeof(uint64_t)) {
		uint64_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		*static_cast<volatile uint64_t*>(destination) = value;
	} else {
		std::memcpy(destination, data, size);
	}
	Common::ReleaseLabelHistory::Scope::Copied(vaddr, data, size);
	LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
}

void RenderContext::WriteQwordsFromCompletion(void* destination, const uint64_t* values,
                                              uint32_t count, uint64_t stride) noexcept {
	const auto vaddr = reinterpret_cast<uint64_t>(destination);
	if (count == 0) {
		return;
	}
	const auto size = uint64_t {count - 1u} * stride + sizeof(uint64_t);
	if (GuestRange {vaddr, size}.Valid() &&
	    LibKernel::Memory::TryWriteBackingQwords(vaddr, values, count, stride)) {
		for (uint32_t i = 0; i < count; i++) {
			const auto address = vaddr + i * stride;
			if (m_page_manager.IsWatched(address & ~(TRACKER_PAGE_SIZE - 1))) {
				m_buffer_cache.InvalidateUnlessGpuModified(address, sizeof(uint64_t));
				m_texture_cache.InvalidateMemory(address, sizeof(uint64_t));
				m_image_heap.InvalidateMemory(address, sizeof(uint64_t));
			}
		}
		return;
	}
	for (uint32_t i = count; i-- > 0;) {
		WriteFromCompletion(static_cast<uint8_t*>(destination) + i * stride, &values[i],
		                    sizeof(uint64_t));
	}
}

void RenderContext::PrepareGpuWrite(const void* destination, uint64_t size) noexcept {
	const auto vaddr     = reinterpret_cast<uint64_t>(destination);
	const auto page_size = TRACKER_PAGE_SIZE;
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return;
	}
	for (auto page = vaddr & ~(page_size - 1); page < vaddr + size; page += page_size) {
		if (m_page_manager.IsWatched(page)) {
			(void)HandleFault(PageFaultAccess::Write, std::max(page, vaddr));
		}
	}
}

bool RenderContext::WriteAroundGpuWrites(void* destination, const void* data, uint64_t size) {
	const auto vaddr = reinterpret_cast<uint64_t>(destination);
	if (size == 0 || !GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	if (m_texture_cache.IsRegionGpuModified(vaddr, size)) {
		if (!m_buffer_cache.WriteAroundGpuWrites(vaddr, data, size)) {
			return false;
		}
		m_texture_cache.InvalidateMemory(vaddr, size);
		return true;
	}
	return m_buffer_cache.WriteAroundGpuWrites(vaddr, data, size);
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	m_strict_watch.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size) {
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemoryForWrite(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	m_strict_watch.InvalidateMemory(vaddr, size);
	return true;
}

void RenderContext::MappedRanges(uint64_t vaddr, uint64_t size, RangeSet& out) const {
	std::shared_lock lock(m_mapped_ranges_mutex);
	m_mapped_ranges.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) { out.Add(begin, end - begin); });
}

void RenderContext::FreedByGame(uint64_t vaddr, uint64_t size) {
	static const uint32_t mode = [] {
		const char* value = std::getenv("KYTY_ENGINE_FREE_BUFFERS");
		return value != nullptr && (value[0] == '0' || value[0] == '1') ? static_cast<uint32_t>(value[0] - '0') : 2u;
	}();
	if (mode == 0 || m_gpu == nullptr || m_gpu->IsStopping() || !GuestRange {vaddr, size}.Valid()) return;
	m_gpu->SendRangeCommand(vaddr, size, [this, vaddr, size] {
		if (!IsMapped(vaddr, size)) return;
		const auto start = std::chrono::steady_clock::now();
		static BufferCache::FreeBlockSplits splits;
		static uint64_t                     blocks = 0, bytes = 0, let_go = 0, ns = 0, max_ns = 0;
		static auto                         next = start + std::chrono::seconds(30);
		const auto                          lists = splits.lists;
		const auto freed = m_buffer_cache.DropFreedRange(vaddr, size, mode != 2, &Loader::DemonsSoulsPageFree::FreeBlocksIn, &splits);
		const auto took  = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
		ns += took;
		max_ns = std::max(max_ns, took);
		if (freed != 0) {
			blocks++;
			bytes += size;
			let_go += freed;
		}
		if ((freed == 0 && splits.lists == lists) || start < next) return;
		std::printf("Engine frees: %llu freed blocks (%.0f MiB) had buffers over them: %.0f MiB of buffers let go (%.0f MiB cut off "
		            "buffers over other free blocks too, the allocator's lists read %llu times), %.1f ms on the GPU thread (at most "
		            "%.2f ms a block) (KYTY_ENGINE_FREE_BUFFERS)\n",
		            static_cast<unsigned long long>(blocks), static_cast<double>(bytes) / 1048576.0,
		            static_cast<double>(let_go) / 1048576.0, static_cast<double>(splits.cut) / 1048576.0,
		            static_cast<unsigned long long>(splits.lists), static_cast<double>(ns) / 1e6,
		            static_cast<double>(max_ns) / 1e6);
		std::fflush(stdout);
		blocks = bytes = let_go = ns = max_ns = 0;
		splits = {};
		next   = start + std::chrono::seconds(30);
	});
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

uint64_t RenderContext::MappedRangesVersion() const noexcept {
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges_version;
}

bool RenderContext::UnmappedSince(uint64_t version, uint64_t vaddr, uint64_t size) const {
	std::shared_lock lock(m_mapped_ranges_mutex);
	if (version == m_mapped_ranges_version) {
		return false;
	}
	if (version < m_unmap_log_floor) {
		return true;
	}
	for (auto it = m_unmap_log.rbegin(); it != m_unmap_log.rend() && it->version > version; ++it) {
		if (vaddr < it->vaddr + it->size && it->vaddr < vaddr + size) {
			return true;
		}
	}
	return false;
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	{
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Add(vaddr, size);
		if (size != 0 && m_buffer_cache.IsRegionRegistered(vaddr, size)) NoteBdaSpan(vaddr, size);
		m_mapped_ranges_version++;
		m_mapping_epoch.store(m_mapped_ranges_version, std::memory_order_release);
		m_bda_mapped_since_sync.emplace_back(vaddr, size);
	}
	if (m_texture_cache.HasPartialCandidates()) {
		const auto map = [this, vaddr, size] { m_texture_cache.MapMemory(vaddr, size); };
		if (m_gpu == nullptr || m_gpu->IsStopping()) {
			map();
		} else {
			m_gpu->SendUrgentCommandSync(map);
		}
	}
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto unmap = [this, vaddr, size] {
		m_page_manager.ForgetHotPages(vaddr, size);
		if (m_command_scheduler.Active()) {
			m_command_scheduler.PopPendingOperations();
		}
		m_buffer_cache.WaitActiveReadbackTickets(vaddr, size);
		const bool drain = m_command_scheduler.Active() &&
		                   (m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
		                    m_texture_cache.HasGpuWrittenImages(vaddr, size) ||
		                    m_command_scheduler.HasPendingGuestOperations(vaddr, size));
		if (drain) {
			const auto tick = m_command_scheduler.CurrentTick();
			m_command_scheduler.Finish();
			m_command_scheduler.WaitPriorityOperations(tick);
		}
		const bool registered = size != 0 && m_buffer_cache.IsRegionRegistered(vaddr, size);
		m_buffer_cache.ForgetCommandBuffers(vaddr, size);
		m_buffer_cache.InvalidateMemory(vaddr, size);
		m_buffer_cache.RetireHostChunks(vaddr, size);
		if (registered) {
			m_buffer_cache.DeleteUnmappedBuffers(vaddr, size);
			m_buffer_cache.SplitUnmappedBuffers(vaddr, size);
		}
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		m_strict_watch.UnmapMemory(vaddr, size);
		m_occlusion_queries.OnUnmap(vaddr, size);
		if (size != 0 && vaddr <= UINT64_MAX - size) {
			m_guest_bvh_memory.erase(m_guest_bvh_memory.lower_bound(vaddr), m_guest_bvh_memory.lower_bound(vaddr + size));
			std::erase_if(m_hle_tlases, [&](const HleTlas& tlas) { return tlas.header >= vaddr && tlas.header - vaddr < size; });
		}
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
		if (registered) NoteBdaSpan(vaddr, size);
		m_mapped_ranges_version++;
		m_mapping_epoch.store(m_mapped_ranges_version, std::memory_order_release);
		if (m_unmap_log.size() >= 4096) {
			m_unmap_log_floor = m_unmap_log.front().version;
			m_unmap_log.pop_front();
		}
		m_unmap_log.push_back({m_mapped_ranges_version, vaddr, size});
	};
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendUrgentCommandSync(unmap);
}

void RenderContext::CacheDmaBases(const ShaderStageRuntime& runtime) {
	const auto&      program   = runtime.module->info;
	const auto&      user_data = runtime.resources->user_data;
	std::shared_lock lock(m_mapped_ranges_mutex);

	const auto cache_after = [&](const std::array<uint32_t, 2>& pair, uint64_t window,
	                             bool contiguous) {
		const auto [low_reg, high_reg] = pair;
		const auto low  = static_cast<uint64_t>(low_reg) - program.user_data_base;
		const auto high = static_cast<uint64_t>(high_reg) - program.user_data_base;
		if (low_reg < program.user_data_base || high_reg < program.user_data_base ||
		    low >= user_data.size() || high >= user_data.size()) {
			return;
		}
		const auto base =
		    user_data[low] | (static_cast<uint64_t>(user_data[high] & 0xffffu) << 32u);
		if (base > UINT64_MAX - window) {
			return;
		}
		m_mapped_ranges.ForEachInRange(base, window, [&](uint64_t start, uint64_t end) {
			if (!contiguous || start == base) {
				(void)m_buffer_cache.FindBuffer(start, end - start);
			}
		});
	};
	for (const auto& pair: program.info.dma_base_registers) {
		cache_after(pair, BufferCache::CACHING_PAGESIZE, false);
	}
	for (const auto& pair: program.info.vsharp_base_registers) {
		cache_after(pair, VsharpBaseReach, true);
	}
	CacheTlasMemory(runtime);
}

bool RenderContext::CacheSelfSizedBuffers(const ShaderStageRuntime& runtime) {
	constexpr uint64_t CachedBytes = 4 * BufferCache::CACHING_PAGESIZE;
	const auto&        program     = runtime.module->info;
	const auto&        user_data   = runtime.resources->user_data;
	const auto         value       = [&](uint32_t reg, uint32_t& result) {
		const auto index = static_cast<uint64_t>(reg) - program.user_data_base;
		if (reg < program.user_data_base || index >= user_data.size()) {
			return false;
		}
		result = user_data[index];
		return true;
	};
	bool             written = false;
	std::shared_lock lock(m_mapped_ranges_mutex);
	for (const auto& buffer: program.info.self_sized_buffers) {
		uint32_t low  = 0;
		uint32_t high = 0;
		if (!value(buffer.base_low_register, low) || !value(buffer.base_high_register, high)) {
			continue;
		}
		written |= buffer.written;
		const auto base = low | (uint64_t {high & 0xffffu} << 32u);
		if (base == 0) {
			continue;
		}
		m_mapped_ranges.ForEachInRange(base, CachedBytes, [this](uint64_t start, uint64_t end) {
			if (const auto id = m_buffer_cache.FindBuffer(start, end - start)) {
				m_buffer_cache.GetBuffer(id).device_address_pinned = true;
			}
		});
	}
	return written;
}

void RenderContext::CacheTlasMemory(const ShaderStageRuntime& runtime) {
	const auto&                  program = runtime.module->info;
	RayTracing::TlasSource source;
	if (!RayTracing::FindGuestTlasSource(program.info, source)) {
		return;
	}
	const auto& resources = *runtime.resources;
	const auto readable = [this](uint64_t address, uint64_t size) {
		return GuestRange {address, size}.Valid() && m_mapped_ranges.Contains(address, size) &&
		       !Libs::LibKernel::Memory::MayFaultOnGpuRead(address, size) &&
		       !(m_buffer_cache.MayBeGpuModified(address, size) &&
		         m_buffer_cache.IsRegionGpuModified(address, size));
	};
	uint64_t    header = 0;
	const auto& srt    = resources.flattened_srt;
	const auto  in_srt = [&](uint32_t slot) {
		return slot != ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot && slot < srt.size();
	};
	if (in_srt(source.header_slots[0]) && in_srt(source.header_slots[1])) {
		header = srt[source.header_slots[0]] | (uint64_t {srt[source.header_slots[1]]} << 32u);
	} else {
		const auto& user_data = resources.user_data;
		const auto  index     = uint64_t {source.user_sgpr} - program.user_data_base;
		if (source.user_sgpr < program.user_data_base || index + 1u >= user_data.size()) {
			return;
		}
		const auto pointer = RayTracing::UserPointer(
		    source, user_data[index] | (uint64_t {user_data[index + 1u]} << 32u), readable);
		if (RayTracing::HeaderInUserData(source)) {
			header = RayTracing::UserDataHeader(pointer);
		} else if (pointer == 0 || pointer > UINT64_MAX - source.header_offset ||
		           !readable(pointer + source.header_offset, sizeof(header))) {
			return;
		} else {
			std::memcpy(&header, reinterpret_cast<const void*>(pointer + source.header_offset), sizeof(header));
		}
	}
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	const auto tlas = m_ray_tracing->ReadGuestTlas(header, source, readable, ranges);
	if (tlas.end != 0) {
		ranges.emplace_back(header, tlas.end);
	}
	for (const auto& [first, last]: ranges) {
		m_mapped_ranges.ForEachInRange(first, last - first, [this](uint64_t start, uint64_t stop) {
			if (const auto id = m_buffer_cache.FindBuffer(start, stop - start)) {
				m_buffer_cache.GetBuffer(id).device_address_pinned = true;
			}
		});
	}
	if (program.info.ray_query && m_ray_tracing->Enabled()) {
		m_ray_tracing->NoteTlasInstances(tlas.instances);
	}
}

static void LogUnboundedWhy(uint64_t shader_hash, const char* why, uint32_t detail = 0) {
	if (!Common::FrameCensus::Enabled()) return;
	static std::unordered_map<uint64_t, uint32_t> seen;
	auto& count = seen[shader_hash];
	if (count < 2 && seen.size() <= 32) {
		++count;
		std::fprintf(stderr, "[unbounded-why] sh=%016llx why=%s detail=%u\n",
		             static_cast<unsigned long long>(shader_hash), why, detail);
	}
}

bool RenderContext::SynchronizeDmaFootprint(std::span<const ShaderStageRuntime* const> stages) {
	const Common::FrameCensus::Scope census(Common::FrameCensus::BdaFootprint);
	static const bool no_joined_runs = [] {
		const char* value = std::getenv("KYTY_NO_JOINED_RUNS");
		return value != nullptr && value[0] == '1';
	}();
	constexpr int JoinedRuns = 6;
	if (!no_joined_runs) {
		for (const auto* stage: stages) {
			const auto& program = stage->module->info;
			if (!program.info.uses_dma || program.info.dma_bounded || program.info.ray_query_reach.empty()) {
				continue;
			}
			auto& traced  = m_traced_programs[program.shader_hash];
			traced.recent = static_cast<uint8_t>((traced.recent << 1u) |
			                                     (traced.unbounded_ops != m_bda_unbounded_ops ? 1u : 0u));
			traced.unbounded_ops = m_bda_unbounded_ops;
			if (std::popcount(traced.recent) >= JoinedRuns) {
				LogUnboundedWhy(program.shader_hash, "joined_runs", traced.recent);
				return false;
			}
		}
	}
	if (!SynchronizeDmaReach(stages)) {
		m_bda_unbounded_ops++;
		return false;
	}
	return true;
}

bool RenderContext::SynchronizeDmaReach(std::span<const ShaderStageRuntime* const> stages) {
	constexpr uint64_t MaxBufferBytes = uint64_t {256} * 1024 * 1024;
	constexpr uint64_t WaveRecords = 64;
	const bool unbounded_stage = std::ranges::any_of(stages, [](const auto* stage) {
		return stage->module->info.info.uses_dma && !stage->module->info.info.dma_bounded;
	});
	if (unbounded_stage && BdaRegionsMode() != 0) {
		thread_local std::vector<GuestRange> second_ranges, all_ranges;
		all_ranges.clear();
		bool bounded = true;
		for (const auto* stage: stages) {
			if (!stage->module->info.info.uses_dma) continue;
			second_ranges.clear();
			if (!ShaderRecompiler::IR::EvaluateBdaReadPlan(stage->module->info.bda_read_plan, *stage->resources, second_ranges)) {
				bounded = false;
				break;
			}
			all_ranges.insert(all_ranges.end(), second_ranges.begin(), second_ranges.end());
		}
		if (bounded && PrepareBdaReadRanges(all_ranges)) return true;
	}
	m_dma_spans.clear();
	m_dma_sets.clear();
	std::shared_lock lock(m_mapped_ranges_mutex);
	const auto add = [&](uint64_t address, uint64_t size) {
		if (size != 0 && address <= UINT64_MAX - size) {
			m_mapped_ranges.ForEachInRange(address, size, [&](uint64_t start, uint64_t end) {
				m_dma_spans.emplace_back(start, end);
			});
		}
	};
	for (const auto* stage: stages) {
		const auto& program = stage->module->info;
		if (!program.info.uses_dma) {
			continue;
		}
		if (!program.info.dma_bounded && program.info.ray_query_reach.empty()) {
			if (!AddRecordReach(*stage) && !AddInstanceBlasReach(*stage)) {
				LogUnboundedWhy(program.shader_hash,
				                program.has_address_writes            ? "has_addr_writes"
				                : program.info.dma_record_reach.empty() ? "no_reach_plan"
				                                                      : "record_reach_fail",
				                static_cast<uint32_t>(program.info.bvh));
				return false;
			}
			continue;
		}
		if (!program.info.dma_bounded) {
			if (!AddRayTracingReach(*stage)) {
				LogUnboundedWhy(program.shader_hash, "rt_reach_fail",
				                static_cast<uint32_t>(program.info.ray_query_reach.size()));
				return false;
			}
		}
		const auto& user_data = stage->resources->user_data;
		const auto  base_of   = [&](uint32_t reg, uint64_t& base) {
			const auto index = static_cast<uint64_t>(reg) - program.user_data_base;
			if (reg < program.user_data_base || index + 1u >= user_data.size()) {
				return false;
			}
			base = user_data[index] | (static_cast<uint64_t>(user_data[index + 1u]) << 32u);
			return true;
		};
		for (const auto& window: program.info.dma_windows) {
			uint64_t base = 0;
			if (!base_of(window.base_register, base)) {
				LogUnboundedWhy(program.shader_hash, "dma_win_base", window.base_register);
				return false;
			}
			const auto before = static_cast<uint64_t>(-window.first) + 4u;
			const auto start  = base > before ? base - before : 0;
			add(start, std::min(base, UINT64_MAX - window.last) + window.last - start);
		}
		for (const auto& table: program.info.dma_tables) {
			uint64_t base = 0;
			if (!base_of(table.base_register, base)) {
				LogUnboundedWhy(program.shader_hash, "dma_tbl_base", table.base_register);
				return false;
			}
			const auto entries = (base & ~uint64_t {3}) + static_cast<uint64_t>(table.immediate);
			Common::HackNotice::Report("DMA upload assumes V# indices stay within 64 records",
			                           "RenderContext::SynchronizeDmaFootprint",
			                           program.shader_hash, table.base_register);
			for (uint32_t offset = table.offset_bits;; offset = (offset - 1u) & table.offset_bits) {
				const auto address = entries + offset;
				if (!m_mapped_ranges.Contains(address, 12) ||
				    m_buffer_cache.IsRegionGpuModified(address, 12)) {
					LogUnboundedWhy(program.shader_hash, "dma_tbl_gpu_mod", offset);
					return false;
				}
				ShaderBufferResource descriptor;
				std::memcpy(descriptor.fields, reinterpret_cast<const void*>(address), 12);
				const auto stride = uint64_t {descriptor.Stride()};
				if (descriptor.Base48() != 0 && descriptor.NumRecords() != 0) {
					const auto wanted =
					    descriptor.GetSize() + std::max<uint64_t>(stride, 4u) * WaveRecords;
					if (wanted > MaxBufferBytes) {
						Common::HackNotice::Report("DMA upload of a V# range clipped to 256 MiB",
						                           "RenderContext::SynchronizeDmaFootprint",
						                           program.shader_hash, table.base_register);
					}
					add(descriptor.Base48(), std::min(wanted, MaxBufferBytes));
				}
				if (offset == 0) {
					break;
				}
			}
		}
		for (const auto& buffer: program.info.self_sized_buffers) {
			uint64_t low  = 0;
			uint64_t high = 0;
			if (!base_of(buffer.base_low_register, low) || !base_of(buffer.base_high_register, high)) {
				LogUnboundedWhy(program.shader_hash, "ssb_base", buffer.base_low_register);
				return false;
			}
			const auto base = (low & 0xffffffffu) | ((high & 0xffffu) << 32u);
			if (base == 0) {
				continue;
			}
			auto memory = m_guest_bvh_memory.upper_bound(base);
			if (memory != m_guest_bvh_memory.begin() && base - (--memory)->first < memory->second) {
				add(base, memory->first + memory->second - base);
			} else if (const auto* bbuf = m_buffer_cache.GetBufferIfLive(m_buffer_cache.FindBuffer(base, 4));
			           bbuf != nullptr && bbuf->CpuAddress() <= base && base < bbuf->CpuAddress() + bbuf->Size()) {
				add(base, std::min<uint64_t>(bbuf->CpuAddress() + bbuf->Size() - base, MaxBufferBytes));
			} else {
				LogUnboundedWhy(program.shader_hash, "ssb_unknown",
				                (m_buffer_cache.IsRegionGpuModified(base, 4) ? 1u : 0u) |
				                    (m_buffer_cache.FindBuffer(base, 4) ? 2u : 0u));
				return false;
			}
		}
		for (const auto& table: program.info.dma_record_tables) {
			const auto& buffers = stage->resources->buffers;
			if (table.buffer >= buffers.size()) {
				LogUnboundedWhy(program.shader_hash, "rec_tbl_idx", table.buffer);
				return false;
			}
			const auto records = DecodeNativeDescriptor<ShaderBufferResource>(buffers[table.buffer]);
			const auto first   = records.Base48();
			const auto bytes   = records.GetSize();
			if (first == 0 || bytes == 0) {
				continue;
			}
			if (table.stride == sizeof(records.fields) && table.offset == 0) {
				if (!AddBufferTable(records)) {
					const bool pg = m_buffer_cache.IsRegionGpuModified(first, bytes);
					const bool gb = pg && m_buffer_cache.HasGpuDirtyBytes(first, bytes);
					LogUnboundedWhy(program.shader_hash, "rec_tbl_add",
					                (pg ? 1u : 0u) | (gb ? 2u : 0u));
					return false;
				}
				continue;
			}
			const bool rec_gpu_mod =
			    m_buffer_cache.MayBeGpuModified(first, bytes) && m_buffer_cache.IsRegionGpuModified(first, bytes);
			if (bytes > MaxBufferBytes || !m_mapped_ranges.Contains(first, bytes) ||
			    (rec_gpu_mod && m_buffer_cache.HasGpuDirtyBytes(first, bytes))) {
				LogUnboundedWhy(program.shader_hash, "rec_tbl_gpu_mod", table.stride);
				return false;
			}
			static thread_local std::vector<uint8_t> s_rec_scratch;
			const uint8_t* rec_mem = reinterpret_cast<const uint8_t*>(first);
			if (rec_gpu_mod) {
				s_rec_scratch.resize(bytes);
				if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(first, s_rec_scratch.data(), bytes)) {
					LogUnboundedWhy(program.shader_hash, "rec_tbl_read_fail", table.stride);
					return false;
				}
				rec_mem = s_rec_scratch.data();
			}
			for (uint64_t offset = table.offset; offset + 12u <= bytes; offset += table.stride) {
				ShaderBufferResource descriptor {};
				std::memcpy(descriptor.fields, rec_mem + offset, 12);
				if (descriptor.Base48() == 0 || descriptor.NumRecords() == 0) {
					continue;
				}
				if (descriptor.GetSize() > MaxBufferBytes) {
					LogUnboundedWhy(program.shader_hash, "rec_tbl_big", static_cast<uint32_t>(offset));
					return false;
				}
				add(descriptor.Base48(), descriptor.GetSize());
			}
		}
	}
	const auto reach_layout = ReachLayout();
	lock.unlock();
	m_buffer_cache.SynchronizeBuffersInSpans(m_dma_spans);
	for (auto* table: m_dma_sets) {
		if (table->synced_in == reach_layout) {
			continue;
		}
		table->synced_in = reach_layout;
		m_buffer_cache.SynchronizeBuffersInSet(table->ranges, table->regions);
	}
	return true;
}

bool RenderContext::AddRecordReach(const ShaderStageRuntime& runtime) {
	using Reach = ShaderRecompiler::Decoder::RecordReach;
	constexpr uint64_t MaxRecords = 4096;
	constexpr uint32_t MaxIndex   = 1u << 20u;
	constexpr uint32_t MaxOffset  = 1u << 28u;
	const auto&        program    = runtime.module->info;
	Reach              reach;
	if (program.info.dma_record_reach.empty() || !Reach::Unpack(program.info.dma_record_reach, reach)) {
		return false;
	}
	const auto readable = [this](uint64_t address, uint64_t size) {
		return GuestRange {address, size}.Valid() && m_mapped_ranges.Contains(address, size) &&
		       !Libs::LibKernel::Memory::MayFaultOnGpuRead(address, size) &&
		       !(m_buffer_cache.MayBeGpuModified(address, size) &&
		         m_buffer_cache.IsRegionGpuModified(address, size));
	};
	const auto& user_data  = runtime.resources->user_data;
	const auto  descriptor = [&](const Reach::Descriptor& source, ShaderBufferResource& result) {
		const auto index = uint64_t {source.user_sgpr} - program.user_data_base;
		if (source.user_sgpr < program.user_data_base || index + 1u >= user_data.size()) {
			return false;
		}
		const auto pointer = user_data[index] | (uint64_t {user_data[index + 1u]} << 32u);
		if (pointer > UINT64_MAX - source.offset || !readable(pointer + source.offset, sizeof(result.fields))) {
			return false;
		}
		std::memcpy(result.fields, reinterpret_cast<const void*>(pointer + source.offset), sizeof(result.fields));
		return true;
	};
	const auto load = [&](const ShaderBufferResource& buffer, uint64_t offset, void* data, uint64_t size) {
		std::memset(data, 0, size);
		const auto bytes = buffer.GetSize();
		if (buffer.Base48() == 0 || offset > bytes || size > bytes - offset) {
			return true;
		}
		if (!readable(buffer.Base48() + offset, size)) {
			return false;
		}
		std::memcpy(data, reinterpret_cast<const void*>(buffer.Base48() + offset), size);
		return true;
	};
	const auto first_span = m_dma_spans.size();
	const auto add        = [&](uint64_t address, uint64_t size) {
		if (size != 0 && address <= UINT64_MAX - size) {
			m_mapped_ranges.ForEachInRange(address, size, [&](uint64_t start, uint64_t end) {
				const std::pair span {start, end};
				if (std::find(m_dma_spans.begin() + static_cast<ptrdiff_t>(first_span),
				              m_dma_spans.end(), span) == m_dma_spans.end()) {
					m_dma_spans.push_back(span);
				}
			});
		}
	};
	ShaderBufferResource    header;
	ShaderBufferResource    records;
	ShaderBufferResource    pointers;
	std::array<uint32_t, 2> range {};
	if (!descriptor(reach.header, header) || !descriptor(reach.records, records) ||
	    !descriptor(reach.pointers, pointers) || records.Stride() != reach.record_size ||
	    pointers.Stride() != sizeof(pointers.fields) || reach.record_size > 0x1000u ||
	    !load(header, reach.header_offset, range.data(), sizeof(range)) || range[1] > MaxRecords ||
	    range[0] > MaxIndex) {
		return false;
	}
	std::array<uint8_t, 0x1000> record {};
	const auto                  field = [&](uint32_t offset) {
        uint32_t value = 0;
        std::memcpy(&value, record.data() + offset, sizeof(value));
        return value;
	};
	for (uint64_t index = range[0]; index < uint64_t {range[0]} + range[1]; index++) {
		if (!load(records, index * reach.record_size, record.data(), reach.record_size)) {
			return false;
		}
		const auto threads = field(reach.threads_field);
		const auto first   = field(reach.first_field);
		if (static_cast<uint32_t>(first + threads) <= first) {
			continue;
		}
		const auto stride = (field(reach.stride_field) >> (reach.stride_byte * 8u)) & 0xffu;
		const auto last   = uint64_t {threads - 1u} * stride;
		const auto entry  = field(reach.pointer_field);
		std::array<uint32_t, 2> pointer {};
		if (last > MaxOffset || entry > MaxIndex ||
		    !load(pointers, uint64_t {entry} * sizeof(pointers.fields), pointer.data(), sizeof(pointer))) {
			return false;
		}
		const auto high = static_cast<int16_t>(pointer[1]);
		uint64_t   low_offset  = UINT64_MAX;
		uint64_t   high_offset = 0;
		for (const auto& attribute: reach.attributes) {
			uint32_t value = 0;
			if (attribute.field != Reach::None) {
				value = field(attribute.field);
				if (attribute.byte < 4u) {
					value = (value >> (attribute.byte * 8u)) & 0xffu;
				}
			}
			if (value > MaxOffset) {
				return false;
			}
			low_offset  = std::min(low_offset, uint64_t {value} & ~uint64_t {3});
			high_offset = std::max(high_offset, ((value + last) & ~uint64_t {3}) + attribute.end);
		}
		if (high >= 0 && low_offset < high_offset) {
			add((uint64_t {static_cast<uint16_t>(high)} << 32u | pointer[0]) + low_offset,
			    high_offset - low_offset);
		}
		for (const auto store: reach.store_fields) {
			const auto           target_entry = field(store);
			ShaderBufferResource target;
			if (target_entry > MaxIndex ||
			    !load(pointers, uint64_t {target_entry} * sizeof(target.fields), target.fields, sizeof(target.fields))) {
				return false;
			}
			const auto written = IndirectWriteTables::TargetRange(target);
			add(written.address, written.size);
		}
	}
	return true;
}

void RenderContext::NoteHleTlas(uint64_t header, uint64_t size, std::vector<uint64_t> blases) {
	constexpr size_t MaxTlases = 16;
	for (auto& tlas: m_hle_tlases) {
		if (tlas.header == header) {
			tlas.size   = size;
			tlas.blases = std::move(blases);
			return;
		}
	}
	if (m_hle_tlases.size() >= MaxTlases) {
		m_hle_tlases.erase(m_hle_tlases.begin());
	}
	m_hle_tlases.push_back({header, size, std::move(blases)});
}

void RenderContext::ForgetHleTlas(uint64_t header) {
	std::erase_if(m_hle_tlases, [&](const HleTlas& tlas) { return header == 0 || tlas.header == header; });
}

void RenderContext::NoteGuestBvhMemory(uint64_t address, uint64_t size) {
	constexpr size_t MaxCaptures = 65536;
	if (m_guest_bvh_memory.size() >= MaxCaptures) {
		m_guest_bvh_memory.clear();
	}
	m_guest_bvh_memory[address] = size;
}

bool RenderContext::GuestTlasHeader(const ShaderStageRuntime& runtime, const RayTracing::TlasSource& source,
                                    uint64_t& header, uint64_t& header_at) {
	const auto& program   = runtime.module->info;
	const auto& resources = *runtime.resources;
	const auto readable = [this](uint64_t address, uint64_t size) {
		return GuestRange {address, size}.Valid() && m_mapped_ranges.Contains(address, size) &&
		       !Libs::LibKernel::Memory::MayFaultOnGpuRead(address, size) &&
		       !(m_buffer_cache.MayBeGpuModified(address, size) &&
		         m_buffer_cache.IsRegionGpuModified(address, size));
	};
	header_at             = 0;
	const auto& user_data = resources.user_data;
	const auto  index     = uint64_t {source.user_sgpr} - program.user_data_base;
	uint64_t    pointer   = 0;
	if (source.user_sgpr >= program.user_data_base && index + 1u < user_data.size()) {
		pointer = RayTracing::UserPointer(
		    source, user_data[index] | (uint64_t {user_data[index + 1u]} << 32u), readable);
	}
	if (RayTracing::HeaderInUserData(source)) {
		header = RayTracing::UserDataHeader(pointer);
		return header != 0;
	}
	if (pointer != 0 && pointer <= UINT64_MAX - source.header_offset) {
		header_at = pointer + source.header_offset;
	}
	const auto& srt    = resources.flattened_srt;
	const auto  in_srt = [&](uint32_t slot) {
		return slot != ShaderRecompiler::IR::ShaderInfo::NoRayQuerySlot && slot < srt.size();
	};
	if (in_srt(source.header_slots[0]) && in_srt(source.header_slots[1])) {
		header = srt[source.header_slots[0]] | (uint64_t {srt[source.header_slots[1]]} << 32u);
		return true;
	}
	if (header_at == 0 || !readable(header_at, sizeof(header))) {
		return false;
	}
	std::memcpy(&header, reinterpret_cast<const void*>(header_at), sizeof(header));
	return true;
}

bool RenderContext::GuestBlasMemory(uint64_t blas, uint64_t& size) {
	constexpr uint64_t HeaderSize = 256;
	constexpr uint64_t SizeField  = 16;
	constexpr uint64_t MaxSize    = uint64_t {256} * 1024 * 1024;
	size                          = 0;
	if (!m_mapped_ranges.Contains(blas, HeaderSize)) {
		return true;
	}
	std::array<uint32_t, 2> magic {};
	uint32_t                field = 0;
	if (!Libs::LibKernel::Memory::MayFaultOnGpuRead(blas, HeaderSize) &&
	    !(m_buffer_cache.MayBeGpuModified(blas, HeaderSize) && m_buffer_cache.IsRegionGpuModified(blas, HeaderSize))) {
		std::memcpy(magic.data(), reinterpret_cast<const void*>(blas), sizeof(magic));
		std::memcpy(&field, reinterpret_cast<const void*>(blas + SizeField), sizeof(field));
		if (magic[0] != 0x5f525350u || magic[1] != 0x4c485642u) {
			return false;
		}
	} else if (const auto captured = m_guest_bvh_memory.find(blas); captured != m_guest_bvh_memory.end()) {
		field = static_cast<uint32_t>(std::min<uint64_t>(captured->second, UINT32_MAX));
	} else {
		const bool read_ok = Libs::LibKernel::Memory::TryReadAroundGpuWrites(blas + SizeField, &field, sizeof(field));
		if (!read_ok || field < HeaderSize || field > MaxSize) {
			if (const auto* bbuf = m_buffer_cache.GetBufferIfLive(m_buffer_cache.FindBuffer(blas, HeaderSize));
			    bbuf != nullptr && bbuf->CpuAddress() <= blas && blas < bbuf->CpuAddress() + bbuf->Size()) {
				size = std::min<uint64_t>(bbuf->CpuAddress() + bbuf->Size() - blas, MaxSize);
				return size >= HeaderSize;
			}
			return false;
		}
	}
	size = field;
	return field >= HeaderSize && field <= MaxSize;
}

bool RenderContext::AddBufferTable(const ShaderBufferResource& table) {
	constexpr uint64_t MaxTableBytes  = uint64_t {16} * 1024 * 1024;
	constexpr size_t   MaxTables      = 4;
	constexpr uint64_t EntryBytes     = sizeof(table.fields);
	const auto         address        = table.Base48();
	const auto         size           = table.GetSize() / EntryBytes * EntryBytes;
	if (address == 0 || size == 0) {
		return true;
	}
	const bool page_gpu_mod =
	    m_buffer_cache.MayBeGpuModified(address, size) && m_buffer_cache.IsRegionGpuModified(address, size);
	if (table.Stride() != EntryBytes || size > MaxTableBytes || !m_mapped_ranges.Contains(address, size) ||
	    (page_gpu_mod && m_buffer_cache.HasGpuDirtyBytes(address, size))) {
		return false;
	}
	auto cached = std::ranges::find_if(m_buffer_tables, [&](const auto& known) { return known->address == address; });
	if (cached == m_buffer_tables.end()) {
		if (m_buffer_tables.size() >= MaxTables) {
			m_buffer_tables.erase(m_buffer_tables.begin());
		}
		m_buffer_tables.push_back(std::make_unique<BufferTable>());
		cached            = std::prev(m_buffer_tables.end());
		(*cached)->address = address;
	}
	auto&       entries = **cached;
	const auto* memory  = reinterpret_cast<const uint8_t*>(address);
	static thread_local std::vector<uint8_t> s_table_scratch;
	bool        read_ok = true;
	const auto  read_slice = [&](uint64_t off, uint64_t len) -> const uint8_t* {
		if (!page_gpu_mod) {
			return memory + off;
		}
		s_table_scratch.resize(len);
		if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(address + off, s_table_scratch.data(), len)) {
			read_ok = false;
			return nullptr;
		}
		return s_table_scratch.data();
	};
	const auto layout = ReachLayout();
	bool       same   = entries.copy.size() == size;
	m_table_runs.clear();
	if (entries.compared_in != layout || !same) {
		entries.compared_in = layout;
		const auto compare  = [&](uint64_t run, uint64_t bytes) {
			const auto begin = std::max(run, address);
			const auto end   = std::min(run + bytes, address + size);
			if (read_ok && entries.copy.size() == size && begin < end) {
				const auto* cur = read_slice(begin - address, end - begin);
				if (cur != nullptr && std::memcmp(entries.copy.data() + (begin - address), cur, end - begin) != 0) {
					same = false;
					m_table_runs.emplace_back(begin - address, end - begin);
				}
			}
		};
		m_buffer_cache.ConsumeCpuWrites(CpuWriteConsumer::BufferTables, address, size, [&](uint64_t run, uint64_t bytes) {
			compare(run, bytes);
			const auto first = run & ~(TRACKER_PAGE_SIZE - 1);
			const auto last  = (run + bytes + TRACKER_PAGE_SIZE - 1) & ~(TRACKER_PAGE_SIZE - 1);
			for (const auto& other: m_buffer_tables) {
				if (other.get() != &entries && other->address < last &&
				    first < other->address + other->copy.size()) {
					other->written.emplace_back(first, last - first);
				}
			}
		});
		for (const auto& [run, bytes]: entries.written) {
			compare(run, bytes);
		}
		entries.written.clear();
		if (!read_ok) {
			entries.compared_in = {};
			return false;
		}
	}
	if (!same) {
		const auto range_of = [](const uint8_t* entry) {
			ShaderBufferResource buffer;
			std::memcpy(buffer.fields, entry, EntryBytes);
			auto       bytes = buffer.GetSize();
			const auto base  = buffer.Base48();
			if (base < LOWER_ADDRESS_SIZE) {
				bytes = std::min(bytes, LOWER_ADDRESS_SIZE - base);
			} else if (base >= Libs::LibKernel::Memory::kExtendedMemoryBase &&
			           base - Libs::LibKernel::Memory::kExtendedMemoryBase < Libs::LibKernel::Memory::kExtendedMemorySize) {
				bytes = std::min(bytes, Libs::LibKernel::Memory::kExtendedMemorySize -
				                            (base - Libs::LibKernel::Memory::kExtendedMemoryBase));
			} else {
				bytes = 0;
			}
			return std::pair {base, base != 0 ? bytes : 0};
		};
		const auto count = static_cast<uint32_t>(size / EntryBytes);
		if (entries.copy.size() == size && entries.replaced <= count / 8) {
			for (const auto& [offset, bytes]: m_table_runs) {
				const auto aligned_begin = offset / EntryBytes * EntryBytes;
				const auto aligned_end   = std::min(size, ((offset + bytes + EntryBytes - 1) / EntryBytes) * EntryBytes);
				const auto* cur          = read_slice(aligned_begin, aligned_end - aligned_begin);
				if (cur == nullptr) {
					entries.compared_in = {};
					return false;
				}
				for (auto at = aligned_begin; at < aligned_end; at += EntryBytes) {
					const auto* src_entry = cur + (at - aligned_begin);
					if (std::memcmp(entries.copy.data() + at, src_entry, EntryBytes) == 0) {
						continue;
					}
					std::memcpy(entries.copy.data() + at, src_entry, EntryBytes);
					entries.replaced++;
					if (const auto [base, length] = range_of(entries.copy.data() + at); length != 0) {
						m_buffer_cache.AddToSet(entries.ranges, entries.regions, base, length);
					}
				}
			}
		} else {
			if (page_gpu_mod) {
				entries.copy.resize(size);
				if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(address, entries.copy.data(), size)) {
					entries.copy.clear();
					entries.compared_in = {};
					return false;
				}
			} else {
				entries.copy.assign(memory, memory + size);
			}
			entries.ranges.Clear();
			entries.regions  = {};
			entries.replaced = 0;
			for (uint64_t offset = 0; offset < size; offset += EntryBytes) {
				if (const auto [base, length] = range_of(entries.copy.data() + offset); length != 0) {
					entries.ranges.Add(base, length);
				}
			}
		}
		entries.synced_in = {};
	}
	m_mapped_ranges.ForEachInRange(address, size, [&](uint64_t start, uint64_t end) { m_dma_spans.emplace_back(start, end); });
	if (std::ranges::find(m_dma_sets, &entries) == m_dma_sets.end()) {
		m_dma_sets.push_back(&entries);
	}
	return true;
}

bool RenderContext::RayQueryTableVsharp(const ShaderStageRuntime& runtime, uint32_t table, ShaderBufferResource& vsharp) {
	const auto& buffers = runtime.resources->buffers;
	if ((table & ShaderRecompiler::IR::ShaderInfo::RayQuerySrtVsharp) == 0) {
		if (table >= buffers.size()) {
			return false;
		}
		vsharp = DecodeNativeDescriptor<ShaderBufferResource>(buffers[table]);
		return true;
	}
	const auto& srt   = runtime.resources->flattened_srt;
	const auto  first = table & ~ShaderRecompiler::IR::ShaderInfo::RayQuerySrtVsharp;
	if (uint64_t {first} + 4u > srt.size()) {
		return false;
	}
	for (uint32_t dword = 0; dword < 4u; dword++) {
		vsharp.fields[dword] = srt[first + dword];
	}
	return true;
}

bool RenderContext::AddInstanceBlasReach(const ShaderStageRuntime& runtime) {
	const auto& program = runtime.module->info;
	if (program.has_address_writes || runtime.resources == nullptr || runtime.resources->buffers.empty()) {
		return false;
	}
	uint64_t read_bytes = 0;
	if (program.shader_hash == 0xc5d1ad4c1b4f1362ull) {
		read_bytes = 320u; // Verified read-only BDA loads up to +256 bytes from instance BLAS headers.
	} else if (program.shader_hash == 0xeac4747945a8f846ull) {
		read_bytes = 128u; // Verified read-only BDA loads up to +52 bytes from instance BLAS headers.
	} else {
		return false;
	}
	const auto records = DecodeNativeDescriptor<ShaderBufferResource>(runtime.resources->buffers[0]);
	const auto first   = records.Base48();
	const auto stride  = uint64_t {records.Stride()};
	const auto count   = uint64_t {records.NumRecords()};
	const auto bytes   = records.GetSize();
	if (first == 0 || bytes == 0 || count == 0) {
		return true;
	}
	constexpr uint64_t MaxInstances = 65536u;
	constexpr uint64_t MaxBytes     = 64ull << 20u;
	if (stride < 16u || count > MaxInstances || bytes > MaxBytes || !GuestRange {first, bytes}.Valid() ||
	    !m_mapped_ranges.Contains(first, bytes)) {
		LogUnboundedWhy(program.shader_hash, "inst_blas_shape",
		                static_cast<uint32_t>((stride & 0xffffu) | ((std::min<uint64_t>(count, 0xffffu)) << 16u)));
		return false;
	}
	const bool page_gpu_mod =
	    m_buffer_cache.MayBeGpuModified(first, bytes) && m_buffer_cache.IsRegionGpuModified(first, bytes);
	if (page_gpu_mod && m_buffer_cache.HasGpuDirtyBytes(first, bytes)) {
		if (count <= 64u) {
			static thread_local std::vector<uint64_t> fallback_blases;
			fallback_blases.clear();
			if (m_ray_tracing != nullptr) {
				m_ray_tracing->CollectTrackedBlases(fallback_blases);
				m_walk_blases.clear();
				m_ray_tracing->PendingWalks(m_walk_blases);
				fallback_blases.insert(fallback_blases.end(), m_walk_blases.begin(), m_walk_blases.end());
			}
			for (const auto& tlas: m_hle_tlases) {
				fallback_blases.insert(fallback_blases.end(), tlas.blases.begin(), tlas.blases.end());
			}
			for (const auto& [bvh_addr, bvh_size]: m_guest_bvh_memory) {
				if (bvh_addr != 0) {
					fallback_blases.push_back(bvh_addr);
				}
			}
			if (!fallback_blases.empty()) {
				std::ranges::sort(fallback_blases);
				fallback_blases.erase(std::unique(fallback_blases.begin(), fallback_blases.end()), fallback_blases.end());
				m_mapped_ranges.ForEachInRange(first, bytes, [&](uint64_t start, uint64_t end) {
					m_dma_spans.emplace_back(start, end);
				});
				for (const uint64_t ptr: fallback_blases) {
					if (ptr != 0 && ptr < TRACKER_ADDRESS_SIZE - read_bytes) {
						m_mapped_ranges.ForEachInRange(ptr, read_bytes, [&](uint64_t start, uint64_t end) {
							m_dma_spans.emplace_back(start, end);
						});
					}
				}
				return true;
			}
		}
		LogUnboundedWhy(program.shader_hash, "inst_blas_gpu_dirty", static_cast<uint32_t>(std::min<uint64_t>(count, UINT32_MAX)));
		return false;
	}
	struct CachedList {
		uint64_t              first = 0, bytes = 0, stride = 0, cpu_epoch = 0;
		std::vector<uint64_t> ptrs;
	};
	static thread_local CachedList                   s_cached;
	static thread_local std::vector<uint8_t>         s_scratch;
	static thread_local uint64_t                     s_pinned_map_ver = UINT64_MAX;
	static thread_local std::unordered_set<uint64_t> s_pinned_blases;
	if (s_pinned_map_ver != m_mapped_ranges_version) {
		s_pinned_blases.clear();
		s_pinned_map_ver = m_mapped_ranges_version;
	}
	const uint64_t cpu_epoch = m_buffer_cache.CpuModificationEpoch(first, bytes);
	if (cpu_epoch == 0 || s_cached.first != first || s_cached.bytes != bytes ||
	    s_cached.stride != stride || s_cached.cpu_epoch != cpu_epoch) {
		const uint8_t* base = reinterpret_cast<const uint8_t*>(first);
		if (page_gpu_mod) {
			s_scratch.resize(bytes);
			if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(first, s_scratch.data(), bytes)) {
				LogUnboundedWhy(program.shader_hash, "inst_blas_read_fail", static_cast<uint32_t>(count));
				return false;
			}
			base = s_scratch.data();
		}
		s_cached.ptrs.clear();
		for (uint64_t off = 0; off + sizeof(uint64_t) <= bytes; off += stride) {
			uint64_t ptr = 0;
			std::memcpy(&ptr, base + off, sizeof(ptr));
			if (ptr != 0 && ptr < TRACKER_ADDRESS_SIZE - read_bytes) {
				s_cached.ptrs.push_back(ptr);
			}
		}
		std::ranges::sort(s_cached.ptrs);
		s_cached.ptrs.erase(std::unique(s_cached.ptrs.begin(), s_cached.ptrs.end()), s_cached.ptrs.end());
		s_cached.first     = first;
		s_cached.bytes     = bytes;
		s_cached.stride    = stride;
		s_cached.cpu_epoch = cpu_epoch;
	}
	for (const uint64_t ptr: s_cached.ptrs) {
		m_mapped_ranges.ForEachInRange(ptr, read_bytes, [&](uint64_t start, uint64_t end) {
			m_dma_spans.emplace_back(start, end);
			const uint64_t page_key = start >> BufferCache::CACHING_PAGEBITS;
			if (s_pinned_blases.insert(page_key).second) {
				if (const auto id = m_buffer_cache.FindBuffer(start, end - start)) {
					m_buffer_cache.GetBuffer(id).device_address_pinned = true;
				}
			}
		});
	}
	return true;
}

bool RenderContext::AddRayTracingReach(const ShaderStageRuntime& runtime) {
	const auto&                  program = runtime.module->info;
	const auto&                  reach   = program.info.ray_query_reach;
	RayTracing::TlasSource source;
	uint64_t                     header    = 0;
	uint64_t                     header_at = 0;
	if (reach.empty() || reach.size() != 1u + uint64_t {reach[0]} * 2u || !m_ray_tracing->Enabled() ||
	    !RayTracing::FindGuestTlasSource(program.info, source) ||
	    !GuestTlasHeader(runtime, source, header, header_at)) {
		LogUnboundedWhy(program.shader_hash, "rt_no_tlas_hdr", static_cast<uint32_t>(reach.size()));
		return false;
	}
	const auto add = [&](uint64_t address, uint64_t size) {
		if (size != 0 && address <= UINT64_MAX - size) {
			m_mapped_ranges.ForEachInRange(address, size,
			                               [&](uint64_t start, uint64_t end) { m_dma_spans.emplace_back(start, end); });
		}
	};
	const auto tlas = std::ranges::find_if(m_hle_tlases, [&](const HleTlas& known) { return known.header == header; });
	if (tlas != m_hle_tlases.end()) {
		if (header_at != 0) {
			add(header_at, sizeof(header));
		}
		add(header, tlas->size);
		m_walk_blases.clear();
		m_ray_tracing->PendingWalks(m_walk_blases);
		for (const auto* list: {&tlas->blases, &m_walk_blases}) {
			for (const auto blas: *list) {
				uint64_t size = 0;
				if (!GuestBlasMemory(blas, size)) {
					LogUnboundedWhy(program.shader_hash, "rt_blas_fail",
					                (m_buffer_cache.IsRegionGpuModified(blas, 256) ? 1u : 0u) |
					                    (m_buffer_cache.FindBuffer(blas, 256) ? 2u : 0u));
					return false;
				}
				add(blas, size);
			}
		}
	} else {
		const auto readable = [this](uint64_t address, uint64_t size) {
			return GuestRange {address, size}.Valid() && m_mapped_ranges.Contains(address, size) &&
			       !Libs::LibKernel::Memory::MayFaultOnGpuRead(address, size) &&
			       !(m_buffer_cache.MayBeGpuModified(address, size) &&
			         m_buffer_cache.IsRegionGpuModified(address, size));
		};
		thread_local std::vector<std::pair<uint64_t, uint64_t>> guest_blases;
		guest_blases.clear();
		const auto guest_tlas = m_ray_tracing->ReadGuestTlas(header, source, readable, guest_blases);
		if (guest_tlas.end > header) {
			if (header_at != 0) {
				add(header_at, sizeof(header));
			}
			add(header, guest_tlas.end - header);
			for (const auto& [b_first, b_last]: guest_blases) {
				if (b_last > b_first) {
					add(b_first, b_last - b_first);
				}
			}
		} else if (m_mapped_ranges.Contains(header, 256) && m_buffer_cache.IsRegionRegistered(header, 256)) {
			// GPU-built TLAS: header is GPU-modified, so CPU has no unuploaded writes to the TLAS itself.
			// Bound the TLAS buffer and all tracked BLAS buffers instead of falling back to a full BDA pass.
			if (header_at != 0) {
				add(header_at, sizeof(header));
			}
			if (const auto* tlas_buf = m_buffer_cache.GetBufferIfLive(m_buffer_cache.FindBuffer(header, 256));
			    tlas_buf != nullptr) {
				add(tlas_buf->CpuAddress(), tlas_buf->Size());
			} else {
				add(header, 256);
			}
			thread_local std::vector<uint64_t> tracked_blases;
			tracked_blases.clear();
			m_ray_tracing->CollectTrackedBlases(tracked_blases);
			for (const auto blas: tracked_blases) {
				uint64_t size = 0;
				if (GuestBlasMemory(blas, size)) {
					add(blas, size);
				} else if (m_mapped_ranges.Contains(blas, 256) && m_buffer_cache.IsRegionRegistered(blas, 256)) {
					if (const auto* bbuf = m_buffer_cache.GetBufferIfLive(m_buffer_cache.FindBuffer(blas, 256));
					    bbuf != nullptr) {
						add(bbuf->CpuAddress(), bbuf->Size());
					}
				}
			}
		} else {
			LogUnboundedWhy(program.shader_hash, "rt_unknown_tlas", static_cast<uint32_t>(m_hle_tlases.size()));
			return false;
		}
		m_walk_blases.clear();
		m_ray_tracing->PendingWalks(m_walk_blases);
		for (const auto blas: m_walk_blases) {
			uint64_t size = 0;
			if (!GuestBlasMemory(blas, size)) {
				LogUnboundedWhy(program.shader_hash, "rt_blas_fail",
				                (m_buffer_cache.IsRegionGpuModified(blas, 256) ? 1u : 0u) |
				                    (m_buffer_cache.FindBuffer(blas, 256) ? 2u : 0u));
				return false;
			}
			add(blas, size);
		}
	}
	const auto& buffers = runtime.resources->buffers;
	for (uint32_t test = 0; test < reach[0]; test++) {
		const auto material = reach[1u + test * 2u];
		const auto table    = reach[2u + test * 2u];
		ShaderBufferResource table_vsharp;
		if (material >= buffers.size() || !RayQueryTableVsharp(runtime, table, table_vsharp)) {
			LogUnboundedWhy(program.shader_hash, "rt_vsharp_fail", test);
			return false;
		}
		const auto records = DecodeNativeDescriptor<ShaderBufferResource>(buffers[material]);
		add(records.Base48(), records.GetSize());
		if (!AddBufferTable(table_vsharp)) {
			LogUnboundedWhy(program.shader_hash, "rt_buftbl_fail", test);
			return false;
		}
	}
	m_ray_tracing->AnnounceWalks(m_walk_blases);
	return true;
}

void RenderContext::NoteBdaSpan(uint64_t vaddr, uint64_t size) {
	if (m_bda_spans.size() < 256) {
		m_bda_spans.push_back({vaddr, size});
	} else {
		m_bda_rebuild = true;
	}
}

void RenderContext::RefreshBdaRanges() {
	if (!m_buffer_cache.TakeRegistrationSpans(m_bda_spans) || m_bda_spans.size() > 256) m_bda_rebuild = true;
	if (!m_bda_rebuild && m_bda_spans.empty()) return;
	std::vector<std::pair<uint64_t, uint64_t>> windows;
	if (m_bda_rebuild) {
		windows.emplace_back(0, UINT64_MAX);
	} else {
		std::ranges::sort(m_bda_spans, {}, &GuestRange::address);
		for (const auto& span: m_bda_spans) {
			const auto begin = span.address / TRACKER_REGION_SIZE * TRACKER_REGION_SIZE;
			const auto end   = (span.End() + TRACKER_REGION_SIZE - 1) / TRACKER_REGION_SIZE * TRACKER_REGION_SIZE;
			if (!windows.empty() && begin <= windows.back().second) {
				windows.back().second = std::max(windows.back().second, end);
			} else {
				windows.emplace_back(begin, end);
			}
		}
	}
	m_bda_spans.clear();
	m_bda_rebuild = false;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	for (const auto& [window_begin, window_end]: windows) {
		m_buffer_cache.CollectMappedRegisteredRanges(m_mapped_ranges, window_begin, window_end, ranges);
		auto& fresh = m_fresh_bda_region_requests;
		fresh.clear();
		for (const auto& [address, size]: ranges) {
			const auto end = address + size;
			for (auto start = address; start < end;) {
				const auto finish = std::min(end, (start / TRACKER_REGION_SIZE + 1) * TRACKER_REGION_SIZE);
				fresh.push_back({start, finish - start});
				start = finish;
			}
		}
		const auto before = [](const BufferCache::SyncRegionRequest& request, uint64_t address) {
			return request.address < address;
		};
		const auto first = std::lower_bound(m_bda_region_requests.begin(), m_bda_region_requests.end(), window_begin, before);
		const auto last  = std::lower_bound(first, m_bda_region_requests.end(), window_end, before);
		auto       old   = first;
		for (auto& request: fresh) {
			while (old != last && old->address < request.address) ++old;
			if (old != last && old->address == request.address && old->size == request.size) {
				request = *old;
			} else if (request.address / TRACKER_REGION_SIZE < BdaDirtyRegions::Regions) {
				BdaDirtyRegions::Mark(request.address / TRACKER_REGION_SIZE);
			}
		}
		m_bda_region_requests.insert(m_bda_region_requests.erase(first, last), fresh.begin(), fresh.end());
	}
}

bool RenderContext::PrepareBdaReadRanges(std::span<const GuestRange> ranges) {
	if (BdaRegionsMode() == 0) return false;
	if (ranges.empty() || ranges.size() > 128 ||
	    std::ranges::any_of(ranges, [](const auto& range) { return !range.Valid(); }))
		return false;
	m_buffer_cache.EnsureBdaReadable(ranges);
	m_buffer_cache.PrepareFaultBuffer();
	std::shared_lock lock(m_mapped_ranges_mutex);
	RefreshBdaRanges();
	if (BdaDirtyRegionsMode() != 0) {
		for (const auto range: ranges) SynchronizeDirtyBdaRegions(range);
	} else {
		for (const auto range: ranges) {
			auto it = std::lower_bound(m_bda_region_requests.begin(), m_bda_region_requests.end(), range.address,
			                           [](const auto& request, uint64_t begin) { return request.address + request.size <= begin; });
			for (; it != m_bda_region_requests.end() && it->address < range.End(); ++it)
				m_buffer_cache.SynchronizeRegionRequest(*it);
		}
	}
	m_fault_process_pending = true;
	m_use_scan_pending      = true;
	return true;
}

void RenderContext::SynchronizeDirtyBdaRegions(GuestRange range) {
	const auto first = range.address / TRACKER_REGION_SIZE;
	if (first >= BdaDirtyRegions::Regions) return;
	const auto last = std::min((range.End() - 1) / TRACKER_REGION_SIZE, BdaDirtyRegions::Regions - 1);
	for (auto word = first / 64; word <= last / 64; ++word) {
		auto mask = ~uint64_t {0};
		if (word == first / 64) mask &= ~uint64_t {0} << (first % 64);
		if (word == last / 64) mask &= ~uint64_t {0} >> (63 - last % 64);
		auto& bits = BdaDirtyRegions::g_bits[word];
		for (auto pending = bits.load(std::memory_order_acquire) & mask; pending != 0; pending &= pending - 1) {
			const auto bit = uint64_t {1} << std::countr_zero(pending);
			if ((bits.fetch_and(~bit, std::memory_order_acq_rel) & bit) == 0) continue;
			const auto region_begin = (word * 64 + static_cast<uint64_t>(std::countr_zero(pending))) * TRACKER_REGION_SIZE;
			auto it = std::lower_bound(m_bda_region_requests.begin(), m_bda_region_requests.end(), region_begin,
			                           [](const auto& request, uint64_t begin) { return request.address + request.size <= begin; });
			bool unproven = false;
			for (; it != m_bda_region_requests.end() && it->address < region_begin + TRACKER_REGION_SIZE; ++it) {
				m_buffer_cache.SynchronizeRegionRequest(*it);
				unproven |= it->cpu_epoch == 0;
			}
			if (unproven && !m_buffer_cache.DeferredProtectionPending(region_begin))
				BdaDirtyRegions::Mark(region_begin / TRACKER_REGION_SIZE);
		}
	}
}

void RenderContext::PrepareBda(bool may_write, bool full_sync) {
	const Common::FrameCensus::SiteTag site("device address sync");
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	m_buffer_cache.PrepareFaultBuffer();
	if (may_write) {
		m_buffer_cache.NoteDeviceAddressUse();
	}
	if (BdaRegionsMode() != 0 && full_sync) {
		const Common::FrameCensus::Scope census(Common::FrameCensus::BdaRegionPass);
		std::shared_lock regions_lock(m_mapped_ranges_mutex);
		RefreshBdaRanges();
		m_bda_mapped_since_sync.clear();
		for (auto& request: m_bda_region_requests) m_buffer_cache.SynchronizeRegionRequest(request);
		m_fault_process_pending = true;
		m_use_scan_pending      = true;
		return;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	const std::array<uint64_t, 3> epochs {RegionManager::CpuDirtyEpoch(),
	                                      m_buffer_cache.RegisterEpoch(), m_mapped_ranges_version};
	const bool same_layout = epochs[1] == m_bda_sync_epochs[1] && epochs[2] == m_bda_sync_epochs[2];
	if (full_sync && (epochs != m_bda_sync_epochs || m_buffer_cache.HasKeptPages()) &&
	    (!same_layout || m_bda_synced_generation != m_bda_generation)) {
		m_bda_synced_generation = m_bda_generation;
		std::vector<std::pair<uint64_t, uint64_t>> stale;
		const bool overflow = BdaSubmissionSync::TakeWritten(stale);
		const bool lost     = BdaSubmissionSync::TakeRegistered(stale);
		const bool earlier  = BdaSubmissionSync::current_input_time != 0 &&
		                      BdaSubmissionSync::current_input_time < BdaSubmissionSync::last_pass_ns;
		const bool skip     = BdaSubmissionSync::Enabled() && !overflow && !lost && earlier;
		const auto started  = BdaSubmissionSync::NowNs();
		for (const auto& [vaddr, size]: m_bda_mapped_since_sync) {
			m_buffer_cache.ForceSynchronization(vaddr, size);
			if (skip) stale.emplace_back(vaddr, size);
		}
		m_bda_mapped_since_sync.clear();
		if (skip) {
			if (!stale.empty()) {
				const Common::FrameCensus::Scope census(Common::FrameCensus::BdaStalePass);
				BdaSubmissionSync::stale_only = &stale;
				m_buffer_cache.SynchronizeBuffersInRanges(m_mapped_ranges, false);
			}
			m_bda_sync_epochs[1] = epochs[1];
			m_bda_sync_epochs[2] = epochs[2];
			BdaSubmissionSync::skipped.fetch_add(1, std::memory_order_relaxed);
			BdaSubmissionSync::synchronized_ranges.fetch_add(stale.size(), std::memory_order_relaxed);
		} else {
			(!BdaSubmissionSync::Enabled() ? BdaSubmissionSync::passes_off
			                               : overflow || lost ? BdaSubmissionSync::passes_lost : BdaSubmissionSync::passes_later)
			    .fetch_add(1, std::memory_order_relaxed);
			// Measurement aid (KYTY_SKIP_FULL_PASS=1, wrong data possible): no full pass, to see what the passes cost.
			static const bool skip_full_pass = [] {
				const char* value = std::getenv("KYTY_SKIP_FULL_PASS");
				return value != nullptr && value[0] == '1';
			}();
			if (!skip_full_pass) {
				const Common::FrameCensus::Scope census(Common::FrameCensus::BdaFullPass);
				Common::FrameCensus::Trace(Common::FrameCensus::TraceBdaPassBegin);
				m_buffer_cache.SynchronizeBuffersInRanges(m_mapped_ranges, false);
				Common::FrameCensus::Trace(Common::FrameCensus::TraceBdaPassEnd);
			}
			m_bda_sync_epochs               = epochs;
			BdaSubmissionSync::last_pass_ns = started;
		}
	}
	m_fault_process_pending = true;
	m_use_scan_pending      = true;
}

void RenderContext::IdleBdaPass() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_IDLE_BDA_PASS");
		return value != nullptr && value[0] == '1';
	}();
	if (!on || BdaRegionsMode() != 0) return;
	// Only while the game uses full passes at all, and not more often than every 2 ms.
	static int64_t last = 0;
	const auto     now  = static_cast<int64_t>(BdaSubmissionSync::NowNs());
	if (BdaSubmissionSync::last_pass_ns == 0 || now - static_cast<int64_t>(BdaSubmissionSync::last_pass_ns) < 2'000'000 ||
	    now - last < 2'000'000) {
		return;
	}
	last = now;
	Common::LockGuard lock(m_mutex);
	m_command_scheduler.EndRendering();
	Common::FrameCensus::Trace(Common::FrameCensus::TraceBdaPassBegin, 1);
	PrepareBda(false, true);
	Common::FrameCensus::Trace(Common::FrameCensus::TraceBdaPassEnd, 1);
}

void RenderContext::RunGarbageCollector() {
	m_frame_number++;
	m_graphics.AdvanceAllocatorFrame(static_cast<uint32_t>(m_frame_number));
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_image_heap.RunGarbageCollector();
	if (const auto stale = m_texture_cache.CollectStaleTargets(); !stale.empty()) {
		m_image_heap.Sleep(stale);
		m_texture_cache.FreeStaleTargets(stale);
	}
	constexpr uint32_t UseScanPeriod = 32;
	if (m_use_scan_countdown != 0) {
		m_use_scan_countdown--;
	} else if (m_use_scan_pending) {
		m_use_scan_pending   = false;
		m_use_scan_countdown = UseScanPeriod;
		m_buffer_cache.ProcessUseBuffer();
	}
	if (m_indirect_write_tables.TakePendingWrites()) {
		m_buffer_cache.ProcessWriteBuffer([this](std::span<const uint64_t> pages) {
			m_indirect_write_tables.NoteWrites(pages);
		});
	}
	m_ray_tracing->RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	m_buffer_cache.RunGarbageCollector();
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, static_cast<uintptr_t>(registration.event_id),
		    LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS,
		    reinterpret_cast<void*>(static_cast<uintptr_t>(context_id)));
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revisions: 2026-11-21, 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
