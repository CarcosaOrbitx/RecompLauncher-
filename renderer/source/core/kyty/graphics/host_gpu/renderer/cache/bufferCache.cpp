#include "common/writeJournal.h"
#include "common/sarosAb.h"
#include "common/frameCensus.h"
#include "graphics/shader/SpirvLoopFuel.h"
#include "graphics/host_gpu/renderer/protectionLane.h"
#include "graphics/host_gpu/bdaSubmissionSync.h"
#include "regionBufferIndex.h"
#include "visibleVolume.h"
#include "compactVolume.h"
#include "compactVolumeMips.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/execReadTrace.h"

#include "common/alignment.h"
#include "gpu_tiler_shaders/buffer_scatter_spv.h"
#include "gpu_tiler_shaders/prediction_guard_spv.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/hackNotice.h"
#include <string>
#include <tuple>
#include <map>
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/spscQueue.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/execHelpers.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/SarosDispatchTimer.h"
#include "graphics/host_gpu/bdaDirtyRegions.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"
#include "loader/demonsSoulsTitle.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
std::atomic<uint64_t> buffer_index_lifetime{1};

constexpr uint64_t GdsBufferSize = 64 * 1024;

// The guest page table covers 1.5 TiB of guest addresses: 768 MiB, almost all of it empty. KYTY_BDA_TABLE_HOST=1 keeps it in
// system memory; the shaders' reads go over PCIe and the card's cache holds the few entries in use.
MemoryUsage BdaTableMemory() {
	const char* value = std::getenv("KYTY_BDA_TABLE_HOST");
	return value != nullptr && value[0] == '1' ? MemoryUsage::Upload : MemoryUsage::DeviceLocal;
}

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write,
                                        bool wait = true) {
	const auto [mapped, offset] = staging.Map(size, alignment, wait);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	// The copy out of this buffer is recorded only after this function returned.
	scheduler.DeferHostOperationAfterRecording([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

constexpr uint64_t ReadAheadLimit = 256 * 1024;

bool LimitFaultReadAhead() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_LIMIT_FAULT_READAHEAD");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

bool ExecutorHostReadbackEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_EXEC_HOST_READBACK");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

// For an urgent read, admit a neighboring page if it is already complete or covered by the
// required pages' known submitted writer. A pending writer or a hole in the tick map has no
// usable submitted tick. In that case only prefetch completed neighbors.
constexpr uint64_t FaultReadAheadTick(uint64_t needed, uint64_t current, uint64_t completed) {
	return needed < current ? std::max(needed, completed) : completed;
}

struct ReadbackStats {
	std::atomic<uint64_t> exec_host_attempts {0};
	std::atomic<uint64_t> exec_host_released {0};
	std::atomic<uint64_t> cp_reads {0};
	std::atomic<uint64_t> cp_ns {0};
	std::atomic<uint64_t> cp_ordered {0};
	std::atomic<uint64_t> cp_ordered_ns {0};
	std::atomic<uint64_t> cp_not_waited {0};
	std::atomic<uint64_t> other_reads {0};
	std::atomic<uint64_t> other_ns {0};
	std::atomic<uint64_t> other_gpu_bytes {0};
	std::atomic<uint64_t> other_false_sharing {0};
	std::atomic<uint64_t> cp_staged {0};
	std::atomic<uint64_t> other_replayed {0};
	std::atomic<uint64_t> other_dispatch_ns {0};
	std::atomic<uint64_t> other_wait_ns {0};
	std::atomic<uint64_t> other_release_ns {0};
	std::atomic<uint64_t> other_self_release_ns {0};
	std::atomic<uint64_t> released_async {0};
	std::atomic<uint64_t> replayed_after_copy {0};
	std::atomic<uint64_t> waited_after_copy {0};
	std::atomic<uint64_t> transfer_started {0};
	std::atomic<uint64_t> transfer_gt_submitted {0};
	std::atomic<uint64_t> fallback_no_slot {0};
	std::atomic<uint64_t> fallback_graphics {0};
	std::atomic<uint64_t> joined_pre_dispatch {0};
	std::atomic<uint64_t> joined_in_dispatch {0};
	std::atomic<uint64_t> self_released_read {0};
	std::atomic<uint64_t> self_released_write {0};
	std::atomic<uint64_t> release_aborted_rewrote {0};
	std::atomic<uint64_t> predecessor_waits {0};
	std::atomic<uint64_t> written_memo_hits {0};
	std::atomic<uint64_t> written_memo_bypassed {0};
	std::atomic<uint64_t> host_fast_released {0};
	std::atomic<uint64_t> host_fast_waited {0};
	std::atomic<uint64_t> dma_alias_made {0};
	std::atomic<uint64_t> fault_read_ahead_cuts {0};
	std::atomic<bool>     line_overflow {false};
	std::atomic<int64_t>  last_line {0};
};

ReadbackStats g_readback_stats;

static int64_t CensusNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Census of guest readbacks: the thread that faulted, and what on the GPU had last written the page.
struct GpuWriteNote {
	uint64_t    begin  = 0;
	uint64_t    end    = 0;
	uint64_t    shader = 0;
	const char* site   = "";
	uint8_t     kind   = 0;
	uint64_t    tick   = 0;
	int64_t     time   = 0;
	uint64_t    seq = 0, cs = 0, cb = 0;
	uint32_t    slot = UINT32_MAX, pc = UINT32_MAX;
};

struct ReadbackTally {
	std::atomic<uint64_t> count {0};
	std::atomic<uint64_t> ns {0};
	std::atomic<uint64_t> bytes {0};
	uint64_t              buffer_size = 0;
	uint64_t              example     = 0;
	uint64_t              write_size  = 0;
	uint64_t              age_ns      = 0;
	uint64_t              complete    = 0;
};

// Why a guest read was not served from a copy feedback slot: 0 no slot near, 1 a readback in flight,
// 2 out of the buffer or too large or under an image, 3 nothing GPU written, 4 not covered by slots,
// 5 slot of another buffer or unmapped, 6 the slot's tick is not complete, 7 mapping changed, 8 served.
std::array<uint64_t, 9> g_feedback_outcomes {};

using ReadbackKey = std::tuple<std::string, uint64_t, std::string, uint8_t, uint8_t>;
std::array<GpuWriteNote, 32768>      g_gpu_write_notes;
uint64_t                             g_gpu_write_note_next = 0;
std::map<ReadbackKey, ReadbackTally> g_readback_tallies;

void NoteGpuWriteForCensus(uint64_t vaddr, uint64_t size, uint8_t kind, uint64_t tick) {
	if (TableSource::tracking.load(std::memory_order_relaxed))
		TableSource::WriteRange(kind == 2 ? TableSource::Write::DeviceAddress : TableSource::Write::Binding,
		                        vaddr, size, tick, kind == 2 ? 0 : Common::HackNotice::CurrentShaderSlot());
	if (!Common::FrameCensus::Enabled() && !ExecReadTrace::Enabled()) {
		return;
	}
	const auto binding = ExecReadTrace::binding;
	g_gpu_write_notes[g_gpu_write_note_next++ % g_gpu_write_notes.size()] = {
	    vaddr, vaddr + size, binding.shader ? binding.shader : Common::HackNotice::CurrentShaderSlot(),
	    Common::FrameCensus::t_site, kind, tick, CensusNs(), ExecReadTrace::sequence, ExecReadTrace::compute_va,
	    ExecReadTrace::callback, binding.shader ? binding.slot : UINT32_MAX, binding.shader ? binding.pc : UINT32_MAX};
}

ReadbackTally* TallyReadback(const char* thread, uint64_t vaddr, uint64_t read_size, uint64_t buffer_address,
                             uint64_t buffer_size, bool is_write, uint64_t gpu_tick) {
	const auto   page_begin = vaddr & ~uint64_t {0xfff};
	const auto   page_end   = page_begin + 0x1000;
	GpuWriteNote found {};
	uint8_t      flags = is_write ? 1 : 0;
	const auto   notes = std::min<uint64_t>(g_gpu_write_note_next, g_gpu_write_notes.size());
	bool         seen  = false;
	for (uint64_t back = 1; back <= notes; back++) {
		const auto& note = g_gpu_write_notes[(g_gpu_write_note_next - back) % g_gpu_write_notes.size()];
		if (note.begin < page_end && page_begin < note.end) {
			found = note;
			seen  = true;
			break;
		}
	}
	if (!seen) {
		flags |= 4;
	} else if (!(found.begin <= vaddr && vaddr < found.end)) {
		flags |= 2;
	}
	auto& tally = g_readback_tallies[ReadbackKey {thread, found.shader, found.site, found.kind, flags}];
	tally.count.fetch_add(1, std::memory_order_relaxed);
	tally.bytes.fetch_add(read_size, std::memory_order_relaxed);
	tally.buffer_size = buffer_size;
	tally.example     = vaddr - buffer_address;
	tally.write_size  = found.end - found.begin;
	if (seen) {
		tally.age_ns += static_cast<uint64_t>(CensusNs() - found.time);
		tally.complete += found.tick <= gpu_tick ? 1 : 0;
	}
	return &tally;
}

void LogReadbackCensus() {
	std::vector<std::pair<const ReadbackKey*, ReadbackTally*>> rows;
	for (auto& [key, tally]: g_readback_tallies) {
		if (tally.count.load(std::memory_order_relaxed) != 0) rows.emplace_back(&key, &tally);
	}
	std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
		return a.second->ns.load(std::memory_order_relaxed) > b.second->ns.load(std::memory_order_relaxed);
	});
	size_t shown = 0;
	for (const auto& [key, tally]: rows) {
		const auto count = tally->count.exchange(0, std::memory_order_relaxed);
		const auto ns    = tally->ns.exchange(0, std::memory_order_relaxed);
		const auto bytes    = tally->bytes.exchange(0, std::memory_order_relaxed);
		const auto age      = std::exchange(tally->age_ns, 0);
		const auto complete = std::exchange(tally->complete, 0);
		if (shown++ >= 40) continue;
		const auto flags = std::get<4>(*key);
		std::fprintf(stderr,
		             "[readback-census] %-26s %s %6llu times %8.1f ms %8.1f KiB; written by %016llx in %s (%s, %.1f KiB)%s; "
		             "buffer %.1f KiB, last at +0x%llx; written %.2f ms before on average, GPU already done %llu times\n",
		             std::get<0>(*key).c_str(), (flags & 1) != 0 ? "write" : "read ", static_cast<unsigned long long>(count),
		             static_cast<double>(ns) / 1e6, static_cast<double>(bytes) / 1024.0,
		             static_cast<unsigned long long>(std::get<1>(*key)), std::get<2>(*key).c_str(),
		             std::get<3>(*key) == 1   ? "bound"
		             : std::get<3>(*key) == 2 ? "device address"
		             : std::get<3>(*key) == 3 ? "copy of CPU known bytes onto GPU written ones"
		             : std::get<3>(*key) == 4 ? "copy of GPU written bytes"
		                                      : "unknown",
		             static_cast<double>(tally->write_size) / 1024.0,
		             (flags & 4) != 0 ? ", no recent write found" : (flags & 2) != 0 ? ", other bytes of the page" : "",
		             static_cast<double>(tally->buffer_size) / 1024.0, static_cast<unsigned long long>(tally->example),
		             count != 0 ? static_cast<double>(age) / 1e6 / static_cast<double>(count) : 0.0,
		             static_cast<unsigned long long>(complete));
	}
	std::fprintf(stderr,
	             "[readback-census] copy feedback: %llu served; not served: %llu no slot near, %llu readback in flight, "
	             "%llu out of bounds, %llu nothing GPU written, %llu not covered, %llu other owner, %llu tick not "
	             "complete, %llu mapping changed\n",
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[8], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[0], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[1], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[2], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[3], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[4], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[5], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[6], 0)),
	             static_cast<unsigned long long>(std::exchange(g_feedback_outcomes[7], 0)));
}

bool AliasEnabled();
uint64_t AliasMaxSize();
bool AliasGpuWrites();
bool AliasGpuFills();
uint64_t AliasGpuWriteMax();
uint64_t AliasDmaCopyMax();
uint32_t AliasReadbackBuffersLevel();
bool AliasReadbackBuffers();
uint64_t AliasReadbackMaxSize();
uint64_t AliasEmuCooldownFrames();
bool FastHostReadbackEnabled();
}
static bool EagerReadbackOn();
static void LogEagerStats();
static void LogUploadSync();
static void LogGpuPeeks();
static bool GpuPeekOn();
namespace {

// Per-buffer traffic for KYTY_FRAME_CENSUS: which cached buffers are uploaded and read back
// over and over, and how large they are.
struct ChurnEntry {
	uint64_t size           = 0;
	uint64_t upload_bytes   = 0;
	uint64_t readback_bytes = 0;
	uint32_t uploads        = 0;
	uint32_t readbacks      = 0;
	uint32_t write_faults   = 0;
	uint32_t bound_writes   = 0;
	uint32_t address_writes = 0;
	uint32_t emulator       = 0;
	uint64_t bound_bytes    = 0;
	uint64_t emulator_bytes = 0;
};
std::mutex                                g_churn_mutex;
std::unordered_map<uint64_t, ChurnEntry> g_churn;
std::atomic<uint64_t>                     g_churn_reported {0};

void NoteChurnUpload(const Buffer& buffer, uint64_t bytes) {
	if (!Common::FrameCensus::Enabled()) {
		return;
	}
	std::lock_guard lock(g_churn_mutex);
	auto&           entry = g_churn[buffer.CpuAddress()];
	entry.size            = buffer.Size();
	entry.upload_bytes   += bytes;
	entry.uploads++;
}

// kind 0: bound for writing or a GPU copy, 1: device address write, 2: write by the execution thread
void NoteChurnWrite(const Buffer& buffer, uint64_t bytes, int kind) {
	if (!Common::FrameCensus::Enabled()) {
		return;
	}
	std::lock_guard lock(g_churn_mutex);
	auto&           entry = g_churn[buffer.CpuAddress()];
	entry.size            = buffer.Size();
	if (kind == 0) {
		entry.bound_writes++;
		entry.bound_bytes += bytes;
	} else if (kind == 1) {
		entry.address_writes++;
	} else {
		entry.emulator++;
		entry.emulator_bytes += bytes;
	}
}

void NoteChurnReadback(const Buffer& buffer, uint64_t bytes, bool is_write) {
	if (!Common::FrameCensus::Enabled()) {
		return;
	}
	std::lock_guard lock(g_churn_mutex);
	auto&           entry = g_churn[buffer.CpuAddress()];
	entry.size            = buffer.Size();
	entry.readback_bytes += bytes;
	entry.readbacks++;
	entry.write_faults += is_write ? 1 : 0;
}

struct WriteBlockStats {
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> blocks {0};
	std::atomic<uint64_t> pages {0};
	std::atomic<uint64_t> uploaded {0};
	std::atomic<uint64_t> command {0};
	std::atomic<uint64_t> segment {0};
	std::atomic<uint64_t> gpu {0};
	std::atomic<uint64_t> image {0};
	std::atomic<uint64_t> buffer {0};
	std::atomic<uint64_t> other {0};
	std::atomic<int64_t>  last_line {0};
};

WriteBlockStats g_write_block_stats;

struct ReadbackReplay {
	bool     allowed   = false;
	bool     published = false;
	uint64_t begin     = 0;
	uint64_t end       = 0;
};

thread_local ReadbackReplay g_readback_replay;

int64_t SteadyNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}


}

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		Common::WriteJournal::CheckDestination(Common::WriteJournal::Bits(static_cast<VkBuffer>(buffer.Handle())), 2,
		                                       destination_offset, chunk);
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	if constexpr (!insert) InvalidateCopyFeedback(buffer.CpuAddress(), buffer.Size());
	if (buffer.IsHostMemory()) {
		m_memory_tracker.SetShared(buffer.CpuAddress(), buffer.Size(), insert);
	}
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	{
		const auto epoch = m_registration_epoch.load(std::memory_order_relaxed) + 1;
		if (m_registration_spans.size() < 64) {
			m_registration_spans.push_back({buffer.CpuAddress(), buffer.Size()});
		} else {
			m_registration_spans_lost = true;
		}
		for (auto region = buffer.CpuAddress() / TRACKER_REGION_SIZE,
		          last   = (buffer.CpuAddress() + buffer.Size() - 1) / TRACKER_REGION_SIZE;
		     region <= last && region < TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE; ++region) {
			m_region_registrations[region].store(epoch, std::memory_order_release);
			BdaDirtyRegions::Mark(region);
		}
		m_registration_epoch.store(epoch, std::memory_order_release);
	}
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		if (buffer.IsHostMemory()) {
			m_alias_live++;
			m_alias_live_bytes += buffer.Size();
			UpdateAliasGranules(buffer.CpuAddress(), buffer.Size(), 1);
		}
		m_register_epoch++;
		BdaSubmissionSync::NoteRegistered(buffer.CpuAddress(), buffer.Size());
		m_buffer_set_epoch++;
		if (!buffer.IsHostMemory()) {
			NoteBufferRegions(buffer, true);
		}
		m_total_used_memory += buffer.Size();
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		if (buffer.IsHostMemory()) {
			m_alias_live--;
			m_alias_live_bytes -= buffer.Size();
			UpdateAliasGranules(buffer.CpuAddress(), buffer.Size(), -1);
		}
		m_buffer_set_epoch++;
		if (!buffer.IsHostMemory()) {
			NoteBufferRegions(buffer, false);
		}
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

bool BufferCache::TouchLiveBuffer(BufferId id, vk::Buffer handle, uint64_t vaddr, uint64_t size) {
	auto* buffer = GetBufferIfLive(id);
	if (buffer == nullptr || buffer->Handle() != handle || !buffer->IsInBounds(vaddr, size)) {
		return false;
	}
	TouchBuffer(*buffer);
	return true;
}

void BufferCache::EnsureBufferContents(uint64_t vaddr, uint64_t size) {
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
}

bool BufferCache::HasResidentDispatchRange(uint64_t address, uint64_t size) {
	DrainSelfReleasedHostRanges();
	if (!GuestRange{address, size}.Valid() || !m_resources || !m_resources->IsMapped(address, size) ||
	    !LibKernel::Memory::IsFullyMapped(address, size) || m_device_address_pending) return false;
	const auto* owner = GetBufferIfLive(RegisteredBuffer(address, size));
	if (!owner || owner->IsHostMemory()) return false;
	const auto first = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	return !m_memory_tracker.AnyDeviceAddressNoted(first, end - first) &&
	       !InFlightReadbackTick(first, end) && !HasActiveReadbackTicket(first, end - first) &&
	       !m_scheduler.HasPendingGuestOperations(address, size) &&
	       !m_texture_cache.HasPendingGuestReadback(address, size) && !m_texture_cache.HasGpuWrittenImages(address, size);
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	DrainSelfReleasedHostRanges();
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] {
			WaitReadbackQueueCopies(m_slot_buffers[id].Handle());
			m_slot_buffers.erase(id);
		});
	} else {
		m_slot_buffers.erase(id);
	}
}

void BufferCache::CollectDownloadCopies(const Buffer& buffer, uint64_t vaddr, uint64_t size,
                                        std::vector<vk::BufferCopy>& copies,
                                        uint64_t&                    total_size) {
	DrainSelfReleasedHostRanges();
	const auto buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    if (m_gpu_modified_ranges.Subtract(address, bytes)) {
			    NoteGpuModifiedChange(address, bytes, false);
		    }
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (!copies.empty()) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	}
}

namespace {
// Each paired read takes its reference in the same command stream, before the
// normal submission wait. Reserve separate samples for the ownership window.
std::atomic<uint64_t> private_reads {}, private_bytes {}, private_regions {}, private_mismatches {};
bool PairPrivateRead(uint64_t capacity, size_t bytes) {
	static const bool on = [] {
		const auto* value = std::getenv("KYTY_PRIVATE_MAPPED_VERIFY");
		return value && std::strcmp(value, "1") == 0;
	}();
	if (!on) return false;
	static thread_local unsigned samples[2][3][2] {};
	auto& count = samples[TableSource::in_readback][capacity == 16384 ? 0 : capacity == 65536 ? 1 : 2][bytes == 8];
	if (count == 8) return false;
	++count;
	return true;
}

StreamBuffer::Download RecordGraphicsDownload(CommandScheduler& scheduler, StreamBuffer& staging, const Buffer& buffer,
                                            std::vector<vk::BufferCopy>& copies, uint64_t total_size) {
	auto download = staging.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = scheduler.Current();
	scheduler.Context().GetRenderExecutor().InvalidateRenderTargetMemo();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	return download;
}

void PublishWaitedRange(uint64_t address, const uint8_t* data, uint64_t bytes, uint64_t tick, const char* path) {
	if (TableSource::in_readback) TableSource::WaitedCopy(address, data, bytes, tick, path);
	Libs::LibKernel::Memory::WriteBacking(address, data, bytes);
}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	CollectDownloadCopies(buffer, vaddr, size, copies, total_size);
	if constexpr (!async) {
		if (auto* sample = ExecReadTrace::Sample::current) {
			sample->copy_bytes = total_size;
			sample->host = buffer.IsHostMemory();
			sample->path = copies.empty() ? "empty" : sample->host ? "host" : "transfer";
		}
	}
	if (copies.empty()) {
		return false;
	}
	if (buffer.IsHostMemory()) {
		// The GPU wrote guest memory itself: there is nothing to bring back, only its writes recorded so far
		// to wait for.
		uint64_t first = UINT64_MAX;
		uint64_t last  = 0;
		for (const auto& copy: copies) {
			first = std::min(first, buffer_address + copy.srcOffset);
			last  = std::max(last, buffer_address + copy.srcOffset + copy.size);
		}
		if constexpr (async) {
			m_scheduler.DeferPriorityOperation([] {}, first, last - first);
		} else {
			const auto tick = m_scheduler.CurrentTick();
			if (auto* sample = ExecReadTrace::Sample::current) sample->wait_tick = tick;
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
			if (TableSource::in_readback)
				for (const auto& copy: copies) TableSource::MarkLoadWait(buffer_address + copy.srcOffset, copy.size, tick);
		}
		return true;
	}

	size_t mapped_bytes = 0;
	bool paired = false;
	if constexpr (!async) {
		if (buffer.HasPrivateReadbackMapping() && GuestGpu::IsGpuThread() && m_scheduler.Active() &&
		    !buffer.is_deleted && !private_mismatches.load(std::memory_order_relaxed)) {
			mapped_bytes = PrivateReadback::SnapshotSize(buffer.Size(), copies);
			if (mapped_bytes) paired = PairPrivateRead(buffer.Size(), mapped_bytes);
		}
		if (!mapped_bytes && DownloadOnReadbackQueue(buffer, copies, total_size)) {
			if (auto* sample = ExecReadTrace::Sample::current) sample->path = "transfer-queue";
			return true;
		}
	}
	StreamBuffer::Download download {};
	if (!mapped_bytes || paired) download = RecordGraphicsDownload(m_scheduler, m_download_buffer, buffer, copies, total_size);
	uint64_t written_begin = UINT64_MAX;
	uint64_t written_end   = 0;
	for (const auto& copy: copies) {
		written_begin = std::min(written_begin, buffer_address + copy.srcOffset);
		written_end   = std::max(written_end, buffer_address + copy.srcOffset + copy.size);
	}
	auto deps    = CollectOverlappingTickets(Common::AlignDown(written_begin, TRACKER_PAGE_SIZE),
	                                         Common::AlignUp(written_end, TRACKER_PAGE_SIZE));
	auto wait_predecessors = [deps = std::move(deps)] {
		for (const auto& dep: deps) {
			dep->WaitForState(ReadbackTicket::Published);
			g_readback_stats.predecessor_waits.fetch_add(1, std::memory_order_relaxed);
		}
	};
	if constexpr (!async) {
		if (mapped_bytes) {
			auto& command = m_scheduler.Current();
			m_scheduler.Context().GetRenderExecutor().InvalidateRenderTargetMemo();
			command.EndRendering();
			const uint64_t offset = written_begin - buffer_address;
			const uint64_t extent = written_end - written_begin;
			const auto visible = PrivateReadback::HostBarrier(buffer.Handle(), offset, extent);
			command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eHost,
			                                 {}, 0, nullptr, 1, &visible, 0, nullptr);
			const auto tick = m_scheduler.CurrentTick();
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
			wait_predecessors();
			// Only the recording executor reaches here. Take the entire exact
			// snapshot before any publication or subsequent guest GPU command.
			std::array<uint8_t, 64> local;
			std::unique_ptr<uint8_t[]> large;
			if (mapped_bytes > local.size()) large = std::make_unique_for_overwrite<uint8_t[]>(mapped_bytes);
			const std::span snapshot {large ? large.get() : local.data(), mapped_bytes};
			PrivateReadback::Gather(buffer.WaitedPrivateBytes(offset, offset + extent), copies, snapshot);
			bool match = true;
			if (paired) {
				download.buffer->Invalidate(download.offset, total_size);
				size_t at = 0;
				for (const auto& copy : copies) {
					const auto* reference = download.mapped + (copy.dstOffset - download.offset);
					if (std::memcmp(reference, snapshot.data() + at, copy.size) != 0) match = false;
					at += copy.size;
				}
				if (!match) private_mismatches.fetch_add(1, std::memory_order_relaxed);
				std::fprintf(stderr, "[private-mapped] parity seq=%" PRIu64 " tick=%" PRIu64 " base=0x%" PRIx64
				             " size=%" PRIu64 " offset=%" PRIu64 " extent=%" PRIu64 " regions=%zu bytes=%zu match=%u\n",
				             ExecReadTrace::sequence ? ExecReadTrace::sequence : TableSource::operation,
				             tick, buffer_address, buffer.Size(), offset, extent,
				             copies.size(), mapped_bytes, unsigned(match));
			}
			const char* path = match ? "private-mapped" : "sync-staging";
			const char* publication = paired && match ? "private-mapped-verified" : path;
			if (auto* sample = ExecReadTrace::Sample::current) {
				sample->path = path;
				sample->copy_bytes = mapped_bytes;
				sample->wait_tick = tick;
			}
			size_t at = 0;
			for (const auto& copy : copies) {
				const auto* bytes = match ? snapshot.data() + at : download.mapped + (copy.dstOffset - download.offset);
				PublishWaitedRange(buffer_address + copy.srcOffset, bytes, copy.size, tick, publication);
				at += copy.size;
			}
			if (match) {
				private_bytes.fetch_add(mapped_bytes, std::memory_order_relaxed);
				private_regions.fetch_add(copies.size(), std::memory_order_relaxed);
				if (!private_reads.fetch_add(1, std::memory_order_relaxed)) {
					std::fprintf(stderr, "[private-mapped] first tick=%" PRIu64 " size=%" PRIu64 " bytes=%zu\n",
					             tick, buffer.Size(), mapped_bytes);
				}
			}
			return true;
		}
	}
	auto publish = [total_size, buffer_address, copies = std::move(copies), download = std::move(download),
	                wait_predecessors = std::move(wait_predecessors)](uint64_t waited_tick = 0) {
		wait_predecessors();
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			const auto* bytes = download.mapped + (copy.dstOffset - download.offset);
			if constexpr (async) Libs::LibKernel::Memory::WriteBacking(buffer_address + copy.srcOffset, bytes, copy.size);
			else PublishWaitedRange(buffer_address + copy.srcOffset, bytes, copy.size, waited_tick, "sync-staging");
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish), written_begin,
		                                   written_end - written_begin);
	} else {
		const auto tick = m_scheduler.CurrentTick();
		if (auto* sample = ExecReadTrace::Sample::current) {
			sample->path = "graphics-copy";
			sample->wait_tick = tick;
		}
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish(tick);
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache, RenderContext* resources)
    : m_graphics(graphics), m_scheduler(scheduler), m_resources(resources),
      m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, BdaTableMemory(), 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	buffer_index_lifetime.fetch_add(1,std::memory_order_acq_rel);
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	GetBuffer(null_id).Fill(0, 16, 0);
	m_scheduler.SetSubmitHook(
	    [](void* self, CommandBuffer& command) {
		    auto* cache = static_cast<BufferCache*>(self);
		    cache->CommitWriteTicksOnSubmit();
		    cache->RecordEagerCopies();
		    cache->RecordMirrorCopies(command);
	    },
	    this);
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	UpdateGcThresholds(m_graphics.GetTotalMemoryBudget());
}

void BufferCache::UpdateGcThresholds(uint64_t live_budget) noexcept {
	if (live_budget == 0) {
		return;
	}
	constexpr uint64_t MiB                  = 1024ull * 1024;
	constexpr uint64_t CriticalFreeHeadroom = 2496 * MiB;
	constexpr uint64_t TriggerFreeHeadroom  = 4480 * MiB;
	m_critical_gc_memory = live_budget > CriticalFreeHeadroom + 2048 * MiB
	                           ? live_budget - CriticalFreeHeadroom
	                           : std::max<uint64_t>(live_budget * 3 / 4, 2048 * MiB);
	m_trigger_gc_memory  = live_budget > TriggerFreeHeadroom + 1024 * MiB
	                           ? live_budget - TriggerFreeHeadroom
	                           : std::max<uint64_t>(m_critical_gc_memory * 2 / 3, 1024 * MiB);
	if (m_trigger_gc_memory >= m_critical_gc_memory) {
		m_trigger_gc_memory = m_critical_gc_memory * 2 / 3;
	}
}

BufferCache::~BufferCache() {
	if (InstanceCountMirrorEnabled()) LogInstanceCountSummary(true);
	WaitAllActiveReadbackTickets();
	if (m_instance_count.boundary) {
		m_scheduler.GetMasterSemaphore().Wait(m_instance_count.tick);
		m_graphics.device.destroySemaphore(m_instance_count.boundary);
	}
	m_scheduler.SetSubmitHook(nullptr, nullptr);
	if (m_scatter_pipeline) {
		m_graphics.device.destroyPipeline(m_scatter_pipeline);
	}
	if (m_scatter_layout) {
		m_graphics.device.destroyPipelineLayout(m_scatter_layout);
	}
	if (m_guard_pipeline) {
		m_graphics.device.destroyPipeline(m_guard_pipeline);
	}
	if (m_guard_layout) {
		m_graphics.device.destroyPipelineLayout(m_guard_layout);
	}
	if (m_readback.pool) {
		m_graphics.device.destroyFence(m_readback.fence);
		m_graphics.device.destroyCommandPool(m_readback.pool);
	}
	for (auto& slot: m_readback_slots) {
		if (slot.queue.pool) {
			(void)m_graphics.device.waitForFences(1, &slot.queue.fence, VK_TRUE, UINT64_MAX);
			m_graphics.device.destroyFence(slot.queue.fence);
			m_graphics.device.destroyCommandPool(slot.queue.pool);
		}
	}
	DrainSelfReleasedHostRanges();
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size, bool guest_fault) {
	if (TableSource::tracking.load(std::memory_order_relaxed))
		TableSource::WriteRange(TableSource::Write::CpuInvalidation, vaddr, size);
	for (;;) {
		bool gpu_modified = false;
		m_memory_tracker.InvalidateRegion(vaddr, size, [&gpu_modified] { gpu_modified = true; });
		if (!gpu_modified) {
			return;
		}
		ReadMemory(vaddr, size, true, guest_fault);
	}
}

void BufferCache::InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid memory-invalidation range\n");
	}
	bool requested = false;
	m_memory_tracker.InvalidateRegion(vaddr, size, [&] {
		if (std::exchange(requested, true)) return;
		if (GuestGpu::IsGpuThread()) {
			DiscardGpuWrites(vaddr, size);
			return;
		}
		m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size] { DiscardGpuWrites(vaddr, size); });
	});
}

void BufferCache::DiscardGpuWrites(uint64_t vaddr, uint64_t size) {
	DrainSelfReleasedHostRanges();
	const auto end   = vaddr + size;
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	if (!IsRegionRegistered(vaddr, size)) {
		return;
	}
	WaitActiveReadbackTickets(first, last - first);
	if (const auto inflight = InFlightReadbackTick(first, last); inflight != 0) {
		m_scheduler.Wait(inflight);
		m_scheduler.WaitPriorityOperations(inflight);
		std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) { return readback.tick <= inflight; });
	}
	for (const auto& [begin, stop]: {std::pair {first, vaddr}, std::pair {end, last}}) {
		if (begin >= stop || !m_gpu_modified_ranges.Intersects(begin, stop - begin)) continue;
		auto& buffer = m_slot_buffers[FindBuffer(Common::AlignDown(begin, TRACKER_PAGE_SIZE), TRACKER_PAGE_SIZE)];
		(void)DownloadBufferMemory<false>(buffer, begin, stop - begin);
	}
	if (m_gpu_modified_ranges.Subtract(first, last - first)) {
		NoteGpuModifiedChange(first, last - first, false);
	}
	ForgetColorMetadataChecks(first, last - first);
	UnmarkGpuModified(first, last - first);
	m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
}

void BufferCache::InvalidateUnlessGpuModified(uint64_t vaddr, uint64_t size) noexcept {
	if (GuestRange {vaddr, size}.Valid()) {
		m_memory_tracker.InvalidateRegion(vaddr, size, [] {});
	}
}

static bool WriteFaultBlocks() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_WRITE_FAULT_BLOCKS");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

BufferCache::WriteFaultOwner BufferCache::InvalidateFaultedPage(uint64_t vaddr) {
	static constexpr uint64_t FaultBlockSize = CommandBlocks::BlockSize;
	static_assert(TRACKER_REGION_SIZE % FaultBlockSize == 0);
	const auto page  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	if (TableSource::tracking.load(std::memory_order_relaxed))
		TableSource::WriteRange(TableSource::Write::CpuInvalidation, page, TRACKER_PAGE_SIZE, vaddr);
	auto       owner = WriteFaultOwner::Other;
	if (GuestGpu::IsGpuThread() || GuestGpu::IsCommandProcessorThread() ||
	    !GuestRange {Common::AlignDown(page, FaultBlockSize), FaultBlockSize}.Valid()) {
		m_memory_tracker.NoteGuestWriteFault(page);
	} else {
		const bool command = m_memory_tracker.IsCommandBlock(page);
		const bool segment = !command && m_memory_tracker.IsSegmentBlock(page);
		const auto probe   = m_memory_tracker.OpenWriteBlock(page, FaultBlockSize, (command || segment) && WriteFaultBlocks());
		owner              = command       ? WriteFaultOwner::CommandBuffer
		                     : segment       ? WriteFaultOwner::CommandSegment
		                     : probe.gpu     ? WriteFaultOwner::GpuNeighbor
		                     : probe.tracked ? WriteFaultOwner::Buffer
		                                     : WriteFaultOwner::Other;
		if (probe.opened != 0) {
			auto& stats = g_write_block_stats;
			stats.blocks.fetch_add(1, std::memory_order_relaxed);
			stats.pages.fetch_add(probe.opened, std::memory_order_relaxed);
		}
		if (probe.handled) {
			return owner;
		}
		if (probe.gpu_dirty) {
			InvalidateMemory(vaddr, 1, true);
			return owner;
		}
	}
	const auto end  = Common::AlignDown(page, FaultBlockSize) + FaultBlockSize;
	if (page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE}.Valid() &&
	    m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE)) {
		uint64_t run_end = page;
		if (GuestRange {page, end - page}.Valid() && !m_memory_tracker.IsRegionGpuModified(page, end - page)) {
			run_end = end;
		} else {
			while (run_end < end && GuestRange {run_end, TRACKER_PAGE_SIZE}.Valid() &&
			       !m_memory_tracker.IsRegionGpuModified(run_end, TRACKER_PAGE_SIZE)) {
				run_end += TRACKER_PAGE_SIZE;
			}
		}
		if (run_end > page) {
			InvalidateMemory(page, run_end - page, true);
			return owner;
		}
	}
	InvalidateMemory(vaddr, 1, true);
	return owner;
}

void BufferCache::CountWriteFault(WriteFaultOwner owner, bool image) {
	auto& stats = g_write_block_stats;
	stats.faults.fetch_add(1, std::memory_order_relaxed);
	auto& counter = owner == WriteFaultOwner::CommandBuffer    ? stats.command
	                : owner == WriteFaultOwner::CommandSegment ? stats.segment
	                : owner == WriteFaultOwner::GpuNeighbor    ? stats.gpu
	                : image                                 ? stats.image
	                : owner == WriteFaultOwner::Buffer      ? stats.buffer
	                                                        : stats.other;
	counter.fetch_add(1, std::memory_order_relaxed);
}

// KYTY_ASSUME_STABLE_GPU_BYTES=1: a short run of bytes the GPU writes and the execution thread then
// compares with what it read last time (a buffer descriptor a compute shader rewrites every frame) costs
// a wait for the GPU on every comparison. Once the same bytes have come back many times in a row the
// comparison is answered from that value, and a copy made without waiting checks it afterwards; a
// check that finds a change makes the following comparisons wait again.
static bool GpuPeekOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_ASSUME_STABLE_GPU_BYTES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

struct GpuPeekStats {
	std::atomic<uint64_t> assumed {0};
	std::atomic<uint64_t> waited {0};
	std::atomic<uint64_t> waited_changed {0};
	std::atomic<uint64_t> checked {0};
	std::atomic<uint64_t> checked_changed {0};
	std::atomic<int64_t>  last_line {0};
};
static GpuPeekStats g_gpu_peek_stats;

// Census: the value a waited read finds, by the place of the read among the reads of that address in a frame.
struct PeekOrder {
	uint64_t frame = 0;
	uint32_t next  = 0;
	struct Place {
		uint32_t value   = 0;
		uint64_t reads   = 0;
		uint64_t changes = 0;
	};
	std::array<Place, 4> places {};
};
static std::unordered_map<uint64_t, PeekOrder> g_peek_orders;

static void NotePeekOrder(uint64_t address, const void* bytes, uint32_t size, uint64_t frame) {
	if (!Common::FrameCensus::Enabled() || size > 4) return;
	auto& order = g_peek_orders[address];
	if (order.frame != frame) {
		order.frame = frame;
		order.next  = 0;
	}
	if (order.next >= order.places.size()) return;
	auto&    place = order.places[order.next++];
	uint32_t value = 0;
	std::memcpy(&value, bytes, size);
	if (place.reads != 0 && place.value != value) place.changes++;
	place.value = value;
	place.reads++;
}

static void LogPeekOrders() {
	for (auto& [address, order]: g_peek_orders) {
		if (order.places[0].reads < 100) continue;
		std::fprintf(stderr, "[gpu-peek-order] 0x%011llx:", static_cast<unsigned long long>(address));
		for (size_t index = 0; index < order.places.size(); index++) {
			auto& place = order.places[index];
			if (place.reads == 0) continue;
			std::fprintf(stderr, " read %zu of a frame: value %08x, %llu reads, %llu changes;", index + 1, place.value,
			             static_cast<unsigned long long>(place.reads), static_cast<unsigned long long>(place.changes));
			place.reads   = 1;
			place.changes = 0;
		}
		std::fprintf(stderr, "\n");
	}
}

namespace {
void LogOrderedPeeks();
bool OrderedPeekOn();
}
static void LogGpuPeeks() {
	if (!GpuPeekOn()) return;
	auto&      stats = g_gpu_peek_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
	const auto assumed         = stats.assumed.exchange(0, std::memory_order_relaxed);
	const auto waited          = stats.waited.exchange(0, std::memory_order_relaxed);
	const auto waited_changed  = stats.waited_changed.exchange(0, std::memory_order_relaxed);
	const auto checked         = stats.checked.exchange(0, std::memory_order_relaxed);
	const auto checked_changed = stats.checked_changed.exchange(0, std::memory_order_relaxed);
	if (assumed + waited + checked == 0) return;
	LogPeekOrders();
	LogOrderedPeeks();
	std::fprintf(stderr,
	             "[kyty-gpu-peek] summary of the last %.0f s: %llu validations of GPU written bytes answered from the value "
	             "the GPU wrote the times before, %llu read from the GPU with a wait (%llu of those found a change); %llu of "
	             "the assumed values checked against a copy made without waiting, %llu of the checks found a change\n",
	             static_cast<double>(now - last) / 1e9, static_cast<unsigned long long>(assumed),
	             static_cast<unsigned long long>(waited), static_cast<unsigned long long>(waited_changed),
	             static_cast<unsigned long long>(checked), static_cast<unsigned long long>(checked_changed));
}

// One history per address and value: two consumers that read the same bytes at different points of a
// frame each expect their own value, and each value is steady from frame to frame.
BufferCache::GpuPeek* BufferCache::FindGpuPeek(uint64_t address, uint32_t size, const void* bytes, bool create) {
	GpuPeek* oldest = nullptr;
	for (auto& peek: m_gpu_peeks) {
		if (peek.address == address && peek.size == size && std::memcmp(peek.bytes.data(), bytes, size) == 0) {
			peek.used = ++m_gpu_peek_uses;
			return &peek;
		}
		if (!peek.pending && (oldest == nullptr || peek.used < oldest->used)) oldest = &peek;
	}
	if (!create) return nullptr;
	if (m_gpu_peeks.size() < MaxGpuPeeks) {
		m_gpu_peeks.reserve(MaxGpuPeeks);
		oldest = &m_gpu_peeks.emplace_back();
	}
	if (oldest == nullptr) return nullptr;
	*oldest = GpuPeek {.address = address, .used = ++m_gpu_peek_uses, .size = size};
	std::memcpy(oldest->bytes.data(), bytes, size);
	return oldest;
}

bool BufferCache::ObserveGpuPeek(GpuPeek& peek, const void* bytes) {
	if (std::memcmp(peek.bytes.data(), bytes, peek.size) == 0) {
		peek.confirmed++;
		return true;
	}
	std::memcpy(peek.bytes.data(), bytes, peek.size);
	peek.confirmed = 0;
	peek.failures  = std::min<uint32_t>(peek.failures + 1, 8);
	return false;
}

void BufferCache::NoteGpuBytesRead(uint64_t address, const void* bytes, uint32_t size) {
	if (!GpuPeekOn() || size == 0 || size > 32 || !GuestGpu::IsGpuThread()) return;
	// Only a read that had to wait for the GPU gets a history: the mirrored read of these bytes just
	// waited for its tick, or the execution thread just faulted on their page.
	const bool blocked = m_gpu_peek_blocked_address == address ||
	                     m_gpu_peek_blocked_page == (address & ~uint64_t {TRACKER_PAGE_SIZE - 1});
	m_gpu_peek_blocked_address = 0;
	m_gpu_peek_blocked_page    = 0;
	if (!blocked) return;
	NotePeekOrder(address, bytes, size, m_gc_tick);
	if (OrderedPeekOn()) {
		LearnOrderedPeek(address, bytes, size);
	}
	std::array<uint8_t, 32> seen {};
	std::memcpy(seen.data(), bytes, size);
	std::lock_guard lock(m_gpu_peek_mutex);
	g_gpu_peek_stats.waited.fetch_add(1, std::memory_order_relaxed);
	if (auto* peek = FindGpuPeek(address, size, seen.data(), false); peek != nullptr) {
		peek->confirmed++;
		peek->noted++;
		peek->shader = Common::HackNotice::CurrentShaderSlot();
	} else {
		g_gpu_peek_stats.waited_changed.fetch_add(1, std::memory_order_relaxed);
		if (auto* fresh = FindGpuPeek(address, size, seen.data(), true); fresh != nullptr) {
			fresh->noted++;
			fresh->shader = Common::HackNotice::CurrentShaderSlot();
		}
	}
}

// Ordered prediction of GPU written bytes (KYTY_GPU_PEEK_ORDERED=1).
//
// Before the execution thread uses a dispatch that was resolved ahead of time it reads a few bytes the GPU
// wrote a moment ago, and waits for the GPU to get there.  In Saros that is one word, written twice a
// frame, and what it holds depends only on which of the frame's writes came last: after the first it is
// one value, after the second another, the same every frame.  So the value is kept per address and per
// number of GPU writes to it so far in the frame.  Once a place has shown the same value often enough, a
// read is answered from it at once, and a copy of the real bytes, taken at the same point of the command
// stream, is compared when the GPU has made it.  A wrong answer means one dispatch was prepared from a
// stale word; the place then has to prove itself again with real reads, and an address that is wrong
// repeatedly is left alone for a while.  All of this is under m_gpu_peek_mutex.
namespace {
// KYTY_GPU_PEEK_ORDERED=1 is the first form: any watched value is answered from its history after eight
// equal reads, pointers and descriptors included.  About a third of the runs made with it logged a wrong
// answer or two, at transitions.  KYTY_GPU_PEEK_ORDERED=2 is the careful form:
//   - a value is answered from what guest memory holds now when eight waited reads in a row found the GPU's
//     bytes equal to what guest memory held before them: the GPU does not change those bytes although they
//     lie in a range it has bound for writing.  A pointer the guest changes is then followed at once, where
//     the first form would answer the old one;
//   - a value is answered from the order of writes only when it is a small number (a flag or a count below
//     256) that the GPU was last seen to change and that has been the same at its place 32 times in a row;
//   - anything else is read with a wait, as without the switch;
//   - one wrong answer bars the address for a minute, a second one for good.
constexpr uint32_t OrderedConfirmations = 8;
constexpr uint32_t OrderedFromMemory    = 8;
constexpr uint32_t OrderedCareful       = 32;
constexpr uint32_t OrderedPlaces        = 8;
constexpr size_t   OrderedMaxEntries    = 64;

struct OrderedPeek {
	uint64_t address      = 0;
	uint32_t size         = 0;
	uint64_t frame        = 0;
	uint32_t writes       = 0; // GPU writes over the bytes so far in this frame
	uint64_t write_seq    = 0; // GPU writes over the bytes since it is watched
	uint64_t checked_seq  = UINT64_MAX;
	uint64_t barred_until = 0;
	uint32_t misses       = 0;
	uint64_t last_miss    = 0; // frame of the last wrong answer
	uint64_t id           = 0; // changes when the slot is given to other bytes
	uint64_t last_use     = 0;
	uint64_t epochs       = 0; // frames with GPU writes over the bytes since it is watched
	uint64_t epoch_frame  = UINT64_MAX;
	// A word the GPU counts up by one, such as a frame number: see CounterAnswer.
	struct Counter {
		bool                    known = false;
		uint32_t                value = 0;
		std::array<uint64_t, 2> clock {}; // GPU writes and frames with writes when the value was last known
		std::array<uint64_t, 2> step {};  // how far each clock goes per count
		std::array<uint32_t, 2> good {};  // equal steps in a row
		uint64_t                answered  = 0;
		uint32_t                misses    = 0;
		uint64_t                last_miss = 0;
	} counter;
	struct Place {
		std::array<uint8_t, 32> value {};
		uint32_t                confirmed = 0;
		uint32_t                cpu_same  = 0;     // waited reads in a row that found the GPU's bytes equal to guest memory
		bool                    gpu_wrote = false; // the last waited read found bytes guest memory did not hold
		uint64_t                answered  = 0;
		uint64_t                waited    = 0;
	};
	std::array<Place, OrderedPlaces> places {};
};

std::vector<OrderedPeek> g_ordered;

struct OrderedStats {
	uint64_t answered = 0;
	uint64_t learned  = 0;
	uint64_t checked  = 0;
	uint64_t wrong    = 0;
} g_ordered_stats;

int OrderedPeekMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_GPU_PEEK_ORDERED");
		return value != nullptr && (value[0] == '1' || value[0] == '2') ? value[0] - '0' : 0;
	}();
	return mode;
}

bool OrderedPeekOn() {
	return OrderedPeekMode() != 0;
}

bool OrderedSmall(const uint8_t* value, uint32_t size) {
	if (size > 4) {
		return false;
	}
	uint32_t word = 0;
	std::memcpy(&word, value, size);
	return word < 256;
}

OrderedPeek* FindOrdered(uint64_t address, uint32_t size) {
	for (auto& entry: g_ordered) {
		if (entry.address == address && entry.size == size) {
			return &entry;
		}
	}
	return nullptr;
}

// The watched value a read lies inside: the resolver also loads single words of the pointers and
// descriptors the validation reads whole.
OrderedPeek* FindOrderedCovering(uint64_t address, uint32_t size) {
	OrderedPeek* covering = nullptr;
	for (auto& entry: g_ordered) {
		if (entry.address == address && entry.size == size) {
			return &entry;
		}
		if (entry.address <= address && address + size <= entry.address + entry.size) {
			covering = &entry;
		}
	}
	return covering;
}

uint64_t g_ordered_ids = 0;

// The execution thread has to know a frame number the GPU counts up (Saros on Epic: 0x1040655d24, once a frame) before it can
// use a dispatch that was resolved ahead, and waited 16 ms for it, once per frame.  The word goes up by one for a fixed number
// of GPU writes over it, or of frames with such writes.  Once that held for CounterConfirmations waits in a row the value is
// counted along.  The answer is checked like every other one: on the GPU before the dispatch, and by a copy afterwards.
// KYTY_GPU_PEEK_COUNTERS=0 turns it off.  Under m_gpu_peek_mutex.
constexpr uint32_t CounterConfirmations = 16;

bool CounterPeekOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_GPU_PEEK_COUNTERS");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

std::optional<uint32_t> CounterAnswer(OrderedPeek& entry) {
	auto& counter = entry.counter;
	if (!counter.known || !CounterPeekOn()) {
		return std::nullopt;
	}
	const std::array<uint64_t, 2> clock {entry.write_seq, entry.epochs};
	std::optional<uint32_t>       answer;
	for (size_t i = 0; i < clock.size(); i++) {
		if (counter.good[i] < CounterConfirmations) {
			continue;
		}
		const auto passed = clock[i] - counter.clock[i];
		const auto value  = counter.value + static_cast<uint32_t>(passed / counter.step[i]);
		if (passed % counter.step[i] != 0 || (answer.has_value() && *answer != value)) {
			return std::nullopt;
		}
		answer = value;
	}
	if (answer.has_value()) {
		if (*answer != counter.value) {
			counter.clock = clock;
		}
		counter.value = *answer;
		counter.answered++;
	}
	return answer;
}

OrderedPeek::Place& OrderedPlace(OrderedPeek& entry, uint64_t frame) {
	if (entry.frame != frame) {
		entry.frame  = frame;
		entry.writes = 0;
	}
	return entry.places[std::min<uint32_t>(entry.writes, OrderedPlaces - 1)];
}

void LogOrderedPeeks() {
	if (!OrderedPeekOn()) {
		return;
	}
	const auto stats = std::exchange(g_ordered_stats, {});
	std::fprintf(stderr,
	             "[gpu-peek-ordered] %llu reads answered from the order of writes, %llu read from the GPU with a wait; %llu "
	             "answers checked against the GPU, %llu were wrong; %zu addresses watched\n",
	             static_cast<unsigned long long>(stats.answered), static_cast<unsigned long long>(stats.learned),
	             static_cast<unsigned long long>(stats.checked), static_cast<unsigned long long>(stats.wrong), g_ordered.size());
	for (auto& entry: g_ordered) {
		std::fprintf(stderr, "[gpu-peek-ordered]   0x%011llx +%u:", static_cast<unsigned long long>(entry.address), entry.size);
		for (size_t index = 0; index < entry.places.size(); index++) {
			auto& place = entry.places[index];
			if (place.answered + place.waited == 0) continue;
			uint32_t word = 0;
			std::memcpy(&word, place.value.data(), std::min<uint32_t>(entry.size, 4));
			std::fprintf(stderr, " after write %zu: %08x, %u in a row, %u as guest memory, %llu answered, %llu waited;", index, word,
			             place.confirmed, place.cpu_same, static_cast<unsigned long long>(place.answered),
			             static_cast<unsigned long long>(place.waited));
			place.answered = 0;
			place.waited   = 0;
		}
		std::fprintf(stderr, "\n");
	}
}
}

static std::array<std::atomic<uint64_t>, 64> g_ordered_bloom {};

static uint32_t OrderedBloomBit(uint64_t block) noexcept {
	return static_cast<uint32_t>((block * 0x9e3779b97f4a7c15ull) >> 52u);
}

bool BufferCache::IsOrderedPeekCpuSame(uint64_t vaddr, uint64_t size) const noexcept {
	if (size == 0 || OrderedPeekMode() != 2 || !PredictionGuardOn()) {
		return false;
	}
	const uint64_t first = vaddr >> 16u;
	const uint64_t last  = (vaddr + size - 1) >> 16u;
	if (last - first >= 64u) {
		return false;
	}
	bool any_bloom = false;
	for (uint64_t b = first; b <= last; ++b) {
		const uint32_t bit = OrderedBloomBit(b);
		if (((g_ordered_bloom[bit >> 6u].load(std::memory_order_acquire) >> (bit & 63u)) & 1ull) != 0ull) {
			any_bloom = true;
			break;
		}
	}
	if (!any_bloom) {
		return false;
	}
	std::lock_guard lock(m_gpu_peek_mutex);
	uint64_t        cursor = vaddr;
	const uint64_t  end    = vaddr + size;
	while (cursor < end) {
		uint64_t next = cursor;
		for (const auto& entry: g_ordered) {
			if (entry.address > cursor || cursor >= entry.address + entry.size) {
				continue;
			}
			if (entry.misses != 0 || entry.barred_until != 0) {
				return false;
			}
			bool proven_same = false;
			for (const auto& place: entry.places) {
				if (place.gpu_wrote) {
					return false;
				}
				if (place.cpu_same >= OrderedFromMemory) {
					proven_same = true;
				}
			}
			if (!proven_same) {
				return false;
			}
			next = std::max(next, entry.address + entry.size);
		}
		if (next == cursor) {
			return false;
		}
		cursor = next;
	}
	return true;
}

bool BufferCache::InstanceCountMirrorEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_INSTANCE_COUNT_MIRROR");
		return value && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

static uint64_t InstanceCountVerifyStride() {
	static const uint64_t stride = []() -> uint64_t {
		const char* value = std::getenv("KYTY_INSTANCE_COUNT_MIRROR_VERIFY");
		if (!value) return 0;
		const auto* end = value + std::strlen(value);
		uint64_t n{};
		const auto parsed = std::from_chars(value, end, n);
		return parsed.ec == std::errc{} && parsed.ptr == end ? n : 0;
	}();
	return stride;
}

void BufferCache::LogInstanceCountSummary(bool final, bool first_verified) {
	auto& s = m_instance_count;
	const auto calls = s.attempts + s.reads;
	if (!final && !first_verified && calls != s.next_report) return;
	// Teardown can bypass the destructor. Keep longer runs visible in the archived log.
	if (calls == s.next_report) s.next_report = calls < 64 ? 64 : (calls < 1024 ? calls * 4 : calls + 1024);
	static constexpr std::array names{
	    "ok", "inactive", "range", "unmapped", "gpu_bytes", "gpu_page", "cpu_dirty", "bda_pending", "bda_noted",
	    "texture_gpu_modified", "texture_readback", "readback_inflight", "readback_ticket", "guest_operation",
	    "registration", "host_alias", "worker_backing", "worker_overlap", "writer_unknown", "writer_tick",
	    "slot_busy", "cpu_epoch", "image_epoch", "semaphore", "download_mapping", "no_snapshot", "read_span",
	    "upload", "owner_changed", "mapping_epoch", "backing_epoch", "bda_tick", "pending_write",
	    "worker_predecessor", "worker_unknown_callback", "worker_retargeted",
	    "texture_writable", "texture_special", "texture_multiple", "texture_changed"};
	static_assert(names.size() == static_cast<size_t>(MirrorReject::Count));
	std::string counts;
	const auto append = [&](const char* stage, const MirrorCounts& reasons) {
		for (size_t i = 1; i < reasons.size(); ++i) {
			if (reasons[i]) counts += fmt::format(" {}_{}={}", stage, names[i], reasons[i]);
		}
	};
	append("schedule", s.schedule_reject);
	append("read_pre", s.read_before);
	append("read_post", s.read_after);
	std::fprintf(stderr, "[instance-count-mirror] summary final=%d attempts=%" PRIu64 " recorded=%" PRIu64
	             " pair_reads=%" PRIu64 " hits=%" PRIu64 " pending_at_hit=%" PRIu64
	             " passive_recorded=%" PRIu64 " passive_hits=%" PRIu64 " high_word_hits=%" PRIu64 "%s\n",
	             int(final), s.attempts, s.recorded, s.reads, s.hits, s.waits,
	             s.passive_recorded, s.passive_hits, s.high_word_hits, counts.c_str());
	if (const auto stride = InstanceCountVerifyStride()) {
		CountVerifyBin total{};
		std::string bins;
		for (size_t i = 0; i < s.verification.size(); ++i) {
			for (size_t pending = 0; pending < 2; ++pending) {
				const auto& bin = s.verification[i][pending];
				if (!bin.hits) continue;
				total.hits += bin.hits;
				total.matched += bin.matched;
				total.mismatched += bin.mismatched;
				total.unavailable += bin.unavailable;
				bins += fmt::format(" w{}_p{}={}/{}/{}/{}/{}", i + 1, pending, bin.hits,
				                    bin.matched + bin.mismatched + bin.unavailable, bin.matched, bin.mismatched, bin.unavailable);
			}
		}
		std::fprintf(stderr, "[instance-count-mirror-verify] summary final=%d stride=%" PRIu64 " hits=%" PRIu64
		             " sampled=%" PRIu64 " matched=%" PRIu64 " mismatched=%" PRIu64 " unavailable=%" PRIu64
		             " bins=hits/sampled/matched/mismatched/unavailable%s\n", int(final), stride, total.hits,
		             total.matched + total.mismatched + total.unavailable, total.matched, total.mismatched,
		             total.unavailable, bins.c_str());
	}
}

BufferCache::MirrorReject BufferCache::InstanceCountImageState(uint64_t pair, MirrorImageState& state) {
	auto& cache = m_texture_cache;
	if (cache.HasPendingGuestReadback(pair, 8)) return MirrorReject::TextureReadback;
	std::scoped_lock lock {cache.m_lock};
	state.page_epoch = cache.ImageEpochInRegionUnlocked(pair, 8);
	if (state.page_epoch == UINT64_MAX) return MirrorReject::ImageEpoch;

	// Snapshot registration and exact overlaps under the same lock. A clean -> written
	// -> clean transition advances the image version even if both endpoints look passive.
	auto why = MirrorReject::None;
	cache.ForEachImageInRegion(pair, 8, [&](ImageId id, const Image& image) {
		if (image.readback_begin || cache.m_download_images.contains(id)) {
			why = MirrorReject::TextureReadback;
		} else if (image.IsGpuModified()) {
			why = MirrorReject::TextureGpuModified;
		} else if (image.binding.shader_write || image.binding.is_target || image.usage.render_target) {
			why = MirrorReject::TextureWritable;
		} else if (!image.registered || !image.version || !image.backing.image || image.usage.video_out ||
		           image.depth_id || image.is_depth_copy || image.is_stencil_copy || image.is_block_copy || image.info.IsDepth() ||
		           image.info.pixel_format == vk::Format::eS8Uint || image.info.HasStencil() || image.info.HasMetadata()) {
			why = MirrorReject::TextureSpecial;
		} else if (state.serial) {
			why = MirrorReject::TextureMultiple;
		} else {
			state.serial = image.serial;
			state.version = cache.ImageVersion(id);
			state.writes = image.write_count;
		}
		return why != MirrorReject::None;
	});
	return why;
}

BufferCache::MirrorReject BufferCache::InstanceCountOwner(uint64_t pair, Buffer*& owner, MirrorImageState& image) {
	constexpr uint64_t bytes = 8;
	const auto page = Common::AlignDown(pair, TRACKER_PAGE_SIZE);
	if (pair + bytes > page + TRACKER_PAGE_SIZE) return MirrorReject::Range;
	if (!m_resources || !m_resources->IsMapped(pair, bytes)) return MirrorReject::Unmapped;
	if (!m_gpu_modified_ranges.Contains(pair, bytes)) return MirrorReject::GpuBytes;
	if (!IsRegionGpuModified(pair, bytes)) return MirrorReject::GpuPage;
	if (IsRegionCpuModified(pair, bytes)) return MirrorReject::CpuDirty;
	if (m_device_address_pending) return MirrorReject::BdaPending;
	if (m_memory_tracker.AnyDeviceAddressNoted(page, TRACKER_PAGE_SIZE)) return MirrorReject::BdaNoted;
	if (const auto why = InstanceCountImageState(pair, image); why != MirrorReject::None) return why;
	if (InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE)) return MirrorReject::Inflight;
	if (HasActiveReadbackTicket(page, TRACKER_PAGE_SIZE)) return MirrorReject::Ticket;
	if (m_scheduler.HasPendingGuestOperations(pair, bytes)) return MirrorReject::GuestOperation;
	owner = GetBufferIfLive(RegisteredBuffer(pair, bytes));
	if (!owner) return MirrorReject::Registration;
	if (owner->IsHostMemory()) return MirrorReject::HostAlias;
	return MirrorReject::None;
}

BufferCache::MirrorReject BufferCache::CheckInstanceCountWorker(uint64_t pair, uint64_t& generation, bool capture) {
	auto* copies = m_scheduler.HostCopies();
	if (!copies) return MirrorReject::None;
	using Conflict = HostCopyQueue::WriteConflict;
	Conflict conflict;
	if (capture) {
		const auto* backing = LibKernel::Memory::FindBackingPointer(pair, 8);
		if (!backing) return MirrorReject::WorkerBacking;
		conflict = copies->BeginWriteWatch(backing, 8, generation);
	} else {
		conflict = copies->WritesSinceWatch(generation);
	}
	switch (conflict) {
		case Conflict::None: return MirrorReject::None;
		case Conflict::InvalidRange: return MirrorReject::WorkerBacking;
		case Conflict::Predecessor: return MirrorReject::WorkerPredecessor;
		case Conflict::Overlap: return MirrorReject::WorkerOverlap;
		case Conflict::Retargeted: return MirrorReject::WorkerRetargeted;
		default: return MirrorReject::WorkerUnknown;
	}
}

bool BufferCache::TryScheduleInstanceCountMirror(uint64_t pair) {
	// Both callers of PrefetchInstanceCount are after the real 3bd8 direct dispatch.
	if (!GuestGpu::IsGpuThread()) return false;
	auto& slot = m_instance_count;
	++slot.attempts;
	slot.requested = pair;
	const auto reject = [&](MirrorReject why) {
		++slot.schedule_reject[static_cast<size_t>(why)];
		LogInstanceCountSummary();
		return false;
	};
	if (!m_scheduler.Active()) return reject(MirrorReject::Inactive);
	if (!GuestRange{pair, 8}.Valid()) return reject(MirrorReject::Range);
	const auto tick = m_scheduler.CurrentTick();
	const auto writer = m_write_ticks.Latest(pair, pair + 8);
	if (writer != tick && std::ranges::find(m_pending_writes, std::pair{pair, uint64_t{8}}) == m_pending_writes.end())
		return reject(writer == UINT64_MAX ? MirrorReject::WriterUnknown : MirrorReject::WriterTick);
	const auto mapping = m_resources ? m_resources->MappingEpoch() : 0;
	const auto backing = LibKernel::Memory::BackingEpoch();
	uint64_t worker_generation{};
	if (const auto why = CheckInstanceCountWorker(pair, worker_generation, true); why != MirrorReject::None) return reject(why);
	const auto cpu = CpuModificationEpoch(pair, 8);
	Buffer* owner = nullptr;
	MirrorImageState image{};
	if (const auto why = InstanceCountOwner(pair, owner, image); why != MirrorReject::None) return reject(why);
	if (!cpu) return reject(MirrorReject::CpuEpoch);
	if (slot.tick && !m_scheduler.IsFree(slot.tick)) return reject(MirrorReject::SlotBusy);
	if (!slot.download) {
		vk::SemaphoreTypeCreateInfo type{};
		type.semaphoreType = vk::SemaphoreType::eTimeline;
		vk::SemaphoreCreateInfo info{};
		info.pNext = &type;
		if (m_graphics.device.createSemaphore(&info, nullptr, &slot.boundary) != vk::Result::eSuccess) return reject(MirrorReject::Semaphore);
		slot.download = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst, std::max<vk::DeviceSize>(8, m_graphics.physical_device_properties.limits.nonCoherentAtomSize));
	}
	if (slot.download->Mapped().size() < 8) return reject(MirrorReject::DownloadMapping);
	m_scheduler.EndRendering();
	auto& renderer = m_scheduler.Context().GetRenderExecutor();
	renderer.InvalidateRenderTargetMemo();
	renderer.FlushDeferredDispatchBarrier();
	auto& command = m_scheduler.Current();
	slot.download->CopyFrom(command, *owner, owner->Offset(pair), 0, 8);
	vk::BufferMemoryBarrier host{};
	host.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	host.dstAccessMask = vk::AccessFlagBits::eHostRead;
	host.srcQueueFamilyIndex = host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	host.buffer = slot.download->Handle();
	host.size = 8;
	command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                                 {}, 0, nullptr, 1, &host, 0, nullptr);
	slot.address = pair;
	slot.uploaded = false;
	slot.tick = tick;
	slot.owner = owner->Handle();
	slot.registration = RegionRegistrationEpoch(pair);
	slot.image = image;
	slot.cpu = cpu;
	slot.mapping = mapping;
	slot.backing = backing;
	slot.worker_generation = worker_generation;
	if (auto* copies = m_scheduler.HostCopies()) (void)copies->Flush();
	// An explicit signal keeps both command coalescing and submit batching from
	// moving this master tick behind later guest work.
	SubmitInfo submit;
	submit.AddSignal(slot.boundary, tick);
	m_scheduler.Flush(submit);
	slot.passive_recorded += image.serial != 0;
	if (++slot.recorded == 1)
		std::fprintf(stderr, "[instance-count-mirror] recorded pair=%#" PRIx64 " tick=%" PRIu64 "\n", pair, tick);
	LogInstanceCountSummary();
	return true;
}

std::optional<bool> BufferCache::TryReadInstanceCount(uint64_t vaddr, void* data, uint64_t size) {
	auto& slot = m_instance_count;
	const auto pair = slot.address;
	const auto overlaps = [&](uint64_t target) {
		return target && size && (target <= vaddr ? vaddr - target < 8 : target - vaddr < size);
	};
	if (!GuestGpu::IsGpuThread() || (!overlaps(pair) && !overlaps(slot.requested))) return std::nullopt;
	++slot.reads;
	const auto reject = [&](MirrorCounts& counts, MirrorReject why) {
		++counts[static_cast<size_t>(why)];
		LogInstanceCountSummary();
		return std::nullopt;
	};
	if (!overlaps(pair)) return reject(slot.read_before, MirrorReject::NoSnapshot);
	if (size > 8 || vaddr < pair || vaddr - pair > 8 - size) return reject(slot.read_before, MirrorReject::ReadSpan);
	const auto tick = slot.tick;
	const auto validate = [&] {
		if (slot.address != pair || slot.tick != tick) return MirrorReject::OwnerChanged;
		if (slot.uploaded) return MirrorReject::Upload;
		Buffer* owner = nullptr;
		MirrorImageState image{};
		if (const auto why = InstanceCountOwner(pair, owner, image); why != MirrorReject::None) return why;
		if (owner->Handle() != slot.owner) return MirrorReject::OwnerChanged;
		if (RegionRegistrationEpoch(pair) != slot.registration) return MirrorReject::Registration;
		if (m_resources->MappingEpoch() != slot.mapping) return MirrorReject::MappingEpoch;
		if (LibKernel::Memory::BackingEpoch() != slot.backing) return MirrorReject::BackingEpoch;
		if (CpuModificationEpoch(pair, 8) != slot.cpu) return MirrorReject::CpuEpoch;
		if (image.page_epoch != slot.image.page_epoch) return MirrorReject::ImageEpoch;
		if (image != slot.image) return MirrorReject::TextureChanged;
		if (m_device_address_tick > slot.tick) return MirrorReject::BdaTick;
		const auto writer = m_write_ticks.Latest(pair, pair + 8);
		if (writer != slot.tick) return writer == UINT64_MAX ? MirrorReject::WriterUnknown : MirrorReject::WriterTick;
		for (const auto& [begin, bytes] : m_pending_writes)
			if (begin < pair + 8 && pair < begin + bytes) return MirrorReject::PendingWrite;
		return CheckInstanceCountWorker(pair, slot.worker_generation, false);
	};
	if (const auto why = validate(); why != MirrorReject::None) return reject(slot.read_before, why);
	auto& master = m_scheduler.GetMasterSemaphore();
	const bool pending = !m_scheduler.IsFree(tick);
	if (pending) master.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	if (slot.tick != tick || slot.address != pair) return reject(slot.read_after, MirrorReject::OwnerChanged);
	slot.download->Invalidate(0, 8);
	if (const auto why = validate(); why != MirrorReject::None) return reject(slot.read_after, why);
	const auto* bytes = slot.download->Mapped().data() + (vaddr - pair);
	const auto stride = InstanceCountVerifyStride();
	// Start with the first hit in each width/fence-state bin, even for sparse widths.
	const bool sample = stride && slot.verification[size - 1][pending].hits++ % stride == 0;
	slot.waits += pending;
	slot.passive_hits += slot.image.serial != 0;
	slot.high_word_hits += vaddr == pair + 4 && size == 4;
	if (++slot.hits == 1)
		std::fprintf(stderr, "[instance-count-mirror] hit addr=%#" PRIx64 " bytes=%" PRIu64 " tick=%" PRIu64 " shadow=%d\n",
		             vaddr, size, tick, int(sample));
	if (sample) {
		uint64_t candidate{};
		std::memcpy(&candidate, bytes, size);
		const bool ok = VerifyInstanceCount(vaddr, data, size, candidate, tick, pending);
		LogInstanceCountSummary(false, slot.hits == 1);
		return ok;
	}
	std::memcpy(data, bytes, size);
	if (pending && TableSource::tracking.load(std::memory_order_relaxed))
		TableSource::WaitedCopy(vaddr, data, size, tick, "instance-count-mirror", true);
	LogInstanceCountSummary();
	return true;
}

bool BufferCache::VerifyInstanceCount(uint64_t vaddr, void* data, uint64_t size, uint64_t candidate,
                                      uint64_t tick, bool pending) {
	// Urgent work during a synchronous readback can re-enter the public reader.
	auto& slot = m_instance_count;
	struct Reset {
		bool& flag;
		~Reset() { flag = false; }
	} reset{slot.verifying};
	slot.verifying = true;
	uint64_t reference{};
	auto& bin = slot.verification[size - 1][pending];
	if (!ReadPhysicalGpuWrites(vaddr, &reference, size, true)) {
		++bin.unavailable;
		return false;
	}
	if (candidate == reference) {
		++bin.matched;
	} else {
		++bin.mismatched;
		std::fprintf(stderr, "[instance-count-mirror-verify] mismatch addr=%#" PRIx64 " bytes=%" PRIu64
		             " tick=%" PRIu64 " pending=%d mirror=0x%0*" PRIx64 " reference=0x%0*" PRIx64 "\n",
		             vaddr, size, tick, int(pending), int(size * 2), candidate, int(size * 2), reference);
	}
	std::memcpy(data, &reference, size);
	return true;
}

void BufferCache::StartPreemptiveCommandReadback(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !GuestRange {vaddr, size}.Valid() || !m_scheduler.Active()) {
		return;
	}
	if (!MayBeGpuModified(vaddr, size) || !IsRegionGpuModified(vaddr, size)) {
		return;
	}
	const auto pages_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto pages_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (HasActiveReadbackTicket(pages_begin, pages_end - pages_begin) ||
	    !m_gpu_modified_ranges.Intersects(vaddr, size)) {
		return;
	}
	const auto id = FindBuffer(vaddr, size);
	if (IsBufferInvalid(id)) {
		return;
	}
	auto& buffer = m_slot_buffers[id];
	if (buffer.IsHostMemory() && InFlightReadbackTick(pages_begin, pages_end) >= m_scheduler.CurrentTick()) {
		return;
	}
	m_scheduler.EndRendering();
	m_scheduler.Context().GetRenderExecutor().InvalidateRenderTargetMemo();
	m_scheduler.Context().GetRenderExecutor().FlushDeferredDispatchBarrier();
	if (!buffer.IsHostMemory()) {
		if (DownloadBufferMemory<true>(buffer, vaddr, size)) {
			const auto recorded = m_scheduler.CurrentTick();
			m_inflight_readbacks.push_back({pages_begin, pages_end, recorded});
			m_scheduler.Flush();
			m_scheduler.GetMasterSemaphore().Want(recorded);
		}
	} else {
		const auto recorded = m_scheduler.CurrentTick();
		m_scheduler.Flush();
		m_scheduler.GetMasterSemaphore().Want(recorded);
	}
}

void BufferCache::NoteOrderedWrite(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	const uint64_t first = vaddr >> 16u;
	const uint64_t last  = (vaddr + size - 1) >> 16u;
	if (last - first < 64u) {
		bool any = false;
		for (uint64_t b = first; b <= last; ++b) {
			const uint32_t bit = OrderedBloomBit(b);
			if (((g_ordered_bloom[bit >> 6u].load(std::memory_order_acquire) >> (bit & 63u)) & 1ull) != 0ull) {
				any = true;
				break;
			}
		}
		if (!any) {
			return;
		}
	}
	std::lock_guard lock(m_gpu_peek_mutex);
	for (auto& entry: g_ordered) {
		if (entry.address < vaddr + size && vaddr < entry.address + entry.size) {
			if (entry.frame != m_gc_tick) {
				entry.frame  = m_gc_tick;
				entry.writes = 0;
			}
			entry.writes++;
			entry.write_seq++;
			if (entry.epoch_frame != m_gc_tick) {
				entry.epoch_frame = m_gc_tick;
				entry.epochs++;
			}
		}
	}
}

// A read that waited for the GPU found these bytes.
void BufferCache::LearnOrderedPeek(uint64_t address, const void* bytes, uint32_t size) {
	if (size != 0) {
		const uint64_t first = address >> 16u;
		const uint64_t last  = (address + size - 1) >> 16u;
		for (uint64_t b = first; b <= last; ++b) {
			const uint32_t bit = OrderedBloomBit(b);
			g_ordered_bloom[bit >> 6u].fetch_or(uint64_t {1} << (bit & 63u), std::memory_order_release);
		}
	}
	std::lock_guard lock(m_gpu_peek_mutex);
	auto*           entry = FindOrdered(address, size);
	if (entry == nullptr) {
		if (g_ordered.size() < OrderedMaxEntries) {
			g_ordered.reserve(OrderedMaxEntries);
			entry = &g_ordered.emplace_back();
		} else {
			// The bytes that were read longest ago make room: many addresses are read once while a level loads.
			entry = &*std::min_element(g_ordered.begin(), g_ordered.end(),
			                           [](const OrderedPeek& a, const OrderedPeek& b) { return a.last_use < b.last_use; });
			*entry = {};
		}
		entry->address     = address;
		entry->size        = size;
		entry->id          = ++g_ordered_ids;
		m_ordered_tracking = true;
	}
	entry->last_use = m_gc_tick;
	auto& place     = OrderedPlace(*entry, m_gc_tick);
	if (place.confirmed != 0 && std::memcmp(place.value.data(), bytes, size) == 0) {
		place.confirmed++;
	} else {
		std::memcpy(place.value.data(), bytes, size);
		place.confirmed = 1;
	}
	// What guest memory held before this read brought the GPU's bytes back.  Unknown counts as changed.
	const bool known = m_ordered_before_size != 0 && m_ordered_before_address <= address &&
	                   address + size <= m_ordered_before_address + m_ordered_before_size;
	const bool same  = known && std::memcmp(m_ordered_before.data() + (address - m_ordered_before_address), bytes, size) == 0;
	place.cpu_same   = same ? place.cpu_same + 1 : 0;
	place.gpu_wrote  = known && !same;
	place.waited++;
	g_ordered_stats.learned++;
}

// A mirrored read found this word.  One that is one higher than at the wait before gets an entry, so that writes over it are
// counted from then on.
void BufferCache::LearnCounter(uint64_t address, uint32_t value, bool waited) {
	static std::array<std::pair<uint64_t, uint32_t>, 32> recent {};
	static size_t                                        next = 0;
	if (OrderedPeekMode() != 2 || !CounterPeekOn()) {
		return;
	}
	bool fresh = false;
	{
		std::lock_guard lock(m_gpu_peek_mutex);
		auto*           entry = FindOrdered(address, sizeof(value));
		if (entry == nullptr || !entry->counter.known) {
			if (!waited) {
				return;
			}
			auto seen = std::find_if(recent.begin(), recent.end(), [&](const auto& pair) { return pair.first == address; });
			const bool counts = seen != recent.end() && value == seen->second + 1;
			if (seen == recent.end()) {
				seen = recent.begin() + static_cast<std::ptrdiff_t>(next++ % recent.size());
			}
			*seen = {address, value};
			if (!counts) {
				return;
			}
			fresh = entry == nullptr;
		}
		if (!fresh) {
			entry->last_use                    = m_gc_tick;
			auto&                         counter = entry->counter;
			const std::array<uint64_t, 2> clock {entry->write_seq, entry->epochs};
			const bool                    counted = counter.known && value == counter.value + 1;
			const bool                    same    = counter.known && value == counter.value;
			for (size_t i = 0; i < clock.size(); i++) {
				const auto step = clock[i] - counter.clock[i];
				if (same) {
					counter.good[i] = counter.step[i] != 0 && step >= counter.step[i] ? 0 : counter.good[i];
				} else {
					counter.good[i] = counted && step != 0 && step == counter.step[i] ? counter.good[i] + 1 : 0;
					counter.step[i] = counted ? step : 0;
				}
			}
			if (!same) {
				counter.clock = clock;
			}
			counter.known = true;
			counter.value = value;
			return;
		}
	}
	LearnOrderedPeek(address, &value, sizeof(value));
	std::lock_guard lock(m_gpu_peek_mutex);
	if (auto* entry = FindOrdered(address, sizeof(value)); entry != nullptr) {
		entry->counter.known = true;
		entry->counter.value = value;
		entry->counter.clock = {entry->write_seq, entry->epochs};
	}
}

// Answers a read of watched bytes from the order of writes, and has the answer checked.
bool BufferCache::PredictOrderedPeek(uint64_t read_address, void* data, uint32_t read_size) {
	std::array<uint8_t, 32> expected {};
	size_t                  index   = 0;
	uint32_t               slot    = 0;
	uint64_t               address = 0;
	uint32_t               size    = 0;
	uint64_t               id      = 0;
	bool                   counted = false;
	{
		std::lock_guard lock(m_gpu_peek_mutex);
		auto*           entry = FindOrderedCovering(read_address, read_size);
		if (entry == nullptr || m_gc_tick < entry->barred_until) {
			return false;
		}
		auto& place = OrderedPlace(*entry, m_gc_tick);
		address     = entry->address;
		size        = entry->size;
		if (size == sizeof(uint32_t) && read_size == size) {
			if (const auto value = CounterAnswer(*entry); value.has_value()) {
				std::memcpy(place.value.data(), &*value, sizeof(*value));
				place.confirmed = 0;
				place.cpu_same  = 0;
				counted         = true;
			}
		}
		if (counted) {
			// The value follows from the writes or the frames since it was last known.
		} else if (OrderedPeekMode() == 2) {
			if (place.cpu_same >= OrderedFromMemory) {
				// The GPU does not change these bytes: guest memory has them.
				if (!Libs::LibKernel::Memory::TryReadBacking(address, place.value.data(), size)) {
					return false;
				}
			} else if (place.confirmed < OrderedCareful || !place.gpu_wrote || !OrderedSmall(place.value.data(), size)) {
				return false;
			}
		} else if (place.confirmed < OrderedConfirmations) {
			return false;
		}
		id              = entry->id;
		entry->last_use = m_gc_tick;
		std::memcpy(data, place.value.data() + (read_address - address), read_size);
		place.answered++;
		g_ordered_stats.answered++;
		if (!m_guard_collect && PredictionGuardOn()) NoteUnguardedAnswer(read_address);
		if (m_guard_collect) {
			const auto* guard_owner = m_page_table.Find(read_address >> PageTable::kPageBits);
			if (guard_owner == nullptr || !*guard_owner) {
				m_guard_broken = true;
				m_guard_any    = true;
			} else {
				NoteGuardAnswer(m_slot_buffers[*guard_owner], read_address, data, read_size);
			}
		}
		if (entry->checked_seq == entry->write_seq) {
			return true;
		}
		entry->checked_seq = entry->write_seq;
		expected           = place.value;
		index              = static_cast<size_t>(entry - g_ordered.data());
		slot               = static_cast<uint32_t>(&place - entry->places.data());
	}
	const auto* owner = m_page_table.Find(address >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return true;
	}
	auto& buffer = m_slot_buffers[*owner];
	if (buffer.is_deleted || !buffer.IsInBounds(address, size)) {
		return true;
	}
	auto  download = m_download_buffer.MapDownload(size, 64);
	auto& command  = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1,
	                       &before, 0, nullptr);
	const vk::BufferCopy copy {buffer.Offset(address), download.offset, size};
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(), 1, &copy);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
	                       &after, 0, nullptr);
	m_scheduler.DeferHostOperation(
	    [this, index, slot, size, id, expected, counted, download = std::move(download)] {
		    download.buffer->Invalidate(download.offset, size);
		    std::lock_guard lock(m_gpu_peek_mutex);
		    auto&           entry = g_ordered[index];
		    if (entry.id != id) {
			    return;
		    }
		    auto& place = entry.places[slot];
		    g_ordered_stats.checked++;
		    if (std::memcmp(download.mapped, expected.data(), size) == 0) {
			    return;
		    }
		    g_ordered_stats.wrong++;
		    place.confirmed = 0;
		    place.cpu_same  = 0;
		    {
			    uint64_t answered = 0, real = 0;
			    std::memcpy(&answered, expected.data(), std::min<uint32_t>(size, 8));
			    std::memcpy(&real, download.mapped, std::min<uint32_t>(size, 8));
			    std::fprintf(stderr, "[gpu-peek-ordered] wrong answer for 0x%011llx +%u after write %u: answered %llx, the GPU had %llx" "\n",
			                 static_cast<unsigned long long>(entry.address), size, slot, static_cast<unsigned long long>(answered),
			                 static_cast<unsigned long long>(real));
		    }
		    if (counted) {
			    // The count was set back or a write was missed: it is read with a wait until it has proved itself again, and
			    // for a minute if that happens again and again.  The answers still under way count as one mistake.
			    if (entry.counter.known) {
				    entry.counter.misses    = m_gc_tick - entry.counter.last_miss < 1200 ? entry.counter.misses + 1 : 1;
				    entry.counter.last_miss = m_gc_tick;
				    if (entry.counter.misses >= 6) entry.barred_until = m_gc_tick + 3600;
			    }
			    entry.counter.known = false;
			    entry.counter.good  = {};
		    } else if (OrderedPeekMode() == 2 && !(OrderedSmall(expected.data(), size) && OrderedSmall(download.mapped, size))) {
			    // A pointer or descriptor answered wrongly: a minute without answers, and none after a second time.
			    entry.barred_until = ++entry.misses >= 2 ? UINT64_MAX : m_gc_tick + 3600;
		    } else if (OrderedPeekMode() == 2) {
			    // A small count or flag that changed: the place proves itself again with real reads.  A word that
			    // changes again within ten seconds is one that follows the scene and cannot be foretold: it is
			    // read with a wait for ten seconds, and for a minute from the third time on.
			    entry.misses       = m_gc_tick - entry.last_miss < 600 ? entry.misses + 1 : 1;
			    entry.last_miss    = m_gc_tick;
			    entry.barred_until = entry.misses >= 3 ? m_gc_tick + 3600 : entry.misses == 2 ? m_gc_tick + 600 : entry.barred_until;
		    } else if (++entry.misses >= 3) {
			    // The first form: the place proves itself again with real reads; three mistakes cost ten seconds.
			    entry.misses       = 0;
			    entry.barred_until = m_gc_tick + 600;
		    }
	    },
	    true);
	return true;
}

// Frame of the last wrong answer per address, under m_gpu_peek_mutex.
static std::unordered_map<uint64_t, uint64_t> g_gpu_peek_miss_frames;

bool BufferCache::SpeculateGpuBytes(uint64_t address, const void* expected, uint32_t size) {
	if (!GpuPeekOn() || size == 0 || size > 32 || !GuestGpu::IsGpuThread()) return false;
	const auto* owner = m_page_table.Find(address >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) return false;
	const auto& buffer = m_slot_buffers[*owner];
	if (buffer.is_deleted || !buffer.IsInBounds(address, size)) return false;
	size_t index = 0;
	{
		std::lock_guard lock(m_gpu_peek_mutex);
		if (OrderedPeekOn() && FindOrdered(address, size) != nullptr) {
			// These bytes are answered by the order of writes, where they are read.
			return false;
		}
		auto*           peek = FindGpuPeek(address, size, expected, false);
		// Bytes whose history was wrong before have to repeat four times as long before they are believed
		// again, whatever value they hold, and after the third wrong answer they are always read: bytes
		// that really change cost a wait each time, and a wrong answer costs a frame drawn from old data.
		// KYTY_GPU_PEEK_LENIENT=1 (a measurement aid) forgets wrong answers and so keeps answering for
		// bytes that change now and then.
		static const bool lenient = [] {
			const char* value = std::getenv("KYTY_GPU_PEEK_LENIENT");
			return value != nullptr && value[0] == '1';
		}();
		// KYTY_GPU_PEEK_FORGIVE_FRAMES=n: wrong answers at an address are forgotten n frames after the last
		// one.  Bytes that changed while a level loaded and have been steady since are then answered again;
		// without it three wrong answers bar an address for good.
		static const uint64_t forgive = [] {
			const char* value = std::getenv("KYTY_GPU_PEEK_FORGIVE_FRAMES");
			return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
		}();
		auto misses = m_gpu_peek_misses.find(address);
		if (forgive != 0 && misses != m_gpu_peek_misses.end()) {
			const auto last = g_gpu_peek_miss_frames.find(address);
			if (last == g_gpu_peek_miss_frames.end() || m_gc_tick - last->second >= forgive) {
				m_gpu_peek_misses.erase(misses);
				misses = m_gpu_peek_misses.end();
			}
		}
		const auto wrong = lenient || misses == m_gpu_peek_misses.end() ? 0u : misses->second;
		if (peek == nullptr || wrong >= 3 || peek->confirmed < (uint64_t {GpuPeekConfirmations} << (2 * wrong))) {
			(peek == nullptr ? m_gpu_peek_refused_missing : m_gpu_peek_refused_short)++;
			return false;
		}
		g_gpu_peek_stats.assumed.fetch_add(1, std::memory_order_relaxed);
		NoteGuardAnswer(buffer, address, expected, size);
		if (!m_guard_collect && PredictionGuardOn()) NoteUnguardedAnswer(address);
		if (peek->pending) return true;
		peek->pending = true;
		index         = static_cast<size_t>(peek - m_gpu_peeks.data());
	}
	auto  download = m_download_buffer.MapDownload(size, 64);
	auto& command  = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1,
	                       &before, 0, nullptr);
	const vk::BufferCopy copy {buffer.Offset(address), download.offset, size};
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(), 1, &copy);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1,
	                       &after, 0, nullptr);
	m_scheduler.DeferHostOperation(
	    [this, index, size, download = std::move(download)] {
		    download.buffer->Invalidate(download.offset, size);
		    std::lock_guard lock(m_gpu_peek_mutex);
		    auto&           done = m_gpu_peeks[index];
		    done.pending         = false;
		    g_gpu_peek_stats.checked.fetch_add(1, std::memory_order_relaxed);
		    const auto address = done.address;
		    if (!ObserveGpuPeek(done, download.mapped)) {
			    g_gpu_peek_stats.checked_changed.fetch_add(1, std::memory_order_relaxed);
			    m_gpu_peek_misses[address]++;
			    g_gpu_peek_miss_frames[address] = m_gc_tick;
			    for (auto& other: m_gpu_peeks) {
				    if (other.address == address) other.confirmed = 0;
			    }
		    }
	    },
	    true);
	return true;
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	std::optional<TableSource::Readback> observed;
	if (TableSource::tracking.load(std::memory_order_relaxed)) observed.emplace(!is_write);
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	if (!GuestGpu::IsGpuThread()) {
		ReadMemoryAsync(vaddr, size, is_write, guest_fault);
		return;
	}
	if (guest_fault && !is_write) {
		if (auto* sample = ExecReadTrace::Sample::current) {
			const auto end = vaddr + sample->bytes;
			sample->dirty = m_gpu_modified_ranges.Intersects(vaddr, sample->bytes);
			sample->write_tick = m_write_ticks.Latest(vaddr, end);
			sample->current_tick = m_scheduler.CurrentTick();
			sample->pending = std::ranges::any_of(m_pending_writes, [&](const auto& write) {
				const auto& [start, bytes] = write;
				return start < end && vaddr < start + bytes;
			});
			const auto notes = std::min<uint64_t>(g_gpu_write_note_next, g_gpu_write_notes.size());
			for (uint64_t back = 1; back <= notes; ++back) {
				const auto& note = g_gpu_write_notes[(g_gpu_write_note_next - back) % g_gpu_write_notes.size()];
				if (note.begin < end && vaddr < note.end) {
					sample->writer = note.shader;
					sample->note_begin = note.begin;
					sample->note_end = note.end;
					sample->note_tick = note.tick;
					sample->writer_seq = note.seq;
					sample->writer_cs = note.cs;
					sample->writer_cb = note.cb;
					sample->writer_slot = note.slot;
					sample->writer_pc = note.pc;
					sample->write_kind = note.kind;
					break;
				}
			}
		}
		m_gpu_peek_blocked_page = vaddr & ~uint64_t {TRACKER_PAGE_SIZE - 1};
		m_ordered_before_size   = 0;
		if (OrderedPeekOn()) {
			m_ordered_before_address = m_gpu_peek_blocked_page;
			if (Libs::LibKernel::Memory::TryReadBacking(m_ordered_before_address, m_ordered_before.data(), TRACKER_PAGE_SIZE)) {
				m_ordered_before_size = TRACKER_PAGE_SIZE;
			}
		}
	}
	if (Common::FrameCensus::Enabled() && guest_fault) {
		// What on the GPU last wrote the bytes the execution thread now has to wait for.
		static uint64_t own_reads = 0;
		if (m_gc_tick > 1200 && (++own_reads <= 16 || own_reads % 1024 == 0)) {
			const auto page = vaddr & ~uint64_t {TRACKER_PAGE_SIZE - 1};
			std::fprintf(stderr,
			             "[own-read] 0x%011llx +%llu: current tick %llu, submitted %llu, GPU at %llu; device address tick %llu%s; page "
			             "%s by a device address writer; bytes %s; pending writes %zu; GPU ranges on the page:",
			             static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size),
			             static_cast<unsigned long long>(m_scheduler.CurrentTick()),
			             static_cast<unsigned long long>(m_scheduler.SubmittedTick()),
			             static_cast<unsigned long long>(m_scheduler.GetMasterSemaphore().KnownGpuTick()),
			             static_cast<unsigned long long>(m_device_address_tick), m_device_address_pending ? " and one pending" : "",
			             m_memory_tracker.AnyDeviceAddressNoted(page, TRACKER_PAGE_SIZE) ? "noted" : "never noted",
			             m_gpu_modified_ranges.Intersects(vaddr, size) ? "GPU written" : "not GPU written", m_pending_writes.size());
			m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE, [&](uint64_t start, uint64_t end) {
				std::fprintf(stderr, " [+0x%llx,+0x%llx) tick %llu", static_cast<unsigned long long>(start - page),
				             static_cast<unsigned long long>(end - page),
				             static_cast<unsigned long long>(m_write_ticks.Latest(start, end)));
			});
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < page + TRACKER_PAGE_SIZE && page < pending + bytes) {
					std::fprintf(stderr, " pending [+0x%llx,+0x%llx)", static_cast<unsigned long long>(pending - page),
					             static_cast<unsigned long long>(pending + bytes - page));
				}
			}
			std::fprintf(stderr, "\n");
		}
		// Shown with a nominal millisecond each, so the row sorts among the costly ones.
		TallyReadback("kytyGpuExecute (own read)", vaddr, size, vaddr & ~uint64_t {0xffff}, 0x10000, is_write,
		              m_scheduler.GetMasterSemaphore().KnownGpuTick())
		    ->ns.fetch_add(1'000'000, std::memory_order_relaxed);
	}
	m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size, is_write, guest_fault] {
		DrainSelfReleasedHostRanges();
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			return;
		}
		auto&      buffer    = m_slot_buffers[FindBuffer(vaddr, size)];
		const auto read_size = guest_fault ? ReadAheadSize(buffer, vaddr, size, !is_write && LimitFaultReadAhead()) : size;

		const auto pages_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto pages_end   = Common::AlignUp(vaddr + read_size, TRACKER_PAGE_SIZE);
		WaitActiveReadbackTickets(pages_begin, pages_end - pages_begin);
		if (const auto inflight = InFlightReadbackTick(pages_begin, pages_end); inflight != 0) {
			m_scheduler.Wait(inflight);
			m_scheduler.WaitPriorityOperations(inflight);
			std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) {
				return readback.tick <= inflight;
			});
		}
		// The host page tracker knows the last GPU writer of each aliased page. The executor can
		// use the same release as a guest reader once earlier callbacks and transfers are clear.
		// Unknown host writers and writes in the current command buffer take the ordinary path.
		if (guest_fault && !is_write && buffer.IsHostMemory() && ExecutorHostReadbackEnabled()) {
			const auto req_end = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			auto& master = m_scheduler.GetMasterSemaphore();
			if (!m_device_address_pending && master.IsFree(m_device_address_tick) &&
			    !m_scheduler.HasPendingPriorityOperations() &&
			    !m_scheduler.HasPendingGuestOperations(pages_begin, pages_end - pages_begin) &&
			    !HasActiveReadbackTicket(pages_begin, pages_end - pages_begin) &&
			    !std::ranges::any_of(m_pending_writes, [&](const auto& write) {
				    const auto& [start, bytes] = write;
				    return start < pages_end && pages_begin < start + bytes;
			    })) {
				g_readback_stats.exec_host_attempts.fetch_add(1, std::memory_order_relaxed);
				if (TryFastHostReadback(pages_begin, req_end, false, false)) {
					g_readback_stats.exec_host_released.fetch_add(1, std::memory_order_relaxed);
					DrainSelfReleasedHostRanges();
					return;
				}
			}
		}
		if (DownloadBufferMemory<false>(buffer, vaddr, read_size) ||
		    !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
			UnmarkGpuModified(vaddr, read_size);
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
		}
	}, false);
}

void BufferCache::ReadCommandMemory(uint64_t vaddr, uint64_t size) {
	if (GuestGpu::IsGpuThread()) {
		ReadMemory(vaddr, size, false, false);
		return;
	}
	const auto started = SteadyNs();
	ReadMemoryAsyncTimed(vaddr, size, false, false, true, true);
	auto&      stats   = g_readback_stats;
	const auto elapsed = static_cast<uint64_t>(SteadyNs() - started);
	stats.cp_reads.fetch_add(1, std::memory_order_relaxed);
	stats.cp_ns.fetch_add(elapsed, std::memory_order_relaxed);
}

void BufferCache::ReadMemoryAsync(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	const bool command_processor = GuestGpu::IsCommandProcessorThread();
	const auto started           = SteadyNs();
#ifdef _WIN32
	if (!command_processor) Common::FrameCensus::Trace(Common::FrameCensus::TraceGuestReadBegin, GetCurrentThreadId());
#endif
	ReadMemoryAsyncTimed(vaddr, size, is_write, guest_fault, command_processor);
#ifdef _WIN32
	if (!command_processor) Common::FrameCensus::Trace(Common::FrameCensus::TraceGuestReadEnd, GetCurrentThreadId());
#endif
	auto&      stats   = g_readback_stats;
	const auto elapsed = static_cast<uint64_t>(SteadyNs() - started);
	(command_processor ? stats.cp_reads : stats.other_reads).fetch_add(1, std::memory_order_relaxed);
	(command_processor ? stats.cp_ns : stats.other_ns).fetch_add(elapsed, std::memory_order_relaxed);
}

void BufferCache::AllowReplayAfterReadback() noexcept {
	g_readback_replay = {.allowed = true};
}

bool BufferCache::TakeReplayAfterReadback(uint64_t* begin, uint64_t* end) noexcept {
	const auto replay = std::exchange(g_readback_replay, {});
	*begin            = replay.begin;
	*end              = replay.end;
	return replay.published;
}

void BufferCache::NoteReplayAfterReadback(bool replayed) noexcept {
	(replayed ? g_readback_stats.replayed_after_copy : g_readback_stats.waited_after_copy)
	    .fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::WaitReadbackRelease() {
	m_scheduler.Context().GetGpu().SendReadbackCommandSync([] {});
}

void BufferCache::NoteReplayedRead() {
	g_readback_stats.other_replayed.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteStagedCommandProcessorRead() {
	g_readback_stats.cp_staged.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::LogWriteBlockSummary() {
	auto&      stats = g_write_block_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto faults   = stats.faults.exchange(0, std::memory_order_relaxed);
	const auto blocks   = stats.blocks.exchange(0, std::memory_order_relaxed);
	const auto pages    = stats.pages.exchange(0, std::memory_order_relaxed);
	const auto uploaded = stats.uploaded.exchange(0, std::memory_order_relaxed);
	const auto command  = stats.command.exchange(0, std::memory_order_relaxed);
	const auto segment  = stats.segment.exchange(0, std::memory_order_relaxed);
	const auto gpu      = stats.gpu.exchange(0, std::memory_order_relaxed);
	const auto image    = stats.image.exchange(0, std::memory_order_relaxed);
	const auto buffer   = stats.buffer.exchange(0, std::memory_order_relaxed);
	const auto other    = stats.other.exchange(0, std::memory_order_relaxed);
	const auto opened   = RegionManager::TakeOpenedUploadBytes();
	if (faults == 0 && uploaded == 0) {
		return;
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-write-blocks] summary of the last {:.0f} s: {} guest write faults, {} opened their 64 KiB block ({} clean pages "
	    "marked written with them), {} left to the page path; {:.1f} MiB of buffer uploads; faults by owner, first match: {} in "
	    "a command buffer the CP read, {} elsewhere in a command buffer segment, {} in a block with a page the GPU wrote, {} "
	    "watched by an image or texture, {} in a buffer of the cache, {} other; {:.1f} MiB of pages opened with a block handed "
	    "to uploads\n",
	    static_cast<double>(now - last) / 1e9, faults, blocks, pages, faults - std::min(faults, blocks),
	    static_cast<double>(uploaded) / (1024.0 * 1024.0), command, segment, gpu, image, buffer, other,
	    static_cast<double>(opened) / (1024.0 * 1024.0)));
}

void BufferCache::LogChurn() {
	if (!Common::FrameCensus::Enabled()) return;
	const auto now  = Common::FrameCensus::Now();
	auto       last = g_churn_reported.load(std::memory_order_relaxed);
	if (last == 0) {
		g_churn_reported.store(now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000ull) return;
	g_churn_reported.store(now, std::memory_order_relaxed);
	std::vector<std::pair<uint64_t, ChurnEntry>> rows;
	{
		std::lock_guard lock(g_churn_mutex);
		rows.assign(g_churn.begin(), g_churn.end());
		g_churn.clear();
	}
	{
		auto&      track = RegionManager::s_track;
		const auto take  = [](std::atomic<uint64_t>& value) {
			return static_cast<unsigned long long>(value.exchange(0, std::memory_order_relaxed));
		};
		const auto kept       = take(track.kept);
		const auto rare       = take(track.cleaned_rare);
		const auto revalidate = take(track.cleaned_revalidate);
		const auto gpu        = take(track.cleaned_gpu_written);
		const auto plain      = take(track.cleaned_plain);
		const auto faults     = take(track.faults);
		const auto faults_gpu = take(track.faults_gpu_written);
		const auto faults_bsy = take(track.faults_busy);
		std::fprintf(stderr,
		             "[page-cycle] %.1f s: %llu guest write faults (%llu on pages the GPU once wrote, %llu on pages written "
		             "in two or more recent passes); pages protected again after an upload: %llu outside device passes, "
		             "%llu written too rarely to keep, %llu busy but due a recheck, %llu busy but once written by the GPU; "
		             "%llu page uploads left writable\n",
		             static_cast<double>(now - last) / 1e9, faults, faults_gpu, faults_bsy, plain, rare, revalidate, gpu, kept);
	}
	if (GpuPeekOn()) {
		std::lock_guard lock(m_gpu_peek_mutex);
		std::vector<const GpuPeek*> order;
		for (const auto& peek: m_gpu_peeks) order.push_back(&peek);
		std::sort(order.begin(), order.end(), [](const GpuPeek* a, const GpuPeek* b) { return a->noted > b->noted; });
		std::fprintf(stderr, "[gpu-peek-table] %zu entries; refused in the last period: %llu without a history for the expected "
		             "value, %llu with too short a history\n",
		             m_gpu_peeks.size(), static_cast<unsigned long long>(std::exchange(m_gpu_peek_refused_missing, 0)),
		             static_cast<unsigned long long>(std::exchange(m_gpu_peek_refused_short, 0)));
		for (size_t i = 0; i < order.size() && i < 10; i++) {
			const auto& peek = *order[i];
			std::fprintf(stderr,
			             "[gpu-peek-table]   0x%011llx +%u (shader %016llx): noted %llu times, %u in a row, %u wrong answers at the "
			             "address, value %08x %08x %08x %08x\n",
			             static_cast<unsigned long long>(peek.address), peek.size, static_cast<unsigned long long>(peek.shader),
			             static_cast<unsigned long long>(peek.noted),
			             peek.confirmed, m_gpu_peek_misses.count(peek.address) != 0 ? m_gpu_peek_misses.at(peek.address) : 0u,
			             *reinterpret_cast<const uint32_t*>(peek.bytes.data()),
			             *reinterpret_cast<const uint32_t*>(peek.bytes.data() + 4),
			             *reinterpret_cast<const uint32_t*>(peek.bytes.data() + 8),
			             *reinterpret_cast<const uint32_t*>(peek.bytes.data() + 12));
		}
		for (auto& peek: m_gpu_peeks) peek.noted = 0;
	}
	if (AliasEnabled() && m_emulator_frames != 0) {
		const auto frames = static_cast<double>(m_emulator_frames);
		std::fprintf(stderr,
		             "[emulator-writes] per frame: %.1f distinct addresses on %.1f 16 KiB pages (%.1f of them under a cached "
		             "buffer), %.1f writes to an address already written in the frame\n",
		             static_cast<double>(m_emulator_distinct) / frames, static_cast<double>(m_emulator_pages) / frames,
		             static_cast<double>(m_emulator_cached_pages) / frames, static_cast<double>(m_emulator_rewrites) / frames);
		for (auto& slot: m_emulator_write_sites) {
			if (slot.name == nullptr) break;
			if (slot.count != 0) {
				std::fprintf(stderr, "[emulator-writes]   %-22s %8.1f writes, %9.1f bytes per frame\n", slot.name,
				             static_cast<double>(slot.count) / frames, static_cast<double>(slot.bytes) / frames);
			}
			slot.count = 0;
			slot.bytes = 0;
		}
		m_emulator_frames = m_emulator_distinct = m_emulator_pages = m_emulator_cached_pages = m_emulator_rewrites = 0;
	}
	if (AliasEnabled()) {
		constexpr const char* Kinds[7] = {"not yet considered", "written by the execution thread", "written by the GPU",
		                                  "under an image", "no importable backing", "turned back into a copy",
		                                  "larger than the limit"};
		for (size_t kind = 0; kind < 7; kind++) {
			if (m_alias_copy_uploads[kind] != 0) {
				std::fprintf(stderr, "[alias-buffers]   still copied, %-32s %9.1f MiB in %8llu uploads\n", Kinds[kind],
				             static_cast<double>(m_alias_copy_bytes[kind]) / 1048576.0,
				             static_cast<unsigned long long>(m_alias_copy_uploads[kind]));
			}
		}
		m_alias_copy_bytes.fill(0);
		m_alias_copy_uploads.fill(0);
	}
	if (AliasEnabled()) {
		const auto stats = std::exchange(m_alias_stats, {});
		std::fprintf(stderr,
		             "[alias-buffers] GPU writes into guest memory buffers: %llu, %.1f MiB; guest reads of them: %llu found the "
		             "GPU done, %llu waited\n",
		             static_cast<unsigned long long>(stats.kept_writes),
		             static_cast<double>(stats.kept_write_bytes) / 1048576.0,
		             static_cast<unsigned long long>(stats.reads_ready), static_cast<unsigned long long>(stats.reads_waited));
		std::fprintf(stderr,
		             "[alias-buffers] %u buffers are guest memory (%.1f MiB); in the last %.1f s: %llu made, %llu undone "
		             "for a GPU write and %llu for an emulator write, %llu synchronisations skipped; refused: %llu denied "
		             "earlier, %llu GPU written, %llu under an image, %llu without contiguous backing, %llu by the driver; "
		             "%llu waited for an import, %llu imports requested, %zu imports alive; emulator writes: %llu by the "
		             "execution thread, %llu at GPU completion\n",
		             m_alias_live, static_cast<double>(m_alias_live_bytes) / 1048576.0, static_cast<double>(now - last) / 1e9,
		             static_cast<unsigned long long>(stats.made), static_cast<unsigned long long>(stats.undone_write),
		             static_cast<unsigned long long>(stats.undone_emulator),
		             static_cast<unsigned long long>(stats.skipped_syncs),
		             static_cast<unsigned long long>(stats.refused_denied), static_cast<unsigned long long>(stats.refused_gpu),
		             static_cast<unsigned long long>(stats.refused_image),
		             static_cast<unsigned long long>(stats.refused_backing),
		             static_cast<unsigned long long>(stats.refused_import), static_cast<unsigned long long>(stats.waiting),
		             static_cast<unsigned long long>(stats.chunks), m_host_chunks.size(),
		             static_cast<unsigned long long>(m_alias_execution_writes.exchange(0, std::memory_order_relaxed)),
		             static_cast<unsigned long long>(m_alias_completion_writes.exchange(0, std::memory_order_relaxed)));
	}
	uint64_t live = 0, live_bytes = 0;
	for (const auto& [address, id]: m_buffers) {
		live++;
		live_bytes += m_slot_buffers[id].Size();
	}
	constexpr uint64_t Limits[] = {64ull << 10, 256ull << 10, 1ull << 20, 4ull << 20, 16ull << 20, ~0ull};
	constexpr const char* Labels[] = {"<=64K", "<=256K", "<=1M", "<=4M", "<=16M", ">16M"};
	struct Class { uint64_t buffers = 0, bytes = 0, upload = 0, uploads = 0, readbacks = 0, readback = 0; } classes[6];
	uint64_t upload = 0, readbacks = 0;
	for (const auto& [address, entry]: rows) {
		size_t at = 0;
		while (entry.size > Limits[at]) at++;
		auto& c = classes[at];
		c.buffers++;
		c.bytes     += entry.size;
		c.upload    += entry.upload_bytes;
		c.uploads   += entry.uploads;
		c.readbacks += entry.readbacks;
		c.readback  += entry.readback_bytes;
		upload      += entry.upload_bytes;
		readbacks   += entry.readbacks;
	}
	std::fprintf(stderr, "[buffer-churn] %.1f s: %llu cached buffers, %.1f MiB; %zu touched, %.1f MiB uploaded, %llu readbacks\n",
	             static_cast<double>(now - last) / 1e9, static_cast<unsigned long long>(live),
	             static_cast<double>(live_bytes) / 1048576.0, rows.size(), static_cast<double>(upload) / 1048576.0,
	             static_cast<unsigned long long>(readbacks));
	for (size_t at = 0; at < 6; at++) {
		const auto& c = classes[at];
		if (c.buffers == 0) continue;
		std::fprintf(stderr,
		             "[buffer-churn]   size %-6s %5llu buffers %9.1f MiB in all; uploads %7llu, %9.1f MiB; readbacks %6llu, %8.1f MiB\n",
		             Labels[at], static_cast<unsigned long long>(c.buffers), static_cast<double>(c.bytes) / 1048576.0,
		             static_cast<unsigned long long>(c.uploads), static_cast<double>(c.upload) / 1048576.0,
		             static_cast<unsigned long long>(c.readbacks), static_cast<double>(c.readback) / 1048576.0);
	}
	const auto top = [&](const char* title, auto key) {
		std::sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) { return key(a.second) > key(b.second); });
		for (size_t i = 0; i < rows.size() && i < 30 && key(rows[i].second) != 0; i++) {
			const auto& [address, entry] = rows[i];
			static constexpr const char* Reasons[] = {"not considered", "execution thread wrote", "GPU wrote", "under an image",
			                                          "no backing",     "turned back",            "too large"};
			size_t reason = 0;
			for (auto page = address >> CACHING_PAGEBITS; reason == 0 && page <= (address + entry.size - 1) >> CACHING_PAGEBITS;
			     page++) {
				if (const auto it = m_alias_denial_reasons.find(page); it != m_alias_denial_reasons.end()) reason = it->second;
			}
			const auto* owner  = m_page_table.Find(address >> PageTable::kPageBits);
			const auto* buffer = owner != nullptr && *owner ? GetBufferIfLive(*owner) : nullptr;
			std::fprintf(stderr,
			             "[buffer-churn]   %s %2zu: guest 0x%011llx size %8.1f KiB; %6u uploads %9.1f MiB (%.2fx its size each); "
			             "%5u readbacks %7.1f KiB (%u for a write); GPU writes: %u bound %.1f MiB, %u by device address; "
			             "%u execution thread writes %.1f KiB; %s%s%s\n",
			             title, i + 1, static_cast<unsigned long long>(address), static_cast<double>(entry.size) / 1024.0,
			             entry.uploads, static_cast<double>(entry.upload_bytes) / 1048576.0,
			             entry.uploads != 0 ? static_cast<double>(entry.upload_bytes) / static_cast<double>(entry.uploads) /
			                                      static_cast<double>(entry.size)
			                                : 0.0,
			             entry.readbacks, static_cast<double>(entry.readback_bytes) / 1024.0, entry.write_faults,
			             entry.bound_writes, static_cast<double>(entry.bound_bytes) / 1048576.0, entry.address_writes,
			             entry.emulator, static_cast<double>(entry.emulator_bytes) / 1024.0,
			             buffer != nullptr && buffer->IsHostMemory() ? "guest memory" : Reasons[reason < 7 ? reason : 0],
			             NeverGpuWritten(address, entry.size) ? "" : ", GPU written at some time",
			             m_gpu_modified_ranges.Intersects(address, entry.size) ? ", GPU bytes now" : "");
		}
	};
	top("most uploaded ", [](const ChurnEntry& e) { return e.upload_bytes; });
	top("most read back", [](const ChurnEntry& e) { return uint64_t {e.readbacks}; });
	LogReadbackCensus();
	LogEagerStats();
	LogUploadSync();
}

void BufferCache::LogReadbackSummary() {
	LogGpuPeeks();
	LogWriteBlockSummary();
	BdaSubmissionSync::Log();
	auto&      stats = g_readback_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto cp_reads    = stats.cp_reads.exchange(0, std::memory_order_relaxed);
	if (PrivateReadback::Enabled()) {
		PrivateReadback::ReportAllocations();
		std::fprintf(stderr, "[private-mapped] reads=%" PRIu64 " regions=%" PRIu64 " bytes=%" PRIu64 " mismatches=%" PRIu64 "\n",
		             private_reads.load(), private_regions.load(), private_bytes.load(), private_mismatches.load());
	}
	if (ExecutorHostReadbackEnabled()) {
		const auto attempts = stats.exec_host_attempts.exchange(0, std::memory_order_relaxed);
		const auto released = stats.exec_host_released.exchange(0, std::memory_order_relaxed);
		std::fprintf(stderr, "[exec-host-readback] attempts=%" PRIu64 " released=%" PRIu64 "\n", attempts, released);
	}
	if (LimitFaultReadAhead()) {
		const auto cuts = stats.fault_read_ahead_cuts.exchange(0, std::memory_order_relaxed);
		std::fprintf(stderr, "[readback-ahead] exec read faults with a shorter optional range: %" PRIu64 "\n", cuts);
	}
	const auto other_reads = stats.other_reads.exchange(0, std::memory_order_relaxed);
	const auto cp_ns       = stats.cp_ns.exchange(0, std::memory_order_relaxed);
	const auto other_ns    = stats.other_ns.exchange(0, std::memory_order_relaxed);
	const auto ordered     = stats.cp_ordered.exchange(0, std::memory_order_relaxed);
	const auto ordered_ns  = stats.cp_ordered_ns.exchange(0, std::memory_order_relaxed);
	const auto not_waited  = stats.cp_not_waited.exchange(0, std::memory_order_relaxed);
	const auto gpu_bytes   = stats.other_gpu_bytes.exchange(0, std::memory_order_relaxed);
	const auto false_share = stats.other_false_sharing.exchange(0, std::memory_order_relaxed);
	const auto staged      = stats.cp_staged.exchange(0, std::memory_order_relaxed);
	const auto replayed    = stats.other_replayed.exchange(0, std::memory_order_relaxed);
	const auto dispatch_ns     = stats.other_dispatch_ns.exchange(0, std::memory_order_relaxed);
	const auto wait_ns         = stats.other_wait_ns.exchange(0, std::memory_order_relaxed);
	const auto release_ns      = stats.other_release_ns.exchange(0, std::memory_order_relaxed);
	const auto self_release_ns = stats.other_self_release_ns.exchange(0, std::memory_order_relaxed);
	const auto async_rel       = stats.released_async.exchange(0, std::memory_order_relaxed);
	const auto replayed_cp     = stats.replayed_after_copy.exchange(0, std::memory_order_relaxed);
	const auto waited_cp       = stats.waited_after_copy.exchange(0, std::memory_order_relaxed);
	const auto rb_transfer     = stats.transfer_started.exchange(0, std::memory_order_relaxed);
	const auto rb_gt_sub       = stats.transfer_gt_submitted.exchange(0, std::memory_order_relaxed);
	const auto rb_no_slot      = stats.fallback_no_slot.exchange(0, std::memory_order_relaxed);
	const auto rb_fb_gfx       = stats.fallback_graphics.exchange(0, std::memory_order_relaxed);
	const auto rb_join_pre     = stats.joined_pre_dispatch.exchange(0, std::memory_order_relaxed);
	const auto rb_join_in      = stats.joined_in_dispatch.exchange(0, std::memory_order_relaxed);
	const auto rb_self_r       = stats.self_released_read.exchange(0, std::memory_order_relaxed);
	const auto rb_self_w       = stats.self_released_write.exchange(0, std::memory_order_relaxed);
	const auto rb_aborted      = stats.release_aborted_rewrote.exchange(0, std::memory_order_relaxed);
	const auto rb_pred_waits   = stats.predecessor_waits.exchange(0, std::memory_order_relaxed);
	const auto wm_hits         = stats.written_memo_hits.exchange(0, std::memory_order_relaxed);
	const auto wm_bypassed     = stats.written_memo_bypassed.exchange(0, std::memory_order_relaxed);
	const auto host_fast_rel   = stats.host_fast_released.exchange(0, std::memory_order_relaxed);
	const auto host_fast_wait  = stats.host_fast_waited.exchange(0, std::memory_order_relaxed);
	const auto dma_alias       = stats.dma_alias_made.exchange(0, std::memory_order_relaxed);
	// Diagnostic (SAROS_JOURNAL_DUMP=n): writes the journal of renderer writes and guest faults after n summaries.
	static int journal_left = [] {
		const char* value = std::getenv("SAROS_JOURNAL_DUMP");
		return value == nullptr ? 0 : std::atoi(value);
	}();
	if (journal_left > 0 && --journal_left == 0) {
		Common::WriteJournal::Dump(0, 0);
	}
	if (cp_reads + other_reads + staged + replayed == 0) {
		return;
	}
	const auto seconds = [](uint64_t ns) { return static_cast<double>(ns) / 1e9; };
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-readback] summary of the last {:.0f} s: command processor {} readbacks in {:.3f} s ({} after the "
	    "operations it is ordered after only, {:.3f} s waiting for them, {} operations not waited for), {} register "
	    "tables read without a fault; other threads {} readbacks in {:.3f} s ({} of faulted reads on bytes the GPU "
	    "wrote, {} on other bytes of a GPU written page, {} on other bytes replayed on the backing view without a readback; "
	    "{:.3f} s handing them to the execution thread, {:.3f} s waiting for the GPU copy, {:.3f} s releasing them through "
	    "the execution thread, {:.3f} s self-releasing; {} released without waiting, the faulted instruction replayed on "
	    "the copy {} times and waiting for the release {} times){}\n"
	    "[kyty-readback-opt] transfer={} (gt_sub={}) fb_noslot={} fb_gfx={} join_pre={} join_in={} self_r={} self_w={} "
	    "aborted={} pred_waits={} wm_hits={} wm_bypassed={} host_fast={} (waited={}) dma_alias={}\n",
	    seconds(static_cast<uint64_t>(now - last)), cp_reads, seconds(cp_ns), ordered, seconds(ordered_ns), not_waited,
	    staged, other_reads, seconds(other_ns), gpu_bytes, false_share, replayed, seconds(dispatch_ns), seconds(wait_ns),
	    seconds(release_ns), seconds(self_release_ns), async_rel, replayed_cp, waited_cp,
	    stats.line_overflow.load(std::memory_order_relaxed) ? "; GPU line table overflowed" : "",
	    rb_transfer, rb_gt_sub, rb_no_slot, rb_fb_gfx, rb_join_pre, rb_join_in, rb_self_r, rb_self_w,
	    rb_aborted, rb_pred_waits, wm_hits, wm_bypassed, host_fast_rel, host_fast_wait, dma_alias));
}

bool BufferCache::HasActiveReadbackTicket(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return false;
	}
	const auto      begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto      end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_active_tickets_mutex);
	for (const auto& ticket: m_active_tickets) {
		if (ticket->Overlaps(begin, end)) {
			return true;
		}
	}
	return false;
}

std::shared_ptr<BufferCache::ReadbackTicket> BufferCache::FindOverlappingTicket(uint64_t begin,
                                                                                uint64_t end,
                                                                                bool     is_write) {
	std::lock_guard lock(m_active_tickets_mutex);
	for (const auto& ticket: m_active_tickets) {
		if (ticket->Overlaps(begin, end)) {
			if (is_write) {
				ticket->MarkWantsWrite(begin, end);
			}
			return ticket;
		}
	}
	return nullptr;
}

std::vector<std::shared_ptr<BufferCache::ReadbackTicket>> BufferCache::CollectOverlappingTickets(
    uint64_t begin, uint64_t end) {
	std::vector<std::shared_ptr<ReadbackTicket>> result;
	std::lock_guard                              lock(m_active_tickets_mutex);
	for (const auto& ticket: m_active_tickets) {
		if (ticket->Overlaps(begin, end)) {
			result.push_back(ticket);
		}
	}
	return result;
}

void BufferCache::WaitActiveReadbackTickets(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	const auto begin   = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end     = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto tickets = CollectOverlappingTickets(begin, end);
	for (const auto& ticket: tickets) {
		ticket->WaitForState(ReadbackTicket::Released);
	}
}

void BufferCache::WaitActiveReadbackCopies(vk::Buffer buffer) {
	std::vector<std::shared_ptr<ReadbackTicket>> matching;
	{
		std::lock_guard lock(m_active_tickets_mutex);
		for (const auto& ticket: m_active_tickets) {
			if (std::find(ticket->sources.begin(), ticket->sources.end(), buffer) !=
			    ticket->sources.end()) {
				matching.push_back(ticket);
			}
		}
	}
	for (const auto& ticket: matching) {
		ticket->WaitForState(ReadbackTicket::CopyDone);
	}
}

void BufferCache::WaitAllActiveReadbackTickets() {
	std::vector<std::shared_ptr<ReadbackTicket>> all;
	{
		std::lock_guard lock(m_active_tickets_mutex);
		all = m_active_tickets;
	}
	for (const auto& ticket: all) {
		ticket->WaitForState(ReadbackTicket::Released);
	}
}

void BufferCache::ClearGpuLinePageLocked(uint64_t page_vaddr) noexcept {
	const auto page_end = page_vaddr + TRACKER_PAGE_SIZE;
	for (auto& range: m_gpu_line_memo) {
		const auto range_end = range.end.load(std::memory_order_acquire);
		if (range_end != 0 && page_vaddr < range_end &&
		    range.begin.load(std::memory_order_relaxed) < page_end) {
			range.end.store(0, std::memory_order_release);
		}
	}
	const auto page = page_vaddr >> 12u;
	const auto key  = page + 1;
	for (size_t probe = 0; probe < GpuLineProbes; ++probe) {
		auto&      slot    = m_gpu_line_slots[(static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 40u) + probe) % GpuLineSlots];
		const auto current = slot.page.load(std::memory_order_acquire);
		if (current == key) {
			slot.current.store(0, std::memory_order_release);
			break;
		}
		if (current == 0) {
			break;
		}
	}
}

void BufferCache::TryReleaseTicketPages(const std::shared_ptr<ReadbackTicket>& ticket) {
	auto&    pages         = ticket->pages;
	uint64_t released_read = 0;
	uint64_t released_wr   = 0;
	uint64_t aborted       = 0;
	for (size_t i = 0; i < pages.size();) {
		auto*  region = pages[i].region;
		size_t j      = i + 1;
		while (j < pages.size() && pages[j].region == region) {
			++j;
		}
		Common::SmallVector<RegionManager::ReadbackPageRelease, 32> batch;
		for (size_t k = i; k < j; ++k) {
			batch.push_back({
			    .page         = pages[k].page_index,
			    .expected_gen = pages[k].expected_gen,
			    .wants_write  = ticket->wants_write[k].load(std::memory_order_acquire) != 0,
			});
		}
		region->ReleaseReadbackPages(
		    std::span<RegionManager::ReadbackPageRelease>(batch.data(), batch.size()),
		    [this](uint64_t page_vaddr) { ClearGpuLinePageLocked(page_vaddr); });
		const auto* batch_data = batch.data();
		for (size_t k = 0; k < batch.size(); ++k) {
			pages[i + k].released   = batch_data[k].released;
			pages[i + k].cpu_marked = batch_data[k].cpu_marked;
			if (!batch_data[k].released) {
				++aborted;
			} else if (batch_data[k].cpu_marked) {
				++released_wr;
			} else {
				++released_read;
			}
		}
		region->EndInFlightReadback();
		i = j;
	}
	if (released_read != 0) {
		g_readback_stats.self_released_read.fetch_add(released_read, std::memory_order_relaxed);
	}
	if (released_wr != 0) {
		g_readback_stats.self_released_write.fetch_add(released_wr, std::memory_order_relaxed);
	}
	if (aborted != 0) {
		g_readback_stats.release_aborted_rewrote.fetch_add(aborted, std::memory_order_relaxed);
	}
	{
		std::lock_guard lock(m_active_tickets_mutex);
		std::erase(m_active_tickets, ticket);
	}
	ticket->AdvanceState(ReadbackTicket::Released);
}

bool BufferCache::TryFastHostReadback(uint64_t req_begin, uint64_t req_end, bool is_write, bool include_neighbors) {
	if (req_begin >= req_end ||
	    req_begin / TRACKER_REGION_SIZE != (req_end - 1) / TRACKER_REGION_SIZE) {
		return false;
	}
	auto* region = m_memory_tracker.FindRegion(req_begin);
	if (region == nullptr) {
		return false;
	}
	const auto   req_first = static_cast<size_t>((req_begin - region->CpuAddr()) / TRACKER_PAGE_SIZE);
	const auto   req_last  = static_cast<size_t>((req_end - region->CpuAddr()) / TRACKER_PAGE_SIZE);
	auto&        master    = m_scheduler.GetMasterSemaphore();
	const auto   started   = SteadyNs();
	bool         waited    = false;
	for (int attempt = 0; attempt < 2; ++attempt) {
		const auto known     = master.KnownGpuTick();
		uint64_t   needed    = 0;
		uint64_t   rel_begin = 0;
		uint64_t   rel_end   = 0;
		uint64_t   max_tick  = 0;
		const auto status    = region->TryReleaseReadyHostPages(
		    req_first, req_last, known, is_write, needed, rel_begin, rel_end, max_tick,
		    [this](uint64_t page_vaddr) { ClearGpuLinePageLocked(page_vaddr); }, include_neighbors);
		if (status == RegionManager::HostReleaseStatus::Released) {
			if (rel_begin < rel_end) {
				{
					std::lock_guard lock(m_self_released_host_mutex);
					m_self_released_host_ranges.push_back({rel_begin, rel_end, max_tick});
				}
				m_has_self_released_host.store(true, std::memory_order_release);
			}
			g_readback_stats.host_fast_released.fetch_add(1, std::memory_order_relaxed);
			(waited ? g_readback_stats.other_wait_ns : g_readback_stats.other_self_release_ns)
			    .fetch_add(static_cast<uint64_t>(SteadyNs() - started), std::memory_order_relaxed);
			return true;
		}
		if (status == RegionManager::HostReleaseStatus::Fallback || attempt == 1) {
			return false;
		}
		if (needed >= m_scheduler.CurrentTick()) {
			return false;
		}
		master.Refresh();
		if (!master.IsFree(needed)) {
			waited = true;
			g_readback_stats.host_fast_waited.fetch_add(1, std::memory_order_relaxed);
			master.Wait(needed);
		}
	}
	return false;
}

void BufferCache::DrainSelfReleasedHostRanges() {
	if (!m_has_self_released_host.load(std::memory_order_acquire)) {
		return;
	}
	std::vector<SelfReleasedHostRange> released;
	{
		std::lock_guard lock(m_self_released_host_mutex);
		released.swap(m_self_released_host_ranges);
		m_has_self_released_host.store(false, std::memory_order_relaxed);
	}
	if (released.empty()) {
		return;
	}
	struct ClearRange {
		uint64_t start;
		uint64_t end;
	};
	for (const auto& item: released) {
		if (item.begin >= item.end) {
			continue;
		}
		Common::SmallVector<ClearRange, 32> to_clear;
		m_gpu_modified_ranges.ForEachInRange(item.begin, item.end - item.begin,
		                                     [&](uint64_t start, uint64_t end) {
			                                     for (const auto& [pending, bytes]: m_pending_writes) {
				                                     if (pending < end && start < pending + bytes) {
					                                     return;
				                                     }
			                                     }
			                                     const auto latest = m_write_ticks.Latest(start, end);
			                                     if (latest <= item.tick) {
				                                     to_clear.push_back({start, end});
			                                     }
		                                     });
		for (const auto& [start, end]: to_clear) {
			if (m_gpu_modified_ranges.Subtract(start, end - start)) {
				NoteGpuModifiedChange(start, end - start, false);
				ForgetCurrentGpuLines(start, end - start);
			}
			ForgetColorMetadataChecks(start, end - start);
		}
	}
}

void BufferCache::ReadMemoryAsyncTimed(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault,
                                       bool command_processor, bool skip_ordered_wait) {
	auto&      gpu            = m_scheduler.Context().GetGpu();
	const bool ordered        = command_processor && GuestGpu::OrderedReadbacks() && !skip_ordered_wait;
	const bool readback_queue = !command_processor || ordered || skip_ordered_wait;
	const auto req_begin      = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto req_end        = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (FastHostReadbackEnabled() && guest_fault && !command_processor &&
	    !HasActiveReadbackTicket(req_begin, req_end - req_begin) &&
	    TryFastHostReadback(req_begin, req_end, is_write)) {
		return;
	}
	ReadbackTally* census_tally  = nullptr;
	const char*    census_thread = Common::FrameCensus::t_thread_faults != nullptr
	                                   ? Common::FrameCensus::t_thread_faults->name
	                                   : "first fault of a thread";
	struct CensusGuard {
		ReadbackTally*& tally;
		int64_t         started;
		~CensusGuard() {
			if (tally != nullptr) {
				tally->ns.fetch_add(static_cast<uint64_t>(SteadyNs() - started), std::memory_order_relaxed);
			}
		}
	} census_guard {census_tally, SteadyNs()};
	if (ordered) {
		const auto started = SteadyNs();
		const auto skipped = gpu.WaitForOrderedOperations(req_begin, req_end + ReadAheadLimit);
		auto&      stats   = g_readback_stats;
		stats.cp_ordered.fetch_add(1, std::memory_order_relaxed);
		stats.cp_ordered_ns.fetch_add(static_cast<uint64_t>(SteadyNs() - started), std::memory_order_relaxed);
		stats.cp_not_waited.fetch_add(skipped, std::memory_order_relaxed);
	}
	if (command_processor && FastHostReadbackEnabled() &&
	    !HasActiveReadbackTicket(req_begin, req_end - req_begin) &&
	    TryFastHostReadback(req_begin, req_end, is_write)) {
		return;
	}
	auto&      split      = g_readback_stats;
	const auto note_split = [&](std::atomic<uint64_t>& counter, int64_t since) {
		if (!command_processor) {
			counter.fetch_add(static_cast<uint64_t>(SteadyNs() - since), std::memory_order_relaxed);
		}
	};
	for (;;) {
		if (auto joined = FindOverlappingTicket(req_begin, req_end, is_write)) {
			const auto wait_start = SteadyNs();
			joined->WaitForState(ReadbackTicket::Released);
			note_split(split.other_wait_ns, wait_start);
			split.joined_pre_dispatch.fetch_add(1, std::memory_order_relaxed);
			if (joined->CoversReleased(req_begin, req_end, is_write)) {
				return;
			}
			if (is_write && joined->CoversReleased(req_begin, req_end, false)) {
				bool still_gpu = false;
				m_memory_tracker.InvalidateRegion(vaddr, size, [&still_gpu] { still_gpu = true; });
				if (!still_gpu) {
					return;
				}
			}
			continue;
		}
		uint64_t                        tick        = 0;
		uint64_t                        read_size   = size;
		uint64_t                        pages_begin = 0;
		uint64_t                        pages_end   = 0;
		ReadbackQueueRead               queue_read;
		std::shared_ptr<ReadbackTicket> joined_in_dispatch;
		const auto                      dispatch_start = SteadyNs();
		gpu.SendReadbackCommandSync([&] {
			DrainSelfReleasedHostRanges();
			CommitWriteTicksOnSubmit();
			if (is_write && !IsRegionRegistered(vaddr, size)) {
				return;
			}
			if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
				return;
			}
			if (auto existing = FindOverlappingTicket(req_begin, req_end, is_write)) {
				joined_in_dispatch = std::move(existing);
				return;
			}
			auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
			const uint32_t alias_rb_level = AliasReadbackBuffersLevel();
			if ((!command_processor || alias_rb_level >= 3u) && alias_rb_level != 0u && AliasEnabled() && AliasGpuWrites() &&
			    !buffer.IsHostMemory() &&
			    (buffer.alias_had_dma_copy_write || alias_rb_level >= 2u) &&
			    !buffer.alias_had_large_shader_write && !buffer.alias_readback_candidate &&
			    buffer.Size() <= AliasReadbackMaxSize() && buffer.CpuAddress() != 0) {
				buffer.alias_readback_candidate = true;
				if (alias_rb_level >= 2u && !buffer.alias_queued && GuestGpu::IsGpuThread()) {
					buffer.alias_queued = true;
					m_alias_requests.push_back({buffer.CpuAddress(), buffer.Size()});
				}
			}
			read_size    = guest_fault ? ReadAheadSize(buffer, vaddr, size) : size;
			if (command_processor && read_size != 0 && read_size <= 64ull * 1024ull) {
				NoteRecentCommandRead(vaddr, read_size);
			}
			if (Common::FrameCensus::Enabled()) NoteChurnReadback(buffer, read_size, is_write);
			if (Common::FrameCensus::Enabled() && command_processor && read_size >= 4096) {
				std::fprintf(stderr, "[fetch-read] tick=%llu bytes=%llu\n", static_cast<unsigned long long>(m_scheduler.CurrentTick()),
				             static_cast<unsigned long long>(read_size));
			}
			if (Common::FrameCensus::Enabled() && command_processor) {
				census_tally = TallyReadback("kytyGpu (command processor)", vaddr, read_size, buffer.CpuAddress(), buffer.Size(), is_write,
				                             m_scheduler.GetMasterSemaphore().KnownGpuTick());
			}
			if (Common::FrameCensus::Enabled() && guest_fault && !command_processor) {
				census_tally = TallyReadback(m_memory_tracker.AnyDeviceAddressNoted(
				                                 Common::AlignDown(vaddr, TRACKER_PAGE_SIZE),
				                                 Common::AlignUp(vaddr + read_size, TRACKER_PAGE_SIZE) -
				                                     Common::AlignDown(vaddr, TRACKER_PAGE_SIZE))
				                                 ? (std::string(census_thread) + " [noted]").c_str()
				                                 : census_thread,
				                             vaddr, read_size, buffer.CpuAddress(), buffer.Size(), is_write,
				                             m_scheduler.GetMasterSemaphore().KnownGpuTick());
			}
			pages_begin  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			pages_end    = Common::AlignUp(vaddr + read_size, TRACKER_PAGE_SIZE);
			if (guest_fault && !command_processor && EagerReadbackOn()) {
				NoteEagerPages(pages_begin, pages_end, pages_end);
			}
			tick         = InFlightReadbackTick(pages_begin, pages_end);
			NoteReadbackWait(pages_begin, pages_end, false,
			                 m_write_ticks.Latest(pages_begin, pages_end) >= m_scheduler.CurrentTick());
			static const bool readback_batch_all = [] {
				const char* value = std::getenv("KYTY_READBACK_BATCH_ALL");
				return value != nullptr && value[0] == '1';
			}();
			const bool guest_read     = guest_fault && !is_write;
			const bool want_followers = guest_read || (guest_fault && readback_batch_all);
			if (guest_read && !command_processor) {
				(m_gpu_modified_ranges.Intersects(vaddr, size) ? g_readback_stats.other_gpu_bytes
				                                               : g_readback_stats.other_false_sharing)
				    .fetch_add(1, std::memory_order_relaxed);
			}
			if (buffer.IsHostMemory()) {
				uint64_t host_vaddr = vaddr;
				uint64_t host_size  = read_size;
				if (guest_fault && pages_begin > buffer.CpuAddress()) {
					const auto known      = m_scheduler.GetMasterSemaphore().KnownGpuTick();
					const auto back_limit = std::max(
					    buffer.CpuAddress(),
					    pages_begin > 64u * 1024u ? pages_begin - 64u * 1024u : uint64_t {0});
					uint64_t back = pages_begin;
					while (back > back_limit) {
						const uint64_t prev = back - TRACKER_PAGE_SIZE;
						if (!m_memory_tracker.MayBeGpuModified(prev, TRACKER_PAGE_SIZE) ||
						    !m_gpu_modified_ranges.Intersects(prev, TRACKER_PAGE_SIZE)) {
							break;
						}
						uint64_t latest = 0;
						bool     pend   = false;
						m_gpu_modified_ranges.ForEachInRange(prev, TRACKER_PAGE_SIZE,
						                                     [&](uint64_t s, uint64_t e) {
							                                     latest = std::max(latest, m_write_ticks.Latest(s, e));
							                                     for (const auto& [p, b]: m_pending_writes) {
								                                     pend |= p < e && s < p + b;
							                                     }
						                                     });
						if (pend || latest == 0 || latest > known) {
							break;
						}
						back = prev;
					}
					if (back < pages_begin) {
						pages_begin = back;
						host_vaddr  = back;
						host_size   = pages_end - pages_begin;
					}
				}
				tick = std::max(tick, GuestMemoryReadbackTick(buffer, host_vaddr, host_size, pages_begin, pages_end));
			} else if (tick == 0 && readback_queue &&
			    StartReadbackQueueRead(buffer, vaddr, read_size, pages_begin, pages_end, queue_read,
			                           want_followers, is_write, req_begin, req_end)) {
				tick = queue_read.recorded;
			} else if (DownloadBufferMemory<true>(buffer, vaddr, read_size)) {
				const auto recorded = m_scheduler.CurrentTick();
				m_inflight_readbacks.push_back({pages_begin, pages_end, recorded});
				tick = std::max(tick, recorded);
				split.fallback_graphics.fetch_add(1, std::memory_order_relaxed);
			}
			if (want_followers) {
				NoteGuestReadPages(req_begin, req_end);
			}
			if (tick == 0) {
				ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
				return;
			}
			if (queue_read.slot == nullptr && tick >= m_scheduler.CurrentTick()) {
				m_scheduler.Flush();
			}
		});
		note_split(split.other_dispatch_ns, dispatch_start);
		if (joined_in_dispatch) {
			const auto wait_start = SteadyNs();
			joined_in_dispatch->WaitForState(ReadbackTicket::Released);
			note_split(split.other_wait_ns, wait_start);
			split.joined_in_dispatch.fetch_add(1, std::memory_order_relaxed);
			if (joined_in_dispatch->CoversReleased(req_begin, req_end, is_write)) {
				return;
			}
			if (is_write && joined_in_dispatch->CoversReleased(req_begin, req_end, false)) {
				bool still_gpu = false;
				m_memory_tracker.InvalidateRegion(vaddr, size, [&still_gpu] { still_gpu = true; });
				if (!still_gpu) {
					return;
				}
			}
			continue;
		}
		if (tick == 0) {
			return;
		}
		const auto wait_start = SteadyNs();
		if (queue_read.slot != nullptr) {
			FinishReadbackQueueRead(queue_read);
			note_split(split.other_wait_ns, wait_start);
			const auto release_start = SteadyNs();
			TryReleaseTicketPages(queue_read.ticket);
			note_split(split.other_self_release_ns, release_start);
			if (queue_read.ticket->CoversReleased(req_begin, req_end, is_write)) {
				return;
			}
			if (is_write && queue_read.ticket->CoversReleased(req_begin, req_end, false)) {
				bool still_gpu = false;
				m_memory_tracker.InvalidateRegion(vaddr, size, [&still_gpu] { still_gpu = true; });
				if (!still_gpu) {
					return;
				}
			}
			if (!is_write && !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
				return;
			}
			continue;
		}
		const bool replay_after = g_readback_replay.allowed && !is_write && !command_processor;
		const auto release      = [&](Common::UniqueFunction<void>&& operation) {
			const auto release_start = SteadyNs();
			if (replay_after && gpu.PostReadbackCommand(std::move(operation))) {
				g_readback_replay.published = true;
				g_readback_replay.begin     = vaddr;
				g_readback_replay.end       = vaddr + read_size;
				split.released_async.fetch_add(1, std::memory_order_relaxed);
			} else {
				gpu.SendReadbackCommandSync(std::move(operation));
			}
			note_split(split.other_release_ns, release_start);
		};
		m_scheduler.GetMasterSemaphore().Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		note_split(split.other_wait_ns, wait_start);
		release([this, vaddr, size, pages_begin, pages_end, tick, is_write] {
			ReleaseReadback(vaddr, size, pages_begin, pages_end, tick, is_write);
		});
		return;
	}
}

// A guest thread came for bytes the GPU wrote into a buffer that is guest memory.  Nothing is copied: the
// result is the tick of the last write to wait for, or 0 when the GPU is done with them.
uint64_t BufferCache::GuestMemoryReadbackTick(Buffer& buffer, uint64_t vaddr, uint64_t size, uint64_t pages_begin,
                                              uint64_t pages_end) {
	uint64_t needed  = 0;
	bool     unknown = false;
	m_gpu_modified_ranges.ForEachInRange(pages_begin, pages_end - pages_begin, [&](uint64_t start, uint64_t end) {
		const auto latest = m_write_ticks.Latest(start, end);
		if (latest == UINT64_MAX) {
			unknown = true;
		} else {
			needed = std::max(needed, latest);
		}
		for (const auto& [pending, bytes]: m_pending_writes) {
			unknown |= pending < end && start < pending + bytes;
		}
	});
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	CollectDownloadCopies(buffer, vaddr, size, copies, total_size);
	if (unknown) {
		needed = m_scheduler.CurrentTick();
	}
	if (needed == 0) {
		return 0;
	}
	auto& master = m_scheduler.GetMasterSemaphore();
	if (!master.IsFree(needed)) {
		master.Refresh();
	}
	if (master.IsFree(needed)) {
		m_alias_stats.reads_ready++;
		return 0;
	}
	m_alias_stats.reads_waited++;
	m_memory_tracker.ClearHostGpuDirty(pages_begin, pages_end - pages_begin);
	m_inflight_readbacks.push_back({pages_begin, pages_end, needed});
	return needed;
}

void BufferCache::NoteGuestReadPages(uint64_t pages_begin, uint64_t pages_end) {
	const auto read = ++m_guest_reads;
	for (auto page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		auto found = std::ranges::find(m_guest_read_pages, page, &GuestReadPage::page);
		if (found == m_guest_read_pages.end()) {
			if (m_guest_read_pages.size() >= MaxGuestReadPages) {
				found = std::ranges::min_element(m_guest_read_pages, {}, &GuestReadPage::read);
			} else {
				found = m_guest_read_pages.emplace(m_guest_read_pages.end());
			}
			found->page = page;
		}
		found->read = read;
	}
	return;
}

bool BufferCache::StartReadbackQueueRead(const Buffer& buffer, uint64_t vaddr, uint64_t size,
                                         uint64_t pages_begin, uint64_t pages_end,
                                         ReadbackQueueRead& read, bool followers,
                                         bool is_write, uint64_t req_begin, uint64_t req_end) {
	if (!m_graphics.readback_queue || buffer.IsHostMemory()) {
		return false;
	}
	static const bool skip_unnoted = [] {
		const char* value = std::getenv("KYTY_READBACK_SKIP_UNNOTED");
		return value != nullptr && value[0] == '1';
	}();
	const bool device_address =
	    !skip_unnoted || m_memory_tracker.AnyDeviceAddressNoted(pages_begin, pages_end - pages_begin);
	if (device_address && m_device_address_pending) {
		return false;
	}
	const auto current_tick = m_scheduler.CurrentTick();
	uint64_t   needed       = device_address ? m_device_address_tick : 0;
	bool       unknown      = false;
	bool       written      = false;
	m_gpu_modified_ranges.ForEachInRange(pages_begin, pages_end - pages_begin, [&](uint64_t start,
	                                                                              uint64_t end) {
		const auto latest = m_write_ticks.Latest(start, end);
		unknown |= latest == UINT64_MAX;
		needed  = std::max(needed, latest);
		written = true;
		for (const auto& [pending, bytes]: m_pending_writes) {
			unknown |= pending < end && start < pending + bytes;
		}
	});
	if (!written || unknown || needed >= current_tick) {
		return false;
	}
	ReadbackQueueSlot* slot = nullptr;
	for (auto& candidate: m_readback_slots) {
		if (!candidate.busy.load(std::memory_order_acquire)) {
			slot = &candidate;
			break;
		}
	}
	if (slot == nullptr) {
		g_readback_stats.fallback_no_slot.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	read.copies.clear();
	read.followers.clear();
	read.total_size = 0;
	CollectDownloadCopies(buffer, vaddr, size, read.copies, read.total_size);
	if (read.copies.empty()) {
		return false;
	}
	if (followers) {
		static const bool readback_batch_all = [] {
			const char* value = std::getenv("KYTY_READBACK_BATCH_ALL");
			return value != nullptr && value[0] == '1';
		}();
		const auto try_add_follower = [&](uint64_t page, const Buffer& other) {
			const auto end = page + TRACKER_PAGE_SIZE;
			if ((page < pages_end && pages_begin < end) ||
			    !m_memory_tracker.MayBeGpuModified(page, TRACKER_PAGE_SIZE) ||
			    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) ||
			    InFlightReadbackTick(page, end) != 0 ||
			    HasActiveReadbackTicket(page, TRACKER_PAGE_SIZE) ||
			    m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) ||
			    !other.IsInBounds(page, TRACKER_PAGE_SIZE)) {
				return;
			}
			for (const auto& existing: read.followers) {
				if (existing.page == page) return;
			}
			uint64_t latest       = m_device_address_tick;
			bool     page_unknown = false;
			m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE,
			                                     [&](uint64_t start, uint64_t finish) {
				                                     const auto tick = m_write_ticks.Latest(start, finish);
				                                     page_unknown |= tick == UINT64_MAX;
				                                     latest = std::max(latest, tick);
				                                     for (const auto& [pending, bytes]: m_pending_writes) {
					                                     page_unknown |=
					                                         pending < finish && start < pending + bytes;
				                                     }
			                                     });
			if (page_unknown || latest >= current_tick ||
			    (latest > needed && !m_scheduler.IsFree(latest))) {
				return;
			}
			auto& follower = read.followers.emplace_back();
			CollectDownloadCopies(other, page, TRACKER_PAGE_SIZE, follower.copies, read.total_size);
			if (follower.copies.empty()) {
				read.followers.pop_back();
				return;
			}
			follower.page           = page;
			follower.buffer_address = other.CpuAddress();
			follower.source         = other.Handle();
			needed                  = std::max(needed, latest);
		};
		if (readback_batch_all && pages_begin > buffer.CpuAddress()) {
			const uint64_t back_limit =
			    std::max(buffer.CpuAddress(),
			             pages_begin > 64u * 1024u ? pages_begin - 64u * 1024u : uint64_t {0});
			for (uint64_t page = pages_begin - TRACKER_PAGE_SIZE;; page -= TRACKER_PAGE_SIZE) {
				try_add_follower(page, buffer);
				if (page <= back_limit || page < TRACKER_PAGE_SIZE) break;
			}
		}
		std::erase_if(m_guest_read_pages, [&](const GuestReadPage& entry) {
			return entry.read + GuestReadPageLifetime < m_guest_reads;
		});
		for (const auto& entry: m_guest_read_pages) {
			const auto page  = entry.page;
			const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
			if (owner == nullptr || !*owner) {
				continue;
			}
			try_add_follower(page, m_slot_buffers[*owner]);
		}
	}
	auto& queue  = slot->queue;
	auto& device = m_graphics.device;
	if (!queue.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		vk::FenceCreateInfo fence_info {};
		fence_info.flags = vk::FenceCreateFlagBits::eSignaled;
		if (device.createCommandPool(&pool_info, nullptr, &queue.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = queue.pool,
		     device.allocateCommandBuffers(&allocate, &queue.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &queue.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!queue.staging || queue.staging->Size() < read.total_size) {
		queue.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(read.total_size, 1024 * 1024), 1024 * 1024));
	}
	auto ticket           = std::make_shared<ReadbackTicket>();
	ticket->primary_begin = pages_begin;
	ticket->primary_end   = pages_end;
	ticket->needed        = needed;
	ticket->sources.push_back(buffer.Handle());
	ticket->follower_pages.reserve(read.followers.size());
	for (const auto& follower: read.followers) {
		ticket->follower_pages.push_back(follower.page);
		if (std::find(ticket->sources.begin(), ticket->sources.end(), follower.source) ==
		    ticket->sources.end()) {
			ticket->sources.push_back(follower.source);
		}
	}
	std::sort(ticket->follower_pages.begin(), ticket->follower_pages.end());

	// Collect all unique pages (primary + followers) sorted so pages per RegionManager are contiguous.
	std::vector<uint64_t> all_pages;
	all_pages.reserve((pages_end - pages_begin) / TRACKER_PAGE_SIZE + ticket->follower_pages.size());
	for (uint64_t page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		all_pages.push_back(page);
	}
	all_pages.insert(all_pages.end(), ticket->follower_pages.begin(), ticket->follower_pages.end());
	std::sort(all_pages.begin(), all_pages.end());
	all_pages.erase(std::unique(all_pages.begin(), all_pages.end()), all_pages.end());

	ticket->pages.reserve(all_pages.size());
	for (size_t i = 0; i < all_pages.size();) {
		auto* region = m_memory_tracker.FindRegion(all_pages[i]);
		if (region == nullptr) {
			++i;
			continue;
		}
		const uint64_t region_end = region->CpuAddr() + TRACKER_REGION_SIZE;
		size_t         j          = i + 1;
		while (j < all_pages.size() && all_pages[j] < region_end) {
			++j;
		}
		{
			std::scoped_lock guard(region->lock);
			region->BeginInFlightReadback();
			for (size_t k = i; k < j; ++k) {
				const auto page_idx =
				    static_cast<size_t>((all_pages[k] - region->CpuAddr()) / TRACKER_PAGE_SIZE);
				ticket->pages.push_back({
				    .vaddr        = all_pages[k],
				    .region       = region,
				    .page_index   = page_idx,
				    .expected_gen = region->GpuWriteGen(page_idx),
				});
			}
		}
		i = j;
	}
	ticket->wants_write = std::make_unique<std::atomic<uint8_t>[]>(ticket->pages.size());
	for (size_t i = 0; i < ticket->pages.size(); ++i) {
		const auto v = ticket->pages[i].vaddr;
		ticket->wants_write[i].store((is_write && v >= req_begin && v < req_end) ? 1 : 0,
		                             std::memory_order_relaxed);
	}
	{
		std::lock_guard lock(m_active_tickets_mutex);
		for (const auto& existing: m_active_tickets) {
			bool overlaps = existing->Overlaps(pages_begin, pages_end);
			if (!overlaps) {
				for (const auto page: ticket->follower_pages) {
					if (existing->Overlaps(page, page + TRACKER_PAGE_SIZE)) {
						overlaps = true;
						break;
					}
				}
			}
			if (overlaps) {
				ticket->deps.push_back(existing);
			}
		}
		m_active_tickets.push_back(ticket);
	}
	slot->many   = !read.followers.empty();
	slot->source = buffer.Handle();
	slot->busy.store(true, std::memory_order_release);

	read.slot           = slot;
	read.source         = buffer.Handle();
	read.buffer_address = buffer.CpuAddress();
	read.needed         = needed;
	read.recorded       = current_tick;
	read.ticket         = std::move(ticket);
	g_readback_stats.transfer_started.fetch_add(1, std::memory_order_relaxed);
	if (needed > m_scheduler.SubmittedTick()) {
		g_readback_stats.transfer_gt_submitted.fetch_add(1, std::memory_order_relaxed);
	}
	return true;
}

void BufferCache::WaitReadbackQueueCopies(vk::Buffer buffer) {
	WaitActiveReadbackCopies(buffer);
}

void BufferCache::FinishReadbackQueueRead(ReadbackQueueRead& read) {
	// Census: was the tick the copy waits for already submitted, already complete on the GPU, and how long does
	// the copy then take from submission to the fence.
	struct QueueReadStats {
		std::atomic<uint64_t> count {0}, unsubmitted {0}, incomplete {0}, ns_done {0}, ns_incomplete {0},
		    submit_wait_ns {0}, last_print {0};
	};
	static QueueReadStats qstats;
	const bool census          = Common::FrameCensus::Enabled();
	const auto census_start    = census ? SteadyNs() : 0;
	const bool was_unsubmitted = census && m_scheduler.SubmittedTick() < read.needed;
	// Wait off kytyGpuExecute until kytyGpuRecord has submitted the required graphics tick.
	if (m_scheduler.SubmittedTick() < read.needed) m_scheduler.GetMasterSemaphore().Want(read.needed);
	for (uint32_t spins = 0; m_scheduler.SubmittedTick() < read.needed; ++spins) {
		if (spins < 64) {
			Common::SpinPause();
		} else {
			std::this_thread::yield();
		}
	}
	auto&      queue   = read.slot->queue;
	auto&      device  = m_graphics.device;
	const auto command = queue.command;
	(void)device.resetFences(1, &queue.fence);
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	command.copyBuffer(read.source, queue.staging->Handle(),
	                   static_cast<uint32_t>(read.copies.size()), read.copies.data());
	for (const auto& follower: read.followers) {
		command.copyBuffer(follower.source, queue.staging->Handle(),
		                   static_cast<uint32_t>(follower.copies.size()), follower.copies.data());
	}
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = queue.staging->Handle();
	after.offset              = 0;
	after.size                = read.total_size;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 0, nullptr, 1, &after, 0, nullptr);
	(void)command.end();
	// The semaphore wait makes graphics writes visible to this transfer queue.
	const auto semaphore = m_scheduler.GetMasterSemaphore().Handle();
	const vk::PipelineStageFlags wait_stage = vk::PipelineStageFlagBits::eTransfer;
	vk::TimelineSemaphoreSubmitInfo timeline {};
	timeline.waitSemaphoreValueCount = 1;
	timeline.pWaitSemaphoreValues = &read.needed;
	vk::SubmitInfo submit {};
	submit.pNext = &timeline;
	submit.waitSemaphoreCount = 1;
	submit.pWaitSemaphores = &semaphore;
	submit.pWaitDstStageMask = &wait_stage;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &command;
	bool was_incomplete = false;
	if (census) {
		auto& master = m_scheduler.GetMasterSemaphore();
		master.Refresh();
		was_incomplete = !master.IsFree(read.needed);
	}
	const auto submitted_at = census ? SteadyNs() : 0;
	{
		std::lock_guard lock(m_readback_queue_mutex);
		if (m_graphics.readback_queue.submit(1, &submit, queue.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: readback queue submission failed\n");
		}
	}
	struct CensusAtEnd {
		bool            on;
		QueueReadStats& stats;
		bool            unsubmitted, incomplete;
		int64_t         start, submitted;
		~CensusAtEnd() {
			if (!on) return;
			const auto now = SteadyNs();
			stats.count.fetch_add(1, std::memory_order_relaxed);
			stats.unsubmitted.fetch_add(unsubmitted ? 1 : 0, std::memory_order_relaxed);
			stats.incomplete.fetch_add(incomplete ? 1 : 0, std::memory_order_relaxed);
			stats.submit_wait_ns.fetch_add(static_cast<uint64_t>(submitted - start), std::memory_order_relaxed);
			(incomplete ? stats.ns_incomplete : stats.ns_done)
			    .fetch_add(static_cast<uint64_t>(now - submitted), std::memory_order_relaxed);
			uint64_t last = stats.last_print.load(std::memory_order_relaxed);
			if (now - static_cast<int64_t>(last) > 10'000'000'000LL &&
			    stats.last_print.compare_exchange_strong(last, static_cast<uint64_t>(now))) {
				const auto n    = stats.count.exchange(0);
				const auto un   = stats.unsubmitted.exchange(0);
				const auto inc  = stats.incomplete.exchange(0);
				const auto sw   = stats.submit_wait_ns.exchange(0);
				const auto done = stats.ns_done.exchange(0);
				const auto incn = stats.ns_incomplete.exchange(0);
				if (n != 0)
					std::fprintf(stderr,
					             "[queue-read] %llu copies: %llu before their tick was submitted (%.1f us each before "
					             "submission); %llu with the tick done on the GPU took %.1f us to the fence, %llu with it "
					             "not done took %.1f us\n",
					             static_cast<unsigned long long>(n), static_cast<unsigned long long>(un),
					             static_cast<double>(sw) / 1e3 / static_cast<double>(n),
					             static_cast<unsigned long long>(n - inc),
					             n > inc ? static_cast<double>(done) / 1e3 / static_cast<double>(n - inc) : 0.0,
					             static_cast<unsigned long long>(inc),
					             inc != 0 ? static_cast<double>(incn) / 1e3 / static_cast<double>(inc) : 0.0);
			}
		}
	} census_at_end {census, qstats, was_unsubmitted, was_incomplete, census_start, submitted_at};
	// KYTY_READBACK_SPIN_US=n: poll the fence for up to n microseconds before blocking in the driver.
	static const int64_t readback_spin_ns = [] {
		const char* value = std::getenv("KYTY_READBACK_SPIN_US");
		return value != nullptr ? std::strtoll(value, nullptr, 10) * 1000 : 0;
	}();
	bool signalled = false;
	if (readback_spin_ns > 0) {
		const auto spin_start = SteadyNs();
		for (;;) {
			const auto status = device.getFenceStatus(queue.fence);
			if (status == vk::Result::eSuccess) {
				signalled = true;
				break;
			}
			if (status != vk::Result::eNotReady || SteadyNs() - spin_start > readback_spin_ns) break;
			Common::SpinPause();
		}
	}
	if (!signalled && device.waitForFences(1, &queue.fence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
		EXIT("BufferCache: readback queue wait failed\n");
	}
	read.ticket->AdvanceState(ReadbackTicket::CopyDone);
	m_scheduler.WaitPriorityOperations(read.needed);
	for (const auto& dep: read.ticket->deps) {
		dep->WaitForState(ReadbackTicket::Published);
		g_readback_stats.predecessor_waits.fetch_add(1, std::memory_order_relaxed);
	}
	queue.staging->Invalidate(0, read.total_size);
	const auto* mapped = queue.staging->Mapped().data();
	for (const auto& copy: read.copies) {
		Libs::LibKernel::Memory::WriteBacking(read.buffer_address + copy.srcOffset,
		                                      mapped + copy.dstOffset, copy.size);
	}
	for (const auto& follower: read.followers) {
		for (const auto& copy: follower.copies) {
			Libs::LibKernel::Memory::WriteBacking(follower.buffer_address + copy.srcOffset,
			                                      mapped + copy.dstOffset, copy.size);
		}
	}
	read.slot->busy.store(false, std::memory_order_release);
	read.ticket->AdvanceState(ReadbackTicket::Published);
}

uint64_t BufferCache::InFlightReadbackTick(uint64_t begin, uint64_t end) const {
	uint64_t tick = 0;
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			tick = std::max(tick, readback.tick);
		}
	}
	return tick;
}

static bool CopyFeedbackOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_COPY_FEEDBACK");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

struct BufferCache::CopyFeedback {
	static constexpr uint64_t SlotSize  = 64 * 1024;
	static constexpr size_t   SlotCount = 512;
	struct Slot {
		uint64_t   address = 0, size = 0, tick = 0, mapping_epoch = 0;
		vk::Buffer owner   = nullptr;
	};
	Buffer                      download;
	std::array<Slot, SlotCount> slots {};
	std::vector<std::pair<uint64_t, size_t>> index;
	size_t                                   cursor = 0;
	[[nodiscard]] auto UpperBound(uint64_t address) {
		return std::upper_bound(index.begin(), index.end(), address,
		                        [](uint64_t value, const auto& entry) { return value < entry.first; });
	}
	[[nodiscard]] auto LowerBound(uint64_t address) {
		return std::lower_bound(index.begin(), index.end(), address,
		                        [](const auto& entry, uint64_t value) { return entry.first < value; });
	}
	bool Erase(uint64_t address) {
		const auto it = LowerBound(address);
		if (it == index.end() || it->first != address) return false;
		index.erase(it);
		return true;
	}
	bool Insert(uint64_t address, size_t slot) {
		const auto it = LowerBound(address);
		if (it != index.end() && it->first == address) return false;
		index.insert(it, {address, slot});
		return true;
	}
	std::array<uint16_t, 4096> granules {};
	void                       Count(const Slot& slot, int delta) {
		for (uint64_t g = slot.address >> 24u; g <= (slot.address + slot.size - 1) >> 24u; ++g)
			granules[g & 4095u] = static_cast<uint16_t>(granules[g & 4095u] + delta);
	}
	[[nodiscard]] bool MayOverlap(uint64_t vaddr, uint64_t size) const {
		const uint64_t first = vaddr >> 24u, last = (vaddr + size - 1) >> 24u;
		if (size == 0 || last - first >= granules.size()) return true;
		for (uint64_t g = first; g <= last; ++g)
			if (granules[g & 4095u] != 0) return true;
		return false;
	}
	CopyFeedback(GraphicContext& graphics, CommandScheduler& scheduler)
	    : download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	               SlotCount * SlotSize) {
		const auto atom = graphics.physical_device_properties.limits.nonCoherentAtomSize;
		EXIT_IF(atom == 0 || SlotSize % atom != 0);
	}
};

void BufferCache::InvalidateCopyFeedback(uint64_t vaddr, uint64_t size) noexcept {
	if (!m_copy_feedback || m_copy_feedback->index.empty()) return;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size)) return;
	auto it = feedback.LowerBound(vaddr);
	if (it != feedback.index.begin()) {
		const auto  prior = std::prev(it);
		const auto& slot  = feedback.slots[prior->second];
		if (slot.address + slot.size > vaddr) it = prior;
	}
	auto last = it;
	for (; last != feedback.index.end() && last->first < vaddr + size; ++last) {
		feedback.Count(feedback.slots[last->second], -1);
		feedback.slots[last->second].address = 0;
	}
	feedback.index.erase(it, last);
	m_copy_feedback_entries = feedback.index.size();
}

bool BufferCache::ScheduleCopyFeedbackPiece(uint64_t vaddr, uint64_t size, bool eager) {
	if ((!eager && !CopyFeedbackOn()) || m_resources == nullptr) return false;
	const auto mapping_epoch = m_resources->MappingEpoch();
	if (size == 0 || !GuestRange {vaddr, size}.Valid() || (!eager && ((vaddr | size) & 3u) != 0) ||
	    size > CopyFeedback::SlotSize || !m_gpu_modified_ranges.Contains(vaddr, size) ||
	    m_texture_cache.IsRegionRegistered(vaddr, size) || !m_resources->IsMapped(vaddr, size)) {
		return false;
	}
	const auto* owner_id = m_page_table.Find(vaddr >> PageTable::kPageBits);
	auto*       owner    = owner_id != nullptr && *owner_id ? GetBufferIfLive(*owner_id) : nullptr;
	if (owner == nullptr || !owner->IsInBounds(vaddr, size) || owner->IsHostMemory()) {
		return false;
	}
	if (!m_copy_feedback) m_copy_feedback = std::make_unique<CopyFeedback>(m_graphics, m_scheduler);
	auto&  feedback = *m_copy_feedback;
	auto&  master   = m_scheduler.GetMasterSemaphore();
	size_t selected = CopyFeedback::SlotCount;
	for (unsigned refresh = 0; refresh < 2 && selected == CopyFeedback::SlotCount; ++refresh) {
		if (refresh != 0) master.Refresh();
		const auto completed = master.KnownGpuTick();
		for (unsigned evict = 0; evict < 2 && selected == CopyFeedback::SlotCount; ++evict) {
			for (size_t n = 0; n < CopyFeedback::SlotCount; ++n) {
				const auto  i    = (feedback.cursor + n) % CopyFeedback::SlotCount;
				const auto& slot = feedback.slots[i];
				if (slot.tick <= completed && (evict != 0 || slot.address == 0)) {
					selected = i;
					break;
				}
			}
		}
	}
	if (selected == CopyFeedback::SlotCount) {
		return false;
	}
	if (m_resources->MappingEpoch() != mapping_epoch) return false;
	auto& slot = feedback.slots[selected];
	if (slot.address != 0 && feedback.Erase(slot.address)) {
		feedback.Count(slot, -1);
	}
	InvalidateCopyFeedback(vaddr, size);
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = owner->Handle();
	before.offset              = owner->Offset(vaddr);
	before.size                = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 0,
	                       nullptr, 1, &before, 0, nullptr);
	const vk::BufferCopy copy {owner->Offset(vaddr), selected * CopyFeedback::SlotSize, size};
	native.copyBuffer(owner->Handle(), feedback.download.Handle(), 1, &copy);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = feedback.download.Handle();
	after.offset        = selected * CopyFeedback::SlotSize;
	after.size          = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                       1, &after, 0, nullptr);
	slot = {vaddr, size, m_scheduler.CurrentTick(), mapping_epoch, owner->Handle()};
	if (feedback.Insert(vaddr, selected)) feedback.Count(slot, 1);
	m_copy_feedback_entries = feedback.index.size();
	feedback.cursor         = (selected + 1) % CopyFeedback::SlotCount;
	return true;
}

void BufferCache::ScheduleCopyFeedback(uint64_t vaddr, uint64_t size) {
	(void)ScheduleCopyFeedbackPiece(vaddr, size, false);
}

// Eager readback (KYTY_EAGER_READBACK=1).  A guest thread that touches a page the GPU has written waits
// for a round trip through the execution thread and the GPU, although the GPU has usually finished the
// data long before.  Pages that cost such a wait are remembered; the next GPU write to them is followed
// by a copy into a feedback slot in the same submission, and once that submission is complete the
// execution thread writes the bytes to guest memory and opens the pages, so the guest finds them ready.
// A guest that comes earlier takes the old path.  Device-address writers are only learned after the
// fact, so memory they have ever written is left out.
// KYTY_EAGER_READBACK=1: every range the guest was seen to wait for.  =2: only the copies the guest asks the
// GPU to make into plain memory (DMA), a handful of small ranges a frame that it reads back soon after.
static int EagerReadbackMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_EAGER_READBACK");
		return value != nullptr && (value[0] == '1' || value[0] == '2') ? value[0] - '0' : 0;
	}();
	return mode;
}

static bool EagerReadbackOn() {
	return EagerReadbackMode() != 0;
}

namespace {
constexpr uint64_t EagerPageBits    = 12;
constexpr uint64_t EagerGranuleBits = 20;
constexpr uint64_t EagerWriterBits  = 16;
constexpr size_t   EagerTableBits   = 16;
constexpr uint64_t EagerMaxBytes    = 2ull * 1024 * 1024;
constexpr uint64_t EagerUnitBits    = 16;
constexpr uint64_t EagerWantedBytes = 256ull * 1024;

size_t EagerSlot(uint64_t key) {
	return static_cast<size_t>((key * 0x9e3779b97f4a7c15ull) >> (64 - EagerTableBits));
}

struct EagerStats {
	uint64_t marked         = 0;
	uint64_t scheduled      = 0;
	uint64_t bytes          = 0;
	uint64_t applied        = 0;
	uint64_t failed         = 0;
	uint64_t device_address = 0;
	uint64_t refused        = 0;
	uint64_t probes         = 0;
	uint64_t dropped        = 0;
	uint64_t wanted         = 0;
} g_eager_stats;
}

static void LogEagerStats() {
	if (!EagerReadbackOn()) {
		return;
	}
	const auto stats = std::exchange(g_eager_stats, {});
	std::fprintf(stderr,
	             "[eager-readback] %llu pages learned, %llu copies scheduled (%.1f MiB), %llu applied, %llu not applied, "
	             "%llu left to device address writers, %llu refused; %llu probes, %llu units dropped; %llu GPU copies taken\n",
	             static_cast<unsigned long long>(stats.marked), static_cast<unsigned long long>(stats.scheduled),
	             static_cast<double>(stats.bytes) / 1048576.0, static_cast<unsigned long long>(stats.applied),
	             static_cast<unsigned long long>(stats.failed), static_cast<unsigned long long>(stats.device_address),
	             static_cast<unsigned long long>(stats.refused), static_cast<unsigned long long>(stats.probes),
	             static_cast<unsigned long long>(stats.dropped), static_cast<unsigned long long>(stats.wanted));
}

void BufferCache::NoteEagerPages(uint64_t begin, uint64_t end, uint64_t served_end) {
	if (begin >= end || EagerReadbackMode() == 2) {
		return;
	}
	served_end = std::max(served_end, end);
	if (m_eager_pages.empty()) {
		m_eager_pages.assign(size_t {1} << EagerTableBits, 0);
		m_eager_granules.assign(size_t {1} << EagerTableBits, 0);
		m_eager_units.assign(size_t {1} << EagerTableBits, {});
	}
	for (auto page = begin >> EagerPageBits; page <= (end - 1) >> EagerPageBits; page++) {
		auto& slot = m_eager_pages[EagerSlot(page)];
		if (slot != page + 1) {
			slot = page + 1;
			g_eager_stats.marked++;
		}
	}
	for (auto granule = begin >> EagerGranuleBits; granule <= (end - 1) >> EagerGranuleBits; granule++) {
		m_eager_granules[EagerSlot(granule)] = granule + 1;
	}
	// A wait is the evidence that the guest reads this memory: it ends a probe, for every unit the readback
	// served, since the guest then reads on through the read ahead without another wait.
	for (auto unit = begin >> EagerUnitBits; unit <= (served_end - 1) >> EagerUnitBits; unit++) {
		auto& state = m_eager_units[EagerSlot(unit)];
		if (state.key != unit + 1) {
			state = {unit + 1, 0, 0, false};
		}
		if (state.probe != 0) {
			// Decide again for the rest of this frame: the unit is read.
			state.probe = 0;
			state.frame = 0;
		}
	}
}

// Whether GPU writes to this 64 KiB unit are copied back eagerly in the current frame.  Every eighth frame
// a unit is left alone as a probe: if the guest then does not come and wait for it, nobody reads it any
// more and its pages are forgotten.
bool BufferCache::EagerUnitWanted(uint64_t unit) {
	auto&      state = m_eager_units[EagerSlot(unit)];
	const auto frame = static_cast<uint32_t>(m_gc_tick) + 2;
	if (state.key != unit + 1) {
		state = {unit + 1, 0, 0, false};
	}
	if (state.frame == frame) {
		return state.eager;
	}
	state.frame = frame;
	if (state.probe != 0 && frame - state.probe >= 2) {
		for (auto page = unit << (EagerUnitBits - EagerPageBits); page < (unit + 1) << (EagerUnitBits - EagerPageBits); page++) {
			auto& slot = m_eager_pages[EagerSlot(page)];
			if (slot == page + 1) {
				slot = 0;
			}
		}
		state.probe = 0;
		state.eager = false;
		g_eager_stats.dropped++;
		return false;
	}
	if (state.probe != 0) {
		state.eager = false;
	} else if (((frame + (unit >> 4u)) & 31u) == 0) {
		// The units of a megabyte are probed in the same frame, so the read ahead of one wait cannot hide
		// that its neighbours are read.
		state.probe = frame;
		state.eager = false;
		g_eager_stats.probes++;
	} else {
		state.eager = true;
	}
	return state.eager;
}

void BufferCache::NoteEagerDeviceAddressWrite(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	if (m_eager_writers.empty()) {
		m_eager_writers.assign(size_t {1} << EagerTableBits, 0);
	}
	for (auto granule = vaddr >> EagerWriterBits; granule <= (vaddr + size - 1) >> EagerWriterBits; granule++) {
		m_eager_writers[EagerSlot(granule)] = granule + 1;
	}
}

void BufferCache::NoteEagerWrite(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !Common::SarosAb()) {
		return;
	}
	const auto tick = m_scheduler.CurrentTick();
	const auto end  = vaddr + size;
	const auto add  = [&](uint64_t first, uint64_t last) {
		for (auto& pending: m_eager_pending) {
			if (pending.begin == first && pending.end == last) {
				pending.tick = tick;
				return;
			}
		}
		m_eager_pending.push_back({first, last, tick});
	};
	if (m_eager_wanted) {
		// A copy the guest asked the GPU for into plain memory: it is there to be read, and its place moves
		// from frame to frame, so the pages of earlier waits do not find it.
		if (size <= EagerWantedBytes) {
			g_eager_stats.wanted++;
			add(vaddr, end);
		}
		return;
	}
	if (m_eager_pages.empty()) {
		return;
	}
	uint64_t   run   = UINT64_MAX;
	const auto close = [&](uint64_t run_end) {
		if (run != UINT64_MAX) {
			add(run, run_end);
			run = UINT64_MAX;
		}
	};
	for (auto granule = vaddr >> EagerGranuleBits; granule <= (end - 1) >> EagerGranuleBits; granule++) {
		const auto granule_begin = granule << EagerGranuleBits;
		if (m_eager_granules[EagerSlot(granule)] != granule + 1) {
			close(granule_begin);
			continue;
		}
		const auto first = std::max(vaddr, granule_begin) >> EagerPageBits;
		const auto last  = (std::min(end, granule_begin + (uint64_t {1} << EagerGranuleBits)) - 1) >> EagerPageBits;
		for (auto page = first; page <= last; page++) {
			if (m_eager_pages[EagerSlot(page)] == page + 1 && EagerUnitWanted(page >> (EagerUnitBits - EagerPageBits))) {
				if (run == UINT64_MAX) {
					run = std::max(page << EagerPageBits, vaddr);
				}
			} else {
				close(page << EagerPageBits);
			}
		}
	}
	close(end);
}

void BufferCache::ScheduleEagerReadback(uint64_t vaddr, uint64_t size) {
	size = std::min(size, EagerMaxBytes);
	if (!m_eager_writers.empty()) {
		for (auto granule = vaddr >> EagerWriterBits; granule <= (vaddr + size - 1) >> EagerWriterBits; granule++) {
			if (m_eager_writers[EagerSlot(granule)] == granule + 1) {
				g_eager_stats.device_address++;
				return;
			}
		}
	}
	for (uint64_t done = 0; done < size;) {
		const auto piece = std::min(size - done, CopyFeedback::SlotSize);
		if (!ScheduleCopyFeedbackPiece(vaddr + done, piece, true)) {
			g_eager_stats.refused++;
			return;
		}
		m_eager_copies.push_back({vaddr + done, piece, m_scheduler.CurrentTick()});
		g_eager_stats.scheduled++;
		g_eager_stats.bytes += piece;
		done += piece;
	}
}

// Before a submission is closed: copy back the ranges whose last write is a few submissions old.  A
// range that is still being rewritten waits, so it is copied once and not after every write.
void BufferCache::RecordEagerCopies() {
	if (m_eager_pending.empty()) {
		return;
	}
	static const uint64_t quiet = [] {
		const char* value = std::getenv("KYTY_EAGER_QUIET_TICKS");
		return value != nullptr ? std::strtoull(value, nullptr, 10) : 3ull;
	}();
	const Common::FrameCensus::Scope census(Common::FrameCensus::ExecEager);
	const auto                       tick = m_scheduler.CurrentTick();
	m_eager_ready.clear();
	std::erase_if(m_eager_pending, [&](const EagerPending& pending) {
		if (tick - pending.tick < quiet) {
			return false;
		}
		m_eager_ready.emplace_back(pending.begin, pending.end);
		return true;
	});
	if (m_eager_ready.empty()) {
		return;
	}
	std::sort(m_eager_ready.begin(), m_eager_ready.end());
	size_t out = 0;
	for (size_t i = 1; i < m_eager_ready.size(); i++) {
		if (m_eager_ready[i].first <= m_eager_ready[out].second) {
			m_eager_ready[out].second = std::max(m_eager_ready[out].second, m_eager_ready[i].second);
		} else {
			m_eager_ready[++out] = m_eager_ready[i];
		}
	}
	m_eager_ready.resize(out + 1);
	for (const auto& [first, last]: m_eager_ready) {
		ScheduleEagerReadback(first, last - first);
	}
}

void BufferCache::ApplyEagerReadbacks() {
	auto& master = m_scheduler.GetMasterSemaphore();
	if (m_eager_copies.front().tick > master.KnownGpuTick()) {
		if ((++m_eager_polls & 15u) != 0) {
			return;
		}
		master.Refresh();
		if (m_eager_copies.front().tick > master.KnownGpuTick()) {
			return;
		}
	}
	const Common::FrameCensus::Scope census(Common::FrameCensus::ExecEager);
	const auto                       known = master.KnownGpuTick();
	while (!m_eager_copies.empty() && m_eager_copies.front().tick <= known) {
		const auto copy = m_eager_copies.front();
		m_eager_copies.pop_front();
		const auto* owner_id = m_page_table.Find(copy.address >> PageTable::kPageBits);
		auto*       owner    = owner_id != nullptr && *owner_id ? GetBufferIfLive(*owner_id) : nullptr;
		const auto  begin    = Common::AlignDown(copy.address, TRACKER_PAGE_SIZE);
		const auto  end      = Common::AlignUp(copy.address + copy.size, TRACKER_PAGE_SIZE);
		// A page may hold the writes of several submissions: a copy that cannot be applied yet keeps its
		// slot, and the copy of the last of them applies them all.
		if (owner != nullptr && owner->IsInBounds(begin, end - begin) && InFlightReadbackTick(begin, end) == 0 &&
		    IsRegionRegistered(copy.address, copy.size) && TryReadCopyFeedback(*owner, copy.address, copy.size)) {
			g_eager_stats.applied++;
			InvalidateCopyFeedback(copy.address, copy.size);
		} else {
			g_eager_stats.failed++;
		}
	}
}

void BufferCache::AfterOperation() {
	if (m_eager_cmd_read_size != 0) {
		const uint64_t addr   = m_eager_cmd_read_addr;
		const uint64_t bytes  = m_eager_cmd_read_size;
		m_eager_cmd_read_addr = 0;
		m_eager_cmd_read_size = 0;
		StartPreemptiveCommandReadback(addr, bytes);
	}
	if (!m_eager_copies.empty()) {
		ApplyEagerReadbacks();
	}
}

bool BufferCache::TryReadCopyFeedback(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	if (!m_copy_feedback || m_resources == nullptr) return false;
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (!buffer.IsInBounds(begin, end - begin) || end - begin > CopyFeedback::SlotSize ||
	    m_texture_cache.IsRegionRegistered(begin, end - begin)) {
		return g_feedback_outcomes[2]++, false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> copies;
	m_memory_tracker.ForEachDownloadRange<false>(begin, end - begin, [&](uint64_t address, uint64_t bytes) noexcept {
		m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes, "copy feedback");
		m_gpu_modified_ranges.ForEachInRange(address, bytes,
		                                     [&](uint64_t first, uint64_t last) { copies.emplace_back(first, last - first); });
	});
	if (copies.empty()) return g_feedback_outcomes[3]++, false;
	struct Part {
		uint64_t address, size, offset;
	};
	std::vector<Part> parts;
	auto&             feedback      = *m_copy_feedback;
	const auto        mapping_epoch = m_resources->MappingEpoch();
	uint64_t          latest_tick   = 0;
	for (const auto& [address, bytes_in]: copies) {
		auto cursor = address;
		while (cursor < address + bytes_in) {
			auto it = feedback.UpperBound(cursor);
			if (it == feedback.index.begin()) return g_feedback_outcomes[4]++, false;
			--it;
			const auto& slot = feedback.slots[it->second];
			if (cursor >= slot.address + slot.size) return g_feedback_outcomes[4]++, false;
			if (slot.owner != buffer.Handle() || m_resources->UnmappedSince(slot.mapping_epoch, slot.address, slot.size) ||
			    !m_resources->IsMapped(slot.address, slot.size)) {
				return g_feedback_outcomes[5]++, false;
			}
			const auto bytes = std::min(address + bytes_in, slot.address + slot.size) - cursor;
			parts.push_back({cursor, bytes, it->second * CopyFeedback::SlotSize + cursor - slot.address});
			latest_tick = std::max(latest_tick, slot.tick);
			cursor += bytes;
		}
	}
	if (!m_scheduler.IsFree(latest_tick)) return g_feedback_outcomes[6]++, false;
	m_scheduler.WaitPriorityOperations(latest_tick);
	if (m_resources->MappingEpoch() != mapping_epoch) return g_feedback_outcomes[7]++, false;
	for (const auto& part: parts) feedback.download.Invalidate(part.offset, part.size);
	for (const auto& part: parts) {
		LibKernel::Memory::WriteBacking(part.address, feedback.download.Mapped().data() + part.offset, part.size);
	}
	for (const auto& [address, bytes]: copies) {
		if (m_gpu_modified_ranges.Subtract(address, bytes)) {
			NoteGpuModifiedChange(address, bytes, false);
		}
		ForgetColorMetadataChecks(address, bytes);
	}
	UnmarkGpuModified(begin, end - begin);
	return true;
}

bool BufferCache::TryGuestReadFromFeedback(uint64_t vaddr, uint64_t size, bool is_write) {
	if (m_copy_feedback_entries == 0 || !m_copy_feedback) return g_feedback_outcomes[0]++, false;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size) || !IsRegionRegistered(vaddr, size)) return g_feedback_outcomes[0]++, false;
	auto first = vaddr, last = vaddr + size;
	if (auto it = feedback.UpperBound(vaddr); it != feedback.index.begin()) {
		const auto& slot = feedback.slots[std::prev(it)->second];
		if (slot.address <= vaddr && vaddr < slot.address + slot.size) {
			first = std::min(first, slot.address);
			last  = std::max(last, slot.address + slot.size);
		}
	}
	if (InFlightReadbackTick(Common::AlignDown(first, TRACKER_PAGE_SIZE), Common::AlignUp(last, TRACKER_PAGE_SIZE)) != 0 ||
	    HasActiveReadbackTicket(first, last - first))
		return g_feedback_outcomes[1]++, false;
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	if (last - first == size || !buffer.IsInBounds(first, last - first) ||
	    !TryReadCopyFeedback(buffer, first, last - first)) {
		if (!TryReadCopyFeedback(buffer, vaddr, size)) return false;
	}
	if (is_write) m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	g_feedback_outcomes[8]++;
	return true;
}

void BufferCache::ReleaseReadback(uint64_t vaddr, uint64_t size, uint64_t pages_begin,
                                  uint64_t pages_end, uint64_t tick, bool is_write) {
	std::erase_if(m_inflight_readbacks,
	              [tick](const InFlightReadback& readback) { return readback.tick <= tick; });
	if (InFlightReadbackTick(pages_begin, pages_end) != 0 ||
	    HasActiveReadbackTicket(pages_begin, pages_end - pages_begin) ||
	    m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
		return;
	}
	UnmarkGpuModified(pages_begin, pages_end - pages_begin);
	if (is_write) {
		m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	}
}

uint64_t BufferCache::ReadAheadSize(const Buffer& buffer, uint64_t vaddr, uint64_t size, bool limit_wait) const {
	static constexpr uint64_t MaxReadAhead      = ReadAheadLimit;
	static constexpr uint64_t MaxReadyReadAhead = 2048 * 1024;
	const auto                faulting_begin    = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto                faulting_end      = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto latest_write = [&](uint64_t begin, uint64_t end) {
		uint64_t latest = 0;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			latest = std::max(latest, m_write_ticks.Latest(first, last));
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < last && first < pending + bytes) {
					latest = UINT64_MAX;
				}
			}
		});
		return latest;
	};
	const auto needed = latest_write(faulting_begin, faulting_end);
	if (needed == 0) {
		return size;
	}
	const auto current = m_scheduler.CurrentTick();
	auto       known   = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	if (needed > known) {
		m_scheduler.GetMasterSemaphore().Refresh();
		known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	}
	const bool ready = needed <= known;
	const auto limit =
	    std::min(buffer.CpuAddress() + buffer.Size(), faulting_end + (ready ? MaxReadyReadAhead : MaxReadAhead));
	const auto original_bound = needed >= current ? UINT64_MAX : current - 1;
	const auto bound = limit_wait ? std::min(original_bound, FaultReadAheadTick(needed, current, known)) : original_bound;
	// SAROS_IMAGE_READAHEAD=1: the game reads the finished result of the last pass while the GPU already draws the next
	// one into an image over the same memory. A fault on such a page returns the bytes of the buffer all the same, so
	// pages of the very write the fault waits for are read with it instead of one by one (4 MiB took 500 round trips,
	// about 30 ms). A page whose image still owes the guest a readback keeps its own fault, because that fault starts
	// the readback.
	static const bool image_read_ahead = [] {
		const char* value = std::getenv("SAROS_IMAGE_READAHEAD");
		return value != nullptr && value[0] == '1';
	}();
	const auto may_read = [&](uint64_t page) {
		if (!m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
			return true;
		}
		return image_read_ahead && ready && Common::SarosAb() && latest_write(page, page + TRACKER_PAGE_SIZE) == needed &&
		       !m_texture_cache.HasPendingGuestReadback(page, TRACKER_PAGE_SIZE);
	};
	auto end    = faulting_end;
	auto cursor = faulting_end;
	while (cursor + TRACKER_PAGE_SIZE <= limit && may_read(cursor)) {
		if (!m_gpu_modified_ranges.Intersects(cursor, TRACKER_PAGE_SIZE)) {
			cursor += TRACKER_PAGE_SIZE;
			continue;
		}
		const auto tick = latest_write(cursor, cursor + TRACKER_PAGE_SIZE);
		if (tick == 0 || (ready && cursor >= faulting_end + MaxReadAhead && tick > known)) {
			break;
		}
		if (tick > bound) {
			if (tick <= original_bound)
				g_readback_stats.fault_read_ahead_cuts.fetch_add(1, std::memory_order_relaxed);
			break;
		}
		cursor += TRACKER_PAGE_SIZE;
		end = cursor;
	}
	return end > faulting_end ? end - vaddr : size;
}

namespace {

uint64_t BigBufferSetting(const char* name, uint64_t fallback) {
	const char* value = std::getenv(name);
	if (value == nullptr || *value == 0) return fallback;
	char*      end    = nullptr;
	const auto parsed = std::strtoull(value, &end, 10);
	return end != value && *end == 0 && parsed <= 4096 ? parsed : fallback;
}

// Room added to a big buffer on the side it grew to, in bytes; 0 = off.
uint64_t BigBufferHeadroom() {
	static const uint64_t bytes = BigBufferSetting("KYTY_BIG_BUFFER_HEADROOM_MIB", 128) << 20u;
	return bytes;
}

// Upload ranges of this size or more are copied by the execution helpers; 0 = off.
uint64_t ParallelBigUploadBytes() {
	static const uint64_t bytes = BigBufferSetting("KYTY_PARALLEL_BIG_UPLOADS_MIB", 2) << 20u;
	return bytes;
}

bool BigBufferLog() {
	static const bool enabled = BigBufferSetting("KYTY_BIG_BUFFER_LOG", 0) == 1;
	return enabled;
}

} // namespace

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

void BufferCache::CacheFaultedMemory(uint64_t vaddr, uint64_t size) {
	for (size_t i = 0; i < StaleRingSize; i++) {
		const auto address = m_stale_ring[i * 2].load(std::memory_order_relaxed);
		const auto length  = m_stale_ring[i * 2 + 1].load(std::memory_order_relaxed);
		if (length != 0 && address < vaddr + size && vaddr < address + length) {
			Common::HackNotice::Report(
			    "buffer released by age reached again by a device-address fault",
			    "BufferCache::CacheFaultedMemory", 0, 0,
			    "a shader read that memory before the buffer existed again (first read may be zero)");
			break;
		}
	}
	if (const auto id = FindBuffer(vaddr, size)) {
		m_slot_buffers[id].device_address_pinned = true;
	}
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.device_address_pinned |= overlap.device_address_pinned;
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	NoteWrite(overlap.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	auto overlap = ResolveOverlaps(vaddr, size);

	static constexpr uint64_t BigBufferBytes  = uint64_t {32} << 20u;
	static constexpr uint64_t MinimumHeadroom = uint64_t {16} << 20u;
	const auto                needed_begin    = overlap.begin;
	const auto                needed_end      = overlap.end;
	if (const auto most = BigBufferHeadroom();
	    most != 0 && overlap.first != overlap.last && needed_end - needed_begin >= BigBufferBytes) {
		// A big buffer that replaces older ones and reaches past them is growing: leave room on that side, so
		// the next growth finds it in bounds instead of making and filling a new buffer of the whole size.
		uint64_t old_begin = needed_end;
		uint64_t old_end   = needed_begin;
		for (auto it = overlap.first; it != overlap.last; ++it) {
			const auto& old = m_slot_buffers[it->second];
			old_begin       = std::min(old_begin, old.CpuAddress());
			old_end         = std::max(old_end, old.CpuAddress() + old.Size());
		}
		const auto room = Common::AlignUp(std::clamp((needed_end - needed_begin) / 4, MinimumHeadroom, std::max(most, MinimumHeadroom)),
		                                  CACHING_PAGESIZE);
		const bool low  = vaddr < LOWER_ADDRESS_SIZE;
		if (needed_end > old_end) {
			auto limit = low ? LOWER_ADDRESS_SIZE
			                 : LibKernel::Memory::kExtendedMemoryBase + LibKernel::Memory::kExtendedMemorySize;
			if (overlap.last != m_buffers.end()) {
				limit = std::min<uint64_t>(limit, overlap.last->first);
			}
			if (limit > overlap.end) {
				overlap.end += Common::AlignDown(std::min(room, limit - overlap.end), CACHING_PAGESIZE);
			}
		}
		if (needed_begin < old_begin) {
			auto limit = low ? CACHING_PAGESIZE * 2 : LibKernel::Memory::kExtendedMemoryBase;
			if (overlap.first != m_buffers.begin()) {
				const auto& previous = m_slot_buffers[std::prev(overlap.first)->second];
				limit                = std::max<uint64_t>(limit, previous.CpuAddress() + previous.Size());
			}
			limit = Common::AlignUp(limit, CACHING_PAGESIZE);
			if (overlap.begin > limit) {
				overlap.begin -= Common::AlignDown(std::min(room, overlap.begin - limit), CACHING_PAGESIZE);
			}
		}
	}
	const bool big_log     = BigBufferLog() && overlap.end - overlap.begin >= BigBufferBytes;
	const auto big_started = big_log ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
	uint64_t   big_joined = 0, big_joined_bytes = 0;

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin, BufferRole::RegisteredPrivate);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		if (big_log) {
			big_joined++;
			big_joined_bytes += m_slot_buffers[old_id].Size();
		}
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	if (big_log) {
		const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - big_started).count();
		std::fprintf(stderr,
		             "[big-buffer] guest=0x%llx size=0x%llx needed=0x%llx+0x%llx asked=0x%llx+0x%llx joined=%llu joined_bytes=0x%llx us=%lld\n",
		             (unsigned long long)overlap.begin, (unsigned long long)(overlap.end - overlap.begin),
		             (unsigned long long)needed_begin, (unsigned long long)(needed_end - needed_begin),
		             (unsigned long long)vaddr, (unsigned long long)size, (unsigned long long)big_joined,
		             (unsigned long long)big_joined_bytes, (long long)us);
	}
	return id;
}

bool BufferCache::NoImageStartsAt(uint64_t vaddr) const noexcept {
	TextureCache::ImagePageTable::PageRange pages {};
	return TextureCache::ImagePageTable::TryGetPageRange(vaddr, 1, pages) &&
	       !m_texture_cache.m_registered_pages.Any(pages.first, pages.last_exclusive);
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	if (buffer.IsHostMemory() && !is_written) {
		// The buffer is the guest memory: there is nothing to upload and its dirty pages stay dirty.
		m_alias_stats.skipped_syncs++;
		if (is_texel_buffer && !NoImageStartsAt(vaddr)) {
			return SynchronizeBufferFromImage(buffer, vaddr, size);
		}
		return false;
	}
	if (!is_written && !m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		if (is_texel_buffer && !NoImageStartsAt(vaddr)) {
			return SynchronizeBufferFromImage(buffer, vaddr, size);
		}
		return false;
	}
	if (buffer.IsHostMemory() && AliasGpuWrites()) {
		// Written by the GPU where it lies in guest memory.
		m_alias_stats.kept_writes++;
		m_alias_stats.kept_write_bytes += size;
		{
			const MemoryTracker::UploadScope upload_scope;
			m_memory_tracker.MarkRegionAsGpuModifiedDiscardingCpu(vaddr, size, m_scheduler.CurrentTick());
		}
		FlushDeferredProtectsToLane();
		return false;
	}
	Common::SmallVector<vk::BufferCopy, 8> copies;
	uint64_t                    total_size = 0;
	vk::Buffer                  source;
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.push_back(vk::BufferCopy{total_size, buffer.Offset(address), bytes});
		    total_size += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept { source = UploadCopies(buffer, {copies.data(),copies.size()}, total_size); }, m_device_sync_pass);
	FlushDeferredProtectsToLane();
	RecordBufferUpload(buffer, {copies.data(),copies.size()}, source);
	if (Common::FrameCensus::Enabled()) {
		static thread_local uint64_t observed = 0, small = 0, spill = 0, empty = 0;
		if (copies.empty()) ++empty;
		else if (copies.size() <= 8) ++small;
		else ++spill;
		if ((++observed & 65535u) == 0) {
			std::fprintf(stderr, "[inline-upload] checks=%llu empty=%llu inline=%llu overflow=%llu\n",
			             (unsigned long long)observed, (unsigned long long)empty,
			             (unsigned long long)small, (unsigned long long)spill);
		}
	}
	if (is_texel_buffer && !is_written && !NoImageStartsAt(vaddr)) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::RecordBufferUpload(Buffer& buffer, std::span<const vk::BufferCopy> copies,
                                     vk::Buffer source) {
	if (source && buffer.IsHostMemory() && !copies.empty()) {
		Common::WriteJournal::IntoShared(1, buffer.CpuAddress() + copies[0].dstOffset, copies[0].size);
	}
	if (source && m_upload_batching && source == m_staging_buffer.Handle()) {
		m_upload_batch_buffers.push_back(
		    {buffer.Handle(), buffer.BufferDeviceAddress(), static_cast<uint32_t>(copies.size())});
		m_upload_batch_copies.insert(m_upload_batch_copies.end(), copies.begin(), copies.end());
	} else if (source) {
		auto& command = m_scheduler.Current();
		command.EndRendering();
		const auto native = command.Handle();
		const SarosBucketScope bucket_scope(m_scheduler.Context(), native, SarosBucket::TransferUpload, copies.size());
		vk::BufferMemoryBarrier before {};
		before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                       vk::AccessFlagBits::eTransferRead |
		                       vk::AccessFlagBits::eTransferWrite;
		before.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = 0;
		before.size                = buffer.Size();
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &before, 0, nullptr);
		native.copyBuffer(source, buffer.Handle(), static_cast<uint32_t>(copies.size()),
		                  copies.data());
		auto after          = before;
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                       vk::PipelineStageFlagBits::eAllCommands,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
	}
}

void BufferCache::SynchronizeBuffers(std::span<Buffer* const>                       buffers,
                                     std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	if (m_alias_live != 0 &&
	    std::any_of(buffers.begin(), buffers.end(), [](const Buffer* buffer) { return buffer->IsHostMemory(); })) {
		// Leave out the buffers that are guest memory; their pages must not be consumed.
		std::vector<Buffer*>                       kept_buffers;
		std::vector<std::pair<uint64_t, uint64_t>> kept_ranges;
		for (size_t index = 0; index < buffers.size(); index++) {
			if (buffers[index]->IsHostMemory()) {
				m_alias_stats.skipped_syncs++;
			} else {
				kept_buffers.push_back(buffers[index]);
				kept_ranges.push_back(ranges[index]);
			}
		}
		if (!kept_buffers.empty()) {
			SynchronizeBuffers(kept_buffers, kept_ranges);
		}
		return;
	}
	if (m_span_copies.size() < buffers.size()) {
		m_span_copies.resize(buffers.size());
	}
	m_span_sizes.assign(buffers.size(), 0);
	for (size_t index = 0; index < buffers.size(); index++) {
		m_span_copies[index].clear();
	}
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRanges(
	    ranges,
	    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
		    m_span_copies[index].emplace_back(m_span_sizes[index], buffers[index]->Offset(address),
		                                      bytes);
		    m_span_sizes[index] += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    for (size_t index = 0; index < buffers.size(); index++) {
			    const auto source =
			        UploadCopies(*buffers[index], m_span_copies[index], m_span_sizes[index]);
			    RecordBufferUpload(*buffers[index], m_span_copies[index], source);
		    }
	    },
	    m_device_sync_pass);
}

// Census of uploads that could not be handed to the copy worker.
struct UploadSyncStats {
	uint64_t uploads         = 0;
	uint64_t with_protects   = 0;
	uint64_t queued          = 0;
	uint64_t out_of_ring     = 0;
	uint64_t unbacked_groups = 0;
	uint64_t order_waits     = 0;
	uint64_t order_wait_ns   = 0;
	uint64_t copy_waits      = 0;
	uint64_t copy_wait_ns    = 0;
	uint64_t unbacked        = 0;
	uint64_t unbacked_bytes  = 0;
	uint64_t unbacked_pieces = 0;
	uint64_t example         = 0;
	uint64_t example_size    = 0;
} g_upload_sync;

static void LogUploadSync() {
	const auto s = std::exchange(g_upload_sync, {});
	std::fprintf(stderr,
	             "[upload-sync] %llu uploads, %llu with page protections to apply: %llu handed to the worker, %llu not in "
	             "the ring, %llu with a copy that has no single backing; waited %llu times %.1f ms for the protection "
	             "order and %llu times %.1f ms before a direct copy; %llu copies without a single backing, %.1f MiB, "
	             "%llu of them in backed pieces; last 0x%llx +0x%llx\n",
	             static_cast<unsigned long long>(s.uploads), static_cast<unsigned long long>(s.with_protects),
	             static_cast<unsigned long long>(s.queued), static_cast<unsigned long long>(s.out_of_ring),
	             static_cast<unsigned long long>(s.unbacked_groups), static_cast<unsigned long long>(s.order_waits),
	             static_cast<double>(s.order_wait_ns) / 1e6, static_cast<unsigned long long>(s.copy_waits),
	             static_cast<double>(s.copy_wait_ns) / 1e6, static_cast<unsigned long long>(s.unbacked),
	             static_cast<double>(s.unbacked_bytes) / 1048576.0, static_cast<unsigned long long>(s.unbacked_pieces),
	             static_cast<unsigned long long>(s.example), static_cast<unsigned long long>(s.example_size));
}

static bool QueuePiecesEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_QUEUE_BACKED_UPLOAD_PIECES");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

static bool ParallelBdaSyncEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PARALLEL_BDA_SYNC");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

static bool SmartCopyDrainEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SMART_COPY_DRAIN");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

// With the switch on, an upload whose source spans several backing mappings still goes to the copy
// worker together with its page protections, so the execution thread does not wait for the worker.
static bool BackedInPieces(uint64_t address, uint64_t size) {
	thread_local std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
	return QueuePiecesEnabled() && LibKernel::Memory::TryGetBackingPieces(address, size, pieces);
}

static bool QueueBackedUploadPieces(HostCopyQueue& queue, uint8_t* destination, uint64_t address, uint64_t size) {
	if (!QueuePiecesEnabled()) return false;
	thread_local std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
	if (!LibKernel::Memory::TryGetBackingPieces(address, size, pieces)) return false;

	// Copy registers each source for remap and submit drains. Earlier protection
	// jobs on this worker finish before it reads the first piece.
	for (const auto& [source, bytes]: pieces) {
		queue.Copy(destination, source, bytes);
		destination += bytes;
	}
	static thread_local uint64_t hits = 0;
	if (std::has_single_bit(++hits)) {
		std::fprintf(stderr, "[kyty-upload-pieces] issued=%" PRIu64 " last_pieces=%zu\n", hits, pieces.size());
	}
	return true;
}

thread_local uint64_t t_pass_spans = 0, t_pass_span_bytes = 0, t_pass_buffers = 0, t_pass_ranges = 0,
                      t_pass_range_bytes = 0;
thread_local uint64_t t_pass_upload_bytes = 0, t_pass_uploads = 0;

vk::Buffer BufferCache::UploadCopies(Buffer& buffer, std::span<vk::BufferCopy> copies,
                                     uint64_t total_size) {
	if (copies.empty()) {
		return nullptr;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
	g_write_block_stats.uploaded.fetch_add(total_size, std::memory_order_relaxed);
	if (m_device_sync_pass != 0) {
		t_pass_upload_bytes += total_size;
		t_pass_uploads++;
	}
	if (Common::FrameCensus::Enabled()) NoteChurnUpload(buffer, total_size);
	NoteAliasUpload(buffer, total_size);
	if (total_size >= (1ull << 20u) && BigBufferLog()) {
		std::fprintf(stderr, "[big-upload] buffer guest=0x%llx size=0x%llx host=%d bytes=%llu ranges=%zu first=0x%llx+0x%llx\n",
		             (unsigned long long)buffer.CpuAddress(), (unsigned long long)buffer.Size(), buffer.IsHostMemory() ? 1 : 0,
		             (unsigned long long)total_size, copies.size(),
		             (unsigned long long)(buffer.CpuAddress() + copies[0].dstOffset), (unsigned long long)copies[0].size);
	}

	auto*      host_copies = m_scheduler.HostCopies();
	auto* protections = ProtectionLane::find(host_copies);
	const auto ring        = m_staging_buffer.Mapped();
	const bool hand_over   = host_copies != nullptr && m_staging_buffer.IsCoherent() &&
	                         GuestGpu::IsGpuThread();
	const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		const bool in_ring =
		    hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size();
		const bool census = Common::FrameCensus::Enabled();
		const bool queue_pieces = QueuePiecesEnabled();
		g_upload_sync.uploads++;
		thread_local std::vector<const void*>                         backings;
		thread_local std::vector<std::pair<uint32_t, uint32_t>>       piece_spans;
		thread_local std::vector<std::pair<const uint8_t*, uint64_t>> all_pieces;
		thread_local std::vector<std::pair<const uint8_t*, uint64_t>> tmp_pieces;
		bool                                                          resolved = false;
		const auto resolve_all = [&] {
			if (resolved) return;
			resolved = true;
			backings.resize(copies.size());
			all_pieces.clear();
			if (queue_pieces) piece_spans.assign(copies.size(), {0u, 0u});
			for (size_t i = 0; i < copies.size(); ++i) {
				const auto address = buffer.CpuAddress() + copies[i].dstOffset;
				backings[i] = LibKernel::Memory::FindBackingPointer(address, copies[i].size);
				if (backings[i] == nullptr && queue_pieces &&
				    LibKernel::Memory::TryGetBackingPieces(address, copies[i].size, tmp_pieces)) {
					piece_spans[i] = {static_cast<uint32_t>(all_pieces.size()),
					                  static_cast<uint32_t>(tmp_pieces.size())};
					all_pieces.insert(all_pieces.end(), tmp_pieces.begin(), tmp_pieces.end());
				}
			}
		};
		if (auto& deferred = MemoryTracker::DeferredProtects(); !deferred.empty()) {
			bool queued = in_ring;
			if (queued) {
				resolve_all();
				for (size_t i = 0; i < copies.size(); ++i) {
					if (backings[i] == nullptr && (!queue_pieces || piece_spans[i].second == 0)) {
						queued = false;
						break;
					}
				}
			}
			g_upload_sync.with_protects++;
			(queued ? g_upload_sync.queued : !in_ring ? g_upload_sync.out_of_ring : g_upload_sync.unbacked_groups)++;
			// Preserve the global protection order when this group must run synchronously.
            if (!queued && protections && m_protect_jobs) {
				const auto started = census ? SteadyNs() : 0;
				protections->WaitAll();
				if (census) {
					g_upload_sync.order_waits++;
					g_upload_sync.order_wait_ns += static_cast<uint64_t>(SteadyNs() - started);
				}
			}
            const auto apply_protect = [](void* manager, uint64_t address, uint64_t size) {
				static_cast<RegionManager*>(manager)->ApplyDeferredProtection(address, size);
			};
            for (const auto& item: deferred) {
				if (queued) {
					if (protections) {
						protections->Queue(item.address, apply_protect, item.manager, item.address, item.size);
					} else {
						host_copies->Call(apply_protect, item.manager, item.address, item.size);
					}
				} else {
					item.manager->ApplyDeferredProtection(item.address, item.size);
				}
			}
			deferred.clear();
			if (queued) {
                m_protect_jobs = protections ? ProtectionLane::publish(*host_copies,*protections) : host_copies->Flush();
                static thread_local bool reported=false;
                if(!reported){reported=true;std::fprintf(stderr,"[protection-lane] parallel=%u workers=%zu first_ticket=%" PRIu64 "\n",unsigned(protections!=nullptr),protections?protections->Count():size_t{0},m_protect_jobs);}
            }
		}
		if (in_ring && !resolved) {
			resolve_all();
		}
		for (size_t i = 0; i < copies.size(); ++i) {
			auto&       copy    = copies[i];
			const auto  address = buffer.CpuAddress() + copy.dstOffset;
			const void* backing = in_ring ? backings[i] : nullptr;
			if (const auto big = ParallelBigUploadBytes(); backing != nullptr && big != 0 && copy.size >= big) {
				// Too much for the single copy worker within a frame: copy it now on the helper threads. As in
				// the synchronous path below, the group's queued protections and pending guest writes go first.
				if (m_protect_jobs != 0) {
					if (protections) protections->WaitAll();
					else host_copies->WaitFor(m_protect_jobs);
					m_protect_jobs = 0;
				}
				host_copies->WaitGuestWrites();
				CopyImageUpload(mapped + copy.srcOffset, backing, copy.size);
			} else if (backing != nullptr) {
				host_copies->Copy(mapped + copy.srcOffset, backing, copy.size);
			} else if (in_ring && queue_pieces && piece_spans[i].second != 0) {
				uint64_t   piece_off = 0;
				const auto [start, count] = piece_spans[i];
				for (uint32_t p = 0; p < count; ++p) {
					const auto& piece = all_pieces[start + p];
					host_copies->Copy(mapped + copy.srcOffset + piece_off, piece.first, piece.second);
					piece_off += piece.second;
				}
			} else {
				if (census) {
					thread_local std::vector<std::pair<const uint8_t*, uint64_t>> census_pieces;
					g_upload_sync.unbacked++;
					g_upload_sync.unbacked_bytes += copy.size;
					g_upload_sync.example      = address;
					g_upload_sync.example_size = copy.size;
					if (LibKernel::Memory::TryGetBackingPieces(address, copy.size, census_pieces)) g_upload_sync.unbacked_pieces++;
				}
				if (m_protect_jobs != 0 && host_copies != nullptr) {
					const auto started = census ? SteadyNs() : 0;
					if (protections) protections->WaitAll();
					else host_copies->WaitFor(m_protect_jobs);
					m_protect_jobs = 0;
					if (census) {
						g_upload_sync.copy_waits++;
						g_upload_sync.copy_wait_ns += static_cast<uint64_t>(SteadyNs() - started);
					}
				}
				if (host_copies != nullptr) {
					host_copies->WaitGuestWrites();
				}
				if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset, copy.size)) {
					EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				}
			}
			copy.srcOffset += base_offset;
		}
	}, !m_upload_batching);
	return source.first->Handle();
}

void BufferCache::StreamGuestData(uint8_t* destination, uint64_t vaddr, uint64_t size) {
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (const void* source = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size)) {
			if (m_stream_in_place) {
				if (copies->HasPendingGuestWrites() && copies->MayWriteTo(source, size)) {
					copies->WaitGuestWrites();
				}
				copies->CopyInline(destination, source, size);
			} else {
				copies->Copy(destination, source, size);
			}
			return;
		}
		if (copies->HasPendingGuestWrites()) {
			copies->WaitGuestWrites();
		}
	}
	if (!LibKernel::Memory::TryReadBacking(vaddr, destination, size) &&
	    !LibKernel::Memory::CopySparseMemory(vaddr, destination, size)) {
		EXIT("BufferCache: failed to read sparse guest buffer memory at 0x%" PRIx64 " size 0x%" PRIx64
		     "\n",
		     vaddr, size);
	}
}

std::optional<uint64_t> BufferCache::StreamGuestRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const uint64_t base   = vaddr & ~uint64_t {255};
	const uint64_t bytes  = vaddr + size - base;
	const void*    source = Libs::LibKernel::Memory::FindBackingPointer(base, bytes);
	if (source == nullptr) {
		return std::nullopt;
	}
	auto [mapped, offset] = m_stream_buffer.Map(bytes, 256, false);
	if (mapped == nullptr) {
		return std::nullopt;
	}
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (m_stream_in_place) {
			if (copies->HasPendingGuestWrites() && copies->MayWriteTo(source, bytes)) {
				copies->WaitGuestWrites();
			}
			copies->CopyInline(mapped, source, bytes);
		} else {
			copies->Copy(mapped, source, bytes);
		}
	} else {
		if (copies != nullptr && GuestGpu::IsGpuThread() && copies->HasPendingGuestWrites() &&
		    copies->MayWriteTo(source, bytes)) {
			copies->WaitGuestWrites();
		}
		std::memcpy(mapped, source, bytes);
	}
	m_stream_buffer.Commit();
	return offset + (vaddr - base);
}

std::optional<uint64_t> BufferCache::FindStreamCopy(uint64_t vaddr, uint64_t size) {
	if (m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const auto& stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
	if (stream.vaddr == vaddr && stream.size == size &&
	    stream.window == m_scheduler.Context().GetRenderExecutor().DrawWindow() &&
	    stream.lap == m_stream_buffer.Lap() && stream.write_generation == m_gpu_write_generation) {
		return stream.offset;
	}
	return std::nullopt;
}

void BufferCache::NoteStreamCopy(uint64_t vaddr, uint64_t size, uint64_t offset) {
	(*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots] = {
	    .vaddr            = vaddr,
	    .size             = size,
	    .window           = m_scheduler.Context().GetRenderExecutor().DrawWindow(),
	    .lap              = m_stream_buffer.Lap(),
	    .write_generation = m_gpu_write_generation,
	    .offset           = offset};
}

StreamBuffer& BufferCache::GetTableUploadBuffer() {
	if (!m_table_upload) {
		m_table_upload = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::Stream, 32 * MiB);
	}
	return *m_table_upload;
}

vk::DeviceAddress BufferCache::TableUpload(const void* data, uint64_t size) {
	if (!m_table_upload) {
		m_table_upload = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::Stream, 32 * MiB);
	}
	return m_table_upload->BufferDeviceAddress() + m_table_upload->Copy(data, size, 16);
}

uint64_t BufferCache::StreamUpload(const void* data, uint64_t size, uint64_t alignment) {
	auto* copies = m_scheduler.HostCopies();
	if (copies == nullptr || !m_stream_buffer.IsCoherent() || !GuestGpu::IsGpuThread()) {
		return m_stream_buffer.Copy(data, size, alignment);
	}
	const auto [mapped, offset] = m_stream_buffer.Map(size, alignment);
	EXIT_IF(mapped == nullptr);
	copies->CopyInline(mapped, data, size);
	m_stream_buffer.Commit();
	return offset;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	if (is_written) {
		Common::WriteJournal::Note(Common::WriteJournal::GpuMarked, vaddr, size, Common::WriteJournal::bound_shader);
		if (PageManager::HotPagesEnabled()) {
			m_scheduler.Context().CollectHotPageWrites(vaddr, size);
		}
		if (IsBufferInvalid(id)) {
			if (const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits); owner != nullptr && *owner) {
				if (const auto* b = GetBufferIfLive(*owner); b != nullptr && b->IsInBounds(vaddr, size)) {
					id = *owner;
				}
			}
		}
		const uint64_t write_limit =
		    (m_dma_copy_write && AliasDmaCopyMax() != 0) ? AliasDmaCopyMax() : AliasGpuWriteMax();
		if (m_alias_live != 0 && (!AliasGpuWrites() || size > write_limit)) {
			const bool known_non_alias = !IsBufferInvalid(id) &&
			                             m_slot_buffers[id].IsInBounds(vaddr, size) &&
			                             !m_slot_buffers[id].IsHostMemory();
			if (!known_non_alias && DealiasRange(vaddr, size)) {
				m_alias_stats.undone_write++;
			}
		}
	}

	const bool  plain_read = !is_written;
	ObtainMemo* memo       = nullptr;
	uint64_t    cpu_epoch  = 0;
	const auto  page       = vaddr >> CACHING_PAGEBITS;
	const bool  in_page    = plain_read && size != 0 &&
	                         ((vaddr + size - 1) >> CACHING_PAGEBITS) == page;
	PageMemo*   page_memo  = nullptr;
	uint32_t    page_bits  = 0;
	if (plain_read) {
		cpu_epoch = CpuDirtyEpoch(vaddr, size);
		if (in_page) {
			page_memo = &(*m_page_memo)[(page * 0x9e3779b97f4a7c15ull >> 32u) % PageMemoSlots];
			const auto first = (vaddr & (CACHING_PAGESIZE - 1)) / TRACKER_PAGE_SIZE;
			const auto last  = ((vaddr + size - 1) & (CACHING_PAGESIZE - 1)) / TRACKER_PAGE_SIZE;
			page_bits        = ((2u << last) - 1u) & ~((1u << first) - 1u);
			if (page_memo->page == page && page_memo->buffer_epoch == m_buffer_set_epoch &&
			    page_memo->cpu_epoch == cpu_epoch && (page_memo->clean & page_bits) == page_bits &&
			    (!is_texel_buffer || NoImageStartsAt(vaddr))) {
				auto& buffer = m_slot_buffers[page_memo->id];
				TouchBuffer(buffer);
				return {&buffer, vaddr - page_memo->buffer_address};
			}
		} else {
			const auto hash = (vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull;
			memo            = &(*m_obtain_memo)[(hash >> 32u) % ObtainMemoSlots];
			if (memo->vaddr == vaddr && memo->size == size && memo->texel == is_texel_buffer &&
			    memo->buffer_epoch == m_buffer_set_epoch && memo->cpu_epoch == cpu_epoch &&
			    (!is_texel_buffer || NoImageStartsAt(vaddr))) {
				auto& buffer = m_slot_buffers[memo->id];
				TouchBuffer(buffer);
				return {&buffer, memo->offset};
			}
		}
	}

	const bool  small_read = !is_written && size <= CACHING_PAGESIZE;
	StreamMemo* stream     = nullptr;
	uint64_t    window     = 0;
	if (small_read &&
	    !(m_memory_tracker.MayBeGpuModified(vaddr, size) && m_memory_tracker.IsRegionGpuModified(vaddr, size))) {
		window = m_scheduler.Context().GetRenderExecutor().DrawWindow();
		stream = &(*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) %
		                           StreamMemoSlots];
		if (stream->vaddr == vaddr && stream->size == size && stream->window == window &&
		    stream->lap == m_stream_buffer.Lap() &&
		    stream->write_generation == m_gpu_write_generation) {
			return {&m_stream_buffer, stream->offset};
		}
	}

	if (stream != nullptr && m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			StreamGuestData(mapped, vaddr, size);
			m_stream_buffer.Commit();
			*stream = {.vaddr            = vaddr,
			           .size             = size,
			           .window           = window,
			           .lap              = m_stream_buffer.Lap(),
			           .write_generation = m_gpu_write_generation,
			           .offset           = offset};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	if (m_atomic_shader_write && !IsBufferInvalid(id)) {
		auto& target = m_slot_buffers[id];
		target.alias_had_large_shader_write = true;
		if (target.IsHostMemory()) {
			m_pending_atomic_dealias.emplace_back(target.CpuAddress(), target.Size());
		}
	}
	if (is_written && !m_dma_copy_write && AliasReadbackBuffersLevel() >= 2u && AliasEnabled() &&
	    AliasGpuWrites() && !IsBufferInvalid(id) && GuestGpu::IsGpuThread() && m_scheduler.Active() &&
	    !m_scheduler.Current().IsInvalid() && !m_scheduler.Current().IsRendering()) {
		auto& candidate = m_slot_buffers[id];
		if (candidate.alias_readback_candidate && !candidate.IsHostMemory() &&
		    !candidate.alias_had_large_shader_write && size <= AliasGpuWriteMax() &&
		    candidate.Size() <= AliasReadbackMaxSize() && candidate.last_upload_frame != m_gc_tick &&
		    !m_memory_tracker.IsRegionGpuModified(candidate.CpuAddress(), candidate.Size())) {
			DrainSelfReleasedHostRanges();
			candidate.last_upload_frame = m_gc_tick;
			const auto cand_addr        = candidate.CpuAddress();
			const auto cand_size        = candidate.Size();
			if (TryAlias(id)) {
				g_readback_stats.dma_alias_made.fetch_add(1, std::memory_order_relaxed);
				id = FindBuffer(vaddr, size);
			} else if (m_alias_denied.Intersects(cand_addr, cand_size)) {
				m_slot_buffers[id].alias_readback_candidate = false;
			}
		}
	}

	WrittenMemo* written           = nullptr;
	uint64_t     written_cpu_epoch = 0;
	uint64_t     written_gpu_epoch = 0;
	if (is_written) {
		if (m_memory_tracker.WrittenMemoState(vaddr, size, written_cpu_epoch, written_gpu_epoch)) {
			const auto hash = (vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull;
			written         = &(*m_written_memo)[(hash >> 32u) % WrittenMemoSlots];
			if (written->vaddr == vaddr && written->size == size &&
			    written->buffer_epoch == m_buffer_set_epoch && written->cpu_epoch == written_cpu_epoch &&
			    written->gpu_epoch == written_gpu_epoch &&
			    (IsBufferInvalid(id) || id == written->id)) {
				g_readback_stats.written_memo_hits.fetch_add(1, std::memory_order_relaxed);
				auto& buffer = m_slot_buffers[written->id];
				TouchBuffer(buffer);
				m_gpu_write_generation++;
				NoteGpuWriteForCensus(vaddr, size, m_census_write_kind, m_scheduler.CurrentTick());
				NoteChurnWrite(buffer, size, 0);
				if (m_gpu_modified_ranges.Add(vaddr, size)) {
					NoteGpuModifiedChange(vaddr, size, true);
				}
				ForgetColorMetadataChecks(vaddr, size);
				NoteWrite(vaddr, size);
				if (EagerReadbackOn()) {
					NoteEagerWrite(vaddr, size);
				}
				return {&buffer, buffer.Offset(vaddr)};
			}
		} else {
			g_readback_stats.written_memo_bypassed.fetch_add(1, std::memory_order_relaxed);
		}
	}

	auto& buffer = m_slot_buffers[id];
	if (is_written && !buffer.IsHostMemory()) {
		if (m_dma_copy_write) {
			if (AliasDmaCopyMax() != 0 && size <= AliasDmaCopyMax()) {
				buffer.alias_had_dma_copy_write = true;
			} else if (size > AliasGpuWriteMax()) {
				buffer.alias_had_large_shader_write = true;
			}
		} else if (size > AliasGpuWriteMax()) {
			buffer.alias_had_large_shader_write = true;
		}
	}
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (written != nullptr && !buffer.IsHostMemory()) {
		*written = {.vaddr        = vaddr,
		            .size         = size,
		            .buffer_epoch = m_buffer_set_epoch,
		            .cpu_epoch    = written_cpu_epoch,
		            .gpu_epoch    = written_gpu_epoch,
		            .id           = id};
	}
	if ((page_memo != nullptr || memo != nullptr) && (!is_texel_buffer || NoImageStartsAt(vaddr)) &&
	    (buffer.IsHostMemory() || !m_memory_tracker.IsRegionCpuModified(vaddr, size))) {
		if (page_memo != nullptr) {
			const auto page_address = page << CACHING_PAGEBITS;
			if (page_memo->page == page && page_memo->buffer_epoch == m_buffer_set_epoch &&
			    page_memo->cpu_epoch == cpu_epoch && page_memo->id == id) {
				page_memo->clean |= page_bits;
			} else if (buffer.IsInBounds(page_address, CACHING_PAGESIZE)) {
				const bool all_clean =
				    buffer.IsHostMemory() ||
				    !m_memory_tracker.IsRegionCpuModified(page_address, CACHING_PAGESIZE);
				*page_memo = {.page           = page,
				              .buffer_epoch   = m_buffer_set_epoch,
				              .cpu_epoch      = cpu_epoch,
				              .buffer_address = buffer.CpuAddress(),
				              .id             = id,
				              .clean          = all_clean ? AllPageBits : page_bits};
			}
		} else if (memo != nullptr) {
			*memo = {.vaddr        = vaddr,
			         .size         = size,
			         .buffer_epoch = m_buffer_set_epoch,
			         .cpu_epoch    = cpu_epoch,
			         .offset       = buffer.Offset(vaddr),
			         .id           = id,
			         .texel        = is_texel_buffer};
		}
	}
	if (is_written) {
		m_gpu_write_generation++;
		NoteGpuWriteForCensus(vaddr, size, m_census_write_kind, m_scheduler.CurrentTick());
		NoteChurnWrite(buffer, size, 0);
		if (m_gpu_modified_ranges.Add(vaddr, size)) {
			NoteGpuModifiedChange(vaddr, size, true);
		}
		ForgetColorMetadataChecks(vaddr, size);
		NoteWrite(vaddr, size);
		if (EagerReadbackOn()) {
			NoteEagerWrite(vaddr, size);
		}
	}
	return {&buffer, buffer.Offset(vaddr)};
}

bool BufferCache::PrepareDeviceAddressRead(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return true;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		Common::HackNotice::Report("device address read outside guest memory skipped with the ray tracing data that "
		                           "needed it",
		                           "BufferCache::PrepareDeviceAddressRead", 0, 0,
		                           fmt::format("0x{:x}, {} bytes", vaddr, size));
		return false;
	}
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
	return true;
}

static bool AsyncImageStaging() {
	static const bool enabled = [] {
		if (const char* value = std::getenv("KYTY_ASYNC_IMAGE_STAGING"); value != nullptr && value[0] != '\0')
			return value[0] != '0';
		return ::Loader::DemonsSoulsTitle::IsSupportedGame();
	}();
	return enabled;
}

#ifdef _WIN32
static std::optional<uint64_t> TryFillZeroImageUpload(StreamBuffer& staging, HostCopyQueue* host,
                                                      uint64_t address, uint64_t size) {
	static const bool survey = [] {
		const char* setting = std::getenv("KYTY_IMAGE_ZERO_TRACE");
		return setting && std::strcmp(setting, "1") == 0;
	}();
	static const bool enabled = [] {
		const char* setting = std::getenv("KYTY_ZERO_IMAGE_STAGING");
		return setting && std::strcmp(setting, "1") == 0;
	}();
	if ((!enabled && !survey) || size < 64 * MiB) return {};
	const bool eligible = enabled && size % 4 == 0 && size <= staging.Size() && staging.IsCoherent() &&
	                      GuestGpu::IsGpuThread() && (!host || (!AsyncImageStaging() && host->IsIdle()));
	if (!eligible && !survey) return {};
	const auto epoch = Libs::LibKernel::Memory::BackingEpoch();
	thread_local std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
	if (!Libs::LibKernel::Memory::TryGetSparseBackingPieces(address, size, pieces)) return {};
	alignas(64) static constexpr std::array<uint8_t, 65536> zeros {};
	const auto start = survey ? Common::FrameCensus::Now() : 0;
	uint64_t examined = 0, zero_bytes = 0, zero_runs = 0, holes = 0;
	bool previous_zero = false;
	for (const auto& [piece, length] : pieces) {
		if (length > size - examined) return {};
		if (!piece) holes += length;
		for (uint64_t offset = 0; offset < length;) {
			const auto bytes = std::min<uint64_t>(length - offset, zeros.size());
			// The ordinary synchronous sparse upload fills unbacked holes with zero.
			const bool zero = !piece || std::memcmp(piece + offset, zeros.data(), bytes) == 0;
			if (!zero && !survey) return {};
			if (zero) {
				zero_bytes += bytes;
				zero_runs += !previous_zero;
			}
			previous_zero = zero;
			offset += bytes;
		}
		examined += length;
	}
	std::optional<uint64_t> result;
	if (eligible && examined == size && zero_bytes == size && Libs::LibKernel::Memory::BackingEpoch() == epoch) {
		if (auto [mapped, offset] = staging.Map(size, 16, false); mapped) {
			// Commit reserves the same ring interval through the consuming command's tick.
			staging.Commit();
			staging.Fill(offset, size, 0);
			result = offset;
		}
	}
	if (survey) {
		std::fprintf(stderr, "[image-zero-blocks] addr=%#" PRIx64 " bytes=%" PRIu64 " examined=%" PRIu64
		             " pieces=%zu zero_bytes=%" PRIu64 " zero_runs=%" PRIu64 " holes=%" PRIu64 " eligible=%u filled=%u"
		             " start=%" PRIu64 " end=%" PRIu64 "\n", address, size, examined, pieces.size(),
		             zero_bytes, zero_runs, holes, unsigned(eligible), unsigned(result.has_value()), start, Common::FrameCensus::Now());
	}
	return result;
}
#endif

#if defined(ANYPS5_KYTY) && defined(_WIN32)
static bool VisibleVolumeStagingEnabled() {
	static const bool enabled = [] {
		const auto* setting = std::getenv("KYTY_VISIBLE_VOLUME_STAGING");
		return setting && std::strcmp(setting, "1") == 0;
	}();
	return enabled;
}

static bool IsCompactVolumeFormat(const ImageInfo& info) {
	const auto& block = info.tiling.block;
	return info.IsVolume() && info.resources.layers == 1 && info.samples == 1 &&
	       info.tile_mode == Prospero::TileMode::kRenderTarget && info.pixel_format == vk::Format::eR16G16B16A16Sfloat &&
	       info.guest_format == Prospero::BufferFormat::k16_16_16_16Float && info.GetColorTransform() == ColorTransform::None &&
	       info.metadata.compression == VideoOutCompression::Uncompressed && info.bytes_per_block == 8 &&
	       block.family == TileBlockFamily::RenderTarget64KB && block.bytes_per_element == 8 && block.block_size == 65536 &&
	       block.block_width == 128 && block.block_height == 64 && block.block_depth == 1 &&
	       info.tiling.texel_width == 1 && info.tiling.texel_height == 1;
}

static bool MatchesVisibleVolume(const ImageInfo& info) {
	const auto& mip = info.mip_layout[0];
	return info.extent == vk::Extent3D{VisibleVolume::Width, VisibleVolume::Height, VisibleVolume::Depth} &&
	       info.resources.levels == 1 && IsCompactVolumeFormat(info) && info.first_tail_level > 0 &&
	       mip.offset == 0 && mip.pitch == 256 && mip.height == 192 && mip.surface_z == 0 &&
	       mip.tail_x == 0 && mip.tail_y == 0 && mip.size == VisibleVolume::SliceBytes &&
	       info.tiled_slice_stride == VisibleVolume::SliceBytes;
}
#endif

std::optional<vk::DescriptorBufferInfo> BufferCache::TryStageCompactVolume(const Image& image) {
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_COMPACT_VOLUME_UPLOAD");
		return value && std::strcmp(value, "1") == 0;
	}();
	static const bool enable_mips = [] {
		const auto* value = std::getenv("KYTY_COMPACT_VOLUME_MIPS");
		return value && std::strcmp(value, "1") == 0;
	}();
	static const bool parallel_mips = [] {
		const auto* value = std::getenv("KYTY_PARALLEL_COMPACT_VOLUME_MIPS");
		return value && std::strcmp(value, "1") == 0;
	}();
	static const bool parallel_single = [] {
		const auto* value = std::getenv("KYTY_PARALLEL_COMPACT_VOLUME_UPLOAD");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto& info = image.info;
	const bool four_mips = info.resources.levels == 4;
	if (!(four_mips ? enable_mips : enabled) || !GuestGpu::IsGpuThread() ||
	    !info.data.Valid() || !image.registered ||
	    image.track_addr != info.data.address || image.track_addr_end != info.data.End() || !image.untracked_holes.empty() ||
	    !image.backing.image || image.backing.image_type != vk::ImageType::e3D ||
	    image.backing.format != info.pixel_format || image.backing.extent != info.extent ||
	    image.backing.layers != 1 || image.backing.mip_levels != info.resources.levels || image.backing.samples != 1 ||
	    !(image.backing.usage & vk::ImageUsageFlagBits::eTransferDst)) return {};
	if (four_mips) {
		if (!IsCompactVolumeFormat(info) || !CompactVolumeMips::MatchesLayout(info)) return {};
	} else {
		const auto& mip = info.mip_layout[0];
		if (info.data.size != VisibleVolume::SourceBytes || !MatchesVisibleVolume(info) ||
		    mip.linear_offset != 0 || mip.linear_pitch != VisibleVolume::Width ||
		    mip.linear_size != CompactVolume::PlaneBytes || info.LinearSize() != CompactVolume::PackedBytes ||
		    (info.linear_slice_stride != 0 && info.linear_slice_stride != CompactVolume::PlaneBytes)) return {};
	}
	const unsigned packed_bytes = four_mips ? CompactVolumeMips::PackedBytes : CompactVolume::PackedBytes;
	const auto* host = m_scheduler.HostCopies();
	if ((host && (AsyncImageStaging() || host->HasPendingGuestWrites())) ||
	    IsRegionRegistered(info.data.address, info.data.size) || IsRegionGpuModified(info.data.address, info.data.size)) return {};

	const void* view = nullptr;
	uint64_t guest_bytes = 0, view_bytes = 0;
	const auto epoch = LibKernel::Memory::BackingEpoch();
	thread_local std::vector<VisibleVolume::BackingPiece> pieces;
	if (!LibKernel::Memory::BackingViewRange(&view, &guest_bytes, &view_bytes) ||
	    !LibKernel::Memory::TryGetSparseBackingPieces(info.data.address, info.data.size, pieces) ||
	    pieces.empty() || LibKernel::Memory::BackingEpoch() != epoch) return {};

	// Reserve the upload ring through the consuming command's tick. On a remap, retire
	// the private reservation and let the caller restart from its ordinary owner lookup.
	const auto [mapped, offset] = m_staging_buffer.Map(packed_bytes, 16, false);
	if (!mapped) return {};
	static const bool timing = [] {
		const auto* value = std::getenv("KYTY_IMAGE_STAGING_TIMING");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto start = timing ? Common::FrameCensus::Now() : 0;
	const std::span<uint8_t> destination{mapped, packed_bytes};
	unsigned scheduled_slices = 0;
	const auto pack = [&](auto schedule) {
		return four_mips ? CompactVolumeMips::Pack(destination, pieces, schedule)
		                 : CompactVolume::Pack(destination, pieces, schedule);
	};
	const bool parallel = four_mips ? parallel_mips : parallel_single;
	const bool packed = parallel ? pack(CompactVolume::ParallelSlices{GetExecHelpers(), scheduled_slices})
	                             : pack(CompactVolume::SerialSlices{});
	const auto end = timing ? Common::FrameCensus::Now() : 0;
	m_staging_buffer.Commit();
	if (!packed || LibKernel::Memory::BackingEpoch() != epoch) return {};
	static thread_local uint64_t hits[2] {};
	if (++hits[four_mips] == 1 || timing) {
		std::fprintf(stderr, "[image-compact-staging] addr=%#" PRIx64 " bytes=%" PRIu64
		             " staged=%u pieces=%zu start=%" PRIu64 " end=%" PRIu64 " levels=%u parallel=%u scheduled_slices=%u\n",
		             info.data.address, info.data.size, packed_bytes, pieces.size(),
		             start, end, unsigned(info.resources.levels), unsigned(scheduled_slices != 0), scheduled_slices);
	}
	return vk::DescriptorBufferInfo{m_staging_buffer.Handle(), offset, packed_bytes};
#else
	(void)image;
	return {};
#endif
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size,
                                                              const ImageInfo* detile_layout) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}
	auto*      host_copies = m_scheduler.HostCopies();
#ifdef _WIN32
	if (const auto offset = TryFillZeroImageUpload(m_staging_buffer, host_copies, vaddr, size))
		return {&m_staging_buffer, *offset};
#endif
	const auto ring        = m_staging_buffer.Mapped();
	const bool hand_over   = host_copies != nullptr && m_staging_buffer.IsCoherent() && GuestGpu::IsGpuThread() &&
	                         AsyncImageStaging();
	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size()) {
			if (const void* backing = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size)) {
				host_copies->Copy(mapped, backing, size);
				(void)host_copies->Flush();
				return;
			}
			thread_local std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
			if (Libs::LibKernel::Memory::TryGetSparseBackingPieces(vaddr, size, pieces)) {
				uint64_t offset = 0;
				for (const auto& [piece, bytes]: pieces) {
					if (piece != nullptr) {
						host_copies->Copy(mapped + offset, piece, bytes);
					} else {
						host_copies->Call([](void*, uint64_t destination, uint64_t count) {
							std::memset(reinterpret_cast<void*>(destination), 0, count);
						}, nullptr, reinterpret_cast<uint64_t>(mapped + offset), bytes);
					}
					offset += bytes;
				}
				(void)host_copies->Flush();
				return;
			}
		}
		static const bool trace_large = [] {
			const char* setting = std::getenv("KYTY_IMAGE_STAGING_TIMING");
			return setting && !std::strcmp(setting, "1");
		}();
		static const bool parallel = [] {
			const char* setting = std::getenv("KYTY_PARALLEL_IMAGE_STAGING");
			return setting && !std::strcmp(setting, "1");
		}();
		const bool large = size >= 4 * MiB;
		const uint64_t start = trace_large && large ? Common::FrameCensus::Now() : 0;
#if defined(ANYPS5_KYTY) && defined(_WIN32)
		// Use the ordinary synchronous upload reservation and its original offsets. A
		// changed mapping discards the speculative private bytes via the full copy below.
		if (detile_layout && size == VisibleVolume::SourceBytes && detile_layout->data.address == vaddr &&
		    detile_layout->data.size == size && VisibleVolumeStagingEnabled() && MatchesVisibleVolume(*detile_layout) && GuestGpu::IsGpuThread() &&
		    !hand_over && (!host_copies || !host_copies->HasPendingGuestWrites()) && !IsRegionRegistered(vaddr, size) &&
		    !IsRegionGpuModified(vaddr, size)) {
			const void* view = nullptr;
			uint64_t guest_bytes = 0, view_bytes = 0;
			const auto epoch = LibKernel::Memory::BackingEpoch();
			thread_local std::vector<VisibleVolume::BackingPiece> pieces;
			if (LibKernel::Memory::BackingViewRange(&view, &guest_bytes, &view_bytes) &&
			    LibKernel::Memory::TryGetSparseBackingPieces(vaddr, size, pieces) &&
			    VisibleVolume::Stage(mapped, pieces) && LibKernel::Memory::BackingEpoch() == epoch) {
				if (start) {
					std::fprintf(stderr, "[image-visible-staging] addr=%#" PRIx64 " bytes=%" PRIu64
					             " staged=%u runs=%u pieces=%zu start=%" PRIu64 " end=%" PRIu64 "\n",
					             vaddr, size, VisibleVolume::RunBytes * VisibleVolume::RunCount,
					             VisibleVolume::RunCount, pieces.size(), start, Common::FrameCensus::Now());
				}
				return;
			}
		}
#endif
		const void* backing = nullptr;
		bool        by_runs = false;
#ifdef _WIN32
		if (large && parallel && GuestGpu::IsGpuThread()) {
			backing = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size);
			thread_local std::vector<std::pair<const uint8_t*, uint64_t>> runs;
			if (!backing && Libs::LibKernel::Memory::TryGetSparseBackingPieces(vaddr, size, runs)) {
				// The runs the sparse read below would copy one after another.
				uint64_t total = 0;
				for (const auto& run: runs) total += run.second;
				if (total == size) {
					uint64_t offset = 0;
					for (const auto& [piece, bytes]: runs) {
						if (piece == nullptr) {
							std::memset(mapped + offset, 0, bytes);
						} else if (bytes >= MiB) {
							CopyImageUpload(mapped + offset, piece, bytes);
						} else {
							std::memcpy(mapped + offset, piece, bytes);
						}
						offset += bytes;
					}
					by_runs = true;
				}
			}
		}
#endif
		if (backing) {
			CopyImageUpload(mapped, backing, size);
		} else if (by_runs) {
		} else if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size) &&
		    !Libs::LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
		if (start) {
			const auto end = Common::FrameCensus::Now();
			std::fprintf(stderr, "[image-staging] addr=%#" PRIx64 " bytes=%" PRIu64 " parallel=%u start=%" PRIu64 " end=%" PRIu64 "\n",
			             vaddr, size, backing != nullptr ? 1u : by_runs ? 2u : 0u, start, end);
		}
	});
}

void BufferCache::DrainHostCopies() {
	if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && GuestGpu::IsGpuThread()) {
		if (auto* protections = ProtectionLane::find(copies)) ProtectionLane::drain(*copies,*protections);
        else copies->Drain();
	}
}

void BufferCache::DrainHostCopiesForWrite(uint64_t vaddr, uint64_t size, bool already_invalidated) {
	if (!SmartCopyDrainEnabled()) {
		DrainHostCopies();
		return;
	}
	auto* copies = m_scheduler.HostCopies();
	if (copies == nullptr || !GuestGpu::IsGpuThread() || size == 0) {
		return;
	}
	bool need_copies = true;
	bool need_writes = copies->HasPendingGuestWrites();
	if (const void* backing = LibKernel::Memory::FindBackingPointer(vaddr, size); backing != nullptr) {
		need_copies = copies->MayReadFrom(backing, size);
		if (need_writes) {
			need_writes = copies->MayWriteTo(backing, size);
		}
	} else {
		thread_local std::vector<std::pair<const uint8_t*, uint64_t>> write_pieces;
		if (LibKernel::Memory::TryGetBackingPieces(vaddr, size, write_pieces)) {
			need_copies = false;
			need_writes = false;
			for (const auto& piece: write_pieces) {
				if (!need_copies && copies->MayReadFrom(piece.first, piece.second)) {
					need_copies = true;
				}
				if (!need_writes && copies->MayWriteTo(piece.first, piece.second)) {
					need_writes = true;
				}
				if (need_copies && need_writes) {
					break;
				}
			}
		}
	}
	if (!already_invalidated) {
		if (auto* protections = ProtectionLane::find(copies)) {
			const auto first_region = vaddr / TRACKER_REGION_SIZE;
			const auto last_region  = (vaddr + size - 1) / TRACKER_REGION_SIZE;
			for (auto r = first_region; r <= last_region; ++r) {
				if (m_memory_tracker.DeferredProtectionPending(r * TRACKER_REGION_SIZE)) {
					protections->WaitRegion(r * TRACKER_REGION_SIZE);
				}
			}
		}
	}
	if (need_copies) {
		copies->Drain();
	}
	if (need_writes) {
		copies->WaitGuestWrites();
	}
}

void BufferCache::FlushDeferredProtectsToLane() {
	auto& deferred = MemoryTracker::DeferredProtects();
	if (deferred.empty()) {
		return;
	}
	auto* host_copies = m_scheduler.HostCopies();
	auto* protections = ProtectionLane::find(host_copies);
	if (host_copies != nullptr && GuestGpu::IsGpuThread()) {
		const auto apply_protect = [](void* manager, uint64_t address, uint64_t size) {
			static_cast<RegionManager*>(manager)->ApplyDeferredProtection(address, size);
		};
		for (const auto& item: deferred) {
			if (protections) {
				protections->Queue(item.address, apply_protect, item.manager, item.address, item.size);
			} else {
				host_copies->Call(apply_protect, item.manager, item.address, item.size);
			}
		}
		m_protect_jobs = protections ? ProtectionLane::publish(*host_copies, *protections) : host_copies->Flush();
	} else {
		if (protections && m_protect_jobs != 0) {
			protections->WaitAll();
			m_protect_jobs = 0;
		}
		for (const auto& item: deferred) {
			item.manager->ApplyDeferredProtection(item.address, item.size);
		}
	}
	deferred.clear();
}

bool BufferCache::InGuestMemoryBuffer(uint64_t vaddr, uint64_t size) {
	if (m_alias_live == 0 || size == 0) {
		return false;
	}
	for (const auto address: {vaddr, vaddr + size - 1}) {
		const auto* owner = m_page_table.Find(address >> PageTable::kPageBits);
		if (owner != nullptr && *owner) {
			if (const auto* buffer = GetBufferIfLive(*owner); buffer != nullptr && buffer->IsHostMemory()) {
				return true;
			}
		}
	}
	return false;
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	const Common::FrameCensus::SiteTag site("dma fill");
	m_gpu_write_generation++;
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_scheduler.EndRendering();
		m_scheduler.Context().GetRenderExecutor().FlushDeferredDispatchBarrier();
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	(void)m_texture_cache.ClearMeta(vaddr);
	if (value == 0 && !IsRegionRegistered(vaddr, size) && m_texture_cache.IsRegionRegistered(vaddr, size)) {
		m_scheduler.EndRendering();
		m_scheduler.Context().GetRenderExecutor().FlushDeferredDispatchBarrier();
		if (m_texture_cache.TryFillZeroImage(m_scheduler.Current(), vaddr, size)) {
			InvalidateMemory(vaddr, size);
			return;
		}
	}
	if (!IsRegionGpuModified(vaddr, size) && !(AliasGpuFills() && InGuestMemoryBuffer(vaddr, size))) {
		InvalidateMemory(vaddr, size);
		m_texture_cache.InvalidateMemory(vaddr, size);
		if (SmartCopyDrainEnabled()) {
			if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && GuestGpu::IsGpuThread()) {
				if (void* backing = LibKernel::Memory::FindWritableBackingPointer(vaddr, size);
				    backing != nullptr && copies->MayReadFrom(backing, size)) {
					copies->QueueGuestFill(backing, size, value);
					LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
					if (TableSource::tracking.load(std::memory_order_relaxed))
						TableSource::WriteRange(TableSource::Write::Fill, vaddr, size, value);
					return;
				}
			}
		}
		DrainHostCopiesForWrite(vaddr, size, true);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		if (TableSource::tracking.load(std::memory_order_relaxed))
			TableSource::WriteRange(TableSource::Write::Fill, vaddr, size, value);
		return;
	}

	m_scheduler.EndRendering();
	m_scheduler.Context().GetRenderExecutor().FlushDeferredDispatchBarrier();
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size, BufferModSource::FillBuffer);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
	if (TableSource::tracking.load(std::memory_order_relaxed))
		TableSource::WriteRange(TableSource::Write::Fill, vaddr, size, value);
}

bool BufferCache::ReplicateBuffer(uint64_t destination, uint64_t count, uint64_t source,
                                  uint64_t pattern) {
	const auto size = count * sizeof(uint32_t);
	const auto from = pattern * sizeof(uint32_t);
	if (destination == 0 || source == 0 || ((destination | source) & 3u) != 0 || count == 0 ||
	    pattern == 0 || (destination < source + from && source < destination + size) ||
	    IsRegionGpuModified(destination, size) || IsRegionGpuModified(source, from) ||
	    m_texture_cache.FindImageFromRange(source, from) || (AliasGpuFills() && InGuestMemoryBuffer(destination, size))) {
		return false;
	}
	m_gpu_write_generation++;
	(void)m_texture_cache.ClearMeta(destination);
	InvalidateMemory(destination, size);
	m_texture_cache.InvalidateMemory(destination, size);
	DrainHostCopiesForWrite(destination, size, true);
	if (auto* copies = m_scheduler.HostCopies();
	    copies != nullptr && GuestGpu::IsGpuThread() && copies->HasPendingGuestWrites()) {
		const void* src_backing = LibKernel::Memory::FindBackingPointer(source, from);
		if (src_backing == nullptr || copies->MayWriteTo(src_backing, from)) {
			copies->WaitGuestWrites();
		}
	}
	auto*      target = reinterpret_cast<uint8_t*>(destination);
	const auto first  = std::min(size, from);
	std::memcpy(target, reinterpret_cast<const void*>(source), first);
	for (uint64_t written = first; written < size;) {
		const auto chunk = std::min(written, size - written);
		std::memcpy(target + written, target, chunk);
		written += chunk;
	}
	LibKernel::Memory::NoteEmulatorWrite(destination, size);
	return true;
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const Common::FrameCensus::SiteTag site(std::strcmp(Common::FrameCensus::t_site, "dispatch") == 0 ? "compute copy"
	                                                                                                   : "dma copy");
	m_gpu_write_generation++;
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.IsRegionRegistered(dst_vaddr, size)) {
		m_scheduler.EndRendering();
		m_scheduler.Context().GetRenderExecutor().FlushDeferredDispatchBarrier();
		if (m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
			return;
		}
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size) &&
	    !(AliasGpuFills() && InGuestMemoryBuffer(dst_vaddr, size))) {
		DrainHostCopiesForWrite(dst_vaddr, size);
		if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && GuestGpu::IsGpuThread()) {
			const void* src_backing = LibKernel::Memory::FindBackingPointer(src_vaddr, size);
			if (src_backing == nullptr || copies->MayWriteTo(src_backing, size)) {
				copies->WaitGuestWrites();
			}
		}
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		LibKernel::Memory::NoteEmulatorWrite(dst_vaddr, size);
		if (TableSource::tracking.load(std::memory_order_relaxed))
			TableSource::WriteRange(TableSource::Write::Copy, dst_vaddr, size, src_vaddr);
		return;
	}

	m_scheduler.EndRendering();
	m_scheduler.Context().GetRenderExecutor().FlushDeferredDispatchBarrier();
	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size, BufferModSource::CopyBuffer);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	auto       dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	if (dst_memory && AliasReadbackBuffers() && AliasEnabled() && AliasGpuWrites() &&
	    dst_id != src_id && !IsBufferInvalid(dst_id)) {
		auto& candidate = m_slot_buffers[dst_id];
		if (candidate.alias_readback_candidate && !candidate.IsHostMemory() &&
		    !candidate.alias_had_large_shader_write && candidate.Size() <= AliasReadbackMaxSize() &&
		    candidate.last_upload_frame != m_gc_tick &&
		    !m_memory_tracker.IsRegionGpuModified(candidate.CpuAddress(), candidate.Size())) {
			DrainSelfReleasedHostRanges();
			candidate.last_upload_frame = m_gc_tick;
			const auto cand_addr        = candidate.CpuAddress();
			const auto cand_size        = candidate.Size();
			if (TryAlias(dst_id)) {
				g_readback_stats.dma_alias_made.fetch_add(1, std::memory_order_relaxed);
				dst_id = FindBuffer(dst_vaddr, size);
			} else if (m_alias_denied.Intersects(cand_addr, cand_size)) {
				m_slot_buffers[dst_id].alias_readback_candidate = false;
			}
		}
	}
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	m_eager_wanted         = dst_memory && EagerReadbackOn();
	m_census_write_kind    = src_memory && IsRegionGpuModified(src_vaddr, size) ? 4 : 3;
	m_dma_copy_write       = dst_memory;
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	m_dma_copy_write       = false;
	m_census_write_kind    = 1;
	m_eager_wanted         = false;
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	if (dst_memory && TableSource::tracking.load(std::memory_order_relaxed))
		TableSource::WriteRange(TableSource::Write::Copy, dst_vaddr, size, src_memory ? src_vaddr : 0);
}

void BufferCache::WriteTicks::Assign(uint64_t begin, uint64_t end, uint64_t tick) {
	if (begin >= end) {
		return;
	}
	const auto slot_index = [](uint64_t b, uint64_t e) noexcept {
		return ((b ^ (e << 24u)) * 0x9e3779b97f4a7c15ull) >> 54u;
	};
	const auto invalidate_slot = [&](uint64_t b, uint64_t e) noexcept {
		auto& slot = m_recent[slot_index(b, e)];
		if (slot.begin == b && slot.end == e) {
			slot.range = nullptr;
			slot.begin = 0;
			slot.end   = 0;
		}
	};
	auto& recent = m_recent[slot_index(begin, end)];
	if (recent.begin == begin && recent.end == end) {
		if (recent.tick == tick) {
			return;
		}
		if (recent.epoch == m_erase_epoch && recent.range != nullptr) {
			recent.range->tick = tick;
			recent.tick        = tick;
			return;
		}
	}
	auto it = m_ranges.lower_bound(begin);
	if (it != m_ranges.end() && it->first == begin) {
		if (it->second.end == end) {
			it->second.tick = tick;
			recent          = {begin, end, tick, m_erase_epoch, &it->second};
			return;
		}
		if (it->second.end > end && it->second.tick == tick) {
			recent = {begin, end, tick, m_erase_epoch, nullptr};
			return;
		}
	}
	if (it != m_ranges.begin()) {
		const auto previous = std::prev(it);
		if (previous->second.end > begin) {
			if (previous->second.end >= end && previous->second.tick == tick) {
				recent = {begin, end, tick, m_erase_epoch, nullptr};
				return;
			}
			const auto right = previous->second;
			invalidate_slot(previous->first, right.end);
			previous->second.end = begin;
			it = m_ranges.emplace_hint(it, begin, right);
		}
	}
	while (it != m_ranges.end() && it->first < end) {
		if (it->second.end > end) {
			const auto tail = it->second;
			invalidate_slot(it->first, tail.end);
			m_ranges.erase(it);
			m_ranges.emplace(end, tail);
			break;
		}
		invalidate_slot(it->first, it->second.end);
		it = m_ranges.erase(it);
	}
	const auto [inserted, ok] = m_ranges.emplace(begin, Range {end, tick});
	recent                    = {begin, end, tick, m_erase_epoch, &inserted->second};
}

uint64_t BufferCache::WriteTicks::Latest(uint64_t begin, uint64_t end) const {
	auto it = m_ranges.upper_bound(begin);
	if (it != m_ranges.begin()) {
		--it;
	}
	uint64_t latest = 0;
	uint64_t cursor = begin;
	for (; it != m_ranges.end() && it->first < end && cursor < end; ++it) {
		if (it->second.end <= cursor) {
			continue;
		}
		if (it->first > cursor) {
			return UINT64_MAX;
		}
		latest = std::max(latest, it->second.tick);
		cursor = it->second.end;
	}
	return cursor >= end ? latest : UINT64_MAX;
}

void BufferCache::NoteReadbackWait(uint64_t begin, uint64_t end, bool device_address,
                                   bool drained) {
	const auto count = ++m_readback_count;
	if (device_address && (drained || m_device_address_hot != 0)) {
		m_device_address_hot = count;
	}
	std::erase_if(m_readback_hot, [count](const HotReadback& hot) {
		return count - hot.last_hit >= HotReadbackLifetime;
	});
	begin = Common::AlignDown(begin, TRACKER_PAGE_SIZE);
	end   = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	for (auto& hot: m_readback_hot) {
		if (begin < hot.end && hot.begin < end) {
			hot.begin    = std::min(hot.begin, begin);
			hot.end      = std::max(hot.end, end);
			hot.last_hit = count;
			return;
		}
	}
	if (drained && !device_address) {
		if (m_readback_hot.size() == MaxHotReadbacks) {
			m_readback_hot.erase(std::ranges::min_element(m_readback_hot, {}, &HotReadback::last_hit));
		}
		m_readback_hot.push_back({begin, end, count});
	}
}

bool BufferCache::TakeFlushRequest() {
	if (!m_flush_requested) {
		return false;
	}
	if (m_flush_deferred_tick != 0 && m_scheduler.CurrentTick() != m_flush_deferred_tick) {
		m_flush_requested     = false;
		m_flush_deferred_tick = 0;
		return false;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - m_last_requested_flush < MinRequestedFlushInterval) {
		m_flush_deferred_tick = m_scheduler.CurrentTick();
		return false;
	}
	m_last_requested_flush = now;
	m_flush_requested      = false;
	m_flush_deferred_tick  = 0;
	return true;
}

void BufferCache::CommitWriteTicksOnSubmit() {
	if (m_pending_writes.empty() && !m_device_address_pending) {
		return;
	}
	const auto tick = m_scheduler.CurrentTick();
	for (const auto& [vaddr, size]: m_pending_writes) {
		m_write_ticks.Assign(vaddr, vaddr + size, tick);
	}
	if (!m_mirror_lines.empty()) {
		for (const auto& [vaddr, size]: m_pending_writes) {
			MarkMirrorLinesWritten(vaddr, size, tick);
		}
	}
	m_pending_writes.clear();
	if (++m_pending_write_gen == 0u) {
		m_pending_write_seen.fill({});
		m_pending_write_gen = 1u;
	}
	if (m_device_address_pending) {
		m_device_address_pending = false;
		m_device_address_tick    = tick;
	}
}

bool BufferCache::ShouldFlushAfterOperation() {
	if (m_has_self_released_host.load(std::memory_order_acquire)) {
		DrainSelfReleasedHostRanges();
	}
	if (m_pending_writes.size() >= 128u) {
		CommitWriteTicksOnSubmit();
	}
	if (m_flush_requested) {
		return CommitWriteTicks();
	}
	return false;
}

bool BufferCache::CommitWriteTicks() {
	DrainSelfReleasedHostRanges();
	CommitWriteTicksOnSubmit();
	return TakeFlushRequest();
}

void BufferCache::MarkMirrorLinesWritten(uint64_t vaddr, uint64_t size, uint64_t tick) {
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	if (end <= m_mirror_min_addr || vaddr >= m_mirror_max_addr) {
		return;
	}
	for (auto it = m_mirror_lines.lower_bound(Common::AlignDown(vaddr, MirrorLineSize));
	     it != m_mirror_lines.end() && it->first < end; ++it) {
		auto& line = it->second;
		line.tick  = 0;
		if (m_mirror_uses - line.last_use < MirrorFlushLifetime) {
			m_flush_requested = true;
		}
		if (line.dirty_tick != tick) {
			line.dirty_tick = tick;
			m_mirror_dirty.push_back(it->first);
		}
	}
}

void BufferCache::AddMirrorLine(uint64_t line) {
	if (m_mirror_free_slots.empty()) {
		if (m_mirror_lines.size() < MaxMirrorLines) {
			m_mirror_free_slots.push_back(static_cast<uint32_t>(m_mirror_lines.size()));
		} else {
			std::vector<uint64_t> uses;
			uses.reserve(m_mirror_lines.size());
			for (const auto& [address, entry]: m_mirror_lines) {
				uses.push_back(entry.last_use);
			}
			std::nth_element(uses.begin(), uses.begin() + uses.size() / 2, uses.end());
			const auto oldest = uses[uses.size() / 2];
			for (auto it = m_mirror_lines.begin(); it != m_mirror_lines.end();) {
				if (it->second.last_use <= oldest) {
					m_mirror_free_slots.push_back(it->second.slot);
					it = m_mirror_lines.erase(it);
				} else {
					++it;
				}
			}
			m_mirror_min_addr = m_mirror_lines.empty() ? UINT64_MAX : m_mirror_lines.begin()->first;
			m_mirror_max_addr = m_mirror_lines.empty() ? 0 : m_mirror_lines.rbegin()->first + MirrorLineSize;
		}
	}
	MirrorLine entry;
	entry.slot = m_mirror_free_slots.back();
	m_mirror_free_slots.pop_back();
	entry.last_use = ++m_mirror_uses;
	entry.dirty_tick = m_scheduler.CurrentTick();
	m_mirror_lines.emplace(line, entry);
	m_mirror_min_addr = std::min(m_mirror_min_addr, line);
	m_mirror_max_addr = std::max(m_mirror_max_addr, line + MirrorLineSize);
	m_mirror_dirty.push_back(line);
}

bool BufferCache::TryReadMirroredGpuWrites(uint64_t vaddr, void* data, uint64_t size, bool readback_on_miss) {
	if (!GuestGpu::IsGpuThread()) return false;
	DrainSelfReleasedHostRanges();
	if (m_instance_count.requested && !m_instance_count.verifying) {
		if (const auto result = TryReadInstanceCount(vaddr, data, size); result.has_value()) return *result;
	}
	if (!m_instance_count.verifying && size != 0 && size <= 32 && m_ordered_tracking &&
	    PredictOrderedPeek(vaddr, data, static_cast<uint32_t>(size))) {
		return true;
	}
	return ReadPhysicalGpuWrites(vaddr, data, size, readback_on_miss);
}

bool BufferCache::ReadPhysicalGpuWrites(uint64_t vaddr, void* data, uint64_t size, bool readback_on_miss) {
	if (TryReadMirrorLines(vaddr, data, size)) return true;
	if (!readback_on_miss) return false;
	ReadMemory(vaddr, size);
	return LibKernel::Memory::TryReadBacking(vaddr, data, size);
}

// With the frame census: the bytes the execution thread waited for, how often, whether they change, and what the ordered
// prediction knows of them. Execution thread only.
static void NoteMirrorWait(uint64_t vaddr, const void* data, uint64_t size) {
	if (!Common::FrameCensus::Enabled()) return;
	struct Waited {
		uint64_t                size    = 0;
		uint64_t                count   = 0;
		uint64_t                changed = 0;
		std::array<uint32_t, 8> last {};
	};
	static std::unordered_map<uint64_t, Waited> all;
	static uint64_t                             total = 0;
	std::array<uint32_t, 8>                     now {};
	std::memcpy(now.data(), data, std::min<size_t>(size, sizeof(now)));
	auto& waited = all[vaddr];
	waited.changed += waited.count != 0 && waited.last != now ? 1 : 0;
	waited.count++;
	waited.size = size;
	waited.last = now;
	if (++total % 256 != 0) return;
	std::vector<std::pair<uint64_t, Waited>> top(all.begin(), all.end());
	std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
	for (size_t i = 0; i < std::min<size_t>(top.size(), 5); i++) {
		const auto& [address, entry] = top[i];
		std::fprintf(stderr, "[mirror-wait] 0x%llx +%llu waited %llu times, changed %llu times, now %08x %08x %08x %08x %08x %08x %08x %08x",
		             static_cast<unsigned long long>(address), static_cast<unsigned long long>(entry.size),
		             static_cast<unsigned long long>(entry.count), static_cast<unsigned long long>(entry.changed), entry.last[0],
		             entry.last[1], entry.last[2], entry.last[3], entry.last[4], entry.last[5], entry.last[6], entry.last[7]);
		if (const auto* ordered = FindOrdered(address, static_cast<uint32_t>(entry.size)); ordered != nullptr) {
			std::fprintf(stderr, "; ordered: wrong %u, barred until %llu, writes %u", ordered->misses,
			             static_cast<unsigned long long>(ordered->barred_until), ordered->writes);
			std::fprintf(stderr, "; counter: %d, answered %llu, steps %llu/%llu held %u/%u, wrong %u", int(ordered->counter.known),
			             static_cast<unsigned long long>(ordered->counter.answered), static_cast<unsigned long long>(ordered->counter.step[0]),
			             static_cast<unsigned long long>(ordered->counter.step[1]), ordered->counter.good[0], ordered->counter.good[1],
			             ordered->counter.misses);
			for (const auto& place: ordered->places)
				if (place.waited + place.answered != 0)
					std::fprintf(stderr, " (same %u, as memory %u, gpu wrote %d, answered %llu, waited %llu)", place.confirmed, place.cpu_same,
					             int(place.gpu_wrote), static_cast<unsigned long long>(place.answered), static_cast<unsigned long long>(place.waited));
		}
		std::fprintf(stderr, "\n");
	}
	all.clear();
}

bool BufferCache::TryReadMirrorLines(uint64_t vaddr, void* data, uint64_t size) {
	if (size == 0 || size > MirrorMaxRead || m_device_address_pending) {
		return false;
	}
	if (InFlightReadbackTick(vaddr, vaddr + size) != 0 || HasActiveReadbackTicket(vaddr, size)) {
		return false;
	}
	for (const auto& [address, bytes]: m_pending_writes) {
		if (address < vaddr + size && vaddr < address + bytes) {
			return false;
		}
	}
	uint64_t needed  = m_device_address_tick;
	bool     unknown = false;
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		const auto latest = m_write_ticks.Latest(start, end);
		unknown |= latest == UINT64_MAX;
		needed = std::max(needed, latest);
	});
	if (unknown) {
		return false;
	}
	const auto first = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last  = Common::AlignUp(vaddr + size, MirrorLineSize);
	uint64_t   wait  = 0;
	bool       held  = true;
	std::array<uint32_t, MirrorMaxRead / MirrorLineSize + 1> slots {};
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end()) {
			AddMirrorLine(line);
			held = false;
			continue;
		}
		auto& entry    = it->second;
		entry.last_use = ++m_mirror_uses;
		slots[(line - first) / MirrorLineSize] = entry.slot;
		if (entry.tick == 0 || entry.tick < needed) {
			held = false;
			if (entry.dirty_tick != m_scheduler.CurrentTick()) {
				entry.dirty_tick = m_scheduler.CurrentTick();
				m_mirror_dirty.push_back(line);
			}
		}
		wait = std::max(wait, entry.tick);
	}
	if (!held || wait >= m_scheduler.CurrentTick()) {
		return false;
	}
	const bool pending = !m_scheduler.GetMasterSemaphore().IsFree(wait);
	if (pending) {
		m_gpu_peek_blocked_address = vaddr;
	}
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	auto* const timing = ExecutorSemaphoreWaits::current;
	const auto sample_before = timing ? timing->stack_samples : 0;
#endif
	m_scheduler.GetMasterSemaphore().Wait(wait);
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	if (timing && timing->stack_samples != sample_before) {
		GpuWriteNote writer{};
		const auto notes = std::min<uint64_t>(g_gpu_write_note_next, g_gpu_write_notes.size());
		for (uint64_t back = 1; back <= notes; ++back) {
			const auto& note = g_gpu_write_notes[(g_gpu_write_note_next - back) % g_gpu_write_notes.size()];
			if (note.begin < vaddr + size && vaddr < note.end) {
				writer = note;
				break;
			}
		}
		std::fprintf(stderr, "[exec-mirror-wait] seq=%" PRIu64 " cs=%#" PRIx64 " tick=%" PRIu64
		             " addr=%#" PRIx64 " size=%" PRIu64 " dirty=%d needed=%" PRIu64 " bda=%" PRIu64
		             " writer=%#" PRIx64 " slot=%u pc=%u note_begin=%#" PRIx64 " note_end=%#" PRIx64
		             " note_tick=%" PRIu64 "\n", ExecReadTrace::sequence, ExecReadTrace::compute_va, wait, vaddr,
		             size, int(m_gpu_modified_ranges.Intersects(vaddr, size)), needed, m_device_address_tick,
		             writer.shader, writer.slot, writer.pc, writer.begin, writer.end, writer.tick);
	}
#endif
	m_mirror_flush_use = m_mirror_uses;
	m_scheduler.WaitPriorityOperations(needed);
	if (!Libs::LibKernel::Memory::TryReadBacking(vaddr, data, size)) {
		return false;
	}
	m_ordered_before_size = 0;
	if (OrderedPeekOn() && size <= m_ordered_before.size()) {
		m_ordered_before_address = vaddr;
		m_ordered_before_size    = static_cast<uint32_t>(size);
		std::memcpy(m_ordered_before.data(), data, size);
	}
	const auto* mapped = m_mirror->Mapped().data();
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		while (start < end) {
			const auto line   = Common::AlignDown(start, MirrorLineSize);
			const auto chunk  = std::min(end, line + MirrorLineSize) - start;
			const auto slot   = slots[(line - first) / MirrorLineSize];
			const auto offset = uint64_t {slot} * MirrorLineSize + (start - line);
			m_mirror->Invalidate(offset, chunk);
			if (pending && TableSource::tracking.load(std::memory_order_relaxed))
				TableSource::WaitedCopy(start, mapped + offset, chunk, wait, "mirror", true);
			std::memcpy(static_cast<uint8_t*>(data) + (start - vaddr), mapped + offset, chunk);
			Libs::LibKernel::Memory::WriteBacking(start, mapped + offset, chunk);
			start += chunk;
		}
	});
	if (pending) NoteMirrorWait(vaddr, data, size);
	if (size == sizeof(uint32_t) && m_ordered_tracking) {
		uint32_t word = 0;
		std::memcpy(&word, data, sizeof(word));
		LearnCounter(vaddr, word, pending);
	}
	if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
		NoteGpuModifiedChange(vaddr, size, false);
		ForgetCurrentGpuLines(vaddr, size);
	}
	return true;
}

void BufferCache::RecordMirrorCopies(CommandBuffer& command) {
	if (m_mirror_dirty.empty() || !GuestGpu::IsGpuThread()) {
		return;
	}
	if (!m_mirror) {
		m_mirror = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                    vk::BufferUsageFlagBits::eTransferDst,
		                                    uint64_t {MaxMirrorLines} * MirrorLineSize);
	}
	std::sort(m_mirror_dirty.begin(), m_mirror_dirty.end());
	m_mirror_dirty.erase(std::unique(m_mirror_dirty.begin(), m_mirror_dirty.end()),
	                     m_mirror_dirty.end());
	const auto tick = m_scheduler.CurrentTick();
	command.EndRendering();
	const auto native = command.Handle();
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
	                       nullptr);
	std::vector<vk::BufferCopy> copies;
	const Buffer*               source = nullptr;
	const auto                  flush  = [&] {
		if (!copies.empty()) {
			native.copyBuffer(source->Handle(), m_mirror->Handle(),
			                  static_cast<uint32_t>(copies.size()), copies.data());
			copies.clear();
		}
	};
	for (const auto line: m_mirror_dirty) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end()) {
			continue;
		}
		const auto* owner = m_page_table.Find(line >> PageTable::kPageBits);
		if (owner == nullptr || !*owner) {
			continue;
		}
		const auto& buffer = m_slot_buffers[*owner];
		if (buffer.is_deleted || !buffer.IsInBounds(line, MirrorLineSize)) {
			continue;
		}
		if (&buffer != source) {
			flush();
			source = &buffer;
		}
		copies.push_back({buffer.Offset(line), uint64_t {it->second.slot} * MirrorLineSize,
		                  MirrorLineSize});
		it->second.tick = tick;
	}
	flush();
	m_mirror_dirty.clear();
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                       {}, 1, &after, 0, nullptr, 0, nullptr);
}

bool BufferCache::DownloadOnReadbackQueue(Buffer& buffer, std::span<const vk::BufferCopy> copies,
                                          uint64_t total_size) {
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	const auto buffer_address = buffer.CpuAddress();
	uint64_t needed = m_device_address_tick;
	const auto readback_begin = buffer_address + copies.front().srcOffset;
	const auto readback_end   = buffer_address + copies.back().srcOffset + copies.back().size;
	for (const auto& copy: copies) {
		const auto begin = buffer_address + copy.srcOffset;
		const auto end   = begin + copy.size;
		for (const auto& [vaddr, size]: m_pending_writes) {
			if (vaddr < end && begin < vaddr + size) {
				NoteReadbackWait(readback_begin, readback_end, false, true);
				return false;
			}
		}
		needed = std::max(needed, m_write_ticks.Latest(begin, end));
	}
	const bool device_address = needed != 0 && needed == m_device_address_tick;
	if (needed >= m_scheduler.CurrentTick()) {
		NoteReadbackWait(readback_begin, readback_end, device_address, true);
		return false;
	}
	NoteReadbackWait(readback_begin, readback_end, device_address, false);
	if (m_scheduler.SubmittedTick() < needed) m_scheduler.GetMasterSemaphore().Want(needed);
	while (m_scheduler.SubmittedTick() < needed) {
		Common::SpinPause();
	}
	auto& device = m_graphics.device;
	if (!m_readback.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		const vk::FenceCreateInfo fence_info {};
		if (device.createCommandPool(&pool_info, nullptr, &m_readback.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = m_readback.pool,
		     device.allocateCommandBuffers(&allocate, &m_readback.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &m_readback.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!m_readback.staging || m_readback.staging->Size() < total_size) {
		m_readback.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(total_size, 1024 * 1024), 4 * MiB));
	}
	auto&                       staging = *m_readback.staging;
	const auto command = m_readback.command;
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	command.copyBuffer(buffer.Handle(), staging.Handle(), static_cast<uint32_t>(copies.size()),
	                   copies.data());
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = staging.Handle();
	after.offset              = 0;
	after.size                = total_size;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 0, nullptr, 1, &after, 0, nullptr);
	(void)command.end();
	const auto                      semaphore = m_scheduler.GetMasterSemaphore().Handle();
	const vk::PipelineStageFlags    wait_stage = vk::PipelineStageFlagBits::eTransfer;
	vk::TimelineSemaphoreSubmitInfo timeline {};
	timeline.waitSemaphoreValueCount = 1;
	timeline.pWaitSemaphoreValues    = &needed;
	vk::SubmitInfo submit {};
	submit.pNext              = &timeline;
	submit.waitSemaphoreCount = 1;
	submit.pWaitSemaphores    = &semaphore;
	submit.pWaitDstStageMask  = &wait_stage;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	{
		std::lock_guard lock(m_readback_queue_mutex);
		if (m_graphics.readback_queue.submit(1, &submit, m_readback.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: readback queue submission failed\n");
		}
	}
	for (;;) {
		const auto status = device.getFenceStatus(m_readback.fence);
		if (status == vk::Result::eSuccess) {
			break;
		}
		if (status != vk::Result::eNotReady) {
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(status).c_str());
		}
		Common::SpinPause();
	}
	(void)device.resetFences(1, &m_readback.fence);
	m_scheduler.WaitPriorityOperations(needed);
	for (const auto& dep: CollectOverlappingTickets(Common::AlignDown(readback_begin, TRACKER_PAGE_SIZE),
	                                                Common::AlignUp(readback_end, TRACKER_PAGE_SIZE))) {
		dep->WaitForState(ReadbackTicket::Published);
		g_readback_stats.predecessor_waits.fetch_add(1, std::memory_order_relaxed);
	}
	staging.Invalidate(0, total_size);
	const auto* mapped = staging.Mapped().data();
	for (const auto& copy: copies) {
		if (TableSource::in_readback)
			TableSource::WaitedCopy(buffer_address + copy.srcOffset, mapped + copy.dstOffset, copy.size, needed, "queue-fence");
		Libs::LibKernel::Memory::WriteBacking(buffer_address + copy.srcOffset,
		                                      mapped + copy.dstOffset, copy.size);
	}
	return true;
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	if (size == 0) {
		return false;
	}
	const uint64_t first_page = vaddr >> PageTable::kPageBits;
	const uint64_t last_page  = (vaddr + size - 1u) >> PageTable::kPageBits;
	if (last_page - first_page <= 8u) {
		for (uint64_t page = first_page; page <= last_page; ++page) {
			if (const auto* owner = m_page_table.Find(page); owner != nullptr && *owner) {
				return true;
			}
		}
		return false;
	}
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
	m_texture_cache.NoteMetadataWrite(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::WriteAroundGpuWrites(uint64_t vaddr, const void* data, uint64_t size) {
	constexpr uint64_t MaxBytes = 4096;
	if (size == 0 || size > MaxBytes || (vaddr & 3u) != 0 || (size & 3u) != 0 ||
	    !GuestRange {vaddr, size}.Valid() || !m_memory_tracker.IsRegionGpuModified(vaddr, size) ||
	    HasActiveReadbackTicket(vaddr, size)) {
		return false;
	}
	Buffer*    buffer = nullptr;
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner && m_slot_buffers[*owner].IsInBounds(vaddr, size)) {
		buffer = &m_slot_buffers[*owner];
	} else if (IsRegionRegistered(vaddr, size)) {
		return false;
	}
	if (buffer == nullptr && HasGpuDirtyBytes(vaddr, size)) {
		return false;
	}
	if (!Libs::LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		return false;
	}
	if (buffer == nullptr) {
		return true;
	}
	auto&      stream  = GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset  = StreamUpload(data, size, 4);
	auto&      command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer->Handle();
	before.offset              = buffer->Offset(vaddr);
	before.size                = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	const vk::BufferCopy copy {offset, buffer->Offset(vaddr), size};
	if (buffer->IsHostMemory()) {
		Common::WriteJournal::IntoShared(3, vaddr, size);
	}
	native.copyBuffer(stream.Handle(), buffer->Handle(), 1, &copy);
	NoteWrite(vaddr, size);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
	m_gpu_write_generation++;
	if (m_inflight_readbacks.empty() || InFlightReadbackTick(vaddr, vaddr + size) == 0) {
		if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
			NoteGpuModifiedChange(vaddr, size, false);
			ForgetCurrentGpuLines(vaddr, size);
		}
	}
	return true;
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	DrainSelfReleasedHostRanges();
	constexpr uint64_t PageSize = 4096;
	const auto         page     = vaddr / PageSize;
	if ((!m_inflight_readbacks.empty() && size != 0 &&
	     InFlightReadbackTick(vaddr, vaddr + size) != 0) ||
	    HasActiveReadbackTicket(vaddr, size)) {
		return true;
	}
	if (size == 0 || (vaddr + size - 1) / PageSize != page) {
		return m_gpu_modified_ranges.Intersects(vaddr, size);
	}
	auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
	if (mask.page != page) {
		mask.page = page;
		mask.bits.fill(0);
		const auto base = page * PageSize;
		m_gpu_modified_ranges.ForEachInRange(base, PageSize, [&](uint64_t start, uint64_t end) {
			const auto low  = std::max(start, base) - base;
			const auto high = std::min(end, base + PageSize) - base - 1;
			for (auto word = low / 64; word <= high / 64; word++) {
				const auto from = word == low / 64 ? low % 64 : 0;
				const auto to   = word == high / 64 ? high % 64 : 63;
				mask.bits[word] |= (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			}
		});
	}
	const auto first = vaddr % PageSize;
	const auto last  = first + size - 1;
	for (auto word = first / 64; word <= last / 64; word++) {
		const auto low  = word == first / 64 ? first % 64 : 0;
		const auto high = word == last / 64 ? last % 64 : 63;
		const auto bits = (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
		if ((mask.bits[word] & bits) != 0) {
			return true;
		}
	}
	return false;
}

namespace {

constexpr uint64_t GpuLinePageBits = 12;
constexpr uint64_t GpuLineBits     = 6;
constexpr uint64_t GpuLineMaxPages = uint64_t {1} << 16u;
constexpr uint64_t GpuLineMemoPages = 256;
constexpr uint64_t GpuLineChunk     = 512;

uint64_t GpuLineMask(uint64_t page, uint64_t vaddr, uint64_t size) {
	const auto base  = page << GpuLinePageBits;
	const auto low   = (std::max(vaddr, base) - base) >> GpuLineBits;
	const auto high  = (std::min(vaddr + size, base + (uint64_t {1} << GpuLinePageBits)) - base - 1) >> GpuLineBits;
	return (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
}

size_t GpuLineHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 40u);
}

}

void BufferCache::NoteGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		const auto end = vaddr + size;
		for (auto* list: {&m_gpu_line_current_ranges, &m_gpu_line_ever_ranges}) {
			bool kept = false;
			for (auto& range: *list) {
				if (range.begin.load(std::memory_order_relaxed) <= vaddr && end <= range.end.load(std::memory_order_relaxed)) {
					kept = true;
					break;
				}
			}
			for (auto& range: *list) {
				if (kept) {
					break;
				}
				if (range.end.load(std::memory_order_relaxed) == 0) {
					range.begin.store(vaddr, std::memory_order_relaxed);
					range.end.store(end, std::memory_order_release);
					kept = true;
				}
			}
			if (!kept) {
				m_gpu_line_overflow.store(true, std::memory_order_release);
				g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			}
		}
		return;
	}
	const bool memo = last - first >= GpuLineMemoPages;
	if (memo) {
		for (const auto& range: m_gpu_line_memo) {
			const auto range_end = range.end.load(std::memory_order_acquire);
			if (range_end != 0 && range.begin.load(std::memory_order_relaxed) <= vaddr && vaddr + size <= range_end) {
				return;
			}
		}
	}
	for (auto page = first; page <= last; page++) {
		const auto mask   = GpuLineMask(page, vaddr, size);
		const auto key    = page + 1;
		bool       stored = false;
		for (size_t probe = 0; probe < GpuLineProbes && !stored; probe++) {
			auto&    slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			uint64_t current = slot.page.load(std::memory_order_acquire);
			if (current == 0 && slot.page.compare_exchange_strong(current, key, std::memory_order_acq_rel)) {
				current = key;
			}
			if (current == key) {
				slot.ever.fetch_or(mask, std::memory_order_release);
				slot.current.fetch_or(mask, std::memory_order_release);
				stored = true;
			}
		}
		if (!stored) {
			m_gpu_line_overflow.store(true, std::memory_order_release);
			g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			return;
		}
	}
	if (memo) {
		auto& range = m_gpu_line_memo[m_gpu_line_memo_next++ % GpuLineMemo];
		range.end.store(0, std::memory_order_relaxed);
		range.begin.store(vaddr, std::memory_order_relaxed);
		range.end.store(vaddr + size, std::memory_order_release);
	}
}

void BufferCache::ForgetCurrentGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto end = vaddr + size;
	for (auto& range: m_gpu_line_memo) {
		if (vaddr < range.end.load(std::memory_order_relaxed) && range.begin.load(std::memory_order_relaxed) < end) {
			range.end.store(0, std::memory_order_release);
		}
	}
	for (auto& range: m_gpu_line_current_ranges) {
		const auto range_end   = range.end.load(std::memory_order_relaxed);
		const auto range_begin = range.begin.load(std::memory_order_relaxed);
		if (range_end != 0 && vaddr <= range_begin && range_end <= end &&
		    !m_gpu_modified_ranges.Intersects(range_begin, range_end - range_begin)) {
			range.end.store(0, std::memory_order_release);
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return;
	}
	std::array<GpuLineSlot*, GpuLineChunk> slots {};
	std::array<uint64_t, GpuLineChunk>     kept {};
	for (auto chunk = first; chunk <= last; chunk += GpuLineChunk) {
		const auto chunk_last = std::min(last, chunk + GpuLineChunk - 1);
		bool       any        = false;
		for (auto page = chunk; page <= chunk_last; page++) {
			auto&      found = slots[page - chunk];
			const auto key   = page + 1;
			found            = nullptr;
			for (size_t probe = 0; probe < GpuLineProbes; probe++) {
				auto&      slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
				const auto current = slot.page.load(std::memory_order_acquire);
				if (current == key) {
					if (slot.current.load(std::memory_order_relaxed) != 0) {
						found = &slot;
						any   = true;
					}
					break;
				}
				if (current == 0) {
					break;
				}
			}
		}
		if (!any) {
			continue;
		}
		std::fill_n(kept.begin(), chunk_last - chunk + 1, 0);
		const auto base = chunk << GpuLinePageBits;
		m_gpu_modified_ranges.ForEachInRange(base, (chunk_last - chunk + 1) << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
			const auto from_page = std::max(from >> GpuLinePageBits, chunk);
			const auto to_page   = std::min((to - 1) >> GpuLinePageBits, chunk_last);
			for (auto page = from_page; page <= to_page; page++) {
				kept[page - chunk] |= GpuLineMask(page, from, to - from);
			}
		});
		for (auto page = chunk; page <= chunk_last; page++) {
			if (auto* slot = slots[page - chunk]; slot != nullptr) {
				slot->current.store(kept[page - chunk], std::memory_order_release);
			}
		}
	}
}

void BufferCache::UnmarkGpuModified(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	ForgetCurrentGpuLines(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE),
	                      Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - Common::AlignDown(vaddr, TRACKER_PAGE_SIZE));
}

bool BufferCache::GpuLinesClean(uint64_t vaddr, uint64_t size, bool ever) const noexcept {
	if (size == 0 || m_gpu_line_overflow.load(std::memory_order_acquire)) {
		return false;
	}
	const auto end = vaddr + size;
	for (const auto& range: ever ? m_gpu_line_ever_ranges : m_gpu_line_current_ranges) {
		const auto range_end = range.end.load(std::memory_order_acquire);
		if (range_end != 0 && vaddr < range_end && range.begin.load(std::memory_order_relaxed) < end) {
			return false;
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return false;
	}
	for (auto page = first; page <= last; page++) {
		const auto key   = page + 1;
		bool       found = false;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			const auto& slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			const auto  current = slot.page.load(std::memory_order_acquire);
			if (current == key) {
				const auto lines = (ever ? slot.ever : slot.current).load(std::memory_order_acquire);
				if ((lines & GpuLineMask(page, vaddr, size)) != 0) {
					return false;
				}
				found = true;
				break;
			}
			if (current == 0) {
				found = true;
				break;
			}
		}
		if (!found) {
			return false;
		}
	}
	return true;
}

bool BufferCache::NeverGpuWritten(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, true);
}

bool BufferCache::NoGpuBytesNow(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, false);
}

void BufferCache::NoteGpuModifiedChange(uint64_t vaddr, uint64_t size, bool dirty) {
	constexpr uint64_t PageSize = 4096;
	if (size == 0) {
		return;
	}
	if (dirty) {
		NoteGpuLines(vaddr, size);
	}
	const auto first = vaddr / PageSize;
	const auto last  = (vaddr + size - 1) / PageSize;
	const auto apply = [&](DirtyPageMask& mask) {
		const auto base = mask.page * PageSize;
		const auto low  = std::max(vaddr, base) - base;
		const auto high = std::min(vaddr + size, base + PageSize) - base - 1;
		for (auto word = low / 64; word <= high / 64; word++) {
			const auto from = word == low / 64 ? low % 64 : 0;
			const auto to   = word == high / 64 ? high % 64 : 63;
			const auto bits = (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			mask.bits[word] = dirty ? mask.bits[word] | bits : mask.bits[word] & ~bits;
		}
	};
	if (last - first >= m_dirty_masks.size()) {
		for (auto& mask: m_dirty_masks) {
			if (mask.page >= first && mask.page <= last) {
				apply(mask);
			}
		}
		return;
	}
	for (auto page = first; page <= last; page++) {
		auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
		if (mask.page == page) {
			apply(mask);
		}
	}
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	DrainSelfReleasedHostRanges();
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::CollectStaleBuffers(uint64_t tick) {
	static constexpr uint64_t StaleAge      = 2048;
	static constexpr uint64_t StalePeriod   = 8;
	static constexpr size_t   StaleVisitMax = 64;
	static constexpr size_t   StaleFreeMax  = 16;
	if (tick < StaleAge || tick % StalePeriod != 0) {
		return;
	}
	std::vector<BufferId> stale;
	std::vector<BufferId> kept;
	m_lru_cache.ForEachItemBelow(tick - StaleAge, [&](BufferId id) {
		const auto& buffer = m_slot_buffers[id];
		const bool  keep   = buffer.device_address_pinned ||
		                  m_gpu_modified_ranges.Intersects(buffer.CpuAddress(), buffer.Size()) ||
		                  m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size()) ||
		                  HasActiveReadbackTicket(buffer.CpuAddress(), buffer.Size());
		(keep ? kept : stale).push_back(id);
		return stale.size() == StaleFreeMax || stale.size() + kept.size() == StaleVisitMax;
	});
	for (const auto id: kept) {
		m_lru_cache.Touch(m_slot_buffers[id].lru_id, tick);
	}
	for (const auto id: stale) {
		const auto& buffer = m_slot_buffers[id];
		const auto slot =
		    (m_stale_ring_next.fetch_add(1, std::memory_order_relaxed) % StaleRingSize) * 2;
		m_stale_ring[slot].store(buffer.CpuAddress(), std::memory_order_relaxed);
		m_stale_ring[slot + 1].store(buffer.Size(), std::memory_order_relaxed);
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_record_released) {
			m_released_ranges.Add(buffer.CpuAddress(), buffer.Size());
		}
		DeleteBuffer(id);
	}
}

uint64_t BufferCache::DeleteUnmappedBuffers(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return 0;
	const auto            end = vaddr + size;
	std::vector<BufferId> ids;
	uint64_t              bytes = 0;
	for (auto it = m_buffers.lower_bound(vaddr); it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.is_deleted || buffer.CpuAddress() + buffer.Size() > end ||
		    m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size()))
			continue;
		ids.push_back(it->second);
	}
	for (const auto id: ids) {
		auto& buffer = m_slot_buffers[id];
		bytes += buffer.Size();
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		DeleteBuffer(id);
	}
	return bytes;
}

uint64_t BufferCache::SplitUnmappedBuffers(uint64_t vaddr, uint64_t size, FreeBlocksQuery free_blocks,
                                           FreeBlockSplits* splits) {
	if (m_resources == nullptr || size == 0 || UINT64_MAX - vaddr < size) return 0;
	const auto            end = vaddr + size;
	std::vector<BufferId> candidates;
	uint64_t              cut = 0, lowest = vaddr, highest = end;
	auto                  it = m_buffers.lower_bound(vaddr);
	if (it != m_buffers.begin()) {
		const auto& buffer = m_slot_buffers[std::prev(it)->second];
		if (buffer.CpuAddress() + buffer.Size() > vaddr) candidates.push_back(std::prev(it)->second);
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() > end) candidates.push_back(it->second);
	}
	for (const auto id: candidates) {
		lowest  = std::min(lowest, m_slot_buffers[id].CpuAddress());
		highest = std::max(highest, m_slot_buffers[id].CpuAddress() + m_slot_buffers[id].Size());
	}
	constexpr uint64_t Gap = CACHING_PAGESIZE * 4;
	constexpr uint64_t                         MinFreeBlockSplit = uint64_t {1} << 20u;
	std::vector<std::pair<uint64_t, uint64_t>> free_list;
	bool                                       listed = false, have_list = false;
	for (const auto id: candidates) {
		const auto& old = m_slot_buffers[id];
		if (old.is_deleted) continue;
		const auto begin = old.CpuAddress(), stop = begin + old.Size();
		RangeSet   mapped;
		m_resources->MappedRanges(begin, stop - begin, mapped);
		mapped.Subtract(vaddr, size);
		std::vector<std::pair<uint64_t, uint64_t>> pieces;
		uint64_t                                   kept = 0;
		const auto                                 cut_pieces = [&] {
			pieces.clear();
			mapped.ForEach([&](uint64_t from, uint64_t to) {
				from = std::max(begin, from & ~(CACHING_PAGESIZE - 1));
				to   = std::min(stop, (to + CACHING_PAGESIZE - 1) & ~(CACHING_PAGESIZE - 1));
				if (!pieces.empty() && from <= pieces.back().second + Gap) {
					pieces.back().second = std::max(pieces.back().second, to);
				} else if (from < to) {
					pieces.emplace_back(from, to);
				}
			});
			kept = 0;
			for (const auto& [from, to]: pieces) kept += to - from;
		};
		cut_pieces();
		bool over_free_blocks = false;
		if (kept * 2 > stop - begin) {
			if (free_blocks == nullptr || stop - begin < MinFreeBlockSplit) continue;
			if (!std::exchange(listed, true)) {
				have_list = free_blocks(lowest, highest, &free_list);
				if (splits != nullptr) splits->lists++;
			}
			if (!have_list) continue;
			std::vector<std::pair<uint64_t, uint64_t>> over;
			for (const auto& [address, bytes]: free_list) {
				const auto from = std::max(begin, address), to = std::min(stop, address + bytes);
				if (from < to) over.emplace_back(from, to - from);
			}
			if (over.empty()) continue;
			for (const auto& [address, bytes]: over) mapped.Subtract(address, bytes);
			cut_pieces();
			if (kept * 2 > stop - begin) continue;
			for (const auto& [address, bytes]: over) DiscardGpuWrites(address, bytes);
			if (m_slot_buffers[id].is_deleted) continue;
			over_free_blocks = true;
		}
		bool     owned_outside = false;
		uint64_t at            = begin;
		for (const auto& [from, to]: pieces) {
			owned_outside = owned_outside || (from > at && m_gpu_modified_ranges.Intersects(at, from - at));
			at            = to;
		}
		if (owned_outside || (stop > at && m_gpu_modified_ranges.Intersects(at, stop - at))) continue;
		std::vector<BufferId> ids;
		for (const auto& [from, to]: pieces) {
			ids.push_back(m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, from,
			                                    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, to - from, BufferRole::RegisteredPrivate));
		}
		const auto& source = m_slot_buffers[id];
		for (size_t i = 0; i < ids.size(); ++i) {
			auto&      piece      = m_slot_buffers[ids[i]];
			const auto [from, to] = pieces[i];
			piece.device_address_pinned |= source.device_address_pinned;
			SetVulkanObjectNameF(m_graphics.device, piece.Handle(), "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", from,
			                     to - from);
			piece.CopyFrom(m_scheduler.Current(), source, from - begin, 0, to - from);
			NoteWrite(from, to - from);
		}
		cut += stop - begin - kept;
		if (over_free_blocks && splits != nullptr) splits->cut += stop - begin - kept;
		DeleteBuffer(id);
		for (const auto piece: ids) Register(piece);
	}
	return cut;
}

uint64_t BufferCache::DropFreedRange(uint64_t vaddr, uint64_t size, bool read_back, FreeBlocksQuery free_blocks,
                                     FreeBlockSplits* splits) {
	if (size == 0 || UINT64_MAX - vaddr < size) return 0;
	ForgetCommandBuffers(vaddr, size);
	if (!IsRegionRegistered(vaddr, size)) return 0;
	if (read_back) {
		InvalidateMemory(vaddr, size);
	} else {
		DiscardGpuWrites(vaddr, size);
	}
	const auto deleted = DeleteUnmappedBuffers(vaddr, size);
	return deleted + SplitUnmappedBuffers(vaddr, size, free_blocks, splits);
}

void BufferCache::CollectMappedRegisteredRanges(const RangeSet& mapped, uint64_t begin, uint64_t end,
                                                std::vector<std::pair<uint64_t, uint64_t>>& ranges) const {
	ranges.clear();
	auto it = m_buffers.upper_bound(begin);
	if (it != m_buffers.begin()) --it;
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto first = std::max(it->first, begin), last = std::min(it->first + m_slot_buffers[it->second].Size(), end);
		if (first >= last) continue;
		mapped.ForEachInRange(first, last - first, [&](uint64_t from, uint64_t to) {
			if (!ranges.empty() && ranges.back().first + ranges.back().second == from)
				ranges.back().second += to - from;
			else ranges.emplace_back(from, to - from);
		});
	}
}

bool BufferCache::TakeRegistrationSpans(std::vector<GuestRange>& spans) {
	spans.insert(spans.end(), m_registration_spans.begin(), m_registration_spans.end());
	m_registration_spans.clear();
	return !std::exchange(m_registration_spans_lost, false);
}

void BufferCache::SynchronizeRegionRequest(SyncRegionRequest& request) {
	const auto epoch = CpuModificationEpoch(request.address, request.size);
	const auto registered = RegionRegistrationEpoch(request.address);
	if (epoch != 0 && request.cpu_epoch == epoch && request.registration_epoch == registered) {
		return;
	}
	SynchronizeBuffersInRange(request.address, request.size);
	request.cpu_epoch = 0;
	if (epoch != 0 && RegionRegistrationEpoch(request.address) == registered &&
	    CpuModificationEpoch(request.address, request.size) == epoch) {
		request.cpu_epoch          = epoch;
		request.registration_epoch = registered;
	}
}

void BufferCache::EnsureBdaReadable(std::span<const GuestRange> ranges) {
	constexpr uint64_t HeadBytes = uint64_t {64} << 10u;
	const auto         held      = [this](uint64_t page) {
        const auto* owner = m_page_table.Find(page);
        return owner != nullptr && *owner;
	};
	for (const auto& range: ranges) {
		const auto last = (range.address + std::min(range.size, HeadBytes) - 1) >> PageTable::kPageBits;
		for (auto page = range.address >> PageTable::kPageBits; page <= last;) {
			if (held(page)) {
				++page;
				continue;
			}
			auto end = page + 1;
			while (end <= last && !held(end)) ++end;
			const auto begin = page << PageTable::kPageBits, bytes = (end - page) << PageTable::kPageBits;
			if (m_resources != nullptr && m_resources->IsMapped(begin, bytes) && LibKernel::Memory::IsFullyMapped(begin, bytes)) {
				auto& buffer = m_slot_buffers[FindBuffer(begin, bytes)];
				TouchBuffer(buffer);
				(void)SynchronizeBuffer(buffer, begin, bytes, false, false);
			}
			page = end;
		}
	}
}

namespace {

bool AliasEnabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_ALIAS_BUFFERS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

uint64_t AliasSetting(const char* name, uint64_t fallback) {
	const char* value = std::getenv(name);
	if (value == nullptr || value[0] == '\0') {
		return fallback;
	}
	return std::strtoull(value, nullptr, 0);
}

// Largest buffer that may become guest memory, in bytes (KYTY_ALIAS_MAX_KIB, default 64).
uint64_t AliasMaxSize() {
	static const uint64_t size = AliasSetting("KYTY_ALIAS_MAX_KIB", 64) * 1024;
	return size;
}

// KYTY_ALIAS_GPU_WRITES=1: a buffer that is guest memory stays so when the GPU writes it through a bound
// buffer or a copy.  The GPU then writes guest memory itself; the pages are kept from the guest as for any
// GPU write, and a guest that comes for them waits for the write and nothing is copied back.
bool AliasGpuWrites() {
	static const bool on = AliasSetting("KYTY_ALIAS_GPU_WRITES", 0) != 0;
	return on;
}

// KYTY_ALIAS_GPU_FILLS=1 (with KYTY_ALIAS_GPU_WRITES=1): a fill or copy the guest asked the GPU for, into a
// buffer that is guest memory, is done by the GPU in its place among the recorded commands.  Done at once
// by the execution thread it would be seen by commands recorded earlier that the GPU has not run yet.
bool AliasGpuFills() {
	static const bool on = AliasGpuWrites() && AliasSetting("KYTY_ALIAS_GPU_FILLS", 0) != 0;
	return on;
}

// Largest GPU write a shared buffer takes and stays shared (KYTY_ALIAS_GPU_WRITE_MAX_KIB, default 16): the
// GPU writes system memory far more slowly than its own.
uint64_t AliasGpuWriteMax() {
	static const uint64_t bytes = AliasSetting("KYTY_ALIAS_GPU_WRITE_MAX_KIB", 16) * 1024;
	return bytes;
}

// Separate larger limit for sequential DMA CopyBuffer writes (KYTY_ALIAS_DMA_COPY_MAX_KIB, default 0 = use GPU write max).
uint64_t AliasDmaCopyMax() {
	static const uint64_t bytes = AliasSetting("KYTY_ALIAS_DMA_COPY_MAX_KIB", 0) * 1024;
	return bytes;
}

uint32_t AliasReadbackBuffersLevel() {
	static const uint32_t level = static_cast<uint32_t>(AliasSetting("KYTY_ALIAS_READBACK_BUFFERS", 0));
	return level;
}

bool AliasReadbackBuffers() {
	return AliasReadbackBuffersLevel() != 0u;
}

uint64_t AliasReadbackMaxSize() {
	static const uint64_t bytes = [] {
		const uint64_t kib = AliasSetting("KYTY_ALIAS_READBACK_MAX_KIB", 256);
		return kib == 0 ? AliasMaxSize() : std::min(kib * 1024, AliasMaxSize());
	}();
	return bytes;
}

uint64_t AliasEmuCooldownFrames() {
	static const uint64_t frames = AliasSetting("KYTY_ALIAS_EMU_COOLDOWN", 0);
	return frames;
}

bool FastHostReadbackEnabled() {
	static const bool on = AliasSetting("KYTY_FAST_HOST_READBACK", 0) != 0;
	return on;
}

bool AliasPastGpu() {
	static const bool on = AliasSetting("KYTY_ALIAS_PAST_GPU", 0) != 0;
	return on;
}

// Frames with an upload before a buffer is considered (KYTY_ALIAS_AFTER, default 4).
uint32_t AliasAfterFrames() {
	static const uint32_t frames = static_cast<uint32_t>(AliasSetting("KYTY_ALIAS_AFTER", 4));
	return frames;
}

}

void BufferCache::NoteAliasEmulatorWrite(uint64_t vaddr, uint64_t size) {
	if (!AliasEnabled() || size == 0) {
		return;
	}
	if (!GuestGpu::IsGpuThread()) {
		// A write made when the GPU completed a tick is in order with the GPU's own work; only a write
		// the execution thread makes ahead of the commands it has recorded can be seen too early.
		m_alias_completion_writes.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	m_alias_execution_writes.fetch_add(1, std::memory_order_relaxed);
	// Measurement aid (KYTY_ALIAS_SMALL_WRITES=bytes): writes of the execution thread up to this size, the
	// labels and counters it writes for the guest, do not turn a shared buffer back into a copy.
	static const uint64_t small_writes = AliasSetting("KYTY_ALIAS_SMALL_WRITES", 0);
	const bool            tolerated    = size <= small_writes;
	if (Common::FrameCensus::Enabled()) {
		const char* site = Common::FrameCensus::t_site;
		for (auto& slot: m_emulator_write_sites) {
			if (slot.name == nullptr) slot.name = site;
			if (slot.name == site) {
				slot.count++;
				slot.bytes += size;
				break;
			}
		}
		if (++m_emulator_frame_writes[vaddr] > 1) m_emulator_rewrites++;
		if (const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits); owner != nullptr && *owner) {
			if (auto* buffer = GetBufferIfLive(*owner)) NoteChurnWrite(*buffer, size, 2);
		}
		for (auto page = vaddr >> CACHING_PAGEBITS; page <= (vaddr + size - 1) >> CACHING_PAGEBITS; page++) {
			m_emulator_frame_pages[page]++;
		}
	}
	if (tolerated) {
		return;
	}
	std::lock_guard lock(m_alias_write_mutex);
	if (!m_alias_writes.empty() && m_alias_writes.back() == std::pair {vaddr, size}) {
		return;
	}
	if (m_alias_writes.size() < 65536) {
		m_alias_writes.emplace_back(vaddr, size);
	} else {
		m_alias_writes_lost = true;
	}
}

void BufferCache::NoteAliasDenial(uint64_t address, uint64_t size, uint8_t reason) {
	if (!Common::FrameCensus::Enabled()) {
		return;
	}
	for (auto page = address >> CACHING_PAGEBITS; page <= (address + size - 1) >> CACHING_PAGEBITS; page++) {
		m_alias_denial_reasons.try_emplace(page, reason);
	}
}

void BufferCache::NoteAliasUpload(Buffer& buffer, uint64_t bytes) {
	if (AliasEnabled() && Common::FrameCensus::Enabled() && !buffer.IsHostMemory()) {
		// Upload bytes of the buffers that stay copies, by what keeps them so.
		size_t kind = 0;
		if (buffer.Size() > AliasMaxSize()) {
			kind = 6;
		} else {
			for (auto page = buffer.CpuAddress() >> CACHING_PAGEBITS;
			     kind == 0 && page <= (buffer.CpuAddress() + buffer.Size() - 1) >> CACHING_PAGEBITS; page++) {
				if (const auto it = m_alias_denial_reasons.find(page); it != m_alias_denial_reasons.end()) kind = it->second;
			}
		}
		m_alias_copy_bytes[kind] += bytes;
		m_alias_copy_uploads[kind]++;
	}
	if (!AliasEnabled() || buffer.IsHostMemory() || buffer.alias_queued || buffer.Size() > AliasMaxSize() ||
	    buffer.CpuAddress() == 0 || buffer.last_upload_frame == m_gc_tick) {
		return;
	}
	buffer.last_upload_frame = m_gc_tick;
	if (++buffer.upload_frames >= AliasAfterFrames()) {
		buffer.alias_queued = true;
		m_alias_requests.push_back({buffer.CpuAddress(), buffer.Size()});
	}
}

void BufferCache::ProcessAliasWork() {
	if (!AliasEnabled()) {
		return;
	}
	if (Common::FrameCensus::Enabled()) {
		m_emulator_frames++;
		m_emulator_distinct += m_emulator_frame_writes.size();
		m_emulator_pages    += m_emulator_frame_pages.size();
		for (const auto& [page, count]: m_emulator_frame_pages) {
			const auto* owner = m_page_table.Find(page);
			m_emulator_cached_pages += owner != nullptr && *owner ? 1 : 0;
		}
		m_emulator_frame_writes.clear();
		m_emulator_frame_pages.clear();
	}
	std::vector<std::pair<uint64_t, uint64_t>> writes;
	bool                                       lost = false;
	{
		std::lock_guard lock(m_alias_write_mutex);
		writes.swap(m_alias_writes);
		lost = std::exchange(m_alias_writes_lost, false);
	}
	const uint64_t emu_cooldown = AliasEmuCooldownFrames();
	if (emu_cooldown != 0 && !m_alias_emu_cooldown.empty() && (m_gc_tick & 255u) == 0) {
		std::erase_if(m_alias_emu_cooldown, [this](const auto& item) { return m_gc_tick >= item.second; });
	}
	for (const auto& [vaddr, size]: writes) {
		if (!GuestRange {vaddr, size}.Valid()) {
			continue;
		}
		const auto begin = Common::AlignDown(vaddr, CACHING_PAGESIZE);
		const auto bytes = Common::AlignUp(vaddr + size, CACHING_PAGESIZE) - begin;
		m_alias_dealias_final = true;
		const bool hit_live   = m_alias_live != 0 && DealiasRange(begin, bytes);
		m_alias_dealias_final = false;
		if (hit_live) {
			m_alias_stats.undone_emulator++;
		}
		if (hit_live || emu_cooldown == 0 || bytes > 4 * MiB || m_alias_emu_cooldown.size() >= 65536) {
			(void)m_alias_denied.Add(begin, bytes);
			NoteAliasDenial(begin, bytes, 1);
		} else {
			const uint64_t until = m_gc_tick + emu_cooldown;
			for (auto page = begin >> CACHING_PAGEBITS; page <= (begin + bytes - 1) >> CACHING_PAGEBITS; ++page) {
				m_alias_emu_cooldown[page] = until;
			}
		}
	}
	if (lost && m_alias_live != 0) {
		// More emulator writes than were listed: no buffer may stay guest memory.
		std::vector<BufferId> all;
		for (const auto& [address, id]: m_buffers) {
			if (m_slot_buffers[id].IsHostMemory()) {
				all.push_back(id);
			}
		}
		for (const auto id: all) {
			Dealias(id);
			m_alias_stats.undone_emulator++;
		}
	}
	if (!m_pending_atomic_dealias.empty()) {
		std::vector<std::pair<uint64_t, uint64_t>> atomic_dealias;
		atomic_dealias.swap(m_pending_atomic_dealias);
		m_alias_dealias_final = true;
		for (const auto& [addr, bytes]: atomic_dealias) {
			(void)m_alias_denied.Add(addr, bytes);
			if (m_alias_live != 0) {
				(void)DealiasRange(addr, bytes);
			}
		}
		m_alias_dealias_final = false;
	}
	std::vector<AliasRequest> requests;
	requests.swap(m_alias_requests);
	for (const auto& request: requests) {
		const auto it = m_buffers.find(request.address);
		if (it == m_buffers.end()) {
			continue;
		}
		const auto id     = it->second;
		auto&      buffer = m_slot_buffers[id];
		if (buffer.is_deleted || buffer.Size() != request.size || buffer.IsHostMemory()) {
			continue;
		}
		buffer.alias_queued  = false;
		buffer.upload_frames = 0;
		(void)TryAlias(id);
	}
}

std::shared_ptr<HostChunk> BufferCache::FindHostChunk(const uint8_t* host, uint64_t size) const {
	for (const auto& chunk: m_host_chunks) {
		if (!chunk->retired && chunk->Covers(host, size)) {
			return chunk;
		}
	}
	return nullptr;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// Every page of the host range is committed and writable, so the driver can lock it.
static bool HostRangeImportable(const uint8_t* begin, uint64_t bytes) {
	const auto* end = begin + bytes;
	while (begin < end) {
		MEMORY_BASIC_INFORMATION info {};
		if (VirtualQuery(begin, &info, sizeof(info)) == 0 || info.State != MEM_COMMIT ||
		    (info.Protect & (PAGE_READWRITE | PAGE_WRITECOPY)) == 0 || (info.Protect & PAGE_GUARD) != 0) {
			return false;
		}
		begin = static_cast<const uint8_t*>(info.BaseAddress) + info.RegionSize;
	}
	return true;
}
#else
static bool HostRangeImportable(const uint8_t*, uint64_t) {
	return false;
}
#endif

// An import stalls every queue submission while the kernel makes it, for about 0.1 ms a MiB once its pages are
// touched and its walk is stopped (see HostChunk::Import), so no import is larger than this: about 2 ms at 16 MiB,
// where one of 256 MiB took 25 to 90 ms. A buffer across the edge of two of these ranges gets a range of its own
// when no chunk holds part of it yet, and stays a copy otherwise.
static uint64_t HostChunkLargest() {
	static const uint64_t largest = std::max<uint64_t>(AliasSetting("KYTY_ALIAS_CHUNK_MIB", 16), 1) * 1024 * 1024;
	return largest;
}

// The range to import for a buffer at `offset` of the backing view: the largest aligned power of two around it that
// the host has committed and no chunk already holds, else the committed region or the buffer's own pages.
// Runs on the import worker (see BufferCache::HostScan).
static bool FindHostImportRange(const uint8_t* base, uint64_t offset, uint64_t size, uint64_t low, uint64_t high,
                                const std::vector<std::pair<const uint8_t*, uint64_t>>& taken, uint64_t& out_from,
                                uint64_t& out_length) {
	const auto try_import = [&](uint64_t from, uint64_t to) -> bool {
		if (offset < from || offset + size > to) {
			return false;
		}
		from = Common::AlignUp(from, uint64_t {4096});
		const auto length = Common::AlignDown(to - from, uint64_t {4096});
		if (length == 0 || offset < from || offset + size > from + length) {
			return false;
		}
		const auto* cand_begin = base + from;
		const auto* cand_end   = cand_begin + length;
		for (const auto& [host, bytes]: taken) {
			if (host < cand_end && cand_begin < host + bytes) {
				return false;
			}
		}
		if (!HostRangeImportable(cand_begin, length)) {
			return false;
		}
		out_from   = from;
		out_length = length;
		return true;
	};
	// Each VirtualQuery below runs on to the end of the pages that share a state and protection, which can be
	// several GiB past anything looked at here (up to 90 ms a query). Nothing past the largest range around the
	// buffer, or past the buffer when it crosses the end of that range, is of interest: the walks stop there.
	const auto         block_end = Common::AlignDown(offset, HostChunkLargest()) + HostChunkLargest();
	const auto         walk_end  = std::max(block_end, Common::AlignUp(offset + size, uint64_t {64} * 1024));
	const HostWalkStop stop(walk_end < high ? base + walk_end : nullptr);
	// Take the largest of these ranges around the buffer that the host has committed.
	for (auto bytes = HostChunkLargest(); bytes >= 64 * 1024; bytes /= 2) {
		const auto from = std::max(Common::AlignDown(offset, bytes), low);
		const auto to   = std::min(Common::AlignDown(offset, bytes) + bytes, high);
		if (try_import(from, to)) {
			return true;
		}
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	{
		MEMORY_BASIC_INFORMATION mbi {};
		if (VirtualQuery(base + offset, &mbi, sizeof(mbi)) != 0 && mbi.State == MEM_COMMIT) {
			const auto* reg_begin = static_cast<const uint8_t*>(mbi.BaseAddress);
			const auto* reg_end   = reg_begin + mbi.RegionSize;
			if (reg_begin >= base + low && reg_end <= base + high) {
				constexpr uint64_t MaxExactSpan = uint64_t {16} * 1024 * 1024;
				auto span_from = static_cast<uint64_t>(reg_begin - base);
				auto span_to   = static_cast<uint64_t>(reg_end - base);
				if (span_to - span_from > MaxExactSpan) {
					const auto want_from = Common::AlignDown(offset, uint64_t {64} * 1024);
					const auto want_to   = Common::AlignUp(offset + size, uint64_t {64} * 1024);
					span_from            = std::max(span_from, want_from);
					span_to              = std::min(span_to, std::max(want_to, span_from + MaxExactSpan));
				}
				if (try_import(span_from, span_to)) {
					return true;
				}
			}
		}
		const auto exact_from = std::max(Common::AlignDown(offset, uint64_t {4096}), low);
		const auto exact_to   = std::min(Common::AlignUp(offset + size, uint64_t {4096}), high);
		if (try_import(exact_from, exact_to)) {
			return true;
		}
	}
#endif
	return false;
}

// True while the buffer waits for its chunk (the search for the range, then the import), false when the host
// range cannot be imported.
bool BufferCache::RequestHostChunk(uint64_t address, const uint8_t* host, uint64_t size) {
	const void* view        = nullptr;
	uint64_t    guest_bytes = 0, view_bytes = 0;
	if (!LibKernel::Memory::BackingViewRange(&view, &guest_bytes, &view_bytes)) {
		return false;
	}
	const auto* base = static_cast<const uint8_t*>(view);
	if (host < base || static_cast<uint64_t>(host - base) > view_bytes - size) {
		return false;
	}
	for (auto scan = m_host_scans.begin(); scan != m_host_scans.end(); ++scan) {
		if (host >= scan->host && size <= scan->size && static_cast<uint64_t>(host - scan->host) <= scan->size - size) {
			if (!scan->failed) {
				return true;
			}
			m_host_scans.erase(scan);
			return false;
		}
	}
	const auto offset = static_cast<uint64_t>(host - base);
	const bool direct = offset >= guest_bytes;
	// One search at a time for a block of the view: the buffers around the one that asked find the chunk it makes.
	const auto block = Common::AlignDown(offset, HostChunkLargest());
	if (std::ranges::any_of(m_host_scans, [&](const HostScan& scan) { return !scan.failed && scan.block == block; })) {
		return true;
	}
	HostScanJob job;
	job.base    = base;
	job.host    = host;
	job.address = address;
	job.size    = size;
	job.low     = direct ? guest_bytes : uint64_t {0};
	job.high    = direct ? view_bytes : guest_bytes;
	job.direct  = direct;
	for (const auto& existing: m_host_chunks) {
		if (!existing->retired) {
			job.taken.emplace_back(existing->host, existing->size);
		}
	}
	// A failed search nobody asked about again (its buffer is gone) must not keep the list growing.
	if (m_host_scans.size() >= 256) {
		std::erase_if(m_host_scans, [](const HostScan& scan) { return scan.failed; });
	}
	m_host_scans.push_back({host, size, block, false});
	{
		std::lock_guard lock(m_host_chunk_mutex);
		m_host_scan_jobs.push_back(std::move(job));
		if (!m_host_chunk_thread.joinable()) {
			m_host_chunk_thread = std::jthread([this](std::stop_token stop) { HostChunkWorker(stop); });
		}
	}
	m_host_chunk_wake.notify_one();
	return true;
}

// Execution thread: the ranges the worker found become chunks and go back to it for the import.
void BufferCache::DrainHostScans() {
	if (!m_host_scan_ready.exchange(false, std::memory_order_acq_rel)) {
		return;
	}
	std::vector<HostScanJob> results;
	{
		std::lock_guard lock(m_host_chunk_mutex);
		results.swap(m_host_scan_results);
	}
	for (auto& result: results) {
		const auto scan = std::ranges::find_if(m_host_scans, [&](const HostScan& entry) {
			return entry.host == result.host && entry.size == result.size && !entry.failed;
		});
		if (scan == m_host_scans.end()) {
			continue;
		}
		if (!result.found) {
			scan->failed = true;
			continue;
		}
		m_host_scans.erase(scan);
		auto* const begin   = const_cast<uint8_t*>(result.base) + result.from;
		const auto* end     = begin + result.length;
		const bool  claimed = std::ranges::any_of(m_host_chunks, [&](const std::shared_ptr<HostChunk>& existing) {
			return !existing->retired && existing->host < end && begin < existing->host + existing->size;
		});
		if (claimed) {
			// Another search took part of the range meanwhile: the buffer asks again and searches around it.
			continue;
		}
		const auto offset = static_cast<uint64_t>(result.host - result.base);
		auto chunk = std::make_shared<HostChunk>(m_graphics, begin, result.length,
		                                         result.direct ? uint64_t {0} : result.address - (offset - result.from));
		m_host_chunks.push_back(chunk);
		m_alias_stats.chunks++;
		Common::WriteJournal::Note(Common::WriteJournal::Import, result.from, result.length, result.address);
		std::fprintf(stderr, "[alias-buffers] importing %.1f MiB of %s memory at view offset 0x%llx\n",
		             static_cast<double>(result.length) / 1048576.0, result.direct ? "direct" : "mirrored guest",
		             static_cast<unsigned long long>(result.from));
		{
			std::lock_guard lock(m_host_chunk_mutex);
			m_host_chunk_jobs.push_back(std::move(chunk));
		}
		m_host_chunk_wake.notify_one();
	}
}

void BufferCache::HostChunkWorker(std::stop_token stop) {
	::Profiler::SetThreadName("Thread_GpuImport");
	for (;;) {
		std::shared_ptr<HostChunk> chunk;
		HostScanJob                scan;
		{
			std::unique_lock lock(m_host_chunk_mutex);
			if (!m_host_chunk_wake.wait(lock, stop,
			                            [this] { return !m_host_chunk_jobs.empty() || !m_host_scan_jobs.empty(); })) {
				return;
			}
			if (!m_host_chunk_jobs.empty()) {
				chunk = std::move(m_host_chunk_jobs.front());
				m_host_chunk_jobs.pop_front();
			} else {
				scan = std::move(m_host_scan_jobs.front());
				m_host_scan_jobs.pop_front();
			}
		}
		if (chunk != nullptr) {
			chunk->Import();
			continue;
		}
		scan.found = FindHostImportRange(scan.base, static_cast<uint64_t>(scan.host - scan.base), scan.size, scan.low,
		                                 scan.high, scan.taken, scan.from, scan.length);
		{
			std::lock_guard lock(m_host_chunk_mutex);
			m_host_scan_results.push_back(std::move(scan));
		}
		m_host_scan_ready.store(true, std::memory_order_release);
	}
}

void BufferCache::RetireHostChunks(uint64_t vaddr, uint64_t size) {
	if (m_host_chunks.empty() || size == 0) {
		return;
	}
	std::erase_if(m_host_chunks, [&](const std::shared_ptr<HostChunk>& chunk) {
		if (chunk->guest_begin != 0 && chunk->guest_begin < vaddr + size && vaddr < chunk->guest_begin + chunk->size) {
			chunk->retired = true;
			return true;
		}
		return false;
	});
}

bool BufferCache::TryAlias(BufferId id) {
	const auto address = m_slot_buffers[id].CpuAddress();
	const auto size    = m_slot_buffers[id].Size();
	const auto refuse  = [&](uint64_t& counter) {
		counter++;
		(void)m_alias_denied.Add(address, size);
		NoteAliasDenial(address, size,
		                &counter == &m_alias_stats.refused_gpu ? 2 : &counter == &m_alias_stats.refused_image ? 3 : 4);
		return false;
	};
	if (m_alias_denied.Intersects(address, size)) {
		m_alias_stats.refused_denied++;
		return false;
	}
	if (AliasEmuCooldownFrames() != 0 && !m_alias_emu_cooldown.empty()) {
		for (auto page = address >> CACHING_PAGEBITS; page <= (address + size - 1) >> CACHING_PAGEBITS; ++page) {
			if (const auto it = m_alias_emu_cooldown.find(page); it != m_alias_emu_cooldown.end() && m_gc_tick < it->second) {
				m_alias_stats.refused_denied++;
				return false;
			}
		}
	}
	// KYTY_ALIAS_PAST_GPU=1: a buffer the GPU wrote in the past through a bound buffer or a copy may be
	// shared once what the GPU wrote is back in guest memory; those writes are known when they are recorded.
	// A device address write is only found afterwards, so memory such a writer was ever seen to write is
	// never shared.  What remains open is the first such write to a buffer in the frames just before it is
	// shared: the copy would hold it, guest memory would not.
	static const bool past_gpu = AliasPastGpu();
	if (past_gpu) {
		if (const auto cooling = m_alias_cooldown.find(address); cooling != m_alias_cooldown.end() &&
		                                                         m_gc_tick < cooling->second.until) {
			m_alias_stats.refused_denied++;
			return false;
		}
		if (m_memory_tracker.AnyDeviceAddressNoted(address, size)) {
			return refuse(m_alias_stats.refused_gpu);
		}
	}
	if (HasActiveReadbackTicket(address, size)) {
		m_alias_stats.refused_gpu++;
		return false;
	}
	// KYTY_ALIAS_PAST_GPU=2: never copy old GPU bytes back to make a buffer shareable; a buffer that still has
	// some is left as it is and looked at again later.  The copy-back of =1 can write stale GPU data into
	// memory the guest has since given another use (two crashes while a level loaded had that shape).
	static const bool no_copy_back = AliasSetting("KYTY_ALIAS_PAST_GPU", 0) == 2;
	if (past_gpu && no_copy_back &&
	    (m_gpu_modified_ranges.Intersects(address, size) || m_memory_tracker.IsRegionGpuModified(address, size) ||
	     InFlightReadbackTick(address, address + size) != 0)) {
		m_alias_stats.refused_gpu++;
		return false;
	}
	if (past_gpu && !no_copy_back && InFlightReadbackTick(address, address + size) == 0 &&
	    (m_gpu_modified_ranges.Intersects(address, size) || m_memory_tracker.IsRegionGpuModified(address, size))) {
		// Bringing the GPU's bytes back waits for the GPU: a few buffers a frame.
		if (m_alias_downloads_frame == m_gc_tick && m_alias_downloads >= 2) {
			return false;
		}
		if (m_alias_downloads_frame != m_gc_tick) {
			m_alias_downloads_frame = m_gc_tick;
			m_alias_downloads       = 0;
		}
		m_alias_downloads++;
		auto& stale = m_slot_buffers[id];
		if (DownloadBufferMemory<false>(stale, address, size) || !m_gpu_modified_ranges.Intersects(address, size)) {
			UnmarkGpuModified(address, size);
		}
	}
	if ((!past_gpu && !NeverGpuWritten(address, size)) || m_gpu_modified_ranges.Intersects(address, size) ||
	    m_memory_tracker.IsRegionGpuModified(address, size) || InFlightReadbackTick(address, address + size) != 0) {
		return refuse(m_alias_stats.refused_gpu);
	}
	// KYTY_ALIAS_IMAGE_EXACT=1 (only with KYTY_ALIAS_PAST_GPU=2, which never copies old GPU bytes back): refuse only
	// buffers whose bytes overlap a registered image, and only for now; otherwise any image on the buffer's pages
	// refuses it for good.
	static const bool image_exact = AliasSetting("KYTY_ALIAS_IMAGE_EXACT", 0) != 0 && no_copy_back;
	if (image_exact) {
		if (m_texture_cache.IsRegionRegistered(address, size)) {
			m_alias_stats.refused_image++;
			NoteAliasDenial(address, size, 3);
			return false;
		}
	} else {
		TextureCache::ImagePageTable::PageRange image_pages {};
		if (!TextureCache::ImagePageTable::TryGetPageRange(address, size, image_pages) ||
		    m_texture_cache.m_registered_pages.Any(image_pages.first, image_pages.last_exclusive)) {
			return refuse(m_alias_stats.refused_image);
		}
	}
	const auto* host = static_cast<const uint8_t*>(LibKernel::Memory::FindBackingPointer(address, size));
	if (host == nullptr) {
		return refuse(m_alias_stats.refused_backing);
	}
	DrainHostScans();
	const auto chunk = FindHostChunk(host, size);
	if (chunk == nullptr) {
		if (!RequestHostChunk(address, host, size)) {
			return refuse(m_alias_stats.refused_backing);
		}
		m_alias_stats.waiting++;
		return false;
	}
	const auto state = chunk->state.load(std::memory_order_acquire);
	if (state == HostChunk::Pending) {
		m_alias_stats.waiting++;
		return false;
	}
	const auto flags  = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;
	const auto handle = state == HostChunk::Ready ? Buffer::CreateInChunk(m_graphics, *chunk, host, flags, size)
	                                              : vk::Buffer {};
	if (!handle) {
		return refuse(m_alias_stats.refused_import);
	}
	const auto new_id = m_slot_buffers.insert(m_graphics, m_scheduler, chunk, handle, address, flags, size);
	{
		auto&       fresh = m_slot_buffers[new_id];
		const auto& old   = m_slot_buffers[id];
		fresh.stream_score          = old.stream_score;
		fresh.device_address_pinned = old.device_address_pinned;
		SetVulkanObjectNameF(m_graphics.device, fresh.Handle(), "Kyty.GuestMemoryBuffer[guest=0x{:016x} size=0x{:x}]",
		                     address, size);
	}
	// The copy holds nothing newer than guest memory: the GPU never wrote this range.
	DeleteBuffer(id);
	Register(new_id);
	m_memory_tracker.MarkRegionAsCpuModified(address, size);
	m_alias_stats.made++;
	Common::WriteJournal::Note(Common::WriteJournal::Shared, address, size);
	return true;
}

void BufferCache::Dealias(BufferId id) {
	DrainSelfReleasedHostRanges();
	const auto address = m_slot_buffers[id].CpuAddress();
	const auto size    = m_slot_buffers[id].Size();
	EXIT_IF(!m_slot_buffers[id].IsHostMemory());
	m_memory_tracker.ClearHostGpuDirty(address, size);
	Common::WriteJournal::NoteUnshared(address, size);
	const auto new_id = m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, address,
	                                          AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size, BufferRole::RegisteredPrivate);
	SetVulkanObjectNameF(m_graphics.device, m_slot_buffers[new_id].Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", address, size);
	// The copy starts from what the guest memory holds when the GPU reaches this point.
	JoinOverlap(new_id, id, true);
	Register(new_id);
	if (AliasPastGpu() && !m_alias_dealias_final) {
		// A GPU write now and then: the buffer may be shared again after a while, a few times over.
		// KYTY_ALIAS_COOLDOWN_FRAMES and KYTY_ALIAS_STRIKES (120 and 4) are test aids: a short cool-down and many
		// strikes make buffers go back and forth between shared and copied all the time.
		static const uint64_t frames  = AliasSetting("KYTY_ALIAS_COOLDOWN_FRAMES", 120);
		static const uint64_t strikes = AliasSetting("KYTY_ALIAS_STRIKES", 4);
		auto&                 cooling = m_alias_cooldown[address];
		cooling.strikes++;
		cooling.until = m_gc_tick + frames * cooling.strikes;
		if (cooling.strikes < strikes) {
			return;
		}
	}
	(void)m_alias_denied.Add(address, size);
	NoteAliasDenial(address, size, 5);
}

void BufferCache::OnImageRegistered(uint64_t vaddr, uint64_t size) {
	if (m_alias_live == 0 || size == 0) {
		return;
	}
	if (DealiasRange(vaddr, size)) {
		m_alias_stats.refused_image++;
	}
}

void BufferCache::UpdateAliasGranules(uint64_t address, uint64_t size, int delta) noexcept {
	if (size == 0) {
		return;
	}
	const uint64_t first = address >> 20u;
	const uint64_t last  = (address + size - 1) >> 20u;
	if (last - first >= m_alias_granules.size()) {
		m_alias_granules_overflow =
		    static_cast<uint32_t>(static_cast<int64_t>(m_alias_granules_overflow) + delta);
		return;
	}
	for (uint64_t g = first; g <= last; ++g) {
		m_alias_granules[g & 4095u] = static_cast<uint16_t>(m_alias_granules[g & 4095u] + delta);
	}
}

bool BufferCache::MayAliasOverlap(uint64_t vaddr, uint64_t size) const noexcept {
	if (m_alias_live == 0 || size == 0) {
		return false;
	}
	if (m_alias_granules_overflow != 0) {
		return true;
	}
	const uint64_t first = vaddr >> 20u;
	const uint64_t last  = (vaddr + size - 1) >> 20u;
	if (last - first >= m_alias_granules.size()) {
		return true;
	}
	for (uint64_t g = first; g <= last; ++g) {
		if (m_alias_granules[g & 4095u] != 0) {
			return true;
		}
	}
	return false;
}

bool BufferCache::DealiasRange(uint64_t vaddr, uint64_t size) {
	if (!MayAliasOverlap(vaddr, size)) {
		return false;
	}
	const auto end = vaddr + size;
	if (size <= CACHING_PAGESIZE) {
		const auto p0 = vaddr >> PageTable::kPageBits;
		const auto p1 = (end - 1) >> PageTable::kPageBits;
		Common::SmallVector<BufferId, 2> fast;
		for (uint64_t p = p0; p <= p1; ++p) {
			const auto* owner = m_page_table.Find(p);
			if (owner == nullptr || !*owner) continue;
			const auto& buf = m_slot_buffers[*owner];
			if (buf.IsHostMemory() && buf.CpuAddress() < end && vaddr < buf.CpuAddress() + buf.Size()) {
				if (fast.empty() || fast.back() != *owner) {
					fast.push_back(*owner);
				}
			}
		}
		for (const auto id: fast) {
			Dealias(id);
		}
		return !fast.empty();
	}
	Common::SmallVector<BufferId, 4> found;
	auto                             it = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.IsHostMemory() && buffer.CpuAddress() < end && vaddr < buffer.CpuAddress() + buffer.Size()) {
			found.push_back(it->second);
		}
	}
	for (const auto id: found) {
		Dealias(id);
	}
	return !found.empty();
}

namespace {
// KYTY_GC_LOG=1: every 10 s what the buffer collector freed and what it cost ([buffer-gc]).
struct BufferGcReport {
	uint64_t ticks = 0, clean = 0, clean_bytes = 0, dirty = 0, dirty_bytes = 0, stale_flags = 0, waits = 0, wait_ns = 0;
	std::chrono::steady_clock::time_point next {};
};
BufferGcReport g_buffer_gc;

bool BufferGcLog() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_GC_LOG");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
}

void BufferCache::ReportGarbageCollector() {
	const auto now = std::chrono::steady_clock::now();
	if (g_buffer_gc.next == std::chrono::steady_clock::time_point {}) {
		g_buffer_gc.next = now + std::chrono::seconds(10);
		return;
	}
	if (now < g_buffer_gc.next) {
		return;
	}
	uint64_t device_bytes = 0, host_bytes = 0;
	for (const auto& [address, id]: m_buffers) {
		const auto& buffer = m_slot_buffers[id];
		(buffer.IsHostMemory() ? host_bytes : device_bytes) += buffer.Size();
	}
	const auto  mem = m_graphics.GetDeviceMemoryStatus();
	const auto& r   = g_buffer_gc;
	std::fprintf(stderr,
	             "[buffer-gc] use %" PRIu64 " MiB (budget now %" PRIu64 ", raw %" PRIu64 ", vma %" PRIu64 "/%" PRIu64
	             ", frees from %" PRIu64 ", aggressive from %" PRIu64 "); %zu buffers, %" PRIu64 " MiB device + %" PRIu64
	             " MiB shared; last 10 s: %" PRIu64 " ticks, %" PRIu64 " clean freed (%" PRIu64 " MiB), %" PRIu64
	             " GPU written freed (%" PRIu64 " MiB), %" PRIu64 " with stale GPU marks only, %" PRIu64
	             " GPU waits in %.3f s\n",
	             m_total_used_memory >> 20, mem.budget >> 20, mem.raw_budget >> 20, mem.allocation_bytes >> 20,
	             mem.block_bytes >> 20, m_trigger_gc_memory >> 20, m_critical_gc_memory >> 20, m_buffers.size(),
	             device_bytes >> 20, host_bytes >> 20, r.ticks, r.clean, r.clean_bytes >> 20, r.dirty,
	             r.dirty_bytes >> 20, r.stale_flags, r.waits, static_cast<double>(r.wait_ns) / 1e9);
	if (const char* path = std::getenv("KYTY_VMA_DUMP"); path != nullptr && *path != '\0') {
		m_graphics.DumpAllocations(path);
	}
	g_buffer_gc      = {};
	g_buffer_gc.next = now + std::chrono::seconds(10);
}

void BufferCache::RunGarbageCollector() {
	DrainSelfReleasedHostRanges();
	ProcessAliasWork();
	const auto tick = m_gc_tick++;
	CollectStaleBuffers(tick);
	uint64_t vma_slack = 0;
	if (m_graphics.CanReportMemoryUsage()) {
		const auto mem      = m_graphics.GetDeviceMemoryStatus();
		m_total_used_memory = mem.usage;
		UpdateGcThresholds(mem.budget);
		constexpr uint64_t MiB = 1024ull * 1024;
		if (mem.block_bytes > mem.allocation_bytes + 192 * MiB) {
			vma_slack = std::min<uint64_t>(mem.block_bytes - mem.allocation_bytes - 192 * MiB, 512 * MiB);
		}
	}
	if (BufferGcLog()) {
		g_buffer_gc.ticks++;
		ReportGarbageCollector();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive       = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t dirty_effective  = m_total_used_memory > vma_slack ? m_total_used_memory - vma_slack : 0;
	const bool     dirty_critical   = dirty_effective >= m_critical_gc_memory;
	const bool     allow_dirty_wait = dirty_critical &&
	                                  (tick % 8 == 0 || dirty_effective >= m_critical_gc_memory + (512ull << 20));
	const uint64_t age              = std::min<uint64_t>(aggressive ? 96 : 180, tick);
	const size_t   limit            = aggressive ? 192 : 64;
	uint64_t       freed_bytes      = 0;

	const auto release_clean = [this, &freed_bytes](BufferId id) {
		const auto& buffer = m_slot_buffers[id];
		g_buffer_gc.clean++;
		g_buffer_gc.clean_bytes += buffer.Size();
		freed_bytes += buffer.Size();
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_record_released) {
			m_released_ranges.Add(buffer.CpuAddress(), buffer.Size());
		}
		DeleteBuffer(id);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
	};

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		if (HasActiveReadbackTicket(buffer.CpuAddress(), buffer.Size())) {
			WaitActiveReadbackTickets(buffer.CpuAddress(), buffer.Size());
		}
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty) {
			if (!allow_dirty_wait || dirty_buffers.size() >= 48 ||
			    dirty_effective <= freed_bytes + m_critical_gc_memory) {
				return false;
			}
			if (!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()) &&
			    InFlightReadbackTick(buffer.CpuAddress(), buffer.CpuAddress() + buffer.Size()) == 0) {
				// The pages are still marked as written by the GPU, but every written byte has already been
				// brought back (a download takes the bytes out of m_gpu_modified_ranges and leaves the page
				// marks to the reader that asked).  Nothing is left to save: the marks are dropped and the
				// buffer goes like a clean one.  This used to end the game with "Not implemented" as soon as
				// the collector met such a buffer, which only happens when device memory is short.
				g_buffer_gc.stale_flags++;
				UnmarkGpuModified(buffer.CpuAddress(), buffer.Size());
				release_clean(id);
				return ++retire_count == limit;
			}
			// Like every other recorded download: until it is published, a reader or writer of these pages must wait
			// for it.  Unregistered, ReleaseReadback hands the pages back to the game in between and the publication
			// then overwrites what the game has written there since.
			m_inflight_readbacks.push_back({buffer.CpuAddress(), buffer.CpuAddress() + buffer.Size(), m_scheduler.CurrentTick()});
			g_buffer_gc.dirty++;
			g_buffer_gc.dirty_bytes += buffer.Size();
			freed_bytes += buffer.Size();
			dirty_buffers.push_back(id);
		} else {
			release_clean(id);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	const auto completion_tick = m_scheduler.CurrentTick();
	const auto wait_start      = std::chrono::steady_clock::now();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	std::erase_if(m_inflight_readbacks, [completion_tick](const InFlightReadback& readback) { return readback.tick <= completion_tick; });
	g_buffer_gc.waits++;
	g_buffer_gc.wait_ns += static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait_start).count());
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		UnmarkGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_record_released) {
			m_released_ranges.Add(buffer.CpuAddress(), buffer.Size());
		}
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::ProcessUseBuffer() {
	if (!SpirvLoopFuel::BdaUseBits()) {
		// The shaders record no use: a buffer reached only through device addresses must not age out.
		for (const auto& [address, id]: m_buffers) {
			TouchBuffer(m_slot_buffers[id]);
		}
		return;
	}
	m_fault_manager.ProcessUseBuffer([this](std::span<const uint64_t> pages) {
		for (const auto page: pages) {
			const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
			if (owner != nullptr && *owner) {
				TouchBuffer(m_slot_buffers[*owner]);
			}
		}
	});
}

void BufferCache::NoteGpuWrites(uint64_t vaddr, uint64_t size) {
	m_gpu_write_generation++;
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid GPU write range\n");
	}
	m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	const auto end = vaddr + size;
	auto       it  = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	std::vector<BufferId> shared;
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		const auto  start  = std::max(buffer.CpuAddress(), vaddr);
		const auto  finish = std::min(buffer.CpuAddress() + buffer.Size(), end);
		if (start >= finish) {
			continue;
		}
		if (buffer.IsHostMemory()) {
			shared.push_back(it->second);
			Common::WriteJournal::Note(Common::WriteJournal::NotedIntoShared, start, finish - start);
		}
		Common::WriteJournal::Note(Common::WriteJournal::GpuNoted, start, finish - start);
		TouchBuffer(buffer);
		NoteWrite(start, finish - start);
		NoteGpuWriteForCensus(start, finish - start, 2, m_scheduler.CurrentTick());
		NoteChurnWrite(buffer, finish - start, 1);
		if (EagerReadbackOn()) {
			NoteEagerDeviceAddressWrite(start, finish - start);
		}
		m_memory_tracker.MarkRegionAsGpuModifiedUnlessCpuDirty(
		    start, finish - start, [&](uint64_t page, uint64_t bytes) {
			    const auto first = std::max(page, start);
			    const auto last  = std::min(page + bytes, finish);
			    if (m_gpu_modified_ranges.Add(first, last - first)) {
				    NoteGpuModifiedChange(first, last - first, true);
			    }
		    });
	}
	// A device address writer writes a buffer that is guest memory straight into the guest's memory, and at
	// the time the GPU gets to it, which can be after the guest has given that memory another use.  Such a
	// buffer becomes a copy again and stays one.
	m_alias_dealias_final = true;
	for (const auto id: shared) {
		if (!m_slot_buffers[id].is_deleted && m_slot_buffers[id].IsHostMemory()) {
			Dealias(id);
			m_alias_stats.undone_write++;
		}
	}
	m_alias_dealias_final = false;
}

void BufferCache::FlushUploadBatch() {
	m_upload_batching = false;
	if (m_upload_batch_buffers.empty()) {
		return;
	}
	EXIT_IF(m_scheduler.CurrentTick() != m_upload_batch_tick);
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	static const bool useTransfer = [] {
        const char* value = std::getenv("SAROS_TRANSFER_BATCHES");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    static thread_local uint64_t batches = 0, potentialDestinations = 0, potentialRegions = 0;
    if (m_upload_batch_buffers.size() > 1) {
        potentialDestinations += m_upload_batch_buffers.size();
        potentialRegions += m_upload_batch_copies.size();
        if ((++batches & 4095u) == 0)
            std::fprintf(stderr, "[transfer-batches] transfer=%u batches=%llu destinations=%llu regions=%llu\n",
                         static_cast<unsigned>(useTransfer), static_cast<unsigned long long>(batches),
                         static_cast<unsigned long long>(potentialDestinations), static_cast<unsigned long long>(potentialRegions));
    }
    if (!useTransfer && m_upload_batch_buffers.size() > 1) {
		const auto bh = BeginSarosBucket(m_scheduler.Context(), native, SarosBucket::ScatterUpload, m_upload_batch_buffers.size());
		const bool scattered = ScatterUploadBatch(native);
		EndSarosBucket(m_scheduler.Context(), native, bh);
		if (scattered) {
			m_upload_batch_buffers.clear();
			m_upload_batch_copies.clear();
			return;
		}
	}
	const SarosBucketScope bucket_scope(m_scheduler.Context(), native, SarosBucket::TransferUpload, m_upload_batch_buffers.size());
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion, 1,
	                       &before, 0, nullptr, 0, nullptr);
	const auto staging = m_staging_buffer.Handle();
	size_t     first   = 0;
	for (const auto& batch: m_upload_batch_buffers) {
		native.copyBuffer(staging, batch.buffer, batch.count, m_upload_batch_copies.data() + first);
		first += batch.count;
	}
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
	m_upload_batch_buffers.clear();
	m_upload_batch_copies.clear();
}

bool BufferCache::ScatterUploadBatch(const CommandRecorder& native) {
	struct Job {
		uint64_t source;
		uint64_t destination;
		uint32_t size;
		uint32_t pad0;
		uint64_t pad1;
	};
	static_assert(sizeof(Job) == 32);
	constexpr uint64_t ScatterJobBytes = 4 * 1024;
	constexpr uint32_t MaxJobs         = 65535;
	const auto         staging         = m_staging_buffer.BufferDeviceAddress();
	uint64_t           job_count = 0;
	size_t             first     = 0;
	for (const auto& batch: m_upload_batch_buffers) {
		if (batch.address == 0 || staging == 0) {
			return false;
		}
		for (uint32_t i = 0; i < batch.count; i++) {
			const auto& copy = m_upload_batch_copies[first + i];
			if (((copy.srcOffset | copy.dstOffset | copy.size) & 3u) != 0) {
				return false;
			}
			job_count += (copy.size + ScatterJobBytes - 1) / ScatterJobBytes;
		}
		first += batch.count;
	}
	if (job_count == 0 || job_count > MaxJobs) {
		return false;
	}
	const auto bytes            = job_count * sizeof(Job);
	const auto [mapped, offset] = m_staging_buffer.Map(bytes, 16, false);
	if (mapped == nullptr) {
		return false;
	}
	uint8_t* job = mapped;
	first        = 0;
	for (const auto& batch: m_upload_batch_buffers) {
		for (uint32_t i = 0; i < batch.count; i++) {
			const auto& copy = m_upload_batch_copies[first + i];
			for (uint64_t done = 0; done < copy.size; done += ScatterJobBytes) {
				const Job value {staging + copy.srcOffset + done, batch.address + copy.dstOffset + done,
				                 static_cast<uint32_t>(std::min(ScatterJobBytes, copy.size - done)), 0, 0};
				std::memcpy(job, &value, sizeof(value));
				job += sizeof(value);
			}
		}
		first += batch.count;
	}
	m_staging_buffer.Commit();
	if (!m_scatter_pipeline) {
		const auto                   device = m_graphics.device;
		const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, 16};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(device.createPipelineLayout(&layout_info, nullptr, &m_scatter_layout),
		                     "create buffer scatter pipeline layout");
		const auto                        module = CompileSPV(BUFFER_SCATTER_SPV, device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = m_scatter_layout;
		const auto result    = device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_scatter_pipeline);
		device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create buffer scatter pipeline");
		SetVulkanObjectNameF(device, m_scatter_pipeline, "Kyty.BufferScatter");
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlagBits::eByRegion, 1,
	                       &before, 0, nullptr, 0, nullptr);
	struct Push {
		uint64_t jobs;
		uint32_t job_count;
		uint32_t pad;
	} push {staging + offset, static_cast<uint32_t>(job_count), 0};
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_scatter_pipeline);
	native.pushConstants(m_scatter_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	native.dispatch(push.job_count, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
	return true;
}

namespace {
std::unordered_map<std::string, uint64_t> g_unguarded_sites;
uint64_t                                  g_unguarded_total = 0;
} // namespace

void BufferCache::NoteUnguardedAnswer(uint64_t address) noexcept {
	const std::string site = std::string(Common::FrameCensus::t_site) + (GuestGpu::IsGpuThread() ? "" : " (other thread)");
	g_unguarded_sites[site]++;
	if (++g_unguarded_total % 8192 == 0) {
		std::fprintf(stderr, "[prediction-guard] answers outside a guarded dispatch so far:");
		for (const auto& [name, count]: g_unguarded_sites) std::fprintf(stderr, " %s=%llu", name.c_str(), static_cast<unsigned long long>(count));
		std::fprintf(stderr, " (last 0x%llx)\n", static_cast<unsigned long long>(address));
	}
}

bool BufferCache::PredictionGuardOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_GUARD_PREDICTIONS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void BufferCache::BeginPredictionGuard() noexcept {
	m_guard_collect = PredictionGuardOn() && GuestGpu::IsGpuThread();
	m_guard_broken  = false;
	m_guard_any     = false;
	m_guard_words.clear();
}

bool BufferCache::EndPredictionGuard(std::vector<GuardWord>& words, bool& any) noexcept {
	const bool ok   = m_guard_collect && !m_guard_broken;
	any             = m_guard_any;
	m_guard_collect = false;
	words.swap(m_guard_words);
	m_guard_words.clear();
	return ok;
}

void BufferCache::NoteGuardAnswer(const Buffer& buffer, uint64_t address, const void* bytes, uint32_t size) noexcept {
	if (!m_guard_collect || !GuestGpu::IsGpuThread()) return;
	m_guard_any     = true;
	const auto base = buffer.DeviceAddressOrZero();
	if (base == 0 || buffer.is_deleted || !buffer.IsInBounds(address, size) || m_guard_words.size() >= 256) {
		m_guard_broken = true;
		return;
	}
	const auto* in    = static_cast<const uint8_t*>(bytes);
	const auto  first = address & ~uint64_t {3};
	for (uint64_t word = first; word < address + size; word += 4) {
		uint32_t expected = 0;
		uint32_t mask     = 0;
		for (uint32_t byte = 0; byte < 4; ++byte) {
			const auto at = word + byte;
			if (at < address || at >= address + size) continue;
			expected |= uint32_t {in[at - address]} << (8u * byte);
			mask |= 0xffu << (8u * byte);
		}
		if (word < buffer.CpuAddress() || !buffer.IsInBounds(word, 4)) {
			m_guard_broken = true;
			return;
		}
		m_guard_words.push_back({base + buffer.Offset(word), expected, mask});
	}
}

void BufferCache::NoteGuardedDispatch(bool guarded) noexcept {
	(guarded ? m_guard_guarded : m_guard_unguarded)++;
	if (m_guard_guarded + m_guard_unguarded - m_guard_reported < 256) return;
	m_guard_reported = m_guard_guarded + m_guard_unguarded;
	uint32_t misses = 0;
	if (m_guard_misses != nullptr) {
		m_guard_misses->Invalidate(0, sizeof(uint32_t));
		std::memcpy(&misses, m_guard_misses->Mapped().data(), sizeof(misses));
	}
	std::fprintf(stderr, "[prediction-guard] %llu dispatches under a GPU check, %llu with answers that could not be checked; %u skipped "
	                     "because an answer was wrong\n",
	             static_cast<unsigned long long>(m_guard_guarded), static_cast<unsigned long long>(m_guard_unguarded), misses);
}

bool BufferCache::RecordPredictionCheck(const CommandRecorder& command, std::span<const GuardWord> words,
                                        vk::Buffer& predicate, uint64_t& offset) {
	constexpr uint32_t Slots = 4096;
	if (words.empty() || words.size() > 256) return false;
	const auto device = m_graphics.device;
	if (!m_guard_pipeline) {
		m_guard_predicates = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
		    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eConditionalRenderingEXT |
		        vk::BufferUsageFlagBits::eShaderDeviceAddress,
		    uint64_t {Slots} * sizeof(uint32_t));
		m_guard_misses = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress |
		        vk::BufferUsageFlagBits::eTransferDst,
		    256);
		std::memset(m_guard_misses->Mapped().data(), 0, 256);
		m_guard_misses->Flush(0, 256);
		const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, 32};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(device.createPipelineLayout(&layout_info, nullptr, &m_guard_layout),
		                     "create prediction guard pipeline layout");
		const auto                        module = CompileSPV(PREDICTION_GUARD_SPV, device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = m_guard_layout;
		const auto result    = device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_guard_pipeline);
		device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create prediction guard pipeline");
		SetVulkanObjectNameF(device, m_guard_pipeline, "Kyty.PredictionGuard");
	}
	if (m_guard_predicates->DeviceAddressOrZero() == 0 || m_guard_misses->DeviceAddressOrZero() == 0) return false;
	const auto checks = TableUpload(words.data(), words.size_bytes());
	const auto slot   = m_guard_slot;
	m_guard_slot      = (m_guard_slot + 1) % Slots;
	struct Push {
		uint64_t checks;
		uint64_t predicate;
		uint64_t misses;
		uint32_t count;
		uint32_t pad;
	} push {checks, m_guard_predicates->DeviceAddressOrZero() + uint64_t {slot} * sizeof(uint32_t),
	        m_guard_misses->DeviceAddressOrZero(), static_cast<uint32_t>(words.size()), 0};
	static_assert(sizeof(Push) == 32);
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eComputeShader, {}, 1,
	                        &before, 0, nullptr, 0, nullptr);
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_guard_pipeline);
	command.pushConstants(m_guard_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eConditionalRenderingReadEXT;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                        vk::PipelineStageFlagBits::eConditionalRenderingEXT, {}, 1, &after, 0, nullptr, 0, nullptr);
	predicate = m_guard_predicates->Handle();
	offset    = uint64_t {slot} * sizeof(uint32_t);
	return true;
}

struct BufferCache::UploadBatch {
	BufferCache& cache;
	explicit UploadBatch(BufferCache& owner): cache(owner) {
		cache.m_upload_batching   = true;
		cache.m_upload_batch_tick = cache.m_scheduler.CurrentTick();
	}
	~UploadBatch() { cache.FlushUploadBatch(); }
	UploadBatch(const UploadBatch&)            = delete;
	UploadBatch& operator=(const UploadBatch&) = delete;
};

void BufferCache::SynchronizeBuffersInSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	const UploadBatch batch {*this};
	m_sync_spans.assign(spans.begin(), spans.end());
	std::ranges::sort(m_sync_spans);
	size_t merged = 0;
	for (const auto& span: m_sync_spans) {
		if (merged != 0 && span.first <= m_sync_spans[merged - 1].second) {
			m_sync_spans[merged - 1].second = std::max(m_sync_spans[merged - 1].second, span.second);
		} else {
			m_sync_spans[merged++] = span;
		}
	}
	m_sync_spans.resize(merged);
	m_span_buffers.clear();
	m_span_ranges.clear();
	RegionBits dirty;
	uint64_t   dirty_region = UINT64_MAX;
	bool       region_dirty = false;
	for (const auto& [first, last]: m_sync_spans) {
		for (auto at = first; at < last;) {
			const auto index = at / TRACKER_REGION_SIZE;
			const auto base  = index * TRACKER_REGION_SIZE;
			const auto end   = std::min(last, base + TRACKER_REGION_SIZE);
			if (index != dirty_region) {
				dirty_region = index;
				region_dirty = m_memory_tracker.CopyRegionCpuDirty(index, dirty);
			}
			const auto end_page = (end - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE;
			for (auto page = (at - base) / TRACKER_PAGE_SIZE; region_dirty && page < end_page;) {
				const auto [run, after] = dirty.FirstRangeFrom(page);
				if (run >= end_page) {
					break;
				}
				const auto begin  = std::max(base + run * TRACKER_PAGE_SIZE, at);
				const auto finish = std::min(base + std::min<uint64_t>(after, end_page) * TRACKER_PAGE_SIZE, end);
				CollectSpanBuffers(begin, finish - begin, m_span_buffers, m_span_ranges);
				page = after;
			}
			at = end;
		}
	}
	if (!m_span_buffers.empty()) {
		SynchronizeBuffers(m_span_buffers, m_span_ranges);
	}
}

void BufferCache::GrowRegionTables(uint64_t region) {
	if (region < m_region_buffer_count.size()) {
		return;
	}
	const auto words = region / 64 + 1;
	m_region_buffer_count.resize(words * 64, 0);
	m_synced_region_epochs.resize(words * 64, 0);
	m_buffer_region_bits.resize(words, 0);
	m_forced_region_bits.resize(words, 0);
	m_region_forces.resize(words * 64, 0);
}

void BufferCache::NoteBufferRegions(const Buffer& buffer, bool insert) {
	const auto first = buffer.CpuAddress() / TRACKER_REGION_SIZE;
	const auto last  = (buffer.CpuAddress() + buffer.Size() - 1) / TRACKER_REGION_SIZE;
	GrowRegionTables(last);
	for (auto index = first; index <= last; index++) {
		const auto bit = uint64_t {1} << (index % 64);
		if (insert) {
			m_region_buffer_count[index]++;
			m_buffer_region_bits[index / 64] |= bit;
			m_forced_region_bits[index / 64] |= bit;
			m_region_forces[index]++;
		} else {
			EXIT_IF(m_region_buffer_count[index] == 0);
			if (--m_region_buffer_count[index] == 0) {
				m_buffer_region_bits[index / 64] &= ~bit;
			}
		}
	}
}

void BufferCache::ForceSynchronization(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_buffer_region_bits.empty()) {
		return;
	}
	const auto first = vaddr / TRACKER_REGION_SIZE;
	const auto last  = std::min<uint64_t>((vaddr + size - 1) / TRACKER_REGION_SIZE, m_region_buffer_count.size() - 1);
	for (auto index = first; index <= last; index++) {
		m_forced_region_bits[index / 64] |= uint64_t {1} << (index % 64);
		m_region_forces[index]++;
	}
}

void BufferCache::AddToSet(RangeSet& set, SetRegions& state, uint64_t address, uint64_t size) {
	const bool covered = state.version == set.Version();
	if (!set.Add(address, size)) {
		return;
	}
	const auto end = address + size;
	for (auto index = address / TRACKER_REGION_SIZE; index <= (end - 1) / TRACKER_REGION_SIZE; index++) {
		if (index < state.regions.size()) {
			state.regions[index] = {};
		}
	}
	if (!covered) {
		return;
	}
	for (auto at = address; at < end;) {
		const auto index    = at / TRACKER_REGION_SIZE;
		const auto base     = index * TRACKER_REGION_SIZE;
		const auto stop     = std::min(end, base + TRACKER_REGION_SIZE);
		const auto found    = std::ranges::lower_bound(state.covered, index);
		const auto position = static_cast<size_t>(found - state.covered.begin());
		if (found == state.covered.end()) {
			state.covered.push_back(index);
			state.covered_pages.emplace_back();
		} else if (*found != index) {
			return;
		}
		state.covered_pages[position].SetRange((at - base) / TRACKER_PAGE_SIZE,
		                                       (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
		at = stop;
	}
	state.version = set.Version();
}

void BufferCache::SynchronizeBuffersInSet(const RangeSet& set, SetRegions& state) {
	const UploadBatch batch {*this};
	const auto sync = ++m_device_syncs;
	m_device_sync_pass = sync;
	struct EndPass {
		BufferCache& cache;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages() || cache.m_kept_pages;
		}
	} end_pass {*this};
	auto& regions = state.regions;
	if (regions.size() < m_region_buffer_count.size()) {
		regions.resize(m_region_buffer_count.size());
	}
	if (state.version != set.Version()) {
		state.version = set.Version();
		state.covered.clear();
		state.covered_pages.clear();
		set.ForEach([&](uint64_t begin, uint64_t end) {
			for (auto at = begin; at < end;) {
				const auto index = at / TRACKER_REGION_SIZE;
				const auto base  = index * TRACKER_REGION_SIZE;
				const auto stop  = std::min(end, base + TRACKER_REGION_SIZE);
				if (state.covered.empty() || state.covered.back() != index) {
					state.covered.push_back(index);
					state.covered_pages.emplace_back();
				}
				state.covered_pages.back().SetRange((at - base) / TRACKER_PAGE_SIZE,
				                                    (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
				at = stop;
			}
		});
	}
	m_set_visits.clear();
	size_t covered = 0;
	for (size_t word = 0; word < m_buffer_region_bits.size(); word++) {
		for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
			const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
			while (covered < state.covered.size() && state.covered[covered] < index) {
				covered++;
			}
			if (covered != state.covered.size() && state.covered[covered] == index) {
				m_set_visits.emplace_back(index, covered);
			}
		}
	}
	const auto visit = [&](const std::pair<uint64_t, size_t>& region, SetChunk& chunk) {
		const auto index = region.first;
		const auto epoch  = m_memory_tracker.RegionCpuDirtyEpoch(index);
		const auto forces = m_region_forces[index] + 1;
		auto&      synced = regions[index];
		const auto kept   = m_memory_tracker.RegionKeptSync(index);
		if (synced.second == forces && (epoch == 0 || synced.first == epoch) &&
		    (kept == 0 || kept < state.pass)) {
			return;
		}
		RegionBits dirty;
		if (m_memory_tracker.CopyRegionCpuDirty(index, dirty)) {
			dirty &= state.covered_pages[region.second];
			const auto base = index * TRACKER_REGION_SIZE;
			for (size_t page = 0; page < TRACKER_REGION_PAGES;) {
				const auto [first, after] = dirty.FirstRangeFrom(page);
				if (first >= TRACKER_REGION_PAGES) {
					break;
				}
				set.ForEachInRange(base + first * TRACKER_PAGE_SIZE, (after - first) * TRACKER_PAGE_SIZE,
				                   [&](uint64_t start, uint64_t end) {
					                   CollectSpanBuffers(start, end - start, chunk.buffers, chunk.ranges);
				                   });
				page = after;
			}
		}
		synced = {epoch, forces};
	};
	constexpr uint32_t Grain  = 8;
	const auto         count  = static_cast<uint32_t>(m_set_visits.size());
	const auto         chunks = (count + Grain - 1) / Grain;
	if (m_set_chunks.size() < chunks) {
		m_set_chunks.resize(chunks);
	}
	GetExecHelpers().ParallelFor(count, Grain, [&](uint32_t begin, uint32_t end) {
		auto& chunk = m_set_chunks[begin / Grain];
		chunk.buffers.clear();
		chunk.ranges.clear();
		for (auto visited = begin; visited < end; visited++) {
			visit(m_set_visits[visited], chunk);
		}
	});
	m_span_buffers.clear();
	m_span_ranges.clear();
	for (uint32_t chunk = 0; chunk < chunks; chunk++) {
		const auto& collected = m_set_chunks[chunk];
		m_span_buffers.insert(m_span_buffers.end(), collected.buffers.begin(), collected.buffers.end());
		m_span_ranges.insert(m_span_ranges.end(), collected.ranges.begin(), collected.ranges.end());
	}
	if (!m_span_buffers.empty()) {
		SynchronizeBuffers(m_span_buffers, m_span_ranges);
	}
	state.pass = sync;
}


void BufferCache::SynchronizeBuffersInRanges(const RangeSet& ranges, bool all) {
	const UploadBatch batch {*this};
	if (const auto* stale = std::exchange(BdaSubmissionSync::stale_only, nullptr); stale != nullptr) {
		for (const auto& [vaddr, size]: *stale) {
			auto       begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			while (begin < end) {
				const auto stop = std::min(end, Common::AlignDown(begin, TRACKER_REGION_SIZE) + TRACKER_REGION_SIZE);
				ranges.ForEachInRange(begin, stop - begin,
				                      [this](uint64_t start, uint64_t finish) { SynchronizeBuffersInRange(start, finish - start); });
				begin = stop;
			}
		}
		return;
	}
	const auto sync    = ++m_device_syncs;
	m_device_sync_pass = sync;
	(void)m_memory_tracker.TakeKeptPages();
	struct EndPass {
		BufferCache& cache;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages();
		}
	} end_pass {*this};
	m_sync_regions.clear();
	for (size_t word = 0; word < m_buffer_region_bits.size(); word++) {
		const auto forced = m_forced_region_bits[word];
		m_forced_region_bits[word] = 0;
		for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
			const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
			const auto epoch = m_memory_tracker.RegionCpuDirtyEpoch(index);
			const auto kept = m_memory_tracker.RegionKeptSync(index);
			if (!all && (forced & (uint64_t {1} << (index % 64))) == 0 &&
			    (epoch == 0 || m_synced_region_epochs[index] == epoch) &&
			    (kept == 0 || kept < m_device_full_pass)) {
				continue;
			}
			m_sync_regions.emplace_back(index, epoch);
		}
	}
	const auto census_start = Common::FrameCensus::Enabled() ? SteadyNs() : 0;
	if (ParallelBdaSyncEnabled() && m_sync_regions.size() > 1) {
		static const bool reuse_dirty_runs = [] {
			const char* value = std::getenv("KYTY_REUSE_UPLOAD_DIRTY_RUNS");
			return value != nullptr && std::strcmp(value, "1") == 0;
		}();
		auto*       host_copies = m_scheduler.HostCopies();
		auto*       protections = ProtectionLane::find(host_copies);
		const auto  ring        = m_staging_buffer.Mapped();
		const bool  hand_over   = host_copies != nullptr && m_staging_buffer.IsCoherent() && GuestGpu::IsGpuThread();
		const bool  can_defer   = hand_over && MemoryTracker::AsyncReprotect();
		const bool  hide_shared = MemoryTracker::HideShared();
		const bool  queue_pieces = QueuePiecesEnabled();
		const uint64_t lifetime  = buffer_index_lifetime.load(std::memory_order_acquire);

		constexpr uint32_t Grain  = 4;
		const auto         count  = static_cast<uint32_t>(m_sync_regions.size());
		const auto         chunks = (count + Grain - 1) / Grain;
		if (m_parallel_sync_chunks.size() < chunks) {
			m_parallel_sync_chunks.resize(chunks);
		}
		GetExecHelpers().ParallelFor(count, Grain, [&](uint32_t begin, uint32_t end) {
			auto& chunk = m_parallel_sync_chunks[begin / Grain];
			chunk.deferred_protects.clear();
			chunk.uploads.clear();
			chunk.backed_pieces.clear();
			chunk.skipped_syncs    = 0;
			chunk.pass_ranges      = 0;
			chunk.pass_range_bytes = 0;
			chunk.pass_spans       = 0;
			chunk.pass_span_bytes  = 0;
			chunk.pass_buffers     = 0;
			chunk.kept             = false;

			thread_local RegionBufferIndex<BufferId>                      buf_index;
			thread_local std::vector<std::pair<uint64_t, uint64_t>>       local_mapped;
			thread_local std::vector<Buffer*>                             reg_buffers;
			thread_local std::vector<std::pair<uint64_t, uint64_t>>       reg_offsets;
			thread_local std::vector<PageManager::DeferredRange>          local_ranges;
			thread_local std::vector<std::pair<const uint8_t*, uint64_t>> tmp_pieces;

			for (uint32_t i = begin; i < end; ++i) {
				const auto [index, epoch] = m_sync_regions[i];
				const uint64_t region_base = index * TRACKER_REGION_SIZE;
				const uint64_t region_end  = region_base + TRACKER_REGION_SIZE;
				auto*          manager     = m_memory_tracker.GetOrCreateRegionForSync(index);
				if (!manager->HasCpuDirty()) {
					continue;
				}
				local_mapped.clear();
				ranges.ForEachInRange(region_base, TRACKER_REGION_SIZE, [&](uint64_t start, uint64_t finish) {
					local_mapped.emplace_back(start, finish);
					chunk.pass_ranges++;
					chunk.pass_range_bytes += finish - start;
				});
				if (local_mapped.empty()) {
					continue;
				}
				const size_t uploads_before = chunk.uploads.size();
				{
					std::scoped_lock lock(manager->lock);
					if (!manager->HasCpuDirty()) {
						continue;
					}
					reg_buffers.clear();
					reg_offsets.clear();
					const auto populate = [&](const auto& add) {
						auto it = m_buffers.upper_bound(region_base);
						if (it != m_buffers.begin()) {
							--it;
						}
						for (; it != m_buffers.end() && it->first < region_end; ++it) {
							const auto& buffer = m_slot_buffers[it->second];
							add(buffer.CpuAddress(), buffer.CpuAddress() + buffer.Size(), it->second);
						}
					};
					const auto collect_dirty = [&](uint64_t addr, uint64_t bytes) {
						chunk.pass_spans++;
						chunk.pass_span_bytes += bytes;
						buf_index.Visit(this, lifetime, index, RegionRegistrationEpoch(addr), addr, addr + bytes, populate,
						                [&](BufferId id, uint64_t first, uint64_t length) {
							                auto& buf = m_slot_buffers[id];
							                if (buf.IsHostMemory()) {
								                chunk.skipped_syncs++;
								                return;
							                }
							                chunk.pass_buffers++;
							                reg_buffers.push_back(&buf);
							                reg_offsets.emplace_back(first - region_base, length);
						                });
					};
					for (const auto& [r_start, r_end]: local_mapped) {
						if (hide_shared) {
							manager->ForEachCpuDirtyUnshared(r_start - region_base, r_end - r_start, collect_dirty);
						} else {
							manager->ForEachModifiedRange<DirtySource::Cpu, false>(r_start - region_base, r_end - r_start,
							                                                       collect_dirty);
						}
					}
					if (!reg_offsets.empty()) {
						local_ranges.clear();
						if (can_defer) {
							PageManager::SetDeferredWriteProtectSink(&local_ranges);
						}
						const auto emit = [&](size_t piece_idx, uint64_t address, uint64_t bytes) noexcept {
							auto* buf = reg_buffers[piece_idx];
							chunk.uploads.push_back({buf, address, buf->Offset(address), bytes, nullptr, 0, 0});
						};
						// Visit only intersects a dirty run with a buffer. Both enumeration
						// and consumption are under this same manager lock.
						const bool region_kept = reuse_dirty_runs
						    ? manager->ConsumeCpuDirtyRangesKeepingBusy<true>(reg_offsets, sync, emit)
						    : manager->ConsumeCpuDirtyRangesKeepingBusy(reg_offsets, sync, emit);
						if (can_defer) {
							PageManager::SetDeferredWriteProtectSink(nullptr);
							for (const auto& r: local_ranges) {
								if (!chunk.deferred_protects.empty() &&
								    chunk.deferred_protects.back().manager == manager &&
								    chunk.deferred_protects.back().address + chunk.deferred_protects.back().size == r.address) {
									chunk.deferred_protects.back().size += r.size;
								} else {
									manager->BeginDeferredProtection();
									chunk.deferred_protects.push_back({manager, r.address, r.size});
								}
							}
						}
						chunk.kept |= region_kept;
					}
				}
				if (hand_over) {
					for (size_t u = uploads_before; u < chunk.uploads.size(); ++u) {
						auto& item = chunk.uploads[u];
						item.backing = LibKernel::Memory::FindBackingPointer(item.address, item.size);
						if (item.backing == nullptr && queue_pieces &&
						    LibKernel::Memory::TryGetBackingPieces(item.address, item.size, tmp_pieces)) {
							item.piece_start = static_cast<uint32_t>(chunk.backed_pieces.size());
							item.piece_count = static_cast<uint32_t>(tmp_pieces.size());
							chunk.backed_pieces.insert(chunk.backed_pieces.end(), tmp_pieces.begin(), tmp_pieces.end());
						}
					}
				}
			}
		});

		bool     any_kept           = false;
		bool     any_protects       = false;
		uint64_t total_uploads      = 0;
		uint64_t total_upload_bytes = 0;
		for (const auto& [index, epoch]: m_sync_regions) {
			m_synced_region_epochs[index] = epoch;
		}
		for (uint32_t c = 0; c < chunks; ++c) {
			const auto& chunk = m_parallel_sync_chunks[c];
			m_alias_stats.skipped_syncs += chunk.skipped_syncs;
			t_pass_ranges      += chunk.pass_ranges;
			t_pass_range_bytes += chunk.pass_range_bytes;
			t_pass_spans       += chunk.pass_spans;
			t_pass_span_bytes  += chunk.pass_span_bytes;
			t_pass_buffers     += chunk.pass_buffers;
			any_kept           |= chunk.kept;
			any_protects       |= !chunk.deferred_protects.empty();
			total_uploads      += chunk.uploads.size();
		}
		if (any_kept) {
			m_memory_tracker.MarkKeptPages();
		}

		uint32_t published_chunks = 0;
		const auto publish_chunk = [&](uint32_t up_to_chunk) {
			if (!hand_over) {
				if (protections && m_protect_jobs != 0) {
					protections->WaitAll();
					m_protect_jobs = 0;
				}
				while (published_chunks <= up_to_chunk && published_chunks < chunks) {
					for (const auto& item: m_parallel_sync_chunks[published_chunks].deferred_protects) {
						item.manager->ApplyDeferredProtection(item.address, item.size);
					}
					++published_chunks;
				}
				return;
			}
			const auto apply_protect = [](void* mgr, uint64_t address, uint64_t size) {
				static_cast<RegionManager*>(mgr)->ApplyDeferredProtection(address, size);
			};
			bool pushed = false;
			while (published_chunks <= up_to_chunk && published_chunks < chunks) {
				for (const auto& item: m_parallel_sync_chunks[published_chunks].deferred_protects) {
					if (protections) {
						protections->Queue(item.address, apply_protect, item.manager, item.address, item.size);
					} else {
						host_copies->Call(apply_protect, item.manager, item.address, item.size);
					}
					pushed = true;
				}
				++published_chunks;
			}
			if (pushed) {
				m_protect_jobs = protections ? ProtectionLane::publish(*host_copies, *protections) : host_copies->Flush();
			}
		};

		if (total_uploads != 0) {
			constexpr uint64_t MaxStagingGroupBytes = 2ull * 1024 * 1024;
			const bool         census               = Common::FrameCensus::Enabled();
			uint32_t           cur_c                = 0;
			size_t             cur_u                = 0;
			auto               advance              = [&](uint32_t& c, size_t& u) {
				while (c < chunks && u >= m_parallel_sync_chunks[c].uploads.size()) {
					++c;
					u = 0;
				}
				return c < chunks;
			};
			while (advance(cur_c, cur_u)) {
				uint32_t end_c       = cur_c;
				size_t   end_u       = cur_u;
				uint64_t group_bytes = 0;
				while (advance(end_c, end_u)) {
					const auto& item = m_parallel_sync_chunks[end_c].uploads[end_u];
					if (group_bytes != 0 && group_bytes + item.size > MaxStagingGroupBytes) {
						break;
					}
					group_bytes += item.size;
					++end_u;
				}
				const auto [mapped, base_offset] = m_staging_buffer.Map(group_bytes, 16, false);
				if (mapped != nullptr) {
					const bool in_ring = hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size();
					uint64_t   rel_off = 0;
					for (uint32_t c = cur_c; c < end_c || (c == end_c && cur_u < end_u); ++c, cur_u = 0) {
						if (published_chunks <= c) {
							publish_chunk(c);
						}
						const auto&  chunk = m_parallel_sync_chunks[c];
						const size_t limit = (c == end_c) ? end_u : chunk.uploads.size();
						for (size_t u = cur_u; u < limit; ++u) {
							const auto& item = chunk.uploads[u];
							NoteUpload(item.address, item.size);
							if (census) {
								NoteChurnUpload(*item.buffer, item.size);
							}
							NoteAliasUpload(*item.buffer, item.size);
							if (in_ring && item.backing != nullptr) {
								host_copies->Copy(mapped + rel_off, item.backing, item.size);
							} else if (in_ring && item.piece_count != 0) {
								uint64_t piece_off = 0;
								for (uint32_t p = 0; p < item.piece_count; ++p) {
									const auto& piece = chunk.backed_pieces[item.piece_start + p];
									host_copies->Copy(mapped + rel_off + piece_off, piece.first, piece.second);
									piece_off += piece.second;
								}
							} else {
								if (m_protect_jobs != 0 && host_copies != nullptr) {
									if (protections) protections->WaitAll();
									else host_copies->WaitFor(m_protect_jobs);
									m_protect_jobs = 0;
								}
								if (host_copies != nullptr) {
									host_copies->WaitGuestWrites();
								}
								if (!LibKernel::Memory::CopySparseMemory(item.address, mapped + rel_off, item.size)) {
									EXIT("BufferCache: failed to read sparse guest buffer memory\n");
								}
							}
							if (!m_upload_batch_buffers.empty() &&
							    m_upload_batch_buffers.back().buffer == item.buffer->Handle()) {
								m_upload_batch_buffers.back().count++;
							} else {
								m_upload_batch_buffers.push_back(
								    {item.buffer->Handle(), item.buffer->BufferDeviceAddress(), 1u});
							}
							m_upload_batch_copies.push_back(
							    vk::BufferCopy {base_offset + rel_off, item.dst_offset, item.size});
							rel_off += item.size;
						}
					}
					m_staging_buffer.Commit();
				} else {
					publish_chunk(end_c);
					if (m_protect_jobs != 0 && host_copies != nullptr) {
						if (protections) protections->WaitAll();
						else host_copies->WaitFor(m_protect_jobs);
						m_protect_jobs = 0;
					}
					if (host_copies != nullptr) {
						host_copies->WaitGuestWrites();
					}
					for (uint32_t c = cur_c; c < end_c || (c == end_c && cur_u < end_u); ++c, cur_u = 0) {
						const auto&  chunk = m_parallel_sync_chunks[c];
						const size_t limit = (c == end_c) ? end_u : chunk.uploads.size();
						for (size_t u = cur_u; u < limit; ++u) {
							const auto& item = chunk.uploads[u];
							NoteUpload(item.address, item.size);
							if (census) {
								NoteChurnUpload(*item.buffer, item.size);
							}
							NoteAliasUpload(*item.buffer, item.size);
							const auto source = UploadMemory(
							    m_graphics, m_scheduler, m_staging_buffer, item.size, 16,
							    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* dst, uint64_t) {
								    if (!LibKernel::Memory::CopySparseMemory(item.address, dst, item.size)) {
									    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
								    }
							    },
							    false);
							const vk::BufferCopy copy {source.second, item.dst_offset, item.size};
							RecordBufferUpload(*item.buffer, {&copy, 1}, source.first->Handle());
						}
					}
				}
				total_upload_bytes += group_bytes;
				cur_c = end_c;
				cur_u = end_u;
			}
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_upload_bytes);
			g_write_block_stats.uploaded.fetch_add(total_upload_bytes, std::memory_order_relaxed);
			t_pass_upload_bytes += total_upload_bytes;
			t_pass_uploads      += total_uploads;
			if (reuse_dirty_runs) {
				static thread_local uint64_t pieces = 0, bytes = 0;
				const auto previous = pieces;
				pieces += total_uploads;
				bytes += total_upload_bytes;
				if (previous == 0 || (previous >> 16) != (pieces >> 16)) {
					std::fprintf(stderr, "[upload-dirty-runs] pieces=%" PRIu64 " upload_bytes=%" PRIu64 "\n", pieces, bytes);
				}
			}
			if (hand_over) {
				(void)host_copies->Flush();
			}
		}
		if (any_protects && published_chunks < chunks) {
			publish_chunk(chunks - 1);
		}
	} else {
		for (const auto& [index, epoch]: m_sync_regions) {
			ranges.ForEachInRange(index * TRACKER_REGION_SIZE, TRACKER_REGION_SIZE,
			                      [this](uint64_t start, uint64_t end) {
				                      SynchronizeBuffersInRange(start, end - start);
			                      });
			m_synced_region_epochs[index] = epoch;
		}
	}
	m_device_full_pass = sync;
	if (Common::FrameCensus::Enabled()) {
		static uint64_t passes = 0, regions = 0, ns = 0;
		++passes;
		regions += m_sync_regions.size();
		ns += static_cast<uint64_t>(SteadyNs() - census_start);
		if (passes == 400) {
			std::fprintf(stderr,
			             "[full-pass] per pass: %.1f dirty regions of %llu MiB each, %.1f mapped ranges (%.1f MiB), "
			             "%.1f dirty spans (%.1f KiB), %.1f buffers synchronized, %.1f uploads (%.1f KiB), %.3f ms\n",
			             static_cast<double>(regions) / 400.0,
			             static_cast<unsigned long long>(TRACKER_REGION_SIZE >> 20u),
			             static_cast<double>(t_pass_ranges) / 400.0,
			             static_cast<double>(t_pass_range_bytes) / 400.0 / 1048576.0,
			             static_cast<double>(t_pass_spans) / 400.0, static_cast<double>(t_pass_span_bytes) / 400.0 / 1024.0,
			             static_cast<double>(t_pass_buffers) / 400.0, static_cast<double>(t_pass_uploads) / 400.0,
			             static_cast<double>(t_pass_upload_bytes) / 400.0 / 1024.0, static_cast<double>(ns) / 400.0 / 1e6);
			passes = regions = ns = 0;
			t_pass_spans = t_pass_span_bytes = t_pass_buffers = t_pass_ranges = t_pass_range_bytes = 0;
			t_pass_upload_bytes = t_pass_uploads = 0;
		}
	}
}

void BufferCache::SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size) {
	// KYTY_SYNC_GAP_PAGES=n: clean pages a dirty span may bridge (default 32).
	static const uint64_t MaxGap = [] {
		const char* value = std::getenv("KYTY_SYNC_GAP_PAGES");
		return (value != nullptr ? std::strtoull(value, nullptr, 10) : 32ull) * TRACKER_PAGE_SIZE;
	}();
	++t_pass_ranges;
	t_pass_range_bytes += size;
	m_memory_tracker.ForEachCpuDirtySpan(vaddr, size, MaxGap, [&](uint64_t span, uint64_t bytes) {
		++t_pass_spans;
		t_pass_span_bytes += bytes;
		m_span_buffers.clear();
		m_span_ranges.clear();
		static const bool indexed=[] {
            const char* value=std::getenv("KYTY_SAROS_REGION_BUFFER_INDEX");
            return value && std::strcmp(value,"1")==0;
        }();
        if (indexed && GuestRange{span,bytes}.Valid() &&
            span/TRACKER_REGION_SIZE==(span+bytes-1)/TRACKER_REGION_SIZE) {
            static thread_local RegionBufferIndex<BufferId> index;
            const auto region=span/TRACKER_REGION_SIZE;
            const auto region_begin=region*TRACKER_REGION_SIZE;
            const auto region_end=region_begin+TRACKER_REGION_SIZE;
            index.Visit(this,buffer_index_lifetime.load(std::memory_order_acquire),region,
                RegionRegistrationEpoch(span),span,span+bytes,
                [&](const auto& add) {
                    auto it=m_buffers.upper_bound(region_begin);
                    if (it!=m_buffers.begin()) --it;
                    for (;it!=m_buffers.end() && it->first<region_end;++it) {
                        const auto& buffer=m_slot_buffers[it->second];
                        add(buffer.CpuAddress(),buffer.CpuAddress()+buffer.Size(),it->second);
                    }
                },
                [&](BufferId id,uint64_t first,uint64_t length) {
                    m_span_buffers.push_back(&m_slot_buffers[id]);
                    m_span_ranges.emplace_back(first,length);
                });
            static thread_local uint64_t calls=0;
            if (std::has_single_bit(++calls)) {
                std::vector<Buffer*> expected;
                std::vector<std::pair<uint64_t,uint64_t>> ranges;
                CollectSpanBuffers(span,bytes,expected,ranges);
                EXIT_IF(expected!=m_span_buffers || ranges!=m_span_ranges);
                std::fprintf(stderr,"[saros-region-index] matched_calls=%" PRIu64 "\n",calls);
            }
        } else {
            CollectSpanBuffers(span,bytes,m_span_buffers,m_span_ranges);
        }
		if (m_alias_live != 0 && !m_span_buffers.empty()) {
			size_t kept = 0;
			for (size_t i = 0; i < m_span_buffers.size(); ++i) {
				if (m_span_buffers[i]->IsHostMemory()) {
					m_alias_stats.skipped_syncs++;
				} else {
					if (kept != i) {
						m_span_buffers[kept] = m_span_buffers[i];
						m_span_ranges[kept]  = m_span_ranges[i];
					}
					++kept;
				}
			}
			m_span_buffers.resize(kept);
			m_span_ranges.resize(kept);
		}
		t_pass_buffers += m_span_buffers.size();
		if (m_span_buffers.size() == 1) {
			(void)SynchronizeBuffer(*m_span_buffers[0], m_span_ranges[0].first,
			                        m_span_ranges[0].second, false, false);
		} else if (!m_span_buffers.empty()) {
			SynchronizeBuffers(m_span_buffers, m_span_ranges);
		}
	});
}

void BufferCache::CollectSpanBuffers(uint64_t span, uint64_t bytes, std::vector<Buffer*>& buffers,
                                     std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	static const bool direct_lookup = [] {
		const char* value = std::getenv("KYTY_SINGLE_BUFFER_SPANS");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	if (direct_lookup && bytes != 0) {
		if (const auto owner = RegisteredBuffer(span, bytes)) {
			auto& buffer = m_slot_buffers[owner];
			static thread_local uint64_t hits = 0;
			if (std::has_single_bit(++hits)) {
				// Cross-check against the ordered registration index at powers of two.
				const auto next = m_buffers.upper_bound(span);
				EXIT_IF(next == m_buffers.begin() || std::prev(next)->second != owner ||
				        (next != m_buffers.end() && next->first < span + bytes));
				std::fprintf(stderr, "[kyty-single-buffer-spans] verified_hit=%" PRIu64 "\n", hits);
			}
			buffers.push_back(&buffer);
			ranges.emplace_back(span, bytes);
			return;
		}
	}
	const auto end = span + bytes;
	auto       it  = m_buffers.upper_bound(span);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		auto&      buffer = m_slot_buffers[it->second];
		const auto start  = std::max(buffer.CpuAddress(), span);
		const auto finish = std::min(buffer.CpuAddress() + buffer.Size(), end);
		if (start < finish) {
			buffers.push_back(&buffer);
			ranges.emplace_back(start, finish - start);
		}
	}
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revisions: 2026-11-21, 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
