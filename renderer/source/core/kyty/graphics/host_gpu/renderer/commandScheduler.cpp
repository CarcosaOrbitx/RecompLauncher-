#include "common/frameCensus.h"
#include "graphics/host_gpu/renderer/protectionLane.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#if defined(ANYPS5_KYTY)
#include "graphics/guest_gpu/graphicsRun.h"
#endif

#include <algorithm>
#include <array>
#include <deque>
#include <vector>
#include <chrono>
#include <limits>
#include <optional>
#include <tuple>

#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sarosTickFeed.h"
#include "graphics/host_gpu/renderer/sarosGpuTrail.h"
#include <cstdlib>
#include <cstdio>
#include <string_view>
#endif

namespace Libs::Graphics {

#if defined(ANYPS5_KYTY)
static bool SubmitCensusEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SUBMIT_CENSUS");
		return value && std::string_view(value) == "1";
	}();
	return enabled;
}
#endif

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

// KYTY_GPU_BUSY=1: a timestamp at the top of every recorded command buffer and one at its bottom; the union of
// those intervals is the time the GPU had work, printed as [gpu-busy] per frame every 600 frames.
namespace {
struct GpuBusyCensus {
	static bool Enabled() {
		static const bool enabled = [] {
			const char* value = std::getenv("KYTY_GPU_BUSY");
			return value != nullptr && value[0] == '1';
		}();
		return enabled;
	}
	static constexpr uint32_t Pairs = 4096;
	struct Pending {
		uint32_t slot      = 0;
		uint64_t tick      = 0;
		uint64_t submit_ns = 0;
	};
	vk::Device                                  device = nullptr;
	vk::QueryPool                               pool   = nullptr;
	double                                      period = 1.0;
	uint32_t                                    next   = 0;
	uint32_t                                    open   = UINT32_MAX;
	std::vector<bool>                           used;
	std::deque<Pending>                         pending;
	std::vector<std::pair<uint64_t, uint64_t>>  intervals;
	int                                         window_frame = -1;
	uint64_t                                    buffers      = 0;

	uint32_t Begin(GraphicContext& graphics, vk::CommandBuffer buffer) {
		if (pool == nullptr) {
			device = graphics.device;
			vk::QueryPoolCreateInfo info {};
			info.queryType  = vk::QueryType::eTimestamp;
			info.queryCount = Pairs * 2;
			if (device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess) return UINT32_MAX;
			period = graphics.physical_device_properties.limits.timestampPeriod;
			used.assign(Pairs, false);
		}
		const uint32_t slot = next;
		if (used[slot]) return open = UINT32_MAX;
		next       = (next + 1) % Pairs;
		used[slot] = true;
		buffer.resetQueryPool(pool, slot * 2, 2);
		buffer.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, pool, slot * 2);
		return open = slot;
	}
	uint32_t End(vk::CommandBuffer buffer) {
		if (open != UINT32_MAX) buffer.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, open * 2 + 1);
		const auto slot = open;
		open            = UINT32_MAX;
		return slot;
	}
	void Submitted(uint32_t slot, uint64_t tick) {
		if (slot != UINT32_MAX) pending.push_back({slot, tick, Common::FrameCensus::Now()});
	}
	template <typename IsFree>
	void Collect(IsFree&& is_free, int frame) {
		while (!pending.empty() && is_free(pending.front().tick)) {
			const auto slot      = pending.front().slot;
			const auto submit_ns = pending.front().submit_ns;
			const auto tick      = pending.front().tick;
			pending.pop_front();
			std::array<uint64_t, 2> stamps {};
			if (device.getQueryPoolResults(pool, slot * 2, 2, sizeof(stamps), stamps.data(), sizeof(uint64_t),
			                               vk::QueryResultFlagBits::e64) == vk::Result::eSuccess &&
			    stamps[1] >= stamps[0]) {
				intervals.emplace_back(stamps[0], stamps[1]);
				++buffers;
				Common::FrameCensus::TraceGpu(submit_ns, static_cast<uint64_t>(static_cast<double>(stamps[0]) * period),
				                              static_cast<uint64_t>(static_cast<double>(stamps[1]) * period), tick);
			}
			used[slot] = false;
		}
		if (window_frame < 0) window_frame = frame;
		if (frame - window_frame < 600 || intervals.empty()) return;
		std::sort(intervals.begin(), intervals.end());
		uint64_t busy = 0, begin = intervals.front().first, end = intervals.front().second;
		for (const auto& [b, e]: intervals) {
			if (b > end) {
				busy += end - begin;
				begin = b;
			}
			end = std::max(end, e);
		}
		busy += end - begin;
		const double frames = static_cast<double>(frame - window_frame);
		const double span   = static_cast<double>(intervals.back().second - intervals.front().first) * period;
		const double busy_ns = static_cast<double>(busy) * period;
		std::fprintf(stderr, "[gpu-busy] frames %d-%d: GPU had work %.2f ms/frame of %.2f ms/frame (%.1f%%), %.1f buffers/frame\n",
		             window_frame, frame, busy_ns / frames / 1e6, span / frames / 1e6, 100.0 * busy_ns / span,
		             static_cast<double>(buffers) / frames);
		intervals.clear();
		buffers      = 0;
		window_frame = frame;
	}
};
thread_local GpuBusyCensus t_gpu_busy;

// KYTY_BATCH_SUBMITS=n: while the GPU already has KYTY_BATCH_DEPTH (default 2) submissions with work in flight,
// the recorder holds finished command buffers (up to n) and hands them over in one VkSubmitInfo when the older
// submission completes, when a thread waits for a held tick (MasterSemaphore::Want), when a flip is pending or
// when a submission carries its own semaphores.  Every vkQueueSubmit costs the GPU an idle gap on this platform
// (~16 us, often 150 us or more with the game running); command buffers in one VkSubmitInfo follow each other
// within ~1.5 us (fps120\probes\submitgap).
uint32_t BatchMax() {
	static const uint32_t max = [] {
		const char* value = std::getenv("KYTY_BATCH_SUBMITS");
		const auto  n     = value != nullptr ? std::strtoul(value, nullptr, 10) : 0ul;
		return static_cast<uint32_t>(std::min<unsigned long>(n, 64));
	}();
	return max;
}
size_t BatchDepth() {
	static const size_t depth = [] {
		const char* value = std::getenv("KYTY_BATCH_DEPTH");
		const auto  n     = value != nullptr ? std::strtoul(value, nullptr, 10) : 2ul;
		return static_cast<size_t>(std::clamp<unsigned long>(n, 1, 8));
	}();
	return depth;
}
// Frame trace of the submission path (diagnostics, see common/frameCensus.h): 21 tick ended by the execution side
// (value: tick; followed by 29: caller file hash << 24 | line), 22 tick replayed and closed by the recorder, 23 held
// ticks handed to the queue (value: last tick; followed by 26: reason << 8 | tick count), 24 host-copy wait done,
// 25 vkQueueSubmit returned, 27 recorder parked on its condition variable, 28 recorder woke (1 signalled, 0 timeout).
// Reasons: 1 batch full, 2 flip, 3 want, 4 fewer than KYTY_BATCH_DEPTH in flight, 5 semaphores, 6 stop or empty.
thread_local uint32_t t_held_reason = 0;
uint32_t TraceCallerHash(const char* file) {
	const char* base = file;
	for (const char* c = file; *c != 0; ++c) {
		if (*c == '/' || *c == 0x5c) base = c + 1;
	}
	uint32_t hash = 2166136261u;
	for (const char* c = base; *c != 0; ++c) hash = (hash ^ static_cast<uint8_t>(*c)) * 16777619u;
	return hash & 0xffu;
}
// KYTY_STREAM_REPLAY=n (default 0, off): at the start of each draw or dispatch, the execution thread hands the
// commands recorded so far to the recorder when the recorder has nothing queued and they fill n bytes or more. The
// recorder replays them into the open command buffer while the tick is still being recorded, so a tick end leaves
// only a short tail to replay before vkQueueSubmit. Measured on the 1440p routes with n=4096 (2026-12-03): the
// replay after a tick end fell from 79 to 22 us at the median, frame rate unchanged (88.5/81.4 off, 88.2/81.4 on).
size_t StreamReplayBytes() {
	static const size_t bytes = [] {
		const char* value = std::getenv("KYTY_STREAM_REPLAY");
		return static_cast<size_t>(value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull);
	}();
	return bytes;
}
bool RecordGpuWakeEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_RECORD_GPU_WAKE");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}
bool SkipEmptyFlushEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SKIP_EMPTY_FLUSH");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}
} // namespace

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	return m_buffers[Acquire(m_master.CurrentTick())];
}

std::pair<vk::CommandBuffer, size_t> CommandScheduler::CommandPool::CommitDeferred() {
	const auto index = Acquire(std::numeric_limits<uint64_t>::max());
	return {m_buffers[index], index};
}

void CommandScheduler::CommandPool::Retire(size_t index, uint64_t tick) {
	EXIT_IF(index >= m_ticks.size() || m_ticks[index] != std::numeric_limits<uint64_t>::max());
	m_ticks[index] = tick;
}

size_t CommandScheduler::CommandPool::Acquire(uint64_t busy_until) {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick, busy_until](size_t begin,
	                                                  size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = busy_until;
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = busy_until;
	}

	m_hint = (*found + 1) % m_ticks.size();
	return *found;
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics,
                                   bool deferred_recording)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_command_pool(graphics, m_master), m_deferred(deferred_recording),
      m_stream(&m_chunk_queue), m_command(*this, deferred_recording ? &m_stream : nullptr),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }) {
	if (m_deferred) {
		bool publish_large_copies = false;
#if defined(ANYPS5_KYTY)
		const char* setting = std::getenv("KYTY_EAGER_HOST_COPIES");
		publish_large_copies = setting != nullptr && std::string_view(setting) == "1";
		const char* prefix = std::getenv("KYTY_READBACK_REPLAY_PREFIX");
		if (prefix && std::string_view(prefix) == "1") m_prefix_mode = PrefixMode::Publish;
		if (prefix && std::string_view(prefix) == "trace") m_prefix_mode = PrefixMode::Observe;
#endif
		m_host_copies = std::make_unique<HostCopyQueue>(
		    [] { Config::ConfigureGpuStageThread(Config::GpuStageThread::HostCopy); }, publish_large_copies);
		ProtectionLane::open(m_host_copies.get());
		m_chunk_queue.SetWakeHook(&CommandScheduler::NotifyRecorderStatic, this);
		m_master.SetWantHook(&CommandScheduler::NotifyRecorderStatic, this);
		// The watcher starts first: the recording thread reads m_watch_thread when it starts.
		if (BatchMax() != 0 && RecordGpuWakeEnabled()) {
			m_watch_thread = std::thread([this] { CompletionWatchThread(); });
		}
		m_recording_thread = std::jthread([this] { RecordingThread(); });
	}
}

void CommandScheduler::StopCompletionWatch() {
	if (!m_watch_thread.joinable()) return;
	{
		std::lock_guard lk(m_watch_mutex);
		m_watch_stop = true;
	}
	m_watch_cv.notify_one();
	m_watch_thread.join();
}

void CommandScheduler::WatchCompletion(uint64_t tick) noexcept {
	bool raised = false;
	{
		std::lock_guard lk(m_watch_mutex);
		if (tick > m_watch_target) {
			m_watch_target = tick;
			raised         = true;
		}
	}
	if (raised) m_watch_cv.notify_one();
}

// Waits on the GPU timeline for the batch the recorder is holding finished command buffers behind, then wakes the
// recorder. Every target is a tick that was already handed to vkQueueSubmit, so each wait ends.
void CommandScheduler::CompletionWatchThread() {
	KYTY_PROFILER_THREAD("Thread_GpuRecordWake");
	// Blocked nearly all the time; its wake is what sends held command buffers to the GPU.
	Common::Thread::RaiseCurrentPriority();
	uint64_t done = 0;
	for (;;) {
		uint64_t target = 0;
		{
			std::unique_lock lk(m_watch_mutex);
			m_watch_cv.wait(lk, [&] { return m_watch_stop || m_watch_target > done; });
			if (m_watch_stop) return;
			target = m_watch_target;
		}
		// Its own timeline wait: MasterSemaphore's waits count as "CPU waiting on GPU" in the overlay.
		if (!m_master.IsFree(target)) {
			const auto            semaphore = m_master.Handle();
			vk::SemaphoreWaitInfo wait_info {};
			wait_info.semaphoreCount = 1;
			wait_info.pSemaphores    = &semaphore;
			wait_info.pValues        = &target;
			while (m_graphics.device.waitSemaphores(&wait_info, 1'000'000'000ull) == vk::Result::eTimeout) {
			}
			m_master.Refresh();
		}
		done = target;
		{
			std::lock_guard lk(m_record_wake_mutex);
			++m_record_wake_gen;
		}
		m_record_wake_cv.notify_one();
	}
}

void CommandScheduler::NotifyRecorder() noexcept {
	std::atomic_thread_fence(std::memory_order_seq_cst);
	if (!m_record_sleeping.load(std::memory_order_relaxed)) [[likely]] {
		return;
	}
	{
		std::lock_guard lk(m_record_wake_mutex);
		++m_record_wake_gen;
	}
	m_record_wake_cv.notify_one();
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
	StopCompletionWatch();
	ProtectionLane::close(m_host_copies.get());
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	if (m_recording_thread.joinable()) {
		m_chunk_queue.Stop();
		m_recording_thread.join();
	}
	StopCompletionWatch();
	m_chunk_queue.SetWakeHook(nullptr, nullptr);
	m_master.SetWantHook(nullptr, nullptr);
	PopPendingOperations();
	DrainPriorityOperations();
#if defined(ANYPS5_KYTY)
	DrainFlipCompletions();
	if (m_flip_thread.joinable()) {
		m_flip_thread.request_stop();
		m_flip_thread.join();
	}
#endif
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(const HW::Context& registers, const HW::UserConfig& user_config,
                             const HW::Shader& shaders) {
	if (!m_command.IsInvalid()) {
#if defined(ANYPS5_KYTY)
		// BindState is between guest operations. All entries and array copies of the
		// preceding recording calls are complete, even if native rendering is open.
		if (m_prefix_mode != PrefixMode::Off && GuestGpu::IsGpuThread() && m_stream.ReplayPrefixBytes()) {
			OfferReplayPrefix();
		} else if (m_deferred && StreamReplayBytes() != 0 && !InDeferredOperation() && GuestGpu::IsGpuThread()) {
			(void)m_stream.PublishIfIdle(StreamReplayBytes());
		}
#endif
		m_command.Bind(registers, user_config, shaders);
		return;
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);
	BeginNext();
}

bool CommandScheduler::WouldSkipEmptyFlush() const noexcept {
	return m_deferred && SkipEmptyFlushEnabled() && !m_command.IsInvalid() && !m_command.IsRendering() &&
	       !m_command.HasPendingShaderWrites() && m_stream.CommandCount() == m_last_submit_commands &&
	       m_pinned_tick.load(std::memory_order_acquire) < CurrentTick() &&
	       (m_host_copies == nullptr || m_host_copies->IsIdle());
}

void CommandScheduler::Flush(std::source_location caller) {
	SubmitInfo submit;
	Flush(submit, caller);
}

void CommandScheduler::Flush(SubmitInfo& submit, std::source_location caller) {
	if (submit.num_wait_semaphores == 0 && submit.num_signal_semaphores == 0 && WouldSkipEmptyFlush()) {
		if (m_submit_hook != nullptr) {
			m_submit_hook(m_submit_hook_data, m_command);
		}
		if (WouldSkipEmptyFlush()) {
			return;
		}
	}
	Submit(submit, caller);
	BeginNext();
}

void CommandScheduler::Finish(std::source_location caller) {
	CheckActive();
	if (!m_command.IsInvalid()) {
		Submit({}, caller);
	}
	{
		const Common::FrameCensus::Scope census(Common::FrameCensus::ExecGpuWait);
		m_master.Wait(CurrentTick() - 1);
	}
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick, std::source_location caller) {
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
#if defined(ANYPS5_KYTY)
		const bool measure = m_prefix_mode != PrefixMode::Off && GuestGpu::IsGpuThread() && !InDeferredOperation();
		const bool matched = measure && m_prefix.tick == tick;
		const bool early = matched && m_replayed_prefix_tick.load(std::memory_order_acquire) == tick;
		const bool download = measure &&
		    std::string_view(caller.function_name()).find("DownloadBufferMemory") != std::string_view::npos;
		const auto start = measure ? Common::FrameCensus::Now() : 0;
		if (download) m_observed_download_tick.store(tick, std::memory_order_release);
#endif
		const auto submitted_tick = Submit({}, caller);
		EXIT_IF(submitted_tick != tick);
		{
			const Common::FrameCensus::Scope census(Common::FrameCensus::ExecGpuWait);
			m_master.Wait(tick);
		}
#if defined(ANYPS5_KYTY)
		if (measure) {
			const auto end = Common::FrameCensus::Now();
			const auto ns = end - start;
			++m_prefix.waits;
			m_prefix.matched += matched;
			m_prefix.early += early;
			m_prefix.wait_ns += ns;
			if (download) {
				++m_prefix.download_waits;
				m_prefix.download_matched += matched;
				m_prefix.download_early += early;
				m_prefix.download_wait_ns += ns;
				const auto entered = m_download_driver_enter_ns.load(std::memory_order_acquire);
				if (entered > start && entered <= end) {
					++m_prefix.download_splits;
					m_prefix.before_driver_ns += entered - start;
					m_prefix.from_driver_ns += end - entered;
				}
			}
			if (m_prefix.waits == 1 || m_prefix.waits % 256 == 0) LogReplayPrefix(tick);
		}
#endif
		BeginNext();
	} else {
		const Common::FrameCensus::Scope census(Common::FrameCensus::ExecGpuWait);
		m_master.Wait(tick);
	}
}

#if defined(ANYPS5_KYTY)
void CommandScheduler::OfferReplayPrefix() {
	if (InDeferredOperation()) return;
	const auto tick = CurrentTick();
	if (m_prefix.tick == tick || m_flips_pending.load(std::memory_order_acquire) ||
	    m_master.Wanted() > SubmittedTick()) return;
	const auto bytes = m_stream.OfferReplayPrefix(tick, m_prefix_mode == PrefixMode::Publish);
	if (!bytes) return;
	m_prefix.tick = tick;
	m_prefix.bytes += bytes;
	if (++m_prefix.offers == 1 || m_prefix.offers % 1024 == 0) LogReplayPrefix(tick);
}

void CommandScheduler::LogReplayPrefix(uint64_t tick) const {
	std::fprintf(stderr, "[readback-replay-prefix] mode=%s t_ns=%" PRIu64 " tick=%" PRIu64
	             " offers=%" PRIu64 " bytes=%" PRIu64 " waits=%" PRIu64 " matched=%" PRIu64
	             " early=%" PRIu64 " wait_ns=%" PRIu64 " download_waits=%" PRIu64
	             " download_matched=%" PRIu64 " download_early=%" PRIu64 " download_wait_ns=%" PRIu64
	             " download_splits=%" PRIu64 " before_driver_ns=%" PRIu64 " from_driver_ns=%" PRIu64
	             " scheduler=%p\n",
	             m_prefix_mode == PrefixMode::Publish ? "publish" : "trace", Common::FrameCensus::Now(),
	             tick, m_prefix.offers, m_prefix.bytes, m_prefix.waits, m_prefix.matched, m_prefix.early,
	             m_prefix.wait_ns, m_prefix.download_waits, m_prefix.download_matched, m_prefix.download_early,
	             m_prefix.download_wait_ns, m_prefix.download_splits, m_prefix.before_driver_ns,
	             m_prefix.from_driver_ns, static_cast<const void*>(this));
}
#endif

void CommandScheduler::PopPendingOperations() {
	bool refreshed = false;
	if (const auto front = m_pending_front_tick.load(std::memory_order_acquire);
	    front == UINT64_MAX) {
		return;
	} else if (!m_master.IsFree(front)) {
		constexpr uint32_t RefreshInterval = 8;
		if (const auto skips = m_pending_skips.load(std::memory_order_relaxed) + 1;
		    skips < RefreshInterval) {
			m_pending_skips.store(skips, std::memory_order_relaxed);
			return;
		}
		m_pending_skips.store(0, std::memory_order_relaxed);
		m_master.Refresh();
		refreshed = true;
		if (!m_master.IsFree(front)) {
			return;
		}
	}
	for (;;) {
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (m_pending_operations.empty()) {
				return;
			}
			if (!m_master.IsFree(m_pending_operations.front().tick)) {
				if (refreshed) {
					return;
				}
				m_master.Refresh();
				refreshed = true;
				if (!m_master.IsFree(m_pending_operations.front().tick)) {
					return;
				}
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
			m_pending_front_tick.store(m_pending_operations.empty()
			                               ? UINT64_MAX
			                               : m_pending_operations.front().tick,
			                           std::memory_order_release);
		}
		WaitPriorityOperations(operation.tick);
		RunOperation(std::move(operation.callback));
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation, uint64_t address,
                                      uint64_t size) {
	QueueOperation(TrackGuestOperation(std::move(operation), address, size));
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                              uint64_t address, uint64_t size) {
	QueuePriorityOperation(TrackGuestOperation(std::move(operation), address, size));
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&&                     operation,
                                              const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	QueuePriorityOperation(TrackGuestOperation(std::move(operation), ranges));
}

#if defined(ANYPS5_KYTY)
void CommandScheduler::DeferPriorityOperationAfter(uint64_t tick, Common::UniqueFunction<void>&& operation,
                                                   uint64_t address, uint64_t size) {
	CheckActive();
	EXIT_IF(tick == 0 || tick > CurrentTick());
	auto tracked = TrackGuestOperation(std::move(operation), address, size);
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Open) {
			if (!m_priority_operations.empty()) {
				tick = std::max(tick, m_priority_operations.back().tick);
			}
			tick = std::max(tick, m_priority_active_tick);
			PinTick(tick);
			m_priority_operations.push({std::move(tracked), tick});
			lock.unlock();
			m_operation_available.notify_one();
			return;
		}
	}
	QueuePriorityOperation(std::move(tracked));
}
#endif

void CommandScheduler::DeferHostOperation(Common::UniqueFunction<void>&& operation,
                                          bool                           priority) {
	if (priority) {
		QueuePriorityOperation(std::move(operation));
	} else {
		QueueOperation(std::move(operation));
	}
}

void CommandScheduler::DeferHostOperationAfterRecording(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), true);
}

#if defined(ANYPS5_KYTY)
static bool EarlyFlipEnabled() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_EARLY_FLIP");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_EARLY_FLIP: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

void CommandScheduler::DeferFlipCompletion(Common::UniqueFunction<void>&& complete) {
	CheckActive();
	EXIT_IF(!complete);
	const uint64_t previous = std::exchange(m_last_flip_tick, CurrentTick());
	PinTick(m_last_flip_tick);
	if (!EarlyFlipEnabled()) {
		QueuePriorityOperation(std::move(complete));
		return;
	}
	std::call_once(m_flip_thread_once, [this] {
		m_flip_thread =
		    std::jthread([this](std::stop_token stop) { FlipCompletionThread(stop); });
	});
	{
		std::lock_guard lock(m_flip_mutex);
		m_flip_completions.push_back({std::move(complete), m_last_flip_tick, previous});
		m_flips_pending.store(true, std::memory_order_release);
	}
	NotifyRecorder();
}

void CommandScheduler::FlipCompletionThread(std::stop_token stop) {
	for (;;) {
		FlipCompletion flip;
		{
			std::unique_lock lock(m_flip_mutex);
			if (!m_flip_changed.wait(lock, stop, [this] {
				    return !m_flip_completions.empty() &&
				           SubmittedTick() >= m_flip_completions.front().submitted_tick;
			    })) {
				return;
			}
			flip = std::move(m_flip_completions.front());
			m_flip_completions.pop_front();
			m_flips_pending.store(!m_flip_completions.empty(), std::memory_order_release);
			m_flip_running = true;
		}
		if (flip.previous_tick != 0) {
			m_master.WaitBackground(flip.previous_tick);
			WaitPriorityOperations(flip.previous_tick);
		}
		RunOperation(std::move(flip.complete));
		{
			std::lock_guard lock(m_flip_mutex);
			m_flip_running = false;
		}
		m_flip_changed.notify_all();
	}
}

void CommandScheduler::DrainFlipCompletions() {
	std::unique_lock lock(m_flip_mutex);
	m_flip_changed.wait(lock, [this] { return m_flip_completions.empty() && !m_flip_running; });
}
#endif

Common::UniqueFunction<void>
CommandScheduler::TrackGuestOperation(Common::UniqueFunction<void>&& operation, uint64_t address,
                                      uint64_t size) {
	EXIT_IF(!operation);
	uint64_t id = 0;
	{
		std::lock_guard lock(m_guest_writes_mutex);
		id = ++m_next_guest_write;
		m_guest_writes.push_back(
		    {id, address, size > UINT64_MAX - address ? UINT64_MAX : address + size});
	}
	return [this, id, operation = std::move(operation)]() mutable {
		operation();
		std::lock_guard lock(m_guest_writes_mutex);
		const auto it = std::find_if(m_guest_writes.begin(), m_guest_writes.end(),
		                             [id](const GuestWrite& write) { return write.id == id; });
		EXIT_IF(it == m_guest_writes.end());
		m_guest_writes.erase(it);
	};
}

Common::UniqueFunction<void>
CommandScheduler::TrackGuestOperation(Common::UniqueFunction<void>&&                     operation,
                                      const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	EXIT_IF(!operation);
	uint64_t id = 0;
	{
		std::lock_guard lock(m_guest_writes_mutex);
		id = ++m_next_guest_write;
		for (const auto& [address, size]: ranges) {
			m_guest_writes.push_back(
			    {id, address, size > UINT64_MAX - address ? UINT64_MAX : address + size});
		}
	}
	return [this, id, operation = std::move(operation)]() mutable {
		operation();
		std::lock_guard lock(m_guest_writes_mutex);
		std::erase_if(m_guest_writes, [id](const GuestWrite& write) { return write.id == id; });
	};
}

#if defined(ANYPS5_KYTY)
uint64_t CommandScheduler::NewestPendingGuestOperation(uint64_t address, uint64_t size,
                                                        uint64_t after) {
	const auto      end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	std::lock_guard lock(m_guest_writes_mutex);
	for (auto it = m_guest_writes.rbegin(); it != m_guest_writes.rend() && it->id > after; ++it) {
		if (it->begin < end && address < it->end) {
			return it->id;
		}
	}
	return 0;
}
#endif

bool CommandScheduler::HasPendingGuestOperations(uint64_t address, uint64_t size) {
	const auto      end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	std::lock_guard lock(m_guest_writes_mutex);
	return std::any_of(m_guest_writes.begin(), m_guest_writes.end(), [&](const GuestWrite& write) {
		return write.begin < end && address < write.end;
	});
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool current_tick) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		uint64_t tick = CurrentTick();
		if (!current_tick && m_deferred && SkipEmptyFlushEnabled() && GuestGpu::IsGpuThread() && tick > 1 &&
		    !m_command.IsRendering() && !m_command.HasPendingShaderWrites() &&
		    m_stream.CommandCount() == m_last_submit_commands &&
		    (m_host_copies == nullptr || m_host_copies->IsIdle())) {
			tick = tick - 1;
			if (!m_pending_operations.empty()) {
				tick = std::max(tick, m_pending_operations.back().tick);
			}
		}
		if (tick >= CurrentTick()) {
			PinTick(tick);
		}
		m_pending_operations.push({std::move(operation), tick});
		if (m_pending_operations.size() == 1) {
			m_pending_front_tick.store(m_pending_operations.front().tick,
			                           std::memory_order_release);
		}
		return;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		operation();
		return;
	}
	m_operation_available.wait(lock,
	                           [this] { return m_operation_state == OperationState::Closed; });
	lock.unlock();
	operation();
}

void CommandScheduler::QueuePriorityOperation(Common::UniqueFunction<void>&& operation) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		uint64_t tick = CurrentTick();
		if (m_deferred && SkipEmptyFlushEnabled() && GuestGpu::IsGpuThread() && tick > 1 &&
		    !m_command.IsRendering() && !m_command.HasPendingShaderWrites() &&
		    m_stream.CommandCount() == m_last_submit_commands &&
		    (m_host_copies == nullptr || m_host_copies->IsIdle())) {
			tick = tick - 1;
			if (!m_priority_operations.empty()) {
				tick = std::max(tick, m_priority_operations.back().tick);
			}
			tick = std::max(tick, m_priority_active_tick);
		}
		if (tick >= CurrentTick()) {
			PinTick(tick);
		}
		m_priority_operations.push({std::move(operation), tick});
		lock.unlock();
		m_operation_available.notify_one();
		return;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		operation();
		return;
	}
	m_operation_available.wait(lock,
	                           [this] { return m_operation_state == OperationState::Closed; });
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop();
			m_priority_active_tick = operation.tick;
		}
		m_master.WaitBackground(operation.tick);
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
			std::lock_guard hook_lock(m_completion_hook_mutex);
			if (m_completion_hook) {
				m_completion_hook();
			}
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::SetCompletionHook(std::function<void()> hook) {
	std::lock_guard lock(m_completion_hook_mutex);
	m_completion_hook = std::move(hook);
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}


void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
#if defined(ANYPS5_KYTY)
	if (tick >= CurrentTick() && Active() && !m_command.IsInvalid() && GuestGpu::IsGpuThread() &&
	    HasPendingPriorityOperations()) {
		m_command.EndRendering();
		Flush();
	}
#endif
	const auto census_started =
	    Common::FrameCensus::Enabled() && GuestGpu::IsGpuThread() ? Common::FrameCensus::Now() : 0;
	struct CensusEnd {
		uint64_t started;
		~CensusEnd() {
			if (started != 0) {
				Common::FrameCensus::Add(Common::FrameCensus::ExecPriorityWait, Common::FrameCensus::Now() - started);
			}
		}
	} census_end {census_started};
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(lock, [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	PhysicalJournal::Callback journal_callback;
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	if (m_deferred) {
		m_command.m_open = true;
	} else {
		m_command.m_buffer = m_command_pool.Commit();
	}
	m_command.Begin();
	m_dynamic_state.Invalidate();
	return m_command;
}

uint64_t CommandScheduler::Submit(SubmitInfo submit, std::source_location caller) {
	EXIT_IF(m_command.IsInvalid());
	if (m_submit_hook != nullptr) {
		m_submit_hook(m_submit_hook_data, m_command);
	}

	m_command.End();
	const auto     tick = m_master.NextTick();
#if defined(ANYPS5_KYTY)
	if (SubmitCensusEnabled()) {
		const int frame = m_context.GetGpu().GetFrameNum();
		if (frame > 0 && frame % 60 == 0) {
			std::fprintf(stderr, "[kyty-submit-census] frame=%d tick=%" PRIu64 " deferred=%d site=%s:%u\n",
			             frame, tick, int(m_deferred), caller.file_name(), unsigned(caller.line()));
		}
	}
#endif
	if (m_deferred) {
		auto* recorded = m_stream.RecordSpecial<RecordedSubmit>(CommandStream::RecordKind::Submit);
		recorded->info = submit;
		recorded->tick = tick;
		recorded->host_copies = m_host_copies != nullptr ? m_host_copies->Flush() : 0;
		m_last_submit_commands = m_stream.CommandCount();
		if (Common::FrameCensus::TraceOn()) {
			Common::FrameCensus::Trace(21, static_cast<uint32_t>(tick));
			Common::FrameCensus::Trace(29, (TraceCallerHash(caller.file_name()) << 24u) | (caller.line() & 0xffffffu));
		}
		m_stream.Publish();
		m_command.m_open = false;
		return tick;
	}

	QueueSubmit(m_command.m_buffer, submit, tick);
	m_command.m_buffer = nullptr;
	return tick;
}

void CommandScheduler::QueueSubmit(vk::CommandBuffer buffer, SubmitInfo& submit, uint64_t tick) {
	QueueSubmit(buffer != nullptr ? &buffer : nullptr, buffer != nullptr ? 1u : 0u, submit, tick);
}

void CommandScheduler::QueueSubmit(const vk::CommandBuffer* buffers, uint32_t buffer_count, SubmitInfo& submit,
                                   uint64_t tick) {
	auto& graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);
	submit.AddSignal(m_master.Handle(), tick);

	vk::TimelineSemaphoreSubmitInfo timeline_info {};
	timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
	timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
	timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
	timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

	vk::SubmitInfo submit_info {};
	submit_info.pNext                = &timeline_info;
	submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
	submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
	submit_info.pWaitDstStageMask    = submit.wait_stages.data();
	submit_info.commandBufferCount   = buffer_count;
	submit_info.pCommandBuffers      = buffer_count != 0 ? buffers : nullptr;
	submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
	submit_info.pSignalSemaphores    = submit.signal_semaphores.data();

	const auto submit_locked = [&] {
#if defined(ANYPS5_KYTY)
		if (m_prefix_mode != PrefixMode::Off && m_observed_download_tick.load(std::memory_order_acquire) == tick)
			m_download_driver_enter_ns.store(Common::FrameCensus::Now(), std::memory_order_release);
#endif
		return graphics.queue.submit(1, &submit_info, nullptr);
	};
	vk::Result result;
#if defined(ANYPS5_KYTY)
	if (SubmitCensusEnabled()) {
		using Clock = std::chrono::steady_clock;
		const auto before_lock = Clock::now();
		Clock::time_point acquired;
		{
			Common::LockGuard lock(graphics.queue_mutex);
			acquired = Clock::now();
			result = submit_locked();
			Common::FrameCensus::NoteSubmitted(tick);
		}
		const auto returned = Clock::now();
		struct Totals {
			uint64_t submits = 0, empty = 0, waits = 0, extra_signals = 0;
			std::chrono::nanoseconds lock_time {}, driver_time {};
		};
		static thread_local Totals totals;
		++totals.submits;
		totals.empty += buffer_count == 0;
		totals.waits += submit.num_wait_semaphores != 0;
		totals.extra_signals += submit.num_signal_semaphores > 1;
		totals.lock_time += std::chrono::duration_cast<std::chrono::nanoseconds>(acquired - before_lock);
		totals.driver_time += std::chrono::duration_cast<std::chrono::nanoseconds>(returned - acquired);
		if (totals.submits == 4096) {
			std::fprintf(stderr, "[kyty-native-submits] tick=%" PRIu64 " deferred=%d total=%" PRIu64 " empty=%" PRIu64
			             " wait=%" PRIu64 " extra_signal=%" PRIu64 " lock_us=%lld driver_us=%lld\n",
			             tick, int(m_deferred), totals.submits, totals.empty, totals.waits, totals.extra_signals,
			             static_cast<long long>(totals.lock_time.count()/1000), static_cast<long long>(totals.driver_time.count()/1000));
			totals = {};
		}
	} else
#endif
	{
#if defined(ANYPS5_KYTY)
		// KYTY_SLOW_SUBMIT_MS=n logs a queue submission that took n ms or more (waiting for the queue lock, then
		// inside the driver), with steady-clock times that match the [exec-op] and [alias-import] lines.
		static const int64_t slow_ns = [] {
			const char* value = std::getenv("KYTY_SLOW_SUBMIT_MS");
			return value != nullptr ? std::strtoll(value, nullptr, 10) * 1'000'000 : int64_t {0};
		}();
		const auto before = slow_ns > 0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
		auto       locked = before;
#endif
		{
			Common::LockGuard lock(graphics.queue_mutex);
#if defined(ANYPS5_KYTY)
			if (slow_ns > 0) locked = std::chrono::steady_clock::now();
#endif
			result = submit_locked();
			Common::FrameCensus::NoteSubmitted(tick);
		}
#if defined(ANYPS5_KYTY)
		if (slow_ns > 0) {
			const auto after = std::chrono::steady_clock::now();
			if ((after - before).count() >= slow_ns) {
				std::fprintf(stderr, "[slow-submit] start_ns=%lld end_ns=%lld lock_ns=%lld buffers=%u tick=%" PRIu64 "\n",
				             static_cast<long long>(before.time_since_epoch().count()),
				             static_cast<long long>(after.time_since_epoch().count()),
				             static_cast<long long>((locked - before).count()), buffer_count, tick);
			}
		}
#endif
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	if (result != vk::Result::eSuccess) {
		SarosGpuTrail::Report(graphics, result);
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}
	if (buffer_count != 0) {
		// Empty submissions only signal; they put no work behind the batch the GPU is running.
		m_previous_submitted_tick.store(m_last_work_tick, std::memory_order_release);
		m_last_work_tick = tick;
	}
	m_submitted_tick.store(tick, std::memory_order_release);
#if defined(ANYPS5_KYTY)
	if (m_flips_pending.load(std::memory_order_acquire)) {
		{
			std::lock_guard lock(m_flip_mutex);
		}
		m_flip_changed.notify_all();
	}
#endif
}

void CommandScheduler::RecordingThread() {
	KYTY_PROFILER_THREAD("Thread_GpuRecord");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Recording);
	static const bool coalesce_enabled = [] {
		const char* value = std::getenv("KYTY_COALESCE_SUBMITS");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	vk::CommandBuffer                       buffer          = nullptr;
	size_t                                  buffer_index    = 0;
	uint32_t                                merged_count    = 0;
	uint64_t                                max_host_copies = 0;
	uint64_t                                coalesced_total = 0;
	uint64_t                                empty_elided    = 0;
	std::deque<CommandChunkQueue::ChunkPtr> pending;
	const uint32_t                          batch_max = BatchMax();
	const bool                              gpu_wake  = m_watch_thread.joinable();
	std::vector<HeldSubmit>                 held;
	held.reserve(batch_max + 1);
	const auto refresh_outstanding = [this](bool allow_vk_refresh = true) {
		if (m_batch_outstanding.empty()) return;
		if (allow_vk_refresh && !m_master.IsFree(m_batch_outstanding.front())) m_master.Refresh();
		while (!m_batch_outstanding.empty() && m_master.IsFree(m_batch_outstanding.front())) {
			m_batch_outstanding.pop_front();
		}
	};
	// Whether the held command buffers must go to the GPU now.
	const auto has_real_buffer = [&] {
		for (const auto& h: held) {
			if (h.buffer != nullptr) return true;
		}
		return false;
	};
	const auto flush_due = [&](bool allow_vk_refresh = true) {
		if (held.empty()) return false;
		if (held.size() >= batch_max) {
			t_held_reason = 1;
			return true;
		}
		if (m_flips_pending.load(std::memory_order_acquire)) {
			t_held_reason = 2;
			return true;
		}
		if (m_master.Wanted() >= held.front().recorded.tick) {
			t_held_reason = 3;
			return true;
		}
		if (SkipEmptyFlushEnabled() && !has_real_buffer()) {
			return false;
		}
		refresh_outstanding(allow_vk_refresh);
		t_held_reason = 4;
		return m_batch_outstanding.size() < BatchDepth();
	};
	const auto acquire = [this, &buffer, &buffer_index] {
		if (buffer == nullptr) {
			std::tie(buffer, buffer_index) = m_command_pool.CommitDeferred();
			vk::CommandBufferBeginInfo begin_info {};
			begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
			EXIT_NOT_IMPLEMENTED(buffer.begin(&begin_info) != vk::Result::eSuccess);
			if (GpuBusyCensus::Enabled()) t_gpu_busy.Begin(m_graphics, buffer);
		}
		return buffer;
	};
	const auto pop_chunk = [&]() -> CommandChunkQueue::ChunkPtr {
		if (!pending.empty()) {
			auto next = std::move(pending.front());
			pending.pop_front();
			return next;
		}
		// With held command buffers, watch for new commands and for the moment the held ones must go.
		// Spin briefly (~1-2 us) then park on a Dekker-guarded condition variable woken immediately on
		// chunk push, MasterSemaphore::Want, DeferFlipCompletion, or Shutdown (1 ms fallback for GPU completion).
		for (uint32_t spins = 0; !held.empty(); ++spins) {
			if (auto next = m_chunk_queue.TryPop(); next != nullptr) {
				return next;
			}
			if (flush_due(spins == 0 || spins >= 32) || m_chunk_queue.IsStopped() ||
			    (SkipEmptyFlushEnabled() && !has_real_buffer() && spins >= 32)) {
				if (!flush_due(false)) t_held_reason = 6;
				SubmitHeld(held, held.size());
				break;
			}
			if (spins < 32) {
				Common::SpinPause();
				continue;
			}
			uint64_t gen;
			{
				std::lock_guard lk(m_record_wake_mutex);
				gen = m_record_wake_gen;
			}
			m_record_sleeping.store(true, std::memory_order_seq_cst);
			if (auto next = m_chunk_queue.TryPop(); next != nullptr) {
				m_record_sleeping.store(false, std::memory_order_relaxed);
				return next;
			}
			if (flush_due(true) || m_chunk_queue.IsStopped()) {
				m_record_sleeping.store(false, std::memory_order_relaxed);
				SubmitHeld(held, held.size());
				break;
			}
			if (gpu_wake && !m_batch_outstanding.empty()) {
				WatchCompletion(m_batch_outstanding.front());
			}
			{
				Common::FrameCensus::Trace(27, 0);
				std::unique_lock lk(m_record_wake_mutex);
				const bool woke = m_record_wake_cv.wait_for(lk, std::chrono::milliseconds(1),
				                                            [&] { return m_record_wake_gen != gen; });
				Common::FrameCensus::Trace(28, woke ? 1 : 0);
			}
			m_record_sleeping.store(false, std::memory_order_relaxed);
		}
		return m_chunk_queue.Pop();
	};
	const auto scan_for_submit = [](const CommandStream::Chunk& c, size_t start_offset) -> const RecordedSubmit* {
		for (size_t off = start_offset; off < c.used;) {
			const auto* e = reinterpret_cast<const CommandStream::Entry*>(c.data + off);
			if (e->kind == CommandStream::RecordKind::Submit) {
				return static_cast<const RecordedSubmit*>(e->Payload());
			}
			off += e->size;
		}
		return nullptr;
	};
	const auto peek_next_submit = [&](const CommandStream::Chunk& cur,
	                                  size_t                      next_offset) -> const RecordedSubmit* {
		if (const auto* s = scan_for_submit(cur, next_offset); s != nullptr) {
			return s;
		}
		for (const auto& ch: pending) {
			if (ch == nullptr) return nullptr;
			if (const auto* s = scan_for_submit(*ch, 0); s != nullptr) {
				return s;
			}
		}
		while (pending.size() < 12) {
			auto ch = m_chunk_queue.TryPop();
			if (ch == nullptr) return nullptr;
			pending.push_back(std::move(ch));
			if (const auto* s = scan_for_submit(*pending.back(), 0); s != nullptr) {
				return s;
			}
		}
		return nullptr;
	};
	for (;;) {
		CommandChunkQueue::ChunkPtr chunk;
		{
			const Common::FrameCensus::Scope census(Common::FrameCensus::RecordIdle);
			chunk = pop_chunk();
		}
		if (chunk == nullptr) {
			break;
		}
		const Common::FrameCensus::Scope census(Common::FrameCensus::RecordReplay);
		size_t offset = 0;
		while (offset < chunk->used) {
			const auto* entry       = reinterpret_cast<const CommandStream::Entry*>(chunk->data + offset);
			const auto  next_offset = offset + entry->size;
			if (entry->kind == CommandStream::RecordKind::Command) {
				entry->Run(acquire());
			} else {
				EXIT_IF(entry->kind != CommandStream::RecordKind::Submit);
				const auto& recorded = *static_cast<const RecordedSubmit*>(entry->Payload());
				bool        merge    = false;
				if (coalesce_enabled && recorded.info.num_wait_semaphores == 0 &&
				    recorded.info.num_signal_semaphores == 0 && merged_count < 16 &&
				    !m_flips_pending.load(std::memory_order_acquire)) {
					const auto* next = peek_next_submit(*chunk, next_offset);
					if (next != nullptr &&
					    (buffer == nullptr || (next->info.num_wait_semaphores == 0 &&
					                           next->info.num_signal_semaphores == 0))) {
						merge = true;
					}
				}
				if (merge) {
					max_host_copies = std::max(max_host_copies, recorded.host_copies);
					if (buffer == nullptr) {
						++empty_elided;
					} else {
						++coalesced_total;
					}
					++merged_count;
				} else {
					RecordedSubmit sub = recorded;
					sub.host_copies    = std::max(max_host_copies, recorded.host_copies);
					if (batch_max == 0) {
						SubmitRecorded(buffer, buffer_index, sub);
					} else {
						held.push_back(FinishRecorded(buffer, buffer_index, sub));
						if (sub.info.num_wait_semaphores != 0 || sub.info.num_signal_semaphores != 0) {
							// The held work goes first, without this submission's semaphores.
							t_held_reason = 5;
							SubmitHeld(held, held.size() - 1);
							t_held_reason = 5;
							SubmitHeld(held, held.size());
						} else if (flush_due()) {
							SubmitHeld(held, held.size());
						}
					}
					merged_count    = 0;
					max_host_copies = 0;
				}
			}
			offset = next_offset;
		}
#if defined(ANYPS5_KYTY)
		if (chunk->replay_prefix_tick != 0)
			m_replayed_prefix_tick.store(chunk->replay_prefix_tick, std::memory_order_release);
#endif
		m_chunk_queue.Recycle(std::move(chunk));
	}
	SubmitHeld(held, held.size());
	if (SubmitCensusEnabled() && (coalesced_total != 0 || empty_elided != 0)) {
		std::fprintf(stderr, "[kyty-coalesce-submits] merged=%" PRIu64 " empty_elided=%" PRIu64 "\n",
		             coalesced_total, empty_elided);
	}
	EXIT_IF(buffer != nullptr);
}

void CommandScheduler::SubmitRecorded(vk::CommandBuffer& buffer, size_t buffer_index,
                                      const RecordedSubmit& recorded) {
	std::vector<HeldSubmit> one;
	one.push_back(FinishRecorded(buffer, buffer_index, recorded));
	SubmitHeld(one, 1);
}

static bool DeferRecordCopyWaitEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DEFER_RECORD_COPY_WAIT");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

CommandScheduler::HeldSubmit CommandScheduler::FinishRecorded(vk::CommandBuffer& buffer, size_t buffer_index,
                                                              const RecordedSubmit& recorded) {
	HeldSubmit held {buffer, buffer_index, recorded, UINT32_MAX};
	if (buffer != nullptr) {
		if (GpuBusyCensus::Enabled()) held.busy_slot = t_gpu_busy.End(buffer);
		EXIT_NOT_IMPLEMENTED(buffer.end() != vk::Result::eSuccess);
	}
	Common::FrameCensus::Trace(22, static_cast<uint32_t>(recorded.tick));
	if (m_host_copies != nullptr && (!DeferRecordCopyWaitEnabled() || BatchMax() == 0)) {
		const Common::FrameCensus::Scope census(Common::FrameCensus::RecordCopyWait);
		m_host_copies->WaitFor(recorded.host_copies);
	}
	if (Common::FrameCensus::Enabled()) {
		Common::FrameCensus::g_submits.fetch_add(1, std::memory_order_relaxed);
		if (buffer == nullptr) Common::FrameCensus::g_empty_submits.fetch_add(1, std::memory_order_relaxed);
		// The GPU has nothing queued when the tick before this one is already complete.
		if (recorded.tick > 1) {
			m_master.Refresh();
			if (m_master.IsFree(recorded.tick - 1)) {
				Common::FrameCensus::g_gpu_idle_submits.fetch_add(1, std::memory_order_relaxed);
			}
		}
	}
	buffer = nullptr;
	return held;
}

void CommandScheduler::SubmitHeld(std::vector<HeldSubmit>& held, size_t count) {
	if (count == 0) {
		return;
	}
	if (Common::FrameCensus::TraceOn()) {
		Common::FrameCensus::Trace(23, static_cast<uint32_t>(held[count - 1].recorded.tick));
		Common::FrameCensus::Trace(26, (t_held_reason << 8u) | static_cast<uint32_t>(std::min<size_t>(count, 255)));
	}
	t_held_reason = 0;
	if (m_host_copies != nullptr && DeferRecordCopyWaitEnabled() && BatchMax() != 0) {
		uint64_t max_copies = 0;
		for (size_t i = 0; i < count; i++) {
			max_copies = std::max(max_copies, held[i].recorded.host_copies);
		}
		if (max_copies != 0) {
			const Common::FrameCensus::Scope census(Common::FrameCensus::RecordCopyWait);
			m_host_copies->WaitFor(max_copies);
		}
	}
	std::array<vk::CommandBuffer, 72> buffers {};
	uint32_t                          buffer_count = 0;
	for (size_t i = 0; i < count; i++) {
		if (held[i].buffer != nullptr) buffers[buffer_count++] = held[i].buffer;
	}
	const auto& last   = held[count - 1];
	auto        submit = last.recorded.info;
	Common::FrameCensus::Trace(24, static_cast<uint32_t>(last.recorded.tick));
	static const bool note_feed = [] {
		const char* value = std::getenv("KYTY_GPU_BUCKET_TIMER");
		return value != nullptr && value[0] == '1';
	}();
	if (note_feed && buffer_count != 0) {
		const bool starved = m_last_work_tick == 0 || IsFree(m_last_work_tick);
		bool       first   = true;
		for (size_t i = 0; i < count; i++) {
			if (held[i].buffer == nullptr) continue;
			SarosTickFeed::Instance().Note(held[i].recorded.tick, !std::exchange(first, false) ? SarosFeed::Inside
			                                                      : starved                    ? SarosFeed::Starved
			                                                                                   : SarosFeed::Fed);
		}
	}
	{
		const Common::FrameCensus::Scope census(Common::FrameCensus::RecordSubmit);
		QueueSubmit(buffers.data(), buffer_count, submit, last.recorded.tick);
	}
	Common::FrameCensus::Trace(25, static_cast<uint32_t>(last.recorded.tick));
	for (size_t i = 0; i + 1 < count; i++) {
		Common::FrameCensus::NoteSubmitted(held[i].recorded.tick);
	}
	if (BatchMax() != 0 && buffer_count != 0) {
		m_batch_outstanding.push_back(last.recorded.tick);
	}
	if (GpuBusyCensus::Enabled()) {
		for (size_t i = 0; i < count; i++) {
			if (held[i].buffer != nullptr) t_gpu_busy.Submitted(held[i].busy_slot, held[i].recorded.tick);
		}
		t_gpu_busy.Collect(
		    [this](uint64_t tick) {
			    if (m_master.IsFree(tick)) return true;
			    m_master.Refresh();
			    return m_master.IsFree(tick);
		    },
		    m_context.GetGpu().GetFrameNum());
	}
	for (size_t i = 0; i < count; i++) {
		if (held[i].buffer != nullptr) m_command_pool.Retire(held[i].buffer_index, held[i].recorded.tick);
	}
	if (BatchMax() != 0) {
		static uint64_t packets = 0, ticks = 0, command_buffers = 0, last_print = 0;
		packets++;
		ticks += count;
		command_buffers += buffer_count;
		if (packets - last_print >= 8192) {
			std::fprintf(stderr,
			             "[batch-submits] %llu queue submissions carried %llu ticks and %llu command buffers "
			             "(%.2f command buffers per submission)\n",
			             static_cast<unsigned long long>(packets - last_print), static_cast<unsigned long long>(ticks),
			             static_cast<unsigned long long>(command_buffers),
			             static_cast<double>(command_buffers) / static_cast<double>(packets - last_print));
			last_print      = packets;
			ticks           = 0;
			command_buffers = 0;
		}
	}
	held.erase(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(count));
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revisions: 2026-11-21, 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
