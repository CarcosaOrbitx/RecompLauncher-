#include "common/frameCensus.h"
#include "graphics/host_gpu/renderer/cache/execReadTrace.h"
#include "graphics/host_gpu/bdaSubmissionSync.h"
#include "graphics/guest_gpu/graphicsRun.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/sarosAb.h"
#if defined(ANYPS5_KYTY)
#include "common/fallback.h"
#endif
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/releaseLabelHistory.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/writeJournal.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/guest_gpu/psrShaders.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/sarosGpuTrail.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sortChain.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <xxhash.h>

#include <algorithm>
#include <bit>
#include <array>
#include <atomic>
#include <chrono>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <thread>
#include <utility>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(ANYPS5_KYTY) && defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cinttypes>
#endif

namespace Libs::Graphics {

static thread_local CommandProcessor* g_current_processor = nullptr;
static thread_local Pm4Execution*     g_current_execution = nullptr;
static thread_local bool              g_gpu_thread        = false;
static thread_local GuestGpu*         g_executing_gpu     = nullptr;
static thread_local bool              g_cp_thread         = false;
static thread_local GuestGpu*         g_gpu_state         = nullptr;

constexpr size_t OperationQueueSize = 4096;
constexpr size_t ResolvedQueueSize = 1024;
constexpr auto BlockedRetryInterval = std::chrono::microseconds(20);

// KYTY_CP_COMPLETION_WAKE=0: a command processor whose queues all wait on memory (WAIT_REG_MEM, memory
// semaphores) looks again only after its spin budget and then once per millisecond, the shortest sleep Windows
// gives a condition variable. The memory it waits for is written when the GPU completes work (labels, the
// handler of an end-of-pipe interrupt), so by default the thread that runs those completion callbacks wakes the
// command processor: it evaluates the waits at once and spins for one more budget for the guest's reaction.
static bool CompletionWakeEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_CP_COMPLETION_WAKE");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

static uint32_t SoundFetchSyncLevel() {
	static const uint32_t level = [] {
		const char* value = std::getenv("KYTY_SOUND_FETCH_SYNC");
		if (value == nullptr || value[0] < '0' || value[0] > '9') return 0u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	return level;
}

static bool SoundFetchSyncEnabled() {
	return SoundFetchSyncLevel() >= 1u;
}

static bool SoundFetchSyncV2() {
	return SoundFetchSyncLevel() >= 2u;
}

static bool SoundFetchSyncV3() {
	return SoundFetchSyncLevel() >= 3u;
}

static bool WakeOnFetchSequence() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_WAKE_ON_FETCH_SEQUENCE");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return enabled;
}

static bool SoundFetchSyncDiag() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SOUND_FETCH_SYNC_DIAG");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

static bool TableContinueEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TABLE_XPR");
		return value == nullptr || value[0] == 0 || value[0] == '2';
	}();
	return enabled;
}

static bool IsDrawOperation(GpuOperationKind kind) {
	return kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	       kind == GpuOperationKind::DrawIndirect;
}

static void CopyFromGuest(void* destination, const volatile void* source, size_t size) {
	auto*      out     = static_cast<uint8_t*>(destination);
	const auto address = reinterpret_cast<uint64_t>(source);
	if ((address & 7u) == 0 && (size & 7u) == 0) {
		const auto* words = static_cast<const volatile uint64_t*>(source);
		for (size_t i = 0; i < size / 8u; i++) {
			const uint64_t word = words[i];
			std::memcpy(out + i * 8u, &word, 8u);
		}
		return;
	}
	if ((address & 3u) == 0 && (size & 3u) == 0) {
		const auto* words = static_cast<const volatile uint32_t*>(source);
		for (size_t i = 0; i < size / 4u; i++) {
			const uint32_t word = words[i];
			std::memcpy(out + i * 4u, &word, 4u);
		}
		return;
	}
	const auto* bytes = static_cast<const volatile uint8_t*>(source);
	for (size_t i = 0; i < size; i++) {
		out[i] = bytes[i];
	}
}

GuestGpu::GuestGpu(RenderContext& renderer)
    : m_renderer(renderer),
      m_pipelined((Config::GpuPipelineStages() & Config::GPU_PIPELINE_COMMAND_PROCESSOR) != 0),
      m_resolving(m_pipelined && (Config::GpuPipelineStages() & Config::GPU_PIPELINE_RESOLVE) != 0),
      m_operations(OperationQueueSize), m_resolved(ResolvedQueueSize),
      m_neutral_state {&m_neutral_context, &m_neutral_user_config, &m_neutral_shaders} {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_gfx_cp->Reset();
	if (m_pipelined) {
		m_pending_writes = std::make_unique<GuestWrite[]>(PendingWriteCapacity);
		if (m_resolving) {
			m_resolved_writes = std::make_unique<ResolvedWrite[]>(ResolvedWriteCapacity);
			const auto enabled = [](const char* name) {
				const char* value = std::getenv(name);
				return value && std::string_view(value) == "1";
			};
			if (enabled("KYTY_RESOLVED_WRITE_GROUPS")) {
				m_resolved_write_groups = std::make_unique<ResolvedWriteHistory::Group[]>(
				    ResolvedWriteCapacity / ResolvedWriteHistory::GroupSize);
				std::fprintf(stderr, "[resolved-write] index active group_size=%zu capacity=%zu\n",
				             ResolvedWriteHistory::GroupSize, ResolvedWriteCapacity);
			}
			if (enabled("KYTY_RESOLVED_WRITE_STATS")) m_resolved_write_stats = std::make_unique<ResolvedWriteHistory::Stats>();
			m_deferred_checks = std::make_unique<DeferredReadCheck[]>(DeferredCheckCapacity);
		}
		m_gfx_cp->AttachPipeline(this);
		m_executor = std::jthread([this] { ExecutionThread(); });
		if (m_resolving) {
			m_resolver = std::jthread([this] { ResolveThread(); });
		}
	}
	Scout::Start(renderer);
	if (CompletionWakeEnabled()) {
		m_renderer.GetCommandScheduler().SetCompletionHook([this] { NoteGpuCompletion(); });
	}
	m_thread = std::jthread(ThreadRun, this);
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_epoch.fetch_add(1, std::memory_order_release);
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	m_renderer.GetCommandScheduler().SetCompletionHook({});
	Scout::Stop();
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command, bool may_write_opaque) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		m_gfx_cp->EmitHostCommand(std::move(command), may_write_opaque);
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back({std::move(command), may_write_opaque, 0, 0});
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::SendRangeCommand(uint64_t address, uint64_t size, Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		const auto seq = m_gfx_cp->EmitCallback(std::move(command), {}, true, false, false,
		                                        size != 0 ? address : 0, size != 0 ? address + size : 0);
		if (size != 0) {
			NoteGuestWrite(seq, address, size, nullptr);
		}
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back({std::move(command), false, address, size});
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	EXIT_IF(!IsGpuThread() && !g_cp_thread);
	if (m_pending_commands.load(std::memory_order_acquire) != 0) {
		m_renderer.CollectHotPageWrites();
	}
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		QueuedHostCommand command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		if (m_pipelined) {
			const auto seq = m_gfx_cp->EmitCallback(
			    std::move(command.fn), {}, true, false, command.may_write_opaque,
			    command.write_size != 0 ? command.write_address : 0,
			    command.write_size != 0 ? command.write_address + command.write_size : 0);
			if (command.write_size != 0) {
				NoteGuestWrite(seq, command.write_address, command.write_size, nullptr);
			}
		} else {
			command.fn();
		}
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command, bool may_write_opaque) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		ExecuteSync(std::move(command), may_write_opaque);
		return;
	}
	std::binary_semaphore done {0};
	SendCommand([operation = std::move(command), &done]() mutable {
		operation();
		done.release();
	}, may_write_opaque);
	done.acquire();
}

void GuestGpu::SendUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies) {
	EXIT_IF(!command);
	if (!m_pipelined || IsGpuThread() || g_cp_thread) {
		SendCommandSync(std::move(command));
		return;
	}
	PostUrgentCommandSync(std::move(command), drain_copies);
}

bool GuestGpu::OrderedReadbacks() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_CP_ORDERED_READBACK");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

void GuestGpu::SendReadbackCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (m_pipelined && g_cp_thread && OrderedReadbacks()) {
		PostUrgentCommandSync(std::move(command), false);
		return;
	}
	SendUrgentCommandSync(std::move(command), false);
}

bool GuestGpu::PostReadbackCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (!m_pipelined || IsGpuThread() || (g_cp_thread && !OrderedReadbacks())) {
		return false;
	}
	{
		std::lock_guard lock(m_urgent_mutex);
		m_urgent_commands.push_back(std::move(command));
		m_urgent_pending.fetch_add(1, std::memory_order_release);
	}
	(m_resolving ? m_resolved : m_operations).Interrupt();
	return true;
}

uint64_t GuestGpu::WaitForOrderedOperations(uint64_t begin, uint64_t end, bool writes_only) {
	EXIT_IF(!g_cp_thread);
	ForgetExecutedWrites();
	uint64_t needed = writes_only ? 0 : m_cp_ordered;
	for (size_t i = 0; i < m_pending_count; i++) {
		const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write.address < end && begin < write.address + write.size) {
			needed = std::max(needed, write.sequence);
		}
	}
	needed = std::min(needed, m_emitted);
	if (needed != 0) {
		WaitForExecution(needed);
	}
	return m_emitted - std::max(needed, m_executed.Load());
}

void GuestGpu::PostUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies) {
	std::binary_semaphore done {0};
	{
		std::lock_guard lock(m_urgent_mutex);
		m_urgent_commands.push_back([operation = std::move(command), &done]() mutable {
			operation();
			done.release();
		});
		m_urgent_drains += drain_copies ? 1 : 0;
		m_urgent_pending.fetch_add(1, std::memory_order_release);
	}
	(m_resolving ? m_resolved : m_operations).Interrupt();
	done.acquire();
}

void GuestGpu::RunUrgentCommands() {
	if (m_urgent_pending.load(std::memory_order_acquire) == 0) {
		return;
	}
	std::vector<Common::UniqueFunction<void>> commands;
	bool                                      drain = false;
	{
		std::lock_guard lock(m_urgent_mutex);
		commands.swap(m_urgent_commands);
		drain = std::exchange(m_urgent_drains, 0) != 0;
		m_urgent_pending.store(0, std::memory_order_relaxed);
	}
	if (drain) {
		m_renderer.GetRenderExecutor().InvalidateRenderTargetMemo();
		m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
		if (auto* copies = m_renderer.GetCommandScheduler().HostCopies(); copies != nullptr) {
			copies->Drain();
		}
	}
	for (auto& command: commands) {
		command();
	}
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	if (commands.empty()) {
		return;
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
#if defined(ANYPS5_KYTY)
	NoteFrameSubmitted();
#endif
}

#if defined(ANYPS5_KYTY)
ptrdiff_t GuestGpu::SuspendPointDepth() {
	static const ptrdiff_t depth = [] {
		constexpr ptrdiff_t DefaultDepth = 8;
		const char*         value        = std::getenv("KYTY_SUSPEND_POINT_DEPTH");
		if (value == nullptr || value[0] == '\0') {
			return DefaultDepth;
		}
		char*      end    = nullptr;
		const auto parsed = std::strtol(value, &end, 10);
		if (end == value || *end != '\0' || parsed < 1 || parsed > SuspendPointDepthMax) {
			EXIT("invalid KYTY_SUSPEND_POINT_DEPTH: %s (1 to %td)\n", value, SuspendPointDepthMax);
		}
		return static_cast<ptrdiff_t>(parsed);
	}();
	return depth;
}
#endif

#if defined(ANYPS5_KYTY)
ptrdiff_t GuestGpu::FramesInFlight() {
	static const ptrdiff_t frames = [] {
		const char* value = std::getenv("KYTY_FRAMES_IN_FLIGHT");
		if (value == nullptr || value[0] == '\0') {
			return ptrdiff_t {1};
		}
		char*      end    = nullptr;
		const auto parsed = std::strtol(value, &end, 10);
		if (end == value || *end != '\0' || parsed < 1 || parsed > 8) {
			EXIT("invalid KYTY_FRAMES_IN_FLIGHT: %s (1 to 8)\n", value);
		}
		return static_cast<ptrdiff_t>(parsed);
	}();
	return frames;
}

void GuestGpu::NoteFrameSubmitted() {
	m_frame_submitted.store(true, std::memory_order_release);
}
#endif

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	{
		const Common::FrameCensus::Scope census(Common::FrameCensus::GuestSuspendReady);
		m_suspend_point_ready->acquire();
	}
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
#if defined(ANYPS5_KYTY)
	submission.frame_end = m_frame_submitted.exchange(false, std::memory_order_acq_rel);
	if (submission.frame_end) {
		Common::FrameCensus::CountFrame();
		const Common::FrameCensus::Scope census(Common::FrameCensus::GuestFrameReady);
		Common::FrameCensus::Trace(Common::FrameCensus::TraceGuestFrameEnd);
		m_frame_ready->acquire();
		Common::FrameCensus::Trace(Common::FrameCensus::TraceGuestFrameGo);
	}
#endif
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
		if (m_pipelined) {
			processor->AttachPipeline(this);
		}
	}
	return *processor;
}

uint64_t GuestGpu::EmitOperation(GpuOperation&& operation) {
	const auto sequence = ++m_emitted;
	BdaSubmissionSync::NoteOperation(sequence, operation.processor);
	operation.sequence  = sequence;
	m_operations.Push(std::move(operation));
	return sequence;
}

void GuestGpu::ForgetExecutedWrites() {
	const auto executed = m_executed.Load();
	while (m_pending_count != 0 && m_pending_writes[m_pending_first].sequence <= executed) {
		m_pending_first = (m_pending_first + 1) % PendingWriteCapacity;
		m_pending_count--;
	}
}

void GuestGpu::NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size,
                              const void* value) {
	ForgetExecutedWrites();
	if (sequence <= m_executed.Load()) {
		return;
	}
	if (m_pending_count == PendingWriteCapacity) {
		WaitForExecution(m_pending_writes[m_pending_first].sequence);
		ForgetExecutedWrites();
	}
	auto& write = m_pending_writes[(m_pending_first + m_pending_count) % PendingWriteCapacity];
	write       = {.sequence = sequence, .address = address, .size = size};
	if (value != nullptr && size <= sizeof(write.value)) {
		write.known = true;
		std::memcpy(write.value, value, size);
	}
	m_pending_count++;
}

void GuestGpu::ReadDecisionMemory(const volatile void* address, void* value, size_t size) {
	ForgetExecutedWrites();
	const auto begin = reinterpret_cast<uint64_t>(address);
	const auto end   = begin + size;
	for (size_t i = m_pending_count; i-- > 0;) {
		const auto* write = &m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write->address >= end || write->address + write->size <= begin) {
			continue;
		}
		if (write->known && write->address <= begin && end <= write->address + write->size) {
			std::memcpy(value, write->value + (begin - write->address), size);
			NoteOrderedSequence(write->sequence);
			return;
		}
		WaitForExecution(write->sequence);
		break;
	}
	CopyFromGuest(value, address, size);
}

void GuestGpu::RecordResolvedWrite(uint64_t sequence, uint64_t begin, uint64_t end, uint8_t reason) {
	std::lock_guard lock(m_resolved_writes_mutex);
	AppendResolvedWriteLocked({sequence, begin, end, reason});
}

void GuestGpu::AppendResolvedWriteLocked(ResolvedWrite entry) {
	ResolvedWriteHistory::Append(m_resolved_writes.get(), m_resolved_write_groups.get(), m_resolved_write_total, entry);
}

bool GuestGpu::HasResolvedWriteOverlap(uint64_t executed, uint64_t before_seq, uint64_t begin, uint64_t end,
                                     uint8_t* out_hit_reason, uint64_t* out_hit_seq, bool* out_only_opaque,
                                     bool ignore_ahead_write_data) {
	if (begin >= end) {
		if (out_only_opaque) *out_only_opaque = false;
		return false;
	}
	std::lock_guard lock(m_resolved_writes_mutex);
	auto* stats = m_resolved_write_stats.get();
	const auto scan = [&]<bool indexed, bool counted>() {
		return ResolvedWriteHistory::Find<indexed, counted>(
		    m_resolved_writes.get(), m_resolved_write_groups.get(), m_resolved_write_total, executed, before_seq,
		    begin, end, out_hit_reason, out_hit_seq, out_only_opaque, ignore_ahead_write_data, stats);
	};
	if (!stats) return m_resolved_write_groups ? scan.template operator()<true, false>() : scan.template operator()<false, false>();
	const bool result = m_resolved_write_groups ? scan.template operator()<true, true>() : scan.template operator()<false, true>();
	if ((stats->queries & 65535) == 0) {
		std::fprintf(stderr, "[resolved-write] grouped=%u queries=%" PRIu64 " appended=%" PRIu64
		             " examined=%" PRIu64 " groups=%" PRIu64 " skipped=%" PRIu64 " build_entries=%" PRIu64
		             " index_probes=%" PRIu64 "\n",
		             unsigned(bool(m_resolved_write_groups)), stats->queries, m_resolved_write_total,
		             stats->examined, stats->groups, stats->skipped, stats->build_entries, stats->index_probes);
	}
	return result;
}

void GuestGpu::WaitForOrderedFetch(uint64_t sequence) {
	NoteOrderedSequence(sequence);
	if (WakeOnFetchSequence()) {
		// Each sequence executes once. A late hint needs no cleanup or acknowledgement.
		m_fetch_wake_sequence.store(sequence, std::memory_order_relaxed);
	}
	WaitForExecution(sequence);
}

uint64_t GuestGpu::WaitForSoundFetchSync(uint64_t sequence, uint64_t address, uint64_t size,
                                         uint8_t& out_reason, bool* out_waited_partial) {
	out_reason = 0;
	if (out_waited_partial != nullptr) *out_waited_partial = false;
	if (!m_resolving || sequence == 0) {
		out_reason = 20;
		return sequence;
	}
	if (m_executed.Load() >= sequence) {
		return 0;
	}
	const bool diag_sync2 = SoundFetchSyncDiag() && sequence > 200000 && size >= 512 && size <= 1536;
	const uint64_t t0     = diag_sync2 ? Common::FrameCensus::Now() : 0;
	m_resolved_seq.WaitFor(sequence);
	const uint64_t t1 = diag_sync2 ? Common::FrameCensus::Now() : 0;
	uint64_t executed = m_executed.Load();
	if (executed >= sequence) {
		if (diag_sync2) {
			static uint32_t s2_prints = 0;
			if (s2_prints < 32) {
				++s2_prints;
				std::fprintf(stderr, "[sfs-sync2] seq=%llu sz=%llu res_us=%llu done_after_res=1\n",
				             (unsigned long long)sequence, (unsigned long long)size,
				             (unsigned long long)((t1 - t0) / 1000u));
			}
		}
		return 0;
	}
	const uint64_t end = address + size;
	if (SoundFetchSyncV3()) {
		// The executor owns the host-copy queue's pending write ranges.
		if (m_renderer.GetCommandScheduler().HostCopies() != nullptr) {
			out_reason = 1;
			return sequence;
		}
		uint64_t max_pending_cb = 0;
		ForgetExecutedWrites();
		for (size_t i = 0; i < m_pending_count; ++i) {
			const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
			if (write.sequence <= sequence && write.address < end && address < write.address + write.size) {
				if (write.sequence > max_pending_cb) {
					max_pending_cb = write.sequence;
				}
			}
		}
		uint64_t max_opaque_seq   = 0;
		uint8_t  opaque_reason    = 0;
		uint64_t max_concrete_seq = 0;
		{
			std::lock_guard lock(m_resolved_writes_mutex);
			const uint64_t total = m_resolved_write_total;
			const uint64_t first = total > ResolvedWriteCapacity ? total - ResolvedWriteCapacity : 0;
			if (first > 0 && m_resolved_writes[first % ResolvedWriteCapacity].sequence > executed) {
				out_reason = 19;
				return sequence;
			}
			for (uint64_t i = total; i-- > first;) {
				const auto& entry = m_resolved_writes[i % ResolvedWriteCapacity];
				if (entry.sequence <= executed) {
					break;
				}
				if (entry.sequence > sequence) {
					continue;
				}
				if (entry.reason != 0 && entry.reason != 100 && entry.reason != 101) {
					if (entry.sequence > max_opaque_seq) {
						max_opaque_seq = entry.sequence;
						opaque_reason  = entry.reason;
					}
				} else if (entry.begin < end && address < entry.end) {
					if (entry.sequence > max_concrete_seq) {
						max_concrete_seq = entry.sequence;
					}
				}
			}
		}
		const uint64_t wait_first = std::max({max_pending_cb, max_opaque_seq, max_concrete_seq});
		uint64_t       wf_us      = 0;
		if (wait_first > executed) {
			out_reason = (max_pending_cb == wait_first)     ? 1
			             : (max_concrete_seq == wait_first) ? 2
			                                                : opaque_reason;
			const bool want_preempt = (max_concrete_seq == wait_first) && size != 0 && size <= 64ull * 1024ull;
			if (want_preempt) {
				m_urgent_fetch_addr.store(address, std::memory_order_relaxed);
				m_urgent_fetch_size.store(size, std::memory_order_relaxed);
				m_urgent_fetch_seq.store(wait_first, std::memory_order_release);
			}
			if (wait_first >= sequence) {
				if (diag_sync2) {
					static uint32_t s2_prints = 0;
					if (s2_prints < 32) {
						++s2_prints;
						std::fprintf(stderr,
						             "[sfs-sync2] seq=%llu exec=%llu sz=%llu res_us=%llu FULL wf=%llu reason=%u pcb=%llu opq=%llu(r=%u) conc=%llu\n",
						             (unsigned long long)sequence, (unsigned long long)executed,
						             (unsigned long long)size, (unsigned long long)((t1 - t0) / 1000u),
						             (unsigned long long)wait_first, static_cast<unsigned>(out_reason),
						             (unsigned long long)max_pending_cb, (unsigned long long)max_opaque_seq,
						             static_cast<unsigned>(opaque_reason), (unsigned long long)max_concrete_seq);
					}
				}
				return sequence;
			}
			const uint64_t tw0 = diag_sync2 ? Common::FrameCensus::Now() : 0;
			WaitForOrderedFetch(wait_first);
			if (diag_sync2) wf_us = (Common::FrameCensus::Now() - tw0) / 1000u;
			if (want_preempt) {
				m_urgent_fetch_seq.store(0, std::memory_order_relaxed);
			}
			if (out_waited_partial != nullptr) *out_waited_partial = true;
			executed = m_executed.Load();
			if (executed >= sequence) {
				if (diag_sync2) {
					static uint32_t s2_prints = 0;
					if (s2_prints < 32) {
						++s2_prints;
						std::fprintf(stderr,
						             "[sfs-sync2] seq=%llu sz=%llu res_us=%llu wf_us=%llu PARTIAL_DONE wf=%llu reason=%u pcb=%llu opq=%llu(r=%u) conc=%llu\n",
						             (unsigned long long)sequence, (unsigned long long)size,
						             (unsigned long long)((t1 - t0) / 1000u), (unsigned long long)wf_us,
						             (unsigned long long)wait_first, static_cast<unsigned>(out_reason),
						             (unsigned long long)max_pending_cb, (unsigned long long)max_opaque_seq,
						             static_cast<unsigned>(opaque_reason), (unsigned long long)max_concrete_seq);
					}
				}
				return 0;
			}
		}
		if (diag_sync2) {
			static uint32_t s2_prints = 0;
			if (s2_prints < 32) {
				++s2_prints;
				std::fprintf(stderr,
				             "[sfs-sync2] seq=%llu exec=%llu sz=%llu res_us=%llu wf_us=%llu PASS_WF wf=%llu reason=%u pcb=%llu opq=%llu(r=%u) conc=%llu\n",
				             (unsigned long long)sequence, (unsigned long long)executed,
				             (unsigned long long)size, (unsigned long long)((t1 - t0) / 1000u),
				             (unsigned long long)wf_us, (unsigned long long)wait_first,
				             static_cast<unsigned>(out_reason), (unsigned long long)max_pending_cb,
				             (unsigned long long)max_opaque_seq, static_cast<unsigned>(opaque_reason),
				             (unsigned long long)max_concrete_seq);
			}
		}
		auto&       tex    = m_renderer.GetTextureCache();
		auto&       buf    = m_renderer.GetBufferCache();
		auto&       sched  = m_renderer.GetCommandScheduler();
		if (tex.HasPendingGuestReadback(address, size) || tex.IsRegionGpuModified(address, size)) {
			out_reason = 18;
			return sequence;
		}
		if (sched.HasPendingGuestOperations(address, size)) {
			out_reason = 1;
			return sequence;
		}
		thread_local std::vector<DeferredReadCheck> checks;
		checks.clear();
		{
			std::lock_guard lock(m_resolved_writes_mutex);
			const uint64_t d_total = m_deferred_check_total;
			const uint64_t d_first = d_total > DeferredCheckCapacity ? d_total - DeferredCheckCapacity : 0;
			if (d_first > 0 && m_deferred_checks[d_first % DeferredCheckCapacity].sequence > executed) {
				out_reason = 19;
				return sequence;
			}
			for (uint64_t i = d_total; i-- > d_first;) {
				const auto& dc = m_deferred_checks[i % DeferredCheckCapacity];
				if (dc.sequence <= executed) {
					break;
				}
				if (dc.sequence > sequence) {
					continue;
				}
				checks.push_back(dc);
			}
		}
		uint64_t need_defer_wait = 0;
		for (const auto& dc: checks) {
			if (dc.wait_seq > executed) {
				if (dc.wait_seq >= sequence) {
					out_reason = 22;
					return sequence;
				}
				if (dc.wait_seq > need_defer_wait) {
					need_defer_wait = dc.wait_seq;
				}
			}
		}
		if (need_defer_wait > executed) {
			if (SoundFetchSyncDiag() && sequence > 200000) {
				static uint32_t defer_prints = 0;
				if (defer_prints < 32) {
					++defer_prints;
					uint64_t worst_addr = 0, worst_dc_seq = 0;
					for (const auto& dc: checks) {
						if (dc.wait_seq == need_defer_wait) {
							worst_addr   = dc.address;
							worst_dc_seq = dc.sequence;
							break;
						}
					}
					std::fprintf(stderr,
					             "[sfs-defer-wait] sync_seq=%llu exec=%llu wait_seq=%llu dc_seq=%llu dc_addr=0x%llx fetch=0x%llx+%llu\n",
					             (unsigned long long)sequence, (unsigned long long)executed,
					             (unsigned long long)need_defer_wait, (unsigned long long)worst_dc_seq,
					             (unsigned long long)worst_addr, (unsigned long long)address,
					             (unsigned long long)size);
				}
			}
			WaitForOrderedFetch(need_defer_wait);
			if (out_waited_partial != nullptr) *out_waited_partial = true;
			executed = m_executed.Load();
			if (executed >= sequence) {
				return 0;
			}
		}
		std::array<uint8_t, 64> cur {};
		for (const auto& dc: checks) {
			if (dc.sequence <= executed) {
				continue;
			}
			if (tex.HasPendingGuestReadback(dc.address, dc.size)) {
				out_reason = 22;
				return sequence;
			}
			if (LibKernel::Memory::MayFaultOnGpuRead(dc.address, dc.size) && !buf.NoGpuBytesNow(dc.address, dc.size) &&
			    !buf.IsOrderedPeekCpuSame(dc.address, dc.size)) {
				out_reason = 22;
				return sequence;
			}
			if (sched.HasPendingGuestOperations(dc.address, dc.size)) {
				out_reason = 22;
				return sequence;
			}
			if (!LibKernel::Memory::TryReadBacking(dc.address, cur.data(), dc.size) ||
			    std::memcmp(cur.data(), dc.bytes.data(), dc.size) != 0) {
				out_reason = 22;
				return sequence;
			}
		}
		return 0;
	}
	if (m_renderer.GetTextureCache().HasPendingGuestReadback(address, size)) {
		out_reason = 18;
		return sequence;
	}
	uint64_t       needed = 0;
	ForgetExecutedWrites();
	for (size_t i = 0; i < m_pending_count; ++i) {
		const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write.sequence <= sequence && write.address < end && address < write.address + write.size) {
			if (write.sequence > needed) {
				needed     = write.sequence;
				out_reason = 1; // pending callback write
			}
		}
	}
	{
		std::lock_guard lock(m_resolved_writes_mutex);
		const uint64_t total = m_resolved_write_total;
		const uint64_t first = total > ResolvedWriteCapacity ? total - ResolvedWriteCapacity : 0;
		if (first > 0 && m_resolved_writes[first % ResolvedWriteCapacity].sequence > executed) {
			needed     = sequence;
			out_reason = 19; // ring overflow
		} else {
			for (uint64_t i = total; i-- > first;) {
				const auto& entry = m_resolved_writes[i % ResolvedWriteCapacity];
				if (entry.sequence <= executed) {
					break;
				}
				if (entry.sequence > sequence) {
					continue;
				}
				if (entry.sequence <= needed) {
					break;
				}
				if (entry.begin < end && address < entry.end) {
					needed     = entry.sequence;
					out_reason = entry.reason == 0 ? 2 : ((entry.reason == 100 || entry.reason == 101) ? 1 : entry.reason); // 2 = matched bound write/RT
					break;
				}
			}
		}
	}
	return needed > executed ? needed : 0;
}

void GuestGpu::ExecuteSync(Common::UniqueFunction<void>&& command, bool may_write_opaque) {
	m_gfx_cp->EmitHostCommand(std::move(command), may_write_opaque);
	WaitForExecution();
}

static void EndFetchSyncFrame();

#if defined(ANYPS5_KYTY) && defined(_WIN32)
namespace {

int64_t ExecutorCpu100ns() {
	FILETIME creation, exit_time, kernel, user;
	if (!GetThreadTimes(GetCurrentThread(), &creation, &exit_time, &kernel, &user)) return -1;
	const auto ticks = [](FILETIME t) { return (uint64_t{t.dwHighDateTime} << 32) | t.dwLowDateTime; };
	return static_cast<int64_t>(ticks(kernel) + ticks(user));
}

const char* ExecutionKind(GpuOperationKind kind) {
	switch (kind) {
		case GpuOperationKind::DrawIndex:        return "draw_index";
		case GpuOperationKind::DrawAuto:         return "draw_auto";
		case GpuOperationKind::DrawIndirect:     return "draw_indirect";
		case GpuOperationKind::DispatchDirect:   return "dispatch_direct";
		case GpuOperationKind::DispatchIndirect: return "dispatch_indirect";
		case GpuOperationKind::Callback:         return "callback";
	}
	return "unknown";
}

struct ExecutionTiming {
	uint64_t start_ns, end_ns, sequence, submit;
	int64_t cpu_start, cpu_ns;
	uint32_t queue;
	GpuOperationKind kind;
	const HW::Shader* shaders;
	uintptr_t invoke;
	uint64_t cs, es, gs, ls, hs, ps;
	ExecutorSemaphoreWaits waits;

	void Begin(const GpuOperation& op, uint32_t queue_id) {
		sequence = op.sequence;
		submit = op.submit_id;
		queue = queue_id;
		kind = op.kind;
		shaders = op.state.shaders;
		invoke = reinterpret_cast<uintptr_t>(op.callback.InvokeTarget());
		if (ExecReadTrace::Enabled()) {
			ExecReadTrace::sequence = sequence;
			ExecReadTrace::compute_va = shaders && (kind == GpuOperationKind::DispatchDirect ||
			    kind == GpuOperationKind::DispatchIndirect) ? shaders->GetCs().cs_regs.data_addr : 0;
			ExecReadTrace::callback = kind == GpuOperationKind::Callback ? invoke : 0;
		}
		cpu_start = ExecutorCpu100ns();
		waits = {};
		start_ns = Common::FrameCensus::Now();
		ExecutorSemaphoreWaits::current = &waits;
	}

	bool Finish() {
		ExecutorSemaphoreWaits::current = nullptr;
		if (ExecReadTrace::Enabled()) {
			ExecReadTrace::sequence = ExecReadTrace::compute_va = ExecReadTrace::callback = 0;
		}
		end_ns = Common::FrameCensus::Now();
		// KYTY_EXEC_OP_TIMING_US=n lowers the reporting threshold from 5 ms to n microseconds.
		static const uint64_t threshold_ns = [] {
			const char* value = std::getenv("KYTY_EXEC_OP_TIMING_US");
			const auto  micros = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
			return micros != 0 ? micros * 1000ull : 5'000'000ull;
		}();
		if (end_ns - start_ns <= threshold_ns) return false;
		const int64_t cpu_end = ExecutorCpu100ns();
		cpu_ns = cpu_start >= 0 && cpu_end >= cpu_start ? (cpu_end - cpu_start) * 100 : -1;
		cs = es = gs = ls = hs = ps = 0;
		// Snapshot slots can be reused as soon as the executor publishes this sequence.
		if (shaders && (kind == GpuOperationKind::DispatchDirect || kind == GpuOperationKind::DispatchIndirect)) {
			cs = shaders->GetCs().cs_regs.data_addr;
		} else if (shaders && IsDrawOperation(kind)) {
			const auto& vs = shaders->GetVs();
			es = vs.es_regs.data_addr;
			gs = vs.gs_regs.data_addr;
			ls = vs.ls_regs.data_addr;
			hs = vs.hs_regs.data_addr;
			ps = shaders->GetPs().ps_regs.data_addr;
		}
		return true;
	}

	void Log() const {
		// Registration publishes the map generation after installing the precomputed hash.
		const uint64_t cs_hash = cs != 0 && ShaderMapGeneration() != 0 ? ShaderHashAt(cs) : 0;
		uintptr_t callback_rva = 0;
		if (invoke) {
			static const char renderer_anchor = 0;
			MEMORY_BASIC_INFORMATION target {}, renderer {};
			if (VirtualQuery(reinterpret_cast<const void*>(invoke), &target, sizeof(target)) &&
			    VirtualQuery(&renderer_anchor, &renderer, sizeof(renderer)) &&
			    target.AllocationBase == renderer.AllocationBase) {
				callback_rva = invoke - reinterpret_cast<uintptr_t>(target.AllocationBase);
			}
		}
		std::fprintf(stderr, "[exec-op] pid=%lu tid=%lu start_ns=%" PRIu64 " end_ns=%" PRIu64
		             " cpu_ns=%" PRId64 " seq=%" PRIu64 " queue=%u submit=%" PRIu64 " kind=%s"
		             " cs=0x%" PRIx64 " es=0x%" PRIx64 " gs=0x%" PRIx64 " ls=0x%" PRIx64
		             " hs=0x%" PRIx64 " ps=0x%" PRIx64 " cb_pc=0x%" PRIxPTR " cb_rva=0x%" PRIxPTR
		             " cs_hash=0x%" PRIx64 " wait_count=%" PRIu64 " wait_ns=%" PRIu64 " wait_max_tick=%" PRIu64
		             " wait_loop_count=%" PRIu64 " wait_loop_ns=%" PRIu64 " wait_loop_max_tick=%" PRIu64
		             " es_hash=0x%" PRIx64 " ps_hash=0x%" PRIx64 "\n",
		             GetCurrentProcessId(), GetCurrentThreadId(), start_ns, end_ns, cpu_ns, sequence, queue, submit,
		             ExecutionKind(kind), cs, es, gs, ls, hs, ps, invoke, callback_rva, cs_hash,
		             waits.count, waits.ns, waits.max_tick, waits.loop_count, waits.loop_ns, waits.loop_max_tick,
		             es != 0 && ShaderMapGeneration() != 0 ? ShaderHashAt(es) : 0,
		             ps != 0 && ShaderMapGeneration() != 0 ? ShaderHashAt(ps) : 0);
	}
};
} // namespace
#endif

namespace {

// Follows the game's key sort on the execution thread and finds the whole pass groups that are still queued
// (host_gpu/renderer/sortChain.h).
class SortChainScan {
public:
	// Called for every draw or dispatch the execution thread is about to run itself. Checks it against the
	// sort being followed. True when it opens a segment: it and the operations right behind it in `queue` are
	// whole pass groups first_group..last_group of `plan`, each pass exactly as the schedule says.
	// `before_wait` runs once before the thread starts to wait for more passes: it hands the GPU what is
	// recorded so far, as the thread does whenever it has nothing to run.
	template <typename Queue, typename BeforeWait>
	[[nodiscard]] bool Next(const GpuOperation& operation, Queue& queue, RenderContext& renderer, SortChainPlan& plan,
	                        BeforeWait&& before_wait) {
		auto&    census = SortChain::g_census;
		PassInfo pass;
		if (!Read(operation, pass)) {
			Leave();
			return false;
		}
		if (!m_active || !Accept(m_chain, pass)) {
			// Not the pass the followed sort expects. It may be the first pass of a new sort.
			Leave();
			m_chain = {};
			if (!FirstPass(pass) || !Accept(m_chain, pass)) return false;
			m_active    = true;
			m_wait_left = std::chrono::microseconds(SortChain::WaitMicros());
			census.chains++;
		}
		// The pass starts a group when its place in the sort is a multiple of the list count (the count is
		// not known yet while the first group goes by; the look-ahead finds it).
		const uint32_t place = m_chain.next - 1;
		const bool     opens = place == 0 || (m_chain.lists != 0 && place % m_chain.lists == 0);
		if (opens && Open(operation, pass, queue, renderer, plan, before_wait)) return true;
		census.game_ops++;
		Finish();
		return false;
	}

	// The renderer could not run the segment just opened: its passes run as the game's programs after all.
	void Refused() {
		SortChain::g_census.refused++;
		m_active = false;
	}

private:
	struct PassInfo {
		uint32_t program  = 0; // 1: local merge, 2: transpose
		uint32_t groups_x = 0;
		uint64_t first    = 0; // local merge: the buffer. Transpose: the source.
		uint64_t second   = 0; // transpose: the destination
		uint64_t consts   = 0; // address of the pass constants
		uint32_t c0       = 0;
		uint32_t c1       = 0;
	};

	// How far a sort has come: `next` passes of it are accounted for.
	struct Chain {
		uint32_t                                  lists = 0; // 0 while the first pass group is being counted
		uint32_t                                  next  = 0;
		std::array<uint64_t, SortChain::MaxLists> a {};
		std::array<uint64_t, SortChain::MaxLists> b {};
	};

	[[nodiscard]] static bool FirstPass(const PassInfo& pass) {
		constexpr auto first = SortChain::Schedule()[0];
		return pass.program == 1 && pass.c0 == first.c0 && pass.c1 == first.c1;
	}

	void Leave() {
		if (m_active) SortChain::g_census.broken++;
		m_active = false;
	}

	void Finish() {
		if (m_active && m_chain.lists != 0 && m_chain.next == m_chain.lists * SortChain::Groups) {
			SortChain::g_census.finished++;
			m_active = false;
		}
	}

	// Whether `pass` is the next pass of `chain`; steps the chain over it.
	[[nodiscard]] static bool Accept(Chain& chain, const PassInfo& pass) {
		constexpr auto schedule = SortChain::Schedule();
		if (chain.lists == 0) {
			// The first pass group lasts until a pass other than a first pass, or the first list again.
			if (FirstPass(pass) && chain.next < SortChain::MaxLists && (chain.next == 0 || pass.first != chain.a[0])) {
				chain.a[chain.next++] = pass.first;
				return true;
			}
			if (chain.next == 0) return false;
			chain.lists = chain.next;
		}
		const auto group = chain.next / chain.lists;
		const auto list  = chain.next % chain.lists;
		if (group >= SortChain::Groups) return false;
		const auto& want = schedule[group];
		if ((pass.program == 2) != want.global || pass.c0 != want.c0 || pass.c1 != want.c1) return false;
		if (!want.global) {
			if (pass.first != (want.in_b ? chain.b[list] : chain.a[list])) return false;
		} else if (!want.in_b) {
			// Transpose A -> B. The first one tells which buffer is each list's twin.
			if (pass.groups_x != 32 || pass.first != chain.a[list] || pass.second == 0) return false;
			if (group == 9) {
				chain.b[list] = pass.second;
			} else if (pass.second != chain.b[list]) {
				return false;
			}
		} else if (pass.groups_x != 1 || pass.first != chain.b[list] || pass.second != chain.a[list]) {
			return false;
		}
		chain.next++;
		return true;
	}

	// `operation` (already accepted) starts a pass group. Looks at the queue behind it for the rest of the
	// group and the groups after it.
	// With a wait budget left, it waits for the rest of the sort to be queued: the thread that queues the
	// passes is slower than this one, and nothing behind the sort can be queued before the sort is.
	template <typename Queue, typename BeforeWait>
	[[nodiscard]] bool Open(const GpuOperation& operation, const PassInfo& pass, Queue& queue, RenderContext& renderer,
	                        SortChainPlan& plan, BeforeWait&& before_wait) {
		auto&    census = SortChain::g_census;
		Chain    ahead  = m_chain; // the sort as the queue continues it
		Chain    whole  = {};      // `ahead` at the end of the last whole group
		uint32_t whole_offset = 0; // queued operations up to there
		const uint32_t start  = m_chain.next - 1;
		m_consts[0]           = pass.consts;
		bool                                  waited = false;
		std::chrono::steady_clock::time_point wait_start {};
		const auto peek = [&](uint64_t offset) -> const GpuOperation* {
			const auto* queued = queue.TryPeekAt(offset);
			if (queued != nullptr || m_wait_left.count() <= 0) return queued;
			if (!waited) {
				waited = true;
				before_wait();
				wait_start = std::chrono::steady_clock::now();
			}
			for (uint32_t spins = 0; queued == nullptr; spins++) {
				if ((spins & 31u) == 31u &&
				    (queue.IsStopped() || std::chrono::steady_clock::now() - wait_start >= m_wait_left)) {
					return nullptr;
				}
				Common::SpinPause();
				queued = queue.TryPeekAt(offset);
			}
			return queued;
		};
		const auto at_group_end = [](const Chain& chain) { return chain.lists != 0 && chain.next % chain.lists == 0; };
		if (at_group_end(ahead)) whole = ahead; // a sort of one list
		for (uint32_t offset = 0; offset + 1 < m_consts.size(); offset++) {
			if (ahead.lists != 0 && ahead.next == ahead.lists * SortChain::Groups) break;
			const auto* queued = peek(offset);
			PassInfo    next;
			if (queued == nullptr || queued->after_wait || queued->processor != operation.processor || !Read(*queued, next) ||
			    !Accept(ahead, next)) {
				break;
			}
			m_consts[offset + 1] = next.consts;
			if (at_group_end(ahead)) {
				whole        = ahead;
				whole_offset = offset + 1;
			}
		}
		if (waited) {
			census.waited++;
			const auto spent = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - wait_start);
			census.waited_us += static_cast<uint64_t>(spent.count());
			m_wait_left -= std::min(m_wait_left, spent);
		}
		if (whole.lists == 0) return false;
		const uint32_t first_group = start / whole.lists;
		const uint32_t groups      = whole.next / whole.lists - first_group;
		if (start % whole.lists != 0 || groups < SortChain::MinGroups()) return false;
		const uint32_t last_group = first_group + groups - 1;
		// No two of the buffers may share a byte.
		std::array<uint64_t, 2 * SortChain::MaxLists> all {};
		uint32_t                                      count = 0;
		for (uint32_t i = 0; i < whole.lists; i++) {
			all[count++] = whole.a[i];
			if (whole.b[i] != 0) all[count++] = whole.b[i];
		}
		std::sort(all.begin(), all.begin() + count);
		for (uint32_t i = 1; i < count; i++) {
			if (all[i] - all[i - 1] < SortChain::Bytes) return false;
		}
		{
			// The constants were read from guest memory: that is what the passes would see only while the GPU
			// has not written them.
			Common::LockGuard lock(renderer.GetMutex());
			auto&             cache = renderer.GetBufferCache();
			for (uint32_t n = 0; n <= whole_offset; n++) {
				if (cache.IsRegionGpuModified(m_consts[n], 16)) return false;
			}
		}
		plan             = {};
		plan.lists       = whole.lists;
		plan.first_group = first_group;
		plan.last_group  = last_group;
		plan.a           = whole.a;
		plan.b           = whole.b;
		plan.check       = SortChain::Mode() == 2;
		m_chain          = whole;
		census.segments++;
		census.groups += groups;
		census.native_ops += plan.Operations();
		Finish();
		return true;
	}

	// 0: not a sort program, 1: local merge, 2: transpose.
	[[nodiscard]] uint32_t Program(uint64_t data_addr) {
		const auto generation = ShaderMapGeneration();
		if (generation == 0 || data_addr == 0) return 0;
		if (generation != m_generation) {
			m_generation = generation;
			m_known.fill({});
		}
		auto& known = m_known[(data_addr * 0x9e3779b97f4a7c15ull) >> 58u];
		if (known.first != data_addr) {
			const auto hash = ShaderHashAt(data_addr);
			known = {data_addr, hash == SortChain::LocalShader ? 1u : hash == SortChain::GlobalShader ? 2u : 0u};
		}
		return known.second;
	}

	// A list buffer of 8,192 dwords, exactly as the game describes it.
	[[nodiscard]] static bool ListBuffer(const uint32_t* words, uint64_t& address) {
		address = uint64_t {words[0]} | (uint64_t {words[1] & 0xffffu} << 32u);
		return (words[1] >> 16u) == 0x0004u && words[2] == SortChain::Keys && words[3] == 0x00014204u && address != 0 &&
		       (address & 3u) == 0;
	}

	// The pass `operation` is, when it is one: a direct dispatch of one of the two programs with exactly the
	// group counts, buffers and constants the game's sort uses.
	[[nodiscard]] bool Read(const GpuOperation& operation, PassInfo& pass) {
		if (operation.kind != GpuOperationKind::DispatchDirect || operation.state.shaders == nullptr ||
		    operation.scout_packet != nullptr) {
			return false;
		}
		const auto& d = operation.dispatch;
		if (d.thread_group_z != 1 || !((d.thread_group_x == 16 && d.thread_group_y == 1) ||
		                               (d.thread_group_x == 32 && d.thread_group_y == 1) ||
		                               (d.thread_group_x == 1 && d.thread_group_y == 32)) ||
		    (d.mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
			return false;
		}
		const auto& cs = operation.state.shaders->GetCs();
		pass.program   = Program(cs.cs_regs.data_addr);
		pass.groups_x  = d.thread_group_x;
		const auto*     words  = cs.cs_user_sgpr.value;
		const uint32_t* consts = nullptr;
		if (pass.program == 1) {
			if (d.thread_group_x != 16 || cs.cs_regs.num_thread_x != 512 || cs.cs_regs.num_thread_y != 1 ||
			    cs.cs_regs.num_thread_z != 1 || cs.cs_regs.user_sgpr < 8 || !ListBuffer(words, pass.first)) {
				return false;
			}
			pass.second = 0;
			consts      = words + 4;
		} else if (pass.program == 2) {
			if (d.thread_group_x == 16 || cs.cs_regs.num_thread_x != 16 || cs.cs_regs.num_thread_y != 16 ||
			    cs.cs_regs.num_thread_z != 1 || cs.cs_regs.user_sgpr < 12 || !ListBuffer(words, pass.first) ||
			    !ListBuffer(words + 4, pass.second)) {
				return false;
			}
			consts = words + 8;
		} else {
			return false;
		}
		// The 16 bytes of pass constants.
		pass.consts = uint64_t {consts[0]} | (uint64_t {consts[1] & 0xffffu} << 32u);
		if ((consts[1] >> 16u) != 0x0010u || consts[2] != 1 || consts[3] != 0x0004dfacu || pass.consts == 0 ||
		    (pass.consts & 3u) != 0) {
			return false;
		}
		uint32_t c[2] {};
		if (!LibKernel::Memory::TryReadBacking(pass.consts, c, sizeof(c))) return false;
		pass.c0 = c[0];
		pass.c1 = c[1];
		return true;
	}

	bool                                                          m_active = false;
	Chain                                                         m_chain;
	std::chrono::microseconds                                     m_wait_left {0}; // of the sort being followed
	uint64_t                                                      m_generation = 0;
	std::array<std::pair<uint64_t, uint32_t>, 64>                 m_known {};
	std::array<uint64_t, SortChain::MaxLists * SortChain::Groups> m_consts {};
};

} // namespace

void GuestGpu::ExecutionThread() {
	KYTY_PROFILER_THREAD("Thread_GpuExecute");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Execution);
	g_gpu_thread    = true;
	g_executing_gpu = this;
#if defined(ANYPS5_KYTY)
	PipelineCache::BeginExecuteThread();
#endif
	BdaDirtyRegions::g_translating = true;
	const bool         wake_on_fetch  = WakeOnFetchSequence();
	constexpr uint32_t NotifyInterval = 16;
	uint32_t           unnotified     = 0;
	auto&              operations     = m_resolving ? m_resolved : m_operations;
	// Native key sort (host_gpu/renderer/sortChain.h).
	const uint32_t                 sort_mode = SortChain::Mode();
	std::unique_ptr<SortChainScan> sort_scan = sort_mode != 0 ? std::make_unique<SortChainScan>() : nullptr;
	SortChainPlan                  sort_plan;
	uint32_t                       sort_skip       = 0; // queued passes the native sort has replaced
	uint32_t                       sort_check_left = 0; // check mode: passes of the segment still to run
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	const char* timing_env = std::getenv("KYTY_EXEC_OP_TIMING");
	const bool time_operations = timing_env != nullptr && std::string_view(timing_env) == "1";
	ExecutionTiming timing;
	if (time_operations) {
		std::fprintf(stderr, "[exec-op-config] pid=%lu tid=%lu threshold_ns=5000000\n",
		             GetCurrentProcessId(), GetCurrentThreadId());
	}
#endif
	for (;;) {
		if (m_urgent_pending.load(std::memory_order_relaxed) != 0) {
			const Common::FrameCensus::Scope   census(Common::FrameCensus::ExecUrgent);
			const Common::FrameCensus::SiteTag site("urgent command");
			RunUrgentCommands();
		}
		auto operation = operations.TryPop();
		if (!operation && m_resolving && m_urgent_pending.load(std::memory_order_relaxed) == 0 &&
		    m_urgent_fetch_seq.load(std::memory_order_relaxed) == 0 && !m_operations.Empty()) {
			for (uint32_t s = 0; s < 256 && !operation && !m_operations.Empty() &&
			                     m_urgent_pending.load(std::memory_order_relaxed) == 0 &&
			                     m_urgent_fetch_seq.load(std::memory_order_relaxed) == 0;
			     ++s) {
				Common::SpinPause();
				operation = operations.TryPop();
			}
		}
		if (!operation) {
			m_renderer.IdleBdaPass();
			operation = operations.TryPop();
		}
		if (!operation) {
			if (auto& sched = m_renderer.GetCommandScheduler();
			    sched.Active() && !sched.WouldSkipEmptyFlush()) {
				sched.EndRendering();
				m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
				sched.Flush();
			}
			m_executed.Notify();
			unnotified = 0;
			const Common::FrameCensus::Scope census(Common::FrameCensus::ExecIdle);
			Common::FrameCensus::Trace(Common::FrameCensus::TraceExecIdleBegin);
			operation  = operations.Pop();
			Common::FrameCensus::Trace(Common::FrameCensus::TraceExecIdleEnd);
			if (!operation) {
				if (operations.IsStopped()) {
					break;
				}
				continue;
			}
		}
#if defined(ANYPS5_KYTY) && defined(_WIN32)
		if (time_operations) {
			const auto event_id = static_cast<uint32_t>(operation->processor->m_interrupt_event_id);
			timing.Begin(*operation, event_id == 0 ? 0 : 1 + event_id - ComputeQueueBase);
		}
#endif
		bool sort_replaced = false; // this operation is a pass the native sort already did
		bool sort_first    = false; // this operation opens a segment of a sort
		if (sort_mode != 0) {
			if (sort_skip != 0) {
				--sort_skip;
				sort_replaced = true;
			} else if (sort_check_left != 0) {
				if (--sort_check_left == 0) m_renderer.GetRenderExecutor().SortChainExpectCompare();
			} else if (operation->kind != GpuOperationKind::Callback) {
				const auto before_wait = [&] {
					if (auto& sched = m_renderer.GetCommandScheduler(); sched.Active() && !sched.WouldSkipEmptyFlush()) {
						sched.EndRendering();
						m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
						sched.Flush();
					}
					m_executed.Notify();
					unnotified = 0;
				};
				if (sort_scan->Next(*operation, operations, m_renderer, sort_plan, before_wait)) {
					sort_first = true;
					m_renderer.GetRenderExecutor().SetSortChain(&sort_plan);
					if (sort_plan.check) sort_check_left = sort_plan.Operations() - 1;
				}
				m_renderer.GetRenderExecutor().SortChainReport();
			}
		}
		if (sort_replaced) {
			if (operation->submission_start) {
				m_renderer.GetTextureCache().BeginSubmission();
			}
			m_renderer.NoteOperation(operation->submit_id, operation->after_wait);
			if (operation->resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(RenderExecutor::WaitResolvedDraw(operation->resolved));
			}
		} else {
			if (!m_resolving && operation->kind != GpuOperationKind::Callback) {
				const auto* next = operations.TryPeek();
				operation->stream_in_place = next != nullptr && !IsDrawOperation(next->kind);
			}
			if (operation->submission_start) {
				// What the game wrote for this submission is in memory by now.
				m_renderer.GetTextureCache().BeginSubmission();
			}
			if (operation->kind != GpuOperationKind::Callback) {
				// Draws and dispatches may reuse what an earlier one resolved without looking at each image again.
				m_renderer.GetTextureCache().BeginDraw();
			}
			{
				const auto kind = operation->kind;
				const Common::FrameCensus::Scope census(
				    kind == GpuOperationKind::Callback ? Common::FrameCensus::ExecCallback
				    : kind == GpuOperationKind::DispatchDirect || kind == GpuOperationKind::DispatchIndirect
				        ? Common::FrameCensus::ExecDispatch
				        : Common::FrameCensus::ExecDraw);
				const Common::FrameCensus::SiteTag site(
				    kind == GpuOperationKind::Callback ? "other callback"
				    : kind == GpuOperationKind::DispatchDirect || kind == GpuOperationKind::DispatchIndirect ? "dispatch"
				                                                                                          : "draw");
				operation->processor->Execute(*operation);
			}
			if (sort_first) {
				m_renderer.GetRenderExecutor().SetSortChain(nullptr);
				if (sort_plan.done) {
					sort_skip = sort_plan.Operations() - 1;
				} else if (!sort_plan.check) {
					sort_scan->Refused();
				}
			}
		}
		m_renderer.GetBufferCache().AfterOperation();
		if (Common::FrameCensus::Enabled()) Common::FrameCensus::g_ops.fetch_add(1, std::memory_order_relaxed);
		const auto sequence = operation->sequence;
		operation.reset();
		bool urgent_triggered = false;
		if (const uint64_t u_seq = m_urgent_fetch_seq.load(std::memory_order_acquire);
		    u_seq != 0 && sequence >= u_seq) {
			const uint64_t u_addr = m_urgent_fetch_addr.load(std::memory_order_relaxed);
			const uint64_t u_size = m_urgent_fetch_size.load(std::memory_order_relaxed);
			m_urgent_fetch_seq.store(0, std::memory_order_relaxed);
			m_renderer.GetBufferCache().StartPreemptiveCommandReadback(u_addr, u_size);
			urgent_triggered = true;
		}
#if defined(ANYPS5_KYTY) && defined(_WIN32)
		const bool slow_operation = time_operations && timing.Finish();
#endif
		m_executed.Publish(sequence);
		if (urgent_triggered || (wake_on_fetch && sequence == m_fetch_wake_sequence.load(std::memory_order_relaxed))) {
			m_executed.Notify();
			unnotified = 0;
		}
		if ((sequence & 255u) == 0) {
			Common::FrameCensus::MaybeReport();
			m_renderer.GetBufferCache().LogChurn();
		}
		if ((sequence & 1023u) == 0) {
			BufferCache::LogReadbackSummary();
#if defined(ANYPS5_KYTY)
			CommandProcessor::LogLabelSummary();
#endif
		}
		if (++unnotified >= NotifyInterval) {
			m_executed.Notify();
			unnotified = 0;
		}
#if defined(ANYPS5_KYTY) && defined(_WIN32)
		if (slow_operation) timing.Log();
#endif
	}
	m_executed.Notify();
	g_gpu_thread    = false;
	g_executing_gpu = nullptr;
}

static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets);

namespace {

class ResolveHelper {
public:
	struct Job {
		RenderExecutor::ResolvedDraw* draw           = nullptr;
		const HW::Context*            context        = nullptr;
		const HW::UserConfig*         user_config    = nullptr;
		const HW::Shader*             shaders        = nullptr;
		ShaderIndirectOffsets         offsets        = {};
		bool                          indirect_draw  = false;
		uint64_t                      context_id     = 0;
		uint64_t                      user_config_id = 0;
		uint64_t                      ahead_writes   = 0;
	};

	explicit ResolveHelper(RenderExecutor& executor): m_executor(executor) {
		m_thread = std::jthread([this] { Run(); });
	}
	~ResolveHelper() {
		m_jobs.Stop();
		m_thread.join();
	}
	KYTY_CLASS_NO_COPY(ResolveHelper);

	[[nodiscard]] bool Takes(const HW::Shader& shaders) const {
		return m_pending.load(std::memory_order_acquire) < MaxPending &&
		       m_programs[Slot(shaders)] == ProgramsKey(shaders) && !PipelineCache::AheadGuestWritesPending();
	}
	void Learn(const HW::Shader& shaders, const RenderExecutor::ResolvedDraw* resolved) {
		if (resolved != nullptr) {
			m_programs[Slot(shaders)] = RenderExecutor::ResolvedDrawWritesBuffers(*resolved) ? 0 : ProgramsKey(shaders);
		}
	}
	RenderExecutor::ResolvedDraw* Resolve(const GpuRegisterState& state, const ShaderIndirectOffsets& offsets,
	                                      bool indirect_draw) {
		auto* draw = m_executor.ReserveResolvedDraw(*state.shaders);
		if (draw != nullptr) {
			m_pending.fetch_add(1, std::memory_order_relaxed);
			m_jobs.Push({draw, state.context, state.user_config, state.shaders, offsets, indirect_draw,
			             state.context_id, state.user_config_id, PipelineCache::AheadWritesSequence()});
		}
		return draw;
	}

private:
	static constexpr uint32_t MaxPending = 2;
	static constexpr size_t   ProgramSlots = 4096;

	static uint64_t ProgramsKey(const HW::Shader& shaders) {
		const auto&                   vs = shaders.GetVs();
		const std::array<uint64_t, 5> programs {vs.es_regs.data_addr, vs.ls_regs.data_addr, vs.hs_regs.data_addr,
		                                        vs.gs_regs.data_addr, shaders.GetPs().ps_regs.data_addr};
		return XXH3_64bits(programs.data(), sizeof(programs)) | 1u;
	}
	static size_t Slot(const HW::Shader& shaders) {
		return static_cast<size_t>(ProgramsKey(shaders) >> 20u) & (ProgramSlots - 1);
	}

	void Run() {
		KYTY_PROFILER_THREAD("Thread_GpuResolveHelper");
		Config::ConfigureGpuStageThread(Config::GpuStageThread::ResolveHelper);
		PipelineCache::BeginAheadThread(1);
		for (;;) {
			auto job = m_jobs.TryPop();
			if (!job) {
				job = m_jobs.Pop();
				if (!job) {
					if (m_jobs.IsStopped()) {
						break;
					}
					continue;
				}
			}
			PipelineCache::SyncAheadWrites(job->ahead_writes);
			m_executor.ResolveDrawInto(*job->draw, *job->context, *job->user_config, *job->shaders, job->offsets,
			                           job->indirect_draw, job->context_id, job->user_config_id);
			m_pending.fetch_sub(1, std::memory_order_release);
		}
	}

	RenderExecutor&             m_executor;
	Common::SpscQueue<Job>      m_jobs {64};
	std::atomic<uint32_t>       m_pending {0};
	std::vector<uint64_t>       m_programs = std::vector<uint64_t>(ProgramSlots);
	std::jthread                m_thread;
};

}

void GuestGpu::ResolveThread() {
	KYTY_PROFILER_THREAD("Thread_GpuResolve");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Resolve);
	auto& executor = m_renderer.GetRenderExecutor();
	std::optional<ResolveHelper> helper;
#if defined(ANYPS5_KYTY)
	if (Config::ResolveHelperEnabled() || PipelineCache::NarrowProgramLock()) {
		PipelineCache::BeginAheadThread(0);
	}
	if (Config::ResolveHelperEnabled()) {
		helper.emplace(executor);
	}
#else
	if (Config::ResolveHelperEnabled()) {
		PipelineCache::BeginAheadThread(0);
		helper.emplace(executor);
	}
#endif
	std::vector<RenderExecutor::ResolvedWriteRange> write_ranges;
	std::vector<ReadCheckChunk>                     read_ranges;
	std::vector<std::pair<uint64_t, uint64_t>>      unres_writes;
	std::vector<ReadCheckChunk>                     unres_reads;
	Scout::WriteInspect                             table_write_inspect;
	write_ranges.reserve(32);
	read_ranges.reserve(64);
	unres_writes.reserve(32);
	unres_reads.reserve(64);
	table_write_inspect.writes.reserve(16);
	table_write_inspect.reads.reserve(32);
	const bool track_writes = SoundFetchSyncEnabled();
	const bool sound_v2     = SoundFetchSyncV2();
	const bool sound_v3     = SoundFetchSyncV3();
	const bool sound_diag   = SoundFetchSyncDiag();
	uint64_t   diag_prints  = 0;
	for (;;) {
		auto operation = m_operations.TryPop();
		if (!operation) {
			const Common::FrameCensus::Scope census(Common::FrameCensus::ResolveIdle);
			operation = m_operations.Pop();
			if (!operation) {
				break;
			}
		}
		const auto resolve_started = Common::FrameCensus::Enabled() ? Common::FrameCensus::Now() : 0;
		if (operation->kind == GpuOperationKind::Callback) {
			const auto& write = operation->guest_write;
			if (write.dwords != 0 && write.data != nullptr) {
				PipelineCache::NoteAheadGuestWrite(operation->sequence, write.address,
				                                   std::span(write.data, write.dwords),
				                                   write.one_address);
			}
		} else {
			PipelineCache::RetireAheadGuestWrites(m_executed.Load());
		}
		uint32_t table_hint = 0;
		bool     skip_draw_ro = false;
		if (operation->kind == GpuOperationKind::DrawIndex || operation->kind == GpuOperationKind::DrawIndirect) {
			table_hint = executor.TableHint(*operation->state.shaders);
			if ((table_hint & 1u) != 0 && Scout::Mode() == 3 && Scout::Running()) {
				const auto& shaders = *operation->state.shaders;
				const auto& vs      = shaders.GetVs();
				const auto& ps      = shaders.GetPs();
				int32_t     start   = -1;
				if (operation->kind == GpuOperationKind::DrawIndirect) {
					ShaderIndirectOffsets offsets;
					if (IndirectDrawOffsets(operation->draw_indirect.registers, offsets) &&
					    (offsets.vertex != ShaderIndirectOffsets::None || offsets.instance != ShaderIndirectOffsets::None))
						start = static_cast<int32_t>(uint32_t {offsets.instance} << 8u | offsets.vertex);
				}
				const std::array<uint64_t, 3> key {vs.es_regs.data_addr, ps.ps_regs.data_addr, static_cast<uint32_t>(start)};
				auto& ticket = m_table_tickets[m_table_ticket_next & (TableTicketRing - 1)];
				if (Scout::EvaluateAhead(
				        key, XXH3_64bits(key.data(), sizeof(key)),
				        {vs.gs_user_sgpr.value, std::min<uint32_t>(vs.gs_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				        {ps.ps_user_sgpr.value, std::min<uint32_t>(ps.ps_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				        ticket)) {
					operation->table_ticket = &ticket;
					m_table_ticket_next++;
				}
			}
		}
		const uint64_t executed_before = track_writes ? m_executed.Load() : 0;
		const bool draw_table_skip = (operation->kind == GpuOperationKind::DrawIndex ||
		                              operation->kind == GpuOperationKind::DrawIndirect) &&
		                             (table_hint == 1u || executor.NativeXprLikely(*operation->state.shaders));
		const bool draw_table_ro =
		    draw_table_skip &&
		    (executor.NativeXprLikely(*operation->state.shaders) ||
		     (table_hint == 1u && executor.TableDrawReadOnly(*operation->state.shaders)));
		if (draw_table_skip && (!track_writes || draw_table_ro)) {
			skip_draw_ro = draw_table_ro;
		} else if (operation->kind == GpuOperationKind::DrawIndex ||
		           operation->kind == GpuOperationKind::DrawAuto) {
			if (helper && helper->Takes(*operation->state.shaders)) {
				operation->resolved = helper->Resolve(operation->state, {}, false);
			} else {
				operation->resolved =
				    executor.ResolveDrawAhead(*operation->state.context, *operation->state.user_config,
				                              *operation->state.shaders, {}, false, operation->state.context_id,
				                              operation->state.user_config_id);
				if (helper) {
					helper->Learn(*operation->state.shaders, operation->resolved);
				}
			}
		} else if (operation->kind == GpuOperationKind::DrawIndirect) {
			ShaderIndirectOffsets offsets;
			if (IndirectDrawOffsets(operation->draw_indirect.registers, offsets)) {
				if (helper && helper->Takes(*operation->state.shaders)) {
					operation->resolved = helper->Resolve(operation->state, offsets, true);
				} else {
					operation->resolved = executor.ResolveDrawAhead(
					    *operation->state.context, *operation->state.user_config,
					    *operation->state.shaders, offsets, true, operation->state.context_id,
					    operation->state.user_config_id);
					if (helper) {
						helper->Learn(*operation->state.shaders, operation->resolved);
					}
				}
			}
		} else if (operation->kind == GpuOperationKind::DispatchDirect ||
		           operation->kind == GpuOperationKind::DispatchIndirect) {
			const auto&    cs   = operation->state.shaders->GetCs();
			const uint32_t hint = (operation->kind == GpuOperationKind::DispatchDirect ||
			                       (operation->dispatch.mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) == 0) &&
			                              Scout::Mode() == 3 && Scout::Running()
			                          ? executor.TableDispatchHint(cs)
			                          : 0u;
			table_write_inspect.valid = false;
			if ((hint & 1u) != 0) {
				const std::array<uint64_t, 3> key {cs.cs_regs.data_addr, 0, 0xffffffffu};
				auto& ticket = m_table_tickets[m_table_ticket_next & (TableTicketRing - 1)];
				if (Scout::EvaluateAhead(key, XXH3_64bits(key.data(), sizeof(key)),
				                         {cs.cs_user_sgpr.value, std::min<uint32_t>(cs.cs_regs.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				                         {}, ticket,
				                         (track_writes && sound_v2 && hint == 1u) ? &table_write_inspect : nullptr)) {
					operation->table_ticket = &ticket;
					m_table_ticket_next++;
				}
			}
			if (hint == 1u && (!track_writes || sound_v2)) {
			} else if (operation->kind == GpuOperationKind::DispatchDirect) {
				const uint32_t groups[] = {operation->dispatch.thread_group_x,
				                           operation->dispatch.thread_group_y,
				                           operation->dispatch.thread_group_z};
				operation->resolved = executor.ResolveDispatchAhead(
				    *operation->state.context, *operation->state.shaders, groups,
				    operation->dispatch.mode, operation->processor->IsAsyncComputeQueue());
			} else {
				operation->resolved = executor.ResolveIndirectDispatchAhead(
				    *operation->state.context, *operation->state.shaders, operation->dispatch.mode,
				    operation->dispatch.args_addr,
				    operation->processor->IsAsyncComputeQueue());
			}
		}
		if (track_writes) {
			const auto seq = operation->sequence;
			constexpr uint64_t DiagMinSeq = 200000;
			const auto reads_stale_code = [&](uint64_t begin, uint64_t end, uint64_t sh_hash, uint8_t tag,
			                                  bool can_defer, bool& out_deferred, uint64_t& out_defer_wait,
			                                  bool used_ahead_writes = false) -> uint8_t {
				const uint64_t sz = end - begin;
				if (m_renderer.GetTextureCache().HasPendingGuestReadback(begin, sz)) {
					if (sound_diag && seq > DiagMinSeq && diag_prints < 64) {
						++diag_prints;
						std::fprintf(stderr, "[sfs-diag] seq=%llu rd_gpu(tex) sh=%016llx addr=0x%llx sz=%llu tag=%u\n",
						             (unsigned long long)seq, (unsigned long long)sh_hash,
						             (unsigned long long)begin, (unsigned long long)sz, static_cast<unsigned>(tag));
					}
					return 21;
				}
				const bool ordered_cpu_same = m_renderer.GetBufferCache().IsOrderedPeekCpuSame(begin, sz);
				const bool ahead_covered =
				    used_ahead_writes && PipelineCache::AheadGuestWritesCover(begin, sz);
				if (!ahead_covered && LibKernel::Memory::MayFaultOnGpuRead(begin, sz) &&
				    !m_renderer.GetBufferCache().NoGpuBytesNow(begin, sz) && !ordered_cpu_same) {
					if (sound_diag && seq > DiagMinSeq && diag_prints < 64) {
						++diag_prints;
						std::fprintf(stderr, "[sfs-diag] seq=%llu rd_gpu(buf) sh=%016llx addr=0x%llx sz=%llu tag=%u\n",
						             (unsigned long long)seq, (unsigned long long)sh_hash,
						             (unsigned long long)begin, (unsigned long long)sz, static_cast<unsigned>(tag));
					}
					return 21;
				}
				uint8_t  hit_reason  = 0;
				uint64_t hit_seq     = 0;
				bool     only_opaque = false;
				if (HasResolvedWriteOverlap(executed_before, seq, begin, end, &hit_reason, &hit_seq, &only_opaque,
				                            used_ahead_writes)) {
					if (!only_opaque && hit_reason == 0 && ordered_cpu_same) {
						return 0;
					}
					if (sound_v3 && can_defer && sz <= 64u && (only_opaque || hit_reason == 0)) {
						out_deferred = true;
						if (!only_opaque && hit_seq > out_defer_wait) {
							out_defer_wait = hit_seq;
						}
						return 0;
					}
					if (sound_diag && seq > DiagMinSeq && diag_prints < 64) {
						++diag_prints;
						std::fprintf(stderr,
						             "[sfs-diag] seq=%llu rd_ovl sh=%016llx addr=0x%llx sz=%llu tag=%u hit_seq=%llu hit_reason=%u opq=%u\n",
						             (unsigned long long)seq, (unsigned long long)sh_hash,
						             (unsigned long long)begin, (unsigned long long)sz, static_cast<unsigned>(tag),
						             (unsigned long long)hit_seq, static_cast<unsigned>(hit_reason),
						             only_opaque ? 1u : 0u);
					}
					return 22;
				}
				return 0;
			};
			if (operation->kind == GpuOperationKind::Callback) {
				if (operation->may_write_opaque) {
					if (sound_diag && seq > DiagMinSeq && diag_prints < 64) {
						++diag_prints;
						std::fprintf(stderr, "[sfs-diag] seq=%llu opq_cb drain=%u\n",
						             (unsigned long long)seq, operation->drain_copies ? 1u : 0u);
					}
					RecordResolvedWrite(seq, 0, UINT64_MAX, 3); // opaque callback
				} else {
					const uint8_t cb_reason =
					    (operation->guest_write.dwords != 0 && operation->guest_write.data != nullptr) ? 101u : 100u;
					if (operation->cb_write_begin < operation->cb_write_end) {
						RecordResolvedWrite(seq, operation->cb_write_begin, operation->cb_write_end, cb_reason);
					}
					if (operation->cb_extra_writes != nullptr) {
						std::lock_guard lock(m_resolved_writes_mutex);
						for (const auto& [wb, we]: *operation->cb_extra_writes) {
							if (wb < we) {
								AppendResolvedWriteLocked({seq, wb, we, 100});
							}
						}
					}
				}
			} else {
				const bool is_draw = IsDrawOperation(operation->kind);
				if (is_draw && operation->state.context != nullptr) {
					const auto&    ctx  = *operation->state.context;
					const uint32_t mask = ctx.GetRenderTargetMask();
					for (uint32_t slot = 0; slot < 8u; ++slot) {
						if (((mask >> (slot * 4u)) & 0xfu) == 0) continue;
						const auto& rt = ctx.GetRenderTarget(slot);
						if (rt.base.addr != 0) {
							const uint64_t w   = uint64_t {rt.attrib2.width} + 1u;
							const uint64_t h   = uint64_t {rt.attrib2.height} + 1u;
							uint64_t       bpp = 8u;
							switch (rt.info.format) {
								case Prospero::ChannelLayout::k8: bpp = 1u; break;
								case Prospero::ChannelLayout::k16:
								case Prospero::ChannelLayout::k8_8:
								case Prospero::ChannelLayout::k5_6_5:
								case Prospero::ChannelLayout::k5_5_5_1:
								case Prospero::ChannelLayout::k1_5_5_5:
								case Prospero::ChannelLayout::k4_4_4_4: bpp = 2u; break;
								case Prospero::ChannelLayout::k32:
								case Prospero::ChannelLayout::k16_16:
								case Prospero::ChannelLayout::k11_11_10:
								case Prospero::ChannelLayout::k10_11_11:
								case Prospero::ChannelLayout::k2_10_10_10:
								case Prospero::ChannelLayout::k10_10_10_2:
								case Prospero::ChannelLayout::k8_8_8_8:
								case Prospero::ChannelLayout::k10_10_10_2Float:
								case Prospero::ChannelLayout::k9_9_9_5: bpp = 4u; break;
								case Prospero::ChannelLayout::k32_32:
								case Prospero::ChannelLayout::k16_16_16_16: bpp = 8u; break;
								case Prospero::ChannelLayout::k32_32_32:
								case Prospero::ChannelLayout::k32_32_32_32: bpp = 16u; break;
								default: bpp = 8u; break;
							}
							const uint64_t slices = std::max<uint64_t>(
							    uint64_t {rt.view.last_array_slice_index} + 1u, 1u);
							const uint64_t samples = uint64_t {1u} << std::min<uint32_t>(rt.attrib.num_samples, 3u);
							const uint64_t raw     = w * h * slices * samples * bpp;
							const uint64_t est     = std::clamp<uint64_t>(raw + (raw >> 1u), 64ull << 10u, 64ull << 20u);
							RecordResolvedWrite(seq, rt.base.addr, rt.base.addr + est, 0);
						}
					}
					const auto& db = ctx.GetDepthRenderTarget();
					if (db.z_write_base_addr != 0) {
						const uint64_t w      = db.size.valid ? uint64_t {db.size.x_max} + 1u : 2560ull;
						const uint64_t h      = db.size.valid ? uint64_t {db.size.y_max} + 1u : 1440ull;
						const uint64_t slices = std::max<uint64_t>(uint64_t {db.depth_view.slice_max} + 1u, 1u);
						const uint64_t raw    = w * h * slices * 4u;
						const uint64_t est    = std::clamp<uint64_t>(raw + (raw >> 1u), 64ull << 10u, 32ull << 20u);
						RecordResolvedWrite(seq, db.z_write_base_addr, db.z_write_base_addr + est, 0);
					}
					if (db.stencil_write_base_addr != 0) {
						const uint64_t w      = db.size.valid ? uint64_t {db.size.x_max} + 1u : 2560ull;
						const uint64_t h      = db.size.valid ? uint64_t {db.size.y_max} + 1u : 1440ull;
						const uint64_t slices = std::max<uint64_t>(uint64_t {db.depth_view.slice_max} + 1u, 1u);
						const uint64_t raw    = w * h * slices;
						const uint64_t est    = std::clamp<uint64_t>(raw + (raw >> 1u), 64ull << 10u, 8ull << 20u);
						RecordResolvedWrite(seq, db.stencil_write_base_addr, db.stencil_write_base_addr + est, 0);
					}
				}
				if (!skip_draw_ro) {
					if (operation->resolved == nullptr) {
						if (!is_draw && operation->state.shaders != nullptr) {
							bool used_table_fast = false;
							if (sound_v2 && table_write_inspect.valid && !table_write_inspect.opaque) {
								uint8_t        tstatus     = 0;
								bool           tdeferred   = false;
								uint64_t       tdefer_wait = 0;
								const uint64_t sh_addr     = operation->state.shaders->GetCs().cs_regs.data_addr;
								bool           all_bytes   = true;
								for (const auto& rr: table_write_inspect.reads) {
									if (!rr.has_bytes || rr.end - rr.begin > 64u) {
										all_bytes = false;
										break;
									}
								}
								for (const auto& rr: table_write_inspect.reads) {
									if (const auto rc = reads_stale_code(rr.begin, rr.end, sh_addr, 8u, all_bytes,
									                                     tdeferred, tdefer_wait);
									    rc != 0) {
										tstatus = rc;
										break;
									}
								}
								if (!(tstatus == 22 && PipelineCache::AheadGuestWritesPending())) {
									used_table_fast = true;
									if (tstatus != 0) {
										RecordResolvedWrite(seq, 0, UINT64_MAX, tstatus);
									} else if (!table_write_inspect.writes.empty() || tdeferred) {
										std::lock_guard lock(m_resolved_writes_mutex);
										for (const auto& [wb, we]: table_write_inspect.writes) {
											AppendResolvedWriteLocked({seq, wb, we, 0});
										}
										if (tdeferred) {
											for (const auto& rr: table_write_inspect.reads) {
												auto& dc    = m_deferred_checks[m_deferred_check_total % DeferredCheckCapacity];
												dc.sequence = seq;
												dc.wait_seq = tdefer_wait;
												dc.address  = rr.begin;
												dc.size     = static_cast<uint32_t>(rr.end - rr.begin);
												dc.bytes    = rr.bytes;
												++m_deferred_check_total;
											}
										}
									}
								}
							}
							if (!used_table_fast) {
								unres_writes.clear();
								unres_reads.clear();
								const uint32_t groups[] = {operation->dispatch.thread_group_x,
								                           operation->dispatch.thread_group_y,
								                           operation->dispatch.thread_group_z};
								const uint64_t args_addr = operation->kind == GpuOperationKind::DispatchIndirect
								                               ? operation->dispatch.args_addr
								                               : 0ull;
								uint64_t sh_hash     = 0;
								bool     udeferred   = false;
								uint64_t udefer_wait = 0;
								uint8_t  ustatus     = executor.InspectUnresolvedComputeWrites(
								    operation->state.shaders->GetCs(), groups, operation->dispatch.mode, args_addr,
								    operation->processor->IsAsyncComputeQueue(), unres_writes, unres_reads,
								    sound_v2, &sh_hash);
								if (ustatus == 0 && !unres_reads.empty()) {
									bool all_bytes = true;
									for (const auto& r: unres_reads) {
										if (!r.has_bytes || r.end - r.begin > 64u) {
											all_bytes = false;
											break;
										}
									}
									for (const auto& r: unres_reads) {
										if (const auto rc = reads_stale_code(r.begin, r.end, sh_hash,
										                                     static_cast<uint8_t>(16u | r.tag), all_bytes,
										                                     udeferred, udefer_wait, true);
										    rc != 0) {
											ustatus = rc;
											break;
										}
									}
								}
								if (ustatus != 0) {
									if (sound_diag && seq > DiagMinSeq && diag_prints < 64 && ustatus != 21 &&
									    ustatus != 22) {
										++diag_prints;
										std::fprintf(stderr, "[sfs-diag] seq=%llu unres_cs reason=%u sh=%016llx\n",
										             (unsigned long long)seq, static_cast<unsigned>(ustatus),
										             (unsigned long long)sh_hash);
									}
									RecordResolvedWrite(seq, 0, UINT64_MAX, ustatus);
								} else if (!unres_writes.empty() || udeferred) {
									std::lock_guard lock(m_resolved_writes_mutex);
									for (const auto& [wb, we]: unres_writes) {
										AppendResolvedWriteLocked({seq, wb, we, 0});
									}
									if (udeferred) {
										for (const auto& r: unres_reads) {
											auto& dc    = m_deferred_checks[m_deferred_check_total % DeferredCheckCapacity];
											dc.sequence = seq;
											dc.wait_seq = udefer_wait;
											dc.address  = r.begin;
											dc.size     = static_cast<uint32_t>(r.end - r.begin);
											dc.bytes    = r.bytes;
											++m_deferred_check_total;
										}
									}
								}
							}
						} else if (sound_v2 && is_draw && operation->state.shaders != nullptr &&
						           (executor.TableDrawReadOnly(*operation->state.shaders) ||
						            executor.NativeXprLikely(*operation->state.shaders) ||
						            executor.ExecutedDrawReadOnly(*operation->state.shaders))) {
							// Draw only writes to color/depth RTs, already recorded above.
						} else {
							if (sound_diag && seq > DiagMinSeq && diag_prints < 64) {
								++diag_prints;
								std::fprintf(stderr, "[sfs-diag] seq=%llu unres_%s kind=%u hint=%u vs=0x%llx ps=0x%llx\n",
								             (unsigned long long)seq, is_draw ? "draw" : "dp",
								             static_cast<unsigned>(operation->kind),
								             static_cast<unsigned>(table_hint),
								             (unsigned long long)(operation->state.shaders != nullptr
								                                      ? operation->state.shaders->GetVs().es_regs.data_addr
								                                      : 0ull),
								             (unsigned long long)(operation->state.shaders != nullptr
								                                      ? operation->state.shaders->GetPs().ps_regs.data_addr
								                                      : 0ull));
							}
							RecordResolvedWrite(seq, 0, UINT64_MAX, is_draw ? 4 : 5);
						}
					} else {
						write_ranges.clear();
						read_ranges.clear();
						const auto status = RenderExecutor::InspectResolvedWrites(
						    *operation->resolved, write_ranges, read_ranges, sound_v2);
						uint8_t  fail_code   = status == RenderExecutor::ResolvedWriteStatus::Clean
						                           ? 0
						                           : static_cast<uint8_t>(5 + static_cast<uint8_t>(status));
						bool     rdeferred   = false;
						uint64_t rdefer_wait = 0;
						if (fail_code == 0 && !read_ranges.empty()) {
							const uint64_t sh_hash = !is_draw && operation->state.shaders != nullptr
							                             ? operation->state.shaders->GetCs().cs_regs.data_addr
							                             : 0ull;
							bool all_bytes = true;
							for (const auto& r: read_ranges) {
								if (!r.has_bytes || r.end - r.begin > 64u) {
									all_bytes = false;
									break;
								}
							}
							for (const auto& r: read_ranges) {
								if (const auto rc = reads_stale_code(r.begin, r.end, sh_hash, r.tag, all_bytes,
								                                     rdeferred, rdefer_wait, true);
								    rc != 0) {
									fail_code = rc;
									break;
								}
							}
						}
						if (fail_code != 0) {
							if (sound_diag && seq > DiagMinSeq && diag_prints < 64 && fail_code != 21 && fail_code != 22) {
								++diag_prints;
								std::fprintf(stderr, "[sfs-diag] seq=%llu res_%s reason=%u\n",
								             (unsigned long long)seq, is_draw ? "draw" : "cs",
								             static_cast<unsigned>(fail_code));
							}
							RecordResolvedWrite(seq, 0, UINT64_MAX, fail_code);
						} else if (!write_ranges.empty() || rdeferred) {
							std::lock_guard lock(m_resolved_writes_mutex);
							for (const auto& r: write_ranges) {
								AppendResolvedWriteLocked({seq, r.begin, r.end, 0});
							}
							if (rdeferred) {
								for (const auto& r: read_ranges) {
									auto& dc    = m_deferred_checks[m_deferred_check_total % DeferredCheckCapacity];
									dc.sequence = seq;
									dc.wait_seq = rdefer_wait;
									dc.address  = r.begin;
									dc.size     = static_cast<uint32_t>(r.end - r.begin);
									dc.bytes    = r.bytes;
									++m_deferred_check_total;
								}
							}
						}
					}
				}
			}
			m_resolved_seq.PublishAndNotify(seq);
		}
		if (operation->kind != GpuOperationKind::Callback) {
			const auto* next = m_operations.TryPeek();
			operation->stream_in_place = next != nullptr && !IsDrawOperation(next->kind);
		}
		if (resolve_started != 0) {
			Common::FrameCensus::Add(Common::FrameCensus::ResolveWork, Common::FrameCensus::Now() - resolve_started);
		}
		const Common::FrameCensus::Scope census(Common::FrameCensus::ResolvePush);
		m_resolved.Push(std::move(*operation));
	}
	helper.reset();
	m_resolved.Stop();
}

void GuestGpu::StopExecution() {
	WaitForExecution();
	m_operations.Stop();
	if (m_resolver.joinable()) {
		m_resolver.join();
	}
	if (m_executor.joinable()) {
		m_executor.join();
	}
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_ctx_dirty    = true;
	m_ucfg_dirty   = true;
	m_sh_ctx_dirty = true;
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances.value              = 1;
	m_num_instances.sequence++;
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
	if (TableContinueEnabled()) {
		if (m_draw_observer == nullptr) m_draw_observer = std::make_unique<DrawStateObserver>();
		m_draw_observer->Invalidate();
	}
}

void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	m_ctx_dirty = true;
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
}

GpuOperation CommandProcessor::MakeOperation(GpuOperationKind kind, bool preserves_gpu_chain) {
	GpuOperation operation;
	operation.kind                = kind;
	operation.processor           = this;
	operation.submit_id           = m_submit_id;
	operation.submission_start    = std::exchange(m_submission_start, false);
	operation.num_instances       = m_num_instances;
	operation.preserves_gpu_chain = preserves_gpu_chain;
	if (!preserves_gpu_chain) {
		operation.after_wait   = std::exchange(m_wait_since_operation, false);
		operation.guest_sync   = std::exchange(m_acquire_since_operation, false) || operation.after_wait;
		operation.flush_before = std::exchange(m_flush_before_op, false);
	} else {
		operation.after_wait   = false;
		operation.guest_sync   = false;
		operation.flush_before = false;
	}
	operation.clean         = m_draw_observer != nullptr &&
	                          (kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawIndirect) &&
	                          m_draw_observer->LastClean();
	if (m_scout_packet != nullptr && (kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	                                  kind == GpuOperationKind::DrawIndirect)) {
		operation.scout_packet   = m_scout_packet;
		operation.scout_sequence = m_scout_sequence;
		operation.scout_ordinal  = m_scout_ordinal;
	}
	if (m_pipeline == nullptr) {
		operation.state = {&m_ctx, &m_ucfg, &m_sh_ctx};
	} else if (kind == GpuOperationKind::Callback) {
		operation.state = m_pipeline->NeutralState();
	} else {
		operation.state = SnapshotState(m_pipeline->NextSequence());
	}
	return operation;
}

template <typename T>
const T* CommandProcessor::Snapshot(SnapshotRing<T>& ring, const T& live, bool& dirty,
                                    uint64_t sequence, uint64_t* id) {
	static_assert(std::is_trivially_copyable_v<T>);
	if (dirty || ring.current == SnapshotRing<T>::Size) {
		if (ring.slots == nullptr) {
			ring.slots = std::make_unique<typename SnapshotRing<T>::Slot[]>(SnapshotRing<T>::Size);
			ring.last_use = std::make_unique<uint64_t[]>(SnapshotRing<T>::Size);
		}
		auto& slot = ring.slots[ring.next];
		m_pipeline->WaitForExecution(ring.last_use[ring.next]);
		slot.value   = live;
		slot.id      = s_snapshot_ids.fetch_add(1, std::memory_order_relaxed) + 1;
		ring.current = ring.next;
		ring.next    = (ring.next + 1) % SnapshotRing<T>::Size;
		dirty        = false;
	}
	ring.last_use[ring.current] = sequence;
	if (id != nullptr) {
		*id = ring.slots[ring.current].id;
	}
	return &ring.slots[ring.current].value;
}

GpuRegisterState CommandProcessor::SnapshotState(uint64_t sequence) {
	GpuRegisterState state;
	state.context     = Snapshot(m_ctx_snapshots, m_ctx, m_ctx_dirty, sequence, &state.context_id);
	state.user_config = Snapshot(m_ucfg_snapshots, m_ucfg, m_ucfg_dirty, sequence, &state.user_config_id);
	state.shaders     = Snapshot(m_sh_ctx_snapshots, m_sh_ctx, m_sh_ctx_dirty, sequence);
	return state;
}

uint64_t CommandProcessor::Emit(GpuOperation&& operation) {
	if (m_pipeline != nullptr) {
		EXIT_IF(operation.kind != GpuOperationKind::Callback &&
		        m_pipeline->NextSequence() !=
		            m_ctx_snapshots.last_use[m_ctx_snapshots.current]);
		return m_pipeline->EmitOperation(std::move(operation));
	}
	Execute(operation);
	return 0;
}

void CommandProcessor::NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size,
                                      const void* value) {
	YieldIfWaitedOn(address, size);
	if (m_interrupt_event_id == 0 && size != 0 && Scout::Running()) Scout::NoteWrite(reinterpret_cast<const void*>(address), static_cast<uint32_t>(std::min<uint64_t>(size, UINT32_MAX)), value);
	if (m_pipeline != nullptr && size != 0) {
		m_pipeline->NoteGuestWrite(sequence, address, size, value);
	}
}

void CommandProcessor::EmitHostCommand(Common::UniqueFunction<void>&& command, bool may_write_opaque) {
	EmitCallback(std::move(command), {}, true, false, may_write_opaque);
}

void CommandProcessor::ReadDecisionMemory(const volatile void* address, void* value,
                                          size_t size) {
	if (m_pipeline != nullptr) {
		m_pipeline->ReadDecisionMemory(address, value, size);
		return;
	}
	CopyFromGuest(value, address, size);
}

uint64_t CommandProcessor::EmitCallback(GpuCallback&& callback, const GpuGuestWrite& write,
                                        bool drain_copies, bool preserves_gpu_chain,
                                        bool may_write_opaque,
                                        uint64_t cb_write_begin, uint64_t cb_write_end,
                                        std::unique_ptr<std::vector<std::pair<uint64_t, uint64_t>>> cb_extra_writes) {
	auto operation             = MakeOperation(GpuOperationKind::Callback, preserves_gpu_chain);
	operation.callback         = std::move(callback);
	operation.guest_write      = write;
	operation.drain_copies     = drain_copies;
	operation.may_write_opaque = may_write_opaque;
	operation.cb_write_begin   = cb_write_begin;
	operation.cb_write_end     = cb_write_end;
	operation.cb_extra_writes  = std::move(cb_extra_writes);
	return Emit(std::move(operation));
}

#if defined(ANYPS5_KYTY)
static bool TimeCallbackDrains() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_HOST_COPY_TIMING");
		return value && std::string_view(value) == "1";
	}();
	return enabled;
}

static bool IdleSubmitEnabled() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_IDLE_SUBMIT");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_IDLE_SUBMIT: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

// KYTY_EARLY_SUBMIT=n (default 24, 0 off): the execution thread also ends its tick once the GPU has nothing queued
// behind the batch it is running and the tick holds n commands or more. The recorder then replays and submits that
// work while the GPU is still busy; the idle check alone ends a tick only after the GPU has run dry, and the GPU
// stays idle through the replay, the submission and the driver's start latency.
static uint64_t EarlySubmitCommands() {
	static const uint64_t commands = [] {
		const char* value = std::getenv("KYTY_EARLY_SUBMIT");
		return value != nullptr ? std::strtoull(value, nullptr, 10) : 24ull;
	}();
	return commands;
}

// KYTY_IDLE_SUBMIT_CALLBACKS=1: the idle check also runs after callbacks (DMA copies, fills, label writes), which
// record GPU work too; a long run of them otherwise keeps finished work from an idle GPU.
static bool IdleSubmitCallbacksEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_IDLE_SUBMIT_CALLBACKS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

static bool SmartCopyDrainEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SMART_COPY_DRAIN");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

static bool AsyncReleaseMemEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_ASYNC_RELEASE_MEM");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

static uint32_t LeanComputeBarriersLevelCp() {
	static const uint32_t level = [] {
		const char* value = std::getenv("KYTY_LEAN_COMPUTE_BARRIERS");
		if (value == nullptr || value[0] < '0' || value[0] > '9') return 0u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	return level != 0 && !Common::SarosAb() ? 0u : level;
}

static uint32_t ElideNoopCallbacksLevel() {
	static const uint32_t level = [] {
		const char* value = std::getenv("KYTY_ELIDE_NOOP_CALLBACKS");
		if (value == nullptr || value[0] < '0' || value[0] > '9') return 0u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	return level;
}

static bool ElideNoopCallbacksEnabled() {
	return ElideNoopCallbacksLevel() >= 1u;
}

static uint32_t CsEventSyncLevel() {
	static const uint32_t level = [] {
		const char* value = std::getenv("KYTY_CS_EVENT_SYNC");
		if (value == nullptr || value[0] < '0' || value[0] > '9') return 0u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	return level;
}

#endif
void CommandProcessor::Execute(GpuOperation& operation) {
	PhysicalJournal::Operation journal_operation(operation.sequence, static_cast<uint32_t>(m_interrupt_event_id));
	PhysicalJournal::Callback journal_callback(operation.kind == GpuOperationKind::Callback);
	EXIT_IF(operation.processor != this);
	if (ElideNoopCallbacksLevel() >= 3u && operation.kind == GpuOperationKind::Callback &&
	    operation.preserves_gpu_chain && !operation.drain_copies && GetScheduler().Active()) {
		m_renderer.NoteOperation(operation.submit_id, operation.after_wait);
		if (operation.callback) {
			operation.callback();
		}
		if (auto& buf_cache = m_renderer.GetBufferCache(); buf_cache.ShouldFlushAfterOperation()) {
			GetScheduler().EndRendering();
			m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
			GetScheduler().Flush();
		}
		if (auto* copies = GetScheduler().HostCopies(); copies != nullptr) {
			(void)copies->Flush();
		}
		return;
	}
	if (operation.scout_packet != nullptr && Scout::Running())
		Scout::NoteDrawAt(operation.scout_packet, operation.scout_sequence, operation.scout_ordinal);
	BindState(operation.state);
	m_renderer.GetRenderExecutor().SetTableTicket(operation.table_ticket);
	m_renderer.NoteOperation(operation.submit_id, operation.after_wait);
	BdaSubmissionSync::BeginOperation(operation.sequence);
	auto& executor = m_renderer.GetRenderExecutor();
	executor.UseContextId(operation.state.context_id, operation.state.user_config_id);
	if (!operation.preserves_gpu_chain) {
		executor.BeginGuestOperation(static_cast<uint32_t>(m_interrupt_event_id),
		                             operation.kind == GpuOperationKind::DispatchDirect ||
		                                 operation.kind == GpuOperationKind::DispatchIndirect,
		                             operation.kind == GpuOperationKind::DrawIndex ||
		                                 operation.kind == GpuOperationKind::DrawAuto ||
		                                 operation.kind == GpuOperationKind::DrawIndirect,
		                             operation.guest_sync, operation.flush_before);
	}
	if (operation.after_wait || operation.flush_before || operation.guest_sync) {
		executor.InvalidateRenderTargetMemo();
	}
	if (operation.kind != GpuOperationKind::DrawIndex &&
	    operation.kind != GpuOperationKind::DrawAuto &&
	    operation.kind != GpuOperationKind::DrawIndirect) {
		if (!operation.preserves_gpu_chain) {
			executor.InvalidateRenderTargetMemo();
		}
		if (auto* copies = GetScheduler().HostCopies();
		    copies != nullptr && operation.kind == GpuOperationKind::Callback &&
		    operation.drain_copies) {
#if defined(ANYPS5_KYTY)
			if (TimeCallbackDrains()) {
				const auto start = std::chrono::steady_clock::now();
				copies->Drain();
				static thread_local uint64_t calls = 0, total_ns = 0;
				total_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
				                std::chrono::steady_clock::now() - start).count();
				if (++calls % 1024 == 0) std::fprintf(stderr, "[kyty-callback-drain] calls=%llu ns=%llu early_copy_batches=%llu\n",
				                    static_cast<unsigned long long>(calls), static_cast<unsigned long long>(total_ns),
				                    static_cast<unsigned long long>(copies->EarlyBatches()));
			} else
#endif
			{
				// A write whose bytes no pending copy reads can go ahead of those copies
				// (KYTY_WRITE_DRAIN_SKIP=1); anything else a callback may do waits for them.
				static const bool skip_writes = [] {
					const char* value = std::getenv("KYTY_WRITE_DRAIN_SKIP");
					return value != nullptr && value[0] == '1';
				}();
				bool        skip  = false;
				const auto& write = operation.guest_write;
				if (skip_writes && write.dwords != 0 && write.data != nullptr) {
					const auto  bytes   = uint64_t {write.one_address ? 1u : write.dwords} * sizeof(uint32_t);
					const auto* backing = LibKernel::Memory::FindBackingPointer(write.address, bytes);
					skip = (backing != nullptr && !copies->MayReadFrom(backing, bytes) &&
					        !copies->MayWriteTo(backing, bytes)) ||
					       (SmartCopyDrainEnabled() && AsyncReleaseMemEnabled() &&
					        (bytes == sizeof(uint32_t) || bytes == sizeof(uint64_t)));
				}
				if (!skip) {
					const Common::FrameCensus::Scope census(Common::FrameCensus::ExecCopyDrain);
					copies->Drain();
					if (copies->HasPendingGuestWrites()) {
						copies->WaitGuestWrites();
					}
				}
			}
		}
	}
	m_renderer.GetBufferCache().SetStreamInPlace(operation.stream_in_place);
#if defined(ANYPS5_KYTY)
	const bool submit_when_idle =
	    IdleSubmitEnabled() && (operation.kind != GpuOperationKind::Callback || IdleSubmitCallbacksEnabled());
#else
	const bool submit_when_idle = false;
#endif
	struct CommitWriteTicks {
		RenderContext& renderer;
		bool           submit_when_idle;
		uint32_t       kind;
		uint64_t       started;
		~CommitWriteTicks() {
			auto& scheduler = renderer.GetCommandScheduler();
			// Frame trace: operations of the execution thread that took 150 us or longer (kind in the top byte,
			// microseconds below), and every submission the execution thread asks for (0: wanted by the buffer
			// cache, 1: the GPU was idle).
			struct TraceLong {
				uint32_t kind;
				uint64_t started;
				~TraceLong() {
					if (started == 0) return;
					const auto micros = (Common::FrameCensus::Now() - started) / 1000u;
					if (micros >= 150u) {
						Common::FrameCensus::Trace(19, (kind << 24u) | static_cast<uint32_t>(std::min<uint64_t>(micros, 0xffffffu)));
					}
				}
			} trace_long {kind, started};
			if (auto& buf_cache = renderer.GetBufferCache(); buf_cache.ShouldFlushAfterOperation()) {
				Common::FrameCensus::Trace(20, 0);
				scheduler.Flush();
			} else if (submit_when_idle) {
				const auto submitted = scheduler.SubmittedTick();
				if (submitted + 1 != scheduler.CurrentTick()) {
					return;
				}
				auto&          master = scheduler.GetMasterSemaphore();
				const uint64_t early  = EarlySubmitCommands();
				const uint64_t behind = scheduler.PreviousSubmittedTick();
				bool           idle   = master.IsFree(submitted);
				if (!idle) {
					static thread_local std::chrono::steady_clock::time_point last_refresh {};
					const auto now = std::chrono::steady_clock::now();
					if (now - last_refresh >= std::chrono::microseconds(25)) {
						last_refresh = now;
						master.Refresh();
						idle = master.IsFree(submitted);
					}
				}
				if (idle) {
					Common::FrameCensus::Trace(20, 1);
					scheduler.Flush();
				} else if (early != 0 && master.IsFree(behind) && scheduler.OpenTickCommands() >= early) {
					Common::FrameCensus::Trace(20, 2);
					scheduler.Flush();
				}
			}
		}
	} commit_write_ticks {m_renderer, submit_when_idle, static_cast<uint32_t>(operation.kind),
	                      Common::FrameCensus::TraceOn() ? Common::FrameCensus::Now() : 0};
	switch (operation.kind) {
		case GpuOperationKind::DrawIndex:
		case GpuOperationKind::DrawAuto: {
			CountDraw();
			executor.UseResolvedDraw(operation.resolved);
			if (operation.kind == GpuOperationKind::DrawIndex) {
				ExecuteDrawIndex(operation, operation.draw_index);
			} else {
				ExecuteDrawAuto(operation, operation.draw_auto);
			}
			executor.UseResolvedDraw(nullptr);
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::DrawIndirect:
			CountDraw();
			executor.UseResolvedDraw(operation.resolved);
			ExecuteDrawIndirect(operation);
			executor.UseResolvedDraw(nullptr);
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		case GpuOperationKind::DispatchDirect: {
			const auto& dispatch = operation.dispatch;
			executor.UseResolvedDraw(operation.resolved);
			ExecuteDispatchDirect(operation, dispatch.thread_group_x, dispatch.thread_group_y,
			                      dispatch.thread_group_z, dispatch.mode);
			executor.UseResolvedDraw(nullptr);
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::DispatchIndirect:
			executor.UseResolvedDraw(operation.resolved);
			ExecuteDispatchIndirect(operation);
			executor.UseResolvedDraw(nullptr);
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		case GpuOperationKind::Callback:
			if (operation.callback) {
				operation.callback();
			}
			break;
	}
	if (auto* copies = GetScheduler().HostCopies(); copies != nullptr) {
		(void)copies->Flush();
	}
}

void CommandProcessor::BindState(const GpuRegisterState& state) {
	GetScheduler().Begin(*state.context, *state.user_config, *state.shaders);
}

void CommandProcessor::BufferInit() {
	if (m_pipeline == nullptr) {
		Emit(MakeOperation(GpuOperationKind::Callback));
	}
}

static uint32_t DeferSubmissionFlushLimit() {
	static const uint32_t limit = [] {
		const char* value = std::getenv("KYTY_DEFER_SUBMISSION_FLUSH");
		if (value == nullptr) return 96u;
		return static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
	}();
	return limit;
}

void CommandProcessor::BufferFlush(bool force) {
	const uint32_t defer_limit = !force ? DeferSubmissionFlushLimit() : 0u;
	if (force || defer_limit == 0u) {
		m_resolve_batch_work = 0;
	}
	if (defer_limit != 0u || ElideNoopCallbacksLevel() >= 3u) {
		EmitCallback([this, defer_limit] {
			auto& sched = GetScheduler();
			if (sched.WouldSkipEmptyFlush()) {
				return;
			}
			if (defer_limit != 0u && !sched.IsCurrentTickPinned() && m_pipeline != nullptr &&
			    m_pipeline->HasQueuedOperations()) {
				const uint32_t work = sched.CurrentTick() == m_batch_tick ? m_batch_work : 0u;
				if (work < defer_limit) {
					const auto submitted = sched.SubmittedTick();
					const bool gpu_idle  = submitted + 1 == sched.CurrentTick() &&
					                       sched.GetMasterSemaphore().IsFree(submitted);
					if (!gpu_idle) {
						return;
					}
				}
			}
			m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
			sched.Flush();
		}, {}, false, true);
		return;
	}
	EmitCallback([this] { GetScheduler().Flush(); }, {}, false);
}

void CommandProcessor::NoteRecordedWork() {
	const auto tick = GetScheduler().CurrentTick();
	if (tick != m_batch_tick) {
		m_batch_tick = tick;
		m_batch_work = 0;
	}
	m_batch_work++;
}

void CommandProcessor::BufferFlushIfBatchReady() {
	constexpr uint32_t MinBatchWork = 64;
	const uint32_t     elide        = ElideNoopCallbacksLevel();
	if (elide >= 2u) {
		if (m_resolve_batch_work < MinBatchWork) {
			return;
		}
		m_resolve_batch_work = 0;
	}
	if (elide >= 3u) {
		EmitCallback([this] {
			if (GetScheduler().CurrentTick() == m_batch_tick && m_batch_work >= MinBatchWork) {
				m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
				GetScheduler().Flush();
			}
		}, {}, false, true);
		return;
	}
	EmitCallback([this] {
		if (GetScheduler().CurrentTick() == m_batch_tick && m_batch_work >= MinBatchWork) {
			GetScheduler().Flush();
		}
	}, {}, false, false);
}

void CommandProcessor::BufferWait() {
	m_resolve_batch_work = 0;
	EmitCallback([this] { GetScheduler().Finish(); });
}

void CommandProcessor::RunGarbageCollector() {
	EmitCallback([this] { m_renderer.RunGarbageCollector(); }, {}, !SmartCopyDrainEnabled());
}

#if defined(ANYPS5_KYTY)
void CommandProcessor::WaitForRewind(bool valid, const uint32_t* control) {
	if (!valid) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->NoteBlockedRewind(reinterpret_cast<uint64_t>(control));
		}
		SuspendPm4();
	} else {
		m_renderer.CollectHotPageWrites();
	}
}
#else
void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	} else {
		m_renderer.CollectHotPageWrites();
	}
}
#endif

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

#if defined(ANYPS5_KYTY)
void GuestGpu::DumpWaitWriteHistory(uint64_t address, uint32_t bytes) {
	// The command processor owns the decision-write ring. Retirement advances its head
	// without erasing the issued range. Inspect the retained entries only on a long wait.
	if (!m_pending_writes || !bytes) return;
	const auto overlaps = [address, bytes](uint64_t base, uint64_t size) {
		return size && (base <= address ? address - base < size : base - address < bytes);
	};
	const auto tail = (m_pending_first + m_pending_count) % PendingWriteCapacity;
	size_t decision_matches = 0;
	uint64_t oldest_sequence = 0;
	for (size_t back = 1; back <= PendingWriteCapacity; ++back) {
		const auto& w = m_pending_writes[(tail + PendingWriteCapacity - back) % PendingWriteCapacity];
		if (!w.sequence) break;
		oldest_sequence = w.sequence;
		if (!overlaps(w.address, w.size)) continue;
		++decision_matches;
		if (decision_matches > 8) continue;
		uint64_t operand = 0;
		if (w.known) std::memcpy(&operand, w.value, sizeof(w.value));
		std::fprintf(stderr, "[wait-write] target=%#" PRIx64 " source=cp seq=%" PRIu64
		             " base=%#" PRIx64 " bytes=%" PRIu64 " known=%u issued_operand=%#" PRIx64 "\n",
		             address, w.sequence, w.address, w.size, unsigned(w.known), operand);
	}
	std::array<ResolvedWrite, 8> recent {};
	uint64_t concrete_matches = 0, opaque_ranges = 0, resolved_total = 0, resolved_oldest = 0;
	if (m_resolved_writes) {
		std::lock_guard lock(m_resolved_writes_mutex);
		resolved_total = m_resolved_write_total;
		const auto retained = std::min<uint64_t>(resolved_total, ResolvedWriteCapacity);
		for (uint64_t back = 1; back <= retained; ++back) {
			const auto& w = m_resolved_writes[(resolved_total - back) % ResolvedWriteCapacity];
			resolved_oldest = w.sequence;
			if (w.begin == 0 && w.end == UINT64_MAX) {
				++opaque_ranges;
			} else if (w.end > w.begin && overlaps(w.begin, w.end - w.begin)) {
				if (concrete_matches < recent.size()) recent[concrete_matches] = w;
				++concrete_matches;
			}
		}
	}
	for (size_t i = 0; i < std::min<uint64_t>(concrete_matches, recent.size()); ++i) {
		const auto& w = recent[i];
		std::fprintf(stderr, "[wait-write] target=%#" PRIx64 " source=resolver seq=%" PRIu64
		             " base=%#" PRIx64 " bytes=%" PRIu64 " reason=%u\n",
		             address, w.sequence, w.begin, w.end - w.begin, unsigned(w.reason));
	}
	std::fprintf(stderr, "[wait-write] target=%#" PRIx64 " cp_matches=%zu cp_oldest_seq=%" PRIu64
	             " resolved_matches=%" PRIu64 " resolved_oldest_seq=%" PRIu64 " resolved_total=%" PRIu64
	             " opaque_ranges=%" PRIu64 "\n", address, decision_matches, oldest_sequence,
	             concrete_matches, resolved_oldest, resolved_total, opaque_ranges);
}

// KYTY_WAIT_STALL_LOG=1: reports a wait of the command processor that has not been met for 2 s, with or without the pump.
static bool WaitStallLogEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_WAIT_STALL_LOG");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return enabled;
}

static bool WaitCompletionPumpEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_WAIT_COMPLETION_PUMP");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return enabled;
}

struct WaitPumpState {
	const void* address = nullptr;
	uint64_t ref = 0, mask = 0;
	uint32_t func = 0, bytes = 0;
	std::chrono::steady_clock::time_point first_failure {};
	uint64_t request = 0, sequence = 0;
	unsigned attempts = 0;
	bool result_logged = false;
	bool stall_logged = false;
};
#endif

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	m_wait_since_operation = true;
	const auto value = ReadDecisionValue<T>(addr);
	const bool passed = TestWaitRegMemValue(value, ref, mask, func);
	if (!passed) {
		// What the game writes while this queue waits belongs to the commands after the wait.
		m_submission_start = true;
	}
#if defined(ANYPS5_KYTY)
	if (g_cp_thread && m_pipeline != nullptr && (WaitCompletionPumpEnabled() || WaitStallLogEnabled())) {
		// One CP thread owns these records across its graphics and compute queues.
		using Clock = std::chrono::steady_clock;
		static thread_local std::array<WaitPumpState, GuestGpu::QueueCount> waits {};
		static thread_local Clock::time_point next_request {};
		static thread_local uint64_t serial = 0;
		const auto queue = m_pipeline->m_current_queue;
		auto& wait = waits[queue];
		const bool same = wait.address == addr && wait.ref == ref && wait.mask == mask &&
		                  wait.func == func && wait.bytes == sizeof(T);
		if (WaitStallLogEnabled() && same && !passed && !wait.stall_logged &&
		    Clock::now() - wait.first_failure >= std::chrono::seconds(2)) {
			wait.stall_logged = true;
			auto& s = GetScheduler();
			const auto address = reinterpret_cast<uint64_t>(addr);
			std::fprintf(stderr, "[wait-stall] q=%u at_ns=%" PRIu64 " addr=%#" PRIx64 " bytes=%zu value=%" PRIu64
			             " ref=%" PRIu64 " mask=%" PRIu64 " func=%u seq_emitted=%" PRIu64 " seq_executed=%" PRIu64
			             " next_tick=%" PRIu64 " submitted=%" PRIu64 " known=%" PRIu64 " front=%" PRIu64
			             " depth=%zu writer_id=%" PRIu64 " attempts=%u\n",
			             queue, Common::FrameCensus::Now(), address, sizeof(T), uint64_t(value), uint64_t(ref), uint64_t(mask),
			             func, m_pipeline->NextSequence() - 1, m_pipeline->ExecutedSequence(), s.CurrentTick(), s.SubmittedTick(),
			             s.GetMasterSemaphore().KnownGpuTick(), s.PendingNormalFront(), s.NormalQueueDepth(),
			             s.NewestPendingGuestOperation(address, sizeof(T), 0), wait.attempts);
			Common::ReleaseLabelHistory::Dump(address, sizeof(T));
			m_pipeline->DumpWaitWriteHistory(address, sizeof(T));
		}
		if (same && wait.sequence && (passed || (!wait.result_logged &&
		    m_pipeline->ExecutedSequence() >= wait.sequence))) {
			if (wait.request <= 64) {
				std::fprintf(stderr, "[wait-pump] observe id=%llu q=%u addr=%p value=%llu pass=%u executed=%u\n",
				             static_cast<unsigned long long>(wait.request), queue, static_cast<const void*>(addr),
				             static_cast<unsigned long long>(value), unsigned(passed),
				             unsigned(m_pipeline->ExecutedSequence() >= wait.sequence));
			}
			wait.result_logged = true;
		}
		if (passed) {
			wait = {};
		} else if (!same) {
			wait = {addr, ref, mask, func, sizeof(T), Clock::now()};
		} else if (WaitCompletionPumpEnabled() && wait.attempts < 4 && m_pipeline->ExecutedSequence() == m_pipeline->NextSequence() - 1) {
			const auto now = Clock::now();
			auto& scheduler = GetScheduler();
			if (now >= next_request && now - wait.first_failure >= std::chrono::milliseconds(50) &&
			    scheduler.ReadyNormalFront() != UINT64_MAX) {
				next_request = now + std::chrono::milliseconds(100);
				const auto id = ++serial;
				const auto address = reinterpret_cast<uint64_t>(addr);
				wait.request = id;
				wait.result_logged = false;
				++wait.attempts;
				// Preserve the real wait's dependency flags for the next guest operation.
				// No host-copy drain, opaque write or guest-memory access in this callback.
				wait.sequence = EmitCallback([this, id, address, queue, ref, mask, func] {
					auto& s = GetScheduler();
					const auto front = s.ReadyNormalFront();
					if (!s.Active() || front == UINT64_MAX) return;
					const bool log = id <= 64;
					const auto depth = log ? s.NormalQueueDepth() : 0;
					const auto writer = log ? s.NewestPendingGuestOperation(address, sizeof(T), 0) : 0;
					const auto known = s.GetMasterSemaphore().KnownGpuTick();
					s.PopPendingOperations();
					if (log) {
						const auto left = s.NormalQueueDepth();
						std::fprintf(stderr, "[wait-pump] drain id=%llu q=%u addr=%llx bytes=%zu ref=%llu mask=%llu func=%u front=%llu known=%llu writer_id=%llu depth=%zu left=%zu retired_min=%zu\n",
						             static_cast<unsigned long long>(id), queue, static_cast<unsigned long long>(address),
						             sizeof(T), static_cast<unsigned long long>(ref), static_cast<unsigned long long>(mask),
						             func, static_cast<unsigned long long>(front), static_cast<unsigned long long>(known),
						             static_cast<unsigned long long>(writer), depth, left, depth > left ? depth - left : 0);
					}
				}, {}, false, true, false);
			}
		}
	}
#endif
	if (passed) {
		BdaSubmissionSync::SetInputTime(this, BdaSubmissionSync::NowNs());
		m_renderer.CollectHotPageWrites();
	} else {
		if (g_gpu_state != nullptr) {
#if defined(ANYPS5_KYTY)
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(addr), sizeof(T), ref, mask,
			                             func);
#else
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(addr), sizeof(T));
#endif
		}
		SuspendPm4();
	}
}

void CommandProcessor::YieldIfWaitedOn(uint64_t address, uint64_t size) {
	if (g_gpu_state != nullptr && g_current_execution != nullptr &&
	    g_gpu_state->OtherQueueWaitsOn(address, size)) {
		g_current_execution->m_yield = true;
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
		YieldIfWaitedOn(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
	} else if (*counter == 0) {
		if (g_gpu_state != nullptr) {
#if defined(ANYPS5_KYTY)
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter), 0,
			                             ~uint64_t {0}, 6);
#else
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
#endif
		}
		SuspendPm4();
	} else {
		(*counter)--;
		m_renderer.CollectHotPageWrites();
	}
}

void CommandProcessor::WriteData(uint32_t* dst, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}
	if (dw_num == 0) {
		return;
	}

	const uint64_t write_addr     = reinterpret_cast<uint64_t>(dst);
	const uint64_t write_bytes    = write_one_address ? sizeof(uint32_t) : uint64_t {dw_num} * sizeof(uint32_t);
	const bool     keep_gpu_chain = LeanComputeBarriersLevelCp() >= 2u;
	const auto sequence = EmitCallback([this, dst, src, dw_num, write_one_address, keep_gpu_chain] {
		const Common::FrameCensus::SiteTag site("write data");
		const auto* data  = write_one_address ? src + dw_num - 1 : src;
		const auto  bytes = uint64_t {write_one_address ? 1u : dw_num} * sizeof(uint32_t);
		if (SmartCopyDrainEnabled() && AsyncReleaseMemEnabled() &&
		    (bytes == sizeof(uint32_t) || bytes == sizeof(uint64_t))) {
			if (auto* copies = GetScheduler().HostCopies();
			    copies != nullptr && GuestGpu::IsGpuThread() && !copies->IsIdle()) {
				const auto vaddr    = reinterpret_cast<uint64_t>(dst);
				auto&      buffers  = m_renderer.GetBufferCache();
				const bool valid    = GuestRange {vaddr, bytes}.Valid();
				const bool gpu_page = valid && buffers.IsRegionGpuModified(vaddr, bytes);
				if (void* backing = valid ? LibKernel::Memory::FindWritableBackingPointer(vaddr, bytes) : nullptr;
				    backing != nullptr) {
					const bool may_read  = copies->MayReadFrom(backing, bytes);
					const bool may_write = copies->MayWriteTo(backing, bytes);
					if (may_read && !may_write && (!gpu_page || !buffers.HasGpuDirtyBytes(vaddr, bytes))) {
						if (!gpu_page) {
							m_renderer.PrepareGpuWrite(dst, bytes);
							LibKernel::Memory::NoteEmulatorWrite(vaddr, bytes);
						}
						if (bytes == sizeof(uint32_t)) {
							copies->QueueGuestWrite32(backing, *data);
						} else {
							uint64_t value64 = 0;
							std::memcpy(&value64, data, sizeof(value64));
							copies->QueueGuestWrite64(backing, value64);
						}
						return;
					}
					if (may_read || may_write) {
						copies->Drain();
						copies->WaitGuestWrites();
					}
				} else {
					copies->Drain();
					copies->WaitGuestWrites();
				}
			}
		}
		if (m_renderer.WriteAroundGpuWrites(dst, data, bytes)) {
			LibKernel::Memory::NoteEmulatorWrite(reinterpret_cast<uint64_t>(dst), bytes);
			return;
		}
		if (keep_gpu_chain && m_renderer.GetBufferCache().IsRegionGpuModified(reinterpret_cast<uint64_t>(dst), bytes)) {
			m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
		}
		m_renderer.PrepareGpuWrite(dst, bytes);
		auto* output = static_cast<volatile uint32_t*>(dst);
		for (uint32_t i = 0; i < dw_num; i++) {
			*output = src[i];
			output += !write_one_address;
		}
		LibKernel::Memory::NoteEmulatorWrite(reinterpret_cast<uint64_t>(dst), bytes);
	}, {.address = reinterpret_cast<uint64_t>(dst), .data = src, .dwords = dw_num,
	    .one_address = write_one_address}, true, keep_gpu_chain, false, write_addr, write_addr + write_bytes);
	if (write_one_address) {
		NoteGuestWrite(sequence, reinterpret_cast<uint64_t>(dst), sizeof(uint32_t),
		               src + dw_num - 1);
	} else {
		NoteGuestWrite(sequence, reinterpret_cast<uint64_t>(dst),
		               uint64_t {dw_num} * sizeof(uint32_t), src);
	}
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	const auto sequence = EmitCallback([this, dst_address, num_bytes] {
		const Common::FrameCensus::SiteTag site("reference clock");
		auto& buffers = m_renderer.GetBufferCache();
		if (GuestRange {dst_address, num_bytes}.Valid() &&
		    !buffers.IsRegionGpuModified(dst_address, num_bytes)) {
			void* address = reinterpret_cast<void*>(dst_address);
			m_renderer.PrepareGpuWrite(address, num_bytes);
			m_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#if defined(ANYPS5_KYTY)
			s_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#endif
			GetScheduler().DeferPriorityOperation(
			    [this, address, num_bytes] {
				    const auto value = Sync::ReadReferenceClock();
				    m_renderer.WriteFromCompletion(address, &value, num_bytes);
				    m_deferred_labels.fetch_sub(1, std::memory_order_release);
#if defined(ANYPS5_KYTY)
				    s_deferred_labels.fetch_sub(1, std::memory_order_release);
#endif
			    },
			    dst_address, num_bytes);
			GetScheduler().Flush();
			return;
		}
		if (auto* copies = GetScheduler().HostCopies(); copies != nullptr) {
			copies->Drain();
		}
		const auto value = Sync::ReadReferenceClock();
		std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
		LibKernel::Memory::NoteEmulatorWrite(dst_address, num_bytes);
		static std::atomic<uint32_t> clock_log_count {0};
		if (clock_log_count.fetch_add(1) < 64) {
			LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64
			     " size=%u\n",
			     dst_address, value, num_bytes);
		}
	}, {}, !SmartCopyDrainEnabled(), false, false, dst_address, dst_address + num_bytes);
	NoteGuestWrite(sequence, dst_address, num_bytes);
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes) {
	if (num_bytes == 0 || static_cast<uint32_t>(dst_address_or_offset) == 0x3022cu) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	bool src_gds = false;
	if (src_sel != 2) {
		if (!decode_gds(src_sel, src_gds)) {
			EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
		}
		if (src_gds && dst_gds) {
			EXIT("unsupported dmaData GDS-to-GDS copy\n");
		}
	}
	const bool keep_gpu_chain = LeanComputeBarriersLevelCp() >= 2u;
	const auto sequence = EmitCallback([=, this] {
		ExecuteDmaData(dst_gds, dst_address_or_offset, src_sel, src_gds,
		               src_address_or_offset_or_immediate, num_bytes);
	}, {}, !SmartCopyDrainEnabled(), keep_gpu_chain, false,
	   !dst_gds ? dst_address_or_offset : 0, !dst_gds ? dst_address_or_offset + num_bytes : 0);
	if (!dst_gds) {
		NoteGuestWrite(sequence, dst_address_or_offset, num_bytes);
	}
}

void CommandProcessor::ExecuteDmaData(bool dst_gds, uint64_t dst_address_or_offset,
                                      uint8_t src_sel, bool src_gds,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes) {
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds);
		return;
	}
	if (!src_gds) {
		m_renderer.GetOcclusionQueries().WaitForCounters(src_address_or_offset_or_immediate,
		                                                 num_bytes);
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds);
}

void GuestGpu::Enqueue(Submission submission) {
	Common::FrameCensus::Trace(Common::FrameCensus::TraceGuestEnqueue, static_cast<uint32_t>(submission.type) | (submission.queue_id << 8u));
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	if (submission.queue_id == 0 && submission.type == SubmissionType::Commands) {
		if (Scout::Running()) {
			submission.scout_sequence = ++m_scout_sequence;
			Scout::Feed(submission.scout_sequence, submission.commands, false, m_scout_reset);
		}
		m_scout_reset = false;
	} else if (submission.queue_id == 0) {
		m_scout_reset = true;
	}
	if (submission.type == SubmissionType::Commands) BdaSubmissionSync::NoteEnqueued(submission.commands.data());
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0) {
		m_idle.Wait(&m_queue_mutex);
	}
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
	g_gpu_thread = !gpu->m_pipelined;
	g_cp_thread  = gpu->m_pipelined;
	g_gpu_state  = gpu;
	if (gpu->m_pipelined) {
		Config::ConfigureGpuStageThread(Config::GpuStageThread::CommandProcessor);
	}

	std::optional<std::chrono::steady_clock::time_point> blocked_since;
	bool                                                  spin_blocked = false;
	const bool                                            completion_wake = CompletionWakeEnabled();
	uint64_t                                              blocked_epoch   = 0; // completions when blocked_since began
	std::optional<uint64_t>                               attempt_epoch;       // completions before the oldest blocked attempt

	for (;;) {
		Submission        submission;
		QueuedHostCommand command;
		bool              has_submission = false;
		bool              should_stop    = false;
		if (spin_blocked) {
			const Common::FrameCensus::Scope census(Common::FrameCensus::CpBlocked);
			spin_blocked      = false;
			const auto epoch  = gpu->m_work_epoch.load(std::memory_order_acquire);
			const auto target = std::chrono::steady_clock::now() + BlockedRetryInterval;
			while (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch &&
			       std::chrono::steady_clock::now() < target) {
				Common::SpinPause();
			}
		}
		if (gpu->m_pipelined) {
			bool     no_work = false;
			uint64_t epoch   = 0;
			{
				Common::LockGuard lock(gpu->m_queue_mutex);
				no_work = gpu->m_commands.empty() && gpu->m_submission_count == 0 &&
				          !gpu->m_stopping;
			}
			if (no_work) {
				gpu->WaitForExecution();
				{
					Common::LockGuard lock(gpu->m_queue_mutex);
					epoch = gpu->m_work_epoch.load(std::memory_order_acquire);
					if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
						gpu->m_processing = false;
						gpu->m_idle.SignalAll();
					}
				}
				Common::SpinWait spin;
				while (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch && spin.Spin()) {
				}
			}
		}
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
#if defined(ANYPS5_KYTY)
			} else if (gpu->m_hold.load(std::memory_order_acquire) && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
				continue;
#endif
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					gpu->m_processing      = false;
					const auto now         = std::chrono::steady_clock::now();
					const auto completions = gpu->m_completion_epoch.load(std::memory_order_acquire);
					if (gpu->m_pipelined && (!blocked_since || (completion_wake && completions != blocked_epoch))) {
						blocked_since = now;
						blocked_epoch = completions;
					}
					if (completion_wake && attempt_epoch && completions != *attempt_epoch) {
						// A completion callback ran after these waits were evaluated: evaluate them again now.
					} else if (gpu->m_pipelined && now - *blocked_since < Common::SpinBudget()) {
						spin_blocked = true;
					} else {
						const Common::FrameCensus::Scope census(Common::FrameCensus::CpBlocked);
						gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
					}
					attempt_epoch.reset();
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				gpu->m_submission_count--;
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
#if defined(ANYPS5_KYTY)
				gpu->m_in_submission = true;
#endif
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			if (gpu->m_pipelined) {
				gpu->StopExecution();
			}
			g_gpu_state  = nullptr;
			g_gpu_thread = false;
			g_cp_thread  = false;
			return;
		}

		if (command.fn) {
			EXIT_IF(g_current_processor != nullptr);
			if (gpu->m_pipelined) {
				const auto seq = gpu->m_gfx_cp->EmitCallback(
				    std::move(command.fn), {}, true, false, command.may_write_opaque,
				    command.write_size != 0 ? command.write_address : 0,
				    command.write_size != 0 ? command.write_address + command.write_size : 0);
				if (command.write_size != 0) {
					gpu->NoteGuestWrite(seq, command.write_address, command.write_size, nullptr);
				}
				continue;
			}
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				command.fn();
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		const auto completions_before = gpu->m_completion_epoch.load(std::memory_order_acquire);
		const bool complete = [&] {
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			const Common::FrameCensus::Scope census(Common::FrameCensus::CpProcess);
			return gpu->Process(submission);
		}();
		if (complete) {
			blocked_since.reset();
		}
		if (complete || submission.yielded) {
			attempt_epoch.reset();
		} else if (!attempt_epoch) {
			attempt_epoch = completions_before;
		}

		Common::LockGuard lock(gpu->m_queue_mutex);
#if defined(ANYPS5_KYTY)
		gpu->m_in_submission = false;
		if (gpu->m_hold.load(std::memory_order_acquire)) {
			gpu->m_idle.SignalAll();
		}
#endif
		if (submission.yielded) {
			blocked_since.reset();
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		if (!complete) {
			submission.blocked = !submission.yielded;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		if (gpu->m_pipelined) {
			continue;
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

#if defined(ANYPS5_KYTY)
void GuestGpu::NoteBlockedWait(uint64_t address, uint64_t size, uint64_t reference,
                               uint64_t mask, uint32_t function) {
#else
void GuestGpu::NoteBlockedWait(uint64_t address, uint64_t size) {
#endif
	auto& range = m_wait_ranges[m_current_queue];
	if (range.begin == range.end) {
		m_waiting_queues++;
	}
	range = {address, address + size};
#if defined(ANYPS5_KYTY)
	RecordBlockedWait(address, reference, mask, function, static_cast<uint32_t>(size));
#endif
}
#if defined(ANYPS5_KYTY)

void GuestGpu::NoteBlockedRewind(uint64_t control) {
	RecordBlockedWait(control, 0, 0, 0, 0);
}

void GuestGpu::RecordBlockedWait(uint64_t address, uint64_t reference, uint64_t mask,
                                 uint32_t function, uint32_t bytes) {
	auto&      slot     = m_blocked_slots[m_current_queue];
	const auto sequence = slot.sequence.load(std::memory_order_relaxed);
	slot.sequence.store(sequence + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	slot.address.store(address, std::memory_order_relaxed);
	slot.reference.store(reference, std::memory_order_relaxed);
	slot.mask.store(mask, std::memory_order_relaxed);
	slot.shape.store(function | (uint64_t {bytes} << 32u), std::memory_order_relaxed);
	slot.sequence.store(sequence + 2, std::memory_order_release);
}

size_t GuestGpu::BlockedWaits(BlockedWait* waits, size_t capacity) const {
	size_t count = 0;
	for (uint32_t queue = 0; queue < QueueCount && count < capacity; queue++) {
		const auto& slot = m_blocked_slots[queue];
		for (int attempt = 0; attempt < 4; attempt++) {
			const auto before = slot.sequence.load(std::memory_order_acquire);
			if ((before & 1u) != 0) {
				continue;
			}
			BlockedWait wait;
			wait.address     = slot.address.load(std::memory_order_relaxed);
			wait.reference   = slot.reference.load(std::memory_order_relaxed);
			wait.mask        = slot.mask.load(std::memory_order_relaxed);
			const auto shape = slot.shape.load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.sequence.load(std::memory_order_relaxed) != before) {
				continue;
			}
			if (wait.address != 0) {
				wait.function  = static_cast<uint32_t>(shape);
				wait.bytes     = static_cast<uint32_t>(shape >> 32u);
				wait.queue     = queue;
				waits[count++] = wait;
			}
			break;
		}
	}
	return count;
}

bool GuestGpu::HoldSubmissions(uint32_t timeout_ms) {
	EXIT_IF(IsGpuThread() || g_cp_thread);
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	Common::LockGuard lock(m_queue_mutex);
	m_hold.store(true, std::memory_order_release);
	while (m_in_submission) {
		if (std::chrono::steady_clock::now() >= deadline) {
			m_hold.store(false, std::memory_order_release);
			m_work_epoch.fetch_add(1, std::memory_order_release);
			m_work_available.Signal();
			return false;
		}
		m_idle.WaitFor(&m_queue_mutex, 50);
	}
	return true;
}

void GuestGpu::ReleaseSubmissions() {
	Common::LockGuard lock(m_queue_mutex);
	m_hold.store(false, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::NoteGpuCompletion() {
	if (!CompletionWakeEnabled()) {
		return;
	}
	Common::FrameCensus::Trace(30);
	// Under the queue mutex: the command processor compares the epoch and goes to sleep while holding it, so a
	// completion is either seen by that comparison or signals a thread that already waits.
	Common::LockGuard lock(m_queue_mutex);
	m_completion_epoch.fetch_add(1, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}
#endif

bool GuestGpu::OtherQueueWaitsOn(uint64_t address, uint64_t size) const {
	if (m_waiting_queues == 0) {
		return false;
	}
	for (uint32_t queue = 0; queue < QueueCount; queue++) {
		const auto& range = m_wait_ranges[queue];
		if (queue != m_current_queue && range.begin < address + size && address < range.end) {
			return true;
		}
	}
	return false;
}

bool GuestGpu::Process(Submission& submission) {
	Common::FrameCensus::Trace(Common::FrameCensus::TraceCpProcess, static_cast<uint32_t>(submission.type) | (submission.queue_id << 8u));
	m_current_queue = submission.queue_id;
#if defined(ANYPS5_KYTY)
	if (m_blocked_slots[m_current_queue].address.load(std::memory_order_relaxed) != 0) {
		RecordBlockedWait(0, 0, 0, 0, 0);
	}
#endif
	if (auto& range = m_wait_ranges[m_current_queue]; range.begin != range.end) {
		range = {};
		m_waiting_queues--;
	}
	submission.yielded = false;
	auto& cp           = GetProcessor(submission.queue_id);
	if (submission.type != SubmissionType::Commands) BdaSubmissionSync::SetInputTime(&cp, BdaSubmissionSync::NowNs());

	cp.BufferInit();
	bool complete = true;

	switch (submission.type) {
		case SubmissionType::Commands: {
			if (submission.scout_sequence != 0) submission.execution.SetScoutSequence(submission.scout_sequence);
			cp.m_submission_start = true;
			const auto result  = cp.Process(submission.execution, submission.commands);
			complete           = result == Pm4ProcessResult::Complete;
			submission.yielded = result == Pm4ProcessResult::Yielded;
			if (submission.execution.MadeProgress() && !submission.yielded) {
				cp.BufferFlush(false);
			}
#if defined(ANYPS5_KYTY)
			if (submission.execution.MadeProgress()) {
				submission.wait_flushed = 0;
			} else if (!complete && !submission.yielded) {
				const auto& range = m_wait_ranges[m_current_queue];
				if (range.begin != range.end) {
					const auto newest = m_renderer.GetCommandScheduler().NewestPendingGuestOperation(
					    range.begin, range.end - range.begin, submission.wait_flushed);
					if (newest != 0) {
						cp.BufferFlush();
						submission.wait_flushed = newest;
					}
				}
			}
#endif
			break;
		}
		case SubmissionType::FlipPreparation:
			cp.PrepareCpuFlip(submission.flip_request_id);
			break;
		case SubmissionType::SuspendPoint:
			if (submission.frame_end) {
				EndFetchSyncFrame();
			}
			cp.RunGarbageCollector();
			cp.EmitHostCommand([this, ready = m_suspend_point_ready] {
				m_renderer.GetCommandScheduler().DeferHostOperation([ready] { ready->release(); },
				                                                    true);
			}, false);
#if defined(ANYPS5_KYTY)
			if (submission.frame_end) {
				cp.EmitHostCommand([this, frame = m_frame_ready] {
					Common::FrameCensus::Trace(Common::FrameCensus::TraceExecFrameEnd);
					m_renderer.GetRayTracing()->NoteGuestFrameEnd();
					// KYTY_FRAME_READY_AT_EXEC=1: the guest may go on with its next frame when the execution thread
					// has recorded this one, not when the GPU has completed it.  The guest then runs ahead of the
					// GPU by the GPU's share of a frame; see the note on labels and shared buffers.
					static const bool at_exec = [] {
						const char* value = std::getenv("KYTY_FRAME_READY_AT_EXEC");
						return value != nullptr && value[0] == '1';
					}();
					if (at_exec) {
						Common::FrameCensus::Trace(Common::FrameCensus::TraceGpuFrameDone);
						frame->release();
						return;
					}
					m_renderer.GetCommandScheduler().DeferHostOperation(
					    [frame] {
						    Common::FrameCensus::Trace(Common::FrameCensus::TraceGpuFrameDone);
						    frame->release();
					    },
					    true);
				}, false);
			}
#endif
			cp.BufferFlush();
			cp.Reset();
			break;
	}

	return complete;
}

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		BdaSubmissionSync::SetInputTime(this, BdaSubmissionSync::EnqueuedTime(commands.data()));
		m_renderer.CollectHotPageWrites();
		m_renderer.GetBufferCache().NoteCommandBuffer(reinterpret_cast<uint64_t>(commands.data()), commands.size_bytes());
		execution.m_buffer_stack.push_back({commands});
	}
	execution.m_suspended     = false;
	execution.m_yield         = false;
	execution.m_made_progress = false;

	struct ExecutionScope {
		explicit ExecutionScope(Pm4Execution& execution) { g_current_execution = &execution; }
		~ExecutionScope() { g_current_execution = nullptr; }
	} execution_scope(execution);

	ProcessPm4(execution);
	if (execution.m_buffer_stack.empty()) {
		return Pm4ProcessResult::Complete;
	}
	return execution.m_suspended ? Pm4ProcessResult::Blocked : Pm4ProcessResult::Yielded;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain,
                                             std::span<const uint32_t> parsed) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	m_renderer.GetBufferCache().NoteCommandBuffer(reinterpret_cast<uint64_t>(commands.data()), commands.size_bytes());
	g_current_execution->m_next_buffer = parsed.empty() ? commands : parsed;
	g_current_execution->m_chain       = chain;
}

// Measurement aid (KYTY_FETCH_SYNC_NARROW=bytes): after PFP_SYNC_ME a command buffer of up to this size is
// fetched as soon as the operations known to write its memory have run, instead of after everything emitted
// before.  A dispatch that writes the buffer through a binding is not known here, so this is not safe as it
// stands; it shows what the full waits cost.
static uint64_t FetchSyncNarrow() {
	static const uint64_t bytes = [] {
		const char* value = std::getenv("KYTY_FETCH_SYNC_NARROW");
		return value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
	}();
	return bytes;
}

void CommandProcessor::SyncFetchWithExecution() {
	if (m_pipeline != nullptr) {
		m_fetch_sync_sequence = m_pipeline->NextSequence() - 1;
		if (FetchSyncNarrow() == 0 && !SoundFetchSyncEnabled()) {
			m_pipeline->NoteOrderedSequence(m_fetch_sync_sequence);
		}
	}
}

const uint32_t* CommandProcessor::StageIndirectRegisters(uint32_t opcode, const uint32_t* packet,
                                                         uint32_t packet_dw) {
	if ((opcode != Pm4::IT_SET_CONTEXT_REG_INDIRECT && opcode != Pm4::IT_SET_SH_REG_INDIRECT &&
	     opcode != Pm4::IT_SET_UCONFIG_REG_INDIRECT) ||
	    packet_dw < 5 || m_pipeline == nullptr || !GuestGpu::OrderedReadbacks() ||
	    (SoundFetchSyncEnabled() && m_fetch_sync_sequence != 0)) {
		return packet;
	}
	const auto     address = (uint64_t {packet[1]} & 0xfffffffcu) | (uint64_t {packet[2]} << 32u);
	const uint32_t count   = packet[4] & 0x3fffu;
	const uint64_t bytes   = uint64_t {count} * ((packet[3] & Pm4::LOAD_REG_INDEX_OFFSET_AND_DATA) != 0 ? 8u : 4u);
	if (address == 0 || bytes == 0 || !GuestRange {address, bytes}.Valid() ||
	    !LibKernel::Memory::MayFaultOnGpuRead(address, bytes) ||
	    !m_renderer.GetBufferCache().NeverGpuWritten(address, bytes) ||
	    m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes)) {
		return packet;
	}
	m_indirect_stage.assign(size_t {count} * 2u, 0u);
	if (!LibKernel::Memory::TryReadBacking(address, m_indirect_stage.data(), bytes)) {
		return packet;
	}
	const auto staged = reinterpret_cast<uint64_t>(m_indirect_stage.data());
	std::copy_n(packet, m_indirect_packet.size(), m_indirect_packet.begin());
	m_indirect_packet[1] = (static_cast<uint32_t>(staged) & 0xfffffffcu) | (packet[1] & 3u);
	m_indirect_packet[2] = static_cast<uint32_t>(staged >> 32u);
	BufferCache::NoteStagedCommandProcessorRead();
	return m_indirect_packet.data();
}

// Census: the fetch synchronisations of a frame by their place in it: how long each waits for the execution
// thread and how often the command memory fetched next turns out to be GPU written.
namespace {
struct FetchSyncPlace {
	uint64_t count = 0, ns = 0, gpu_written = 0, bytes = 0;
};
std::array<FetchSyncPlace, 12> g_fetch_sync_places {};
uint32_t                       g_fetch_sync_next   = 0;
uint64_t                       g_fetch_sync_frames = 0;
uint64_t                       g_compact_frame     = 0;   // frames by the command stream, for KYTY_EXPAND_COMPACTION
}

static void EndFetchSyncFrame() {
	g_compact_frame++;
	if (g_fetch_sync_next >= 3) {
		Common::FrameCensus::NoteGameplayFrame();
	}
	g_fetch_sync_next = 0;
	if (!Common::FrameCensus::Enabled() || (++g_fetch_sync_frames % 512) != 0) {
		return;
	}
	for (size_t index = 0; index < g_fetch_sync_places.size(); index++) {
		auto& place = g_fetch_sync_places[index];
		if (place.count != 0) {
			std::fprintf(stderr,
			             "[fetch-sync] sync %zu of a frame: %llu times in 512 frames, %.2f ms each waiting for execution, command "
			             "memory GPU written %llu times, %.1f KiB fetched each\n",
			             index + 1, static_cast<unsigned long long>(place.count),
			             static_cast<double>(place.ns) / 1e6 / static_cast<double>(place.count),
			             static_cast<unsigned long long>(place.gpu_written),
			             static_cast<double>(place.bytes) / 1024.0 / static_cast<double>(place.count));
		}
		place = {};
	}
}

static bool RecordDispatchInputs() {
	static const bool on = std::getenv("KYTY_FETCH_DUMP") != nullptr || std::getenv("KYTY_FETCH_PREDICT_AID") != nullptr ||
	                       std::getenv("KYTY_EXPAND_COMPACTION") != nullptr;
	return on;
}

// Diagnostic for KYTY_FETCH_DUMP: the user data registers of the last compute dispatches the command processor
// emitted, to look for the inputs a GPU written command block is made from.
namespace {
struct DumpedDispatch {
	uint64_t                                        data_addr = 0, args_addr = 0;
	std::array<uint32_t, HW::UserSgprInfo::SGPRS_MAX> sgpr {};
	uint32_t                                        groups[3] {};
};
std::array<DumpedDispatch, 8> g_dumped_dispatches {};
uint64_t                      g_dumped_dispatch_count = 0;

// The GPU written command block of Saros is a compaction: the dispatch before the fetch gets a CPU written table
// (count index words, then count groups of 19 command words, one per candidate) and writes the groups of the
// candidates it selects to the start of a block the CPU filled with no-ops and a closing chain packet, followed
// by a copy of that packet.  Given the selection the block can be rebuilt from CPU written memory alone.
constexpr size_t   CompactGroupWords = 19, CompactIndexWord = 12, CompactTailWords = 14;
constexpr uint32_t CompactGroupHead = 0xc0036300u, CompactTailHead = 0xc00c3f00u, CompactNop = 0xffff1000u;
struct CompactState {
	std::vector<uint32_t> selection, block;
	uint64_t              real = 0, uses = 0, served = 0, reports = 0;
	uint64_t              rebuilt_equal = 0, rebuild_failed = 0, selection_changed = 0;
	// KYTY_EXPAND_COMPACTION: the candidates the GPU ever selected, in index order, and how often a real fetch
	// showed one that was not among them yet (its dispatches were missing from the frames expanded before)
	std::vector<uint32_t> ever;
	uint64_t              count = 0, late = 0, expanded = 0, expanded_groups = 0;
	// The same set by identity: the address of a group's first register load belongs to one emitter, whatever
	// index the table gives it this frame.
	std::vector<uint64_t> ever_ids;
	// The block expanded last: read back one fetch later, when the GPU has long written it, to learn the
	// candidates it selected.  ids holds the identities of that frame's table, sorted, to recognise its groups.
	struct Pending {
		uint64_t              address = 0, frame = 0;
		size_t                words = 0;
		std::vector<uint64_t> ids;
	};
	std::array<Pending, 4> pending {};
	uint64_t               learned_blocks = 0, stale_blocks = 0;
	// time of the last 1024 expansions: reading the block of the frame before, and ordering the CPU memory
	uint64_t               learn_ns = 0, learn_max_ns = 0, order_ns = 0, order_max_ns = 0;
};
CompactState g_compact;

uint64_t CompactGroupId(const uint32_t* group) {
	return (uint64_t {group[1]} & 0xfffffffcu) | (uint64_t {group[2]} << 32u);
}

// Adds an identity to the learned set; true when it was not known yet.
bool LearnCompactId(uint64_t id) {
	const auto place = std::lower_bound(g_compact.ever_ids.begin(), g_compact.ever_ids.end(), id);
	if (place != g_compact.ever_ids.end() && *place == id) return false;
	g_compact.ever_ids.insert(place, id);
	return true;
}

// KYTY_EXPAND_COMPACTION=n (n >= 2): the GPU written command block of a compaction is not waited for.  The
// command processor parses the groups of every candidate the GPU has selected so far, taken from the CPU written
// table; a candidate the GPU does not select this frame has a zero sized indirect dispatch, so its group does
// nothing.  Every n-th block is fetched from the GPU as before to learn candidates selected for the first time.
uint32_t ExpandCompaction() {
	static const uint32_t period = [] {
		const char* value = std::getenv("KYTY_EXPAND_COMPACTION");
		const auto  n     = value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 0u;
		return n >= 2 ? n : 0u;
	}();
	return period;
}

bool BuildCompactedBlock(uint64_t address, size_t words, const std::vector<uint32_t>& selection,
                         std::vector<uint32_t>& block) {
	if (g_dumped_dispatch_count == 0 || words < CompactTailWords + 16) return false;
	const auto&    made_by  = g_dumped_dispatches[(g_dumped_dispatch_count - 1) % g_dumped_dispatches.size()];
	const uint64_t count    = made_by.sgpr[0];
	const uint64_t table_at = uint64_t {made_by.sgpr[8]} | (uint64_t {made_by.sgpr[9] & 0xffu} << 32u);
	const uint64_t table_sz = made_by.sgpr[10];
	const uint64_t out_at   = uint64_t {made_by.sgpr[12]} | (uint64_t {made_by.sgpr[13] & 0xffu} << 32u);
	if (out_at + 8 != address || count == 0 || count > 1024 || table_sz != count * 4 * (1 + CompactGroupWords)) {
		return false;
	}
	static std::vector<uint32_t> table;
	table.resize(table_sz / 4);
	std::array<uint32_t, CompactTailWords> tail {};
	const uint64_t tail_at = address + (words - CompactTailWords - 1) * 4;
	if (!GuestRange {table_at, table_sz}.Valid() || !LibKernel::Memory::TryReadBacking(table_at, table.data(), table_sz) ||
	    !LibKernel::Memory::TryReadBacking(tail_at, tail.data(), sizeof(tail)) || tail[0] != CompactTailHead) {
		return false;
	}
	// The rebuilt block is private memory, so it may hold more groups than the game's buffer has room for.
	const size_t needed = selection.size() * CompactGroupWords + CompactTailWords;
	block.assign(std::max(words, needed + 1), CompactNop);
	size_t at = 0;
	for (const auto index: selection) {
		if (index >= count) return false;
		const auto* group = table.data() + count + size_t {index} * CompactGroupWords;
		if (group[0] != CompactGroupHead || group[CompactIndexWord] != index) return false;
		std::copy_n(group, CompactGroupWords, block.begin() + static_cast<ptrdiff_t>(at));
		at += CompactGroupWords;
	}
	std::copy(tail.begin(), tail.end(), block.begin() + static_cast<ptrdiff_t>(at));
	if (at + CompactTailWords <= words - CompactTailWords - 1) {
		std::copy(tail.begin(), tail.end(), block.begin() + static_cast<ptrdiff_t>(words - CompactTailWords - 1));
	}
	return true;
}
}

// Measurement aid (KYTY_FETCH_PREDICT_AID=n, may run wrong dispatches for a frame): the GPU written command
// block is rebuilt from the CPU written candidate table with the selection of the last real fetch and parsed
// without waiting for the execution thread or the GPU; every n-th fetch is a real one that renews the
// selection and checks the rebuild.  It shows what the wait for GPU written commands costs the frame.
namespace {
struct PredictedFetch {
	uint64_t              address = 0;
	std::vector<uint32_t> words;
	uint64_t              real = 0, uses = 0;
};
std::array<PredictedFetch, 8> g_predicted_fetches {};
uint64_t                      g_predicted_served = 0, g_predicted_real = 0;
uint32_t FetchPredictAid() {
	static const uint32_t period = [] {
		const char* value = std::getenv("KYTY_FETCH_PREDICT_AID");
		return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 0u;
	}();
	return period;
}
PredictedFetch* FindPredictedFetch(uint64_t address, bool create) {
	PredictedFetch* spare = nullptr;
	for (auto& entry: g_predicted_fetches) {
		if (entry.address == address) return &entry;
		if (entry.address == 0 && spare == nullptr) spare = &entry;
	}
	if (create && spare != nullptr) spare->address = address;
	return create ? spare : nullptr;
}
}

std::span<const uint32_t> CommandProcessor::PrepareCommandFetch(std::span<const uint32_t> commands) {
	if (m_fetch_sync_sequence == 0 || m_pipeline == nullptr) {
		return commands;
	}
	const auto address = reinterpret_cast<uint64_t>(commands.data());
	const auto size    = commands.size_bytes();
	if (FetchPredictAid() != 0 && size >= 1024 && g_compact.real >= 4 && (++g_compact.uses % FetchPredictAid()) != 0 &&
	    BuildCompactedBlock(address, commands.size(), g_compact.selection, g_compact.block)) {
		m_fetch_sync_sequence = 0;
		g_fetch_sync_next++;
		g_compact.served++;
		return {g_compact.block.data(), g_compact.block.size()};
	}
	if (ExpandCompaction() != 0 && size >= 1024 && SoundFetchSyncEnabled() && g_compact.real >= 8 &&
	    !g_compact.ever_ids.empty() && g_dumped_dispatch_count != 0 && (++g_compact.uses % ExpandCompaction()) != 0) {
		const auto&    made_by  = g_dumped_dispatches[(g_dumped_dispatch_count - 1) % g_dumped_dispatches.size()];
		const uint64_t count    = made_by.sgpr[0];
		const uint64_t table_at = uint64_t {made_by.sgpr[8]} | (uint64_t {made_by.sgpr[9] & 0xffu} << 32u);
		const uint64_t table_sz = made_by.sgpr[10];
		const uint64_t out_at   = uint64_t {made_by.sgpr[12]} | (uint64_t {made_by.sgpr[13] & 0xffu} << 32u);
		if (out_at + 8 == address && count != 0 && count <= 1024 && table_sz == count * 4 * (1 + CompactGroupWords) &&
		    GuestRange {table_at, table_sz}.Valid()) {
			const auto sequence = m_fetch_sync_sequence;
			// What the GPU selected in the block expanded one fetch ago: the GPU finished it long ago, so this read
			// does not wait for the current frame.
			const auto learn_started = Common::FrameCensus::Now();
			// KYTY_EXPAND_COMPACTION_LEARN=0: no read of the block of the frame before; new emitters are then learned
			// only from the periodic real fetches.
			static const bool learn_each_frame = [] {
				const char* value = std::getenv("KYTY_EXPAND_COMPACTION_LEARN");
				return value == nullptr || value[0] != '0';
			}();
			for (auto& pending: g_compact.pending) {
				if (!learn_each_frame) {
					pending.address = 0;
					continue;
				}
				if (pending.address == 0 || pending.frame >= g_compact_frame) continue;
				static std::vector<uint32_t> written;
				written.resize(pending.words);
				m_renderer.GetBufferCache().ReadCommandMemory(pending.address, pending.words * 4);
				bool recognised = false;
				if (LibKernel::Memory::TryReadBacking(pending.address, written.data(), written.size() * 4)) {
					for (size_t at = 0; at + CompactGroupWords <= written.size() && written[at] == CompactGroupHead;
					     at += CompactGroupWords) {
						const auto id = CompactGroupId(written.data() + at);
						if (!std::binary_search(pending.ids.begin(), pending.ids.end(), id)) break;
						recognised = true;
						g_compact.late += LearnCompactId(id) ? 1 : 0;
					}
				}
				(recognised ? g_compact.learned_blocks : g_compact.stale_blocks)++;
				pending.address = 0;
			}
			const auto order_started = Common::FrameCensus::Now();
			g_compact.learn_ns += order_started - learn_started;
			g_compact.learn_max_ns = std::max<uint64_t>(g_compact.learn_max_ns, order_started - learn_started);
			// The rebuilt commands come from the table and the closing packet, and the register loads in them read
			// further CPU written memory: everything emitted so far that may write those ranges has to have run.
			const auto ordered = [&](uint64_t at, uint64_t bytes) {
				uint8_t        reason = 0;
				bool           partial = false;
				const uint64_t needed  = m_pipeline->WaitForSoundFetchSync(sequence, at, bytes, reason, &partial);
				if (needed != 0) {
					m_pipeline->WaitForOrderedFetch(needed);
					m_pipeline->ClearUrgentFetch();
				}
			};
			ordered(table_at, table_sz);
			ordered(address + (commands.size() - CompactTailWords - 1) * 4, CompactTailWords * 4);
			// KYTY_EXPAND_COMPACTION_ALL=1: every candidate of the table instead of the ones selected so far, so that
			// a candidate selected for the first time is never missing.
			static const bool all_candidates = [] {
				const char* value = std::getenv("KYTY_EXPAND_COMPACTION_ALL");
				return value != nullptr && value[0] == '1';
			}();
			static std::vector<uint32_t> every;
			if (all_candidates && every.size() != count) {
				every.resize(count);
				for (uint32_t index = 0; index < count; index++) every[index] = index;
			}
			// the candidates of this frame's table whose emitter the GPU ever selected
			static std::vector<uint32_t> known, table_now;
			static std::vector<uint64_t> ids_now;
			known.clear();
			table_now.resize(table_sz / 4);
			ids_now.clear();
			if (LibKernel::Memory::TryReadBacking(table_at, table_now.data(), table_sz)) {
				for (uint32_t index = 0; index < count; index++) {
					const auto* group = table_now.data() + count + size_t {index} * CompactGroupWords;
					if (group[0] != CompactGroupHead) continue;
					const auto id = CompactGroupId(group);
					ids_now.push_back(id);
					if (std::binary_search(g_compact.ever_ids.begin(), g_compact.ever_ids.end(), id)) known.push_back(index);
				}
				std::sort(ids_now.begin(), ids_now.end());
			}
			const auto& issued = all_candidates ? every : known;
			if (!issued.empty() && BuildCompactedBlock(address, commands.size(), issued, g_compact.block)) {
				auto* slot = &g_compact.pending[0];
				for (auto& pending: g_compact.pending) {
					if (pending.address == 0) {
						slot = &pending;
						break;
					}
					if (pending.frame < slot->frame) slot = &pending;
				}
				slot->address = address;
				slot->frame   = g_compact_frame;
				slot->words   = commands.size();
				slot->ids     = ids_now;
				for (size_t at = 0; at + CompactGroupWords <= g_compact.block.size() && g_compact.block[at] == CompactGroupHead;
				     at += CompactGroupWords) {
					for (const size_t load: {size_t {0}, size_t {5}}) {
						const auto*    packet = g_compact.block.data() + at + load;
						const uint64_t from   = (uint64_t {packet[1]} & 0xfffffffcu) | (uint64_t {packet[2]} << 32u);
						const uint64_t bytes  = uint64_t {packet[4] & 0x3fffu} *
						                        ((packet[3] & Pm4::LOAD_REG_INDEX_OFFSET_AND_DATA) != 0 ? 8u : 4u);
						if (packet[0] == CompactGroupHead && bytes != 0 && GuestRange {from, bytes}.Valid()) ordered(from, bytes);
					}
				}
				m_fetch_sync_sequence = 0;
				g_fetch_sync_next++;
				g_compact.expanded++;
				g_compact.expanded_groups += issued.size();
				const auto order_took = Common::FrameCensus::Now() - order_started;
				g_compact.order_ns += order_took;
				g_compact.order_max_ns = std::max<uint64_t>(g_compact.order_max_ns, order_took);
				if ((g_compact.expanded % 1024) == 0) {
					std::fprintf(stderr,
					             "[expand-compaction] %llu blocks expanded (%.1f groups each), %zu emitters known, %llu learned "
					             "a frame late, %llu blocks read back a frame later, %llu no longer recognisable, %llu real fetches; of the "
					             "last 1024: read back %.3f ms each (longest %.2f), ordering %.3f ms each (longest %.2f)\n",
					             static_cast<unsigned long long>(g_compact.expanded),
					             static_cast<double>(g_compact.expanded_groups) / static_cast<double>(g_compact.expanded),
					             g_compact.ever_ids.size(), static_cast<unsigned long long>(g_compact.late),
					             static_cast<unsigned long long>(g_compact.learned_blocks),
					             static_cast<unsigned long long>(g_compact.stale_blocks),
					             static_cast<unsigned long long>(g_compact.real),
					             static_cast<double>(g_compact.learn_ns) / 1024e6, static_cast<double>(g_compact.learn_max_ns) / 1e6,
					             static_cast<double>(g_compact.order_ns) / 1024e6, static_cast<double>(g_compact.order_max_ns) / 1e6);
					g_compact.learn_ns = g_compact.learn_max_ns = g_compact.order_ns = g_compact.order_max_ns = 0;
				}
				return {g_compact.block.data(), g_compact.block.size()};
			}
		}
	}
	const auto census_started = Common::FrameCensus::Enabled() ? Common::FrameCensus::Now() : 0;
	auto&      census_place   = g_fetch_sync_places[std::min<uint32_t>(g_fetch_sync_next++, 11)];
	auto&      buffers = m_renderer.GetBufferCache();
	Common::FrameCensus::Trace(Common::FrameCensus::TraceCpSyncBegin, g_fetch_sync_next);
	struct TraceSyncEnd {
		~TraceSyncEnd() { Common::FrameCensus::Trace(Common::FrameCensus::TraceCpSyncEnd); }
	};
	{
		const TraceSyncEnd               trace_end;
		const Common::FrameCensus::Scope census(Common::FrameCensus::CpFetchSync);
		const auto                       sequence = std::exchange(m_fetch_sync_sequence, 0);
		if (SoundFetchSyncEnabled() && size != 0 && GuestRange {address, size}.Valid()) {
			uint8_t        reason  = 0;
			bool           partial = false;
			const uint64_t needed  = m_pipeline->WaitForSoundFetchSync(sequence, address, size, reason, &partial);
			static std::array<uint64_t, 24> s_reasons {};
			static uint64_t                 s_total   = 0;
			static uint64_t                 s_waited  = 0;
			static uint64_t                 s_partial = 0;
			s_reasons[reason < s_reasons.size() ? reason : 23]++;
			++s_total;
			if (needed != 0) {
				++s_waited;
				m_pipeline->WaitForOrderedFetch(needed);
				m_pipeline->ClearUrgentFetch();
			} else if (partial) {
				++s_partial;
			}
			if ((s_total & 1023u) == 0) {
				std::fprintf(stderr,
				             "[sound-fetch-sync] total=%llu skipped=%llu partial=%llu waited=%llu "
				             "(cb=%llu match=%llu opq_cb=%llu unres_dr=%llu unres_dp=%llu "
				             "pend=%llu fail_rd=%llu miss=%llu bda=%llu img_hp=%llu ss=%llu iwt=%llu desc=%llu "
				             "cs=%llu emp=%llu rd_gpu=%llu rd_ovl=%llu matf=%llu rdf=%llu texm=%llu ovf=%llu)\n",
				             static_cast<unsigned long long>(s_total),
				             static_cast<unsigned long long>(s_total - s_waited - s_partial),
				             static_cast<unsigned long long>(s_partial),
				             static_cast<unsigned long long>(s_waited),
				             static_cast<unsigned long long>(s_reasons[1]),
				             static_cast<unsigned long long>(s_reasons[2]),
				             static_cast<unsigned long long>(s_reasons[3]),
				             static_cast<unsigned long long>(s_reasons[4]),
				             static_cast<unsigned long long>(s_reasons[5]),
				             static_cast<unsigned long long>(s_reasons[6]),
				             static_cast<unsigned long long>(s_reasons[7]),
				             static_cast<unsigned long long>(s_reasons[8]),
				             static_cast<unsigned long long>(s_reasons[9]),
				             static_cast<unsigned long long>(s_reasons[10]),
				             static_cast<unsigned long long>(s_reasons[11]),
				             static_cast<unsigned long long>(s_reasons[12]),
				             static_cast<unsigned long long>(s_reasons[13] + s_reasons[14]),
				             static_cast<unsigned long long>(s_reasons[15]),
				             static_cast<unsigned long long>(s_reasons[20]),
				             static_cast<unsigned long long>(s_reasons[21]),
				             static_cast<unsigned long long>(s_reasons[22]),
				             static_cast<unsigned long long>(s_reasons[16]),
				             static_cast<unsigned long long>(s_reasons[17]),
				             static_cast<unsigned long long>(s_reasons[18]),
				             static_cast<unsigned long long>(s_reasons[19]));
			}
		} else if (FetchSyncNarrow() != 0 && size != 0 && size <= FetchSyncNarrow() && GuestRange {address, size}.Valid() &&
		           !(buffers.MayBeGpuModified(address, size) && buffers.IsRegionGpuModified(address, size))) {
			(void)m_pipeline->WaitForOrderedOperations(address, address + size, true);
		} else {
			m_pipeline->WaitForOrderedFetch(sequence);
		}
	}
	if (census_started != 0) {
		census_place.count++;
		census_place.ns += Common::FrameCensus::Now() - census_started;
		census_place.bytes += size;
	}
	if (size != 0 && GuestRange {address, size}.Valid() && buffers.MayBeGpuModified(address, size) &&
	    buffers.IsRegionGpuModified(address, size)) {
		if (census_started != 0) census_place.gpu_written++;
		const Common::FrameCensus::Scope census(Common::FrameCensus::CpFetchRead);
		Common::FrameCensus::Trace(Common::FrameCensus::TraceCpReadBegin);
		// Census: what guest memory held before the GPU's bytes were brought back, to see how many of the
		// command words the GPU really wrote.  The range is marked as GPU written when a buffer around it
		// was bound for writing, whatever the shader then wrote.
		static std::vector<uint32_t> guest_before;
		static uint64_t              gpu_words = 0, gpu_fetches = 0, gpu_first = 0, gpu_last = 0;
		bool                         have_before = false;
		if (census_started != 0 && size >= 16) {
			guest_before.resize(commands.size());
			have_before = LibKernel::Memory::TryReadBacking(address, guest_before.data(), size);
		}
		// Diagnostic (KYTY_FETCH_DUMP=folder): what guest memory held before the GPU's bytes came back and what
		// the GPU wrote, for eight consecutive GPU written fetches after the 4000th, as raw little-endian words.
		static const char* const  fetch_dump_folder = std::getenv("KYTY_FETCH_DUMP");
		static uint64_t           fetch_dump_count  = 0;
		std::vector<uint32_t>     fetch_dump_before;
		const bool                fetch_dump = fetch_dump_folder != nullptr && size >= 1024 && ++fetch_dump_count > 4000 &&
		                                       fetch_dump_count <= 4008;
		if (fetch_dump) {
			fetch_dump_before.resize(commands.size());
			if (!LibKernel::Memory::TryReadBacking(address, fetch_dump_before.data(), size)) fetch_dump_before.clear();
		}
		buffers.ReadCommandMemory(address, size);
		if (fetch_dump) {
			for (int which = 0; which < 2; which++) {
				const auto path = std::string(fetch_dump_folder) + "/fetch-" + std::to_string(fetch_dump_count) +
				                  (which == 0 ? "-before.bin" : "-after.bin");
				if (FILE* file = std::fopen(path.c_str(), "wb")) {
					if (which == 0) {
						std::fwrite(fetch_dump_before.data(), 4, fetch_dump_before.size(), file);
					} else {
						std::fwrite(commands.data(), 4, commands.size(), file);
					}
					std::fclose(file);
				}
			}
			std::fprintf(stderr, "[fetch-dump] %llu address=0x%llx words=%zu\n",
			             static_cast<unsigned long long>(fetch_dump_count), static_cast<unsigned long long>(address),
			             commands.size());
			// The indirect dispatch arguments of every candidate of the compaction table, selected or not.
			if (g_dumped_dispatch_count != 0) {
				const auto&    made_by   = g_dumped_dispatches[(g_dumped_dispatch_count - 1) % g_dumped_dispatches.size()];
				const uint64_t count     = made_by.sgpr[0];
				const uint64_t args_base = GetDispatchIndirectArgsBaseAddress();
				std::fprintf(stderr, "[fetch-dump-args] %llu base=0x%llx count=%llu",
				             static_cast<unsigned long long>(fetch_dump_count), static_cast<unsigned long long>(args_base),
				             static_cast<unsigned long long>(count));
				if (args_base != 0 && count != 0 && count <= 1024 && GuestRange {args_base, count * 16}.Valid()) {
					std::vector<uint32_t> args(count * 4);
					buffers.ReadCommandMemory(args_base, count * 16);
					if (LibKernel::Memory::TryReadBacking(args_base, args.data(), count * 16)) {
						for (uint64_t index = 0; index < count; index++) {
							std::fprintf(stderr, " %llu:%u,%u,%u,%u", static_cast<unsigned long long>(index), args[index * 4],
							             args[index * 4 + 1], args[index * 4 + 2], args[index * 4 + 3]);
						}
					}
				}
				std::fprintf(stderr, " selected");
				for (size_t at = 0; at + CompactGroupWords <= commands.size() && commands[at] == CompactGroupHead;
				     at += CompactGroupWords) {
					std::fprintf(stderr, " %u", commands[at + CompactIndexWord]);
				}
				std::fprintf(stderr, "\n");
			}
			for (uint64_t back = 0; back < 8 && back < g_dumped_dispatch_count; back++) {
				const auto& d = g_dumped_dispatches[(g_dumped_dispatch_count - 1 - back) % g_dumped_dispatches.size()];
				std::fprintf(stderr, "[fetch-dump-dispatch] %llu back=%llu data=0x%llx args=0x%llx groups=%u,%u,%u sgpr",
				             static_cast<unsigned long long>(fetch_dump_count), static_cast<unsigned long long>(back),
				             static_cast<unsigned long long>(d.data_addr), static_cast<unsigned long long>(d.args_addr),
				             d.groups[0], d.groups[1], d.groups[2]);
				for (const auto word: d.sgpr) std::fprintf(stderr, " %08x", word);
				std::fprintf(stderr, "\n");
				// what guest memory holds behind every pair of registers that forms a readable address
				for (size_t reg = 0; reg + 1 < d.sgpr.size(); reg++) {
					const uint64_t pointer = uint64_t {d.sgpr[reg]} | (uint64_t {d.sgpr[reg + 1] & 0xffu} << 32u);
					uint32_t       behind[160] {};
					if (pointer >= 0x100000000ull && GuestRange {pointer, sizeof(behind)}.Valid() &&
					    LibKernel::Memory::TryReadBacking(pointer, behind, sizeof(behind))) {
						std::fprintf(stderr, "[fetch-dump-memory] %llu back=%llu reg=%zu at=0x%llx",
						             static_cast<unsigned long long>(fetch_dump_count),
						             static_cast<unsigned long long>(back), reg, static_cast<unsigned long long>(pointer));
						for (const auto word: behind) std::fprintf(stderr, " %08x", word);
						std::fprintf(stderr, "\n");
					}
				}
			}
		}
		Common::FrameCensus::Trace(Common::FrameCensus::TraceCpReadEnd);
		if ((FetchPredictAid() != 0 || ExpandCompaction() != 0) && size >= 1024) {
			std::vector<uint32_t> selection;
			size_t                at = 0;
			while (at + CompactGroupWords <= commands.size() && commands[at] == CompactGroupHead) {
				selection.push_back(commands[at + CompactIndexWord]);
				at += CompactGroupWords;
			}
			static std::vector<uint32_t> rebuilt;
			const bool built = BuildCompactedBlock(address, commands.size(), selection, rebuilt);
			const bool equal = built && rebuilt.size() == commands.size() &&
			                   std::equal(rebuilt.begin(), rebuilt.end(), commands.begin());
			g_compact.real++;
			g_compact.rebuilt_equal += equal ? 1 : 0;
			g_compact.rebuild_failed += built ? 0 : 1;
			g_compact.selection_changed += selection != g_compact.selection ? 1 : 0;
			if (equal && g_dumped_dispatch_count != 0) {
				const uint64_t count = g_dumped_dispatches[(g_dumped_dispatch_count - 1) % g_dumped_dispatches.size()].sgpr[0];
				if (count != g_compact.count) {
					g_compact.count = count;
					g_compact.ever.clear();
					g_compact.real = 1;
				}
				for (size_t group = 0; group + CompactGroupWords <= commands.size() && commands[group] == CompactGroupHead;
				     group += CompactGroupWords) {
					(void)LearnCompactId(CompactGroupId(commands.data() + group));
				}
				for (const auto index: selection) {
					const auto place = std::lower_bound(g_compact.ever.begin(), g_compact.ever.end(), index);
					if (place == g_compact.ever.end() || *place != index) {
						g_compact.ever.insert(place, index);
					}
				}
			}
			g_compact.selection = std::move(selection);
			if (!equal) g_compact.real = 0;   // start over: this block is not made the way the aid assumes
			if (ExpandCompaction() != 0 && (g_compact.reports % 64) == 63) {
				std::fprintf(stderr,
				             "[expand-compaction] %llu blocks expanded without waiting (%.1f groups each), %zu emitters "
				             "known, table of %llu, %llu learned from the block of the frame before (their first dispatch was "
				             "missing), %llu blocks read back a frame later, %llu no longer recognisable\n",
				             static_cast<unsigned long long>(g_compact.expanded),
				             g_compact.expanded != 0 ? static_cast<double>(g_compact.expanded_groups) /
				                                           static_cast<double>(g_compact.expanded)
				                                     : 0.0,
				             g_compact.ever_ids.size(), static_cast<unsigned long long>(g_compact.count),
				             static_cast<unsigned long long>(g_compact.late),
				             static_cast<unsigned long long>(g_compact.learned_blocks),
				             static_cast<unsigned long long>(g_compact.stale_blocks));
			}
			if ((++g_compact.reports % 256) == 0) {
				std::fprintf(stderr,
				             "[fetch-predict-aid] %llu blocks rebuilt from the table without waiting; of the last 256 real "
				             "fetches %llu rebuilt identically, %llu could not be rebuilt, selection differed from the one "
				             "before in %llu; %zu groups now\n",
				             static_cast<unsigned long long>(g_compact.served),
				             static_cast<unsigned long long>(g_compact.rebuilt_equal),
				             static_cast<unsigned long long>(g_compact.rebuild_failed),
				             static_cast<unsigned long long>(g_compact.selection_changed), g_compact.selection.size());
				g_compact.rebuilt_equal = g_compact.rebuild_failed = g_compact.selection_changed = 0;
			}
		}
		if (have_before) {
			uint64_t changed = 0;
			for (size_t index = 0; index < commands.size(); index++) {
				if (commands[index] != guest_before[index]) {
					if (changed++ == 0) gpu_first = index;
					gpu_last = index;
				}
			}
			gpu_words += changed;
			gpu_fetches += changed != 0 ? 1 : 0;
		}
		if (census_started != 0 && size >= 16) {
			static uint64_t reported = 0;
			if ((++reported % 512) == 0) {
				std::fprintf(stderr,
				             "[fetch-content] the last 512 fetches at 0x%llx: the GPU's bytes differed from guest memory in %llu "
				             "words in all, in %llu of the fetches (last such fetch: words %llu to %llu of %zu)\n",
				             static_cast<unsigned long long>(address), static_cast<unsigned long long>(gpu_words),
				             static_cast<unsigned long long>(gpu_fetches), static_cast<unsigned long long>(gpu_first),
				             static_cast<unsigned long long>(gpu_last), commands.size());
				gpu_words   = 0;
				gpu_fetches = 0;
			}
		}
		if (census_started != 0 && size >= 16) {
			// Census: how much of the GPU written command buffer differs from the one of the frame before.
			static std::vector<uint32_t> previous;
			static uint64_t              fetches = 0, same = 0, words_changed = 0, words_total = 0;
			const auto*                  words = commands.data();
			if (previous.size() == commands.size()) {
				uint64_t changed = 0;
				for (size_t index = 0; index < commands.size(); index++) changed += words[index] != previous[index] ? 1 : 0;
				same += changed == 0 ? 1 : 0;
				words_changed += changed;
				words_total += commands.size();
			}
			previous.assign(words, words + commands.size());
			if ((++fetches % 512) == 0) {
				std::fprintf(stderr,
				             "[fetch-content] %llu fetches of GPU written commands: %llu identical to the one before, %.1f of %zu "
				             "words differ on average; first words %08x %08x %08x %08x %08x %08x %08x %08x\n",
				             static_cast<unsigned long long>(fetches), static_cast<unsigned long long>(same),
				             words_total != 0 ? static_cast<double>(words_changed) * static_cast<double>(commands.size()) /
				                                    static_cast<double>(words_total)
				                              : 0.0,
				             commands.size(), words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]);
				same          = 0;
				words_changed = 0;
				words_total   = 0;
			}
		}
	}
	return commands;
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
}

// A packet the command processor does not know is a command buffer with the wrong bytes in it.  Before the process
// ends, this shows which words those are, whether the bytes change once the work before them is done (then they were
// read too early), and which renderer writes touched them (the write journal: scripts/journal_addr.py).
static void ReportUnknownPacket(RenderContext& renderer, GuestGpu* pipeline, uint64_t fetch_sync,
                                const std::vector<std::pair<std::span<const uint32_t>, uint32_t>>& stack, bool ends) {
	const auto& [commands, offset] = stack.back();
	const auto  base    = reinterpret_cast<uint64_t>(commands.data());
	const auto  address = base + uint64_t {offset} * 4u;
	const auto  size    = static_cast<uint64_t>(commands.size_bytes());
	auto&       buffers = renderer.GetBufferCache();
	const auto  words   = [&](const char* when) {
		const uint32_t begin = offset > 8 ? offset - 8 : 0;
		const auto     end   = std::min<uint32_t>(static_cast<uint32_t>(commands.size()), offset + 24);
		size_t         zero  = 0;
		for (const auto word: commands) zero += word == 0 ? 1 : 0;
		std::fprintf(stderr, "[bad-packet] %s: %zu of %zu words zero; from %u:", when, zero, commands.size(), begin);
		for (uint32_t i = begin; i < end; i++) std::fprintf(stderr, "%s%08x", i == offset ? " >" : " ", commands[i]);
		std::fputc('\n', stderr);
	};
	std::fprintf(stderr, "[bad-packet] word %u of %zu at 0x%llx (buffer 0x%llx), depth %zu, fetch sync %llu, emitted %llu, executed %llu\n",
	             offset, commands.size(), static_cast<unsigned long long>(address), static_cast<unsigned long long>(base), stack.size(),
	             static_cast<unsigned long long>(fetch_sync),
	             static_cast<unsigned long long>(pipeline != nullptr ? pipeline->NextSequence() - 1 : 0),
	             static_cast<unsigned long long>(pipeline != nullptr ? pipeline->ExecutedSequence() : 0));
	for (const auto& [level, at]: stack) {
		std::fprintf(stderr, "[bad-packet] level: 0x%llx, word %u of %zu\n",
		             static_cast<unsigned long long>(reinterpret_cast<uint64_t>(level.data())), at, level.size());
	}
	const bool valid = GuestRange {base, size}.Valid();
	std::fprintf(stderr, "[bad-packet] valid %d, buffers may-be %d modified %d, textures modified %d\n", int(valid),
	             int(valid && buffers.MayBeGpuModified(base, size)), int(valid && buffers.IsRegionGpuModified(base, size)),
	             int(valid && renderer.GetTextureCache().IsRegionGpuModified(base, size)));
	words("now");
	std::fflush(stderr);
	if (!ends && !SarosGpuTrail::Wanted()) return;
	Common::WriteJournal::Dump(address, address);
	if (valid && base >= 8) {
		// The block with the two words in front of it (its size and its number of records), for a look at the rest of it.
		if (auto* file = std::fopen("kyty-blank-commands.bin", "wb"); file != nullptr) {
			(void)std::fwrite(reinterpret_cast<const void*>(base - 8), 1, size + 8, file);
			(void)std::fclose(file);
		}
	}
	if (!ends) return;
	if (pipeline != nullptr) pipeline->WaitForOrderedFetch(pipeline->NextSequence() - 1);
	words("after the work before it");
	if (valid && buffers.MayBeGpuModified(base, size)) buffers.ReadCommandMemory(base, size);
	words("after a read of the GPU's bytes");
	std::this_thread::sleep_for(std::chrono::milliseconds(200));
	words("200 ms later");
	std::fflush(stderr);
}

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	const bool debug_dump = graphics_debug_dump_enabled();
	while (!execution.m_buffer_stack.empty()) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->ProcessCommands();
		}
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw == cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		if (remaining_dw < 2) {
			static std::atomic<uint32_t> tail_log_count {0};
			if (tail_log_count.fetch_add(1, std::memory_order_relaxed) < 16) {
				LOGF("CP: trailing dword 0x%08" PRIx32 " at offset=0x%05" PRIx32 "\n", packet[0],
				     total_dw - remaining_dw);
			}
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		if (debug_dump) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		const auto* const view = StageIndirectRegisters(opcode, packet, std::min(KYTY_PM4_LEN(packet_header), remaining_dw));

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
			if (m_draw_observer != nullptr) m_draw_observer->ObservePacket(opcode, view, packet_dw, true);
			cursor.offset_dw += packet_dw;
			execution.m_made_progress = true;
			if (execution.m_scout_sequence != 0 && Scout::IsDraw(opcode)) execution.m_scout_ordinal++;
			continue;
		}

		auto handler = g_cp_op_func[opcode];
		if (m_draw_observer != nullptr) {
			m_draw_observer->ObservePacket(opcode, view, std::min(KYTY_PM4_LEN(packet_header), remaining_dw), false);
		}

		// The game lets the GPU fill in command buffers (one per bundle of shaders) and calls them. Now and then one arrives
		// blank, about once in thirty starts and only while a level loads: the words are zero and stay zero. Nothing of it has
		// run, so leave this one call out - one bundle of one frame - instead of ending the game.
		if (handler == nullptr && packet_header == 0 && execution.m_buffer_stack.size() > 1) {
			static std::atomic<uint32_t> blank {0};
			const auto count = blank.fetch_add(1, std::memory_order_relaxed) + 1;
			if (count <= 16 || count % 1024 == 0) {
				std::fprintf(stderr, "[blank-commands] a called command buffer of %u words is blank from word %u on; it is left out (%u so far)\n",
				             total_dw, cursor.offset_dw, count);
				if (count == 1) {
					std::vector<std::pair<std::span<const uint32_t>, uint32_t>> stack;
					for (const auto& level: execution.m_buffer_stack) stack.emplace_back(level.commands, level.offset_dw);
					ReportUnknownPacket(m_renderer, m_pipeline, m_fetch_sync_sequence, stack, false);
				}
			}
			cursor.offset_dw          = total_dw;
			execution.m_made_progress = true;
			continue;
		}

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			LOGF("unknown PM4 packet: data=0x%016" PRIx64 ", num_dw=%" PRIu32
			     ", offset=0x%05" PRIx32 ", current=0x%016" PRIx64 "\n",
			     reinterpret_cast<uint64_t>(packet - offset), total_dw, offset,
			     reinterpret_cast<uint64_t>(packet));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				LOGF("\t%05" PRIx32 "%s %08" PRIx32 "\n", i, (i == offset ? ":" : " "), base[i]);
			}
			std::vector<std::pair<std::span<const uint32_t>, uint32_t>> stack;
			for (const auto& level: execution.m_buffer_stack) stack.emplace_back(level.commands, level.offset_dw);
			ReportUnknownPacket(m_renderer, m_pipeline, m_fetch_sync_sequence, stack, true);
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		const bool scout_draw = execution.m_scout_sequence != 0 && Scout::IsDraw(opcode);
		if (scout_draw) {
			m_scout_packet   = packet;
			m_scout_sequence = execution.m_scout_sequence;
			m_scout_ordinal  = execution.m_scout_ordinal;
			m_scout_skipped  = 0;
		}
		const auto packet_dw =
		    handler(*this, packet_header & ~1u, view + 1, remaining_dw, total_dw) + 1;
		EXIT_IF(packet_dw > remaining_dw);
		if (scout_draw) {
			m_scout_packet = nullptr;
			if (!execution.m_suspended) execution.m_scout_ordinal += 1 + std::exchange(m_scout_skipped, 0u);
		}
		if (execution.m_suspended) {
			return;
		}
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (!execution.m_next_buffer.empty()) {
			if (execution.m_chain) {
				cursor = {execution.m_next_buffer};
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
		if (execution.m_yield) {
			return;
		}
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances.value = num_instances;
	m_num_instances.sequence++;
}

uint32_t CommandProcessor::ResolveNumInstances(const GpuOperation& operation) {
	if (m_has_indirect_instances &&
	    m_indirect_instances_sequence == operation.num_instances.sequence) {
		const auto& gpu = m_gpu_indirect_instances;
		if (gpu.address != 0) {
			uint32_t count = gpu.count;
			if (gpu.count_address != 0) {
				const uint32_t written =
				    *reinterpret_cast<const volatile uint32_t*>(gpu.count_address);
				count = std::min(written, count);
			}
			m_indirect_instances =
			    count != 0 ? *reinterpret_cast<const volatile uint32_t*>(
			                     gpu.address + uint64_t {count - 1} * gpu.stride +
			                     offsetof(vk::DrawIndirectCommand, instanceCount))
			               : m_indirect_instances;
			m_gpu_indirect_instances = {};
		}
		return m_indirect_instances;
	}
	return operation.num_instances.value;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			constexpr uint64_t      ready_bit = 1ull << 63u;
			std::array<uint64_t, 32> results {};
			ReadDecisionMemory(address, results.data(), sizeof(results));
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						if (!m_occlusion_wait_requested) {
							m_occlusion_wait_requested = true;
							if (SoundFetchSyncV2()) {
								const uint64_t exec_before = m_pipeline != nullptr ? m_pipeline->ExecutedSequence() : 0;
								auto cb_extra = std::make_unique<std::vector<std::pair<uint64_t, uint64_t>>>();
								m_renderer.GetOcclusionQueries().CollectPendingRanges(*cb_extra);
								while (!m_occ_dumps.empty() && m_occ_dumps.front().first <= exec_before) {
									m_occ_dumps.pop_front();
								}
								for (const auto& [dseq, daddr]: m_occ_dumps) {
									(void)dseq;
									cb_extra->emplace_back(daddr, daddr + 16u * 2u * sizeof(uint64_t));
								}
								EmitCallback([this] {
									auto& queries = m_renderer.GetOcclusionQueries();
									if (queries.HasPendingDumps()) {
										GetScheduler().Finish();
										queries.PublishCompleted(true);
									}
								}, {}, !SmartCopyDrainEnabled(), false, false, 0, 0, std::move(cb_extra));
							} else {
								EmitCallback([this] {
									auto& queries = m_renderer.GetOcclusionQueries();
									if (queries.HasPendingDumps()) {
										GetScheduler().Finish();
										queries.PublishCompleted(true);
									}
								}, {}, !SmartCopyDrainEnabled(), false, true);
							}
						}
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
			m_occlusion_wait_requested = false;
		} break;
		case 0x03:
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			value = ReadDecisionValue<uint64_t>(address);
			break;
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
}

void CommandProcessor::CountDraw() {
	if (m_flush_draws == 0) {
		return;
	}
	if (const auto tick = GetScheduler().CurrentTick(); tick != m_flush_tick) {
		m_flush_tick = tick;
		m_draws      = 0;
	}
	if (m_draws == m_flush_draws) {
		GetScheduler().Flush();
		m_flush_tick = GetScheduler().CurrentTick();
		m_draws      = 0;
	}
	m_draws++;
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	m_resolve_batch_work++;
	m_ops_since_writeback = true;
	args.index_type_and_size = m_index_type_and_size;
	auto operation       = MakeOperation(GpuOperationKind::DrawIndex);
	operation.draw_index = args;
	Emit(std::move(operation));
}

void CommandProcessor::ExecuteDrawIndex(const GpuOperation& operation, DrawIndexArgs args) {
	NoteRecordedWork();
	if (args.instance_count == 0) {
		args.instance_count = ResolveNumInstances(operation);
	}
	auto& executor = m_renderer.GetRenderExecutor();
	if (args.indirect.address == 0 &&
	    (executor.TableXprTry(CurrentBuffer(), 0, 1, 0, 0, 0, vk::IndexType::eUint16, &args, operation.clean) ||
	     (!executor.TableStoreRequested() && executor.NativeXprTryDirect(CurrentBuffer(), args)))) {
		return;
	}
	executor.DrawIndex(CurrentBuffer(), args);
	if (args.indirect.address == 0) {
		executor.NativeXprEndDraw();
	}
}

const void* CommandProcessor::IndexAddress(uint64_t base, uint32_t type_and_size,
                                           uint32_t first_index) {
	uint64_t index_size = 0;
	switch (type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", type_and_size);
	}
	return reinterpret_cast<const void*>(base + first_index * index_size);
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	return IndexAddress(m_index_base_addr, m_index_type_and_size, first_index);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets) {
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed, const uint32_t* run_offsets) {
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	m_resolve_batch_work++;
	m_ops_since_writeback = true;
	auto operation          = MakeOperation(GpuOperationKind::DrawIndirect);
	operation.draw_indirect = {.args_base         = m_draw_indirect_args_base_addr,
	                           .data_offset       = data_offset,
	                           .max_count         = max_count_or_count,
	                           .count_addr        = count_addr,
	                           .stride            = stride_in_bytes,
	                           .draw_initiator    = draw_initiator,
	                           .index_buffer_size = m_index_buffer_size,
	                           .index_type        = static_cast<uint8_t>(m_index_type_and_size),
	                           .indexed           = indexed,
	                           .multi             = true,
	                           .index_base        = m_index_base_addr,
	                           .registers         = registers,
	                           .run_offsets       = run_offsets};
	Emit(std::move(operation));
}

bool CommandProcessor::TakesDrawRuns() const {
	const auto& executor = m_renderer.GetRenderExecutor();
	return executor.TableDrewDraws() && (executor.TableHint(m_sh_ctx) & 1u) != 0;
}

void CommandProcessor::DrawIndirectRun(const uint32_t* packets, uint32_t count, IndirectDrawRegisters registers,
                                       uint32_t draw_initiator) {
	DrawIndirectMulti(packets[0], count, nullptr, sizeof(vk::DrawIndexedIndirectCommand), registers, draw_initiator,
	                  true, packets);
}

static bool PatchUserSgpr(HW::Shader& shaders, uint32_t location, uint32_t value) {
	const auto in  = [location](uint32_t base) { return location >= base && location < base + 32u; };
	const auto set = [value](const HW::UserSgprInfo& sgprs, uint32_t id, auto&& setter) {
		if (sgprs.value[id] == value) {
			return false;
		}
		setter(id, value);
		return true;
	};
	if (in(Pm4::SPI_SHADER_USER_DATA_GS_0)) {
		return set(shaders.GetVs().gs_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_GS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetGsUserSgpr(id, v); });
	}
	if (in(Pm4::SPI_SHADER_USER_DATA_HS_0)) {
		return set(shaders.GetVs().hs_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_HS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetHsUserSgpr(id, v); });
	}
	if (in(Pm4::SPI_SHADER_USER_DATA_PS_0)) {
		return set(shaders.GetPs().ps_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_PS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetPsUserSgpr(id, v); });
	}
	EXIT("unsupported indirect draw offset register 0x%" PRIx32 "\n", location);
	return false;
}

bool CommandProcessor::PatchIndirectDrawOffsets(const GpuOperation& operation,
                                                uint32_t vertex_offset, uint32_t instance_offset,
                                                uint32_t first_index, uint32_t draw_index) {
	const auto& registers = operation.draw_indirect.registers;
	if (registers.vertex_offset == Pm4::SH_NOP && registers.instance_offset == Pm4::SH_NOP &&
	    registers.index_offset == Pm4::SH_NOP && registers.draw_index == Pm4::SH_NOP) {
		return false;
	}
	const std::pair<uint32_t, uint32_t> writes[] = {{registers.vertex_offset, vertex_offset},
	                                                {registers.instance_offset, instance_offset},
	                                                {registers.index_offset, first_index},
	                                                {registers.draw_index, draw_index}};
	if (m_pipeline == nullptr) {
		for (const auto& [location, value]: writes) {
			if (location == Pm4::SH_NOP) {
				continue;
			}
			EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
			                     g_hw_sh_indirect_func[location] == nullptr);
			g_hw_sh_indirect_func[location](*this, location, value);
		}
		return true;
	}
	if (m_indirect_shaders == nullptr) {
		m_indirect_shaders = std::make_unique<HW::Shader>();
	}
	*m_indirect_shaders = *operation.state.shaders;
	bool changed        = false;
	for (const auto& [location, value]: writes) {
		if (location != Pm4::SH_NOP) {
			changed |= PatchUserSgpr(*m_indirect_shaders, location, value);
		}
	}
	if (changed) {
		m_renderer.GetRenderExecutor().UseResolvedDraw(nullptr);
	}
	GetScheduler().Begin(*operation.state.context, *operation.state.user_config,
	                     *m_indirect_shaders);
	return true;
}

void CommandProcessor::ExecuteDrawIndirect(const GpuOperation& operation) {
	const auto& indirect = operation.draw_indirect;
	if (indirect.max_count == 0) {
		return;
	}
	const auto  args_addr = indirect.args_base + indirect.data_offset;
	const auto& registers = indirect.registers;
	const auto record_address = [&](uint32_t i) {
		return indirect.run_offsets != nullptr ? indirect.args_base + indirect.run_offsets[5 * i]
		                                       : args_addr + uint64_t {i} * indirect.stride;
	};
	const auto count_address = reinterpret_cast<uint64_t>(indirect.count_addr);
	uint32_t   first_cpu_draw = 0;
	DrawIndirectArgs records {args_addr, indirect.max_count, indirect.stride};
	records.count_address = count_address;
	if ((count_address == 0 || (m_renderer.GetGraphics().indirect_draws_enabled &&
	                            (count_address & 3u) == 0)) &&
	    IndirectDrawOffsets(registers, records.offsets) &&
	    (!indirect.indexed || indirect.index_buffer_size != 0)) {
		m_gpu_indirect_instances = records;
		if (indirect.run_offsets != nullptr) {
			m_gpu_indirect_instances.address = record_address(indirect.max_count - 1);
			m_gpu_indirect_instances.count   = 1;
		}
		m_indirect_instances_sequence = operation.num_instances.sequence;
		m_has_indirect_instances      = true;
		NoteRecordedWork();
		auto& executor = m_renderer.GetRenderExecutor();
		if (indirect.indexed && count_address == 0 && indirect.max_count <= 64 &&
		    indirect.stride >= sizeof(vk::DrawIndexedIndirectCommand) && (indirect.stride & 3u) == 0 &&
		    (indirect.index_type == 0 || indirect.index_type == 1) &&
		    (executor.TableXprTry(CurrentBuffer(), args_addr, indirect.max_count, indirect.stride,
		                          indirect.index_base,
		                          uint64_t {indirect.index_buffer_size} * (indirect.index_type == 0 ? 2u : 4u),
		                          indirect.index_type == 0 ? vk::IndexType::eUint16 : vk::IndexType::eUint32,
		                          nullptr, operation.clean, records.offsets, indirect.run_offsets) ||
		     (indirect.max_count == 1 && !executor.TableStoreRequested() &&
		      executor.NativeXprTry(CurrentBuffer(), args_addr, indirect.index_base,
		                            uint64_t {indirect.index_buffer_size} *
		                                (indirect.index_type == 0 ? 2u : 4u),
		                            indirect.index_type == 0 ? vk::IndexType::eUint16
		                                                     : vk::IndexType::eUint32)))) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, indirect.max_count);
			return;
		}
		while (indirect.run_offsets != nullptr && first_cpu_draw < indirect.max_count) {
			DrawIndirectArgs record = records;
			record.address          = record_address(first_cpu_draw);
			record.count            = 1;
			const bool drawn_one =
			    executor.DrawIndex(CurrentBuffer(), {.index_count         = indirect.index_buffer_size,
			                                         .index_addr          = IndexAddress(indirect.index_base,
			                                                                             indirect.index_type, 0),
			                                         .index_type_and_size = indirect.index_type,
			                                         .indirect            = record});
			executor.NativeXprEndDraw();
			if (!drawn_one) break;
			Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, 1);
			if (++first_cpu_draw == indirect.max_count) return;
		}
		if (indirect.run_offsets == nullptr) {
			const bool drawn =
			    indirect.indexed
			        ? executor.DrawIndex(CurrentBuffer(),
			                             {.index_count         = indirect.index_buffer_size,
			                              .index_addr          = IndexAddress(indirect.index_base,
			                                                                  indirect.index_type, 0),
			                              .index_type_and_size = indirect.index_type,
			                              .indirect            = records})
			        : executor.DrawAuto(CurrentBuffer(), {.indirect = records});
			executor.NativeXprEndDraw();
			if (drawn) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws,
				                           indirect.max_count);
				return;
			}
		}
	}

	uint32_t draw_count = indirect.max_count;
	if (indirect.count_addr != nullptr) {
		draw_count = *indirect.count_addr;
		if (draw_count > indirect.max_count) {
			draw_count = indirect.max_count;
		}
	}
	m_gpu_indirect_instances = {};
	if (draw_count <= first_cpu_draw) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count - first_cpu_draw);

	const uint32_t max_indices = indirect.index_buffer_size != 0 ? indirect.index_buffer_size : UINT32_MAX;
	for (uint32_t i = first_cpu_draw; i < draw_count; i++) {
		const auto* record_addr = reinterpret_cast<const void*>(record_address(i));

		if (!indirect.indexed) {
			vk::DrawIndirectCommand args {};
			std::memcpy(&args, record_addr, sizeof(args));
			m_indirect_instances          = args.instanceCount;
			m_indirect_instances_sequence = operation.num_instances.sequence;
			m_has_indirect_instances      = true;
			PatchIndirectDrawOffsets(operation, args.firstVertex, args.firstInstance, 0, i);
			ExecuteDrawAuto(operation, {.vertex_count   = args.vertexCount,
			                            .instance_count = args.instanceCount,
			                            .first_vertex   = args.firstVertex,
			                            .first_instance = args.firstInstance,
			                            .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		vk::DrawIndexedIndirectCommand args {};
		std::memcpy(&args, record_addr, sizeof(args));
		PatchIndirectDrawOffsets(operation, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);

		const auto*    index_addr = IndexAddress(indirect.index_base, indirect.index_type, args.firstIndex);
		const uint32_t index_count = std::min(args.indexCount, max_indices);
		m_indirect_instances          = args.instanceCount;
		m_indirect_instances_sequence = operation.num_instances.sequence;
		m_has_indirect_instances      = true;
		ExecuteDrawIndex(operation, {.index_count         = index_count,
		                             .index_addr          = index_addr,
		                             .instance_count      = args.instanceCount,
		                             .index_type_and_size = indirect.index_type,
		                             .base_vertex    = args.vertexOffset,
		                             .first_instance = args.firstInstance,
		                             .offset_source  = DrawOffsetSource::IndirectArgs});
	}
}

Psr::Shader CommandProcessor::ComputePsrShader(uint64_t data_addr) {
	auto [it, inserted] = m_cs_psr_shaders.try_emplace(data_addr, Psr::Shader::None);
	if (inserted) {
		it->second = Psr::IdentifyShader(data_addr);
	}
	return it->second;
}

static void ReadGuestAroundGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(vaddr, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	}
}

static uint32_t ReadRefitBlasSize(uint64_t blas) {
	uint32_t size = 0;
	ReadGuestAroundGpuWrites(blas + 16, &size, sizeof(size));
	return size;
}

static void ReportRefitOutsideGuest(std::span<const std::pair<uint64_t, uint32_t>> dropped) {
	for (const auto& [blas, size]: dropped) {
		Common::HackNotice::Report("BLAS refit skipped for a BLAS outside guest memory", "CommandProcessor::EmitHleRefit",
		                           0, 0, fmt::format("BLAS 0x{:x}, {} bytes", blas, size));
	}
}

bool CommandProcessor::HleBlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return false;
	}
	using Psr::Shader;
	const auto shader       = ComputePsrShader(data_addr);
	const bool base515      = Psr::LibraryGeneration() == Psr::Generation::Base515;
	const bool refit_shader = shader == Shader::QbvhFanRefitCopyDispatchArgs ||
	                          shader == Shader::QbvhFanRefitAsync ||
	                          shader == Shader::QbvhFanRefitRecoverAabbs ||
	                          shader == Shader::QbvhRefitBottomLevel ||
	                          (base515 && shader == Shader::QbvhFanRefitAsyncShaderMesh);
	if (base515 && m_hle_refit_window && shader != Shader::QbvhFanRefitCopyDispatchArgs) {
		EmitHleRefitArgs();
	}
	if (!refit_shader) {
#if defined(ANYPS5_KYTY)
		if (shader == Shader::BasicsFillDword) {
			return false;
		}
#endif
		if (m_hle_refit_window && shader != Shader::None) {
			Psr::StopReplacement("a BLAS refit runs a pass the native refit does not replace",
			                     ShaderRegisteredName(data_addr));
			if (shader == Shader::MortonCaptureMemory) {
				m_hle_refit_window = false;
				EmitHleRefit();
			}
		}
		return false;
	}
	if (!m_hle_refit_window) {
		if (shader != Shader::QbvhFanRefitCopyDispatchArgs || !Psr::ReplacementEnabled()) {
			return false;
		}
		m_hle_refit_window = true;
		m_hle_refit_blases.clear();
		m_hle_refit_geometries.clear();
		m_hle_refit_finished = 0;
		m_hle_refit_args     = 0;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
#if defined(ANYPS5_KYTY)
	const bool base148 = Psr::LibraryGeneration() == Psr::Generation::Base148;
#endif
	if (shader == Shader::QbvhFanRefitCopyDispatchArgs) {
#if defined(ANYPS5_KYTY)
		const uint64_t blas = (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull;
		if (!base148 || std::find(m_hle_refit_blases.begin(), m_hle_refit_blases.end(), blas) ==
		                    m_hle_refit_blases.end()) {
			m_hle_refit_blases.push_back(blas);
		}
#else
		m_hle_refit_blases.push_back((uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) &
		                             0xffffffffffffull);
#endif
	} else if (shader == Shader::QbvhFanRefitAsyncShaderMesh) {
		return false;
	} else if (shader == Shader::QbvhFanRefitAsync) {
#if defined(ANYPS5_KYTY)
		const bool geometry_s6 = Psr::LibraryGeneration() == Psr::Generation::Base252 || base148;
#else
		const bool geometry_s6 = Psr::LibraryGeneration() == Psr::Generation::Base252;
#endif
		m_hle_refit_geometries.push_back(
		    {.blas     = uint64_t {user[4]} | (uint64_t {user[5] & 0xffffu} << 32u),
		     .table    = uint64_t {user[0]} | (uint64_t {user[1] & 0xffffu} << 32u),
		     .geometry = geometry_s6 ? user[6] : user[8]});
	} else if (shader == Shader::QbvhRefitBottomLevel &&
	           ++m_hle_refit_finished == m_hle_refit_blases.size()) {
		m_hle_refit_window = false;
		EmitHleRefit();
	}
	return true;
}

void CommandProcessor::EmitHleRefitArgs() {
	if (m_hle_refit_args >= m_hle_refit_blases.size()) {
		return;
	}
	std::vector<uint64_t> blases(m_hle_refit_blases.begin() + static_cast<ptrdiff_t>(m_hle_refit_args),
	                             m_hle_refit_blases.end());
	m_hle_refit_args = m_hle_refit_blases.size();
	std::vector<std::pair<uint64_t, uint64_t>> write_ranges;
	bool                                       opaque = false;
	for (const auto blas: blases) {
		if (blas == 0) continue;
		const auto sz = ReadRefitBlasSize(blas);
		if (sz == 0) {
			if (SoundFetchSyncDiag()) {
				static uint32_t s_cnt = 0;
				if (s_cnt++ < 16) std::fprintf(stderr, "[sfs-diag] EmitHleRefitArgs opaque blas=0x%llx\n", (unsigned long long)blas);
			}
			opaque = true;
			break;
		}
		write_ranges.emplace_back(blas, sz);
	}
	uint64_t                                                      cb_b = 0, cb_e = 0;
	std::unique_ptr<std::vector<std::pair<uint64_t, uint64_t>>> cb_extra;
	if (!opaque && write_ranges.size() == 1) {
		cb_b = write_ranges[0].first;
		cb_e = write_ranges[0].first + write_ranges[0].second;
	} else if (!opaque && write_ranges.size() > 1) {
		cb_extra = std::make_unique<std::vector<std::pair<uint64_t, uint64_t>>>();
		cb_extra->reserve(write_ranges.size());
		for (const auto& [addr, sz]: write_ranges) {
			cb_extra->emplace_back(addr, addr + sz);
		}
	}
	const auto seq = EmitCallback([this, blases = std::move(blases)] {
		auto&                                     context = m_renderer;
		auto&                                     cache   = context.GetBufferCache();
		auto                                      refit   = blases;
		std::vector<uint32_t>                     sizes;
		std::vector<RayTracing::HleRefitGeometry> none;
		ReportRefitOutsideGuest(RayTracing::DropHleRefitOutsideGuest(refit, sizes, none, ReadRefitBlasSize));
		for (size_t i = 0; i < refit.size(); i++) {
			if (refit[i] != 0 && sizes[i] > RayTracing::HleRefitBlasHeaderBytes) {
				(void)cache.ObtainBuffer(refit[i], sizes[i], true);
			}
		}
		context.PrepareBda(true, false);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		context.GetRayTracing()->RecordHleRefit(command.Handle(), refit, {}, 2, true);
	}, {}, true, false, opaque, cb_b, cb_e, std::move(cb_extra));
	if (!opaque) {
		for (const auto& [addr, sz]: write_ranges) {
			NoteGuestWrite(seq, addr, sz);
		}
	}
}

void CommandProcessor::EmitHleRefit() {
	const auto     generation    = Psr::LibraryGeneration();
#if defined(ANYPS5_KYTY)
	const uint32_t header_layout = generation == Psr::Generation::Base252 || generation == Psr::Generation::Base148
	                                   ? 1u
	                               : generation == Psr::Generation::Base515 ? 2u
	                                                                        : 0u;
#else
	const uint32_t header_layout = generation == Psr::Generation::Base252   ? 1u
	                               : generation == Psr::Generation::Base515 ? 2u
	                                                                        : 0u;
#endif
	if (header_layout == 2) {
		EmitHleRefitArgs();
	}
	std::vector<std::pair<uint64_t, uint64_t>> write_ranges;
	bool                                       opaque = false;
	for (const auto blas: m_hle_refit_blases) {
		if (blas == 0) continue;
		const auto sz = ReadRefitBlasSize(blas);
		if (sz == 0) {
			if (SoundFetchSyncDiag()) {
				static uint32_t s_cnt = 0;
				if (s_cnt++ < 16) std::fprintf(stderr, "[sfs-diag] EmitHleRefit opaque blas=0x%llx\n", (unsigned long long)blas);
			}
			opaque = true;
			break;
		}
		write_ranges.emplace_back(blas, sz);
	}
	uint64_t                                                      cb_b = 0, cb_e = 0;
	std::unique_ptr<std::vector<std::pair<uint64_t, uint64_t>>> cb_extra;
	if (!opaque && write_ranges.size() == 1) {
		cb_b = write_ranges[0].first;
		cb_e = write_ranges[0].first + write_ranges[0].second;
	} else if (!opaque && write_ranges.size() > 1) {
		cb_extra = std::make_unique<std::vector<std::pair<uint64_t, uint64_t>>>();
		cb_extra->reserve(write_ranges.size());
		for (const auto& [addr, sz]: write_ranges) {
			cb_extra->emplace_back(addr, addr + sz);
		}
	}
	const auto seq = EmitCallback([this, blases = m_hle_refit_blases, refs = m_hle_refit_geometries, header_layout] {
		auto&                                          context = m_renderer;
		auto&                                          cache   = context.GetBufferCache();
		std::vector<RayTracing::HleRefitGeometry> geometries;
		geometries.reserve(refs.size());
		uint64_t last_vertices = 0;
		for (const auto& ref: refs) {
			if (ref.blas == 0 || ref.table == 0) {
				continue;
			}
			std::array<uint32_t, 30> entry {};
			ReadGuestAroundGpuWrites(ref.table + uint64_t {ref.geometry} * 120u, entry.data(),
			                         sizeof(entry));
			RayTracing::HleRefitGeometry geometry {.blas = ref.blas, .geometry = ref.geometry};
			std::memcpy(geometry.vsharp.data(), &entry[2], sizeof(geometry.vsharp));
			std::memcpy(geometry.matrix.data(), &entry[14], sizeof(geometry.matrix));
			ShaderBufferResource vsharp;
			std::memcpy(vsharp.fields, geometry.vsharp.data(), sizeof(vsharp.fields));
			if (vsharp.Base48() != 0 && vsharp.Base48() != last_vertices && vsharp.GetSize() != 0) {
				if (!cache.PrepareDeviceAddressRead(vsharp.Base48(), vsharp.GetSize())) {
					continue;
				}
				last_vertices = vsharp.Base48();
			}
			geometries.push_back(geometry);
		}
		auto                  refit = blases;
		std::vector<uint32_t> sizes;
		ReportRefitOutsideGuest(RayTracing::DropHleRefitOutsideGuest(refit, sizes, geometries, ReadRefitBlasSize));
		constexpr uint32_t header_bytes = RayTracing::HleRefitBlasHeaderBytes;
		for (size_t i = 0; i < refit.size(); i++) {
			const auto blas = refit[i];
			const auto size = sizes[i];
			if (blas != 0 && size > header_bytes && header_layout == 2) {
				(void)cache.ObtainBuffer(blas, size, true);
			} else if (blas != 0 && size > header_bytes) {
				(void)cache.PrepareDeviceAddressRead(blas, header_bytes);
				(void)cache.ObtainBuffer(blas + header_bytes, size - header_bytes, true);
			}
		}
		context.PrepareBda(true, false);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		context.GetRayTracing()->RecordHleRefit(command.Handle(), refit, geometries, header_layout);
	}, {}, true, false, opaque, cb_b, cb_e, std::move(cb_extra));
	if (!opaque) {
		for (const auto& [addr, sz]: write_ranges) {
			NoteGuestWrite(seq, addr, sz);
		}
	}
}

bool CommandProcessor::HleTlasBuild::Native() const {
	return count == 0 || (input != 0 && stride >= 96 && stride % 16 == 0 &&
	                      count <= RayTracing::HleTlasMaxInstances);
}

bool CommandProcessor::HleTlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return false;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::None) {
		return false;
	}
	if (!Psr::IsTopLevelBuildShader(shader)) {
		if (m_hle_tlas_window) {
			Psr::StopReplacement("a top level build runs a pass the native build does not replace",
			                     ShaderRegisteredName(data_addr));
			if (shader == Shader::MortonCaptureMemory) {
				m_hle_tlas_window = false;
				if (!m_hle_tlas_observe) {
					m_hle_tlas_builds.resize(m_hle_tlas_finished);
					EmitHleTlas();
				}
			}
		}
		return false;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
	const auto  list = [&] {
		const bool base252 = Psr::LibraryGeneration() == Psr::Generation::Base252;
		const auto v       = base252 ? 4u : 6u;
		return HleTlasBuild {.input  = uint64_t {user[v]} | (uint64_t {user[v + 1] & 0xffffu} << 32u),
		                     .stride = (user[v + 1] >> 16u) & 0x3fffu,
		                     .count  = user[v + 2],
		                     .format = base252 ? RayTracing::HleTlasFormat::Base252
		                                       : RayTracing::HleTlasFormat::Base460};
	};
	if (m_guest_tlas_builds != 0) {
		if (shader == Shader::MortonComputeBoundingBoxForInstances) {
			m_guest_tlas_builds++;
		} else if (shader == Shader::CollapseToQbvhSimpleTop) {
			m_guest_tlas_builds--;
		}
		return false;
	}
	if (!m_hle_tlas_window) {
		if (shader != Shader::MortonComputeBoundingBoxForInstances || !Psr::ReplacementEnabled()) {
			return false;
		}
		if (!list().Native()) {
			m_guest_tlas_builds = 1;
			return false;
		}
		m_hle_tlas_window = true;
		m_hle_tlas_builds.clear();
		m_hle_tlas_finished = 0;
		m_hle_tlas_observe = !m_hle_tlas_known;
	}
	if (m_hle_tlas_observe) {
		if (shader == Shader::MortonComputeBoundingBoxForInstances) {
			m_hle_tlas_builds.emplace_back();
		} else if (shader == Shader::CollapseToQbvhSimpleTop && ++m_hle_tlas_finished >= m_hle_tlas_builds.size()) {
			m_hle_tlas_window = false;
			m_hle_tlas_known  = Psr::ReplacementEnabled();
		}
		return false;
	}
	if (shader == Shader::MortonComputeBoundingBoxForInstances) {
		m_hle_tlas_builds.push_back(list());
	}
	if (shader != Shader::CollapseToQbvhSimpleTop) {
		return true;
	}
	if (m_hle_tlas_finished < m_hle_tlas_builds.size()) {
		m_hle_tlas_builds[m_hle_tlas_finished].header =
		    (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull;
	}
	if (++m_hle_tlas_finished < m_hle_tlas_builds.size()) {
		return true;
	}
	m_hle_tlas_window = false;
	EmitHleTlas();
	return true;
}

void CommandProcessor::EmitHleTlas() {
	std::vector<std::pair<uint64_t, uint64_t>> write_ranges;
	for (const auto& build: m_hle_tlas_builds) {
		if (build.header == 0 || !build.Native()) continue;
		std::array<uint32_t, 32> header {};
		const auto               size = RayTracing::HleTlasHeader(build.count, build.format, header);
		if (GuestRange {build.header, size}.Valid()) {
			write_ranges.emplace_back(build.header, size);
		}
	}
	uint64_t                                                      cb_b = 0, cb_e = 0;
	std::unique_ptr<std::vector<std::pair<uint64_t, uint64_t>>> cb_extra;
	if (write_ranges.size() == 1) {
		cb_b = write_ranges[0].first;
		cb_e = write_ranges[0].first + write_ranges[0].second;
	} else if (write_ranges.size() > 1) {
		cb_extra = std::make_unique<std::vector<std::pair<uint64_t, uint64_t>>>();
		cb_extra->reserve(write_ranges.size());
		for (const auto& [addr, sz]: write_ranges) {
			cb_extra->emplace_back(addr, addr + sz);
		}
	}
	const auto seq = EmitCallback([this, builds = m_hle_tlas_builds] {
		auto&                 context = m_renderer;
		auto&                 cache   = context.GetBufferCache();
		std::vector<uint8_t>  list;
		std::vector<uint64_t> blases;
		std::vector<uint8_t>  recorded(builds.size());
		for (size_t index = 0; index < builds.size(); index++) {
			const auto& build = builds[index];
			if (build.header == 0 || !build.Native()) {
				Common::HackNotice::Report(
				    "native TLAS build skipped for an instance list it cannot read",
				    "CommandProcessor::HleTlasDispatch", 0, build.stride,
				    fmt::format("{} instances of {} bytes at 0x{:x}, TLAS at 0x{:x}", build.count,
				                build.stride, build.input, build.header));
				continue;
			}
			std::array<uint32_t, 32> header {};
			const auto size = RayTracing::HleTlasHeader(build.count, build.format, header);
			if (!GuestRange {build.header, size}.Valid()) {
				Common::HackNotice::Report("native TLAS build skipped for a TLAS outside guest memory",
				                           "CommandProcessor::HleTlasDispatch", 0, build.stride,
				                           fmt::format("TLAS at 0x{:x}, {} bytes", build.header, size));
				continue;
			}
			if (build.count != 0) {
				const auto bytes = uint64_t {build.stride} * build.count;
				if (!cache.PrepareDeviceAddressRead(build.input, bytes)) {
					continue;
				}
				list.resize(bytes);
				ReadGuestAroundGpuWrites(build.input, list.data(), bytes);
				blases.clear();
				for (uint32_t i = 0; i < build.count; i++) {
					uint64_t blas = 0;
					std::memcpy(&blas, list.data() + uint64_t {i} * build.stride, sizeof(blas));
					if (blas != 0) {
						blases.push_back(blas);
					}
				}
				std::ranges::sort(blases);
				blases.erase(std::unique(blases.begin(), blases.end()), blases.end());
				constexpr uint64_t BlasReadSize = 256 + 64;
				for (const auto blas: blases) {
					if (context.IsMapped(blas, BlasReadSize) && !cache.IsRegionGpuModified(blas, BlasReadSize)) {
						(void)cache.PrepareDeviceAddressRead(blas, BlasReadSize);
					}
				}
			}
			Libs::LibKernel::Memory::WriteBacking(build.header, header.data(), sizeof(header));
			(void)cache.ObtainBuffer(build.header + 256u, size - 256u, true);
			context.NoteHleTlas(build.header, size, build.count != 0 ? blases : std::vector<uint64_t> {});
			recorded[index] = 1;
		}
		context.PrepareBda(true, false);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		for (size_t index = 0; index < builds.size(); index++) {
			if (recorded[index] != 0) {
				const auto& build = builds[index];
				context.GetRayTracing()->RecordHleTlas(command.Handle(), build.input,
				                                            build.count, build.stride,
				                                            build.header, build.format);
			}
		}
	}, {}, true, false, false, cb_b, cb_e, std::move(cb_extra));
	for (const auto& [addr, sz]: write_ranges) {
		NoteGuestWrite(seq, addr, sz);
	}
}

void CommandProcessor::PsrBlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::Trinity) {
		Psr::StopReplacement("the game builds kTrinity BVHs", ShaderRegisteredName(data_addr));
	}
	const auto generation = Psr::LibraryGeneration();
	if (!Psr::ReplacementEnabled() ||
	    (generation != Psr::Generation::Base460 && generation != Psr::Generation::Base252 &&
	     generation != Psr::Generation::Base148)) {
		m_psr_blas_builds.clear();
		m_psr_captured.clear();
		return;
	}
	const bool base252 = generation == Psr::Generation::Base252;
	const bool base148 = generation == Psr::Generation::Base148;
	auto       pass    = shader;
	if (base252 && shader == Shader::CollapseToQbvhSimpleTop && !m_hle_tlas_window && m_guest_tlas_builds == 0) {
		pass = Shader::CollapseToQbvhSimpleBottom;
	}
	if (pass != Shader::MortonComputeBoundingBoxForVertices && pass != Shader::MortonComputeCodeForMesh &&
	    pass != Shader::CollapseToQbvhSimpleBottom && pass != Shader::MortonCaptureMemory &&
	    pass != Shader::DecompressHeaderBase && pass != Shader::DecompressComputeFanNode) {
		return;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
	const auto address = [&](uint32_t sgpr) {
		return uint64_t {user[sgpr]} | (uint64_t {user[sgpr + 1] & 0xffffu} << 32u);
	};
	if (shader == Shader::MortonCaptureMemory) {
		if (m_psr_captured.size() >= 4096) {
			m_psr_captured.clear();
		}
		m_psr_captured[address(0)] = user[2];
		if (!base148) {
			EmitHostCommand([this, memory = address(0), size = user[2]] { m_renderer.NoteGuestBvhMemory(memory, size); }, false);
		}
		return;
	}
	if (shader == Shader::DecompressHeaderBase || shader == Shader::DecompressComputeFanNode) {
		const auto blas = base148 ? uint64_t {user[7]} | (uint64_t {user[2] & 0xffffu} << 32u)
		                          : uint64_t {user[6]} | (uint64_t {user[1] & 0xffffu} << 32u);
		const auto it   = m_psr_captured.find(blas);
		if (it == m_psr_captured.end()) {
			return;
		}
		if (shader == Shader::DecompressComputeFanNode) {
			m_psr_decompressed      = blas;
			m_psr_decompressed_size = it->second;
		}
		return;
	}
	constexpr uint32_t GeometryStride = 120;
	constexpr uint32_t MaxGeometries  = 1024;
	constexpr size_t MaxBuilds = 4096;
	if (shader == Shader::MortonComputeBoundingBoxForVertices || shader == Shader::MortonComputeCodeForMesh) {
		const auto table = address(0);
		const auto count = user[2];
		const auto geometry = shader == Shader::MortonComputeBoundingBoxForVertices ? user[9]
		                      : base252 || base148                                  ? user[6] >> 18u
		                                                                            : user[7];
		if (m_psr_blas_builds.size() >= MaxBuilds) {
			m_psr_blas_builds.clear();
		}
		auto& state = m_psr_blas_builds[address(4)];
		if (table != state.table || count != state.seen.size()) {
			state.table = count != 0 && count <= MaxGeometries ? table : 0;
			state.seen.assign(state.table != 0 ? count : 0, 0);
		}
		if (geometry < state.seen.size()) {
			state.seen[geometry] = 1;
		}
		return;
	}
	const auto blas = address(0);
	const auto primitives = base252 || base148 ? user[14] + 1u : user[14];
	const auto it         = m_psr_blas_builds.find(address(2));
	if (it == m_psr_blas_builds.end()) {
		return;
	}
	const auto table = it->second.table;
	const auto seen  = std::move(it->second.seen);
	m_psr_blas_builds.erase(it);
	if (blas == 0 || table == 0 || std::ranges::find(seen, 0) != seen.end()) {
		return;
	}
	RayTracing::GuestBlasBuild build {.blas_va = blas, .header_layout = base148 ? 2u : base252 ? 1u : 0u};
	std::vector<uint32_t>            entries(seen.size() * GeometryStride / 4);
	ReadGuestAroundGpuWrites(table, entries.data(), entries.size() * 4);
	uint64_t triangles = 0;
	for (size_t g = 0; g < seen.size(); g++) {
		const auto* entry = &entries[g * GeometryStride / 4];
		if (entry[0] != 1) {
			return;
		}
		build.geometries.emplace_back(entry[8], (entry[1] & 1u) != 0);
		triangles += entry[8];
	}
	if (triangles == 0 || primitives < triangles) {
		return;
	}
	m_psr_blas_built = std::move(build);
}

void CommandProcessor::GuestTlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::MortonComputeBoundingBoxForInstances) {
		EmitHostCommand([this] { m_renderer.ForgetHleTlas(0); }, false);
	} else if (shader == Shader::CollapseToQbvhSimpleTop) {
		const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
		EmitHostCommand([this, header = (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull] {
			m_renderer.ForgetHleTlas(header);
		}, false);
	}
}

void CommandProcessor::EmitPsrBlasBuilt() {
	if (m_psr_decompressed != 0) {
		EmitHostCommand([this, blas = m_psr_decompressed, size = m_psr_decompressed_size] {
			m_renderer.GetRayTracing()->NoteGuestBlasDecompressed(blas, size);
		}, false);
		m_psr_decompressed = 0;
	}
	if (m_psr_blas_built.blas_va == 0) {
		return;
	}
	EmitHostCommand([this, build = std::move(m_psr_blas_built)] {
		m_renderer.GetRayTracing()->NoteGuestBlasBuilds(std::span(&build, 1));
	}, false);
	m_psr_blas_built = {};
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	PsrBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (HleTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr) ||
	    HleBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr)) {
		return;
	}
	GuestTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (RecordDispatchInputs()) {
		auto& dumped = g_dumped_dispatches[g_dumped_dispatch_count++ % g_dumped_dispatches.size()];
		dumped.data_addr = GetShCtx().GetCs().cs_regs.data_addr;
		dumped.args_addr = 0;
		std::copy_n(GetShCtx().GetCs().cs_user_sgpr.value, dumped.sgpr.size(), dumped.sgpr.begin());
		dumped.groups[0] = thread_group_x; dumped.groups[1] = thread_group_y; dumped.groups[2] = thread_group_z;
	}
	GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_resolve_batch_work++;
	m_ops_since_writeback = true;
	auto operation     = MakeOperation(GpuOperationKind::DispatchDirect);
	operation.dispatch = {.thread_group_x = thread_group_x,
	                      .thread_group_y = thread_group_y,
	                      .thread_group_z = thread_group_z,
	                      .mode           = mode};
	Emit(std::move(operation));
	EmitPsrBlasBuilt();
}

void CommandProcessor::ExecuteDispatchDirect(const GpuOperation& operation, uint32_t thread_group_x,
                                             uint32_t thread_group_y, uint32_t thread_group_z,
                                             uint32_t mode) {
	NoteRecordedWork();

	auto& executor = m_renderer.GetRenderExecutor();
	if (auto* sort = executor.TakeSortChain(); sort != nullptr) [[unlikely]] {
		// The first pass of a segment of the key sort: the native sort stands in for all its passes.
		if (executor.SortChainDispatch(CurrentBuffer(), *sort)) {
			return;
		}
	}
	executor.DispatchDirect(CurrentBuffer(), thread_group_x, thread_group_y, thread_group_z, mode,
	                        IsAsyncComputeQueue());
	if (SortChain::Mode() == 2 && executor.SortChainCompareDue()) [[unlikely]] {
		executor.SortChainCompare(CurrentBuffer());
	}
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	m_ops_since_writeback = true;
	const uint64_t out_base =
	    ((uint64_t {request.output[0]} | (uint64_t {request.output[1]} << 32u)) & 0xFFFFFFFFFFull) << 8u;
	const auto seq = EmitCallback([this, request] {
		m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
	}, {}, true, false, out_base == 0, out_base, out_base != 0 ? out_base + (64ull << 20u) : 0);
	if (out_base != 0) {
		NoteGuestWrite(seq, out_base, 64ull << 20u);
	}
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	PsrBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (HleTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr) ||
	    HleBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr)) {
		return;
	}
	GuestTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	if (RecordDispatchInputs()) {
		auto& dumped = g_dumped_dispatches[g_dumped_dispatch_count++ % g_dumped_dispatches.size()];
		dumped.data_addr = GetShCtx().GetCs().cs_regs.data_addr;
		dumped.args_addr = args_addr;
		std::copy_n(GetShCtx().GetCs().cs_user_sgpr.value, dumped.sgpr.size(), dumped.sgpr.begin());
		dumped.groups[0] = 0; dumped.groups[1] = 0; dumped.groups[2] = 0;
	}
	GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_resolve_batch_work++;
	m_ops_since_writeback = true;
	auto operation     = MakeOperation(GpuOperationKind::DispatchIndirect);
	operation.dispatch = {.mode = mode, .args_addr = args_addr};
	Emit(std::move(operation));
	EmitPsrBlasBuilt();
}

void CommandProcessor::ExecuteDispatchIndirect(const GpuOperation& operation) {
	const auto& dispatch = operation.dispatch;
	NoteRecordedWork();
	if ((dispatch.mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		m_renderer.GetRenderExecutor().DispatchIndirectThreads(CurrentBuffer(), dispatch.args_addr,
		                                                       dispatch.mode,
		                                                       IsAsyncComputeQueue());
		return;
	}
	m_renderer.GetRenderExecutor().DispatchIndirect(CurrentBuffer(),
	                                                dispatch.args_addr, dispatch.mode,
	                                                IsAsyncComputeQueue());
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	m_resolve_batch_work++;
	m_ops_since_writeback = true;
	auto operation      = MakeOperation(GpuOperationKind::DrawAuto);
	operation.draw_auto = args;
	Emit(std::move(operation));
}

void CommandProcessor::ExecuteDrawAuto(const GpuOperation& operation, DrawAutoArgs args) {
	NoteRecordedWork();
	if (args.instance_count == 0) {
		args.instance_count = ResolveNumInstances(operation);
	}
	m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args);
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	m_resolve_batch_work = 0;
	EmitCallback([this, label] {
		GetScheduler().Flush();
		m_renderer.GetVideoOut().WaitFlipDone(label);
	}, {}, false);
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		if (ElideNoopCallbacksLevel() >= 2u) {
			m_acquire_since_operation = true;
			m_flush_before_op         = true;
		}
		return;
	}

	const bool async_label    = AsyncReleaseMemEnabled() && data_sel >= 1u && data_sel <= 3u;
	const bool keep_gpu_chain = LeanComputeBarriersLevelCp() >= 2u && data_sel <= 3u;
	const auto destination    = reinterpret_cast<uint64_t>(address);
	uint64_t   rm_bytes       = 0;
	switch (data_sel) {
		case 1: rm_bytes = sizeof(uint32_t); break;
		case 2:
		case 3: rm_bytes = sizeof(uint64_t); break;
		case 5: rm_bytes = uint64_t {static_cast<uint32_t>(data) >> 16u} * sizeof(uint32_t); break;
		default: break;
	}
	const auto sequence = EmitCallback(
	    [=, this] {
		    ExecuteReleaseMem(data_sel, interrupt, address, data, interrupt_context_id);
	    },
	    {}, (!SmartCopyDrainEnabled() && !AsyncReleaseMemEnabled()) || (data_sel != 0 && !async_label),
	    keep_gpu_chain, false, rm_bytes != 0 ? destination : 0,
	    rm_bytes != 0 ? destination + rm_bytes : 0);
	switch (data_sel) {
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			NoteGuestWrite(sequence, destination, sizeof(value), &value);
			break;
		}
		case 2: NoteGuestWrite(sequence, destination, sizeof(data), &data); break;
		case 3: NoteGuestWrite(sequence, destination, sizeof(data)); break;
		case 5:
			NoteGuestWrite(sequence, destination,
			               uint64_t {static_cast<uint32_t>(data) >> 16u} * sizeof(uint32_t));
			break;
		default: break;
	}
}

#if defined(ANYPS5_KYTY)
bool CommandProcessor::LabelsAfterDumps() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_LABELS_AFTER_DUMPS");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_LABELS_AFTER_DUMPS: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

namespace {
struct LabelOrderStats {
	std::atomic<uint64_t> around {0};
	std::atomic<uint64_t> drains {0};
	std::atomic<uint64_t> drain_ns {0};
	std::atomic<int64_t>  last_line {0};
};
LabelOrderStats g_label_stats;

int64_t LabelClockNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}
} // namespace

void CommandProcessor::LogLabelSummary() {
	auto&      stats = g_label_stats;
	const auto now   = LabelClockNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto around   = stats.around.exchange(0, std::memory_order_relaxed);
	const auto drains   = stats.drains.exchange(0, std::memory_order_relaxed);
	const auto drain_ns = stats.drain_ns.exchange(0, std::memory_order_relaxed);
	if (around + drains == 0) {
		return;
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-labels] summary of the last {:.0f} s: {} RELEASE_MEM labels on a page the GPU wrote elsewhere deferred "
	    "behind the pending labels; the execute thread drained the GPU {} times to keep a label in order ({:.3f} s)\n",
	    static_cast<double>(now - last) / 1e9, around, drains, static_cast<double>(drain_ns) / 1e9));
}

bool CommandProcessor::LabelsAroundGpuWrites() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_LABELS_AROUND_GPU_WRITES");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_LABELS_AROUND_GPU_WRITES: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

#endif
void CommandProcessor::ExecuteReleaseMem(uint32_t data_sel, bool interrupt, void* address,
                                         uint64_t data, uint32_t interrupt_context_id) {
	const Common::FrameCensus::SiteTag site("release mem");
	(void)CurrentBuffer().Handle();

	namespace History = Common::ReleaseLabelHistory;
	const auto issue = data_sel >= 1 && data_sel <= 3
	                       ? History::Issue(reinterpret_cast<uint64_t>(address), data_sel == 1 ? 4 : 8) : 0;
	// A release published outside the host-copy FIFO must follow older accesses
	// to these backing bytes. A split or unavailable mapping cannot prove disjointness.
	// Not optional for correctness, so on unless KYTY_ORDER_RELEASE_LABELS=0: a label's reset still queued for the
	// copy worker otherwise lands after its release, the label stays 0 and the queue that waits for it never goes on
	// (black screen; reproduced with the launcher's balanced profile).
	const auto order_host_copies = [this, address](uint64_t size) {
		static const bool enabled = [] {
			const auto* v = std::getenv("KYTY_ORDER_RELEASE_LABELS");
			return v == nullptr || v[0] != '0';
		}();
		if (!enabled) return;
		auto* copies = GetScheduler().HostCopies();
		if (copies == nullptr || !GuestGpu::IsGpuThread() || copies->IsIdle()) return;
		const auto* backing = LibKernel::Memory::FindBackingPointer(reinterpret_cast<uint64_t>(address), size);
		if (backing == nullptr || copies->HasPendingGuestWrites() || copies->MayReadFrom(backing, size) ||
		    copies->MayWriteTo(backing, size)) {
			copies->Drain();
			copies->WaitGuestWrites();
		}
	};
	const auto write_label = [this, address, data_sel, interrupt, issue, &order_host_copies](const void* value, uint64_t size) {
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		auto&      buffers = m_renderer.GetBufferCache();
		if (AsyncReleaseMemEnabled() && !interrupt && data_sel >= 1u && data_sel <= 3u) {
			if (auto* copies = GetScheduler().HostCopies();
			    copies != nullptr && GuestGpu::IsGpuThread() && !copies->IsIdle()) {
				const bool valid    = GuestRange {vaddr, size}.Valid();
				const bool gpu_page = valid && buffers.IsRegionGpuModified(vaddr, size);
				if (valid && (!gpu_page || !buffers.HasGpuDirtyBytes(vaddr, size))) {
					if (void* backing = LibKernel::Memory::FindWritableBackingPointer(vaddr, size);
					    backing != nullptr) {
						if (!gpu_page) {
							m_renderer.PrepareGpuWrite(address, size);
							LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
						}
						if (size == sizeof(uint32_t)) {
							copies->QueueGuestWrite32(backing, *static_cast<const uint32_t*>(value), issue);
						} else {
							copies->QueueGuestWrite64(backing, *static_cast<const uint64_t*>(value), issue);
						}
						return;
					}
				}
				copies->Drain();
				copies->WaitGuestWrites();
			}
		}
		order_host_copies(size);
		const History::Scope publication(issue, History::Path::Inline, vaddr, value, size);
		if (!GuestRange {vaddr, size}.Valid() || !buffers.IsRegionGpuModified(vaddr, size) ||
		    buffers.HasGpuDirtyBytes(vaddr, size) ||
		    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			m_renderer.PrepareGpuWrite(address, size);
			std::memcpy(address, value, size);
			if (issue) History::Scope::Copied(vaddr, value, size);
			LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		}
	};
#if defined(ANYPS5_KYTY)
	const auto labels_pending = [this] {
		return (m_labels_after_dumps ? s_deferred_labels : m_deferred_labels)
		    .load(std::memory_order_acquire);
	};
#else
	const auto labels_pending = [this] { return m_deferred_labels.load(std::memory_order_acquire); };
#endif
	// KYTY_LABELS_AT_COMPLETION=1: an end-of-pipe label is written when the GPU has completed the work recorded
	// before it, as on the console, and not when the execution thread reaches it.  The guest frees and reuses
	// memory by these labels; written early they let it reuse memory the GPU has not read yet, which a buffer
	// that is guest memory then shows to the GPU.
	static const bool at_completion = [] {
		const char* value = std::getenv("KYTY_LABELS_AT_COMPLETION");
		return value != nullptr && value[0] == '1';
	}();
	if (data_sel != 0 &&
	    (at_completion || m_renderer.GetOcclusionQueries().HasPendingDumps() || labels_pending() != 0)) {
		const auto     vaddr = reinterpret_cast<uint64_t>(address);
		const uint64_t size  = data_sel == 1 ? sizeof(uint32_t) : sizeof(uint64_t);
		auto&          buffers   = m_renderer.GetBufferCache();
		const bool     deferable = data_sel <= 3 && GuestRange {vaddr, size}.Valid();
		const bool     gpu_page  = deferable && buffers.IsRegionGpuModified(vaddr, size);
#if defined(ANYPS5_KYTY)
		const bool around = gpu_page && m_labels_around_gpu_writes && (at_completion || labels_pending() != 0) &&
		                    !buffers.HasGpuDirtyBytes(vaddr, size) &&
		                    LibKernel::Memory::FindBackingPointer(vaddr, size) != nullptr;
#else
		const bool around = false;
#endif
		if (deferable && (!gpu_page || around)) {
			order_host_copies(size);
			if (!gpu_page) {
				m_renderer.PrepareGpuWrite(address, size);
			}
#if defined(ANYPS5_KYTY)
			else {
				g_label_stats.around.fetch_add(1, std::memory_order_relaxed);
			}
#endif
			m_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#if defined(ANYPS5_KYTY)
			s_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#endif
			auto write_deferred = [this, address, data, data_sel, issue] {
				const auto publish = [&](const auto& value) {
					const History::Scope publication(issue, History::Path::Deferred, reinterpret_cast<uint64_t>(address),
					                                 &value, sizeof(value));
					m_renderer.WriteFromCompletion(address, &value, sizeof(value));
				};
				if (data_sel == 1) {
					publish(static_cast<uint32_t>(data));
				} else {
					publish(data_sel == 3 ? Sync::ReadReferenceClock() : data);
				}
				m_deferred_labels.fetch_sub(1, std::memory_order_release);
#if defined(ANYPS5_KYTY)
				s_deferred_labels.fetch_sub(1, std::memory_order_release);
#endif
			};
#if defined(ANYPS5_KYTY)
			if (m_labels_after_dumps) {
				GetScheduler().DeferPriorityOperationAfter(
				    std::max<uint64_t>(m_renderer.GetOcclusionQueries().LastPendingDumpTick(), 1),
				    std::move(write_deferred), vaddr, size);
			} else {
				GetScheduler().DeferPriorityOperation(std::move(write_deferred), vaddr, size);
			}
#else
			GetScheduler().DeferPriorityOperation(std::move(write_deferred), vaddr, size);
#endif
			if (interrupt) {
				DeferEopInterrupt(interrupt_context_id);
			}
			return;
		}
		if (labels_pending() != 0) {
			auto&      scheduler = GetScheduler();
			const auto tick      = scheduler.CurrentTick();
#if defined(ANYPS5_KYTY)
			const auto started = LabelClockNs();
#endif
			scheduler.Wait(tick);
			scheduler.WaitPriorityOperations(tick);
#if defined(ANYPS5_KYTY)
			g_label_stats.drains.fetch_add(1, std::memory_order_relaxed);
			g_label_stats.drain_ns.fetch_add(static_cast<uint64_t>(LabelClockNs() - started), std::memory_order_relaxed);
#endif
		}
	}
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			break;
		}
		case 3: data = Sync::ReadReferenceClock(); [[fallthrough]];
		case 2: write_label(&data, sizeof(data)); break;
		case 5: {
			GetScheduler().Finish();
			const auto gds = static_cast<uint32_t>(data);
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}

	if (interrupt) {
		DeferEopInterrupt(interrupt_context_id);
	}
}

void CommandProcessor::WriteBackImages() {
	if (!m_renderer.GetTextureCache().StorageReadbackEnabled()) {
		return;
	}
	if (ElideNoopCallbacksLevel() >= 3u) {
		if (!m_ops_since_writeback && !m_renderer.GetTextureCache().HasDownloadImages()) {
			return;
		}
		m_ops_since_writeback = false;
	}
	const bool keep_gpu_chain = LeanComputeBarriersLevelCp() >= 2u;
	EmitCallback([this, keep_gpu_chain] {
		if (!m_renderer.GetTextureCache().HasDownloadImages()) {
			return;
		}
		if (keep_gpu_chain) {
			m_renderer.GetRenderExecutor().InvalidateRenderTargetMemo();
			m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
		}
		if (m_renderer.GetTextureCache().WriteBackImages()) {
			GetScheduler().Flush();
		}
	}, {}, false, keep_gpu_chain, false);
}

void CommandProcessor::DeferEopInterrupt(uint32_t interrupt_context_id) {
	(void)CurrentBuffer().Handle();
	GetScheduler().DeferHostOperation(
	    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id] {
		    Common::FrameCensus::Trace(Common::FrameCensus::TraceEopInterrupt, interrupt_context_id);
		    renderer.TriggerInterrupt(event_id, interrupt_context_id);
	    },
	    true);
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	if (const uint32_t cs_sync = CsEventSyncLevel(); cs_sync >= 1u && event_type != 0x00000039) {
		if (event_type == 0x00000007) {
			m_acquire_since_operation = true;
			return;
		}
		if (cs_sync >= 2u) {
			const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
			switch (event_type) {
				case 0x0000000f:
				case 0x00000010:
					m_acquire_since_operation = true;
					m_flush_before_op         = true;
					return;
				case 0x00000016:
				case 0x00000031:
				case 0x0000002a:
				case 0x0000002c:
				case 0x0000002e:
					if (!valid_cache_event_index) {
						EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
						     event_index);
					}
					m_acquire_since_operation = true;
					m_flush_before_op         = true;
					return;
				case 0x0000000d:
				case 0x0000000e:
				case 0x00000012:
				case 0x00000017:
				case 0x00000018:
				case 0x00000019:
				case 0x0000001a:
				case 0x0000001b:
				case 0x00000038:
				case 0x0000003a:
					m_acquire_since_operation = true;
					return;
				default: break;
			}
		}
	}

	if (ElideNoopCallbacksEnabled() && event_type != 0x00000039) {
		const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
		switch (event_type) {
			case 0x00000007:
			case 0x0000000f:
			case 0x00000010:
				m_acquire_since_operation = true;
				m_flush_before_op         = true;
				return;
			case 0x00000016:
			case 0x00000031:
			case 0x0000002a:
			case 0x0000002c:
			case 0x0000002e:
				if (!valid_cache_event_index) {
					EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
					     event_index);
				}
				m_acquire_since_operation = true;
				m_flush_before_op         = true;
				return;
			case 0x0000000d:
			case 0x0000000e:
			case 0x00000012:
			case 0x00000017:
			case 0x00000018:
			case 0x00000019:
			case 0x0000001a:
			case 0x0000001b:
			case 0x00000038:
			case 0x0000003a:
				m_acquire_since_operation = true;
				m_flush_before_op         = true;
				return;
			default: break;
		}
	}

	const uint64_t te_bytes = event_type == 0x00000039 ? 16u * 2u * sizeof(uint64_t) : 0ull;
	const auto sequence = EmitCallback([this, event_type, event_index, event_address] {
		const Common::FrameCensus::SiteTag site("trigger event");
		ExecuteTriggerEvent(event_type, event_index, event_address);
	}, {}, !SmartCopyDrainEnabled(), false, false, te_bytes != 0 ? event_address : 0,
	   te_bytes != 0 ? event_address + te_bytes : 0);
	if (event_type == 0x00000039) {
		NoteGuestWrite(sequence, event_address, 16u * 2u * sizeof(uint64_t));
		if (SoundFetchSyncV2()) {
			m_occ_dumps.emplace_back(sequence, event_address);
			if (m_occ_dumps.size() > 4096) {
				m_occ_dumps.pop_front();
			}
		}
	}
}

void CommandProcessor::ExecuteTriggerEvent(uint32_t event_type, uint32_t event_index,
                                           uint64_t event_address) {
	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	switch (event_type) {
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010: break;
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			auto& queries = m_renderer.GetOcclusionQueries();
			if (queries.Enabled()) {
				queries.Dump(GetScheduler(), event_address);
				break;
			}
			if (auto* copies = GetScheduler().HostCopies(); copies != nullptr) {
				copies->Drain();
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
#if defined(ANYPS5_KYTY)
			if (Common::Fallback::Enabled()) {
				Common::HackNotice::Report("GPU event ignored: Kyty does not know the event type",
				                           "ExecuteTriggerEvent", 0, uint64_t {event_index} << 32u | event_type);
				break;
			}
#endif
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::WriteLodStats(void* dst, uint32_t size, uint32_t control) {
	const auto     addr   = reinterpret_cast<uint64_t>(dst);
	const uint64_t bytes  = addr != 0 ? uint64_t {size} : 0ull;
	const auto     seq    = EmitCallback([this, dst, size, control] {
		const Common::FrameCensus::SiteTag site("lod stats");
		m_renderer.GetLodStats().Report(reinterpret_cast<uint64_t>(dst), size, control);
	}, {}, false, false, false, bytes != 0 ? addr : 0, bytes != 0 ? addr + bytes : 0);
	if (bytes != 0) {
		NoteGuestWrite(seq, addr, bytes);
	}
}

void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}
	m_resolve_batch_work = 0;

	EmitCallback([this, handle, index, flip_mode, flip_arg] {
		auto& command = CurrentBuffer();
		m_renderer.GetOcclusionQueries().OnFrame();
#if defined(ANYPS5_KYTY)
		m_renderer.NoteFlip();
#endif
		auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
#if defined(ANYPS5_KYTY)
		GetScheduler().DeferFlipCompletion(
		    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); });
#else
		GetScheduler().DeferHostOperation(
		    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); },
		    true);
#endif
		GetScheduler().Flush();
	}, {}, false);
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	if (g_current_processor != nullptr) {
		EXIT("invalid graphics-thread CPU flip preparation\n");
	}
	m_renderer.CollectHotPageWrites();
	m_resolve_batch_work = 0;
	EmitCallback([this, request_id] {
		struct ProcessorScope {
			explicit ProcessorScope(CommandProcessor& processor) {
				g_current_processor = &processor;
			}
			~ProcessorScope() { g_current_processor = nullptr; }
		};
		ProcessorScope processor_scope(*this);

#if defined(ANYPS5_KYTY)
		m_renderer.NoteFlip();
#endif
		m_renderer.GetVideoOut().PrepareFlip(request_id, CurrentBuffer());
#if defined(ANYPS5_KYTY)
		GetScheduler().DeferFlipCompletion(
		    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); });
#else
		GetScheduler().DeferHostOperation(
		    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); }, true);
#endif
		GetScheduler().Flush();
	}, {}, !SmartCopyDrainEnabled());
}

void GuestGpu::RunUrgentCommandsWhileWaiting() {
	if (g_executing_gpu != nullptr) {
		g_executing_gpu->RunUrgentCommands();
	}
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_thread;
}

bool GuestGpu::IsCommandProcessorThread() noexcept {
	return g_cp_thread;
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revisions: 2026-11-21, 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
