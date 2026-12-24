#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/hostCopyQueue.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <source_location>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

#if defined(ANYPS5_KYTY)
#include <deque>
#endif

namespace Libs::Graphics {

class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics,
	                 bool deferred_recording = false);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(const HW::Context& registers, const HW::UserConfig& user_config,
	                     const HW::Shader& shaders);
	void           EndRendering() { m_command.EndRendering(); }
	void           Flush(std::source_location caller = std::source_location::current());
	void           Flush(SubmitInfo& submit, std::source_location caller = std::source_location::current());
	void           Finish(std::source_location caller = std::source_location::current());
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {}, std::source_location caller = std::source_location::current());
	void                      Shutdown();
	void                      Wait(uint64_t tick, std::source_location caller = std::source_location::current());
	void                      PopPendingOperations();
	void                      DrainPriorityOperations();
	[[nodiscard]] bool HasPendingGuestOperations(uint64_t address, uint64_t size);
	void               WaitPriorityOperations(uint64_t tick);
	void DeferOperation(Common::UniqueFunction<void>&& operation, uint64_t address = 0,
	                    uint64_t size = UINT64_MAX);
	void DeferPriorityOperation(Common::UniqueFunction<void>&& operation, uint64_t address = 0,
	                            uint64_t size = UINT64_MAX);
	void DeferPriorityOperation(Common::UniqueFunction<void>&&                     operation,
	                            const std::vector<std::pair<uint64_t, uint64_t>>& ranges);
#if defined(ANYPS5_KYTY)
	void DeferPriorityOperationAfter(uint64_t tick, Common::UniqueFunction<void>&& operation,
	                                 uint64_t address, uint64_t size);
	[[nodiscard]] uint64_t NewestPendingGuestOperation(uint64_t address, uint64_t size,
	                                                   uint64_t after);
#endif
	void DeferHostOperation(Common::UniqueFunction<void>&& operation, bool priority = false);
	// For a resource that commands recorded after this call still use: waits for the tick those commands go to.
	// DeferHostOperation files under the tick before while nothing is recorded yet (KYTY_SKIP_EMPTY_FLUSH).
	void DeferHostOperationAfterRecording(Common::UniqueFunction<void>&& operation);
	// Called on the priority-operations thread after each GPU-completion callback it runs. Empty removes it;
	// the call returns only when no invocation is in progress.
	void SetCompletionHook(std::function<void()> hook);
#if defined(ANYPS5_KYTY)
	void DeferFlipCompletion(Common::UniqueFunction<void>&& complete);
#endif
	[[nodiscard]] bool HasPendingPriorityOperations();
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	[[nodiscard]] bool             Active() const noexcept { return m_command.m_registers != nullptr; }
	[[nodiscard]] bool             WouldSkipEmptyFlush() const noexcept;
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] bool             IsCurrentTickPinned() const noexcept {
		return m_pinned_tick.load(std::memory_order_acquire) >= CurrentTick();
	}
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
#if defined(ANYPS5_KYTY)
	// The CP may inspect these atomics. The executor alone probes and drains the FIFO.
	[[nodiscard]] uint64_t PendingNormalFront() const noexcept {
		return m_pending_front_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t ReadyNormalFront() const noexcept {
		const auto tick = PendingNormalFront();
		return tick != UINT64_MAX && m_master.IsFree(tick) ? tick : UINT64_MAX;
	}
	[[nodiscard]] size_t NormalQueueDepth() {
		std::lock_guard lock(m_operation_mutex);
		return m_pending_operations.size();
	}
#endif
	[[nodiscard]] uint64_t SubmittedTick() const noexcept {
		return m_submitted_tick.load(std::memory_order_acquire);
	}
	// The last tick of the queue submission with command buffers before the latest such one: once it is complete,
	// the GPU has nothing queued behind the batch it is running.
	[[nodiscard]] uint64_t PreviousSubmittedTick() const noexcept {
		return m_previous_submitted_tick.load(std::memory_order_acquire);
	}
	// Commands recorded into the open tick (execution thread).
	[[nodiscard]] uint64_t OpenTickCommands() const noexcept {
		return m_stream.CommandCount() - m_last_submit_commands;
	}
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }
	[[nodiscard]] HostCopyQueue* HostCopies() noexcept { return m_host_copies.get(); }
	using SubmitHook = void (*)(void* userdata, CommandBuffer& command);
	void SetSubmitHook(SubmitHook hook, void* userdata) noexcept {
		m_submit_hook      = hook;
		m_submit_hook_data = userdata;
	}

private:
	void QueueOperation(Common::UniqueFunction<void>&& operation, bool current_tick = false);
	void QueuePriorityOperation(Common::UniqueFunction<void>&& operation);
	Common::UniqueFunction<void> TrackGuestOperation(Common::UniqueFunction<void>&& operation,
	                                                 uint64_t address, uint64_t size);
	Common::UniqueFunction<void> TrackGuestOperation(Common::UniqueFunction<void>&&                     operation,
	                                                 const std::vector<std::pair<uint64_t, uint64_t>>& ranges);

	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit();
		[[nodiscard]] std::pair<vk::CommandBuffer, size_t> CommitDeferred();
		void                                               Retire(size_t index, uint64_t tick);

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow();
		size_t Acquire(uint64_t busy_until);

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
	};

	struct RecordedSubmit {
		SubmitInfo info;
		uint64_t   tick            = 0;
		uint64_t   host_copies     = 0;
	};

	struct HeldSubmit {
		vk::CommandBuffer buffer       = nullptr;
		size_t            buffer_index = 0;
		RecordedSubmit    recorded;
		uint32_t          busy_slot = UINT32_MAX;
	};

	void BeginNext();
	void RecordingThread();
	void CompletionWatchThread();
	void WatchCompletion(uint64_t tick) noexcept;
	void StopCompletionWatch();
	void NotifyRecorder() noexcept;
	static void NotifyRecorderStatic(void* ctx) noexcept {
		static_cast<CommandScheduler*>(ctx)->NotifyRecorder();
	}
	void SubmitRecorded(vk::CommandBuffer& buffer, size_t buffer_index,
	                    const RecordedSubmit& recorded);
	HeldSubmit FinishRecorded(vk::CommandBuffer& buffer, size_t buffer_index, const RecordedSubmit& recorded);
	void       SubmitHeld(std::vector<HeldSubmit>& held, size_t count);
	void QueueSubmit(vk::CommandBuffer buffer, SubmitInfo& submit, uint64_t tick);
	void QueueSubmit(const vk::CommandBuffer* buffers, uint32_t buffer_count, SubmitInfo& submit, uint64_t tick);
	void PriorityOperationsThread(std::stop_token stop);
	void RunOperation(Common::UniqueFunction<void>&& operation);
#if defined(ANYPS5_KYTY)
	struct FlipCompletion {
		Common::UniqueFunction<void> complete;
		uint64_t                     submitted_tick = 0;
		uint64_t                     previous_tick  = 0;
	};
	void FlipCompletionThread(std::stop_token stop);
	void DrainFlipCompletions();
	enum class PrefixMode { Off, Observe, Publish };
	PrefixMode m_prefix_mode = PrefixMode::Off;
	// The executor owns the counters. The recorder publishes its progress separately.
	std::atomic<uint64_t> m_replayed_prefix_tick {0};
	std::atomic<uint64_t> m_observed_download_tick {0}, m_download_driver_enter_ns {0};
	struct {
		uint64_t tick = 0, offers = 0, bytes = 0;
		uint64_t waits = 0, matched = 0, early = 0;
		uint64_t download_waits = 0, download_matched = 0, download_early = 0;
		uint64_t wait_ns = 0, download_wait_ns = 0;
		uint64_t download_splits = 0, before_driver_ns = 0, from_driver_ns = 0;
	} m_prefix;
	void OfferReplayPrefix();
	void LogReplayPrefix(uint64_t tick) const;
#endif

	std::atomic<bool>            m_record_sleeping {false};
	std::mutex                   m_record_wake_mutex;
	std::condition_variable      m_record_wake_cv;
	uint64_t                     m_record_wake_gen = 0;
	MasterSemaphore              m_master;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	CommandPool                  m_command_pool;
	const bool                   m_deferred;
	CommandChunkQueue            m_chunk_queue;
	CommandStream                m_stream;
	CommandBuffer                m_command;
	DynamicState                 m_dynamic_state;
	std::queue<PendingOperation> m_pending_operations;
	std::atomic<uint64_t>        m_pending_front_tick {UINT64_MAX};
	std::atomic<uint64_t>        m_previous_submitted_tick {0};
	uint64_t                     m_last_work_tick = 0; // submitting thread
	std::atomic<uint64_t>        m_submitted_tick {0};
	uint64_t                     m_last_submit_commands = 0;
	std::atomic<uint64_t>        m_pinned_tick {0};
	void                         PinTick(uint64_t tick) noexcept {
		auto prev = m_pinned_tick.load(std::memory_order_relaxed);
		while (prev < tick &&
		       !m_pinned_tick.compare_exchange_weak(prev, tick, std::memory_order_release, std::memory_order_relaxed)) {}
	}
	std::deque<uint64_t>         m_batch_outstanding; // recorder thread: last tick of each batch with work in flight
	std::atomic<uint32_t>        m_pending_skips {0};
	std::queue<PendingOperation> m_priority_operations;
	std::mutex                   m_operation_mutex;
	std::condition_variable      m_operation_available;
	std::mutex                   m_completion_hook_mutex;
	std::function<void()>        m_completion_hook;
	std::jthread                 m_priority_thread;
	OperationState               m_operation_state      = OperationState::Open;
	uint64_t                     m_priority_active_tick = 0;
	struct GuestWrite {
		uint64_t id    = 0;
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	std::mutex                   m_guest_writes_mutex;
	std::vector<GuestWrite>      m_guest_writes;
	uint64_t                     m_next_guest_write     = 0;
	std::unique_ptr<HostCopyQueue> m_host_copies;
	SubmitHook                     m_submit_hook      = nullptr;
	void*                          m_submit_hook_data = nullptr;
#if defined(ANYPS5_KYTY)
	std::mutex                  m_flip_mutex;
	std::condition_variable_any m_flip_changed;
	std::deque<FlipCompletion>  m_flip_completions;
	std::atomic<bool>           m_flips_pending {false};
	bool                        m_flip_running   = false;
	uint64_t                    m_last_flip_tick = 0;
	std::once_flag              m_flip_thread_once;
	std::jthread                m_flip_thread;
#endif
	// KYTY_RECORD_GPU_WAKE: wakes the recorder when the oldest batch in flight completes, so held command buffers
	// go to the GPU at once instead of after the recorder's 1 ms fallback wait. Declared before the recording thread,
	// which uses them, so they outlive it.
	std::mutex              m_watch_mutex;
	std::condition_variable m_watch_cv;
	uint64_t                m_watch_target = 0;
	bool                    m_watch_stop   = false;
	std::thread             m_watch_thread;
	std::jthread m_recording_thread;
};

}

#endif

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
