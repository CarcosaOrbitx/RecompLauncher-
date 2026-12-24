#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/frameCensus.h"
#include "common/abi.h"
#include "common/common.h"
#include "common/spscQueue.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/scout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

// The ring and its optional index share the resolver's existing mutex.
namespace ResolvedWriteHistory {
inline constexpr size_t Capacity = 16384;
inline constexpr size_t GroupSize = 32;
static_assert((GroupSize & (GroupSize - 1)) == 0 && Capacity % GroupSize == 0);

struct Write {
	uint64_t sequence = 0, begin = 0, end = 0;
	uint8_t reason = 0;
	// Number of immediately preceding non-callback writes in nondecreasing sequence order.
	uint16_t older_regular = 0;
};
static_assert(Capacity <= UINT16_MAX && GroupSize == 32);
static_assert(sizeof(Write) == 32);

inline bool IsCallback(uint8_t reason) { return reason == 100 || reason == 101; }

struct Bounds {
	uint64_t first = UINT64_MAX, last = 0;
	void Include(uint64_t begin, uint64_t end) {
		first = std::min(first, begin);
		last = std::max(last, end);
	}
	bool Overlaps(uint64_t begin, uint64_t end) const { return first < end && begin < last; }
};

struct Group {
	uint64_t min_seq = UINT64_MAX, max_seq = 0;
	Bounds callbacks, concrete, opaque;
	bool ready = false;
	// One bit per ring entry. Collisions and multi-page writes preserve candidates.
	static constexpr unsigned PageShift = 16;
	std::array<uint32_t, 64> pages {};
	uint32_t spanning = 0, callback_bits = 0, concrete_bits = 0;

	uint32_t Candidates(uint64_t begin, uint64_t end) const {
		const auto page = begin >> PageShift;
		if (page != (end - 1) >> PageShift) return UINT32_MAX;
		return spanning | pages[page % pages.size()];
	}

	void Build(const Write* entries) {
		*this = {};
		for (size_t n = 0; n < GroupSize; ++n) {
			const auto& entry = entries[n];
			min_seq = std::min(min_seq, entry.sequence);
			max_seq = std::max(max_seq, entry.sequence);
			auto& bounds = IsCallback(entry.reason) ? callbacks :
			               entry.reason == 0 ? concrete : opaque;
			bounds.Include(entry.begin, entry.end);
			const uint32_t bit = uint32_t{1} << n;
			if (IsCallback(entry.reason)) callback_bits |= bit;
			if (entry.reason == 0) concrete_bits |= bit;
			const auto page = entry.begin >> PageShift;
			if (entry.end > entry.begin && page == (entry.end - 1) >> PageShift) {
				pages[page % pages.size()] |= bit;
			} else {
				spanning |= bit;
			}
		}
		ready = true;
	}
};

inline void Append(Write* writes, Group* groups, uint64_t& total, Write entry) {
	const auto slot = total % Capacity;
	entry.older_regular = 0;
	if (groups && total) {
		const auto& previous = writes[(total - 1) % Capacity];
		if (!IsCallback(previous.reason) && previous.sequence <= entry.sequence) {
			entry.older_regular = static_cast<uint16_t>(std::min<size_t>(Capacity, previous.older_regular + 1u));
		}
	}
	writes[slot] = entry;
	// Only fully retained, completed groups are indexed. The next generation
	// invalidates the cached summary on its first overwrite.
	if (groups && slot % GroupSize == 0) groups[slot / GroupSize].ready = false;
	++total;
}

struct Stats {
	uint64_t queries = 0, examined = 0, groups = 0, skipped = 0, build_entries = 0;
	uint64_t index_probes = 0;
};

template<bool Grouped, bool Count = false>
bool Find(const Write* writes, Group* groups, uint64_t total, uint64_t executed, uint64_t before_seq,
          uint64_t begin, uint64_t end, uint8_t* out_hit_reason, uint64_t* out_hit_seq,
          bool* out_only_opaque, bool ignore_ahead_write_data, Stats* stats = nullptr) {
	if constexpr (Grouped) {
		// The reverse scan stops at the first executed entry, even if surrounding
		// sequences are out of order. This probe bounds the scan to one group.
		if constexpr (Count) stats->index_probes += total >= GroupSize;
		if (total < GroupSize || writes[(total - GroupSize) % Capacity].sequence <= executed) {
			return Find<false, Count>(writes, nullptr, total, executed, before_seq, begin, end,
			                          out_hit_reason, out_hit_seq, out_only_opaque, ignore_ahead_write_data, stats);
		}
	}
	if constexpr (Count) ++stats->queries;
	if (out_only_opaque) *out_only_opaque = false;
	if (begin >= end) {
		return false;
	}
	const uint64_t  first = total > Capacity ? total - Capacity : 0;
	if (first > 0 && writes[first % Capacity].sequence > executed) {
		if (out_hit_reason) *out_hit_reason = 19;
		if (out_hit_seq) *out_hit_seq = 0;
		return true;
	}
	bool     saw_gpu_concrete = false;
	uint64_t gpu_concrete_seq = 0;
	bool     saw_opaque       = false;
	uint8_t  opq_reason       = 0;
	uint64_t opq_seq          = 0;
	uint64_t unc_begin        = begin;
	uint64_t unc_end          = end;
	// Most shallow lookups finish in the newest partial group. Visit that
	// prefix linearly before touching the auxiliary array.
	uint64_t next_group = total - total % GroupSize;
	uint32_t candidates = UINT32_MAX;
	for (uint64_t i = total; i > first;) {
		if constexpr (Grouped) {
			// After a concrete witness only callbacks can override or clip it.
			// Stop if the skipped monotone run crosses the executed watermark.
			if (saw_gpu_concrete && i < total) {
				if constexpr (Count) ++stats->index_probes;
				const auto count = std::min<uint64_t>(i - first, writes[i % Capacity].older_regular);
				if (count) {
					i -= count;
					if constexpr (Count) ++stats->index_probes;
					if (writes[i % Capacity].sequence <= executed || i == first) break;
					if constexpr (Count) stats->skipped += count;
					next_group = i - i % GroupSize;
					candidates = UINT32_MAX;
				}
			}
			if (i == next_group) {
				candidates = UINT32_MAX;
				const uint64_t base = (i - 1) & ~uint64_t(GroupSize - 1);
				next_group = base;
				// On wrap the oldest partial group's header belongs to the new prefix.
				if (base >= first) {
					auto& g = groups[(base % Capacity) / GroupSize];
					if constexpr (Count) ++stats->groups;
					if (!g.ready) {
						if constexpr (Count) ++stats->examined;
						if (writes[(i - 1) % Capacity].sequence <= executed) break;
						g.Build(writes + base % Capacity);
						if constexpr (Count) stats->build_entries += GroupSize;
					}
					if (g.max_seq <= executed) break;
					// 100 can win immediately, and 101 can also clip or terminate.
					// Once a concrete witness exists, older concrete and opaque
					// witnesses cannot replace it. Opaque alone supersedes only older opaque.
					const bool irrelevant = g.min_seq >= before_seq ||
					    (!g.callbacks.Overlaps(unc_begin, unc_end) &&
					     (saw_gpu_concrete || !g.concrete.Overlaps(unc_begin, unc_end)) &&
					     (saw_opaque || saw_gpu_concrete || !g.opaque.Overlaps(unc_begin, unc_end)));
					if (irrelevant) {
						// No record here can change the result, but even a disjoint
						// record <= executed stops the original reverse walk.
						if (g.min_seq <= executed) break;
						if constexpr (Count) stats->skipped += i - base;
						i = base;
						continue;
					}
					// Every sequence in this group is above the cutoff, so omitting
					// a disjoint entry cannot bypass the original termination test.
					if (g.min_seq > executed) {
						candidates = g.Candidates(unc_begin, unc_end);
						if (saw_gpu_concrete) candidates &= g.callback_bits;
						else if (saw_opaque) candidates &= g.callback_bits | g.concrete_bits;
					}
				}
			}
			if (candidates != UINT32_MAX) {
				if (candidates == 0) {
					if constexpr (Count) stats->skipped += i - next_group;
					i = next_group;
					continue;
				}
				const auto bit = std::bit_width(candidates) - 1u;
				const auto selected = next_group + bit + 1u;
				if constexpr (Count) stats->skipped += i - selected;
				i = selected;
				candidates ^= uint32_t{1} << bit;
			}
		}
		if constexpr (Count) ++stats->examined;
		const auto& entry = writes[--i % Capacity];
		if (entry.sequence <= executed) {
			break;
		}
		if (entry.sequence >= before_seq) {
			continue;
		}
		if constexpr (!Grouped) {
			// Only a callback can supersede a concrete witness.
			if (saw_gpu_concrete && !IsCallback(entry.reason)) continue;
		}
		if (entry.begin < unc_end && unc_begin < entry.end) {
			if (entry.reason == 100 || (entry.reason == 101 && !ignore_ahead_write_data)) {
				if (out_hit_reason) *out_hit_reason = entry.reason;
				if (out_hit_seq) *out_hit_seq = entry.sequence;
				if (out_only_opaque) *out_only_opaque = false;
				return true;
			}
			if (entry.reason == 101) {
				if (entry.begin <= unc_begin && entry.end >= unc_end) {
					unc_begin = unc_end;
					break;
				}
				if (entry.begin <= unc_begin) {
					unc_begin = entry.end;
				} else if (entry.end >= unc_end) {
					unc_end = entry.begin;
				}
				continue;
			}
			if (entry.reason == 0) {
				if (!saw_gpu_concrete) {
					saw_gpu_concrete = true;
					gpu_concrete_seq = entry.sequence;
				}
				continue;
			}
			if (!saw_opaque) {
				saw_opaque = true;
				opq_reason = entry.reason;
				opq_seq    = entry.sequence;
			}
		}
	}
	if (saw_gpu_concrete) {
		if (out_hit_reason) *out_hit_reason = 0;
		if (out_hit_seq) *out_hit_seq = gpu_concrete_seq;
		if (out_only_opaque) *out_only_opaque = false;
		return true;
	}
	if (saw_opaque) {
		if (out_hit_reason) *out_hit_reason = opq_reason;
		if (out_hit_seq) *out_hit_seq = opq_seq;
		if (out_only_opaque) *out_only_opaque = true;
		return true;
	}
	return false;
}
} // namespace ResolvedWriteHistory

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command, bool may_write_opaque = true);
	void               SendRangeCommand(uint64_t address, uint64_t size, Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command, bool may_write_opaque = true);
	void SendUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies = true);
	void SendReadbackCommandSync(Common::UniqueFunction<void>&& command);
	[[nodiscard]] bool PostReadbackCommand(Common::UniqueFunction<void>&& command);
	uint64_t WaitForOrderedOperations(uint64_t begin, uint64_t end, bool writes_only = false);
	void NoteOrderedSequence(uint64_t sequence) noexcept { m_cp_ordered = std::max(m_cp_ordered, sequence); }
	[[nodiscard]] static bool OrderedReadbacks() noexcept;

	void Submit(std::span<const uint32_t> commands);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands);
	void SubmitFlipPreparation(uint64_t request_id);
	void SuspendPoint();
#if defined(ANYPS5_KYTY)
	void NoteFrameSubmitted();
#endif
	void              WaitForIdle();
	[[nodiscard]] int GetFrameNum() const;

	[[nodiscard]] static bool IsGpuThread() noexcept;
	[[nodiscard]] static bool IsCommandProcessorThread() noexcept;
	static void RunUrgentCommandsWhileWaiting();

	[[nodiscard]] bool Pipelined() const noexcept { return m_pipelined; }
	[[nodiscard]] bool Resolving() const noexcept { return m_resolving; }
	[[nodiscard]] uint64_t NextSequence() const noexcept { return m_emitted + 1; }
	[[nodiscard]] uint64_t ExecutedSequence() const noexcept { return m_executed.Load(); }
	[[nodiscard]] bool     HasQueuedOperations() noexcept {
		return (m_resolving ? m_resolved : m_operations).TryPeek() != nullptr;
	}
	uint64_t               EmitOperation(GpuOperation&& operation);
	void NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size, const void* value);
	void ReadDecisionMemory(const volatile void* address, void* value, size_t size);
	uint64_t WaitForSoundFetchSync(uint64_t sequence, uint64_t address, uint64_t size, uint8_t& out_reason,
	                               bool* out_waited_partial = nullptr);
	void WaitForOrderedFetch(uint64_t sequence);
	void ClearUrgentFetch() noexcept { m_urgent_fetch_seq.store(0, std::memory_order_relaxed); }
	void WaitForExecution(uint64_t sequence) {
		const Common::FrameCensus::Scope census(Common::FrameCensus::CpWaitExec);
		m_executed.WaitFor(sequence);
	}
	void WaitForExecution() {
		const Common::FrameCensus::Scope census(Common::FrameCensus::CpWaitExec);
		m_executed.WaitFor(m_emitted);
	}
#if defined(ANYPS5_KYTY)
	void NoteBlockedWait(uint64_t address, uint64_t size, uint64_t reference, uint64_t mask,
	                     uint32_t function);
	void NoteBlockedRewind(uint64_t control);
#else
	void NoteBlockedWait(uint64_t address, uint64_t size);
#endif
	[[nodiscard]] bool OtherQueueWaitsOn(uint64_t address, uint64_t size) const;
	[[nodiscard]] const GpuRegisterState& NeutralState() const noexcept { return m_neutral_state; }
#if defined(ANYPS5_KYTY)

	struct BlockedWait {
		uint64_t address   = 0;
		uint64_t reference = 0;
		uint64_t mask      = 0;
		uint32_t function  = 0;
		uint32_t bytes     = 0;
		uint32_t queue     = 0;
	};
	[[nodiscard]] size_t BlockedWaits(BlockedWait* waits, size_t capacity) const;
	[[nodiscard]] bool   HoldSubmissions(uint32_t timeout_ms);
	void                 ReleaseSubmissions();
	// Any thread: a GPU-completion callback (label write, end-of-pipe interrupt, query results) has run.
	void                 NoteGpuCompletion();
#endif

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Commands, FlipPreparation, SuspendPoint };

	struct Submission {
		SubmissionType            type     = SubmissionType::Commands;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		Pm4Execution              execution;
		bool                      blocked         = false;
		bool                      yielded         = false;
		uint64_t                  flip_request_id = 0;
		uint64_t                  scout_sequence  = 0;
#if defined(ANYPS5_KYTY)
		bool                      frame_end       = false;
		uint64_t                  wait_flushed    = 0;
#endif
	};

	void              Enqueue(Submission submission);
	void              ProcessCommands();
	void              ExecutionThread();
	void              ResolveThread();
	void              StopExecution();
	void              ExecuteSync(Common::UniqueFunction<void>&& command, bool may_write_opaque = true);
	bool              Process(Submission& submission);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	struct QueuedHostCommand {
		Common::UniqueFunction<void> fn;
		bool                         may_write_opaque = true;
		uint64_t                     write_address    = 0;
		uint64_t                     write_size       = 0;
	};
	std::deque<QueuedHostCommand>                  m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	bool                                           m_processing        = false;
	bool                                           m_accepting         = true;
	bool                                           m_stopping          = false;
	bool                                           m_shutdown_complete = false;
#if defined(ANYPS5_KYTY)
	static constexpr ptrdiff_t SuspendPointDepthMax = 64;
	static ptrdiff_t           SuspendPointDepth();
	std::shared_ptr<std::counting_semaphore<SuspendPointDepthMax>> m_suspend_point_ready =
	    std::make_shared<std::counting_semaphore<SuspendPointDepthMax>>(SuspendPointDepth());
	// Frames the guest may have submitted whose GPU work is not complete yet. KYTY_FRAMES_IN_FLIGHT, default 1.
	static ptrdiff_t FramesInFlight();
	std::shared_ptr<std::counting_semaphore<8>> m_frame_ready =
	    std::make_shared<std::counting_semaphore<8>>(FramesInFlight());
	std::atomic_bool                       m_frame_submitted {false};
#else
	std::shared_ptr<std::binary_semaphore> m_suspend_point_ready =
	    std::make_shared<std::binary_semaphore>(1);
#endif

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	uint64_t        m_submit_id = 0;
	std::atomic_int m_done_num  = 0;
	uint64_t        m_scout_sequence = 0;
	bool            m_scout_reset    = false;

	struct WaitRange {
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	std::array<WaitRange, QueueCount> m_wait_ranges {};
	uint32_t                          m_waiting_queues = 0;
	uint32_t                          m_current_queue  = 0;
#if defined(ANYPS5_KYTY)

	struct BlockedSlot {
		std::atomic_uint64_t sequence {0};
		std::atomic_uint64_t address {0};
		std::atomic_uint64_t reference {0};
		std::atomic_uint64_t mask {0};
		std::atomic_uint64_t shape {0};
	};
	std::array<BlockedSlot, QueueCount> m_blocked_slots;
	std::atomic_bool                    m_hold {false};
	bool                                m_in_submission = false;
	void RecordBlockedWait(uint64_t address, uint64_t reference, uint64_t mask, uint32_t function,
	                       uint32_t bytes);
	void DumpWaitWriteHistory(uint64_t address, uint32_t bytes);
#endif

	struct GuestWrite {
		uint64_t sequence = 0;
		uint64_t address  = 0;
		uint64_t size     = 0;
		bool     known    = false;
		uint8_t  value[8] = {};
	};

	const bool                      m_pipelined;
	const bool                      m_resolving;
	Common::SpscQueue<GpuOperation> m_operations;
	Common::SpscQueue<GpuOperation> m_resolved;
	static constexpr size_t         TableTicketRing = 2048;
	std::unique_ptr<Scout::Ticket[]> m_table_tickets = std::make_unique<Scout::Ticket[]>(TableTicketRing);
	uint64_t                        m_table_ticket_next = 0;
	Common::ProgressCounter         m_executed;
	Common::ProgressCounter         m_resolved_seq;
	using ResolvedWrite = ResolvedWriteHistory::Write;
	struct DeferredReadCheck {
		uint64_t                sequence = 0;
		uint64_t                wait_seq = 0;
		uint64_t                address  = 0;
		uint32_t                size     = 0;
		std::array<uint8_t, 64> bytes {};
	};
	static constexpr size_t              ResolvedWriteCapacity = ResolvedWriteHistory::Capacity;
	static constexpr size_t              DeferredCheckCapacity = 32768;
	std::mutex                           m_resolved_writes_mutex;
	std::unique_ptr<ResolvedWrite[]>     m_resolved_writes;
	std::unique_ptr<ResolvedWriteHistory::Group[]> m_resolved_write_groups;
	std::unique_ptr<ResolvedWriteHistory::Stats> m_resolved_write_stats;
	uint64_t                             m_resolved_write_total = 0;
	std::unique_ptr<DeferredReadCheck[]> m_deferred_checks;
	uint64_t                             m_deferred_check_total = 0;
	void                                 RecordResolvedWrite(uint64_t sequence, uint64_t begin, uint64_t end, uint8_t reason);
	void                                 AppendResolvedWriteLocked(ResolvedWrite entry);
	[[nodiscard]] bool                   HasResolvedWriteOverlap(uint64_t executed, uint64_t before_seq,
	                                                             uint64_t begin, uint64_t end,
	                                                             uint8_t* out_hit_reason = nullptr,
	                                                             uint64_t* out_hit_seq = nullptr,
	                                                             bool* out_only_opaque = nullptr,
	                                                             bool ignore_ahead_write_data = false);
	uint64_t                        m_emitted = 0;
	static constexpr size_t PendingWriteCapacity = 16384;
	std::unique_ptr<GuestWrite[]> m_pending_writes;
	size_t                        m_pending_first = 0;
	size_t                        m_pending_count = 0;
	void                          ForgetExecutedWrites();
	uint64_t                      m_cp_ordered = 0;
	void PostUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies);
	void                                      RunUrgentCommands();
	std::mutex                                m_urgent_mutex;
	std::vector<Common::UniqueFunction<void>> m_urgent_commands;
	std::atomic_uint32_t                      m_urgent_pending {0};
	uint32_t                                  m_urgent_drains = 0;
	std::atomic_uint64_t                      m_fetch_wake_sequence {0};
	std::atomic_uint64_t                      m_urgent_fetch_seq {0};
	std::atomic_uint64_t                      m_urgent_fetch_addr {0};
	std::atomic_uint64_t                      m_urgent_fetch_size {0};
	std::atomic_uint64_t m_work_epoch {0};
	std::atomic_uint64_t m_completion_epoch {0}; // GPU-completion callbacks run, changed under m_queue_mutex
	HW::Context                     m_neutral_context;
	HW::UserConfig                  m_neutral_user_config;
	HW::Shader                      m_neutral_shaders;
	GpuRegisterState                m_neutral_state;
	std::jthread                    m_executor;
	std::jthread                    m_resolver;

	std::jthread m_thread;

	friend class CommandProcessor;
};
}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
