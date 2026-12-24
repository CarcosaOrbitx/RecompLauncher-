#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOSTCOPYQUEUE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOSTCOPYQUEUE_H_

#include "common/alignment.h"
#include "common/common.h"
#include "common/frameCensus.h"
#include "common/releaseLabelHistory.h"
#include "common/spscQueue.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <memory>
#include <thread>
#include <utility>

namespace Libs::Graphics {

class HostCopyQueue {
public:
	static constexpr size_t BatchSize = 8;
	static constexpr size_t Batches   = 2048;

	explicit HostCopyQueue(std::function<void()> configure_thread = {}, bool publish_large_copies = false)
	    : m_batches(Batches), m_publish_large_copies(publish_large_copies), m_thread([this, configure = std::move(configure_thread)] {
		      if (configure) {
			      configure();
		      }
		      Run();
	      }) {}
	~HostCopyQueue() {
		(void)Flush();
		m_batches.Stop();
		if (m_thread.joinable()) {
			m_thread.join();
		}
	}
	KYTY_CLASS_NO_COPY(HostCopyQueue);

	void Copy(void* destination, const void* source, size_t size) {
		Queue(destination, source, size);
		m_source_copies = m_queued + m_pending.count;
		// Start large transfers while the producer records the rest of the operation.
		if (m_publish_large_copies && size >= 65536 && m_pending.count != 0) {
			(void)Flush();
			++m_early_batches;
		}
	}
	void CopyInline(void* destination, const void* source, size_t size) {
		if (size > RingChunkSize) {
			++m_immediate_copies;
			NoteWatchedDestination(destination, size, false);
			std::memcpy(destination, source, size);
			RecordInlineAccess(destination, source, size);
			return;
		}
		if (m_ring_offset + size > RingChunkSize) {
			NextRingChunk();
		}
		auto* staged = m_ring.get() + m_ring_chunk * RingChunkSize + m_ring_offset;
		std::memcpy(staged, source, size);
		RecordInlineAccess(staged, source, size);
		m_ring_offset += Common::AlignUp(size, size_t {16});
		m_ring_users[m_ring_chunk] = m_queued + m_pending.count + 1;
		Queue(destination, staged, size);
	}
	void Call(void (*call)(void*, uint64_t, uint64_t), void* context, uint64_t a, uint64_t b) {
		if (m_watch_size) InvalidateWriteWatch(WriteConflict::UnknownCallback, true);
		QueueCallback(call, context, a, b);
	}
	uint64_t Flush() {
		if (m_pending.count != 0) {
			if (m_access_history) {
				const auto start = m_queued % AccessHistorySize;
				const auto first = std::min(m_pending.count, AccessHistorySize - start);
				std::copy_n(m_pending.jobs.begin(), first, m_access_history->jobs.begin() + start);
				std::copy_n(m_pending.jobs.begin() + first, m_pending.count - first, m_access_history->jobs.begin());
			}
			m_queued += m_pending.count;
			m_pending.executed = m_interval_history ? &m_interval_history->executed : nullptr;
			m_batches.Push(std::move(m_pending));
			m_pending.count = 0;
		}
		return m_queued;
	}
	[[nodiscard]] uint64_t EarlyBatches() const noexcept { return m_early_batches; }
	void MarkLane() noexcept { m_is_lane.store(true, std::memory_order_relaxed); }
	[[nodiscard]] bool IsIdle() const noexcept {
		return m_pending.count == 0 && m_completed.Load() >= m_queued;
	}
	// Sole producer only. Equal stamps bracket no new jobs or immediate destination copies.
	// Require an idle start as well to exclude predecessors that retire inside the interval.
	[[nodiscard]] uint64_t ActivityStamp() const noexcept {
		return m_queued + m_pending.count + m_immediate_copies;
	}
	enum class WriteConflict { None, InvalidRange, Predecessor, Overlap, UnknownCallback, Retargeted };

	// Both endpoints and the history belong to the sole queue producer. The worker publishes
	// a diagnostic ticket after each observed job returns. Scheduler retirement stays batch-based.
	struct AccessPosition {
		const HostCopyQueue* queue{};
		uint64_t executed{}, issued{}, inline_seq{};
	};
	enum class AccessCoverage { Complete, Endpoints, HistoryLost, Predecessor, Opaque, InvalidSpan };
	struct AccessHits {
		uint64_t read{}, write{}; // first matching ticket, or producer-side inline sequence
	};
	struct IntervalAccess {
		AccessCoverage coverage = AccessCoverage::Endpoints;
		AccessHits finished{}, pending{}, immediate{};
		uint64_t opaque_ticket{}, predecessor_ticket{};
		[[nodiscard]] bool HasOverlap() const noexcept {
			return finished.read || finished.write || pending.read || pending.write || immediate.read || immediate.write;
		}
		[[nodiscard]] bool Disjoint() const noexcept {
			return coverage == AccessCoverage::Complete && !HasOverlap();
		}
	};

	[[nodiscard]] AccessPosition ObserveAccessPosition() {
		EnsureAccessHistory();
		if (!m_interval_history) {
			m_interval_history = std::make_unique<IntervalHistory>();
			// Already submitted batches have no per-job execution watermark.
			m_interval_history->armed_through = m_queued;
		}
		const auto executed = std::max(m_completed.Load(), m_interval_history->executed.load(std::memory_order_acquire));
		return {this, executed, m_queued + m_pending.count, m_interval_history->inline_seq};
	}

	// Include unfinished predecessors at opening and unpublished work at closing. A job
	// straddling an endpoint is attributed by completion, never by an inferred store time.
	[[nodiscard]] IntervalAccess AccessesBetween(AccessPosition start, AccessPosition end,
	                                             const void* backing, size_t size) const noexcept {
		IntervalAccess result{};
		if (!ValidSpan(backing, size)) {
			result.coverage = AccessCoverage::InvalidSpan;
			return result;
		}
		if (!m_interval_history || start.queue != this || end.queue != this ||
		    start.executed > start.issued || end.executed > end.issued || start.executed > end.executed ||
		    start.issued > end.issued || end.issued > m_queued + m_pending.count ||
		    start.inline_seq > end.inline_seq || end.inline_seq > m_interval_history->inline_seq) return result;
		result.coverage = AccessCoverage::Complete;
		const auto note = [&](const Job& job, uint64_t seq, AccessHits& hits) {
			const auto access = DescribeAccess(job);
			if (!access.known) {
				if (!result.opaque_ticket) result.opaque_ticket = seq;
				if (result.coverage == AccessCoverage::Complete) result.coverage = AccessCoverage::Opaque;
				return;
			}
			const auto visit = [&](const void* ptr, size_t bytes, uint64_t& first) {
				if (!bytes) return;
				if (!ValidSpan(ptr, bytes)) {
					if (result.coverage == AccessCoverage::Complete) result.coverage = AccessCoverage::InvalidSpan;
				} else if (!first && Overlaps(ptr, bytes, backing, size)) first = seq;
			};
			visit(access.source, access.read_bytes, hits.read);
			visit(access.destination, access.write_bytes, hits.write);
		};
		const auto oldest = [](uint64_t count) { return count - std::min<uint64_t>(count, AccessHistorySize); };
		const auto first_job = std::max(m_access_history->untracked_through, oldest(m_queued));
		const auto first_inline = oldest(m_interval_history->inline_seq);
		if ((start.executed < end.issued && start.executed < first_job) ||
		    (start.inline_seq < end.inline_seq && start.inline_seq < first_inline))
			result.coverage = AccessCoverage::HistoryLost;
		for (auto i = std::max(start.executed, first_job); i < end.issued; ++i) {
			const auto& job = i < m_queued ? m_access_history->jobs[i % AccessHistorySize] : m_pending.jobs[i - m_queued];
			if (i < m_interval_history->armed_through) {
				// The sort gate may have retained the addresses before fine-grained execution
				// tracking began. Disjoint addresses suffice, but a touch could predate start.
				AccessHits prior{};
				note(job, i + 1, prior);
				if (prior.read || prior.write) {
					if (!result.predecessor_ticket) result.predecessor_ticket = i + 1;
					if (result.coverage == AccessCoverage::Complete) result.coverage = AccessCoverage::Predecessor;
				}
				continue;
			}
			note(job, i + 1, i < end.executed ? result.finished : result.pending);
		}
		for (auto i = std::max(start.inline_seq, first_inline); i < end.inline_seq; ++i)
			note(m_interval_history->immediate[i % AccessHistorySize], i + 1, result.immediate);
		return result;
	}

	// Point-in-time query on the sole producer. Both byte ranges must use the
	// same canonical backing view as queued guest accesses. A read of read_only
	// can coexist with the dispatch. A worker read of read_write cannot.
	[[nodiscard]] WriteConflict PendingAccessConflict(const void* read_write, size_t rw_size,
	                                                  const void* read_only, size_t ro_size) {
		if (!ValidSpan(read_write, rw_size) || !ValidSpan(read_only, ro_size) ||
		    Overlaps(read_write, rw_size, read_only, ro_size)) return WriteConflict::InvalidRange;
		EnsureAccessHistory();
		const auto done = m_completed.Load();
		if (done < m_access_history->untracked_through || m_queued - done > AccessHistorySize)
			return WriteConflict::Predecessor;

		const auto conflict = [&](const Job& job) {
			const auto a = DescribeAccess(job);
			if (!a.known) return WriteConflict::UnknownCallback;
			if (a.read_bytes) {
				if (!ValidSpan(a.source, a.read_bytes)) return WriteConflict::InvalidRange;
				if (Overlaps(a.source, a.read_bytes, read_write, rw_size)) return WriteConflict::Overlap;
			}
			// Preserve the sort gate's conservative reservation of a fill's requested span.
			const auto bytes = job.call == FillGuestWords ? reinterpret_cast<uintptr_t>(job.destination) : a.write_bytes;
			if (!bytes) return WriteConflict::None;
			if (!ValidSpan(a.destination, bytes)) return WriteConflict::InvalidRange;
			return Overlaps(a.destination, bytes, read_write, rw_size) || Overlaps(a.destination, bytes, read_only, ro_size)
			    ? WriteConflict::Overlap : WriteConflict::None;
		};
		// Job at zero-based index i retires with ticket i+1. Flush moves a job
		// between these two sets without changing its ticket.
		for (auto i = done; i < m_queued; ++i) {
			if (auto why = conflict(m_access_history->jobs[i % AccessHistorySize]); why != WriteConflict::None) return why;
		}
		for (size_t i = 0; i < m_pending.count; ++i) {
			if (auto why = conflict(m_pending.jobs[i]); why != WriteConflict::None) return why;
		}
		return WriteConflict::None;
	}

	// Single-producer API, like MayWriteTo. The worker only publishes FIFO completion.
	// Use the same canonical backing view for the watch and for guest-write destinations.
	[[nodiscard]] WriteConflict BeginWriteWatch(const void* backing, size_t size, uint64_t& generation) noexcept {
		const auto completed = m_completed.Load();
		const auto address = reinterpret_cast<uintptr_t>(backing);
		if (!address || !size || size - 1 > UINTPTR_MAX - address) return WriteConflict::InvalidRange;
		if (address != m_watch_address || size != m_watch_size) {
			m_watch_address = address;
			m_watch_size = size;
			m_watch_start = ++m_watch_generation;
			// Previously queued and unpublished jobs were classified for another range.
			m_watch_pending_ticket = m_queued + m_pending.count;
			m_watch_pending = WriteConflict::Predecessor;
		}
		if (completed < m_watch_pending_ticket) return m_watch_pending;
		generation = m_watch_generation;
		return WriteConflict::None;
	}
	[[nodiscard]] WriteConflict WritesSinceWatch(uint64_t generation) const noexcept {
		if (generation < m_watch_start) return WriteConflict::Retargeted;
		return generation == m_watch_generation ? WriteConflict::None : m_watch_change;
	}
	[[nodiscard]] bool HasPendingGuestWrites() const noexcept {
		return m_completed.Load() < m_guest_writes;
	}
	void WaitFor(uint64_t count) noexcept { m_completed.WaitFor(count); }
	void WaitForBlocking(uint64_t count) noexcept { m_completed.WaitForBlocking(count); }
	void WaitGuestWrites() noexcept {
		if (m_completed.Load() < m_guest_writes) {
			(void)Flush();
			m_completed.WaitFor(m_guest_writes);
		}
		ForgetWrites();
	}
	void Drain() {
		if (m_completed.Load() >= m_source_copies) {
			ForgetSources();
			if (m_completed.Load() >= m_guest_writes) {
				ForgetWrites();
			}
			return;
		}
		(void)Flush();
		m_completed.WaitFor(m_source_copies);
		ForgetSources();
		if (m_completed.Load() >= m_guest_writes) {
			ForgetWrites();
		}
	}
	// Whether a copy that may not have run yet reads host memory in [pointer, pointer + size). The
	// answer errs towards yes. Only the producing thread may ask.
	[[nodiscard]] bool MayReadFrom(const void* pointer, size_t size) const noexcept {
		return AnyBlockMarked(m_source_bits, m_source_copies, pointer, size);
	}
	[[nodiscard]] bool MayWriteTo(const void* pointer, size_t size) const noexcept {
		if (size == 0) return false;
		const auto done = m_completed.Load();
		if (done >= m_guest_writes) return false;
		if (m_pending_write_overflow) return true;
		const auto begin = reinterpret_cast<uintptr_t>(pointer);
		const auto end   = begin + size;
		for (size_t i = 0; i < m_pending_write_count; ++i) {
			const auto& w = m_pending_writes[i];
			if (w.ticket > done && w.begin < end && begin < w.end) {
				return true;
			}
		}
		return false;
	}
private:
	void InvalidateWriteWatch(WriteConflict reason, bool queued) noexcept {
		++m_watch_generation;
		m_watch_change = reason;
		if (queued) {
			m_watch_pending_ticket = m_queued + m_pending.count + 1;
			m_watch_pending = reason;
		}
	}
	void NoteWatchedDestination(const void* destination, size_t size, bool queued) noexcept {
		if (!m_watch_size || !size) return;
		const auto address = reinterpret_cast<uintptr_t>(destination);
		const bool overlaps = address <= m_watch_address ? m_watch_address - address < size
		                                                 : address - m_watch_address < m_watch_size;
		if (overlaps) InvalidateWriteWatch(WriteConflict::Overlap, queued);
	}
	void QueueCallback(void (*call)(void*, uint64_t, uint64_t), void* context, uint64_t a, uint64_t b) {
		m_pending.jobs[m_pending.count++] = {reinterpret_cast<void*>(a), context, static_cast<size_t>(b), call};
		if (m_pending.count == BatchSize) {
			(void)Flush();
		}
	}
	template<class T>
	static void StoreGuestScalar(void* ptr, uint64_t val, uint64_t id) {
		const auto scalar = static_cast<T>(val);
		const auto first = id ? Common::ReleaseLabelHistory::Mark() : 0;
		std::atomic_thread_fence(std::memory_order_release);
		*static_cast<volatile T*>(ptr) = scalar;
		if (id) Common::ReleaseLabelHistory::Confirm(id, Common::ReleaseLabelHistory::Path::Worker,
		                                             first, 0, &scalar, sizeof(scalar));
	}
	static void FillGuestWords(void* ptr, uint64_t bytes, uint64_t val) {
		std::fill_n(static_cast<uint32_t*>(ptr), static_cast<size_t>(bytes) / sizeof(uint32_t), static_cast<uint32_t>(val));
		std::atomic_thread_fence(std::memory_order_release);
	}
	template<class T>
	void QueueGuestScalar(void* backing, T value, uint64_t release_id) {
		NoteWatchedDestination(backing, sizeof(value), true);
		QueueCallback(StoreGuestScalar<T>, backing, value, release_id);
		m_guest_writes = Flush();
		NoteWrite(backing, sizeof(value), m_guest_writes);
	}
public:
	void QueueGuestWrite32(void* backing, uint32_t value, uint64_t release_id = 0) {
		QueueGuestScalar(backing, value, release_id);
	}
	void QueueGuestWrite64(void* backing, uint64_t value, uint64_t release_id = 0) {
		QueueGuestScalar(backing, value, release_id);
	}
	void QueueGuestFill(void* backing, size_t size, uint32_t value) {
		NoteWatchedDestination(backing, size, true);
		QueueCallback(FillGuestWords, backing, static_cast<uint64_t>(size), static_cast<uint64_t>(value));
		m_guest_writes = Flush();
		NoteWrite(backing, size, m_guest_writes);
	}

private:
	static constexpr size_t RingChunkSize = size_t {128} << 10u;
	static constexpr size_t RingChunks    = 64;

	void NextRingChunk() {
		m_ring_chunk  = (m_ring_chunk + 1) % RingChunks;
		m_ring_offset = 0;
		if (const auto user = m_ring_users[m_ring_chunk]; user != 0 && m_completed.Load() < user) {
			(void)Flush();
			m_completed.WaitFor(user);
		}
	}

	static constexpr unsigned SourceBlockBits = 12;
	static constexpr size_t   SourceBits      = 16384;
	[[nodiscard]] static size_t SourceBit(uintptr_t block) noexcept {
		return static_cast<size_t>((block * 0x9e3779b97f4a7c15ull) >> 50u);
	}
	static void MarkBlocks(std::array<uint64_t, SourceBits / 64>& bits, bool& noted, const void* ptr,
	                       size_t size) noexcept {
		const auto first = reinterpret_cast<uintptr_t>(ptr) >> SourceBlockBits;
		const auto last  = (reinterpret_cast<uintptr_t>(ptr) + size - 1) >> SourceBlockBits;
		if (last - first >= SourceBits / 8) {
			bits.fill(~uint64_t {0});
		} else {
			for (auto block = first; block <= last; block++) {
				const auto bit = SourceBit(block);
				bits[bit / 64] |= uint64_t {1} << (bit % 64);
			}
		}
		noted = true;
	}
	[[nodiscard]] bool AnyBlockMarked(const std::array<uint64_t, SourceBits / 64>& bits, uint64_t watermark,
	                                  const void* pointer, size_t size) const noexcept {
		if (size == 0 || m_completed.Load() >= watermark) {
			return false;
		}
		const auto first = reinterpret_cast<uintptr_t>(pointer) >> SourceBlockBits;
		const auto last  = (reinterpret_cast<uintptr_t>(pointer) + size - 1) >> SourceBlockBits;
		for (auto block = first; block <= last; block++) {
			const auto bit = SourceBit(block);
			if ((bits[bit / 64] >> (bit % 64)) & 1u) {
				return true;
			}
		}
		return false;
	}
	void NoteSource(const void* source, size_t size) noexcept {
		MarkBlocks(m_source_bits, m_sources_noted, source, size);
	}
	void ForgetSources() noexcept {
		if (m_sources_noted) {
			m_source_bits.fill(0);
			m_sources_noted = false;
		}
	}
	void NoteWrite(const void* destination, size_t size, uint64_t ticket) noexcept {
		if (size == 0) return;
		const auto begin = reinterpret_cast<uintptr_t>(destination);
		const auto end   = begin + size;
		const auto done  = m_completed.Load();
		if (m_pending_write_overflow && done >= m_guest_writes) {
			m_pending_write_overflow = false;
		}
		size_t kept = 0;
		for (size_t i = 0; i < m_pending_write_count && i < m_pending_writes.size(); ++i) {
			if (m_pending_writes[i].ticket > done) {
				m_pending_writes[kept++] = m_pending_writes[i];
			}
		}
		m_pending_write_count = kept;
		if (m_pending_write_count < m_pending_writes.size()) {
			m_pending_writes[m_pending_write_count++] = {begin, end, ticket};
		} else {
			m_pending_write_overflow = true;
		}
	}
	void ForgetWrites() noexcept {
		m_pending_write_count    = 0;
		m_pending_write_overflow = false;
	}

	void Queue(void* destination, const void* source, size_t size) {
		NoteWatchedDestination(destination, size, true);
		if (size != 0) NoteSource(source, size);
		m_pending.jobs[m_pending.count++] = {destination, source, size};
		if (m_pending.count == BatchSize) {
			(void)Flush();
		}
	}

	struct Job {
		void*       destination = nullptr;
		const void* source      = nullptr;
		size_t      size        = 0;
		void (*call)(void*, uint64_t, uint64_t) = nullptr;
	};
	struct Batch {
		std::array<Job, BatchSize> jobs {};
		size_t                     count = 0;
		std::atomic<uint64_t>*     executed = nullptr;
	};
	static constexpr size_t AccessHistorySize = 256;
	struct AccessHistory {
		std::array<Job, AccessHistorySize> jobs;
		uint64_t untracked_through = 0;
	};
	std::unique_ptr<AccessHistory> m_access_history;
	void EnsureAccessHistory() {
		if (m_access_history) return;
		m_access_history = std::make_unique<AccessHistory>();
		m_access_history->untracked_through = m_queued;
	}
	struct IntervalHistory {
		std::array<Job, AccessHistorySize> immediate{};
		uint64_t inline_seq{}, armed_through{};
		std::atomic<uint64_t> executed{};
	};
	std::unique_ptr<IntervalHistory> m_interval_history;
	void RecordInlineAccess(void* dst, const void* src, size_t bytes) noexcept {
		if (m_interval_history && bytes) {
			auto& h = *m_interval_history;
			h.immediate[h.inline_seq++ % AccessHistorySize] = {dst, src, bytes, nullptr};
		}
	}
	static bool ValidSpan(const void* ptr, size_t bytes) noexcept {
		return ptr && bytes && bytes - 1 <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(ptr);
	}
	static bool Overlaps(const void* a, size_t as, const void* b, size_t bs) noexcept {
		const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
		return x <= y ? y - x < as : x - y < bs;
	}
	struct JobAccess {
		const void* source;
		const void* destination;
		size_t read_bytes, write_bytes;
		bool known;
	};
	static JobAccess DescribeAccess(const Job& job) noexcept {
		if (!job.call) return {job.source, job.destination, job.size, job.size, true};
		if (job.call == StoreGuestScalar<uint32_t>) return {nullptr, job.source, 0, 4, true};
		if (job.call == StoreGuestScalar<uint64_t>) return {nullptr, job.source, 0, 8, true};
		if (job.call == FillGuestWords) {
			const auto bytes = reinterpret_cast<uintptr_t>(job.destination);
			return {nullptr, job.source, 0, bytes - bytes % sizeof(uint32_t), true};
		}
		return {};
	}

	void Run() {
		uint64_t done = 0;
		for (;;) {
			auto batch = m_batches.TryPop();
			if (!batch) {
				m_completed.Notify();
				batch = m_batches.Pop();
				if (!batch) {
					break;
				}
			}
			bool any_large_copy = false;
			if (Common::FrameCensus::Enabled()) [[unlikely]] {
				for (size_t i = 0; i < batch->count; i++) {
					const auto& job     = batch->jobs[i];
					const auto  started = Common::FrameCensus::Now();
					if (job.call != nullptr) {
						job.call(const_cast<void*>(job.source), reinterpret_cast<uint64_t>(job.destination), job.size);
						Common::FrameCensus::Add(m_is_lane.load(std::memory_order_relaxed) ? Common::FrameCensus::LaneProtect
						                                                                  : Common::FrameCensus::WorkerCall,
						                         Common::FrameCensus::Now() - started);
					} else {
						std::memcpy(job.destination, job.source, job.size);
						any_large_copy |= job.size >= 65536;
						Common::FrameCensus::Add(Common::FrameCensus::WorkerCopy, Common::FrameCensus::Now() - started);
						Common::FrameCensus::g_worker_bytes.fetch_add(job.size, std::memory_order_relaxed);
					}
					if (batch->executed) batch->executed->store(done + i + 1, std::memory_order_release);
				}
			} else
			for (size_t i = 0; i < batch->count; i++) {
				const auto& job = batch->jobs[i];
				if (job.call != nullptr) [[unlikely]] {
					job.call(const_cast<void*>(job.source), reinterpret_cast<uint64_t>(job.destination), job.size);
				} else {
					std::memcpy(job.destination, job.source, job.size);
					any_large_copy |= job.size >= 65536;
				}
				if (batch->executed) batch->executed->store(done + i + 1, std::memory_order_release);
			}
			done += batch->count;
			if (any_large_copy) {
				_mm_sfence();
			}
			m_completed.PublishAndNotify(done);
		}
		m_completed.Notify();
	}

	Common::SpscQueue<Batch> m_batches;
	Common::ProgressCounter  m_completed;
	alignas(64) Batch m_pending;
	uint64_t    m_queued = 0;
	uint64_t    m_immediate_copies = 0;
	uint64_t    m_source_copies = 0;
	uint64_t    m_guest_writes = 0;
	uintptr_t     m_watch_address{};
	size_t        m_watch_size{};
	uint64_t      m_watch_generation{}, m_watch_start{}, m_watch_pending_ticket{};
	WriteConflict m_watch_change{WriteConflict::None}, m_watch_pending{WriteConflict::None};
	std::array<uint64_t, SourceBits / 64> m_source_bits {};
	bool                                  m_sources_noted = false;
	struct PendingWrite {
		uintptr_t begin  = 0;
		uintptr_t end    = 0;
		uint64_t  ticket = 0;
	};
	std::array<PendingWrite, 256>         m_pending_writes {};
	size_t                                m_pending_write_count    = 0;
	bool                                  m_pending_write_overflow = false;
	std::unique_ptr<std::byte[]>     m_ring = std::make_unique<std::byte[]>(RingChunkSize * RingChunks);
	std::array<uint64_t, RingChunks> m_ring_users {};
	size_t                           m_ring_chunk  = 0;
	size_t                           m_ring_offset = 0;
	const bool m_publish_large_copies;
	std::atomic<bool> m_is_lane {false};
	uint64_t m_early_batches = 0;
	std::thread m_thread;
};

}

#endif

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
