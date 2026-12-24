#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "common/frameCensus.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/bdaDirtyRegions.h"

#include <cstdlib>
#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#pragma comment(lib, "Synchronization.lib")
#undef min
#undef max
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		if (m_state.exchange(1, std::memory_order_acquire) != 0) [[unlikely]] {
			LockSlow(thread);
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	[[nodiscard]] bool try_lock() noexcept {
		const auto thread = CurrentThread();
		if (m_state.exchange(1, std::memory_order_acquire) != 0) {
			return false;
		}
		m_owner.store(thread, std::memory_order_relaxed);
		return true;
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_state.store(0, std::memory_order_seq_cst);
		if (m_sleepers.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
			WakeSleeper();
		}
	}

private:
	static constexpr uint32_t SpinRounds = 4096;

#if defined(_MSC_VER) && !defined(__clang__)
	__declspec(noinline)
#else
	[[gnu::noinline]]
#endif
	void LockSlow(uint32_t thread) noexcept {
		const bool own_core = Common::Thread::HasReservedCore();
		for (uint32_t round = 0;; round++) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			if (round < SpinRounds || own_core) {
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
			} else {
				m_sleepers.fetch_add(1, std::memory_order_seq_cst);
				SleepWhileHeld();
				m_sleepers.fetch_sub(1, std::memory_order_relaxed);
			}
			if (m_state.load(std::memory_order_relaxed) == 0 &&
			    m_state.exchange(1, std::memory_order_acquire) == 0) {
				return;
			}
		}
	}

	void SleepWhileHeld() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		uint32_t held = 1;
		(void)::WaitOnAddress(&m_state, &held, sizeof(held), 1);
#else
		std::this_thread::yield();
#endif
	}

	void WakeSleeper() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		::WakeByAddressSingle(&m_state);
#endif
	}

	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		static thread_local const uint32_t tid = GetCurrentThreadId();
		return tid;
#elif defined(__APPLE__)
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_uint32_t m_state {0};
	std::atomic_uint32_t m_owner {0};
	std::atomic_uint32_t m_sleepers {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

// Page counts for KYTY_FRAME_CENSUS: how dirty pages leave the dirty state and how often they fault again.
struct TrackStats {
	std::atomic<uint64_t> kept {0};
	std::atomic<uint64_t> cleaned_rare {0};
	std::atomic<uint64_t> cleaned_revalidate {0};
	std::atomic<uint64_t> cleaned_gpu_written {0};
	std::atomic<uint64_t> cleaned_plain {0};
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> faults_gpu_written {0};
	std::atomic<uint64_t> faults_busy {0};
};

class RegionManager final {
public:
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
		for (auto& written: m_cpu_written) {
			written.Fill();
		}
		s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
	}

	[[nodiscard]] static uint64_t CpuDirtyEpoch() {
		return s_cpu_dirty_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] uint64_t RegionCpuDirtyEpoch() const {
		return m_cpu_dirty_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] uint64_t CpuModificationEpoch() const {
		if (m_deferred_protects.load(std::memory_order_acquire) != 0) return 0;
		return m_cpu_dirty_epoch.load(std::memory_order_acquire) + m_gpu_clean_epoch.load(std::memory_order_acquire) +
		       m_host_write_epoch.load(std::memory_order_acquire);
	}
	void BeginDeferredProtection() noexcept { m_deferred_protects.fetch_add(1, std::memory_order_acq_rel); }
	[[nodiscard]] bool DeferredProtectionPending() const noexcept {
		return m_deferred_protects.load(std::memory_order_acquire) != 0;
	}
	void ApplyDeferredProtection(uint64_t vaddr, uint64_t size) {
		m_page_manager.ReapplyProtection(vaddr, size);
		m_host_write_epoch.fetch_add(1, std::memory_order_acq_rel);
		m_deferred_protects.fetch_sub(1, std::memory_order_acq_rel);
	}
	void NoteHostWrite() noexcept { m_host_write_epoch.fetch_add(1, std::memory_order_release); }
	[[nodiscard]] uint64_t RegionHostWriteEpoch() const noexcept {
		return m_host_write_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] static uint64_t GpuCleanEpoch() {
		return s_gpu_clean_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] uint64_t RegionGpuCleanEpoch() const {
		return m_gpu_clean_epoch.load(std::memory_order_acquire);
	}

	[[nodiscard]] uint64_t CpuAddr() const noexcept { return m_cpu_addr; }

	void BeginInFlightReadback() noexcept {
		m_inflight_readbacks.fetch_add(1, std::memory_order_acq_rel);
	}
	void EndInFlightReadback() noexcept {
		m_inflight_readbacks.fetch_sub(1, std::memory_order_release);
	}
	[[nodiscard]] uint32_t InFlightReadbacks() const noexcept {
		return m_inflight_readbacks.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint32_t GpuWriteGen(size_t page) const noexcept {
		return m_gpu_write_gen != nullptr ? (*m_gpu_write_gen)[page] : 0;
	}

	struct ReadbackPageRelease {
		size_t   page         = 0;
		uint32_t expected_gen = 0;
		bool     wants_write  = false;
		bool     released     = false;
		bool     cpu_marked   = false;
	};

	template <typename Func>
	void ReleaseReadbackPages(std::span<ReadbackPageRelease> pages, Func&& on_gpu_cleared) {
		RegionBits clear_gpu;
		RegionBits mark_cpu;
		{
			std::scoped_lock guard(lock);
			for (auto& entry: pages) {
				if (GpuWriteGen(entry.page) != entry.expected_gen) {
					entry.released   = false;
					entry.cpu_marked = false;
					continue;
				}
				entry.released = true;
				if (m_gpu_dirty.Get(entry.page)) {
					m_gpu_dirty.Unset(entry.page);
					m_host_gpu_dirty.Unset(entry.page);
					clear_gpu.Set(entry.page);
					on_gpu_cleared(m_cpu_addr + entry.page * TRACKER_PAGE_SIZE);
				}
				if (entry.wants_write) {
					if (!m_cpu_dirty.Get(entry.page)) {
						m_cpu_dirty.Set(entry.page);
						mark_cpu.Set(entry.page);
					}
					for (auto& written: m_cpu_written) {
						written.Set(entry.page);
					}
					entry.cpu_marked = true;
				}
			}
			if (!clear_gpu.None()) {
				m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				m_has_gpu_dirty.store(!m_gpu_dirty.None(), std::memory_order_release);
			}
			if (!mark_cpu.None()) {
				m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
				BdaDirtyRegions::Mark(m_cpu_addr / TRACKER_REGION_SIZE);
				m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
			}
			if (!clear_gpu.None() || !mark_cpu.None()) {
				m_page_manager.ReleaseReadbackWatchers(m_cpu_addr, clear_gpu, mark_cpu);
			}
		}
	}

	enum class HostReleaseStatus : uint8_t {
		Released,
		NeedWait,
		Fallback,
	};

	void MarkGpuDirtyHost(uint64_t offset, uint64_t size, uint64_t write_tick) {
		const auto [start, end] = GetPageRange(offset, size);
		static const bool access_first = [] {
			const char* value = std::getenv("KYTY_HOST_WRITE_ACCESS_FIRST");
			return value && value[0] == '1' && value[1] == '\0';
		}();
		auto cpu_changes = ChangeDirtyBits<DirtySource::Cpu, false>(start, end);
		if (!access_first) UpdateProtection<true, false>(cpu_changes);
		ChangeState<DirtySource::Gpu, true>(offset, size);
		// The GPU access watch already denies writes. Installing the write watch now
		// keeps its reference for readback release and avoids an intermediate read-only protection.
		if (access_first) UpdateProtection<true, false>(cpu_changes);
		if (write_tick != 0) {
			if (m_host_write_tick == nullptr) {
				m_host_write_tick = std::make_unique<std::array<uint64_t, TRACKER_REGION_PAGES>>();
			}
			m_host_gpu_dirty.SetRange(start, end);
			auto& ticks = *m_host_write_tick;
			for (size_t page = start; page < end; ++page) {
				ticks[page] = write_tick;
			}
		}
	}

	void ClearHostGpuDirty(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		m_host_gpu_dirty.UnsetRange(start, end);
	}

	template <typename Func>
	HostReleaseStatus TryReleaseReadyHostPages(size_t req_first, size_t req_last, uint64_t known_tick,
	                                           bool is_write, uint64_t& out_needed,
	                                           uint64_t& out_rel_begin, uint64_t& out_rel_end,
	                                           uint64_t& out_max_tick, Func&& on_gpu_cleared, bool include_neighbors = true) {
		out_needed    = 0;
		out_rel_begin = 0;
		out_rel_end   = 0;
		out_max_tick  = 0;
		std::scoped_lock guard(lock);
		if (m_inflight_readbacks.load(std::memory_order_acquire) != 0) {
			return HostReleaseStatus::Fallback;
		}
		bool     any_gpu = false;
		uint64_t needed  = 0;
		for (size_t page = req_first; page < req_last; ++page) {
			if (!m_gpu_dirty.Get(page)) {
				continue;
			}
			if (!m_host_gpu_dirty.Get(page) || m_host_write_tick == nullptr) {
				return HostReleaseStatus::Fallback;
			}
			any_gpu = true;
			needed  = std::max(needed, (*m_host_write_tick)[page]);
		}
		if (!any_gpu) {
			if (is_write) {
				RegionBits clear_gpu;
				RegionBits mark_cpu;
				for (size_t page = req_first; page < req_last; ++page) {
					if (!m_cpu_dirty.Get(page)) {
						m_cpu_dirty.Set(page);
						mark_cpu.Set(page);
					}
					for (auto& written: m_cpu_written) {
						written.Set(page);
					}
				}
				if (!mark_cpu.None()) {
					m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
					s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
					BdaDirtyRegions::Mark(m_cpu_addr / TRACKER_REGION_SIZE);
					m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
					m_page_manager.ReleaseReadbackWatchers(m_cpu_addr, clear_gpu, mark_cpu);
				}
			}
			return HostReleaseStatus::Released;
		}
		if (needed > known_tick) {
			out_needed = needed;
			return HostReleaseStatus::NeedWait;
		}
		const size_t max_expand_pages = include_neighbors ? 64 : 0;
		auto&            ticks          = *m_host_write_tick;
		size_t           exp_first      = req_first;
		const size_t     back_min       = req_first > max_expand_pages ? req_first - max_expand_pages : 0;
		while (exp_first > back_min) {
			const size_t prev = exp_first - 1;
			if (!m_gpu_dirty.Get(prev) || !m_host_gpu_dirty.Get(prev) || ticks[prev] > known_tick) {
				break;
			}
			exp_first = prev;
		}
		size_t       exp_last = req_last;
		const size_t fwd_max  = std::min<size_t>(TRACKER_REGION_PAGES, req_last + max_expand_pages);
		while (exp_last < fwd_max) {
			if (!m_gpu_dirty.Get(exp_last) || !m_host_gpu_dirty.Get(exp_last) || ticks[exp_last] > known_tick) {
				break;
			}
			++exp_last;
		}
		RegionBits clear_gpu;
		RegionBits mark_cpu;
		uint64_t   max_tick = needed;
		for (size_t page = exp_first; page < exp_last; ++page) {
			if (m_gpu_dirty.Get(page)) {
				max_tick = std::max(max_tick, ticks[page]);
				m_gpu_dirty.Unset(page);
				m_host_gpu_dirty.Unset(page);
				clear_gpu.Set(page);
				on_gpu_cleared(m_cpu_addr + page * TRACKER_PAGE_SIZE);
			}
		}
		if (is_write) {
			for (size_t page = req_first; page < req_last; ++page) {
				if (!m_cpu_dirty.Get(page)) {
					m_cpu_dirty.Set(page);
					mark_cpu.Set(page);
				}
				for (auto& written: m_cpu_written) {
					written.Set(page);
				}
			}
		}
		if (!clear_gpu.None()) {
			m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
			s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
			m_has_gpu_dirty.store(!m_gpu_dirty.None(), std::memory_order_release);
		}
		if (!mark_cpu.None()) {
			m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
			s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
			BdaDirtyRegions::Mark(m_cpu_addr / TRACKER_REGION_SIZE);
			m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
		}
		if (!clear_gpu.None() || !mark_cpu.None()) {
			m_page_manager.ReleaseReadbackWatchers(m_cpu_addr, clear_gpu, mark_cpu);
		}
		out_rel_begin = m_cpu_addr + exp_first * TRACKER_PAGE_SIZE;
		out_rel_end   = m_cpu_addr + exp_last * TRACKER_PAGE_SIZE;
		out_max_tick  = max_tick;
		return HostReleaseStatus::Released;
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	struct WriteBlockProbe {
		uint32_t opened    = 0;
		bool     gpu       = false;
		bool     tracked   = false;
		bool     handled   = false;
		bool     gpu_dirty = false;
	};

	[[nodiscard]] WriteBlockProbe OpenWriteBlock(uint64_t offset, uint64_t block_size, bool open_block) {
		const auto page  = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto first = static_cast<size_t>(offset / block_size * block_size / TRACKER_PAGE_SIZE);
		const auto last  = first + static_cast<size_t>(block_size / TRACKER_PAGE_SIZE);
		WriteBlockProbe probe {.gpu = m_gpu_written.Any(first, last), .tracked = !m_cpu_dirty.Get(page)};
		NoteGuestWriteFault(offset);
		if (m_gpu_dirty.Get(page)) {
			probe.gpu_dirty = true;
			return probe;
		}
		if (!open_block) {
			if (page > 0) {
				size_t run_end = page + 1;
				if (m_cpu_dirty.Get(page - 1)) {
					if (!m_gpu_dirty.Any(run_end, last)) {
						run_end = last;
					} else {
						while (run_end < last && !m_gpu_dirty.Get(run_end)) {
							++run_end;
						}
					}
				}
				ChangeState<DirtySource::Cpu, true>(page * TRACKER_PAGE_SIZE,
				                                    (run_end - page) * TRACKER_PAGE_SIZE);
				probe.handled = true;
			}
			return probe;
		}
		auto open = m_gpu_dirty.ComplementRange(first, last);
		RegionBits noted(m_gpu_noted, first, last);
		noted.Unset(page);
		open &= ~noted;
		auto clean = m_cpu_dirty.ComplementRange(first, last);
		clean &= open;
		probe.opened = static_cast<uint32_t>(clean.Count());
		for (const auto [begin, end]: open) {
			ChangeState<DirtySource::Cpu, true>(begin * TRACKER_PAGE_SIZE, (end - begin) * TRACKER_PAGE_SIZE);
		}
		clean.Unset(page);
		if (!clean.None()) {
			m_block_opened |= clean;
			m_any_block_opened = true;
		}
		probe.handled = true;
		return probe;
	}

	inline static TrackStats s_track;

	[[nodiscard]] static uint64_t TakeOpenedUploadBytes() noexcept {
		return s_opened_upload_bytes.exchange(0, std::memory_order_relaxed);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		auto changed = ChangeDirtyBits<source, enable>(start, end);
		if constexpr (source == DirtySource::Cpu) {
			UpdateProtection<!enable, false>(changed);
		} else {
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				CountPlain(mask);
				NoteOpenedUpload(&mask, mask);
				m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
				UpdateProtection<true, false>(mask);
			} else {
				m_host_gpu_dirty.UnsetRange(start, end);
				m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// KYTY_FUSED_WRITE_WATCH: ChangeState<Gpu, true> followed by ForEachModifiedRange<Cpu, true> with one
	// page-watch pass instead of two. The consumed CPU-dirty pages are inside the range that has just become
	// GPU-dirty, so their access watch already denies everything and the write watch changes no protection.
	// The caller holds the region lock and no deferred-protection sink is active.
	template <typename Func>
	void TakeGpuWriteConsumingCpu(uint64_t offset, uint64_t size, Func&& range_func) {
		const auto [start, end] = GetPageRange(offset, size);
		RegionBits gpu          = ChangeDirtyBits<DirtySource::Gpu, true>(start, end);
		if (!gpu.None()) {
			m_has_gpu_dirty.store(!m_gpu_dirty.None(), std::memory_order_release);
		}
		const bool consumed = m_cpu_dirty.Any(start, end);
		RegionBits cpu      = consumed ? RegionBits(m_cpu_dirty, start, end) : RegionBits();
		if (consumed) {
			m_cpu_dirty.UnsetRange(start, end);
			CountPlain(cpu);
			NoteOpenedUpload(&cpu, cpu);
		}
		if (!gpu.None() || consumed) {
			m_page_manager.TrackAccessAndWriteWatchers(m_cpu_addr, gpu, cpu);
		}
		if (!consumed) {
			return;
		}
		m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
		for (const auto [first, last]: cpu) {
			range_func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	template <typename Func>
	void ConsumeCpuDirtyRanges(std::span<const std::pair<uint64_t, uint64_t>> ranges, Func&& func) {
		RegionBits mask;
		for (const auto& [offset, size]: ranges) {
			const auto [start, end] = GetPageRange(offset, size);
			if (m_cpu_dirty.FirstRangeFrom(start).first < end) {
				mask |= RegionBits(m_cpu_dirty, start, end);
			}
		}
		if (mask.None()) {
			return;
		}
		for (const auto [first, last]: mask) {
			m_cpu_dirty.UnsetRange(first, last);
		}
		CountPlain(mask);
		NoteOpenedUpload(&mask, mask);
		m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
		UpdateProtection<true, false>(mask);
		for (size_t index = 0; index < ranges.size(); index++) {
			const auto [start, end] = GetPageRange(ranges[index].first, ranges[index].second);
			for (const auto [first, last]: RegionBits(mask, start, end)) {
				func(index, m_cpu_addr + first * TRACKER_PAGE_SIZE,
				     (last - first) * TRACKER_PAGE_SIZE);
			}
		}
	}

	// known_dirty requires every piece to be clipped from a CPU-dirty page run
	// while holding this region's lock continuously through consumption.
	template <bool known_dirty = false, typename Func>
	bool ConsumeCpuDirtyRangesKeepingBusy(std::span<const std::pair<uint64_t, uint64_t>> ranges,
	                                      uint32_t sync, Func&& func) {
		constexpr uint32_t MaxGap    = 3;
		constexpr uint8_t  MinWrites = 3;
		// Passes a busy page stays writable before it is protected once to see that it is still written
		// (KYTY_BUSY_RECHECK_PASSES, default 12).
		static const uint32_t RevalidatePeriod = [] {
			const char* value = std::getenv("KYTY_BUSY_RECHECK_PASSES");
			const auto  count = value != nullptr ? std::strtoul(value, nullptr, 10) : 0ul;
			return count != 0 ? static_cast<uint32_t>(count) : 12u;
		}();
		// A page that stays writable is uploaded on every pass, and a device address write found afterwards
		// is not noted on a writable page.  So a page a device address writer ever wrote must not stay
		// writable.  A page the GPU wrote only through a bound buffer or a copy is safe: such a write uploads
		// the page first and takes it from the guest in the same step.  KYTY_BUSY_AFTER_BOUND_WRITES=1 keeps
		// those pages too; without it every page the GPU ever wrote is left out.
		static const bool after_bound = [] {
			const char* value = std::getenv("KYTY_BUSY_AFTER_BOUND_WRITES");
			return value != nullptr && value[0] == '1';
		}();
		const auto& barred = after_bound ? m_gpu_noted : m_gpu_written;
		RegionBits mask;
		for (const auto& [offset, size]: ranges) {
			const auto [start, end] = GetPageRange(offset, size);
			if constexpr (known_dirty) {
				mask.SetRange(start, end);
			} else if (m_cpu_dirty.FirstRangeFrom(start).first < end) {
				mask |= RegionBits(m_cpu_dirty, start, end);
			}
		}
		if (mask.None()) {
			return false;
		}
		if (m_busy == nullptr) {
			m_busy = std::make_unique<BusyPages>();
		}
		auto&      busy = *m_busy;
		RegionBits clean;
		bool       kept = false;
		const bool census = Common::FrameCensus::Enabled();
		uint64_t   count_kept = 0, count_rare = 0, count_revalidate = 0, count_gpu = 0;
		for (const auto [first, last]: mask) {
			for (auto page = first; page < last; page++) {
				if (busy.faulted.Get(page)) {
					busy.faulted.Unset(page);
					const bool soon   = busy.seen[page] != 0 && sync - busy.seen[page] <= MaxGap;
					busy.writes[page] = soon ? static_cast<uint8_t>(std::min(busy.writes[page] + 1, 255)) : 1;
				}
				busy.seen[page] = sync;
				if (busy.writes[page] >= MinWrites && sync - busy.cleaned[page] < RevalidatePeriod &&
				    !barred.Get(page)) {
					kept = true;
					if (census) ++count_kept;
				} else {
					if (census)
						++(busy.writes[page] < MinWrites ? count_rare : barred.Get(page) ? count_gpu : count_revalidate);
					busy.writes[page]  = std::min(busy.writes[page], static_cast<uint8_t>(MinWrites - 1));
					busy.cleaned[page] = sync;
					clean.Set(page);
					m_cpu_dirty.Unset(page);
				}
			}
		}
		if (census) {
			s_track.kept.fetch_add(count_kept, std::memory_order_relaxed);
			s_track.cleaned_rare.fetch_add(count_rare, std::memory_order_relaxed);
			s_track.cleaned_revalidate.fetch_add(count_revalidate, std::memory_order_relaxed);
			s_track.cleaned_gpu_written.fetch_add(count_gpu, std::memory_order_relaxed);
		}
		NoteOpenedUpload(&mask, clean);
		m_has_cpu_dirty.store(!m_cpu_dirty.None(), std::memory_order_release);
		UpdateProtection<true, false>(clean);
		if (kept) {
			m_kept_sync.store(sync, std::memory_order_relaxed);
		}
		for (size_t index = 0; index < ranges.size(); index++) {
			const auto [start, end] = GetPageRange(ranges[index].first, ranges[index].second);
			if constexpr (known_dirty) {
				func(index, m_cpu_addr + start * TRACKER_PAGE_SIZE, (end - start) * TRACKER_PAGE_SIZE);
			} else {
				for (const auto [first, last]: RegionBits(mask, start, end)) {
					func(index, m_cpu_addr + first * TRACKER_PAGE_SIZE,
					     (last - first) * TRACKER_PAGE_SIZE);
				}
			}
		}
		return kept;
	}

	void NoteGuestWriteFault(uint64_t offset) {
		const auto page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		if (Common::FrameCensus::Enabled()) {
			s_track.faults.fetch_add(1, std::memory_order_relaxed);
			if (m_gpu_written.Get(page)) s_track.faults_gpu_written.fetch_add(1, std::memory_order_relaxed);
			if (m_busy != nullptr && m_busy->writes[page] >= 2)
				s_track.faults_busy.fetch_add(1, std::memory_order_relaxed);
		}
		if (m_busy != nullptr) {
			m_busy->faulted.Set(page);
		}
	}

	[[nodiscard]] uint32_t KeptSync() const { return m_kept_sync.load(std::memory_order_relaxed); }

	template <typename Func>
	void ConsumeCpuWritten(CpuWriteConsumer consumer, uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      written      = m_cpu_written[static_cast<size_t>(consumer)];
		RegionBits mask(written, start, end);
		mask |= RegionBits(m_cpu_dirty, start, end);
		written.UnsetRange(start, end);
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	template <typename Func>
	void MarkGpuDirtyUnlessCpuDirty(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		m_gpu_written.SetRange(start, end);
		m_gpu_noted.SetRange(start, end);
		m_host_gpu_dirty.UnsetRange(start, end);
		auto mask = m_cpu_dirty.ComplementRange(start, end);
		if (mask.None()) {
			return;
		}
		// The caller holds the region lock. Only eligible pages without a GPU
		// dirty bit need a new read watcher.
		auto changed = mask.DifferenceRange(m_gpu_dirty, start, end);
		const bool has_inflight = m_inflight_readbacks.load(std::memory_order_acquire) != 0;
		for (const auto [first, last]: mask) {
			m_gpu_dirty.SetRange(first, last);
			if (has_inflight) {
				BumpGpuWriteGen(first, last);
			}
		}
		UpdateProtection<true, true>(changed);
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	bool CopyCpuDirty(RegionBits& pages) const {
		pages.Clear();
		pages |= m_cpu_dirty;
		return !pages.None();
	}

	// Pages of a buffer that is the guest's own memory: they stay written for good and are never uploaded,
	// so the passes that look for written pages leave them out.
	void SetShared(uint64_t offset, uint64_t size, bool shared) {
		const auto [start, end] = GetPageRange(offset, size);
		if (shared) {
			m_shared.SetRange(start, end);
		} else {
			m_shared.UnsetRange(start, end);
			m_host_gpu_dirty.UnsetRange(start, end);
		}
		m_any_shared = !m_shared.None();
	}

	template <typename Func>
	void ForEachCpuDirtyUnshared(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		if (!m_cpu_dirty.Any(start, end)) {
			return;
		}
		RegionBits mask(m_cpu_dirty, start, end);
		if (m_any_shared) {
			mask &= ~m_shared;
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// A device address writer was found to have written one of these pages at some time.
	[[nodiscard]] bool AnyDeviceAddressNoted(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return m_gpu_noted.Any(start, end);
	}

	[[nodiscard]] bool HasCpuDirty() const {
		return m_has_cpu_dirty.load(std::memory_order_acquire);
	}

	[[nodiscard]] bool HasGpuDirty() const {
		return m_has_gpu_dirty.load(std::memory_order_acquire);
	}

	TrackingSpinLock lock;

private:
	template <DirtySource source, bool enable>
	[[nodiscard]] RegionBits ChangeDirtyBits(size_t start, size_t end) {
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? bits.ComplementRange(start, end) : RegionBits(bits, start, end);
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			if constexpr (enable) {
				for (auto& written: m_cpu_written) {
					written.SetRange(start, end);
				}
				m_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_cpu_dirty_epoch.fetch_add(1, std::memory_order_acq_rel);
				BdaDirtyRegions::Mark(m_cpu_addr / TRACKER_REGION_SIZE);
			}
			if constexpr (!enable) {
				NoteOpenedUpload(nullptr, changed);
			}
			m_has_cpu_dirty.store((enable && start < end) || !m_cpu_dirty.None(), std::memory_order_release);
		} else {
			m_host_gpu_dirty.UnsetRange(start, end);
			if constexpr (!enable) {
				m_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
				s_gpu_clean_epoch.fetch_add(1, std::memory_order_acq_rel);
			} else {
				const bool has_inflight = m_inflight_readbacks.load(std::memory_order_acquire) != 0;
				if (changed.None() && !has_inflight) {
					return changed;
				}
				m_gpu_written.SetRange(start, end);
				if (has_inflight) {
					BumpGpuWriteGen(start, end);
				}
			}
		}
		return changed;
	}

	static void CountPlain(const RegionBits& mask) {
		if (Common::FrameCensus::Enabled())
			s_track.cleaned_plain.fetch_add(mask.Count(), std::memory_order_relaxed);
	}

	void NoteOpenedUpload(const RegionBits* uploaded, const RegionBits& cleaned) {
		if (!m_any_block_opened) {
			return;
		}
		if (uploaded != nullptr) {
			const auto pages = uploaded->CountIntersection(m_block_opened);
			if (pages != 0) {
				s_opened_upload_bytes.fetch_add(pages * TRACKER_PAGE_SIZE, std::memory_order_relaxed);
			}
		}
		m_block_opened &= ~cleaned;
		m_any_block_opened = !m_block_opened.None();
	}

	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (changed.None()) {
			return;
		}
		if constexpr (is_read) {
			m_has_gpu_dirty.store(!m_gpu_dirty.None(), std::memory_order_release);
		}
		m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	void BumpGpuWriteGen(size_t start, size_t end) {
		if (m_gpu_write_gen == nullptr) {
			m_gpu_write_gen = std::make_unique<std::array<uint32_t, TRACKER_REGION_PAGES>>();
		}
		auto& gen = *m_gpu_write_gen;
		for (size_t page = start; page < end; ++page) {
			++gen[page];
		}
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	std::array<RegionBits, CPU_WRITE_CONSUMERS> m_cpu_written;
	RegionBits   m_gpu_dirty;
	RegionBits   m_host_gpu_dirty;
	std::unique_ptr<std::array<uint64_t, TRACKER_REGION_PAGES>> m_host_write_tick;
	std::unique_ptr<std::array<uint32_t, TRACKER_REGION_PAGES>> m_gpu_write_gen;
	std::atomic<uint32_t> m_inflight_readbacks {0};
	std::atomic_bool      m_has_cpu_dirty {true};
	std::atomic_bool      m_has_gpu_dirty {false};
	std::atomic<uint64_t> m_cpu_dirty_epoch {1};
	std::atomic<uint64_t> m_gpu_clean_epoch {1};
	struct BusyPages {
		std::array<uint32_t, TRACKER_REGION_PAGES> seen {};
		std::array<uint32_t, TRACKER_REGION_PAGES> cleaned {};
		std::array<uint8_t, TRACKER_REGION_PAGES>  writes {};
		RegionBits                                 faulted;
	};
	RegionBits                 m_gpu_written;
	RegionBits                 m_shared;
	bool                       m_any_shared = false;
	RegionBits                 m_gpu_noted;
	RegionBits                 m_block_opened;
	bool                       m_any_block_opened = false;
	std::unique_ptr<BusyPages> m_busy;
	std::atomic<uint32_t>      m_kept_sync {0};
	std::atomic<uint64_t> m_host_write_epoch {0};
	std::atomic<uint32_t> m_deferred_protects {0};

	inline static std::atomic<uint64_t> s_cpu_dirty_epoch {0};
	inline static std::atomic<uint64_t> s_gpu_clean_epoch {0};
	inline static std::atomic<uint64_t> s_opened_upload_bytes {0};
};

}

#endif

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
