#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <atomic>
#include <memory>
#include <vector>

namespace Libs::Graphics {

enum class PageFaultAccess { Read, Write, Execute };

class PageManager final {
public:
	PageManager();
	~PageManager();

	KYTY_CLASS_NO_COPY(PageManager);

	[[nodiscard]] bool HasReadWatchers(uint64_t vaddr, uint64_t size) const noexcept;
	static constexpr uint64_t                   READ_GRANULE_BITS = 16;
	[[nodiscard]] const std::atomic<uint64_t>* ReadGranules() const noexcept;
	[[nodiscard]] bool IsWatched(uint64_t vaddr) const;
	[[nodiscard]] bool WatchedSpan(uint64_t vaddr, uint64_t size, uint64_t* first, uint64_t* end) const noexcept;
	[[nodiscard]] bool AllowExecute(uint64_t vaddr);

	struct DeferredRange {
		uint64_t address = 0, size = 0;
	};
	static void SetDeferredWriteProtectSink(std::vector<DeferredRange>* sink, bool defer_read_watchers = false) noexcept;
	void ReapplyProtection(uint64_t vaddr, uint64_t size);

	template <bool track, bool is_read = false>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size);
	template <bool track, bool is_read = false>
	void UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask);
	void ReleaseReadbackWatchers(uint64_t base_addr, const RegionBits& clear_read, const RegionBits& clear_write);
	// KYTY_FUSED_WRITE_WATCH: one locked pass that adds an access watcher to the pages of add_access and a
	// write watcher to the pages of add_write. Never defers protections; callers check DeferSinkActive().
	void TrackAccessAndWriteWatchers(uint64_t base_addr, const RegionBits& add_access, const RegionBits& add_write);
	[[nodiscard]] static bool DeferSinkActive() noexcept;
	[[nodiscard]] static bool FusedWriteWatch() noexcept;

	// KYTY_FRAME_CENSUS only: while a probe is set on this thread, region-lock waits of the page-watch passes
	// are counted per slot (0 access pass, 1 separate write pass, 2 fused pass) for the [fused-watch] line.
	enum LockProbeSlot : int { ProbeAccessPass = 0, ProbeWritePass = 1, ProbeFusedPass = 2, ProbeSlots = 3 };
	class LockProbe final {
	public:
		explicit LockProbe(int slot) noexcept;
		~LockProbe();
		LockProbe(const LockProbe&)            = delete;
		LockProbe& operator=(const LockProbe&) = delete;

	private:
		int m_previous;
	};
	void MaybeReportFusedWatch() noexcept;

	using HotPageWritten = void (*)(void* context, uint64_t begin, uint64_t end);
	[[nodiscard]] static bool HotPagesEnabled() noexcept;
	[[nodiscard]] bool        HasHotPages() const noexcept;
	void NoteWriteFault(uint64_t vaddr);
	void CollectHotPageWrites(HotPageWritten written, void* context, uint64_t vaddr = 0, uint64_t size = 0);
	void ForgetHotPages(uint64_t vaddr, uint64_t size);

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
