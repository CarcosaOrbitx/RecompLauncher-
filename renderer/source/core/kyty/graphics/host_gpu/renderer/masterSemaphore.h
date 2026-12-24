#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#if defined(ANYPS5_KYTY)
#include <array>
#endif

namespace Libs::Graphics {

struct GraphicContext;

#if defined(ANYPS5_KYTY) && defined(_WIN32)
// Set only around one timed operation on its executor thread.
struct ExecutorSemaphoreWaits {
	inline static thread_local ExecutorSemaphoreWaits* current = nullptr;
	uint64_t count, ns, max_tick;
	uint64_t loop_count, loop_ns, loop_max_tick;
	uint32_t stack_samples;
};
#endif

class MasterSemaphore {
public:
	explicit MasterSemaphore(GraphicContext& graphics);
	~MasterSemaphore();
	KYTY_CLASS_NO_COPY(MasterSemaphore);

	[[nodiscard]] uint64_t CurrentTick() const noexcept {
		return m_current_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t KnownGpuTick() const noexcept {
		return m_gpu_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool     IsFree(uint64_t tick) const noexcept { return KnownGpuTick() >= tick; }
	[[nodiscard]] uint64_t NextTick() noexcept {
		return m_current_tick.fetch_add(1, std::memory_order_release);
	}
	[[nodiscard]] vk::Semaphore Handle() const noexcept { return m_semaphore; }

	void Refresh();
	void Wait(uint64_t tick);
	// A wait that should not make the recorder submit held command buffers early (threads that only run
	// callbacks after GPU completion); see KYTY_BATCH_SUBMITS.
	void WaitBackground(uint64_t tick);
	// The highest tick some thread waits for urgently; the recorder submits held work up to it at once.
	using WakeHook = void (*)(void*) noexcept;
	void SetWantHook(WakeHook hook, void* ctx) noexcept {
		m_want_ctx  = ctx;
		m_want_hook.store(hook, std::memory_order_release);
	}
	void Want(uint64_t tick) noexcept {
		auto known  = m_wanted.load(std::memory_order_relaxed);
		bool raised = false;
		while (known < tick) {
			if (m_wanted.compare_exchange_weak(known, tick, std::memory_order_release,
			                                   std::memory_order_relaxed)) {
				raised = true;
				break;
			}
		}
		if (raised) {
			if (auto* hook = m_want_hook.load(std::memory_order_acquire); hook != nullptr) {
				hook(m_want_ctx);
			}
		}
	}
	[[nodiscard]] uint64_t Wanted() const noexcept { return m_wanted.load(std::memory_order_acquire); }
#if defined(ANYPS5_KYTY)
	void NoteWork(uint64_t tick, uint64_t shader) noexcept {
		const auto next = m_work_next.load(std::memory_order_relaxed);
		const auto at   = next % m_work.size();
		m_work_next.store(next + 1, std::memory_order_relaxed);
		m_work[at].tick.store(tick, std::memory_order_relaxed);
		m_work[at].shader.store(shader, std::memory_order_relaxed);
	}
#endif

private:
	GraphicContext&       m_graphics;
	vk::Semaphore         m_semaphore = nullptr;
	std::atomic<uint64_t> m_gpu_tick {0};
	std::atomic<uint64_t> m_current_tick {1};
	std::atomic<uint64_t> m_wanted {0};
	std::atomic<WakeHook> m_want_hook {nullptr};
	void*                 m_want_ctx = nullptr;
	void                  WaitImpl(uint64_t tick, bool urgent);
#if defined(ANYPS5_KYTY)
	struct Work {
		std::atomic<uint64_t> tick {0};
		std::atomic<uint64_t> shader {0};
	};
	std::array<Work, 512> m_work {};
	std::atomic<uint32_t> m_work_next {0};
	void ReportStall(uint64_t tick);
#endif
};

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
