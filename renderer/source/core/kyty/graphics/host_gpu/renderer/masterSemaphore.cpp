#include "common/frameCensus.h"
#include <cstring>
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/sarosGpuTrail.h"

#if defined(ANYPS5_KYTY)
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#endif
#if defined(ANYPS5_KYTY) && defined(_WIN32)
#include "graphics/host_gpu/renderer/cache/execReadTrace.h"
#include <windows.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <unordered_map>
#include <vector>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#endif

namespace Libs::Graphics {

#if defined(_WIN32)
// With the frame census: which code waits for the GPU on the execution thread, as offsets into this module, longest first.
static void NoteWaitStack(uint64_t ns) {
	struct Who {
		std::array<void*, 14> frames {};
		uint64_t              ns    = 0;
		uint64_t              count = 0;
		const char*           site  = "";
	};
	static thread_local std::unordered_map<ULONG, Who> all;
	static thread_local uint64_t                       since = 0;
	if (ns < 200'000 || !Common::FrameCensus::Enabled()) return;
	std::array<void*, 14> frames {};
	ULONG                 hash = 0;
	(void)RtlCaptureStackBackTrace(2, static_cast<ULONG>(frames.size()), frames.data(), &hash);
	auto& who  = all[hash];
	who.frames = frames;
	who.site   = Common::FrameCensus::t_site;
	who.ns += ns;
	who.count++;
	const auto now = static_cast<uint64_t>(Common::FrameCensus::Now());
	if (since == 0) since = now;
	if (now - since < 10'000'000'000ull) return;
	since = now;
	HMODULE module = nullptr;
	(void)GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                         reinterpret_cast<LPCWSTR>(&NoteWaitStack), &module);
	std::vector<Who> top;
	for (const auto& entry: all) top.push_back(entry.second);
	std::sort(top.begin(), top.end(), [](const Who& a, const Who& b) { return a.ns > b.ns; });
	for (size_t i = 0; i < std::min<size_t>(top.size(), 5); i++) {
		std::fprintf(stderr, "[wait-stack] %.1f ms in %llu waits, site %s:", static_cast<double>(top[i].ns) / 1e6,
		             static_cast<unsigned long long>(top[i].count), top[i].site);
		for (void* frame: top[i].frames)
			if (frame != nullptr) std::fprintf(stderr, " 0x%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(frame) - reinterpret_cast<uintptr_t>(module)));
		std::fprintf(stderr, "\n");
	}
	all.clear();
}
#else
static void NoteWaitStack(uint64_t) {}
#endif


#if defined(ANYPS5_KYTY) && defined(_WIN32)
namespace {
void SampleExecutorWaitStack(uint64_t tick, uint64_t start, uint64_t end) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_EXEC_WAIT_STACKS");
		return value && std::strcmp(value, "1") == 0;
	}();
	if (!enabled || !ExecReadTrace::compute_va || end - start < 2'000'000) return;

	struct Site { uint64_t va = 0, waits = 0; };
	static thread_local std::array<Site, 64> sites{};
	auto site = std::find_if(sites.begin(), sites.end(), [](const Site& entry) {
		return entry.va == 0 || entry.va == ExecReadTrace::compute_va;
	});
	if (site == sites.end()) return;
	site->va = ExecReadTrace::compute_va;
	const auto ordinal = ++site->waits;
	if (ordinal > 4 && (ordinal % 256 || ordinal > 3072)) return;

	void* frames[32]{};
	const auto count = CaptureStackBackTrace(0, 32, frames, nullptr);
	// Output renderer RVAs only. The paired capture's linker map resolves them.
	static const char anchor = 0;
	MEMORY_BASIC_INFORMATION self{};
	if (!VirtualQuery(&anchor, &self, sizeof(self))) return;
	char rvas[32 * 18 + 1]{};
	size_t used = 0;
	for (unsigned i = 0; i < count; ++i) {
		MEMORY_BASIC_INFORMATION info{};
		if (VirtualQuery(frames[i], &info, sizeof(info)) && info.AllocationBase == self.AllocationBase) {
			const auto rva = reinterpret_cast<uintptr_t>(frames[i]) - reinterpret_cast<uintptr_t>(self.AllocationBase);
			const int length = std::snprintf(rvas + used, sizeof(rvas) - used, "%s%" PRIxPTR, used ? "," : "", rva);
			if (length <= 0 || static_cast<size_t>(length) >= sizeof(rvas) - used) break;
			used += static_cast<size_t>(length);
		}
	}
	++ExecutorSemaphoreWaits::current->stack_samples;
	std::fprintf(stderr, "[exec-wait-stack] pid=%lu tid=%lu seq=%" PRIu64 " cs=%#" PRIx64
	             " tick=%" PRIu64 " start_ns=%" PRIu64 " end_ns=%" PRIu64 " ordinal=%" PRIu64 " rvas=%s\n",
	             GetCurrentProcessId(), GetCurrentThreadId(), ExecReadTrace::sequence, site->va, tick, start, end, ordinal, rvas);
}
} // namespace
#endif

#if defined(ANYPS5_KYTY)
void MasterSemaphore::ReportStall(uint64_t tick) {
	static std::atomic_flag reported_gpu     = ATOMIC_FLAG_INIT;
	static std::atomic_flag reported_pending = ATOMIC_FLAG_INIT;
	const bool              pending          = tick >= CurrentTick();
	if ((pending ? reported_pending : reported_gpu).test_and_set()) {
		return;
	}
	uint64_t   reached = 0;
	const auto counted = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &reached);
	// A lost device answers with the highest number there is.
	if (counted != vk::Result::eSuccess || reached >= CurrentTick()) reached = KnownGpuTick();
	if (pending) {
		std::fprintf(stderr,
		             "[kyty] tick %" PRIu64 " has been awaited for 10 s and is not submitted yet (next tick %" PRIu64
		             ", the GPU is at %" PRIu64 "): the CPU side holds it\n",
		             tick, CurrentTick(), reached);
		return;
	}
	std::fprintf(stderr,
	             "[kyty] the GPU has not reached tick %" PRIu64 " in 10 s (it is at %" PRIu64 ", %" PRIu64
	             " ticks issued after it): the GPU stopped, look for an NVIDIA Xid in dmesg\n",
	             tick, reached, CurrentTick() - 1 - reached);
	std::array<uint64_t, 24> shaders {};
	size_t                   count = 0;
	const auto               next  = m_work_next.load(std::memory_order_relaxed);
	for (uint32_t i = 1; i <= m_work.size() && count < shaders.size(); i++) {
		const auto& work = m_work[(next - i) % m_work.size()];
		if (work.tick.load(std::memory_order_relaxed) != reached + 1) {
			continue;
		}
		const auto shader = work.shader.load(std::memory_order_relaxed);
		if (std::find(shaders.begin(), shaders.begin() + count, shader) == shaders.begin() + count) {
			shaders[count++] = shader;
		}
	}
	std::fprintf(stderr, "[kyty] compute shaders of the unfinished tick %" PRIu64 ", last first:", reached + 1);
	for (size_t i = 0; i < count; i++) {
		std::fprintf(stderr, " 0x%016" PRIx64, shaders[i]);
	}
	std::fprintf(stderr, count == 0 ? " none recorded\n" : "\n");
}
#endif

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &m_semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_semaphore == nullptr);
}

MasterSemaphore::~MasterSemaphore() {
	m_graphics.device.destroySemaphore(m_semaphore, nullptr);
}

void MasterSemaphore::Refresh() {
	uint64_t   counter = 0;
	const auto result  = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
#if defined(ANYPS5_KYTY)
	SarosGpuTrail::Report(m_graphics, result);
#endif
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::Wait(uint64_t tick) {
	WaitImpl(tick, true);
}

void MasterSemaphore::WaitBackground(uint64_t tick) {
	WaitImpl(tick, false);
}

void MasterSemaphore::WaitImpl(uint64_t tick, bool urgent) {
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	auto* const waits = ExecutorSemaphoreWaits::current;
	struct WaitCall {
		ExecutorSemaphoreWaits* waits;
		uint64_t tick, start_ns;
		~WaitCall() {
			if (waits) {
				waits->ns += Common::FrameCensus::Now() - start_ns;
				++waits->count;
				waits->max_tick = std::max(waits->max_tick, tick);
			}
		}
	} call {waits, tick, waits ? Common::FrameCensus::Now() : 0};
#endif
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	if (IsFree(tick)) {
		return;
	}
	if (urgent) {
		Want(tick);
	}

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_semaphore;
	wait_info.pValues        = &tick;

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	struct WaitCensus {
		uint64_t tick;
		uint64_t started;
		uint64_t ahead;
		~WaitCensus() {
			if (started != 0) Common::FrameCensus::NoteTickWait(tick, started, ahead);
			if (started != 0) NoteWaitStack(static_cast<uint64_t>(Common::FrameCensus::Now()) - started);
		}
	} wait_census {tick,
	               Common::FrameCensus::Enabled() && std::strcmp(Common::FrameCensus::t_site, "untagged") != 0
	                   ? Common::FrameCensus::Now()
	                   : 0,
	               tick - KnownGpuTick()};
#if defined(ANYPS5_KYTY)
	constexpr uint64_t StallNs = 10'000'000'000ull;
#if defined(_WIN32)
	const uint64_t loop_start = waits ? Common::FrameCensus::Now() : 0;
#endif
	auto result = m_graphics.device.waitSemaphores(&wait_info, StallNs);
	while (result == vk::Result::eTimeout) {
		ReportStall(tick);
		result = m_graphics.device.waitSemaphores(&wait_info, StallNs);
	}
#if defined(_WIN32)
	if (waits) {
		const auto end = Common::FrameCensus::Now();
		waits->loop_ns += end - loop_start;
		++waits->loop_count;
		waits->loop_max_tick = std::max(waits->loop_max_tick, tick);
		SampleExecutorWaitStack(tick, loop_start, end);
	}
#endif
#else
	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
#endif
#if defined(ANYPS5_KYTY)
	if (result != vk::Result::eSuccess) {
		std::fprintf(stderr, "[kyty] waitSemaphores failed: result=%d tick=%" PRIu64 "\n",
		             static_cast<int>(result), tick);
		ReportStall(tick);
		SarosGpuTrail::Report(m_graphics, result);
	}
#endif
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	Refresh();
}

}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
