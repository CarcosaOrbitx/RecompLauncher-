#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <memory>

namespace Libs::Graphics::PhysicalJournal {
using U = uint64_t;
constexpr unsigned Windows = 4, Tags = 4096, Rows = 8192, Buffers = 256;
using Tag = uint16_t;
static_assert(Windows * Tags < UINT16_MAX);
struct Context { U seq{}, queue{UINT32_MAX}, shader{}, layout{}; };
struct Position { unsigned window{}, order{}; Context context{}; };
struct Window { unsigned tags{}, rows{}, deferred{}, submits{}, submitting{}; bool lost{}, drained{}; };
struct Pending { U cb{}; unsigned windows{}; };
inline auto& Positions() {
	static const auto positions = std::make_unique<std::array<Position, Windows * Tags + 1>>();
	return *positions;
}
inline std::array<Window, Windows + 1> windows;
inline std::array<Pending, Buffers> pending;
inline std::mutex mutex;
inline std::atomic<unsigned> active{};
inline std::atomic<bool> outstanding{};
inline std::atomic<unsigned> tail{};
inline unsigned opened{};
inline unsigned active_callbacks{};
inline U primary{};
inline thread_local Context context;
inline thread_local bool replaying{};
inline thread_local bool replay_observed{};
inline thread_local Tag replay_tag{};

inline bool Enabled() {
	static const bool on = [] {
		const auto* v = std::getenv("KYTY_980B_COMMAND_JOURNAL");
		return v && std::strcmp(v, "1") == 0;
	}();
	return on;
}
// All rows use the same numeric schema. The mutex orders observation, never queue execution.
inline void Lost(unsigned w) {
	if (!windows[w].lost) std::fprintf(stderr, "[980b-cmd-lost] w=%u\n", w);
	windows[w].lost = true;
}
inline void Drain(unsigned w);
inline void Row(Position p, const char* kind, U cb=0, U src=0, U so=0, U dst=0, U off=0, U size=0, U aux=0) {
	auto& w = windows[p.window];
	if (w.rows == Rows) { Lost(p.window); return; }
	std::fprintf(stderr, "[980b-cmd] w=%u i=%u ord=%u kind=%s seq=%llu q=%llu shader=%llu layout=%llu cb=%llu src=%llu so=%llu dst=%llu off=%llu size=%llu aux=%llu\n",
	             p.window, ++w.rows, p.order, kind, (unsigned long long)p.context.seq,
	             (unsigned long long)p.context.queue, (unsigned long long)p.context.shader,
	             (unsigned long long)p.context.layout, (unsigned long long)cb, (unsigned long long)src,
	             (unsigned long long)so, (unsigned long long)dst, (unsigned long long)off,
	             (unsigned long long)size, (unsigned long long)aux);
}
inline void Close(const char* reason) {
	if (!active.load(std::memory_order_relaxed)) return;
	std::lock_guard lock(mutex);
	if (auto w = active.exchange(0)) { Row({w, windows[w].tags, context}, reason); Drain(w); }
}
inline void Open() {
	if (!Enabled()) return;
	Close("abandoned");
	std::lock_guard lock(mutex);
	if (opened == Windows) return;
	++opened;
	tail.fetch_or(1u << opened);
	Row({opened, 0, context}, "begin", 0, primary);
	if (active_callbacks) Row({opened, 0, {}}, "active-callback", 0, 0, 0, 0, 0, active_callbacks);
	active.store(opened);
}
inline Tag Capture(bool deferred=false) {
	auto w = active.load(std::memory_order_relaxed);
	if (!w) return 0;
	std::lock_guard lock(mutex);
	if (w != active.load()) return 0;
	auto& n = windows[w].tags;
	if (n == Tags) { Lost(w); return 0; }
	Tag id = static_cast<Tag>((w-1)*Tags + ++n);
	Positions()[id] = {w, n, context};
	if (deferred) ++windows[w].deferred;
	return id;
}
struct Replay {
	bool previous, previous_observed; Tag previous_tag;
	explicit Replay(Tag tag): previous(replaying), previous_observed(replay_observed), previous_tag(replay_tag) {
		replaying = true; replay_observed = false; replay_tag = tag;
	}
	~Replay() {
		if (replay_tag) {
			std::lock_guard lock(mutex);
			const auto w = Positions()[replay_tag].window;
			--windows[w].deferred;
			Drain(w);
		}
		replaying = previous;
		replay_observed = previous_observed;
		replay_tag = previous_tag;
	}
};
inline Tag Here() { return replaying && replay_tag ? replay_tag : Capture(); }
// A second stream can record into the same native buffer after its logical window
// closed. Keep these calls visible through submission, with no invented guest sequence.
template<class F> void Native(F observe) {
	if (replaying) replay_observed = true;
	auto mask = tail.load();
	if (!mask) return;
	if (auto id = Here()) {
		mask &= ~(1u << Positions()[id].window);
		observe(id);
	}
	for (unsigned w=1; mask && w<=Windows; ++w) if (mask & (1u<<w)) {
		mask &= ~(1u<<w);
		Tag id{};
		{
			std::lock_guard lock(mutex);
			if (!(tail.load() & (1u<<w))) continue;
			auto& n = windows[w].tags;
			if (n==Tags) { Lost(w); continue; }
			id=static_cast<Tag>((w-1)*Tags + ++n);
			Positions()[id]={w,0,{}};
		}
		observe(id);
	}
}
inline void Event(Tag id, const char* kind, U cb=0, U src=0, U so=0, U dst=0, U off=0, U size=0, U aux=0) {
	if (!id) return;
	std::lock_guard lock(mutex);
	auto p = Positions()[id];
	if (replaying && !replay_tag) p.context = {}; // pre-window/unattributed deferred work
	Row(p, kind, cb, src, so, dst, off, size, aux);
	if (!cb) return;
	Pending* free = nullptr;
	for (auto& b : pending) {
		if (b.cb == cb) { b.windows |= 1u << p.window; return; }
		if (!b.cb && !free) free = &b;
	}
	if (free) { *free = {cb, 1u << p.window}; outstanding.store(true); }
	else Lost(p.window);
}
// Called under mutex. Forget a generation on successful submit or before re-recording.
// A submit is an observation of acceptance, never proof of completion.
inline unsigned Interests(U cb) {
	for (const auto& b : pending) if (b.cb == cb && cb) return b.windows;
	return 0;
}
inline void Forget(U cb) {
	bool left = false;
	for (auto& b : pending) {
		if (b.cb == cb) b = {};
		left |= b.cb != 0;
	}
	outstanding.store(left);
}
inline void Drain(unsigned w) {
	if (active.load() == w || windows[w].drained || windows[w].deferred || windows[w].submitting) return;
	for (const auto& b : pending) if (b.windows & (1u << w)) return;
	windows[w].drained = true;
	tail.fetch_and(~(1u << w));
	Row({w}, "drained");
}
inline bool WatchingQueues() { return tail.load() != 0; }
inline void Rebegin(U cb) {
	if (!outstanding.load()) return;
	std::lock_guard lock(mutex);
	auto mask = Interests(cb);
	for (unsigned w=1; w<=opened; ++w) if (mask & (1u<<w)) {
		Row({w}, "rerecorded", cb);
	}
	if (mask) {
		Forget(cb);
		for (unsigned w=1; w<=opened; ++w) if (mask & (1u<<w)) Drain(w);
	}
}
struct Operation {
	Context previous{};
	bool enabled;
	Operation(U seq, U queue): enabled(Enabled()) {
		if (enabled) { previous = context; context = {seq, queue}; }
	}
	~Operation() { if (enabled) context = previous; }
};
struct Callback {
	bool enabled;
	explicit Callback(bool callback = true): enabled(callback && Enabled()) {
		if (!enabled) return;
		std::lock_guard lock(mutex);
		++active_callbacks;
		for (unsigned w=1; w<=opened; ++w)
			if (tail.load() & (1u<<w)) Row({w,windows[w].tags,context},"callback");
	}
	~Callback() {
		if (enabled) { std::lock_guard lock(mutex); --active_callbacks; }
	}
};
} // namespace Libs::Graphics::PhysicalJournal

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
