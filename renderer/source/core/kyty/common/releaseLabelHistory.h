#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string_view>

namespace Common::ReleaseLabelHistory {

enum class Path { Unobserved, Inline, Worker, Deferred };

struct Entry {
	uint64_t issue{}, address{}, bytes{}, value{}, first{}, last{};
	unsigned written{}; // bit i confirms a store to guest byte address+i
	Path path{};
};

inline constexpr size_t Capacity = 4096;
struct Ring {
	std::mutex mutex;
	uint64_t newest{};
	std::array<Entry, Capacity> entries{};
};

inline Ring& History() {
	static Ring ring;
	return ring;
}

inline bool Enabled() {
	static const bool on = [] {
		const auto* v = std::getenv("KYTY_RELEASE_LABEL_HISTORY");
		return v && std::string_view(v) == "1";
	}();
	return on;
}

inline uint64_t Issue(uint64_t address, uint64_t bytes) {
	if (!Enabled()) return 0;
	auto& h = History();
	std::lock_guard lock(h.mutex);
	const auto id = ++h.newest;
	h.entries[(id - 1) % Capacity] = {id, address, bytes};
	return id;
}

// These markers bracket the actual write. Overlapping intervals have unknown store order.
inline uint64_t Mark() {
	static std::atomic_uint64_t marker{};
	return ++marker;
}

inline void Confirm(uint64_t id, Path path, uint64_t first, uint64_t offset, const void* source, size_t bytes) {
	const auto last = Mark();
	auto& h = History();
	std::lock_guard lock(h.mutex);
	auto& e = h.entries[(id - 1) % Capacity];
	if (e.issue != id) return; // a late worker/callback cannot update a recycled slot
	std::memcpy(reinterpret_cast<unsigned char*>(&e.value) + offset, source, bytes);
	e.written |= ((1u << bytes) - 1u) << offset;
	e.path = path;
	e.first = first;
	e.last = last;
}

// Only synchronous copies made with this release's operand and destination qualify.
// A sparse backing can consume the request while copying only some (or zero) bytes.
class Scope {
public:
	Scope(uint64_t issue, Path lane, uint64_t addr, const void* src, size_t n)
	    : id(issue), path(lane), address(addr), source(static_cast<const unsigned char*>(src)), bytes(n) {
		if (id) {
			first = Mark();
			previous = current;
			current = this;
		}
	}
	~Scope() { if (id) current = previous; }
	Scope(const Scope&) = delete;
	Scope& operator=(const Scope&) = delete;

	static void Copied(uint64_t addr, const void* src, size_t n) {
		if (n > sizeof(uint64_t) || !Enabled()) return;
		const auto* s = current;
		if (!s || addr < s->address || !n || n > s->bytes) return;
		const auto offset = addr - s->address;
		if (offset <= s->bytes - n && src == s->source + offset) {
			Confirm(s->id, s->path, s->first, offset, src, n);
		}
	}

private:
	static inline thread_local Scope* current{};
	Scope* previous{};
	uint64_t id, first{};
	Path path;
	uint64_t address;
	const unsigned char* source;
	size_t bytes;
};

struct Snapshot {
	std::array<Entry, 8> recent{};
	uint64_t newest{};
	size_t matches{}, count{};
};

inline Snapshot Find(uint64_t address, size_t bytes) {
	Snapshot out;
	auto& h = History();
	std::lock_guard lock(h.mutex);
	out.newest = h.newest;
	const auto retained = std::min<uint64_t>(Capacity, h.newest);
	for (uint64_t i = 0; i < retained; ++i) {
		const auto& e = h.entries[(h.newest - i - 1) % Capacity];
		const bool overlaps = e.address <= address ? address - e.address < e.bytes : e.address - address < bytes;
		if (overlaps) {
			++out.matches;
			if (out.count < out.recent.size()) out.recent[out.count++] = e;
		}
	}
	return out;
}

inline void Dump(uint64_t address, size_t bytes) {
	if (!Enabled()) return;
	const auto s = Find(address, bytes); // release the lock before writing to stderr
	std::fprintf(stderr, "[release-history] wait=%#" PRIx64 " bytes=%zu newest=%" PRIu64
	             " capacity=%zu matches=%zu shown=%zu\n", address, bytes, s.newest, Capacity, s.matches, s.count);
	constexpr const char* paths[] = {"unobserved", "inline", "worker", "deferred"};
	for (size_t i = 0; i < s.count; ++i) {
		const auto& e = s.recent[i];
		std::fprintf(stderr, "[release-history] wait=%#" PRIx64 " issue=%" PRIu64 " addr=%#" PRIx64
		             " bytes=%" PRIu64 " written=%#x value=%#" PRIx64 " path=%s first=%" PRIu64 " last=%" PRIu64 "\n",
		             address, e.issue, e.address, e.bytes, e.written, e.value, paths[static_cast<unsigned>(e.path)],
		             e.first, e.last);
	}
}

} // namespace Common::ReleaseLabelHistory

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
