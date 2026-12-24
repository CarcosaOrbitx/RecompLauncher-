#ifndef GRAPHICS_HOST_GPU_RENDERER_SORT_CHAIN_H
#define GRAPHICS_HOST_GPU_RENDERER_SORT_CHAIN_H

// Native key sort for Saros (KYTY_NATIVE_SORT_CHAIN).
//
// Every frame the game sorts each of its 8,192-key lists with a bitonic network of 25 pass groups, one
// dispatch per list and group: 250 dispatches for ten lists. Two guest programs do it: the local merge
// 3166f91fc3aaffe7 (512-key blocks, in place, in list buffer A or its twin B) and the 16 x 512 transpose
// a2793c706c761aab (A -> B or B -> A). The passes sit back to back in the operation queue.
//
// With the switch on, the execution thread follows the chain as it pops the passes. At each group boundary it
// looks at the passes still queued behind, checks each against the schedule below, and hands every whole
// group it finds to the renderer as one segment: one dispatch of shaders/sort_chain.comp, one workgroup per
// list, that leaves both buffers word for word as the game's passes of those groups would. The replaced
// passes are skipped. A pass that is not queued yet, or does not match the schedule, runs as the game's own
// program.
//
//   KYTY_NATIVE_SORT_CHAIN=1  replace the passes (the default).
//   KYTY_NATIVE_SORT_CHAIN=0  off: the game's passes run.
//   KYTY_NATIVE_SORT_CHAIN=2  check: sort into a scratch buffer, let the game's passes run, compare.
//   KYTY_NATIVE_SORT_CHAIN_MIN      fewest whole groups worth a segment (default 2).
//   KYTY_NATIVE_SORT_CHAIN_WAIT_US  how long in all a sort may wait at its group boundaries for the rest of
//                                   its passes to be queued (default 0).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

namespace SortChain {

inline constexpr uint64_t LocalShader  = 0x3166f91fc3aaffe7ull;
inline constexpr uint64_t GlobalShader = 0xa2793c706c761aabull;
inline constexpr uint32_t Groups       = 25;
inline constexpr uint32_t Keys         = 8192;
inline constexpr uint32_t Bytes        = Keys * 4;
inline constexpr uint32_t MaxLists     = 32;

// One pass group: the program, where it runs, and the first two words of its constants.
struct Pass {
	bool     global = false; // the transpose; otherwise the local merge
	bool     in_b   = false; // local merge: runs in the twin buffer. Transpose: reads the twin buffer.
	uint32_t c0     = 0;     // local merge: twice the first stride. Transpose: source row length.
	uint32_t c1     = 0;     // local merge: direction mask. Transpose: destination row length.
};

constexpr std::array<Pass, Groups> Schedule() {
	std::array<Pass, Groups> passes {};
	uint32_t                 n = 0;
	for (uint32_t g = 0; g < 9; g++) {
		passes[n++] = {false, false, 2u << g, 2u << g};
	}
	constexpr uint32_t twin[4][2] = {{2, 2}, {4, 4}, {8, 8}, {0x10, 0}};
	for (uint32_t i = 0; i < 4; i++) {
		passes[n++] = {true, false, 0x200, 0x10};
		passes[n++] = {false, true, twin[i][0], twin[i][1]};
		passes[n++] = {true, true, 0x10, 0x200};
		passes[n++] = {false, false, 0x200, 0x400u << i};
	}
	return passes;
}

inline uint32_t Mode() {
	static const uint32_t mode = [] {
		const char* value = std::getenv("KYTY_NATIVE_SORT_CHAIN");
		if (value == nullptr || value[0] < '0' || value[0] > '2' || value[1] != 0) return 1u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	return mode;
}

inline uint32_t WaitMicros() {
	static const uint32_t micros = [] {
		const char* value = std::getenv("KYTY_NATIVE_SORT_CHAIN_WAIT_US");
		if (value == nullptr || value[0] == 0) return 0u;
		return static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
	}();
	return micros;
}

inline uint32_t MinGroups() {
	static const uint32_t groups = [] {
		const char* value = std::getenv("KYTY_NATIVE_SORT_CHAIN_MIN");
		if (value == nullptr || value[0] == 0) return 2u;
		return std::max<uint32_t>(1u, static_cast<uint32_t>(std::strtoul(value, nullptr, 10)));
	}();
	return groups;
}

// Whether pass group `group` leaves its result in list buffer A (otherwise in the twin buffer B).
constexpr bool WritesA(const Pass& pass) {
	return pass.global == pass.in_b;
}

// Counted on the execution thread only.
struct Census {
	uint64_t chains       = 0; // sorts followed from their first pass
	uint64_t finished     = 0; // of them, followed to the last pass
	uint64_t broken       = 0; // of them, left because an operation did not match the schedule
	uint64_t segments     = 0; // native dispatches
	uint64_t groups       = 0; // pass groups they covered
	uint64_t native_ops   = 0; // passes the native sort stood in for
	uint64_t game_ops     = 0; // passes of followed sorts that ran as the game's own programs
	uint64_t waited       = 0; // group boundaries that waited for more passes
	uint64_t waited_us    = 0; // and for how long in all
	uint64_t refused      = 0; // segments the renderer could not run
};
inline Census g_census;

} // namespace SortChain

// Whole pass groups of a sort, handed from the execution thread to the renderer with their first operation.
struct SortChainPlan {
	uint32_t                                  lists       = 0;
	uint32_t                                  first_group = 0;
	uint32_t                                  last_group  = 0;
	std::array<uint64_t, SortChain::MaxLists> a {}; // guest address of each list buffer
	std::array<uint64_t, SortChain::MaxLists> b {}; // and of its twin (0 while the groups do not touch it)
	bool                                      check = false; // compare instead of replace
	bool                                      done  = false; // set by the renderer: the passes are replaced
	[[nodiscard]] uint32_t Operations() const noexcept { return lists * (last_group - first_group + 1); }
};

} // namespace Libs::Graphics

#endif
