#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>

namespace Libs::Graphics::VisibleVolume {

inline constexpr uint32_t Width = 154, Height = 154, Depth = 247;
inline constexpr uint32_t SliceBytes = 393216;
inline constexpr uint32_t SourceBytes = SliceBytes * Depth;
inline constexpr uint32_t RunStride = 32 * 4096;
inline constexpr uint32_t RunBytes = 24 * 4096;
inline constexpr uint32_t RunCount = SourceBytes / RunStride;
static_assert(RunCount == 741 && RunCount * RunBytes == 72843264);

using BackingPiece = std::pair<const uint8_t*, uint64_t>;

// Three runs per Z plane for the exact non-tail render-target layout. The volume
// XOR changes only bits 8..11. Keep every addressed page at its original offset.
inline bool Stage(uint8_t* destination, std::span<const BackingPiece> pieces) {
	uint64_t total = 0;
	for (const auto& [pointer, size]: pieces) {
		if (size == 0 || size > SourceBytes - total) return false;
		total += size;
	}
	if (total != SourceBytes) return false;

	size_t piece_index = 0;
	uint64_t piece_begin = 0;
	for (uint32_t run = 0; run < SourceBytes; run += RunStride) {
		uint64_t position = run;
		const uint64_t end = run + RunBytes;
		while (position < end) {
			const auto& [pointer, size] = pieces[piece_index];
			const auto piece_end = piece_begin + size;
			if (position >= piece_end) {
				piece_begin = piece_end;
				++piece_index;
				continue;
			}
			const auto length = std::min(end, piece_end) - position;
			if (pointer) std::memcpy(destination + position, pointer + (position - piece_begin), length);
			else std::memset(destination + position, 0, length);
			position += length;
		}
	}
	return true;
}

} // namespace Libs::Graphics::VisibleVolume

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
