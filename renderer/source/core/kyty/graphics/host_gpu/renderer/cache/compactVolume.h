#pragma once

#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/renderer/cache/visibleVolume.h"

#include <array>
#include <vector>

namespace Libs::Graphics::CompactVolume {

using namespace VisibleVolume;
inline constexpr unsigned PlaneBytes = Width * Height * 8;
inline constexpr unsigned PackedBytes = PlaneBytes * Depth;
static_assert(Width % 8 == 2 && PackedBytes == 46862816);

struct AddressPlan {
	std::array<std::array<uint32_t, Width / 8 + 1>, Height> groups {};
	std::array<uint32_t, 16> slice_xor {};
	bool valid = false;

	AddressPlan() {
		TileBlockLayout block {};
		if (!TileGetBlockLayout(TileBlockFamily::RenderTarget64KB, 8, block)) return;
		for (unsigned z = 0; z < slice_xor.size(); ++z) {
			if (!TileGetBlockXor(block, 0, 0, z, slice_xor[z])) return;
		}
		for (unsigned y = 0; y < Height; ++y) {
			for (unsigned x = 0; x < Width; x += 8) {
				const unsigned bx = x / block.block_width, by = y / block.block_height;
				uint32_t local, salt;
				if (!TileGetBlockOffset(block, x % block.block_width, y % block.block_height, 0, local) ||
				    !TileGetBlockXor(block, bx, by, 0, salt)) return;
				groups[y][x / 8] = (by * 2 + bx) * block.block_size + (local ^ salt);
			}
		}
		valid = true;
	}
};

inline void CopyEightTexels(uint8_t* out, const uint8_t* src) {
	std::memcpy(out,      src,      16);
	std::memcpy(out + 16, src + 32, 16);
	std::memcpy(out + 32, src + 64, 16);
	std::memcpy(out + 48, src + 96, 16);
}

inline void DetilePlane(uint8_t* out, const uint8_t* in, unsigned z, const AddressPlan& plan) {
	const auto salt = plan.slice_xor[z % plan.slice_xor.size()];
	for (const auto& row : plan.groups) {
		// In the 8-byte RT layout x bits 0,1,2 select byte bits 3,5,6.
		// Each group begins at x % 8 == 0. Neither y nor the volume XOR sets these bits.
		for (unsigned group = 0; group < Width / 8; ++group) {
			const auto* src = in + (row[group] ^ salt);
			CopyEightTexels(out, src);
			out += 64;
		}
		std::memcpy(out, in + (row.back() ^ salt), 16);
		out += 16;
	}
}

struct SerialSlices {
	template<class Run> void operator()(unsigned count, Run run) const { run(0, count); }
};

template<class Helpers>
struct ParallelSlices {
	Helpers& helpers;
	unsigned& scheduled;

	template<class Run> void operator()(unsigned count, Run run) const {
		constexpr unsigned Grain = 4;
		if (count > Grain) scheduled += count;
		helpers.ParallelFor(count, Grain, std::move(run));
	}
};

template<unsigned Stride, unsigned Slices, typename Visit, typename Schedule>
inline bool VisitSlices(std::span<const BackingPiece> pieces, Visit visit, Schedule schedule) {
	constexpr uint64_t bytes = uint64_t{Stride} * Slices;
	uint64_t total = 0;
	for (const auto& piece : pieces) {
		if (!piece.second || piece.second > bytes - total) return false;
		total += piece.second;
	}
	if (total != bytes) return false;
	std::vector<uint8_t> joined;
	size_t index = 0;
	uint64_t used = 0;
	for (unsigned z = 0; z < Slices;) {
		const auto& [ptr, length] = pieces[index];
		if (length - used >= Stride) {
			// Whole planes in one backing piece have independent destinations.
			// The schedule joins its readers before the cursor advances.
			const auto count = static_cast<unsigned>((length - used) / Stride);
			const auto* base = ptr ? ptr + used : nullptr;
			schedule(count, [&](unsigned begin, unsigned end) {
				for (unsigned i = begin; i < end; ++i)
					visit(z + i, base ? base + uint64_t{i} * Stride : nullptr);
			});
			z += count;
			used += uint64_t{count} * Stride;
			if (used == length) { ++index; used = 0; }
			continue;
		}
		// A mapping boundary may bisect even one texel. Assemble only this plane.
		joined.resize(Stride);
		for (uint64_t offset = 0; offset < Stride;) {
			const auto& [part, size] = pieces[index];
			const auto n = std::min<uint64_t>(size - used, Stride - offset);
			if (part) std::memcpy(joined.data() + offset, part + used, n);
			else std::memset(joined.data() + offset, 0, n);
			offset += n;
			used += n;
			if (used == size) { ++index; used = 0; }
		}
		visit(z++, joined.data());
	}
	return true;
}

template<class Schedule = SerialSlices>
inline bool Pack(std::span<uint8_t> out, std::span<const BackingPiece> pieces, Schedule schedule = {}) {
	if (out.size() != PackedBytes) return false;
	static const AddressPlan plan;
	if (!plan.valid) return false;
	return VisitSlices<SliceBytes, Depth>(pieces, [&](unsigned z, const uint8_t* src) {
		auto* dst = out.data() + z * PlaneBytes;
		if (src) DetilePlane(dst, src, z, plan);
		else std::memset(dst, 0, PlaneBytes);
	}, schedule);
}

} // namespace Libs::Graphics::CompactVolume

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
