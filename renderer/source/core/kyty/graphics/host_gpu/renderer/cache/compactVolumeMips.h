#pragma once

#include "compactVolume.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include <utility>

namespace Libs::Graphics::CompactVolumeMips {

inline constexpr unsigned Stride = 589824, Depth = 248;
inline constexpr unsigned SourceBytes = Stride * Depth;
struct Level {
	unsigned width, height, depth;
	unsigned tiled_offset, pitch, padded_height, tiled_size, tail_x, tail_y;
	unsigned linear_offset;
	constexpr unsigned PlaneBytes() const { return width * height * 8; }
};
inline constexpr std::array<Level, 4> Levels {{
	{160, 160, 248, 196608, 256, 192, 393216,  0,  0,        0},
	{ 80,  80, 124,  65536, 128, 128, 131072,  0,  0, 50790400},
	{ 40,  40,  62,      0, 128,  64,  65536, 64,  0, 57139200},
	{ 20,  20,  31,      0, 128,  64,  65536,  0, 32, 57932800},
}};
inline constexpr unsigned PackedBytes = Levels.back().linear_offset + Levels.back().PlaneBytes() * Levels.back().depth;
static_assert(SourceBytes == 146276352 && PackedBytes == 58032000);

inline bool MatchesLayout(const ImageInfo& info) {
	if (info.extent != vk::Extent3D{160, 160, Depth} || info.resources.levels != Levels.size() ||
	    info.first_tail_level != 2 || info.tiled_slice_stride != Stride || info.linear_slice_stride != 0 ||
	    info.data.size != SourceBytes) return false;
	for (unsigned i = 0; i < Levels.size(); ++i) {
		const auto& l = Levels[i];
		const auto& m = info.mip_layout[i];
		if (info.MipExtent(i) != vk::Extent3D{l.width, l.height, l.depth} ||
		    m.offset != l.tiled_offset || m.size != l.tiled_size || m.pitch != l.pitch ||
		    m.height != l.padded_height || m.surface_z != 0 || m.tail_x != l.tail_x ||
		    m.tail_y != l.tail_y || m.linear_pitch != l.width || m.linear_size != l.PlaneBytes() ||
		    m.linear_offset != l.linear_offset) return false;
	}
	return true;
}

struct AddressPlan {
	std::array<std::vector<uint32_t>, Levels.size()> groups;
	std::array<uint32_t, 16> slice_xor {};
	bool valid = false;

	AddressPlan() {
		TileBlockLayout block {};
		if (!TileGetBlockLayout(TileBlockFamily::RenderTarget64KB, 8, block) ||
		    block.block_width != 128 || block.block_height != 64 || block.block_size != 65536) return;
		for (unsigned z = 0; z < slice_xor.size(); ++z) {
			if (!TileGetBlockXor(block, 0, 0, z, slice_xor[z])) return;
		}
		for (unsigned i = 0; i < Levels.size(); ++i) {
			const auto& l = Levels[i];
			auto& row_groups = groups[i];
			row_groups.reserve(l.height * ((l.width + 7) / 8));
			for (unsigned y = 0; y < l.height; ++y) {
				for (unsigned x = 0; x < l.width; x += 8) {
					// The shader selects the macroblock before adding the packed tail origin.
					const auto macro = (y / 64) * (l.pitch / 128) + x / 128;
					const auto sx = x + l.tail_x, sy = y + l.tail_y;
					uint32_t local, salt;
					if (!TileGetBlockOffset(block, sx % 128, sy % 64, 0, local) ||
					    !TileGetBlockXor(block, sx / 128, sy / 64, 0, salt)) return;
					row_groups.push_back(macro * block.block_size + (local ^ salt));
				}
			}
		}
		valid = true;
	}
};

template<class Schedule = CompactVolume::SerialSlices>
inline bool Pack(std::span<uint8_t> out, std::span<const VisibleVolume::BackingPiece> pieces, Schedule schedule = {}) {
	if (out.size() != PackedBytes) return false;
	static const AddressPlan plan;
	if (!plan.valid) return false;
	return CompactVolume::VisitSlices<Stride, Depth>(pieces, [&](unsigned z, const uint8_t* slice) {
		for (unsigned i = 0; i < Levels.size(); ++i) {
			const auto& l = Levels[i];
			if (z >= l.depth) break;
			auto* dst = out.data() + l.linear_offset + z * l.PlaneBytes();
			if (!slice) {
				std::memset(dst, 0, l.PlaneBytes());
				continue;
			}
			const auto* src = slice + l.tiled_offset;
			const auto salt = plan.slice_xor[z % 16];
			auto group = plan.groups[i].begin();
			for (unsigned y = 0; y < l.height; ++y) {
				for (unsigned j = 0; j < l.width / 8; ++j, ++group) {
					CompactVolume::CopyEightTexels(dst, src + (*group ^ salt));
					dst += 64;
				}
				if (l.width % 8 == 4) { // The 20-wide final level ends in two pairs.
					const auto* tail = src + (*group++ ^ salt);
					std::memcpy(dst, tail, 16);
					std::memcpy(dst + 16, tail + 32, 16);
					dst += 32;
				}
			}
		}
	}, schedule);
}

} // namespace Libs::Graphics::CompactVolumeMips

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
