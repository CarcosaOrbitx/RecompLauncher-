#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>

#include <spirv/unified1/spirv.hpp>
#include <xxhash.h>

namespace Libs::Graphics::RasterVertexStores {

inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_RASTER_VERTEX_STORES");
		return value && std::string_view(value) == "1";
	}();
	if (!enabled || src.size() != 24338 || src[45] != ((18u << 16) | spv::OpEntryPoint) ||
	    src[46] != spv::ExecutionModelGLCompute) return {};
	const auto digest = XXH3_128bits(src.data(), src.size_bytes());
	if (digest.high64 != 0x324c1297d615c8afull || digest.low64 != 0x817e222f0c7776d0ull) return {};

	// The two boundary barriers of each batch stay. Its only memory effects are
	// writes to shared[192*batch + 3*(linear_id % 64) + component], once per
	// component in order 2, 0, 1. Different components cannot alias, and all
	// indices fit in shared[768]. The outer guest predicate still guards each write.
	struct Batch { size_t entry_barrier, exit_barrier; };
	constexpr Batch batches[] = {{6892, 7087}, {8464, 8658}, {10063, 10252}, {11580, 11769}};
	std::vector<uint32_t> out;
	out.reserve(src.size() - 264);
	size_t first = 0;
	auto copy = [&](size_t begin, size_t end) { out.insert(out.end(), src.begin() + begin, src.begin() + end); };
	for (const auto& batch : batches) {
		for (size_t i = batch.entry_barrier + 4; i < batch.exit_barrier;) {
			const auto op = static_cast<spv::Op>(src[i] & 0xffffu);
			if (op == spv::OpControlBarrier) {
				copy(first, i);
				first = i + 4;
			} else if (op == spv::OpULessThan) {
				// Inline the taken arm of this exact bounds diamond. Copy its
				// OpAccessChain and OpStore verbatim, then resume at the outer jump.
				copy(first, i);
				copy(i + 14, i + 23);
				i += 27;
				first = i;
				continue;
			}
			i += src[i] >> 16;
		}
	}
	copy(first, src.size());
	return out;
}

inline void LogActivation() {
	std::fprintf(stderr, "[raster-vertex-stores] compute xxh3_128=324c1297d615c8af817e222f0c7776d0 "
	                     "removed 12 workgroup barriers and 12 bounds checks\n");
}

} // namespace Libs::Graphics::RasterVertexStores

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
