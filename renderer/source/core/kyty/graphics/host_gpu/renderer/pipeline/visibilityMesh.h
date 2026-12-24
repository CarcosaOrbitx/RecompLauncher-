#pragma once

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/meshByteUpdates.h"
#include "graphics/host_gpu/renderer/pipeline/meshViewGather.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvForwarding.h"
#include <cstdlib>
#include <cstdio>
#include <initializer_list>
#include <string_view>
#include <spirv/unified1/spirv.hpp>
#include <xxhash.h>

namespace Libs::Graphics::VisibilityMesh {

inline bool Matches(std::span<const uint32_t> src) {
	if (src.size() != 21578 || src[52] != ((23u << 16) | spv::OpEntryPoint) ||
	    src[53] != spv::ExecutionModelMeshEXT)
		return false;
	const auto hash = XXH3_128bits(src.data(), src.size_bytes());
	return hash.high64 == 0x66beb4e285a60578ull && hash.low64 == 0x91f5ac614cd6bb7aull;
}

// Only for the fingerprinted binary on fixed-width 32-lane mesh subgroups.
inline std::vector<uint32_t> Specialize(std::span<const uint32_t> src) {
	using namespace spv;
	std::vector<uint32_t> out;
	out.reserve(src.size());
	auto copy = [&](size_t begin, size_t end) {
		out.insert(out.end(), src.begin() + begin, src.begin() + end);
	};
	auto emit = [&](Op op, std::initializer_list<uint32_t> args) {
		out.push_back((uint32_t(args.size() + 1) << 16) | op);
		out.insert(out.end(), args);
	};
	uint32_t next = src[3];
	auto value = [&](Op op, uint32_t type, std::initializer_list<uint32_t> args) {
		const auto id = next++;
		out.push_back((uint32_t(args.size() + 3) << 16) | op);
		out.push_back(type);
		out.push_back(id);
		out.insert(out.end(), args);
		return id;
	};
	constexpr uint32_t u32 = 1, boolean = 31, scope = 227, truth = 250;
	// Constant IDs from the matched module.
	constexpr uint32_t zero = 105, fifteen = 132, sixteen = 115, thirty_one = 285;
	copy(0, 1813);
	// popcount((1 << lane)-1) == lane for lane in [0,31]. Each invocation
	// represents guest ranks lane and lane+32, independent of its EXEC mask.
	emit(OpCopyObject, {u32, 312, 282});
	emit(OpCopyObject, {u32, 313, 284});
	copy(1823, 5524);
	// %981 is zero outside physical lanes 0..7. %982 is zero in every lane.
	const auto vote = value(OpGroupNonUniformBallot, 324, {scope, truth});
	// The guest scans each 16-lane row at distances 1,2,4,8. An inactive
	// predecessor contributes zero, even if earlier active lanes preceded it.
	const auto lane = value(OpLoad, u32, {7});
	const auto row = value(OpBitwiseAnd, u32, {lane, fifteen});
	uint32_t sum = 981;
	for (uint32_t distance : {175u, 14u, 241u, 106u}) { // 1, 2, 4, 8
		const auto left = value(OpISub, u32, {lane, distance});
		const auto index = value(OpBitwiseAnd, u32, {left, thirty_one});
		const auto active = value(OpGroupNonUniformBallotBitExtract, boolean, {scope, vote, index});
		const auto fits = value(OpUGreaterThanEqual, boolean, {row, distance});
		const auto take = value(OpLogicalAnd, boolean, {fits, active});
		const auto source = value(OpSelect, u32, {take, index, lane});
		const auto neighbor = value(OpGroupNonUniformShuffle, u32, {scope, sum, source});
		const auto term = value(OpSelect, u32, {take, neighbor, zero});
		sum = value(OpIAdd, u32, {sum, term});
	}
	// The second row starts at zero. It takes row zero's last sum only
	// when physical lane 15 participates. Guest lanes 32..63 then take
	// physical lane 31 exactly as in the original (same undefined source if inactive).
	const auto has15 = value(OpGroupNonUniformBallotBitExtract, boolean, {scope, vote, fifteen});
	const auto source15 = value(OpSelect, u32, {has15, fifteen, lane});
	const auto last = value(OpGroupNonUniformShuffle, u32, {scope, sum, source15});
	const auto carry = value(OpSelect, u32, {has15, last, zero});
	const auto row1 = value(OpUGreaterThanEqual, boolean, {lane, sixteen});
	emit(OpSelect, {u32, 1506, row1, carry, sum});
	emit(OpGroupNonUniformShuffle, {u32, 1507, scope, 1506, thirty_one});
	copy(8249, 12913);
	emit(OpCopyObject, {u32, 2301, 2269});
	emit(OpCopyObject, {u32, 2302, 2271});
	copy(12923, src.size());
	out[3] = next;
	ShaderRecompiler::Spirv::ForwardMaskedSelects(out, 0);
	return out;
}

inline vk::ShaderModule Compile(std::span<const uint32_t> src, const GraphicContext &graphics) {
	static const bool enabled = [] {
		const char *v = std::getenv("KYTY_VISIBILITY_MESH32");
		return v && std::string_view(v) == "1";
	}();
	static const bool gather_view = [] {
		const char* v = std::getenv("KYTY_MESH_VIEW_GATHER");
		return v && std::string_view(v) == "1";
	}();
	static const bool byte_updates = [] {
		const char* v = std::getenv("KYTY_MESH_BYTE_UPDATES");
		return v && std::string_view(v) == "1";
	}();
	if ((enabled || gather_view || byte_updates) && graphics.subgroup_size == 32 && graphics.min_subgroup_size == 32 &&
	    graphics.max_subgroup_size == 32 && Matches(src)) {
		if (byte_updates && !enabled && !gather_view) {
			const auto words = MeshByteUpdates::Specialize(src);
			const auto module = CompileSPV(words, graphics.device);
			std::fprintf(stderr, "[mesh-byte-updates] 1093628ba25175e6 mesh source=66beb4e285a6057891f5ac614cd6bb7a "
			                     "words=%zu->%zu\n", src.size(), words.size());
			return module;
		}
		if (!enabled) {
			const auto words = MeshViewGather::Specialize(src);
			const auto module = CompileSPV(words, graphics.device);
			std::fprintf(stderr, "[mesh-view-gather] 1093628ba25175e6 source=66beb4e285a6057891f5ac614cd6bb7a "
			                     "words=%zu->%zu\n", src.size(), words.size());
			return module;
		}
		const auto words = Specialize(src);
		const auto module = CompileSPV(words, graphics.device);
		std::fprintf(stderr,
		             "[visibility-mesh32] mesh xxh3_128=66beb4e285a6057891f5ac614cd6bb7a words=%zu->%zu\n",
		             src.size(), words.size());
		return module;
	}
	return CompileSPV(src, graphics.device);
}

} // namespace Libs::Graphics::VisibilityMesh

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
