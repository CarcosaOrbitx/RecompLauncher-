#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

#include <spirv/unified1/spirv.hpp>
#include <spirv/unified1/GLSL.std.450.h>
#include <xxhash.h>

namespace Libs::Graphics::LocalVisibilityMask {

// Word offsets and SSA IDs below belong exclusively to the fingerprinted module.
inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src) {
	static const bool enabled = [] {
		const char* v = std::getenv("KYTY_LOCAL_VISIBILITY_MASK");
		return v && std::string_view(v) == "1";
	}();
	if (!enabled || src.size() != 1230 || src[55] != ((8u << 16) | spv::OpEntryPoint) ||
	    src[56] != spv::ExecutionModelFragment) return {};
	const auto digest = XXH3_128bits(src.data(), src.size_bytes());
	if (digest.high64 != 0x724346a993635891ull || digest.low64 != 0x7dd56ad02222f856ull) return {};

	using namespace spv;
	std::vector<uint32_t> out;
	out.reserve(src.size());
	auto copy = [&](size_t first, size_t end) {
		out.insert(out.end(), src.begin() + first, src.begin() + end);
	};
	auto emit = [&](Op op, std::initializer_list<uint32_t> args) {
		out.push_back((static_cast<uint32_t>(args.size() + 1) << 16) | op);
		out.insert(out.end(), args);
	};
	constexpr uint32_t uint_t = 1, bool_t = 50, zero = 36, input_uint = 227, width = 228;
	constexpr uint32_t gate_type = 229, gate = 230, pred = 231, entry = 232, wide = 233, done = 234;
	constexpr uint32_t group_size = 235, is_wide = 236, low_vote = 237, gated = 238;
	constexpr uint32_t candidate[] = {239, 240, 241, 242};
	copy(0, 55);
	out[3] = 243; // ID bound
	emit(OpEntryPoint, {ExecutionModelFragment, 18, src[58], 0, 5, 6, 10, width});
	copy(63, 96);
	emit(OpDecorate, {width, DecorationBuiltIn, BuiltInSubgroupSize});
	emit(OpDecorate, {width, DecorationFlat});
	copy(96, 247);
	emit(OpTypePointer, {input_uint, StorageClassInput, uint_t});
	emit(OpVariable, {input_uint, width, StorageClassInput});
	emit(OpTypeFunction, {gate_type, bool_t, bool_t});
	copy(247, 455); // entry, coordinate conversion and packed bounds comparisons
	emit(OpLogicalAnd, {bool_t, candidate[0], 78, 80});
	constexpr uint32_t lane[] = {81, 109, 139, 169};
	constexpr uint32_t merge[] = {29, 28, 27, 26};
	constexpr uint32_t first_load[] = {494, 641, 799, 957};
	constexpr uint32_t vertex0[] = {90, 117, 147, 177};
	constexpr uint32_t offset[] = {zero, 135, 165, 193}; // 0, 32, 64, 96
	constexpr uint32_t miss_or_index[] = {107, 137, 167};
	for (uint32_t i = 0; i < 4; ++i) {
		emit(OpFunctionCall, {bool_t, lane[i], gate, candidate[i]});
		emit(OpSelectionMerge, {merge[i], SelectionControlMaskNone});
		emit(OpBranchConditional, {lane[i], 22 + i, merge[i]});
		emit(OpLabel, {22 + i});
		// Each original vertex access/load/bitcast takes 14 words. Its trailing
		// six-word EXEC select always chooses the loaded value on this edge.
		for (uint32_t v = 0; v < 3; ++v) {
			const auto begin = first_load[i] + 20 * v;
			copy(begin, begin + 14);
		}
		const auto v = vertex0[i], mask = v + 12, lsb = v + 13, index = v + 14;
		emit(OpBitwiseAnd, {uint_t, v + 10, v, v + 4});
		emit(OpBitwiseAnd, {uint_t, mask, v + 10, v + 8});
		emit(OpExtInst, {uint_t, lsb, 48, GLSLstd450FindILsb, mask});
		if (i) emit(OpIAdd, {uint_t, index, offset[i], lsb});
		if (i < 3) {
			emit(OpIEqual, {bool_t, candidate[i + 1], mask, zero});
			// On a >64-wide group a zero lane can miss the next low-64 vote.
			emit(OpSelect, {uint_t, miss_or_index[i], candidate[i + 1], zero, i ? index : lsb});
		} else {
			emit(OpBranch, {26}); // final zero retains 96 + UINT_MAX == 95
		}
	}
	emit(OpLabel, {26});
	emit(OpPhi, {uint_t, 196, 167, 24, vertex0[3] + 14, 25});
	emit(OpBranch, {27});
	copy(1082, 1091); // label and index phi %198
	copy(1098, 1109); // branch, label and index phi %200
	copy(1116, 1152); // flat base and exact depth clamp/bitcast
	copy(1158, 1163); // wrapping base + index
	emit(OpCompositeConstruct, {214, 213, 211, 209});
	copy(1174, 1178); // packed uint64
	copy(1187, 1213); // original image coordinate, pointer, atomic UMax and memory barrier
	copy(1224, 1230); // branch to outer merge and return

	// On groups up to 64 this uniform size check returns the lane predicate.
	// On wider hardware a true lane above 63 may still be excluded by the
	// source's low-two-word ballot. Keep that test on the wide path only.
	emit(OpFunction, {bool_t, gate, FunctionControlMaskNone, gate_type});
	emit(OpFunctionParameter, {bool_t, pred});
	emit(OpLabel, {entry});
	emit(OpLoad, {uint_t, group_size, width});
	emit(OpUGreaterThan, {bool_t, is_wide, group_size, 165});
	emit(OpSelectionMerge, {done, SelectionControlMaskNone});
	emit(OpBranchConditional, {is_wide, wide, done});
	emit(OpLabel, {wide});
	emit(OpGroupNonUniformBallot, {83, 82, 7, pred});
	copy(465, 480); // extract words 0/1 and OR
	emit(OpINotEqual, {bool_t, low_vote, 86, zero});
	emit(OpLogicalAnd, {bool_t, gated, pred, low_vote});
	emit(OpBranch, {done});
	emit(OpLabel, {done});
	emit(OpPhi, {bool_t, 87, pred, entry, gated, wide});
	emit(OpReturnValue, {87});
	emit(OpFunctionEnd, {});
	return out;
}

inline void LogActivation(size_t words) {
	std::fprintf(stderr, "[local-visibility-mask] fragment xxh3_128=724346a9936358917dd56ad02222f856 words=1230->%zu\n", words);
}
} // namespace Libs::Graphics::LocalVisibilityMask

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
