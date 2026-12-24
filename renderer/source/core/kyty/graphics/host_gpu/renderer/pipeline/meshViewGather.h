#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>
#include <spirv/unified1/spirv.hpp>

namespace Libs::Graphics::MeshViewGather {

// Caller pins the MeshEXT binary digest and a fixed 32-invocation subgroup.
inline std::vector<uint32_t> Specialize(std::span<const uint32_t> src) {
	using namespace spv;
	constexpr uint32_t u32 = 1, boolean = 31, v4u = 324, scope = 227;
	constexpr uint32_t zero = 105, one = 175, two = 14, three = 227, four = 241;
	constexpr uint32_t matrix = 17047, between = 17815, viewport = 17915, after = 18299;
	std::vector<uint32_t> out;
	out.reserve(src.size() + 500);
	uint32_t next = src[3];
	auto copy = [&](uint32_t begin, uint32_t end) {
		out.insert(out.end(), src.begin() + begin, src.begin() + end);
	};
	auto emit = [&](Op op, std::initializer_list<uint32_t> args) {
		out.push_back((uint32_t(args.size() + 1) << 16) | op);
		out.insert(out.end(), args.begin(), args.end());
	};
	auto value = [&](Op op, uint32_t type, std::initializer_list<uint32_t> args) {
		const uint32_t id = next++;
		out.push_back((uint32_t(args.size() + 3) << 16) | op);
		out.push_back(type);
		out.push_back(id);
		out.insert(out.end(), args.begin(), args.end());
		return id;
	};
	copy(0, 850); // End of module declarations
	const auto lane21 = value(OpConstant, u32, {21});
	const auto lane22 = value(OpConstant, u32, {22});
	copy(850, matrix);

	// Compare effective word bases. BroadcastFirst remains defined even when
	// lane zero is absent. The full ballot requires all 32 contributors.
	const auto view = value(OpShiftRightLogical, u32, {2470, two});
	const auto adjustment = value(OpShiftRightLogical, u32, {131, two});
	const auto base = value(OpIAdd, u32, {view, adjustment});
	const auto first = value(OpGroupNonUniformBroadcastFirst, u32, {scope, base});
	const auto same = value(OpIEqual, boolean, {base, first});
	// Only share defined, in-range reads. Each shifted term is <= 0x3fffffff,
	// so adding the largest component cannot wrap a 32-bit unsigned index.
	const auto desc = value(OpAccessChain, 351, {45, 347}); // descriptor array element 5
	const auto length = value(OpArrayLength, u32, {desc, 0});
	const auto last = value(OpIAdd, u32, {base, 3377}); // highest component is 171
	const auto fits = value(OpULessThan, boolean, {last, length});
	const auto eligible = value(OpLogicalAnd, boolean, {same, fits});
	const auto vote = value(OpGroupNonUniformBallot, v4u, {scope, eligible});
	const auto mask = value(OpCompositeExtract, u32, {vote, 0});
	const auto full = value(OpIEqual, boolean, {mask, 288}); // UINT32_MAX
	const auto fast = next++, scalar = next++, merge = next++;
	emit(OpSelectionMerge, {merge, SelectionControlMaskNone});
	emit(OpBranchConditional, {full, fast, scalar});
	emit(OpLabel, {fast});
	const auto lane = value(OpLoad, u32, {7}); // SubgroupLocalInvocationId
	const auto lower = value(OpULessThan, boolean, {lane, 115}); // 16
	const auto matrix_word = value(OpIAdd, u32, {3166, lane}); // 48..63 when lower
	const auto column = value(OpBitwiseAnd, u32, {lane, three});
	const auto group_bit = value(OpBitwiseAnd, u32, {lane, four});
	const auto group_offset = value(OpShiftLeftLogical, u32, {group_bit, one});
	const auto component = value(OpIAdd, u32, {column, group_offset});
	const auto viewport_word = value(OpIAdd, u32, {3387, component}); // 160..163 or 168..171
	const auto offset = value(OpSelect, u32, {lower, matrix_word, viewport_word});
	const auto index = value(OpIAdd, u32, {base, offset});
	const auto clamped = value(OpExtInst, u32, {170, 38, index, 356}); // original GLSL UMin
	const auto ptr = value(OpAccessChain, 358, {desc, zero, clamped});
	const auto word = value(OpLoad, u32, {ptr, MemoryAccessMaskNone});

	// Scalar program order is 48..63, 168..171, 160..163. Lanes 24..31
	// duplicate viewport addresses. No wide read extends the descriptor range.
	const std::array<uint32_t, 24> sources {zero, one, two, three, four, 347, 54, 101, 106, 42, 108, 112,
	                                        117, 122, 128, 132, 608, lane21, lane22, 2405, 115, 139, 145, 2360};
	std::array<uint32_t, 24> gathered{}, fallback{}, original{};
	for (size_t i = 0; i < sources.size(); ++i) {
		gathered[i] = value(OpGroupNonUniformBroadcast, u32, {scope, word, sources[i]});
	}
	emit(OpBranch, {merge});
	emit(OpLabel, {scalar});
	for (uint32_t i = 0; i < sources.size(); ++i) {
		const auto start = i < 16 ? matrix + 48 * i : viewport + 48 * (i - 16);
		// Each 48-word sequence ends in a scalar load; rename just its result.
		copy(start, start + 45);
		original[i] = src[start + 45];
		fallback[i] = next++;
		out.push_back(fallback[i]);
		copy(start + 46, start + 48);
	}
	emit(OpBranch, {merge});
	emit(OpLabel, {merge});
	for (size_t i = 0; i < sources.size(); ++i) {
		emit(OpPhi, {u32, original[i], gathered[i], fast, fallback[i], scalar});
	}
	copy(between, viewport); // Independent bitcasts, FP and selects in original order.
	copy(after, 20857);
	// The split block now reaches %95 from the merge. Keep both incoming values.
	for (uint32_t pos = 20857; pos < 20969; pos += 7) {
		copy(pos, pos + 6);
		out.push_back(merge);
	}
	copy(20969, static_cast<uint32_t>(src.size()));
	out[3] = next;
	return out;
}

} // namespace Libs::Graphics::MeshViewGather

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
