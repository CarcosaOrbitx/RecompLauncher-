#pragma once

#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>
#include <spirv/unified1/spirv.hpp>

namespace Libs::Graphics::MeshByteUpdates {

// Caller checks the complete 1093628b mesh digest and fixed 32-lane subgroups.
// Replace only the forward map at bytes 324 + guest vertex. The two inverse-map
// CAS loops at 68 + compacted rank and all readers remain byte-for-byte intact.
inline std::vector<uint32_t> Specialize(std::span<const uint32_t> src) {
	using namespace spv;
	constexpr uint32_t u32 = 1, boolean = 31, nothing = 99, pair = 255, ballot = 324;
	constexpr uint32_t zero = 105, one = 175, two = 14, three = 227, all = 288;
	constexpr uint32_t byte = 532, limit = 329, acquire_release_lds = 346, work_ptr = 338;
	constexpr uint32_t workgroup = two, subgroup = three;
	std::vector<uint32_t> out;
	out.reserve(src.size() + 256);
	uint32_t next = src[3];
	auto emit = [&](Op op, std::initializer_list<uint32_t> args) {
		out.push_back((uint32_t(args.size() + 1) << 16) | op);
		out.insert(out.end(), args);
	};
	auto value = [&](Op op, uint32_t type, std::initializer_list<uint32_t> args) {
		const uint32_t id = next++;
		out.push_back((uint32_t(args.size() + 3) << 16) | op);
		out.push_back(type);
		out.push_back(id);
		out.insert(out.end(), args);
		return id;
	};
	auto copy = [&](size_t start, size_t end) { out.insert(out.end(), src.begin()+start, src.begin()+end); };
	auto label = [&](uint32_t id) { emit(OpLabel, {id}); };
	auto branch = [&](uint32_t target) { emit(OpBranch, {target}); };
	auto select = [&](uint32_t pred, uint32_t yes, uint32_t no, uint32_t merge) {
		emit(OpSelectionMerge, {merge, SelectionControlMaskNone});
		emit(OpBranchConditional, {pred, yes, no});
	};
	const auto quartet_starts = next++, write_type = next++, update_type = next++, write = next++, update = next++;
	copy(0, 850);  // before first function
	emit(OpConstant, {u32, quartet_starts, 0x11111111u});
	emit(OpTypeFunction, {write_type, nothing, u32, u32, u32});
	emit(OpTypeFunction, {update_type, nothing, u32, u32, boolean, u32});
	copy(850, 9105);
	for (unsigned half = 0; half < 2; ++half) {
		const auto addr = value(OpIAdd, u32, {316 + half, 1659}); // constant 324
		value(OpFunctionCall, nothing, {update, addr, 1655 + half, 1609 + half, 282});
	}
	branch(1683);
	copy(9377, src.size());  // original second outer merge

	// Commit a masked update to one aligned u32. Full coverage needs no read or retry.
	emit(OpFunction, {nothing, write, FunctionControlInlineMask, write_type});
	const auto word = value(OpFunctionParameter, u32, {});
	const auto bits = value(OpFunctionParameter, u32, {});
	const auto mask = value(OpFunctionParameter, u32, {});
	label(next++);
	const auto ptr = value(OpAccessChain, work_ptr, {332, word});
	const auto full = value(OpIEqual, boolean, {mask, all});
	const auto exchange = next++, partial = next++, loop = next++, retry = next++, done = next++, ret = next++;
	select(full, exchange, partial, ret);
	label(exchange);
	value(OpAtomicExchange, u32, {ptr, workgroup, zero, bits});
	branch(ret);
	label(partial);
	const auto initial = value(OpAtomicLoad, u32, {ptr, workgroup, zero});
	const auto keep = value(OpNot, u32, {mask});
	branch(loop);
	label(loop);
	const auto prior = next++, observed = next++;
	emit(OpPhi, {u32, prior, initial, partial, observed, retry});
	const auto unaffected = value(OpBitwiseAnd, u32, {prior, keep});
	const auto replacement = value(OpBitwiseOr, u32, {unaffected, bits});
	emit(OpAtomicCompareExchange, {u32, observed, ptr, workgroup, zero, zero, replacement, prior});
	const auto won = value(OpIEqual, boolean, {prior, observed});
	emit(OpLoopMerge, {done, retry, LoopControlMaskNone});
	emit(OpBranchConditional, {won, done, retry});
	label(retry); branch(loop);
	label(done); branch(ret);
	label(ret); emit(OpReturn, {}); emit(OpFunctionEnd, {});

	emit(OpFunction, {nothing, update, FunctionControlInlineMask, update_type});
	const auto address = value(OpFunctionParameter, u32, {});
	const auto input = value(OpFunctionParameter, u32, {});
	const auto enabled = value(OpFunctionParameter, boolean, {});
	const auto lane = value(OpFunctionParameter, u32, {});
	label(next++);
	const auto index = value(OpShiftRightLogical, u32, {address, two});
	const auto in_bounds = value(OpULessThan, boolean, {index, limit});
	const auto take = value(OpLogicalAnd, boolean, {enabled, in_bounds});
	const auto offset = value(OpBitwiseAnd, u32, {address, three});
	const auto shift = value(OpShiftLeftLogical, u32, {offset, three});
	const auto single_mask = value(OpShiftLeftLogical, u32, {byte, shift});
	const auto low = value(OpBitwiseAnd, u32, {input, byte});
	const auto single_bits = value(OpShiftLeftLogical, u32, {low, shift});
	const auto base = value(OpISub, u32, {address, lane});
	const auto first = value(OpGroupNonUniformBroadcastFirst, u32, {subgroup, base});
	const auto same = value(OpIEqual, boolean, {base, first});
	const auto align = value(OpBitwiseAnd, u32, {base, three});
	const auto aligned = value(OpIEqual, boolean, {align, zero});
	const auto suitable = value(OpLogicalAnd, boolean, {same, aligned});
	auto votes = [&](uint32_t pred) {
		const auto v = value(OpGroupNonUniformBallot, ballot, {subgroup, pred});
		return value(OpCompositeExtract, u32, {v, 0});
	};
	const auto agree = value(OpIEqual, boolean, {votes(suitable), all});
	const auto writers = votes(take);
	const auto pairs = value(OpBitwiseOr, u32, {writers, value(OpShiftRightLogical, u32, {writers, one})});
	const auto fours = value(OpBitwiseOr, u32, {pairs, value(OpShiftRightLogical, u32, {pairs, two})});
	const auto occupied = value(OpBitwiseAnd, u32, {fours, quartet_starts});
	const auto collisions = value(OpUGreaterThan, boolean,
	                              {value(OpBitCount, u32, {writers}), value(OpBitCount, u32, {occupied})});
	const auto cooperate = value(OpLogicalAnd, boolean, {agree, collisions});
	const auto fast = next++, slow = next++, joined = next++;
	select(cooperate, fast, slow, joined);
	label(fast);
	const auto part_bits = value(OpSelect, u32, {take, single_bits, zero});
	const auto part_mask = value(OpSelect, u32, {take, single_mask, zero});
	auto packed = value(OpCompositeConstruct, pair, {part_bits, part_mask});
	for (uint32_t distance : {one, two}) {
		const auto peer = value(OpBitwiseXor, u32, {lane, distance});
		const auto other = value(OpGroupNonUniformShuffle, pair, {subgroup, packed, peer});
		packed = value(OpBitwiseOr, pair, {packed, other});
	}
	const auto combined_bits = value(OpCompositeExtract, u32, {packed, 0});
	const auto combined_mask = value(OpCompositeExtract, u32, {packed, 1});
	const auto leader = value(OpIEqual, boolean, {offset, zero});
	const auto any = value(OpINotEqual, boolean, {combined_mask, zero});
	const auto commit = value(OpLogicalAnd, boolean, {leader, any});
	const auto send = next++, sync = next++;
	// Make each contributor's preceding LDS operations visible to the elected
	// writer. A shuffle communicates register values only.
	emit(OpControlBarrier, {subgroup, workgroup, acquire_release_lds});
	select(commit, send, sync, sync);
	label(send); value(OpFunctionCall, nothing, {write, index, combined_bits, combined_mask}); branch(sync);
	label(sync);
	// All 32 lanes voted suitable. Publish the elected lane's RMW before any of
	// its peers performs a later operation, even when some guest predicates were off.
	emit(OpControlBarrier, {subgroup, workgroup, acquire_release_lds});
	branch(joined);
	label(slow);
	const auto scalar = next++, slow_done = next++;
	select(take, scalar, slow_done, slow_done);
	label(scalar); value(OpFunctionCall, nothing, {write, index, single_bits, single_mask}); branch(slow_done);
	label(slow_done); branch(joined);
	label(joined);
	const auto fence = next++, end = next++;
	select(take, fence, end, end);
	label(fence); emit(OpMemoryBarrier, {workgroup, acquire_release_lds}); branch(end);
	label(end); emit(OpReturn, {}); emit(OpFunctionEnd, {});
	out[3] = next;
	return out;
}

} // namespace Libs::Graphics::MeshByteUpdates

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
