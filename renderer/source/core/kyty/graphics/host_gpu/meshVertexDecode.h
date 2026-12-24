#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>

#include <spirv/unified1/spirv.hpp>
#include <xxhash.h>

namespace Libs::Graphics::MeshVertexDecode {

inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_MESH_VERTEX_DECODE");
		return value && std::string_view(value) == "1";
	}();
	if (!enabled || src.size() != 21578 || src[53] != spv::ExecutionModelMeshEXT) return {};
	const auto digest = XXH3_128bits(src.data(), src.size_bytes());
	if (digest.high64 != 0x66beb4e285a60578ull || digest.low64 != 0x91f5ac614cd6bb7aull) return {};

	// Exact mesh 1093628ba25175e6. Between the entry phi and the branch to
	// %95, there are only straight-line typed definitions. The 16 exit phis
	// alternate low/high guest vertex attributes. Each half's disabled values
	// already dominate the block. check.py verifies uniform and mixed masks.
	constexpr uint32_t first = 14119, branch = 20853, first_phi = 20857;
	constexpr std::array<uint32_t, 2> enabled_half {2350, 2351};
	std::vector<uint32_t> active(src[3]);
	std::iota(active.begin(), active.end(), 0u);
	auto inactive = active;
	std::vector<uint8_t> used_by(src[3]);
	struct Instruction {
		uint32_t start, end, operands_begin, operands_end;
	};
	std::vector<Instruction> body;
	body.reserve(1385);
	for (auto pos = first; pos < branch;) {
		const uint32_t end = pos + (src[pos] >> 16);
		const auto op = static_cast<spv::Op>(src[pos] & 0xffff);
		const uint32_t id = src[pos + 2];
		if (op == spv::OpSelect && (src[pos + 3] == enabled_half[0] || src[pos + 3] == enabled_half[1])) {
			active[id] = active[src[pos + 4]];
			inactive[id] = inactive[src[pos + 5]];
		}
		// Leave GLSL instruction numbers, composite indices and memory flags literal.
		const auto begin_ids = pos + (op == spv::OpExtInst ? 5 : 3);
		const auto end_ids = (op == spv::OpCompositeExtract || op == spv::OpLoad) ? pos + 4 : end;
		body.push_back({pos, end, begin_ids, end_ids});
		pos = end;
	}

	std::array<uint32_t, 16> outputs;
	for (uint32_t i = 0; i < outputs.size(); ++i) {
		outputs[i] = src[first_phi + 7 * i + 5];
		used_by[active[outputs[i]]] |= 1u << (i % 2);
	}
	for (auto it = body.rbegin(); it != body.rend(); ++it) {
		const auto mask = used_by[src[it->start + 2]];
		for (auto j = it->operands_begin; j < it->operands_end; ++j) used_by[active[src[j]]] |= mask;
	}

	std::vector<uint32_t> out;
	out.reserve(src.size());
	auto copy = [&](uint32_t begin, uint32_t end) {
		out.insert(out.end(), src.begin() + begin, src.begin() + end);
	};
	auto emit = [&](spv::Op op, std::initializer_list<uint32_t> args) {
		out.push_back((static_cast<uint32_t>(args.size() + 1) << 16) | op);
		out.insert(out.end(), args.begin(), args.end());
	};
	auto emit_slice = [&](uint8_t mask) {
		for (const auto& ins: body) {
			if (used_by[src[ins.start + 2]] != mask) continue;
			copy(ins.start, ins.operands_begin);
			for (auto j = ins.operands_begin; j < ins.operands_end; ++j) out.push_back(active[src[j]]);
			copy(ins.operands_end, ins.end);
		}
	};

	copy(0, first);
	emit_slice(3); // Includes all 36 original metadata reads, once and in original order.
	uint32_t next = src[3], predecessor = 2502;
	std::array<uint32_t, 16> merged;
	for (uint32_t half = 0; half < enabled_half.size(); ++half) {
		// Do not introduce a divergent branch before the ballot after %95.
		// Reduce counts every word of the ballot at any supported subgroup width.
		const uint32_t ballot = next++, count = next++, any = next++;
		emit(spv::OpGroupNonUniformBallot, {324, ballot, 227, enabled_half[half]});
		emit(spv::OpGroupNonUniformBallotBitCount, {1, count, 227, spv::GroupOperationReduce, ballot});
		emit(spv::OpINotEqual, {31, any, count, 105});
		const uint32_t taken = next++, merge = next++;
		emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
		emit(spv::OpBranchConditional, {any, taken, merge});
		emit(spv::OpLabel, {taken});
		emit_slice(1u << half);
		// The subgroup may have entered on behalf of another invocation.
		std::array<uint32_t, 8> selected;
		for (uint32_t i = half; i < outputs.size(); i += 2) {
			selected[i / 2] = next++;
			emit(spv::OpSelect, {1, selected[i / 2], enabled_half[half], active[outputs[i]], inactive[outputs[i]]});
		}
		emit(spv::OpBranch, {merge});
		emit(spv::OpLabel, {merge});
		for (uint32_t i = half; i < outputs.size(); i += 2) {
			merged[i] = next++;
			emit(spv::OpPhi, {1, merged[i], selected[i / 2], taken, inactive[outputs[i]], predecessor});
		}
		predecessor = merge;
	}
	copy(branch, first_phi);
	for (uint32_t i = 0; i < outputs.size(); ++i) {
		const auto phi = first_phi + i * 7;
		copy(phi, phi + 5); // Keep type, result ID, and the incoming edge from %93.
		out.push_back(merged[i]);
		out.push_back(predecessor);
	}
	copy(first_phi + 7 * outputs.size(), static_cast<uint32_t>(src.size()));
	out[3] = next;
	return out;
}

} // namespace Libs::Graphics::MeshVertexDecode

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
