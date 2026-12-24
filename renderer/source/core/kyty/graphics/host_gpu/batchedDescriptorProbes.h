#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

#include <spirv/unified1/spirv.hpp>
#include <xxhash.h>

namespace Libs::Graphics::BatchedDescriptorProbes {

// Eight consecutive indirect_resource_lookup calls in the ordinary 89af compute
// module. Each first probe reads only the flattened SRT upload for this dispatch.
// The collision loop, including its writes to private loop fuel, stays in order.
inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_BATCH_DESCRIPTOR_PROBES");
		return value && std::string_view(value) == "1";
	}();
	if (!enabled || src.size() != 14544 || src[45] != ((8u << 16) | spv::OpEntryPoint) ||
	    src[46] != spv::ExecutionModelGLCompute) return {};
	const auto digest = XXH3_128bits(src.data(), src.size_bytes());
	if (digest.high64 != 0x7a11a4b4ccaea4cfull || digest.low64 != 0xad71aec4b64a3dbcull) return {};

	constexpr uint32_t u32 = 1, boolean = 210, zero = 80, one = 33;
	constexpr uint32_t flat = 50, word_ptr = 397, multiplier = 2691, shift16 = 90;
	constexpr size_t function_type = 895, calls_begin = 6541, calls_end = 6605;
	constexpr size_t helper_entry = 14226, helper_selection = 14334;
	std::vector<uint32_t> out;
	out.reserve(src.size() + 1100);
	auto copy = [&](size_t first, size_t end) {
		out.insert(out.end(), src.begin() + first, src.begin() + end);
	};
	auto emit = [&](spv::Op op, std::initializer_list<uint32_t> args) {
		out.push_back((static_cast<uint32_t>(args.size() + 1) << 16) | op);
		out.insert(out.end(), args);
	};
	uint32_t next = src[3];
	auto binary = [&](spv::Op op, uint32_t type, uint32_t lhs, uint32_t rhs) {
		const auto id = next++;
		emit(op, {type, id, lhs, rhs});
		return id;
	};
	auto load_flat = [&](uint32_t index) {
		const auto address = next++, value = next++;
		emit(spv::OpAccessChain, {word_ptr, address, flat, zero, index});
		emit(spv::OpLoad, {u32, value, address});
		return value;
	};

	copy(0, function_type);
	emit(spv::OpTypeFunction, {2677, u32, u32, u32, u32, u32, u32, u32, boolean, u32});
	copy(function_type + (src[function_type] >> 16), calls_begin);
	struct Probe {
		uint32_t result, base, key, limit, fallback;
		uint32_t mask, slot, encoded_key, encoded_value, done, first, slow;
	};
	std::array<Probe, 8> probes{};
	for (size_t i = 0; i < probes.size(); ++i) {
		const auto* call = src.data() + calls_begin + 8 * i;
		auto& p = probes[i];
		p.result = call[2];
		p.base = call[4];
		p.key = call[5];
		p.limit = call[6];
		p.fallback = call[7];
		p.mask = load_flat(p.base);
	}
	for (auto& p : probes) {
		const auto mul = binary(spv::OpIMul, u32, p.key, multiplier);
		const auto hi = binary(spv::OpShiftRightLogical, u32, mul, shift16);
		const auto hash = binary(spv::OpBitwiseXor, u32, mul, hi);
		p.slot = binary(spv::OpBitwiseAnd, u32, hash, p.mask);
		const auto twice = binary(spv::OpShiftLeftLogical, u32, p.slot, one);
		const auto rel = binary(spv::OpIAdd, u32, twice, one);
		const auto index = binary(spv::OpIAdd, u32, p.base, rel);
		p.encoded_key = load_flat(index);
		p.encoded_value = load_flat(binary(spv::OpIAdd, u32, index, one));
	}
	std::array<uint32_t, 8> resolved{};
	for (size_t i = 0; i < probes.size(); ++i) {
		auto& p = probes[i];
		const auto empty = binary(spv::OpIEqual, boolean, p.encoded_value, zero);
		const auto matches = binary(spv::OpIEqual, boolean, p.encoded_key, p.key);
		resolved[i] = p.done = binary(spv::OpLogicalOr, boolean, empty, matches);
		const auto value = binary(spv::OpISub, u32, p.encoded_value, one);
		p.first = next++;
		// On collision this value is dead on both paths through the replacement.
		emit(spv::OpSelect, {u32, p.first, empty, p.fallback, value});
	}
	for (size_t count = resolved.size(); count > 1; count /= 2) {
		for (size_t i = 0; i < count / 2; ++i) {
			resolved[i] = binary(spv::OpLogicalAnd, boolean, resolved[2 * i], resolved[2 * i + 1]);
		}
	}
	const auto slow = next++, join = next++;
	emit(spv::OpSelectionMerge, {join, spv::SelectionControlMaskNone});
	emit(spv::OpBranchConditional, {resolved[0], join, slow});
	emit(spv::OpLabel, {slow});
	for (auto& p : probes) {
		p.slow = next++;
		emit(spv::OpFunctionCall, {u32, p.slow, 1260, p.base, p.key, p.limit, p.fallback,
		                           p.mask, p.slot, p.done, p.first});
	}
	emit(spv::OpBranch, {join});
	emit(spv::OpLabel, {join});
	for (const auto& p : probes) emit(spv::OpPhi, {u32, p.result, p.first, 64, p.slow, slow});

	// The old block 64 -> 65 edge now starts at join. Only predecessor labels
	// of the successor's phis change. Keep the original loop and its backedge.
	size_t pos = calls_end + 4; // OpBranch %65, OpLabel %65
	copy(calls_end, pos);
	while ((src[pos] & 0xffff) == spv::OpPhi) {
		const auto end = pos + (src[pos] >> 16);
		const auto start = out.size();
		copy(pos, end);
		for (size_t j = start + 4; j < out.size(); j += 2) {
			if (out[j] == 64) out[j] = join;
		}
		pos = end;
	}
	copy(pos, helper_entry);
	// Bind the four original SSA ids referenced by the untouched helper tail.
	emit(spv::OpFunctionParameter, {u32, 2690});     // mask
	emit(spv::OpFunctionParameter, {u32, 2695});     // first slot
	emit(spv::OpFunctionParameter, {boolean, 2708}); // done
	emit(spv::OpFunctionParameter, {u32, 2710});     // first result if done
	copy(helper_entry, helper_entry + 2);            // original entry label
	copy(helper_selection, src.size());
	out[3] = next;
	return out;
}

} // namespace Libs::Graphics::BatchedDescriptorProbes

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
