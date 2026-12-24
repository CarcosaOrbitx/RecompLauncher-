#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

#include <spirv/unified1/spirv.hpp>
#include <xxhash.h>

namespace Libs::Graphics::TableCompareExchange {

inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TABLE_COMPARE_EXCHANGE");
		return value && std::string_view(value) == "1";
	}();
	if (!enabled || src.size() != 1786 || src[36] != ((8u << 16) | spv::OpEntryPoint) ||
	    src[37] != spv::ExecutionModelGLCompute) return {};
	const auto digest = XXH3_128bits(src.data(), src.size_bytes());
	if (digest.high64 != 0x5388d0ee9fd3d469ull || digest.low64 != 0x56c4d7b9d08aa650ull) return {};

	// Exact table variant of 3166f91fc3aaffe7. Each invocation owns two
	// distinct elements of the 512-word workgroup array, both before the loop
	// and at its back edge. Carry the values last written to those elements.
	std::vector<uint32_t> out;
	out.reserve(src.size() + 180);
	uint32_t next = src[3];
	auto copy = [&](std::size_t first, std::size_t end) {
		out.insert(out.end(), src.begin() + first, src.begin() + end);
	};
	auto emit = [&](spv::Op op, std::initializer_list<uint32_t> args) {
		out.push_back((static_cast<uint32_t>(1 + args.size()) << 16) | op);
		out.insert(out.end(), args.begin(), args.end());
	};
	auto binary = [&](spv::Op op, uint32_t type, uint32_t a, uint32_t b) {
		const uint32_t id = next++;
		emit(op, {type, id, a, b});
		return id;
	};

	constexpr uint32_t word = 1, boolean = 102, zero = 24, one = 29, stride = 185;
	const uint32_t own0 = next++, own1 = next++, result0 = next++, result1 = next++;
	const uint32_t fast = next++, original = next++, merge = next++;
	copy(0, 1023); // existing loop-header phis
	emit(spv::OpPhi, {word, own0, 127, 175, result0, 266});
	emit(spv::OpPhi, {word, own1, 144, 175, result1, 266});
	copy(1023, 1114); // original fuel check, ballot, exit test and body label
	copy(1184, 1188); // original pre-read barrier, moved across pure integer arithmetic

	// Both guest strides originate at %169 and are shifted identically.
	// A single low bit makes (index | stride, index & ~stride) exactly
	// (self, partner) in some order. Zero also yields self on both sides.
	const auto previous = binary(spv::OpISub, word, stride, one);
	const auto bits     = binary(spv::OpBitwiseAnd, word, stride, previous);
	const auto one_bit  = binary(spv::OpIEqual, boolean, bits, zero);
	const auto in_range = binary(spv::OpULessThan, boolean, stride, 82); // constant 512
	const auto use_pair = binary(spv::OpLogicalAnd, boolean, one_bit, in_range);
	emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
	emit(spv::OpBranchConditional, {use_pair, fast, original});
	emit(spv::OpLabel, {fast});
	auto exchange = [&](uint32_t index, uint32_t descending, uint32_t own) {
		const auto other_index = binary(spv::OpBitwiseXor, word, index, stride);
		const auto ptr         = binary(spv::OpAccessChain, 154, 148, other_index);
		const auto other       = next++;
		emit(spv::OpLoad, {word, other, ptr});
		const auto bit       = binary(spv::OpBitwiseAnd, word, index, stride);
		const auto upper     = binary(spv::OpINotEqual, boolean, bit, zero);
		const auto want_max  = binary(spv::OpLogicalNotEqual, boolean, descending, upper);
		const auto less      = binary(spv::OpULessThan, boolean, own, other);
		const auto use_other = binary(spv::OpLogicalEqual, boolean, want_max, less);
		const auto value     = next++;
		emit(spv::OpSelect, {word, value, use_other, other, own});
		return value;
	};
	const auto value0 = exchange(83, 183, own0);
	const auto value1 = exchange(89, 184, own1);
	emit(spv::OpBranch, {merge});
	emit(spv::OpLabel, {original});
	copy(1114, 1184);
	copy(1188, 1434); // original bounds-checked gathers for every other stride
	emit(spv::OpBranch, {merge});
	emit(spv::OpLabel, {merge});
	emit(spv::OpPhi, {word, result0, value0, fast, 249, original});
	emit(spv::OpPhi, {word, result1, value1, fast, 255, original});
	copy(1434, 1478);
	out.push_back(result0); // shared[index0] = selected value
	copy(1479, 1514);
	out.push_back(result1); // shared[index1] = selected value
	copy(1515, src.size());
	out[3] = next;
	return out;
}

} // namespace Libs::Graphics::TableCompareExchange

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
