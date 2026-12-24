#pragma once

#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

#include <spirv/unified1/spirv.hpp>
#include <xxhash.h>

namespace Libs::Graphics::PackedWaveExchange {

struct Target {
	uint32_t words, variable, array, shift;
	uint64_t guest, high, low;
};
// Only the compiler-private exchange array of these ordinary split-wave modules.
// Guest LDS, barriers, resource operations and both alternating banks stay distinct.
constexpr Target targets[] = {
    {24338, 4186, 4182, 6, 0xd984536eaa0976d1ull, 0x324c1297d615c8afull, 0x817e222f0c7776d0ull},
    {31004, 7944, 7940, 6, 0x70f0a44348dca9deull, 0x8eae96bde54ac50aull, 0xeb80a56d15cf6aa1ull},
    {28458, 5954, 5950, 6, 0x6b4ba26a836ed477ull, 0x0348dd5972fd13cfull, 0x1c9bf6d0be918896ull},
    {35720, 7546, 7542, 1, 0x93759d174ee02753ull, 0xc7dd5e6955e47c7dull, 0x6e6b71e82c534907ull},
};

inline const Target* Match(std::span<const uint32_t> src) {
	static const bool enabled = [] {
		const char* v = std::getenv("KYTY_PACK_WAVE_EXCHANGE");
		return v && std::string_view(v) == "1";
	}();
	if (enabled) {
		for (const auto& t : targets) {
			if (src.size() != t.words) continue;
			const auto digest = XXH3_128bits(src.data(), src.size_bytes());
			if (digest.high64 == t.high && digest.low64 == t.low) return &t;
		}
	}
	return nullptr;
}

inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src, const Target& t) {
	uint32_t u32 = 0, bool_type = 0, void_type = 0, word_ptr = 0;
	for (size_t i = 5; i < src.size(); i += src[i] >> 16) {
		const auto* w = src.data() + i;
		switch (w[0] & 0xffff) {
			case spv::OpTypeArray:
				if (w[1] == t.array) u32 = w[2];
				break;
			case spv::OpTypeBool: bool_type = w[1]; break;
			case spv::OpTypeVoid: void_type = w[1]; break;
			case spv::OpAccessChain:
				if (w[3] == t.variable) word_ptr = w[1];
				break;
		}
	}
	std::vector<uint32_t> out(src.begin(), src.begin() + 5);
	out.reserve(src.size() + 512);
	auto emit = [&](spv::Op op, std::initializer_list<uint32_t> args) {
		out.push_back((uint32_t(args.size() + 1) << 16) | op);
		out.insert(out.end(), args);
	};
	uint32_t next = src[3];
	const auto size = next++, shift = next++, zero = next++, mask = next++;
	const auto store_type = next++, store_function = next++;
	const bool ballots_only = t.shift == 6;
	for (size_t i = 5; i < src.size();) {
		const auto* w = src.data() + i;
		const auto n = w[0] >> 16, op = w[0] & 0xffff;
		if (op == spv::OpTypeArray && w[1] == t.array) {
			emit(spv::OpConstant, {u32, size, 1024u >> t.shift});
			emit(spv::OpConstant, {u32, shift, t.shift});
			if (ballots_only) {
				emit(spv::OpConstant, {u32, zero, 0});
				emit(spv::OpConstant, {u32, mask, 63});
				emit(spv::OpTypeFunction, {store_type, void_type, u32, u32});
			}
			emit(spv::OpTypeArray, {t.array, u32, size});
		} else if (op == spv::OpAccessChain && w[3] == t.variable) {
			const auto* use = w + n;
			if (ballots_only && (use[0] & 0xffff) == spv::OpStore) {
				emit(spv::OpFunctionCall, {void_type, next++, store_function, w[4], use[2]});
				i += use[0] >> 16;
			} else {
				const auto index = next++;
				emit(spv::OpShiftRightLogical, {u32, index, w[4], shift});
				emit(spv::OpAccessChain, {w[1], w[2], t.variable, index});
			}
		} else {
			out.insert(out.end(), w, w + n);
		}
		i += n;
	}
	if (ballots_only) {
		// A store can affect a later read iff its original word address is a multiple
		// of 64. Test the address itself, independent of the device's subgroup layout.
		const auto address = next++, value = next++, entry = next++, write = next++, merge = next++;
		const auto low_bits = next++, observed = next++, packed = next++, pointer = next++;
		emit(spv::OpFunction, {void_type, store_function, spv::FunctionControlInlineMask, store_type});
		emit(spv::OpFunctionParameter, {u32, address});
		emit(spv::OpFunctionParameter, {u32, value});
		emit(spv::OpLabel, {entry});
		emit(spv::OpBitwiseAnd, {u32, low_bits, address, mask});
		emit(spv::OpIEqual, {bool_type, observed, low_bits, zero});
		emit(spv::OpSelectionMerge, {merge, spv::SelectionControlMaskNone});
		emit(spv::OpBranchConditional, {observed, write, merge});
		emit(spv::OpLabel, {write});
		emit(spv::OpShiftRightLogical, {u32, packed, address, shift});
		emit(spv::OpAccessChain, {word_ptr, pointer, t.variable, packed});
		emit(spv::OpStore, {pointer, value});
		emit(spv::OpBranch, {merge});
		emit(spv::OpLabel, {merge});
		emit(spv::OpReturn, {});
		emit(spv::OpFunctionEnd, {});
	}
	out[3] = next;
	return out;
}

} // namespace Libs::Graphics::PackedWaveExchange

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
