#pragma once

// Portable build. Optional replacement modules can be supplied from a local directory.

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::NativeCompute {






















// 17d4: the writer's "anyform" build (native-17d4\anyform), whose five adds stay behind subgroupAny so the driver
// cannot contract them with a product; the default build differed by 1-8 ulp in one dispatch for that reason.



// Targets that are recognised but have no embedded module yet: their switch takes a directory only.
inline constexpr uint32_t kNotEmbedded[] = {0u};

struct Target {
	const char*               label;    // guest shader hash and translation variant
	uint64_t                  guest;    // guest shader hash
	const char*               env;      // switch
	const char*               file;     // file name inside a directory given by the switch
	size_t                    words;    // translated module size
	uint64_t                  high;     // XXH3-128 of the translated module
	uint64_t                  low;
	uint32_t                  local[3]; // LocalSize the native module must declare
	std::span<const uint32_t> embedded; // a single placeholder word until a module is embedded
	bool                      on;       // default when the switch is unset
};

// 0xd984536eaa0976d1: Nanite software rasteriser, six indirect dispatches a frame (a check period that is a
// multiple of 2 or 3 never samples some of them; 31 samples all six).
// 0x93759d174ee02753: velocity, depth, stencil and shading mask from the visibility buffer, one dispatch a frame.
// 0xcdc541e2a89aed1d: hierarchy node and cluster culling off a shared queue, one dispatch a frame. The native module
// is generated from the translation (one statement per instruction) with the wave emulation removed where a lane's
// own predicate gives the same result; it does nothing on a driver whose subgroups have more than 32 lanes.
// 0x89afd9e77dc00730: local irradiance volumes, half-width checkerboard, 8x8 groups. Variant 0 resolves its
// descriptors through the hashed SRT table (binding 55); variant 1 has them resolved at translation.
inline constexpr Target kTargets[] = {
    {"89afd9e77dc00730_0", 0x89afd9e77dc00730ull, "KYTY_NATIVE_COMPUTE_89AF", "irrvol_v0.spv", 14544, 0x7a11a4b4ccaea4cfull,
     0xad71aec4b64a3dbcull, {8, 8, 1}, kNotEmbedded, false},
    {"89afd9e77dc00730_1", 0x89afd9e77dc00730ull, "KYTY_NATIVE_COMPUTE_89AF", "irrvol_v1.spv", 13509, 0x4a98401f5b387486ull,
     0xaa6cda997b2b6fafull, {8, 8, 1}, kNotEmbedded, false},
    {"93759d174ee02753_0", 0x93759d174ee02753ull, "KYTY_NATIVE_COMPUTE_9375", "native.spv", 35720, 0xc7dd5e6955e47c7dull,
     0x6e6b71e82c534907ull, {64, 1, 1}, kNotEmbedded, false},
    {"22aa4db9cf0e1e05_0", 0x22aa4db9cf0e1e05ull, "KYTY_NATIVE_COMPUTE_22AA", "native.spv", 17068, 0xa2cec58201bc8dc7ull,
     0x1f57b217884d40b0ull, {64, 1, 1}, kNotEmbedded, false},
    {"d984536eaa0976d1_0", 0xd984536eaa0976d1ull, "KYTY_NATIVE_COMPUTE_D984", "native.spv", 24338, 0x324c1297d615c8afull,
     0x817e222f0c7776d0ull, {64, 1, 1}, kNotEmbedded, false},
    {"cdc541e2a89aed1d_0", 0xcdc541e2a89aed1dull, "KYTY_NATIVE_COMPUTE_CDC5", "native.spv", 84755, 0x4acef930cb218dc0ull,
     0xd211ff7a5a6a32b8ull, {64, 1, 1}, kNotEmbedded, false},
    {"b8af77dbd2ef9ce5_0", 0xb8af77dbd2ef9ce5ull, "KYTY_NATIVE_COMPUTE_B8AF", "native.spv", 68960, 0x5cea91f617df5931ull,
     0xc1f545edd6efedf1ull, {64, 1, 1}, kNotEmbedded, false},
    {"2b1646b5850813e4_0", 0x2b1646b5850813e4ull, "KYTY_NATIVE_COMPUTE_2B16", "native.spv", 71778, 0x09e5d5caf5258268ull,
     0x84d37420e8cd6c52ull, {8, 8, 1}, kNotEmbedded, false},
    {"8ed900b9f909b38e_0", 0x8ed900b9f909b38eull, "KYTY_NATIVE_COMPUTE_8ED9", "native.spv", 43251, 0xa6c314f3afdfa189ull,
     0x785941dd7dad9602ull, {32, 1, 1}, kNotEmbedded, false},
    {"5c7dc15b4d0d2e0f_0", 0x5c7dc15b4d0d2e0full, "KYTY_NATIVE_COMPUTE_5C7D", "native.spv", 29776, 0x3c93e072a4d0dffcull,
     0x8ba21cedf2bcb1deull, {8, 8, 1}, kNotEmbedded, false},
    {"d861485ec08ea59e_0", 0xd861485ec08ea59eull, "KYTY_NATIVE_COMPUTE_D861", "native.spv", 29742, 0x610c5801ce3e920aull,
     0x7f53c5ffb5c0bedeull, {8, 8, 1}, kNotEmbedded, false},
    {"d349248a7d14e90b_0", 0xd349248a7d14e90bull, "KYTY_NATIVE_COMPUTE_D349", "native.spv", 47284, 0xcae6363947a78417ull,
     0x40a1b713babfae14ull, {32, 1, 1}, kNotEmbedded, false},
    {"79258e6f6492a15a_0", 0x79258e6f6492a15aull, "KYTY_NATIVE_COMPUTE_7925", "native.spv", 31439, 0xc0dbd0eb382e90c8ull,
     0xe5663d9a8fdda303ull, {32, 1, 1}, kNotEmbedded, false},
    // Translated work in the frame's largest command buffer. 0247, 70f0 and 6b4b are exact in game (59, 110 and 110
    // checks, 0 dwords differ); 17d4 (anyform) 9 checks, 0 differ.
    {"02473d85af622ad3_0", 0x02473d85af622ad3ull, "KYTY_NATIVE_COMPUTE_0247", "native.spv", 17258, 0x9ecea6cd2b5f86a5ull,
     0x483ff74ed0b5f418ull, {32, 1, 1}, kNotEmbedded, false},
    {"70f0a44348dca9de_0", 0x70f0a44348dca9deull, "KYTY_NATIVE_COMPUTE_70F0", "native.spv", 31004, 0x8eae96bde54ac50aull,
     0xeb80a56d15cf6aa1ull, {64, 1, 1}, kNotEmbedded, false},
    {"17d41cab804ed485_0", 0x17d41cab804ed485ull, "KYTY_NATIVE_COMPUTE_17D4", "native.spv", 12738, 0xcd35430f90f8bba1ull,
     0x08fa976b7b50dfdcull, {64, 1, 1}, kNotEmbedded, false},
    {"6b4ba26a836ed477_0", 0x6b4ba26a836ed477ull, "KYTY_NATIVE_COMPUTE_6B4B", "native.spv", 28458, 0x0348dd5972fd13cfull,
     0x1c9bf6d0be918896ull, {64, 1, 1}, kNotEmbedded, false},
    // native-20261203\native-da86-r2 and native-e77d-r2. In game e77d is exact (0 of 7.4M dwords). da86's records are
    // appended through atomics: the same one-dword records in another order, counters equal, exactly like the
    // translation checked against itself (2.68M vs 2.66M dwords in another place, 0 left over as a multiset).
    {"da869f9de8f33148_0", 0xda869f9de8f33148ull, "KYTY_NATIVE_COMPUTE_DA86", "native.spv", 12758, 0x9ae4fdc8d4c557b0ull,
     0x54ed30e752c9e3afull, {64, 1, 1}, kNotEmbedded, false},
    {"e77d6586fff358d3_0", 0xe77d6586fff358d3ull, "KYTY_NATIVE_COMPUTE_E77D", "native.spv", 10688, 0xe605f218f0d5e0d0ull,
     0x09270958b452ba05ull, {64, 1, 1}, kNotEmbedded, false},
    // The largest translated compute with wave-64 emulation left at the kit's settings (3440x1440, 2026-12-07):
    // 0befdd0e 0.078 ms a frame (64x1x1, 8 barriers, 4 ballots), 8eb3c9d7 0.092 (4x4x4, 2 barriers, 12 ballots,
    // 5 loops, 1 atomic). 0bef (no ballots, 1 barrier, contraction pinned) runs at 74-79% of the translation in the
    // lab, 0 differences on single-writer texels; in game it differs from the translation exactly as much as the
    // translation differs from itself (texels written by several workgroups, store order: 0.037% vs 0.038% of
    // dwords), so it is embedded and on. 8eb3 (no ballots or shuffles, 2 barriers, contraction pinned; lab 0.17-0.69
    // of the translation's time) writes each 6x6x6 cell as (atomicAdd(counter, count) & 0xffffff) | count << 24, also
    // for empty cells, and the driver aggregates that atomic per warp: the base of an empty cell is the counter when
    // its warp got there, which is GPU scheduling for the translation too (it differs from itself in game). Counter,
    // counts, lists and every non-empty cell are equal in game; embedded and on.
    {"0befdd0e445da6a4_0", 0x0befdd0e445da6a4ull, "KYTY_NATIVE_COMPUTE_0BEF", "native.spv", 9844, 0xf1c6d2ccded3a8bbull,
     0xa00eae9a9bd763d3ull, {64, 1, 1}, kNotEmbedded, false},
    {"8eb3c9d7c87685f4_0", 0x8eb3c9d7c87685f4ull, "KYTY_NATIVE_COMPUTE_8EB3", "native.spv", 10641, 0x97e66b22f861a9b9ull,
     0x55b4de4dd7f3edc3ull, {4, 4, 4}, kNotEmbedded, false},
    // Round 8 (t12 per-dispatch census at 3440x1440, 2026-12-07): 3166f91f 0.40 ms a frame in 106 dispatches (bitonic
    // merge, 9 barriers of which 6 are wave-64 emulation; native: register shuffles for j < 64, lab 0.63 of the
    // translation), 60050852 / 8884a8fa 0.065 / 0.047 ms in 17 / 12 dispatches (a 54-barrier LDS min/max tree became
    // subgroup reductions; lab 0.55). In game at 3440x1440 (t14, other natives off, every dispatch checked):
    // 3166 0 of 1,538,277,376 dwords over 187,778 checks (table dispatch and execution helpers off so the check
    // sees its dispatches); 6005 0 of 768,832 over 1,335; 8884 0 of 4,672 over 9. Embedded and on.
    {"3166f91fc3aaffe7_0", 0x3166f91fc3aaffe7ull, "KYTY_NATIVE_COMPUTE_3166", "native.spv", 1614, 0x269671dc8aeda36aull,
     0xbf4ef709b9ee57ecull, {256, 1, 1}, kNotEmbedded, false},
    {"60050852213ba831_0", 0x60050852213ba831ull, "KYTY_NATIVE_COMPUTE_6005", "native.spv", 10052, 0x8d714412a6c8c3daull,
     0x569a4a7197681197ull, {64, 1, 1}, kNotEmbedded, false},
    {"8884a8fa5511d688_0", 0x8884a8fa5511d688ull, "KYTY_NATIVE_COMPUTE_8884", "native.spv", 10004, 0xd715a624946b8677ull,
     0xf7876ab7f7f57f11ull, {64, 1, 1}, kNotEmbedded, false},
};
inline constexpr size_t kTargetCount = sizeof(kTargets) / sizeof(kTargets[0]);

inline uint32_t CheckPeriod() {
	static const uint32_t period = [] {
		const char* value = std::getenv("KYTY_NATIVE_COMPUTE_CHECK");
		return value == nullptr ? 0u : static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
	}();
	return period;
}

namespace Detail {

inline bool LocalSizeIs(std::span<const uint32_t> words, const uint32_t (&local)[3]) {
	bool compute = false, sized = false;
	for (size_t i = 5; i < words.size();) {
		const uint32_t count = words[i] >> 16u, op = words[i] & 0xffffu;
		if (count == 0 || i + count > words.size()) return false;
		if (op == 15 && count >= 3 && words[i + 1] == 5) compute = true;         // OpEntryPoint GLCompute
		if (op == 16 && count == 6 && words[i + 2] == 17) {                          // OpExecutionMode LocalSize
			sized = words[i + 3] == local[0] && words[i + 4] == local[1] && words[i + 5] == local[2];
		}
		if (op == 54) break;                                                         // first OpFunction
		i += count;
	}
	return compute && sized;
}

// The native words for target t, or nullptr when the switch is "0" or loading failed (logged once).
inline const std::vector<uint32_t>* Load(size_t t) {
	static std::vector<uint32_t> loaded[kTargetCount];
	static bool                  ready[kTargetCount] {};
	static std::once_flag        once[kTargetCount];
	std::call_once(once[t], [t] {
		const auto& target  = kTargets[t];
		const char* setting = std::getenv(target.env);
		std::string source  = "embedded";
		const bool  off     = setting != nullptr ? std::string_view(setting) == "0" : !target.on;
		if (off) {
			std::fprintf(stderr, "[native-compute] %s: off (%s=%s), the translated module runs\n", target.label,
			             target.env, setting ? setting : "unset");
			return;
		}
		std::vector<uint32_t> words;
		if (setting == nullptr || std::string_view(setting) == "1") {
			if (target.embedded.size() < 5) {
				std::fprintf(stderr, "[native-compute] %s: no native module embedded in this build\n", target.label);
				return;
			}
			words.assign(target.embedded.begin(), target.embedded.end());
		} else {
			source = std::string(setting) + "/" + target.file;
			std::ifstream in(source, std::ios::binary | std::ios::ate);
			const auto    bytes = in ? static_cast<size_t>(in.tellg()) : 0;
			if (bytes >= 20 && bytes % 4 == 0) {
				words.resize(bytes / 4);
				in.seekg(0);
				in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(bytes));
				if (!in) words.clear();
			}
		}
		if (words.size() < 5 || words[0] != 0x07230203u || !LocalSizeIs(words, target.local)) {
			std::fprintf(stderr, "[native-compute] %s: %s is not a GLCompute module with LocalSize %u,%u,%u; the "
			             "translated module runs\n", target.label, source.c_str(), target.local[0], target.local[1],
			             target.local[2]);
			return;
		}
		const auto digest = XXH3_64bits(words.data(), words.size() * sizeof(uint32_t));
		std::fprintf(stderr, "[native-compute] %s: native module %s, %zu words, xxh3 %016llx\n", target.label,
		             source.c_str(), words.size(), static_cast<unsigned long long>(digest));
		loaded[t] = std::move(words);
		ready[t]  = true;
	});
	return ready[t] ? &loaded[t] : nullptr;
}

} // namespace Detail

// The target the translated module src is, or -1. A module of a target's size whose digest differs is logged once
// per size (translator or environment drift turns the swap off).
inline int Match(std::span<const uint32_t> src) {
	for (size_t t = 0; t < kTargetCount; t++) {
		if (src.size() != kTargets[t].words) continue;
		const auto digest = XXH3_128bits(src.data(), src.size_bytes());
		if (digest.high64 == kTargets[t].high && digest.low64 == kTargets[t].low) return static_cast<int>(t);
		static std::once_flag near_miss[kTargetCount];
		std::call_once(near_miss[t], [&] {
			std::fprintf(stderr, "[native-compute] %s near-miss: a %zu-word module with xxh3 %016llx%016llx\n",
			             kTargets[t].label, src.size(), static_cast<unsigned long long>(digest.high64),
			             static_cast<unsigned long long>(digest.low64));
		});
	}
	return -1;
}

// The native words that replace src in the picture, or empty (no target, switched off, or check mode).
inline std::span<const uint32_t> Rewrite(std::span<const uint32_t> src) {
	const int t = Match(src);
	if (t < 0 || CheckPeriod() != 0) return {};
	const auto* words = Detail::Load(static_cast<size_t>(t));
	if (words == nullptr) return {};
	static std::once_flag logged[kTargetCount];
	std::call_once(logged[t], [&] {
		std::fprintf(stderr, "[native-compute] %s replaced: %zu -> %zu words\n", kTargets[t].label, src.size(),
		             words->size());
	});
	return *words;
}

// Check mode: the native twin of a translated module, compiled beside it.
struct Twin {
	vk::ShaderModule module = nullptr;
	int              target = -1;
};

inline std::mutex& TwinMutex() {
	static std::mutex mutex;
	return mutex;
}
inline std::unordered_map<VkShaderModule, Twin>& Twins() {
	static std::unordered_map<VkShaderModule, Twin> twins;
	return twins;
}

// Called by CompileSPV in check mode after it created the translated module.
inline void RegisterTwin(std::span<const uint32_t> src, vk::ShaderModule translated, vk::Device device) {
	if (CheckPeriod() == 0 || !translated) return;
	const int t = Match(src);
	if (t < 0) return;
	const auto* words = Detail::Load(static_cast<size_t>(t));
	if (words == nullptr) return;
	vk::ShaderModuleCreateInfo info {};
	info.codeSize = words->size() * sizeof(uint32_t);
	info.pCode    = words->data();
	vk::ShaderModule twin {};
	if (device.createShaderModule(&info, nullptr, &twin) != vk::Result::eSuccess) {
		std::fprintf(stderr, "[native-compute] %s: the native twin did not compile; not checked\n", kTargets[t].label);
		return;
	}
	std::lock_guard lock(TwinMutex());
	Twins()[static_cast<VkShaderModule>(translated)] = {twin, t};
	std::fprintf(stderr, "[native-compute] %s: native twin compiled for the check (one dispatch in %u)\n",
	             kTargets[t].label, CheckPeriod());
}

inline Twin TwinOf(vk::ShaderModule translated) {
	std::lock_guard lock(TwinMutex());
	const auto      found = Twins().find(static_cast<VkShaderModule>(translated));
	return found == Twins().end() ? Twin {} : found->second;
}

} // namespace Libs::Graphics::NativeCompute
// Saros-Recomp added this file for the December 3, 2026 native compute work.
