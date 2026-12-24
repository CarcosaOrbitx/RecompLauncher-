#pragma once

// Portable build. Optional replacement modules can be supplied from a local directory.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::NativeGraphics {




// Targets with no embedded module: their switch takes a directory only.
inline constexpr uint32_t kNotEmbedded[] = {0u};

struct Target {
	const char*               label;    // guest shader hash and translation variant; also the file name (label + ".spv")
	const char*               env;      // switch
	uint32_t                  model;    // OpEntryPoint execution model: 4 Fragment, 5365 MeshEXT
	size_t                    words;    // translated module size
	uint64_t                  high;     // XXH3-128 of the translated module
	uint64_t                  low;
	uint32_t                  local[3]; // LocalSize a mesh module must declare (0 for fragment modules)
	std::span<const uint32_t> embedded; // a single placeholder word when nothing is embedded
	bool                      on;       // default when the switch is unset
};

inline constexpr Target kTargets[] = {
    {"2ee801c548d538c3_0", "KYTY_NATIVE_GRAPHICS_2EE8", 5365, 25933, 0x4661bace0d64d4eeull, 0x3d4fedf895febc61ull, {128, 1, 1}, kNotEmbedded, false},
    {"436eb1bb0c511e1e_0", "KYTY_NATIVE_GRAPHICS_436E", 5365, 30254, 0xb546cd476f8084f9ull, 0xcfb50bf8981a17baull, {128, 1, 1}, kNotEmbedded, false},
    {"9fe2b0e2a8239e55_0", "KYTY_NATIVE_GRAPHICS_9FE2", 5365, 26986, 0xaec848e845138e2aull, 0x729876cc88d53d96ull, {128, 1, 1}, kNotEmbedded, false},
    {"9fe2b0e2a8239e55_1", "KYTY_NATIVE_GRAPHICS_9FE2", 5365, 26978, 0x4a00163b5fba7399ull, 0x65037a01580e0febull, {128, 1, 1}, kNotEmbedded, false},
    {"9fe2b0e2a8239e55_2", "KYTY_NATIVE_GRAPHICS_9FE2", 5365, 26970, 0x6aae16bd2d1dd934ull, 0xe5f87034810facccull, {128, 1, 1}, kNotEmbedded, false},
    {"6fcd43e217d49a9e_0", "KYTY_NATIVE_GRAPHICS_6FCD", 5365, 20485, 0x9e5655797aface2dull, 0x45640021594a3fd2ull, {32, 1, 1}, kNotEmbedded, false},
    {"c4a3e19b05dc48f1_0", "KYTY_NATIVE_GRAPHICS_C4A3", 4, 1230, 0x724346a993635891ull, 0x7dd56ad02222f856ull, {0, 0, 0}, kNotEmbedded, false},
    {"ed0bc2a4d141b458_0", "KYTY_NATIVE_GRAPHICS_ED0B", 4, 5243, 0x9ea8b5cc6f7a75d4ull, 0xb60572e7b64dd897ull, {0, 0, 0}, kNotEmbedded, false},
    {"ed0bc2a4d141b458_1", "KYTY_NATIVE_GRAPHICS_ED0B", 4, 5037, 0xc71cda04902c9bd3ull, 0x50c705a9b34e520cull, {0, 0, 0}, kNotEmbedded, false},
    {"97839c6c354a1bca_0", "KYTY_NATIVE_GRAPHICS_9783", 4, 15252, 0x3576f70106d79571ull, 0x3c1544de08cc21b6ull, {0, 0, 0}, kNotEmbedded, false},
    {"97839c6c354a1bca_1", "KYTY_NATIVE_GRAPHICS_9783", 4, 15011, 0x406b1521db09b618ull, 0x4600a10498c13cf8ull, {0, 0, 0}, kNotEmbedded, false},
    {"de7f7ba07d7b76ed_0", "KYTY_NATIVE_GRAPHICS_DE7F", 4, 679, 0x5d72e782b71f3a2cull, 0xadc001a1f8f864bdull, {0, 0, 0}, kNotEmbedded, false},
};
inline constexpr size_t kTargetCount = sizeof(kTargets) / sizeof(kTargets[0]);

namespace Detail {

// Whether words declares an entry point of the target's model and, for mesh shaders, its LocalSize.
inline bool ShapeIs(std::span<const uint32_t> words, const Target& target) {
	bool model = false, sized = target.local[0] == 0;
	for (size_t i = 5; i < words.size();) {
		const uint32_t count = words[i] >> 16u, op = words[i] & 0xffffu;
		if (count == 0 || i + count > words.size()) return false;
		if (op == 15 && count >= 3 && words[i + 1] == target.model) model = true;   // OpEntryPoint
		if (op == 16 && count == 6 && words[i + 2] == 17) {                          // OpExecutionMode LocalSize
			sized = words[i + 3] == target.local[0] && words[i + 4] == target.local[1] &&
			        words[i + 5] == target.local[2];
		}
		if (op == 54) break;                                                         // first OpFunction
		i += count;
	}
	return model && sized;
}

inline const std::vector<uint32_t>* Load(size_t t) {
	static std::vector<uint32_t> loaded[kTargetCount];
	static bool                  ready[kTargetCount] {};
	static std::once_flag        once[kTargetCount];
	std::call_once(once[t], [t] {
		const auto& target  = kTargets[t];
		const char* setting = std::getenv(target.env);
		const bool  off     = setting != nullptr ? std::string_view(setting) == "0" : !target.on;
		if (off) {
			std::fprintf(stderr, "[native-graphics] %s: off (%s=%s), the translated module runs\n", target.label,
			             target.env, setting ? setting : "unset");
			return;
		}
		std::string           source = "embedded";
		std::vector<uint32_t> words;
		if (setting == nullptr || std::string_view(setting) == "1") {
			if (target.embedded.size() < 5) {
				std::fprintf(stderr, "[native-graphics] %s: no native module embedded in this build\n", target.label);
				return;
			}
			words.assign(target.embedded.begin(), target.embedded.end());
		} else {
			source = std::string(setting) + "/" + target.label + ".spv";
			std::ifstream in(source, std::ios::binary | std::ios::ate);
			const auto    bytes = in ? static_cast<size_t>(in.tellg()) : 0;
			if (bytes >= 20 && bytes % 4 == 0) {
				words.resize(bytes / 4);
				in.seekg(0);
				in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(bytes));
				if (!in) words.clear();
			}
		}
		if (words.size() < 5 || words[0] != 0x07230203u || !ShapeIs(words, target)) {
			std::fprintf(stderr, "[native-graphics] %s: %s is missing or not a module of the translated shape; the "
			             "translated module runs\n", target.label, source.c_str());
			return;
		}
		const auto digest = XXH3_64bits(words.data(), words.size() * sizeof(uint32_t));
		std::fprintf(stderr, "[native-graphics] %s: native module %s, %zu words, xxh3 %016llx\n", target.label,
		             source.c_str(), words.size(), static_cast<unsigned long long>(digest));
		loaded[t] = std::move(words);
		ready[t]  = true;
	});
	return ready[t] ? &loaded[t] : nullptr;
}

} // namespace Detail

// The native words that replace src, or empty (no target or switched off).
inline std::span<const uint32_t> Rewrite(std::span<const uint32_t> src) {
	for (size_t t = 0; t < kTargetCount; t++) {
		if (src.size() != kTargets[t].words) continue;
		const auto digest = XXH3_128bits(src.data(), src.size_bytes());
		if (digest.high64 != kTargets[t].high || digest.low64 != kTargets[t].low) continue;
		const auto* words = Detail::Load(t);
		if (words == nullptr) return {};
		static std::once_flag logged[kTargetCount];
		std::call_once(logged[t], [&] {
			std::fprintf(stderr, "[native-graphics] %s replaced: %zu -> %zu words\n", kTargets[t].label, src.size(),
			             words->size());
		});
		return *words;
	}
	return {};
}

} // namespace Libs::Graphics::NativeGraphics
// Saros-Recomp added this file for the December 5, 2026 native raster work.
