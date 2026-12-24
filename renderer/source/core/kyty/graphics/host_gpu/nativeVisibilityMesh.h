#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>
#include <xxhash.h>
#include <zstd.h>

namespace Libs::Graphics::NativeVisibilityMesh {

// A Zstandard patch against the mesh module produced by the local shader translator.
inline constexpr uint8_t Patch[] = {
#include "graphics/host_gpu/nativeVisibilityMeshPatch.inc"
};

inline std::vector<uint32_t> Rewrite(std::span<const uint32_t> src) {
    static const bool enabled = [] {
        const char* setting = std::getenv("KYTY_NATIVE_VISIBILITY_MESH");
        return !setting || std::string_view(setting) != "0";
    }();
    if (!enabled || src.size() != 21578) return {};
    const auto input = XXH3_128bits(src.data(), src.size_bytes());
    if (input.high64 != 0x66beb4e285a60578ull || input.low64 != 0x91f5ac614cd6bb7aull) return {};

    std::vector<uint32_t> words(10463);
    auto* context = ZSTD_createDCtx();
    if (!context) return {};
    const size_t size = ZSTD_decompress_usingDict(context, words.data(), words.size() * sizeof(uint32_t),
                                                   Patch, sizeof(Patch), src.data(), src.size_bytes());
    ZSTD_freeDCtx(context);
    if (size != words.size() * sizeof(uint32_t)) return {};
    const auto output = XXH3_128bits(words.data(), size);
    if (output.high64 != 0x6282de7fdc724d94ull || output.low64 != 0x47110a4d96298a0bull) return {};
    static const bool logged = [] {
        std::fputs("[native-visibility-mesh] applied local mesh shader patch (1093628ba25175e6)\n", stderr);
        return true;
    }();
    (void)logged;
    return words;
}
} // namespace Libs::Graphics::NativeVisibilityMesh
// Saros-Recomp added this file for the November 30, 2026 Windows performance profiles.
