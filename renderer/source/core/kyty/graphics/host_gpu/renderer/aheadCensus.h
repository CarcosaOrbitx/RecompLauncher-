#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_AHEADCENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_AHEADCENSUS_H_

// Census (KYTY_FRAME_CENSUS=1) of the check the execution thread makes before it uses a dispatch that was
// resolved ahead of time: how long the check takes per shader, how often it fails, and whether resolving
// again then gives anything different.  Execution thread only.

#include "common/frameCensus.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <cstdio>
#include <unordered_map>

namespace Libs::Graphics::AheadCensus {

struct Tally {
	uint64_t checks = 0, ns = 0, slow = 0, failed = 0, same = 0, other_module = 0;
};

inline std::unordered_map<uint64_t, Tally> g_tallies;
inline uint64_t                           g_failed_shader = 0;
inline const ShaderModule*                g_failed_module = nullptr;
inline ShaderRecompiler::IR::ResourceSnapshot g_failed_resources;
inline bool                               g_failed_pending = false;
inline uint64_t                           g_last_report    = 0;

inline void NoteCheck(uint64_t shader, uint64_t ns, bool ok, const ShaderModule* module,
                      const ShaderRecompiler::IR::ResourceSnapshot* resources) {
	auto& tally = g_tallies[shader];
	tally.checks++;
	tally.ns += ns;
	tally.slow += ns > 100'000 ? 1 : 0;
	g_failed_pending = false;
	if (!ok) {
		tally.failed++;
		if (resources != nullptr) {
			g_failed_shader    = shader;
			g_failed_module    = module;
			g_failed_resources = *resources;
			g_failed_pending   = true;
		}
	}
}

inline void NoteFresh(const ShaderModule* module, const ShaderRecompiler::IR::ResourceSnapshot* resources) {
	if (!g_failed_pending) {
		return;
	}
	g_failed_pending = false;
	auto& tally = g_tallies[g_failed_shader];
	if (module != g_failed_module) {
		tally.other_module++;
		return;
	}
	if (resources != nullptr && resources->buffers == g_failed_resources.buffers &&
	    resources->images == g_failed_resources.images && resources->samplers == g_failed_resources.samplers &&
	    resources->flattened_srt == g_failed_resources.flattened_srt && resources->user_data == g_failed_resources.user_data &&
	    resources->specialization_reads == g_failed_resources.specialization_reads &&
	    resources->uniform_fill == g_failed_resources.uniform_fill) {
		tally.same++;
	}
}

inline void MaybeReport() {
	const auto now = Common::FrameCensus::Now();
	if (g_last_report == 0) {
		g_last_report = now;
		return;
	}
	if (now - g_last_report < 10'000'000'000ull) {
		return;
	}
	g_last_report = now;
	for (auto& [shader, tally]: g_tallies) {
		if (tally.slow != 0 || tally.failed != 0) {
			std::fprintf(stderr,
			             "[ahead-check] shader %016llx: %llu checks, %.1f ms, %llu over 0.1 ms; %llu failed: %llu resolved again "
			             "to the same program and resources, %llu to another program\n",
			             static_cast<unsigned long long>(shader), static_cast<unsigned long long>(tally.checks),
			             static_cast<double>(tally.ns) / 1e6, static_cast<unsigned long long>(tally.slow),
			             static_cast<unsigned long long>(tally.failed), static_cast<unsigned long long>(tally.same),
			             static_cast<unsigned long long>(tally.other_module));
		}
		tally = {};
	}
}

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
