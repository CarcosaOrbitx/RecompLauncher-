#pragma once

#include "common/frameCensus.h"
#include <vulkan/vulkan.h>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace Libs::Graphics {

inline int SarosUsePid() {
#ifdef _WIN32
	return _getpid();
#else
	return static_cast<int>(getpid());
#endif
}

inline bool SarosFirstUseEnabled(uint64_t hash) {
	static const bool enabled = [] {
		const char* flag = std::getenv("KYTY_FIRST_COMPUTE_USE");
		if (flag == nullptr || std::string_view(flag) != "1") return false;
		const char* threshold = std::getenv("KYTY_PIPELINE_STALL_LOG_MS");
		std::fprintf(stderr, "[compute-first-use] armed v=2 all_creates=%d pid=%d\n",
		             threshold != nullptr && std::string_view(threshold) == "0", SarosUsePid());
		return true;
	}();
	return enabled && (hash == 0xb905ab74936999a1ull || hash == 0xffa5f7c9c329d198ull ||
	                   hash == 0x36113e8e01bfec60ull || hash == 0x3744fcffdeda8e97ull ||
	                   hash == 0x70bd669147b34576ull || hash == 0x42054131e0963a20ull);
}

inline uint64_t SarosPipelineBits(VkPipeline pipeline) {
	return std::bit_cast<uint64_t>(pipeline);
}

// The guest GPU is initialized after cache replay. There is no guest frame
// counter to read at this point. t_ns uses the same clock as command recording.
inline void NoteSarosWarmCompute(uint64_t hash, uint64_t id, bool table, VkPipeline pipeline) {
	if (pipeline == VK_NULL_HANDLE || !SarosFirstUseEnabled(hash)) return;
	std::fprintf(stderr, "[compute-warm] t_ns=%" PRIu64 " shader=%016" PRIx64 " module=%" PRIu64
	             " path=%s pipeline=0x%" PRIx64 " frame=-1 pid=%d\n",
	             Common::FrameCensus::Now(), hash, id, table ? "table" : "ordinary",
	             SarosPipelineBits(pipeline), SarosUsePid());
}

} // namespace Libs::Graphics

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
