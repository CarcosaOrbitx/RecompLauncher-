#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_BDADIRTYREGIONS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_BDADIRTYREGIONS_H_

#include "graphics/host_gpu/regionDefinitions.h"

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace Libs::Graphics::BdaDirtyRegions {

inline constexpr uint64_t Regions = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;
inline constexpr uint64_t Words   = Regions / 64;

inline std::atomic<uint64_t> g_bits[Words] = {};

inline std::atomic<uint64_t> g_pending[Words] = {};
inline std::atomic<uint64_t> g_pending_words[Words / 64] = {};
inline constexpr uint64_t GroupWords = (Words + 4095) / 4096;
inline std::atomic<uint64_t> g_pending_groups[GroupWords] = {};
inline thread_local bool     g_translating = false;

inline bool TrackRegions() {
	// The consumer can also select a title-specific default when an option is unset.
	static const bool enabled = [] {
		const auto set_to = [](const char* name, std::string_view expected) {
			const auto* value = std::getenv(name);
			return value != nullptr && value == expected;
		};
		return set_to("KYTY_BDA_TRACK_UNUSED", "1") ||
		       !(set_to("KYTY_BDA_REGIONS", "0") || set_to("KYTY_BDA_DIRTY_REGIONS", "0"));
	}();
	return enabled;
}

inline void Mark(uint64_t region) {
	if (!TrackRegions()) return;
	const auto word = region / 64;
	const auto bit  = uint64_t {1} << (region % 64);
	if (g_translating) {
		g_bits[word].fetch_or(bit, std::memory_order_release);
		return;
	}
	g_pending[word].fetch_or(bit, std::memory_order_acq_rel);
	g_pending_words[word / 64].fetch_or(uint64_t {1} << (word % 64), std::memory_order_acq_rel);
	const auto group = word / 64;
	g_pending_groups[group / 64].fetch_or(uint64_t {1} << (group % 64), std::memory_order_release);
}

inline void Publish() {
	if (!TrackRegions()) return;
	for (uint64_t i = 0; i < GroupWords; ++i) {
		auto& root = g_pending_groups[i];
		if (root.load(std::memory_order_acquire) == 0) continue;
		for (auto groups = root.exchange(0, std::memory_order_acq_rel); groups != 0; groups &= groups - 1) {
			const auto group = i * 64 + static_cast<uint64_t>(std::countr_zero(groups));
			for (auto words = g_pending_words[group].exchange(0, std::memory_order_acq_rel); words != 0; words &= words - 1) {
				const auto word = group * 64 + static_cast<uint64_t>(std::countr_zero(words));
				if (const auto bits = g_pending[word].exchange(0, std::memory_order_acq_rel); bits != 0)
					g_bits[word].fetch_or(bits, std::memory_order_release);
			}
		}
	}
}

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
