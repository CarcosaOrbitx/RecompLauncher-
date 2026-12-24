#pragma once

#include "common/frameCensus.h"
#include "graphics/host_gpu/renderer/image/image.h"

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::StencilOwnerTrace {

inline bool Enabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_STENCIL_OWNER_TRACE");
		return value && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

inline bool InWindow(int frame) {
	static const long center = [] {
		const auto* value = std::getenv("KYTY_STENCIL_OWNER_FRAME");
		if (!value) return 1200L;
		char* end = nullptr;
		const long n = std::strtol(value, &end, 10);
		return end != value && *end == '\0' && n >= 1 && n < INT32_MAX ? n : 1200L;
	}();
	return frame >= center - 1 && frame <= center + 1;
}

inline bool Depth(const Image& image) {
	return image.backing.format == vk::Format::eD32SfloatS8Uint && image.backing.samples == 1 &&
	       image.backing.extent == vk::Extent3D{2560, 1440, 1};
}

enum class Event : size_t { Park, Pair, Bind, Count };
inline unsigned Recorder() {
	static std::atomic<unsigned> next {1};
	static thread_local const unsigned id = next.fetch_add(1, std::memory_order_relaxed);
	return id;
}
inline bool Allow(Event event) {
	static thread_local std::array<unsigned, static_cast<size_t>(Event::Count)> counts {};
	auto& count = counts[static_cast<size_t>(event)];
	if (count < 256) { ++count; return true; }
	if (count == 256) {
		++count;
		std::fprintf(stderr, "[stencil-owner-limit] recorder=%u category=%zu rows=256\n", Recorder(), static_cast<size_t>(event));
	}
	return false;
}

// Cumulative observed generation marks within the frame window. An epoch change,
// missing starting sample, or residual write_count delta leaves the cause unknown.
struct History {
	uint64_t serial{}, epoch{}, draw_no_stencil{}, draw_may_stencil{}, templates{}, color_to_depth{};
};
inline History& For(const Image& image) {
	static thread_local std::array<History, 16> history {};
	static thread_local uint64_t epoch = 0;
	auto& h = history[image.serial % history.size()];
	if (h.serial != image.serial) h = {image.serial, ++epoch};
	return h;
}

inline void Pair(const char* direction, int frame, uint64_t tick, uint64_t bytes,
                 const Image& depth, const Image& association, const Image& copy,
                 uint64_t before_refresh, bool plane_dirty, uint64_t depth_gen, uint64_t copy_gen,
                 bool sampled_feature, bool feedback) {
	if (!Allow(Event::Pair)) return;
	const auto& h = For(depth);
	std::fprintf(stderr, "[stencil-owner-pair] recorder=%u at=%" PRIu64 " frame=%d tick=%" PRIu64
	             " direction=%s bytes=%" PRIu64 " depth=%" PRIu64 " plane=%" PRIu64 " copy=%" PRIu64
	             " depth_va=%#" PRIx64 " plane_va=%#" PRIx64 " depth_registered=%u target=%u"
	             " depth_before_plane=%" PRIu64 " plane_dirty=%u depth_gen=%" PRIu64 " depth_saved=%" PRIu64
	             " copy_gen=%" PRIu64 " copy_saved=%" PRIu64 " post_depth=%" PRIu64 " post_copy=%" PRIu64
	             " base_layer=%u layers=%u levels=%u"
	             " depth_usage=%#x sampled_feature=%u feedback=%u layout=%u hist=%" PRIu64
	             " draw_no_stencil=%" PRIu64 " draw_may_stencil=%" PRIu64
	             " templates=%" PRIu64 " color_to_depth=%" PRIu64 "\n",
	             Recorder(), Common::FrameCensus::Now(), frame, tick, direction, bytes, depth.serial, association.serial,
	             copy.serial, depth.info.data.address, association.info.data.address, unsigned(depth.registered),
	             unsigned(depth.binding.is_target), before_refresh, unsigned(plane_dirty), depth_gen,
	             copy.depth_copy_writes, copy_gen, copy.stencil_copy_writes, depth.write_count, copy.write_count,
	             association.stencil_subresources.base_layer, association.stencil_subresources.layer_count,
	             association.stencil_subresources.level_count, unsigned(depth.backing.usage),
	             unsigned(sampled_feature), unsigned(feedback), unsigned(depth.backing.state.layout), h.epoch,
	             h.draw_no_stencil, h.draw_may_stencil, h.templates, h.color_to_depth);
}

} // namespace Libs::Graphics::StencilOwnerTrace

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
