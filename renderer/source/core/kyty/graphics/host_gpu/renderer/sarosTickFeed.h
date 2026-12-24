#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {

// KYTY_GPU_BUCKET_TIMER=1: how the command buffer of a tick reached the queue, for the gaps between the ticks of a frame.
// Inside: behind another one of the same vkQueueSubmit. Fed: its submission came while the GPU still had work.
// Starved: its submission came after the GPU had finished everything before it.
enum class SarosFeed : uint8_t { Unknown, Inside, Fed, Starved };

struct SarosTickFeed {
	static constexpr size_t                  Count = 8192;
	std::array<std::atomic<uint64_t>, Count> slots {};

	static SarosTickFeed& Instance() noexcept {
		static SarosTickFeed feed;
		return feed;
	}
	void Note(uint64_t tick, SarosFeed feed) noexcept {
		slots[tick % Count].store((tick << 2u) | static_cast<uint64_t>(feed), std::memory_order_relaxed);
	}
	[[nodiscard]] SarosFeed Of(uint64_t tick) const noexcept {
		const auto value = slots[tick % Count].load(std::memory_order_relaxed);
		return (value >> 2u) == tick ? static_cast<SarosFeed>(value & 3u) : SarosFeed::Unknown;
	}
};

} // namespace Libs::Graphics
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
