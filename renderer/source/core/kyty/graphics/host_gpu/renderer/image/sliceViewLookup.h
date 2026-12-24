#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {

// Hints contain only positions. The current image's canonical vector owns every
// handle, and the entire normalized key must match before returning any entry.
struct SliceViewLookup {
	static constexpr uint32_t Depth = 24;
	std::array<size_t, Depth> positions {};

	struct Result {
		size_t index;
		bool   direct;
	};

	template <typename Views, typename Key>
	Result Find(const Views& views, const Key& key) {
		auto& hint = positions[key.base_layer];
		if (hint < views.size() && views[hint].info == key) {
			return {hint, true};
		}
		size_t i = 0;
		while (i < views.size() && !(views[i].info == key)) ++i;
		// A miss is appended at this index by Image::FindView.
		hint = i;
		return {i, false};
	}
};

} // namespace Libs::Graphics

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
