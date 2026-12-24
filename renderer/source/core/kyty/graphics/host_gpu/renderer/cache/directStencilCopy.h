#pragma once

#include "graphics/host_gpu/renderer/image/imageTransferBarrier.h"

#include <optional>

namespace Libs::Graphics {

// Match the complete observed planes before allocating the private scratch buffer.
// maintenance8 lists D32_SFLOAT_S8_UINT's stencil aspect and R8_UINT as bit-copy compatible.
template<class Backing>
std::optional<vk::ImageCopy> DirectStencilRegion(bool maintenance8, const Backing& src, const Backing& dst,
                                                std::span<const vk::BufferImageCopy> reads,
                                                std::span<const vk::BufferImageCopy> writes, uint64_t size) {
	constexpr vk::Extent3D extent {2560, 1440, 1};
	const auto full_plane = [&](const Backing& b) {
		return b.image && b.allocation && b.image_type == vk::ImageType::e2D && b.samples == 1 &&
		       b.mip_levels == 1 && b.layers == 1 && b.extent == extent;
	};
	if (!maintenance8 || !full_plane(src) || !full_plane(dst) || src.image == dst.image ||
	    src.allocation == dst.allocation || !(src.usage & vk::ImageUsageFlagBits::eTransferSrc) ||
	    !(dst.usage & vk::ImageUsageFlagBits::eTransferDst) ||
	    !ImageTransfer::PackedStencilPair(src.format, dst.format, reads, writes, 0, size)) {
		return {};
	}
	const auto whole = [&](const vk::BufferImageCopy& r) {
		return r.imageOffset == vk::Offset3D{} && r.imageExtent == extent &&
		       r.imageSubresource.baseArrayLayer == 0 && r.imageSubresource.mipLevel == 0;
	};
	if (!whole(reads.front()) || !whole(writes.front())) return {};
	return vk::ImageCopy {reads.front().imageSubresource, {}, writes.front().imageSubresource, {}, extent};
}

} // namespace Libs::Graphics

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
