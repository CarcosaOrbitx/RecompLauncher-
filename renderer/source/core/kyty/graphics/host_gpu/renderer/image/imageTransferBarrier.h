#pragma once

#include <cstdint>
#include <span>
#include <vulkan/vulkan.hpp>

namespace Libs::Graphics::ImageTransfer {

enum class Step { Download, Upload, StencilDownload, StencilUpload };

inline bool Uploads(Step step) {
	return step == Step::Upload || step == Step::StencilUpload;
}

// Both sides must transfer exactly the same scratch bytes. The stencil aspect
// and R8_UINT are one byte per texel. Limit the candidate to the recorded shape
// (one tightly packed 2-D region); all other transfers use their usual barriers.
inline bool PackedStencilPair(vk::Format src, vk::Format dst,
                              std::span<const vk::BufferImageCopy> reads,
                              std::span<const vk::BufferImageCopy> writes,
                              uint64_t offset, uint64_t size) {
	if (reads.size() != 1 || writes.size() != 1 || size == 0 || offset % 4 != 0 || offset > UINT64_MAX - size) return false;
	const auto& a = reads.front();
	const auto& b = writes.front();
	const auto matches = [](vk::Format format, vk::ImageAspectFlags aspect) {
		return (format == vk::Format::eD32SfloatS8Uint && aspect == vk::ImageAspectFlagBits::eStencil) ||
		       (format == vk::Format::eR8Uint && aspect == vk::ImageAspectFlagBits::eColor);
	};
	return src != dst && matches(src, a.imageSubresource.aspectMask) && matches(dst, b.imageSubresource.aspectMask) &&
	       a.bufferOffset == offset && b.bufferOffset == offset &&
	       a.bufferRowLength == 0 && b.bufferRowLength == 0 && a.bufferImageHeight == 0 && b.bufferImageHeight == 0 &&
	       a.imageSubresource.layerCount == 1 && b.imageSubresource.layerCount == 1 &&
	       a.imageExtent == b.imageExtent && a.imageExtent.depth == 1 &&
	       uint64_t{a.imageExtent.width} * a.imageExtent.height == size;
}

// The caller records both stencil steps consecutively, on one scheduler, with
// the same private buffer range. Their image layout barriers remain separate.
template<class Command>
void Record(const Command& cmd, Step step, vk::Image image, std::span<const vk::BufferImageCopy> copies,
            vk::Buffer scratch, uint64_t offset, uint64_t size,
            std::span<const vk::ImageMemoryBarrier2> image_barriers) {
	using Stage = vk::PipelineStageFlagBits2;
	using Access = vk::AccessFlagBits2;
	const bool upload = Uploads(step);
	vk::BufferMemoryBarrier2 barrier{};
	barrier.srcStageMask = Stage::eAllCommands;
	barrier.srcAccessMask = upload ? vk::AccessFlags2{Access::eMemoryWrite} : Access::eMemoryRead | Access::eMemoryWrite;
	barrier.dstStageMask = upload ? Stage::eTransfer : Stage::eCopy;
	barrier.dstAccessMask = upload ? Access::eTransferRead : Access::eTransferWrite;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer = scratch;
	barrier.offset = offset;
	barrier.size = size;
	if (step == Step::StencilUpload) {
		barrier.srcStageMask = Stage::eCopy;
		barrier.srcAccessMask = Access::eTransferWrite;
		barrier.dstStageMask = Stage::eCopy;
	}
	vk::DependencyInfo dep{};
	dep.dependencyFlags = vk::DependencyFlagBits::eByRegion;
	dep.bufferMemoryBarrierCount = 1;
	dep.pBufferMemoryBarriers = &barrier;
	dep.imageMemoryBarrierCount = static_cast<uint32_t>(image_barriers.size());
	dep.pImageMemoryBarriers = image_barriers.data();
	cmd.pipelineBarrier2(dep);
	const auto count = static_cast<uint32_t>(copies.size());
	if (upload) {
		cmd.copyBufferToImage(scratch, image, vk::ImageLayout::eTransferDstOptimal, count, copies.data());
	} else {
		cmd.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, scratch, count, copies.data());
	}
	if (step == Step::StencilDownload) return;

	barrier.srcStageMask = upload ? Stage::eTransfer : Stage::eCopy;
	barrier.srcAccessMask = upload ? Access::eTransferRead : Access::eTransferWrite;
	// Publish the producer write as well as ordering the final read before reuse.
	if (step == Step::StencilUpload) barrier.srcAccessMask |= Access::eTransferWrite;
	barrier.dstStageMask = Stage::eAllCommands;
	barrier.dstAccessMask = Access::eMemoryRead | Access::eMemoryWrite;
	dep.imageMemoryBarrierCount = 0;
	dep.pImageMemoryBarriers = nullptr;
	cmd.pipelineBarrier2(dep);
}

} // namespace Libs::Graphics::ImageTransfer

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
