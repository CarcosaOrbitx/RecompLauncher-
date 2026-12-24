#include "graphics/presentation/neuralPass.h"

#include "common/logging/log.h"
#include "gpu_blit_shaders/saros_neural_composite_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/upscaler/dlss.h"
#include "graphics/presentation/gameMenu.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <memory>
#include <vector>

namespace Libs::Graphics::NeuralPass {
namespace {

constexpr auto     Picture = vk::Format::eR16G16B16A16Sfloat; // keeps the precision of 10-bit pictures
constexpr auto     Model   = vk::Format::eR8G8B8A8Unorm;      // what neural rendering takes and gives
constexpr uint32_t Timers  = 8;
constexpr int      Retire  = 64; // pictures until the graphics card has surely finished with old images

struct Image {
	VulkanImage   image;
	vk::ImageView view   = nullptr;
	Dlss::Resource ngx {};
};

struct Set {
	vk::Extent2D   full {};
	vk::Extent2D   small {};
	Image          native, input, output, motion, depth;
	Dlss::Feature* feature = nullptr;
	bool           reset   = true;
	int            left    = Retire;
};

struct State {
	std::unique_ptr<Set>                  set;
	std::vector<std::unique_ptr<Set>>     retired;
	vk::Sampler                           sampler     = nullptr;
	vk::DescriptorSetLayout               descriptors = nullptr;
	vk::PipelineLayout                    layout      = nullptr;
	vk::Pipeline                          pipeline    = nullptr;
	vk::QueryPool                         timers      = nullptr;
	uint64_t                              count       = 0;
	double                                sum_ms      = 0;
	uint32_t                              measured    = 0;
	bool                                  failed      = false; // until the mode is switched off and on again
};

State g_state;

// 0 off, 1 at half size, 2 at full size
int Mode() {
	if (const int menu = GameMenu::NeuralMode(); menu >= 0) {
		return menu;
	}
	static const int start = [] {
		const char* value = std::getenv("SAROS_DLSS5");
		if (value == nullptr) return 0;
		if (std::strcmp(value, "1") == 0 || std::strcmp(value, "perf") == 0) return 1;
		if (std::strcmp(value, "2") == 0 || std::strcmp(value, "quality") == 0) return 2;
		return 0;
	}();
	return start;
}

float Strength() {
	int percent = GameMenu::NeuralStrength();
	if (percent < 0) {
		static const int start = [] {
			const char* value = std::getenv("SAROS_DLSS5_STRENGTH");
			return value == nullptr ? 50 : std::atoi(value);
		}();
		percent = start;
	}
	return static_cast<float>(percent < 0 ? 0 : percent > 100 ? 100 : percent) / 100.0f;
}

void Barrier(vk::CommandBuffer command, vk::Image image, vk::ImageLayout from, vk::ImageLayout to) {
	vk::ImageMemoryBarrier2 barrier {};
	barrier.srcStageMask     = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.srcAccessMask    = vk::AccessFlagBits2::eMemoryWrite;
	barrier.dstStageMask     = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.dstAccessMask    = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
	barrier.oldLayout        = from;
	barrier.newLayout        = to;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image            = image;
	barrier.subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	vk::DependencyInfo dependency {};
	dependency.imageMemoryBarrierCount = 1;
	dependency.pImageMemoryBarriers    = &barrier;
	command.pipelineBarrier2(dependency);
}

void MemoryBarrier(vk::CommandBuffer command) {
	vk::MemoryBarrier2 barrier {};
	barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite;
	barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
	vk::DependencyInfo dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &barrier;
	command.pipelineBarrier2(dependency);
}

void Blit(vk::CommandBuffer command, vk::Image from, vk::ImageLayout from_layout, vk::Extent2D from_size, vk::Image to,
          vk::Extent2D to_size, vk::Filter filter) {
	vk::ImageBlit region {};
	region.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	region.dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	region.srcOffsets[1]  = vk::Offset3D {static_cast<int32_t>(from_size.width), static_cast<int32_t>(from_size.height), 1};
	region.dstOffsets[1]  = vk::Offset3D {static_cast<int32_t>(to_size.width), static_cast<int32_t>(to_size.height), 1};
	command.blitImage(from, from_layout, to, vk::ImageLayout::eGeneral, 1, &region, filter);
}

bool Make(GraphicContext& graphics, Image& out, vk::Format format, vk::Extent2D size, bool written) {
	vk::ImageCreateInfo create {};
	create.sType         = vk::StructureType::eImageCreateInfo;
	create.imageType     = vk::ImageType::e2D;
	create.extent        = vk::Extent3D {size.width, size.height, 1};
	create.mipLevels     = 1;
	create.arrayLayers   = 1;
	create.format        = format;
	create.tiling        = vk::ImageTiling::eOptimal;
	create.initialLayout = vk::ImageLayout::eUndefined;
	create.usage         = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
	               vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;
	create.sharingMode = vk::SharingMode::eExclusive;
	create.samples     = vk::SampleCountFlagBits::e1;
	if (!graphics.CreateImage(create, out.image)) {
		return false;
	}
	vk::ImageViewCreateInfo view {};
	view.image            = out.image.image;
	view.viewType         = vk::ImageViewType::e2D;
	view.format           = format;
	view.subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	if (graphics.device.createImageView(&view, nullptr, &out.view) != vk::Result::eSuccess) {
		return false;
	}
	out.ngx = Dlss::Resource {static_cast<VkImageView>(out.view), static_cast<VkImage>(out.image.image),
	                          {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, static_cast<VkFormat>(format), size.width,
	                          size.height, 0, static_cast<uint8_t>(written)};
	return true;
}

void Free(GraphicContext& graphics, Set& set) {
	Dlss::NrRelease(set.feature);
	set.feature = nullptr;
	for (auto* image: {&set.native, &set.input, &set.output, &set.motion, &set.depth}) {
		if (image->view != nullptr) {
			graphics.device.destroyImageView(image->view, nullptr);
			image->view = nullptr;
		}
		if (image->image.image != nullptr) {
			graphics.DeleteImage(image->image);
		}
	}
}

void Drop() {
	if (g_state.set != nullptr) {
		g_state.set->left = Retire;
		g_state.retired.push_back(std::move(g_state.set));
	}
}

bool CreatePipeline(GraphicContext& graphics) {
	auto device = graphics.device;
	if (g_state.pipeline != nullptr) {
		return true;
	}
	vk::SamplerCreateInfo sampler {};
	sampler.magFilter    = vk::Filter::eLinear;
	sampler.minFilter    = vk::Filter::eLinear;
	sampler.addressModeU = vk::SamplerAddressMode::eClampToEdge;
	sampler.addressModeV = vk::SamplerAddressMode::eClampToEdge;
	sampler.addressModeW = vk::SamplerAddressMode::eClampToEdge;
	const std::array<vk::DescriptorSetLayoutBinding, 3> bindings {{
	    {0, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute},
	    {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
	    {2, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
	}};
	vk::DescriptorSetLayoutCreateInfo descriptors {};
	descriptors.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	descriptors.bindingCount = static_cast<uint32_t>(bindings.size());
	descriptors.pBindings    = bindings.data();
	if (device.createSampler(&sampler, nullptr, &g_state.sampler) != vk::Result::eSuccess ||
	    device.createDescriptorSetLayout(&descriptors, nullptr, &g_state.descriptors) != vk::Result::eSuccess) {
		return false;
	}
	vk::PipelineLayoutCreateInfo layout {};
	layout.setLayoutCount = 1;
	layout.pSetLayouts    = &g_state.descriptors;
	if (device.createPipelineLayout(&layout, nullptr, &g_state.layout) != vk::Result::eSuccess) {
		return false;
	}
	vk::ShaderModuleCreateInfo code {};
	code.codeSize = sizeof(SAROS_NEURAL_COMPOSITE_SPV);
	code.pCode    = SAROS_NEURAL_COMPOSITE_SPV;
	vk::ShaderModule module = nullptr;
	if (device.createShaderModule(&code, nullptr, &module) != vk::Result::eSuccess) {
		return false;
	}
	vk::ComputePipelineCreateInfo create {};
	create.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	create.stage.module = module;
	create.stage.pName  = "main";
	create.layout       = g_state.layout;
	const auto result = device.createComputePipelines(nullptr, 1, &create, nullptr, &g_state.pipeline);
	device.destroyShaderModule(module, nullptr);
	vk::QueryPoolCreateInfo timers {};
	timers.queryType  = vk::QueryType::eTimestamp;
	timers.queryCount = 2 * Timers;
	return result == vk::Result::eSuccess && device.createQueryPool(&timers, nullptr, &g_state.timers) == vk::Result::eSuccess;
}

std::unique_ptr<Set> CreateSet(GraphicContext& graphics, vk::CommandBuffer command, vk::Extent2D full, vk::Extent2D small) {
	auto set   = std::make_unique<Set>();
	set->full  = full;
	set->small = small;
	if (!Make(graphics, set->native, Picture, full, true) || !Make(graphics, set->input, Model, small, false) ||
	    !Make(graphics, set->output, Model, small, true) ||
	    !Make(graphics, set->motion, vk::Format::eR16G16Sfloat, small, false) ||
	    !Make(graphics, set->depth, vk::Format::eR32Sfloat, small, false)) {
		Free(graphics, *set);
		return nullptr;
	}
	for (auto* image: {&set->native, &set->input, &set->output, &set->motion, &set->depth}) {
		Barrier(command, image->image.image, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral);
	}
	const vk::ClearColorValue       zero {};
	const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	for (auto* image: {&set->output, &set->motion, &set->depth}) {
		command.clearColorImage(image->image.image, vk::ImageLayout::eGeneral, &zero, 1, &range);
	}
	for (auto* image: {&set->motion, &set->depth, &set->input}) {
		Barrier(command, image->image.image, vk::ImageLayout::eGeneral, vk::ImageLayout::eShaderReadOnlyOptimal);
	}
	set->feature = Dlss::NrCreate(command, small.width, small.height);
	if (set->feature == nullptr) {
		Free(graphics, *set);
		return nullptr;
	}
	MemoryBarrier(command);
	return set;
}

void Composite(vk::CommandBuffer command, Set& set) {
	const vk::DescriptorImageInfo picture {nullptr, set.native.view, vk::ImageLayout::eGeneral};
	const vk::DescriptorImageInfo before {g_state.sampler, set.input.view, vk::ImageLayout::eShaderReadOnlyOptimal};
	const vk::DescriptorImageInfo after {g_state.sampler, set.output.view, vk::ImageLayout::eGeneral};
	std::array<vk::WriteDescriptorSet, 3> writes {};
	writes[0].dstBinding      = 0;
	writes[0].descriptorCount = 1;
	writes[0].descriptorType  = vk::DescriptorType::eStorageImage;
	writes[0].pImageInfo      = &picture;
	writes[1].dstBinding      = 1;
	writes[1].descriptorCount = 1;
	writes[1].descriptorType  = vk::DescriptorType::eCombinedImageSampler;
	writes[1].pImageInfo      = &before;
	writes[2].dstBinding      = 2;
	writes[2].descriptorCount = 1;
	writes[2].descriptorType  = vk::DescriptorType::eCombinedImageSampler;
	writes[2].pImageInfo      = &after;
	command.bindPipeline(vk::PipelineBindPoint::eCompute, g_state.pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, g_state.layout, 0, static_cast<uint32_t>(writes.size()),
	                             writes.data());
	command.dispatch((set.full.width + 7) / 8, (set.full.height + 7) / 8, 1);
}

void Measure(GraphicContext& graphics, uint32_t slot) {
	if (g_state.count < Timers) {
		return;
	}
	std::array<uint64_t, 4> data {}; // value, available, value, available
	const auto result = graphics.device.getQueryPoolResults(g_state.timers, 2 * slot, 2, sizeof(data), data.data(),
	                                                        2 * sizeof(uint64_t),
	                                                        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWithAvailability);
	if (result != vk::Result::eSuccess || data[1] == 0 || data[3] == 0) {
		return;
	}
	g_state.sum_ms += static_cast<double>(data[2] - data[0]) *
	                  static_cast<double>(graphics.GetPhysicalDeviceProperties().limits.timestampPeriod) / 1e6;
	if (++g_state.measured == 600 && g_state.set != nullptr) {
		Log::WriteToConsoleAndLog(fmt::format("[dlss5] 600 pictures, {:.2f} ms each on the graphics card ({}x{}, strength {:.0f} %)\n",
		                                      g_state.sum_ms / g_state.measured, g_state.set->small.width,
		                                      g_state.set->small.height, Strength() * 100.0f));
		g_state.sum_ms   = 0;
		g_state.measured = 0;
	}
}

}

bool Active() {
	return g_state.set != nullptr || !g_state.retired.empty() || (Mode() != 0 && Dlss::NrReady());
}

void Apply(GraphicContext& graphics, vk::CommandBuffer command, vk::Image picture, vk::Extent2D extent) {
	for (auto it = g_state.retired.begin(); it != g_state.retired.end();) {
		if (--(*it)->left <= 0) {
			Free(graphics, **it);
			it = g_state.retired.erase(it);
		} else {
			++it;
		}
	}
	const int mode = Mode();
	if (mode == 0 || !Dlss::NrReady()) {
		Drop();
		g_state.failed = false;
		return;
	}
	if (g_state.failed || extent.width < 64 || extent.height < 64) {
		return;
	}
	const vk::Extent2D small = mode == 2 ? extent : vk::Extent2D {(extent.width + 1) / 2, (extent.height + 1) / 2};
	if (g_state.set != nullptr && (g_state.set->full != extent || g_state.set->small != small)) {
		Drop();
	}
	if (g_state.set == nullptr) {
		// The old network and its images go first: two at once do not fit next to the game on a 12 GB card.
		if (!g_state.retired.empty()) {
			return;
		}
		if (!CreatePipeline(graphics) || (g_state.set = CreateSet(graphics, command, extent, small)) == nullptr) {
			g_state.failed = true;
			Log::WriteToConsoleAndLog("[dlss5] could not start; off until it is switched off and on again\n");
			return;
		}
		Log::WriteToConsoleAndLog(fmt::format("[dlss5] on: {}x{} for a {}x{} picture, strength {:.0f} %\n", small.width,
		                                      small.height, extent.width, extent.height, Strength() * 100.0f));
	}
	auto& set = *g_state.set;

	const auto slot = static_cast<uint32_t>(g_state.count % Timers);
	Measure(graphics, slot);
	command.resetQueryPool(g_state.timers, 2 * slot, 2);
	MemoryBarrier(command);
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, g_state.timers, 2 * slot);

	Blit(command, picture, vk::ImageLayout::eGeneral, extent, set.native.image.image, extent, vk::Filter::eNearest);
	Barrier(command, set.input.image.image, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral);
	MemoryBarrier(command);
	Blit(command, set.native.image.image, vk::ImageLayout::eGeneral, extent, set.input.image.image, small,
	     vk::Filter::eLinear);
	Barrier(command, set.input.image.image, vk::ImageLayout::eGeneral, vk::ImageLayout::eShaderReadOnlyOptimal);
	const bool done = Dlss::NrEvaluate(command, set.feature, set.input.ngx, set.output.ngx, set.motion.ngx, set.depth.ngx,
	                                   Strength(), set.reset);
	set.reset = false;
	MemoryBarrier(command);
	if (done) {
		Composite(command, set);
		MemoryBarrier(command);
		Blit(command, set.native.image.image, vk::ImageLayout::eGeneral, extent, picture, extent, vk::Filter::eNearest);
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, g_state.timers, 2 * slot + 1);
	g_state.count++;
}

void Destroy(GraphicContext& graphics) {
	Drop();
	for (auto& set: g_state.retired) {
		Free(graphics, *set);
	}
	g_state.retired.clear();
	auto device = graphics.device;
	device.destroyPipeline(g_state.pipeline, nullptr);
	device.destroyPipelineLayout(g_state.layout, nullptr);
	device.destroyDescriptorSetLayout(g_state.descriptors, nullptr);
	device.destroySampler(g_state.sampler, nullptr);
	device.destroyQueryPool(g_state.timers, nullptr);
	g_state.pipeline    = nullptr;
	g_state.layout      = nullptr;
	g_state.descriptors = nullptr;
	g_state.sampler     = nullptr;
	g_state.timers      = nullptr;
	g_state.count       = 0;
	g_state.sum_ms      = 0;
	g_state.measured    = 0;
	g_state.failed      = false;
}

}
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
