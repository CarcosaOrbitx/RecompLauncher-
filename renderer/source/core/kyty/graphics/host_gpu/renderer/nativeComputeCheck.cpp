#include "graphics/host_gpu/renderer/nativeComputeCheck.h"

#include "common/logging/log.h"
#include "gpu_tiler_shaders/rt_check_compare_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/nativeCompute.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <fmt/format.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <tuple>

namespace Libs::Graphics {

namespace {

constexpr uint64_t RegionBytes   = uint64_t {384} << 20u;
constexpr uint64_t MinRegion     = uint64_t {16} << 20u;
constexpr uint64_t OutputAlign   = 256;
constexpr uint32_t ResultBytes   = 32;
constexpr uint32_t CompareGroups = 1024;
constexpr uint32_t SlowerAfter   = 8;  // clean checks before the period is stretched
constexpr uint32_t Stretch       = 8;

struct ComparePush {
	uint32_t count = 0;
	uint32_t slot  = 0;
};

auto OutputOrder(const auto& output) {
	return std::tuple {output.key, output.kind, output.size};
}

void Note(const std::string& line) {
	::Log::WriteToConsoleAndLog(line + "\n");
}

}

NativeComputeCheck::NativeComputeCheck(RenderContext& context): m_context(context) {
	const char* dumps = std::getenv("KYTY_NATIVE_COMPUTE_CHECK_DUMP");
	m_dumps_left      = dumps ? static_cast<uint32_t>(std::strtoul(dumps, nullptr, 10)) : 0u;
	const char* dir   = std::getenv("KYTY_NATIVE_COMPUTE_CHECK_DIR");
	m_dir             = dir && *dir ? dir : "native-check";
	// KYTY_NATIVE_COMPUTE_CHECK_PAIRS=1: every differing check is also read on the CPU as texels of two dwords (the
	// visibility buffer: triangle in the first, depth in the second), to tell a different triangle from a depth that
	// is a few steps off.  The first three checks with a different first dword are dumped.
	const char* pairs = std::getenv("KYTY_NATIVE_COMPUTE_CHECK_PAIRS");
	m_pairs           = pairs != nullptr && *pairs == '1';
	// KYTY_NATIVE_COMPUTE_CHECK_OUTPUTS=1: every differing check is also read on the CPU to count the differing dwords
	// of each output.  KYTY_NATIVE_COMPUTE_CHECK_DUMP_DIFFER=K,E (with OUTPUTS): dump one differing check in E of each
	// program, K dumps in all, so that the dumps come from all along a route.
	const char* by_output = std::getenv("KYTY_NATIVE_COMPUTE_CHECK_OUTPUTS");
	m_by_output           = by_output != nullptr && *by_output == '1';
	if (const char* differ = std::getenv("KYTY_NATIVE_COMPUTE_CHECK_DUMP_DIFFER"); differ != nullptr && m_by_output) {
		char* rest          = nullptr;
		m_differ_dumps_left = static_cast<uint32_t>(std::strtoul(differ, &rest, 10));
		if (rest != nullptr && *rest == ',') {
			m_differ_dump_every = std::max<uint32_t>(1, static_cast<uint32_t>(std::strtoul(rest + 1, nullptr, 10)));
		}
	}
}

NativeComputeCheck::~NativeComputeCheck() {
	const auto device = m_context.GetGraphics().device;
	for (const auto& [translated, twin]: m_twins) {
		if (twin) device.destroyPipeline(twin, nullptr);
	}
	if (m_pipeline) device.destroyPipeline(m_pipeline, nullptr);
	if (m_pipeline_layout) device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	if (m_descriptor_layout) device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
}

bool NativeComputeCheck::Enabled() {
	return NativeCompute::CheckPeriod() != 0;
}

void NativeComputeCheck::Prepare() {
	if (m_ready) return;
	auto& graphics  = m_context.GetGraphics();
	auto& scheduler = m_context.GetCommandScheduler();
	// Slot s holds native vs translated; slot s + m_pending.size() holds before vs translated (what the dispatch
	// changed), so a clean check over outputs the dispatch left as they were is reported as such.
	m_results = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0, AllFlags,
	                                     uint64_t {ResultBytes} * 2 * m_pending.size());
	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = static_cast<uint32_t>(std::size(bindings));
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_descriptor_layout),
	                     "create native check descriptor layout");
	const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(ComparePush)};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &m_descriptor_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push;
	RequireVulkanSuccess(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr, &m_pipeline_layout),
	                     "create native check pipeline layout");
	m_pipeline = CreateComputePipeline(graphics.device, RT_CHECK_COMPARE_SPV, m_pipeline_layout,
	                                   "create native check pipeline");
	m_ready = true;
	Note(fmt::format("[native-check] on: one dispatch in {} of each native target (one in {} after {} clean checks), "
	                 "{} raw dumps to {}",
	                 NativeCompute::CheckPeriod(), uint64_t {NativeCompute::CheckPeriod()} * Stretch, SlowerAfter,
	                 m_dumps_left, m_dir));
}

void NativeComputeCheck::Reserve(uint64_t region) {
	if (region > m_capacity) {
		auto capacity = MinRegion;
		while (capacity < region) capacity <<= 1u;
		auto& graphics  = m_context.GetGraphics();
		auto& scheduler = m_context.GetCommandScheduler();
		if (m_scratch != nullptr) {
			scheduler.DeferHostOperation([retired = std::move(m_scratch)]() mutable { retired.reset(); });
		}
		m_scratch  = std::make_shared<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 3 * capacity);
		m_capacity = capacity;
		Note(fmt::format("[native-check] {} MiB of device memory for checked outputs of up to {} MiB",
		                 (3 * capacity) >> 20u, capacity >> 20u));
	}
	if ((m_dumps_left != 0 || m_pairs || m_by_output) && 2 * m_capacity > m_dump_capacity) {
		auto& graphics  = m_context.GetGraphics();
		auto& scheduler = m_context.GetCommandScheduler();
		if (m_dump != nullptr) {
			scheduler.DeferHostOperation([retired = std::move(m_dump)]() mutable { retired.reset(); });
		}
		m_dump_capacity = 2 * m_capacity;
		m_dump = std::make_shared<Buffer>(graphics, scheduler, MemoryUsage::Download, 0, AllFlags, m_dump_capacity);
	}
}

vk::Pipeline NativeComputeCheck::Sample(const ShaderModule& module, vk::Pipeline translated, vk::PipelineLayout layout,
                                        const CommandBuffer& buffer) {
	if (!Enabled() || m_active || !translated || !layout) return nullptr;
	if (&buffer != &m_context.GetCommandScheduler().Current()) return nullptr;
	const auto twin = NativeCompute::TwinOf(module.module);
	if (!twin.module || twin.target < 0 || NativeCompute::kTargets[twin.target].guest != module.info.shader_hash) {
		return nullptr;
	}
	const auto hash = module.info.shader_hash;
	{
		std::lock_guard lock(m_mutex);
		auto&           program = m_programs[hash];
		const auto      index   = program.dispatches++;
		const uint64_t  period  = NativeCompute::CheckPeriod();
		const auto      every   = program.clean >= SlowerAfter ? period * Stretch : period;
		if (index % every != 0) return nullptr;
	}
	auto found = m_twins.find(static_cast<VkPipeline>(translated));
	if (found == m_twins.end()) {
		auto&                         graphics = m_context.GetGraphics();
		vk::ComputePipelineCreateInfo info {};
		info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
		info.stage.module = twin.module;
		info.stage.pName  = "main";
		info.layout       = layout;
		if (module.info.info.uses_gds) info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
		vk::Pipeline pipeline {};
		const auto   result = graphics.device.createComputePipelines(nullptr, 1, &info, nullptr, &pipeline);
		if (result != vk::Result::eSuccess) pipeline = nullptr;
		Note(fmt::format("[native-check] 0x{:016x} ({}): native twin pipeline {}", hash,
		                 NativeCompute::kTargets[twin.target].label,
		                 pipeline ? "created" : "failed: " + vk::to_string(result)));
		found = m_twins.emplace(static_cast<VkPipeline>(translated), pipeline).first;
	}
	if (!found->second) return nullptr;
	Prepare();
	std::lock_guard lock(m_mutex);
	uint32_t        slot = UINT32_MAX;
	for (uint32_t i = 0; i < m_pending.size(); i++) {
		if (!m_pending[i].busy) {
			slot = i;
			break;
		}
	}
	if (slot == UINT32_MAX) return nullptr;
	m_pending[slot] = {.busy = true, .hash = hash, .index = m_programs[hash].dispatches - 1, .target = twin.target};
	m_slot          = slot;
	m_hash          = hash;
	m_active        = true;
	return found->second;
}

bool NativeComputeCheck::Collect(const PreparedBindings& bindings, std::vector<Output>& outputs,
                                 std::string& reason) const {
	const auto& program  = bindings.runtime->module->info;
	auto&       textures = m_context.GetTextureCache();
	outputs.clear();
	for (const auto& resource: program.info.buffers) {
		if (!resource.written && !resource.atomic) continue;
		const auto index = resource.descriptor_index;
		if (index >= bindings.buffers.size() || index >= bindings.buffer_sources.size()) {
			reason = "writes a buffer without a binding";
			return false;
		}
		const auto& source = bindings.buffer_sources[index];
		const auto& view   = bindings.buffers[index];
		if (source.address == 0 || view.buffer == nullptr || view.range == 0) continue;
		if (view.range == VK_WHOLE_SIZE || view.range < source.size) {
			reason = "writes a buffer without a bounded view";
			return false;
		}
		outputs.push_back({.key = source.address, .size = source.size, .kind = 0, .buffer = view.buffer,
		                   .offset = view.offset + (view.range - source.size),
		                   .layout = fmt::format("buffer bytes={}", source.size)});
	}
	for (uint32_t i = 0; i < program.info.images.size() && i < bindings.images.size(); i++) {
		const auto& binding = bindings.images[i];
		if ((!program.info.images[i].written && !program.info.images[i].atomic) || !binding.image_id) continue;
		auto& image = textures.GetImage(binding.image_id);
		if (image.info.IsDepth() || image.info.samples != 1) {
			reason = "writes a depth or multisampled image";
			return false;
		}
		auto layout = fmt::format("image slot={} vkformat={} guestformat={} extent={}x{}x{} levels={} layers={} tiled={}",
		                          i, static_cast<int>(image.backing.format), static_cast<int>(image.info.pixel_format),
		                          image.info.extent.width, image.info.extent.height, image.info.extent.depth,
		                          image.info.resources.levels, image.info.resources.layers,
		                          unsigned(image.info.IsTiled()));
		for (const auto& copy: image.info.BufferCopies(0)) {
			layout += fmt::format(" copy={}:{}:{}:{}:{}:{}x{}x{}:{}", copy.bufferOffset, copy.bufferRowLength,
			                      copy.bufferImageHeight, copy.imageSubresource.mipLevel,
			                      copy.imageSubresource.baseArrayLayer, copy.imageExtent.width,
			                      copy.imageExtent.height, copy.imageExtent.depth, copy.imageSubresource.layerCount);
		}
		outputs.push_back({.key = image.info.data.address, .size = image.info.LinearSize(), .kind = 1,
		                   .image = binding.image_id.index, .layout = std::move(layout)});
	}
	std::sort(outputs.begin(), outputs.end(),
	          [](const Output& a, const Output& b) { return OutputOrder(a) < OutputOrder(b); });
	outputs.erase(std::unique(outputs.begin(), outputs.end(),
	                          [](const Output& a, const Output& b) { return OutputOrder(a) == OutputOrder(b); }),
	              outputs.end());
	uint64_t at = 0;
	for (auto& output: outputs) {
		output.at = at;
		at += (output.size + OutputAlign - 1) / OutputAlign * OutputAlign;
	}
	if (at == 0) {
		reason = "writes no output";
		return false;
	}
	if (at > RegionBytes) {
		reason = fmt::format("writes {} MiB, more than the {} MiB the check keeps", (at + (1u << 20u) - 1) >> 20u,
		                     RegionBytes >> 20u);
		return false;
	}
	return true;
}

void NativeComputeCheck::Barrier(const CommandRecorder& command) const {
	vk::MemoryBarrier2 barrier {};
	barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
	barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands | vk::PipelineStageFlagBits2::eHost;
	barrier.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite |
	                        vk::AccessFlagBits2::eHostRead;
	vk::DependencyInfo dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &barrier;
	command.pipelineBarrier2(dependency);
}

void NativeComputeCheck::Copy(const CommandRecorder& command, const std::vector<Output>& outputs, uint64_t region,
                              bool restore) {
	auto&      textures = m_context.GetTextureCache();
	const auto scratch  = m_scratch->Handle();
	for (const auto& output: outputs) {
		const auto at = region + output.at;
		if (output.kind == 0) {
			const vk::BufferCopy copy = restore ? vk::BufferCopy {at, output.offset, output.size}
			                                    : vk::BufferCopy {output.offset, at, output.size};
			if (restore) {
				command.copyBuffer(scratch, output.buffer, 1, &copy);
			} else {
				command.copyBuffer(output.buffer, scratch, 1, &copy);
			}
			continue;
		}
		auto&      image  = textures.GetImage(ImageId {output.image});
		const auto copies = image.info.BufferCopies(at);
		if (restore) {
			image.Upload(copies, scratch, at, output.size);
		} else {
			image.Download(copies, scratch, at, output.size);
		}
	}
}

void NativeComputeCheck::Cancel(const std::string& reason) {
	std::lock_guard lock(m_mutex);
	Note(fmt::format("[native-check] 0x{:016x}: dispatch not checked: {}", m_hash, reason));
	m_pending[m_slot].busy = false;
	m_active               = false;
}

void NativeComputeCheck::Before(const PreparedBindings& bindings) {
	if (!m_active) return;
	std::string reason;
	if (!Collect(bindings, m_outputs, reason)) {
		Cancel(reason);
		return;
	}
	m_region = m_outputs.back().at + (m_outputs.back().size + OutputAlign - 1) / OutputAlign * OutputAlign;
	Reserve(m_region);
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	const auto command = scheduler.Current().Handle();
	Barrier(command);
	command.fillBuffer(m_scratch->Handle(), m_capacity, m_region, 0);
	command.fillBuffer(m_scratch->Handle(), 2 * m_capacity, m_region, 0);
	Copy(command, m_outputs, 0, false);
	Barrier(scheduler.Current().Handle());
}

void NativeComputeCheck::AfterNative(const PreparedBindings&) {
	if (!m_active) return;
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	Barrier(scheduler.Current().Handle());
	Copy(scheduler.Current().Handle(), m_outputs, m_capacity, false);
	Barrier(scheduler.Current().Handle());
	Copy(scheduler.Current().Handle(), m_outputs, 0, true);
	Barrier(scheduler.Current().Handle());
}

void NativeComputeCheck::AfterTranslated(const PreparedBindings& bindings) {
	if (!m_active) return;
	m_active = false;
	std::vector<Output> translated;
	std::string         reason;
	bool                same = Collect(bindings, translated, reason) && translated.size() == m_outputs.size();
	for (size_t i = 0; same && i < translated.size(); i++) {
		same = OutputOrder(translated[i]) == OutputOrder(m_outputs[i]);
	}
	if (!same) {
		m_active = true;
		Cancel(reason.empty() ? std::string("the translated pass bound other outputs") : reason);
		return;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	Barrier(scheduler.Current().Handle());
	Copy(scheduler.Current().Handle(), m_outputs, 2 * m_capacity, false);
	const auto command = scheduler.Current().Handle();
	const auto offset  = uint64_t {m_slot} * ResultBytes;
	const auto changed = uint64_t {m_slot + static_cast<uint32_t>(m_pending.size())} * ResultBytes;
	command.fillBuffer(m_results->Handle(), offset, 4, 0);
	command.fillBuffer(m_results->Handle(), offset + 4, 4, 0xffffffffu);
	command.fillBuffer(m_results->Handle(), changed, 4, 0);
	command.fillBuffer(m_results->Handle(), changed + 4, 4, 0xffffffffu);
	Barrier(command);
	const std::array<vk::DescriptorBufferInfo, 3> infos {
	    vk::DescriptorBufferInfo {m_scratch->Handle(), m_capacity, m_region},
	    vk::DescriptorBufferInfo {m_scratch->Handle(), 2 * m_capacity, m_region},
	    vk::DescriptorBufferInfo {m_results->Handle(), 0, VK_WHOLE_SIZE},
	};
	std::array<vk::WriteDescriptorSet, 3> writes {};
	for (uint32_t index = 0; index < writes.size(); index++) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}
	const ComparePush push {.count = static_cast<uint32_t>(m_region / 4), .slot = m_slot};
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pipeline_layout, 0, writes);
	command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(std::min<uint32_t>(CompareGroups, (push.count + 255u) / 256u), 1, 1);
	{
		const std::array<vk::DescriptorBufferInfo, 3> before {
		    vk::DescriptorBufferInfo {m_scratch->Handle(), 0, m_region},
		    vk::DescriptorBufferInfo {m_scratch->Handle(), 2 * m_capacity, m_region},
		    vk::DescriptorBufferInfo {m_results->Handle(), 0, VK_WHOLE_SIZE},
		};
		for (uint32_t index = 0; index < writes.size(); index++) {
			writes[index].pBufferInfo = &before[index];
		}
		const ComparePush changed_push {.count = push.count,
		                                .slot  = m_slot + static_cast<uint32_t>(m_pending.size())};
		command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pipeline_layout, 0, writes);
		command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(changed_push),
		                      &changed_push);
		command.dispatch(std::min<uint32_t>(CompareGroups, (push.count + 255u) / 256u), 1, 1);
	}
	Barrier(command);
	bool dump = false, pairs = false;
	if ((m_dumps_left != 0 || m_pairs || m_by_output) && m_dump != nullptr && 2 * m_region <= m_dump_capacity &&
	    !m_dump_owned.exchange(true)) {
		if (m_dumps_left != 0) {
			m_dumps_left--;
			dump = true;
		}
		pairs = m_pairs || m_by_output;
		const vk::BufferCopy copies[] {{m_capacity, 0, m_region}, {2 * m_capacity, m_region, m_region}};
		command.copyBuffer(m_scratch->Handle(), m_dump->Handle(), 2, copies);
		Barrier(command);
	}
	{
		std::lock_guard lock(m_mutex);
		auto&           pending = m_pending[m_slot];
		pending.dwords          = push.count;
		pending.outputs         = static_cast<uint32_t>(m_outputs.size());
		pending.dump            = dump;
		pending.pairs           = pairs && m_pairs;
		pending.by_output       = pairs && m_by_output;
		pending.layout.clear();
		pending.spans.clear();
		for (const auto& output: m_outputs) {
			pending.spans.push_back({output.key, output.at, output.size});
			pending.layout += fmt::format("output key=0x{:x} at={} size={} {}\n", output.key, output.at, output.size,
			                              output.layout);
		}
	}
	const auto slot = m_slot;
	scheduler.DeferHostOperation([weak = weak_from_this(), slot, dump_buffer = dump || pairs ? m_dump : nullptr] {
		if (const auto self = weak.lock()) {
			self->Finish(slot, dump_buffer.get());
		}
	});
}

void NativeComputeCheck::Finish(uint32_t slot, Buffer* dump) {
	m_results->Invalidate(0, uint64_t {ResultBytes} * 2 * m_pending.size());
	const auto* words   = reinterpret_cast<const uint32_t*>(m_results->Mapped().data() + uint64_t {slot} * ResultBytes);
	const auto  differ  = words[0];
	const auto  first   = words[1];
	const auto  changed = reinterpret_cast<const uint32_t*>(m_results->Mapped().data() +
	                                                        uint64_t {slot + m_pending.size()} * ResultBytes)[0];
	std::lock_guard lock(m_mutex);
	auto        pending = m_pending[slot];
	m_pending[slot].busy = false;
	auto& program        = m_programs[pending.hash];
	program.checks++;
	program.clean = differ == 0 ? program.clean + 1 : 0;
	program.differ += differ;
	program.dwords += pending.dwords;
	program.changed += changed;
	const char* label = pending.target >= 0 ? NativeCompute::kTargets[pending.target].label : "?";
	if (differ != 0) {
		program.differing++;
	}
	if (pending.by_output && dump != nullptr && differ != 0) {
		const uint64_t bytes = pending.dwords * 4;
		dump->Invalidate(0, 2 * bytes);
		const auto* native     = reinterpret_cast<const uint32_t*>(dump->Mapped().data());
		const auto* translated = reinterpret_cast<const uint32_t*>(dump->Mapped().data() + bytes);
		std::string text;
		for (const auto& [key, at, size]: pending.spans) {
			uint64_t count = 0;
			for (uint64_t dword = at / 4, end = std::min<uint64_t>((at + size) / 4, pending.dwords); dword < end; dword++) {
				count += native[dword] != translated[dword] ? 1 : 0;
			}
			program.by_output[key] += count;
			text += fmt::format(" 0x{:x}: {} ({} in all)", key, count, program.by_output[key]);
		}
		Note(fmt::format("[native-check] 0x{:016x} dispatch {} differing dwords by output:{}", pending.hash, pending.index,
		                 text));
		if (m_differ_dumps_left != 0 && (program.differing - 1) % m_differ_dump_every == 0) {
			m_differ_dumps_left--;
			pending.dump = true;
		}
	}
	if (pending.pairs && dump != nullptr && differ != 0) {
		const uint64_t bytes = pending.dwords * 4;
		dump->Invalidate(0, 2 * bytes);
		const auto* native     = reinterpret_cast<const uint32_t*>(dump->Mapped().data());
		const auto* translated = reinterpret_cast<const uint32_t*>(dump->Mapped().data() + bytes);
		uint64_t    low = 0, high = 0, step = 0;
		for (uint64_t at = 0; at + 1 < pending.dwords; at += 2) {
			if (native[at] != translated[at]) {
				low++;
			} else if (native[at + 1] != translated[at + 1]) {
				high++;
				const auto a = native[at + 1], b = translated[at + 1];
				step = std::max<uint64_t>(step, a > b ? a - b : b - a);
			}
		}
		program.low_texels += low;
		program.high_texels += high;
		program.high_step = std::max(program.high_step, step);
		Note(fmt::format("[native-check] 0x{:016x} dispatch {} as texels of two dwords: {} differ in the first dword, {} in "
		                 "the second only (largest step {}); in all {} and {}, largest step {}",
		                 pending.hash, pending.index, low, high, step, program.low_texels, program.high_texels,
		                 program.high_step));
		if (low != 0 && m_pair_dumps_left != 0) {
			m_pair_dumps_left--;
			pending.dump = true;
		}
	}
	Note(fmt::format("[native-check] 0x{:016x} ({}): dispatch {}: {} of {} output dwords differ{}, {} output(s), "
	                 "the dispatch changed {} dwords; {} checks, {} of {} dwords differ in all, {} changed in all",
	                 pending.hash, label, pending.index, differ, pending.dwords,
	                 differ == 0 ? std::string() : fmt::format(" (first at dword {})", first), pending.outputs,
	                 changed, program.checks, program.differ, program.dwords, program.changed));
	if (pending.dump && dump != nullptr) {
		const uint64_t bytes = pending.dwords * 4;
		dump->Invalidate(0, 2 * bytes);
		std::error_code error;
		std::filesystem::create_directories(m_dir, error);
		const auto stem = fmt::format("{}/check-{:016x}-{}", m_dir, pending.hash, pending.index);
		{
			std::ofstream out(stem + ".txt", std::ios::trunc);
			out << fmt::format("hash=0x{:016x} target={} dispatch={} bytes={} differ={} first={}\n", pending.hash, label,
			                   pending.index, bytes, differ, first);
			out << pending.layout;
		}
		std::ofstream native(stem + ".native.bin", std::ios::binary | std::ios::trunc);
		native.write(reinterpret_cast<const char*>(dump->Mapped().data()), static_cast<std::streamsize>(bytes));
		std::ofstream translated(stem + ".translated.bin", std::ios::binary | std::ios::trunc);
		translated.write(reinterpret_cast<const char*>(dump->Mapped().data() + bytes),
		                 static_cast<std::streamsize>(bytes));
		Note(fmt::format("[native-check] dumped {}.*", stem));
	}
	if (dump != nullptr) {
		m_dump_owned.store(false);
	}
}

}
// Saros-Recomp added this file for the December 3, 2026 native compute work.
