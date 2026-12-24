#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/host_gpu/batchedDescriptorProbes.h"
#include "graphics/host_gpu/localVisibilityMask.h"
#include "graphics/host_gpu/nativeCompute.h"
#include "graphics/host_gpu/nativeVisibilityMesh.h"
#include "graphics/host_gpu/nativeGraphics.h"
#include "graphics/host_gpu/meshVertexDecode.h"
#include "graphics/host_gpu/packedWaveExchange.h"
#include "graphics/host_gpu/rasterVertexStores.h"
#include "graphics/host_gpu/tableCompareExchange.h"

#include "common/assert.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace Libs::Graphics {
namespace {

struct FormatMapping {
	Prospero::BufferFormat guest;
	vk::Format             host;
};

constexpr FormatMapping kFormatMappings[] = {
    {Prospero::BufferFormat::k8UNorm, vk::Format::eR8Unorm},
    {Prospero::BufferFormat::k8SNorm, vk::Format::eR8Snorm},
    {Prospero::BufferFormat::k8UScaled, vk::Format::eR8Uscaled},
    {Prospero::BufferFormat::k8SScaled, vk::Format::eR8Sscaled},
    {Prospero::BufferFormat::k8UInt, vk::Format::eR8Uint},
    {Prospero::BufferFormat::k8SInt, vk::Format::eR8Sint},
    {Prospero::BufferFormat::k16UNorm, vk::Format::eR16Unorm},
    {Prospero::BufferFormat::k16SNorm, vk::Format::eR16Snorm},
    {Prospero::BufferFormat::k16UScaled, vk::Format::eR16Uscaled},
    {Prospero::BufferFormat::k16SScaled, vk::Format::eR16Sscaled},
    {Prospero::BufferFormat::k16UInt, vk::Format::eR16Uint},
    {Prospero::BufferFormat::k16SInt, vk::Format::eR16Sint},
    {Prospero::BufferFormat::k16Float, vk::Format::eR16Sfloat},
    {Prospero::BufferFormat::k8_8UNorm, vk::Format::eR8G8Unorm},
    {Prospero::BufferFormat::k8_8SNorm, vk::Format::eR8G8Snorm},
    {Prospero::BufferFormat::k8_8UScaled, vk::Format::eR8G8Uscaled},
    {Prospero::BufferFormat::k8_8SScaled, vk::Format::eR8G8Sscaled},
    {Prospero::BufferFormat::k8_8UInt, vk::Format::eR8G8Uint},
    {Prospero::BufferFormat::k8_8SInt, vk::Format::eR8G8Sint},
    {Prospero::BufferFormat::k32UInt, vk::Format::eR32Uint},
    {Prospero::BufferFormat::k32SInt, vk::Format::eR32Sint},
    {Prospero::BufferFormat::k32Float, vk::Format::eR32Sfloat},
    {Prospero::BufferFormat::k16_16UNorm, vk::Format::eR16G16Unorm},
    {Prospero::BufferFormat::k16_16SNorm, vk::Format::eR16G16Snorm},
    {Prospero::BufferFormat::k16_16UScaled, vk::Format::eR16G16Uscaled},
    {Prospero::BufferFormat::k16_16SScaled, vk::Format::eR16G16Sscaled},
    {Prospero::BufferFormat::k16_16UInt, vk::Format::eR16G16Uint},
    {Prospero::BufferFormat::k16_16SInt, vk::Format::eR16G16Sint},
    {Prospero::BufferFormat::k16_16Float, vk::Format::eR16G16Sfloat},
    {Prospero::BufferFormat::k11_11_10Float, vk::Format::eB10G11R11UfloatPack32},
    {Prospero::BufferFormat::k10_10_10_2UNorm, vk::Format::eA2B10G10R10UnormPack32},
    {Prospero::BufferFormat::k10_10_10_2SNorm, vk::Format::eA2B10G10R10SnormPack32},
    {Prospero::BufferFormat::k10_10_10_2UScaled, vk::Format::eA2B10G10R10UscaledPack32},
    {Prospero::BufferFormat::k10_10_10_2UInt, vk::Format::eA2B10G10R10UintPack32},
    {Prospero::BufferFormat::k8_8_8_8UNorm, vk::Format::eR8G8B8A8Unorm},
    {Prospero::BufferFormat::k8_8_8_8SNorm, vk::Format::eR8G8B8A8Snorm},
    {Prospero::BufferFormat::k8_8_8_8UScaled, vk::Format::eR8G8B8A8Uscaled},
    {Prospero::BufferFormat::k8_8_8_8SScaled, vk::Format::eR8G8B8A8Sscaled},
    {Prospero::BufferFormat::k8_8_8_8UInt, vk::Format::eR8G8B8A8Uint},
    {Prospero::BufferFormat::k8_8_8_8SInt, vk::Format::eR8G8B8A8Sint},
    {Prospero::BufferFormat::k32_32UInt, vk::Format::eR32G32Uint},
    {Prospero::BufferFormat::k32_32SInt, vk::Format::eR32G32Sint},
    {Prospero::BufferFormat::k32_32Float, vk::Format::eR32G32Sfloat},
    {Prospero::BufferFormat::k16_16_16_16UNorm, vk::Format::eR16G16B16A16Unorm},
    {Prospero::BufferFormat::k16_16_16_16SNorm, vk::Format::eR16G16B16A16Snorm},
    {Prospero::BufferFormat::k16_16_16_16UScaled, vk::Format::eR16G16B16A16Uscaled},
    {Prospero::BufferFormat::k16_16_16_16SScaled, vk::Format::eR16G16B16A16Sscaled},
    {Prospero::BufferFormat::k16_16_16_16UInt, vk::Format::eR16G16B16A16Uint},
    {Prospero::BufferFormat::k16_16_16_16SInt, vk::Format::eR16G16B16A16Sint},
    {Prospero::BufferFormat::k16_16_16_16Float, vk::Format::eR16G16B16A16Sfloat},
    {Prospero::BufferFormat::k32_32_32UInt, vk::Format::eR32G32B32Uint},
    {Prospero::BufferFormat::k32_32_32SInt, vk::Format::eR32G32B32Sint},
    {Prospero::BufferFormat::k32_32_32Float, vk::Format::eR32G32B32Sfloat},
    {Prospero::BufferFormat::k32_32_32_32UInt, vk::Format::eR32G32B32A32Uint},
    {Prospero::BufferFormat::k32_32_32_32SInt, vk::Format::eR32G32B32A32Sint},
    {Prospero::BufferFormat::k32_32_32_32Float, vk::Format::eR32G32B32A32Sfloat},
    {Prospero::BufferFormat::k8Srgb, vk::Format::eR8Unorm},
    {Prospero::BufferFormat::k8_8Srgb, vk::Format::eR8G8Unorm},
    {Prospero::BufferFormat::k8_8_8_8Srgb, vk::Format::eR8G8B8A8Srgb},
    {Prospero::BufferFormat::k9_9_9_5Float, vk::Format::eE5B9G9R9UfloatPack32},
    {Prospero::BufferFormat::k5_6_5UNorm, vk::Format::eB5G6R5UnormPack16},
    {Prospero::BufferFormat::k5_5_5_1UNorm, vk::Format::eA1R5G5B5UnormPack16},
    {Prospero::BufferFormat::k1_5_5_5UNorm, vk::Format::eR5G5B5A1UnormPack16},
    {Prospero::BufferFormat::k4_4_4_4UNorm, vk::Format::eR4G4B4A4UnormPack16},
    {Prospero::BufferFormat::kBc1UNorm, vk::Format::eBc1RgbaUnormBlock},
    {Prospero::BufferFormat::kBc1Srgb, vk::Format::eBc1RgbaSrgbBlock},
    {Prospero::BufferFormat::kBc2UNorm, vk::Format::eBc2UnormBlock},
    {Prospero::BufferFormat::kBc2Srgb, vk::Format::eBc2SrgbBlock},
    {Prospero::BufferFormat::kBc3UNorm, vk::Format::eBc3UnormBlock},
    {Prospero::BufferFormat::kBc3Srgb, vk::Format::eBc3SrgbBlock},
    {Prospero::BufferFormat::kBc4UNorm, vk::Format::eBc4UnormBlock},
    {Prospero::BufferFormat::kBc4SNorm, vk::Format::eBc4SnormBlock},
    {Prospero::BufferFormat::kBc5UNorm, vk::Format::eBc5UnormBlock},
    {Prospero::BufferFormat::kBc5SNorm, vk::Format::eBc5SnormBlock},
    {Prospero::BufferFormat::kBc6UFloat, vk::Format::eBc6HUfloatBlock},
    {Prospero::BufferFormat::kBc6SFloat, vk::Format::eBc6HSfloatBlock},
    {Prospero::BufferFormat::kBc7UNorm, vk::Format::eBc7UnormBlock},
    {Prospero::BufferFormat::kBc7Srgb, vk::Format::eBc7SrgbBlock},
};

constexpr auto MakeFormatLookup() {
	constexpr auto kMaxFormat = static_cast<size_t>(Prospero::BufferFormat::kBc7Srgb);
	std::array<vk::Format, kMaxFormat + 1> lookup {};
	lookup.fill(vk::Format::eUndefined);
	for (const auto& mapping: kFormatMappings) {
		lookup[static_cast<size_t>(mapping.guest)] = mapping.host;
	}
	return lookup;
}

constexpr auto kFormatLookup = MakeFormatLookup();

struct RendererPipelineCache {
	vk::PipelineCache     cache = nullptr;
	std::filesystem::path path;
	std::string           signature;
	size_t                saved_size = 0;
};

std::mutex                                          g_renderer_cache_mutex;
std::unordered_map<VkDevice, RendererPipelineCache> g_renderer_caches;

std::string RendererCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	auto sig = fmt::format("KytyRenderer1:{:08x}:{:08x}:{:08x}:", properties.vendorID, properties.deviceID,
	                       properties.driverVersion);
	for (const auto byte: properties.pipelineCacheUUID) {
		sig += fmt::format("{:02x}", byte);
	}
	sig.push_back('\n');
	return sig;
}

void SaveRendererPipelineCacheLocked(vk::Device device, RendererPipelineCache& entry) {
	if (!entry.cache || entry.path.empty()) return;
	size_t size = 0;
	if (device.getPipelineCacheData(entry.cache, &size, nullptr) != vk::Result::eSuccess || size == 0) return;
	if (size == entry.saved_size) return;
	std::vector<uint8_t> bytes(size);
	if (device.getPipelineCacheData(entry.cache, &size, bytes.data()) != vk::Result::eSuccess || size == 0) return;
	std::error_code error;
	if (!entry.path.parent_path().empty()) {
		std::filesystem::create_directories(entry.path.parent_path(), error);
	}
	if (error) return;
	const auto    tmp = entry.path.string() + ".tmp";
	std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
	if (!out) return;
	out.write(entry.signature.data(), static_cast<std::streamsize>(entry.signature.size()));
	out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(size));
	out.close();
	if (!out) {
		std::filesystem::remove(tmp, error);
		return;
	}
	std::filesystem::rename(tmp, entry.path, error);
	if (error) {
		std::filesystem::remove(entry.path, error);
		error.clear();
		std::filesystem::rename(tmp, entry.path, error);
		if (error) {
			std::filesystem::remove(tmp, error);
			return;
		}
	}
	entry.saved_size = size;
}

}

void OpenRendererPipelineCache(vk::Device device, const vk::PhysicalDeviceProperties& properties,
                               const std::filesystem::path& path) {
	if (!device || path.empty()) return;
	const auto           signature = RendererCacheSignature(properties);
	std::vector<uint8_t> initial;
	std::error_code      error;
	if (std::filesystem::is_regular_file(path, error)) {
		std::ifstream in(path, std::ios::binary | std::ios::ate);
		if (in) {
			const auto file_size = in.tellg();
			if (file_size > static_cast<std::streamoff>(signature.size())) {
				in.seekg(0, std::ios::beg);
				std::string file_sig(signature.size(), '\0');
				if (in.read(file_sig.data(), static_cast<std::streamsize>(signature.size())) &&
				    file_sig == signature) {
					initial.resize(static_cast<size_t>(file_size) - signature.size());
					if (!in.read(reinterpret_cast<char*>(initial.data()),
					             static_cast<std::streamsize>(initial.size()))) {
						initial.clear();
					}
				}
			}
		}
	}
	vk::PipelineCacheCreateInfo info {.initialDataSize = initial.size(),
	                                  .pInitialData    = initial.empty() ? nullptr : initial.data()};
	vk::PipelineCache           cache = nullptr;
	if (device.createPipelineCache(&info, nullptr, &cache) != vk::Result::eSuccess && !initial.empty()) {
		info  = {};
		cache = nullptr;
		if (device.createPipelineCache(&info, nullptr, &cache) != vk::Result::eSuccess) {
			cache = nullptr;
		}
	}
	if (cache) {
		const std::scoped_lock lock(g_renderer_cache_mutex);
		const auto [it, inserted] = g_renderer_caches.try_emplace(
		    static_cast<VkDevice>(device), RendererPipelineCache {cache, path, signature, initial.size()});
		if (!inserted) {
			device.destroyPipelineCache(cache, nullptr);
		}
	}
}

void CloseRendererPipelineCache(vk::Device device) {
	if (!device) return;
	const std::scoped_lock lock(g_renderer_cache_mutex);
	const auto             found = g_renderer_caches.find(static_cast<VkDevice>(device));
	if (found == g_renderer_caches.end()) return;
	SaveRendererPipelineCacheLocked(device, found->second);
	device.destroyPipelineCache(found->second.cache, nullptr);
	g_renderer_caches.erase(found);
}

vk::Format VulkanFormat(Prospero::BufferFormat guest_format) {
	const auto index = static_cast<size_t>(guest_format);
	return index < kFormatLookup.size() ? kFormatLookup[index] : vk::Format::eUndefined;
}

void RequireVulkanSuccess(vk::Result result, const char* operation) {
	if (result != vk::Result::eSuccess) {
		EXIT("%s failed: %s (%d)\n", operation, vk::to_string(result).c_str(),
		     static_cast<int>(result));
	}
}

vk::ShaderModule CompileSPV(std::span<const uint32_t> code, vk::Device device) {
	const auto translated = code;
	const auto native     = NativeCompute::Rewrite(code);
	if (!native.empty()) code = native;
	const auto native_mesh = NativeVisibilityMesh::Rewrite(code);
	if (!native_mesh.empty()) code = native_mesh;
	const auto native_graphics = NativeGraphics::Rewrite(code);
	if (!native_graphics.empty()) code = native_graphics;
	const auto local = LocalVisibilityMask::Rewrite(code);
	if (!local.empty()) code = local;
	const auto raster = RasterVertexStores::Rewrite(code);
	if (!raster.empty()) code = raster;
	const auto exchange = TableCompareExchange::Rewrite(code);
	if (!exchange.empty()) code = exchange;
	const auto decode = MeshVertexDecode::Rewrite(code);
	if (!decode.empty()) code = decode;
	const auto probes = BatchedDescriptorProbes::Rewrite(code);
	if (!probes.empty()) code = probes;
	const auto* wave_target = PackedWaveExchange::Match(code);
	const auto packed = wave_target ? PackedWaveExchange::Rewrite(code, *wave_target) : std::vector<uint32_t>{};
	if (wave_target) code = packed;
	vk::ShaderModuleCreateInfo create_info {};
	create_info.codeSize    = code.size_bytes();
	create_info.pCode       = code.data();
	vk::ShaderModule module = nullptr;
	RequireVulkanSuccess(device.createShaderModule(&create_info, nullptr, &module),
	                     "create SPIR-V shader module");
	if (native.empty()) NativeCompute::RegisterTwin(translated, module, device);
	if (!local.empty()) LocalVisibilityMask::LogActivation(local.size());
	if (wave_target) {
		std::fprintf(stderr, "[packed-wave-exchange] compute %016llx scratch_bytes=4096->%u\n",
		             static_cast<unsigned long long>(wave_target->guest), 4096u >> wave_target->shift);
	}
	if (!probes.empty()) {
		std::fprintf(stderr, "[batched-descriptor-probes] compute 89afd9e77dc00730 "
		                     "source=7a11a4b4ccaea4cfad71aec4b64a3dbc words=14544->%zu\n", probes.size());
	}
	if (!raster.empty()) RasterVertexStores::LogActivation();
	if (!decode.empty()) {
		std::fprintf(stderr, "[mesh-vertex-decode] 1093628ba25175e6 mesh "
		                     "source=66beb4e285a6057891f5ac614cd6bb7a words=21578->%zu\n", decode.size());
	}
	if (!exchange.empty()) {
		std::fprintf(stderr, "[table-compare-exchange] 3166f91fc3aaffe7 table words=1786->%zu\n", exchange.size());
	}
	return module;
}

vk::Pipeline CreateComputePipeline(vk::Device device, std::span<const uint32_t> code,
                                   vk::PipelineLayout layout, const char* operation) {
	const auto                    shader = CompileSPV(code, device);
	vk::ComputePipelineCreateInfo create {};
	create.stage.stage    = vk::ShaderStageFlagBits::eCompute;
	create.stage.module   = shader;
	create.stage.pName    = "main";
	create.layout         = layout;
	vk::PipelineCache cache = nullptr;
	{
		const std::scoped_lock lock(g_renderer_cache_mutex);
		if (const auto found = g_renderer_caches.find(static_cast<VkDevice>(device));
		    found != g_renderer_caches.end()) {
			cache = found->second.cache;
		}
	}
	vk::Pipeline pipeline = nullptr;
	const auto   result   = device.createComputePipelines(cache, 1, &create, nullptr, &pipeline);
	device.destroyShaderModule(shader, nullptr);
	RequireVulkanSuccess(result, operation);
	if (cache) {
		const std::scoped_lock lock(g_renderer_cache_mutex);
		if (const auto found = g_renderer_caches.find(static_cast<VkDevice>(device));
		    found != g_renderer_caches.end()) {
			SaveRendererPipelineCacheLocked(device, found->second);
		}
	}
	return pipeline;
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revisions: 2026-11-21, 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
