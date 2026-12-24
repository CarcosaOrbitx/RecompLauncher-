#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/directStencilCopy.h"
#include "graphics/host_gpu/renderer/cache/stencilOwnerTrace.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/cache/compareWriteBack.h"
#endif
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/SarosDispatchTimer.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cstdio>
#if defined(ANYPS5_KYTY)
#include <cstdlib>
#include <string_view>
#endif
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <fmt/format.h>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
constexpr size_t   MaxParkedImages  = 8;
constexpr uint64_t ParkedImageTicks = 2048;
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;
constexpr uint64_t LazyReadbackBytes = 256 * 1024;
constexpr uint64_t PartialDirtyMinSize = uint64_t {8} << 20;
constexpr uint64_t PartialDirtyGranule = uint64_t {256} << 10;
constexpr uint64_t PartialUploadMaxShare = 2;
constexpr uint64_t PartialUploadChunk = uint64_t {64} << 20;
constexpr uint64_t BlockCopyIdleTicks = 120;

[[nodiscard]] bool BlockArrayViewProxyEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_BLOCK_ARRAY_VIEW_PROXY");
		return value == nullptr || std::strcmp(value, "0") != 0;
	}();
	return enabled;
}

[[nodiscard]] bool BlockArrayViewProxyTrace() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_BLOCK_ARRAY_PROXY_TRACE");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

[[nodiscard]] bool IsBlockCompressedVkFormat(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eBc1RgbUnormBlock:
		case vk::Format::eBc1RgbSrgbBlock:
		case vk::Format::eBc1RgbaUnormBlock:
		case vk::Format::eBc1RgbaSrgbBlock:
		case vk::Format::eBc2UnormBlock:
		case vk::Format::eBc2SrgbBlock:
		case vk::Format::eBc3UnormBlock:
		case vk::Format::eBc3SrgbBlock:
		case vk::Format::eBc4UnormBlock:
		case vk::Format::eBc4SnormBlock:
		case vk::Format::eBc5UnormBlock:
		case vk::Format::eBc5SnormBlock:
		case vk::Format::eBc6HUfloatBlock:
		case vk::Format::eBc6HSfloatBlock:
		case vk::Format::eBc7UnormBlock:
		case vk::Format::eBc7SrgbBlock: return true;
		default: return false;
	}
}

[[nodiscard]] bool NeedsBlockArrayViewProxy(const Image& image,
                                            const TextureCache::ImageDesc& desc) noexcept {
	return BlockArrayViewProxyEnabled() &&
	       (desc.type == TextureCache::BindingType::Texture ||
	        desc.type == TextureCache::BindingType::Storage) &&
	       image.info.IsBlock() && image.backing.image_type == vk::ImageType::e2D &&
	       image.backing.samples == 1u && desc.view_info.format != vk::Format::eUndefined &&
	       !IsBlockCompressedVkFormat(desc.view_info.format) &&
	       desc.view_info.layer_count > 1u &&
	       ImageViewOps::FormatsCompatible(image.backing.format, desc.view_info.format);
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : (code == 0x20 || code == 0x10)) {
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

}

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
#if defined(ANYPS5_KYTY)
	const char*            write_back = std::getenv("KYTY_WRITE_BACK_IMAGES");
	const std::string_view write_back_value {write_back == nullptr ? "" : write_back};
	if (!write_back_value.empty() && write_back_value != "0" && write_back_value != "1") {
		EXIT("invalid KYTY_WRITE_BACK_IMAGES: %s (0 or 1)\n", write_back);
	}
	m_readback_first_writes   = m_readback_storage_images;
	m_readback_storage_images = m_readback_storage_images || write_back_value != "0";
#endif
#if defined(ANYPS5_KYTY)
	// KYTY_TEXTURE_GC_TRIGGER_MIB: device memory use from which idle images are freed.
	// KYTY_TEXTURE_GC_AGE: GC ticks an image must stay unused before that first tier frees it (default 16).
	// KYTY_TEXTURE_GC_IDLE_MS: and how long it must stay unused (default 30000, 0 = ticks only).
	// KYTY_TEXTURE_GC_LOG=1: print the thresholds, and every 10 s the memory use and what was freed.
	if (const char* value = std::getenv("KYTY_TEXTURE_GC_TRIGGER_MIB"); value != nullptr && *value != '\0') {
		m_trigger_gc_memory = std::strtoull(value, nullptr, 10) * 1024ull * 1024ull;
		m_custom_trigger_gc = true;
	}
	if (const char* value = std::getenv("KYTY_TEXTURE_GC_AGE"); value != nullptr && *value != '\0') {
		m_gc_base_age = std::max<uint64_t>(1, std::strtoull(value, nullptr, 10));
	}
	if (const char* value = std::getenv("KYTY_TEXTURE_GC_IDLE_MS"); value != nullptr && *value != '\0') {
		m_gc_idle_time = std::chrono::milliseconds(std::strtoull(value, nullptr, 10));
	}
#endif
	if (m_graphics.CanReportMemoryUsage()) {
		UpdateGcThresholds(m_graphics.GetTotalMemoryBudget());
	}
#if defined(ANYPS5_KYTY)
	const char* log = std::getenv("KYTY_TEXTURE_GC_LOG");
	m_gc_log        = log != nullptr && *log != '\0' && *log != '0';
	m_gc_detail     = log != nullptr && *log == '2';
	// KYTY_STALE_TARGETS=1: free large GPU images nobody wrote for KYTY_STALE_TARGET_TICKS (default 120) whose memory a
	// newer GPU write has taken over (CollectStaleTargets); heap entries that pointed at them sleep until they return.
	if (const char* value = std::getenv("KYTY_STALE_TARGETS"); value != nullptr) {
		m_stale_targets = value[0] == '1';
	}
	if (const char* value = std::getenv("KYTY_STALE_TARGET_TICKS"); value != nullptr && *value != '\0') {
		m_stale_ticks = std::max<uint64_t>(std::strtoull(value, nullptr, 10), 16);
	}
	if (m_gc_log) {
		std::fprintf(stderr,
		             "[texture-gc] budget %" PRIu64 " MiB, frees idle images from %" PRIu64 " MiB (age %" PRIu64
		             " ticks, %lld ms), pressure %" PRIu64 " MiB, critical %" PRIu64 " MiB\n",
		             m_graphics.CanReportMemoryUsage() ? m_graphics.GetTotalMemoryBudget() >> 20 : 0,
		             m_trigger_gc_memory >> 20, m_gc_base_age, static_cast<long long>(m_gc_idle_time.count()),
		             m_pressure_gc_memory >> 20, m_critical_gc_memory >> 20);
	}
#endif
}

void TextureCache::UpdateGcThresholds(uint64_t live_budget) noexcept {
	if (live_budget == 0) {
		return;
	}
	constexpr uint64_t MiB                  = 1024ull * 1024;
	constexpr uint64_t CriticalFreeHeadroom = 2496 * MiB;
	constexpr uint64_t PressureFreeHeadroom = 3584 * MiB;
	constexpr uint64_t TriggerFreeHeadroom  = 4864 * MiB;
	m_critical_gc_memory = live_budget > CriticalFreeHeadroom + 2048 * MiB
	                           ? live_budget - CriticalFreeHeadroom
	                           : std::max<uint64_t>(live_budget * 3 / 4, 2048 * MiB);
	m_pressure_gc_memory = live_budget > PressureFreeHeadroom + 1536 * MiB
	                           ? live_budget - PressureFreeHeadroom
	                           : std::max<uint64_t>(live_budget / 2, 1536 * MiB);
	if (m_pressure_gc_memory >= m_critical_gc_memory) {
		m_pressure_gc_memory = m_critical_gc_memory * 3 / 4;
	}
	if (!m_custom_trigger_gc) {
		m_trigger_gc_memory = live_budget > TriggerFreeHeadroom + 1024 * MiB
		                          ? live_budget - TriggerFreeHeadroom
		                          : m_pressure_gc_memory / 2;
		if (m_trigger_gc_memory >= m_pressure_gc_memory) {
			m_trigger_gc_memory = m_pressure_gc_memory * 2 / 3;
		}
	}
}

TextureCache::~TextureCache() {
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	AttachImageVersion(id);
	RegisterImage(id);
	return id;
}

TextureCache::ImageVersions::~ImageVersions() {
	for (auto& chunk: m_chunks) {
		delete chunk.load(std::memory_order_relaxed);
	}
}

std::atomic<uint32_t>& TextureCache::ImageVersions::Counter(uint32_t index) {
	EXIT_IF((index >> kChunkBits) >= kMaxChunks);
	auto& slot  = m_chunks[index >> kChunkBits];
	auto* chunk = slot.load(std::memory_order_acquire);
	if (chunk == nullptr) {
		auto* created = new Chunk {};
		if (slot.compare_exchange_strong(chunk, created, std::memory_order_acq_rel)) {
			chunk = created;
		} else {
			delete created;
		}
	}
	return (*chunk)[index & (kChunkSize - 1)];
}

void TextureCache::AttachImageVersion(ImageId id) {
	auto& image   = m_slot_images[id];
	image.version = &m_image_versions.Counter(id.index);
	image.StateChanged();
}

TextureCache::RegisteredPageCounts::~RegisteredPageCounts() {
	for (auto& leaf: m_leaves) {
		delete leaf.load(std::memory_order_relaxed);
	}
}

void TextureCache::RegisteredPageCounts::Add(size_t page, int32_t delta) {
	auto& slot = m_leaves[page >> kLeafBits];
	auto* leaf = slot.load(std::memory_order_relaxed);
	if (leaf == nullptr) {
		leaf = new Leaf {};
		slot.store(leaf, std::memory_order_release);
	}
	(*leaf)[page & (kLeafSize - 1)].fetch_add(static_cast<uint32_t>(delta),
	                                          std::memory_order_release);
}

bool TextureCache::RegisteredPageCounts::Any(size_t first, size_t last_exclusive) const noexcept {
	for (auto page = first; page < last_exclusive; page++) {
		const auto* leaf = m_leaves[page >> kLeafBits].load(std::memory_order_acquire);
		if (leaf != nullptr &&
		    (*leaf)[page & (kLeafSize - 1)].load(std::memory_order_acquire) != 0) {
			return true;
		}
	}
	return false;
}

bool TextureCache::IsSampledImageCurrent(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	if (m_scheduler.Current().IsInvalid() || desc.type != BindingType::Texture ||
	    desc.info.data.Empty() || desc.info.IsDepth() || desc.info.HasMetadata() ||
	    desc.info.HasStencil() || desc.info.tile_mode == Prospero::TileMode::kDepth) {
		return false;
	}
	auto* image = m_slot_images.try_get(id);
	if (image == nullptr || !image->registered || image->depth_id || image->binding.needs_rebind ||
	    image->info.IsDepth() || image->info.HasMetadata() || image->info.HasStencil() ||
	    !SameBacking(image->info, desc.info, true) || !(image->info.resources == desc.info.resources)) {
		return false;
	}
	TouchImage(*image);
	return true;
}

bool TextureCache::IsSampledImageCurrent(ImageId id, const ImageDesc& desc, bool storage_dcc) {
	std::scoped_lock lock {m_lock};
	const bool dcc = (desc.type == BindingType::Texture || (storage_dcc && desc.type == BindingType::Storage)) &&
	                 desc.info.metadata.kind == ImageMetadataKind::Dcc;
	if (m_scheduler.Current().IsInvalid() || (desc.type != BindingType::Texture && desc.type != BindingType::Storage) ||
	    desc.info.data.Empty() || desc.info.IsDepth() || (desc.info.HasMetadata() && !dcc) || desc.info.HasStencil() ||
	    desc.info.tile_mode == Prospero::TileMode::kDepth) {
		return false;
	}
	auto* image = m_slot_images.try_get(id);
	if (image == nullptr || !image->registered || image->depth_id || image->binding.needs_rebind || image->info.IsDepth() ||
	    (image->info.HasMetadata() && !dcc) || image->info.HasStencil() || !SameBacking(image->info, desc.info, true) ||
	    !(image->info.resources == desc.info.resources)) {
		return false;
	}
	if (dcc) {
		const auto& held = image->info.metadata;
		const auto& want = desc.info.metadata;
		if (held.kind != want.kind || !(held.range == want.range) || held.compression != want.compression) {
			return false;
		}
		if (!ColorClearSettled(desc)) {
			return false;
		}
	}
	TouchImage(*image);
	return true;
}

bool TextureCache::ColorClearSettled(const ImageDesc& desc) {
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	if ((desc.info.metadata.kind != ImageMetadataKind::Dcc && desc.info.metadata.kind != ImageMetadataKind::Cmask) ||
	    range.size == 0 || view.level_count != 1) {
		return true;
	}
	const auto         layers            = desc.info.TransferLayers();
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 || range.size % layers != 0 ||
	    (range.size / layers) % MetadataBlockSize != 0) {
		return false;
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : view.base_layer;
	const auto count = volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		return false;
	}
	const auto     slice_size = range.size / layers;
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers, desc.info.bytes_per_block,
		                     desc.info.resources.levels, desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return true;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset, slice_size * (count - 1) + mip.size};
	vk::ClearColorValue clear {};
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		uint32_t keys = 0;
		for (uint32_t key = 0; key < TileManager::ColorClearSlots; key++) {
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 4u), clear)) {
				keys |= 1u << key;
			}
		}
		for (uint32_t slice = 0; slice < count; slice++) {
			if (!m_buffer_cache.IsColorMetadataChecked(viewed.address + slice_size * slice, mip.size, keys)) {
				return false;
			}
		}
		NoteSettledMetadata(viewed);
		return true;
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		uint8_t code = 0;
		if (!LibKernel::Memory::TryReadBacking(viewed.address + slice_size * slice, &code, sizeof(code)) ||
		    DecodeColorClear(desc, code, clear)) {
			return false;
		}
	}
	NoteSettledMetadata(viewed);
	return true;
}

void TextureCache::NoteSettledMetadata(GuestRange range) {
	std::scoped_lock lock {m_settled_lock};
	for (const auto& held: m_settled_ranges) {
		if (held.address <= range.address && range.End() <= held.End()) return;
	}
	if (m_settled_ranges.size() >= MaxSettledMetadata) {
		m_settled_ranges.clear();
		m_settled_begin.store(UINT64_MAX, std::memory_order_release);
		m_settled_end.store(0, std::memory_order_release);
		for (auto& word: m_settled_granules) word.store(0, std::memory_order_relaxed);
		m_color_clear_epoch.fetch_add(1, std::memory_order_acq_rel);
	}
	for (auto granule = range.address >> SettledGranuleBits; granule <= (range.End() - 1) >> SettledGranuleBits; ++granule) {
		const auto bit = granule & 4095u;
		m_settled_granules[bit >> 6u].fetch_or(uint64_t {1} << (bit & 63u), std::memory_order_release);
	}
	m_settled_ranges.push_back(range);
	if (range.address < m_settled_begin.load(std::memory_order_relaxed))
		m_settled_begin.store(range.address, std::memory_order_release);
	if (range.End() > m_settled_end.load(std::memory_order_relaxed))
		m_settled_end.store(range.End(), std::memory_order_release);
}

void TextureCache::ForgetSettledMetadata(uint64_t vaddr, uint64_t size) {
	std::scoped_lock lock {m_settled_lock};
	const auto before = m_settled_ranges.size();
	std::erase_if(m_settled_ranges, [&](const GuestRange& held) { return held.address < vaddr + size && vaddr < held.End(); });
	if (m_settled_ranges.size() == before) return;
	uint64_t begin = UINT64_MAX;
	uint64_t end   = 0;
	for (const auto& held: m_settled_ranges) {
		begin = std::min(begin, held.address);
		end   = std::max(end, held.End());
	}
	m_settled_begin.store(begin, std::memory_order_release);
	m_settled_end.store(end, std::memory_order_release);
	m_color_clear_epoch.fetch_add(1, std::memory_order_acq_rel);
	m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
}

bool TextureCache::IsTargetCurrent(ImageId id, const ImageInfo& requested) {
	std::scoped_lock lock {m_lock};
	ImageId last {};
	ForEachImageInRegion(requested.data.address, requested.data.size, [&](ImageId candidate, Image& image) {
		if (SameBacking(image.info, requested, false)) {
			last = candidate;
		}
	});
	const auto* target = m_slot_images.try_get(id);
	if (target == nullptr || !target->registered) {
		return false;
	}
	return last == (SameBacking(target->info, requested, false) ? id : ImageId {});
}

bool TextureCache::HasImageStartingAt(uint64_t address) {
	std::scoped_lock lock {m_lock};
	bool found = false;
	ForEachImageInRegion(address, 1, [&](ImageId, Image& image) {
		found = found || (image.registered && image.info.data.address == address);
	});
	return found;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
		m_registered_pages.Add(page, 1);
	});
	image.registered = true;
	++image.registrations;
	if (PartialDirtyCandidate(image)) {
		image.partial_candidate = true;
		m_partial_candidates.fetch_add(1, std::memory_order_relaxed);
	}
	image.StateChanged();
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	const auto epoch = ++m_image_set_epoch;
	m_image_set_changes[epoch % ImageSetChangeHistory] = {image.info.data.address,
	                                                      image.info.data.size};
	ForEachPage(image.info.data.address, image.info.data.size,
	            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
	m_total_used_memory += image.AccountedSize();
	if (GuestGpu::IsGpuThread() && m_buffer_cache.HasAliasedBuffers()) {
		m_buffer_cache.OnImageRegistered(data.address, data.size);
	}
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.HeapChanged();
	UntrackImage(id);
	if (image.partial_candidate) {
		image.partial_candidate = false;
		m_partial_candidates.fetch_sub(1, std::memory_order_relaxed);
	}
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
		m_registered_pages.Add(page, -1);
	});
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= image.AccountedSize();
	image.registered = false;
	const auto epoch = ++m_image_set_epoch;
	m_image_set_changes[epoch % ImageSetChangeHistory] = {image.info.data.address,
	                                                      image.info.data.size};
	ForEachPage(image.info.data.address, image.info.data.size,
	            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
}

uint64_t TextureCache::ImageEpochInRegion(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	return ImageEpochInRegionUnlocked(address, size);
}

uint64_t TextureCache::ImageEpochInRegionUnlocked(uint64_t address, uint64_t size) const {
	ImagePageTable::PageRange pages {};
	if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
		return UINT64_MAX;
	}
	uint64_t epoch = 0;
	ForEachPage(address, size, [&](uint64_t page) {
		if (const auto* page_epoch = m_image_page_epochs.Find(page)) {
			epoch = std::max(epoch, *page_epoch);
		}
	});
	return epoch;
}

size_t TextureCache::ExactLookupSlot(const ImageInfo& info) noexcept {
	uint64_t hash = info.data.address * 0x9e3779b97f4a7c15ull;
	hash ^= (info.data.size + static_cast<uint64_t>(info.pixel_format)) * 0xc2b2ae3d27d4eb4full;
	hash ^= (static_cast<uint64_t>(info.extent.width) << 32u | info.extent.height) *
	        0x165667b19e3779f9ull;
	return static_cast<size_t>(hash >> 32u) % ExactLookupWays;
}

void TextureCache::DeleteImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	DisarmLazyReadback(image);
	ReleaseDepthCopies(id);
	ReleaseStencilCopies(id);
	ReleaseBlockCopies(id);
	ReleaseDepthFeedbackCopy(id);
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			FreeImage(association);
		}
	}
	m_download_images.erase(id);
	m_download_image_count.store(static_cast<uint32_t>(m_download_images.size()), std::memory_order_release);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto metadata = m_surface_metas.find(image.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == id) {
			m_surface_metas.erase(metadata);
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::ReleaseDepthFeedbackCopy(ImageId depth_id) {
	const auto found = m_depth_feedback_copies.find(depth_id);
	if (found == m_depth_feedback_copies.end()) {
		return;
	}
	const auto copy_id = found->second;
	m_depth_feedback_copies.erase(found);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
	} else {
		m_slot_images.erase(copy_id);
	}
}

ImageId TextureCache::CopyDepthForFeedback(ImageId depth_id, const ImageSubresourceRange& range,
                                           vk::ImageAspectFlags aspects) {
	if (const auto found = m_depth_feedback_copies.find(depth_id);
	    found != m_depth_feedback_copies.end()) {
		const auto& depth = m_slot_images[depth_id].backing;
		const auto& copy  = m_slot_images[found->second].backing;
		if (copy.format != depth.format || copy.extent != depth.extent ||
		    copy.mip_levels != depth.mip_levels || copy.layers != depth.layers ||
		    copy.samples != depth.samples) {
			ReleaseDepthFeedbackCopy(depth_id);
		}
	}
	auto [entry, inserted] = m_depth_feedback_copies.try_emplace(depth_id);
	if (inserted) {
		auto info     = m_slot_images[depth_id].info;
		info.data     = {};
		info.stencil  = {};
		info.metadata = {};
		entry->second = m_slot_images.insert(m_graphics, m_scheduler, info);
		AttachImageVersion(entry->second);
	}
	auto& depth = m_slot_images[depth_id];
	auto& copy  = m_slot_images[entry->second];
	EXIT_IF(range.base_level + range.level_count > depth.backing.mip_levels ||
	        range.base_layer + range.layer_count > depth.backing.layers);
	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	depth.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, range,
	              command);
	copy.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, range,
	             command);
	std::vector<vk::ImageCopy> copies;
	for (const auto aspect: {vk::ImageAspectFlagBits::eDepth, vk::ImageAspectFlagBits::eStencil}) {
		if (!(aspects & aspect)) {
			continue;
		}
		for (uint32_t level = range.base_level; level < range.base_level + range.level_count;
		     level++) {
			vk::ImageCopy region {};
			region.srcSubresource = {aspect, level, range.base_layer, range.layer_count};
			region.dstSubresource = region.srcSubresource;
			region.extent = vk::Extent3D {std::max(depth.backing.extent.width >> level, 1u),
			                              std::max(depth.backing.extent.height >> level, 1u), 1u};
			copies.push_back(region);
		}
	}
	if (!copies.empty()) {
		command.copyImage(depth.backing.image, vk::ImageLayout::eTransferSrcOptimal,
		                  copy.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                  static_cast<uint32_t>(copies.size()), copies.data());
	}
	return entry->second;
}

void TextureCache::FreeImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.IsGpuModified()) {
		NoteDiscardedTarget(id, image);
		for (const auto association: image.stencil_ids) {
			NoteDiscardedTarget(association, m_slot_images[association]);
		}
	}
	image.ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::NoteDiscardedTarget(ImageId id, const Image& image) {
	if (!IsTargetImage(image) || image.info.data.Empty() || m_download_images.contains(id) ||
	    m_readback_consumers.contains(ReadbackConsumerKey(image.info))) {
		return;
	}
	m_discarded_targets[m_discarded_next] = {image.info.data.address, image.info.data.End(),
	                                         m_gc_tick};
	m_discarded_next                      = (m_discarded_next + 1) % DiscardedTargetCount;
}

bool TextureCache::IsTargetImage(const Image& image) noexcept {
	return image.usage.render_target || image.info.IsDepth() ||
	       image.info.pixel_format == vk::Format::eS8Uint;
}

bool TextureCache::WasDiscardedTarget(const Image& image) const {
	constexpr uint64_t MaxAgeTicks = 4;
	const auto         begin       = image.info.data.address;
	const auto         end         = image.info.data.End();
	return std::ranges::any_of(m_discarded_targets, [&](const DiscardedTarget& target) {
		return target.end != 0 && target.begin <= begin && end <= target.end &&
		       target.tick + MaxAgeTicks >= m_gc_tick;
	});
}

void TextureCache::PinImage(ImageId id) {
	if (auto* image = m_slot_images.try_get(id); image != nullptr) {
		image->table_pins++;
	}
}

void TextureCache::UnpinImage(ImageId id) {
	if (auto* image = m_slot_images.try_get(id); image != nullptr && image->table_pins != 0) {
		image->table_pins--;
	}
}

void TextureCache::TouchImage(Image& image) {
	if (image.registered && image.lru_tick < m_gc_tick) {
		image.lru_tick = m_gc_tick;
		m_lru_cache.Touch(image.lru_id, m_gc_tick);
	}
}

namespace {

// KYTY_FLOAT_SMALL_IMAGES=1: an image of at most FloatMaxBytes inside one page, whose page the game wrote beside it
// FloatCycles times, is compared with guest memory instead of write-protected again.
constexpr uint64_t FloatMaxBytes  = 256;
constexpr uint8_t  FloatCycles    = 2;
constexpr size_t   FloatMaxImages = 512;

bool FloatSmallImages() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_FLOAT_SMALL_IMAGES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

struct FloatCensus {
	std::atomic<uint64_t> started {0}, changed {0}, left {0}, compares {0}, uses {0}, polls {0};
	// Why an image on a shared page did not float: 0 size, 1 two pages, 2 kind of image, 3 dirty or modified,
	// 4 read back, 5 not fully tracked, 6 too few cycles yet, 7 list full, 8 unreadable.
	std::array<std::atomic<uint64_t>, 9> refused {};
};
FloatCensus g_float;

}

bool TextureCache::TryFloatImage(ImageId id, Image& image) {
	if (image.floating) {
		return true;
	}
	const auto& info = image.info;
	if (!FloatSmallImages()) {
		return false;
	}
	const auto refuse = [](size_t reason) {
		g_float.refused[reason].fetch_add(1, std::memory_order_relaxed);
		return false;
	};
	if (info.data.size == 0 || info.data.size > FloatMaxBytes) {
		return refuse(0);
	}
	if (Common::AlignDown(info.data.address, TRACKER_PAGE_SIZE) !=
		Common::AlignDown(info.data.End() - 1u, TRACKER_PAGE_SIZE)) {
		return refuse(1);
	}
	if (!image.registered || image.depth_id || !image.stencil_ids.empty() || image.backing.image == nullptr ||
		info.IsDepth() || info.HasMetadata() || info.HasStencil() ||
		info.metadata.compression != VideoOutCompression::Uncompressed || image.usage.render_target ||
		image.usage.video_out) {
		return refuse(2);
	}
	if (image.IsCpuDirty() || image.IsBufferModified() || image.IsGpuModified()) {
		return refuse(3);
	}
	if (image.readback_begin != 0 || m_download_images.contains(id)) {
		return refuse(4);
	}
	if (!image.untracked_holes.empty() || image.track_addr != info.data.address ||
		image.track_addr_end != info.data.End()) {
		return refuse(5);
	}
	if (image.float_cycles < FloatCycles) {
		image.float_cycles++;
		return refuse(6);
	}
	if (m_floating.size() >= FloatMaxImages) {
		return refuse(7);
	}
	if (image.float_bytes == nullptr) {
		image.float_bytes = std::make_unique<uint8_t[]>(FloatMaxBytes);
	}
	// The page is still write-protected here and the image is clean: these bytes are what the GPU image holds.
	if (!LibKernel::Memory::TryReadBacking(info.data.address, image.float_bytes.get(), info.data.size)) {
		return refuse(8);
	}
	image.float_hash = image.HashGuestEdges();
	UntrackImage(id);
	image.floating = true;
	const auto at = std::ranges::lower_bound(m_floating, info.data.address, {}, &FloatingImage::address);
	m_floating.insert(at, {id, image.serial, info.data.address});
	m_floating_count.store(static_cast<uint32_t>(m_floating.size()), std::memory_order_relaxed);
	g_float.started.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool TextureCache::FloatingUnchanged(const Image& image) const {
	const auto& data  = image.info.data;
	const auto* bytes = LibKernel::Memory::FindBackingPointer(data.address, data.size);
	g_float.uses.fetch_add(1, std::memory_order_relaxed);
	return bytes != nullptr && std::memcmp(bytes, image.float_bytes.get(), data.size) == 0;
}

void TextureCache::PollFloatingImages() {
	if (Common::FrameCensus::Enabled() &&
		(g_float.polls.fetch_add(1, std::memory_order_relaxed) & 65535u) == 65535u) {
		const auto take = [](std::atomic<uint64_t>& value) {
			return static_cast<unsigned long long>(value.exchange(0, std::memory_order_relaxed));
		};
		std::fprintf(stderr,
					 "[float-images] 65536 polls: %zu floating now, %llu started, %llu changed, %llu left otherwise, "
					 "%llu compares in polls, %llu at a use; refused: size %llu, two pages %llu, kind %llu, dirty %llu, "
					 "read back %llu, tracking %llu, cycles %llu, full %llu, unreadable %llu\n",
					 static_cast<size_t>(m_floating_count.load(std::memory_order_relaxed)), take(g_float.started),
					 take(g_float.changed), take(g_float.left), take(g_float.compares), take(g_float.uses),
					 take(g_float.refused[0]), take(g_float.refused[1]), take(g_float.refused[2]),
					 take(g_float.refused[3]), take(g_float.refused[4]), take(g_float.refused[5]),
					 take(g_float.refused[6]), take(g_float.refused[7]), take(g_float.refused[8]));
	}
	if (m_floating_count.load(std::memory_order_relaxed) == 0) {
		return;
	}
	// The backing view is never protected: comparing through it costs no fault and no copy.
	std::scoped_lock lock {m_lock};
	uint64_t         compares = 0;
	std::erase_if(m_floating, [&](const FloatingImage& entry) {
		auto* image = m_slot_images.try_get(entry.id);
		if (image == nullptr || image->serial != entry.serial || !image->floating) {
			g_float.left.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
		const auto& data  = image->info.data;
		const auto* bytes = LibKernel::Memory::FindBackingPointer(data.address, data.size);
		compares++;
		if (bytes != nullptr && std::memcmp(bytes, image->float_bytes.get(), data.size) == 0) {
			return false;
		}
		image->EndFloating();
		g_float.changed.fetch_add(1, std::memory_order_relaxed);
		return true;
	});
	m_floating_count.store(static_cast<uint32_t>(m_floating.size()), std::memory_order_relaxed);
	g_float.compares.fetch_add(compares, std::memory_order_relaxed);
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	image.EndFloating();
	RetrackHoles(image);
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		image.track_addr     = image_begin;
		image.track_addr_end = image_end;
		image.StateChanged();
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
		return;
	}
	if (image_begin < image.track_addr) {
		TrackImageHead(id);
	}
	if (image.track_addr_end < image_end) {
		TrackImageTail(id);
	}
}

void TextureCache::TrackImageHead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	if (image_begin == image.track_addr) {
		return;
	}
	if (!image.IsTracked() || image_begin > image.track_addr) {
		EXIT("TextureCache: invalid image head tracking range\n");
	}
	const auto size  = image.track_addr - image_begin;
	image.track_addr = image_begin;
	image.StateChanged();
	m_page_manager.UpdatePageWatchers<true>(image_begin, size);
}

void TextureCache::TrackImageTail(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_end = image.info.data.End();
	if (image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked() || image.track_addr_end > image_end) {
		EXIT("TextureCache: invalid image tail tracking range\n");
	}
	const auto address   = image.track_addr_end;
	const auto size      = image_end - address;
	image.track_addr_end = image_end;
	image.StateChanged();
	m_page_manager.UpdatePageWatchers<true>(address, size);
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.EndFloating();
	image.DropPartialDirty();
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	image.StateChanged();
	if (!image.untracked_holes.empty()) {
		const auto holes = std::move(image.untracked_holes);
		image.untracked_holes.clear();
		auto       cursor = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto end    = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
		for (const auto& [hole_begin, hole_end]: holes) {
			if (cursor < hole_begin) {
				m_page_manager.UpdatePageWatchers<false>(cursor, hole_begin - cursor);
			}
			cursor = std::max(cursor, hole_end);
		}
		if (cursor < end) {
			m_page_manager.UpdatePageWatchers<false>(cursor, end - cursor);
		}
		return;
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImagePages(Image& image, uint64_t begin, uint64_t end) {
	const auto tracked_begin = Common::AlignDown(image.track_addr, TRACKER_PAGE_SIZE);
	const auto tracked_end   = Common::AlignUp(image.track_addr_end, TRACKER_PAGE_SIZE);
	begin = std::max(begin, tracked_begin);
	end   = std::min(end, tracked_end);
	if (begin >= end) {
		return;
	}
	auto cursor = begin;
	for (const auto& [hole_begin, hole_end]: image.untracked_holes) {
		if (hole_end <= cursor) {
			continue;
		}
		if (hole_begin >= end) {
			break;
		}
		if (cursor < hole_begin) {
			m_page_manager.UpdatePageWatchers<false>(cursor, hole_begin - cursor);
		}
		cursor = std::max(cursor, hole_end);
	}
	if (cursor < end) {
		m_page_manager.UpdatePageWatchers<false>(cursor, end - cursor);
	}
	Image::AddRange(image.untracked_holes, begin, end);
	image.StateChanged();
}

void TextureCache::RetrackHoles(Image& image) {
	if (image.untracked_holes.empty()) {
		return;
	}
	if (!image.IsTracked()) {
		EXIT("TextureCache: untracked image keeps page holes\n");
	}
	for (const auto& [hole_begin, hole_end]: image.untracked_holes) {
		m_page_manager.UpdatePageWatchers<true>(hole_begin, hole_end - hole_begin);
	}
	image.untracked_holes.clear();
	image.StateChanged();
}

bool TextureCache::PartialDirtyCandidate(const Image& image) {
	const auto& info = image.info;
	return info.data.size >= PartialDirtyMinSize && !image.depth_id &&
	       image.backing.image != nullptr &&
	       info.metadata.compression == VideoOutCompression::Uncompressed &&
	       !image.usage.render_target && !image.usage.video_out &&
	       (!info.IsDepth() || (info.resources.levels == 1 &&
	                            DepthAspectTransferBytes(info.pixel_format) == info.bytes_per_block &&
	                            Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block)) &&
	       info.LayersTransferable();
}

bool TextureCache::TryInvalidatePartial(Image& image, uint64_t address, uint64_t size,
                                        uint64_t granule) {
	const auto& info = image.info;
	if (!PartialDirtyCandidate(image) || !image.registered || !image.IsTracked() ||
	    image.track_addr != info.data.address || image.track_addr_end != info.data.End() ||
	    !image.CanTakePartialDirty() || image.IsBufferModified() || image.IsGpuModified()) {
		return false;
	}
	const auto base  = info.data.address;
	const auto first = std::max(address, base) - base;
	const auto last  = std::min(address + size, info.data.End()) - base;
	if (first >= last || last - first > info.data.size / PartialUploadMaxShare) {
		return false;
	}
	const auto granule_begin = base + first / granule * granule;
	const auto granule_end =
	    base + std::min(info.data.size, ((last - 1) / granule + 1) * granule);
	const auto page_begin = Common::AlignDown(granule_begin, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(granule_end, TRACKER_PAGE_SIZE);
	image.InvalidateCpuWritePartial(std::max(page_begin, base), std::min(page_end, info.data.End()));
	UntrackImagePages(image, page_begin, page_end);
	return true;
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	if (!image.untracked_holes.empty()) {
		UntrackImage(id);
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	if (!image.untracked_holes.empty()) {
		UntrackImage(id);
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                     info.extent.depth * info.resources.layers;
	if (info.IsTiled() ? m_readback_tiled_images && texels <= SmallTiledReadbackTexels
	                   : m_readback_linear_images) {
		if (!info.IsTiled() && info.data.size >= LazyReadbackBytes &&
		    !m_readback_consumers.contains(ReadbackConsumerKey(info))) {
			ArmLazyReadback(image);
			return;
		}
		m_download_images.insert(id);
		m_download_image_count.store(static_cast<uint32_t>(m_download_images.size()), std::memory_order_release);
	}
}

uint64_t TextureCache::ReadbackConsumerKey(const ImageInfo& info) noexcept {
	return info.data.address ^ (info.data.size * 0x9e3779b97f4a7c15ull);
}

void TextureCache::ArmLazyReadback(Image& image) {
	if (image.readback_begin != 0) {
		return;
	}
	const auto begin     = Common::AlignDown(image.info.data.address, TRACKER_PAGE_SIZE);
	const auto end       = Common::AlignUp(image.info.data.End(), TRACKER_PAGE_SIZE);
	image.readback_begin = begin;
	image.readback_end   = end;
	m_lazy_images.fetch_add(1, std::memory_order_relaxed);
	m_page_manager.UpdatePageWatchers<true, true>(begin, end - begin);
}

void TextureCache::DisarmLazyReadback(Image& image) {
	if (image.readback_begin == 0) {
		return;
	}
	const auto begin     = image.readback_begin;
	const auto end       = image.readback_end;
	image.readback_begin = 0;
	image.readback_end   = 0;
	m_lazy_images.fetch_sub(1, std::memory_order_relaxed);
	m_page_manager.UpdatePageWatchers<false, true>(begin, end - begin);
}

void TextureCache::FlushLazyReadback(uint64_t address, uint64_t size) {
	if (m_lazy_images.load(std::memory_order_relaxed) == 0) {
		return;
	}
	std::vector<std::pair<ImageId, uint64_t>> armed;
	{
		std::scoped_lock lock {m_lock};
		const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
		ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId id, Image& image) {
			if (image.readback_begin != 0 && image.readback_begin < address + size &&
			    address < image.readback_end) {
				armed.emplace_back(id, image.serial);
			}
		});
	}
	if (armed.empty()) {
		return;
	}
	m_scheduler.Context().GetGpu().SendUrgentCommandSync(
	    [this, armed = std::move(armed)] { FlushLazyImages(armed); }, false);
}

void TextureCache::FlushLazyImages(std::span<const std::pair<ImageId, uint64_t>> images) {
	bool downloaded = false;
	{
		std::scoped_lock lock {m_lock};
		for (const auto& [id, serial]: images) {
			auto* image = m_slot_images.try_get(id);
			if (image == nullptr || image->serial != serial || image->readback_begin == 0) {
				continue;
			}
			m_readback_consumers.insert(ReadbackConsumerKey(image->info));
			if (image->IsGpuModified() && DownloadImageMemory(id)) {
				downloaded = true;
			}
		}
	}
	if (downloaded) {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
	}
	std::scoped_lock lock {m_lock};
	for (const auto& [id, serial]: images) {
		if (auto* image = m_slot_images.try_get(id); image != nullptr && image->serial == serial) {
			DisarmLazyReadback(*image);
		}
	}
}

void TextureCache::ValidateImageViewDesc(const ImageDesc& desc) const {
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

static bool DepthColorCopyCompatible(vk::Format depth, vk::Format color) {
	switch (depth) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint:
			return color == vk::Format::eR16Sfloat || color == vk::Format::eR16Unorm ||
			       color == vk::Format::eR16Snorm || color == vk::Format::eR16Uint ||
			       color == vk::Format::eR16Sint;
		case vk::Format::eD32Sfloat:
		case vk::Format::eD32SfloatS8Uint:
			return color == vk::Format::eR32Sfloat || color == vk::Format::eR32Uint ||
			       color == vk::Format::eR32Sint;
		default: return false;
	}
}

bool TextureCache::CopyDepthColor(Image& destination, Image& source) {
	if (!m_graphics.maintenance8_enabled || source.backing.samples != destination.backing.samples ||
	    source.info.IsDepth() == destination.info.IsDepth()) {
		return false;
	}
	auto& depth = source.info.IsDepth() ? source : destination;
	auto& color = source.info.IsDepth() ? destination : source;
	if (!DepthColorCopyCompatible(depth.backing.format, color.backing.format)) {
		return false;
	}
	if (BlitHelper::CanCopyDepthColor(depth, color)) {
		if (destination.info.IsDepth()) {
			m_blit_helper.CopyColorToDepth(color, depth);
		} else {
			m_blit_helper.CopyDepthToColor(depth, color);
		}
		return true;
	}
	destination.CopyImage(source);
	return true;
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	const bool source_wide = DepthAspectTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide == (DepthAspectTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {
	    vk::BufferImageCopy {0,
	                         narrow.info.pitch,
	                         narrow.info.extent.height,
	                         {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                                                : vk::ImageAspectFlagBits::eColor,
	                          0, 0, layers},
	                         {},
	                         narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified(source.buffer_mod_source);
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const auto depth_before_copy = destination.write_count;
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)));
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source) && !CopyDepthColor(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	if (StencilOwnerTrace::Enabled() && StencilOwnerTrace::Depth(destination) && !source_depth &&
	    DepthColorCopyCompatible(destination.backing.format, source.backing.format) &&
	    destination.info.bytes_per_block == 4 && source.info.bytes_per_block == 4 &&
	    StencilOwnerTrace::InWindow(m_scheduler.Context().GetGpu().GetFrameNum())) {
		StencilOwnerTrace::For(destination).color_to_depth += destination.write_count - depth_before_copy;
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
	}
	destination.ClearBufferModified();
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
	}
}

static bool RetainsCachedDepthLayout(const ImageInfo& requested, const Image& cached) {
	return
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.bytes_per_block == cached.info.bytes_per_block &&
	    requested.data.address == cached.info.data.address &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 && cached.info.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() && !requested.HasMetadata() &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
}

static bool CanSnapshotBoundDepth(const ImageInfo& requested, const Image& cached) {
	const auto& depth = cached.info;
	return cached.binding.is_target && depth.IsDepth() && !depth.HasStencil() &&
	       !requested.IsDepth() && !requested.IsBlock() && !requested.HasMetadata() &&
	       !requested.HasStencil() && cached.backing.samples == 1 && requested.samples == 1 &&
	       depth.tile_mode == requested.tile_mode && depth.extent == requested.extent &&
	       depth.type == requested.type && depth.pitch == requested.pitch &&
	       depth.bytes_per_block == requested.bytes_per_block &&
	       depth.GetColorTransform() == requested.GetColorTransform() &&
	       !IsSupportedSampledDepthFormat(depth.pixel_format, requested.pixel_format) &&
	       ((depth.data == requested.data && depth.resources == requested.resources) ||
	        RetainsCachedDepthLayout(requested, cached));
}

static bool KeepsBoundDepth(TextureCache::BindingType binding, const Image& cached) {
	return (binding == TextureCache::BindingType::Texture ||
	        binding == TextureCache::BindingType::Storage) &&
	       cached.registered && cached.binding.is_target && !cached.depth_id &&
	       cached.info.IsDepth();
}

static ImageId NullForBoundDepth(const TextureCache::ImageDesc& desc, const Image& depth) {
	const auto& requested = desc.info;
	char        detail[256];
	std::snprintf(detail, sizeof(detail),
	              "%s 0x%016" PRIx64 " format %d %ux%u %ux%u%s over depth 0x%016" PRIx64
	              " format %d %ux%u %ux%u",
	              desc.type == TextureCache::BindingType::Storage ? "storage" : "texture",
	              requested.data.address, static_cast<int>(requested.pixel_format),
	              requested.extent.width, requested.extent.height, requested.resources.levels,
	              requested.resources.layers, desc.heap ? " heap" : "", depth.info.data.address,
	              static_cast<int>(depth.info.pixel_format), depth.info.extent.width,
	              depth.info.extent.height, depth.info.resources.levels,
	              depth.info.resources.layers);
	Common::HackNotice::Report("view that would replace the bound depth target bound as null image",
	                           "TextureCache::FindImageImpl", 0,
	                           static_cast<uint64_t>(desc.type), detail);
	return {};
}

static bool DepthTargetOutgrows(const ImageInfo& requested, const Image& cached) {
	return requested.extent.width > cached.info.extent.width ||
	       requested.extent.height > cached.info.extent.height;
}

bool TextureCache::DepthOverlapNeedsRecreate(const ImageInfo& requested, BindingType binding,
                                             const Image& cached) {
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return false;
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	const bool retain_cached_layout = RetainsCachedDepthLayout(requested, cached);
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			recreate |= DepthTargetOutgrows(requested, cached);
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	return recreate;
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool retain_cached_layout = RetainsCachedDepthLayout(requested, cached);
	if (!DepthOverlapNeedsRecreate(requested, binding, cached)) {
		return cached_id;
	}
	const bool outgrown = binding == BindingType::DepthTarget && cached.info.IsDepth() &&
	                      DepthTargetOutgrows(requested, cached);
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data       = cached.info.data;
		info.resources  = cached.info.resources;
		info.mip_layout          = cached.info.mip_layout;
		info.tiling              = cached.info.tiling;
		info.tiled_slice_stride  = cached.info.tiled_slice_stride;
		info.linear_slice_stride = cached.info.linear_slice_stride;
		info.first_tail_level    = cached.info.first_tail_level;
	}
	info.htile_initial_clear  = false;
	auto replacement_id = UnparkImage(info);
	if (!replacement_id) {
		replacement_id = InsertImage(info);
	}
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	replacement.StateChanged();
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
		cached.StateChanged();
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (cached.depth_id || cached.backing.samples != 1 || replacement.backing.samples != 1 ||
	    outgrown) {
		FreeImage(cached_id);
	} else {
		if (StencilOwnerTrace::Enabled() && StencilOwnerTrace::Depth(cached)) {
			const int frame = m_scheduler.Context().GetGpu().GetFrameNum();
			if (StencilOwnerTrace::InWindow(frame) && StencilOwnerTrace::Allow(StencilOwnerTrace::Event::Park)) {
				std::fprintf(stderr, "[stencil-owner-park] recorder=%u at=%" PRIu64 " frame=%d tick=%" PRIu64
				             " depth=%" PRIu64 " depth_va=%#" PRIx64 " gen=%" PRIu64 " replacement=%" PRIu64
				             " replacement_va=%#" PRIx64 " fmt=%u binding=%u target=%u bound=%u\n",
				             StencilOwnerTrace::Recorder(), Common::FrameCensus::Now(), frame, m_scheduler.CurrentTick(), cached.serial,
				             cached.info.data.address, cached.write_count, replacement.serial, replacement.info.data.address,
				             unsigned(replacement.backing.format), unsigned(binding), unsigned(cached.binding.is_target),
				             unsigned(cached.binding.is_bound));
			}
		}
		ParkImage(cached_id);
	}
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() &&
	       requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block &&
	       requested.samples == 1 && cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainBuffer(image.info.data.address, image.info.data.size, true);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified(BufferModSource::Publish);
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified(BufferModSource::Publish);
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cached.StateChanged();
	cache.FreeImage(cached_id);
}

}

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool speculative,
                                                         bool candidate) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	if (!raw_view && BcAlias::Matches(requested, cached.info) && !cached.IsMaybeCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool keep_bound     = KeepsBoundDepth(binding, cached);
	const bool safe_to_delete = !keep_bound && cached.table_pins == 0 &&
	                            m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (speculative && (cached.info.IsDepth() || requested.IsDepth()) &&
		    DepthOverlapNeedsRecreate(requested, binding, cached)) {
			const bool depth_copy =
			    binding == BindingType::Texture && requested.IsDepth() && !cached.info.IsDepth() &&
			    requested.type == cached.info.type &&
			    requested.IsVolume() == cached.info.IsVolume() && requested.samples == 1 &&
			    cached.info.samples == 1 && !requested.HasStencil() && !requested.HasMetadata() &&
			    requested.resources.levels <= cached.info.resources.levels &&
			    requested.resources.layers <= cached.info.resources.layers;
			return {.rejected = true, .depth_source = depth_copy ? cached_id : ImageId {}};
		}
		if (keep_bound && DepthOverlapNeedsRecreate(requested, binding, cached)) {
			return {.rejected = true, .bound_depth = true};
		}
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		if (requested.tile_mode != cached.info.tile_mode ||
		    (requested.resources == cached.info.resources &&
		     !std::equal(requested.mip_layout.begin(), requested.mip_layout.end(),
		                 cached.info.mip_layout.begin(),
		                 [](const ImageMipInfo& left, const ImageMipInfo& right) {
			                 return left.offset == right.offset && left.size == right.size &&
			                        left.pitch == right.pitch && left.height == right.height &&
			                        left.tail_x == right.tail_x && left.tail_y == right.tail_y &&
			                        left.surface_z == right.surface_z;
		                 }))) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources &&
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format) &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.pixel_format == cached.info.pixel_format &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		if (candidate) {
			static std::atomic_bool reported {false};
			if (!reported.exchange(true, std::memory_order_relaxed)) {
				LOGF("TextureCache: a T# candidate that overlaps another image at its address "
				     "(%ux%u over %ux%u at 0x%016" PRIx64 ") is bound as a null image\n",
				     requested.resources.levels, requested.resources.layers,
				     cached.info.resources.levels, cached.info.resources.layers,
				     requested.data.address);
			}
			return {.rejected = true};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	const int32_t requested_mip = requested.MipOf(cached.info);
	if (requested_mip >= 0) {
		const int32_t layer = requested.SliceOf(cached.info, requested_mip);
		return {cached_id, requested_mip, layer};
	}

	const int32_t mip = cached.info.MipOf(requested);
	if (mip >= 0) {
		if (keep_bound) {
			return {.rejected = true, .bound_depth = true};
		}
		const int32_t layer = cached.info.SliceOf(requested, mip);
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		cached.StateChanged();
		m_slot_images[merged_id].StateChanged();
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(mip),
		             static_cast<uint32_t>(layer));
		FreeImage(cached_id);
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
		source.StateChanged();
	}
	InitializeImage(expanded_id);
	const int32_t mip = source.info.MipOf(info);
	const int32_t layer = source.info.SliceOf(info, mip);
	if (layer >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(mip),
		             static_cast<uint32_t>(layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.linear_slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = image.depth_id ? 1u : DepthAspectTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id, RefreshSite site, const MetadataClear* pending) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload && !image.IsBufferModified() && image.write_count == 0 && IsTargetImage(image) &&
	    WasDiscardedTarget(image)) {
		image.RefreshComplete();
		return;
	}
	if (upload && pending != nullptr && pending->covers_image) {
		// MaterializeColorClear found every slice of the image fast-cleared and clears them all right after this
		// call. The bytes the title's allocator left under a new target (97 MiB for the 154x154x247 volume the
		// prologue reallocates every few seconds) would be staged, detiled and uploaded only to be overwritten.
		static std::atomic<uint32_t> reports {0};
		if (reports.fetch_add(1, std::memory_order_relaxed) < 4) {
			std::fprintf(stderr,
			             "[clear-covers-image] no upload before the metadata clear of %ux%ux%u at 0x%llx (%llu KiB); "
			             "KYTY_CLEAR_COVERS_UPLOAD=0 uploads first\n",
			             image.info.extent.width, image.info.extent.height, image.info.extent.depth,
			             static_cast<unsigned long long>(image.info.data.address),
			             static_cast<unsigned long long>(image.info.data.size / 1024));
		}
		image.ClearBufferModified();
		image.RefreshComplete();
		return;
	}
	// Measurement aid (KYTY_SKIP_TARGET_REFRESH=1, may draw wrong images): large target images whose memory a GPU
	// buffer wrote are not refreshed from it, to see what those uploads cost the frame.
	static const bool skip_target_refresh = [] {
		const char* value = std::getenv("KYTY_SKIP_TARGET_REFRESH");
		return value != nullptr && value[0] == '1';
	}();
	// KYTY_SMART_TARGET_REFRESH=1..4: skip detile+upload of large (>=1 MiB) transient images whose only
	// dirty mark came from GPU buffer aliasing (RDG transient memory reuse) at provably redundant sites:
	//   1 = StorageBuffer|TableXpr on target/DCC at MaterializeClear, ClearImage, ImageHeap
	//   2 = level 1 + RenderTarget / DepthTarget
	//   3 = level 2 + tiled StorageBuffer|TableXpr images at Storage / ImageHeap
	//   4 = level 3 + tiled InsertGpuDirty images at MaterializeClear / ClearImage / ImageHeap / RenderTarget / DepthTarget / Storage
	static const uint32_t smart_target_refresh = [] {
		const char* value = std::getenv("KYTY_SMART_TARGET_REFRESH");
		if (value == nullptr || value[0] < '0' || value[0] > '9') return 0u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	if (smart_target_refresh != 0u && upload && image.IsBufferModified() && !image.IsCpuDirty() &&
	    image.info.data.size >= 1024 * 1024) {
		const bool ssbo_src = image.buffer_mod_source == BufferModSource::StorageBuffer ||
		                      image.buffer_mod_source == BufferModSource::TableXpr;
		const bool ins_src  = smart_target_refresh >= 4u &&
		                      image.buffer_mod_source == BufferModSource::InsertGpuDirty;
		if (ssbo_src || ins_src) {
			const bool target_or_meta =
			    IsTargetImage(image) ||
			    (site == RefreshSite::MaterializeClear &&
			     (image.info.metadata.kind == ImageMetadataKind::Dcc ||
			      image.info.metadata.kind == ImageMetadataKind::Cmask));
			const bool target_site =
			    site == RefreshSite::MaterializeClear || site == RefreshSite::ClearImage ||
			    site == RefreshSite::ImageHeap ||
			    (smart_target_refresh >= 2u &&
			     (site == RefreshSite::RenderTarget || site == RefreshSite::DepthTarget));
			const bool tiled_transient_site =
			    smart_target_refresh >= 3u && image.info.IsTiled() &&
			    (site == RefreshSite::Storage || site == RefreshSite::ImageHeap ||
			     (ins_src && target_site));
			if ((ssbo_src && target_or_meta && target_site) || tiled_transient_site) {
				// The image was not brought up to date with the buffer bytes, so what it holds is older than
				// the buffer.  Until the GPU writes the image again it must not count as a source for guest
				// memory or for a buffer over the same range (SafeToDownload), or the stale texels would
				// replace newer buffer data.  KYTY_SMART_REFRESH_KEEP_GPU_MARK=1 restores the old behaviour.
				static const bool keep_gpu_mark = [] {
					const char* value = std::getenv("KYTY_SMART_REFRESH_KEEP_GPU_MARK");
					return value != nullptr && value[0] == '1';
				}();
				if (!keep_gpu_mark) {
					image.ClearGpuModified();
				}
				image.ClearBufferModified();
				image.RefreshComplete();
				return;
			}
		}
	}
	if (skip_target_refresh && upload && image.IsBufferModified() && !image.IsCpuDirty() && IsTargetImage(image) &&
	    image.info.data.size >= 1024 * 1024) {
		image.ClearBufferModified();
		image.RefreshComplete();
		return;
	}
	if (upload && SarosGpuDetailFrame(m_scheduler.Context(), true)) {
		std::fprintf(stderr,
		             "[saros-refresh] addr=0x%llx %ux%ux%u fmt=%d bytes=%llu site=%u src=%u bm=%d cd=%d partial=%d "
		             "target=%d tiled=%d writes=%u meta=%d gpu=%d pending=%d covers=%d prefix=%llu\n",
		             static_cast<unsigned long long>(image.info.data.address), image.info.extent.width,
		             image.info.extent.height, image.info.extent.depth, static_cast<int>(image.info.pixel_format),
		             static_cast<unsigned long long>(image.info.data.size), static_cast<unsigned>(site),
		             static_cast<unsigned>(image.buffer_mod_source), image.IsBufferModified() ? 1 : 0,
		             image.IsCpuDirty() ? 1 : 0, image.IsPartiallyCpuDirty() ? 1 : 0, IsTargetImage(image) ? 1 : 0,
		             image.info.IsTiled() ? 1 : 0, static_cast<unsigned>(image.write_count),
		             static_cast<int>(image.info.metadata.kind), image.IsGpuModified() ? 1 : 0, pending ? 1 : 0,
		             pending && pending->covers_image ? 1 : 0,
		             static_cast<unsigned long long>(image.IsBufferModified() ? image.buffer_mod_prefix : 0));
	}
	if (upload && image.IsBufferModified() && image.buffer_mod_prefix != 0 && !image.IsCpuDirty() &&
	    PrefixMergeable(image, image.buffer_mod_prefix)) {
		const bool had_gpu = image.buffer_mod_prefix_gpu;
		MergeWrittenPrefix(image);
		image.ClearBufferModified();
		if (had_gpu) {
			image.MarkGpuModified();
		}
		image.RefreshComplete();
		return;
	}
	if (upload && image.IsPartiallyCpuDirty() && UploadImageLayers(image)) {
		image.RefreshComplete();
		return;
	}
	if (upload) {
		if (Common::FrameCensus::Enabled() && image.info.data.size >= 1024 * 1024) {
			static std::atomic<uint64_t> n {0}, bm {0}, cd {0}, rt {0}, bytes {0};
			static std::array<std::atomic<uint64_t>, 8> src_cnt {};
			static std::array<std::atomic<uint64_t>, 8> src_bytes {};
			static std::array<std::atomic<uint64_t>, static_cast<size_t>(RefreshSite::Count)> site_cnt {};
			static std::array<std::atomic<uint64_t>, static_cast<size_t>(RefreshSite::Count)> site_rt_cnt {};
			const auto st = std::min<size_t>(static_cast<size_t>(site), site_cnt.size() - 1);
			site_cnt[st].fetch_add(1, std::memory_order_relaxed);
			if (IsTargetImage(image)) {
				rt.fetch_add(1, std::memory_order_relaxed);
				site_rt_cnt[st].fetch_add(1, std::memory_order_relaxed);
				static std::atomic<uint64_t> rt_log {0};
				const auto ridx = rt_log.fetch_add(1, std::memory_order_relaxed) + 1;
				if (ridx > 2000 && ridx <= 2032) {
					std::fprintf(stderr,
					             "[target-refresh-sample] #%llu site=%u addr=0x%llx %ux%u %zuKiB fmt=%d depth=%d rt=%d bm=%d cd=%d meta=%d\n",
					             static_cast<unsigned long long>(ridx), static_cast<unsigned>(site),
					             static_cast<unsigned long long>(image.info.data.address),
					             image.info.extent.width, image.info.extent.height,
					             static_cast<size_t>(image.info.data.size / 1024),
					             static_cast<int>(image.info.pixel_format),
					             image.info.IsDepth() ? 1 : 0, image.usage.render_target ? 1 : 0,
					             image.IsBufferModified() ? 1 : 0, image.IsCpuDirty() ? 1 : 0,
					             static_cast<int>(image.info.metadata.kind));
				}
			}
			if (image.IsBufferModified()) {
				bm.fetch_add(1, std::memory_order_relaxed);
				const auto si = std::min<size_t>(static_cast<size_t>(image.buffer_mod_source), src_cnt.size() - 1);
				src_cnt[si].fetch_add(1, std::memory_order_relaxed);
				src_bytes[si].fetch_add(image.info.data.size, std::memory_order_relaxed);
			}
			if (image.IsCpuDirty()) cd.fetch_add(1, std::memory_order_relaxed);
			bytes.fetch_add(image.info.data.size, std::memory_order_relaxed);
			const auto idx = n.fetch_add(1, std::memory_order_relaxed) + 1;
			if (idx > 2000 && idx <= 2032) {
				std::fprintf(stderr,
				             "[tex-refresh-sample] #%llu site=%u src=%u tiled=%d addr=0x%llx %ux%u %zuKiB fmt=%d rt=%d bm=%d cd=%d\n",
				             static_cast<unsigned long long>(idx), static_cast<unsigned>(site),
				             static_cast<unsigned>(image.buffer_mod_source),
				             image.info.IsTiled() ? 1 : 0,
				             static_cast<unsigned long long>(image.info.data.address),
				             image.info.extent.width, image.info.extent.height,
				             static_cast<size_t>(image.info.data.size / 1024),
				             static_cast<int>(image.info.pixel_format),
				             IsTargetImage(image) ? 1 : 0,
				             image.IsBufferModified() ? 1 : 0,
				             image.IsCpuDirty() ? 1 : 0);
			}
			if (idx % 256u == 0u) {
				const auto sc = [&](RefreshSite s) {
					return static_cast<unsigned long long>(site_cnt[static_cast<size_t>(s)].load(std::memory_order_relaxed));
				};
				const auto srt = [&](RefreshSite s) {
					return static_cast<unsigned long long>(site_rt_cnt[static_cast<size_t>(s)].load(std::memory_order_relaxed));
				};
				const auto bsc = [&](BufferModSource s) {
					return static_cast<unsigned long long>(src_cnt[static_cast<size_t>(s)].load(std::memory_order_relaxed));
				};
				std::fprintf(stderr,
				             "[tex-refresh-census] large>=1M=%llu bufmod=%llu cpudirty=%llu target=%llu mib=%.1f "
				             "sites[mc=%llu(%llu) rt=%llu(%llu) dt=%llu(%llu) tex=%llu(%llu) stg=%llu(%llu) clr=%llu(%llu) ih=%llu(%llu) oth=%llu(%llu)] "
				             "src[pub=%llu ins=%llu fill=%llu copy=%llu ssbo=%llu ind=%llu tbl=%llu] "
				             "last=0x%llx (%ux%u %zuKiB)\n",
				             static_cast<unsigned long long>(idx),
				             static_cast<unsigned long long>(bm.load(std::memory_order_relaxed)),
				             static_cast<unsigned long long>(cd.load(std::memory_order_relaxed)),
				             static_cast<unsigned long long>(rt.load(std::memory_order_relaxed)),
				             static_cast<double>(bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
				             sc(RefreshSite::MaterializeClear), srt(RefreshSite::MaterializeClear),
				             sc(RefreshSite::RenderTarget), srt(RefreshSite::RenderTarget),
				             sc(RefreshSite::DepthTarget), srt(RefreshSite::DepthTarget),
				             sc(RefreshSite::Texture), srt(RefreshSite::Texture),
				             sc(RefreshSite::Storage), srt(RefreshSite::Storage),
				             sc(RefreshSite::ClearImage), srt(RefreshSite::ClearImage),
				             sc(RefreshSite::ImageHeap), srt(RefreshSite::ImageHeap),
				             sc(RefreshSite::Other), srt(RefreshSite::Other),
				             bsc(BufferModSource::Publish), bsc(BufferModSource::InsertGpuDirty),
				             bsc(BufferModSource::FillBuffer), bsc(BufferModSource::CopyBuffer),
				             bsc(BufferModSource::StorageBuffer), bsc(BufferModSource::IndirectWrite),
				             bsc(BufferModSource::TableXpr),
				             static_cast<unsigned long long>(image.info.data.address),
				             image.info.extent.width, image.info.extent.height,
				             static_cast<size_t>(image.info.data.size / 1024));
			}
		}
#if defined(ANYPS5_KYTY)
		static const bool time_staging = [] {
			const char* value = std::getenv("KYTY_IMAGE_STAGING_TIMING");
			return value && std::strcmp(value, "1") == 0;
		}();
		if (time_staging && image.info.data.size >= (uint64_t{64} << 20)) {
			uint64_t dirty_bytes = 0;
			for (const auto& [first, last]: image.CpuDirtyRanges()) dirty_bytes += last - first;
			const auto& info = image.info;
			std::fprintf(stderr, "[image-upload-view] addr=%#" PRIx64 " bytes=%" PRIu64
			             " site=%u width=%u height=%u depth=%u levels=%u layers=%u format=%u"
			             " registered=%u tracked=%u cpu=%u maybe_cpu=%u buffer=%u writes=%u"
			             " dirty_bytes=%" PRIu64 " partial_candidate=%u slice=%" PRIu64 "\n",
			             info.data.address, info.data.size, unsigned(site), info.extent.width, info.extent.height,
			             info.extent.depth, unsigned(info.resources.levels), unsigned(info.resources.layers),
			             unsigned(info.pixel_format), unsigned(image.registered), unsigned(image.IsTracked()),
			             unsigned(image.IsDefinitelyCpuDirty()), unsigned(image.IsMaybeCpuDirty()),
			             unsigned(image.IsBufferModified()), unsigned(image.write_count), dirty_bytes,
			             unsigned(PartialDirtyCandidate(image)), info.tiled_slice_stride);
		}
#endif
		if (!pending || (!TryInitializeZeroVolume(image, *pending) && !TryUploadPreservedLayers(image, *pending))) {
			const auto* detile_layout =
			    site == RefreshSite::ClearImage && pending && !image.depth_id && image.IsDefinitelyCpuDirty() &&
			    !image.IsPartiallyCpuDirty() && !image.IsBufferModified() && !image.IsGpuModified() &&
			    UploadBinding(image) != BindingType::DepthTarget ? &image.info : nullptr;
			if (const auto packed = detile_layout ? m_buffer_cache.TryStageCompactVolume(image) : std::nullopt) {
				image.Upload(image.info.BufferCopies(packed->offset), packed->buffer, packed->offset, packed->range);
				Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, packed->range);
			} else {
				const auto [source, source_offset] =
				    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size, detile_layout);
				if (source == nullptr) {
					EXIT("TextureCache: failed to obtain image upload source\n");
				}
				UploadImage(image, *source, source_offset);
			}
		}
		image.ClearBufferModified();
	}
	image.RefreshComplete();
}

// A GPU buffer write of `bytes` from an image's base address changes only texels of the image's first tile block
// when the image is a single-level, single-layer, single-sample 2D tiled image whose first level starts the range
// and is not a mip tail. KYTY_PREFIX_MERGE=0 marks the whole image stale instead, as before.
bool TextureCache::PrefixMergeable(const Image& image, uint64_t bytes) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PREFIX_MERGE");
		return value == nullptr || value[0] != '0';
	}();
	const auto& info  = image.info;
	const auto& block = info.tiling.block;
	return enabled && bytes != 0 && info.IsTiled() && !info.IsVolume() && info.samples == 1 && !image.depth_id &&
	       info.resources.levels == 1 && info.resources.layers == 1 && info.extent.depth == 1 &&
	       info.first_tail_level > 0 && info.tiling.texel_width == 1 && info.tiling.texel_height == 1 &&
	       block.family < TileBlockFamily::Count && block.block_depth == 1 && block.block_size != 0 &&
	       block.block_width != 0 && block.block_height != 0 && std::has_single_bit(block.bytes_per_element) &&
	       block.bytes_per_element <= 16 && block.bytes_per_element == info.bytes_per_block &&
	       bytes <= block.block_size && bytes < info.data.size && info.mip_layout[0].offset == 0 &&
	       info.metadata.compression == VideoOutCompression::Uncompressed &&
	       !Prospero::IsFmaskTextureFormat(info.guest_format) && info.pixel_format != vk::Format::eS8Uint &&
	       (!info.IsDepth() || DepthAspectTransferBytes(info.pixel_format) == info.bytes_per_block) &&
	       image.backing.image && image.backing.samples == 1 &&
	       (image.backing.usage & vk::ImageUsageFlagBits::eTransferSrc) &&
	       (image.backing.usage & vk::ImageUsageFlagBits::eTransferDst);
}

namespace {

constexpr uint32_t MaxDirectPrefix = 128;
using PrefixCopies = std::array<vk::BufferImageCopy, MaxDirectPrefix / 4>;

// Invert the existing block address equation for the first few whole texels. A missing
// coordinate falls back to the tile merge. Each stored coordinate uses one-based X.
size_t MakePrefixCopies(const Image& image, uint64_t offset, uint64_t bytes, PrefixCopies& copies) {
	const auto& info = image.info;
	const auto& block = info.tiling.block;
	const auto bpe = block.bytes_per_element;
	// The coordinate table holds 4, 8 and 16 byte elements only.
	if (bytes > MaxDirectPrefix || bpe < 4 || bpe > 16 || !std::has_single_bit(bpe) || bytes % bpe || offset % bpe ||
	    info.GetColorTransform() != ColorTransform::None || info.mip_layout[0].surface_z != 0 ||
	    info.pixel_format != image.backing.format) return 0;

	struct Point { uint8_t x_plus_one = 0, y = 0; };
	static const auto coords = [] {
		std::array<std::array<std::array<Point, MaxDirectPrefix / 4>, 3>,
		           static_cast<size_t>(TileBlockFamily::Count)> table {};
		for (size_t f = 0; f < table.size(); ++f) {
			for (uint32_t index = 0; index < 3; ++index) {
				TileBlockLayout layout {};
				const uint32_t element = 4u << index;
				if (!TileGetBlockLayout(static_cast<TileBlockFamily>(f), element, layout) ||
				    layout.block_depth != 1) continue;
				for (uint32_t y = 0; y < std::min(layout.block_height, 16u); ++y) {
					for (uint32_t x = 0; x < std::min(layout.block_width, 16u); ++x) {
						uint32_t at = 0;
						if (TileGetBlockOffset(layout, x, y, 0, at) && at < MaxDirectPrefix && at % element == 0)
							table[f][index][at / element] = {static_cast<uint8_t>(x + 1), static_cast<uint8_t>(y)};
					}
				}
			}
		}
		return table;
	}();
	const auto& points = coords[static_cast<size_t>(block.family)][std::countr_zero(bpe) - 2];
	size_t count = 0;
	for (uint32_t i = 0; i < bytes / bpe; ++i) {
		const auto [xp, y] = points[i];
		if (!xp || xp > info.extent.width || y >= info.extent.height) return 0;
		const int32_t x = xp - 1;
		if (count && copies[count - 1].imageOffset.y == y &&
		    x == copies[count - 1].imageOffset.x + static_cast<int32_t>(copies[count - 1].imageExtent.width)) {
			++copies[count - 1].imageExtent.width;
			continue;
		}
		auto& copy = copies[count++];
		copy.bufferOffset = offset + i * bpe;
		copy.imageSubresource = {info.IsDepth() ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
		                         0, 0, 1};
		copy.imageOffset = vk::Offset3D {x, y, 0};
		copy.imageExtent = vk::Extent3D {1, 1, 1};
	}
	return count;
}

} // namespace

// Brings the first tile block of the image up to date with a GPU buffer write of its first buffer_mod_prefix bytes,
// byte for byte: the block's texels are tiled back into guest layout, the written bytes are copied over them from
// guest memory, and the block is detiled and uploaded again. The rest of the image is not touched.
void TextureCache::MergeWrittenPrefix(Image& image) {
	const auto&    info   = image.info;
	const auto&    block  = info.tiling.block;
	const uint64_t bytes  = image.buffer_mod_prefix;
	const uint32_t width  = std::min(block.block_width, info.extent.width);
	const uint32_t height = std::min(block.block_height, info.extent.height);
	const uint64_t linear = Common::AlignUp(uint64_t {width} * height * block.bytes_per_element, 256);
	const uint64_t tiled  = Common::AlignUp(uint64_t {block.block_size}, 256);
	// The guest bytes first: obtaining them may record work of its own on the tiler's scratch buffer.
	const auto [source, source_offset] = m_buffer_cache.ObtainBufferForImage(info.data.address, bytes);
	if (source == nullptr) {
		EXIT("TextureCache: failed to obtain the written prefix of an image\n");
	}
	// Whole texels of the prefix go straight from guest memory into the image with one Vulkan copy; prefixes the
	// coordinate table does not cover use the tile merge below. KYTY_DIRECT_PREFIX=0 always uses the tile merge.
	static const bool direct = [] {
		const char* setting = std::getenv("KYTY_DIRECT_PREFIX");
		return setting == nullptr || std::strcmp(setting, "0") != 0;
	}();
	PrefixCopies copies;
	const size_t count = direct ? MakePrefixCopies(image, source_offset, bytes, copies) : 0;
	bool check = false;
	if (count) {
		static const bool verify = std::getenv("KYTY_DIRECT_PREFIX_CHECK") &&
		                           std::strcmp(std::getenv("KYTY_DIRECT_PREFIX_CHECK"), "1") == 0;
		static std::atomic<uint32_t> visits {0};
		const uint32_t visit = visits.fetch_add(1, std::memory_order_relaxed);
		check = verify && (visit < 16 || (visit < 65536 && visit % 1024 == 0));
		if (visit < 4) {
			std::fprintf(stderr, "[direct-prefix] fmt=%d bytes=%llu regions=%zu image=%ux%u\n",
			             static_cast<int>(info.pixel_format), static_cast<unsigned long long>(bytes), count,
			             info.extent.width, info.extent.height);
		}
		if (!check) {
			image.Upload({copies.data(), count}, source->Handle(), source_offset, bytes);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, bytes);
			return;
		}
	}
	const auto                scratch = m_tiler.GetScratchBuffer(2 * linear + tiled);
	const TileManager::Result before {scratch.buffer, 0, linear};
	const TileManager::Result block0 {scratch.buffer, linear, tiled};
	const TileManager::Result after {scratch.buffer, linear + tiled, linear};
	vk::BufferImageCopy copy {};
	copy.bufferRowLength   = width;
	copy.bufferImageHeight = height;
	copy.imageSubresource  = {info.IsDepth() ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor, 0,
	                          0, 1};
	copy.imageExtent       = vk::Extent3D {width, height, 1};
	copy.bufferOffset      = before.offset;
	image.Download({&copy, 1}, scratch.buffer, before.offset, linear);
	m_tiler.RecordFirstBlock(true, before, block0, info, width, height);
	m_scheduler.EndRendering();
	const auto        command = m_scheduler.Current().Handle();
	vk::MemoryBarrier2 barrier {};
	barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite;
	barrier.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
	barrier.dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite;
	vk::DependencyInfo dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &barrier;
	command.pipelineBarrier2(dependency);
	const vk::BufferCopy prefix {source_offset, block0.offset, bytes};
	command.copyBuffer(source->Handle(), scratch.buffer, 1, &prefix);
	m_tiler.RecordFirstBlock(false, block0, after, info, width, height);
	// In check mode the original merged tile is ready in 'after', and the image still holds the input.
	// Read back the original, the direct update, and the reference update from this same invocation.
	std::shared_ptr<Buffer> comparison;
	if (check) {
		comparison = std::make_shared<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0, AllFlags, 3 * linear);
		copy.bufferOffset = 0;
		image.Download({&copy, 1}, comparison->Handle(), 0, linear);
		image.Upload({copies.data(), count}, source->Handle(), source_offset, bytes);
		copy.bufferOffset = linear;
		image.Download({&copy, 1}, comparison->Handle(), linear, linear);
	}
	copy.bufferOffset = after.offset;
	image.Upload({&copy, 1}, scratch.buffer, after.offset, linear);
	if (check) {
		copy.bufferOffset = 2 * linear;
		image.Download({&copy, 1}, comparison->Handle(), 2 * linear, linear);
		const auto length = uint64_t {width} * height * block.bytes_per_element;
		m_scheduler.DeferHostOperation([comparison, linear, length, bytes, format = info.pixel_format] {
			comparison->Invalidate(0, 3 * linear);
			const auto* input = comparison->Mapped().data();
			uint32_t changed = 0, different = 0;
			for (uint64_t i = 0; i < length; ++i) {
				changed += input[i] != input[2 * linear + i];
				different += input[linear + i] != input[2 * linear + i];
			}
			std::fprintf(stderr, "[direct-prefix-check] fmt=%d prefix=%llu checked=%llu changed=%u differ=%u\n",
			             static_cast<int>(format), static_cast<unsigned long long>(bytes),
			             static_cast<unsigned long long>(length), changed, different);
		});
	}
	static std::atomic<uint32_t> reports {0};
	if (reports.fetch_add(1, std::memory_order_relaxed) < 6) {
		std::fprintf(stderr,
		             "[prefix-merge] %ux%u fmt=%d at 0x%llx: merged a %llu-byte GPU buffer write into the first "
		             "%ux%u tile block instead of uploading %llu KiB; KYTY_PREFIX_MERGE=0 uploads the image\n",
		             info.extent.width, info.extent.height, static_cast<int>(info.pixel_format),
		             static_cast<unsigned long long>(info.data.address), static_cast<unsigned long long>(bytes), width,
		             height, static_cast<unsigned long long>(info.data.size / 1024));
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear);
}

bool TextureCache::TryInitializeZeroVolume(Image& image, const MetadataClear& clear) {
#if defined(ANYPS5_KYTY)
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_METADATA_CLEAR_ZERO_VOLUME");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto& info = image.info;
	if (!enabled || !info.IsVolume() || info.data.size < (uint64_t {64} << 20)) return false;

	static const bool trace = [] {
		const char* value = std::getenv("KYTY_IMAGE_STAGING_TIMING");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto start = trace ? Common::FrameCensus::Now() : 0;
	uint64_t zero_mapped = 0, zero_holes = 0;
	const auto report = [&](const char* result) {
		if (trace) {
			clear.trace_view = true;
			std::fprintf(stderr, "[volume-zero-init] addr=%#" PRIx64 " meta=%#" PRIx64 " bytes=%" PRIu64
			             " zero_mapped=%" PRIu64 " zero_holes=%" PRIu64 " result=%s start=%" PRIu64 " end=%" PRIu64 "\n",
			             info.data.address, clear.desc.info.metadata.range.address, info.data.size, zero_mapped,
			             zero_holes, result, start, Common::FrameCensus::Now());
		}
	};
	if (info.tile_mode != Prospero::TileMode::kRenderTarget ||
	    info.pixel_format != vk::Format::eR16G16B16A16Sfloat ||
	    info.guest_format != Prospero::BufferFormat::k16_16_16_16Float ||
	    info.GetColorTransform() != ColorTransform::None || info.bytes_per_block != 8 ||
	    info.resources.levels != 1 || info.resources.layers != 1 || info.samples != 1 ||
	    info.HasStencil() || image.depth_id || info.metadata.compression != VideoOutCompression::Uncompressed ||
	    info.metadata.kind != ImageMetadataKind::Dcc || !info.data.Valid() ||
	    !image.backing.image || image.backing.image_type != vk::ImageType::e3D ||
	    image.backing.extent != info.extent || image.backing.layers != 1 || image.backing.mip_levels != 1 ||
	    image.backing.format != info.pixel_format || image.backing.samples != 1 ||
	    !(image.backing.usage & vk::ImageUsageFlagBits::eTransferDst) ||
	    clear.desc.view_info.format != info.pixel_format ||
	    clear.range.baseMipLevel != 0 || clear.range.levelCount != 1 || clear.range.baseArrayLayer != 0 ||
	    clear.range.layerCount != 1 || clear.range.aspectMask != vk::ImageAspectFlagBits::eColor ||
	    clear.metadata_layer != 0 || clear.code != 0) {
		report("format-or-range");
		return false;
	}
	static const bool synchronous_staging = [] {
		const char* value = std::getenv("KYTY_ASYNC_IMAGE_STAGING");
		return value && value[0] == '0';
	}();
	const auto* host = m_scheduler.HostCopies();
	if (host && (!synchronous_staging || host->HasPendingGuestWrites())) {
		report(synchronous_staging ? "pending-guest-write" : "async-staging");
		return false;
	}
	if (!image.registered || !image.IsTracked() || image.track_addr != info.data.address ||
	    image.track_addr_end != info.data.End() || !image.untracked_holes.empty() || image.write_count != 0 ||
	    !image.IsDefinitelyCpuDirty() || image.IsPartiallyCpuDirty() || image.IsBufferModified() ||
	    image.IsGpuModified() || m_buffer_cache.IsRegionRegistered(info.data.address, info.data.size) ||
	    m_buffer_cache.IsRegionGpuModified(info.data.address, info.data.size)) {
		report("ownership");
		return false;
	}

	// Consume the original staging source before the first slice clear or metadata
	// expansion. Sparse staging defines holes as zero and rejects private ranges.
	const auto epoch = LibKernel::Memory::BackingEpoch();
	thread_local std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
	if (!LibKernel::Memory::TryGetSparseBackingPieces(info.data.address, info.data.size, pieces)) {
		report("guest-backing");
		return false;
	}
	static constexpr std::array<uint8_t, 4096> zero {};
	uint64_t covered = 0;
	for (const auto& [ptr, bytes]: pieces) {
		if (bytes > info.data.size - covered) {
			report("range");
			return false;
		}
		covered += bytes;
		if (!ptr) {
			zero_holes += bytes;
			continue;
		}
		for (uint64_t offset = 0; offset < bytes;) {
			const auto length = std::min<uint64_t>(bytes - offset, zero.size());
			if (std::memcmp(ptr + offset, zero.data(), length) != 0) {
				report("nonzero");
				return false;
			}
			zero_mapped += length;
			offset += length;
		}
	}
	if (covered != info.data.size || LibKernel::Memory::BackingEpoch() != epoch) {
		report("mapping-changed");
		return false;
	}
	// Exactly the positive FP16 zeros the normal detile/upload would publish.
	// Transit counts one transfer write, like Image::Upload. InitializeImage
	// completes the refresh. The existing per-slice clears own the GPU writes.
	m_scheduler.EndRendering();
	const auto cmd = m_scheduler.Current().Handle();
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, cmd);
	const vk::ClearColorValue zero_color {};
	const vk::ImageSubresourceRange whole {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	cmd.clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal, &zero_color, 1, &whole);
	report("cleared");
	return true;
#else
	return false;
#endif
}

bool TextureCache::TryUploadPreservedLayers(Image& image, const MetadataClear& clear) {
#if defined(ANYPS5_KYTY)
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_METADATA_CLEAR_LAYER_UPLOAD");
		return value && std::strcmp(value, "1") == 0;
	}();
	static const bool trace = [] {
		const char* value = std::getenv("KYTY_IMAGE_STAGING_TIMING");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto& info = image.info;
	if ((!enabled && !trace) || info.data.size < (uint64_t {64} << 20)) return false;

	const auto& range = clear.range;
	const auto layers = info.resources.layers;
	// Full detile consumes only the uncompressed pixel plane. MetadataClear carries
	// the separately validated clear. Never change the registered image layout.
	ImageInfo pixels = info;
	pixels.metadata = {};
	const auto ineligible = [&]() -> const char* {
		if (!info.data.Valid() || info.metadata.compression != VideoOutCompression::Uncompressed ||
		    info.metadata.range != clear.desc.info.metadata.range || info.metadata.kind != clear.desc.info.metadata.kind ||
		    !info.metadata.range.Valid() || image.Overlaps(info.metadata.range.address, info.metadata.range.size))
			return "planes";
		if (image.depth_id || info.IsDepth() || info.HasStencil() || info.IsBlock() ||
		    info.pixel_format == vk::Format::eS8Uint || info.IsVolume() ||
		    info.samples != 1 || image.backing.samples != 1 || !image.backing.image ||
		    clear.desc.view_info.format != image.backing.format ||
		    range.aspectMask != vk::ImageAspectFlagBits::eColor)
			return "format";
		if (range.baseMipLevel != 0 || range.levelCount != 1 || info.resources.levels != 1 ||
		    range.layerCount != 1 || layers < 2 || layers != image.backing.layers ||
		    (range.baseArrayLayer != 0 && range.baseArrayLayer != layers - 1))
			return "coverage";
		if (!pixels.LayersTransferable() || Prospero::IsFmaskTextureFormat(info.guest_format))
			return "layout";
		if (!image.registered || !image.IsTracked() || image.track_addr != info.data.address ||
		    image.track_addr_end != info.data.End() || !image.untracked_holes.empty() ||
		    !image.IsDefinitelyCpuDirty() || image.IsPartiallyCpuDirty() ||
		    image.IsGpuModified() || image.IsBufferModified())
			return "ownership";
		// Both the full and shortened request must take the same guest staging path.
		if (m_buffer_cache.IsRegionRegistered(info.data.address, info.data.size) ||
		    m_buffer_cache.IsRegionGpuModified(info.data.address, info.data.size))
			return "buffer-owner";
		const auto data = reinterpret_cast<uintptr_t>(
		    LibKernel::Memory::FindBackingPointer(info.data.address, info.data.size));
		const auto meta = reinterpret_cast<uintptr_t>(
		    LibKernel::Memory::FindBackingPointer(info.metadata.range.address, info.metadata.range.size));
		if (!data || !meta)
			return "guest-backing";
		// Metadata expansion can write guest backing immediately after the clear.
		// Rule out a physical alias with a possibly asynchronous staging source.
		if (data <= meta ? meta - data < info.data.size : data - meta < info.metadata.range.size)
			return "backing-alias";
		return nullptr;
	}();
	const bool selected = enabled && !ineligible;
	if (trace) {
		clear.trace_view = true;
		std::fprintf(stderr, "[metadata-clear-upload] at=%" PRIu64 " addr=%#" PRIx64 " bytes=%" PRIu64
		             " meta=%#" PRIx64 " code=%#x meta_layer=%u mip=%u/%u layer=%u/%u"
		             " view_first=%u view_count=%u candidate=%u tile=%u volume=%u"
		             " slice=%" PRIu64 " gpu=%u partial=%u plan=%s saved=%" PRIu64 "\n",
		             Common::FrameCensus::Now(), info.data.address, info.data.size, info.metadata.range.address,
		             unsigned(clear.code), clear.metadata_layer, range.baseMipLevel, info.resources.levels,
		             range.baseArrayLayer, layers, clear.desc.view_info.base_layer, clear.desc.view_info.layer_count,
		             unsigned(clear.desc.candidate), unsigned(info.tile_mode), unsigned(info.IsVolume()),
		             info.tiled_slice_stride, unsigned(image.IsGpuModified()), unsigned(image.IsPartiallyCpuDirty()),
		             ineligible ? ineligible : (enabled ? "edge-layer" : "eligible-off"),
		             selected ? info.tiled_slice_stride : uint64_t {0});
	}
	if (!selected) return false;

	const uint32_t first = range.baseArrayLayer == 0 ? 1 : 0;
	const uint32_t count = layers - 1;
	const auto slice = info.tiled_slice_stride;
	const auto [source, offset] =
	    m_buffer_cache.ObtainBufferForImage(info.data.address + first * slice, count * slice);
	EXIT_IF(source == nullptr);
	const auto linear = m_tiler.DetileLayers(source->Handle(), offset, pixels, first, count);
	const auto copies = pixels.BufferCopiesLayers(first, count, linear.offset);
	image.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
	return true;
#else
	return false;
#endif
}

bool TextureCache::UploadImageLayers(Image& image) {
	const auto& info = image.info;
	if (!image.IsPartiallyCpuDirty() || image.IsMaybeCpuDirty() || image.IsBufferModified() ||
	    image.depth_id || !PartialDirtyCandidate(image)) {
		return false;
	}
	const uint32_t       layers = info.resources.layers;
	const uint64_t       slice  = info.tiled_slice_stride;
	const uint64_t       base   = info.data.address;
	std::vector<uint8_t> dirty(layers, 0);
	uint32_t             dirty_layers = 0;
	for (const auto& [begin, end]: image.CpuDirtyRanges()) {
		if (begin >= end || begin < base || end > info.data.End()) {
			return false;
		}
		const auto first = static_cast<uint32_t>((begin - base) / slice);
		const auto last  = static_cast<uint32_t>((end - 1 - base) / slice);
		for (auto layer = first; layer <= last && layer < layers; layer++) {
			dirty_layers += dirty[layer] == 0 ? 1u : 0u;
			dirty[layer] = 1;
		}
	}
	if (static_cast<uint64_t>(dirty_layers) * slice > info.data.size / PartialUploadMaxShare) {
		return false;
	}
	const auto chunk_layers =
	    static_cast<uint32_t>(std::max<uint64_t>(1, PartialUploadChunk / slice));
	for (uint32_t layer = 0; layer < layers;) {
		if (dirty[layer] == 0) {
			layer++;
			continue;
		}
		uint32_t count = 1;
		while (layer + count < layers && dirty[layer + count] != 0 && count < chunk_layers) {
			count++;
		}
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(base + slice * layer, slice * count);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		const auto linear =
		    m_tiler.DetileLayers(source->Handle(), source_offset, info, layer, count);
		const auto copies = info.BufferCopiesLayers(layer, count, linear.offset);
		image.Upload(copies, linear.buffer, linear.offset, linear.size);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		layer += count;
	}
	return true;
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto& image         = m_slot_images[id];
		image.info.metadata = desc.info.metadata;
		if (m_surface_metas.erase(range.address) != 0) {
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 4u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
		}
		if (checked) {
			return;
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				InitializeImage(id, RefreshSite::MaterializeClear);
				const bool expand = desc.type != BindingType::VideoOut;
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				const auto command = m_scheduler.Current().Handle();
				const auto area    = BeginColorRendering(image, view.format, view.base_level,
				                                         image_first, count, nullptr, command);
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(image);
				return;
			}
		}
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
	}
	uint64_t candidate_keys = 0;
	if (desc.candidate) {
		candidate_keys = viewed.address ^ (uint64_t {count} << 48u);
		for (uint32_t slice = 0; slice < count; slice++) {
			uint8_t code = 0;
			(void)LibKernel::Memory::TryReadBacking(run(slice), &code, sizeof(code));
			candidate_keys = (candidate_keys ^ code) * 0x100000001b3ull;
		}
		std::scoped_lock lock {m_lock};
		const auto&      image = m_slot_images[id];
		if (image.candidate_clear_key == ((candidate_keys ^ image.write_count) * 0x9e3779b97f4a7c15ull | 1u)) {
			return;
		}
	}
	static const bool trace_volume = [] {
		const char* setting = std::getenv("KYTY_VOLUME_CLEAR_TIMING");
		return setting && std::strcmp(setting, "1") == 0;
	}();
	static thread_local uint64_t small_volume_views = 0;
	bool trace_view = trace_volume && volume_texture &&
	                  (count >= 128 || (count == 24 && (++small_volume_views % 128 == 1)));
	const auto loop_start = trace_view ? Common::FrameCensus::Now() : 0;
	uint32_t first_traced = 0, validated = 0;
	uint64_t remaining_start = 0;
	uint8_t first_code = 0;
	bool same_code = true;
	thread_local std::vector<uint8_t> bytes;
	// A slice whose metadata block holds one clear code in every byte is fast-cleared: its texels read as the
	// clear colour whatever the pixel plane holds.
	const auto slice_clear = [&](uint32_t slice, uint8_t& code, vk::ClearValue& clear) {
		const auto address = run(slice);
		code = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		if (!DecodeColorClear(desc, code, clear.color)) {
			return false;
		}
		const auto all_same_byte = [](const uint8_t* ptr, size_t len, uint8_t value) noexcept {
			const uint64_t pattern = uint64_t {value} * 0x0101010101010101ull;
			size_t         i       = 0;
			for (; i + 8 <= len; i += 8) {
				uint64_t word = 0;
				std::memcpy(&word, ptr + i, sizeof(word));
				if (word != pattern) {
					return false;
				}
			}
			for (; i < len; ++i) {
				if (ptr[i] != value) {
					return false;
				}
			}
			return true;
		};
		if (const auto* backing = static_cast<const uint8_t*>(
		        LibKernel::Memory::FindBackingPointer(address, mip.size));
		    backing != nullptr) {
			return all_same_byte(backing, mip.size, code);
		}
		bytes.resize(mip.size);
		if (!LibKernel::Memory::TryReadBacking(address, bytes.data(), bytes.size())) {
			EXIT("TextureCache: failed to read color metadata slice\n");
		}
		return all_same_byte(bytes.data(), bytes.size(), code);
	};
	// When the view holds the image's only mip in full and every one of its slices is fast-cleared, the slice
	// clears below write every texel of the image, and InitializeImage skips the upload of the guest bytes that
	// precede them (MetadataClear::covers_image). KYTY_CLEAR_COVERS_UPLOAD=0 keeps the upload.
	static const bool clear_covers_upload = [] {
		const char* value = std::getenv("KYTY_CLEAR_COVERS_UPLOAD");
		return value == nullptr || value[0] != '0';
	}();
	bool covers_image = false;
	if (clear_covers_upload && !desc.candidate && view.base_level == 0 && view.level_count == 1) {
		bool whole = false;
		{
			std::scoped_lock lock {m_lock};
			const auto&      image = m_slot_images[id];
			const auto&      info  = image.info;
			whole = (image.IsBufferModified() || image.IsCpuDirty()) && !image.depth_id && !info.IsDepth() &&
			        !info.HasStencil() && info.samples == 1 && info.resources.levels == 1 &&
			        info.metadata.compression == VideoOutCompression::Uncompressed &&
			        info.extent == desc.info.extent && info.data.size >= 1024 * 1024 &&
			        (volume_texture ? info.IsVolume() && count == std::max(info.extent.depth, 1u)
			                        : !info.IsVolume() && first == 0 && image_first == 0 && count == layers &&
			                              count == image.backing.layers);
		}
		if (whole) {
			covers_image = true;
			for (uint32_t slice = 0; slice < count && covers_image; slice++) {
				uint8_t        code = 0;
				vk::ClearValue clear {};
				covers_image = slice_clear(slice, code, clear);
			}
		}
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t code = 0;
		vk::ClearValue clear {};
		if (!slice_clear(slice, code, clear)) {
			continue;
		}
		{
			std::scoped_lock lock {m_lock};
			const auto& image = m_slot_images[id];
			const bool depth = image.info.IsDepth();
			if (depth) {
				const auto value = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			const auto aspect = depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor;
			const MetadataClear pending {desc, {aspect, view.base_level, view.level_count, image_first + slice, 1},
			                             first + slice, code, trace_view, covers_image};
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           pending.range, clear, &pending);
		}
		if (desc.type != BindingType::VideoOut && !desc.candidate) {
			bytes.assign(mip.size, uint8_t {0xff});
			m_buffer_cache.InvalidateMemory(address, bytes.size());
			LibKernel::Memory::WriteBacking(address, bytes.data(), bytes.size());
		}
		if (trace_view) {
			if (validated == 0) {
				first_traced = slice;
				first_code = code;
				remaining_start = Common::FrameCensus::Now();
			}
			++validated;
			same_code &= code == first_code;
		}
	}
	if (trace_view) {
		std::fprintf(stderr, "[metadata-clear-view] meta=%#" PRIx64 " mip=%u first=%u count=%u"
		             " traced_from=%u validated=%u first_code=%#x same_code=%u expand=%u"
		             " loop_start=%" PRIu64 " remaining_start=%" PRIu64 " remaining_end=%" PRIu64 "\n",
		             range.address, view.base_level, first, count, first_traced, validated, unsigned(first_code),
		             unsigned(same_code), unsigned(desc.type != BindingType::VideoOut && !desc.candidate),
		             loop_start, remaining_start, Common::FrameCensus::Now());
	}
	if (desc.candidate) {
		std::scoped_lock lock {m_lock};
		auto&            image = m_slot_images[id];
		image.candidate_clear_key = (candidate_keys ^ image.write_count) * 0x9e3779b97f4a7c15ull | 1u;
	}
}

void TextureCache::RefreshImage(ImageId id, RefreshSite site) {
	auto& image = m_slot_images[id];
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	if (image.floating && (site == RefreshSite::Texture || site == RefreshSite::ImageHeap) &&
		!image.IsBufferModified() && FloatingUnchanged(image)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id, site);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		ReleaseStencilCopies(association);
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
		record.StateChanged();
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	return FindImageImpl(desc, exact_format, false);
}

ImageId TextureCache::FindImageSpeculative(ImageDesc& desc, bool exact_format,
                                           ImageId* depth_source) {
	return FindImageImpl(desc, exact_format, true, depth_source);
}

ImageId TextureCache::FindDepthCopy(ImageId source_id, const ImageInfo& requested) {
	std::scoped_lock lock {m_lock};
	return FindDepthCopyLocked(source_id, requested);
}

ImageId TextureCache::FindDepthCopyLocked(ImageId source_id, const ImageInfo& requested) {
	auto& copies = m_depth_copies[source_id];
	for (const auto copy_id: copies) {
		if (m_slot_images[copy_id].info.pixel_format == requested.pixel_format) {
			return copy_id;
		}
	}
	auto info         = m_slot_images[source_id].info;
	info.pixel_format = requested.pixel_format;
	info.data         = {};
	info.stencil      = {};
	info.metadata     = {};
	const auto copy_id = m_slot_images.insert(m_graphics, m_scheduler, info);
	AttachImageVersion(copy_id);
	auto&      copy    = m_slot_images[copy_id];
	copy.is_depth_copy     = true;
	copy.depth_copy_source = source_id;
	copies.push_back(copy_id);
	return copy_id;
}

bool TextureCache::DepthCopyStale(const Image& image) const {
	if (!image.is_depth_copy || !image.depth_copy_source) {
		return false;
	}
	const auto* source = m_slot_images.try_get(image.depth_copy_source);
	return source == nullptr || source->write_count != image.depth_copy_writes ||
	       source->IsCpuDirty() || source->IsBufferModified();
}

bool TextureCache::DepthCopyCurrent(const Image& image) const {
	if (!image.is_depth_copy || !image.depth_copy_source || DepthCopyStale(image)) {
		return false;
	}
	const auto& source = *m_slot_images.try_get(image.depth_copy_source);
	return !source.registered || (source.track_addr == source.info.data.address &&
	                              source.track_addr_end == source.info.data.End());
}

void TextureCache::RefreshDepthCopy(ImageId copy_id) {
	const auto source_id = m_slot_images[copy_id].depth_copy_source;
	if (!source_id) {
		return;
	}
	RefreshCopySource(source_id);
	auto& source = m_slot_images[source_id];
	auto& copy   = m_slot_images[copy_id];
	if (source.write_count == copy.depth_copy_writes) {
		return;
	}
	if (!CopyD16(copy, source) && !CopyDepthColor(copy, source)) {
		copy.CopyImageWithBuffer(source, m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal),
		                         m_tiler);
	}
	copy.depth_copy_writes = source.write_count;
}

void TextureCache::ReleaseDepthCopies(ImageId color_id) {
	const auto found = m_depth_copies.find(color_id);
	if (found == m_depth_copies.end()) {
		return;
	}
	for (const auto copy_id: found->second) {
		auto& copy             = m_slot_images[copy_id];
		copy.depth_copy_source = {};
		copy.binding.needs_rebind = true;
		copy.StateChanged();
		if (m_scheduler.Active()) {
			m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
		} else {
			m_slot_images.erase(copy_id);
		}
	}
	m_depth_copies.erase(found);
}

static bool SameParkedLayout(const ImageInfo& parked, const ImageInfo& wanted) {
	return parked.data == wanted.data && parked.stencil == wanted.stencil &&
	       parked.metadata.kind == wanted.metadata.kind &&
	       parked.metadata.range == wanted.metadata.range &&
	       parked.pixel_format == wanted.pixel_format &&
	       parked.guest_format == wanted.guest_format && parked.type == wanted.type &&
	       parked.extent == wanted.extent && parked.resources == wanted.resources &&
	       parked.pitch == wanted.pitch && parked.bytes_per_block == wanted.bytes_per_block &&
	       parked.samples == wanted.samples && parked.tile_mode == wanted.tile_mode &&
	       parked.bgra16 == wanted.bgra16;
}

void TextureCache::ParkImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.IsGpuModified()) {
		NoteDiscardedTarget(id, image);
	}
	image.ClearGpuModified();
	DisarmLazyReadback(image);
	ReleaseDepthCopies(id);
	ReleaseBlockCopies(id);
	ReleaseDepthFeedbackCopy(id);
	m_download_images.erase(id);
	m_download_image_count.store(static_cast<uint32_t>(m_download_images.size()), std::memory_order_release);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto meta = m_surface_metas.find(image.info.metadata.range.address);
		if (meta != m_surface_metas.end() && (!meta->second.owner || meta->second.owner == id)) {
			m_surface_metas.erase(meta);
			m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
		}
	}
	UnregisterImage(id);
	StencilPlanesChanged(image);
	image.binding.needs_rebind = true;
	image.StateChanged();
	m_parked_images.emplace_back(id, m_scheduler.CurrentTick());
	if (m_parked_images.size() > MaxParkedImages) {
		DiscardParkedImage(m_parked_images.front().first);
		m_parked_images.erase(m_parked_images.begin());
	}
}

ImageId TextureCache::UnparkImage(const ImageInfo& info) {
	for (auto it = m_parked_images.begin(); it != m_parked_images.end(); ++it) {
		const auto id    = it->first;
		auto&      image = m_slot_images[id];
		if (!SameParkedLayout(image.info, info)) {
			continue;
		}
		m_parked_images.erase(it);
		image.info    = info;
		image.binding = {};
		RegisterImage(id);
		StencilPlanesChanged(image);
		WriteBackStencilCopies(id);
		return id;
	}
	return {};
}

void TextureCache::StencilPlanesChanged(const Image& depth) {
	for (const auto association: depth.stencil_ids) {
		const auto& plane = m_slot_images[association].info.data;
		const auto  epoch = ++m_image_set_epoch;
		m_image_set_changes[epoch % ImageSetChangeHistory] = {plane.address, plane.size};
		ForEachPage(plane.address, plane.size,
		            [this, epoch](uint64_t page) { m_image_page_epochs[page] = epoch; });
	}
}

void TextureCache::DiscardParkedImage(ImageId id) {
	auto& image = m_slot_images[id];
	for (const auto association: std::exchange(image.stencil_ids, {})) {
		FreeImage(association);
	}
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::DiscardParkedImages(uint64_t address, uint64_t size) {
	const auto tick = m_scheduler.CurrentTick();
	std::erase_if(m_parked_images, [&](const std::pair<ImageId, uint64_t>& parked) {
		const auto& data = m_slot_images[parked.first].info.data;
		const bool  discard =
		    size == 0 ? tick - std::min(tick, parked.second) > ParkedImageTicks
		              : data.address < address + size && address < data.End();
		if (discard) {
			DiscardParkedImage(parked.first);
		}
		return discard;
	});
}

ImageId TextureCache::FindStencilCopy(ImageId association, const ImageInfo& requested) {
	auto& copies = m_stencil_copies[association];
	for (const auto copy_id: copies) {
		const auto& copy = m_slot_images[copy_id].info;
		if (copy.pixel_format == requested.pixel_format && copy.type == requested.type &&
		    copy.extent == requested.extent && copy.resources == requested.resources) {
			return copy_id;
		}
	}
	auto info     = requested;
	info.data     = {};
	info.stencil  = {};
	info.metadata = {};
	const auto copy_id = m_slot_images.insert(m_graphics, m_scheduler, info);
	AttachImageVersion(copy_id);
	auto& copy             = m_slot_images[copy_id];
	copy.is_stencil_copy   = true;
	copy.depth_copy_source = association;
	copies.push_back(copy_id);
	return copy_id;
}

void TextureCache::TransferStencil(Image& source, Image& destination, std::span<vk::BufferImageCopy> reads,
                                   std::span<vk::BufferImageCopy> writes, uint64_t size) {
	static const bool direct = [] {
		const auto* value = std::getenv("KYTY_STENCIL_DIRECT_COPY");
		return value && std::strcmp(value, "1") == 0;
	}();
	static const bool time_stencil = [] {
		const auto* value = std::getenv("KYTY_STENCIL_GPU_TIMER");
		return SarosBucketTimerState::Enabled() && value && std::strcmp(value, "1") == 0;
	}();
	std::optional<SarosBucketScope> timing;
	if (time_stencil && DirectStencilRegion(m_graphics.maintenance8_enabled, source.backing,
	                                       destination.backing, reads, writes, size)) {
		// Enclose the entire logical transfer, including both commands in the scratch path.
		m_scheduler.EndRendering();
		const auto bucket = writes.front().imageSubresource.aspectMask == vk::ImageAspectFlagBits::eStencil
		                        ? SarosBucket::StencilWriteback : SarosBucket::StencilRefresh;
		timing.emplace(m_scheduler.Context(), m_scheduler.Current().Handle(), bucket, size);
	}
	if (direct) {
		const auto region = DirectStencilRegion(m_graphics.maintenance8_enabled, source.backing,
		                                        destination.backing, reads, writes, size);
		if (region) {
			// This scheduler's command pool uses the universal graphics queue family.
			m_scheduler.EndRendering();
			const auto command = m_scheduler.Current().Handle();
			const SarosBucketScope bucket(m_scheduler.Context(), command, SarosBucket::TexTransfer, size);
			const auto transition = [&](Image& image, vk::ImageLayout layout, vk::AccessFlags2 access) {
				const auto barriers = image.GetBarriers(layout, access, vk::PipelineStageFlagBits2::eCopy, {});
				if (barriers.empty()) return;
				vk::DependencyInfo dep {};
				dep.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
				dep.pImageMemoryBarriers = barriers.data();
				command.pipelineBarrier2(dep);
			};
			constexpr auto src_layout = vk::ImageLayout::eTransferSrcOptimal;
			constexpr auto dst_layout = vk::ImageLayout::eTransferDstOptimal;
			transition(source, src_layout, vk::AccessFlagBits2::eTransferRead);
			transition(destination, dst_layout, vk::AccessFlagBits2::eTransferWrite);
			command.copyImage(source.backing.image, src_layout, destination.backing.image, dst_layout, 1, &*region);
			const bool writeback = region->dstSubresource.aspectMask == vk::ImageAspectFlagBits::eStencil;
			static thread_local uint64_t hits[2] {};
			const auto n = ++hits[writeback];
			if (n == 1 || n % 256 == 0 || SarosGpuDetailFrame(m_scheduler.Context())) {
				std::fprintf(stderr, "[stencil-direct-copy] frame=%d direction=%s calls=%" PRIu64
				             " bytes=%" PRIu64 " src=%" PRIu64 " dst=%" PRIu64 "\n",
				             m_scheduler.Context().GetGpu().GetFrameNum(), writeback ? "writeback" : "refresh",
				             n, size, source.serial, destination.serial);
			}
			return;
		}
	}
	const auto scratch = m_tiler.GetScratchBuffer(size);
	for (auto& region: reads) region.bufferOffset += scratch.offset;
	for (auto& region: writes) region.bufferOffset += scratch.offset;
	destination.CopyStencilViaScratch(source, reads, writes, scratch.buffer, scratch.offset, size);
}

void TextureCache::RefreshStencilCopy(ImageId copy_id) {
	const auto  association_id = m_slot_images[copy_id].depth_copy_source;
	const auto* association = association_id ? m_slot_images.try_get(association_id) : nullptr;
	if (association == nullptr || !association->depth_id) {
		return;
	}
	const auto depth_before_plane = m_slot_images[association->depth_id].write_count;
	const bool plane_dirty = association->IsBufferModified() || association->IsCpuDirty();
	RefreshImage(association_id);
	const auto range = association->stencil_subresources;
	auto&      depth = m_slot_images[association->depth_id];
	auto&      copy  = m_slot_images[copy_id];
	if (depth.write_count == copy.depth_copy_writes ||
	    copy.write_count != copy.stencil_copy_writes) {
		return;
	}
	const auto levels = std::min(copy.backing.mip_levels, range.level_count);
	const auto layers = std::min(copy.backing.layers, range.layer_count);
	EXIT_IF(levels == 0 || layers == 0 || depth.backing.samples != 1 || copy.backing.samples != 1);
	std::vector<vk::BufferImageCopy> stencil_copies;
	std::vector<vk::BufferImageCopy> color_copies;
	uint64_t                         size = 0;
	for (uint32_t level = 0; level < levels; level++) {
		const vk::Extent3D extent {
		    std::min(std::max(depth.backing.extent.width >> level, 1u),
		             std::max(copy.backing.extent.width >> level, 1u)),
		    std::min(std::max(depth.backing.extent.height >> level, 1u),
		             std::max(copy.backing.extent.height >> level, 1u)),
		    1u};
		vk::BufferImageCopy region {};
		region.bufferOffset     = size;
		region.imageSubresource = {vk::ImageAspectFlagBits::eStencil, level, range.base_layer,
		                           layers};
		region.imageExtent      = extent;
		stencil_copies.push_back(region);
		region.imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, layers};
		color_copies.push_back(region);
		size += Common::AlignUp(uint64_t {extent.width} * extent.height * layers, uint64_t {4});
	}
	const auto depth_gen = depth.write_count, copy_gen = copy.write_count;
	TransferStencil(depth, copy, stencil_copies, color_copies, size);
	if (StencilOwnerTrace::Enabled() && StencilOwnerTrace::Depth(depth)) {
		const int frame = m_scheduler.Context().GetGpu().GetFrameNum();
		if (StencilOwnerTrace::InWindow(frame)) {
			StencilOwnerTrace::Pair("refresh", frame, m_scheduler.CurrentTick(), size, depth, *association,
			    copy, depth_before_plane, plane_dirty, depth_gen, copy_gen,
			    bool(m_graphics.GetFormatProperties(depth.backing.format).optimalTilingFeatures &
			         vk::FormatFeatureFlagBits::eSampledImage), m_graphics.attachment_feedback_loop_enabled);
		}
	}
	copy.depth_copy_writes   = depth.write_count;
	copy.stencil_copy_writes = copy.write_count;
}

void TextureCache::WriteBackStencilCopies(ImageId depth_id) {
	for (const auto association_id: m_slot_images[depth_id].stencil_ids) {
		const auto found = m_stencil_copies.find(association_id);
		if (found == m_stencil_copies.end()) {
			continue;
		}
		const auto range = m_slot_images[association_id].stencil_subresources;
		for (const auto copy_id: found->second) {
			auto& depth = m_slot_images[depth_id];
			auto& copy  = m_slot_images[copy_id];
			if (copy.write_count == copy.stencil_copy_writes) {
				continue;
			}
			const auto levels = std::min(copy.backing.mip_levels, range.level_count);
			const auto layers = std::min(copy.backing.layers, range.layer_count);
			EXIT_IF(levels == 0 || layers == 0 || depth.backing.samples != 1 ||
			        copy.backing.samples != 1);
			std::vector<vk::BufferImageCopy> stencil_copies;
			std::vector<vk::BufferImageCopy> color_copies;
			uint64_t                         size = 0;
			for (uint32_t level = 0; level < levels; level++) {
				const vk::Extent3D extent {
				    std::min(std::max(depth.backing.extent.width >> level, 1u),
				             std::max(copy.backing.extent.width >> level, 1u)),
				    std::min(std::max(depth.backing.extent.height >> level, 1u),
				             std::max(copy.backing.extent.height >> level, 1u)),
				    1u};
				vk::BufferImageCopy region {};
				region.bufferOffset     = size;
				region.imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, layers};
				region.imageExtent      = extent;
				color_copies.push_back(region);
				region.imageSubresource = {vk::ImageAspectFlagBits::eStencil, level,
				                           range.base_layer, layers};
				stencil_copies.push_back(region);
				size += Common::AlignUp(uint64_t {extent.width} * extent.height * layers,
				                        uint64_t {4});
			}
			const auto depth_gen = depth.write_count, copy_gen = copy.write_count;
			TransferStencil(copy, depth, color_copies, stencil_copies, size);
			if (StencilOwnerTrace::Enabled() && StencilOwnerTrace::Depth(depth)) {
				const int frame = m_scheduler.Context().GetGpu().GetFrameNum();
				if (StencilOwnerTrace::InWindow(frame)) {
					const auto& plane = m_slot_images[association_id];
					StencilOwnerTrace::Pair("writeback", frame, m_scheduler.CurrentTick(), size, depth,
					    plane, copy, depth_gen, plane.IsBufferModified() || plane.IsCpuDirty(), depth_gen, copy_gen,
					    bool(m_graphics.GetFormatProperties(depth.backing.format).optimalTilingFeatures &
					         vk::FormatFeatureFlagBits::eSampledImage), m_graphics.attachment_feedback_loop_enabled);
				}
			}
			copy.stencil_copy_writes = copy.write_count;
			copy.depth_copy_writes   = depth.write_count;
		}
	}
}

void TextureCache::ReleaseStencilCopies(ImageId association) {
	const auto found = m_stencil_copies.find(association);
	if (found == m_stencil_copies.end()) {
		return;
	}
	for (const auto copy_id: found->second) {
		auto& copy                = m_slot_images[copy_id];
		copy.depth_copy_source    = {};
		copy.binding.needs_rebind = true;
		copy.StateChanged();
		if (m_scheduler.Active()) {
			m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
		} else {
			m_slot_images.erase(copy_id);
		}
	}
	m_stencil_copies.erase(found);
}

ImageId TextureCache::FindBlockCopyLocked(ImageId source_id, ImageDesc& desc) {
	const auto& source = m_slot_images[source_id];
	const auto& view   = desc.view_info;
	EXIT_IF(view.level_count == 0 || view.layer_count == 0 ||
	        view.base_level + view.level_count > source.backing.mip_levels ||
	        view.base_layer + view.layer_count > source.backing.layers);
	const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
	                                   view.layer_count};
	auto& copies = m_block_copies[source_id];
	ImageId copy_id {};
	for (const auto existing_id: copies) {
		const auto& existing = m_slot_images[existing_id];
		if (existing.info.pixel_format == view.format && existing.block_copy_subresources == range) {
			copy_id = existing_id;
			break;
		}
	}
	if (!copy_id) {
		const uint32_t mip_w = std::max(source.backing.extent.width >> range.base_level, 1u);
		const uint32_t mip_h = std::max(source.backing.extent.height >> range.base_level, 1u);
		const uint32_t bw    = (mip_w + 3u) / 4u;
		const uint32_t bh    = (mip_h + 3u) / 4u;
		EXIT_IF(range.level_count > static_cast<uint32_t>(std::bit_width(std::max(bw, bh))));
		ImageInfo info {};
		info.pixel_format = view.format;
		info.guest_format = (!desc.info.IsBlock() &&
		                     desc.info.guest_format != Prospero::BufferFormat::kInvalid)
		                        ? desc.info.guest_format
		                        : (source.info.bytes_per_block == 8u
		                               ? Prospero::BufferFormat::k32_32UInt
		                               : Prospero::BufferFormat::k32_32_32_32UInt);
		info.type            = Prospero::ImageType::kColor2D;
		info.extent          = {bw, bh, 1u};
		info.resources       = {range.level_count, range.layer_count};
		info.bytes_per_block = source.info.bytes_per_block;
		info.samples         = 1u;
		info.tile_mode       = Prospero::TileMode::kLinear;
		copy_id              = m_slot_images.insert(m_graphics, m_scheduler, info);
		AttachImageVersion(copy_id);
		auto& copy                    = m_slot_images[copy_id];
		copy.is_block_copy            = true;
		copy.block_copy_source        = source_id;
		copy.block_copy_writes        = UINT64_MAX;
		copy.block_copy_subresources  = range;
		copies.push_back(copy_id);
		if (BlockArrayViewProxyTrace()) {
			const auto& src_info = m_slot_images[source_id].info;
			std::fprintf(stderr,
			             "[block-array-proxy] create src_addr=0x%" PRIx64
			             " src=%ux%u fmt=%d mips=%u layers=%u -> proxy=%ux%u fmt=%d "
			             "range=m%u+%u L%u+%u storage=%u\n",
			             src_info.data.address, src_info.extent.width, src_info.extent.height,
			             static_cast<int>(src_info.pixel_format), src_info.resources.levels,
			             src_info.resources.layers, bw, bh, static_cast<int>(view.format),
			             range.base_level, range.level_count, range.base_layer, range.layer_count,
			             desc.type == BindingType::Storage ? 1u : 0u);
		}
	}
	m_slot_images[copy_id].tick_accessed_last = m_gc_tick;
	desc.view_info.base_level                 = 0u;
	desc.view_info.base_layer                 = 0u;
	return copy_id;
}

bool TextureCache::BlockCopyCurrent(const Image& image) const {
	if (!image.is_block_copy || !image.block_copy_source) {
		return false;
	}
	const auto* source = m_slot_images.try_get(image.block_copy_source);
	return source != nullptr && source->registered && !source->binding.needs_rebind &&
	       source->write_count == image.block_copy_writes && !source->IsCpuDirty() &&
	       !source->IsBufferModified() && source->track_addr == source->info.data.address &&
	       source->track_addr_end == source->info.data.End();
}

void TextureCache::RefreshBlockCopy(ImageId copy_id, RefreshSite site) {
	const auto source_id = m_slot_images[copy_id].block_copy_source;
	if (!source_id) {
		return;
	}
	RefreshImage(source_id, site);
	auto& source              = m_slot_images[source_id];
	auto& copy                = m_slot_images[copy_id];
	source.tick_accessed_last = m_gc_tick;
	TouchImage(source);
	copy.tick_accessed_last = m_gc_tick;
	if (source.write_count == copy.block_copy_writes) {
		return;
	}
	const auto& range = copy.block_copy_subresources;
	EXIT_IF(range.level_count == 0 || range.level_count > 16u || range.layer_count == 0 ||
	        range.base_level + range.level_count > source.backing.mip_levels ||
	        range.base_layer + range.layer_count > source.backing.layers);
	std::array<vk::ImageCopy, 16> regions {};
	for (uint32_t i = 0; i < range.level_count; i++) {
		const uint32_t src_mip = range.base_level + i;
		const uint32_t mip_w   = std::max(source.backing.extent.width >> src_mip, 1u);
		const uint32_t mip_h   = std::max(source.backing.extent.height >> src_mip, 1u);
		auto&          region  = regions[i];
		region.srcSubresource  = {vk::ImageAspectFlagBits::eColor, src_mip, range.base_layer,
		                          range.layer_count};
		region.dstSubresource  = {vk::ImageAspectFlagBits::eColor, i, 0u, range.layer_count};
		region.extent          = {mip_w, mip_h, 1u};
	}
	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	source.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	               command);
	copy.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	             command);
	command.copyImage(source.backing.image, vk::ImageLayout::eTransferSrcOptimal, copy.backing.image,
	                  vk::ImageLayout::eTransferDstOptimal, range.level_count, regions.data());
	copy.block_copy_writes = source.write_count;
}

void TextureCache::WriteBackBlockCopy(ImageId copy_id) {
	std::scoped_lock lock {m_lock};
	auto*            copy_ptr = m_slot_images.try_get(copy_id);
	if (copy_ptr == nullptr || !copy_ptr->is_block_copy || !copy_ptr->block_copy_pending_writeback) {
		return;
	}
	copy_ptr->block_copy_pending_writeback = false;
	const auto source_id                   = copy_ptr->block_copy_source;
	auto*      source_ptr = source_id ? m_slot_images.try_get(source_id) : nullptr;
	if (source_ptr == nullptr || !source_ptr->registered) {
		return;
	}
	auto&       copy  = *copy_ptr;
	auto&       source = *source_ptr;
	const auto& range = copy.block_copy_subresources;
	EXIT_IF(range.level_count == 0 || range.level_count > 16u || range.layer_count == 0 ||
	        range.base_level + range.level_count > source.backing.mip_levels ||
	        range.base_layer + range.layer_count > source.backing.layers);
	std::array<vk::ImageCopy, 16> regions {};
	for (uint32_t i = 0; i < range.level_count; i++) {
		const uint32_t bw     = std::max(copy.backing.extent.width >> i, 1u);
		const uint32_t bh     = std::max(copy.backing.extent.height >> i, 1u);
		auto&          region = regions[i];
		region.srcSubresource = {vk::ImageAspectFlagBits::eColor, i, 0u, range.layer_count};
		region.dstSubresource = {vk::ImageAspectFlagBits::eColor, range.base_level + i,
		                         range.base_layer, range.layer_count};
		region.extent         = {bw, bh, 1u};
	}
	m_scheduler.EndRendering();
	auto command = m_scheduler.Current().Handle();
	copy.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	             command);
	source.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	               command);
	command.copyImage(copy.backing.image, vk::ImageLayout::eTransferSrcOptimal, source.backing.image,
	                  vk::ImageLayout::eTransferDstOptimal, range.level_count, regions.data());
	copy.block_copy_writes    = source.write_count;
	copy.tick_accessed_last   = m_gc_tick;
	source.tick_accessed_last = m_gc_tick;
	TouchImage(source);
}

void TextureCache::ReleaseBlockCopies(ImageId source_id) {
	const auto found = m_block_copies.find(source_id);
	if (found == m_block_copies.end()) {
		return;
	}
	for (const auto copy_id: found->second) {
		auto& copy                        = m_slot_images[copy_id];
		copy.block_copy_source            = {};
		copy.block_copy_pending_writeback = false;
		copy.binding.needs_rebind         = true;
		copy.StateChanged();
		if (m_scheduler.Active()) {
			m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
		} else {
			m_slot_images.erase(copy_id);
		}
	}
	m_block_copies.erase(found);
}

void TextureCache::CollectIdleBlockCopiesLocked() {
	if (m_block_copies.empty()) {
		return;
	}
	for (auto it = m_block_copies.begin(); it != m_block_copies.end();) {
		auto& copies = it->second;
		std::erase_if(copies, [&](ImageId copy_id) {
			auto* copy = m_slot_images.try_get(copy_id);
			if (copy == nullptr) {
				return true;
			}
			const bool idle = m_gc_tick > copy->tick_accessed_last + BlockCopyIdleTicks &&
			                  !copy->binding.is_bound && !copy->block_copy_pending_writeback &&
			                  copy->heap_refs.load(std::memory_order_relaxed) == 0u &&
			                  copy->table_pins == 0u;
			if (!idle) {
				return false;
			}
			copy->block_copy_source    = {};
			copy->binding.needs_rebind = true;
			copy->StateChanged();
			if (m_scheduler.Active()) {
				m_scheduler.DeferHostOperation([this, copy_id] { m_slot_images.erase(copy_id); });
			} else {
				m_slot_images.erase(copy_id);
			}
			return true;
		});
		if (copies.empty()) {
			it = m_block_copies.erase(it);
		} else {
			++it;
		}
	}
}

// SAROS_NULL_TEX_LOG=1: which entries of a bindless table are bound as an empty image, which image stood in their way, and
// for how many frames they stay empty. Under the texture cache's lock.
static bool NullTextureLogOn() {
	static const bool on = [] {
		const char* value = std::getenv("SAROS_NULL_TEX_LOG");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
struct NullTexture {
	uint64_t first = 0, last = 0, tries = 0;
	bool     open  = false;
};
static std::map<std::tuple<uint64_t, uint32_t, uint32_t, uint32_t>, NullTexture> g_null_textures;
static auto NullTextureKey(const ImageInfo& info) {
	return std::tuple {info.data.address, static_cast<uint32_t>(info.extent.width), static_cast<uint32_t>(info.extent.height),
	                   static_cast<uint32_t>(info.guest_format)};
}
static void NoteNullTextureBound(const ImageInfo& info, uint64_t frame) {
	const auto at = g_null_textures.find(NullTextureKey(info));
	if (at == g_null_textures.end() || !at->second.open) return;
	at->second.open = false;
	std::fprintf(stderr, "[null-tex] frame %llu: 0x%011llx %ux%u is bound now, was empty for %llu frames (%llu tries)\n",
	             static_cast<unsigned long long>(frame), static_cast<unsigned long long>(info.data.address), info.extent.width,
	             info.extent.height, static_cast<unsigned long long>(frame - at->second.first),
	             static_cast<unsigned long long>(at->second.tries));
}
static void LogNullTextureTotals(uint64_t frame) {
	static uint64_t next = 0;
	if (frame < next || g_null_textures.empty()) return;
	next           = frame + 300;
	uint64_t open  = 0, old = 0, oldest = 0;
	for (const auto& [key, entry]: g_null_textures) {
		if (!entry.open) continue;
		open++;
		old += frame - entry.first > 60 ? 1 : 0;
		oldest = std::max(oldest, frame - entry.first);
	}
	std::fprintf(stderr, "[null-tex] frame %llu: %zu textures were empty so far, %llu still are, %llu of them for more than 60 frames, "
	                     "the oldest for %llu\n",
	             static_cast<unsigned long long>(frame), g_null_textures.size(), static_cast<unsigned long long>(open),
	             static_cast<unsigned long long>(old), static_cast<unsigned long long>(oldest));
}
static void LogNullTexture(const char* why, const ImageInfo& wanted, const Image& there, uint64_t frame) {
	if (!NullTextureLogOn()) return;
	auto& entry = g_null_textures[NullTextureKey(wanted)];
	if (!entry.open) entry = {.first = frame, .open = true};
	entry.last = frame;
	LogNullTextureTotals(frame);
	if (entry.tries++ != 0) return;
	static std::atomic<uint32_t> lines {0};
	if (lines.fetch_add(1, std::memory_order_relaxed) >= 600) return;
	const auto describe = [](const ImageInfo& info) {
		return fmt::format("0x{:011x}+0x{:x} {}x{}x{} fmt {} type {} tile {} levels {} layers {} samples {}{}", info.data.address,
		                   info.data.size, info.extent.width, info.extent.height, info.extent.depth,
		                   static_cast<uint32_t>(info.guest_format), static_cast<uint32_t>(info.type),
		                   static_cast<uint32_t>(info.tile_mode), info.resources.levels, info.resources.layers, info.samples,
		                   info.IsDepth() ? " depth" : "");
	};
	std::fprintf(stderr, "[null-tex] frame %llu %s: wanted %s; there %s%s%s%s%s, %u heap references, %llu frames old\n",
	             static_cast<unsigned long long>(frame), why, describe(wanted).c_str(), describe(there.info).c_str(),
	             there.IsGpuModified() ? " gpu" : "", there.IsCpuDirty() ? " cpu-dirty" : "", there.IsBufferModified() ? " buffer" : "",
	             there.usage.render_target ? " target" : "", there.heap_refs.load(std::memory_order_relaxed),
	             static_cast<unsigned long long>(frame - there.tick_accessed_last));
}

ImageId TextureCache::FindImageImpl(ImageDesc& desc, bool exact_format, bool speculative,
                                    ImageId* depth_source) {
	ValidateImageViewDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		auto& exact = (*m_exact_lookups)[ExactLookupSlot(desc.info)];
		if (exact.valid && exact.exact_format == exact_format &&
		    desc.type != BindingType::VideoOut &&
		    exact.info.data.address == desc.info.data.address &&
		    std::memcmp(&exact.info, &desc.info, sizeof(ImageInfo)) == 0 &&
		    (exact.epoch == m_image_set_epoch ||
		     ImageEpochInRegionUnlocked(desc.info.data.address, desc.info.data.size) <=
		         exact.epoch)) {
			exact.epoch              = m_image_set_epoch;
			auto& image              = m_slot_images[exact.id];
			image.tick_accessed_last = m_gc_tick;
			TouchImage(image);
			result = exact.id;
			if (NeedsBlockArrayViewProxy(image, desc)) {
				result = FindBlockCopyLocked(result, desc);
			}
		}
	}
	if (result) {
		MaterializeColorClear(result, desc, metadata_base_layer);
		return result;
	}
	ImageOps::Validate(desc.info);
	{
		std::scoped_lock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool block_alias = false;
		ImageId stencil_copy {};

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				if (!m_slot_images[image.depth_id].registered) {
					if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
					    !desc.heap) {
						stencil_copy = FindStencilCopy(id, desc.info);
						break;
					}
					const auto depth_id = image.depth_id;
					std::erase_if(m_parked_images,
					              [depth_id](const std::pair<ImageId, uint64_t>& parked) {
						              return parked.first == depth_id;
					              });
					DiscardParkedImage(depth_id);
					continue;
				}
				result = id;
				break;
			}
			if (SameBacking(image.info, desc.info, exact_format)) {
				result = id;
			} else if (image.SafeToDownload() &&
			           BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		if (stencil_copy) {
			return stencil_copy;
		}
		const bool same_backing = static_cast<bool>(result);

		if (!result && !speculative && desc.type == BindingType::Texture && !desc.heap) {
			for (const auto candidate: candidates) {
				if (CanSnapshotBoundDepth(desc.info, m_slot_images[candidate])) {
					return FindDepthCopyLocked(candidate, desc.info);
				}
			}
		}
		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			for (const auto candidate: candidates) {
				view_mip                = -1;
				view_layer              = -1;
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto  overlap =
				    ResolveOverlap(merged_info, desc.type, candidate, result, speculative,
				                   desc.candidate);
				if (overlap.rejected) {
					if (overlap.bound_depth) {
						return NullForBoundDepth(desc, m_slot_images[candidate]);
					}
					if (depth_source != nullptr) {
						*depth_source = overlap.depth_source;
					}
					if (!overlap.depth_source) LogNullTexture("overlap", desc.info, m_slot_images[candidate], m_gc_tick);
					return {};
				}
				if (overlap.image) {
					result     = overlap.image;
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
					       image->heap_refs.load(std::memory_order_relaxed) != 0u &&
					       image->info.data.address == desc.info.data.address &&
					       image->info.type == desc.info.type &&
					       image->info.extent != desc.info.extent;
			    })) {
				if (NullTextureLogOn()) {
					for (const auto id: candidates) {
						const auto* image = m_slot_images.try_get(id);
						if (image != nullptr && image->registered && image->heap_refs.load(std::memory_order_relaxed) != 0u &&
						    image->info.data.address == desc.info.data.address && image->info.extent != desc.info.extent) {
							LogNullTexture(speculative ? "other size (table)" : "other size (heap)", desc.info, *image, m_gc_tick);
							break;
						}
					}
				}
				return {};
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			if (exact_format && resolved.info.pixel_format != desc.info.pixel_format) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				if (KeepsBoundDepth(desc.type, resolved)) {
					return NullForBoundDepth(desc, resolved);
				}
				FreeImage(result);
				result = {};
			}
		}
		if (result && same_backing && desc.type != BindingType::VideoOut) {
			auto& exact = (*m_exact_lookups)[ExactLookupSlot(desc.info)];
			std::memcpy(&exact.info, &desc.info, sizeof(ImageInfo));
			exact.id           = result;
			exact.epoch        = m_image_set_epoch;
			exact.exact_format = exact_format;
			exact.valid        = true;
		}
		if (!result) {
			result         = InsertImage(desc.info);
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified(BufferModSource::InsertGpuDirty);
			}
		}
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
		if (NullTextureLogOn() && desc.heap) {
			NoteNullTextureBound(desc.info, m_gc_tick);
			LogNullTextureTotals(m_gc_tick);
		}
		if (NeedsBlockArrayViewProxy(image, desc)) {
			result = FindBlockCopyLocked(result, desc);
		}
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

void TextureCache::UpdateImage(ImageId id, RefreshSite site) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id, site);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id) {
			owner = &m_slot_images[owner->depth_id];
			if (!owner->registered) {
				return;
			}
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc) {
	if (desc.type == BindingType::Storage) {
		CollectHotPagesOf(id);
	}
	std::scoped_lock lock {m_lock};
	if (m_slot_images[id].is_depth_copy && desc.type == BindingType::Texture) {
		RefreshDepthCopy(id);
		return m_slot_images[id].FindView(desc.view_info);
	}
	if (m_slot_images[id].is_stencil_copy &&
	    (desc.type == BindingType::Texture || desc.type == BindingType::Storage)) {
		RefreshStencilCopy(id);
		return m_slot_images[id].FindView(desc.view_info);
	}
	if (m_slot_images[id].is_block_copy &&
	    (desc.type == BindingType::Texture || desc.type == BindingType::Storage)) {
		const auto source_id  = m_slot_images[id].block_copy_source;
		auto*      source_ptr = source_id ? m_slot_images.try_get(source_id) : nullptr;
		if (source_ptr == nullptr || !source_ptr->registered || source_ptr->depth_id ||
		    source_ptr->binding.needs_rebind) {
			EXIT("TextureCache: block copy source requires rediscovery before final acquisition\n");
		}
		const bool first_write =
#if defined(ANYPS5_KYTY)
		    m_readback_first_writes &&
		    (!source_ptr->IsGpuModified() || source_ptr->IsDefinitelyCpuDirty()) &&
#else
		    m_readback_storage_images &&
		    (!source_ptr->IsGpuModified() || source_ptr->IsDefinitelyCpuDirty()) &&
#endif
		    !m_buffer_cache.HasOnlyGpuDirtyBytes(source_ptr->info.data.address,
		                                         source_ptr->info.data.size);
		RefreshBlockCopy(id, desc.type == BindingType::Storage ? RefreshSite::Storage
		                                                       : RefreshSite::Texture);
		auto& source = m_slot_images[source_id];
		auto& copy   = m_slot_images[id];
		if (desc.type == BindingType::Storage) {
			CommitGpuWrite(source);
			TrackImageDownload(source_id, source);
			if (first_write) {
				m_download_images.insert(source_id);
				m_download_image_count.store(static_cast<uint32_t>(m_download_images.size()),
				                             std::memory_order_release);
			}
			copy.block_copy_pending_writeback = true;
		}
		return copy.FindView(desc.view_info);
	}
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	const bool first_write =
#if defined(ANYPS5_KYTY)
	    m_readback_first_writes && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
#else
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
#endif
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	RefreshImage(id, desc.type == BindingType::Storage ? RefreshSite::Storage : RefreshSite::Texture);
	if (image.info.HasStencil() &&
	    desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			CommitGpuWrite(image);
			TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
				m_download_image_count.store(static_cast<uint32_t>(m_download_images.size()), std::memory_order_release);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	CollectHotPagesOf(id);
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (!image.usage.render_target) {
		image.usage.render_target = true;
		image.StateChanged();
	}
	RefreshImage(id, RefreshSite::RenderTarget);
	CommitGpuWrite(image);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindImageView(ImageId id, const ImageViewInfo& view_info) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	return image.FindView(view_info);
}

static bool FastImageClearEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_FAST_IMAGE_CLEAR");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc, ImageId* stencil,
                                            vk::Extent2D render_extent, uint32_t render_layers,
                                            bool skip_depth_refresh, bool skip_stencil_refresh) {
	CollectHotPagesOf(id);
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition "
		     "(depth 0x%016" PRIx64 " format %d %ux%u %ux%u, registered %d, stencil plane %d, "
		     "rebind %d)\n",
		     image.info.data.address, static_cast<int>(image.info.pixel_format),
		     image.info.extent.width, image.info.extent.height, image.info.resources.levels,
		     image.info.resources.layers, image.registered ? 1 : 0, image.depth_id ? 1 : 0,
		     image.binding.needs_rebind ? 1 : 0);
	}
	TouchImage(image);
	if (desc.info.HasStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                              static_cast<uint32_t>(offset / slice_size),
		                              desc.info.resources.layers};
	}
	image.info.stencil = desc.info.stencil;
	image.info.metadata = desc.info.metadata;
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.clear_mask.set();
		}
		metadata->second.owner = id;
		m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	}
	const bool fast_clear = FastImageClearEnabled();
	const auto& view      = desc.view_info;
	const bool full_clear = view.base_level == 0 && view.level_count == 1 && image.info.resources.levels == 1 &&
	                        view.base_layer == 0 && render_layers == image.info.resources.layers &&
	                        render_extent.width == image.info.extent.width &&
	                        render_extent.height == image.info.extent.height;
	// KYTY_EXACT_DEPTH_DISCARD=1: decide the depth record on its own. The depth record's upload writes only the
	// depth aspect (UploadImage with the record's aspect), and BeginRendering clears that aspect over the whole
	// image when skip_depth_refresh holds with a full render area, so the upload is overwritten before anything
	// reads it, whether or not the stencil plane is cleared too. The stencil plane keeps its own refresh below.
	// Conditions mirror what an upload would have done: single-sampled and uncompressed (InitializeImage returns
	// early for others without clearing the buffer mark), and the view really has a depth aspect, since the
	// load clear is only issued for an aspect the attachment has.
	// Default on since 2026-12-06 (kit clone: fires on 9,596 of 9,600 buffer-modified depth-target acquisitions on the
	// walk, pictures correct); KYTY_EXACT_DEPTH_DISCARD=0 restores the old rule.
	static const bool exact_depth_discard = [] {
		const char* value = std::getenv("KYTY_EXACT_DEPTH_DISCARD");
		return value == nullptr || value[0] != '0';
	}();
	const bool view_has_depth =
	    static_cast<bool>(ImageViewOps::DepthAspectMask(view.format) & vk::ImageAspectFlagBits::eDepth);
	const bool discard_depth =
	    exact_depth_discard
	        ? (fast_clear && skip_depth_refresh && full_clear && view_has_depth && image.info.samples == 1 &&
	           image.info.metadata.compression == VideoOutCompression::Uncompressed)
	        : (fast_clear && skip_depth_refresh && full_clear && (!desc.info.HasStencil() || skip_stencil_refresh));
	if (Common::FrameCensus::Enabled() && image.IsBufferModified()) {
		// Measurement for the exact depth/stencil refresh rule: which conditions hold when a
		// buffer-modified depth target is acquired. Bucket bits: 0 skip_depth, 1 skip_stencil,
		// 2 full_clear, 3 fast_clear, 4 has_stencil, 5 discarded.
		static std::array<std::atomic<uint64_t>, 64> buckets {};
		static std::atomic<uint64_t>                 calls {0};
		const unsigned b = (skip_depth_refresh ? 1u : 0u) | (skip_stencil_refresh ? 2u : 0u) |
		                   (full_clear ? 4u : 0u) | (fast_clear ? 8u : 0u) |
		                   (desc.info.HasStencil() ? 16u : 0u) | (discard_depth ? 32u : 0u);
		buckets[b].fetch_add(1, std::memory_order_relaxed);
		const auto c = calls.fetch_add(1, std::memory_order_relaxed) + 1;
		if (c <= 4 || c % 128u == 0u) {
			std::string line;
			for (unsigned i = 0; i < 64; i++) {
				const auto v = buckets[i].load(std::memory_order_relaxed);
				if (v != 0) {
					char tmp[32];
					std::snprintf(tmp, sizeof(tmp), " %02x:%llu", i, static_cast<unsigned long long>(v));
					line += tmp;
				}
			}
			std::fprintf(stderr,
			             "[depth-refresh-census] calls=%llu addr=0x%llx fmt=%d %ux%u render %ux%u layers %u/%u view l%u+%u L%u+%u buckets%s\n",
			             static_cast<unsigned long long>(c), static_cast<unsigned long long>(image.info.data.address),
			             static_cast<int>(image.info.pixel_format), image.info.extent.width, image.info.extent.height,
			             render_extent.width, render_extent.height, render_layers, image.info.resources.layers,
			             view.base_level, view.level_count, view.base_layer, view.layer_count, line.c_str());
		}
	}
	if (discard_depth) {
		if (exact_depth_discard && desc.info.HasStencil() && !skip_stencil_refresh) {
			static std::atomic_bool logged {false};
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::fprintf(stderr, "[exact-depth-discard] on: depth upload of a fully cleared depth target dropped, "
				                     "stencil plane refreshed (KYTY_EXACT_DEPTH_DISCARD=0 turns it off)\n");
			}
		}
		TrackImage(id);
		image.ClearBufferModified();
		image.RefreshComplete();
	} else {
		RefreshImage(id, RefreshSite::DepthTarget);
	}
	CommitGpuWrite(image);
	if (desc.info.HasStencil()) {
		const auto association = AssociateStencil(id, desc.info.stencil);
		RefreshImage(association);
		if (stencil != nullptr) {
			*stencil = association;
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::CollectHotPagesOf(ImageId id) {
	if (!m_page_manager.HasHotPages()) {
		return;
	}
	uint64_t begin = 0;
	uint64_t end   = 0;
	{
		std::scoped_lock lock {m_lock};
		const auto&      raw  = m_slot_images[id];
		const auto&      info = raw.is_block_copy && raw.block_copy_source
		                            ? m_slot_images[raw.block_copy_source].info
		                            : raw.info;
		begin                 = info.data.address;
		end                   = info.data.End();
		if (info.HasStencil()) {
			begin = std::min(begin, info.stencil.address);
			end   = std::max(end, info.stencil.End());
		}
	}
	if (end > begin) {
		m_scheduler.Context().CollectHotPageWrites(begin, end - begin);
	}
}

void TextureCache::MarkGpuWritten(ImageId id) {
	CollectHotPagesOf(id);
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified();
}

static bool StencilFillHeldPlaneOnly() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_FIX_STENCIL_FILL_HELD_PLANE");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
			if (StencilFillHeldPlaneOnly() && depth.info.stencil.address != address) {
				continue;
			}
		} else if (!owner.depth_id && owner.registered && owner.backing.image != nullptr &&
		           owner.info.samples == 1 &&
		           owner.info.metadata.compression == VideoOutCompression::Uncompressed &&
		           owner.info.data.address == address && owner.info.data.size == size) {
			candidate = owner.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
			                                 : vk::ImageAspectFlagBits::eColor;
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = candidate == vk::ImageAspectFlagBits::eStencil ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear, clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count,
	            subresources.base_layer, subresources.layer_count}, clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

bool TextureCache::TryFillZeroImage(CommandBuffer& command, uint64_t address, uint64_t size) {
	return FastImageClearEnabled() && ClearImageFromBuffer(command, address, size, 0u);
}

bool TextureCache::TryClearZeroVolumeSlice(CommandBuffer& command, Image& image, vk::Format format,
                                          const MetadataClear* clear) {
#if defined(ANYPS5_KYTY)
	static const bool enabled = [] {
		const char* setting = std::getenv("KYTY_VOLUME_SLICE_TRANSFER");
		return setting && std::strcmp(setting, "1") == 0;
	}();
	if (!enabled || !clear || clear->code != 0 || clear->desc.info.metadata.kind != ImageMetadataKind::Dcc ||
	    clear->range.aspectMask != vk::ImageAspectFlagBits::eColor || clear->range.levelCount != 1 ||
	    clear->range.layerCount != 1 || clear->range.baseMipLevel != 0 || !image.info.IsVolume() ||
	    format != vk::Format::eR16G16B16A16Sfloat || image.backing.format != format ||
	    image.backing.image_type != vk::ImageType::e3D || image.backing.extent != image.info.extent ||
	    image.backing.samples != 1 || !(image.backing.usage & vk::ImageUsageFlagBits::eTransferDst) ||
	    &command != &m_scheduler.Current()) return false;

	constexpr uint64_t capacity = 256 * 1024;
	const auto& extent = image.backing.extent;
	if (extent.depth <= 1 || uint64_t{extent.width} * extent.height > capacity / 8) return false;
	if (!m_zero_volume_slice) {
		m_zero_volume_slice = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
		    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst, capacity);
		m_zero_volume_slice->Fill(0, capacity, 0);
	}
	// DCC code 0 decodes to four positive floating-point zeros. Each tightly
	// packed texel has the same eight bytes a cleared RGBA16F attachment stores.
	const auto z = clear->range.baseArrayLayer;
	vk::BufferImageCopy region {};
	region.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	region.imageOffset = vk::Offset3D{0, 0, static_cast<int32_t>(z)};
	region.imageExtent = vk::Extent3D{extent.width, extent.height, 1};
	const auto native = command.Handle();
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, native);
	native.copyBufferToImage(m_zero_volume_slice->Handle(), image.backing.image,
	                         vk::ImageLayout::eTransferDstOptimal, 1, &region);
	CommitGpuWrite(image);
	if (extent.depth >= 128 && (z == 0 || z + 1 == extent.depth)) {
		static const bool trace = [] {
			const char* setting = std::getenv("KYTY_IMAGE_STAGING_TIMING");
			return setting && std::strcmp(setting, "1") == 0;
		}();
		if (trace) std::fprintf(stderr, "[volume-slice-transfer] addr=%#" PRIx64 " z=%u depth=%u at=%" PRIu64 "\n",
		                        image.info.data.address, z, extent.depth, Common::FrameCensus::Now());
	}
	return true;
#else
	return false;
#endif
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear,
                              const MetadataClear* pending) {
	auto& image = m_slot_images[id];
	const auto aspects = image.info.IsDepth() ? ImageViewOps::DepthAspectMask(image.backing.format)
	                                          : vk::ImageAspectFlagBits::eColor;
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (SarosGpuDetailFrame(m_scheduler.Context()) && !full_image &&
	    (image.IsBufferModified() || image.IsCpuDirty())) {
		std::fprintf(stderr,
		             "[saros-clear] addr=0x%llx fmt=%d aspects=0x%x clear=0x%x levels=%u+%u/%u layers=%u+%u/%u\n",
		             static_cast<unsigned long long>(image.info.data.address),
		             static_cast<int>(image.info.pixel_format), static_cast<unsigned>(VkImageAspectFlags(aspects)),
		             static_cast<unsigned>(VkImageAspectFlags(range.aspectMask)), range.baseMipLevel,
		             range.levelCount, image.info.resources.levels, range.baseArrayLayer, range.layerCount, layers);
	}
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id, RefreshSite::ClearImage, pending);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	if (TryClearZeroVolumeSlice(command, image, format, pending)) return;
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             const CommandRecorder& command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.linear_slice_stride != 0 ? info.linear_slice_stride
	                                                                : info.mip_layout[0].linear_size;
	const auto     transfer_bytes   = DepthAspectTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	if (guest_slice > full_slice_size) {
		EXIT("TextureCache: depth download of %ux%u (pitch %u, %u levels, %u layers, tile mode %u, format %d, "
		     "%u bytes per block): guest slice %" PRIu64 " bytes > linear slice %" PRIu64 "\n",
		     info.extent.width, info.extent.height, info.pitch, info.resources.levels, layers,
		     static_cast<uint32_t>(info.tile_mode), static_cast<int>(info.pixel_format),
		     info.bytes_per_block, guest_slice, static_cast<uint64_t>(full_slice_size));
	}
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
#if defined(ANYPS5_KYTY)
			m_tiler.TileImage(image, copies, destination, destination_offset, info.data.size);
#else
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
#endif
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
#if defined(ANYPS5_KYTY)
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size, destination,
		             destination_offset, info.data.size, info);
#else
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
#endif
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
#if defined(ANYPS5_KYTY)
		m_tiler.TileImage(image, copies, destination, destination_offset, destination_size, levels);
#else
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
#endif
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto& image = m_texture_cache.m_slot_images[selected];
	if (!image.SafeToDownload()) {
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	InvalidateCopyFeedback(image.info.data.address, copy_size);
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	return true;
}

#if defined(ANYPS5_KYTY)
static bool CompareWriteBackEnabled() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_COMPARE_WRITE_BACK");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_COMPARE_WRITE_BACK: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

namespace {

class PooledBytes {
public:
	PooledBytes() = default;
	PooledBytes(std::unique_ptr<uint8_t[]> data, uint64_t capacity)
	    : m_data(std::move(data)), m_capacity(capacity) {}
	PooledBytes(PooledBytes&& other) noexcept = default;
	PooledBytes& operator=(PooledBytes&& other) noexcept {
		Return();
		m_data     = std::move(other.m_data);
		m_capacity = other.m_capacity;
		return *this;
	}
	PooledBytes(const PooledBytes&)            = delete;
	PooledBytes& operator=(const PooledBytes&) = delete;
	~PooledBytes() { Return(); }

	[[nodiscard]] uint8_t* Data() const noexcept { return m_data.get(); }
	explicit operator bool() const noexcept { return m_data != nullptr; }

	static PooledBytes Acquire(uint64_t size);

private:
	struct Free {
		std::unique_ptr<uint8_t[]> data;
		uint64_t                   capacity = 0;
	};
	struct Pool {
		std::mutex        mutex;
		std::vector<Free> free;
		uint64_t          bytes = 0;
	};
	static constexpr uint64_t MaxPooledBytes = 256ull * 1024 * 1024;
	static Pool&              Shared() {
		static Pool pool;
		return pool;
	}
	void Return() noexcept;

	std::unique_ptr<uint8_t[]> m_data;
	uint64_t                   m_capacity = 0;
};

PooledBytes PooledBytes::Acquire(uint64_t size) {
	auto& pool = Shared();
	{
		std::scoped_lock lock {pool.mutex};
		auto             best = pool.free.end();
		for (auto it = pool.free.begin(); it != pool.free.end(); ++it) {
			if (it->capacity >= size && (best == pool.free.end() || it->capacity < best->capacity)) {
				best = it;
			}
		}
		if (best != pool.free.end()) {
			PooledBytes bytes {std::move(best->data), best->capacity};
			pool.bytes -= best->capacity;
			pool.free.erase(best);
			return bytes;
		}
	}
	return {std::make_unique_for_overwrite<uint8_t[]>(size), size};
}

void PooledBytes::Return() noexcept {
	if (!m_data) {
		return;
	}
	auto&            pool = Shared();
	std::scoped_lock lock {pool.mutex};
	pool.bytes += m_capacity;
	pool.free.push_back({std::move(m_data), m_capacity});
	while (pool.bytes > MaxPooledBytes) {
		const auto smallest = std::ranges::min_element(pool.free, {}, &Free::capacity);
		pool.bytes -= smallest->capacity;
		pool.free.erase(smallest);
	}
}

void WriteBackChanged(const BufferCache& buffer_cache, uint64_t address, const uint8_t* result,
                      const uint8_t* snapshot, uint64_t size) {
	constexpr uint64_t Block = 64ull * 1024;
	WriteBackCounts    counts {};
	bool               discard_all = buffer_cache.HasCommandOrSegmentBlocks(address, size);
	if (!discard_all) {
		for (uint64_t offset = 0; offset < size; offset += Block) {
			const uint64_t block_bytes = std::min(Block, size - offset);
			const auto*    live        = static_cast<const uint8_t*>(
			    LibKernel::Memory::FindBackingPointer(address + offset, block_bytes));
			if (live != nullptr) {
				if (std::memcmp(live, snapshot + offset, block_bytes) != 0) {
					discard_all = true;
					break;
				}
			} else {
				const auto current = PooledBytes::Acquire(block_bytes);
				if (!LibKernel::Memory::TryReadBacking(address + offset, current.Data(), block_bytes)) {
					return;
				}
				if (std::memcmp(current.Data(), snapshot + offset, block_bytes) != 0) {
					discard_all = true;
					break;
				}
			}
		}
	}
	if (discard_all) {
		counts.kept = size;
	}
	for (uint64_t offset = 0; !discard_all && offset < size; offset += Block) {
		if (buffer_cache.HasCommandOrSegmentBlocks(address + offset, std::min(Block, size - offset))) {
			counts.kept += size - offset;
			break;
		}
		const uint64_t block_bytes = std::min(Block, size - offset);
		auto*          live        = static_cast<uint8_t*>(
		    LibKernel::Memory::FindWritableBackingPointer(address + offset, block_bytes));
		if (live != nullptr && (reinterpret_cast<uintptr_t>(live) & 7u) == 0 && (block_bytes & 7u) == 0) {
			if (std::memcmp(result + offset, snapshot + offset, block_bytes) == 0) {
				continue;
			}
			if (std::memcmp(live, snapshot + offset, block_bytes) != 0) {
				counts.kept += size - offset;
				break;
			}
			uint64_t first_written = UINT64_MAX;
			uint64_t last_written  = 0;
			bool     aborted       = false;
			for (uint64_t q = 0; q < block_bytes; q += sizeof(uint64_t)) {
				uint64_t expected = 0;
				uint64_t desired  = 0;
				std::memcpy(&expected, snapshot + offset + q, sizeof(uint64_t));
				std::memcpy(&desired, result + offset + q, sizeof(uint64_t));
				if (expected == desired) {
					const uint64_t cur = __atomic_load_n(reinterpret_cast<const uint64_t*>(live + q), __ATOMIC_ACQUIRE);
					if (cur != expected) {
						counts.kept += size - (offset + q);
						aborted = true;
						break;
					}
					continue;
				}
				if (!__atomic_compare_exchange_n(reinterpret_cast<uint64_t*>(live + q), &expected, desired,
				                                 false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
					counts.kept += size - (offset + q);
					aborted = true;
					break;
				}
				if (first_written == UINT64_MAX) {
					first_written = q;
				}
				last_written = q + sizeof(uint64_t);
				counts.written += sizeof(uint64_t);
			}
			if (first_written != UINT64_MAX) {
				LibKernel::Memory::NoteEmulatorWrite(address + offset + first_written,
				                                     last_written - first_written);
			}
			if (aborted) {
				break;
			}
			continue;
		}
		const auto current = PooledBytes::Acquire(block_bytes);
		if (!LibKernel::Memory::TryReadBacking(address + offset, current.Data(), block_bytes)) {
			return;
		}
		if (std::memcmp(current.Data(), snapshot + offset, block_bytes) != 0) {
			counts.kept += size - offset;
			break;
		}
		if (std::memcmp(result + offset, snapshot + offset, block_bytes) != 0) {
			LibKernel::Memory::WriteBacking(address + offset, result + offset, block_bytes);
			counts.written += block_bytes;
		}
	}
	if (counts.kept != 0) {
		char detail[128];
		std::snprintf(detail, sizeof(detail),
		              "%" PRIu64 " bytes kept, %" PRIu64 " of %" PRIu64 " bytes written",
		              counts.kept, counts.written, size);
		Common::HackNotice::Report("image write-back kept bytes the game wrote after the read",
		                           "TextureCache::DownloadImageMemory", 0, address, detail);
	}
}

}
#endif

bool TextureCache::DownloadImageMemory(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range = image.info.data;
	if (m_buffer_cache.HasCommandOrSegmentBlocks(range.address, range.size)) {
		return false;
	}
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		return false;
	}
#if defined(ANYPS5_KYTY)
	PooledBytes snapshot;
	if (CompareWriteBackEnabled()) {
		snapshot = PooledBytes::Acquire(range.size);
		std::memcpy(snapshot.Data(), download.mapped, range.size);
	}
#endif
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	const WriteBack write_back {range, m_scheduler.CurrentTick()};
	{
		std::scoped_lock write_back_lock {m_write_back_mutex};
		m_write_backs.push_back(write_back);
		m_write_back_count.store(static_cast<uint32_t>(m_write_backs.size()), std::memory_order_release);
	}
	if (m_readback_storage_images) {
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	m_scheduler.DeferPriorityOperation(
	    [this, download = std::move(download), write_back, trapped = m_readback_storage_images
#if defined(ANYPS5_KYTY)
	     , snapshot = std::move(snapshot)
#endif
	] {
		    download.buffer->Invalidate(download.offset, write_back.range.size);
#if defined(ANYPS5_KYTY)
		    if (snapshot) {
			    WriteBackChanged(m_buffer_cache, write_back.range.address, download.mapped,
			                     snapshot.Data(), write_back.range.size);
		    } else {
			    LibKernel::Memory::WriteBacking(write_back.range.address, download.mapped,
			                                    write_back.range.size);
		    }
#else
		    LibKernel::Memory::WriteBacking(write_back.range.address, download.mapped,
		                                    write_back.range.size);
#endif
		    if (trapped) {
			    m_page_manager.UpdatePageWatchers<false, true>(write_back.range.address,
			                                                   write_back.range.size);
		    }
		    {
			    std::scoped_lock write_back_lock {m_write_back_mutex};
			    if (const auto it = std::ranges::find_if(
			            m_write_backs, [&](const WriteBack& pending) { return pending == write_back; });
			        it != m_write_backs.end()) {
				    m_write_backs.erase(it);
			    }
			    m_write_back_count.store(static_cast<uint32_t>(m_write_backs.size()),
			                             std::memory_order_release);
		    }
	    },
	    range.address, range.size);
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (!m_readback_storage_images) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size, BufferModSource source) {
	std::scoped_lock lock {m_lock};
	const bool detail = SarosGpuDetailFrame(m_scheduler.Context(), true);
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (image.info.data.address != address) {
			return;
		}
		if (detail) {
			std::fprintf(stderr,
			             "[saros-buffer-mark] src=%u shader=0x%016llx addr=0x%llx write_size=%llu image=%ux%ux%u fmt=%d "
			             "image_size=%llu target=%d gpu=%d bm=%d prefix=%d\n",
			             static_cast<unsigned>(source), static_cast<unsigned long long>(SarosCurrentShader()),
			             static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
			             image.info.extent.width, image.info.extent.height, image.info.extent.depth,
			             static_cast<int>(image.info.pixel_format),
			             static_cast<unsigned long long>(image.info.data.size), IsTargetImage(image) ? 1 : 0,
			             image.IsGpuModified() ? 1 : 0, image.IsBufferModified() ? 1 : 0,
			             PrefixMergeable(image, size) ? 1 : 0);
		}
		if (PrefixMergeable(image, size)) {
			// A small buffer (a counter, indirect arguments) that starts at the image's base changes at most the
			// first tile block; the rest of the image stays as it is, as on the console's unified memory.
			const bool had_gpu = image.IsGpuModified();
			image.ClearGpuModified();
			image.MarkBufferModifiedPrefix(source, size, had_gpu);
			return;
		}
		image.ClearGpuModified();
		image.MarkBufferModified(source);
	});
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.first_tail_level -= std::min(first, info.first_tail_level);
	uint64_t linear = 0;
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
		mip.linear_offset = Common::AlignUp<uint64_t>(linear, std::max(info.bytes_per_block, 4u));
		linear            = mip.linear_offset + mip.linear_size;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	return true;
}

bool TextureCache::IsRegionGpuModified(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid()) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	bool             modified = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		modified = !image.depth_id && image.IsGpuModified() && !image.IsDefinitelyCpuDirty();
		return modified;
	});
	return modified;
}

bool TextureCache::HasPendingGuestReadback(uint64_t address, uint64_t size) {
	if (!GuestRange {address, size}.Valid()) {
		return false;
	}
	if (m_write_back_count.load(std::memory_order_acquire) != 0) {
		const auto       begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
		const auto       end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
		std::scoped_lock write_back_lock {m_write_back_mutex};
		for (const auto& write_back: m_write_backs) {
			if (write_back.range.address < end && begin < write_back.range.End()) {
				return true;
			}
		}
	}
	if (m_lazy_images.load(std::memory_order_acquire) == 0 &&
	    m_download_image_count.load(std::memory_order_acquire) == 0) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	bool             pending = false;
	ForEachImageInRegion(address, size, [&](ImageId id, Image& image) {
		pending = !image.depth_id && image.IsGpuModified() && !image.IsDefinitelyCpuDirty() &&
		          (image.readback_begin != 0 || m_download_images.contains(id));
		return pending;
	});
	return pending;
}

bool TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	ImagePageTable::PageRange pages {};
	if (ImagePageTable::TryGetPageRange(address, size, pages) &&
	    !m_registered_pages.Any(pages.first, pages.last_exclusive)) {
		return false;
	}
	FlushLazyReadback(address, size);
	std::scoped_lock lock {m_lock};
	const auto       page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto       page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			if (TryInvalidatePartial(owner, address, size, PartialDirtyGranule)) {
				continue;
			}
			owner.MarkCpuDirty();
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else if (!TryFloatImage(id, owner)) {
			MarkAsMaybeDirty(id, owner);
		}
	}
	return image_ids.size() != 0;
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	return found != m_surface_metas.end();
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	return found->second.clear_mask.test(slice);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	found->second.clear_mask.set();
	m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool TextureCache::CoversMeta(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	const auto* owner = m_slot_images.try_get(found->second.owner);
	if (owner == nullptr || owner->info.metadata.range.address != address) {
		return true;
	}
	const auto& info = owner->info;
	return size >= info.metadata.range.size / std::max(info.resources.layers, 1u);
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	found->second.clear_mask.set(slice, is_clear);
	m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool TextureCache::HasGpuWrittenImages(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             written = false;
	ForEachImageInRegion(address, size, [&](ImageId id, Image& image) {
		written = image.IsGpuModified() || image.readback_begin != 0 ||
		          m_download_images.contains(id);
		return written;
	});
	return written;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	ImagePageTable::PageRange pages {};
	if (ImagePageTable::TryGetPageRange(address, size, pages) &&
	    !m_registered_pages.Any(pages.first, pages.last_exclusive)) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	DiscardParkedImages(address, size);
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	m_meta_epoch.fetch_add(1, std::memory_order_relaxed);
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		if (owner->Overlaps(address, size) &&
		    (address > owner->info.data.address || address + size < owner->info.data.End()) &&
		    TryInvalidatePartial(*owner, address, size, TRACKER_PAGE_SIZE)) {
			continue;
		}
		FreeImage(id);
	}
}

void TextureCache::MapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> mapped_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image& image) {
		if (image.partial_candidate && image.Overlaps(address, size)) {
			mapped_images.push_back(id);
		}
	});
	for (const auto id: mapped_images) {
		auto& owner = m_slot_images[id];
		if (TryInvalidatePartial(owner, address, size, TRACKER_PAGE_SIZE)) {
			continue;
		}
		owner.MarkCpuDirty();
		UntrackImage(id);
	}
}

// A large image with GPU content is dead when the game has not written it for a while and has since written something newer
// over its memory: on the console those texels are gone. Render targets of a frame layout the game has left are the usual
// case; the bindless table keeps pointing at them, so nothing else ever frees them. An image nothing holds (and nothing has
// used for that long) counts from half of its memory on; one the bindless heap holds reads as empty afterwards, so it
// counts only when written over completely (one 64 KiB block of padding aside).
std::vector<ImageId> TextureCache::CollectStaleTargets() {
	constexpr uint64_t   StaleMinBytes = 4ull << 20;
	constexpr uint64_t   ScanTicks     = 8;
	std::vector<ImageId> stale;
	if (!m_stale_targets) {
		return stale;
	}
	std::scoped_lock lock {m_lock};
	if (m_gc_tick < m_stale_scan_at) {
		return stale;
	}
	m_stale_scan_at    = m_gc_tick + ScanTicks;
	const bool pressed = m_total_used_memory >= m_critical_gc_memory;
	std::vector<ImageId> quiet;
	m_slot_images.ForEach([&](ImageId id, Image& image) {
		if (image.write_count != image.seen_writes) {
			image.seen_writes  = image.write_count;
			image.written_tick = m_gc_tick;
			return;
		}
		if (!pressed || !image.registered || image.written_tick == 0 || m_gc_tick - image.written_tick < m_stale_ticks ||
		    !image.IsGpuModified() || image.AccountedSize() < StaleMinBytes || image.depth_id || image.usage.video_out ||
		    image.table_pins != 0 || image.binding.is_bound || image.binding.is_target || m_download_images.contains(id) ||
		    (image.heap_refs.load(std::memory_order_relaxed) == 0u && m_gc_tick - image.tick_accessed_last < m_stale_ticks)) {
			return;
		}
		quiet.push_back(id);
	});
	for (const auto id: quiet) {
		const auto&    image = m_slot_images[id];
		const uint64_t size  = image.info.data.size;
		const bool     held  = image.heap_refs.load(std::memory_order_relaxed) != 0u;
		const uint64_t taken = TakenOverBytes(id);
		if ((held ? taken + 0x10000 >= size : taken * 2 >= size) && !DependentsHeld(id)) {
			stale.push_back(id);
		}
	}
	return stale;
}

bool TextureCache::DependentsHeld(ImageId id) {
	const auto held = [&](ImageId other) {
		const auto* image = m_slot_images.try_get(other);
		return image != nullptr && (image->table_pins != 0 || image->heap_refs.load(std::memory_order_relaxed) != 0u);
	};
	const auto any_held = [&](const std::unordered_map<ImageId, std::vector<ImageId>>& copies, ImageId source) {
		const auto found = copies.find(source);
		return found != copies.end() && std::ranges::any_of(found->second, held);
	};
	if (any_held(m_depth_copies, id) || any_held(m_block_copies, id) || any_held(m_stencil_copies, id)) {
		return true;
	}
	if (const auto found = m_depth_feedback_copies.find(id); found != m_depth_feedback_copies.end() && held(found->second)) {
		return true;
	}
	return std::ranges::any_of(m_slot_images[id].stencil_ids, [&](ImageId association) {
		return held(association) || any_held(m_stencil_copies, association);
	});
}

// Bytes of the image's memory that a GPU image written after it has taken over.
uint64_t TextureCache::TakenOverBytes(ImageId id) {
	const auto&    image = m_slot_images[id];
	const uint64_t begin = image.info.data.address;
	const uint64_t end   = image.info.data.End();
	std::vector<std::pair<uint64_t, uint64_t>> newer;
	ForEachImageInRegion(begin, image.info.data.size, [&](ImageId other_id, Image& other) {
		if (other_id == id || !other.registered || !other.IsGpuModified() || other.written_tick <= image.written_tick) {
			return;
		}
		const uint64_t from = std::max(begin, other.info.data.address);
		const uint64_t to   = std::min(end, other.info.data.End());
		if (from < to) {
			newer.emplace_back(from, to);
		}
	});
	std::sort(newer.begin(), newer.end());
	uint64_t taken = 0, reached = begin;
	for (const auto& [from, to]: newer) {
		if (to > reached) {
			taken += to - std::max(from, reached);
			reached = to;
		}
	}
	return taken;
}

void TextureCache::FreeStaleTargets(const std::vector<ImageId>& ids) {
	std::scoped_lock lock {m_lock};
	for (const auto id: ids) {
		auto* image = m_slot_images.try_get(id);
		if (image == nullptr || !image->registered || image->table_pins != 0 ||
		    image->heap_refs.load(std::memory_order_relaxed) != 0u || DependentsHeld(id)) {
			continue;
		}
		m_stale_freed++;
		m_stale_freed_bytes += image->AccountedSize();
		FreeImage(id);
	}
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	DiscardParkedImages(0, 0);
	CollectIdleBlockCopiesLocked();
	uint64_t live_budget = 0;
	if (m_graphics.CanReportMemoryUsage()) {
		const auto mem      = m_graphics.GetDeviceMemoryStatus();
		m_total_used_memory = mem.usage;
		live_budget         = mem.budget;
		UpdateGcThresholds(live_budget);
	}
	uint64_t idle_age = 0;
#if defined(ANYPS5_KYTY)
	if (m_gc_idle_time.count() > 0 || m_gc_log) {
		const auto now = std::chrono::steady_clock::now();
		if (m_gc_idle_time.count() > 0) {
			// Ticks come per suspend point (~65-120 per second here), so 16 ticks is a fraction of a second;
			// the first tier also wants m_gc_idle_time without use. Until the session is that old, nothing qualifies.
			if (m_gc_tick_times.empty() || now - m_gc_tick_times.back().first >= std::chrono::milliseconds(250)) {
				m_gc_tick_times.emplace_back(now, tick);
			}
			while (m_gc_tick_times.size() > 1 && now - m_gc_tick_times[1].first >= m_gc_idle_time) {
				m_gc_tick_times.pop_front();
			}
			idle_age = now - m_gc_tick_times.front().first >= m_gc_idle_time ? tick - m_gc_tick_times.front().second : tick;
		}
		if (m_gc_log) {
			// Every 10 s: device memory use and what the collector freed ([texture-gc]).
			if (m_gc_report_at == std::chrono::steady_clock::time_point {}) {
				m_gc_report_at = now + std::chrono::seconds(10);
			} else if (now >= m_gc_report_at) {
				size_t   live_images   = 0;
				uint64_t accounted     = 0;
				uint64_t unpinned      = 0;
				uint64_t heap_pinned   = 0;
				uint64_t table_pinned  = 0;
				uint64_t target_bytes  = 0;
				m_slot_images.ForEach([&](ImageId, const Image& img) {
					if (!img.registered) return;
					const auto sz = img.AccountedSize();
					live_images++;
					accounted += sz;
					if (img.usage.render_target || img.info.IsDepth()) target_bytes += sz;
					const bool hp = img.heap_refs.load(std::memory_order_relaxed) != 0u;
					const bool tp = img.table_pins != 0u;
					if (hp) heap_pinned += sz;
					if (tp) table_pinned += sz;
					if (!hp && !tp) unpinned += sz;
				});
				std::fprintf(stderr,
				             "[texture-gc] use %" PRIu64 " MiB (budget now %" PRIu64 ", frees %" PRIu64 ", pressure %" PRIu64
				             ", critical %" PRIu64 "); %zu images %" PRIu64 " MiB (unpinned %" PRIu64 ", heap %" PRIu64
				             ", table %" PRIu64 ", targets %" PRIu64 "); last 10 s: %" PRIu64 " ticks, %" PRIu64
				             " images freed (%" PRIu64 " MiB)\n",
				             m_total_used_memory >> 20, live_budget >> 20, m_trigger_gc_memory >> 20,
				             m_pressure_gc_memory >> 20, m_critical_gc_memory >> 20, live_images, accounted >> 20,
				             unpinned >> 20, heap_pinned >> 20, table_pinned >> 20, target_bytes >> 20,
				             tick - m_gc_report_tick, m_gc_freed, m_gc_freed_bytes >> 20);
				if (m_stale_targets) {
					std::fprintf(stderr, "[texture-gc] stale targets freed so far: %" PRIu64 " images, %" PRIu64 " MiB\n", m_stale_freed,
					             m_stale_freed_bytes >> 20);
				}
				// KYTY_TEXTURE_GC_LOG=2: why large GPU images are still there, and the biggest groups of equal images.
				if (m_gc_detail) {
					constexpr const char* Why[] = {"written lately", "never seen written", "bound", "not taken over",
					                               "part taken over", "dead"};
					uint64_t              bytes[2][6] = {};
					std::vector<ImageId>  large;
					m_slot_images.ForEach([&](ImageId id, const Image& img) {
						if (img.registered && img.IsGpuModified() && img.AccountedSize() >= (4ull << 20)) large.push_back(id);
					});
					for (const auto id: large) {
						const auto& img  = m_slot_images[id];
						const int   held = img.heap_refs.load(std::memory_order_relaxed) != 0u ? 1 : 0;
						int         why  = 0;
						if (img.written_tick == 0) {
							why = 1;
						} else if (tick - img.written_tick >= m_stale_ticks) {
							if (img.binding.is_bound || img.binding.is_target) {
								why = 2;
							} else {
								const auto taken = TakenOverBytes(id);
								why              = taken == 0 ? 3 : taken * 2 < img.info.data.size ? 4 : 5;
							}
						}
						bytes[held][why] += img.AccountedSize();
					}
					for (int held = 0; held < 2; ++held) {
						std::fprintf(stderr, "[texture-gc] large GPU images %s:", held != 0 ? "held by the heap" : "free of the heap");
						for (int why = 0; why < 6; ++why) {
							std::fprintf(stderr, " %s %" PRIu64 " MiB%s", Why[why], bytes[held][why] >> 20, why < 5 ? "," : "\n");
						}
					}
					struct Sum {
						uint64_t count = 0, bytes = 0;
					};
					std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool, bool>, Sum> groups;
					m_slot_images.ForEach([&](ImageId, const Image& img) {
						if (!img.registered) return;
						auto& sum = groups[{img.info.extent.width, img.info.extent.height, img.info.extent.depth, img.info.resources.layers,
						                    img.info.resources.levels, static_cast<uint32_t>(img.info.guest_format), img.usage.render_target,
						                    img.info.IsDepth(), img.heap_refs.load(std::memory_order_relaxed) != 0u}];
						sum.count++, sum.bytes += img.AccountedSize();
					});
					std::vector<std::pair<uint64_t, decltype(groups)::key_type>> order;
					for (const auto& [key, sum]: groups) order.emplace_back(sum.bytes, key);
					std::sort(order.rbegin(), order.rend());
					for (size_t i = 0; i < std::min<size_t>(order.size(), 16); ++i) {
						const auto& [w, h, d, layers, levels, format, target, depth, heap] = order[i].second;
						std::fprintf(stderr, "[texture-gc]   %" PRIu64 " x %ux%ux%u layers %u levels %u fmt %u%s%s%s = %" PRIu64 " MiB\n",
						             groups[order[i].second].count, w, h, d, layers, levels, format, target ? " target" : "",
						             depth ? " depth" : "", heap ? " heap" : "", order[i].first >> 20);
					}
				}
				m_gc_report_at   = now + std::chrono::seconds(10);
				m_gc_report_tick = tick;
				m_gc_freed = m_gc_freed_bytes = 0;
			}
		}
	}
#endif
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	if (m_total_used_memory >= m_pressure_gc_memory) {
		m_graphics.TrimRecycledImages();
	}
	const auto collect = [&](uint64_t min_age, size_t max_deletions, size_t max_downloads, uint64_t stop_below) {
		const uint64_t       age = std::min(min_age, tick);
		std::vector<ImageId> candidates;
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		size_t deletions      = max_deletions;
		size_t downloads_left = max_downloads;
		for (const auto id: candidates) {
			if (deletions == 0 || m_total_used_memory < stop_below) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u || owner->table_pins != 0) {
				TouchImage(*owner);
				continue;
			}
			if (owner->usage.render_target && owner->info.extent.width <= 1024 &&
			    owner->info.extent.height <= 1024) {
				continue;
			}
			if (owner->SafeToDownload()) {
				if (downloads_left == 0 || owner->info.HasStencil() || !DownloadImageMemory(id)) {
					continue;
				}
				--downloads_left;
			}
			--deletions;
			m_gc_freed++;
			m_gc_freed_bytes += owner->info.data.size;
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
		}
	};
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(80, 64, 0, m_pressure_gc_memory);
		if (m_total_used_memory >= m_critical_gc_memory + (512ull << 20)) {
			collect(32, 96, 0, m_critical_gc_memory);
		}
	} else if (m_total_used_memory >= m_pressure_gc_memory) {
		collect(160, 32, 0, m_trigger_gc_memory);
	} else {
		collect(std::max(m_gc_base_age, idle_age), 16, 0, m_trigger_gc_memory);
	}
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

bool TextureCache::DownloadQueuedImages() {
	if (!HasDownloadImages()) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
	}
	m_download_images.clear();
	m_download_image_count.store(0, std::memory_order_release);
	return downloaded;
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
