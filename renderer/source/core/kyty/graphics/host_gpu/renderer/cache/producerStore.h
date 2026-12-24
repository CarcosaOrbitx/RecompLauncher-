#pragma once

#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/execReadTrace.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>

namespace Libs::Graphics {
constexpr uint64_t InstanceTableProducer = 0x3bd89d7409e3497bull;
constexpr uint64_t InstanceHeaderProducer = 0xc5d1ad4c1b4f1362ull;

inline uint32_t ExactStoreOffset(uint64_t shader, const ShaderRecompiler::IR::BufferResource& resource,
                                std::span<const uint32_t> words, uint64_t address, uint64_t bytes) {
	if (words.size() < 4 || words[0] != uint32_t(address) || words[2] != 1 || words[3] != 0x16204u ||
	    resource.formatted || (address & 7) != 0 || address >> 48 != 0) return 0;
	const auto high = uint32_t(address >> 32);
	// buffer_store_dwordx2 at +0x100. Later stores reload a different descriptor at +0x15c.
	if (shader == InstanceTableProducer && bytes == 224 && words[1] == (0x00e00000u | high) &&
	    resource.descriptor_index == 1 && resource.first_use_pc == 0x100 && resource.written && !resource.read &&
	    !resource.atomic) {
		static const bool enabled = [] {
			const auto* setting = std::getenv("KYTY_EXACT_PRODUCER_STORE");
			return setting && std::strcmp(setting, "1") == 0;
		}();
		return enabled ? 124 : 0;
	}
	// buffer_atomic_or_x2 at +0x500 uses slot 4 with both dynamic offsets disabled.
	if (shader == InstanceHeaderProducer && bytes == 256 && words[1] == (0x01000000u | high) &&
	    resource.descriptor_index == 4 && resource.first_use_pc == 0x500 && resource.written && resource.read &&
	    resource.atomic) {
		static const bool enabled = [] {
			const auto* setting = std::getenv("KYTY_EXACT_HEADER_ATOMIC");
			return setting && std::strcmp(setting, "1") == 0;
		}();
		return enabled ? 24 : 0;
	}
	return 0;
}

inline std::pair<Buffer*, uint64_t> ObtainShaderBuffer(BufferCache& cache, uint64_t shader_hash,
    const ShaderRecompiler::IR::BufferResource& resource, std::span<const uint32_t> words,
    uint64_t address, uint64_t size, bool written, bool texel, BufferId id = {}) {
	std::optional<ExecReadTrace::BindingScope> sampled;
	if (written && ExecReadTrace::Enabled())
		sampled.emplace(ExecReadTrace::Binding{shader_hash, resource.descriptor_index, resource.first_use_pc});
	if (shader_hash == InstanceHeaderProducer && resource.descriptor_index == 4 && ExecReadTrace::Enabled()) {
		static std::atomic_flag logged;
		if (words.size() >= 4 && !logged.test_and_set(std::memory_order_relaxed))
			std::fprintf(stderr, "[producer-store-gate] slot=4 pc=%u bytes=%" PRIu64 " addr=%#" PRIx64
			             " written=%d read=%d atomic=%d formatted=%d texel=%d words=%08x,%08x,%08x,%08x\n",
			             resource.first_use_pc, size, address, int(written), int(resource.read), int(resource.atomic),
			             int(resource.formatted), int(texel), words[0], words[1], words[2], words[3]);
	}
	if (written && !texel && (shader_hash == InstanceTableProducer || shader_hash == InstanceHeaderProducer)) {
		// 3bd8 reads slot 0 at byte zero and writes six dwords between +0x20 and +0x12c.
		// Keep the count readable on the same native buffer without assigning it a new writer.
		if (shader_hash == InstanceTableProducer && resource.descriptor_index == 0 && resource.first_use_pc == 0x14 &&
		    resource.read && resource.written && !resource.atomic && !resource.formatted && size == 320 &&
		    address != 0 && (address & 3) == 0 && address >> 48 == 0 && (address & 0xfff) <= 4096 - 320 &&
		    words.size() >= 4 && words[0] == uint32_t(address) && words[1] == (0x00200000u | uint32_t(address >> 32)) &&
		    words[2] == 10 && words[3] == 0x5204u) {
			static const bool narrow = [] {
				const auto* setting = std::getenv("KYTY_INSTANCE_INPUT_FOOTPRINT");
				return setting && std::strcmp(setting, "1") == 0;
			}();
			if (narrow) {
				const auto full_owner = cache.FindBuffer(address, size);
				cache.EnsureBufferContents(address, sizeof(uint32_t));
				constexpr uint64_t first_store = 0x20, stores_end = 0x130;
				auto [buffer, offset] = cache.ObtainBuffer(address + first_store, stores_end - first_store,
				                                          true, false, full_owner);
				if (buffer && buffer->IsInBounds(address, size) && offset >= first_store) {
					static std::atomic<uint64_t> calls{0};
					const auto n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
					if (n == 1 || n % 1024 == 0)
						std::fprintf(stderr, "[instance-input-footprint] count=%" PRIu64 " address=%#" PRIx64 "\n", n, address);
					return {buffer, offset - first_store};
				}
			}
		}
		if (const auto displacement = ExactStoreOffset(shader_hash, resource, words, address, size)) {
			const auto full_owner = cache.FindBuffer(address, size);
			auto [buffer, offset] = cache.ObtainBuffer(address + displacement, 8, true, false, full_owner);
			if (buffer && buffer->IsInBounds(address, size) && offset >= displacement) {
				static std::atomic<uint64_t> table_calls {0}, header_calls {0};
				auto& calls = shader_hash == InstanceTableProducer ? table_calls : header_calls;
				const auto n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
				if (n == 1 || n % 1024 == 0)
					std::fprintf(stderr, "[producer-store] count=%" PRIu64 " base=%#" PRIx64 " bytes=8 shader=%#" PRIx64
					             " offset=%u\n", n, address, shader_hash, displacement);
				return {buffer, offset - displacement};
			}
		}
	}
	return cache.ObtainBuffer(address, size, written, texel, id);
}
}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
