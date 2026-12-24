#pragma once

#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/hostCopyQueue.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics {

struct SortCountPlan {
	static constexpr uint64_t Shader = 0xd471db8330f625c4ull;
	static constexpr uint64_t Module = 17209814384853048793ull;
	static constexpr uint32_t RecordCount = 128;
	static constexpr uint32_t RecordBytes = 16;

	struct Variant {
		uint64_t generation = 0;
		HW::ComputeShaderInfo cs {};
		ShaderComputeInputInfo input {};
		ShaderRecompiler::IR::ResourceSnapshot snapshot;
	};
	std::array<Variant, 2> variants;
	uint64_t uses = 0;
	std::array<uint64_t, 8> rejections {};

	static bool ExactCountEnabled() {
		static const bool on = [] {
			const auto* value = std::getenv("KYTY_EXACT_SORT_COUNT");
			return value && std::strcmp(value, "1") == 0;
		}();
		return on;
	}

	static bool DirectBindingEnabled() {
		static const bool on = [] {
			const auto* value = std::getenv("KYTY_DIRECT_SORT_COUNT");
			return value && std::strcmp(value, "1") == 0;
		}();
		return on && !ExactCountEnabled();
	}

	// Called only for a successful Prepare, immediately before descriptor commit.
	// A small read through ObtainBuffer can select a stream copy. Here we require
	// the already-current native allocation and acquire it as a read-only user.
	static bool BindResidentCount(RenderContext& context, PreparedBindings& bindings) {
		const auto& module = *bindings.runtime->module;
		const auto& snapshot = *bindings.runtime->resources;
		constexpr auto flat = ShaderRecompiler::IR::DescriptorBindingKind::FlattenedSrt;
		if (module.id != Module || module.info.shader_hash != Shader || module.spirv_words != 4453 ||
		    ShaderRecompiler::IR::NativeBinding(module.info.stage, flat) != 55 ||
		    module.info.bindings.descriptor_counts[static_cast<size_t>(flat)] != 1 ||
		    snapshot.flattened_srt.size() != 1 || snapshot.gpu_flat_loads.size() != 1 ||
		    bindings.buffer_sources.size() != 1 || bindings.buffers.size() != 1) return false;
		const auto& load = snapshot.gpu_flat_loads.front();
		const auto& data = bindings.buffer_sources.front();
		constexpr uint64_t bytes = sizeof(uint32_t);
		if (load.slot != 0 || load.count != 1 || (load.address & 3) || !GuestRange{load.address, bytes}.Valid() ||
		    data.size != RecordCount * RecordBytes || !GuestRange{data.address, data.size}.Valid() ||
		    (load.address < data.address + data.size && data.address < load.address + bytes)) return false;

		auto& cache = context.GetBufferCache();
		if (!cache.HasResidentDispatchRange(load.address, bytes) || cache.IsRegionCpuModified(load.address, bytes))
			return false;
		const auto* records = cache.GetBufferIfLive(cache.RegisteredBuffer(data.address, data.size));
		const auto id = cache.RegisteredBuffer(load.address, bytes);
		const auto* count = cache.GetBufferIfLive(id);
		if (!records || records->IsHostMemory() || records->Handle() != bindings.buffers.front().buffer ||
		    !count || count->IsHostMemory() || count->Usage() != MemoryUsage::DeviceLocal ||
		    !count->Handle() || count->Handle() == records->Handle()) return false;
		const auto offset = count->Offset(load.address);
		if (offset % context.GetGraphics().StorageMinAlignment() ||
		    !cache.TouchLiveBuffer(id, count->Handle(), load.address, bytes)) return false;

		// The cache owns this VkBuffer. TouchLiveBuffer refreshes its eviction age;
		// unregister/replacement defers destruction through the active scheduler tick.
		bindings.flattened_srt = {count->Handle(), offset, bytes};
		bindings.flattened_srt_known = false;
		snapshot.gpu_flat_loads.clear();
		return true;
	}

	static void CountBarrier(const CommandRecorder& command, const vk::DescriptorBufferInfo& view, bool before) {
		vk::BufferMemoryBarrier barrier {};
		barrier.srcAccessMask = before ? vk::AccessFlagBits::eMemoryWrite : vk::AccessFlagBits::eShaderRead;
		barrier.dstAccessMask = before ? vk::AccessFlagBits::eShaderRead : vk::AccessFlagBits::eMemoryWrite;
		barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.buffer = view.buffer;
		barrier.offset = view.offset;
		barrier.size = view.range;
		const auto compute = vk::PipelineStageFlagBits::eComputeShader;
		const auto all = vk::PipelineStageFlagBits::eAllCommands;
		command.pipelineBarrier(before ? all : compute, before ? compute : all, {}, 0, nullptr, 1, &barrier, 0, nullptr);
	}

	static bool MatchesLaunch(const HW::ComputeShaderInfo& cs, uint32_t x, uint32_t y, uint32_t z, uint32_t mode) {
		static const bool enabled = [] {
			const auto* value = std::getenv("KYTY_DEVICE_SORT_COUNT");
			return value && std::strcmp(value, "1") == 0;
		}();
		const auto& r = cs.cs_regs;
		const auto* s = cs.cs_user_sgpr.value;
		return (enabled || ExactCountEnabled()) && mode == 0x41 && x == 1 && y == 1 && z == 1 && r.user_sgpr == 8 &&
		       r.num_thread_x == 64 && r.num_thread_y == 1 && r.num_thread_z == 1 && r.wave_size == 64 &&
		       r.tgid_x_en && !r.tgid_y_en && !r.tgid_z_en && !r.tg_size_en && r.tidig_comp_cnt == 0 &&
		       s[1] <= 0xffff && s[3] <= 0xffff && s[4] == 1 && s[5] == 1 && (s[6] == 1 || s[6] == 3) && s[7] == 0;
	}

	void Learn(const HW::ComputeShaderInfo& cs, const ShaderComputeInputInfo& input, uint64_t generation) {
		const auto& module = *input.stage.module;
		const auto& snapshot = *input.stage.resources;
		const auto* s = cs.cs_user_sgpr.value;
		if (module.id != Module || module.info.shader_hash != Shader || module.spirv_words != 4453 ||
		    module.info.info.buffers.size() != 1 || snapshot.buffers.size() != 1 || snapshot.flattened_srt.size() != 1 ||
		    !snapshot.gpu_flat_loads.empty() ||
		    !snapshot.images.empty() || !snapshot.samplers.empty() || !snapshot.image_tables.empty() ||
		    snapshot.uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::None) return;
		const auto& b = module.info.info.buffers.front();
		const auto& desc = snapshot.buffers.front();
		const auto& w = desc.dwords;
		if (b.descriptor_index != 0 || b.first_use_pc != 0x164 || !b.read || !b.written || b.atomic || b.formatted ||
		    desc.dword_count != 4 || w[0] != s[0] || w[1] != (s[1] | 0x100000u) || w[3] != 0x16204 ||
		    snapshot.flattened_srt.front() != w[2]) return;
		if (ExactCountEnabled()) {
			const uint64_t count = s[2] | (uint64_t{s[3]} << 32);
			for (const auto& [address, bytes]: snapshot.specialization_reads) {
				if (address != count || bytes != sizeof(uint32_t)) return;
			}
		}
		auto& entry = variants[s[6] / 2];
		const bool first = !entry.generation;
		entry.generation = generation;
		entry.cs = cs;
		entry.input = input;
		entry.snapshot = snapshot;
		entry.input.stage.resources = &entry.snapshot;
		// For group zero, s7=0 and s4=s5=1, v14=2*localX and v13=v14^1 on the
		// first iteration. Later iterations only touch LDS until the final stores.
		// The original shader tests each index against the actual count at binding 55.
		if (!ExactCountEnabled()) entry.snapshot.buffers[0].dwords[2] = RecordCount;
		if (first) std::fprintf(stderr, "[device-sort-count] learned stages=%u flat=%zu\n", s[6], snapshot.flattened_srt.size());
	}

	bool Prepare(RenderContext& context, const HW::ComputeShaderInfo& cs, uint64_t generation,
	             ShaderComputeInputInfo& input, bool use_device, bool& eligible) {
		const auto* s = cs.cs_user_sgpr.value;
		auto& entry = variants[s[6] / 2];
		if (!generation || entry.generation != generation || entry.input.async_compute != input.async_compute ||
		    std::memcmp(&cs.cs_regs, &entry.cs.cs_regs, sizeof(cs.cs_regs)) ||
		    std::memcmp(s, entry.cs.cs_user_sgpr.value, 8 * sizeof(uint32_t))) return false;
		const uint64_t data = s[0] | (uint64_t{s[1]} << 32);
		const uint64_t count = s[2] | (uint64_t{s[3]} << 32);
		const bool exact = ExactCountEnabled();
		const auto records = entry.snapshot.buffers[0].dwords[2];
		if (exact && (!records || records > RecordCount)) return false;
		const uint64_t extent = uint64_t{records} * RecordBytes;
		if (!data || !count || ((data | count) & 3u) || (count < data + extent && data < count + 4)) return false;
		auto& cache = context.GetBufferCache();
		auto& scheduler = context.GetCommandScheduler();
		const auto reject = [&](size_t i, const char* reason) {
			const auto n = ++rejections[i];
			if (n == 1 || n % 64 == 0) std::fprintf(stderr, "[%s] rejected=%s n=%" PRIu64 "\n",
			    exact ? "sort-exact-count" : "device-sort-count", reason, n);
			return false;
		};
		auto* copies = scheduler.HostCopies();
		if ((copies || exact) && !GuestGpu::IsGpuThread()) return reject(0, "worker-thread");
		const bool busy = copies && !copies->IsIdle();
		const auto epoch = (busy || exact) ? LibKernel::Memory::BackingEpoch() : 0;
		if (busy || exact) {
			// Relax the idle gate only for ordinary guest VAs with a complete,
			// contiguous backing for each operand. Resolve both afresh per dispatch.
			if (data > LOWER_ADDRESS_SIZE - extent || count > LOWER_ADDRESS_SIZE - 4)
				return reject(0, "worker-backing");
			const void* output = LibKernel::Memory::FindBackingPointer(data, extent);
			const void* limit = LibKernel::Memory::FindBackingPointer(count, 4);
			if (busy) {
				using Conflict = HostCopyQueue::WriteConflict;
				const auto why = copies->PendingAccessConflict(output, extent, limit, 4);
				if (why == Conflict::InvalidRange || epoch != LibKernel::Memory::BackingEpoch())
					return reject(0, "worker-backing");
				if (why == Conflict::Predecessor) return reject(0, "worker-predecessor");
				if (why == Conflict::UnknownCallback) return reject(0, "worker-callback");
				if (why != Conflict::None) return reject(0, "worker-overlap");
				static thread_local uint64_t busy_passes = 0;
				if (++busy_passes == 1 || busy_passes % 256 == 0)
					std::fprintf(stderr, "[device-sort-count] worker_gate_passed_busy=%" PRIu64 "\n", busy_passes);
			} else {
				if (!output || !limit) return reject(0, "worker-backing");
				const auto dst = reinterpret_cast<uintptr_t>(output);
				const auto src = reinterpret_cast<uintptr_t>(limit);
				if (src <= dst ? dst - src < sizeof(uint32_t) : src - dst < extent) return reject(0, "backing-overlap");
			}
		}
		if (!cache.HasResidentDispatchRange(data, extent)) return reject(1, "data-owner");
		if (!cache.HasResidentDispatchRange(count, 4)) return reject(2, "count-owner");
		if (context.GetOcclusionQueries().MayPrepareRead(data, extent) || context.GetOcclusionQueries().MayPrepareRead(count, 4))
			return reject(3, "query");
		if (context.GetTextureCache().IsRegionRegistered(data, extent)) return reject(4, "data-image");
		if (exact) {
			// Guest +0xa4 is the sole descriptor/count load. It supplies both
			// S2 (record count) and binding 55. Use one ordinary scalar snapshot
			// for both, even if the guest subsequently changes its count word.
			if (context.GetTextureCache().IsRegionRegistered(count, sizeof(uint32_t)) ||
			    cache.HasGpuDirtyBytes(count, sizeof(uint32_t))) return reject(5, "count-owned");
			uint32_t current = 0;
			if (!LibKernel::Memory::TryReadGpuCleanBacking(count, &current, sizeof(current)) ||
			    epoch != LibKernel::Memory::BackingEpoch()) return reject(6, "count-backing");
			if (current != records) return reject(7, "count-changed");
			eligible = true;
			if (!use_device) return false;
			input = entry.input;
			if (++uses == 1 || uses % 256 == 0)
				std::fprintf(stderr, "[sort-exact-count] reused=%" PRIu64 " n=%u write_bytes=%" PRIu64
				                     " data=%#" PRIx64 " count=%#" PRIx64 "\n", uses, current, extent, data, count);
			return true;
		}
		eligible = true;
		if (!use_device) return false;
		// Synchronize the full view before conservatively publishing its potential writes.
		// Bytes beyond n and untouched in-bounds records keep their initial contents.
		cache.EnsureBufferContents(data, extent);
		entry.snapshot.gpu_flat_loads = {{count, 0, 1}};
		input = entry.input;
		if (++uses == 1 || uses % 64 == 0)
			std::fprintf(stderr, "[device-sort-count] prepared=%" PRIu64 " data=%#" PRIx64 " count=%#" PRIx64 "\n", uses, data, count);
		return true;
	}
};
}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
