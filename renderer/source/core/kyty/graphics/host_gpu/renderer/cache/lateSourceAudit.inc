// Included inside Libs::Graphics::TableSource. All host probes run on the ordinary executor.
struct LateSource {
	unsigned sample{};
	uint64_t root{};
	uint64_t before_loops{};
	bool timed{};
};

namespace {
void LateHostWords(RenderContext& context, const LateSource& audit, const char* phase) {
	auto& cache = context.GetBufferCache();
	auto& scheduler = context.GetCommandScheduler();
	const auto pair = audit.root + 0x7c;
	auto* worker = scheduler.HostCopies();
	const auto stamp = worker ? worker->ActivityStamp() : 0;
	const auto mapping = context.MappingEpoch();
	const auto backing = LibKernel::Memory::BackingEpoch();
	const auto registration = cache.RegionRegistrationEpoch(pair);
	const bool mapped = audit.root && context.IsMapped(pair, 8) && LibKernel::Memory::FindBackingPointer(pair, 8);
	unsigned dirty = 0, readable = 0;
	uint32_t words[2]{};
	const bool pending = !mapped || scheduler.HasPendingGuestOperations(pair, 8) ||
	                     context.GetTextureCache().HasPendingGuestReadback(pair, 8);
	const bool idle = !worker || worker->IsIdle();
	if (mapped) for (unsigned i = 0; i < 2; ++i) {
		const auto address = pair + 4*i;
		if (cache.HasGpuDirtyBytes(address, 4)) dirty |= 1u << i;
		if (idle && !pending && !(dirty & (1u << i)) &&
		    LibKernel::Memory::TryReadGpuCleanBacking(address, &words[i], 4)) readable |= 1u << i;
	}
	const bool stable = (!worker || (worker->IsIdle() && worker->ActivityStamp() == stamp)) &&
	                    context.MappingEpoch() == mapping && LibKernel::Memory::BackingEpoch() == backing &&
	                    cache.RegionRegistrationEpoch(pair) == registration;
	if (!stable) readable = 0;
	std::fprintf(stderr, "[980b-late] %s sample=%u dirty=%u readable=%u L=%u n=%u mapped=%u pending=%u"
	             " worker_idle=%u stable=%u mapping=%" PRIu64 " backing=%" PRIu64 " reg=%" PRIu64 "\n",
	             phase, audit.sample, dirty, readable, words[0], words[1], unsigned(mapped), unsigned(pending),
	             unsigned(idle), unsigned(stable), mapping, backing, registration);
}

struct LateDownload {
	VmaAllocator allocator{};
	VmaAllocation allocation{};
	VkBuffer buffer{};
	void* mapped{};
	~LateDownload() { if (buffer) vmaDestroyBuffer(allocator, buffer, allocation); }
};
}

std::shared_ptr<LateSource> BeginLateSource(RenderContext& context, const HW::ComputeShaderInfo& cs, uint32_t queue) {
	static unsigned samples{}; // serialized by the render-context mutex
	if (samples >= MaxSamples || context.FrameNumber() < StartFrame() ||
	    ShaderHashAt(cs.cs_regs.data_addr) != Consumer) return {};
	auto audit = std::make_shared<LateSource>();
	audit->sample = ++samples;
	const auto* regs = cs.cs_user_sgpr.value;
	audit->root = cs.cs_regs.user_sgpr >= 2 ? Base(regs[0], regs[1]) & RootMask : 0;
	std::fprintf(stderr, "[980b-late] begin sample=%u frame=%" PRIu64 " queue=%u root=%#" PRIx64 "\n",
	             audit->sample, context.FrameNumber(), queue, audit->root);
	LateHostWords(context, *audit, "before");
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	const auto* waits = ExecutorSemaphoreWaits::current;
	audit->timed = waits != nullptr;
	audit->before_loops = waits ? waits->loop_count : 0;
#endif
	return audit;
}

void ResolvedLateSource(RenderContext& context, LateSource& audit, bool has_module, bool pre_resolved) {
	uint64_t loops{};
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	if (audit.timed && ExecutorSemaphoreWaits::current)
		loops = ExecutorSemaphoreWaits::current->loop_count - audit.before_loops;
#endif
	LateHostWords(context, audit, "after");
	std::fprintf(stderr, "[980b-late] resolved sample=%u module=%u revalidated=%u timed=%u loops=%" PRIu64 "\n",
	             audit.sample, unsigned(has_module), unsigned(pre_resolved), unsigned(audit.timed), loops);
	if (!has_module) std::fprintf(stderr, "[980b-late] skip sample=%u reason=no-module\n", audit.sample);
}

void SampleLateSource(RenderContext& context, const LateSource& audit, const PreparedBindings& bindings,
                      bool ordinary_unguarded) {
	const auto sample = audit.sample;
	const auto skip = [sample](const char* reason) {
		std::fprintf(stderr, "[980b-late] skip sample=%u reason=%s\n", sample, reason);
	};
	const auto& module = *bindings.runtime->module;
	const auto& meta = module.info.info.buffers;
	const auto& desc = bindings.runtime->resources->buffers;
	auto& cache = context.GetBufferCache();
	if (!ordinary_unguarded) return skip("dispatch-state");
	if (module.info.shader_hash != Consumer || module.id != ThreadModule || module.spirv_words != ThreadModuleWords ||
	    meta.size() != ConsumerPc.size() || desc.size() != meta.size() ||
	    bindings.buffers.size() < meta.size() || bindings.buffer_sources.size() < meta.size()) return skip("module-layout");
	std::array<uint32_t, 6> records{};
	unsigned exact = 0, nulls = 0;
	for (size_t i = 0; i < meta.size(); ++i) {
		if (meta[i].first_use_pc != ConsumerPc[i] || meta[i].descriptor_index != i || desc[i].dword_count < 4)
			return skip("descriptor-layout");
		const auto v = DecodeNativeDescriptor<ShaderBufferResource>(desc[i]);
		records[i] = v.NumRecords();
		const auto& src = bindings.buffer_sources[i];
		const auto& view = bindings.buffers[i];
		if (!view.buffer) nulls |= 1u << i;
		if (v.GetSize() == 0) {
			if (!view.buffer && !src.address && !src.size && view.offset == 0 && view.range == VK_WHOLE_SIZE)
				exact |= 1u << i;
			continue;
		}
		const auto word = size_t{module.info.bindings.memory_offset_dword} + i/4;
		if (word >= bindings.shader_data.size() || src.address != v.Base48() || src.size != v.GetSize()) continue;
		const auto prefix = (bindings.shader_data[word] >> (8*(i%4))) & 255u;
		const auto* owner = cache.GetBufferIfLive(cache.RegisteredBuffer(src.address, src.size));
		if (owner && !owner->IsHostMemory() && owner->IsInBounds(src.address, src.size) &&
		    view.buffer == owner->Handle() && view.range == src.size + prefix &&
		    owner->Offset(src.address) >= prefix && view.offset == owner->Offset(src.address) - prefix)
			exact |= 1u << i;
	}
	const auto pair = audit.root + 0x7c;
	auto& scheduler = context.GetCommandScheduler();
	const auto flat = bindings.flattened_srt;
	const auto& stream = cache.GetUtilityBuffer(MemoryUsage::Stream);
	if (!audit.root || !scheduler.Active() || scheduler.Current().IsRendering() ||
	    !cache.HasResidentDispatchRange(pair, 8) || cache.IsRegionCpuModified(pair, 8)) return skip("pair-not-resident");
	const auto* owner = cache.GetBufferIfLive(cache.RegisteredBuffer(pair, 8));
	if (!owner || owner->IsHostMemory() || !owner->IsInBounds(pair, 8) || (owner->Offset(pair) & 3) ||
	    !std::ranges::any_of(bindings.buffers, [&](const auto& view){ return view.buffer == owner->Handle(); }))
		return skip("pair-outside-live-bindings");
	if (!flat.buffer || flat.buffer != stream.Handle() || flat.range != 68 || (flat.offset & 3) ||
	    flat.offset > stream.Size() || flat.range > stream.Size() - flat.offset) return skip("ordinary-flat");

	auto dst = std::make_shared<LateDownload>();
	dst->allocator = context.GetGraphics().allocator;
	VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
	bi.size = 12;
	bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ai{};
	ai.usage = VMA_MEMORY_USAGE_AUTO;
	ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
	           VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	VmaAllocationInfo info{};
	if (vmaCreateBuffer(dst->allocator, &bi, &ai, &dst->buffer, &dst->allocation, &info) != VK_SUCCESS)
		return skip("allocation");
	dst->mapped = info.pMappedData;
	if (!dst->mapped) return skip("host-mapping");
	// Read the pair and the committed ordinary flat operand on the guest command stream.
	// This observation neither rebinds guest storage nor publishes staging data to guest memory.
	const auto cmd = scheduler.Current().Handle();
	CountBarrier(cmd, vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	             vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eHostWrite,
	             vk::AccessFlagBits::eTransferRead);
	const vk::BufferCopy source{owner->Offset(pair), 0, 8};
	const vk::BufferCopy operand{flat.offset + 64, 8, 4};
	cmd.copyBuffer(owner->Handle(), vk::Buffer(dst->buffer), 1, &source);
	cmd.copyBuffer(flat.buffer, vk::Buffer(dst->buffer), 1, &operand);
	CountBarrier(cmd, vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	             vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	             vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eHostRead);
	std::fprintf(stderr, "[980b-late] command sample=%u module=%016" PRIx64 " pair_vk=%#" PRIx64 " pair_off=%" PRIu64
	             " flat_vk=%#" PRIx64 " flat_off=%" PRIu64 " tick=%" PRIu64 " records=%u,%u,%u,%u,%u,%u exact=%u nulls=%u\n",
	             sample, module.id, (uint64_t)(VkBuffer)owner->Handle(), uint64_t{source.srcOffset},
	             (uint64_t)(VkBuffer)flat.buffer, uint64_t{operand.srcOffset}, scheduler.CurrentTick(),
	             records[0],records[1],records[2],records[3],records[4],records[5],exact,nulls);
	scheduler.DeferHostOperation([dst,sample] {
		if (vmaInvalidateAllocation(dst->allocator, dst->allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
			std::fprintf(stderr, "[980b-late] failed sample=%u reason=invalidate\n", sample);
			return;
		}
		std::array<uint32_t, 3> out;
		std::memcpy(out.data(), dst->mapped, sizeof(out));
		std::fprintf(stderr, "[980b-late] gpu sample=%u L=%u n=%u operand=%u\n", sample,out[0],out[1],out[2]);
	});
}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
