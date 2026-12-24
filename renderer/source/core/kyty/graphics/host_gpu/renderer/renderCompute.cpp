#include "graphics/host_gpu/renderer/aheadCensus.h"
#include "graphics/host_gpu/renderer/cache/tableSourceDiag.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/sarosAb.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "gpu_tiler_shaders/indirect_thread_dispatch_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/rayTracingCheck.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/cache/execReadTrace.h"
#include "graphics/host_gpu/renderer/SarosDispatchTimer.h"
#include "graphics/host_gpu/nativeCompute.h"
#include "graphics/host_gpu/renderer/nativeComputeCheck.h"
#include "graphics/host_gpu/renderer/sortCountPlan.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "loader/demonsSoulsTitle.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

// KYTY_ASYNC_COMPUTE (default 1): a particle simulation whose program is not translated or whose pipeline is not
// compiled yet is left out of the frame while the background workers do that. Waiting stops every frame for the
// 0.1 to 0.9 s the translation and the 0.2 to 2 s the driver need for such a shader, the first time an effect is
// seen (a weapon fired, the shield raised). Left out, its buffers keep what they held, the instance count it
// would have written stays where it was, and the effect starts a moment late that one time.
//
// What is taken for a particle simulation: one row of 64 threads, a program of at least
// KYTY_ASYNC_COMPUTE_WORDS guest code words (default 1024; the clears and copies with the same thread row are a
// few dozen), and once it is translated: six times that in SPIR-V words, buffers written, one of them with
// atomic operations (the count of live particles), no image written.
//
// Before a program is translated nothing but its thread row and its size is known, so a large step that is done
// once could be left out with the simulations in its first frame. The dispatches of a shader's first two frames
// are therefore kept. When the game has not issued the shader again for two frames and its program is translated,
// the program decides (RenderExecutor::RunLeftOutDispatches): a simulation whose effect ended is dropped; anything
// else has its kept dispatches run then, late by the time its translation took. A simulation is never run late:
// its buffers may belong to something else by then.
// 2 takes every thread row; 0 waits as before.
static uint32_t AsyncComputeMode() {
	static const uint32_t mode = [] {
		const char* value = std::getenv("KYTY_ASYNC_COMPUTE");
		return value == nullptr ? 1u : static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
	}();
	return mode;
}

size_t AsyncComputeMinCodeWords() {
	static const size_t words = [] {
		const char* value = std::getenv("KYTY_ASYNC_COMPUTE_WORDS");
		return value == nullptr ? size_t {1024} : static_cast<size_t>(std::strtoull(value, nullptr, 10));
	}();
	return words;
}

namespace {

// A dispatch that was left out.
struct LeftOutDispatch {
	HW::ComputeShaderInfo cs;
	uint8_t               kind          = 0; // 0 direct, 1 indirect, 2 indirect with thread dimensions
	uint32_t              groups[3]     = {};
	uint32_t              mode          = 0;
	uint64_t              args_addr     = 0;
	bool                  async_compute = false;
};

// A shader with dispatches left out, until it runs or the game stops issuing it. The dispatches themselves are
// kept only while the shader may still be a step done once (RecurringFrames).
struct LeftOutShader {
	std::vector<LeftOutDispatch>          kept;
	uint64_t                              frame      = 0;
	uint64_t                              looked     = 0;
	uint32_t                              frames     = 0;
	uint64_t                              dispatches = 0;
	std::chrono::steady_clock::time_point since;
};

constexpr uint32_t RecurringFrames = 3;
constexpr size_t   KeptDispatches  = 64;

// Execution thread only. By guest shader address: the hash is not known before the program is translated.
std::unordered_map<uint64_t, LeftOutShader>& LeftOut() {
	static std::unordered_map<uint64_t, LeftOutShader> left;
	return left;
}

// Set while RunLeftOutDispatches offers a kept dispatch to its dispatch function again. That function then answers
// through t_kept_answer in place of leaving the dispatch out: still being translated, or a simulation; when it
// answers neither, it has run the dispatch, waiting for the pipeline like any other.
enum class KeptAnswer : uint8_t { Ran, Translating, Simulation };
thread_local bool       t_running_left_out = false;
thread_local KeptAnswer t_kept_answer      = KeptAnswer::Ran;

void NoteLeftOut(const HW::ComputeShaderInfo& cs_regs, uint8_t kind, uint32_t x, uint32_t y, uint32_t z, uint32_t mode,
                 uint64_t args_addr, bool async_compute, uint64_t frame, bool translating) {
	if (t_running_left_out) {
		t_kept_answer = translating ? KeptAnswer::Translating : KeptAnswer::Simulation;
		return;
	}
	const char* const why     = translating ? "its program is translated" : "its pipeline compiles";
	const auto address        = static_cast<uint64_t>(cs_regs.cs_regs.data_addr);
	const auto [entry, first] = LeftOut().try_emplace(address);
	auto&      left           = entry->second;
	if (first) {
		left.since = std::chrono::steady_clock::now();
		std::fprintf(stderr, "[async-compute] shader at 0x%llx left out while %s\n",
		             static_cast<unsigned long long>(address), why);
	}
	if (first || left.frame != frame) {
		left.frame = frame;
		left.frames++;
	}
	left.dispatches++;
	if (left.frames >= RecurringFrames) {
		left.kept.clear();
		return;
	}
	if (left.kept.size() < KeptDispatches) {
		auto& dispatch         = left.kept.emplace_back();
		dispatch.cs            = cs_regs;
		dispatch.kind          = kind;
		dispatch.groups[0]     = x;
		dispatch.groups[1]     = y;
		dispatch.groups[2]     = z;
		dispatch.mode          = mode;
		dispatch.args_addr     = args_addr;
		dispatch.async_compute = async_compute;
	}
}

void NoteRan(const HW::ComputeShaderInfo& cs_regs, const ShaderModule& module) {
	Common::WriteJournal::bound_shader = module.info.shader_hash;
	auto& left = LeftOut();
	if (left.empty() || t_running_left_out) {
		return;
	}
	const auto found = left.find(static_cast<uint64_t>(cs_regs.cs_regs.data_addr));
	if (found == left.end()) {
		return;
	}
	const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - found->second.since).count();
	const auto& info    = module.info.info;
	const auto  written = std::ranges::count_if(info.buffers, [](const auto& buffer) { return buffer.written; });
	const auto  atomic  = std::ranges::count_if(info.buffers, [](const auto& buffer) { return buffer.atomic; });
	std::fprintf(stderr,
	             "[async-compute] 0x%016llx (%u SPIR-V words; buffers %zu, written %lld, atomic %lld, images %zu, "
	             "address writes %d) ready after %.3f s, %llu dispatches left out\n",
	             static_cast<unsigned long long>(module.info.shader_hash), module.spirv_words, info.buffers.size(),
	             static_cast<long long>(written), static_cast<long long>(atomic), info.images.size(),
	             module.info.has_address_writes ? 1 : 0, seconds,
	             static_cast<unsigned long long>(found->second.dispatches));
	left.erase(found);
}

void SetCs(const HW::Shader& shaders, const HW::ComputeShaderInfo& cs) {
	// The command buffer hands its shader registers out read-only; they are its own and not const.
	auto& mutable_shaders = const_cast<HW::Shader&>(shaders);
	mutable_shaders.SetCsShader(cs.cs_regs);
	for (uint32_t i = 0; i < static_cast<uint32_t>(HW::UserSgprInfo::SGPRS_MAX); i++) {
		mutable_shaders.SetCsUserSgpr(i, cs.cs_user_sgpr.value[i]);
	}
}

} // namespace

// A candidate for being left out, before its program is known.
bool AsyncComputeCandidate(const HW::ComputeShaderInfo& cs_regs) {
	const auto mode = AsyncComputeMode();
	if (mode == 0 || !Config::AsyncPipelinesEnabled()) {
		return false;
	}
	return mode != 1 || (cs_regs.cs_regs.num_thread_x == 64 && cs_regs.cs_regs.num_thread_y <= 1 &&
	                     cs_regs.cs_regs.num_thread_z <= 1);
}

// Execution thread. The program of a candidate when it is translated, else nullptr; left_out is then true when
// the compile workers are translating it and the dispatch is to be left out meanwhile.
static const ShaderModule* AsyncComputeProgram(PipelineCache& cache, const HW::ComputeShaderInfo& cs_regs,
                                               ShaderComputeInputInfo& input_info, bool& left_out) {
	bool        queued = false;
	const auto* module = cache.GetComputeProgramQueued(cs_regs, input_info, AsyncComputeMinCodeWords(), queued);
	left_out = module == nullptr &&
	           (queued || LeftOut().contains(static_cast<uint64_t>(cs_regs.cs_regs.data_addr)));
	return module;
}

// Execution thread. True when the dispatch is to be left out: a simulation whose pipeline is still compiling in
// the background (or, for a kept dispatch offered again, a simulation at all).
static bool LeftOutWhileCompiling(PipelineCache& cache, const ShaderComputeInputInfo& input_info) {
	const auto mode = AsyncComputeMode();
	if (mode == 0 || !Config::AsyncPipelinesEnabled()) {
		return false;
	}
	const auto& module  = *input_info.stage.module;
	const auto& program = module.info;
	const bool  one_row = input_info.threads_num[0] == 64 && input_info.threads_num[1] <= 1 &&
	                      input_info.threads_num[2] <= 1;
	if ((mode == 1 && !one_row) || program.table_mode || module.spirv_words < AsyncComputeMinCodeWords() * 6) {
		return false;
	}
	const bool writes_images = std::ranges::any_of(program.info.images, [](const auto& image) { return image.written; });
	const bool writes_buffers =
	    program.has_address_writes ||
	    std::ranges::any_of(program.info.buffers, [](const auto& buffer) { return buffer.written; }) ||
	    std::ranges::any_of(program.info.self_sized_buffers, [](const auto& buffer) { return buffer.written; });
	// Every simulation counts its live particles with an atomic add into a buffer; a fill or a copy does not.
	const bool counts = std::ranges::any_of(program.info.buffers, [](const auto& buffer) { return buffer.atomic; });
	if (writes_images || !writes_buffers || !counts) {
		return false;
	}
	return t_running_left_out || cache.TryGetComputePipeline(input_info) == nullptr;
}

void RenderExecutor::RunLeftOutDispatches(CommandBuffer& buffer) {
	auto& left = LeftOut();
	if (left.empty() || t_running_left_out) {
		return;
	}
	const auto frame = m_context.FrameNumber();
	// The shaders the game has stopped issuing, one look a frame at each.
	std::vector<uint64_t> absent;
	for (auto entry = left.begin(); entry != left.end();) {
		auto& shader = entry->second;
		if (frame < shader.frame + 2 || shader.looked == frame) {
			++entry;
			continue;
		}
		shader.looked = frame;
		if (shader.frames >= RecurringFrames || shader.kept.empty()) {
			std::fprintf(stderr,
			             "[async-compute] shader at 0x%llx stopped before it was ready: %llu dispatches in %u frames "
			             "left out over %.3f s\n",
			             static_cast<unsigned long long>(entry->first), static_cast<unsigned long long>(shader.dispatches),
			             shader.frames,
			             std::chrono::duration<double>(std::chrono::steady_clock::now() - shader.since).count());
			entry = left.erase(entry);
			continue;
		}
		absent.push_back(entry->first);
		++entry;
	}
	if (absent.empty()) {
		return;
	}
	const auto& shaders  = buffer.GetShaders();
	const auto  current  = shaders.GetCs();
	auto* const resolved = std::exchange(m_resolved_draw, nullptr);
	t_running_left_out   = true;
	for (const auto address: absent) {
		const auto found = left.find(address);
		if (found == left.end()) {
			continue;
		}
		const auto kept   = found->second.kept;
		auto       answer = KeptAnswer::Ran;
		size_t     ran    = 0;
		for (const auto& dispatch: kept) {
			t_kept_answer = KeptAnswer::Ran;
			SetCs(shaders, dispatch.cs);
			if (dispatch.kind == 0) {
				DispatchDirect(buffer, dispatch.groups[0], dispatch.groups[1], dispatch.groups[2], dispatch.mode,
				               dispatch.async_compute);
			} else if (dispatch.kind == 1) {
				DispatchIndirect(buffer, dispatch.args_addr, dispatch.mode, dispatch.async_compute);
			} else {
				DispatchIndirectThreads(buffer, dispatch.args_addr, dispatch.mode, dispatch.async_compute);
			}
			answer = t_kept_answer;
			if (answer != KeptAnswer::Ran) {
				break;
			}
			ran++;
		}
		if (answer == KeptAnswer::Translating && ran == 0) {
			continue;
		}
		const auto& shader  = left.at(address);
		const auto  seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - shader.since).count();
		if (answer == KeptAnswer::Simulation) {
			std::fprintf(stderr,
			             "[async-compute] shader at 0x%llx stopped before it was ready: a simulation issued in %u "
			             "frames, %llu dispatches left out over %.3f s\n",
			             static_cast<unsigned long long>(address), shader.frames,
			             static_cast<unsigned long long>(shader.dispatches), seconds);
		} else {
			std::fprintf(stderr,
			             "[async-compute] shader at 0x%llx is no simulation and was issued in %u frames only: %zu of "
			             "its %zu dispatches run now, %.3f s late\n",
			             static_cast<unsigned long long>(address), shader.frames, ran, kept.size(), seconds);
		}
		left.erase(address);
	}
	t_running_left_out = false;
	SetCs(shaders, current);
	m_resolved_draw = resolved;
}
void RenderExecutor::PrefetchInstanceCount(const HW::ComputeShaderInfo& cs) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PREFETCH_INSTANCE_COUNT");
		return value && std::strcmp(value, "1") == 0;
	}();
	const bool mirror = BufferCache::InstanceCountMirrorEnabled();
	if ((!enabled && !mirror) || cs.cs_regs.user_sgpr < 2) return;
	const auto* sgpr = cs.cs_user_sgpr.value;
	const uint64_t root = uint64_t{sgpr[0]} | (uint64_t{sgpr[1]} << 32);
	if ((root & 7) || root >> 48 || !GuestRange{root, 224}.Valid()) return;
	// The high dword of the producer's store at byte 124 is the next indirect kernel's count.
	const uint64_t address = root + 128;
	const auto page = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	auto& cache = m_context.GetBufferCache();
	if (mirror && cache.TryScheduleInstanceCountMirror(address - sizeof(uint32_t))) return;
	if (!enabled) return;
	auto& scheduler = m_context.GetCommandScheduler();
	const auto* owner = cache.GetBufferIfLive(cache.RegisteredBuffer(page, TRACKER_PAGE_SIZE));
	if (!owner || owner->IsHostMemory() || m_context.GetTextureCache().IsRegionRegistered(page, TRACKER_PAGE_SIZE) ||
	    scheduler.HasPendingGuestOperations(page, TRACKER_PAGE_SIZE) ||
	    (scheduler.HostCopies() && !scheduler.HostCopies()->IsIdle()) || !cache.HasGpuDirtyBytes(address, 4)) return;
	const auto tick = scheduler.CurrentTick();
	cache.StartPreemptiveCommandReadback(address, 4);
	if (scheduler.CurrentTick() != tick) {
		static std::atomic<uint64_t> count{0};
		const auto n = count.fetch_add(1, std::memory_order_relaxed) + 1;
		if (n == 1 || n % 1024 == 0)
			std::fprintf(stderr, "[instance-count-prefetch] queued=%" PRIu64 " addr=%#" PRIx64 " tick=%" PRIu64 "\n", n, address, tick);
	}
}

static void RecordTableSourceBindings(BufferCache& cache, const PreparedBindings& bindings, bool conditional,
                                      const char* path) {
	if (TableSource::OwnershipEnabled()) {
		TableSource::BuilderBindings(cache, bindings, path);
		return;
	}
	const auto& program = bindings.runtime->module->info;
	const auto& resources = *bindings.runtime->resources;
	for (size_t i = 0; i < program.info.buffers.size() && i < resources.buffers.size(); ++i) {
		const auto& meta = program.info.buffers[i];
		if (meta.descriptor_index >= bindings.buffer_sources.size()) continue;
		const auto& source = bindings.buffer_sources[meta.descriptor_index];
		if (meta.written || meta.atomic)
			TableSource::WriteRange(TableSource::Write::ShaderBinding, source.address, source.size, 0,
			                        program.shader_hash, meta.descriptor_index, meta.first_use_pc);
		if (program.shader_hash == TableSource::Producer && TableSource::RecordingProducer() && resources.buffers[i].dword_count >= 4)
			TableSource::Descriptor(cache, i, meta.descriptor_index, meta.first_use_pc, resources.buffers[i].dwords.data(),
			                        source.size, meta.written, conditional, path);
	}
}

static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

static bool MayWriteThroughDeviceAddresses(const ShaderRecompiler::IR::CompiledShaderInfo& program) {
	return program.has_address_writes ||
	       std::ranges::any_of(program.info.self_sized_buffers,
	                           [](const auto& buffer) { return buffer.written; }) ||
	       (program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::Buffers)] != 0 &&
	        std::ranges::any_of(program.info.buffers, [](const auto& buffer) {
		        return buffer.indirect_write_table;
	        }));
}

// Associate this prepared descriptor set with exactly one ordinary guest command. The
// stream entry snapshots layout before the scope returns. Utility dispatches have no layout.
template<class F>
static void JournalGuestDispatch(const PreparedBindings& bindings, vk::Pipeline pipeline, bool guarded, F command) {
	using namespace PhysicalJournal;
	if (!active.load(std::memory_order_relaxed)) { command(); return; }
	const auto& module = *bindings.runtime->module;
	const auto previous = context;
	context.shader = module.info.shader_hash;
	context.layout = Capture();
	const auto id = Capture();
	Event(id, "layout", 0, (uint64_t)(VkPipeline)pipeline, guarded, 0, 0, module.info.info.buffers.size(), module.id);
	for (const auto& meta : module.info.info.buffers) {
		const auto slot = meta.descriptor_index;
		if (slot >= bindings.buffers.size() || slot >= bindings.buffer_sources.size()) {
			if (meta.written || meta.atomic) Event(id, "unknown-binding");
			continue;
		}
		const auto& view = bindings.buffers[slot];
		const auto& source = bindings.buffer_sources[slot];
		Event(id, meta.written || meta.atomic ? "slot-rw" : "slot-ro", 0, source.address, source.size,
		      (uint64_t)(VkBuffer)view.buffer, view.offset, view.range, slot);
	}
	if (bindings.flattened_srt.buffer)
		Event(id, "flat-ro", 0, 0, 0, (uint64_t)(VkBuffer)bindings.flattened_srt.buffer,
		      bindings.flattened_srt.offset, bindings.flattened_srt.range);
	if (MayWriteThroughDeviceAddresses(module.info) || module.info.info.uses_gds || module.info.info.bvh ||
	    bindings.shared_memory.buffer || std::ranges::any_of(module.info.info.images, [](const auto& image) {
		    return image.written || image.atomic || image.atomic64;
	    })) Event(id, "unknown-shader-write");
	command();
	context = previous;
}

static bool PrepareSelfSizedBuffers(RenderContext& context, const ShaderStageRuntime& stage) {
	if (stage.module->info.info.self_sized_buffers.empty() || !context.CacheSelfSizedBuffers(stage)) {
		return false;
	}
	context.GetIndirectWriteTables().NotePendingWrites();
	return true;
}

static bool PrepareNativeRayTracing(RenderContext& context, const CommandRecorder& command,
                                    const HW::ComputeShaderInfo& cs_regs, const PreparedBindings& bindings,
                                    bool count_rays = false, bool note_guest = true) {
	auto& native_rt = *context.GetRayTracing();
	if (!native_rt.Enabled()) {
		return false;
	}
	const auto& module = *bindings.runtime->module;
	const auto& info   = module.info.info;
	if (RayTracing::TlasSource source; RayTracing::FindTlasSource(info, source)) {
		const auto& user    = cs_regs.cs_user_sgpr.value;
		const auto  pointer = RayTracing::UserPointer(
		    source, uint64_t {user[source.user_sgpr]} | (uint64_t {user[source.user_sgpr + 1]} << 32u),
		    [&](uint64_t address, uint64_t size) { return context.IsMapped(address, size); });
		native_rt.Prepare(command, pointer, source, bindings.flattened_srt, context.GetGpu().GetFrameNum(),
		                  module.info.shader_hash, count_rays);
		return true;
	}
	if (info.bvh && note_guest) {
		RayTracing::NoteGuestDispatch(RayTracing::GuestDispatch::Empty, module.info.shader_hash);
	}
	return false;
}

static bool PrepareIndirectWriteTargets(RenderContext& context, const PreparedBindings& bindings) {
	const auto& program = bindings.runtime->module->info;
	bool        prepared = false;
	for (const auto& resource: program.info.buffers) {
		if (!resource.indirect_write_table || resource.descriptor_index == UINT32_MAX ||
		    resource.descriptor_index >= bindings.buffer_sources.size()) {
			continue;
		}
		const auto& table = bindings.buffer_sources[resource.descriptor_index];
		if (table.address == 0 || table.size <= resource.indirect_table_offset) {
			continue;
		}
		prepared |= context.GetIndirectWriteTables().Prepare(
		    table.address + resource.indirect_table_offset,
		    table.size - resource.indirect_table_offset);
	}
	return prepared;
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if ((!resource.written || resource.read) && cache.IsMeta(descriptor.Base48())) {
			return false;
		}
	}

	if (program.info.has_bitwise_xor) {
		return false;
	}
	bool clears = false;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (!program.info.buffers[i].written) {
			continue;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if (!cache.CoversMeta(descriptor.Base48(), descriptor.GetSize())) {
			return false;
		}
		clears = true;
	}
	for (uint32_t i = 0; clears && i < program.info.buffers.size(); i++) {
		if (program.info.buffers[i].written) {
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			(void)cache.ClearMeta(descriptor.Base48());
		}
	}
	return clears;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto elements = descriptor.NumRecords();
	const bool covered = fill.bounded_elements != 0
	                         ? fill.bounded_elements == elements && invocations >= elements
	                         : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

bool RenderExecutor::ConsumeReplicate(const ShaderBufferResource& destination, const ShaderBufferResource& source,
                                      uint64_t count, uint64_t pattern, uint32_t group_x) {
	const auto plain = [](const ShaderBufferResource& buffer) {
		const auto format = buffer.Format();
		return buffer.Stride() == 4 && !buffer.SwizzleEnabled() && buffer.IndexStride() == 0 &&
		       !buffer.AddTid() && buffer.Base48() != 0 &&
		       (format == Prospero::BufferFormat::k32UInt ||
		        format == Prospero::BufferFormat::k32SInt ||
		        format == Prospero::BufferFormat::k32Float);
	};
	if (!plain(destination) || !plain(source) || destination.Format() != source.Format() ||
	    destination.DstSelX() != source.DstSelX() || uint64_t {group_x} * 64u < count ||
	    count > destination.NumRecords() || pattern > source.NumRecords() ||
	    !m_context.IsMapped(destination.Base48(), count * 4u) ||
	    !m_context.IsMapped(source.Base48(), pattern * 4u) ||
	    m_context.GetTextureCache().IsRegionRegistered(destination.Base48(), count * 4u))
		return false;
	auto& buffers = m_context.GetBufferCache();
	if (buffers.ReplicateBuffer(destination.Base48(), count, source.Base48(), pattern)) {
		m_replicated = {destination.Base48(), source.Base48(), count, pattern};
		return true;
	}
	const uint64_t bytes = count * 4u;
	if (pattern < count || (destination.Base48() < source.Base48() + bytes &&
	                        source.Base48() < destination.Base48() + bytes))
		return false;
	buffers.CopyBuffer(destination.Base48(), source.Base48(), bytes, false, false);
	buffers.ScheduleCopyFeedback(destination.Base48(), bytes);
	m_replicated = {destination.Base48(), source.Base48(), count, pattern};
	return true;
}

bool RenderExecutor::TryLinearCopy(const HW::ComputeShaderInfo& cs, uint32_t group_x, uint32_t group_y,
                                   uint32_t group_z, uint32_t mode) {
	const auto& regs = cs.cs_regs;
	if (regs.user_sgpr != 12 || mode != 0x41u || regs.wave_size != 64 || regs.num_thread_x != 64 ||
	    regs.num_thread_y != 1 || regs.num_thread_z != 1 || !regs.tgid_x_en || regs.tgid_y_en || regs.tgid_z_en ||
	    regs.tg_size_en || regs.tidig_comp_cnt != 0 || group_y != 1 || group_z != 1)
		return false;
	ShaderBufferResource source, destination, parameters;
	std::memcpy(source.fields, cs.cs_user_sgpr.value, sizeof(source.fields));
	std::memcpy(destination.fields, cs.cs_user_sgpr.value + 4, sizeof(destination.fields));
	std::memcpy(parameters.fields, cs.cs_user_sgpr.value + 8, sizeof(parameters.fields));
	std::array<uint32_t, 2> controls {};
	if (parameters.Base48() == 0 || (parameters.Base48() & 3u) != 0 || parameters.GetSize() < sizeof(controls) ||
	    !LibKernel::Memory::TryReadGpuCleanBacking(parameters.Base48(), controls.data(), sizeof(controls)))
		return false;
	return controls[0] != 0 && ConsumeReplicate(destination, source, controls[0], controls[1], group_x);
}

bool RenderExecutor::TryConsumeComputeFill(const ShaderComputeInputInfo& input,
                                          CommandBuffer& command, uint32_t group_x,
                                          uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Replicate) {
		if (!(mode == 0x41u && !input.dispatch_thread_dimensions &&
		      input.threads_num[0] == 64 && input.threads_num[1] == 1 && input.threads_num[2] == 1 &&
		      group_y == 1 && group_z == 1))
			return false;
		const auto destination =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
		const auto source =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.source]);
		return ConsumeReplicate(destination, source, fill.bounded_elements, fill.pattern_elements, group_x);
	}
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0]);
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	const bool image_clear =
	    cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear);
	if (!image_clear) {
		if ((descriptor.Base48() & 3u) != 0 ||
		    !m_context.IsMapped(descriptor.Base48(), size) ||
		    cache.IsRegionRegistered(descriptor.Base48(), size)) {
			return false;
		}
		m_context.GetBufferCache().FillBuffer(descriptor.Base48(), size, packed_clear, false);
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute %s shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     image_clear ? "image clear" : "buffer fill", input.stage.module->info.shader_hash,
		     descriptor.Base48(), size, packed_clear);
	}
	return true;
}

static void CacheDmaBases(RenderContext& context, const ShaderStageRuntime& stage) {
	const auto back = [&context](uint32_t low, uint32_t high) {
		const auto base = low | uint64_t {high} << 32u;
		for (uint64_t index = 0; index <= 2; ++index) {
			const auto page = base + index * BufferCache::CACHING_PAGESIZE;
			if (context.IsMapped(page, 1)) (void)context.GetBufferCache().FindBuffer(page, 1);
		}
	};
	const auto& info = stage.module->info.info;
	const auto& flat = stage.resources->flattened_srt;
	const auto& user = stage.resources->user_data;
	for (const auto [low, high]: info.address_bases) back(flat[low], flat[high]);
	for (const auto [low, high]: info.user_address_bases) back(user[low], user[high]);
}

static void PrepareRayQuery(RenderContext& context, const ShaderStageRuntime& stage,
                            PreparedBindings& bindings) {
	const auto& program = stage.module->info;
	const auto  dword   = program.bindings.ray_query_dword;
	if (dword == ShaderRecompiler::IR::PushData::NoStart) return;
	const auto& flat       = stage.resources->flattened_srt;
	const auto [low, high] = program.info.ray_query_tlas;
	const auto address =
	    context.GetRayTracing()->Prepare(flat[low] | uint64_t {flat[high]} << 32u, context.GetGpu().GetFrameNum());
	bindings.shader_data[dword]     = static_cast<uint32_t>(address);
	bindings.shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.module->info.bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	if (indirect_args != 0) {
		cache.ReadMemory(indirect_args, sizeof(vk::DispatchIndirectCommand));
		std::memcpy(input.workgroup_counts, reinterpret_cast<const void*>(indirect_args),
		            sizeof(input.workgroup_counts));
	}
	auto& storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(),
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

// Prediction guard window (KYTY_GUARD_PREDICTIONS=1): GPU written words answered from history between the start
// of a dispatch's preparation and Close are checked on the GPU right before the dispatch, which then runs under
// conditional rendering on the result (see BufferCache::RecordPredictionCheck).
namespace {
struct PredictionWindow {
	BufferCache& cache;
	bool         open = true;
	explicit PredictionWindow(BufferCache& c): cache(c) { cache.BeginPredictionGuard(); }
	PredictionWindow(const PredictionWindow&)            = delete;
	PredictionWindow& operator=(const PredictionWindow&) = delete;
	~PredictionWindow() {
		if (open) {
			thread_local std::vector<BufferCache::GuardWord> discarded;
			bool                                             any = false;
			(void)cache.EndPredictionGuard(discarded, any);
		}
	}
	// Ends collection and records the check; true when the next dispatch must run under the predicate.
	bool Close(const CommandRecorder& command, vk::Buffer& predicate, uint64_t& offset, uint64_t shader_hash, int frame) {
		if (!open) return false;
		open = false;
		thread_local std::vector<BufferCache::GuardWord> words;
		bool       any     = false;
		const bool ok      = cache.EndPredictionGuard(words, any);
		const bool guarded = ok && !words.empty() && cache.RecordPredictionCheck(command, words, predicate, offset);
		if (any) {
			cache.NoteGuardedDispatch(guarded);
			static uint32_t shown = 0;
			if (shown < 6 && frame > 600) {
				++shown;
				std::fprintf(stderr, "[prediction-guard] shader %016llx: %s, %zu words:", static_cast<unsigned long long>(shader_hash),
				             guarded ? "guarded" : ok ? "no words" : "not guardable", words.size());
				for (const auto& word: words) {
					std::fprintf(stderr, " %llx=%08x/%08x", static_cast<unsigned long long>(word.device_address), word.expected,
					             word.mask);
				}
				std::fprintf(stderr, "\n");
			}
		}
		return guarded;
	}
};

void BeginGuardedDispatch(const CommandRecorder& command, bool guarded, vk::Buffer predicate, uint64_t offset) {
	if (!guarded) return;
	vk::ConditionalRenderingBeginInfoEXT condition {};
	condition.buffer = predicate;
	condition.offset = offset;
	command.beginConditionalRenderingEXT(&condition);
}

void EndGuardedDispatch(const CommandRecorder& command, bool guarded) {
	if (guarded) command.endConditionalRenderingEXT();
}

uint32_t LeanComputeBarriersLevel() {
	static const uint32_t level = [] {
		const char* value = std::getenv("KYTY_LEAN_COMPUTE_BARRIERS");
		if (value == nullptr || value[0] < '0' || value[0] > '9') return 0u;
		return static_cast<uint32_t>(value[0] - '0');
	}();
	return level != 0 && !Common::SarosAb() ? 0u : level;
}

bool LeanComputeBarriersEnabled() {
	return LeanComputeBarriersLevel() >= 1u;
}

void NarrowComputeBarrier(const CommandRecorder& command, vk::PipelineStageFlags dst_stages,
                          vk::AccessFlags dst_access) {
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
	                                 .dstAccessMask = dst_access};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, dst_stages, {}, 1, &barrier, 0,
	                        nullptr, 0, nullptr);
}

constexpr size_t MaxTrackedComputeHazardRanges = 128u;

void CollectComputeHazardAccess(RenderContext& context, const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                const PreparedBindings& bindings, bool indirect_writes, bool guarded,
                                uint64_t args_addr, RenderExecutor::ComputeHazardAccess& out) {
	out.Clear();
	if (program.info.uses_gds || program.info.bvh || bindings.shared_memory.buffer != nullptr ||
	    bindings.gds.buffer != nullptr || indirect_writes) {
		out.writes.opaque = true;
		out.reads.opaque  = true;
	}
	if (program.info.uses_dma) {
		out.reads.opaque = true;
		if (MayWriteThroughDeviceAddresses(program)) {
			out.writes.opaque = true;
		}
	}
	if (program.info.uses_image_heap) {
		out.reads.opaque = true;
	}
	if (!bindings.table_images.empty()) {
		out.reads.opaque = true;
		for (const auto& img: program.info.images) {
			if (img.table_capacity != 0u && (img.written || img.atomic)) {
				out.writes.opaque = true;
				break;
			}
		}
	}
	if (guarded) {
		out.reads.opaque = true;
	}
	if (args_addr != 0) {
		out.PushAligned(false, args_addr, sizeof(vk::DispatchIndirectCommand));
	}
	for (const auto& meta: program.info.buffers) {
		if (meta.descriptor_index >= bindings.buffer_sources.size()) {
			continue;
		}
		const auto& src = bindings.buffer_sources[meta.descriptor_index];
		if (src.address == 0 || src.size == 0) {
			continue;
		}
		if (meta.written || meta.atomic) {
			out.PushAligned(true, src.address, src.size);
		}
		out.PushAligned(false, src.address, src.size);
	}
	auto& textures = context.GetTextureCache();
	const size_t img_count = std::min(program.info.images.size(), bindings.images.size());
	for (size_t i = 0; i < img_count; ++i) {
		const auto& meta = program.info.images[i];
		if (meta.heap) {
			continue;
		}
		const auto id = bindings.images[i].image_id;
		if (!id) {
			continue;
		}
		const auto& img = textures.GetImage(id);
		if (meta.written || meta.atomic) {
			out.PushImage(true, id.index);
			if (img.track_addr < img.track_addr_end) {
				out.PushAligned(true, img.track_addr, img.track_addr_end - img.track_addr);
			}
		}
		out.PushImage(false, id.index);
		if (img.track_addr < img.track_addr_end) {
			out.PushAligned(false, img.track_addr, img.track_addr_end - img.track_addr);
		}
	}
}

bool HazardSetsOverlap(const RenderExecutor::ComputeHazardSet& a,
                       const RenderExecutor::ComputeHazardSet& b) noexcept {
	if ((a.img_bloom & b.img_bloom) != 0ull) {
		for (const uint32_t ia: a.images) {
			for (const uint32_t ib: b.images) {
				if (ia == ib) {
					return true;
				}
			}
		}
	}
	if (!a.ranges.empty() && !b.ranges.empty() && a.min_begin < b.max_end && b.min_begin < a.max_end) {
		for (const auto& ra: a.ranges) {
			if (ra.end <= b.min_begin || ra.begin >= b.max_end) {
				continue;
			}
			for (const auto& rb: b.ranges) {
				if (ra.begin < rb.end && rb.begin < ra.end) {
					return true;
				}
			}
		}
	}
	return false;
}

void AppendHazardSet(RenderExecutor::ComputeHazardSet&       dst,
                     const RenderExecutor::ComputeHazardSet& src) {
	if (src.opaque) {
		dst.opaque = true;
	}
	if (dst.opaque) {
		return;
	}
	for (const auto& r: src.ranges) {
		bool dup = false;
		if (r.begin >= dst.min_begin && r.end <= dst.max_end) {
			for (const auto& e: dst.ranges) {
				if (e.begin == r.begin && e.end == r.end) {
					dup = true;
					break;
				}
			}
		}
		if (!dup) {
			if (dst.ranges.size() >= MaxTrackedComputeHazardRanges) {
				dst.opaque = true;
				return;
			}
			dst.PushRange(r.begin, r.end);
		}
	}
	for (const uint32_t id: src.images) {
		const uint64_t bit = uint64_t {1} << ((id * 0x9e3779b1u) >> 26u);
		bool           dup = false;
		if ((dst.img_bloom & bit) != 0ull) {
			for (const uint32_t e: dst.images) {
				if (e == id) {
					dup = true;
					break;
				}
			}
		}
		if (!dup) {
			if (dst.images.size() >= MaxTrackedComputeHazardRanges) {
				dst.opaque = true;
				return;
			}
			dst.images.push_back(id);
			dst.img_bloom |= bit;
		}
	}
}

void NoteLcb3Stat(uint32_t kind) {
	if (!Common::FrameCensus::Enabled()) return;
	// 0=elided, 1=war_exec, 2=raw_waw_narrow, 3=raw_waw_opaque, 4=full_non_compute, 5=chained_elided, 6=fresh
	// 7=of the others, no overlap but a barrier for the indirect arguments
	static uint64_t s_counts[8] {};
	static uint64_t s_total = 0;
	if (kind < 8u) s_counts[kind]++;
	if (kind == 7u) return;
	if ((++s_total & 16383u) == 0u) {
		std::fprintf(stderr,
		             "[lcb-hazard] total=%llu elided=%llu war=%llu raw=%llu opq=%llu nc=%llu chain=%llu fresh=%llu args=%llu\n",
		             static_cast<unsigned long long>(s_total),
		             static_cast<unsigned long long>(s_counts[0]),
		             static_cast<unsigned long long>(s_counts[1]),
		             static_cast<unsigned long long>(s_counts[2]),
		             static_cast<unsigned long long>(s_counts[3]),
		             static_cast<unsigned long long>(s_counts[4]),
		             static_cast<unsigned long long>(s_counts[5]),
		             static_cast<unsigned long long>(s_counts[6]), static_cast<unsigned long long>(s_counts[7]));
	}
}
} // namespace

void RenderExecutor::EmitComputeHazardBarrier(CommandRecorder vk_buffer, bool has_storage_writes,
                                              bool has_indirect_args,
                                              const ComputeHazardAccess& cur_hazard, bool chained,
                                              bool needs_sync) {
	const auto ind_stage =
	    has_indirect_args ? vk::PipelineStageFlagBits::eDrawIndirect : vk::PipelineStageFlags {};
	const auto ind_access =
	    has_indirect_args ? vk::AccessFlagBits::eIndirectCommandRead : vk::AccessFlags {};
	if (chained || needs_sync) {
		if (needs_sync) {
			AppendHazardSet(m_cb_synced_writes, m_cb_unsynced_writes);
			AppendHazardSet(m_cb_synced_reads, m_cb_unsynced_reads);
			m_cb_unsynced_writes.Clear();
			m_cb_unsynced_reads.Clear();
		}
		if (m_non_compute_since_write_barrier && has_storage_writes) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader, ind_stage,
			                         ind_access);
			m_non_compute_since_write_barrier = false;
			ClearComputeHazardState();
			m_deferred_barrier_has_writes = false;
			NoteLcb3Stat(4);
		} else {
			const bool has_synced_writes = m_cb_synced_writes.HasAny();
			const bool opaque_raw_waw =
			    m_cb_synced_writes.opaque ||
			    (has_synced_writes && (cur_hazard.reads.opaque || cur_hazard.writes.opaque));
			const bool exact_raw_waw =
			    !opaque_raw_waw && has_synced_writes &&
			    (HazardSetsOverlap(cur_hazard.reads, m_cb_synced_writes) ||
			     HazardSetsOverlap(cur_hazard.writes, m_cb_synced_writes));
			if (opaque_raw_waw || exact_raw_waw) {
				if (has_indirect_args && m_non_compute_since_write_barrier) {
					ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
					                         ind_stage, ind_access);
					m_non_compute_since_write_barrier = false;
				} else if (has_indirect_args) {
					const vk::MemoryBarrier barrier {
					    .srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
					    .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
					                     vk::AccessFlagBits::eUniformRead | ind_access};
					vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader |
					                              vk::PipelineStageFlagBits::eTransfer,
					                          vk::PipelineStageFlagBits::eComputeShader | ind_stage, {}, 1,
					                          &barrier, 0, nullptr, 0, nullptr);
				} else {
					NarrowComputeBarrier(
					    vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
					    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
					        vk::AccessFlagBits::eUniformRead);
				}
				ClearComputeHazardState();
				m_deferred_barrier_has_writes = false;
				NoteLcb3Stat(opaque_raw_waw ? 3 : 2);
			} else {
				const bool has_synced_reads = m_cb_synced_reads.HasAny();
				const bool has_war =
				    has_storage_writes && has_synced_reads &&
				    (m_cb_synced_reads.opaque || cur_hazard.writes.opaque ||
				     HazardSetsOverlap(cur_hazard.writes, m_cb_synced_reads));
				if (has_indirect_args) {
					vk::MemoryBarrier barrier {};
					barrier.srcAccessMask =
					    vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
					barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
					const auto src_stages =
					    (m_non_compute_since_write_barrier ? vk::PipelineStageFlagBits::eAllGraphics
					                                       : vk::PipelineStageFlags {}) |
					    vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer;
					const auto dst_stages =
					    vk::PipelineStageFlagBits::eDrawIndirect |
					    (has_war ? vk::PipelineStageFlagBits::eComputeShader : vk::PipelineStageFlags {});
					vk_buffer.pipelineBarrier(src_stages, dst_stages, {}, 1, &barrier, 0, nullptr, 0,
					                          nullptr);
					if (has_war) {
						ClearComputeHazardReads();
					}
					NoteLcb3Stat(7);
					NoteLcb3Stat(m_non_compute_since_write_barrier ? 4 : (has_war ? 1 : (chained ? 5 : 0)));
				} else if (has_war) {
					ShaderExecutionBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
					                       vk::PipelineStageFlagBits::eComputeShader);
					ClearComputeHazardReads();
					NoteLcb3Stat(1);
				} else {
					NoteLcb3Stat(chained ? 5 : 0);
				}
			}
		}
	} else {
		if (has_storage_writes) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader, ind_stage,
			                         ind_access);
			m_non_compute_since_write_barrier = false;
		} else if (has_indirect_args) {
			vk::MemoryBarrier barrier {};
			barrier.srcAccessMask =
			    vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
			barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
			vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
			                              vk::PipelineStageFlagBits::eComputeShader |
			                              vk::PipelineStageFlagBits::eTransfer,
			                          vk::PipelineStageFlagBits::eDrawIndirect, {}, 1, &barrier, 0,
			                          nullptr, 0, nullptr);
		}
		ClearComputeHazardState();
		NoteLcb3Stat(6);
	}
	AppendHazardSet(m_cb_unsynced_writes, cur_hazard.writes);
	AppendHazardSet(m_cb_unsynced_reads, cur_hazard.reads);
}

// Census: which shaders could not bound their device address reach (each one costs a full pass).
static void NoteUnboundedReach(uint64_t shader_hash, bool synchronized) {
	if (synchronized || !Common::FrameCensus::Enabled()) return;
	static std::unordered_map<uint64_t, uint64_t> counts;
	static uint64_t                               total = 0;
	counts[shader_hash]++;
	if (++total % 2000 == 0) {
		std::fprintf(stderr, "[unbounded-reach] %llu dispatches without a bounded reach:", static_cast<unsigned long long>(total));
		for (const auto& [hash, count]: counts) {
			std::fprintf(stderr, " %016llx=%llu", static_cast<unsigned long long>(hash), static_cast<unsigned long long>(count));
		}
		std::fprintf(stderr, "\n");
	}
}

static bool HasStorageWrites(const ShaderComputeInputInfo& input_info,
                             const PreparedBindings&       bindings, bool indirect_writes) {
	const auto& images = input_info.stage.module->info.info.images;
	return bindings.shared_memory.buffer != nullptr || HasShaderBufferWrites(input_info.stage) ||
	       indirect_writes ||
	       std::ranges::any_of(images, [](const auto& image) {
		       return (image.written || image.atomic) &&
			          image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage;
	       });
}

// The native compute check (KYTY_NATIVE_COMPUTE_CHECK) lives for the whole process: it is never destroyed, so no
// pipeline of it outlives the device at exit.
static NativeComputeCheck& NativeCheck(RenderContext& context) {
	static auto* const check = new std::shared_ptr<NativeComputeCheck>(std::make_shared<NativeComputeCheck>(context));
	return **check;
}

RayTracingCheck& RenderExecutor::RtCheck() {
	if (m_rt_check == nullptr) {
		m_rt_check = std::make_shared<RayTracingCheck>(m_context);
	}
	return *m_rt_check;
}

void RenderExecutor::DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x,
                                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
                                    bool async_compute) {
	m_context.GetCommandScheduler().PopPendingOperations();
	RunLeftOutDispatches(buffer);
	auto& sh_ctx = buffer.GetShaders();

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS     = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();

	TableSource::Dispatch table_source(m_context, cs_regs, m_guest_queue);
	const auto shader_generation = ShaderMapGeneration();
	if (m_linear_copy_shader != 0 && cs_regs.cs_regs.data_addr == m_linear_copy_shader &&
	    !m_dispatch_needs_sync && shader_generation == m_linear_copy_generation &&
	    (++m_linear_copy_uses & 63u) != 0 &&
	    TryLinearCopy(cs_regs, thread_group_x, thread_group_y, thread_group_z, mode)) {
		ResetBindings();
		return;
	}

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0]        = thread_group_x;
	input_info.workgroup_counts[1]        = thread_group_y;
	input_info.workgroup_counts[2]        = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			const auto threads = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	if (TableDispatch(buffer, thread_group_x, thread_group_y, thread_group_z, 0, use_thread_dimensions)) {
		TableNoteDispatched(cs_regs, true);
		m_resolved_draw = nullptr;
		return;
	}
	TableNoteDispatched(cs_regs, false);
	m_context.GetImageHeap().BeginDraw();
	const ShaderComputeInputInfo pristine = input_info;
	const ShaderModule* compute_module = nullptr;
	PredictionWindow    prediction_window(m_context.GetBufferCache());
	const bool sort_launch = SortCountPlan::MatchesLaunch(cs_regs, thread_group_x, thread_group_y, thread_group_z, mode);
	static const bool sort_trial = [] {
		const auto* value = std::getenv("KYTY_SORT_COUNT_TRIAL");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto sort_start = sort_trial && sort_launch ? Common::FrameCensus::Now() : 0;
	const auto sort_frame = sort_start ? m_context.FrameNumber() : 0;
	const auto sort_block = (sort_frame / 16) % 4;
	const bool use_device = !sort_start || sort_block == 1 || sort_block == 2;
	bool sort_eligible = false;
	const bool device_sort = sort_launch && m_sort_count_plan &&
	                         m_sort_count_plan->Prepare(m_context, cs_regs, shader_generation, input_info, use_device, sort_eligible);
	if (device_sort) {
		compute_module = input_info.stage.module;
		m_resolved_draw = nullptr;
	} else if (!TakeResolvedDispatch(input_info, compute_module)) {
		bool left_out  = false;
		compute_module = AsyncComputeCandidate(cs_regs)
		                     ? AsyncComputeProgram(m_context.GetPipelineCache(), cs_regs, input_info, left_out)
		                     : m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info);
		if (left_out) {
			NoteLeftOut(cs_regs, 0, thread_group_x, thread_group_y, thread_group_z, mode, 0, async_compute,
			            m_context.FrameNumber(), true);
			return;
		}
		if (Common::FrameCensus::Enabled()) AheadCensus::NoteFresh(compute_module, input_info.stage.resources);
	}
	const bool fell_back = compute_module != nullptr && RtCheck().FallsBack(compute_module->info.shader_hash);
	if (fell_back) {
		input_info     = pristine;
		compute_module = m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, true);
	}
	if (compute_module == nullptr) return;
	if (!device_sort && LeftOutWhileCompiling(m_context.GetPipelineCache(), input_info)) {
		NoteLeftOut(cs_regs, 0, thread_group_x, thread_group_y, thread_group_z, mode, 0, async_compute,
		            m_context.FrameNumber(), false);
		return;
	}
	NoteRan(cs_regs, *compute_module);
	const auto thread_dimensions = [&](ShaderComputeInputInfo& info) {
		if (use_thread_dimensions) {
			info.dispatch_threads_num[0] = thread_group_x;
			info.dispatch_threads_num[1] = thread_group_y;
			info.dispatch_threads_num[2] = thread_group_z;
		}
	};
	thread_dimensions(input_info);

	const auto& resources = *input_info.stage.resources;
	m_replicated[2] = 0;
	if (resources.specialization_reads.empty() &&
	    (TryConsumeComputeMetaClear(input_info, buffer) ||
	     TryConsumeComputeFill(input_info, buffer, thread_group_x, thread_group_y,
	                           thread_group_z, mode))) {
		FlushDeferredDispatchBarrier();
		TableDispatchSpecial(cs_regs, use_thread_dimensions, "dispatch: a metadata clear or fill");
		if (m_replicated[2] != 0 && ::Loader::DemonsSoulsTitle::IsSupportedGame() &&
		    (cs_regs.cs_regs.data_addr != m_linear_copy_shader || shader_generation != m_linear_copy_generation) &&
		    cs_regs.cs_regs.user_sgpr == 12) {
			ShaderBufferResource source, destination, parameters;
			std::memcpy(source.fields, cs_regs.cs_user_sgpr.value, sizeof(source.fields));
			std::memcpy(destination.fields, cs_regs.cs_user_sgpr.value + 4, sizeof(destination.fields));
			std::memcpy(parameters.fields, cs_regs.cs_user_sgpr.value + 8, sizeof(parameters.fields));
			std::array<uint32_t, 2> controls {};
			if (destination.Base48() == m_replicated[0] && source.Base48() == m_replicated[1] &&
			    parameters.Base48() != 0 && (parameters.Base48() & 3u) == 0 &&
			    LibKernel::Memory::TryReadGpuCleanBacking(parameters.Base48(), controls.data(), sizeof(controls)) &&
			    controls[0] == m_replicated[2] && controls[1] == m_replicated[3]) {
				m_linear_copy_shader     = cs_regs.cs_regs.data_addr;
				m_linear_copy_generation = shader_generation;
				m_linear_copy_uses       = 0;
			}
		}
		ResetBindings();
		return;
	}

	TableDispatchLearn(cs_regs, *compute_module, async_compute, use_thread_dimensions);

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}

	uint32_t     native_pass = 0;  // 1: the native twin of a checked dispatch, 2: its translated pass
	vk::Pipeline native_twin {};
	const auto record = [&](ShaderComputeInputInfo& input_info, uint32_t rt_pass) {
		const auto& program   = input_info.stage.module->info;
		const auto& resources = *input_info.stage.resources;
		buffer.EndRendering();
		SarosCurrentShader() = input_info.stage.module->info.shader_hash;
		auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
		auto& bindings = m_compute_bindings;
		PrepareBindings(input_info.stage, bindings);
		if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
			std::copy(std::begin(input_info.dispatch_threads_num), std::end(input_info.dispatch_threads_num),
			          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
		}
		PreparedBindings* descriptor_stage = &bindings;
		CacheDmaBases(m_context, input_info.stage);
		FindBuffers(std::span {&descriptor_stage, 1u});
		const bool indirect_writes = PrepareIndirectWriteTargets(m_context, bindings) |
		                             PrepareSelfSizedBuffers(m_context, input_info.stage);
		if (program.info.uses_dma) {
			m_context.CacheDmaBases(input_info.stage);
			const ShaderStageRuntime* const dma_stage = &input_info.stage;
			const bool reach_synchronized = m_context.SynchronizeDmaFootprint(std::span {&dma_stage, 1});
			NoteUnboundedReach(program.shader_hash, reach_synchronized);
		m_context.PrepareBda(MayWriteThroughDeviceAddresses(program), !reach_synchronized);
			if (program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::Buffers)] != 0) {
				m_context.GetBufferCache().RequestFlushForReadbacks();
			}
		}
		PrepareRayQuery(m_context, input_info.stage, bindings);
		if (program.info.uses_image_heap) {
			m_context.GetImageHeap().Rebind(*this);
		}
		RebindImages(bindings);
		BindSharedMemory(m_context, input_info, bindings);
		const bool try_direct_count = device_sort && rt_pass == 0 && !fell_back && !program.info.ray_query &&
		                              !pipeline.native_bindings && !m_commit_capture && !bindings.table_state &&
		                              SortCountPlan::DirectBindingEnabled();
		RebindBuffers(bindings, try_direct_count);
		m_context.GetOcclusionQueries().WriteForReaders();

		auto vk_buffer = buffer.Handle();
		if (m_deferred_barrier && program.info.bvh) {
			FlushDeferredDispatchBarrier();
		}
		const bool counted =
		    PrepareNativeRayTracing(m_context, vk_buffer, cs_regs, bindings, rt_pass == 1, rt_pass != 2 && !fell_back);
		if (rt_pass == 1) {
			RtCheck().Before(bindings);
		}
		if (native_pass == 1) {
			NativeCheck(m_context).Before(bindings);
		}
		vk::Buffer guard_predicate {};
		uint64_t   guard_offset = 0;
		const bool guarded      = prediction_window.Close(vk_buffer, guard_predicate, guard_offset, program.shader_hash,
		                                                  m_context.GetGpu().GetFrameNum());
		const bool direct_count = try_direct_count && !guarded && SortCountPlan::BindResidentCount(m_context, bindings);
		if (try_direct_count && !direct_count) {
			UploadFlattenedSrt(bindings);
			vk_buffer = buffer.Handle();
		}
		CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
		               std::span {&descriptor_stage, 1u});
#if defined(ANYPS5_KYTY)
		m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
		                                                              program.shader_hash);
#endif
		bool has_storage_writes = HasStorageWrites(input_info, bindings, indirect_writes);
		const bool chained    = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
		const bool needs_sync = std::exchange(m_dispatch_needs_sync, false) && m_deferred_barrier;
		const bool lcb3       = LeanComputeBarriersLevel() >= 3u;
		thread_local ComputeHazardAccess cur_hazard;
		if (lcb3) {
			CollectComputeHazardAccess(m_context, program, bindings, indirect_writes, guarded, 0, cur_hazard);
			EmitComputeHazardBarrier(vk_buffer, has_storage_writes, false, cur_hazard, chained, needs_sync);
		} else if (needs_sync) {
			if (LeanComputeBarriersEnabled()) {
				if (m_non_compute_since_write_barrier && has_storage_writes) {
					ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
					m_non_compute_since_write_barrier = false;
					if (!has_storage_writes) {
						m_deferred_barrier_has_writes = false;
					}
				} else if (m_deferred_barrier_has_writes) {
					NarrowComputeBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
					                     vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
					                         vk::AccessFlagBits::eUniformRead);
					if (!has_storage_writes) {
						m_deferred_barrier_has_writes = false;
					}
				} else if (has_storage_writes || LeanComputeBarriersLevel() < 2u) {
					ShaderExecutionBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
					                       vk::PipelineStageFlagBits::eComputeShader);
				}
			} else if (has_storage_writes) {
				ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
				m_non_compute_since_write_barrier = false;
			} else if (m_deferred_barrier_has_writes) {
				ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
				m_deferred_barrier_has_writes = false;
			} else {
				ShaderExecutionBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
				                       vk::PipelineStageFlagBits::eComputeShader);
			}
		} else if (has_storage_writes && !chained) {
			ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
			m_non_compute_since_write_barrier = false;
		}
		if (!lcb3) {
			// This dispatch was not tracked. Should the next one be (SAROS_AB switches in the middle of a run), it has to know.
			m_cb_unsynced_reads.opaque = true;
			if (has_storage_writes) m_cb_unsynced_writes.opaque = true;
		}
		if (Config::GraphicsDebugDumpEnabled()) {
			const auto sampled_images = std::count_if(
			    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
				    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
			    });
			const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
			LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
			     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
			     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
			     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
			     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
			     m_context.GetCommandScheduler().CurrentTick(),
			     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     input_info.threads_num[0], input_info.threads_num[1],
			     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
			     sampled_images, program.info.images.size() - sampled_images,
			     program.info.samplers.size(),
			     program.bindings.UsesPushData()
			         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
			         : 0u);
			for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
				const auto& buffer = program.info.buffers[i];
				const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
				LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
				     " stride=%u records=%u format=%u\n",
				     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
				     r.Stride(), r.NumRecords(), r.RawFormat());
			}
			for (uint32_t i = 0; i < program.info.images.size(); i++) {
				const auto& image = program.info.images[i];
				const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
				const auto  max_mip = image.r128 ? r.LastLevel() : r.MaxMip();
				LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
				     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
				     i, image.source, image.written ? "read-write" : "read-only",
				     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
				         ? "true"
				         : "false",
				     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
				     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
				     static_cast<uint32_t>(r.Depth()) + 1u,
				     r.Type() == Prospero::ImageType::kColor2DMsaa ||
				             r.Type() == Prospero::ImageType::kColor2DMsaaArray
				         ? 1u
				         : static_cast<uint32_t>(max_mip) + 1u,
				     static_cast<uint32_t>(r.TileMode()));
			}
			for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
				const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
				    resources.samplers[program.info.samplers[i].snapshot_index]);
				LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
				     "lod=%u-%u bias=%d\n",
				     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
				     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
				     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
				     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
				     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
				     static_cast<int32_t>(r.LodBias()));
			}
		}

		if (direct_count) SortCountPlan::CountBarrier(vk_buffer, bindings.flattened_srt, true);
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute,
		                       native_pass == 1 && NativeCheck(m_context).Active() ? native_twin : pipeline.pipeline);
		const auto timed_query = BeginSarosDispatchSample(m_context, vk_buffer, program.shader_hash);
		const auto bucket_handle = BeginSarosBucket(m_context, vk_buffer, SarosBucket::Compute, program.shader_hash);
		BeginGuardedDispatch(vk_buffer, guarded, guard_predicate, guard_offset);
		constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
		const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
		                                   std::max(input_info.threads_num[1], 1u) *
		                                   std::max(input_info.threads_num[2], 1u);
		if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 && program.info.uses_gds &&
		    group_threads <= input_info.wave_size && !input_info.lds_storage) {
			for (uint32_t z = 0; z < thread_group_z; ++z) {
				for (uint32_t y = 0; y < thread_group_y; ++y) {
					for (uint32_t x = 0; x < thread_group_x; ++x) {
						if ((x | y | z) != 0u) {
							ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
						}
						JournalGuestDispatch(bindings, pipeline.pipeline, guarded,
						                     [&] { vk_buffer.dispatchBase(x, y, z, 1, 1, 1); });
					}
				}
			}
		} else {
		JournalGuestDispatch(bindings, pipeline.pipeline, guarded,
		                     [&] { vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z); });
		if (program.shader_hash == 0xd471db8330f625c4ull) {
			static const bool trace_sort = [] {
				const char* value = std::getenv("KYTY_SORT_COUNT_TRACE");
				return value && std::strcmp(value, "1") == 0;
			}();
			if (trace_sort) {
				static std::atomic<uint64_t> observations{0};
				const auto n = observations.fetch_add(1, std::memory_order_relaxed) + 1;
				if ((n <= 16 || (n % 64 == 0 && n <= 1024)) && cs_regs.cs_regs.user_sgpr >= 8) {
					const auto* s = cs_regs.cs_user_sgpr.value;
					std::fprintf(stderr, "[sort-count] n=%" PRIu64 " seq=%" PRIu64 " module=%" PRIu64
					             " groups=%u,%u,%u local=%u,%u,%u mode=%u guarded=%u sgpr=%x,%x,%x,%x,%x,%x,%x,%x\n",
					             n, ExecReadTrace::sequence, input_info.stage.module->id, thread_group_x, thread_group_y,
					             thread_group_z, cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
					             cs_regs.cs_regs.num_thread_z, mode, unsigned(guarded), s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
					for (size_t i = 0; i < resources.buffers.size() && i < program.info.buffers.size(); ++i) {
						const auto& binding = program.info.buffers[i];
						if (resources.buffers[i].dword_count < 4) continue;
						const auto& words = resources.buffers[i].dwords;
						std::fprintf(stderr, "[sort-count] n=%" PRIu64 " slot=%u pc=%#x words=%x,%x,%x,%x\n",
						             n, binding.descriptor_index, binding.first_use_pc, words[0], words[1], words[2], words[3]);
					}
				}
			}
		}
			if (rt_pass == 0 && TableSource::tracking.load(std::memory_order_relaxed) && TableSource::OwnershipEnabled())
				TableSource::DirectLaunch(thread_group_x, thread_group_y, thread_group_z, guarded,
				                          use_thread_dimensions ? input_info.dispatch_threads_num : nullptr);
		}
		EndGuardedDispatch(vk_buffer, guarded);
		if (direct_count) SortCountPlan::CountBarrier(vk_buffer, bindings.flattened_srt, false);
		if (try_direct_count) {
			static thread_local uint64_t direct = 0, copied = 0;
			const auto seen = direct_count ? ++direct : ++copied;
			if (seen == 1 || seen % 512 == 0)
				std::fprintf(stderr, "[sort-count-bind] direct=%" PRIu64 " copied=%" PRIu64 " binding=55 last=%s offset=%" PRIu64 " bytes=%" PRIu64 "\n",
				             direct, copied, direct_count ? "resident" : "copy",
				             uint64_t{bindings.flattened_srt.offset}, uint64_t{bindings.flattened_srt.range});
		}
		if (sort_launch && !device_sort && !guarded && rt_pass == 0 && program.shader_hash == SortCountPlan::Shader &&
		    shader_generation && ShaderHashAt(cs_regs.cs_regs.data_addr) == SortCountPlan::Shader) {
			if (!m_sort_count_plan) m_sort_count_plan = std::make_shared<SortCountPlan>();
			m_sort_count_plan->Learn(cs_regs, input_info, shader_generation);
		}
		if (rt_pass == 0 && SarosFirstUseEnabled(program.shader_hash)) {
			NoteSarosFirstUse(m_context, program.shader_hash, input_info.stage.module->id, pipeline.pipeline,
			                  m_guest_queue, "ordinary", "direct", guarded);
		}
		if (TableSource::tracking.load(std::memory_order_relaxed))
			RecordTableSourceBindings(m_context.GetBufferCache(), bindings, guarded, "direct");
		EndSarosBucket(m_context, vk_buffer, bucket_handle);
		if (timed_query) EndSarosDispatchSample(m_context, vk_buffer, timed_query, m_context.GetGpu().GetFrameNum(), program.shader_hash, "direct");
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		if (rt_pass == 1) {
			RtCheck().AfterOracle(bindings, counted);
		} else if (rt_pass == 2) {
			RtCheck().AfterGuest(bindings);
		}
		if (native_pass == 1) {
			NativeCheck(m_context).AfterNative(bindings);
		} else if (native_pass == 2) {
			NativeCheck(m_context).AfterTranslated(bindings);
		}

		m_deferred_barrier            = true;
		m_deferred_barrier_has_writes = (chained || needs_sync)
		                                    ? (m_deferred_barrier_has_writes || has_storage_writes)
		                                    : has_storage_writes;
		m_deferred_barrier_queue      = m_guest_queue;
		ResetBindings();
		if (program.shader_hash == TableSource::Producer && !guarded && rt_pass == 0)
			PrefetchInstanceCount(cs_regs);
	};
	if (NativeComputeCheck::Enabled() && NativeCompute::TwinOf(compute_module->module).module) {
		auto& translated = m_context.GetPipelineCache().GetComputePipeline(input_info);
		native_twin      = NativeCheck(m_context).Sample(*compute_module, translated.pipeline, translated.pipeline_layout,
		                                                 buffer);
		if (native_twin) {
			native_pass = 1;
			record(input_info, 0);
			native_pass = 2;
			record(input_info, 0);
			native_pass = 0;
			return;
		}
	}
	if (RtCheck().Sample(*compute_module, buffer)) {
		const auto             hash   = compute_module->info.shader_hash;
		ShaderComputeInputInfo guest  = pristine;
		bool                   queued = false;
		const auto* guest_module = m_context.GetPipelineCache().GetGuestComputeProgramQueued(cs_regs, guest, queued);
		if (guest_module != nullptr) {
			thread_dimensions(guest);
		}
		if (guest_module == nullptr || m_context.GetPipelineCache().TryGetComputePipeline(guest) == nullptr) {
			RtCheck().Defer(hash, queued);
		} else if (RtCheck().Begin(hash)) {
			record(input_info, 1);
			if (RtCheck().Active()) {
				record(guest, 2);
			}
			return;
		}
	}
	record(input_info, 0);
	if (sort_start && compute_module->info.shader_hash == SortCountPlan::Shader) {
		std::fprintf(stderr, "[sort-trial] frame=%" PRIu64 " start=%" PRIu64 " end=%" PRIu64
		             " stages=%u arm=%u eligible=%u device=%u\n", sort_frame, sort_start, Common::FrameCensus::Now(),
		             cs_regs.cs_user_sgpr.value[6], unsigned(use_device), unsigned(sort_eligible), unsigned(device_sort));
	}
}

struct IndirectThreadPass {
	explicit IndirectThreadPass(GraphicContext& graphics): graphics(graphics) {
		const vk::DescriptorSetLayoutBinding bindings[] {
		    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		    {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
		};
		vk::DescriptorSetLayoutCreateInfo layout_info {};
		layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
		layout_info.bindingCount = static_cast<uint32_t>(std::size(bindings));
		layout_info.pBindings    = bindings;
		RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(&layout_info, nullptr,
		                                                               &descriptor_layout),
		                     "create indirect-thread descriptor layout");
		vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
		vk::PipelineLayoutCreateInfo pipeline_layout_info {};
		pipeline_layout_info.setLayoutCount         = 1;
		pipeline_layout_info.pSetLayouts            = &descriptor_layout;
		pipeline_layout_info.pushConstantRangeCount = 1;
		pipeline_layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
		                                                          &pipeline_layout),
		                     "create indirect-thread pipeline layout");
		const auto module = CompileSPV(INDIRECT_THREAD_DISPATCH_SPV, graphics.device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = pipeline_layout;
		const auto result =
		    graphics.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline);
		graphics.device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create indirect-thread pipeline");
	}
	~IndirectThreadPass() {
		count_pass.reset();
		graphics.device.destroyPipeline(pipeline, nullptr);
		graphics.device.destroyPipelineLayout(pipeline_layout, nullptr);
		graphics.device.destroyDescriptorSetLayout(descriptor_layout, nullptr);
	}
	KYTY_CLASS_NO_COPY(IndirectThreadPass);

	struct Push {
		uint32_t local_size[3];
		uint32_t args_index;
		uint32_t groups_index;
		uint32_t limit_index;
	};

	GraphicContext&         graphics;
	std::shared_ptr<TableSource::DeviceCountPass> count_pass;
	vk::DescriptorSetLayout descriptor_layout = nullptr;
	vk::PipelineLayout      pipeline_layout   = nullptr;
	vk::Pipeline            pipeline          = nullptr;
};

void RenderExecutor::DispatchIndirectThreads(CommandBuffer& buffer, uint64_t args_addr,
                                             uint32_t mode, bool async_compute) {
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) == 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return;
	}
	TableSource::Dispatch table_source(m_context, cs_regs, m_guest_queue);
	ShaderComputeInputInfo input_info {};
	m_context.GetImageHeap().BeginDraw();
	const ShaderModule*    compute_module = nullptr;
	// Words answered from history while the dispatch is prepared: the dispatch runs under a GPU check of them.
	PredictionWindow prediction_window(m_context.GetBufferCache());
	const bool watch_resolver = TableSource::tracking.load(std::memory_order_relaxed) && TableSource::OwnershipEnabled();
	const auto gate = TableSource::ResolverGateEnabled()
	                      ? TableSource::BeginResolverGate(m_context, cs_regs, m_guest_queue) : nullptr;
	const auto count_check = watch_resolver ? TableSource::BeginDeviceCount(m_context) : nullptr;
	const auto late = TableSource::LateSourceEnabled() ? TableSource::BeginLateSource(m_context, cs_regs, m_guest_queue) : nullptr;
	if (watch_resolver) TableSource::OwnershipResolver(true);
	const bool pre_resolved = TakeResolvedDispatch(input_info, compute_module);
	if (!pre_resolved) {
		input_info.async_compute              = async_compute;
		input_info.dispatch_thread_dimensions = true;
		input_info.dispatch_indirect_threads  = true;
		bool left_out  = false;
		compute_module = AsyncComputeCandidate(cs_regs)
		                     ? AsyncComputeProgram(m_context.GetPipelineCache(), cs_regs, input_info, left_out)
		                     : m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info);
		if (left_out) {
			NoteLeftOut(cs_regs, 2, 0, 0, 0, mode, args_addr, async_compute, m_context.FrameNumber(),
			            true);
		}
	}
	if (watch_resolver) TableSource::OwnershipResolver(false);
	if (late) TableSource::ResolvedLateSource(m_context, *late, compute_module != nullptr, pre_resolved);
	if (compute_module == nullptr) {
		if (gate) TableSource::FinishResolverGate(m_context, *gate, nullptr, false, pre_resolved);
		return;
	}
	if (LeftOutWhileCompiling(m_context.GetPipelineCache(), input_info)) {
		NoteLeftOut(cs_regs, 2, 0, 0, 0, mode, args_addr, async_compute, m_context.FrameNumber(),
		            false);
		if (gate) TableSource::FinishResolverGate(m_context, *gate, nullptr, false, pre_resolved);
		return;
	}
	NoteRan(cs_regs, *compute_module);
	const auto& program = input_info.stage.module->info;
	EXIT_IF(program.bindings.UsesPushData());
	if (input_info.stage.resources->specialization_reads.empty()) {
		(void)TryConsumeComputeMetaClear(input_info, buffer);
	}
	buffer.EndRendering();
	SarosCurrentShader() = input_info.stage.module->info.shader_hash;
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	FindBuffers(std::span {&descriptor_stage, 1u});
	const bool self_sized_writes = PrepareSelfSizedBuffers(m_context, input_info.stage);
	if (program.info.uses_dma) {
		m_context.CacheDmaBases(input_info.stage);
		const ShaderStageRuntime* const dma_stage = &input_info.stage;
		const bool reach_synchronized = m_context.SynchronizeDmaFootprint(std::span {&dma_stage, 1});
		NoteUnboundedReach(program.shader_hash, reach_synchronized);
		m_context.PrepareBda(MayWriteThroughDeviceAddresses(program), !reach_synchronized);
		if (program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::Buffers)] != 0) {
			m_context.GetBufferCache().RequestFlushForReadbacks();
		}
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	(void)PrepareIndirectWriteTargets(m_context, bindings);
	constexpr uint64_t ArgsSize = 3 * sizeof(uint32_t);
	if (program.bindings.descriptor_counts[static_cast<size_t>(
	        ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] != 0) {
		m_context.GetBufferCache().ReadMemory(args_addr, ArgsSize);
		const auto* threads = reinterpret_cast<const uint32_t*>(args_addr);
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			input_info.workgroup_counts[axis] = threads[axis] / size + (threads[axis] % size != 0u);
		}
		BindSharedMemory(m_context, input_info, bindings);
	}
	const auto [args_buffer, args_offset] =
	    m_context.GetBufferCache().ObtainBuffer(args_addr, ArgsSize, false);
	EXIT_IF(args_buffer == nullptr || (args_offset & 3u) != 0);
	RebindBuffers(bindings);
	m_context.GetOcclusionQueries().WriteForReaders();
	PrepareNativeRayTracing(m_context, buffer.Handle(), cs_regs, bindings);
	const auto& shader_data = bindings.shader_data_buffer;
	const bool  thread_limit =
	    program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart;
	EXIT_IF(thread_limit && shader_data.buffer == nullptr);

	auto&      stream  = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const std::array<uint32_t, 8> scratch_init {};
	const auto scratch_offset =
	    m_context.GetBufferCache().StreamUpload(scratch_init.data(), sizeof(scratch_init), 256);

	if (!m_indirect_thread_pass) {
		m_indirect_thread_pass = {new IndirectThreadPass(m_context.GetGraphics()),
		                          [](IndirectThreadPass* pass) { delete pass; }};
	}
	auto&      pass      = *m_indirect_thread_pass;
	const auto vk_buffer = buffer.Handle();
	const auto alignment = m_context.GetGraphics().StorageMinAlignment();
	const auto args_base = Common::AlignDown(args_offset, alignment);
	const vk::DescriptorBufferInfo infos[] {
	    {args_buffer->Handle(), args_base, args_offset - args_base + ArgsSize},
	    {stream.Handle(), scratch_offset, sizeof(scratch_init)},
	    thread_limit
	        ? vk::DescriptorBufferInfo {shader_data.buffer, shader_data.offset, shader_data.range}
	        : vk::DescriptorBufferInfo {stream.Handle(), scratch_offset, sizeof(scratch_init)},
	};
	std::array<vk::WriteDescriptorSet, 3> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}
	IndirectThreadPass::Push push {};
	push.local_size[0] = std::max(cs_regs.cs_regs.num_thread_x, 1u);
	push.local_size[1] = std::max(cs_regs.cs_regs.num_thread_y, 1u);
	push.local_size[2] = std::max(cs_regs.cs_regs.num_thread_z, 1u);
	push.args_index    = static_cast<uint32_t>((args_offset - args_base) / sizeof(uint32_t));
	push.groups_index  = 0;
	push.limit_index   = thread_limit ? program.bindings.dispatch_thread_dword : 4u;

	const bool lean_barriers = LeanComputeBarriersEnabled();
	if (lean_barriers) {
		m_deferred_barrier            = false;
		m_deferred_barrier_has_writes = false;
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite |
	                       vk::AccessFlagBits::eHostWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                          vk::PipelineStageFlagBits::eComputeShader, {}, 1, &before, 0, nullptr,
	                          0, nullptr);
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pass.pipeline);
	vk_buffer.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, pass.pipeline_layout, 0,
	                               writes);
	vk_buffer.pushConstants(pass.pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                        sizeof(push), &push);
	vk_buffer.dispatch(1, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead |
	                      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eUniformRead;
	vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                          vk::PipelineStageFlagBits::eDrawIndirect |
	                              vk::PipelineStageFlagBits::eComputeShader,
	                          {}, 1, &after, 0, nullptr, 0, nullptr);
	vk::Buffer guard_predicate {};
	uint64_t   guard_offset = 0;
	const bool guarded      = prediction_window.Close(vk_buffer, guard_predicate, guard_offset, program.shader_hash,
	                                                  m_context.GetGpu().GetFrameNum());

	const auto ordinary_flat = bindings.flattened_srt;
	if (gate) TableSource::FinishResolverGate(m_context, *gate, &bindings, guarded, pre_resolved);
	const bool bound_count = count_check && TableSource::FinishDeviceCount(
	    m_context, bindings, count_check, pass.count_pass, pass.pipeline_layout,
	    !guarded && !pipeline.native_bindings && !m_commit_capture && !bindings.table_state);
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
#if defined(ANYPS5_KYTY)
	m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
	                                                              program.shader_hash);
#endif
	const bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	    HasShaderBufferWrites(input_info.stage) || self_sized_writes ||
	    std::any_of(program.info.images.begin(), program.info.images.end(), [](const auto& image) {
		    return (image.written || image.atomic) && image.resource_class ==
		                                ShaderRecompiler::IR::ImageResourceClass::Storage;
	    });
	if (has_storage_writes && (!lean_barriers || guarded)) {
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
		m_non_compute_since_write_barrier = false;
	} else if (lean_barriers) {
		m_non_compute_since_write_barrier = false;
	}
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	if (late) TableSource::SampleLateSource(m_context, *late, bindings,
	    !guarded && !bound_count && !pipeline.native_bindings && !m_commit_capture && !bindings.table_state &&
	    m_context.GetCommandScheduler().Active() && &m_context.GetCommandScheduler().Current() == &buffer);
	const auto timed_query = BeginSarosDispatchSample(m_context, vk_buffer, program.shader_hash);
	const auto bucket_handle = BeginSarosBucket(m_context, vk_buffer, SarosBucket::Compute, program.shader_hash);
	BeginGuardedDispatch(vk_buffer, guarded, guard_predicate, guard_offset);
	JournalGuestDispatch(bindings, pipeline.pipeline, guarded,
	                     [&] { vk_buffer.dispatchIndirect(stream.Handle(), scratch_offset); });
	EndGuardedDispatch(vk_buffer, guarded);
	if (bound_count) {
		TableSource::RecordedDeviceCount(m_context, bindings, count_check);
		bindings.flattened_srt = ordinary_flat;
	}
	if (watch_resolver && program.shader_hash == TableSource::Consumer) {
		const TableSource::ThreadConversion conversion {
		    (uint64_t)(VkBuffer)infos[1].buffer, scratch_offset,
		    (uint64_t)(VkBuffer)infos[2].buffer, infos[2].offset + sizeof(uint32_t) * uint64_t{push.limit_index},
		    {push.local_size[0], push.local_size[1], push.local_size[2]}, thread_limit};
		TableSource::IndirectOwnership(m_context, bindings, args_addr, guarded,
		                               (uint64_t)(VkBuffer)infos[0].buffer, args_offset, &conversion);
	}
	if (SarosFirstUseEnabled(program.shader_hash)) {
		NoteSarosFirstUse(m_context, program.shader_hash, input_info.stage.module->id, pipeline.pipeline,
		                  m_guest_queue, "ordinary", "indirect-threads", guarded);
	}
	if (TableSource::tracking.load(std::memory_order_relaxed))
		RecordTableSourceBindings(m_context.GetBufferCache(), bindings, true, "indirect-threads");
	EndSarosBucket(m_context, vk_buffer, bucket_handle);
	if (timed_query) EndSarosDispatchSample(m_context, vk_buffer, timed_query, m_context.GetGpu().GetFrameNum(), program.shader_hash, "indirect-threads");
	if (lean_barriers) {
		ClearComputeHazardState();
		m_cb_unsynced_reads.opaque    = true;
		m_cb_unsynced_writes.opaque   = has_storage_writes;
		m_deferred_barrier            = true;
		m_deferred_barrier_has_writes = has_storage_writes;
		m_deferred_barrier_queue      = m_guest_queue;
	} else {
		ClearComputeHazardState();
		ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	ResetBindings();
}

void RenderExecutor::DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
                                      bool async_compute) {
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0);
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	vk::DispatchIndirectCommand args {};
	if (auto* copies = m_context.GetCommandScheduler().HostCopies();
	    copies != nullptr && copies->HasPendingGuestWrites()) {
		const void* backing = LibKernel::Memory::FindBackingPointer(args_addr, sizeof(args));
		if (backing == nullptr || copies->MayWriteTo(backing, sizeof(args))) {
			copies->WaitGuestWrites();
		}
	}
	if (!m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	    LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args)) &&
	    (args.x == 0 || args.y == 0 || args.z == 0)) {
		return;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return;
	}
	TableSource::Dispatch table_source(m_context, cs_regs, m_guest_queue);
	if (TableDispatch(buffer, 0, 0, 0, args_addr, false)) {
		TableNoteDispatched(cs_regs, true);
		m_resolved_draw = nullptr;
		return;
	}
	TableNoteDispatched(cs_regs, false);
	ShaderComputeInputInfo input_info {};
	m_context.GetImageHeap().BeginDraw();
	ShaderComputeInputInfo pristine {};
	pristine.async_compute         = async_compute;
	pristine.indirect_args_address = args_addr;
	const ShaderModule* compute_module = nullptr;
	PredictionWindow    prediction_window(m_context.GetBufferCache());
	const bool watch_resolver = TableSource::tracking.load(std::memory_order_relaxed) && TableSource::OwnershipEnabled();
	if (watch_resolver) TableSource::OwnershipResolver(true);
	if (!TakeResolvedDispatch(input_info, compute_module)) {
		input_info     = pristine;
		bool left_out  = false;
		compute_module = AsyncComputeCandidate(cs_regs)
		                     ? AsyncComputeProgram(m_context.GetPipelineCache(), cs_regs, input_info, left_out)
		                     : m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info);
		if (left_out) {
			NoteLeftOut(cs_regs, 1, 0, 0, 0, mode, args_addr, async_compute, m_context.FrameNumber(),
			            true);
			return;
		}
		if (Common::FrameCensus::Enabled()) AheadCensus::NoteFresh(compute_module, input_info.stage.resources);
	}
	const bool fell_back = compute_module != nullptr && RtCheck().FallsBack(compute_module->info.shader_hash);
	if (fell_back) {
		input_info     = pristine;
		compute_module = m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info, true);
	}
	if (watch_resolver) TableSource::OwnershipResolver(false);
	if (compute_module == nullptr) return;
	if (LeftOutWhileCompiling(m_context.GetPipelineCache(), input_info)) {
		NoteLeftOut(cs_regs, 1, 0, 0, 0, mode, args_addr, async_compute, m_context.FrameNumber(),
		            false);
		return;
	}
	NoteRan(cs_regs, *compute_module);
	TableDispatchLearn(cs_regs, *compute_module, async_compute, false);
	uint32_t     native_pass = 0;  // 1: the native twin of a checked dispatch, 2: its translated pass
	vk::Pipeline native_twin {};
	const auto record = [&](ShaderComputeInputInfo& input_info, uint32_t rt_pass) {
		buffer.EndRendering();
		SarosCurrentShader() = input_info.stage.module->info.shader_hash;
		auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
		auto& bindings = m_compute_bindings;
		PrepareBindings(input_info.stage, bindings);
		PreparedBindings* descriptor_stage = &bindings;
		CacheDmaBases(m_context, input_info.stage);
		FindBuffers(std::span {&descriptor_stage, 1u});
		const auto& program = input_info.stage.module->info;
		const bool indirect_writes = PrepareIndirectWriteTargets(m_context, bindings) |
		                             PrepareSelfSizedBuffers(m_context, input_info.stage);
		if (program.info.uses_dma) {
			m_context.CacheDmaBases(input_info.stage);
			const ShaderStageRuntime* const dma_stage = &input_info.stage;
			const bool reach_synchronized = m_context.SynchronizeDmaFootprint(std::span {&dma_stage, 1});
			NoteUnboundedReach(program.shader_hash, reach_synchronized);
		m_context.PrepareBda(MayWriteThroughDeviceAddresses(program), !reach_synchronized);
			if (program.bindings.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::Buffers)] != 0) {
				m_context.GetBufferCache().RequestFlushForReadbacks();
			}
		}
		PrepareRayQuery(m_context, input_info.stage, bindings);
		BindSharedMemory(m_context, input_info, bindings, args_addr);
		if (program.info.uses_image_heap) {
			m_context.GetImageHeap().Rebind(*this);
		}
		RebindImages(bindings);
		const auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
		    args_addr, sizeof(vk::DispatchIndirectCommand), false);
		EXIT_IF((args_offset & 3u) != 0);
		RebindBuffers(bindings);
		m_context.GetOcclusionQueries().WriteForReaders();
		if (m_deferred_barrier && program.info.bvh) {
			FlushDeferredDispatchBarrier();
		}
		const bool counted = PrepareNativeRayTracing(m_context, buffer.Handle(), cs_regs, bindings, rt_pass == 1,
		                                             rt_pass != 2 && !fell_back);
		if (rt_pass == 1) {
			RtCheck().Before(bindings);
		}
		if (native_pass == 1) {
			NativeCheck(m_context).Before(bindings);
		}
		vk::Buffer guard_predicate {};
		uint64_t   guard_offset = 0;
		const bool guarded      = prediction_window.Close(buffer.Handle(), guard_predicate, guard_offset,
		                                                  program.shader_hash, m_context.GetGpu().GetFrameNum());
		CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
		               std::span {&descriptor_stage, 1u});
#if defined(ANYPS5_KYTY)
		m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
		                                                              program.shader_hash);
#endif
		const auto vk_buffer          = buffer.Handle();
		const bool has_storage_writes = HasStorageWrites(input_info, bindings, indirect_writes);
		const bool chained            = std::exchange(m_dispatch_chained, false) && m_deferred_barrier;
		const bool needs_sync         = std::exchange(m_dispatch_needs_sync, false) && m_deferred_barrier;
		const bool lcb3               = LeanComputeBarriersLevel() >= 3u;
		thread_local ComputeHazardAccess cur_hazard;
		if (lcb3) {
			CollectComputeHazardAccess(m_context, program, bindings, indirect_writes, guarded, args_addr, cur_hazard);
			EmitComputeHazardBarrier(vk_buffer, has_storage_writes, true, cur_hazard, chained, needs_sync);
		} else if (!chained) {
			if (LeanComputeBarriersEnabled() && needs_sync) {
				if (m_non_compute_since_write_barrier && has_storage_writes) {
					ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
					                         vk::PipelineStageFlagBits::eDrawIndirect,
					                         vk::AccessFlagBits::eIndirectCommandRead);
					m_non_compute_since_write_barrier = false;
					m_deferred_barrier_has_writes     = false;
				} else if (m_deferred_barrier_has_writes) {
					NarrowComputeBarrier(vk_buffer,
					                     vk::PipelineStageFlagBits::eComputeShader |
					                         vk::PipelineStageFlagBits::eDrawIndirect,
					                     vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
					                         vk::AccessFlagBits::eUniformRead |
					                         vk::AccessFlagBits::eIndirectCommandRead);
					m_deferred_barrier_has_writes = false;
				} else {
					vk::MemoryBarrier barrier {};
					barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
					barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
					vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
					                              vk::PipelineStageFlagBits::eComputeShader |
					                              vk::PipelineStageFlagBits::eTransfer,
					                          vk::PipelineStageFlagBits::eDrawIndirect |
					                              vk::PipelineStageFlagBits::eComputeShader,
					                          {}, 1, &barrier, 0, nullptr, 0, nullptr);
				}
			} else if (has_storage_writes) {
				ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader,
				                         vk::PipelineStageFlagBits::eDrawIndirect,
				                         vk::AccessFlagBits::eIndirectCommandRead);
				m_non_compute_since_write_barrier = false;
			} else if (needs_sync && m_deferred_barrier_has_writes) {
				ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
				m_deferred_barrier_has_writes = false;
			} else {
				vk::MemoryBarrier barrier {};
				barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
				barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
				vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
				                              vk::PipelineStageFlagBits::eComputeShader |
				                              vk::PipelineStageFlagBits::eTransfer,
				                          vk::PipelineStageFlagBits::eDrawIndirect, {},
				                          1, &barrier, 0, nullptr, 0, nullptr);
			}
		}
		if (!lcb3) {
			// This dispatch was not tracked. Should the next one be (SAROS_AB switches in the middle of a run), it has to know.
			m_cb_unsynced_reads.opaque = true;
			if (has_storage_writes) m_cb_unsynced_writes.opaque = true;
		}
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute,
		                       native_pass == 1 && NativeCheck(m_context).Active() ? native_twin : pipeline.pipeline);
		const auto timed_query = BeginSarosDispatchSample(m_context, vk_buffer, program.shader_hash);
		const auto bucket_handle = BeginSarosBucket(m_context, vk_buffer, SarosBucket::Compute, program.shader_hash);
		BeginGuardedDispatch(vk_buffer, guarded, guard_predicate, guard_offset);
		const auto indirect_buffer = args_buffer->Handle();
		JournalGuestDispatch(bindings, pipeline.pipeline, guarded,
		                     [&] { vk_buffer.dispatchIndirect(indirect_buffer, args_offset); });
		if (rt_pass == 0 && SarosFirstUseEnabled(program.shader_hash)) {
			NoteSarosFirstUse(m_context, program.shader_hash, input_info.stage.module->id, pipeline.pipeline,
			                  m_guest_queue, "ordinary", "indirect", guarded);
		}
		EndGuardedDispatch(vk_buffer, guarded);
		if (TableSource::tracking.load(std::memory_order_relaxed)) {
			if (rt_pass == 0 && program.shader_hash == TableSource::Consumer && TableSource::OwnershipEnabled())
				TableSource::IndirectOwnership(m_context, bindings, args_addr, guarded,
				                               (uint64_t)(VkBuffer)indirect_buffer, args_offset);
			RecordTableSourceBindings(m_context.GetBufferCache(), bindings, true, "indirect");
		}
		EndSarosBucket(m_context, vk_buffer, bucket_handle);
		if (timed_query) EndSarosDispatchSample(m_context, vk_buffer, timed_query, m_context.GetGpu().GetFrameNum(), program.shader_hash, "indirect");
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		if (rt_pass == 1) {
			RtCheck().AfterOracle(bindings, counted);
		} else if (rt_pass == 2) {
			RtCheck().AfterGuest(bindings);
		}
		if (native_pass == 1) {
			NativeCheck(m_context).AfterNative(bindings);
		} else if (native_pass == 2) {
			NativeCheck(m_context).AfterTranslated(bindings);
		}
		m_deferred_barrier            = true;
		m_deferred_barrier_has_writes = (chained || needs_sync)
		                                    ? (m_deferred_barrier_has_writes || has_storage_writes)
		                                    : has_storage_writes;
		m_deferred_barrier_queue      = m_guest_queue;
		ResetBindings();
	};
	if (NativeComputeCheck::Enabled() && NativeCompute::TwinOf(compute_module->module).module) {
		auto& translated = m_context.GetPipelineCache().GetComputePipeline(input_info);
		native_twin      = NativeCheck(m_context).Sample(*compute_module, translated.pipeline, translated.pipeline_layout,
		                                                 buffer);
		if (native_twin) {
			native_pass = 1;
			record(input_info, 0);
			native_pass = 2;
			record(input_info, 0);
			native_pass = 0;
			return;
		}
	}
	if (RtCheck().Sample(*compute_module, buffer)) {
		const auto             hash   = compute_module->info.shader_hash;
		ShaderComputeInputInfo guest  = pristine;
		bool                   queued = false;
		const auto* guest_module = m_context.GetPipelineCache().GetGuestComputeProgramQueued(cs_regs, guest, queued);
		if (guest_module == nullptr || m_context.GetPipelineCache().TryGetComputePipeline(guest) == nullptr) {
			RtCheck().Defer(hash, queued);
		} else if (RtCheck().Begin(hash)) {
			record(input_info, 1);
			if (RtCheck().Active()) {
				record(guest, 2);
			}
			return;
		}
	}
	record(input_info, 0);
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
