#include "graphics/host_gpu/renderer/sortChain.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "gpu_tiler_shaders/sort_chain_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/SarosDispatchTimer.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

// Tag of the native sort in the GPU timers (it stands in for the two guest programs).
constexpr uint64_t SortChainTag = 0x50c7c4a1250d15c0ull;

// Step flags of shaders/sort_chain.comp.
constexpr uint32_t LoadA = 1, LoadB = 2, StoreA = 4, StoreB = 8, NoLds = 16;

// Bit of the natural (buffer A) order that bit `b` of the transposed (buffer B) order stands for:
// q = (p >> 9) | ((p & 511) << 4).
constexpr uint32_t NaturalBit(uint32_t b) {
	return b < 4 ? b + 9 : b - 4;
}

constexpr uint32_t NaturalMask(uint32_t mask) {
	uint32_t out = 0;
	for (uint32_t b = 0; b < 13; b++) {
		if ((mask >> b) & 1u) out |= 1u << NaturalBit(b);
	}
	return out;
}

struct Program {
	std::vector<uint32_t> words;
	uint32_t              steps    = 0;
	bool                  writes_a = false; // some group of the segment leaves a state in buffer A
	bool                  writes_b = false; // and in buffer B
	bool                  built    = false;
};

// Pass groups first..last as steps of sort_chain.comp.
//
// The compare layers of the local merges, in the natural order, packed greedily: a step takes consecutive
// layers whose strides fit in three bit positions. The transposes cost nothing: they only decide where a
// state is read or written. Buffer A must end as the last group that writes A leaves it, and buffer B as the
// last group that writes B leaves it, so a step ends at each of those two points and writes its keys there.
Program BuildProgram(uint32_t first, uint32_t last) {
	const auto schedule = SortChain::Schedule();
	EXIT_IF(first > last || last >= SortChain::Groups);
	std::vector<std::pair<uint32_t, uint32_t>> layers; // stride bit, direction mask
	std::array<uint32_t, SortChain::Groups>    done {}; // layers run once the group has finished
	int                                        last_a = -1, last_b = -1;
	for (uint32_t g = first; g <= last; g++) {
		const auto& pass = schedule[g];
		if (!pass.global) {
			for (uint32_t j = pass.c0 >> 1u; j != 0; j >>= 1u) {
				EXIT_IF(!std::has_single_bit(j) || j > 256);
				uint32_t bit  = static_cast<uint32_t>(std::countr_zero(j));
				uint32_t mask = pass.c1 & 0x1fffu;
				if (pass.in_b) {
					bit  = NaturalBit(bit);
					mask = NaturalMask(mask);
				}
				EXIT_IF(((mask >> bit) & 1u) != 0);
				layers.emplace_back(bit, mask);
			}
		}
		done[g] = static_cast<uint32_t>(layers.size());
		(SortChain::WritesA(pass) ? last_a : last_b) = static_cast<int>(g);
	}
	const auto store_after = [&](size_t count) {
		uint32_t flags = 0;
		if (last_a >= 0 && done[last_a] == count) flags |= StoreA;
		if (last_b >= 0 && done[last_b] == count) flags |= StoreB;
		return flags;
	};
	struct Step {
		std::vector<uint32_t>                      bits;
		std::vector<std::pair<uint32_t, uint32_t>> layers;
		uint32_t                                   flags = 0;
	};
	std::vector<Step> steps;
	if (const auto flags = store_after(0); flags != 0) steps.push_back({{}, {}, flags});
	Step current;
	for (size_t i = 0; i < layers.size(); i++) {
		const auto [bit, mask] = layers[i];
		const bool known       = std::ranges::find(current.bits, bit) != current.bits.end();
		if (!current.layers.empty() && !known && current.bits.size() == 3) {
			steps.push_back(std::move(current));
			current = {};
		}
		if (std::ranges::find(current.bits, bit) == current.bits.end()) current.bits.push_back(bit);
		current.layers.emplace_back(bit, mask);
		if (const auto flags = store_after(i + 1); flags != 0) {
			current.flags = flags;
			steps.push_back(std::move(current));
			current = {};
		}
	}
	if (!current.layers.empty()) steps.push_back(std::move(current));
	EXIT_IF(steps.empty());
	Program program;
	program.steps    = static_cast<uint32_t>(steps.size());
	program.writes_a = last_a >= 0;
	program.writes_b = last_b >= 0;
	program.built    = true;
	for (size_t n = 0; n < steps.size(); n++) {
		auto bits = steps[n].bits;
		for (uint32_t extra = 0; extra < 13 && bits.size() < 3; extra++) {
			if (std::ranges::find(bits, extra) == bits.end()) bits.push_back(extra);
		}
		std::ranges::sort(bits);
		uint32_t flags = steps[n].flags;
		if (n == 0) flags |= schedule[first].in_b ? LoadB : LoadA;
		if (n + 1 == steps.size()) flags |= NoLds;
		program.words.push_back(bits[0] | (bits[1] << 4u) | (bits[2] << 8u) |
		                        (static_cast<uint32_t>(steps[n].layers.size()) << 12u) | (flags << 24u));
		for (const auto& [bit, mask]: steps[n].layers) {
			const auto selector = static_cast<uint32_t>(std::ranges::find(bits, bit) - bits.begin());
			program.words.push_back(selector | (mask << 2u));
		}
	}
	return program;
}

constexpr uint64_t Fnv(uint64_t hash, uint32_t word) {
	return (hash ^ word) * 0x100000001b3ull;
}

struct ListEntry {
	uint64_t src_a;
	uint64_t src_b;
	uint64_t dst_a;
	uint64_t dst_b;
};

struct Push {
	uint64_t lists;
	uint64_t program;
	uint64_t counters;
	uint32_t steps;
	uint32_t mode;
};

} // namespace

struct SortChainPass {
	explicit SortChainPass(RenderContext& context): graphics(context.GetGraphics()) {
		const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
		if (limits.maxComputeWorkGroupInvocations < 1024 || limits.maxComputeWorkGroupSize[0] < 1024 ||
		    limits.maxComputeSharedMemorySize < SortChain::Bytes) {
			std::fprintf(stderr,
			             "[sort-chain] off: the device allows %u invocations, %u wide, %u bytes of shared memory "
			             "(needs 1024, 1024, %u)\n",
			             limits.maxComputeWorkGroupInvocations, limits.maxComputeWorkGroupSize[0],
			             limits.maxComputeSharedMemorySize, SortChain::Bytes);
			return;
		}
		const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout_info, nullptr, &layout),
		                     "create sort chain pipeline layout");
		const auto                        module = CompileSPV(SORT_CHAIN_SPV, graphics.device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = layout;
		const auto result = graphics.device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &pipeline);
		graphics.device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create sort chain pipeline");
		SetVulkanObjectNameF(graphics.device, pipeline, "Kyty.SortChain");
		if (SortChain::Mode() == 2) {
			const auto flags = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;
			scratch  = std::make_unique<Buffer>(graphics, context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0, flags,
			                                    uint64_t {SortChain::MaxLists} * 2 * SortChain::Bytes);
			counters = std::make_unique<Buffer>(graphics, context.GetCommandScheduler(), MemoryUsage::Download, 0, flags,
			                                    64);
			if (counters->Mapped().size() >= 64) std::memset(counters->Mapped().data(), 0, 64);
		}
		// One number for all 325 programs, to hold against the model (tools: sortseg.py).
		uint64_t hash = 0xcbf29ce484222325ull;
		for (uint32_t first = 0; first < SortChain::Groups; first++) {
			for (uint32_t last = first; last < SortChain::Groups; last++) {
				const auto& program = ProgramOf(first, last);
				hash = Fnv(Fnv(Fnv(Fnv(hash, first), last), program.steps), static_cast<uint32_t>(program.words.size()));
				for (const auto word: program.words) hash = Fnv(hash, word);
			}
		}
		const auto& whole = ProgramOf(0, SortChain::Groups - 1);
		std::fprintf(stderr, "[sort-chain] mode=%u min_groups=%u wait_us=%u whole_sort_steps=%u words=%zu programs=%016" PRIx64 "\n",
		             SortChain::Mode(), SortChain::MinGroups(), SortChain::WaitMicros(), whole.steps, whole.words.size(), hash);
		ready = true;
	}
	~SortChainPass() {
		if (pipeline) graphics.device.destroyPipeline(pipeline, nullptr);
		if (layout) graphics.device.destroyPipelineLayout(layout, nullptr);
	}
	KYTY_CLASS_NO_COPY(SortChainPass);

	[[nodiscard]] const Program& ProgramOf(uint32_t first, uint32_t last) {
		auto& program = programs[first * SortChain::Groups + last];
		if (!program.built) program = BuildProgram(first, last);
		return program;
	}

	GraphicContext&         graphics;
	bool                    ready = false;
	std::vector<Program>    programs = std::vector<Program>(SortChain::Groups * SortChain::Groups);
	vk::PipelineLayout      layout   = nullptr;
	vk::Pipeline            pipeline = nullptr;
	std::unique_ptr<Buffer> scratch;  // check mode: where the native sort writes
	std::unique_ptr<Buffer> counters; // check mode: words that differ in A, in B, buffers compared
	SortChainPlan           pending;  // check mode: the segment whose passes are running
	bool                    compare_due = false;
};

namespace {

// The host buffers of the plan's lists as device addresses (0 for a twin buffer the plan does not know).
// False when one cannot be had.
bool ResolveLists(BufferCache& cache, const SortChainPlan& plan, bool written,
                  std::array<std::array<vk::DeviceAddress, 2>, SortChain::MaxLists>& out) {
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		const auto registration = cache.RegistrationEpoch();
		for (uint32_t i = 0; i < plan.lists; i++) {
			const uint64_t guest[2] = {plan.a[i], plan.b[i]};
			for (uint32_t side = 0; side < 2; side++) {
				out[i][side] = 0;
				if (guest[side] == 0) continue;
				const auto [owner, offset] = cache.ObtainBuffer(guest[side], SortChain::Bytes, written);
				if (owner == nullptr || !owner->IsInBounds(guest[side], SortChain::Bytes) ||
				    owner->DeviceAddressOrZero() == 0 || (offset & 3u) != 0) {
					return false;
				}
				out[i][side] = owner->DeviceAddressOrZero() + offset;
			}
		}
		// A buffer made or merged on the way can move the ones resolved before it.
		if (cache.RegistrationEpoch() == registration) return true;
	}
	return false;
}

} // namespace

bool RenderExecutor::SortChainDispatch(CommandBuffer& buffer, SortChainPlan& plan) {
	if (plan.lists == 0 || plan.lists > SortChain::MaxLists || plan.first_group > plan.last_group ||
	    plan.last_group >= SortChain::Groups || buffer.IsInvalid()) {
		return false;
	}
	m_context.GetCommandScheduler().PopPendingOperations();
	RunLeftOutDispatches(buffer);
	Common::LockGuard lock(m_context.GetMutex());
	if (!m_sort_chain) m_sort_chain = std::make_shared<SortChainPass>(m_context);
	auto& pass = *m_sort_chain;
	if (!pass.ready || (plan.check && (!pass.scratch || !pass.counters))) return false;
	const auto& program = pass.ProgramOf(plan.first_group, plan.last_group);
	// A buffer the groups neither read nor write stays out of it.
	const bool uses_a = program.writes_a || !SortChain::Schedule()[plan.first_group].in_b;
	const bool uses_b = program.writes_b || SortChain::Schedule()[plan.first_group].in_b;
	for (uint32_t i = 0; i < plan.lists; i++) {
		if ((uses_a && plan.a[i] == 0) || (uses_b && plan.b[i] == 0)) return false;
		if (!uses_a) plan.a[i] = 0;
		if (!uses_b) plan.b[i] = 0;
	}
	auto& cache = m_context.GetBufferCache();
	std::array<std::array<vk::DeviceAddress, 2>, SortChain::MaxLists> device {};
	// Check mode only reads the lists here; the game's own passes write them afterwards.
	if (!ResolveLists(cache, plan, !plan.check, device)) return false;
	std::array<ListEntry, SortChain::MaxLists> entries {};
	for (uint32_t i = 0; i < plan.lists; i++) {
		entries[i].src_a = device[i][0];
		entries[i].src_b = device[i][1];
		if (plan.check) {
			entries[i].dst_a = pass.scratch->BufferDeviceAddress() + uint64_t {i} * 2 * SortChain::Bytes;
			entries[i].dst_b = entries[i].dst_a + SortChain::Bytes;
		} else {
			entries[i].dst_a = device[i][0];
			entries[i].dst_b = device[i][1];
		}
	}
	auto&      stream         = cache.GetUtilityBuffer(MemoryUsage::Stream);
	const auto lists_offset   = cache.StreamUpload(entries.data(), plan.lists * sizeof(ListEntry), 16);
	const auto program_offset = cache.StreamUpload(program.words.data(), program.words.size() * sizeof(uint32_t), 16);
	const Push push {.lists    = stream.BufferDeviceAddress() + lists_offset,
	                 .program  = stream.BufferDeviceAddress() + program_offset,
	                 .counters = 0,
	                 .steps    = program.steps,
	                 .mode     = 0};
	buffer.EndRendering();
	auto vk_buffer = buffer.Handle();
	// The sort reads what earlier work wrote and writes what later work reads: a full barrier in front, and the
	// dispatch counts as a storage write for whatever comes next, as the game's own pass would.
	(void)std::exchange(m_dispatch_chained, false);
	(void)std::exchange(m_dispatch_needs_sync, false);
	ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlags {},
	                         vk::AccessFlags {});
	m_non_compute_since_write_barrier = false;
	ClearComputeHazardState();
#if defined(ANYPS5_KYTY)
	m_context.GetCommandScheduler().GetMasterSemaphore().NoteWork(m_context.GetCommandScheduler().CurrentTick(),
	                                                              SortChainTag);
#endif
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pass.pipeline);
	vk_buffer.pushConstants(pass.layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	const auto bucket = BeginSarosBucket(m_context, vk_buffer, SarosBucket::Compute, SortChainTag);
	vk_buffer.dispatch(plan.lists, 1, 1);
	EndSarosBucket(m_context, vk_buffer, bucket);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	m_deferred_barrier            = true;
	m_deferred_barrier_has_writes = true;
	m_deferred_barrier_queue      = m_guest_queue;
	m_cb_unsynced_reads.opaque    = true;
	m_cb_unsynced_writes.opaque   = true;
	if (plan.check) {
		pass.pending     = plan;
		pass.compare_due = plan.Operations() == 1; // otherwise the execution thread says when the last pass runs
		return false;
	}
	m_resolved_draw = nullptr;
	plan.done       = true;
	return true;
}

void RenderExecutor::SortChainExpectCompare() {
	if (m_sort_chain && m_sort_chain->pending.lists != 0) m_sort_chain->compare_due = true;
}

bool RenderExecutor::SortChainCompareDue() const noexcept {
	return m_sort_chain && m_sort_chain->compare_due;
}

void RenderExecutor::SortChainCompare(CommandBuffer& buffer) {
	auto&               pass = *m_sort_chain;
	const SortChainPlan plan = std::exchange(pass.pending, {});
	pass.compare_due         = false;
	if (plan.lists == 0 || buffer.IsInvalid()) return;
	Common::LockGuard lock(m_context.GetMutex());
	const auto&       program = pass.ProgramOf(plan.first_group, plan.last_group);
	auto&             cache   = m_context.GetBufferCache();
	std::array<std::array<vk::DeviceAddress, 2>, SortChain::MaxLists> device {};
	if (!ResolveLists(cache, plan, false, device)) {
		SortChain::g_census.refused++;
		return;
	}
	std::array<ListEntry, SortChain::MaxLists> entries {};
	for (uint32_t i = 0; i < plan.lists; i++) {
		entries[i].src_a = device[i][0];
		entries[i].src_b = device[i][1];
		entries[i].dst_a = pass.scratch->BufferDeviceAddress() + uint64_t {i} * 2 * SortChain::Bytes;
		entries[i].dst_b = entries[i].dst_a + SortChain::Bytes;
	}
	auto&      stream       = cache.GetUtilityBuffer(MemoryUsage::Stream);
	const auto lists_offset = cache.StreamUpload(entries.data(), plan.lists * sizeof(ListEntry), 16);
	// Compare what the game's passes left with what the native sort wrote, in each buffer the segment writes.
	const Push push {.lists    = stream.BufferDeviceAddress() + lists_offset,
	                 .program  = 0,
	                 .counters = pass.counters->BufferDeviceAddress(),
	                 .steps    = 0,
	                 .mode     = 1u | (program.writes_a ? 2u : 0u) | (program.writes_b ? 4u : 0u)};
	buffer.EndRendering();
	auto vk_buffer = buffer.Handle();
	(void)std::exchange(m_dispatch_chained, false);
	(void)std::exchange(m_dispatch_needs_sync, false);
	ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlags {},
	                         vk::AccessFlags {});
	m_non_compute_since_write_barrier = false;
	ClearComputeHazardState();
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pass.pipeline);
	vk_buffer.pushConstants(pass.layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	vk_buffer.dispatch(plan.lists, 1, 1);
	m_deferred_barrier            = true;
	m_deferred_barrier_has_writes = true;
	m_deferred_barrier_queue      = m_guest_queue;
	m_cb_unsynced_reads.opaque    = true;
	m_cb_unsynced_writes.opaque   = true;
}

void RenderExecutor::SortChainReport() {
	static uint64_t reported = 0;
	const auto&     c        = SortChain::g_census;
	if (c.chains < reported + 600) return;
	reported = c.chains;
	uint32_t diff_a = 0, diff_b = 0, compared = 0;
	if (m_sort_chain && m_sort_chain->counters && m_sort_chain->counters->Mapped().size() >= 12) {
		const auto* words = m_sort_chain->counters->Mapped().data();
		std::memcpy(&diff_a, words, 4);
		std::memcpy(&diff_b, words + 4, 4);
		std::memcpy(&compared, words + 8, 4);
	}
	std::fprintf(stderr,
	             "[sort-chain] mode=%u sorts=%" PRIu64 " finished=%" PRIu64 " broken=%" PRIu64 " segments=%" PRIu64
	             " groups=%" PRIu64 " native_passes=%" PRIu64 " game_passes=%" PRIu64 " waited=%" PRIu64
	             " waited_us=%" PRIu64 " refused=%" PRIu64 " compared_buffers=%u diff_words_a=%u diff_words_b=%u\n",
	             SortChain::Mode(), c.chains, c.finished, c.broken, c.segments, c.groups, c.native_ops, c.game_ops,
	             c.waited, c.waited_us, c.refused, compared, diff_a, diff_b);
}

} // namespace Libs::Graphics
