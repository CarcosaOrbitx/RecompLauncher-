#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/frameCensus.h"
#include "common/profiler.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string_view>
#include <xxhash.h>

namespace Libs::Graphics {
namespace {

namespace IR = ShaderRecompiler::IR;

constexpr uint64_t MinTableBytes        = 64ull * 1024ull;
constexpr uint32_t LargeTableIdleFrames = 32;
constexpr uint32_t ElementMask          = (1u << IR::ImageHeapKindShift) - 1u;

// KYTY_HEAP_HOT_PAGES=1: a table page the game writes again in HotAfter refreshes no more than HotGap frames apart
// stops being watched. Watching it cost a page protection on this thread and a fault in the game for every
// rewrite. A hot page is compared with the copy kept here once per submission (the game finishes a table before
// it submits the commands that read it, and the command processor announces every submission and every register
// wait it passes); after HotCalm comparisons without a change it is watched again.
constexpr uint8_t  HotAfter = 4;
constexpr uint32_t HotGap   = 2;
constexpr uint8_t  HotCalm  = 200;
// Changed ranges closer than this are rescanned as one; a view keeps at most ChangedLimit of them.
constexpr size_t ChangedJoin  = 256;
constexpr size_t ChangedLimit = 64;

bool HotPages() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_HEAP_HOT_PAGES");
		return value != nullptr && std::string_view(value) == "1";
	}();
	return on;
}

struct HeapCensus {
	uint64_t refreshes = 0, watch_calls = 0, watched = 0, promoted = 0, demoted = 0, compared = 0, changed = 0,
	         read_runs = 0, read_bytes = 0, changed_bytes = 0, span_bytes = 0, probes = 0;
};
HeapCensus g_heap;

template <typename Pred, typename Fn>
void ForEachRun(size_t begin, size_t end, Pred&& pred, Fn&& fn) {
	while (begin < end) {
		if (!pred(begin)) {
			++begin;
			continue;
		}
		auto run = begin + 1u;
		while (run < end && pred(run)) ++run;
		fn(begin, run);
		begin = run;
	}
}

void Widen(size_t& begin, size_t& end, size_t first, size_t last) {
	const bool empty = begin == end;
	begin            = empty ? first : std::min(begin, first);
	end              = empty ? last : std::max(end, last);
}

uint64_t Probes(uint64_t size, uint64_t first, uint64_t step) {
	return size >= first + 4u ? (size - first - 4u) / step + 1u : 0u;
}

uint64_t Hash(const IR::DescriptorValue& value) {
	return XXH3_64bits(value.dwords.data(), sizeof(value.dwords));
}

std::unique_ptr<Buffer> SlotBuffer(RenderContext& context, uint64_t size) {
	return std::make_unique<Buffer>(
	    context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
	    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer |
	        vk::BufferUsageFlagBits::eShaderDeviceAddress,
	    std::bit_ceil(size + 4u));
}

std::pair<uint64_t, uint64_t> PageRange(uint64_t base, uint64_t size, size_t begin, size_t end) {
	const auto origin = Common::AlignDown(base, TRACKER_PAGE_SIZE);
	return {std::max(base, origin + begin * TRACKER_PAGE_SIZE),
	        std::min(base + size, origin + end * TRACKER_PAGE_SIZE)};
}

}

size_t ImageHeap::KeyHash::operator()(const Key& key) const noexcept {
	return XXH3_64bits_withSeed(key.value.dwords.data(), sizeof(key.value.dwords), key.profile);
}

ImageHeap::ImageHeap(RenderContext& context, PageManager& page_manager)
    : m_context(context), m_page_manager(page_manager) {
	auto& graphics = context.GetGraphics();
	vk::PhysicalDeviceVulkan12Properties limits {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &limits;
	graphics.physical_device.getProperties2(&properties);
	EXIT_NOT_IMPLEMENTED(std::min({limits.maxDescriptorSetUpdateAfterBindSampledImages,
	                               limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
	                               limits.maxPerStageUpdateAfterBindResources}) <
	                     IR::ImageHeapCapacity);

	m_layout = CreateLayout(graphics.device);
	const vk::DescriptorPoolSize pool_size {vk::DescriptorType::eSampledImage,
	                                        IR::ImageHeapCapacity};
	vk::DescriptorPoolCreateInfo pool_info {};
	pool_info.flags         = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind;
	pool_info.maxSets       = 1;
	pool_info.poolSizeCount = 1;
	pool_info.pPoolSizes    = &pool_size;
	EXIT_IF(graphics.device.createDescriptorPool(&pool_info, nullptr, &m_pool) !=
	        vk::Result::eSuccess);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_layout;
	EXIT_IF(graphics.device.allocateDescriptorSets(&allocate, &m_set) != vk::Result::eSuccess);
	graphics.image_heap_layout = m_layout;
	m_elements.emplace_back();
	m_writes.push_back({0u, {nullptr, nullptr, vk::ImageLayout::eShaderReadOnlyOptimal}});
	WriteDescriptors();
}

vk::DescriptorSetLayout ImageHeap::CreateLayout(vk::Device device) {
	const vk::DescriptorBindingFlags binding_flags =
	    vk::DescriptorBindingFlagBits::ePartiallyBound |
	    vk::DescriptorBindingFlagBits::eUpdateAfterBind |
	    vk::DescriptorBindingFlagBits::eUpdateUnusedWhilePending;
	vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_info {};
	flags_info.bindingCount  = 1;
	flags_info.pBindingFlags = &binding_flags;
	const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eSampledImage,
	                                              IR::ImageHeapCapacity,
	                                              vk::ShaderStageFlagBits::eAll, nullptr};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.pNext        = &flags_info;
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool;
	layout_info.bindingCount = 1;
	layout_info.pBindings    = &binding;
	vk::DescriptorSetLayout layout = nullptr;
	EXIT_IF(device.createDescriptorSetLayout(&layout_info, nullptr, &layout) != vk::Result::eSuccess);
	return layout;
}

ImageHeap::~ImageHeap() {
	for (const auto& memory: m_memories) Unwatch(*memory);
	auto& graphics             = m_context.GetGraphics();
	graphics.image_heap_layout = nullptr;
	graphics.device.destroyDescriptorPool(m_pool, nullptr);
	graphics.device.destroyDescriptorSetLayout(m_layout, nullptr);
}

bool ImageHeap::Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) {
	KYTY_PROFILER_FUNCTION();
	const auto size = request.size & ~uint64_t {3};
	if (request.count == 0u || request.step == 0u ||
	    ((request.base | request.first | request.step) & 3u) != 0u) {
		return false;
	}
	auto memory = std::ranges::find_if(
	    m_memories, [&](const auto& candidate) { return candidate->base == request.base; });
	if (memory == m_memories.end() || ((*memory)->size != size && (*memory)->draw != m_draw)) {
		if (!m_context.IsMapped(request.base, size)) return false;
		if (memory == m_memories.end()) {
			memory = std::ranges::find_if(m_memories, [&](const auto& candidate) {
				return candidate->size == size && candidate->idle != 0u &&
				       candidate->draw <= m_suspend_draw && candidate->dead.empty();
			});
		}
		if (memory == m_memories.end()) {
			std::scoped_lock lock {m_mutex};
			memory = m_memories.insert(m_memories.end(), std::make_unique<Memory>());
		}
		Resize(**memory, request.base, size);
	}
	if ((*memory)->draw != m_draw) {
		if (!Refresh(**memory)) return false;
		(*memory)->draw = m_draw;
	}
	const auto profile = Profile(request.table ? *request.root : IR::ImageHeapResource(*request.root, 0u),
	                             request.table);
	auto&      views  = (*memory)->views;
	const auto bytes  = (*memory)->size;
	const auto probes = Probes(size, request.first, request.step);
	const auto limit  = request.count < probes ? request.count : UINT64_MAX;
	const auto first = limit == UINT64_MAX ? request.first % request.step : request.first;
	auto       view  = std::ranges::find_if(views, [&](const auto& candidate) {
		return candidate->step == request.step && candidate->first == first &&
		       candidate->limit == limit && candidate->profile == profile;
	});
	if (view == views.end()) {
		const auto count   = std::min(limit, Probes(bytes, first, request.step));
		auto       created = std::make_unique<View>(View {.memory  = **memory,
		                                                  .step    = request.step,
		                                                  .first   = first,
		                                                  .count   = count,
		                                                  .limit   = limit,
		                                                  .profile = profile});
		created->slots.resize(bytes / 4u + 1u);
		created->buffer = SlotBuffer(m_context, bytes);
		UpdateProbes(*created, 0u, bytes);
		created->dirty_begin = 0;
		created->dirty_end   = created->slots.size();
		view = views.insert(views.end(), std::move(created));
	} else if (!(*view)->overflowed) {
		UpdateProbes(**view, (*view)->changed_begin, (*view)->changed_end);
		(*view)->changed_begin = (*view)->changed_end = 0;
		for (const auto& [begin, end]: (*view)->changed) {
			if ((*view)->overflowed) break;
			UpdateProbes(**view, begin, end);
		}
		(*view)->changed.clear();
	}
	if ((*view)->overflowed) {
		auto& full = **view;
		if (!full.released) {
			full.released = true;
			for (size_t slot = 0; slot < full.slots.size(); ++slot) Assign(full, slot, 0u);
		}
		return false;
	}
	if (std::ranges::find(m_active, view->get()) == m_active.end()) m_active.push_back(view->get());
	const auto& selected = **view;
	result = {.slots      = selected.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(selected.slots.size() - 1u),
	          .kinds      = selected.kinds};
	return true;
}

uint32_t ImageHeap::Profile(const IR::ImageResource& root, bool table) {
	for (uint32_t profile = 0; profile < m_profiles.size(); ++profile) {
		if (m_table_profiles[profile] == table && m_profiles[profile] == root) return profile;
	}
	m_profiles.push_back(root);
	m_table_profiles.push_back(table);
	return static_cast<uint32_t>(m_profiles.size() - 1u);
}

bool ImageHeap::AcquireList(const IR::ImageHeapList& list, IR::ImageHeapView& result) {
	KYTY_PROFILER_FUNCTION();
	if (list.root == nullptr) {
		return false;
	}
	const auto profile = Profile(IR::ImageHeapResource(*list.root, 0u), false);
	auto memory = std::ranges::find_if(m_list_memories, [&](const auto& candidate) {
		return candidate->views.front()->profile == profile;
	});
	if (memory == m_list_memories.end()) {
		auto created = std::make_unique<Memory>();
		created->views.push_back(
		    std::make_unique<View>(View {.memory = *created, .profile = profile}));
		memory = m_list_memories.insert(m_list_memories.end(), std::move(created));
	}
	auto& view = *(*memory)->views.front();
	auto& held = m_lists[{list.owner, list.resource}];
	held.view  = &view;
	m_scratch.clear();
	m_scratch.reserve(list.values.size());
	for (auto value: list.values) {
		const auto kind = IR::ImageHeapKind(m_profiles[profile], value);
		m_scratch.push_back(kind == 0u ? 0u : Intern(view, kind, {.value = value, .profile = profile}));
	}
	const auto slots = list.values.size() + 2u;
	for (auto slot = slots - 1u; slot < held.slots.size(); ++slot) Assign(held, slot, 0u);
	const auto previous = held.slots.size();
	held.slots.resize(slots, 0u);
	if (previous < slots) Widen(held.dirty_begin, held.dirty_end, previous, slots);
	held.dirty_end   = std::min(held.dirty_end, slots);
	held.dirty_begin = std::min(held.dirty_begin, held.dirty_end);
	for (size_t value = 0; value < m_scratch.size(); ++value) Assign(held, value + 1u, m_scratch[value]);
	if (held.buffer == nullptr || slots * sizeof(uint32_t) > held.buffer->Size()) {
		if (held.buffer != nullptr && m_context.GetCommandScheduler().Active()) {
			m_context.GetCommandScheduler().DeferOperation([buffer = std::move(held.buffer)] {});
		}
		held.buffer = SlotBuffer(m_context, (slots - 1u) * sizeof(uint32_t));
		Widen(held.dirty_begin, held.dirty_end, 0u, slots);
	}
	if (std::ranges::find(m_active_lists, &held) == m_active_lists.end()) {
		m_active_lists.push_back(&held);
	}
	result = {.slots      = held.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(slots - 1u),
	          .kinds      = view.kinds};
	return true;
}

bool ImageHeap::Refresh(Memory& memory) {
	const bool gpu_dirty = m_context.GetBufferCache().HasGpuDirtyBytes(memory.base, memory.size);
	const auto pages     = memory.dirty_pages.size();
	m_runs.clear();
	if (HotPages()) {
		const auto epoch = m_context.GetTextureCache().SubmissionEpoch();
		const bool poll  = memory.hot_pages != 0u && memory.hot_epoch != epoch;
		if (poll) memory.hot_epoch = epoch;
		std::scoped_lock lock {m_mutex};
		size_t           watch_begin = 0;
		size_t           watch_end   = 0;
		const auto       flush       = [&] {
			if (watch_begin == watch_end) return;
			Watch<true>(memory, watch_begin, watch_end);
			++g_heap.watch_calls;
			g_heap.watched += watch_end - watch_begin;
			watch_begin = watch_end = 0;
		};
		for (size_t page = 0; page < pages; ++page) {
			auto& state = memory.dirty_pages[page];
			bool  read  = false;
			bool  watch = false;
			if (state == 1u) {
				const bool soon     = memory.seen[page] != 0u && m_frame - memory.seen[page] <= HotGap;
				memory.streak[page] = soon ? static_cast<uint8_t>(std::min(memory.streak[page] + 1, 255)) : 1u;
				memory.seen[page]   = m_frame;
				read                = true;
				if (memory.streak[page] >= HotAfter) {
					state             = 2u;
					memory.calm[page] = 0u;
					++memory.hot_pages;
					++g_heap.promoted;
				} else {
					state = 0u;
					watch = true;
				}
			} else if (state == 2u && poll) {
				// The second view of guest memory is never protected: no fault and no copy.
				const auto [address, end] = PageRange(memory.base, memory.size, page, page + 1u);
				const auto* bytes = LibKernel::Memory::FindBackingPointer(address, end - address);
				++g_heap.compared;
				if (bytes != nullptr &&
				    std::memcmp(bytes, memory.words.data() + (address - memory.base) / 4u, end - address) == 0) {
					if (++memory.calm[page] >= HotCalm) {
						// Watched before it is read below, as on the ordinary path.
						state               = 0u;
						memory.streak[page] = 0u;
						--memory.hot_pages;
						++g_heap.demoted;
						watch = true;
						read  = true;
					}
				} else {
					memory.calm[page] = 0u;
					read              = true;
					++g_heap.changed;
				}
			}
			if (watch) {
				if (watch_begin == watch_end) watch_begin = page;
				watch_end = page + 1u;
			} else {
				flush();
			}
			if (read) {
				if (!m_runs.empty() && m_runs.back().second == page) m_runs.back().second = page + 1u;
				else m_runs.emplace_back(page, page + 1u);
			}
		}
		flush();
	} else {
		std::scoped_lock lock {m_mutex};
		ForEachRun(
		    0, pages, [&](size_t page) { return memory.dirty_pages[page] != 0u; },
		    [&](size_t begin, size_t end) {
			    std::fill(memory.dirty_pages.begin() + begin, memory.dirty_pages.begin() + end,
			              uint8_t {0});
			    Watch<true>(memory, begin, end);
			    ++g_heap.watch_calls;
			    g_heap.watched += end - begin;
			    m_runs.emplace_back(begin, end);
		    });
	}
	if (Common::FrameCensus::Enabled() && (++g_heap.refreshes & 1023u) == 0u) {
		std::fprintf(stderr,
		             "[heap-pages] 1024 refreshes: %" PRIu64 " watch calls for %" PRIu64 " pages, %" PRIu64
		             " pages made hot, %" PRIu64 " watched again, %" PRIu64 " hot pages compared, %" PRIu64
		             " of them changed; %" PRIu64 " runs read, %" PRIu64 " bytes, %" PRIu64
		             " between first and last changed word; probes rescanned %" PRIu64 " over %" PRIu64
		             " bytes of span\n",
		             g_heap.watch_calls, g_heap.watched, g_heap.promoted, g_heap.demoted, g_heap.compared,
		             g_heap.changed, g_heap.read_runs, g_heap.read_bytes, g_heap.changed_bytes, g_heap.probes,
		             g_heap.span_bytes);
		g_heap = {};
	}
	if (gpu_dirty) m_runs.assign(1u, {0u, pages});
	for (size_t run = 0; run < m_runs.size(); ++run) {
		const auto [address, end] = PageRange(memory.base, memory.size, m_runs[run].first,
		                                      m_runs[run].second);
		m_scratch.resize((end - address) / 4u);
		++g_heap.read_runs;
		g_heap.read_bytes += end - address;
		if (!LibKernel::Memory::TryReadBufferBacking(address, m_scratch.data(), end - address)) {
			memory.hot_epoch = UINT64_MAX;
			std::scoped_lock lock {m_mutex};
			for (; run < m_runs.size(); ++run) {
				MarkDirty(memory, m_runs[run].first, m_runs[run].second);
			}
			return false;
		}
		const auto words = std::span(memory.words).subspan((address - memory.base) / 4u,
		                                                   m_scratch.size());
		size_t     first = 0;
		size_t     last  = words.size();
		while (first < last && words[first] == m_scratch[first]) ++first;
		while (first < last && words[last - 1u] == m_scratch[last - 1u]) --last;
		if (first == last) continue;
		g_heap.changed_bytes += (last - first) * 4u;
		std::copy(m_scratch.begin() + first, m_scratch.begin() + last, words.begin() + first);
		const auto offset = address - memory.base;
		const auto lo     = offset + first * 4u;
		const auto hi     = offset + last * 4u;
		for (auto& view: memory.views) {
			if (!HotPages()) {
				Widen(view->changed_begin, view->changed_end, lo, hi);
				continue;
			}
			// Rescanning a probe whose words did not change changes nothing, so the ranges may be kept apart.
			// Runs arrive in address order within a refresh; a view that is not acquired collects several
			// refreshes, and its list is folded into one span once it grows long.
			auto& changed = view->changed;
			if (!changed.empty() && changed.back().second + ChangedJoin >= lo && changed.back().first <= lo) {
				changed.back().second = std::max(changed.back().second, hi);
			} else if (changed.size() < ChangedLimit) {
				changed.emplace_back(lo, hi);
			} else {
				auto& span = changed.front();
				for (const auto& [from, to]: changed) {
					span.first  = std::min(span.first, from);
					span.second = std::max(span.second, to);
				}
				span.first  = std::min(span.first, lo);
				span.second = std::max(span.second, hi);
				changed.resize(1u);
			}
		}
	}
	return true;
}

void ImageHeap::MarkDirty(Memory& memory, size_t begin, size_t end) {
	ForEachRun(
	    begin, end, [&](size_t page) { return memory.dirty_pages[page] == 0u; },
	    [&](size_t first, size_t last) {
		    std::fill(memory.dirty_pages.begin() + first, memory.dirty_pages.begin() + last,
		              uint8_t {1});
		    Watch<false>(memory, first, last);
	    });
}

template <bool track>
void ImageHeap::Watch(const Memory& memory, size_t begin, size_t end) {
	const auto [address, limit] = PageRange(memory.base, memory.size, begin, end);
	m_page_manager.UpdatePageWatchers<track>(address, limit - address);
}

void ImageHeap::Unwatch(const Memory& memory) {
	ForEachRun(
	    0, memory.dirty_pages.size(), [&](size_t page) { return memory.dirty_pages[page] == 0u; },
	    [&](size_t begin, size_t end) { Watch<false>(memory, begin, end); });
}

bool ImageHeap::InvalidateMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_mutex};
	bool             watched = false;
	for (auto& memory: m_memories) {
		const auto origin = Common::AlignDown(memory->base, TRACKER_PAGE_SIZE);
		const auto begin  = std::max(address, origin);
		const auto end    = std::min(address + size,
		                             origin + memory->dirty_pages.size() * TRACKER_PAGE_SIZE);
		if (begin >= end) continue;
		watched = true;
		MarkDirty(*memory, (begin - origin) / TRACKER_PAGE_SIZE,
		          (end - 1u - origin) / TRACKER_PAGE_SIZE + 1u);
	}
	return watched;
}

void ImageHeap::UpdateProbes(View& view, uint64_t begin, uint64_t end) {
	static const bool fast = [] {
		const char* value = std::getenv("KYTY_FAST_IMAGE_HEAP_PROBES");
		return value && std::string_view(value) == "1";
	}();
	if (fast) ScanProbes<true>(view, begin, end);
	else ScanProbes<false>(view, begin, end);
}

template<bool Fast>
void ImageHeap::ScanProbes(View& view, uint64_t begin, uint64_t end) {
	const uint64_t bytes = m_profiles[view.profile].r128 ? 16u : 32u;
	auto probe = begin < view.first + bytes ? 0u : (begin - view.first - bytes) / view.step + 1u;
	g_heap.span_bytes += end - begin;
	for (; !view.overflowed && probe < view.count && view.first + probe * view.step < end; ++probe) {
		++g_heap.probes;
		const auto offset = static_cast<uint32_t>((view.first + probe * view.step) / 4u);
		if constexpr (Fast) {
			const auto type_word = size_t{offset} + 3u;
			// Both classifiers reject a missing or non-image type word. An empty
			// slot then has no reference to release or buried descriptor to revisit.
			if (view.slots[offset] == 0 && view.memory.dead.empty() &&
			    (type_word >= view.memory.words.size() || !IR::HasImageDescriptorType(view.memory.words[type_word]))) continue;
		}
		UpdateProbe<Fast>(view, offset);
	}
}

template<bool Fast>
void ImageHeap::UpdateProbe(View& view, uint32_t offset) {
	const auto& profile = m_profiles[view.profile];
	const auto& words   = view.memory.words;
	Key         key {.value = {.dword_count = 8u}, .profile = view.profile};
	const size_t remaining = words.size() - offset;
	if (Fast && !profile.r128 && remaining >= key.value.dwords.size()) {
		std::copy_n(words.begin() + offset, key.value.dwords.size(), key.value.dwords.begin());
	} else {
		std::copy_n(words.begin() + offset, std::min<size_t>(profile.r128 ? 4u : 8u, remaining),
		            key.value.dwords.begin());
	}
	if (const auto existing = view.slots[offset] & ElementMask;
	    existing != 0u && m_elements[existing].state == State::Live &&
	    m_elements[existing].key == key) {
		return;
	}
	auto& dead = view.memory.dead;
	if (const auto found = dead.find(offset); found != dead.end()) {
		if (found->second == Hash(key.value)) {
			Assign(view, offset, 0u);
			return;
		}
		dead.erase(found);
	}
	const auto kind = m_table_profiles[view.profile] ? IR::ImageTableHeapKind(profile, key.value)
	                                                 : IR::ImageHeapKind(profile, key.value);
	Assign(view, offset, kind == 0u ? 0u : Intern(view, kind, key));
}

void ImageHeap::Assign(View& view, size_t slot, uint32_t entry) {
	const auto previous = std::exchange(view.slots[slot], entry);
	Release(previous);
	if (previous != entry) Widen(view.dirty_begin, view.dirty_end, slot, slot + 1u);
}

void ImageHeap::Assign(List& list, size_t slot, uint32_t entry) {
	const auto previous = std::exchange(list.slots[slot], entry);
	Release(previous);
	if (previous != entry) Widen(list.dirty_begin, list.dirty_end, slot, slot + 1u);
}

void ImageHeap::Upload(CommandBuffer& buffer, const std::vector<uint32_t>& slots, Buffer& device,
                       size_t& dirty_begin, size_t& dirty_end) {
	if (dirty_begin == dirty_end) return;
	const auto words  = std::span(slots).subspan(dirty_begin, dirty_end - dirty_begin);
	auto&      stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = stream.Copy(words.data(), words.size_bytes(), sizeof(uint32_t));
	device.CopyFrom(buffer, stream, offset, dirty_begin * sizeof(uint32_t), words.size_bytes());
	dirty_begin = dirty_end = 0;
}

uint32_t ImageHeap::Intern(View& view, uint32_t kind, const Key& key) {
	const bool table           = m_table_profiles[view.profile];
	auto [found, inserted] = m_index.try_emplace(key, 0u);
	if (inserted) {
		const auto index = Allocate(table);
		if (index == 0u) {
			m_index.erase(found);
			view.overflowed = true;
			return 0u;
		}
		found->second = index;
		auto& element = m_elements[found->second];
		element.key   = key;
		element.kind  = kind;
		m_pending.push_back(found->second);
	}
	const auto arm = static_cast<uint32_t>(std::ranges::find(view.kind_keys, kind) -
	                                       view.kind_keys.begin());
	if (arm == view.kind_keys.size()) {
		view.kind_keys.push_back(kind);
		view.kinds.push_back(key.value);
	} else if (table && !IR::ImageTableHeapExemplar(m_profiles[view.profile], view.kinds[arm]) &&
	           IR::ImageTableHeapExemplar(m_profiles[view.profile], key.value)) {
		view.kinds[arm] = key.value;
	}
	++m_elements[found->second].refs;
	return arm << IR::ImageHeapKindShift | found->second;
}

void ImageHeap::Release(uint32_t entry) {
	const auto index = entry & ElementMask;
	if (index == 0u || --m_elements[index].refs != 0u) return;
	auto& element = m_elements[index];
	Mark(index, State::Stale);
	auto& textures = m_context.GetTextureCache();
	if (auto* image = textures.m_slot_images.try_get(element.image);
	    image != nullptr && image->serial == element.serial) {
		image->heap_refs.fetch_sub(1u, std::memory_order_relaxed);
		image->tick_accessed_last = textures.m_gc_tick;
	}
	m_released.push_back(index);
}

void ImageHeap::Retire() {
	if (m_released.empty()) return;
	const auto released = [&](uint32_t index) { return m_elements[index].refs == 0u; };
	std::erase_if(m_held, released);
	std::erase_if(m_dcc, released);
	std::erase_if(m_asleep, released);
	const auto tick = m_context.GetCommandScheduler().CurrentTick();
	for (const auto index: m_released) m_retired.emplace_back(tick, index);
	m_released.clear();
}

void ImageHeap::Mark(uint32_t index, State state) {
	auto& element = m_elements[index];
	element.state = state;
	if (const auto found = m_index.find(element.key);
	    found != m_index.end() && found->second == index) {
		m_index.erase(found);
	}
}

template <typename Fn>
bool ImageHeap::ForEachChanged(Fn&& fn) {
	bool found = false;
	for (uint32_t index = 1; !m_changes.empty() && index < m_elements.size(); ++index) {
		const auto& element = m_elements[index];
		if (element.refs != 0u && element.image &&
		    std::ranges::binary_search(m_changes, element.serial, {}, &Image::HeapChange::serial)) {
			fn(index);
			found = true;
		}
	}
	return found;
}

void ImageHeap::Repoint() {
	for (const auto& memory: m_memories) {
		for (const auto& view: memory->views) {
			for (uint64_t probe = 0; probe < view->count; ++probe) {
				const auto  slot    = (view->first + probe * view->step) / 4u;
				const auto& element = m_elements[view->slots[slot] & ElementMask];
				if (element.state == State::Buried) {
					memory->dead[slot] = Hash(element.key.value);
					Assign(*view, slot, 0u);
				} else if (element.state == State::Stale) {
					const auto key = element.key;
					Assign(*view, slot, Intern(*view, element.kind, key));
				}
			}
		}
	}
	for (auto& [owner, list]: m_lists) {
		for (size_t slot = 1; slot + 1u < list.slots.size(); ++slot) {
			const auto& element = m_elements[list.slots[slot] & ElementMask];
			if (element.state == State::Buried) {
				Assign(list, slot, 0u);
			} else if (element.state == State::Stale) {
				const auto key  = element.key;
				const auto kind = element.kind;
				Assign(list, slot, Intern(*list.view, kind, key));
			}
		}
	}
}

void ImageHeap::TakeChanges() {
	m_changes.clear();
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::swap(m_changes, Image::heap_changes);
	}
	std::ranges::sort(m_changes, {}, &Image::HeapChange::serial);
	const auto [first, last] = std::ranges::unique(m_changes, {}, &Image::HeapChange::serial);
	m_changes.erase(first, last);
}

ImageId ImageHeap::CurrentImage(const Image::HeapChange& change) {
	auto&            textures = m_context.GetTextureCache();
	std::scoped_lock lock {textures.m_lock};
	ImageId          current;
	textures.ForEachImageWithAddress(change.data.address, [&](ImageId id, const Image& image) {
		if (image.serial == change.serial && !image.depth_id) current = id;
	});
	return current;
}

uint32_t ImageHeap::Allocate(bool may_fail) {
	auto& scheduler = m_context.GetCommandScheduler();
	while (!m_retired.empty() && scheduler.IsFree(m_retired.front().first)) {
		m_free.push_back(m_retired.front().second);
		m_retired.pop_front();
	}
	if (m_free.empty()) {
		if (m_elements.size() == IR::ImageHeapCapacity) {
			if (may_fail) return 0u;
			EXIT("image heaps exceed %u resident images\n", IR::ImageHeapCapacity);
		}
		m_elements.emplace_back();
		return static_cast<uint32_t>(m_elements.size() - 1u);
	}
	const auto index = m_free.back();
	m_free.pop_back();
	m_elements[index] = {};
	return index;
}

void ImageHeap::Resize(Memory& memory, uint64_t base, uint64_t size) {
	{
		std::scoped_lock lock {m_mutex};
		Unwatch(memory);
		memory.base = base;
		memory.size = size;
		memory.dirty_pages.assign((Common::AlignUp(base + size, TRACKER_PAGE_SIZE) -
		                           Common::AlignDown(base, TRACKER_PAGE_SIZE)) /
		                              TRACKER_PAGE_SIZE,
		                          uint8_t {1});
		memory.streak.assign(memory.dirty_pages.size(), uint8_t {0});
		memory.calm.assign(memory.dirty_pages.size(), uint8_t {0});
		memory.seen.assign(memory.dirty_pages.size(), 0u);
		memory.hot_pages = 0;
		memory.hot_epoch = UINT64_MAX;
	}
	memory.words.resize(size / 4u);
	std::erase_if(memory.dead, [&](const auto& word) { return word.first >= size / 4u; });
	auto& scheduler = m_context.GetCommandScheduler();
	for (auto& view: memory.views) {
		const auto count = std::min(view->limit, Probes(size, view->first, view->step));
		for (auto probe = count; probe < view->count; ++probe) {
			Assign(*view, (view->first + probe * view->step) / 4u, 0u);
		}
		view->count       = count;
		const auto slots  = view->slots.size();
		view->slots.resize(size / 4u + 1u);
		view->dirty_end   = std::min(view->dirty_end, view->slots.size());
		view->dirty_begin = std::min(view->dirty_begin, view->dirty_end);
		if (view->slots.size() * sizeof(uint32_t) > view->buffer->Size()) {
			if (scheduler.Active()) {
				scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
			}
			view->buffer = SlotBuffer(m_context, size);
			Widen(view->dirty_begin, view->dirty_end, 0u, view->slots.size());
		} else if (slots < view->slots.size()) {
			Widen(view->dirty_begin, view->dirty_end, slots, view->slots.size());
		}
	}
}

void ImageHeap::Rebind(RenderExecutor& executor) {
	KYTY_PROFILER_FUNCTION();
	auto& textures = m_context.GetTextureCache();
	TakeChanges();
	std::erase_if(m_changes, [&](const Image::HeapChange& change) {
		const auto id = CurrentImage(change);
		if (id) {
			textures.UpdateImage(id, TextureCache::RefreshSite::ImageHeap);
			const auto& image = textures.m_slot_images[id];
			if (const auto stencil = textures.FindStencilPlane(image, image.info.stencil)) {
				textures.UpdateImage(stencil, TextureCache::RefreshSite::ImageHeap);
			}
			m_away.emplace_back(change.serial, id);
		}
		return static_cast<bool>(id);
	});
	bool stale = ForEachChanged([&](uint32_t index) { Mark(index, State::Stale); });
	const auto resolve = [&](const Element& element) {
		const auto& profile = m_profiles[element.key.profile];
		if (m_table_profiles[element.key.profile]) {
			return executor.ResolveTexture(IR::ImageTableHeapResource(profile, element.key.value),
			                               element.key.value, true);
		}
		return executor.ResolveTexture(IR::ImageHeapResource(profile, element.kind), element.key.value);
	};
	const auto retry = [&](uint32_t index) {
		const auto& element = m_elements[index];
		if (element.state != State::Live) return true;
		const auto binding = resolve(element);
		if (binding.image_id == element.image &&
		    (!element.image || textures.m_slot_images[element.image].serial == element.serial)) {
			return !element.image && binding.desc.info.data.Empty();
		}
		Mark(index, State::Stale);
		stale = true;
		return true;
	};
	std::erase_if(m_dcc, retry);
	if (const auto serial = Image::serials.load(std::memory_order_relaxed);
	    m_held_serial != serial) {
		m_held_serial = serial;
		std::erase_if(m_held, retry);
	}
	if (stale) Repoint();
	Wake();
	for (const auto index: m_pending) {
		if (m_elements[index].refs == 0u) continue;
		auto binding = resolve(m_elements[index]);
		if (binding.image_id) {
			auto& image   = textures.GetImage(binding.image_id);
			auto& element = m_elements[index];
			image.heap_refs.fetch_add(1u, std::memory_order_relaxed);
			element.image      = binding.image_id;
			element.serial     = image.serial;
			binding.layout     = image.ReadLayout();
			binding.image_view = textures.FindTexture(binding.image_id, binding.desc);
			if (binding.desc.info.metadata.kind == ImageMetadataKind::Dcc) m_dcc.push_back(index);
			m_away.emplace_back(image.serial, binding.image_id);
		} else if (!binding.desc.info.data.Empty()) {
			m_held.push_back(index);
		}
		m_writes.push_back({index, {nullptr, binding.image_view,
		                             binding.image_view ? binding.layout : vk::ImageLayout::eGeneral}});
	}
	m_pending.clear();
	WriteDescriptors();
}

// What has to match for a sleeping entry to get an image back: the same size, layers, levels and format.
static uint64_t ImageShape(const ImageInfo& info) {
	uint64_t shape = 0xcbf29ce484222325ull;
	for (const uint64_t part: {uint64_t {info.extent.width}, uint64_t {info.extent.height}, uint64_t {info.extent.depth},
	                           uint64_t {info.resources.levels}, uint64_t {info.resources.layers},
	                           static_cast<uint64_t>(info.guest_format)}) {
		shape = (shape ^ part) * 0x100000001b3ull;
	}
	return shape;
}

void ImageHeap::Sleep(const std::vector<ImageId>& images) {
	auto&        textures = m_context.GetTextureCache();
	const size_t before   = m_asleep.size();
	for (uint32_t index = 1; index < m_elements.size(); ++index) {
		auto& element = m_elements[index];
		if (element.refs == 0u || element.state != State::Live || !element.image ||
		    std::ranges::find(images, element.image) == images.end()) {
			continue;
		}
		auto* image = textures.m_slot_images.try_get(element.image);
		if (image == nullptr || image->serial != element.serial) continue;
		image->heap_refs.fetch_sub(1u, std::memory_order_relaxed);
		element.asleep       = true;
		element.wake_address = image->info.data.address;
		element.wake_size    = image->info.data.size;
		element.wake_shape   = ImageShape(image->info);
		element.image        = {};
		element.serial       = 0;
		m_asleep.push_back(index);
		m_writes.push_back({index, {nullptr, nullptr, vk::ImageLayout::eGeneral}});
	}
	if (m_asleep.size() == before) return;
	m_slept += m_asleep.size() - before;
	const auto asleep = [&](uint32_t index) { return m_elements[index].asleep; };
	std::erase_if(m_dcc, asleep);
	std::erase_if(m_held, asleep);
	WriteDescriptors();
}

void ImageHeap::Wake() {
	if (m_asleep.empty()) return;
	const auto serial = Image::serials.load(std::memory_order_relaxed);
	if (serial == m_asleep_serial) return;
	m_asleep_serial           = serial;
	auto&            textures = m_context.GetTextureCache();
	std::scoped_lock lock {textures.m_lock};
	std::erase_if(m_asleep, [&](uint32_t index) {
		auto& element = m_elements[index];
		bool  back    = false;
		textures.ForEachImageWithAddress(element.wake_address, [&](ImageId, const Image& image) {
			back = back || ImageShape(image.info) == element.wake_shape;
		});
		if (back) {
			element.asleep = false;
			m_pending.push_back(index);
			m_woken++;
		}
		return back;
	});
}

void ImageHeap::WriteDescriptors() {
	if (m_writes.empty()) return;
	std::vector<vk::WriteDescriptorSet> writes(m_writes.size());
	for (size_t write = 0; write < m_writes.size(); ++write) {
		writes[write].dstSet          = m_set;
		writes[write].dstArrayElement = m_writes[write].first;
		writes[write].descriptorCount = 1;
		writes[write].descriptorType  = vk::DescriptorType::eSampledImage;
		writes[write].pImageInfo      = &m_writes[write].second;
	}
	m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(writes.size()),
	                                                    writes.data(), 0, nullptr);
	m_writes.clear();
}

void ImageHeap::Commit(CommandBuffer& buffer, vk::PipelineBindPoint bind_point,
                       vk::PipelineLayout layout) {
	KYTY_PROFILER_FUNCTION();
	for (auto* list: m_active_lists) {
		Upload(buffer, list->slots, *list->buffer, list->dirty_begin, list->dirty_end);
	}
	m_active_lists.clear();
	for (auto* view: m_active) {
		if (view->dirty_begin == view->dirty_end) continue;
		const auto slots  = std::span(view->slots).subspan(view->dirty_begin,
		                                                   view->dirty_end - view->dirty_begin);
		auto&      stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		const auto offset = stream.Copy(slots.data(), slots.size_bytes(), sizeof(uint32_t));
		view->buffer->CopyFrom(buffer, stream, offset, view->dirty_begin * sizeof(uint32_t),
		                       slots.size_bytes());
		view->dirty_begin = view->dirty_end = 0;
	}
	m_active.clear();
	Retire();
	{
		std::scoped_lock lock {Image::heap_mutex};
		m_changes.assign(Image::heap_changes.begin(), Image::heap_changes.end());
	}
	std::ranges::sort(m_changes, {}, &Image::HeapChange::serial);
	std::erase_if(m_changes, [&](const Image::HeapChange& change) {
		const auto id = CurrentImage(change);
		if (id) m_away.emplace_back(change.serial, id);
		return static_cast<bool>(id);
	});
	ForEachChanged([&](uint32_t index) {
		m_away.emplace_back(m_elements[index].serial, m_elements[index].image);
	});
	std::ranges::sort(m_away);
	m_away.erase(std::ranges::unique(m_away).begin(), m_away.end());
	auto& textures = m_context.GetTextureCache();
	std::erase_if(m_away, [&](const std::pair<uint64_t, ImageId>& away) {
		auto* image = textures.m_slot_images.try_get(away.second);
		if (image == nullptr || image->serial != away.first ||
		    image->heap_refs.load(std::memory_order_relaxed) == 0u) {
			return true;
		}
		if (image->binding.is_target || image->binding.shader_write ||
		    image->binding.force_general) {
			return false;
		}
		image->Transit(image->ReadLayout(), vk::AccessFlagBits2::eShaderRead, std::nullopt,
		               buffer.Handle());
		return true;
	});
	buffer.Handle().bindDescriptorSets(bind_point, layout, IR::ImageHeapSet, 1, &m_set, 0,
	                                   nullptr);
}

void ImageHeap::UnmapMemory(uint64_t address, uint64_t size) {
	TakeChanges();
	const auto other = [&](const Image::HeapChange& change) {
		return !ImageRangeOverlaps(change.data, {address, size});
	};
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::ranges::copy_if(m_changes, std::back_inserter(Image::heap_changes), other);
	}
	std::erase_if(m_changes, other);
	std::scoped_lock lock {m_mutex};
	std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		if (address >= memory->base + memory->size || memory->base >= address + size) {
			return false;
		}
		Drop(*memory);
		return true;
	});
	bool buried = false;
	// Sleeping entries hold no image, so the change list does not reach them: unmapped memory ends them here, and the
	// next use of the same descriptor resolves it anew.
	std::erase_if(m_asleep, [&](uint32_t index) {
		auto& element = m_elements[index];
		if (element.wake_address >= address + size || address >= element.wake_address + element.wake_size) return false;
		element.asleep = false;
		Mark(index, State::Buried);
		buried = true;
		return true;
	});
	if (ForEachChanged([&](uint32_t index) { Mark(index, State::Buried); }) || buried) Repoint();
}

void ImageHeap::RunGarbageCollector() {
	std::scoped_lock lock {m_mutex};
	++m_frame;
	if ((m_frame & 511u) == 0u && m_slept != m_slept_logged) {
		m_slept_logged = m_slept;
		std::fprintf(stderr, "[stale-targets] heap entries put to sleep %llu, woken %llu, asleep now %zu\n",
		             static_cast<unsigned long long>(m_slept), static_cast<unsigned long long>(m_woken), m_asleep.size());
	}
	std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		memory->idle = memory->draw > m_suspend_draw ? 0u : memory->idle + 1u;
		if (memory->idle < (memory->size < MinTableBytes ? 1u : LargeTableIdleFrames)) {
			return false;
		}
		Drop(*memory);
		return true;
	});
	m_suspend_draw = m_draw;
}

void ImageHeap::Drop(Memory& memory) {
	auto& scheduler = m_context.GetCommandScheduler();
	Unwatch(memory);
	for (auto& view: memory.views) {
		std::erase(m_active, view.get());
		for (uint64_t probe = 0; probe < view->count; ++probe) {
			Release(view->slots[(view->first + probe * view->step) / 4u]);
		}
		if (scheduler.Active()) {
			scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
		}
	}
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
