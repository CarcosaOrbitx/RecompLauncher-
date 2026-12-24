#include "graphics/host_gpu/renderer/cache/tableSourceDiag.h"

#include "common/frameCensus.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"
#if defined(ANYPS5_KYTY)
#include "prx/libkernel/DirectMemory/DirectMemory.hpp"
#endif
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <mutex>
#include <vk_mem_alloc.h>

namespace Libs::Graphics::TableSource {
namespace {
constexpr unsigned Frames = 120, MaxSamples = 32;
constexpr uint64_t FlagShader = 0xc5d1ad4c1b4f1362ull;
struct Event {
	Write kind;
	uint64_t address, size, detail, shader, sequence;
	uint32_t slot, pc;
	bool write_data;
	uint64_t context_sequence, context_shader;
};
std::mutex mutex;
std::array<Event, 8192> events;
uint64_t next = 0;
struct Packet {
	uint64_t sequence, address, count;
	std::array<uint32_t, 64> words;
};
std::array<Packet, 256> packets;
uint64_t next_packet = 0;

// All accesses below, other than the write ring, belong to the serialized renderer execution thread.
struct Sample {
	uint64_t hash, sequence, root, registration, before;
	uint32_t queue;
	bool input_seen, output_seen;
};
thread_local Sample current;
thread_local Load* load;
thread_local std::array<Sample, MaxSamples> producers;
thread_local unsigned np, nc, oracle_mask, returned_mask;
thread_local bool finished;
thread_local uint64_t first_frame;
constexpr uint64_t RootMask = 0x0000fffffffffffcull;

// Dispatches are serialized on the renderer. Keep only host registers, descriptor snapshots
// and values from completed read callbacks. Never retain a guest pointer for dereferencing.
struct BuilderView {
	uint32_t slot, pc;
	std::array<uint32_t, 4> words;
	uint64_t bytes;
	bool written;
	bool native_owner;
};
struct Builder {
	uint64_t seq, frame, root, shader, code, mapping, observed_ns;
	uint32_t queue, count;
	std::array<uint32_t, 16> regs;
	std::array<uint32_t, 3> local_size;
	std::array<uint32_t, 3> groups;
	std::array<uint32_t, 3> thread_limits;
	bool direct, guarded, thread_dimensions;
	const char* name;
	const char* path;
	std::array<BuilderView, 12> views;
	unsigned view_count;
	std::array<uint32_t, 56> control;
	uint64_t control_mask, changed_mask;
};
constexpr unsigned MaxBuilders = 128, MaxAttempts = 512;
std::array<Builder, MaxBuilders> builders;
uint64_t next_builder, ownership_frame;
unsigned attempts, ordinary, indirect_threads, covered, captured;
unsigned device_attempts, device_started, device_prepared;
bool ownership_started, ownership_done;
thread_local Builder* builder;
void BoundAuditEntry(RenderContext& context);
void BoundAuditEnd(RenderContext& context, const Builder& b);
thread_local bool in_resolver;
thread_local uint64_t resolver_begin_ns, resolver_end_ns;
thread_local uint64_t loop_before, loop_delta;
thread_local bool timed_resolver;
struct ObservedWord {
	uint32_t value = 0;
	uint64_t tick = 0;
	uint64_t span = 0, bytes = 0, observed_ns = 0;
	const char* path = nullptr;
	bool changed = false;
	void Set(uint32_t v, uint64_t t, const char* p, uint64_t begin, uint64_t count) {
		changed |= path && value != v;
		value = v;
		tick = t;
		path = p;
		span = begin;
		bytes = count;
		observed_ns = Common::FrameCensus::Now();
	}
};
thread_local std::array<ObservedWord, 2> copied, returned_words;
constexpr uint64_t Base(uint32_t lo, uint32_t hi) {
	return uint64_t{lo} | (uint64_t{hi & 0xffffu} << 32);
}
constexpr bool Inside(uint64_t address, uint64_t base, uint64_t size) {
	return address && base && address >= base && address - base < size;
}
static_assert(Inside(0x100, 0x100, 8) && !Inside(0x108, 0x100, 8));

void BuilderViewAt(unsigned slot, unsigned pc, const uint32_t* words, uint64_t bytes, bool written) {
	if (!builder || builder->view_count == builder->views.size()) return;
	auto& v = builder->views[builder->view_count++];
	v.slot = slot;
	v.pc = pc;
	std::copy_n(words, 4, v.words.begin());
	v.bytes = bytes;
	v.written = written;
}

bool BeginOwnership(RenderContext& context, const HW::ComputeShaderInfo& cs, uint32_t queue, uint64_t frame) {
	if (ownership_done) return false;
	if (!ownership_started) {
		// A cold boot can pass the requested frame before it reaches the level. Start
		// the bounded writer audit on a fresh producer chain once its consumer is live.
		if (BoundAuditEnabled()) {
			static bool saw_consumer = false;
			const auto hash = ShaderHashAt(cs.cs_regs.data_addr);
			if (hash == Consumer) saw_consumer = true;
			if (!saw_consumer || hash != FlagShader) return false;
		}
		ownership_started = true;
		ownership_frame = frame;
		tracking.store(true, std::memory_order_relaxed);
		std::fprintf(stderr, "[980b-owner] begin frame=%" PRIu64 " max_frames=%u max_samples=%u max_attempts=%u history=%u t_ns=%" PRIu64 "\n",
		             frame, Frames, MaxSamples, MaxAttempts, MaxBuilders, Common::FrameCensus::Now());
	}
	if (frame - ownership_frame >= Frames || captured >= MaxSamples || attempts >= MaxAttempts) {
		PhysicalJournal::Close("abandoned");
		ownership_done = true;
		tracking.store(false, std::memory_order_relaxed);
		std::fprintf(stderr, "[980b-owner] end frame=%" PRIu64 " attempts=%u ordinary=%u indirect_threads=%u high_covered=%u samples=%u t_ns=%" PRIu64 "\n",
		             frame, attempts, ordinary, indirect_threads, covered, captured, Common::FrameCensus::Now());
		if (device_attempts) std::fprintf(stderr, "[980b-device] end attempts=%u early_copies=%u prepared=%u\n",
		                                  device_attempts, device_started, device_prepared);
		return false;
	}
	const auto code = cs.cs_regs.data_addr;
	const auto hash = ShaderHashAt(code); // registered host map only
	const auto count = std::min<unsigned>(cs.cs_regs.user_sgpr, 16);
	const auto* regs = cs.cs_user_sgpr.value;
	const auto root = count >= 2 ? Base(regs[0], regs[1]) & RootMask : 0;
	current = {hash, operation, root, 0, 0, queue};
	if (PhysicalJournal::Enabled()) {
		PhysicalJournal::context = {operation, queue, hash};
		if (hash == FlagShader) PhysicalJournal::Open();
	}
	if (hash == Consumer) {
		++attempts;
		copied = {};
		returned_words = {};
	} else {
		builder = &builders[next_builder++ % builders.size()];
		*builder = {};
		builder->seq = operation;
		builder->observed_ns = Common::FrameCensus::Now();
		builder->frame = frame;
		builder->queue = queue;
		builder->root = root;
		builder->shader = hash;
		builder->code = code;
		builder->mapping = context.MappingEpoch();
		builder->count = count;
		builder->local_size = {cs.cs_regs.num_thread_x, cs.cs_regs.num_thread_y, cs.cs_regs.num_thread_z};
		std::copy_n(regs, count, builder->regs.begin());
		builder->name = ShaderRegisteredName(code); // interned for process lifetime
	}
	return true;
}

constexpr bool Covers(uint64_t base, uint64_t bytes, uint64_t word) {
	return word >= base && word - base <= bytes && bytes - (word - base) >= 4;
}
constexpr bool Touches(uint64_t base, uint64_t bytes, uint64_t word) {
	return bytes && (word >= base ? word - base < bytes : base - word < 4);
}
static_assert(Covers(0x20c, 8, 0x210) && !Covers(0x20c, 7, 0x210));
static_assert(!Touches(0x214, 16, 0x210) && !Touches(0x20c, 4, 0x210));
static_assert(Touches(0x213, 1, 0x210) && !Covers(0x213, 1, 0x210));

// The instruction at +0x14 is buffer_load_dword v12, off, s[4:7], 0.
// The descriptor has whole-shader write access too. The load selects dword zero.
constexpr bool IsNBinding(uint64_t shader, uint32_t slot, uint32_t pc, uint64_t base, uint64_t bound_bytes) {
	return shader == Producer && slot == 0 && pc == 0x14 && base != 0 && bound_bytes >= sizeof(uint32_t);
}
static_assert(IsNBinding(Producer, 0, 0x14, 0x30ecd10000, 320));
static_assert(!IsNBinding(Producer, 1, 0x14, 0x30ecd10000, 320));
static_assert(!IsNBinding(Producer, 0, 0x100, 0x30ecd10000, 320));
static_assert(!IsNBinding(Consumer, 0, 0x14, 0x30ecd10000, 320));
static_assert(!IsNBinding(Producer, 0, 0x14, 0x30ecd10000, 3));

const char* Name(Write kind) {
	switch (kind) {
		case Write::Binding: return "cache-binding";
		case Write::DeviceAddress: return "device-address-range";
		case Write::HostNotice: return "host-notification";
		case Write::CpuInvalidation: return "cpu-invalidation";
		case Write::Fill: return "fill";
		case Write::Copy: return "copy";
		case Write::ShaderBinding: return "shader-writable-binding";
		case Write::BufferWrite: return "buffer-write-before-coalescing";
		case Write::Upload: return "upload-range";
	}
	return "unknown";
}

// Inspect only retained events before the requested boundary. A partial overwrite or an
// uncertain overlapping binding prevents calling an earlier concrete operation the latest writer.
void History(const char* role, uint64_t word, uint64_t before, uint64_t since = 0) {
	std::lock_guard lock(mutex);
	const uint64_t oldest = next - std::min<uint64_t>(next, events.size());
	const uint64_t stop = std::max(oldest, since);
	unsigned shown = 0;
	for (auto i = before; i > stop; --i) {
		const auto& e = events[(i - 1) % events.size()];
		if (!Touches(e.address, e.size, word)) continue;
		const bool full = Covers(e.address, e.size, word);
		const bool exact = !shown && full && (e.kind == Write::Fill || e.kind == Write::Copy);
		std::fprintf(stderr, "[table-source] history seq=%" PRIu64 " role=%s word=%#" PRIx64
		             " back=%u kind=%s write_data_site=%u event=%" PRIu64 " context_seq=%" PRIu64 " shader=%016" PRIx64
		             " slot=%u first_use_pc=%#x range=%#" PRIx64 "+%" PRIu64 " detail=%#" PRIx64
		             " full=%u last_recorded_writer=%s last_writer=unknown\n",
		             current.sequence, role, word, shown, Name(e.kind), unsigned(e.write_data), i, e.sequence, e.shader, e.slot, e.pc,
		             e.address, e.size, e.detail, unsigned(full), exact ? Name(e.kind) : "unknown");
		if (++shown == 4 || exact) return;
	}
	if (shown) return;
	std::fprintf(stderr, "[table-source] history seq=%" PRIu64 " role=%s word=%#" PRIx64
	             " latest=none retained_from=%" PRIu64 " truncated=%u last_writer=unknown\n",
	             current.sequence, role, word, oldest, unsigned(oldest > since));
}

uint64_t Boundary() {
	std::lock_guard lock(mutex);
	return next;
}
void PacketForInput(uint64_t word) {
	std::lock_guard lock(mutex);
	const Packet* found = nullptr;
	for (uint64_t back = 1; back <= std::min<uint64_t>(packets.size(), next_packet); ++back) {
		const auto& p = packets[(next_packet - back) % packets.size()];
		if (p.sequence && p.sequence < current.sequence && Touches(p.address, p.count * 4, word) &&
		    (!found || p.sequence > found->sequence)) found = &p;
	}
	if (found && Covers(found->address, found->count * 4, word) &&
	    (word - found->address) % 4 == 0 && (word - found->address) / 4 < found->words.size()) {
		std::fprintf(stderr, "[table-source] recorded-packet seq=%" PRIu64 " packet_seq=%" PRIu64
		             " destination=%#" PRIx64 " dwords=%" PRIu64 " n_address=%#" PRIx64
		             " literal=%#x completion=unknown\n", current.sequence, found->sequence, found->address,
		             found->count, word, found->words[(word - found->address) / 4]);
	} else {
		std::fprintf(stderr, "[table-source] recorded-packet seq=%" PRIu64 " literal=unknown\n", current.sequence);
	}
}
unsigned StartFrame() {
	static const unsigned frame = [] {
		const char* value = std::getenv("KYTY_TABLE_SOURCE_FRAME");
		return value ? static_cast<unsigned>(std::strtoul(value, nullptr, 10)) : 0u;
	}();
	return frame;
}
} // namespace

void WriteRange(Write kind, uint64_t address, uint64_t size, uint64_t detail,
                uint64_t shader, uint32_t slot, uint32_t pc) {
	if ((OwnershipEnabled() && !BoundAuditEnabled()) || !size || !address) return;
	std::lock_guard lock(mutex);
	// Elided callbacks do not pass BeginOperation. Only compute binding records carry a proven sequence.
	const auto sequence = kind == Write::ShaderBinding ? operation : 0;
	const bool write_data = kind == Write::HostNotice && std::strcmp(Common::FrameCensus::t_site, "write data") == 0;
	events[next++ % events.size()] = {kind, address, size, detail, shader, sequence, slot, pc, write_data,
	                                 current.sequence, current.hash};
}

void RecordedPacket(uint64_t sequence, uint64_t address, const uint32_t* host_words, size_t count) {
	if (OwnershipEnabled()) return;
	std::lock_guard lock(mutex);
	auto& packet = packets[next_packet++ % packets.size()];
	packet.sequence = sequence;
	packet.address = address;
	packet.count = count;
	std::copy_n(host_words, std::min(count, packet.words.size()), packet.words.begin());
}

void Dispatch::Begin(RenderContext& context, const HW::ComputeShaderInfo& cs, uint32_t queue) {
	if (finished) return;
	const auto frame = context.FrameNumber();
	if (frame < StartFrame()) return;
	if (OwnershipEnabled()) {
		target = BeginOwnership(context, cs, queue, frame);
		if (target && BoundAuditEnabled()) {
			bound_context = &context;
			BoundAuditEntry(context);
		}
		return;
	}
	const bool active = tracking.load(std::memory_order_relaxed);
	if (active && (frame - first_frame >= Frames || nc >= MaxSamples || np >= 4 * MaxSamples)) {
		tracking.store(false, std::memory_order_relaxed);
		std::fprintf(stderr, "[table-source] end frame=%" PRIu64 " producers=%u consumers=%u\n", frame, np, nc);
		finished = true;
		return;
	}
	const auto hash = ShaderHashAt(cs.cs_regs.data_addr);
	if (!active) {
		if (hash != Producer) return;
		first_frame = frame;
		tracking.store(true, std::memory_order_relaxed);
		std::fprintf(stderr, "[table-source] begin frame=%" PRIu64 " frames=%u max_consumers=%u\n", frame, Frames, MaxSamples);
	}
	if (hash != Producer && hash != Consumer) return;
	target = true;
	const auto* sgpr = cs.cs_user_sgpr.value;
	const auto root = cs.cs_regs.user_sgpr >= 2 ? (uint64_t{sgpr[0]} | uint64_t{sgpr[1]} << 32) & RootMask : 0;
	auto& cache = context.GetBufferCache();
	current = {hash, operation, root, cache.RegionRegistrationEpoch(root + 0x7c), Boundary(), queue};
	std::fprintf(stderr, "[table-source] dispatch seq=%" PRIu64 " shader=%016" PRIx64 " queue=%u frame=%" PRIu64
	             " tick=%" PRIu64 " root=%#" PRIx64 " sgpr_count=%u s0=%08x s1=%08x reg_epoch=%" PRIu64 "\n",
	             operation, hash, queue, frame, context.GetCommandScheduler().CurrentTick(), root,
	             cs.cs_regs.user_sgpr, cs.cs_regs.user_sgpr >= 1 ? sgpr[0] : 0, cs.cs_regs.user_sgpr >= 2 ? sgpr[1] : 0, current.registration);
	if (hash == Producer) return;
	++nc;
	oracle_mask = returned_mask = 0;
	const Sample* prior = nullptr;
	for (unsigned back = 1; root && back <= std::min<unsigned>(np, producers.size()); ++back) {
		const auto& candidate = producers[(np - back) % producers.size()];
		if (candidate.root == root) { prior = &candidate; break; }
	}
	std::fprintf(stderr, "[table-source] join seq=%" PRIu64 " producer_seq=%" PRIu64 " producer_queue=%u"
	             " reg_epoch_same=%u producer_output_bound=%u last_writer=unknown\n",
	             operation, prior ? prior->sequence : 0, prior ? prior->queue : UINT32_MAX,
	             unsigned(prior && prior->registration == current.registration), unsigned(prior && prior->output_seen));
	if (root && prior) {
		History("pair-low-since-producer", root + 0x7c, current.before, prior->before);
		History("pair-high-since-producer", root + 0x80, current.before, prior->before);
	}
}

bool RecordingProducer() { return current.hash == Producer; }

void DirectLaunch(uint32_t x, uint32_t y, uint32_t z, bool guarded, const uint32_t* thread_limits) {
	if (!builder) return;
	builder->groups = {x, y, z};
	builder->direct = true;
	builder->guarded = guarded;
	builder->thread_dimensions = thread_limits != nullptr;
	if (thread_limits) std::copy_n(thread_limits, 3, builder->thread_limits.begin());
}

void OwnershipResolver(bool entering) {
	if (current.hash != Consumer) return;
	in_resolver = entering;
	if (entering) resolver_begin_ns = Common::FrameCensus::Now();
	else resolver_end_ns = Common::FrameCensus::Now();
#if defined(ANYPS5_KYTY) && defined(_WIN32)
	const auto* waits = ExecutorSemaphoreWaits::current;
	timed_resolver = waits != nullptr;
	if (entering) loop_before = waits ? waits->loop_count : 0;
	else loop_delta = waits ? waits->loop_count - loop_before : 0;
#endif
}

void BuilderBindings(BufferCache& cache, const PreparedBindings& bindings, const char* path) {
	if (!builder || builder->shader != bindings.runtime->module->info.shader_hash) return;
	builder->path = path;
	const auto& meta = bindings.runtime->module->info.info.buffers;
	const auto& values = bindings.runtime->resources->buffers;
	const bool audit = BoundAuditEnabled();
	for (size_t i = 0; i < meta.size(); ++i) {
		const auto slot = meta[i].descriptor_index;
		if (slot >= bindings.buffer_sources.size()) continue;
		const auto& src = bindings.buffer_sources[slot];
		if (audit && (meta[i].written || meta[i].atomic))
			WriteRange(Write::ShaderBinding, src.address, src.size, 0, builder->shader, slot, meta[i].first_use_pc);
		if (builder->view_count == builder->views.size() || i >= values.size() || values[i].dword_count < 4) continue;
		BuilderViewAt(slot, meta[i].first_use_pc, values[i].dwords.data(), src.size, meta[i].written);
		if (!audit) continue;
		auto& v = builder->views[builder->view_count - 1];
		const auto field = size_t{bindings.runtime->module->info.bindings.memory_offset_dword} + slot / 4;
		if (!src.size || slot >= bindings.buffers.size() || field >= bindings.shader_data.size()) continue;
		const auto* owner = cache.GetBufferIfLive(cache.RegisteredBuffer(src.address, src.size));
		const auto& view = bindings.buffers[slot];
		const uint64_t prefix = (bindings.shader_data[field] >> ((slot % 4) * 8)) & 255u;
		v.native_owner = owner && !owner->IsHostMemory() && view.buffer == owner->Handle() &&
		                 src.address == Base(v.words[0], v.words[1]) && view.range >= prefix &&
		                 src.size <= view.range - prefix && owner->Offset(src.address) >= prefix &&
		                 view.offset == owner->Offset(src.address) - prefix;
	}
}

namespace {
// The scan writes the producer's INPUT, which need not intersect either scratch
// buffer or the consumer root. Inspect the retained host records separately from
// the nearest-eight scratch history. These joins describe bindings, not stores.
struct ScanChain {
	const Builder *producer{}, *scan{}, *ticket_reset{}, *output_reset{}, *flags{};
};
const BuilderView* BoundAt(const Builder* b, unsigned slot, unsigned pc) {
	if (b) for (unsigned i = 0; i < b->view_count; ++i) {
		const auto& v = b->views[i];
		if (v.slot == slot && v.pc == pc) return &v;
	}
	return nullptr;
}
ScanChain FindScanChain() {
	constexpr uint64_t Scan = 0x67cfb95cae967b09ull, Flags = 0xc5d1ad4c1b4f1362ull;
	ScanChain chain;
	uint64_t before = current.sequence;
	for (uint64_t back = 1; back <= std::min<uint64_t>(next_builder, builders.size()); ++back) {
		const auto& b = builders[(next_builder - back) % builders.size()];
		if (b.queue != current.queue || !b.seq || b.seq >= before) continue;
		if (!chain.producer && b.shader == Producer && b.root == current.root) chain.producer = &b;
		else if (chain.producer && !chain.scan && b.shader == Scan) chain.scan = &b;
		else if (chain.scan && !chain.ticket_reset && b.shader == 0xa88928de76907399ull) chain.ticket_reset = &b;
		else if (chain.scan && !chain.output_reset && b.shader == 0xf470291b599736f7ull) chain.output_reset = &b;
		else if (chain.scan && b.shader == Flags && b.root == current.root) { chain.flags = &b; break; }
		else continue;
		before = b.seq;
	}
	return chain;
}
void ScanBindings() {
	const auto [producer, scan, ticket_reset, output_reset, flags] = FindScanChain();
	const auto* first = BoundAt(producer, 0, 0x14);
	const auto* flag = BoundAt(flags, 2, 0x438);
	const uint64_t n_address = first ? Base(first->words[0], first->words[1]) : 0;
	const uint64_t flag_address = flag ? Base(flag->words[0], flag->words[1]) : 0;
	std::fprintf(stderr, "[980b-owner] scan seq=%" PRIu64 " queue=%u root=%#" PRIx64 " producer_seq=%" PRIu64
	             " n_input=%#" PRIx64 " scan_seq=%" PRIu64 " flag_seq=%" PRIu64 " flag_base=%#" PRIx64
	             " flag_bytes=%" PRIu64 " last_writer=unknown\n", current.sequence, current.queue, current.root,
	             producer ? producer->seq : uint64_t{0}, n_address, scan ? scan->seq : uint64_t{0},
	             flags ? flags->seq : uint64_t{0}, flag_address, flag ? flag->bytes : uint64_t{0});
	if (!scan || scan->count < 15) return;
	const auto& s = scan->regs;
	const uint64_t input = Base(s[4], s[5]), output = Base(s[10], s[11]);
	// f470 writes zero at index zero; a889 writes zero through slot 0 from global X zero.
	// Report actual recorded bindings and launches even when they disagree with the scan.
	const auto launch = [&](const char* role, const Builder* b, const BuilderView* view, uint64_t expected) {
		const auto base = view ? Base(view->words[0], view->words[1]) : uint64_t{0};
		std::fprintf(stderr, "[980b-owner] scan-launch seq=%" PRIu64 " role=%s prev_seq=%" PRIu64
		             " direct=%u guarded=%u groups=%u,%u,%u units=%s limits=%u,%u,%u base=%#" PRIx64
		             " bytes=%" PRIu64 " target_match=%u\n",
		             current.sequence, role, b ? b->seq : uint64_t{0}, unsigned(b && b->direct), unsigned(b && b->guarded),
		             b ? b->groups[0] : 0, b ? b->groups[1] : 0, b ? b->groups[2] : 0,
		             !b || !b->direct ? "unknown" : b->thread_dimensions ? "threads" : "groups",
		             b ? b->thread_limits[0] : 0, b ? b->thread_limits[1] : 0, b ? b->thread_limits[2] : 0,
		             base, view ? view->bytes : uint64_t{0}, unsigned(view && expected && base == expected && view->written && view->bytes >= 4));
	};
	launch("flags", flags, flag, input);
	launch("output-reset", output_reset, BoundAt(output_reset, 0, 0x34), output);
	launch("ticket-reset", ticket_reset, BoundAt(ticket_reset, 0, 0x1c), Base(s[0], s[1]));
	launch("scan", scan, BoundAt(scan, 3, 0x5a8), n_address);
	launch("pair", producer, BoundAt(producer, 1, 0x100), current.root);
	std::fprintf(stderr, "[980b-owner] scan-regs seq=%" PRIu64 " scan_seq=%" PRIu64 " scan_frame=%" PRIu64
	             " scan_t_ns=%" PRIu64 " scan_mapping=%" PRIu64 " ticket_words=%08x,%08x,%08x,%08x"
	             " input_words=%08x,%08x,%08x,%08x prefix=%#" PRIx64 " output=%#" PRIx64
	             " s12=%u s13=%u s14=%u local_size=%u,%u,%u output_matches_input=%u input_matches_flag=%u\n",
	             current.sequence, scan->seq, scan->frame, scan->observed_ns, scan->mapping,
	             s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], Base(s[8], s[9]), output,
	             s[12], s[13], s[14], scan->local_size[0], scan->local_size[1], scan->local_size[2],
	             unsigned(n_address && output == n_address && first->bytes >= 4),
	             unsigned(flag_address && input == flag_address && flag->written && flag->bytes == 4));
}

void PreviousBuilders(uint64_t scratch0, uint64_t scratch4) {
	unsigned shown = 0;
	for (uint64_t back = 1; back <= std::min<uint64_t>(next_builder, builders.size()); ++back) {
		const auto& b = builders[(next_builder - back) % builders.size()];
		const bool same_root = current.root && b.root == current.root;
		const bool morton = b.count >= 3 && b.name && std::strcmp(b.name, "psr_morton_capture_memory") == 0;
		const auto capture_base = morton ? Base(b.regs[0], b.regs[1]) : 0;
		const auto capture_size = morton ? b.regs[2] : 0;
		unsigned register_hits = 0, view_hits = 0;
		for (unsigned i = 0; i + 1 < b.count; ++i) {
			const auto candidate = Base(b.regs[i], b.regs[i + 1]);
			if (candidate && (candidate == scratch0 || candidate == scratch4 || candidate == current.root))
				register_hits |= 1u << i;
		}
		for (unsigned i = 0; i < b.view_count; ++i) {
			const auto& v = b.views[i];
			const auto base = Base(v.words[0], v.words[1]);
			if (Inside(scratch0, base, v.bytes) || Inside(scratch4, base, v.bytes) || Inside(current.root, base, v.bytes))
				view_hits |= 1u << i;
		}
		const bool covers_capture = Inside(scratch0, capture_base, capture_size) || Inside(scratch4, capture_base, capture_size);
		if (!same_root && !register_hits && !view_hits && !covers_capture) continue;
		std::fprintf(stderr, "[980b-owner] builder seq=%" PRIu64 " prev_seq=%" PRIu64 " prev_frame=%" PRIu64
		             " prev_queue=%u prev_root=%#" PRIx64 " shader=%016" PRIx64 " code=%#" PRIx64 " name=%s path=%s"
		             " mapping_epoch=%" PRIu64 " prev_t_ns=%" PRIu64 " root_match=%u reg_pair_hits=%#x view_hits=%#x morton_base=%#" PRIx64
		             " morton_bytes=%u regs=", current.sequence, b.seq, b.frame, b.queue, b.root, b.shader, b.code,
		             b.name ? b.name : "unknown", b.path ? b.path : "registers", b.mapping, b.observed_ns, unsigned(same_root),
		             register_hits, view_hits, capture_base, capture_size);
		for (unsigned i = 0; i < b.count; ++i) std::fprintf(stderr, "%s%08x", i ? "," : "", b.regs[i]);
		std::fputc('\n', stderr);
		if (b.control_mask) {
			std::fprintf(stderr, "[980b-owner] builder-control seq=%" PRIu64 " prev_seq=%" PRIu64 " root=%#" PRIx64
			             " changed_mask=%#" PRIx64 " byte_offset:value=", current.sequence, b.seq, b.root, b.changed_mask);
			for (unsigned i = 0; i < b.control.size(); ++i)
				if (b.control_mask & (uint64_t{1} << i)) std::fprintf(stderr, " %x:%08x", 4 * i, b.control[i]);
			std::fputc('\n', stderr);
		}
		for (unsigned i = 0; i < b.view_count; ++i) {
			const auto& v = b.views[i];
			std::fprintf(stderr, "[980b-owner] builder-view seq=%" PRIu64 " prev_seq=%" PRIu64 " index=%u slot=%u pc=%#x"
			             " words=%08x,%08x,%08x,%08x base=%#" PRIx64 " bound_bytes=%" PRIu64 " written=%u\n",
			             current.sequence, b.seq, i, v.slot, v.pc, v.words[0], v.words[1], v.words[2], v.words[3],
			             Base(v.words[0], v.words[1]), v.bytes, unsigned(v.written));
		}
		if (++shown == 8) break;
	}
	std::fprintf(stderr, "[980b-owner] history seq=%" PRIu64 " retained=%" PRIu64 " emitted=%u scratch_suballocation=unknown\n",
	             current.sequence, std::min<uint64_t>(next_builder, builders.size()), shown);
}

void Mapping(const RangeSet& mapped, const char* role, unsigned slot, uint64_t address) {
	uint64_t guest_begin = 0, guest_end = 0;
	mapped.ForEach([&](uint64_t begin, uint64_t end) {
		if (address >= begin && address < end) { guest_begin = begin; guest_end = end; }
	});
	// FindBackingPointer consults the page map. The pointer is an identity only.
	const auto* ptr = address ? LibKernel::Memory::FindBackingPointer(address, 1) : nullptr;
	uint64_t region = 0, bytes = 0;
#ifdef _WIN32
	MEMORY_BASIC_INFORMATION info {};
	if (ptr && VirtualQuery(ptr, &info, sizeof(info)) == sizeof(info) && info.State == MEM_COMMIT) {
		region = reinterpret_cast<uintptr_t>(info.BaseAddress);
		bytes = info.RegionSize;
	}
#endif
	int64_t direct = -1, alloc_begin = -1, alloc_end = -1;
	int type = -1;
	bool allocation = false;
#if defined(ANYPS5_KYTY)
	const void* aperture = nullptr;
	uint64_t guest_bytes = 0, view_bytes = 0;
	if (ptr && LibKernel::Memory::BackingViewRange(&aperture, &guest_bytes, &view_bytes)) {
		const auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(aperture);
		if (offset >= guest_bytes && offset < view_bytes) {
			direct = static_cast<int64_t>(offset - guest_bytes);
			allocation = DirectMemoryFind_nid_no_patch(direct, false, &alloc_begin, &alloc_end, &type) &&
			             alloc_begin <= direct && direct < alloc_end;
		}
	}
#endif
	std::fprintf(stderr, "[980b-owner] map seq=%" PRIu64 " role=%s slot=%u address=%#" PRIx64
	             " guest_mapped_begin=%#" PRIx64 " guest_mapped_end=%#" PRIx64 " backing=%p"
	             " host_region_begin=%#" PRIx64 " host_region_bytes=%" PRIu64 " direct_offset=%" PRId64
	             " direct_allocation=%s direct_begin=%" PRId64 " direct_end=%" PRId64 " direct_type=%d\n",
	             current.sequence, role, slot, address, guest_begin, guest_end, ptr, region, bytes, direct,
	             allocation ? "found" : "unknown", allocation ? alloc_begin : int64_t{-1},
	             allocation ? alloc_end : int64_t{-1}, allocation ? type : -1);
}

constexpr std::array<unsigned, 6> ConsumerPc {0x90, 0xe4, 0x130, 0x284, 0x32c, 0x538};
constexpr uint64_t ThreadModule = 1922106391723736177ull;
constexpr uint32_t ThreadModuleWords = 8057;
void Slot(RenderContext& context, const RangeSet& mapped, const PreparedBindings& bindings, unsigned i) {
	const auto& program = bindings.runtime->module->info;
	const auto& values = bindings.runtime->resources->buffers;
	if (i >= program.info.buffers.size() || i >= values.size() || values[i].dword_count < 4) {
		std::fprintf(stderr, "[980b-owner] slot seq=%" PRIu64 " index=%u status=missing-descriptor\n", current.sequence, i);
		return;
	}
	const auto& meta = program.info.buffers[i];
	const auto slot = meta.descriptor_index;
	const auto& w = values[i].dwords;
	const auto desc = DecodeNativeDescriptor<ShaderBufferResource>(values[i]);
	std::fprintf(stderr, "[980b-owner] slot seq=%" PRIu64 " index=%u slot=%u pc=%#x words=%08x,%08x,%08x,%08x"
	             " base=%#" PRIx64 " stride=%u bytes=%" PRIu64 " read=%u written=%u atomic=%u\n",
	             current.sequence, i, slot, meta.first_use_pc, w[0], w[1], w[2], w[3], desc.Base48(),
	             unsigned(desc.Stride()), desc.GetSize(), unsigned(meta.read), unsigned(meta.written), unsigned(meta.atomic));
	Mapping(mapped, "descriptor", i, desc.Base48());
	if (slot >= bindings.buffer_sources.size() || slot >= bindings.buffers.size()) {
		std::fprintf(stderr, "[980b-owner] view seq=%" PRIu64 " index=%u owner=unknown reason=missing-binding\n", current.sequence, i);
		return;
	}
	const auto& src = bindings.buffer_sources[slot];
	const auto& view = bindings.buffers[slot];
	auto& cache = context.GetBufferCache();
	const auto full_id = cache.RegisteredBuffer(src.address, src.size);
	const auto first_id = cache.RegisteredBuffer(desc.Base48(), 1);
	const auto* reg = cache.GetBufferIfLive(first_id);
	const auto& stream = cache.GetUtilityBuffer(MemoryUsage::Stream);
	const bool registered = reg && view.buffer && view.buffer == reg->Handle();
	const bool streamed = view.buffer && view.buffer == stream.Handle();
	const Buffer* physical = registered ? reg : streamed ? &stream : nullptr;
	const auto dword = size_t{program.bindings.memory_offset_dword} + slot / 4;
	const bool packed = dword < bindings.shader_data.size();
	const uint32_t prefix = packed ? (bindings.shader_data[dword] >> (8u * (slot % 4u))) & 255u : 0;
	const uint64_t logical = view.offset + prefix;
	const bool fits = view.buffer && packed && logical >= view.offset && view.range >= prefix &&
	                  src.size <= view.range - prefix && physical && logical <= physical->Size() &&
	                  src.size <= physical->Size() - logical;
	const bool translates = registered && full_id && full_id == first_id && fits && logical == reg->Offset(src.address);
	std::fprintf(stderr, "[980b-owner] view seq=%" PRIu64 " index=%u src_base=%#" PRIx64 " src_bytes=%" PRIu64
	             " prepared_id=%u first_id=%u full_id=%u reg_begin=%#" PRIx64 " reg_bytes=%" PRIu64 " reg_epoch=%" PRIu64
	             " vk=%#" PRIx64 " vk_offset=%" PRIu64 " vk_range=%" PRIu64 " prefix_known=%u prefix=%u"
	             " logical_offset=%" PRIu64 " owner=%s owner_bytes=%" PRIu64 " owner_bda=%#" PRIx64
	             " host_alias=%u fits=%u same_guest_translation=%u\n",
	             current.sequence, i, src.address, src.size, src.id.index, first_id.index, full_id.index,
	             reg ? reg->CpuAddress() : uint64_t{0}, reg ? reg->Size() : uint64_t{0}, cache.RegionRegistrationEpoch(desc.Base48()),
	             (uint64_t)(VkBuffer)view.buffer, uint64_t{view.offset}, uint64_t{view.range}, unsigned(packed), prefix,
	             logical, !view.buffer ? "null" : registered ? "registered" : streamed ? "stream" : "unknown",
	             physical ? physical->Size() : uint64_t{0}, physical ? uint64_t{physical->DeviceAddressOrZero()} : uint64_t{0},
	             unsigned(physical && physical->IsHostMemory()), unsigned(fits), unsigned(translates));
	if (meta.uniform_index < bindings.uniform_buffers.size()) {
		const auto& u = bindings.uniform_buffers[meta.uniform_index];
		std::fprintf(stderr, "[980b-owner] uniform seq=%" PRIu64 " index=%u vk=%#" PRIx64 " offset=%" PRIu64 " range=%" PRIu64 "\n",
		             current.sequence, i, (uint64_t)(VkBuffer)u.buffer, uint64_t{u.offset}, uint64_t{u.range});
	}
}
} // namespace

// Measured before ordinary materialization. The count pair is never read here.
// Each prefix describes one native owner. It has no guest allocation or write authority.
struct ResolverGate {
	struct Slot {
		ShaderBufferResource descriptor;
		vk::Buffer handle;
		uint64_t owner_offset = 0, mapped_bytes = 0, ready_bytes = 0;
		bool known = false;
		const char* stop = "control-unavailable";
		const char* ready_stop = "same-as-mapped";
	};
	std::array<Slot, 6> slots;
	uint64_t root, mapping, backing, registration;
	uint32_t max_low = 0, max_n = 0, max_sum = 0;
	bool domain_known = false, pair_resident = false;
	unsigned sample;
};

std::shared_ptr<ResolverGate> BeginResolverGate(RenderContext& context, const HW::ComputeShaderInfo& cs, uint32_t queue) {
	static unsigned samples = 0; // GPU executor, under the renderer mutex.
	if (samples >= MaxSamples || context.FrameNumber() < StartFrame() || ShaderHashAt(cs.cs_regs.data_addr) != Consumer)
		return {};
	auto gate = std::make_shared<ResolverGate>();
	auto& cache = context.GetBufferCache();
	auto& scheduler = context.GetCommandScheduler();
	const auto* regs = cs.cs_user_sgpr.value;
	gate->sample = ++samples;
	gate->root = cs.cs_regs.user_sgpr >= 2 ? Base(regs[0], regs[1]) & RootMask : 0;
	gate->mapping = context.MappingEpoch();
	gate->backing = LibKernel::Memory::BackingEpoch();
	gate->registration = cache.RegistrationEpoch();
	const bool root_valid = GuestRange{gate->root, 0xc0}.Valid();
	const bool worker_idle = !scheduler.HostCopies() || scheduler.HostCopies()->IsIdle();
	const auto pair = gate->root + 0x7c;
	gate->pair_resident = root_valid && worker_idle && cache.HasResidentDispatchRange(pair, 8) &&
	                      !cache.IsRegionCpuModified(pair, 8);
	std::fprintf(stderr, "[980b-gate] begin sample=%u frame=%" PRIu64 " queue=%u root=%#" PRIx64
	             " worker_idle=%u pair_resident=%u t_ns=%" PRIu64 "\n", gate->sample, context.FrameNumber(),
	             queue, gate->root, unsigned(worker_idle), unsigned(gate->pair_resident), Common::FrameCensus::Now());
	constexpr std::array<uint32_t, 6> offsets{0x58, 0x48, 0xb0, 0x60, 0x50, 0x18};
	constexpr std::array<uint32_t, 6> high{0x00400000, 0x00100000, 0, 0x00040000, 0x000c0000, 0x01000000};
	constexpr auto page = BufferCache::CACHING_PAGESIZE;
	for (unsigned i = 0; i < gate->slots.size(); ++i) {
		auto& slot = gate->slots[i];
		const uint64_t at = gate->root + offsets[i];
		const uint64_t bytes = i == 2 ? 16 : 8;
		if (!worker_idle) { slot.stop = "worker-busy"; continue; }
		if (!root_valid || !context.IsMapped(at, bytes) || !LibKernel::Memory::FindBackingPointer(at, bytes)) {
			slot.stop = "control-unmapped";
			continue;
		}
		if (scheduler.HasPendingGuestOperations(at, bytes) || context.GetTextureCache().HasPendingGuestReadback(at, bytes)) {
			slot.stop = "control-pending";
			continue;
		}
		if (!LibKernel::Memory::TryReadGpuCleanBacking(at, slot.descriptor.fields, bytes)) continue;
		slot.known = true;
		if (i != 2) {
			slot.descriptor.fields[1] |= high[i];
			slot.descriptor.fields[2] = i == 5 ? 1u : 0u; // Dynamic record counts filled only by the oracle below.
			slot.descriptor.fields[3] = i == 0 ? 0x10016204u : 0x16204u;
		}
		const auto base = slot.descriptor.Base48();
		const auto id = cache.RegisteredBuffer(base, 1);
		const auto* owner = cache.GetBufferIfLive(id);
		if (!owner || !owner->DeviceAddressOrZero() || owner->IsHostMemory()) {
			slot.stop = "no-device-owner";
			continue;
		}
		slot.handle = owner->Handle();
		slot.owner_offset = owner->Offset(base);
		const auto available = owner->Size() - slot.owner_offset;
		// Cap probe work only. An access beyond the inspected prefix has unknown coverage.
		slot.stop = "probe-budget";
		for (unsigned p = 0; p < 16 && slot.mapped_bytes < available; ++p) {
			const auto start = base + slot.mapped_bytes;
			const auto span = std::min(available - slot.mapped_bytes, page - start % page);
			if (!context.IsMapped(start, span) || !LibKernel::Memory::IsFullyMapped(start, span)) {
				slot.stop = "mapping-gap";
				break;
			}
			if (cache.RegisteredBuffer(start, span) != id) {
				slot.stop = "different-owner";
				break;
			}
			if (slot.ready_bytes == slot.mapped_bytes) {
				if (!cache.HasResidentDispatchRange(start, span)) slot.ready_stop = "residency-check";
				else if (cache.IsRegionCpuModified(start, span)) slot.ready_stop = "cpu-dirty";
				else slot.ready_bytes += span;
			}
			slot.mapped_bytes += span;
		}
		if (slot.mapped_bytes == available) slot.stop = "owner-end";
	}
	// Factor the six ready-prefix comparisons into three uint32 limits and the two fixed views.
	// These are physical capacity limits only. They are available before materialization for every L,n.
	const auto records = [&](unsigned i) {
		const auto& s = gate->slots[i];
		return static_cast<uint32_t>(s.ready_bytes / std::max<unsigned>(1, s.descriptor.Stride()));
	};
	gate->max_low = std::min(records(0), records(4));
	gate->max_n = records(1);
	gate->max_sum = records(3);
	gate->domain_known = std::all_of(gate->slots.begin(), gate->slots.end(), [](const auto& slot) { return slot.known; }) &&
	                     gate->slots[2].descriptor.GetSize() <= gate->slots[2].ready_bytes &&
	                     gate->slots[5].descriptor.GetSize() <= gate->slots[5].ready_bytes;
	std::fprintf(stderr, "[980b-gate] limits sample=%u fixed_and_known=%u max_L=%u max_n=%u max_u32_sum=%u t_ns=%" PRIu64 "\n",
	             gate->sample, unsigned(gate->domain_known), gate->max_low, gate->max_n, gate->max_sum, Common::FrameCensus::Now());
	return gate;
}

void FinishResolverGate(RenderContext& context, const ResolverGate& gate, const PreparedBindings* bindings,
                        bool guarded, bool pre_resolved) {
	bool layout = false;
	if (bindings) {
		const auto& module = *bindings->runtime->module;
		const auto& meta = module.info.info.buffers;
		const auto& values = bindings->runtime->resources->buffers;
		layout = module.info.shader_hash == Consumer && module.id == ThreadModule &&
		         module.spirv_words == ThreadModuleWords && meta.size() == gate.slots.size() && values.size() == meta.size();
		for (unsigned i = 0; layout && i < meta.size(); ++i)
			layout = meta[i].first_use_pc == ConsumerPc[i] && meta[i].descriptor_index == i && values[i].dword_count >= 4;
	}
	const bool epochs = gate.mapping == context.MappingEpoch() && gate.backing == LibKernel::Memory::BackingEpoch() &&
	                    gate.registration == context.GetBufferCache().RegistrationEpoch();
	unsigned word_mask = 0, mapped_mask = 0, ready_mask = 0, view_mask = 0;
	bool pair_known = false, within_limits = false;
	if (layout) {
		const auto& values = bindings->runtime->resources->buffers;
		const uint32_t low = values[0].dwords[2], n = values[1].dwords[2];
		const auto& flat = bindings->runtime->resources->flattened_srt;
		pair_known = Base(values[0].dwords[0], values[0].dwords[1]) && Base(values[1].dwords[0], values[1].dwords[1]) &&
		             (!bindings->flattened_srt_known || (flat.size() > 16 && flat[16] == n));
		within_limits = gate.domain_known && low <= gate.max_low && n <= gate.max_n && uint32_t(low + n) <= gate.max_sum;
		const auto first_dword = bindings->runtime->module->info.bindings.memory_offset_dword;
		for (unsigned i = 0; i < gate.slots.size(); ++i) {
			const auto& slot = gate.slots[i];
			auto desc = slot.descriptor;
			if (i == 0 || i == 4) desc.fields[2] = low;
			if (i == 1) desc.fields[2] = n;
			if (i == 3) desc.fields[2] = low + n; // The guest S_ADD_I32 wraps.
			const bool words = slot.known && std::equal(std::begin(desc.fields), std::end(desc.fields), values[i].dwords.begin());
			const auto actual = DecodeNativeDescriptor<ShaderBufferResource>(values[i]);
			const auto need = actual.GetSize();
			const unsigned bit = 1u << i;
			if (words) word_mask |= bit;
			if (words && need <= slot.mapped_bytes) mapped_mask |= bit;
			if (words && need <= slot.ready_bytes) ready_mask |= bit;
			const size_t dword = size_t{first_dword} + i / 4;
			if (words && i < bindings->buffers.size() && i < bindings->buffer_sources.size() && dword < bindings->shader_data.size()) {
				const auto& src = bindings->buffer_sources[i];
				const auto& view = bindings->buffers[i];
				const uint32_t prefix = (bindings->shader_data[dword] >> (8 * (i % 4))) & 255u;
				if (!need ? !view.buffer && !src.size :
				    slot.handle && view.buffer == slot.handle && src.address == actual.Base48() && src.size == need &&
				    view.offset <= slot.owner_offset && slot.owner_offset - view.offset == prefix &&
				    prefix <= view.range && need <= view.range - prefix) view_mask |= bit;
			}
			std::fprintf(stderr, "[980b-gate] slot sample=%u i=%u known=%u base=%#" PRIx64 " need=%" PRIu64
			             " mapped_prefix=%" PRIu64 " ready_prefix=%" PRIu64 " stop=%s ready_stop=%s\n",
			             gate.sample, i, unsigned(slot.known), actual.Base48(), need, slot.mapped_bytes, slot.ready_bytes,
			             slot.stop, slot.ready_stop);
		}
		std::fprintf(stderr, "[980b-gate] pair sample=%u L=%u n=%u\n", gate.sample, low, n);
	}
	const bool confirmed = pair_known && !guarded && !pre_resolved && epochs && gate.pair_resident &&
	                       within_limits && ready_mask == 0x3f && view_mask == 0x3f;
	std::fprintf(stderr, "[980b-gate] end sample=%u layout=%u pair_known=%u guarded=%u pre_resolved=%u epochs=%u words=%#x"
	             " mapped=%#x ready=%#x views=%#x within_limits=%u physical_match=%u t_ns=%" PRIu64 "\n",
	             gate.sample, unsigned(layout), unsigned(pair_known), unsigned(guarded), unsigned(pre_resolved), unsigned(epochs),
	             word_mask, mapped_mask, ready_mask, view_mask, unsigned(within_limits), unsigned(confirmed), Common::FrameCensus::Now());
}

// Private SSBO, never registered as guest memory. Early source and normal shader
// operand may be recorded on different ticks if the ordinary resolver waits.
struct DeviceCount {
	static constexpr uint64_t FlatBase = 256, FlatCapacity = 4096, CountOffset = 16 * sizeof(uint32_t);
	VmaAllocator allocator{};
	VmaAllocation allocation{};
	VkBuffer handle{};
	void* mapped{};
	uint64_t early_tick{}, sequence{};
	bool launch_chain{};
	~DeviceCount() {
		if (handle) vmaDestroyBuffer(allocator, handle, allocation);
	}
};

struct DeviceCountPass {
	vk::Device device;
	vk::Pipeline pipeline;
	~DeviceCountPass() {
		if (pipeline) device.destroyPipeline(pipeline, nullptr);
	}
};

namespace {
// runs/pace100/table-source/prepare_980b.comp with CHECK_LIVE_OPERAND, optimized
// for Vulkan 1.0. Its only table store restores the ordinary count on mismatch.
constexpr uint32_t CheckFlatSpirv[] = {
	0x07230203, 0x00010000, 0x0008000b, 0x00000024, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
	0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
	0x0005000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00060010, 0x00000002, 0x00000011,
	0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x00000006, 0x00000004, 0x00030047,
	0x00000004, 0x00000003, 0x00050048, 0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
	0x00000005, 0x00000021, 0x00000000, 0x00040047, 0x00000005, 0x00000022, 0x00000000, 0x00040047,
	0x00000006, 0x00000006, 0x00000004, 0x00030047, 0x00000007, 0x00000003, 0x00050048, 0x00000007,
	0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000008, 0x00000021, 0x00000001, 0x00040047,
	0x00000008, 0x00000022, 0x00000000, 0x00040047, 0x00000009, 0x0000000b, 0x00000019, 0x00020013,
	0x0000000a, 0x00030021, 0x0000000b, 0x0000000a, 0x00040015, 0x0000000c, 0x00000020, 0x00000000,
	0x0003001d, 0x00000003, 0x0000000c, 0x0003001e, 0x00000004, 0x00000003, 0x00040020, 0x0000000d,
	0x00000002, 0x00000004, 0x0004003b, 0x0000000d, 0x00000005, 0x00000002, 0x00040015, 0x0000000e,
	0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x0004002b, 0x0000000e,
	0x00000010, 0x00000002, 0x00040020, 0x00000011, 0x00000002, 0x0000000c, 0x0003001d, 0x00000006,
	0x0000000c, 0x0003001e, 0x00000007, 0x00000006, 0x00040020, 0x00000012, 0x00000002, 0x00000007,
	0x0004003b, 0x00000012, 0x00000008, 0x00000002, 0x0004002b, 0x0000000e, 0x00000013, 0x00000010,
	0x00020014, 0x00000014, 0x0004002b, 0x0000000e, 0x00000015, 0x00000003, 0x0004002b, 0x0000000c,
	0x00000016, 0x00000002, 0x0004002b, 0x0000000c, 0x00000017, 0x00000001, 0x00040017, 0x00000018,
	0x0000000c, 0x00000003, 0x0006002c, 0x00000018, 0x00000009, 0x00000017, 0x00000017, 0x00000017,
	0x00050036, 0x0000000a, 0x00000002, 0x00000000, 0x0000000b, 0x000200f8, 0x00000019, 0x00060041,
	0x00000011, 0x0000001a, 0x00000005, 0x0000000f, 0x00000010, 0x0004003d, 0x0000000c, 0x0000001b,
	0x0000001a, 0x00060041, 0x00000011, 0x0000001c, 0x00000008, 0x0000000f, 0x00000013, 0x0004003d,
	0x0000000c, 0x0000001d, 0x0000001c, 0x000500ab, 0x00000014, 0x0000001e, 0x0000001d, 0x0000001b,
	0x000300f7, 0x0000001f, 0x00000000, 0x000400fa, 0x0000001e, 0x00000020, 0x00000021, 0x000200f8,
	0x00000020, 0x0003003e, 0x0000001c, 0x0000001b, 0x00060041, 0x00000011, 0x00000022, 0x00000005,
	0x0000000f, 0x00000015, 0x0003003e, 0x00000022, 0x00000016, 0x000200f9, 0x0000001f, 0x000200f8,
	0x00000021, 0x00060041, 0x00000011, 0x00000023, 0x00000005, 0x0000000f, 0x00000015, 0x0003003e,
	0x00000023, 0x00000017, 0x000200f9, 0x0000001f, 0x000200f8, 0x0000001f, 0x000100fd, 0x00010038,
};

std::shared_ptr<DeviceCountPass> MakeCountPass(vk::Device device, vk::PipelineLayout layout) {
	auto pass = std::make_shared<DeviceCountPass>();
	pass->device = device;
	vk::ShaderModuleCreateInfo info{};
	info.codeSize = sizeof(CheckFlatSpirv);
	info.pCode = CheckFlatSpirv;
	vk::ShaderModule shader;
	if (device.createShaderModule(&info, nullptr, &shader) != vk::Result::eSuccess) return pass;
	vk::ComputePipelineCreateInfo compute{};
	compute.stage.stage = vk::ShaderStageFlagBits::eCompute;
	compute.stage.module = shader;
	compute.stage.pName = "main";
	compute.layout = layout;
	vk::Pipeline pipeline;
	if (device.createComputePipelines(nullptr, 1, &compute, nullptr, &pipeline) == vk::Result::eSuccess)
		pass->pipeline = pipeline;
	device.destroyShaderModule(shader, nullptr);
	return pass;
}

bool CapturedLaunch(const Builder* b, uint32_t groups, uint32_t threads) {
	return b && b->direct && !b->guarded && b->groups == std::array<uint32_t, 3>{groups, 1, 1} &&
	       (threads ? b->thread_dimensions && b->thread_limits == std::array<uint32_t, 3>{threads, 1, 1}
	                : !b->thread_dimensions);
}

bool WritesAt(const Builder* b, unsigned slot, unsigned pc, uint64_t base, uint64_t bytes) {
	const auto* view = BoundAt(b, slot, pc);
	return base && view && view->written && view->bytes == bytes && Base(view->words[0], view->words[1]) == base;
}

void NoteBoundAliases(uint64_t seq, uint64_t flag, uint64_t reset, uint64_t pair) {
	LibKernel::Memory::BackingAliasSnapshot views{};
	const bool scanned = LibKernel::Memory::SnapshotBackingAliases({flag, reset, pair}, views);
	std::fprintf(stderr, "[980b-backing-views] seq=%" PRIu64 " scanned=%u epoch=%" PRIu64
	             " flag=%#" PRIx64 " flag_views=%u flag_other=%#" PRIx64
	             " reset=%#" PRIx64 " reset_views=%u reset_other=%#" PRIx64
	             " pair=%#" PRIx64 " pair_views=%u pair_other=%#" PRIx64 "\n",
	             seq, unsigned(scanned), views.epoch,
	             flag, views.counts[0], views.first_alternate[0],
	             reset, views.counts[1], views.first_alternate[1],
	             pair, views.counts[2], views.first_alternate[2]);
}

#include "booleanBoundAudit.inc"

void CountBarrier(const CommandRecorder& cmd, vk::PipelineStageFlags src, vk::PipelineStageFlags dst,
                  vk::AccessFlags src_access, vk::AccessFlags dst_access) {
	vk::MemoryBarrier barrier{};
	barrier.srcAccessMask = src_access;
	barrier.dstAccessMask = dst_access;
	cmd.pipelineBarrier(src, dst, {}, 1, &barrier, 0, nullptr, 0, nullptr);
}
}

#include "lateSourceAudit.inc"

std::shared_ptr<DeviceCount> BeginDeviceCount(RenderContext& context) {
	static const bool enabled = [] {
		const auto* s = std::getenv("KYTY_980B_DEVICE_COUNT_CHECK");
		return s && std::strcmp(s, "1") == 0;
	}();
	if (!enabled || current.hash != Consumer || !current.root || device_started >= MaxSamples) return {};
	++device_attempts;
	const auto reject = [](const char* reason) -> std::shared_ptr<DeviceCount> {
		std::fprintf(stderr, "[980b-device] seq=%" PRIu64 " result=ineligible reason=%s\n", current.sequence, reason);
		return {};
	};
	const auto chain = FindScanChain();
	const auto* v = BoundAt(chain.producer, 1, 0x100);
	const auto* first = BoundAt(chain.producer, 0, 0x14);
	const auto* flag = BoundAt(chain.flags, 2, 0x438);
	if (!chain.scan || chain.scan->count < 15 || !v || !first || !flag) return reject("scan-bindings");
	const auto& s = chain.scan->regs;
	if (chain.scan->local_size != std::array<uint32_t, 3>{64, 1, 1} || s[12] != 64 || s[13] != 1 || s[14] != 1 ||
	    (s[5] >> 16) != 4 || s[6] != 1 || s[7] != 0x5204 || !Base(s[4], s[5]) ||
	    Base(s[4], s[5]) != Base(flag->words[0], flag->words[1]) || !flag->written || flag->bytes != 4 ||
	    !Base(s[10], s[11]) || Base(s[10], s[11]) != Base(first->words[0], first->words[1]) || first->bytes < 4)
		return reject("scan-shape");
	if (!chain.producer->direct || chain.producer->guarded || !chain.producer->groups[0] || !chain.producer->groups[1] ||
	    !chain.producer->groups[2] || !v->written || v->bytes != 224 || Base(v->words[0], v->words[1]) != current.root ||
	    v->words[1] != (uint32_t(current.root >> 32) | 0x00e00000u) || v->words[2] != 1 || v->words[3] != 0x16204)
		return reject("pair-producer");
	auto& scheduler = context.GetCommandScheduler();
	auto& cache = context.GetBufferCache();
	const uint64_t pair = current.root + 0x7c;
	if (!scheduler.Active() || scheduler.Current().IsRendering()) return reject("command-state");
	if (!context.IsMapped(pair, 8) || scheduler.HasPendingGuestOperations(pair, 8)) return reject("guest-range");
	if (scheduler.HostCopies() && !scheduler.HostCopies()->IsIdle()) return reject("worker-busy");
	const auto id = cache.RegisteredBuffer(pair, 8);
	const auto* owner = cache.GetBufferIfLive(id);
	if (!owner || owner->IsHostMemory() || (owner->Offset(pair) & 3u)) return reject("device-owner");

	auto check = std::make_shared<DeviceCount>();
	check->launch_chain = CapturedLaunch(chain.flags, 1, 1) && CapturedLaunch(chain.output_reset, 2, 80) &&
	                      CapturedLaunch(chain.ticket_reset, 1, 1) && CapturedLaunch(chain.scan, 1, 0) &&
	                      CapturedLaunch(chain.producer, 1, 1) && chain.output_reset->seq < chain.ticket_reset->seq &&
	                      WritesAt(chain.output_reset, 0, 0x34, Base(s[10], s[11]), 320) &&
	                      WritesAt(chain.ticket_reset, 0, 0x1c, Base(s[0], s[1]), 4) &&
	                      WritesAt(chain.scan, 3, 0x5a8, Base(s[10], s[11]), 4);
	check->allocator = context.GetGraphics().allocator;
	VkBufferCreateInfo bi{};
	bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bi.size = DeviceCount::FlatBase + DeviceCount::FlatCapacity;
	bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ai{};
	ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	ai.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	ai.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	VmaAllocationInfo info{};
	VkBuffer handle{};
	if (vmaCreateBuffer(check->allocator, &bi, &ai, &handle, &check->allocation, &info) != VK_SUCCESS) return reject("allocation");
	check->handle = handle;
	check->mapped = info.pMappedData;
	if (!check->mapped) return reject("private-mapping");
	check->sequence = current.sequence;
	check->early_tick = scheduler.CurrentTick();
	const auto cmd = scheduler.Current().Handle();
	CountBarrier(cmd, vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer,
	             vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eTransferRead);
	const vk::BufferCopy src{owner->Offset(pair), 0, 8};
	cmd.copyBuffer(owner->Handle(), vk::Buffer(check->handle), 1, &src);
	// A future write to the source may reuse the same owner. Finish the read first.
	CountBarrier(cmd, vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands,
	             vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	             vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite);
	// Retain on the EARLY tick even if resolution exits without a prepared module.
	scheduler.DeferHostOperation([keep = check] { (void)keep; });
	++device_started;
	return check;
}

bool FinishDeviceCount(RenderContext& context, PreparedBindings& bindings, const std::shared_ptr<DeviceCount>& check,
                       std::shared_ptr<DeviceCountPass>& pass, vk::PipelineLayout pass_layout, bool allow_binding) {
	static const bool bind_enabled = [] {
		const auto* value = std::getenv("KYTY_980B_DEVICE_COUNT_BIND");
		return value && std::strcmp(value, "1") == 0;
	}();
	const auto& module = *bindings.runtime->module;
	const auto flat = bindings.flattened_srt;
	const auto& stream = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	if (module.info.shader_hash != Consumer || module.id != ThreadModule || module.spirv_words != ThreadModuleWords ||
	    flat.buffer != stream.Handle() || (flat.offset & 3u) || (flat.range & 3u) ||
	    flat.range < DeviceCount::CountOffset + 4 || flat.range > DeviceCount::FlatCapacity ||
	    flat.offset > stream.Size() || flat.range > stream.Size() - flat.offset) {
		std::fprintf(stderr, "[980b-device] seq=%" PRIu64 " result=ineligible reason=module-or-flat module=%" PRIu64
		             " words=%u range=%" PRIu64 "\n", check->sequence, module.id, module.spirv_words, uint64_t{flat.range});
		return false;
	}
	auto& scheduler = context.GetCommandScheduler();
	const auto cmd = scheduler.Current().Handle();
	const auto dst = vk::Buffer(check->handle);
	CountBarrier(cmd, vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost, vk::PipelineStageFlagBits::eTransfer,
	             vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eHostWrite, vk::AccessFlagBits::eTransferRead);
	// Private layout: early L,n at 0,4; reference count at 8; complete flat SRT at FlatBase.
	const vk::BufferCopy copies[] = {{flat.offset, DeviceCount::FlatBase, flat.range},
	                                 {flat.offset + DeviceCount::CountOffset, 8, 4}};
	cmd.copyBuffer(flat.buffer, dst, 2, copies);
	CountBarrier(cmd, vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer,
	             vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite);
	const vk::BufferCopy patch{4, DeviceCount::FlatBase + DeviceCount::CountOffset, 4};
	cmd.copyBuffer(dst, dst, 1, &patch);
	const char* reason = !bind_enabled ? "check-only" : !allow_binding ? "dispatch-state" :
	                     !check->launch_chain ? "launch-chain" :
	                     DeviceCount::FlatBase % context.GetGraphics().StorageMinAlignment() ? "alignment" : nullptr;
	if (!reason && !pass) pass = MakeCountPass(context.GetGraphics().device, pass_layout);
	if (!reason && !pass->pipeline) reason = "helper-pipeline";
	const bool bound = reason == nullptr;
	if (bound) {
		CountBarrier(cmd, vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
		             vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
		// Disjoint private descriptors. The guest's original six buffer bindings, bounds and write tracking stay live.
		const vk::DescriptorBufferInfo views[] = {{dst, 0, 16}, {dst, DeviceCount::FlatBase, flat.range}};
		vk::WriteDescriptorSet writes[2]{};
		for (uint32_t i = 0; i < 2; ++i) {
			writes[i].dstBinding = i;
			writes[i].descriptorType = vk::DescriptorType::eStorageBuffer;
			writes[i].descriptorCount = 1;
			writes[i].pBufferInfo = &views[i];
		}
		cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pass->pipeline);
		cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, pass_layout, 0, writes);
		cmd.dispatch(1, 1, 1);
		bindings.flattened_srt = views[1];
	}
	CountBarrier(cmd, vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eComputeShader,
	             vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eAllCommands,
	             vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eShaderWrite,
	             vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite);
	const auto high = returned_words[1].path ? returned_words[1] : copied[1];
	const auto& descriptors = bindings.runtime->resources->buffers;
	bool layout = module.info.info.buffers.size() == ConsumerPc.size() && descriptors.size() == ConsumerPc.size();
	for (unsigned i = 0; layout && i < ConsumerPc.size(); ++i)
		layout = module.info.info.buffers[i].first_use_pc == ConsumerPc[i] && descriptors[i].dword_count >= 4;
	const uint32_t low = layout ? descriptors[0].dwords[2] : 0;
	bool known = layout && Base(descriptors[0].dwords[0], descriptors[0].dwords[1]) && high.path &&
	             descriptors[1].dwords[2] == high.value;
	for (unsigned i = 0; i < 2; ++i)
		for (const auto* word : {&copied[i], &returned_words[i]})
			known &= !word->changed && (!word->path || word->value == (i ? high.value : low));
	++device_prepared;
	scheduler.DeferHostOperation([check, high, known, low, bound, reason, bytes = flat.range, tick = scheduler.CurrentTick()] {
		if (vmaInvalidateAllocation(check->allocator, check->allocation, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
			std::fprintf(stderr, "[980b-device] seq=%" PRIu64 " result=invalidate-failed\n", check->sequence);
			return;
		}
		const auto* words = static_cast<const uint32_t*>(check->mapped);
		const auto candidate = words[(DeviceCount::FlatBase + DeviceCount::CountOffset) / 4];
		const auto marker = bound ? words[3] : 0u;
		const bool operand_ok = candidate == words[2] && (!bound || marker == (words[1] == words[2] ? 1u : 2u));
		const bool match = words[0] == low && words[1] == high.value && candidate == words[1] && operand_ok;
		std::fprintf(stderr, "[980b-device] seq=%" PRIu64 " early_tick=%" PRIu64 " bind_tick=%" PRIu64
		             " gpu_L=%u gpu_n=%u candidate_flat16=%u ordinary_flat16=%u resolved_L=%u oracle_n=%u oracle=%s"
		             " boolean_shape=%u operand=%s marker=%u operand_ok=%u private_vk=%#" PRIx64 " flat_bytes=%" PRIu64 " result=%s\n",
		             check->sequence, check->early_tick, tick, words[0], words[1], candidate, words[2], low, high.value,
		             high.path ? high.path : "unknown", unsigned(words[0] == 1 && words[1] <= 1),
		             bound ? "device" : reason, marker, unsigned(operand_ok), (uint64_t)check->handle, uint64_t{bytes},
		             !known ? "unknown" : match ? "match" : "mismatch");
	});
	return bound;
}

void RecordedDeviceCount(RenderContext& context, const PreparedBindings& bindings, const std::shared_ptr<DeviceCount>& check) {
	auto& scheduler = context.GetCommandScheduler();
	const auto& flat = bindings.flattened_srt;
	std::fprintf(stderr, "[980b-bound] seq=%" PRIu64 " tick=%" PRIu64 " path=indirect-threads vk=%#" PRIx64
	             " offset=%" PRIu64 " bytes=%" PRIu64 "\n", check->sequence, scheduler.CurrentTick(),
	             (uint64_t)(VkBuffer)flat.buffer, uint64_t{flat.offset}, uint64_t{flat.range});
	// Preparation and descriptor commit may span ticks. Hold the table through its actual guest read.
	scheduler.DeferHostOperation([keep = check] { (void)keep; });
}

void IndirectOwnership(RenderContext& context, const PreparedBindings& bindings, uint64_t args, bool guarded,
                       uint64_t input_buffer, uint64_t input_offset, const ThreadConversion* conversion) {
	if (current.hash != Consumer) return;
	const char* path = conversion ? "indirect-threads" : "indirect";
	const auto t_ns = Common::FrameCensus::Now();
	auto& path_count = conversion ? indirect_threads : ordinary;
	if (++path_count == 1) {
		std::fprintf(stderr, "[980b-owner] reached path=%s seq=%" PRIu64 " queue=%u frame=%" PRIu64
		             " root=%#" PRIx64 " t_ns=%" PRIu64 " resolver_begin_ns=%" PRIu64 " resolver_end_ns=%" PRIu64 "\n",
		             path, current.sequence, current.queue, context.FrameNumber(), current.root, t_ns, resolver_begin_ns, resolver_end_ns);
	}
	if (!current.root) return;
	if (!copied[1].path && !returned_words[1].path) return;
	++covered;
	// Queue-fence waits use a different semaphore. For the graphics staging capture,
	// exclude completed-tick waits when the executor's real wait-loop counter is available.
	if (timed_resolver && !loop_delta && copied[1].path && std::strcmp(copied[1].path, "sync-staging") == 0 &&
	    !returned_words[1].path) return;
	const auto& program = bindings.runtime->module->info;
	const auto& snapshot = *bindings.runtime->resources;
	bool layout = program.shader_hash == Consumer && program.info.buffers.size() == ConsumerPc.size() &&
	              snapshot.buffers.size() == ConsumerPc.size();
	for (unsigned i = 0; layout && i < ConsumerPc.size(); ++i)
		layout = program.info.buffers[i].first_use_pc == ConsumerPc[i] && snapshot.buffers[i].dword_count >= 4;
	// Flat dword 16 was identified in the inspected module. Thread-dimension variants
	// have a different compilation key. Use their materialized V# or the observed read.
	const bool flat = !conversion && layout && bindings.flattened_srt_known && snapshot.flattened_srt.size() > 16;
	const bool active_slot1 = layout && Base(snapshot.buffers[1].dwords[0], snapshot.buffers[1].dwords[1]) != 0;
	const auto& high = returned_words[1].path ? returned_words[1] : copied[1];
	const bool slot0 = layout && Base(snapshot.buffers[0].dwords[0], snapshot.buffers[0].dwords[1]) != 0;
	const bool materialized_l = slot0 || returned_words[0].path;
	const auto low = slot0 ? snapshot.buffers[0].dwords[2] : returned_words[0].value;
	const bool materialized_n = flat || active_slot1 || returned_words[1].path;
	const auto n = flat ? snapshot.flattened_srt[16] : active_slot1 ? snapshot.buffers[1].dwords[2] : high.value;
	bool consistent = layout && materialized_n && n == high.value && (!active_slot1 || snapshot.buffers[1].dwords[2] == n);
	for (unsigned i = 0; i < 2; ++i)
		for (const auto* word : {&copied[i], &returned_words[i]})
			consistent &= !word->changed && (!word->path || word->value == (i ? n : low));
	std::fprintf(stderr, "[980b-owner] sample=%u seq=%" PRIu64 " queue=%u frame=%" PRIu64 " shader=%016" PRIx64
	             " root=%#" PRIx64 " args=%#" PRIx64 " guarded=%u tick=%" PRIu64 " mapping_epoch=%" PRIu64
	             " backing_epoch=%" PRIu64 " buffer_epoch=%" PRIu64 " resolver_timed=%u resolver_wait_loops=%" PRIu64
	             " layout=%u pair_status=%s L=%u L_source=%s n=%u n_source=%s path=%s t_ns=%" PRIu64
	             " resolver_begin_ns=%" PRIu64 " resolver_end_ns=%" PRIu64 "\n",
	             ++captured, current.sequence, current.queue, context.FrameNumber(), current.hash, current.root, args,
	             unsigned(guarded), context.GetCommandScheduler().CurrentTick(), context.MappingEpoch(), LibKernel::Memory::BackingEpoch(),
	             context.GetBufferCache().BufferSetEpoch(), unsigned(timed_resolver), loop_delta, unsigned(layout),
	             !layout || !materialized_n || !materialized_l ? "unknown" : consistent ? "agree" : "conflict",
	             low, slot0 ? "slot0-records" : returned_words[0].path ? returned_words[0].path : "unknown",
	             n, flat ? "flat16" : active_slot1 ? "slot1-records" : high.path, path, t_ns, resolver_begin_ns, resolver_end_ns);
	std::fprintf(stderr, "[980b-owner] launch seq=%" PRIu64 " path=%s input_units=%s guest_args=%#" PRIx64
	             " input_vk=%#" PRIx64 " input_offset=%" PRIu64 " command_vk=%#" PRIx64
	             " command_offset=%" PRIu64 " command_bytes=%zu\n",
	             current.sequence, path, conversion ? "threads" : "groups", args, input_buffer, input_offset,
	             conversion ? conversion->groups_buffer : input_buffer, conversion ? conversion->groups_offset : input_offset,
	             sizeof(vk::DispatchIndirectCommand));
	if (conversion) {
		std::fprintf(stderr, "[980b-owner] conversion seq=%" PRIu64 " local_size=%u,%u,%u limits=%s limits_vk=%#" PRIx64
		             " limits_offset=%" PRIu64 " limits_bytes=%zu\n", current.sequence, conversion->local_size[0],
		             conversion->local_size[1], conversion->local_size[2], conversion->shader_limits ? "shader-data" : "stream",
		             conversion->limits_buffer, conversion->limits_offset, 3 * sizeof(uint32_t));
	}
	for (unsigned i = 0; i < 2; ++i) {
		for (const auto* word : {&copied[i], &returned_words[i]}) {
			if (word->path)
				std::fprintf(stderr, "[980b-owner] waited seq=%" PRIu64 " word=%s address=%#" PRIx64 " value=%u path=%s"
				             " tick=%" PRIu64 " span=%#" PRIx64 " bytes=%" PRIu64 " changed=%u t_ns=%" PRIu64 "\n", current.sequence, i ? "n" : "L",
				             current.root + 0x7c + i * 4, word->value, word->path, word->tick, word->span, word->bytes, unsigned(word->changed), word->observed_ns);
		}
	}
	RangeSet mapped;
	context.MappedRanges(0, TRACKER_ADDRESS_SIZE, mapped);
	Mapping(mapped, "root", UINT32_MAX, current.root);
	for (unsigned i = 0; i < ConsumerPc.size(); ++i) Slot(context, mapped, bindings, i);
	const auto scratch = [&](unsigned i) {
		return layout ? Base(snapshot.buffers[i].dwords[0], snapshot.buffers[i].dwords[1]) : uint64_t{0};
	};
	ScanBindings();
	PreviousBuilders(scratch(0), scratch(4));
}

void Descriptor(BufferCache& cache, unsigned index, unsigned slot, unsigned pc, const uint32_t* words,
                uint64_t bound_bytes, bool written, bool guarded, const char* path) {
	if (OwnershipEnabled()) {
		if (builder) builder->path = path;
		BuilderViewAt(slot, pc, words, bound_bytes, written);
		return;
	}
	ShaderBufferResource desc;
	std::copy_n(words, 4, desc.fields);
	const auto base = desc.Base48();
	const bool input = IsNBinding(current.hash, slot, pc, base, bound_bytes);
	const bool output = written && slot == 1 && pc == 0x100 && current.root && base == current.root && bound_bytes >= 0x84;
	current.input_seen |= input;
	current.output_seen |= output;
	std::fprintf(stderr, "[table-source] descriptor seq=%" PRIu64 " path=%s index=%u slot=%u first_use_pc=%#x"
	             " words=%08x,%08x,%08x,%08x base=%#" PRIx64 " bound_bytes=%" PRIu64
	             " written=%u guarded=%u input=%u pair_binding=%u\n",
	             current.sequence, path, index, slot, pc, words[0], words[1], words[2], words[3], base, bound_bytes,
	             unsigned(written), unsigned(guarded), unsigned(input), unsigned(output));
	if (output) {
		current.registration = cache.RegionRegistrationEpoch(base + 0x7c);
		std::fprintf(stderr, "[table-source] store-binding seq=%" PRIu64 " pc=0x100 low=%#" PRIx64
		             " high=%#" PRIx64 " buf_id=%u reg_epoch=%" PRIu64 " guarded=%u\n",
		             current.sequence, base + 0x7c, base + 0x80, cache.RegisteredBuffer(base + 0x7c, 8).index,
		             current.registration, unsigned(guarded));
	}
	if (input) {
		std::fprintf(stderr, "[table-source] input seq=%" PRIu64 " descriptor_address=%#" PRIx64
		             " n_address=%#" PRIx64 " buf_id=%u reg_epoch=%" PRIu64 " cpu_epoch=%" PRIu64
		             " gpu_lines_clean=%u cpu_value=unknown\n",
		             current.sequence, current.root ? current.root + 0xc0 : 0, base, cache.RegisteredBuffer(base, 4).index,
		             cache.RegionRegistrationEpoch(base), cache.CpuModificationEpoch(base, 4), unsigned(cache.NoGpuBytesNow(base, 4)));
		History("n-before-producer", base, current.before);
		PacketForInput(base);
	}
}

void Dispatch::End() {
	if (OwnershipEnabled()) {
		if (bound_context && builder) BoundAuditEnd(*bound_context, *builder);
		if (PhysicalJournal::Enabled()) {
			if (current.hash == Consumer) {
				if (bound_context) ExtraPhysicalEndpoint(*bound_context, "point-consumer", current.root ? current.root + 0x7c : 0, 8);
				PhysicalJournal::Close("end");
			}
			PhysicalJournal::context.shader = 0;
		}
		in_resolver = false;
		builder = nullptr;
		current = {};
		return;
	}
	if (current.hash == Producer) {
		std::fprintf(stderr, "[table-source] producer seq=%" PRIu64 " n_bound=%u pair_bound=%u\n",
		             current.sequence, unsigned(current.input_seen), unsigned(current.output_seen));
		current.before = Boundary();
		producers[np++ % producers.size()] = current;
	} else {
		std::fprintf(stderr, "[table-source] consumer seq=%" PRIu64 " waited_word_mask=%u returned_word_mask=%u last_writer=unknown\n",
		             current.sequence, oracle_mask, returned_mask);
	}
	current = {};
}

void WaitedCopy(uint64_t address, const void* bytes, uint64_t size, uint64_t tick, const char* path, bool returned) {
	if (current.hash != Consumer || !current.root) return;
	if (OwnershipEnabled() && !in_resolver) return;
	if (!returned) MarkLoadWait(address, size, tick);
	for (unsigned i = 0; i < 2; ++i) {
		const auto word = current.root + 0x7c + 4 * i;
		if (OwnershipEnabled()) {
			if (Covers(address, size, word)) {
				uint32_t value;
				std::memcpy(&value, static_cast<const uint8_t*>(bytes) + (word - address), sizeof(value));
				(returned ? returned_words : copied)[i].Set(value, tick, path, address, size);
			}
			continue;
		}
		if (((returned ? returned_mask : oracle_mask) & (1u << i)) || !Covers(address, size, word)) continue;
		uint32_t value;
		std::memcpy(&value, static_cast<const uint8_t*>(bytes) + (word - address), sizeof(value));
		oracle_mask |= 1u << i;
		if (returned) returned_mask |= 1u << i;
		std::fprintf(stderr, "[table-source] oracle seq=%" PRIu64 " word=%#" PRIx64 " value=%#x"
		             " tick=%" PRIu64 " path=%s span=%#" PRIx64 "+%" PRIu64 "\n",
		             current.sequence, word, value, tick, path, address, size);
	}
}

Load::Load(uint64_t address, uint64_t size): address(address), size(size) {
	if (current.hash == Consumer && current.root &&
	    (Covers(address, size, current.root + 0x7c) || Covers(address, size, current.root + 0x80))) {
		previous = load;
		load = this;
	}
}
Load::~Load() { if (load == this) load = previous; }
void MarkLoadWait(uint64_t address, uint64_t size, uint64_t tick) {
	if (!load) return;
	for (unsigned i = 0; i < 2; ++i) {
		const auto word = current.root + 0x7c + i * 4;
		if (Covers(load->address, load->size, word) && Covers(address, size, word)) {
			load->waited |= 1u << i;
			load->ticks[i] = tick;
		}
	}
}
void Load::Returned(const void* local) {
	// Some ordinary builders resolve through ReadNow/SameGuestBytes. Only copy complete
	// dwords already returned in their host-local result inside the SGPR0:1 control window.
	if (builder && builder->root && (builder->shader == Producer || builder->shader == 0x67cfb95cae967b09ull ||
	                                (builder->name && std::strncmp(builder->name, "psr_", 4) == 0)) &&
	    address < builder->root + sizeof(builder->control) && size && (address >= builder->root || size > builder->root - address)) {
		for (unsigned i = 0; i < builder->control.size(); ++i) {
			const auto word = builder->root + 4 * i;
			if (!Covers(address, size, word)) continue;
			uint32_t value;
			std::memcpy(&value, static_cast<const uint8_t*>(local) + (word - address), sizeof(value));
			const auto bit = uint64_t{1} << i;
			if ((builder->control_mask & bit) && builder->control[i] != value) builder->changed_mask |= bit;
			builder->control_mask |= bit;
			builder->control[i] = value;
		}
	}
	for (unsigned i = 0; i < 2; ++i) {
		if (!(waited & (1u << i))) continue;
		const auto word = current.root + 0x7c + i * 4;
		WaitedCopy(word, static_cast<const uint8_t*>(local) + (word - address), 4, ticks[i], "resolve-load", true);
	}
}
} // namespace Libs::Graphics::TableSource

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
