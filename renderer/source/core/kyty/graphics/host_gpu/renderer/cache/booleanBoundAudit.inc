// Included in tableSourceDiag.cpp's private namespace. These observations never authorize a binding.
constexpr uint64_t ResetShader = 0xf470291b599736f7ull;
constexpr uint64_t ScanShader = 0x67cfb95cae967b09ull;

struct BoundPoint {
	uint64_t seq{}, address{}, bytes{}, event{}, mapping{}, backing{}, registration{}, cpu{}, worker_stamp{}, image_epoch{};
	const void* canonical{};
	const HostCopyQueue* worker{};
	HostCopyQueue::AccessPosition position{};
	HostCopyQueue::IntervalAccess worker_access{};
	uint64_t worker_from{};
	BufferId owner{};
	bool worker_idle{}, cpu_clean{}, pending{}, image_dirty{};
};
struct BoundTimeline {
	BoundPoint flag, scan_input, reset, pair_input, pair;
};
thread_local BoundTimeline bound_times;

void PhysicalEndpoint(RenderContext& context, PhysicalJournal::Tag id, const char* role, uint64_t address,
                      uint64_t bytes, BufferId owner_id) {
	auto& cache = context.GetBufferCache();
	const auto* owner = cache.GetBufferIfLive(owner_id);
	const bool valid = owner && !owner->IsHostMemory() && owner->IsInBounds(address, bytes);
	PhysicalJournal::Event(id, role, 0, address, valid ? owner->Size() : 0,
	                       valid ? (uint64_t)(VkBuffer)owner->Handle() : 0,
	                       valid ? owner->Offset(address) : 0, bytes, valid ? owner->Mapped().size() : 0);
	PhysicalJournal::Event(id, "point-epochs", 0, address, context.MappingEpoch(), owner_id.index,
	                       cache.RegionRegistrationEpoch(address), LibKernel::Memory::BackingEpoch());
}
void ExtraPhysicalEndpoint(RenderContext& context, const char* role, uint64_t address, uint64_t bytes) {
	if (auto id = PhysicalJournal::Here()) {
		auto& cache = context.GetBufferCache();
		if (GuestRange{address, bytes}.Valid() && address)
			PhysicalEndpoint(context, id, role, address, bytes, cache.RegisteredBuffer(address, bytes));
	}
}
BoundPoint BoundPointAt(RenderContext& context, const char* role, uint64_t address, uint64_t bytes,
                        const BoundPoint* start = nullptr) {
	BoundPoint p{};
	if (!address || (address & 3) || !GuestRange{address, bytes}.Valid()) return p;
	auto& cache = context.GetBufferCache();
	auto& scheduler = context.GetCommandScheduler();
	p.seq = current.sequence;
	p.address = address;
	p.bytes = bytes;
	p.event = Boundary();
	p.mapping = context.MappingEpoch();
	p.backing = LibKernel::Memory::BackingEpoch();
	p.registration = cache.RegionRegistrationEpoch(address);
	p.canonical = LibKernel::Memory::FindBackingPointer(address, bytes);
	p.owner = cache.RegisteredBuffer(address, bytes);
	if (auto id = PhysicalJournal::Here()) PhysicalEndpoint(context, id, role, address, bytes, p.owner);
	p.cpu = cache.CpuModificationEpoch(address, bytes);
	p.cpu_clean = !cache.IsRegionCpuDirty(address, bytes);
	auto* worker = scheduler.HostCopies();
	p.worker = worker;
	p.worker_idle = !p.worker || p.worker->IsIdle();
	p.worker_stamp = p.worker ? p.worker->ActivityStamp() : 0;
	if (worker) p.position = worker->ObserveAccessPosition();
	// Close on the actual endpoint. Later queue traffic before the 980b report cannot
	// overwrite this interval or move an unfinished job into the finished bucket.
	if (start && start->seq && start->address == address && start->bytes == bytes && p.canonical &&
	    p.canonical == start->canonical && p.mapping == start->mapping && p.backing == start->backing &&
	    worker == start->worker && context.MappingEpoch() == p.mapping && LibKernel::Memory::BackingEpoch() == p.backing) {
		p.worker_from = start->seq;
		if (worker) p.worker_access = worker->AccessesBetween(start->position, p.position, p.canonical, bytes);
		else p.worker_access.coverage = HostCopyQueue::AccessCoverage::Complete;
	}
	p.image_epoch = context.GetTextureCache().ImageEpochInRegion(address, bytes);
	p.image_dirty = context.GetTextureCache().IsRegionGpuModified(address, bytes);
	p.pending = scheduler.HasPendingGuestOperations(address, bytes) ||
	            context.GetTextureCache().HasPendingGuestReadback(address, bytes);
	return p;
}

uint64_t ViewBase(const BuilderView* v) { return v ? Base(v->words[0], v->words[1]) : 0; }

void BoundAuditEnd(RenderContext& context, const Builder& b) {
	if (b.shader == FlagShader)
		bound_times.flag = BoundPointAt(context, "point-flag", ViewBase(BoundAt(&b, 2, 0x438)), 4);
	else if (b.shader == ResetShader)
		bound_times.reset = BoundPointAt(context, "point-reset", ViewBase(BoundAt(&b, 0, 0x34)), 4);
	else if (b.shader == 0xa88928de76907399ull)
		ExtraPhysicalEndpoint(context, "point-ticket", ViewBase(BoundAt(&b, 0, 0x1c)), 4);
	else if (b.shader == ScanShader) {
		bound_times.scan_input = BoundPointAt(context, "point-scan", ViewBase(BoundAt(&b, 1, 0x50)), 4, &bound_times.flag);
		ExtraPhysicalEndpoint(context, "point-scan-ticket", Base(b.regs[0], b.regs[1]), 4);
	} else if (b.shader == Producer) {
		bound_times.pair_input = BoundPointAt(context, "point-pair-input", ViewBase(BoundAt(&b, 0, 0x14)), 4, &bound_times.reset);
		bound_times.pair = BoundPointAt(context, "point-pair", b.root ? b.root + 0x7c : 0, 8);
	}
}

// Half-open retained event interval. Count partial writes, both dwords of the pair,
// and unattributed notices. Overwrite of ANY interval history invalidates its result.
void BoundInterval(const char* name, const BoundPoint& a, const BoundPoint& b,
                   uint64_t start_seq, uint64_t end_seq, uint64_t address) {
	const bool joined = address && a.address == address && b.address == address && a.bytes == b.bytes &&
	                    a.seq == start_seq && b.seq == end_seq && a.seq && a.seq < b.seq;
	const bool same_owner = joined && a.canonical && a.canonical == b.canonical && a.owner && a.owner == b.owner &&
	                        a.mapping == b.mapping && a.backing == b.backing && a.registration == b.registration;
	const bool cpu_stable = joined && a.cpu && a.cpu == b.cpu && a.cpu_clean && b.cpu_clean;
	const bool worker_quiet = joined && a.worker == b.worker && a.worker_idle && b.worker_idle &&
	                          a.worker_stamp == b.worker_stamp;
	const auto access = joined && a.seq == b.worker_from ? b.worker_access : HostCopyQueue::IntervalAccess{};
	const char* coverage = "unknown-endpoints";
	using Coverage = HostCopyQueue::AccessCoverage;
	switch (access.coverage) {
	case Coverage::Complete: coverage = "complete"; break;
	case Coverage::HistoryLost: coverage = "unknown-history"; break;
	case Coverage::Predecessor: coverage = "unknown-predecessor"; break;
	case Coverage::Opaque: coverage = "unknown-callback"; break;
	case Coverage::InvalidSpan: coverage = "unknown-span"; break;
	case Coverage::Endpoints: break;
	}
	const bool image_stable = joined && a.image_epoch != UINT64_MAX && a.image_epoch == b.image_epoch &&
	                          !a.image_dirty && !b.image_dirty;
	unsigned notices = 0, mask = 0;
	bool retained = false;
	Event first{};
	std::array<Event, 16> overlaps{};
	{
		std::lock_guard lock(mutex);
		retained = joined && a.event <= b.event && b.event <= next && next - a.event <= events.size();
		if (retained) for (auto i = a.event; i < b.event; ++i) {
			const auto& e = events[i % events.size()];
			if (!Touches(e.address, e.size, address) &&
			    (a.bytes != 8 || !Touches(e.address, e.size, address + 4))) continue;
			if (notices < overlaps.size()) overlaps[notices] = e;
			if (!notices++) first = e;
			mask |= 1u << static_cast<unsigned>(e.kind);
		}
	}
	for (size_t i = 0; i < std::min<size_t>(notices, overlaps.size()); ++i) {
		const auto& e = overlaps[i];
		std::fprintf(stderr, "[980b-write-event] seq=%" PRIu64 " role=%s index=%zu total=%u kind=%s"
		             " address=%#" PRIx64 " bytes=%" PRIu64 " seq_attributed=%" PRIu64 " shader=%016" PRIx64
		             " context_seq=%" PRIu64 " context_shader=%016" PRIx64 " slot=%u pc=%#x detail=%#" PRIx64 "\n",
		             current.sequence, name, i, notices, Name(e.kind), e.address, e.size, e.sequence, e.shader,
		             e.context_sequence, e.context_shader, e.slot, e.pc, e.detail);
	}
	std::fprintf(stderr, "[980b-bound-audit] interval seq=%" PRIu64 " role=%s from=%" PRIu64 " to=%" PRIu64
	             " backing_begin=%" PRIu64 " backing_end=%" PRIu64
	             " address=%#" PRIx64 " joined=%u owner_epochs=%u cpu_epochs_clean=%u worker_quiet=%u"
	             " worker_disjoint=%s worker_coverage=%s worker_begin_done=%" PRIu64 " worker_begin_issued=%" PRIu64
	             " worker_end_done=%" PRIu64 " worker_end_issued=%" PRIu64 " inline_begin=%" PRIu64 " inline_end=%" PRIu64
	             " finished_read=%" PRIu64 " finished_write=%" PRIu64 " pending_read=%" PRIu64 " pending_write=%" PRIu64
	             " inline_read=%" PRIu64 " inline_write=%" PRIu64 " opaque_ticket=%" PRIu64 " predecessor_ticket=%" PRIu64
	             " image_epochs_clean=%u pending_endpoints=%u retained=%u notices=%u kind_mask=%#x first=%s first_base=%#" PRIx64
	             " first_bytes=%" PRIu64 " first_shader=%016" PRIx64 "\n",
	             current.sequence, name, a.seq, b.seq, a.backing, b.backing, address, unsigned(joined), unsigned(same_owner),
	             unsigned(cpu_stable), unsigned(worker_quiet), access.Disjoint() ? "1" : access.HasOverlap() ? "0" : "unknown",
	             coverage, a.position.executed, a.position.issued, b.position.executed, b.position.issued,
	             a.position.inline_seq, b.position.inline_seq, access.finished.read, access.finished.write,
	             access.pending.read, access.pending.write, access.immediate.read, access.immediate.write,
	             access.opaque_ticket, access.predecessor_ticket,
	             unsigned(image_stable), unsigned(a.pending || b.pending), unsigned(retained),
	             notices, mask, notices ? Name(first.kind) : "none", first.address, first.size, first.shader);
}

void BoundAuditEntry(RenderContext& context) {
	if (current.hash == Consumer) {
		const auto end = BoundPointAt(context, "point-entry", current.root ? current.root + 0x7c : 0, 8, &bound_times.pair);
		NoteBoundAliases(current.sequence, bound_times.flag.address, bound_times.reset.address, end.address);
		const auto [producer, scan, ticket, reset, flags] = FindScanChain();
		const auto seq = [](const Builder* b) { return b ? b->seq : uint64_t{0}; };
		const auto* f = BoundAt(flags, 2, 0x438);
		const auto* o = BoundAt(reset, 0, 0x34);
		const auto* t = BoundAt(ticket, 0, 0x1c);
		const auto* in = BoundAt(scan, 1, 0x50);
		const auto* out = BoundAt(scan, 3, 0x5a8);
		const auto* x = BoundAt(producer, 0, 0x14);
		const auto* pair = BoundAt(producer, 1, 0x100);
		const auto desc = [](const BuilderView* v, uint32_t stride, uint32_t count, uint32_t control) {
			return v && ViewBase(v) && (ViewBase(v) & 3) == 0 && v->words[1] >> 16 == stride &&
			       v->words[2] == count && v->words[3] == control && v->bytes == uint64_t{stride} * count;
		};
		const bool launches = CapturedLaunch(flags, 1, 1) && CapturedLaunch(reset, 2, 80) &&
		                      CapturedLaunch(ticket, 1, 1) && CapturedLaunch(scan, 1, 0) &&
		                      CapturedLaunch(producer, 1, 1) && seq(reset) < seq(ticket);
		const bool shape = launches && scan->count >= 15 && scan->local_size == std::array<uint32_t, 3>{64, 1, 1} &&
		                   scan->regs[12] == 64 && scan->regs[13] == 1 && scan->regs[14] == 1 &&
		                   desc(f, 4, 1, 0x16204) && f->written && desc(o, 4, 80, 0x16204) && o->written &&
		                   desc(t, 4, 1, 0x5204) && t->written && ViewBase(t) == Base(scan->regs[0], scan->regs[1]) &&
		                   desc(in, 4, 1, 0x5204) && ViewBase(in) == ViewBase(f) &&
		                   ViewBase(in) == Base(scan->regs[4], scan->regs[5]) &&
		                   desc(out, 4, 1, 0x16204) && out->written && ViewBase(out) == ViewBase(o) &&
		                   ViewBase(out) == Base(scan->regs[10], scan->regs[11]) &&
		                   desc(x, 32, 10, 0x5204) && ViewBase(x) == ViewBase(o) &&
		                   desc(pair, 224, 1, 0x16204) && pair->written && ViewBase(pair) == current.root;
		const bool bindings = shape && f->native_owner && o->native_owner && t->native_owner && in->native_owner &&
		                      out->native_owner && x->native_owner && pair->native_owner;
		BoundInterval("flag-to-scan", bound_times.flag, bound_times.scan_input, seq(flags), seq(scan), ViewBase(in));
		// Start at reset even if the scan was issued. Its conditional store may preserve the reset value.
		BoundInterval("reset-to-pair", bound_times.reset, bound_times.pair_input, seq(reset), seq(producer), ViewBase(x));
		BoundInterval("pair-to-consumer", bound_times.pair, end, seq(producer), current.sequence, end.address);
		std::fprintf(stderr, "[980b-bound-audit] result seq=%" PRIu64 " queue=%u launches=%u shape=%u"
		             " native_bindings=%u certified=0 coverage=guest-va-notices\n", current.sequence, current.queue,
		             unsigned(launches), unsigned(shape), unsigned(bindings));
	}
}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
