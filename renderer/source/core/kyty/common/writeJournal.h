#ifndef KYTY_COMMON_WRITEJOURNAL_H_
#define KYTY_COMMON_WRITEJOURNAL_H_

// A ring of what the renderer did to guest memory, for the launches that die on a corrupted guest heap.
//
// The renderer writes into the guest's memory itself (labels, readbacks, register tables), tells the GPU to
// write there, and with shared buffers lets the GPU use guest memory as it is.  When a guest thread faults on a
// wild pointer or aborts, the last million of those events are written to kyty-write-journal-<pid>-<n>.bin in
// the current directory (fps120/journal.py reads it), so that the bytes the guest tripped over can be matched
// to the renderer write that put them there, if one did.  KYTY_WRITE_JOURNAL=0 turns it off.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>

#if defined(_WIN32)
// Declared here so that this header, which the command recorder includes, does not bring in windows.h.
extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentThreadId(void);
extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentProcessId(void);
#endif

namespace Common::WriteJournal {

enum Kind : uint16_t {
	EmulatorWrite = 1, // the renderer wrote these guest bytes; value = the first bytes after the write
	GpuMarked,         // the range was marked as written by the GPU (bound buffer or copy target)
	GpuNoted,          // a device address writer was found to have written the range
	Shared,            // a buffer became guest memory
	Unshared,          // a shared buffer became a copy again
	Unmapped,          // the guest unmapped the range
	Import,            // a chunk of the backing view was imported; address = view offset
	GpuIntoShared,     // the renderer recorded a GPU write into a shared buffer; value = site
	NotedIntoShared,   // a device address writer wrote a shared buffer
	Fault,             // a guest thread faulted on a wild address; address = rip, value = fault address
	Readback,          // GPU bytes were brought back to these guest bytes (the write itself is an EmulatorWrite)
	WriteAfterUnshare, // a write of 4 KiB or more into a range that stopped being shared a moment ago;
	                   // value = bytes it changes, and in the high half how many of those become zero
	WriteSample,       // the same count for one in sixteen of the other large writes
	GuestFault,        // a guest thread took a page fault the renderer resolved; address = rip, value = the
	                   // faulting address, size = 1 for a write.  A fault on a guest thread is delivered on that
	                   // thread's stack, below RSP, where a leaf function of the guest keeps values if it was
	                   // not converted to use a frame: the faults of a thread just before it dies are evidence.
	RedZoneFault,      // an exception was delivered at a rip inside guest code that keeps values below RSP
	                   // (KYTY_REDZONE_RANGES); address = rip, value = the faulting address
};

struct Entry {
	uint64_t address;
	uint64_t value;
	uint64_t ns;
	uint32_t size;
	uint16_t kind;
	uint16_t thread;
};

constexpr uint64_t Count = 1ull << 20;

inline std::atomic<Entry*>   g_entries {nullptr};
inline std::atomic<uint64_t> g_next {0};
inline std::atomic<int>      g_dumps {0};
inline std::atomic<int64_t>  g_last_dump_ns {0};

inline bool Enabled() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_WRITE_JOURNAL");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

inline int64_t Now() noexcept {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline Entry* Entries() noexcept {
	auto* entries = g_entries.load(std::memory_order_acquire);
	if (entries != nullptr) {
		return entries;
	}
	auto* fresh = static_cast<Entry*>(std::calloc(Count, sizeof(Entry)));
	if (fresh == nullptr) {
		return nullptr;
	}
	if (!g_entries.compare_exchange_strong(entries, fresh, std::memory_order_acq_rel)) {
		std::free(fresh);
		return entries;
	}
	return fresh;
}

// The shader whose buffers are being bound on this thread; GpuMarked entries carry it.
inline thread_local uint64_t bound_shader = 0;

inline void Note(Kind kind, uint64_t address, uint64_t size, uint64_t value = 0) noexcept {
	if (!Enabled()) {
		return;
	}
	auto* entries = Entries();
	if (entries == nullptr) {
		return;
	}
	auto& entry   = entries[g_next.fetch_add(1, std::memory_order_relaxed) & (Count - 1)];
	entry.address = address;
	entry.value   = value;
	entry.ns      = static_cast<uint64_t>(Now());
	entry.size    = size > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(size);
	entry.kind    = kind;
#if defined(_WIN32)
	entry.thread = static_cast<uint16_t>(GetCurrentThreadId());
#else
	entry.thread = 0;
#endif
}

// Writes the ring to a file: at most twelve times a process and not twice within a second.  Returns the
// number of the file, or -1 when nothing was written.
inline int Dump(uint64_t rip, uint64_t fault_address) noexcept {
	if (!Enabled()) {
		return -1;
	}
	const auto now  = Now();
	auto       last = g_last_dump_ns.load(std::memory_order_relaxed);
	if ((last != 0 && now - last < 1'000'000'000) || !g_last_dump_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return -1;
	}
	const auto index = g_dumps.fetch_add(1, std::memory_order_relaxed);
	if (index >= 12) {
		return -1;
	}
	Note(Fault, rip, 0, fault_address);
	auto* entries = Entries();
	if (entries == nullptr) {
		return -1;
	}
#if defined(_WIN32)
	char name[96];
	std::snprintf(name, sizeof(name), "kyty-write-journal-%lu-%d.bin", static_cast<unsigned long>(GetCurrentProcessId()), index);
	std::FILE* file = std::fopen(name, "wb");
	if (file == nullptr) {
		return -1;
	}
	const uint64_t next      = g_next.load(std::memory_order_relaxed);
	const uint64_t header[4] = {0x314c4e524a57594bull /* "KYWJRNL1" */, Count, next, static_cast<uint64_t>(now)};
	std::fwrite(header, sizeof(header), 1, file);
	std::fwrite(entries, sizeof(Entry), next < Count ? next : Count, file);
	std::fclose(file);
	std::fprintf(stderr,
	             "[write-journal] a guest thread faulted on 0x%llx at rip 0x%llx: %llu renderer events on guest memory so far, the "
	             "last %llu written to %s\n",
	             static_cast<unsigned long long>(fault_address), static_cast<unsigned long long>(rip),
	             static_cast<unsigned long long>(next), static_cast<unsigned long long>(next < Count ? next : Count), name);
	return index;
#else
	return -1;
#endif
}

// The Vulkan buffers that are guest memory, by handle, so that any command that writes one can be seen.
inline std::mutex                                                   g_shared_mutex;
inline std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> g_shared_buffers;
inline std::atomic<uint32_t>                                        g_shared_count {0};
inline std::atomic<uint64_t>                                        g_into_shared {0};

inline void AddShared(uint64_t handle, uint64_t address, uint64_t size) {
	if (!Enabled()) {
		return;
	}
	std::lock_guard lock(g_shared_mutex);
	g_shared_buffers[handle] = {address, size};
	g_shared_count.store(static_cast<uint32_t>(g_shared_buffers.size()), std::memory_order_relaxed);
}

inline void RemoveShared(uint64_t handle) {
	if (!Enabled()) {
		return;
	}
	std::lock_guard lock(g_shared_mutex);
	g_shared_buffers.erase(handle);
	g_shared_count.store(static_cast<uint32_t>(g_shared_buffers.size()), std::memory_order_relaxed);
}

// The renderer recorded a GPU write into a buffer that is guest memory: the GPU will change the guest's
// bytes when it gets there, whatever the guest has done with them meanwhile.
inline void IntoShared(uint32_t site, uint64_t address, uint64_t size) noexcept {
	if (!Enabled()) {
		return;
	}
	Note(GpuIntoShared, address, size, site);
	const auto seen = g_into_shared.fetch_add(1, std::memory_order_relaxed) + 1;
	if (seen <= 24 || seen % 4096 == 0) {
		std::fprintf(stderr, "[write-journal] GPU write recorded into a shared buffer at site %u: guest 0x%llx, %llu bytes (%llu so far)" "\n",
		             site, static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
		             static_cast<unsigned long long>(seen));
	}
}

inline void CheckDestination(uint64_t handle, uint32_t site, uint64_t offset, uint64_t size) noexcept {
	if (g_shared_count.load(std::memory_order_relaxed) == 0) {
		return;
	}
	uint64_t address = 0;
	{
		std::lock_guard lock(g_shared_mutex);
		const auto      it = g_shared_buffers.find(handle);
		if (it == g_shared_buffers.end()) {
			return;
		}
		address = it->second.first;
	}
	IntoShared(site, address + offset, size);
}

// Every 4 KiB page whose protection the renderer has ever taken away (read only or no access), one bit each,
// in blocks of a GiB made when first needed.
inline std::atomic<std::atomic<uint64_t>*> g_protected[1024];

inline void NoteProtected(uint64_t address, uint64_t size) noexcept {
	if (size == 0 || !Enabled()) {
		return;
	}
	for (uint64_t page = address >> 12, last = (address + size - 1) >> 12; page <= last; page++) {
		const auto block = page >> 18;
		if (block >= 1024) {
			return;
		}
		auto* bits = g_protected[block].load(std::memory_order_acquire);
		if (bits == nullptr) {
			auto* fresh = static_cast<std::atomic<uint64_t>*>(std::calloc(4096, sizeof(std::atomic<uint64_t>)));
			if (fresh == nullptr) {
				return;
			}
			if (g_protected[block].compare_exchange_strong(bits, fresh, std::memory_order_acq_rel)) {
				bits = fresh;
			} else {
				std::free(fresh);
			}
		}
		bits[(page & 0x3ffff) >> 6].fetch_or(uint64_t {1} << (page & 63), std::memory_order_relaxed);
	}
}

inline bool EverProtected(uint64_t address) noexcept {
	const auto page  = address >> 12;
	const auto block = page >> 18;
	if (block >= 1024) {
		return false;
	}
	const auto* bits = g_protected[block].load(std::memory_order_acquire);
	return bits != nullptr && (bits[(page & 0x3ffff) >> 6].load(std::memory_order_relaxed) >> (page & 63) & 1) != 0;
}

// The ranges that stopped being shared in the last two seconds.
struct Unshare {
	std::atomic<uint64_t> address {0};
	std::atomic<uint64_t> size {0};
	std::atomic<int64_t>  ns {0};
};
inline Unshare               g_unshares[64];
inline std::atomic<uint32_t> g_unshare_next {0};

inline void NoteUnshared(uint64_t address, uint64_t size) noexcept {
	if (!Enabled()) {
		return;
	}
	Note(Unshared, address, size);
	auto& slot = g_unshares[g_unshare_next.fetch_add(1, std::memory_order_relaxed) % 64];
	slot.size.store(0, std::memory_order_relaxed);
	slot.address.store(address, std::memory_order_relaxed);
	slot.ns.store(Now(), std::memory_order_relaxed);
	slot.size.store(size, std::memory_order_release);
}

// Milliseconds since a range overlapping this one stopped being shared, or a negative number.
inline double SinceUnshared(uint64_t address, uint64_t size) noexcept {
	if (g_unshare_next.load(std::memory_order_relaxed) == 0) {
		return -1.0;
	}
	const auto now  = Now();
	double     best = -1.0;
	for (const auto& slot: g_unshares) {
		const auto bytes = slot.size.load(std::memory_order_acquire);
		const auto begin = slot.address.load(std::memory_order_relaxed);
		const auto age   = now - slot.ns.load(std::memory_order_relaxed);
		if (bytes != 0 && age < 2'000'000'000 && begin < address + size && address < begin + bytes) {
			const auto ms = static_cast<double>(age) / 1e6;
			best          = best < 0 || ms < best ? ms : best;
		}
	}
	return best;
}

struct AuditTotals {
	std::atomic<uint64_t> writes {0}, bytes {0}, changed {0}, zeroed {0};
};
inline AuditTotals g_audit_after, g_audit_sample;

// What a large renderer write is about to do to guest memory: called before the write with the bytes
// guest memory holds and the bytes that replace them.
inline void AuditWrite(uint64_t address, const uint8_t* current, const uint8_t* fresh, uint64_t size) noexcept {
	static std::atomic<uint64_t> seen {0};
	const auto                   since = SinceUnshared(address, size);
	if (since < 0 && (seen.fetch_add(1, std::memory_order_relaxed) & 15u) != 0) {
		return;
	}
	uint64_t changed = 0, zeroed = 0;
	for (uint64_t i = 0; i < size; i++) {
		if (current[i] != fresh[i]) {
			changed++;
			zeroed += fresh[i] == 0 ? 1 : 0;
		}
	}
	auto& totals = since >= 0 ? g_audit_after : g_audit_sample;
	totals.bytes.fetch_add(size, std::memory_order_relaxed);
	totals.changed.fetch_add(changed, std::memory_order_relaxed);
	totals.zeroed.fetch_add(zeroed, std::memory_order_relaxed);
	const auto count = totals.writes.fetch_add(1, std::memory_order_relaxed) + 1;
	Note(since >= 0 ? WriteAfterUnshare : WriteSample, address, size, changed | (zeroed << 32));
	if (since >= 0 && (count <= 40 || count % 256 == 0)) {
		const auto& other = g_audit_sample;
		const auto  base  = other.bytes.load(std::memory_order_relaxed);
		std::fprintf(stderr,
		             "[unshare-audit] write of %llu bytes to 0x%llx, %.1f ms after the range stopped being shared: changes %llu "
		             "bytes of guest memory, %llu of them to zero (other large writes so far change %.1f%% of their bytes, %.1f%% "
		             "to zero; %llu such writes after an unshare so far)" "\n",
		             static_cast<unsigned long long>(size), static_cast<unsigned long long>(address), since,
		             static_cast<unsigned long long>(changed), static_cast<unsigned long long>(zeroed),
		             base != 0 ? 100.0 * static_cast<double>(other.changed.load(std::memory_order_relaxed)) / static_cast<double>(base) : 0.0,
		             base != 0 ? 100.0 * static_cast<double>(other.zeroed.load(std::memory_order_relaxed)) / static_cast<double>(base) : 0.0,
		             static_cast<unsigned long long>(count));
	}
}

template <class Handle>
inline uint64_t Bits(Handle handle) noexcept {
	uint64_t bits = 0;
	static_assert(sizeof(handle) == sizeof(bits));
	std::memcpy(&bits, &handle, sizeof(bits));
	return bits;
}

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
