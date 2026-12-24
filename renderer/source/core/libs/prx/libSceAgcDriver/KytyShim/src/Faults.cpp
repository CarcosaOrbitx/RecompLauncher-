#include "common/writeJournal.h"
#include "prx/libSceAgcDriver/KytyShim/src/Faults.hpp"
#include "prx/libSceAgcDriver/KytyShim/src/MemoryShim.hpp"

#include "common/debugCounters.h"
#include "common/frameCensus.h"
#include "graphics/host_gpu/renderer/cache/execReadTrace.h"
#include "common/guardedCopy.h"
#include "WriteSiteCensus.hpp"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "kernel/memory.h"
#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/GuestWriteWatch.hpp"

#include "prx/libSceAgcDriver/KytyShim/src/FaultReplay.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <optional>
#ifdef _WIN32
#include <windows.h>
#else
#include <csignal>
#include <ucontext.h>
#endif

#if !defined(ANYPS5_KYTY)
#error "KytyShim is built only with ANYPS5_GPU_BACKEND=kyty"
#endif

namespace KytyShim {
namespace {

using GpuAccess = Libs::Graphics::PageFaultAccess;

#ifdef _WIN32
using FaultContext = CONTEXT;

void CompleteWalkerLoad(FaultContext& context, std::uint32_t length, std::uint32_t value) {
    context.Rax = value;
    context.Rip += length;
}

void RearmGuardPage(std::uintptr_t address) {
    MEMORY_BASIC_INFORMATION page{};
    if (VirtualQuery(reinterpret_cast<const void*>(address), &page, sizeof(page)) != sizeof(page) || page.State != MEM_COMMIT || (page.Protect & PAGE_GUARD) != 0) return;
    DWORD previous = 0;
    VirtualProtect(page.BaseAddress, 1, page.Protect | PAGE_GUARD, &previous);
}

std::atomic<bool> g_single_step_ready {false};
#else
using FaultContext = ucontext_t;

constexpr std::uint64_t PageFaultWrite = 1u << 1;
constexpr std::uint64_t PageFaultFetch = 1u << 4;

GpuAccess DecodeAccess(const ucontext_t& context) {
    const auto error = static_cast<std::uint64_t>(context.uc_mcontext.gregs[REG_ERR]);
    if ((error & PageFaultFetch) != 0) return GpuAccess::Execute;
    if ((error & PageFaultWrite) != 0) return GpuAccess::Write;
    return GpuAccess::Read;
}

void CompleteWalkerLoad(FaultContext& context, std::uint32_t length, std::uint32_t value) {
    context.uc_mcontext.gregs[REG_RAX] = static_cast<greg_t>(value);
    context.uc_mcontext.gregs[REG_RIP] += static_cast<greg_t>(length);
}

struct sigaction g_previous_trap {};
bool             g_trap_installed = false;
#endif

bool SwitchOn(const char* name) {
    const char* value = std::getenv(name);
#ifdef _WIN32
    return value != nullptr && value[0] == '1';
#else
    return value == nullptr || value[0] != '0';
#endif
}

bool ReplayReady() {
#ifdef _WIN32
    const bool stepping = g_single_step_ready.load(std::memory_order_acquire);
#else
    const bool stepping = g_trap_installed;
#endif
    return stepping && !FaultReplay::g_broken.load(std::memory_order_relaxed) && !Libs::Graphics::GuestGpu::IsGpuThread() &&
           !Libs::Graphics::GuestGpu::IsCommandProcessorThread();
}

bool ReplayEnabled() {
    static const bool on = SwitchOn("KYTY_REPLAY_GPU_PAGE_READS");
    return on && ReplayReady();
}

bool TryReplayOnBacking(FaultContext& context, std::uint64_t address) {
    namespace Memory = Libs::LibKernel::Memory;
    if (!ReplayEnabled()) return false;
    const auto replayable = [](std::uint64_t ea, std::uint64_t size) { return Memory::ReplayableGpuRead(ea, size); };
    const auto backing    = [](std::uint64_t ea, std::uint64_t size) { return Memory::FindBackingPointer(ea, size); };
    if (!FaultReplay::Start(context, address, replayable, backing)) return false;
    Memory::NoteReplayedGpuRead();
    return true;
}

bool ReplayAfterReadbackEnabled() {
    static const bool on = SwitchOn("KYTY_REPLAY_AFTER_READBACK");
    return on && ReplayReady();
}

void FinishReplayAfterReadback(FaultContext& context, std::uint64_t address) {
    namespace Memory = Libs::LibKernel::Memory;
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
    if (!Memory::TakeReplayAfterReadback(&begin, &end)) return;
    const auto replayable = [begin, end](std::uint64_t ea, std::uint64_t size) {
        return ea + size <= end && (ea >= begin || Memory::ReplayableGpuRead(ea, begin - ea)) && !Memory::TextureGpuModified(ea, size);
    };
    const auto backing = [](std::uint64_t ea, std::uint64_t size) { return Memory::FindBackingPointer(ea, size); };
    Memory::FinishReplayAfterReadback(FaultReplay::Start(context, address, replayable, backing));
}

#ifndef _WIN32
void OnTrap(int signal, siginfo_t* info, void* native) {
    if (native != nullptr && FaultReplay::Finish(*static_cast<ucontext_t*>(native))) return;
    if ((g_previous_trap.sa_flags & SA_SIGINFO) != 0) {
        if (g_previous_trap.sa_sigaction != nullptr) {
            g_previous_trap.sa_sigaction(signal, info, native);
            return;
        }
    } else if (g_previous_trap.sa_handler == SIG_IGN) {
        return;
    } else if (g_previous_trap.sa_handler != SIG_DFL && g_previous_trap.sa_handler != nullptr) {
        g_previous_trap.sa_handler(signal);
        return;
    }
    ::signal(SIGTRAP, SIG_DFL);
    ::raise(SIGTRAP);
}
#endif

bool PrepareHostWrite(std::uintptr_t address, std::size_t bytes) {
    return Libs::LibKernel::Memory::TryPrepareHostWrite(address, bytes);
}

struct MODULEINFO_LITE {
    std::uintptr_t size = 0;
};

bool ResolveFault(FaultContext& context, GpuAccess access, std::uint64_t address, std::uint64_t rip) {
    namespace Memory = Libs::LibKernel::Memory;
    namespace Walker = Libs::Graphics::ShaderRecompiler::IR;
    if (access == GpuAccess::Read) {
        if (const auto length = Walker::SrtWalkerLoadLength(rip); length != 0) {
            std::uint32_t value = 0;
            if (Memory::MayFaultOnGpuRead(address, sizeof(value)) && Memory::TryReadAroundGpuWrites(address, &value, sizeof(value))) {
                CompleteWalkerLoad(context, length, value);
                return true;
            }
        }
    }
    if (const auto length = Walker::SrtWalkerAheadLoadLength(rip, address); length != 0) {
        CompleteWalkerLoad(context, length, 0);
        return true;
    }
    if (access == GpuAccess::Read && TryReplayOnBacking(context, address)) {
        return true;
    }
#if defined(_WIN32)
    if (access == GpuAccess::Read && Libs::Graphics::GuestGpu::IsGpuThread()) {
        // Diagnostic: where the execution thread reads guest memory the GPU has written and has to wait.
        static const bool census = [] {
            const char* value = std::getenv("KYTY_FRAME_CENSUS");
            return value != nullptr && value[0] == '1';
        }();
        static std::uint64_t seen = 0;
        if (census && (++seen <= 6 || seen % 2048 == 0)) {
            const auto base = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(L"kyty_gpu.prx"));
            void*      frames[12] {};
            const auto count = CaptureStackBackTrace(0, 12, frames, nullptr);
            std::fprintf(stderr, "[own-fault] address 0x%llx rip +0x%llx stack", static_cast<unsigned long long>(address),
                         static_cast<unsigned long long>(rip - base));
            (void)count;
            // Return addresses into the renderer on the faulting thread's stack.
            MODULEINFO_LITE module {};
            module.size = 0x2000000;
            const auto* stack = reinterpret_cast<const std::uintptr_t*>(context.Rsp);
            for (unsigned i = 0; i < 96; ++i) {
                const auto value = stack[i];
                if (value >= base && value < base + module.size) {
                    std::fprintf(stderr, " [%u]+0x%llx", i, static_cast<unsigned long long>(value - base));
                }
            }
            std::fprintf(stderr, "\n");
        }
    }
#endif
    const bool after = access == GpuAccess::Read && ReplayAfterReadbackEnabled();
    if (after) Memory::AllowReplayAfterReadback();
#ifdef _WIN32
    namespace ReadTrace = Libs::Graphics::ExecReadTrace;
    std::optional<ReadTrace::Sample> sample;
    std::uint64_t read_start = 0;
    if (access == GpuAccess::Read && ReadTrace::Enabled() && Libs::Graphics::GuestGpu::IsGpuThread()) {
        static thread_local uint64_t ordinal = 0;
        if (++ordinal <= 16 || ordinal % 16 == 0) {
            sample.emplace(Walker::SrtWalkerLoadLength(rip) ? 4 : 1);
            read_start = Common::FrameCensus::Now();
        }
    }
#endif
    const bool handled = Memory::HandleGpuFault(access, address);
#ifdef _WIN32
    if (sample) {
        const auto end = Common::FrameCensus::Now();
        if (handled && end - read_start >= 2'000'000) {
            std::fprintf(stderr, "[exec-read] pid=%lu tid=%lu start_ns=%llu end_ns=%llu addr=0x%llx "
                         "rip=0x%llx bytes=%llu path=%s host=%llu transfer=%llu dirty=%llu pending=%llu "
                         "current=%llu write=%llu wait=%llu writer=0x%llx note_begin=0x%llx note_end=0x%llx note_tick=%llu "
                         "writer_seq=%llu writer_cs=0x%llx writer_cb=0x%llx slot=%u pc=%u write_kind=%u\n",
                         GetCurrentProcessId(), GetCurrentThreadId(), read_start, end, address, rip, sample->bytes,
                         sample->path, sample->host, sample->copy_bytes, sample->dirty, sample->pending,
                         sample->current_tick, sample->write_tick, sample->wait_tick, sample->writer, sample->note_begin,
                         sample->note_end, sample->note_tick, sample->writer_seq, sample->writer_cs, sample->writer_cb,
                         sample->writer_slot, sample->writer_pc, sample->write_kind);
        }
    }
#endif
    if (handled) {
        if (access == GpuAccess::Read && Libs::Graphics::GuestGpu::IsGpuThread() && Walker::SrtWalkerLoadLength(rip) != 0) {
            // A word the resolver loaded after waiting for the GPU: its value goes to the history of GPU
            // written bytes, like the words the validation reads.
            std::uint32_t loaded = 0;
            if (Memory::TryReadBacking(address, &loaded, sizeof(loaded))) {
                Memory::NoteGpuBytesRead(address, &loaded, sizeof(loaded));
            }
        }
#if defined(_WIN32)
        if (access == GpuAccess::Write && SarosWriteSiteCensus::Sample() &&
            !Libs::Graphics::GuestGpu::IsGpuThread() && !Libs::Graphics::GuestGpu::IsCommandProcessorThread()) {
            SarosWriteSiteCensus::Add(rip);
        }
#endif
        Common::DebugCounters::Add(Common::DebugCounters::Counter::GpuFaults);
        if (after) FinishReplayAfterReadback(context, address);
        return true;
    }
    if (after) FinishReplayAfterReadback(context, address);
    if (const auto length = Walker::SrtWalkerLoadLength(rip); length != 0) {
        CompleteWalkerLoad(context, length, 0);
        return true;
    }
    return false;
}

}

#ifdef _WIN32
// First in the chain of exception handlers, and only looking: an access violation on an address no guest
// mapping can have (below the image, or not canonical, which Windows reports as all ones; a guest abort()
// arrives so too) is a guest thread dying on a wild pointer.  The journal of renderer writes is saved then.
// The guest memory a dying thread was looking at: the pages at its registers with one on each side, and every
// page that a word of those points into, so that a chain can be followed to the damaged word afterwards.
// File: "KYKWMEM1", register count, registers (rax rbx rcx rdx rsi rdi rbp rsp r8..r15 rip, fault address),
// then {page address, 4096, bytes} records.
static void SnapshotWildFault(const CONTEXT& context, int index, std::uint64_t fault_address) {
    namespace Memory = Libs::LibKernel::Memory;
    static std::atomic_flag busy = ATOMIC_FLAG_INIT;
    if (busy.test_and_set()) return;
    constexpr std::uint64_t Page     = 4096;
    constexpr std::size_t   MaxPages = 1536;
    static std::uint64_t    seen[MaxPages];
    static std::uint8_t     bytes[Page];
    static std::uint8_t     first[Page];
    std::size_t             count = 0;
    char                    name[96];
    std::snprintf(name, sizeof(name), "kyty-wild-fault-%lu-%d.mem", static_cast<unsigned long>(GetCurrentProcessId()), index);
    std::FILE* file = std::fopen(name, "wb");
    if (file == nullptr) {
        busy.clear();
        return;
    }
    const std::uint64_t registers[18] = {context.Rax, context.Rbx, context.Rcx, context.Rdx, context.Rsi, context.Rdi,
                                         context.Rbp, context.Rsp, context.R8,  context.R9,  context.R10, context.R11,
                                         context.R12, context.R13, context.R14, context.R15, context.Rip, fault_address};
    const std::uint64_t header[2]     = {0x314d454d574b594bull, 18};
    std::fwrite(header, sizeof(header), 1, file);
    std::fwrite(registers, sizeof(registers), 1, file);
    const auto read = [](std::uint64_t page, std::uint8_t* out) {
        if (page < 0x400000 || page >= 0x0000800000000000ull) return false;
        if (Memory::TryReadBacking(page, out, Page)) return true;
        SIZE_T got = 0;
        return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(page), out, Page, &got) != 0 && got == Page;
    };
    const auto take = [&](std::uint64_t address) {
        const auto page = address & ~(Page - 1);
        if (count >= MaxPages) return;
        for (std::size_t i = 0; i < count; i++) {
            if (seen[i] == page) return;
        }
        if (!read(page, bytes)) return;
        seen[count++] = page;
        // Bit 32 of the size word: the renderer has taken write access from this page at some time.
        const std::uint64_t record[2] = {page, Page | (Common::WriteJournal::EverProtected(page) ? std::uint64_t {1} << 32 : 0)};
        std::fwrite(record, sizeof(record), 1, file);
        std::fwrite(bytes, Page, 1, file);
    };
    for (const auto value : registers) {
        take(value - Page);
        take(value);
        take(value + Page);
    }
    const auto direct = count;
    for (std::size_t i = 0; i < direct && count < MaxPages; i++) {
        if (!read(seen[i], first)) continue;
        for (std::size_t at = 0; at < Page; at += 8) {
            std::uint64_t word = 0;
            std::memcpy(&word, first + at, sizeof(word));
            if (word >= 0x1000000000ull && word < 0x4000000000ull) take(word);
        }
    }
    std::fclose(file);
    std::fprintf(stderr, "[write-journal] %zu pages of guest memory around the fault saved to %s" "\n", count, name);
    busy.clear();
}

// KYTY_REDZONE_RANGES=file: lines of "begin end" in hexadecimal, the address ranges of guest routines that keep
// values below RSP although the image is marked as converted (fps120/redzone_scan.py lists them).  Windows
// delivers an exception on the faulting thread's own stack, right below RSP, so an exception taken inside such
// a routine overwrites those values.  Each one is counted, journaled and, for the first ones, printed.
static std::uint64_t*            g_redzone_ranges = nullptr;
static std::size_t               g_redzone_count  = 0;
static std::atomic<std::uint64_t> g_redzone_faults {0};

static void LoadRedZoneRanges() {
    const char* path = std::getenv("KYTY_REDZONE_RANGES");
    if (path == nullptr || path[0] == 0 || g_redzone_ranges != nullptr) return;
    std::FILE* file = std::fopen(path, "r");
    if (file == nullptr) {
        std::fprintf(stderr, "[red-zone] cannot read %s" "\n", path);
        return;
    }
    constexpr std::size_t Max = 65536;
    auto*                 ranges = static_cast<std::uint64_t*>(std::calloc(Max * 2, sizeof(std::uint64_t)));
    std::size_t           count  = 0;
    unsigned long long    begin = 0, end = 0;
    while (ranges != nullptr && count < Max && std::fscanf(file, "%llx %llx", &begin, &end) == 2) {
        ranges[count * 2]     = begin;
        ranges[count * 2 + 1] = end;
        count++;
    }
    std::fclose(file);
    g_redzone_count  = count;
    g_redzone_ranges = ranges;
    std::fprintf(stderr, "[red-zone] watching %zu ranges of guest code that keeps values below RSP" "\n", count);
}

static void NoteRedZoneFault(const EXCEPTION_POINTERS* exception) {
    const auto  rip   = static_cast<std::uint64_t>(exception->ContextRecord->Rip);
    std::size_t low = 0, high = g_redzone_count;
    while (low < high) {
        const auto middle = low + (high - low) / 2;
        if (rip < g_redzone_ranges[middle * 2]) high = middle;
        else if (rip >= g_redzone_ranges[middle * 2 + 1]) low = middle + 1;
        else {
            const auto address = exception->ExceptionRecord->NumberParameters >= 2
                                     ? static_cast<std::uint64_t>(exception->ExceptionRecord->ExceptionInformation[1])
                                     : 0;
            Common::WriteJournal::Note(Common::WriteJournal::RedZoneFault, rip, exception->ExceptionRecord->ExceptionCode, address);
            const auto seen = g_redzone_faults.fetch_add(1, std::memory_order_relaxed) + 1;
            if (seen <= 40 || seen % 1024 == 0) {
                std::fprintf(stderr,
                             "[red-zone] exception 0x%08lx delivered at rip 0x%llx, inside a routine that keeps values below RSP "
                             "(0x%llx to 0x%llx), on address 0x%llx, rsp 0x%llx, thread %lu (%llu so far)" "\n",
                             static_cast<unsigned long>(exception->ExceptionRecord->ExceptionCode), static_cast<unsigned long long>(rip),
                             static_cast<unsigned long long>(g_redzone_ranges[middle * 2]),
                             static_cast<unsigned long long>(g_redzone_ranges[middle * 2 + 1]), static_cast<unsigned long long>(address),
                             static_cast<unsigned long long>(exception->ContextRecord->Rsp), static_cast<unsigned long>(GetCurrentThreadId()),
                             static_cast<unsigned long long>(seen));
            }
            return;
        }
    }
}

// Saros measures command sizes by letting libSceAgc write into one static scratch buffer: its allocation callback (0x5822f4)
// adds up the dwords and hands out the same 0x200 dwords at 0x97d7560 every time. Several threads do that at once, so the
// packet a thread has just written there may already be another thread's. The content is never used, but this runtime's
// patch functions check it and throw ("not a WRITE_DATA packet"): the game died in about one of ten loads (18.12.2026).
// Inside the scratch buffer the four functions of that routine therefore succeed without looking; elsewhere nothing changes.
namespace ScratchPackets {

constexpr std::uint64_t Begin = 0x97d7560, End = Begin + 0x200 * 4;

using Patch   = int(__attribute__((sysv_abi)) *)(std::uint32_t*, std::uint64_t);
using Payload = int(__attribute__((sysv_abi)) *)(std::uint64_t*, std::uint32_t*, int);

static Payload g_payload = nullptr;
static Patch   g_patches[3] {};

static bool Inside(const std::uint32_t* packet) noexcept {
    const auto address = reinterpret_cast<std::uint64_t>(packet);
    return address >= Begin && address < End;
}

__attribute__((sysv_abi)) static int PayloadAddress(std::uint64_t* out, std::uint32_t* packet, int type) {
    if (out == nullptr || !Inside(packet)) return g_payload(out, packet, type);
    *out = reinterpret_cast<std::uint64_t>(packet + 1);
    return 0;
}

template <int Index>
__attribute__((sysv_abi)) static int PatchAddress(std::uint32_t* packet, std::uint64_t address) {
    return Inside(packet) ? 0 : g_patches[Index](packet, address);
}

}

// "Could not decompress shader group with Oodle" (group 252, twice in about 45 starts on 18.12.2026): the game gives up at
// the first failure although the same group unpacks in nearly every start. Its one call (0x9266ef) goes through here: a
// failure is tried again, first as it is, then from a private copy into a private buffer, and reported with what changed.
namespace ShaderUnpack {

constexpr std::uint64_t CallSite = 0x9266ef, Target = 0x9246c8;
using Uncompress = bool(__attribute__((sysv_abi)) *)(std::uint64_t name, std::uint8_t* out, std::uint64_t size, const std::uint8_t* in, std::uint64_t packed, std::uint64_t flags, std::uint64_t window);

static std::uint64_t Digest(const std::uint8_t* bytes, std::uint64_t size) noexcept {
    std::uint64_t value = 0xcbf29ce484222325ull;
    for (std::uint64_t i = 0; i < size; i++) value = (value ^ bytes[i]) * 0x100000001b3ull;
    return value;
}

__attribute__((sysv_abi, noinline)) static bool Retry(std::uint64_t name, std::uint8_t* out, std::uint64_t size, const std::uint8_t* in, std::uint64_t packed, std::uint64_t flags, std::uint64_t window) {
    const auto original = reinterpret_cast<Uncompress>(Target);
    const auto before   = Digest(in, packed);
    std::fprintf(stderr, "[shader-unpack] failed: in 0x%llx packed %llu out 0x%llx size %llu digest %016llx thread %lu\n", reinterpret_cast<unsigned long long>(in),
                 static_cast<unsigned long long>(packed), reinterpret_cast<unsigned long long>(out), static_cast<unsigned long long>(size), static_cast<unsigned long long>(before), GetCurrentThreadId());
    std::fflush(stderr);
    for (int attempt = 1; attempt <= 60; attempt++) {
        Sleep(attempt < 10 ? 1 : 10);
        bool ok = false;
        const bool copy = attempt % 2 == 0;
        if (!copy) {
            ok = original(name, out, size, in, packed, flags, window);
        } else {
            auto* const memory = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, size + packed + 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (memory == nullptr) continue;
            auto* const source = memory + ((size + 0xfff) & ~0xfffull);
            std::memcpy(source, in, packed);
            ok = original(name, memory, size, source, packed, flags, window);
            if (ok) std::memcpy(out, memory, size);
            VirtualFree(memory, 0, MEM_RELEASE);
        }
        if (ok) {
            const auto after = Digest(in, packed);
            std::fprintf(stderr, "[shader-unpack] recovered at attempt %d (%s), input %s (digest %016llx)\n", attempt, copy ? "private copy" : "same buffers",
                         after == before ? "unchanged" : "CHANGED", static_cast<unsigned long long>(after));
            std::fflush(stderr);
            return true;
        }
    }
    std::fprintf(stderr, "[shader-unpack] given up, digest now %016llx, first bytes %02x %02x %02x %02x\n", static_cast<unsigned long long>(Digest(in, packed)), in[0], in[1], in[2], in[3]);
    std::fflush(stderr);
    return false;
}

// Windows exception delivery writes EXCEPTION_RECORD + CONTEXT directly onto the thread's stack below RSP, corrupting
// Oodle's System V red-zone variables if any guest page of `in` or `out` takes a GPU page-protection fault while RIP is
// inside Oodle (0x9246c8). Unpacking from/into isolated host PAGE_READWRITE memory (with 64-byte SIMD tail padding and
// pre-touched stack) keeps all guest page faults inside MS-ABI memcpy/PrepareHostWrite and out of Oodle's red zone.
struct HostScratch {
    std::uint8_t* memory   = nullptr;
    std::size_t   capacity = 0;

    ~HostScratch() {
        if (memory != nullptr) VirtualFree(memory, 0, MEM_RELEASE);
    }

    std::uint8_t* Ensure(std::size_t need) noexcept {
        if (need <= capacity) return memory;
        if (memory != nullptr) VirtualFree(memory, 0, MEM_RELEASE);
        const std::size_t alloc = (need + 0xffffu) & ~std::size_t {0xffffu};
        memory                  = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, alloc, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        capacity                = memory != nullptr ? alloc : 0;
        return memory;
    }
};

__attribute__((ms_abi, noinline)) static void TouchOodleStack() noexcept {
    volatile std::uint8_t probe[8192];
    probe[0]    = 0;
    probe[4096] = 0;
    probe[8191] = 0;
}

__attribute__((ms_abi, noinline)) static bool UnpackIsolated(std::uint64_t name, std::uint8_t* out, std::uint64_t size, const std::uint8_t* in, std::uint64_t packed, std::uint64_t flags, std::uint64_t window) {
    if (out == nullptr || in == nullptr || size == 0 || packed == 0 || size > (1ull << 28) || packed > (1ull << 28)) {
        return false;
    }
    static thread_local HostScratch scratch;
    const std::size_t out_span = static_cast<std::size_t>((size + 64 + 0xfffull) & ~0xfffull);
    const std::size_t need     = out_span + static_cast<std::size_t>(packed) + 64 + 0x1000;
    auto* const       host_out = scratch.Ensure(need);
    if (host_out == nullptr) return false;
    auto* const host_in = host_out + out_span;
    // Read straight from the second (backing) view first so a recycled direct-memory page that still carries stale
    // GPU PAGE_NOACCESS tracking cannot trigger HandleGpuFault(Read) and splat old GPU buffer bytes over the freshly
    // loaded Oodle stream (caught in fi11_combo_q1_1 write-journal 0x89ccc0 on 0x3042a80000).
    const auto in_addr  = reinterpret_cast<std::uintptr_t>(in);
    const auto out_addr = reinterpret_cast<std::uintptr_t>(out);
    if (!Libs::LibKernel::Memory::TryReadBacking(in_addr, host_in, packed)) {
        std::memcpy(host_in, in, static_cast<std::size_t>(packed));
    }
    std::memset(host_in + packed, 0, 64);
    TouchOodleStack();
    const bool ok = reinterpret_cast<Uncompress>(Target)(name, host_out, size, host_in, packed, flags, window);
    if (ok) {
        if (!Libs::LibKernel::Memory::TryPrepareHostOverwrite(out_addr, size)) {
            PrepareHostWrite(out_addr, static_cast<std::size_t>(size));
        }
        std::memcpy(out, host_out, static_cast<std::size_t>(size));
    }
    return ok;
}

__attribute__((sysv_abi)) static bool Checked(std::uint64_t name, std::uint8_t* out, std::uint64_t size, const std::uint8_t* in, std::uint64_t packed, std::uint64_t flags, std::uint64_t window) {
    static std::atomic<bool> told {false};
    const bool first = !told.exchange(true);
    if (UnpackIsolated(name, out, size, in, packed, flags, window)) {
        if (first) std::fprintf(stderr, "[shader-unpack] first group (isolated host buffer: ok)\n");
        return true;
    }
    if (first) std::fprintf(stderr, "[shader-unpack] first group (isolated host buffer fell back)\n");
    TouchOodleStack();
    if (reinterpret_cast<Uncompress>(Target)(name, out, size, in, packed, flags, window)) return true;
    return Retry(name, out, size, in, packed, flags, window);
}

static void Install() {
    auto* const  call = reinterpret_cast<std::uint8_t*>(CallSite);
    std::int32_t distance = 0;
    std::memcpy(&distance, call + 1, sizeof(distance));
    if (call[0] != 0xe8 || CallSite + 5 + distance != Target) {
        std::fprintf(stderr, "[shader-unpack] not installed: unexpected code\n");
        return;
    }
    // A near call reaches 2 GB and nothing can be allocated that close, so the jump to this library goes into the filler
    // (int3) between two functions of the game.
    constexpr std::uint8_t Jump[6] = {0xff, 0x25, 0, 0, 0, 0};
    constexpr std::size_t  Need    = sizeof(Jump) + sizeof(std::uint64_t);
    std::uint8_t*          jump    = nullptr;
    std::size_t            filler  = 0;
    for (auto* at = reinterpret_cast<std::uint8_t*>(0x45b000); at < reinterpret_cast<std::uint8_t*>(0x934000); at++) {
        filler = *at == 0xcc ? filler + 1 : 0;
        if (filler > Need) {
            jump = at - Need + 1;
            break;
        }
    }
    DWORD before = 0;
    if (jump == nullptr || !VirtualProtect(jump, Need, PAGE_EXECUTE_READWRITE, &before)) {
        std::fprintf(stderr, "[shader-unpack] not installed: no room for the jump (error %lu)\n", GetLastError());
        return;
    }
    const auto target = reinterpret_cast<std::uint64_t>(&Checked);
    std::memcpy(jump, Jump, sizeof(Jump));
    std::memcpy(jump + sizeof(Jump), &target, sizeof(target));
    VirtualProtect(jump, Need, before, &before);
    FlushInstructionCache(GetCurrentProcess(), jump, Need);
    distance = static_cast<std::int32_t>(reinterpret_cast<std::int64_t>(jump) - static_cast<std::int64_t>(CallSite + 5));
    if (!VirtualProtect(call, 5, PAGE_EXECUTE_READWRITE, &before)) {
        std::fprintf(stderr, "[shader-unpack] not installed (error %lu)\n", GetLastError());
        return;
    }
    std::memcpy(call + 1, &distance, sizeof(distance));
    VirtualProtect(call, 5, before, &before);
    FlushInstructionCache(GetCurrentProcess(), call, 5);
    std::fprintf(stderr, "[shader-unpack] installed\n");
}

}

// Only for the one build of the game whose code is known; every other one stays untouched. Memory only, no file changes.
void InstallPacketCheck() {
    constexpr std::uint64_t Stubs    = 0x7388c10, Slots = 0x931ef10;
    constexpr std::uint8_t  Callback[] = {0x55, 0x48, 0x89, 0xe5, 0x81, 0xfe, 0x00, 0x02, 0x00, 0x00};
    static bool             done     = false;
    const auto readable = [](std::uint64_t address) {
        MEMORY_BASIC_INFORMATION page {};
        return VirtualQuery(reinterpret_cast<const void*>(address), &page, sizeof(page)) == sizeof(page) && page.State == MEM_COMMIT && (page.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;
    };
    if (done || !readable(0x5822f4) || !readable(Stubs) || !readable(Slots) || std::memcmp(reinterpret_cast<const void*>(0x5822f4), Callback, sizeof(Callback)) != 0) return;
    auto* const slots = reinterpret_cast<void**>(Slots);
    for (std::uint64_t i = 0; i < 4; i++) {
        const auto* stub     = reinterpret_cast<const std::uint8_t*>(Stubs + 16 * i);
        std::int32_t distance = 0;
        std::memcpy(&distance, stub + 2, sizeof(distance));
        HMODULE module = nullptr;
        wchar_t name[MAX_PATH] {};
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(slots[i]), &module);
        if (stub[0] != 0xff || stub[1] != 0x25 || Stubs + 16 * i + 6 + distance != Slots + 8 * i || module == nullptr || GetModuleFileNameW(module, name, MAX_PATH) == 0 ||
            std::wcsstr(name, L"libSceAgc.prx") == nullptr) {
            std::fprintf(stderr, "[scratch-packets] not installed: import %llu is not the expected one\n", static_cast<unsigned long long>(i));
            return;
        }
    }
    DWORD before = 0;
    if (!VirtualProtect(slots, 4 * sizeof(*slots), PAGE_READWRITE, &before)) return;
    ScratchPackets::g_payload = reinterpret_cast<ScratchPackets::Payload>(slots[0]);
    for (int i = 0; i < 3; i++) ScratchPackets::g_patches[i] = reinterpret_cast<ScratchPackets::Patch>(slots[i + 1]);
    slots[0] = reinterpret_cast<void*>(&ScratchPackets::PayloadAddress);
    slots[1] = reinterpret_cast<void*>(&ScratchPackets::PatchAddress<0>);
    slots[2] = reinterpret_cast<void*>(&ScratchPackets::PatchAddress<1>);
    slots[3] = reinterpret_cast<void*>(&ScratchPackets::PatchAddress<2>);
    VirtualProtect(slots, 4 * sizeof(*slots), before, &before);
    done = true;
    std::fprintf(stderr, "[scratch-packets] installed\n");
    if (readable(ShaderUnpack::CallSite)) ShaderUnpack::Install();
    // Hmq_CompositeIndirectLighting.usf writes un-checkerboarded diffuse+specular irradiance with alpha luminance into
    // SceneColor, while UE5's auto default r.SSS.Checkerboard=2 selects the checkerboard SubsurfacePass that ignores
    // SceneColor.a and treats odd pixels as specular, leaving gray-white indirect light on SubsurfaceProfile skin/eyes.
    constexpr std::uint64_t SssCtorSite = 0x246d3a6;
    constexpr std::uint64_t SssCvarAddr = 0x09698f00;
    constexpr std::uint8_t  SssCtorSig[21] = {
        0x4c, 0x8d, 0x25, 0x53, 0xbb, 0x22, 0x07,
        0x48, 0x8d, 0x35, 0xe8, 0x27, 0x63, 0x05,
        0x48, 0x8d, 0x0d, 0x67, 0x71, 0x2b, 0x05,
    };
    const char* sss_env = std::getenv("SAROS_SSS_CHECKERBOARD");
    if ((sss_env == nullptr || sss_env[0] != '1') && readable(SssCtorSite) && readable(SssCvarAddr + 0x10) &&
        std::memcmp(reinterpret_cast<const void*>(SssCtorSite), SssCtorSig, sizeof(SssCtorSig)) == 0) {
        auto* const vptr = *reinterpret_cast<void* const*>(SssCvarAddr);
        auto* const val  = *reinterpret_cast<std::int32_t* const*>(SssCvarAddr + 0x10);
        if (vptr != nullptr && val != nullptr && readable(reinterpret_cast<std::uint64_t>(val)) &&
            val[0] == 2 && val[1] == 2) {
            val[0] = 0;
            val[1] = 0;
            std::fprintf(stderr, "[sss-checkerboard] r.SSS.Checkerboard 2 -> 0 (matches Hmq_CompositeIndirectLighting)\n");
        }
    }
}

static LONG CALLBACK JournalWildFault(EXCEPTION_POINTERS* exception) {
    if (g_redzone_count != 0 && exception != nullptr && exception->ExceptionRecord != nullptr && exception->ContextRecord != nullptr) {
        NoteRedZoneFault(exception);
    }
    if (exception != nullptr && exception->ExceptionRecord != nullptr && exception->ContextRecord != nullptr &&
        exception->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && exception->ExceptionRecord->NumberParameters >= 2) {
        const auto address = static_cast<std::uint64_t>(exception->ExceptionRecord->ExceptionInformation[1]);
        bool wild = address < 0x3f0000 || address >= 0x0000800000000000ull;
        // Guest memory and its tracked pages lie below 2 TiB; above that an access violation on memory that is not
        // committed is a wild pointer too (such as two 32-bit counters read as one address).
        if (!wild && address >= 0x0000020000000000ull) {
            MEMORY_BASIC_INFORMATION page {};
            wild = VirtualQuery(reinterpret_cast<const void*>(address), &page, sizeof(page)) == sizeof(page) &&
                   page.State != MEM_COMMIT;
        }
        if (wild) {
            const auto index = Common::WriteJournal::Dump(static_cast<std::uint64_t>(exception->ContextRecord->Rip), address);
            if (index >= 0) SnapshotWildFault(*exception->ContextRecord, index, address);
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

static void* g_journal_handler = nullptr;

bool HandleHostFault(void* exceptionPointers) {
    auto* exception = static_cast<EXCEPTION_POINTERS*>(exceptionPointers);
    if (exception == nullptr || exception->ExceptionRecord == nullptr || exception->ContextRecord == nullptr) return false;
    const auto& record = *exception->ExceptionRecord;
    if (record.ExceptionCode == EXCEPTION_SINGLE_STEP) return FaultReplay::Finish(*exception->ContextRecord);
    const bool guardPage = record.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION;
    if ((record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION && !guardPage) || record.NumberParameters < 2) return false;
    const auto access = record.ExceptionInformation[0] == 8 ? GpuAccess::Execute : record.ExceptionInformation[0] == 1 ? GpuAccess::Write : GpuAccess::Read;
    if (!guardPage && Common::ResumeGuardedCopy(exception->ContextRecord)) return true;
    const DWORD lastError = GetLastError();
    const auto fault_rip = static_cast<std::uint64_t>(exception->ContextRecord->Rip);
    const bool handled = ResolveFault(*exception->ContextRecord, access, static_cast<std::uint64_t>(record.ExceptionInformation[1]), fault_rip);
    if (handled && !Libs::Graphics::GuestGpu::IsGpuThread() && !Libs::Graphics::GuestGpu::IsCommandProcessorThread()) {
        Common::WriteJournal::Note(Common::WriteJournal::GuestFault, fault_rip, access == GpuAccess::Write ? 1 : 0,
                                   static_cast<std::uint64_t>(record.ExceptionInformation[1]));
    }
    if (handled && guardPage) RearmGuardPage(static_cast<std::uintptr_t>(record.ExceptionInformation[1]));
    SetLastError(lastError);
    return handled;
}

void InstallFaultChain() {
    LoadRedZoneRanges();
    if (g_journal_handler == nullptr && Common::WriteJournal::Enabled()) {
        g_journal_handler = AddVectoredExceptionHandler(1, &JournalWildFault);
    }
    SarosWriteSiteCensus::Configure();
    GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(&PrepareHostWrite);
    GuestArena::GuestArenaSetGpuFaultHandler_nid_no_patch(&HandleHostFault);
    g_single_step_ready.store(true, std::memory_order_release);
}

void RemoveFaultChain() {
    g_single_step_ready.store(false, std::memory_order_release);
    GuestArena::GuestArenaSetGpuFaultHandler_nid_no_patch(nullptr);
    GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(nullptr);
}
#else
bool HandleHostFault(int signal, siginfo_t* info, void* native) {
    if ((signal != SIGSEGV && signal != SIGBUS) || info == nullptr || native == nullptr) return false;
    auto& context = *static_cast<ucontext_t*>(native);
    return ResolveFault(context, DecodeAccess(context), reinterpret_cast<std::uint64_t>(info->si_addr), static_cast<std::uint64_t>(context.uc_mcontext.gregs[REG_RIP]));
}

void InstallFaultChain() {
    if (!g_trap_installed) {
        struct sigaction action {};
        action.sa_sigaction = &OnTrap;
        action.sa_flags     = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&action.sa_mask);
        g_trap_installed = ::sigaction(SIGTRAP, &action, &g_previous_trap) == 0;
    }
    GuestArena::GuestArenaSetHostWriteHold_nid_no_patch(&Libs::LibKernel::Memory::Shim::HoldHostWrite, &Libs::LibKernel::Memory::Shim::ReleaseHostWrite);
    GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(&PrepareHostWrite);
    GuestWriteWatch::GuestWriteWatchSetGpuFaultHandler_nid_no_patch(&HandleHostFault);
}

void RemoveFaultChain() {
    if (g_trap_installed) {
        ::sigaction(SIGTRAP, &g_previous_trap, nullptr);
        g_trap_installed = false;
    }
    GuestWriteWatch::GuestWriteWatchSetGpuFaultHandler_nid_no_patch(nullptr);
    GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(nullptr);
    GuestArena::GuestArenaSetHostWriteHold_nid_no_patch(nullptr, nullptr);
}
#endif

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
