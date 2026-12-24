#pragma once
#if defined(_WIN32)
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <windows.h>

namespace SarosWriteSiteCensus {
struct Entry {
    std::atomic<std::uintptr_t> pc{};
    std::atomic<unsigned> samples{};
};
inline std::array<Entry,2048> entries{};
inline std::atomic<unsigned> dropped{};
inline std::atomic<bool> enabled{};
inline void Configure() noexcept {
    const char* setting=std::getenv("KYTY_SAROS_WRITE_SITES");
    enabled.store(setting && std::strcmp(setting,"1")==0,std::memory_order_relaxed);
}
inline bool Sample() noexcept {
    if (!enabled.load(std::memory_order_relaxed)) return false;
    static thread_local unsigned ordinal=0;
    return (++ordinal % 1024u)==0;
}
inline void Add(std::uintptr_t pc) noexcept {
    const auto key=(std::uint64_t(pc)*0x9e3779b97f4a7c15ull)>>(64-11);
    for(unsigned i=0;i<32;++i) {
        auto& slot=entries[(key+i)%entries.size()];
        auto previous=slot.pc.load(std::memory_order_relaxed);
        if(previous==0 && slot.pc.compare_exchange_strong(previous,pc,std::memory_order_relaxed)) previous=pc;
        if(previous==pc) {slot.samples.fetch_add(1,std::memory_order_relaxed);return;}
    }
    dropped.fetch_add(1,std::memory_order_relaxed);
}
inline void Report() noexcept {
    if(!enabled.load(std::memory_order_relaxed)) return;
    unsigned total=0;
    for(auto& entry:entries) {
        const auto count=entry.samples.exchange(0,std::memory_order_relaxed);
        if(!count) continue;
        total+=count;
        const auto pc=entry.pc.load(std::memory_order_relaxed);
        MEMORY_BASIC_INFORMATION info{};
        VirtualQuery(reinterpret_cast<const void*>(pc),&info,sizeof(info));
        char path[MAX_PATH]{};
        DWORD length=info.AllocationBase?GetModuleFileNameA(static_cast<HMODULE>(info.AllocationBase),path,MAX_PATH):0;
        const char* name="mapped-code";
        if(length && length<MAX_PATH) { auto* last=std::strrchr(path,'\\');name=last?last+1:path; }
        const auto base=reinterpret_cast<std::uintptr_t>(info.AllocationBase);
        std::fprintf(stderr,"[saros-write-site] module=%s base=%llx offset=%llx samples=%u\n",name,
                     static_cast<unsigned long long>(base),static_cast<unsigned long long>(pc-base),count);
    }
    std::fprintf(stderr,"[saros-write-site] total=%u dropped=%u period=1024\n",total,dropped.exchange(0,std::memory_order_relaxed));
}
}
#endif

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
