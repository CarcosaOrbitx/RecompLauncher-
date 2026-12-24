#include "KytyDll.h"
#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

alignas(4096) static unsigned char memory_view[65536];
static unsigned calls[3]{};
static bool enable(void (*observer)(uintptr_t,size_t,uint64_t), uint8_t** out, size_t* guest, size_t* total) {
    if (!observer || !out || !guest || !total) return false;
    ++calls[0]; *out = memory_view; *guest = sizeof(memory_view); *total = sizeof(memory_view);
    return true;
}
static void arena(uintptr_t* base, size_t* bytes) {
    ++calls[1]; *base = reinterpret_cast<uintptr_t>(memory_view); *bytes = sizeof(memory_view);
}
static void watch(void (*observer)(uintptr_t,size_t,int)) { if (observer) ++calls[2]; }

int main(int argc, char** argv) {
    if (argc != 2 || GetModuleHandleW(L"vulkan-1.dll")) return 1;
    HMODULE dll = LoadLibraryExA(argv[1], nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll) return 2;
    auto create = reinterpret_cast<KytyDllCreateFunction>(GetProcAddress(dll,KYTY_DLL_CREATE_SYMBOL));
    if (!create) return 3;
    static KytyDllHost host{};
    const KytyDllApi* api = nullptr;
    host.abi_version=KYTY_DLL_ABI_VERSION+1; host.size=sizeof(host);
    if (create(&host,&api)!=KYTY_DLL_ABI_MISMATCH || api) return 4;
    host.abi_version=KYTY_DLL_ABI_VERSION; --host.size;
    if (create(&host,&api)!=KYTY_DLL_ABI_MISMATCH || api) return 5;
    host.size=sizeof(host); host.direct_memory_enable_view=enable;
    host.guest_arena_range=arena; host.direct_memory_watch_protections=watch;
    if (create(&host,&api)!=KYTY_DLL_OK || !KytyDllApiMatches(api)) return 6;
    if (calls[0]!=1 || calls[1]!=1 || calls[2]!=1) return 7;
    static_assert(sizeof(KytyDllApi)==offsetof(KytyDllApi,event_filter_release)+sizeof(api->event_filter_release));
    size_t entries=0;
    for (size_t i=offsetof(KytyDllApi,take_error);i<sizeof(*api);i+=sizeof(uintptr_t)) {
        uintptr_t slot{}; std::memcpy(&slot,reinterpret_cast<const unsigned char*>(api)+i,sizeof(slot));
        if (!slot) return 8;
        ++entries;
    }
    if (GetModuleHandleW(L"vulkan-1.dll")) return 9;
    std::printf("ABI %u host=%zu api=%zu entries=%zu. Two mismatches refused. All three mock memory callbacks observed. Vulkan loader absent.\n",host.abi_version,sizeof(host),sizeof(*api),entries);
    return 0;
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
