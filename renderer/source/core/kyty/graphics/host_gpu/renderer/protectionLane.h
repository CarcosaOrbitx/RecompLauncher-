#pragma once
#include "graphics/host_gpu/renderer/hostCopyQueue.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
namespace Libs::Graphics::ProtectionLane {
constexpr uint64_t RegionSize = 0x400000ull;

inline size_t worker_count() {
    static const size_t count = [] {
        const char* text = std::getenv("KYTY_PROTECT_WORKERS");
        if (!text || !*text) return size_t{1};
        const auto parsed = std::strtoull(text, nullptr, 10);
        return static_cast<size_t>(std::clamp<uint64_t>(parsed, 1, 8));
    }();
    return count;
}

struct Lane {
    std::vector<std::unique_ptr<HostCopyQueue>> workers;
    uint32_t dirty_mask = 0;
    uint64_t publish_seq = 0;

    explicit Lane(size_t count) {
        workers.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto w = std::make_unique<HostCopyQueue>();
            w->MarkLane();
            workers.push_back(std::move(w));
        }
    }
    [[nodiscard]] size_t Count() const noexcept { return workers.size(); }
    [[nodiscard]] size_t Shard(uint64_t address) const noexcept {
        return static_cast<size_t>((address / RegionSize) % workers.size());
    }
    void Queue(uint64_t address, void (*call)(void*, uint64_t, uint64_t), void* ctx, uint64_t a, uint64_t b) {
        const size_t idx = Shard(address);
        workers[idx]->Call(call, ctx, a, b);
        dirty_mask |= (uint32_t{1} << idx);
    }
    uint64_t Publish(HostCopyQueue& copies) {
        for (size_t i = 0; i < workers.size(); ++i) {
            if ((dirty_mask & (uint32_t{1} << i)) == 0) continue;
            const auto ticket = workers[i]->Flush();
            // All later staging reads and submission tickets follow this join in the copy FIFO.
            // Use WaitForBlocking so HostCopy sleeps instead of burning spin budget on kernel VirtualProtect calls.
            copies.Call([](void* w, uint64_t req, uint64_t) {
                static_cast<HostCopyQueue*>(w)->WaitForBlocking(req);
            }, workers[i].get(), ticket, 0);
        }
        dirty_mask = 0;
        return ++publish_seq;
    }
    void WaitAll() {
        for (auto& w : workers) {
            w->WaitFor(w->Flush());
        }
    }
    void WaitRegion(uint64_t address) {
        auto& w = *workers[Shard(address)];
        w.WaitFor(w.Flush());
    }
};

inline std::mutex mutex;
inline std::map<HostCopyQueue*,std::unique_ptr<Lane>> lanes;
inline std::atomic<HostCopyQueue*> fast_key{nullptr};
inline std::atomic<Lane*> fast_lane{nullptr};
inline bool enabled() {
    static const bool value=[] {const char* text=std::getenv("SAROS_PARALLEL_PROTECTION");return text && *text=='1';}();
    return value;
}
inline void open(HostCopyQueue* copies) {
    if(!copies || !enabled())return;
    std::lock_guard lock(mutex);
    auto [it, inserted] = lanes.emplace(copies,std::make_unique<Lane>(worker_count()));
    if (inserted && fast_key.load(std::memory_order_relaxed) == nullptr) {
        fast_lane.store(it->second.get(), std::memory_order_relaxed);
        fast_key.store(copies, std::memory_order_release);
    }
}
inline Lane* find(HostCopyQueue* copies) {
    if(!copies || !enabled())return nullptr;
    if (fast_key.load(std::memory_order_acquire) == copies) {
        return fast_lane.load(std::memory_order_relaxed);
    }
    std::lock_guard lock(mutex);
    const auto it=lanes.find(copies);
    return it==lanes.end()?nullptr:it->second.get();
}
inline uint64_t publish(HostCopyQueue& copies,Lane& lane) {
    return lane.Publish(copies);
}
inline void drain(HostCopyQueue& copies,Lane& lane) {
    lane.WaitAll();
    copies.WaitFor(copies.Flush());
}
inline void close(HostCopyQueue* copies) {
    if(auto* lane=find(copies)) {
        drain(*copies,*lane);
        std::lock_guard lock(mutex);
        if (fast_key.load(std::memory_order_relaxed) == copies) {
            fast_key.store(nullptr, std::memory_order_release);
            fast_lane.store(nullptr, std::memory_order_relaxed);
        }
        lanes.erase(copies);
    }
}
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
