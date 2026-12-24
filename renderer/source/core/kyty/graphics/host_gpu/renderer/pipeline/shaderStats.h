#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERSTATS_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_set>

// Counted where the work really ends; nothing here is estimated.
namespace Libs::Graphics::ShaderStats {

// Vulkan pipelines: one vkCreate*Pipelines call that returned. From the cache one takes about 3 ms, compiled about 50 ms.
inline constexpr uint64_t    SlowPipelineNs = 20'000'000;
inline std::atomic<uint32_t> pipelines_ready {0};
inline std::atomic<uint32_t> pipelines_slow {0};
inline std::atomic<uint32_t> pipelines_failed {0};
inline std::atomic<uint32_t> pipelines_running {0};
inline std::atomic<uint64_t> pipelines_ns {0};
inline std::atomic<uint64_t> pipelines_longest_ns {0};

// Shaders translated during play because no earlier session knew them.
inline std::mutex                   runtime_mutex;
inline std::unordered_set<uint64_t> runtime_modules;

struct Snapshot {
	bool     known             = false;
	uint32_t shaders           = 0; // known from earlier sessions plus met for the first time now
	uint32_t shaders_ready     = 0;
	uint32_t shaders_cached    = 0; // ready without translating them again
	uint32_t shaders_new       = 0; // translated in this session
	uint32_t shaders_failed    = 0;
	uint32_t shaders_running   = 0;
	uint32_t pipelines_waiting = 0;
};

inline std::mutex snapshot_mutex;
inline Snapshot   snapshot;

inline void Publish(const Snapshot& value) {
	std::scoped_lock lock(snapshot_mutex);
	snapshot = value;
}

inline Snapshot Read() {
	std::scoped_lock lock(snapshot_mutex);
	return snapshot;
}

inline void NoteRuntimeModule(uint64_t id) {
	std::scoped_lock lock(runtime_mutex);
	runtime_modules.insert(id);
}

inline bool IsRuntimeModule(uint64_t id) {
	std::scoped_lock lock(runtime_mutex);
	return runtime_modules.contains(id);
}

inline uint32_t RuntimeModules() {
	std::scoped_lock lock(runtime_mutex);
	return static_cast<uint32_t>(runtime_modules.size());
}

}

#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
