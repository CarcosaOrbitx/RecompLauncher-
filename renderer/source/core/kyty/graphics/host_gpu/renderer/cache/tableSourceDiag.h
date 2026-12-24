#pragma once

#include "graphics/host_gpu/renderer/physicalCommandJournal.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace vk { class PipelineLayout; }
namespace Libs::Graphics {
class RenderContext;
class BufferCache;
struct PreparedBindings;
namespace HW { struct ComputeShaderInfo; }

namespace TableSource {
constexpr uint64_t Producer = 0x3bd89d7409e3497bull;
constexpr uint64_t Consumer = 0x980b280761ddee24ull;

inline bool BoundAuditEnabled() {
	static const bool on = [] {
		const auto* value = std::getenv("KYTY_980B_BOUND_AUDIT");
		return PhysicalJournal::Enabled() || (value && std::strcmp(value, "1") == 0);
	}();
	return on;
}
inline bool OwnershipEnabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_980B_OWNERSHIP");
		return BoundAuditEnabled() || (value && std::strcmp(value, "1") == 0);
	}();
	return on;
}
inline bool Enabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_TABLE_SOURCE_DIAG");
		return OwnershipEnabled() || (value && std::strcmp(value, "1") == 0);
	}();
	return on;
}
inline std::atomic<bool> tracking {false};
inline thread_local uint64_t operation;

// The GPU execution thread owns dispatch scopes. A worker cannot inherit its read oracle.
class Dispatch {
public:
	Dispatch(RenderContext& context, const HW::ComputeShaderInfo& cs, uint32_t queue) {
		if (Enabled()) Begin(context, cs, queue);
	}
	~Dispatch() { if (target) End(); }
	Dispatch(const Dispatch&) = delete;
private:
	bool target = false;
	RenderContext* bound_context = nullptr;
	void Begin(RenderContext&, const HW::ComputeShaderInfo&, uint32_t);
	void End();
};

enum class Write { Binding, DeviceAddress, HostNotice, CpuInvalidation, Fill, Copy, ShaderBinding, BufferWrite, Upload };
void WriteRange(Write kind, uint64_t address, uint64_t size, uint64_t detail = 0,
                uint64_t shader = 0, uint32_t slot = UINT32_MAX, uint32_t pc = UINT32_MAX);
void RecordedPacket(uint64_t sequence, uint64_t address, const uint32_t* host_words, size_t count);
bool RecordingProducer();
void OwnershipResolver(bool entering);
inline bool LateSourceEnabled() {
	static const bool on = [] {
		const auto* value = std::getenv("KYTY_980B_LATE_SOURCE");
		return value && std::strcmp(value, "1") == 0;
	}();
	return on;
}
struct LateSource;
std::shared_ptr<LateSource> BeginLateSource(RenderContext&, const HW::ComputeShaderInfo&, uint32_t queue);
void ResolvedLateSource(RenderContext&, LateSource&, bool has_module, bool pre_resolved);
void SampleLateSource(RenderContext&, const LateSource&, const PreparedBindings&, bool ordinary_unguarded);
inline bool ResolverGateEnabled() {
	static const bool on = [] {
		const auto* value = std::getenv("KYTY_980B_RESOLVER_GATE");
		return value && std::strcmp(value, "1") == 0;
	}();
	return on;
}
struct ResolverGate;
std::shared_ptr<ResolverGate> BeginResolverGate(RenderContext& context, const HW::ComputeShaderInfo& cs, uint32_t queue);
void FinishResolverGate(RenderContext& context, const ResolverGate& gate, const PreparedBindings* bindings,
                        bool guarded, bool pre_resolved);
struct DeviceCount;
struct DeviceCountPass;
std::shared_ptr<DeviceCount> BeginDeviceCount(RenderContext& context);
bool FinishDeviceCount(RenderContext& context, PreparedBindings& bindings, const std::shared_ptr<DeviceCount>& check,
                       std::shared_ptr<DeviceCountPass>& pass, vk::PipelineLayout layout, bool allow_binding);
void RecordedDeviceCount(RenderContext& context, const PreparedBindings& bindings, const std::shared_ptr<DeviceCount>& check);
void DirectLaunch(uint32_t x, uint32_t y, uint32_t z, bool guarded, const uint32_t* thread_limits);
void BuilderBindings(BufferCache& cache, const PreparedBindings& bindings, const char* path);
// Byte offsets in the actual Vulkan buffers used by IndirectThreadPass and dispatchIndirect.
struct ThreadConversion {
	uint64_t groups_buffer, groups_offset, limits_buffer, limits_offset;
	uint32_t local_size[3];
	bool shader_limits;
};
void IndirectOwnership(RenderContext& context, const PreparedBindings& bindings, uint64_t args, bool guarded,
                       uint64_t input_buffer, uint64_t input_offset, const ThreadConversion* conversion = nullptr);
void Descriptor(BufferCache& cache, unsigned index, unsigned slot, unsigned pc, const uint32_t* words,
                uint64_t bound_bytes, bool written, bool guarded, const char* path);
void WaitedCopy(uint64_t address, const void* staging, uint64_t size, uint64_t tick, const char* path, bool returned = false);

// A host alias has no staging bytes. Match the completed wait to the very same normal load.
struct Load {
	Load(uint64_t address, uint64_t size);
	~Load();
	void Returned(const void* local);
	uint64_t address, size, ticks[2] {};
	unsigned waited = 0;
	Load* previous = nullptr;
};
void MarkLoadWait(uint64_t address, uint64_t size, uint64_t tick);
inline thread_local bool in_readback;
struct Readback {
	bool previous = in_readback;
	explicit Readback(bool read) { in_readback = read; }
	~Readback() { in_readback = previous; }
};
} // namespace TableSource
} // namespace Libs::Graphics

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
