#pragma once
#include <cstdint>
#include <span>

namespace Libs::Graphics::NativeVisPair {
// Both stages use the modules translated by the portable renderer.
enum class Part : uint8_t { None, Mesh, Pixel };
inline bool Enabled() { return false; }
inline Part Match(std::span<const uint32_t>) { return Part::None; }
inline std::span<const uint32_t> Words(Part) { return {}; }
inline void LogMade(Part, uint64_t, uint64_t) {}
inline void LogUsed(uint64_t, uint64_t) {}
}
