#ifndef EMULATOR_SRC_COMMON_SAROSAB_H_
#define EMULATOR_SRC_COMMON_SAROSAB_H_

#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace Common {

// SAROS_AB=ms: the switches that ask here are off and on in turns of that length, for comparisons inside one run. Without it
// they are always on. The clock is the one of the output log (t_ns): a turn is on when t_ns / length is odd.
inline bool SarosAb() noexcept {
	static const int64_t length = [] {
		const char* value = std::getenv("SAROS_AB");
		return value != nullptr ? static_cast<int64_t>(std::strtoll(value, nullptr, 10)) * 1'000'000 : int64_t {0};
	}();
	return length <= 0 || ((std::chrono::steady_clock::now().time_since_epoch().count() / length) & 1) != 0;
}

} // namespace Common

#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
