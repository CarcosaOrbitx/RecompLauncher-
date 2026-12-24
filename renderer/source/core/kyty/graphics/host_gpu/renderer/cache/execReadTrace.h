#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::ExecReadTrace {
inline thread_local uint64_t sequence, compute_va, callback;
struct Binding {
	uint64_t shader;
	uint32_t slot, pc;
};
inline thread_local Binding binding {};
struct BindingScope {
	Binding previous;
	explicit BindingScope(Binding value): previous(binding) { binding = value; }
	~BindingScope() { binding = previous; }
};
inline bool Enabled() {
	static const bool on = [] {
		const char* setting = std::getenv("KYTY_EXEC_READ_TIMING");
		return setting != nullptr && std::strcmp(setting, "1") == 0;
	}();
	return on;
}

// Owned by the faulting executor's stack. A nested fault restores its enclosing sample.
struct Sample {
	static inline thread_local Sample* current = nullptr;
	Sample* previous = current;
	uint64_t bytes, writer = 0, note_begin = 0, note_end = 0, note_tick = 0;
	uint64_t write_tick = 0, current_tick = 0, dirty = 0, pending = 0;
	uint64_t host = 0, copy_bytes = 0, wait_tick = 0;
	uint64_t writer_seq = 0, writer_cs = 0, writer_cb = 0;
	uint32_t writer_slot = UINT32_MAX, writer_pc = UINT32_MAX, write_kind = 0;
	const char* path = "none";
	explicit Sample(uint64_t width): bytes(width) { current = this; }
	~Sample() { current = previous; }
};
}

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
