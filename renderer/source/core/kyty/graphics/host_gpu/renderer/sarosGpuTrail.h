#pragma once

#include "graphics/host_gpu/graphicContext.h"
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace Libs::Graphics::SarosGpuTrail {

// SAROS_GPU_TRAIL=1 names what the GPU was working on when the driver gave it up (a hang ends the process after about two
// seconds, and by then the semaphores tell nothing): every dispatch, render pass and ray tracing step leaves a marker in the
// command buffer (VK_NV_device_diagnostic_checkpoints), and VK_EXT_device_fault adds what the driver itself knows.
inline bool Wanted() noexcept {
	static const bool wanted = [] {
		const char* value = std::getenv("SAROS_GPU_TRAIL");
		return value != nullptr && value[0] == '1';
	}();
	return wanted;
}

// Five bits say which kind of work it is (SarosBucket), the rest is the shader hash without its top five bits.
inline constexpr uint32_t KindShift = 59;
inline constexpr uint64_t TagMask   = (uint64_t {1} << KindShift) - 1u;
inline uint64_t Marker(uint32_t kind, uint64_t tag) noexcept {
	return (uint64_t {kind & 31u} << KindShift) | (tag & TagMask);
}

inline const char* StageName(vk::PipelineStageFlags2 stage) noexcept {
	if (stage & vk::PipelineStageFlagBits2::eTopOfPipe) return "started";
	if (stage & vk::PipelineStageFlagBits2::eBottomOfPipe) return "finished";
	return "reached";
}

// Which buffer an address of the fault report belongs, or belonged, to.
struct AddressBook {
	struct Entry {
		uint64_t    base  = 0;
		uint64_t    size  = 0;
		uint64_t    guest = 0;
		const char* kind  = "";
		uint64_t    order = 0;
	};
	std::mutex                mutex;
	std::map<uint64_t, Entry> live;
	std::deque<Entry>         gone;
	uint64_t                  order = 0;

	static AddressBook& Instance() {
		static AddressBook* book = new AddressBook;
		return *book;
	}
	void Created(uint64_t base, uint64_t size, uint64_t guest, const char* kind) {
		const std::lock_guard lock(mutex);
		live[base] = {base, size, guest, kind, ++order};
	}
	void Destroyed(uint64_t base) {
		const std::lock_guard lock(mutex);
		const auto it = live.find(base);
		if (it == live.end()) return;
		it->second.order = ++order;
		gone.push_back(it->second);
		if (gone.size() > 65536) gone.pop_front();
		live.erase(it);
	}
	void Print(const char* what, const Entry& e, uint64_t address) const {
		std::fprintf(stderr, "[gpu-lost]     %s %s buffer 0x%" PRIx64 " .. 0x%" PRIx64 " (%" PRIu64 " KiB, guest 0x%" PRIx64
		             "): address is %" PRId64 " bytes from its start, %" PRId64 " from its end; event %" PRIu64 " of %" PRIu64 "\n",
		             what, e.kind, e.base, e.base + e.size, e.size >> 10u, e.guest, static_cast<int64_t>(address - e.base),
		             static_cast<int64_t>(address - (e.base + e.size)), e.order, order);
	}
	void Explain(uint64_t address) {
		const std::lock_guard lock(mutex);
		auto next = live.upper_bound(address);
		if (next != live.begin()) Print("live, at or below:", std::prev(next)->second, address);
		if (next != live.end()) Print("live, above:", next->second, address);
		uint32_t shown = 0;
		for (auto it = gone.rbegin(); it != gone.rend() && shown < 6; ++it) {
			if (address + 4096 >= it->base && address <= it->base + it->size + 4096) {
				Print("destroyed:", *it, address);
				shown++;
			}
		}
	}
};
inline void NoteBuffer(uint64_t base, uint64_t size, uint64_t guest, const char* kind) {
	if (Wanted() && base != 0) AddressBook::Instance().Created(base, size, guest, kind);
}
inline void ForgetBuffer(uint64_t base) {
	if (Wanted() && base != 0) AddressBook::Instance().Destroyed(base);
}

// Safe from every thread; one that arrives while another one reports waits, so that the process does not end in between.
inline void Report(GraphicContext& graphics, vk::Result result) {
	static std::mutex mutex;
	static bool       reported = false;
	if (result != vk::Result::eErrorDeviceLost) return;
	const std::lock_guard lock(mutex);
	if (std::exchange(reported, true)) return;
	std::fprintf(stderr, "[gpu-lost] the driver gave the GPU up; markers %s, fault report %s\n",
	             graphics.gpu_trail_enabled ? "on" : "off", graphics.device_fault_enabled ? "on" : "off");
	if (graphics.gpu_trail_enabled) {
		static constexpr std::array<const char*, 17> Kinds {
		    "compute", "graphics", "scatter_upload", "transfer_upload", "rt_setup", "rt_blas", "rt_tlas_walk", "rt_verify",
		    "rt_tlas_build", "rt_readback", "rt_hle", "tiler", "tex_transfer", "pssr", "stencil_refresh", "stencil_writeback",
		    "rt_blas_build"};
		uint32_t count = 0;
		graphics.queue.getCheckpointData2NV(&count, nullptr);
		std::vector<vk::CheckpointData2NV> points(count);
		graphics.queue.getCheckpointData2NV(&count, points.data());
		for (const auto& point: points) {
			const auto marker = reinterpret_cast<uint64_t>(point.pCheckpointMarker);
			const auto kind   = marker >> KindShift;
			std::fprintf(stderr, "[gpu-lost] last %s (stage %#" PRIx64 "): %s, shader without its top five bits %016" PRIx64 "\n",
			             StageName(point.stage), static_cast<uint64_t>(static_cast<VkPipelineStageFlags2>(point.stage)),
			             kind < Kinds.size() ? Kinds[kind] : "?", marker & TagMask);
		}
	}
	if (graphics.device_fault_enabled) {
		vk::DeviceFaultCountsEXT counts {};
		(void)graphics.device.getFaultInfoEXT(&counts, nullptr);
		std::vector<vk::DeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
		std::vector<vk::DeviceFaultVendorInfoEXT>  vendors(counts.vendorInfoCount);
		counts.vendorBinarySize = 0;
		vk::DeviceFaultInfoEXT info {};
		info.pAddressInfos = addresses.data();
		info.pVendorInfos  = vendors.data();
		(void)graphics.device.getFaultInfoEXT(&counts, &info);
		std::fprintf(stderr, "[gpu-lost] driver: \"%s\", %u addresses, %u vendor notes\n", info.description.data(),
		             counts.addressInfoCount, counts.vendorInfoCount);
		for (const auto& address: addresses) {
			std::fprintf(stderr, "[gpu-lost]   %s at 0x%" PRIx64 " (+-0x%" PRIx64 ")\n", vk::to_string(address.addressType).c_str(),
			             static_cast<uint64_t>(address.reportedAddress), static_cast<uint64_t>(address.addressPrecision));
			AddressBook::Instance().Explain(address.reportedAddress);
		}
		for (const auto& vendor: vendors) {
			std::fprintf(stderr, "[gpu-lost]   \"%s\" code 0x%" PRIx64 " data 0x%" PRIx64 "\n", vendor.description.data(),
			             static_cast<uint64_t>(vendor.vendorFaultCode), static_cast<uint64_t>(vendor.vendorFaultData));
		}
	}
	std::fflush(stderr);
}

} // namespace Libs::Graphics::SarosGpuTrail
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
