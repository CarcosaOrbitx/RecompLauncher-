#pragma once

#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <cinttypes>
#include <cstdio>
#include <vk_mem_alloc.h>

// Internal to the allocator and its CPU-only fixture.
namespace Libs::Graphics::PrivateReadback {
inline std::atomic<unsigned> private_live {}, reported_types {};
inline std::atomic<uint64_t> private_allocated {}, private_fallback {}, private_at_cap {};

inline bool TryPrivateAllocation(VmaAllocator allocator, const VkBufferCreateInfo* info,
                          VmaAllocationCreateInfo request, VkBuffer& buffer,
                          VmaAllocation& allocation, VmaAllocationInfo& actual) {
	// Each slot reserves 64 KiB until destruction (including deferred retirement).
	auto live = private_live.load(std::memory_order_relaxed);
	do {
		if (live >= PrivateReadback::MaxLive) {
			private_at_cap.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	} while (!private_live.compare_exchange_weak(live, live + 1, std::memory_order_relaxed));
	request.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	request.preferredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	request.flags |= VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
	VkBuffer candidate {};
	VmaAllocation memory {};
	VmaAllocationInfo result {};
	if (vmaCreateBuffer(allocator, info, &request, &candidate, &memory, &result) == VK_SUCCESS) {
		if (result.pMappedData && result.size <= PrivateReadback::MaxSize) {
			buffer = candidate;
			allocation = memory;
			actual = result;
			private_allocated.fetch_add(1, std::memory_order_relaxed);
			const auto bit = 1u << result.memoryType;
			if (!(reported_types.fetch_or(bit, std::memory_order_relaxed) & bit)) {
				VkMemoryPropertyFlags flags {};
				vmaGetAllocationMemoryProperties(allocator, memory, &flags);
				std::fprintf(stderr, "[private-mapped] allocation type=%u flags=0x%x max_size=%" PRIu64 " max_live=%u\n",
				             result.memoryType, flags, PrivateReadback::MaxSize, PrivateReadback::MaxLive);
			}
			return true;
		}
		vmaDestroyBuffer(allocator, candidate, memory);
	}
	private_live.fetch_sub(1, std::memory_order_relaxed);
	private_fallback.fetch_add(1, std::memory_order_relaxed);
	return false;
}
} // namespace Libs::Graphics::PrivateReadback

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
