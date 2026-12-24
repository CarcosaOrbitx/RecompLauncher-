#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

VK_DEFINE_HANDLE(VmaAllocation)

namespace Libs::Graphics {

class CommandBuffer;
class CommandScheduler;
struct StreamBufferTestAccess;
struct GraphicContext;

enum class MemoryUsage : uint8_t {
	DeviceLocal,
	Upload,
	Download,
	Stream,
};

inline constexpr vk::BufferUsageFlags ReadFlags =
    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eUniformBuffer |
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eIndirectBuffer;

inline constexpr vk::BufferUsageFlags AllFlags =
    ReadFlags | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer;

enum class BufferRole { Internal, RegisteredPrivate };

namespace PrivateReadback {
inline constexpr uint64_t MaxSize = 64 * 1024;
inline constexpr unsigned MaxLive = 1024;
bool Enabled();
void ReportAllocations();

constexpr bool Eligible(BufferRole role, MemoryUsage usage, uint64_t size) {
	return role == BufferRole::RegisteredPrivate && usage == MemoryUsage::DeviceLocal && size && size <= MaxSize;
}

// CollectDownloadCopies emits sorted dirty intervals. Reject unrepresentable
// or overlapping intervals before recording a mapped read. dstOffset belongs
// to the padded staging ring and must never address the private allocation.
inline size_t SnapshotSize(uint64_t capacity, std::span<const vk::BufferCopy> copies) {
	if (capacity > MaxSize) return 0;
	uint64_t end = 0;
	size_t total = 0;
	for (const auto& copy : copies) {
		if (!copy.size || copy.srcOffset < end || copy.srcOffset > capacity || copy.size > capacity - copy.srcOffset) return 0;
		end = copy.srcOffset + copy.size;
		total += static_cast<size_t>(copy.size);
	}
	return total;
}

inline void Gather(std::span<const uint8_t> mapped, std::span<const vk::BufferCopy> copies, std::span<uint8_t> out) {
	for (const auto& copy : copies) {
		const auto bytes = mapped.subspan(copy.srcOffset, copy.size);
		std::memcpy(out.data(), bytes.data(), bytes.size());
		out = out.subspan(bytes.size());
	}
}

inline vk::BufferMemoryBarrier HostBarrier(vk::Buffer buffer, uint64_t offset, uint64_t extent) {
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer = buffer;
	barrier.offset = offset;
	barrier.size = extent;
	return barrier;
}
} // namespace PrivateReadback

// Guest memory imported into Vulkan with VK_EXT_external_memory_host. An import waits for the kernel's
// graphics scheduler, so it is made once for a large range, on a worker thread, and shared by the buffers
// that lie inside it.
// Ends a VirtualQuery walk at `page` of the second view of guest memory for as long as it lives: the page is
// read-only meanwhile, and a write to it from any thread waits for the stop to end. One at a time, on the import
// worker. Does nothing for a page outside the view or one that is not a plain writable page of it.
// KYTY_IMPORT_WALK_STOP=0 turns it off.
class HostWalkStop {
public:
	explicit HostWalkStop(const uint8_t* page) noexcept;
	~HostWalkStop();
	KYTY_CLASS_NO_COPY(HostWalkStop);

	[[nodiscard]] bool Held() const noexcept { return m_page != nullptr; }
	// Writes that waited for a stop since the start.
	[[nodiscard]] static uint64_t Faults() noexcept;

private:
	uint8_t* m_page = nullptr;
};

class HostChunk {
public:
	enum State : int { Pending, Ready, Failed };

	// guest_begin is the guest address the first byte mirrors, or 0 for direct memory, whose host
	// range always shows the same pages whatever the guest maps or unmaps.
	HostChunk(GraphicContext& graphics, uint8_t* host, uint64_t size, uint64_t guest_begin) noexcept
	    : graphics(&graphics), guest_begin(guest_begin), size(size), host(host) {}
	~HostChunk();
	KYTY_CLASS_NO_COPY(HostChunk);

	void Import() noexcept;
	[[nodiscard]] bool Covers(const uint8_t* pointer, uint64_t bytes) const noexcept {
		return pointer >= host && bytes <= size && static_cast<uint64_t>(pointer - host) <= size - bytes;
	}

	GraphicContext*  graphics;
	uint64_t         guest_begin;
	uint64_t         size;
	uint8_t*         host;
	vk::DeviceMemory memory            = nullptr;
	uint32_t         memory_type_index = 0;
	std::atomic<int> state {Pending};
	bool             retired = false;
};

class Buffer {
public:
	Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
	       uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size, BufferRole role = BufferRole::Internal);

	// A buffer made of guest memory: a range of a HostChunk. The GPU reads what the CPU last wrote there
	// and writes where the CPU reads, with no copy in either direction. Access from the GPU is far slower
	// than device-local memory.
	[[nodiscard]] static vk::Buffer CreateInChunk(GraphicContext& graphics, const HostChunk& chunk, const uint8_t* host,
	                                              vk::BufferUsageFlags flags, uint64_t size);
	Buffer(GraphicContext& graphics, CommandScheduler& scheduler, std::shared_ptr<HostChunk> chunk, vk::Buffer buffer,
	       uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size);
	[[nodiscard]] bool IsHostMemory() const noexcept { return m_chunk != nullptr; }
	[[nodiscard]] bool HasPrivateReadbackMapping() const noexcept { return m_private_readback; }
	[[nodiscard]] std::span<const uint8_t> WaitedPrivateBytes(uint64_t first, uint64_t end);
	~Buffer();
	KYTY_CLASS_NO_COPY(Buffer);

	[[nodiscard]] vk::Buffer         Handle() const noexcept { return m_buffer; }
	[[nodiscard]] uint64_t           Size() const noexcept { return m_size; }
	[[nodiscard]] std::span<uint8_t> Mapped() const noexcept { return m_mapped; }
	[[nodiscard]] bool               IsCoherent() const noexcept { return m_coherent; }
#if defined(ANYPS5_KYTY)
	[[nodiscard]] bool               IsDeviceLocal() const noexcept { return m_device_local; }
#endif
	[[nodiscard]] MemoryUsage        Usage() const noexcept { return m_usage; }
	[[nodiscard]] uint64_t           CpuAddress() const noexcept { return m_cpu_address; }
	[[nodiscard]] vk::DeviceAddress  BufferDeviceAddress() const noexcept {
		EXIT_IF(m_device_address == 0);
		return m_device_address;
	}
	[[nodiscard]] vk::DeviceAddress  DeviceAddressOrZero() const noexcept { return m_device_address; }
	[[nodiscard]] uint64_t           Offset(uint64_t address) const noexcept {
		return address - m_cpu_address;
	}
	[[nodiscard]] bool IsInBounds(uint64_t address, uint64_t size) const noexcept {
		return address >= m_cpu_address && size <= Size() &&
		       address - m_cpu_address <= Size() - size;
	}
	void               IncreaseStreamScore(int score) noexcept { stream_score += score; }
	[[nodiscard]] int  StreamScore() const noexcept { return stream_score; }
	void               Flush(uint64_t offset, uint64_t size);
	void               Invalidate(uint64_t offset, uint64_t size);
	void CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
	              uint64_t destination_offset, uint64_t size);
	void Fill(uint64_t offset, uint64_t size, uint32_t value);

	bool   is_deleted   = false;
	int    stream_score = 0;
	size_t lru_id       = 0;
	bool device_address_pinned = false;
	// Distinct frames with an upload, for the choice of buffers that become views of guest memory.
	uint32_t upload_frames                = 0;
	uint64_t last_upload_frame            = ~uint64_t {0};
	bool     alias_queued                 = false;
	bool     alias_had_large_shader_write = false;
	bool     alias_had_dma_copy_write     = false;
	bool     alias_readback_candidate     = false;

protected:
	[[nodiscard]] GraphicContext&   Graphics() const noexcept { return *m_graphics; }
	[[nodiscard]] CommandScheduler& Scheduler() const noexcept { return *m_scheduler; }

private:
	[[nodiscard]] vk::BufferMemoryBarrier Barrier(uint64_t offset, uint64_t size,
	                                              vk::AccessFlags source,
	                                              vk::AccessFlags destination) const;

	GraphicContext*               m_graphics    = nullptr;
	CommandScheduler*             m_scheduler   = nullptr;
	MemoryUsage                   m_usage       = MemoryUsage::DeviceLocal;
	uint64_t                      m_cpu_address = 0;
	vk::DeviceAddress             m_device_address = 0;
	vk::Buffer                    m_buffer     = nullptr;
	VmaAllocation                 m_allocation = nullptr;
	std::shared_ptr<HostChunk>    m_chunk;
	uint64_t                      m_size;
	bool                          m_coherent = false;
#if defined(ANYPS5_KYTY)
	bool                          m_device_local = false;
#endif
	std::span<uint8_t>            m_mapped;
	bool                          m_private_readback = false;
};

class StreamBuffer final: public Buffer {
public:
	struct Download {
		Buffer*                 buffer;
		uint8_t*                mapped;
		uint64_t                offset;
		std::unique_ptr<Buffer> owner;
	};

	StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
	             uint64_t size);

	[[nodiscard]] std::pair<uint8_t*, uint64_t> Map(uint64_t size, uint64_t alignment = 0,
	                                                bool allow_wait = true);
	void                                        Commit();
	[[nodiscard]] Download                      MapDownload(uint64_t size, uint64_t alignment);
	[[nodiscard]] uint64_t Copy(const void* source, uint64_t size, uint64_t alignment = 0);
	[[nodiscard]] std::optional<uint64_t> TryCopy(const void* source, uint64_t size, uint64_t alignment = 0) {
		return Copy(source, size, alignment);
	}
	[[nodiscard]] uint64_t Lap() const noexcept { return m_lap; }

private:
	friend struct StreamBufferTestAccess;

	struct Watch {
		uint64_t tick        = 0;
		uint64_t upper_bound = 0;
	};

	[[nodiscard]] static bool NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
	                                               uint64_t& alignment);
	[[nodiscard]] bool        WaitPendingOperations(const std::vector<Watch>& watches,
	                                                std::optional<size_t>     invalidation_mark,
	                                                uint64_t requested_upper_bound, bool allow_wait,
	                                                size_t& wait_cursor, uint64_t& wait_bound);

	uint64_t              m_offset      = 0;
	uint64_t              m_mapped_size = 0;
	uint64_t              m_lap         = 0;
	std::vector<Watch>    m_current_watches;
	size_t                m_current_watch_cursor = 0;
	std::optional<size_t> m_invalidation_mark;
	std::vector<Watch>    m_previous_watches;
	size_t                m_wait_cursor = 0;
	uint64_t              m_wait_bound  = 0;
};

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
