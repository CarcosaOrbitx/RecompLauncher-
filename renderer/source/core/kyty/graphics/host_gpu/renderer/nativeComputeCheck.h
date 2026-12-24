#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_NATIVE_COMPUTE_CHECK_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_NATIVE_COMPUTE_CHECK_H_

// In-game differential check of a native compute module against the translated module it replaces
// (KYTY_NATIVE_COMPUTE_CHECK=N, see nativeCompute.h). On one dispatch in N of a target program:
//   1. the outputs the dispatch writes are copied aside (snapshot);
//   2. the native twin pipeline runs with the same bindings and push data, and its outputs are copied aside;
//   3. the snapshot is copied back, the translated pipeline runs as usual (the picture keeps its result), and its
//      outputs are copied aside;
//   4. a compare shader counts the output dwords that differ; the count is logged once the GPU is done.
// KYTY_NATIVE_COMPUTE_CHECK_DUMP=K (default 0) also writes the two output sets of the first K checks to
// KYTY_NATIVE_COMPUTE_CHECK_DIR (default native-check) for offline comparison.

#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandBuffer;
class RenderContext;
struct PreparedBindings;
struct ShaderModule;

class NativeComputeCheck: public std::enable_shared_from_this<NativeComputeCheck> {
public:
	explicit NativeComputeCheck(RenderContext& context);
	~NativeComputeCheck();
	NativeComputeCheck(const NativeComputeCheck&)            = delete;
	NativeComputeCheck& operator=(const NativeComputeCheck&) = delete;

	[[nodiscard]] static bool Enabled();
	// The native twin pipeline when this dispatch of module (bound through layout/translated) is to be checked.
	[[nodiscard]] vk::Pipeline Sample(const ShaderModule& module, vk::Pipeline translated, vk::PipelineLayout layout,
	                                  const CommandBuffer& buffer);
	[[nodiscard]] bool         Active() const noexcept { return m_active; }
	void                       Before(const PreparedBindings& bindings);
	void                       AfterNative(const PreparedBindings& bindings);
	void                       AfterTranslated(const PreparedBindings& bindings);

private:
	struct Output {
		uint64_t   key    = 0;
		uint64_t   size   = 0;
		uint32_t   kind   = 0;
		vk::Buffer buffer = nullptr;
		uint64_t   offset = 0;
		uint32_t   image  = 0;
		uint64_t   at     = 0;
		std::string layout;
	};
	struct Pending {
		bool        busy   = false;
		uint64_t    hash   = 0;
		uint64_t    index  = 0;
		uint64_t    dwords = 0;
		uint32_t    outputs = 0;
		int         target = -1;
		bool        dump   = false;
		bool        pairs  = false;
		uint64_t    dump_at = 0;
		std::string layout;
		bool        by_output = false;
		std::vector<std::array<uint64_t, 3>> spans; // key, first byte and bytes of each output in the region
	};
	struct Program {
		uint64_t dispatches = 0;
		uint32_t checks     = 0;
		uint32_t clean      = 0;
		uint64_t differ     = 0;
		uint64_t dwords     = 0;
		uint64_t changed    = 0;  // output dwords the translated dispatch changed
		uint64_t low_texels  = 0; // KYTY_NATIVE_COMPUTE_CHECK_PAIRS: two-dword texels whose first dword differs
		uint64_t high_texels = 0; // ... whose second dword alone differs
		uint64_t high_step   = 0; // ... and the largest difference of that second dword
		uint32_t differing   = 0; // checks with a difference
		std::map<uint64_t, uint64_t> by_output; // KYTY_NATIVE_COMPUTE_CHECK_OUTPUTS: differing dwords per output key
	};

	void Prepare();
	void Reserve(uint64_t region);
	bool Collect(const PreparedBindings& bindings, std::vector<Output>& outputs, std::string& reason) const;
	void Copy(const CommandRecorder& command, const std::vector<Output>& outputs, uint64_t region, bool restore);
	void Barrier(const CommandRecorder& command) const;
	void Finish(uint32_t slot, Buffer* dump);
	void Cancel(const std::string& reason);

	RenderContext&                                m_context;
	std::mutex                                    m_mutex;
	std::unordered_map<uint64_t, Program>         m_programs;
	std::unordered_map<VkPipeline, vk::Pipeline>  m_twins;
	std::shared_ptr<Buffer>                       m_scratch;
	uint64_t                                      m_capacity = 0;
	std::shared_ptr<Buffer>                       m_dump;
	uint64_t                                      m_dump_capacity = 0;
	uint32_t                                      m_dumps_left = 0;
	// The dump buffer holds one check's outputs until that check's Finish has read them; a check that starts
	// meanwhile does not copy into it (it would overwrite the outputs before they are read).
	std::atomic<bool>                             m_dump_owned {false};
	bool                                        m_pairs = false;      // KYTY_NATIVE_COMPUTE_CHECK_PAIRS=1
	uint32_t                                      m_pair_dumps_left = 3;
	bool                                          m_by_output = false;  // KYTY_NATIVE_COMPUTE_CHECK_OUTPUTS=1
	uint32_t                                      m_differ_dumps_left = 0; // KYTY_NATIVE_COMPUTE_CHECK_DUMP_DIFFER=K,E
	uint32_t                                      m_differ_dump_every = 1;
	std::unique_ptr<Buffer>                       m_results;
	std::array<Pending, 16>                       m_pending {};
	std::vector<Output>                           m_outputs;
	uint64_t                                      m_region = 0;
	uint64_t                                      m_hash   = 0;
	uint32_t                                      m_slot   = UINT32_MAX;
	bool                                          m_active = false;
	bool                                          m_ready  = false;
	std::string                                   m_dir;
	vk::DescriptorSetLayout                       m_descriptor_layout = nullptr;
	vk::PipelineLayout                            m_pipeline_layout   = nullptr;
	vk::Pipeline                                  m_pipeline          = nullptr;
};

}

#endif
// Saros-Recomp added this file for the December 3, 2026 native compute work.
