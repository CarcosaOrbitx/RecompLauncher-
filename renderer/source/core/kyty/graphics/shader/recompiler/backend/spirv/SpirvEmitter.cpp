#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/SpirvLoopFuel.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvForwarding.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <cstdio>
#include <charconv>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <xxhash.h>
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

void HoistIndirectResourceSearches(std::vector<uint32_t>& words, uint32_t search_fn,
                                   bool allow_nested_preheader) {
	if (search_fn == 0u || words.size() < 5u) {
		return;
	}
	struct RawInst {
		size_t   at;
		uint32_t op;
		uint32_t count;
	};
	std::vector<RawInst> insts;
	insts.reserve(words.size() / 4u);
	for (size_t at = 5u; at < words.size();) {
		const uint32_t count = words[at] >> 16u;
		if (count == 0u || at + count > words.size()) {
			return;
		}
		insts.push_back({at, words[at] & 0xffffu, count});
		at += count;
	}

	std::unordered_map<size_t, std::vector<size_t>> hoisted_before;
	std::vector<uint8_t>                            removed(insts.size(), 0u);
	bool                                            any_moved = false;

	for (size_t i = 0; i < insts.size();) {
		if (insts[i].op != spv::OpFunction) {
			++i;
			continue;
		}
		const size_t fn_begin = i;
		const uint32_t fn_id  = words[insts[i].at + 2u];
		size_t fn_end         = fn_begin + 1u;
		while (fn_end < insts.size() && insts[fn_end].op != spv::OpFunctionEnd) {
			++fn_end;
		}
		if (fn_end >= insts.size() || fn_id == search_fn) {
			i = fn_end + 1u;
			continue;
		}

		std::unordered_map<uint32_t, size_t> label_idx;
		std::unordered_map<uint32_t, size_t> def_idx;
		size_t                               entry_insert = 0;
		bool                                 in_entry     = false;
		for (size_t k = fn_begin + 1u; k < fn_end; ++k) {
			const auto& in = insts[k];
			const auto* w  = words.data() + in.at;
			if (in.op == spv::OpFunctionParameter && in.count >= 3u) {
				def_idx[w[2]] = k;
				continue;
			}
			if (in.op == spv::OpLabel) {
				label_idx[w[1]] = k;
				if (entry_insert == 0u) {
					in_entry     = true;
					entry_insert = k + 1u;
				} else {
					in_entry = false;
				}
				continue;
			}
			if (in_entry && (in.op == spv::OpVariable || in.op == spv::OpLine)) {
				entry_insert = k + 1u;
			} else if (in_entry) {
				in_entry = false;
			}
			if (in.count >= 3u && in.op != spv::OpStore && in.op != spv::OpLoopMerge &&
			    in.op != spv::OpSelectionMerge && in.op != spv::OpBranch &&
			    in.op != spv::OpBranchConditional && in.op != spv::OpSwitch &&
			    in.op != spv::OpReturn && in.op != spv::OpReturnValue &&
			    in.op != spv::OpControlBarrier && in.op != spv::OpMemoryBarrier &&
			    in.op != spv::OpLine && in.op != spv::OpNoLine &&
			    in.op != spv::OpImageWrite && in.op != spv::OpCopyMemory) {
				def_idx[w[2]] = k;
			}
		}
		if (entry_insert == 0u) {
			i = fn_end + 1u;
			continue;
		}

		struct LoopRange {
			size_t header;
			size_t merge;
		};
		std::vector<LoopRange> loops;
		size_t                 cur_label = 0;
		for (size_t k = fn_begin + 1u; k < fn_end; ++k) {
			const auto& in = insts[k];
			const auto* w  = words.data() + in.at;
			if (in.op == spv::OpLabel) {
				cur_label = k;
			} else if (in.op == spv::OpLoopMerge && in.count >= 3u) {
				if (const auto it = label_idx.find(w[1]); it != label_idx.end() && it->second > cur_label) {
					loops.push_back({cur_label, it->second});
				}
			}
		}
		if (loops.empty()) {
			i = fn_end + 1u;
			continue;
		}

		for (size_t k = fn_begin + 1u; k < fn_end; ++k) {
			const auto& in = insts[k];
			if (in.op != spv::OpFunctionCall || in.count != 8u) {
				continue;
			}
			const auto* w = words.data() + in.at;
			if (w[3] != search_fn) {
				continue;
			}
			size_t outer_header = SIZE_MAX;
			for (const auto& loop: loops) {
				if (loop.header < k && k < loop.merge && loop.header < outer_header) {
					outer_header = loop.header;
				}
			}
			if (outer_header == SIZE_MAX) {
				continue;
			}
			const uint32_t key_id = w[5];
			const auto     def_it = def_idx.find(key_id);
			size_t         target = 0;
			if (def_it == def_idx.end() || insts[def_it->second].op == spv::OpFunctionParameter) {
				// Module-global constant or function parameter -> hoist to entry block.
				target = entry_insert;
			} else if (def_it->second < outer_header) {
				// Defined strictly before the outermost enclosing loop header.
				target = def_it->second + 1u;
				while (target < fn_end &&
				       (insts[target].op == spv::OpPhi || insts[target].op == spv::OpVariable ||
				        insts[target].op == spv::OpLine)) {
					++target;
				}
			} else if (allow_nested_preheader && insts[def_it->second].op == spv::OpLoad &&
			           !def_idx.contains(w[4]) && !def_idx.contains(w[6]) && !def_idx.contains(w[7])) {
				// The key may change on each outer iteration but stay fixed for the
				// entire inner loop. The ordinal table is immutable for this dispatch.
				for (const auto& loop: loops) {
					if (def_it->second >= loop.header || loop.header >= k || k >= loop.merge) continue;
					const auto& branch = insts[loop.header - 1];
					if (branch.op != spv::OpBranch ||
					    words[branch.at + 1] != words[insts[loop.header].at + 1]) continue;
					// Moving to the end of the load's own block preserves SSA
					// dominance and keeps the search on the path into the inner loop.
					const auto in_preheader = std::none_of(
					    insts.begin() + def_it->second + 1, insts.begin() + loop.header,
					    [](const RawInst& previous) { return previous.op == spv::OpLabel; });
					if (in_preheader) {
						target = loop.header - 1;
						break;
					}
				}
			}
			if (target == 0u) continue;
			if (insts[target - 1u].op == spv::OpSelectionMerge ||
			    insts[target - 1u].op == spv::OpLoopMerge) {
				continue;
			}
			if (target < k && target < fn_end && insts[target].op != spv::OpLabel) {
				hoisted_before[target].push_back(k);
				removed[k] = 1u;
				any_moved  = true;
			}
		}
		i = fn_end + 1u;
	}

	if (!any_moved) {
		return;
	}
	std::vector<uint32_t> out;
	out.reserve(words.size());
	out.insert(out.end(), words.begin(), words.begin() + 5u);
	for (size_t k = 0; k < insts.size(); ++k) {
		if (const auto it = hoisted_before.find(k); it != hoisted_before.end()) {
			for (const size_t moved: it->second) {
				const auto& mi = insts[moved];
				out.insert(out.end(), words.begin() + mi.at, words.begin() + mi.at + mi.count);
			}
		}
		if (!removed[k]) {
			const auto& in = insts[k];
			out.insert(out.end(), words.begin() + in.at, words.begin() + in.at + in.count);
		}
	}
	words = std::move(out);
}

}

bool UsesMipStats(const IR::Program& program) {
	if (program.stage != ShaderType::Pixel) {
		return false;
	}
	const auto& images = program.info.images;
	const auto drawn = [&](uint32_t resource) {
		return resource < images.size() && !images[resource].heap &&
		       images[resource].table_capacity == 0u;
	};
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != IR::ValueOpcode::ImageSampleRaw) {
				continue;
			}
			const auto index = inst.Flags<IR::MemoryFlags>().index;
			if (index >= program.memory_info.size()) {
				continue;
			}
			const auto resource = program.memory_info[index].resource;
			if (drawn(resource)) {
				return true;
			}
			if (resource < images.size() &&
			    std::ranges::any_of(images[resource].indirect_resources, drawn)) {
				return true;
			}
		}
	}
	return false;
}

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  uint32_t push_data_start_dword, const Profile& profile,
                                  bool emit_debug_info,
                                  bool mip_stats_records, bool ray_stats) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {.push_data_start_dword = push_data_start_dword};
	EmitterState state(program, input_info, profile);
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	state.mip_stats_records     = mip_stats_records;
	state.ray_stats             = ray_stats && program.info.ray_query;
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	            !program.lane_local
	        ? 2u
	        : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	auto module = state.builder.Build();
	const bool nested_filter = program.stage == ShaderType::Compute &&
	                           program.shader_hash == 0x89afd9e77dc00730ull;
	HoistIndirectResourceSearches(module, state.indirect_search_function, nested_filter);
	size_t min_body_words = ForwardingMinBodyWords;
#if defined(ANYPS5_KYTY)
	static const auto selected = []() -> std::optional<uint64_t> {
		const char* value = std::getenv("KYTY_FORWARD_MODULE");
		if (!value || !*value) return {};
		const std::string_view text(value);
		uint64_t hash = 0;
		const auto [end, error] = std::from_chars(text.data(), text.data()+text.size(), hash, 16);
		if (error != std::errc{} || end != text.data()+text.size()) return {};
		return hash;
	}();
	const bool selected_module = selected && XXH3_64bits(module.data(), module.size()*sizeof(uint32_t)) == *selected;
	if (selected_module) min_body_words = 0;
	const auto initial_words = module.size();
#endif
	ForwardMaskedSelects(module, min_body_words, state.fault_buffer_variable);
	const auto fast_float_mode = SpirvLoopFuel::FastFloatMode();
	if ((fast_float_mode == 2u || fast_float_mode == 3u) && !program.info.bvh &&
	    !program.info.bvh_stack && !program.info.ray_query && !program.info.float64 &&
	    module.size() >= 5u) {
		bool safe_fast_float = true;
		for (size_t at = 5u; at < module.size();) {
			const uint32_t wc = module[at] >> 16u;
			const uint32_t op = module[at] & 0xffffu;
			if (wc == 0u || at + wc > module.size()) {
				safe_fast_float = false;
				break;
			}
			if ((fast_float_mode == 2u && op == spv::OpLoopMerge) ||
			    (op == spv::OpCapability && wc >= 2u &&
			     (module[at + 1u] == spv::CapabilityFloat64 ||
			      module[at + 1u] == spv::CapabilityRayQueryKHR))) {
				safe_fast_float = false;
				break;
			}
			at += wc;
		}
		if (safe_fast_float) {
			std::vector<uint32_t> stripped;
			stripped.reserve(module.size());
			stripped.insert(stripped.end(), module.begin(), module.begin() + 5);
			for (size_t at = 5u; at < module.size();) {
				const uint32_t wc   = module[at] >> 16u;
				const uint32_t op   = module[at] & 0xffffu;
				bool           drop = false;
				if (op == spv::OpExecutionMode && wc >= 3u &&
				    module[at + 2u] == spv::ExecutionModeSignedZeroInfNanPreserve) {
					drop = true;
				} else if (op == spv::OpCapability && wc >= 2u &&
				           module[at + 1u] == spv::CapabilitySignedZeroInfNanPreserve) {
					drop = true;
				} else if (op == spv::OpExtension && wc >= 2u) {
					const char* ext = reinterpret_cast<const char*>(module.data() + at + 1u);
					if (std::string_view(ext) == "SPV_KHR_float_controls") {
						drop = true;
					}
				}
				if (!drop) {
					stripped.insert(stripped.end(), module.begin() + static_cast<ptrdiff_t>(at),
					                module.begin() + static_cast<ptrdiff_t>(at + wc));
				}
				at += wc;
			}
			module.swap(stripped);
		}
	}
#if defined(ANYPS5_KYTY)
	if (selected_module) {
		std::fprintf(stderr,"[kyty-forward-module] hash=%016" PRIx64 " words=%zu result=%zu fault_buffer=%u\n",
					 program.shader_hash, initial_words, module.size(), state.fault_buffer_variable);
	}
#endif
	return module;
}

}

// Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-21. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
