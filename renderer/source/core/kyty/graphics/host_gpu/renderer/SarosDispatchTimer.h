#pragma once

#include "common/frameCensus.h"
#include "graphics/host_gpu/renderer/firstComputeUse.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sarosTickFeed.h"
#include "graphics/host_gpu/renderer/sarosGpuTrail.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

inline void NoteSarosFirstUse(RenderContext& context, uint64_t hash, uint64_t module, vk::Pipeline pipeline,
                              uint32_t queue, const char* path, const char* command, bool guarded) {
	// One process-wide entry per target specialization, including previously unseen IDs.
	static std::array<std::atomic<uint64_t>, 32> seen {};
	for (size_t step = 0; step < seen.size(); ++step) {
		auto& slot = seen[(module + step) % seen.size()];
		auto prior = slot.load(std::memory_order_relaxed);
		if (prior == 0 && module != 0 && slot.compare_exchange_strong(prior, module, std::memory_order_relaxed)) {
			const uint64_t ns = Common::FrameCensus::Now();
			std::fprintf(stderr, "[compute-first-use] t_ns=%" PRIu64 " shader=%016" PRIx64
			             " module=%" PRIu64 " path=%s command=%s pipeline=0x%" PRIx64
			             " queue=%u frame=%d tick=%" PRIu64 " guarded=%d pid=%d\n",
			             ns, hash, module, path, command, SarosPipelineBits(pipeline),
			             queue, context.GetGpu().GetFrameNum(), context.GetCommandScheduler().CurrentTick(), guarded, SarosUsePid());
			return;
		}
		if (prior == module && module != 0) return;
	}
	static std::atomic_flag warned = ATOMIC_FLAG_INIT;
	if (!warned.test_and_set(std::memory_order_relaxed)) {
		std::fprintf(stderr, "[compute-first-use] coverage_incomplete\n");
	}
}

enum class SarosBucket : uint8_t {
	Compute = 0,
	Graphics,
	ScatterUpload,
	TransferUpload,
	RtSetup,
	RtBlas,
	RtTlasWalk,
	RtVerify,
	RtTlasBuild,
	RtReadback,
	RtHle,
	Tiler,
	TexTransfer,
	Pssr,
	StencilRefresh,
	StencilWriteback,
	RtBlasBuild,
	Count
};

inline constexpr uint32_t kInvalidSarosBucket = UINT32_MAX;

inline const char* SarosBucketName(SarosBucket b) noexcept {
	static constexpr std::array<const char*, static_cast<size_t>(SarosBucket::Count)> kNames {
	    "compute",
	    "graphics",
	    "scatter_upload",
	    "transfer_upload",
	    "rt_setup",
	    "rt_blas",
	    "rt_tlas_walk",
	    "rt_verify",
	    "rt_tlas_build",
	    "rt_readback",
	    "rt_hle",
	    "tiler",
	    "tex_transfer",
	    "pssr",
	    "stencil_refresh",
	    "stencil_writeback",
	    "rt_blas_build",
	};
	return kNames[static_cast<size_t>(b)];
}

struct SarosBucketTimerState {
	static constexpr uint32_t kMaxQueries = 16384;

	struct Entry {
		SarosBucket bucket     = SarosBucket::Compute;
		uint32_t    q_start    = 0;
		uint32_t    q_end      = UINT32_MAX;
		uint64_t    tag        = 0;
		uint64_t    start_tick = 0;
		uint64_t    end_tick   = 0;
		std::array<uint32_t, GapNotes::Kinds> before {}; // recorded since the timed command before this one
	};

	struct FrameCapture {
		int                frame     = -1;
		uint64_t           record_begin_ns = 0;
		vk::QueryPool      pool      = nullptr;
		uint32_t           next_q    = 0;
		bool               truncated = false;
		std::vector<Entry> entries;
	};

	std::shared_ptr<FrameCapture> active;
	uint32_t                      active_depth    = 0;
	uint32_t                      graphics_handle = kInvalidSarosBucket;
	int                           last_seen_frame = -1;

	static SarosBucketTimerState& Instance() noexcept {
		static SarosBucketTimerState instance;
		return instance;
	}

	static bool Enabled() noexcept {
		static const bool enabled = [] {
			const char* value = std::getenv("KYTY_GPU_BUCKET_TIMER");
			return value != nullptr && std::string_view(value) == "1";
		}();
		return enabled;
	}

	static bool Supported(GraphicContext& graphics) noexcept {
		static const bool supported = [&] {
			uint32_t count = 0;
			graphics.physical_device.getQueueFamilyProperties(&count, nullptr);
			std::vector<vk::QueueFamilyProperties> families(count);
			graphics.physical_device.getQueueFamilyProperties(&count, families.data());
			const auto bits =
			    graphics.queue_family < count ? families[graphics.queue_family].timestampValidBits : 0;
			return bits == 64;
		}();
		return supported;
	}

	static void FlushFrame(RenderContext& context, std::shared_ptr<FrameCapture> cap) {
		if (!cap || !cap->pool) {
			return;
		}
		const auto   device = context.GetGraphics().device;
		const double period = context.GetGraphics().physical_device_properties.limits.timestampPeriod;
		auto&        sched  = context.GetCommandScheduler();
		sched.DeferHostOperation([cap = std::move(cap), device, period] {
			const uint32_t count = cap->next_q;
			if (count >= 2 && !cap->entries.empty()) {
				std::vector<uint64_t> ts(count, 0);
				const auto res = device.getQueryPoolResults(
				    cap->pool, 0, count, ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
				    vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
				if (res == vk::Result::eSuccess) {
					const auto observed_ns = Common::FrameCensus::Now();
					constexpr size_t N = static_cast<size_t>(SarosBucket::Count);
					std::array<double, N>   bucket_ms {};
					std::array<uint32_t, N> bucket_cnt {};
					std::unordered_map<uint64_t, std::pair<double, uint32_t>> gfx_tags;
					std::unordered_map<uint64_t, std::pair<double, uint32_t>> cmp_tags;
					std::unordered_map<uint32_t, std::pair<double, uint32_t>> gap_pairs;
					// The gaps between two dispatches: how large they are, and between which shaders.
					struct ShaderGap {
						double   ms  = 0.0;
						double   max = 0.0;
						uint32_t n   = 0;
					};
					std::map<std::pair<uint64_t, uint64_t>, ShaderGap> shader_gaps;
					std::array<std::pair<double, uint32_t>, 6>         shader_gap_sizes {};
					uint64_t                                           prev_tag = 0;
					struct GapKind {
						double                                ms = 0.0;
						uint32_t                              n  = 0;
						std::array<uint32_t, GapNotes::Kinds> count {};
					};
					std::map<uint32_t, GapKind> gap_kinds;

					double   same_tick_gap_ms  = 0.0;
					double   cross_tick_gap_ms = 0.0;
					uint32_t same_tick_gaps    = 0;
					uint32_t cross_tick_gaps   = 0;
					std::array<std::pair<double, uint32_t>, 4> feed_gaps {};
					std::array<std::pair<double, uint32_t>, 6> cross_sizes {};
					uint32_t unique_ticks      = 0;
					uint64_t prev_tick_seen    = UINT64_MAX;

					uint32_t    first_q     = UINT32_MAX;
					uint32_t    last_q      = 0;
					bool        has_prev    = false;
					uint32_t    prev_end_q  = 0;
					uint64_t    prev_end_tk = 0;
					SarosBucket prev_bucket = SarosBucket::Compute;

					for (const auto& e: cap->entries) {
						if (e.q_end == UINT32_MAX || e.q_end >= count || e.q_start >= count) {
							continue;
						}
						if (first_q == UINT32_MAX) first_q = e.q_start;
						last_q = std::max(last_q, e.q_end);
						if (e.start_tick != prev_tick_seen) {
							prev_tick_seen = e.start_tick;
							++unique_ticks;
						}
						if (e.end_tick != prev_tick_seen) {
							prev_tick_seen = e.end_tick;
							++unique_ticks;
						}
						if (has_prev && e.q_start >= prev_end_q) {
							const double gap_ms =
							    ts[e.q_start] > ts[prev_end_q]
							        ? static_cast<double>(ts[e.q_start] - ts[prev_end_q]) * period / 1e6
							        : 0.0;
							uint32_t kinds = 0;
							for (uint32_t k = 0; k < GapNotes::Kinds; ++k) kinds |= e.before[k] != 0 ? 1u << k : 0u;
							auto& held = gap_kinds[kinds];
							held.ms += gap_ms;
							held.n++;
							for (uint32_t k = 0; k < GapNotes::Kinds; ++k) held.count[k] += e.before[k];
							if (e.start_tick == prev_end_tk) {
								same_tick_gap_ms += gap_ms;
								++same_tick_gaps;
								const uint32_t pk = (static_cast<uint32_t>(prev_bucket) << 8u) |
								                    static_cast<uint32_t>(e.bucket);
								auto& gp = gap_pairs[pk];
								gp.first += gap_ms;
								gp.second += 1;
								if (prev_bucket == SarosBucket::Compute && e.bucket == SarosBucket::Compute) {
									auto& pair = shader_gaps[{prev_tag, e.tag}];
									pair.ms += gap_ms;
									pair.max = std::max(pair.max, gap_ms);
									pair.n++;
									auto& size = shader_gap_sizes[gap_ms < 0.002 ? 0 : gap_ms < 0.005 ? 1 : gap_ms < 0.01 ? 2 : gap_ms < 0.03 ? 3 : gap_ms < 0.1 ? 4 : 5];
									size.first += gap_ms;
									size.second++;
								}
							} else {
								cross_tick_gap_ms += gap_ms;
								++cross_tick_gaps;
								auto feed = SarosFeed::Unknown;
								for (auto tick = std::max(prev_end_tk + 1, e.start_tick - std::min<uint64_t>(e.start_tick, 16)); tick <= e.start_tick; ++tick)
									feed = std::max(feed, SarosTickFeed::Instance().Of(tick));
								auto& kind = feed_gaps[static_cast<size_t>(feed)];
								auto& size = cross_sizes[gap_ms < 0.01 ? 0 : gap_ms < 0.03 ? 1 : gap_ms < 0.1 ? 2 : gap_ms < 0.3 ? 3 : gap_ms < 1.0 ? 4 : 5];
								kind.first += gap_ms;
								++kind.second;
								size.first += gap_ms;
								++size.second;
							}
						}
						const double dur_ms =
						    ts[e.q_end] > ts[e.q_start]
						        ? static_cast<double>(ts[e.q_end] - ts[e.q_start]) * period / 1e6
						        : 0.0;
						const size_t bi = static_cast<size_t>(e.bucket);
						bucket_ms[bi] += dur_ms;
						bucket_cnt[bi] += 1;
						if (e.bucket == SarosBucket::Graphics) {
							auto& g = gfx_tags[e.tag];
							g.first += dur_ms;
							g.second += 1;
						} else if (e.bucket == SarosBucket::Compute) {
							auto& c = cmp_tags[e.tag];
							c.first += dur_ms;
							c.second += 1;
						}
						has_prev    = true;
						prev_end_q  = e.q_end;
						prev_end_tk = e.end_tick;
						prev_bucket = e.bucket;
						prev_tag    = e.tag;
					}

					const double span_ms =
					    (first_q != UINT32_MAX && ts[last_q] > ts[first_q])
					        ? static_cast<double>(ts[last_q] - ts[first_q]) * period / 1e6
					        : 0.0;
					double sum_buckets_ms = 0.0;
					for (double v: bucket_ms) sum_buckets_ms += v;
					const double active_est_ms = sum_buckets_ms + same_tick_gap_ms;

					std::fprintf(
					    stderr,
					    "[saros-gpu-buckets] frame=%d span=%.3fms active=%.3fms sum=%.3fms same_gap=%.3fms(%u) cross_gap=%.3fms(%u) ticks=%u q=%u%s"
					    " record_begin_ns=%" PRIu64 " observed_ns=%" PRIu64 " |",
					    cap->frame, span_ms, active_est_ms, sum_buckets_ms, same_tick_gap_ms, same_tick_gaps,
					    cross_tick_gap_ms, cross_tick_gaps, unique_ticks, count,
					    cap->truncated ? " TRUNC" : "", cap->record_begin_ns, observed_ns);
					for (size_t i = 0; i < N; ++i) {
						if (bucket_cnt[i] != 0) {
							std::fprintf(stderr, " %s=%.3f(%u)",
							             SarosBucketName(static_cast<SarosBucket>(i)), bucket_ms[i],
							             bucket_cnt[i]);
						}
					}
					std::fprintf(stderr, "\n");

					{
						std::vector<std::pair<uint32_t, GapKind>> list(gap_kinds.begin(), gap_kinds.end());
						std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
						constexpr std::array<const char*, GapNotes::Kinds> names {"barrier", "gfxbarrier", "host", "image", "copy", "imgcopy", "fill", "clear", "dispatch", "custom"};
						std::fprintf(stderr, "[saros-gpu-gap] frame=%d", cap->frame);
						for (size_t i = 0; i < std::min<size_t>(list.size(), 14); ++i) {
							std::fprintf(stderr, " | %.3fms(%u)", list[i].second.ms, list[i].second.n);
							for (uint32_t k = 0; k < GapNotes::Kinds; ++k)
								if (list[i].second.count[k] != 0) std::fprintf(stderr, " %s=%u", names[k], list[i].second.count[k]);
						}
						std::fprintf(stderr, "\n");
					}

					std::fprintf(stderr,
					             "[saros-gpu-cross] frame=%d inside=%.3fms(%u) fed=%.3fms(%u) starved=%.3fms(%u) unknown=%.3fms(%u)"
					             " | <10us=%.3fms(%u) <30us=%.3fms(%u) <100us=%.3fms(%u) <300us=%.3fms(%u) <1ms=%.3fms(%u) more=%.3fms(%u)\n",
					             cap->frame, feed_gaps[1].first, feed_gaps[1].second, feed_gaps[2].first, feed_gaps[2].second,
					             feed_gaps[3].first, feed_gaps[3].second, feed_gaps[0].first, feed_gaps[0].second, cross_sizes[0].first,
					             cross_sizes[0].second, cross_sizes[1].first, cross_sizes[1].second, cross_sizes[2].first, cross_sizes[2].second,
					             cross_sizes[3].first, cross_sizes[3].second, cross_sizes[4].first, cross_sizes[4].second, cross_sizes[5].first,
					             cross_sizes[5].second);

					// Top graphics render pass sizes
					if (!gfx_tags.empty()) {
						std::vector<std::pair<uint64_t, std::pair<double, uint32_t>>> top(gfx_tags.begin(),
						                                                                  gfx_tags.end());
						std::sort(top.begin(), top.end(),
						          [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
						std::fprintf(stderr, "[saros-gpu-gfx] frame=%d top:", cap->frame);
						for (size_t i = 0; i < std::min<size_t>(top.size(), 8); ++i) {
							const uint64_t t = top[i].first;
							const uint32_t w = static_cast<uint32_t>(t & 0xffffu);
							const uint32_t h = static_cast<uint32_t>((t >> 16u) & 0xffffu);
							const uint32_t c = static_cast<uint32_t>((t >> 32u) & 0xffu);
							const uint32_t d = static_cast<uint32_t>((t >> 40u) & 0xffu);
							std::fprintf(stderr, " %ux%u(c%u,d%u)=%.3fms(%u)", w, h, c, d,
							             top[i].second.first, top[i].second.second);
						}
						std::fprintf(stderr, "\n");
					}

					// Top compute shaders by GPU time
					if (!cmp_tags.empty()) {
						std::vector<std::pair<uint64_t, std::pair<double, uint32_t>>> top(cmp_tags.begin(),
						                                                                  cmp_tags.end());
						std::sort(top.begin(), top.end(),
						          [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
						std::fprintf(stderr, "[saros-gpu-cmp] frame=%d top:", cap->frame);
						for (size_t i = 0; i < std::min<size_t>(top.size(), 10); ++i) {
							std::fprintf(stderr, " %016llx=%.3fms(%u)",
							             static_cast<unsigned long long>(top[i].first),
							             top[i].second.first, top[i].second.second);
						}
						std::fprintf(stderr, "\n");
					}

					if (!shader_gaps.empty()) {
						std::vector<std::pair<std::pair<uint64_t, uint64_t>, ShaderGap>> top(shader_gaps.begin(), shader_gaps.end());
						std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
						std::fprintf(stderr, "[saros-gpu-c2c] frame=%d", cap->frame);
						static constexpr const char* names[] = {"<2us", "<5us", "<10us", "<30us", "<100us", "more"};
						for (size_t i = 0; i < shader_gap_sizes.size(); ++i)
							std::fprintf(stderr, " %s=%.3fms(%u)", names[i], shader_gap_sizes[i].first, shader_gap_sizes[i].second);
						std::fprintf(stderr, " |");
						for (size_t i = 0; i < std::min<size_t>(top.size(), 12); ++i)
							std::fprintf(stderr, " %08llx>%08llx=%.3f(%u,max %.3f)", static_cast<unsigned long long>(top[i].first.first >> 32u),
							             static_cast<unsigned long long>(top[i].first.second >> 32u), top[i].second.ms, top[i].second.n,
							             top[i].second.max);
						std::fprintf(stderr, "\n");
					}

					// Top same-tick gaps (reveals big barriers or uninstrumented GPU work!)
					if (!gap_pairs.empty()) {
						std::vector<std::pair<uint32_t, std::pair<double, uint32_t>>> top(gap_pairs.begin(),
						                                                                  gap_pairs.end());
						std::sort(top.begin(), top.end(),
						          [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
						std::fprintf(stderr, "[saros-gpu-gaps] frame=%d top:", cap->frame);
						for (size_t i = 0; i < std::min<size_t>(top.size(), 6); ++i) {
							const auto a = static_cast<SarosBucket>(top[i].first >> 8u);
							const auto b = static_cast<SarosBucket>(top[i].first & 0xffu);
							std::fprintf(stderr, " %s->%s=%.3fms(%u)", SarosBucketName(a), SarosBucketName(b),
							             top[i].second.first, top[i].second.second);
						}
						std::fprintf(stderr, "\n");
					}
				}
			}
			device.destroyQueryPool(cap->pool, nullptr);
		});
	}
};

// KYTY_SAROS_GPU_DETAIL=1 prints the detail lines of frame 1200; KYTY_SAROS_GPU_DETAIL_FRAMES=a,b,... of those frames.
inline bool SarosGpuDetailFrame(RenderContext& context, bool any_thread = false) noexcept {
	static const std::vector<int> frames = [] {
		std::vector<int> list;
		if (const char* value = std::getenv("KYTY_SAROS_GPU_DETAIL_FRAMES")) {
			for (const char* p = value; *p;) {
				char*      end = nullptr;
				const long n   = std::strtol(p, &end, 10);
				if (end == p) break;
				list.push_back(static_cast<int>(n));
				p = *end == ',' ? end + 1 : end;
			}
		} else if (const char* value = std::getenv("KYTY_SAROS_GPU_DETAIL"); value && std::string_view(value) == "1") {
			list.push_back(1200);
		}
		return list;
	}();
	if (frames.empty() || (!any_thread && !GuestGpu::IsGpuThread())) {
		return false;
	}
	const int frame = context.GetGpu().GetFrameNum();
	return std::find(frames.begin(), frames.end(), frame) != frames.end();
}

// The compute shader whose dispatch is being recorded on this thread (detail-frame labels only).
inline uint64_t& SarosCurrentShader() noexcept {
	static thread_local uint64_t hash = 0;
	return hash;
}

// Offset of a code address from this module's base, for resolving a caller with the linker map.
extern "C" char __ImageBase;
inline unsigned long long SarosCodeRva(const void* address) noexcept {
	return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(address) -
	                                       reinterpret_cast<uintptr_t>(&__ImageBase));
}

inline void LeaveSarosTrail(RenderContext& context, const CommandRecorder& command, SarosBucket bucket, uint64_t tag) {
	if (!SarosGpuTrail::Wanted() || !context.GetGraphics().gpu_trail_enabled) return;
	const auto marker = SarosGpuTrail::Marker(static_cast<uint32_t>(bucket), tag);
	command.Custom([marker](vk::CommandBuffer c) { c.setCheckpointNV(reinterpret_cast<const void*>(marker)); });
}

inline uint32_t BeginSarosBucket(RenderContext& context, const CommandRecorder& command,
                                 SarosBucket bucket, uint64_t tag = 0) {
	LeaveSarosTrail(context, command, bucket, tag);
	if (!SarosBucketTimerState::Enabled() || !GuestGpu::IsGpuThread()) {
		return kInvalidSarosBucket;
	}
	auto& state = SarosBucketTimerState::Instance();
	const int frame = context.GetGpu().GetFrameNum();
	if (state.active && state.active->frame != frame) {
		auto finished = std::move(state.active);
		state.active_depth    = 0;
		state.graphics_handle = kInvalidSarosBucket;
		SarosBucketTimerState::FlushFrame(context, std::move(finished));
	}
	if (frame <= 0 || (frame % 60) != 0) {
		return kInvalidSarosBucket;
	}
	if (state.active_depth != 0) {
		return kInvalidSarosBucket;
	}
	auto& graphics = context.GetGraphics();
	if (!SarosBucketTimerState::Supported(graphics)) {
		return kInvalidSarosBucket;
	}
	if (!state.active) {
		if (context.GetCommandScheduler().Current().IsRendering()) {
			return kInvalidSarosBucket;
		}
		vk::QueryPoolCreateInfo info {};
		info.queryType  = vk::QueryType::eTimestamp;
		info.queryCount = SarosBucketTimerState::kMaxQueries;
		vk::QueryPool pool {};
		if (graphics.device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess) {
			return kInvalidSarosBucket;
		}
		auto cap   = std::make_shared<SarosBucketTimerState::FrameCapture>();
		cap->frame = frame;
		cap->record_begin_ns = Common::FrameCensus::Now();
		cap->pool  = pool;
		cap->entries.reserve(2048);
		command.Custom([pool](vk::CommandBuffer c) {
			c.resetQueryPool(pool, 0, SarosBucketTimerState::kMaxQueries);
		});
		state.active = std::move(cap);
	}
	auto& cap = *state.active;
	const auto before = std::exchange(GapNotes::Now().count, {});
	if (cap.next_q + 2u > SarosBucketTimerState::kMaxQueries) {
		cap.truncated = true;
		return kInvalidSarosBucket;
	}
	const uint32_t q_start = cap.next_q++;
	const auto     pool    = cap.pool;
	command.Custom([pool, q_start](vk::CommandBuffer c) {
		c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, q_start);
	});
	const uint32_t handle = static_cast<uint32_t>(cap.entries.size());
	cap.entries.push_back(SarosBucketTimerState::Entry {
	    .bucket     = bucket,
	    .q_start    = q_start,
	    .q_end      = UINT32_MAX,
	    .tag        = tag,
	    .start_tick = context.GetCommandScheduler().CurrentTick(),
	    .end_tick   = 0,
	    .before     = before,
	});
	state.active_depth = 1;
	return handle;
}

inline void EndSarosBucket(RenderContext& context, const CommandRecorder& command, uint32_t handle) {
	if (handle == kInvalidSarosBucket) {
		return;
	}
	auto& state = SarosBucketTimerState::Instance();
	if (!state.active || handle >= state.active->entries.size()) {
		state.active_depth = 0;
		return;
	}
	auto& cap = *state.active;
	if (cap.next_q < SarosBucketTimerState::kMaxQueries) {
		const uint32_t q_end = cap.next_q++;
		const auto     pool  = cap.pool;
		command.Custom([pool, q_end](vk::CommandBuffer c) {
			c.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, q_end);
		});
		GapNotes::Now().count        = {};
		cap.entries[handle].q_end    = q_end;
		cap.entries[handle].end_tick = context.GetCommandScheduler().CurrentTick();
	}
	if (state.active_depth > 0) {
		--state.active_depth;
	}
}

struct SarosBucketScope {
	RenderContext&  context;
	CommandRecorder command;
	uint32_t        handle = kInvalidSarosBucket;
	SarosBucketScope(RenderContext& ctx, const CommandRecorder& cmd, SarosBucket bucket, uint64_t tag = 0)
	    : context(ctx), command(cmd), handle(BeginSarosBucket(ctx, cmd, bucket, tag)) {}
	~SarosBucketScope() { EndSarosBucket(context, command, handle); }
	SarosBucketScope(const SarosBucketScope&)            = delete;
	SarosBucketScope& operator=(const SarosBucketScope&) = delete;
};

inline void BeginSarosGraphicsBucket(RenderContext& context, const CommandRecorder& command,
                                     uint32_t width, uint32_t height, uint32_t colors, bool depth) {
	if (!SarosBucketTimerState::Enabled() && !SarosGpuTrail::Wanted()) return;
	const uint64_t tag = (static_cast<uint64_t>(width) & 0xffffu) |
	                     ((static_cast<uint64_t>(height) & 0xffffu) << 16u) |
	                     ((static_cast<uint64_t>(colors) & 0xffu) << 32u) |
	                     (static_cast<uint64_t>(depth ? 1u : 0u) << 40u);
	auto& state = SarosBucketTimerState::Instance();
	state.graphics_handle = BeginSarosBucket(context, command, SarosBucket::Graphics, tag);
}

inline void EndSarosGraphicsBucket(RenderContext& context, const CommandRecorder& command) {
	if (!SarosBucketTimerState::Enabled()) return;
	auto& state = SarosBucketTimerState::Instance();
	const uint32_t h = std::exchange(state.graphics_handle, kInvalidSarosBucket);
	EndSarosBucket(context, command, h);
}

inline vk::QueryPool BeginSarosDispatchSample(RenderContext& context, const CommandRecorder& command, uint64_t code,
                                              vk::PipelineStageFlagBits stage = vk::PipelineStageFlagBits::eComputeShader) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SAROS_DISPATCH_TIMER");
		return value && std::string_view(value) == "1";
	}();
	if (!enabled) return {};
	const bool in_rendering = context.GetCommandScheduler().Current().IsRendering();
	auto& graphics = context.GetGraphics();
	// An active render pass needs a host-side reset. Device setup enables that feature for occlusion queries.
	if (in_rendering && !graphics.occlusion_queries_enabled) return {};
	static const auto extra = [] {
		const char* value = std::getenv("KYTY_EXTRA_TIMED_SHADER");
		return value == nullptr ? 0ull : std::strtoull(value, nullptr, 16);
	}();
	if ((extra == 0 || code != extra)) {
		const int frame = context.GetGpu().GetFrameNum();
		// While a frame trace (KYTY_FRAME_TRACE) records, every frame is timed so the two can be laid side by side.
		const bool tracing = Common::FrameCensus::g_trace_state.load(std::memory_order_relaxed) == 1;
		if (frame <= 0 || (frame % 60 != 0 && !tracing)) return {};
		static thread_local int last_frame = -1;
		static thread_local unsigned count = 0;
		if (last_frame != frame) { last_frame = frame; count = 0; }
		static const unsigned limit = [] {
			const char* value = std::getenv("KYTY_SAROS_FULL_CENSUS");
			return value && std::string_view(value) == "1" ? 4096u : 512u;
		}();
		if (count >= limit) {
			if (count == limit) std::fprintf(stderr, "[saros-gpu-clock] census truncated frame=%d\n", frame);
			++count;
			return {};
		}
		++count;
	}
	static const bool supported = [&] {
		uint32_t count = 0;
		graphics.physical_device.getQueueFamilyProperties(&count, nullptr);
		std::vector<vk::QueueFamilyProperties> families(count);
		graphics.physical_device.getQueueFamilyProperties(&count, families.data());
		const auto bits = graphics.queue_family < count ? families[graphics.queue_family].timestampValidBits : 0;
		std::fprintf(stderr, "[saros-gpu-clock] queue_bits=%u timestamp_ns=%.6f\n", bits,
		             graphics.physical_device_properties.limits.timestampPeriod);
		return bits == 64;
	}();
	if (!supported) return {};
	vk::QueryPoolCreateInfo info {};
	info.queryType = vk::QueryType::eTimestamp;
	info.queryCount = 2;
	vk::QueryPool pool {};
	if (graphics.device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess) {
		std::fprintf(stderr, "[saros-gpu-clock] query allocation failed\n");
		return {};
	}
	if (in_rendering) graphics.device.resetQueryPool(pool, 0, 2);
	command.sarosDispatchTimestamp(pool, true, stage, !in_rendering);
	return pool;
}

inline void EndSarosDispatchSample(RenderContext& context, const CommandRecorder& command, vk::QueryPool pool,
                                   uint64_t frame, uint64_t code, const char* path,
                                   vk::PipelineStageFlagBits stage = vk::PipelineStageFlagBits::eComputeShader) {
	if (!pool) return;
	command.sarosDispatchTimestamp(pool, false, stage);
	const auto device = context.GetGraphics().device;
	const double period = context.GetGraphics().physical_device_properties.limits.timestampPeriod;
	auto& scheduler = context.GetCommandScheduler();
	const auto tick = scheduler.CurrentTick();
	const auto recorded_ns = Common::FrameCensus::Now();
	scheduler.DeferHostOperation([=] {
		uint64_t clocks[2] {};
		const auto result = device.getQueryPoolResults(pool, 0, 2, sizeof(clocks), clocks, sizeof(uint64_t),
		                                                vk::QueryResultFlagBits::e64);
		if (result == vk::Result::eSuccess) {
			std::fprintf(stderr, "[saros-gpu-clock] frame=%" PRIu64 " tick=%" PRIu64 " code=%016" PRIx64 " path=%s gpu_ns=%.0f at=%.0f recorded_ns=%" PRIu64 " observed_ns=%" PRIu64 "\n",
			             frame, tick, code, path, static_cast<double>(clocks[1] - clocks[0]) * period,
			             static_cast<double>(clocks[0]) * period, recorded_ns, Common::FrameCensus::Now());
		} else {
			std::fprintf(stderr, "[saros-gpu-clock] unavailable after completed tick=%" PRIu64 " result=%d\n",
			             tick, static_cast<int>(result));
		}
		device.destroyQueryPool(pool, nullptr);
	});
}
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revisions: 2026-11-21, 2026-11-22. Public source revision: 2026-11-22.
// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
