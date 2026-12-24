#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

namespace Libs::Graphics {

struct ShaderStageRuntime;

vk::ShaderStageFlagBits NativeShaderStage(ShaderType stage);
vk::PipelineStageFlags  ShaderPipelineStages(vk::ShaderStageFlags stages);
vk::MemoryBarrier       MakeShaderWriteDependency();
vk::BufferMemoryBarrier MakeGdsDependency(vk::Buffer buffer);
bool HasShaderBufferWrites(const ShaderStageRuntime& runtime);
void ShaderAccessBarrier(CommandRecorder vk_buffer, vk::PipelineStageFlags source_stages);
void ShaderExecutionBarrier(CommandRecorder vk_buffer, vk::PipelineStageFlags source_stages,
                            vk::PipelineStageFlags destination_stages);
void ShaderWriteHazardBarrier(CommandRecorder        vk_buffer,
                              vk::PipelineStageFlags destination_stages,
                              vk::PipelineStageFlags extra_dst_stages = {},
                              vk::AccessFlags        extra_dst_access = {});
void ShaderWriteBarrier(CommandRecorder vk_buffer, vk::PipelineStageFlags source_stages);

}

#endif

// Saros-Recomp modified this file for the November 30, 2026 Windows performance profiles.
