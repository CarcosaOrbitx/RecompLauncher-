#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_NEURALPASS_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_NEURALPASS_H_

#include "graphics/host_gpu/vulkanCommon.h"

namespace Libs::Graphics {
struct GraphicContext;
}

// "DLSS5" of the game menu: NVIDIA's neural rendering on each new picture before it is shown. Off unless the menu or
// SAROS_DLSS5 asks for it and the model is there (SAROS_DLSS5_DIR).
namespace Libs::Graphics::NeuralPass {

// Whether Apply has anything to do: switched on, or old images of an earlier mode still to free.
[[nodiscard]] bool Active();

// Changes the picture in place; it must be in layout GENERAL and stays there.
void Apply(GraphicContext& graphics, vk::CommandBuffer command, vk::Image picture, vk::Extent2D extent);

// Only with the device idle, before NGX shuts down.
void Destroy(GraphicContext& graphics);

}

#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
