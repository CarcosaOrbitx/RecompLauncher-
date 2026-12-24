#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_HUDOVERLAY_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_HUDOVERLAY_H_

#include "graphics/host_gpu/vulkanCommon.h"

namespace Libs::Graphics {

struct GraphicContext;

// Small panels over the game picture: the frame rate (F6, starts shown) and a note at the top while the game builds shaders
// it has never met. SAROS_FPS_OVERLAY / SAROS_SHADER_NOTE = 0 or 1 set the start state. The key only shows and hides.
namespace HudOverlay {

// Once per presented picture. Returns whether a panel is to be drawn.
bool Tick() noexcept;

// Frame generation: milliseconds between two real frames (0 = no generated frames). Shown next to the frame rate.
void SetSourcePeriod(float ms) noexcept;

// On the presenting thread, before Record. Returns false while nothing is ready to draw.
bool Prepare(GraphicContext& graphics, vk::Extent2D extent, vk::Format format);

// Inside a dynamic rendering pass on the output image.
void Record(vk::CommandBuffer command);

}

}

#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
