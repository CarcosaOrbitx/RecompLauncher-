#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_GAMEMENU_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_GAMEMENU_H_

#include <cstdint>
#include <vector>

struct tagMSG;

// The settings menu over the game picture: F10, on a controller L3 + Options. What it offers comes from a file the
// launcher writes before the start (SAROS_MENU_FILE, without it F10 does nothing). Console variables change at once on
// the game's own thread, the other settings with the next start. The launcher takes the choices over from
// SAROS_MENU_RESULT.
namespace Libs::Graphics::GameMenu {

struct Live {
	float fps    = 0; // displayed
	float real   = 0; // of them made by the game, 0 without frame generation
	float low    = 0; // average of the slowest percent
};

// Once per presented picture, cheap: reads the file and puts the hooks in.
void Tick() noexcept;

// Every message of the game window, before the game sees it. The menu empties those it takes.
void OnMessage(tagMSG& message) noexcept;

[[nodiscard]] bool     Visible() noexcept;
[[nodiscard]] uint64_t Revision() noexcept; // another number = the picture of the menu changed

// On the drawing thread: the menu as RGBA with straight alpha. output = size of the game picture.
bool Draw(int output_width, int output_height, const Live& live, int& width, int& height, std::vector<uint32_t>& pixels);

// The mouse pointer inside the output picture. False while it is not to be drawn.
bool Pointer(int& x, int& y) noexcept;

// The FPS limit the menu was switched to, in displayed frames per second (0 = none); -1 while the start's limit holds.
[[nodiscard]] int FpsLimit() noexcept;

// Whether the menu switched the frame generation (1 on, 0 off), for the pacing of its pairs; -1 while the start's choice holds.
[[nodiscard]] int FrameGeneration() noexcept;

// The F6 display follows the menu: -1 = nothing to change, else 0 or 1 (reading it clears it).
int TakeFpsDisplay() noexcept;
// The note about new shaders follows the menu the same way.
int TakeShaderNote() noexcept;

// "DLSS5" (NeuralPass) follows the menu: the mode (0 off, 1 half size, 2 full size) and the strength in percent;
// -1 while the start's choice holds.
[[nodiscard]] int NeuralMode() noexcept;
[[nodiscard]] int NeuralStrength() noexcept;

}

#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
