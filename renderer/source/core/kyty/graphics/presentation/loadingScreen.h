#pragma once

#include <cstdint>
#include <functional>

// The screen "shaders are being compiled": shown while the renderer prepares what earlier sessions used. The game starts
// only when that is done, so nothing of it is compiled while playing. SAROS_LOADING_SCREEN=0 turns it off.
namespace Libs::Graphics::LoadingScreen {

enum class Stage : uint32_t { Cache, Shaders, Pipelines, Sessions };

struct Preparation {
	uint64_t done     = 0;
	uint64_t pending  = 0;
	bool     scanning = false; // the game files are still searched for shaders
};

// Shows the screen on a thread of its own. Later calls do nothing.
void Open();

// How far one part of the preparation is. From any thread.
void Report(Stage stage, uint64_t done, uint64_t total);

// The graphics driver is known. Whether an earlier start already compiled for it (its pipeline cache is on disk) decides
// what the screen says: compiling, just this once, or loading what is compiled.
void KnowDriver(uint32_t vendor, uint32_t device, uint32_t driver, const uint8_t* pipeline_cache_uuid);

// On the game's thread, once the game's window is there: keeps the screen up, and the game waiting, until nothing is
// left. The screen then says so and stays until the game shows its first picture.
void Finish(const std::function<Preparation()>& poll);

// The game has shown a picture: the screen goes. From any thread; cheap after the first call.
void GameShowsPicture();

}
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
