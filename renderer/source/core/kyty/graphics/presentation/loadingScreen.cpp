#include "graphics/presentation/loadingScreen.h"

#include "common/logging/log.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>

#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "user32.lib")
#endif

namespace Libs::Graphics::LoadingScreen {

#if defined(_WIN32)

namespace {

constexpr UINT MessageMove = WM_APP + 1; // the game's window is there: the screen belongs on its monitor

// How long the screen says "ready" at least, and at most when the game shows no picture.
constexpr uint64_t ReadyShortest = 2500; // ms
constexpr uint64_t ReadyLongest  = 45000;

// The share of the bar each part gets: loading the driver's cache, the stored shaders, their pipelines, the rest.
constexpr std::array<double, 4> StageFrom {0.00, 0.04, 0.28, 0.93};
constexpr std::array<double, 4> StageTo {0.04, 0.28, 0.93, 1.00};

std::atomic<uint32_t> g_stage {0};
std::atomic<uint64_t> g_done {0};
std::atomic<uint64_t> g_total {0};
std::atomic<HWND>     g_window {nullptr};
std::atomic<bool>     g_started {false}; // the screen's thread has created its window, or given up
std::atomic<bool>     g_open {false};
std::atomic<uint64_t> g_opened_at {0}; // GetTickCount64 values
std::atomic<uint64_t> g_ready_at {0};  // 0 while the preparation runs
std::atomic<bool>     g_picture_shown {false};
std::atomic<uint64_t> g_pipelines {0}; // how many the stored shaders gave
std::atomic<int>      g_compiled_before {-1}; // -1 until the driver is known, then 0 or 1

struct Picture {
	bool     german = false;
	double   shown  = 0.0; // of the bar, 0 to 1; it only goes forward
	uint64_t ticks  = 0;
	uint32_t stage  = 0;
	uint64_t since  = 0; // the tick the current part began at
	// The estimate of the time left counts from the first number of the part.
	uint64_t timed_at   = 0; // GetTickCount64
	uint64_t timed_from = 0;
	uint32_t timed      = UINT32_MAX;
	HDC      memory = nullptr;
	HBITMAP  bitmap = nullptr;
	int      width  = 0;
	int      height = 0;
};

Picture g_picture; // only the screen's thread

// The game's language if the start sets one (the console's numbers: 4 is German), else that of Windows.
bool German() {
	if (const char* ui = std::getenv("SAROS_UI_LANGUAGE"); ui != nullptr) return std::string_view(ui) == "de"; // the launcher's language
	const char* language = std::getenv("ANYPS5_LANGUAGE");
	return language != nullptr ? std::string_view(language) == "4" : PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_GERMAN;
}

std::wstring Grouped(uint64_t value, wchar_t separator) {
	auto text = std::to_wstring(value);
	for (int at = static_cast<int>(text.size()) - 3; at > 0; at -= 3) {
		text.insert(static_cast<size_t>(at), 1, separator);
	}
	return text;
}

void Fill(HDC dc, int left, int top, int right, int bottom, COLORREF color) {
	const RECT rect {left, top, right, bottom};
	const auto brush = CreateSolidBrush(color);
	FillRect(dc, &rect, brush);
	DeleteObject(brush);
}

// Text centred on x, or ending at it (align DT_RIGHT), or starting at it (DT_LEFT). Returns its width.
int Text(HDC dc, int x, int y, int size, int weight, COLORREF color, std::wstring_view text, UINT align = DT_CENTER,
         int spacing = 0) {
	const auto font = CreateFontW(-size, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS,
	                              CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
	const auto old = SelectObject(dc, font);
	SetTextColor(dc, color);
	SetTextCharacterExtra(dc, spacing);
	SIZE extent {};
	GetTextExtentPoint32W(dc, text.data(), static_cast<int>(text.size()), &extent);
	const int left = align == DT_RIGHT ? x - extent.cx : align == DT_LEFT ? x : x - extent.cx / 2;
	TextOutW(dc, left, y, text.data(), static_cast<int>(text.size()));
	SetTextCharacterExtra(dc, 0);
	SelectObject(dc, old);
	DeleteObject(font);
	return extent.cx;
}

void Draw(HDC dc, int width, int height) {
	auto&      picture = g_picture;
	const auto ready   = g_ready_at.load();
	const auto stage   = ready != 0 ? 3u : std::min<uint32_t>(g_stage.load(), 3u);
	const auto total   = ready != 0 ? 1u : g_total.load();
	const auto done    = ready != 0 ? 1u : std::min(g_done.load(), total);
	if (stage != picture.stage) {
		picture.stage = stage;
		picture.since = picture.ticks;
	}
	// A part that cannot count yet still creeps forward, slower and slower, so that the bar never looks stuck.
	const double part = total != 0 ? static_cast<double>(done) / static_cast<double>(total)
	                               : 0.9 * (1.0 - std::exp(-static_cast<double>(picture.ticks - picture.since) / 150.0));
	const double aim = StageFrom[stage] + (StageTo[stage] - StageFrom[stage]) * part;
	picture.shown    = ready != 0 ? 1.0 : std::max(picture.shown, picture.shown + (aim - picture.shown) * 0.25);

	const double scale  = height / 1080.0;
	const auto   px     = [scale](double value) { return std::max(static_cast<int>(value * scale + 0.5), 1); };
	const int    middle = width / 2;

	Fill(dc, 0, 0, width, height, RGB(9, 9, 12));
	SetBkMode(dc, TRANSPARENT);
	Text(dc, middle, height * 24 / 100, px(96), FW_LIGHT, RGB(242, 238, 232), L"SAROS", DT_CENTER, px(30));
	// Compiling is said only when nothing is on disk for this driver yet: a normal start just loads what is compiled.
	const int before = g_compiled_before.load(std::memory_order_relaxed);
	// Shaders are only spoken of while they are compiled. At every later start they are just read: the screen then says
	// that the game starts, and nothing else.
	const bool compiling = before == 0;
	// In German with English below, so that it reads for everyone; in English alone.
	const wchar_t* title_english = ready != 0 ? (compiling ? L"\u2713 All shaders are ready" : L"\u2713 Ready")
	                                          : (compiling ? L"Compiling shaders \u2013 just this once" : L"Starting the game");
	const wchar_t* title_german  = ready != 0 ? (compiling ? L"\u2713 Alle Shader sind bereit" : L"\u2713 Bereit")
	                                          : (compiling ? L"Shader werden kompiliert \u2013 nur dieses eine Mal" : L"Spiel wird gestartet");
	Text(dc, middle, height * 24 / 100 + px(150), px(34), 350, ready != 0 ? RGB(150, 214, 150) : RGB(226, 221, 214),
	     picture.german ? title_german : title_english);
	if (picture.german) {
		Text(dc, middle, height * 24 / 100 + px(196), px(22), FW_NORMAL, RGB(128, 124, 120), title_english);
	}

	const int bar_width = width * 44 / 100;
	const int bar_left  = middle - bar_width / 2;
	const int bar_top   = height * 62 / 100;
	const int bar_tall  = px(10);
	const std::array<const wchar_t*, 4> Parts {L"Shader-Cache wird geladen", L"Gespeicherte Shader werden geladen",
	                                           L"Pipelines werden kompiliert", L"Letzte Vorbereitungen"};
	const std::array<const wchar_t*, 4> PartsEnglish {L"Loading the shader cache", L"Loading stored shaders",
	                                                  L"Compiling pipelines", L"Last preparations"};
	const wchar_t* part_german  = ready != 0 || !compiling ? L"Das Spiel wird geladen" : Parts[stage];
	const wchar_t* part_english = ready != 0 || !compiling ? L"Loading the game" : PartsEnglish[stage];
	const int part_width = Text(dc, bar_left, bar_top - px(46), px(22), FW_NORMAL, RGB(170, 165, 158),
	                            picture.german ? part_german : part_english, DT_LEFT);
	if (picture.german) {
		Text(dc, bar_left + part_width + px(14), bar_top - px(44), px(19), FW_NORMAL, RGB(112, 108, 104), part_english, DT_LEFT);
	}
	const auto percent = std::to_wstring(static_cast<int>(picture.shown * 100.0)) + L" %";
	Text(dc, bar_left + bar_width, bar_top - px(54), px(32), FW_SEMIBOLD, RGB(242, 238, 232), percent, DT_RIGHT);

	Fill(dc, bar_left, bar_top, bar_left + bar_width, bar_top + bar_tall, RGB(34, 34, 40));
	const int filled = static_cast<int>(bar_width * picture.shown);
	Fill(dc, bar_left, bar_top, bar_left + filled, bar_top + bar_tall, RGB(232, 92, 52));
	// A light runs along the bar: it shows that work goes on even while the number stands.
	const int light = px(90);
	const int at    = static_cast<int>((picture.ticks * px(9)) % static_cast<uint64_t>(bar_width + light)) - light;
	const int from  = std::max(at, 0);
	const int to    = std::min(at + light, bar_width);
	if (std::min(to, filled) > from) {
		Fill(dc, bar_left + from, bar_top, bar_left + std::min(to, filled), bar_top + bar_tall, RGB(255, 146, 96));
	}
	if (to > std::max(from, filled)) {
		Fill(dc, bar_left + std::max(from, filled), bar_top, bar_left + to, bar_top + bar_tall, RGB(58, 56, 62));
	}
	const wchar_t separator = picture.german ? L'.' : L',';
	if (compiling && ready == 0 && total != 0) {
		const auto counted = Grouped(done, separator) + (picture.german ? L" / " : L" of ") + Grouped(total, separator);
		Text(dc, bar_left + bar_width, bar_top + px(26), px(20), FW_NORMAL, RGB(130, 126, 122), counted, DT_RIGHT);
	}
	// How long this part still takes, once its speed is known. Only worth saying when it is more than a moment.
	const uint64_t now = GetTickCount64();
	if (stage != picture.timed || done < picture.timed_from) {
		picture.timed      = stage;
		picture.timed_at   = now;
		picture.timed_from = done;
	}
	if (ready == 0 && total != 0 && done > picture.timed_from && now - picture.timed_at >= 3000) {
		const auto seconds = (total - done) * (now - picture.timed_at) / (done - picture.timed_from) / 1000;
		if (seconds >= 5) {
			const bool minutes = seconds >= 90;
			const auto amount  = std::to_wstring(minutes ? (seconds + 30) / 60 : seconds);
			const auto english = L"about " + amount + (minutes ? L" min left" : L" s left");
			const auto left    = picture.german ? L"noch etwa " + amount + (minutes ? L" min" : L" s") + L"  \u00B7  " + english : english;
			Text(dc, bar_left, bar_top + px(26), px(20), FW_NORMAL, RGB(130, 126, 122), left, DT_LEFT);
		}
	}
	if (const auto pipelines = g_pipelines.load(); compiling && ready != 0 && pipelines != 0) {
		const auto seconds = std::max<uint64_t>((ready - g_opened_at.load() + 500) / 1000, 1);
		const auto made    = Grouped(pipelines, separator) + L" Pipelines  \u00B7  " + std::to_wstring(seconds) + L" s";
		Text(dc, bar_left + bar_width, bar_top + px(26), px(20), FW_NORMAL, RGB(130, 126, 122), made, DT_RIGHT);
	}

	const wchar_t* foot_german  = ready != 0 ? (compiling ? L"Neue Shader merkt sich das Spiel für den nächsten Start." : L"")
	                                         : (compiling ? L"Nur beim ersten Start und nach Updates (z. B. Grafiktreiber). Bitte warten." : L"Bitte warten.");
	const wchar_t* foot_english = ready != 0 ? (compiling ? L"The game remembers new shaders for the next start." : L"")
	                                         : (compiling ? L"Only at the first start and after updates (e.g. the graphics driver). Please wait." : L"Please wait.");
	Text(dc, middle, height * 84 / 100 - px(14), px(24), FW_NORMAL, RGB(190, 185, 178),
	     picture.german ? foot_german : foot_english);
	if (picture.german) {
		Text(dc, middle, height * 84 / 100 + px(20), px(19), FW_NORMAL, RGB(128, 124, 120), foot_english);
	}
}

void Paint(HWND window) {
	PAINTSTRUCT paint {};
	const auto  target = BeginPaint(window, &paint);
	RECT        client {};
	GetClientRect(window, &client);
	auto&     picture = g_picture;
	const int width   = std::max<int>(client.right, 1);
	const int height  = std::max<int>(client.bottom, 1);
	if (picture.memory == nullptr || picture.width != width || picture.height != height) {
		if (picture.memory != nullptr) {
			DeleteDC(picture.memory);
			DeleteObject(picture.bitmap);
		}
		picture.memory = CreateCompatibleDC(target);
		picture.bitmap = CreateCompatibleBitmap(target, width, height);
		picture.width  = width;
		picture.height = height;
		SelectObject(picture.memory, picture.bitmap);
	}
	Draw(picture.memory, width, height);
	BitBlt(target, 0, 0, width, height, picture.memory, 0, 0, SRCCOPY);
	EndPaint(window, &paint);
}

void Cover(HWND window, HMONITOR monitor) {
	MONITORINFO info {};
	info.cbSize = sizeof(info);
	if (GetMonitorInfoW(monitor, &info) != 0) {
		SetWindowPos(window, nullptr, info.rcMonitor.left, info.rcMonitor.top, info.rcMonitor.right - info.rcMonitor.left,
		             info.rcMonitor.bottom - info.rcMonitor.top, SWP_NOZORDER | SWP_NOACTIVATE);
	}
}

HWND GameWindow(HWND screen);

void Close(HWND window) {
	if (const HWND game = GameWindow(window); game != nullptr && GetForegroundWindow() == window) {
		SetForegroundWindow(game);
	}
	DestroyWindow(window);
}

LRESULT CALLBACK WindowProc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
	switch (message) {
		case WM_TIMER:
			g_picture.ticks++;
			if (const auto ready = g_ready_at.load(); ready != 0) {
				const auto since = GetTickCount64() - ready;
				if ((g_picture_shown.load() && since >= ReadyShortest) || since >= ReadyLongest) {
					Close(window);
					return 0;
				}
			}
			InvalidateRect(window, nullptr, FALSE);
			return 0;
		case WM_PAINT: Paint(window); return 0;
		case WM_ERASEBKGND: return 1;
		case WM_SETCURSOR: SetCursor(nullptr); return TRUE;
		case WM_ACTIVATEAPP:
			// Above the game's own window while the game is in front, out of the way when the player switches to another program.
			SetWindowPos(window, wparam != 0 ? HWND_TOPMOST : HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
			return 0;
		case MessageMove:
			if (const HWND game = GameWindow(window); game != nullptr) {
				Cover(window, MonitorFromWindow(game, MONITOR_DEFAULTTOPRIMARY));
			}
			return 0;
		case WM_CLOSE: TerminateProcess(GetCurrentProcess(), 0); return 0; // Alt+F4: the player leaves the game
		case WM_DESTROY: KillTimer(window, 1); PostQuitMessage(0); return 0;
		default: return DefWindowProcW(window, message, wparam, lparam);
	}
}

// The window the game shows its pictures in: the largest visible one of this process besides the screen.
HWND GameWindow(HWND screen) {
	struct Find {
		HWND     screen;
		HWND     best;
		LONGLONG area;
	} find {screen, nullptr, 0};
	EnumWindows(
	    [](HWND window, LPARAM parameter) -> BOOL {
		    auto& found   = *reinterpret_cast<Find*>(parameter);
		    DWORD process = 0;
		    GetWindowThreadProcessId(window, &process);
		    RECT rect {};
		    if (process == GetCurrentProcessId() && window != found.screen && IsWindowVisible(window) != 0 &&
		        GetWindowRect(window, &rect) != 0) {
			    const auto area = static_cast<LONGLONG>(rect.right - rect.left) * (rect.bottom - rect.top);
			    if (area > found.area) {
				    found.area = area;
				    found.best = window;
			    }
		    }
		    return TRUE;
	    },
	    reinterpret_cast<LPARAM>(&find));
	return find.best;
}

void Run() {
	SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
	g_picture.german = German();
	const auto  instance = GetModuleHandleW(nullptr);
	WNDCLASSEXW window_class {};
	window_class.cbSize        = sizeof(window_class);
	window_class.lpfnWndProc   = WindowProc;
	window_class.hInstance     = instance;
	window_class.lpszClassName = L"SarosShaderScreen";
	RegisterClassExW(&window_class);
	const auto window = CreateWindowExW(WS_EX_TOPMOST | WS_EX_APPWINDOW, window_class.lpszClassName, L"SAROS", WS_POPUP, 0, 0,
	                                    GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN), nullptr, nullptr,
	                                    instance, nullptr);
	if (window != nullptr) {
		Cover(window, MonitorFromPoint({0, 0}, MONITOR_DEFAULTTOPRIMARY));
		ShowWindow(window, SW_SHOW);
		SetForegroundWindow(window);
		SetTimer(window, 1, 33, nullptr);
	}
	g_window.store(window);
	g_started.store(true);
	if (window == nullptr) {
		return;
	}
	MSG message {};
	while (GetMessageW(&message, nullptr, 0, 0) > 0) {
		TranslateMessage(&message);
		DispatchMessageW(&message);
	}
	g_window.store(nullptr);
	if (g_picture.memory != nullptr) {
		DeleteDC(g_picture.memory);
		DeleteObject(g_picture.bitmap);
		g_picture.memory = nullptr;
	}
}

} // namespace

void Open() {
	const char* off = std::getenv("SAROS_LOADING_SCREEN");
	if ((off != nullptr && std::string_view(off) == "0") || g_open.exchange(true)) {
		return;
	}
	FILETIME created {}, exited {}, kernel {}, user {}, now {};
	GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
	GetSystemTimeAsFileTime(&now);
	const auto ticks = [](const FILETIME& time) { return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime; };
	Log::WriteToConsoleAndLog(fmt::format("[saros] shader screen: shown {:.1f} s after the start\n",
	                                      static_cast<double>(ticks(now) - ticks(created)) / 1e7));
	g_opened_at.store(GetTickCount64());
	std::thread(Run).detach(); // it ends by itself once the game shows its pictures
}

void KnowDriver(uint32_t vendor, uint32_t device, uint32_t driver, const uint8_t* pipeline_cache_uuid) {
	// The first line of the renderer's pipeline cache files (pipelineCache.cpp, DriverCacheSignature).
	std::string signature = fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:", vendor, device, driver);
	for (int i = 0; i < 16; i++) {
		signature += fmt::format("{:02x}", pipeline_cache_uuid[i]);
	}
	signature += '\n';
	bool            found = false;
	std::error_code error;
	for (const auto& entry: std::filesystem::directory_iterator("_PipelineCache", error)) {
		if (entry.path().extension() != ".bin" || entry.file_size(error) < (1u << 20u)) {
			continue;
		}
		std::ifstream file(entry.path(), std::ios::binary);
		std::string   head(signature.size(), '\0');
		if (file.read(head.data(), static_cast<std::streamsize>(head.size())) && head == signature) {
			found = true;
			break;
		}
	}
	g_compiled_before.store(found ? 1 : 0, std::memory_order_relaxed);
	Log::WriteToConsoleAndLog(fmt::format("[saros] shader screen: {}\n",
	                                      found ? "compiled for this driver before, loading" : "nothing for this driver yet, compiling"));
}

void Report(Stage stage, uint64_t done, uint64_t total) {
	if (stage == Stage::Pipelines) {
		g_pipelines.store(total, std::memory_order_relaxed);
	}
	g_stage.store(static_cast<uint32_t>(stage), std::memory_order_relaxed);
	g_total.store(total, std::memory_order_relaxed);
	g_done.store(done, std::memory_order_relaxed);
}

void Finish(const std::function<Preparation()>& poll) {
	if (!g_open.load() || g_ready_at.load() != 0) {
		return;
	}
	while (!g_started.load()) {
		Sleep(5);
	}
	const HWND screen = g_window.load();
	const HWND game   = GameWindow(screen);
	if (screen != nullptr) {
		PostMessageW(screen, MessageMove, 0, 0);
	}
	// The game's window belongs to this thread more often than not: keep it answering while the game waits.
	const bool own   = game != nullptr && GetWindowThreadProcessId(game, nullptr) == GetCurrentThreadId();
	const auto pause = [own, game] {
		Sleep(30);
		if (own) {
			MSG message {};
			while (PeekMessageW(&message, game, 0, 0, PM_REMOVE) != 0) {
				TranslateMessage(&message);
				DispatchMessageW(&message);
			}
		}
	};

	using Clock       = std::chrono::steady_clock;
	const auto  start = Clock::now();
	auto        moved = start;
	Preparation last  = poll();
	const auto  base  = last.done;
	uint32_t    idle  = 0;
	Log::WriteToConsoleAndLog(fmt::format("[saros] shader screen: the game waits for {} shaders and pipelines of earlier sessions\n",
	                                      last.pending));
	while (idle < 4 && screen != nullptr) {
		const auto now = poll();
		idle           = now.pending == 0 && !now.scanning ? idle + 1 : 0;
		if (now.done != last.done || now.pending != last.pending) {
			moved = Clock::now();
		}
		last = now;
		const auto made = now.done - std::min(base, now.done);
		Report(Stage::Sessions, made, now.scanning && now.pending == 0 ? 0 : made + now.pending);
		// Never keep the player out for good: a part that stops making progress is left to the background.
		if (Clock::now() - moved > (now.scanning ? std::chrono::seconds(600) : std::chrono::seconds(90))) {
			Log::WriteToConsoleAndLog(fmt::format("[saros] shader screen: no progress, {} left to the background\n", now.pending));
			break;
		}
		pause();
	}
	Log::WriteToConsoleAndLog(fmt::format("[saros] shader screen: done, the game goes on after {:.1f} s\n",
	                                      std::chrono::duration<double>(Clock::now() - start).count()));
	g_ready_at.store(std::max<uint64_t>(GetTickCount64(), 1));
}

void GameShowsPicture() {
	if (g_ready_at.load(std::memory_order_relaxed) != 0 && !g_picture_shown.load(std::memory_order_relaxed)) {
		g_picture_shown.store(true);
		Log::WriteToConsoleAndLog("[saros] shader screen: the game shows its first picture\n");
	}
}

#else

void Open() {}
void KnowDriver(uint32_t, uint32_t, uint32_t, const uint8_t*) {}
void Report(Stage, uint64_t, uint64_t) {}
void Finish(const std::function<Preparation()>&) {}
void GameShowsPicture() {}

#endif

}
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
