#if defined(_WIN32)
#include "graphics/presentation/hudOverlay.h"

#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_blit_shaders/gpu_hud_overlay_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/shaderStats.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/gameMenu.h"
#include <vk_mem_alloc.h>

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Libs::Graphics::HudOverlay {

namespace {

using Clock = std::chrono::steady_clock;

enum PanelId : size_t { FpsPanel, NotePanel, MenuPanel, PointerPanel, PanelCount };

// A slot is written again only after seven newer ones, and there is at most one per presented picture: no frame still
// reads it.
constexpr size_t Slots        = 8;
constexpr auto   RedrawPeriod = std::chrono::milliseconds(250);
constexpr auto   MenuPeriod   = std::chrono::milliseconds(8);
constexpr auto   NotePeriod   = std::chrono::milliseconds(80);   // the spinner of the note turns
constexpr auto   NoteLinger   = std::chrono::milliseconds(2500); // how long the note stays after the last new shader
constexpr auto   FpsPeriod    = std::chrono::milliseconds(125);  // the graph of the frame rate display moves

struct Canvas {
	int                   width  = 0;
	int                   height = 0;
	std::vector<uint32_t> pixels; // 0xAABBGGRR
};

struct Panel {
	std::array<vk::Buffer, Slots>      buffers {};
	std::array<VmaAllocation, Slots>   allocations {};
	std::array<uint32_t*, Slots>       mapped {};
	std::array<vk::DeviceAddress, Slots> addresses {};
	size_t                             slot   = 0;
	int                                width  = 0;
	int                                height = 0;
	bool                               ready  = false;
};

struct PushData {
	uint64_t pixels;
	int32_t  origin[2];
	int32_t  size[2];
	uint32_t hdr;
	uint32_t solid;
};

bool StartState(const char* name, bool fallback) {
	const char* value = std::getenv(name);
	return value != nullptr && (value[0] == '0' || value[0] == '1') ? value[0] == '1' : fallback;
}

std::array<std::atomic<bool>, MenuPanel> g_visible {StartState("SAROS_FPS_OVERLAY", true), false};
// The note at the top while the game builds shaders it has never met: wanted at all, and how many the burst has brought.
std::atomic<bool>     g_note_wanted {StartState("SAROS_SHADER_NOTE", true)};
std::atomic<uint32_t> g_note_count {0};
// Video memory of the game, read on the presenting thread twice a second.
std::atomic<uint64_t> g_vram_used {0}, g_vram_budget {0};

bool Shown(size_t panel) {
	return panel < MenuPanel ? g_visible[panel].load(std::memory_order_relaxed) : GameMenu::Visible();
}

bool AnyShown() {
	return Shown(FpsPanel) || Shown(NotePanel) || Shown(MenuPanel);
}

// Once per presented picture: whether shaders or pipelines are being built that no earlier session knew. What the start
// prepared is in the counters before the first picture, so only new work of the game shows.
void WatchNewShaders() {
	namespace S = ShaderStats;
	static bool              first       = true;
	static uint32_t          pipelines   = 0;
	static uint32_t          shaders     = 0;
	static uint32_t          burst_start = 0;
	static Clock::time_point until {};
	const uint32_t now_pipelines = S::pipelines_ready.load(std::memory_order_relaxed);
	const uint32_t now_shaders   = S::RuntimeModules();
	const auto     now           = Clock::now();
	if (first) {
		first     = false;
		pipelines = now_pipelines;
		shaders   = now_shaders;
	}
	if (now_pipelines != pipelines || now_shaders != shaders || S::pipelines_running.load(std::memory_order_relaxed) != 0) {
		if (now >= until) {
			burst_start = pipelines + shaders;
		}
		until = now + NoteLinger;
	}
	pipelines = now_pipelines;
	shaders   = now_shaders;
	g_note_count.store(pipelines + shaders - burst_start, std::memory_order_relaxed);
	g_visible[NotePanel].store(g_note_wanted.load(std::memory_order_relaxed) && now < until, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------- keys

// The hook sees only key messages of the game window's own thread, so keys pressed in other programs never count, and
// the message goes on to the game unchanged - unless the settings menu (F10) is open and takes it.
LRESULT CALLBACK KeyHook(int code, WPARAM removed, LPARAM data) {
	if (code == HC_ACTION && removed == PM_REMOVE) {
		auto& message = *reinterpret_cast<MSG*>(data);
		GameMenu::OnMessage(message);
		if (message.message == WM_KEYDOWN && (message.lParam & (1 << 30)) == 0) {
			if (message.wParam == VK_F6) {
				g_visible[FpsPanel].store(!g_visible[FpsPanel].load());
			}
		}
	}
	return CallNextHookEx(nullptr, code, removed, data);
}

BOOL CALLBACK FindGameWindow(HWND window, LPARAM result) {
	DWORD process = 0;
	GetWindowThreadProcessId(window, &process);
	wchar_t name[32] {};
	GetClassNameW(window, name, 32);
	if (process == GetCurrentProcessId() && IsWindowVisible(window) && lstrcmpW(name, L"SDL_app") == 0) {
		*reinterpret_cast<HWND*>(result) = window;
		return FALSE;
	}
	return TRUE;
}

void InstallKeys() {
	static HHOOK    hook = nullptr;
	static uint32_t tries = 0;
	if (hook != nullptr || tries >= 1000 || tries++ % 10 != 0) {
		return;
	}
	HWND window = nullptr;
	EnumWindows(FindGameWindow, reinterpret_cast<LPARAM>(&window));
	if (window == nullptr) {
		return;
	}
	hook = SetWindowsHookExW(WH_GETMESSAGE, KeyHook, nullptr, GetWindowThreadProcessId(window, nullptr));
	std::fprintf(stderr, hook != nullptr ? "[hud] keys ready: F6 frame rate, F10 settings\n"
	                                     : "[hud] the keys F6/F10 could not be installed (error %lu)\n", GetLastError());
	std::fflush(stderr);
}

// ---------------------------------------------------------------------------------------------- frame times

struct FrameTimes {
	std::mutex               mutex;
	std::array<float, 1024>  ms {};
	size_t                   count = 0;
	Clock::time_point        last {};
};
FrameTimes& Frames() {
	static FrameTimes frames;
	return frames;
}

std::atomic<float> g_source_period {0.0f};

struct FrameSummary {
	float fps = 0, average = 0, low = 0, worst = 0;
};

FrameSummary Summarize() {
	auto&              frames = Frames();
	std::vector<float> recent;
	FrameSummary       result;
	{
		std::scoped_lock lock(frames.mutex);
		const size_t     size = std::min(frames.count, frames.ms.size());
		float            sum  = 0;
		for (size_t i = 0; i < size && sum < 10'000.0f; i++) {
			const float ms = frames.ms[(frames.count - 1 - i) % frames.ms.size()];
			recent.push_back(ms);
			sum += ms;
		}
	}
	float  sum = 0;
	size_t n   = 0;
	for (; n < recent.size() && sum < 1000.0f; n++) {
		sum += recent[n];
		result.worst = std::max(result.worst, recent[n]);
	}
	if (n == 0 || sum <= 0.0f) {
		return result;
	}
	result.average = sum / static_cast<float>(n);
	result.fps     = 1000.0f / result.average;
	std::ranges::sort(recent, std::greater<> {});
	const size_t slow = std::max<size_t>(1, recent.size() / 100);
	float        slow_sum = 0;
	for (size_t i = 0; i < slow; i++) {
		slow_sum += recent[i];
	}
	result.low = 1000.0f * static_cast<float>(slow) / slow_sum;
	return result;
}

// ---------------------------------------------------------------------------------------------- drawing on the CPU

constexpr uint32_t Rgb(uint32_t r, uint32_t g, uint32_t b) {
	return r | (g << 8u) | (b << 16u);
}
constexpr uint32_t White = Rgb(236, 240, 244), Grey = Rgb(150, 160, 172), Green = Rgb(86, 204, 120),
                   Amber = Rgb(245, 178, 66), Red = Rgb(240, 92, 84), Track = Rgb(52, 60, 70);

void Fill(Canvas& canvas, int x, int y, int w, int h, uint32_t rgb, uint32_t alpha) {
	for (int row = std::max(y, 0); row < std::min(y + h, canvas.height); row++) {
		for (int column = std::max(x, 0); column < std::min(x + w, canvas.width); column++) {
			canvas.pixels[static_cast<size_t>(row) * canvas.width + column] = rgb | (alpha << 24u);
		}
	}
}

class TextPainter {
public:
	TextPainter(int width, int height): m_width(width), m_height(height) {
		BITMAPINFO info {};
		info.bmiHeader = {.biSize = sizeof(BITMAPINFOHEADER), .biWidth = width, .biHeight = -height, .biPlanes = 1, .biBitCount = 32, .biCompression = BI_RGB};
		m_dc     = CreateCompatibleDC(nullptr);
		void* bits = nullptr;
		m_bitmap = CreateDIBSection(m_dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
		m_bits   = static_cast<uint32_t*>(bits);
		if (m_bitmap != nullptr) SelectObject(m_dc, m_bitmap);
		SetBkMode(m_dc, TRANSPARENT);
		SetTextColor(m_dc, RGB(255, 255, 255));
	}
	~TextPainter() {
		DeleteDC(m_dc);
		if (m_bitmap != nullptr) DeleteObject(m_bitmap);
	}
	TextPainter(const TextPainter&)            = delete;
	TextPainter& operator=(const TextPainter&) = delete;

	// The box a line takes.
	SIZE Measure(int size, bool bold, const std::wstring& text) const {
		SIZE       box {};
		const HFONT font = CreateFontW(-size, 0, 0, 0, bold ? FW_SEMIBOLD : FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS,
		                               CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
		const auto old = SelectObject(m_dc, font);
		GetTextExtentPoint32W(m_dc, text.c_str(), static_cast<int>(text.size()), &box);
		SelectObject(m_dc, old);
		DeleteObject(font);
		return box;
	}

	// align: 0 = x is the left edge, 1 = x is the right edge
	void Draw(Canvas& canvas, int x, int y, int size, bool bold, uint32_t rgb, const std::wstring& text, int align = 0) {
		if (m_bits == nullptr) return;
		const HFONT font = CreateFontW(-size, 0, 0, 0, bold ? FW_SEMIBOLD : FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS,
		                               CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
		const auto old = SelectObject(m_dc, font);
		SIZE       box {};
		GetTextExtentPoint32W(m_dc, text.c_str(), static_cast<int>(text.size()), &box);
		const int left = align == 1 ? x - box.cx : x;
		std::fill_n(m_bits, static_cast<size_t>(m_width) * m_height, 0u);
		TextOutW(m_dc, left, y, text.c_str(), static_cast<int>(text.size()));
		GdiFlush();
		SelectObject(m_dc, old);
		DeleteObject(font);
		for (int row = std::max(y, 0); row < std::min<int>(y + box.cy, m_height); row++) {
			for (int column = std::max(left, 0); column < std::min<int>(left + box.cx + 2, m_width); column++) {
				const size_t   at       = static_cast<size_t>(row) * m_width + column;
				const uint32_t coverage = m_bits[at] & 255u;
				if (coverage == 0) continue;
				const uint32_t under = canvas.pixels[at];
				uint32_t       mixed = 0;
				for (uint32_t shift = 0; shift < 24; shift += 8) {
					mixed |= ((((rgb >> shift) & 255u) * coverage + ((under >> shift) & 255u) * (255u - coverage)) / 255u) << shift;
				}
				const uint32_t alpha = std::max(under >> 24u, coverage);
				canvas.pixels[at]    = mixed | (alpha << 24u);
			}
		}
	}

private:
	int       m_width;
	int       m_height;
	HDC       m_dc     = nullptr;
	HBITMAP   m_bitmap = nullptr;
	uint32_t* m_bits   = nullptr;
};

// The game's language if the start sets one (the console's numbers: 4 is German), else that of Windows.
bool German() {
	static const bool german = [] {
		if (const char* ui = std::getenv("SAROS_UI_LANGUAGE"); ui != nullptr) return std::string_view(ui) == "de"; // the launcher's language
		const char* language = std::getenv("ANYPS5_LANGUAGE");
		return language != nullptr ? std::string_view(language) == "4" : PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_GERMAN;
	}();
	return german;
}

std::wstring Number(uint64_t value) {
	auto text = std::to_wstring(value);
	for (int at = static_cast<int>(text.size()) - 3; at > 0; at -= 3) {
		text.insert(static_cast<size_t>(at), German() ? L"." : L",");
	}
	return text;
}

std::wstring Decimal(float value, int digits) {
	wchar_t text[32];
	swprintf(text, 32, L"%.*f", digits, static_cast<double>(value));
	std::wstring result = text;
	if (German()) std::ranges::replace(result, L'.', L',');
	return result;
}

Canvas MakeCanvas(int width, int height) {
	Canvas canvas {width, height, std::vector<uint32_t>(static_cast<size_t>(width) * height)};
	Fill(canvas, 0, 0, width, height, Rgb(10, 13, 18), 176);
	return canvas;
}

// The pill at the top centre. Its canvas keeps one size (a new size would need new buffers); what lies outside the pill
// stays clear.
Canvas DrawNotePanel(float scale) {
	const auto px = [scale](int value) { return static_cast<int>(static_cast<float>(value) * scale + 0.5f); };
	const uint32_t count = g_note_count.load(std::memory_order_relaxed);
	std::wstring   line  = German() ? L"Neue Shader werden geladen  ·  Loading new shaders" : L"Loading new shaders";
	if (count != 0) line += L"  ·  " + Number(count);

	const int width = px(640), height = px(40), size = px(17);
	Canvas      canvas {width, height, std::vector<uint32_t>(static_cast<size_t>(width) * height)};
	TextPainter text(width, height);
	const SIZE  extent = text.Measure(size, false, line);
	const int   spinner = px(18), gap = px(10), padding = px(18);
	const int   pill = std::min(width, padding * 2 + spinner + gap + static_cast<int>(extent.cx));
	const int   left = (width - pill) / 2;

	// the rounded box, its edge smoothed
	const float radius = static_cast<float>(height) / 2.0f;
	for (int row = 0; row < height; row++) {
		for (int column = left; column < left + pill; column++) {
			const float x  = static_cast<float>(column - left) + 0.5f, y = static_cast<float>(row) + 0.5f;
			const float dx = std::max({radius - x, x - (static_cast<float>(pill) - radius), 0.0f});
			const float dy = std::abs(y - radius);
			const float cover = std::clamp(radius + 0.5f - std::hypot(dx, dy), 0.0f, 1.0f);
			canvas.pixels[static_cast<size_t>(row) * width + column] = Rgb(10, 13, 18) | (static_cast<uint32_t>(212.0f * cover) << 24u);
		}
	}

	// eight dots on a circle, the bright one goes round
	const float turn = static_cast<float>(std::chrono::duration<double>(Clock::now().time_since_epoch()).count() * 1.1);
	const float cx = static_cast<float>(left + padding) + static_cast<float>(spinner) / 2.0f, cy = radius;
	const float ring = static_cast<float>(spinner) / 2.0f - 2.0f * scale, dot = 2.1f * scale;
	for (int i = 0; i < 8; i++) {
		const float angle = static_cast<float>(i) * 0.785398f;
		const float age   = turn - static_cast<float>(i) / 8.0f;
		const float light = 1.0f - (age - std::floor(age)); // 1 at the head, falling to 0 behind it
		const float alpha = 0.18f + 0.82f * light * light;
		const float mx = cx + ring * std::cos(angle), my = cy + ring * std::sin(angle);
		for (int row = static_cast<int>(my - dot - 1.0f); row <= static_cast<int>(my + dot + 1.0f); row++) {
			for (int column = static_cast<int>(mx - dot - 1.0f); column <= static_cast<int>(mx + dot + 1.0f); column++) {
				if (row < 0 || column < 0 || row >= height || column >= width) continue;
				const float away  = std::hypot(static_cast<float>(column) + 0.5f - mx, static_cast<float>(row) + 0.5f - my);
				const float cover = std::clamp(dot + 0.5f - away, 0.0f, 1.0f) * alpha;
				if (cover <= 0.0f) continue;
				uint32_t&      under = canvas.pixels[static_cast<size_t>(row) * width + column];
				const uint32_t mixed_r = static_cast<uint32_t>(245.0f * cover + static_cast<float>(under & 255u) * (1.0f - cover));
				const uint32_t mixed_g = static_cast<uint32_t>(178.0f * cover + static_cast<float>((under >> 8u) & 255u) * (1.0f - cover));
				const uint32_t mixed_b = static_cast<uint32_t>(66.0f * cover + static_cast<float>((under >> 16u) & 255u) * (1.0f - cover));
				const uint32_t alpha_now = std::max(under >> 24u, static_cast<uint32_t>(255.0f * cover));
				under = Rgb(mixed_r, mixed_g, mixed_b) | (alpha_now << 24u);
			}
		}
	}
	text.Draw(canvas, left + padding + spinner + gap, (height - static_cast<int>(extent.cy)) / 2, size, false, White, line);
	return canvas;
}

// The frame limit in force: what the menu set in the game, else what the launcher started with. 0 = none.
int Limit() {
	static const int start = [] {
		const char* value = std::getenv("SAROS_FPS_CAP");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	const int menu  = GameMenu::FpsLimit();
	const int limit = menu < 0 ? start : menu;
	return limit >= 20 && limit <= 1000 ? limit : 0;
}

// Load and temperature of the graphics chip from NVIDIA's monitoring library (part of the driver), asked once a second.
class Chip {
public:
	bool Read(unsigned& load, unsigned& celsius) {
		if (!m_opened) Open();
		if (m_device == nullptr) return false;
		if (const auto now = Clock::now(); now - m_read >= std::chrono::seconds(1)) {
			m_read = now;
			Use use {};
			m_known = m_use(m_device, &use) == 0 && m_temperature(m_device, 0, &m_celsius) == 0;
			m_load  = use.gpu;
		}
		load    = m_load;
		celsius = m_celsius;
		return m_known;
	}

private:
	struct Use {
		unsigned gpu, memory;
	};
	using Device = void*;

	void Open() {
		m_opened = true;
		const HMODULE library = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		if (library == nullptr) return;
		const auto init   = reinterpret_cast<int (*)()>(reinterpret_cast<void*>(GetProcAddress(library, "nvmlInit_v2")));
		const auto handle = reinterpret_cast<int (*)(unsigned, Device*)>(reinterpret_cast<void*>(GetProcAddress(library, "nvmlDeviceGetHandleByIndex_v2")));
		m_use             = reinterpret_cast<int (*)(Device, Use*)>(reinterpret_cast<void*>(GetProcAddress(library, "nvmlDeviceGetUtilizationRates")));
		m_temperature     = reinterpret_cast<int (*)(Device, int, unsigned*)>(reinterpret_cast<void*>(GetProcAddress(library, "nvmlDeviceGetTemperature")));
		if (init == nullptr || handle == nullptr || m_use == nullptr || m_temperature == nullptr || init() != 0 || handle(0, &m_device) != 0) m_device = nullptr;
	}

	bool              m_opened = false;
	bool              m_known  = false;
	Device            m_device = nullptr;
	unsigned          m_load = 0, m_celsius = 0;
	Clock::time_point m_read {};
	int (*m_use)(Device, Use*) = nullptr;
	int (*m_temperature)(Device, int, unsigned*) = nullptr;
};

// The longest frame in each column of the graph over the last `window` milliseconds, the newest on the right.
std::vector<float> Columns(int count, float window) {
	std::vector<float> columns(static_cast<size_t>(std::max(count, 0)), 0.0f);
	auto&              frames = Frames();
	std::scoped_lock   lock(frames.mutex);
	const size_t       size = std::min(frames.count, frames.ms.size());
	float              back = 0; // how long ago the frame ended
	for (size_t i = 0; i < size && back < window; i++) {
		const float ms    = frames.ms[(frames.count - 1 - i) % frames.ms.size()];
		const int   first = std::max(static_cast<int>((window - back - ms) / window * static_cast<float>(count)), 0);
		const int   last  = std::min(static_cast<int>((window - back) / window * static_cast<float>(count)), count - 1);
		for (int column = first; column <= last; column++) {
			columns[static_cast<size_t>(column)] = std::max(columns[static_cast<size_t>(column)], ms);
		}
		back += ms;
	}
	return columns;
}

// Frame rate, the frame times of the last five seconds (a stutter stands out as a tall bar), video memory and GPU load.
Canvas DrawFpsPanel(float scale, Chip& chip) {
	const auto  px     = [scale](int value) { return static_cast<int>(static_cast<float>(value) * scale + 0.5f); };
	const auto  f      = Summarize();
	const bool  german = German();
	const int   limit  = Limit();
	const float target = static_cast<float>(limit != 0 ? limit : 60);
	const int   width = px(300), height = px(148), left = px(14), right = width - px(14);
	auto        canvas = MakeCanvas(width, height);
	TextPainter text(width, height);

	const uint32_t     color = f.fps >= target * 0.9f ? Green : f.fps >= target * 0.75f ? White : f.fps >= target * 0.5f ? Amber : Red;
	const std::wstring big   = f.fps > 0 ? Decimal(f.fps, 0) : L"–";
	text.Draw(canvas, left, px(2), px(40), true, color, big);
	text.Draw(canvas, left + text.Measure(px(40), true, big).cx + px(6), px(24), px(12), false, Grey, L"FPS");
	const float  source = g_source_period.load(std::memory_order_relaxed); // set while frame generation is on
	std::wstring line;
	if (source > 0) line = std::wstring(german ? L"echt " : L"real ") + Decimal(1000.0f / source, 0);
	if (limit != 0) line += std::wstring(line.empty() ? L"" : L"  ·  ") + (german ? L"Ziel " : L"limit ") + std::to_wstring(limit);
	text.Draw(canvas, left, px(46), px(12), false, Grey, line);
	text.Draw(canvas, right, px(8), px(14), false, White, Decimal(f.average, 1) + L" ms", 1);
	text.Draw(canvas, right, px(26), px(13), false, Grey, std::wstring(german ? L"1 % tief: " : L"1 % low: ") + Decimal(f.low, 0), 1);
	text.Draw(canvas, right, px(43), px(13), false, Grey, L"max: " + Decimal(f.worst, 0) + L" ms", 1);

	const int       gy = px(64), gw = right - left, gh = px(48);
	constexpr float Full = 1000.0f / 30.0f; // the top of the graph
	const auto      level = [&](float ms) { return gy + gh - static_cast<int>(std::min(ms, Full) / Full * static_cast<float>(gh) + 0.5f); };
	Fill(canvas, left, gy, gw, gh, Track, 90);
	const auto columns = Columns(gw, 5000.0f);
	for (int column = 0; column < gw; column++) {
		const float ms = columns[static_cast<size_t>(column)];
		if (ms <= 0.0f) continue;
		const int top = level(ms);
		Fill(canvas, left + column, top, 1, gy + gh - top, ms <= 1300.0f / target ? Green : ms <= 2200.0f / target ? Amber : Red, 215);
	}
	for (const int rate: {120, 60}) {
		const int y = level(1000.0f / static_cast<float>(rate));
		Fill(canvas, left, y, gw, 1, White, 120);
		text.Draw(canvas, left + px(3), y - px(12), px(10), false, White, std::to_wstring(rate));
	}

	const uint64_t used = g_vram_used.load(std::memory_order_relaxed), budget = g_vram_budget.load(std::memory_order_relaxed);
	if (budget != 0) {
		constexpr float Gigabyte = 1024.0f * 1024.0f * 1024.0f;
		const float     share    = static_cast<float>(used) / static_cast<float>(budget);
		text.Draw(canvas, left, px(118), px(12), false, Grey,
		          L"VRAM " + Decimal(static_cast<float>(used) / Gigabyte, 1) + L" / " + Decimal(static_cast<float>(budget) / Gigabyte, 1) + L" GB");
		Fill(canvas, left, px(137), gw, px(4), Track, 200);
		Fill(canvas, left, px(137), std::min(gw, static_cast<int>(share * static_cast<float>(gw))), px(4), share < 0.9f ? Green : share < 0.97f ? Amber : Red, 255);
	}
	unsigned load = 0, celsius = 0;
	if (chip.Read(load, celsius)) {
		text.Draw(canvas, right, px(118), px(12), false, White, L"GPU " + std::to_wstring(load) + L" %  ·  " + std::to_wstring(celsius) + L" °C", 1);
	}
	return canvas;
}

// The mouse pointer of the menu: a white arrow with a dark edge, 4 x 4 samples per pixel. Its tip is the first pixel.
Canvas DrawPointer(float scale) {
	constexpr std::array<std::array<float, 2>, 7> Shape {{{0.8f, 0.8f}, {0.8f, 17.6f}, {4.9f, 13.9f}, {7.6f, 20.0f}, {10.6f, 18.7f}, {8.0f, 12.8f}, {13.4f, 12.8f}}};
	const float size = scale * 1.35f;
	Canvas      canvas {static_cast<int>(std::ceil(15.0f * size)), static_cast<int>(std::ceil(22.0f * size)), {}};
	canvas.pixels.resize(static_cast<size_t>(canvas.width) * canvas.height);
	for (int row = 0; row < canvas.height; row++) {
		for (int column = 0; column < canvas.width; column++) {
			int white = 0, edge = 0;
			for (int sample = 0; sample < 16; sample++) {
				const float x = (static_cast<float>(column) + (static_cast<float>(sample % 4) + 0.5f) / 4.0f) / size;
				const float y = (static_cast<float>(row) + (static_cast<float>(sample / 4) + 0.5f) / 4.0f) / size;
				bool        inside   = false;
				float       distance = 1000.0f;
				for (size_t i = 0, j = Shape.size() - 1; i < Shape.size(); j = i++) {
					const float ax = Shape[i][0], ay = Shape[i][1], dx = Shape[j][0] - ax, dy = Shape[j][1] - ay;
					if ((ay > y) != (ay + dy > y) && x < dx * (y - ay) / dy + ax) inside = !inside;
					const float along = std::clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.0f, 1.0f);
					distance = std::min(distance, std::hypot(x - ax - along * dx, y - ay - along * dy));
				}
				if (inside) {
					white++;
				} else if (distance < 1.1f) {
					edge++;
				}
			}
			if (white + edge == 0) continue;
			const auto grey = static_cast<uint32_t>((white * 250 + edge * 8) / (white + edge));
			canvas.pixels[static_cast<size_t>(row) * canvas.width + column] = Rgb(grey, grey, grey) | (static_cast<uint32_t>((white + edge) * 255 / 16) << 24u);
		}
	}
	return canvas;
}

// ---------------------------------------------------------------------------------------------- worker and GPU side

// Never destroyed: the worker may still run while the process ends.
struct State {
	std::mutex                        mutex;
	std::condition_variable           wake;
	bool                              worker = false;
	bool                              redraw = false; // a panel was switched on
	float                             scale  = 1.0f;
	vk::Extent2D                      output {};
	std::array<Canvas, PanelCount>    fresh;
	std::array<bool, PanelCount>      fresh_set {};

	std::array<Panel, PanelCount>     panels;
	vk::PipelineLayout                layout   = nullptr;
	vk::Pipeline                      pipeline = nullptr;
	vk::Format                        format   = vk::Format::eUndefined;
	vk::Extent2D                      extent {};
	bool                              broken = false;
};
State& Shared() {
	static auto* state = new State;
	return *state;
}

void Worker() {
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
	auto& state = Shared();
	const auto finished = [&state](size_t panel, Canvas canvas) {
		std::scoped_lock lock(state.mutex);
		state.fresh[panel]     = std::move(canvas);
		state.fresh_set[panel] = true;
	};
	Clock::time_point fps_drawn {}, menu_drawn {}, note_drawn {};
	uint64_t          menu_revision = 0;
	float             pointer_scale = 0;
	Chip              chip;
	for (;;) {
		float        scale  = 1.0f;
		bool         redraw = false;
		vk::Extent2D output {};
		{
			std::scoped_lock lock(state.mutex);
			scale        = state.scale;
			output       = state.output;
			redraw       = state.redraw;
			state.redraw = false;
		}
		const auto now = Clock::now();
		const bool fps = Shown(FpsPanel);
		if (fps && (redraw || now - fps_drawn >= FpsPeriod)) {
			fps_drawn = now;
			finished(FpsPanel, DrawFpsPanel(scale, chip));
		}
		const bool note = Shown(NotePanel);
		if (note && (redraw || now - note_drawn >= NotePeriod)) {
			note_drawn = now;
			finished(NotePanel, DrawNotePanel(scale));
		}
		const bool menu = Shown(MenuPanel);
		if (menu && pointer_scale != scale) {
			pointer_scale = scale;
			finished(PointerPanel, DrawPointer(scale));
		}
		if (const auto revision = GameMenu::Revision(); menu && (redraw || revision != menu_revision || now - menu_drawn >= RedrawPeriod)) {
			menu_drawn    = now;
			menu_revision = revision;
			const auto  frames = Summarize();
			const float source = g_source_period.load(std::memory_order_relaxed);
			Canvas      canvas;
			if (GameMenu::Draw(static_cast<int>(output.width), static_cast<int>(output.height),
			                   {.fps = frames.fps, .real = source > 0 ? 1000.0f / source : 0.0f, .low = frames.low}, canvas.width, canvas.height, canvas.pixels)) {
				finished(MenuPanel, std::move(canvas));
			}
		}
		std::unique_lock lock(state.mutex);
		if (!state.redraw) state.wake.wait_for(lock, menu ? MenuPeriod : note ? NotePeriod : fps ? FpsPeriod : RedrawPeriod);
	}
}

bool Check(VkResult result, const char* what) {
	if (result == VK_SUCCESS) return true;
	std::fprintf(stderr, "[hud] %s failed (%d): the panels stay off\n", what, static_cast<int>(result));
	Shared().broken = true;
	return false;
}

bool CreatePipeline(GraphicContext& graphics, vk::Format format) {
	auto&      state  = Shared();
	const auto device = graphics.device;
	if (state.layout == nullptr) {
		const vk::PushConstantRange  range {vk::ShaderStageFlagBits::eFragment, 0, sizeof(PushData)};
		vk::PipelineLayoutCreateInfo layout {};
		layout.pushConstantRangeCount = 1;
		layout.pPushConstantRanges    = &range;
		if (!Check(static_cast<VkResult>(device.createPipelineLayout(&layout, nullptr, &state.layout)), "the pipeline layout")) return false;
	}
	const auto module = [&](const auto& words) {
		vk::ShaderModuleCreateInfo info {};
		info.codeSize = sizeof(words[0]) * std::size(words);
		info.pCode    = reinterpret_cast<const uint32_t*>(std::data(words));
		vk::ShaderModule result = nullptr;
		Check(static_cast<VkResult>(device.createShaderModule(&info, nullptr, &result)), "a shader module");
		return result;
	};
	const auto vertex = module(GPU_BLIT_FS_TRIANGLE_SPV), fragment = module(GPU_HUD_OVERLAY_SPV);
	if (state.broken) return false;
	std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
	stages[0].stage  = vk::ShaderStageFlagBits::eVertex;
	stages[0].module = vertex;
	stages[0].pName  = "main";
	stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
	stages[1].module = fragment;
	stages[1].pName  = "main";
	vk::PipelineVertexInputStateCreateInfo   vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo assembly {};
	assembly.topology = vk::PrimitiveTopology::eTriangleList;
	vk::PipelineViewportStateCreateInfo viewport {};
	viewport.viewportCount = 1;
	viewport.scissorCount  = 1;
	vk::PipelineRasterizationStateCreateInfo rasterization {};
	rasterization.lineWidth = 1.0f;
	vk::PipelineMultisampleStateCreateInfo multisample {};
	multisample.rasterizationSamples = vk::SampleCountFlagBits::e1;
	vk::PipelineColorBlendAttachmentState attachment {};
	attachment.blendEnable         = VK_TRUE;
	attachment.srcColorBlendFactor = vk::BlendFactor::eSrcAlpha;
	attachment.dstColorBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha;
	attachment.srcAlphaBlendFactor = vk::BlendFactor::eZero;
	attachment.dstAlphaBlendFactor = vk::BlendFactor::eOne;
	attachment.colorWriteMask      = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG | vk::ColorComponentFlagBits::eB;
	vk::PipelineColorBlendStateCreateInfo blend {};
	blend.attachmentCount = 1;
	blend.pAttachments    = &attachment;
	const std::array dynamic_states {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic.pDynamicStates    = dynamic_states.data();
	vk::PipelineRenderingCreateInfo rendering {};
	rendering.colorAttachmentCount    = 1;
	rendering.pColorAttachmentFormats = &format;
	vk::GraphicsPipelineCreateInfo create {};
	create.pNext               = &rendering;
	create.stageCount          = static_cast<uint32_t>(stages.size());
	create.pStages             = stages.data();
	create.pVertexInputState   = &vertex_input;
	create.pInputAssemblyState = &assembly;
	create.pViewportState      = &viewport;
	create.pRasterizationState = &rasterization;
	create.pMultisampleState   = &multisample;
	create.pColorBlendState    = &blend;
	create.pDynamicState       = &dynamic;
	create.layout              = state.layout;
	vk::Pipeline pipeline      = nullptr;
	const bool   made = Check(static_cast<VkResult>(device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &pipeline)), "the pipeline");
	device.destroyShaderModule(fragment, nullptr);
	device.destroyShaderModule(vertex, nullptr);
	// A format change happens at most on an HDR switch; the old pipeline may still be in flight and is kept.
	state.pipeline = pipeline;
	state.format   = format;
	return made;
}

bool Upload(GraphicContext& graphics, Panel& panel, const Canvas& canvas) {
	const size_t bytes = canvas.pixels.size() * sizeof(uint32_t);
	if (panel.width != canvas.width || panel.height != canvas.height) {
		// Window size changed: new buffers. The old ones (a few MB at most) may still be read and are kept.
		for (size_t i = 0; i < Slots; i++) {
			VkBufferCreateInfo buffer {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
			buffer.size  = bytes;
			buffer.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
			VmaAllocationCreateInfo allocation {};
			allocation.usage         = VMA_MEMORY_USAGE_AUTO;
			allocation.flags         = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
			allocation.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
			VkBuffer          handle = VK_NULL_HANDLE;
			VmaAllocationInfo info {};
			if (!Check(vmaCreateBuffer(graphics.allocator, &buffer, &allocation, &handle, &panel.allocations[i], &info), "a panel buffer")) return false;
			panel.buffers[i] = handle;
			panel.mapped[i]  = static_cast<uint32_t*>(info.pMappedData);
			vk::BufferDeviceAddressInfo address {};
			address.buffer     = panel.buffers[i];
			panel.addresses[i] = graphics.device.getBufferAddress(&address);
		}
		panel.width  = canvas.width;
		panel.height = canvas.height;
	}
	const size_t next = (panel.slot + 1) % Slots;
	std::copy(canvas.pixels.begin(), canvas.pixels.end(), panel.mapped[next]);
	panel.slot  = next;
	panel.ready = true;
	return true;
}

}

void SetSourcePeriod(float ms) noexcept {
	g_source_period.store(ms, std::memory_order_relaxed);
}

bool Tick() noexcept {
	InstallKeys();
	GameMenu::Tick();
	if (const int shown = GameMenu::TakeFpsDisplay(); shown >= 0) {
		g_visible[FpsPanel].store(shown == 1);
	}
	if (const int wanted = GameMenu::TakeShaderNote(); wanted >= 0) {
		g_note_wanted.store(wanted == 1);
	}
	WatchNewShaders();
	{
		auto&            frames = Frames();
		const auto       now    = Clock::now();
		std::scoped_lock lock(frames.mutex);
		if (frames.last != Clock::time_point {}) {
			frames.ms[frames.count++ % frames.ms.size()] = std::chrono::duration<float, std::milli>(now - frames.last).count();
		}
		frames.last = now;
	}
	return !Shared().broken && AnyShown();
}

bool Prepare(GraphicContext& graphics, vk::Extent2D extent, vk::Format format) {
	auto& state = Shared();
	if (state.broken || !AnyShown()) return false;
	const bool sdr = format == vk::Format::eB8G8R8A8Unorm || format == vk::Format::eR8G8B8A8Unorm;
	if (!sdr && !IsHdrSwapchainFormat(format)) return false;
	if (state.format != format && !CreatePipeline(graphics, format)) return false;
	state.extent = extent;
	static Clock::time_point memory_read {};
	if (Shown(FpsPanel) && Clock::now() - memory_read >= std::chrono::milliseconds(500)) {
		memory_read       = Clock::now();
		const auto memory = graphics.GetDeviceMemoryStatus();
		g_vram_used.store(memory.usage, std::memory_order_relaxed);
		g_vram_budget.store(memory.raw_budget, std::memory_order_relaxed);
	}
	static std::array<bool, PanelCount> was_visible {};
	std::array<Canvas, PanelCount>      fresh;
	std::array<bool, PanelCount>        fresh_set {};
	{
		std::scoped_lock lock(state.mutex);
		state.scale  = std::clamp(static_cast<float>(extent.height) / 1440.0f, 0.6f, 2.5f);
		state.output = extent;
		if (!state.worker) {
			state.worker = true;
			std::thread(Worker).detach();
		}
		fresh_set       = state.fresh_set;
		state.fresh_set = {};
		for (size_t i = 0; i < PanelCount; i++) {
			if (fresh_set[i]) fresh[i] = std::move(state.fresh[i]);
		}
	}
	bool ready = false;
	for (size_t i = 0; i < PanelCount; i++) {
		const bool visible = Shown(i);
		if (visible && !was_visible[i] && i != PointerPanel) {
			state.panels[i].ready = false; // no old numbers: the worker draws new ones at once
			fresh_set[i]          = false;
			std::scoped_lock lock(state.mutex);
			state.redraw = true;
			state.wake.notify_one();
		}
		was_visible[i] = visible;
		if (fresh_set[i] && (visible || i == PointerPanel) && !Upload(graphics, state.panels[i], fresh[i])) return false;
		ready = ready || (visible && state.panels[i].ready);
	}
	return ready;
}

void Record(vk::CommandBuffer command) {
	auto& state = Shared();
	if (state.pipeline == nullptr) return;
	command.bindPipeline(vk::PipelineBindPoint::eGraphics, state.pipeline);
	const int  margin = static_cast<int>(state.extent.height) / 60;
	const int  width = static_cast<int>(state.extent.width), height = static_cast<int>(state.extent.height);
	const auto draw = [&](vk::DeviceAddress pixels, int x, int y, int w, int h, uint32_t solid) {
		const PushData     push {pixels, {x, y}, {w, h}, IsHdrSwapchainFormat(state.format) ? 1u : 0u, solid};
		const vk::Viewport viewport {static_cast<float>(x), static_cast<float>(y), static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
		const vk::Rect2D   scissor {{x, y}, {static_cast<uint32_t>(std::min(w, width - x)), static_cast<uint32_t>(std::min(h, height - y))}};
		command.setViewport(0, 1, &viewport);
		command.setScissor(0, 1, &scissor);
		command.pushConstants(state.layout, vk::ShaderStageFlagBits::eFragment, 0, sizeof(push), &push);
		command.draw(3, 1, 0, 0);
	};
	for (const size_t i: {FpsPanel, NotePanel}) {
		const auto& panel = state.panels[i];
		if (!Shown(i) || !panel.ready) continue;
		const int x = i == NotePanel ? (width - panel.width) / 2 : width - panel.width - margin;
		if (x < 0 || margin + panel.height > height) continue;
		draw(panel.addresses[panel.slot], x, margin, panel.width, panel.height, 0u);
	}
	const auto& menu = state.panels[MenuPanel];
	if (!Shown(MenuPanel) || !menu.ready || menu.width > width || menu.height > height) return;
	draw(menu.addresses[menu.slot], 0, 0, width, height, Rgb(4, 6, 10) | (120u << 24u)); // the game behind it, darker
	draw(menu.addresses[menu.slot], (width - menu.width) / 2, (height - menu.height) / 2, menu.width, menu.height, 0u);
	const auto& pointer = state.panels[PointerPanel];
	if (int x = 0, y = 0; pointer.ready && GameMenu::Pointer(x, y) && x >= 0 && y >= 0 && x < width && y < height) {
		draw(pointer.addresses[pointer.slot], x, y, pointer.width, pointer.height, 0u);
	}
}

}
#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
