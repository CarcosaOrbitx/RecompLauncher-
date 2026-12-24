#if defined(_WIN32)
#include "graphics/presentation/gameMenu.h"

#include <windows.h>

#include <d2d1.h>
#include <dwrite_3.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::GameMenu {

namespace {

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------------------------- fonts
// Archivo, SIL Open Font License 1.1 (fonts/OFL.txt)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr unsigned char FontRegular[] = {
#embed "fonts/Regular.ttf"
};
constexpr unsigned char FontSemiBold[] = {
#embed "fonts/SemiBold.ttf"
};
constexpr unsigned char FontHeading[] = {
#embed "fonts/Heading.ttf"
};
#pragma clang diagnostic pop

enum Face { Regular, SemiBold, Heading, FaceCount };

// ---------------------------------------------------------------------------------------------- model

struct Assignment {
	std::u16string           name;
	std::u16string           value;
	std::string              if_option; // holds only while this option
	std::vector<std::string> if_values; // has one of these values
};
struct Choice {
	std::string             value;
	std::wstring            label;
	std::vector<Assignment> variables;
	std::vector<Assignment> input; // lines of the runtime's key file
	int                     fps_display = -1;
	int                     shader_note = -1; // @note
	int                     neural      = -1; // @dlss5: mode of neural rendering
	int                     neural_percent = -1; // @dlss5strength
	bool                    later       = false; // only with the next start, although the option applies at once
	std::vector<std::pair<std::string, std::string>> sets; // of a preset: the options it changes and their values
	std::vector<std::pair<std::string, std::string>> also; // options this choice takes with it, without being a preset
};
struct Option {
	std::string         id;
	bool                toggle = false;
	bool                now    = false;
	std::wstring        label;
	std::wstring        hint;
	std::vector<Choice> choices;
	int                 current  = 0;
	int                 standard = 0;
	int                 start    = 0; // what the running game was started with
	bool                key      = false; // the keys of one action in the runtime's key file, no choices
	std::string         keys, keys_standard, keys_start; // "KEY:Space|MOUSE:Left"
	bool                takes_mouse = false, takes_wheel = false;

	[[nodiscard]] bool Changed() const { return key ? keys != keys_start : current != start; }
	[[nodiscard]] bool Now() const { return key || (now && !choices[static_cast<size_t>(current)].later); }
	[[nodiscard]] bool Preset() const {
		return std::ranges::any_of(choices, [](const Choice& choice) { return !choice.sets.empty(); });
	}
};
struct Row {
	int          option = -1; // -1 = a heading
	std::wstring title;
	float        y      = 0;
	float        height = 0;
};
struct Tab {
	std::wstring     title;
	std::vector<Row> rows;
	int              selected = -1; // row
	float            scroll   = 0;
	float            content  = 0;
};
struct Box {
	float x = 0, y = 0, w = 0, h = 0;
	[[nodiscard]] bool Has(float px, float py) const { return px >= x && px < x + w && py >= y && py < y + h; }
};

struct Model {
	std::vector<Tab>                              tabs;
	std::vector<Option>                           options;
	std::unordered_map<std::string, std::wstring> texts;
	int                                           tab = 0;
	bool                                          pad = false; // last input came from a controller
	int                                           capture = -1; // the option that waits for a key
};

// The menu is laid out on 1060 x 630 units.
constexpr float Width = 1060, Height = 630, HeadHeight = 58, StatusEnd = 113, FootTop = 578;
constexpr float ListLeft = 12, ListRight = 708, ListTop = StatusEnd + 1, ListBottom = FootTop - 1;
constexpr float RowHeight = 44, HeadingHeight = 42;

Box StepperBox(float row_y) { return {468, row_y + 5, 232, 34}; }
Box ToggleBox(float row_y) { return {648, row_y + 9, 46, 26}; }
Box CloseBox() { return {944, 12, 94, 34}; }

struct Shared {
	std::mutex              mutex;
	Model                   model;
	std::array<Box, 8>      tab_boxes {};
	std::vector<Assignment> wanted;  // what the console variables should hold now
	std::vector<Assignment> pending; // for the game's own thread
	std::vector<Assignment> input;   // for the runtime's key file, written when the menu closes
	std::vector<std::pair<std::string, std::string>> bindings; // the same: actions and their new keys
	std::wstring            result_file;
	std::wstring            input_file;
	int                     output_width = 0, output_height = 0;
	float                   scale = 1, left = 0, top = 0;
	float                   mouse_x = 0, mouse_y = 0; // in the output picture
	bool                    mouse_shown = false;
	bool                    system_pointer = false; // Windows already shows one
	Clock::time_point       last_raw {};
	uint32_t                pad_buttons = 0;
	uint32_t                pad_repeat  = 0;
	Clock::time_point       pad_next {};
	WPARAM                  held_modifier = 0; // left Ctrl or left Alt, pressed while a key option waits
	Clock::time_point       waits_since {};    // when a key option began to wait
};
Shared& State() {
	static auto* state = new Shared; // never destroyed: other threads may still use it while the process ends
	return *state;
}

std::atomic<bool>     g_ready {false};
std::atomic<bool>     g_visible {false};
std::atomic<uint64_t> g_revision {1};
std::atomic<bool>     g_pending {false};
std::atomic<int>      g_fps_display {-1};
std::atomic<int>      g_shader_note {-1};
std::atomic<int>      g_fps_limit {-1};
std::atomic<int>      g_frame_generation {-1};
std::atomic<int>      g_neural_mode {-1};
std::atomic<int>      g_neural_percent {-1};

void Changed() {
	g_revision.fetch_add(1, std::memory_order_release);
}

void Note(const char* text) {
	std::fprintf(stderr, "[menu] %s\n", text);
	std::fflush(stderr);
}

// ---------------------------------------------------------------------------------------------- the launcher's file

std::wstring Wide(std::string_view text) {
	if (text.empty()) return {};
	const int    size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
	std::wstring wide(static_cast<size_t>(size), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), size);
	return wide;
}

std::u16string Guest(std::string_view text) {
	return {text.begin(), text.end()}; // names and values are plain ASCII
}

std::wstring Environment(const wchar_t* name) {
	const DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
	if (size < 2) return {};
	std::wstring value(size, L'\0');
	value.resize(GetEnvironmentVariableW(name, value.data(), size));
	return value;
}

std::string ReadFile(const std::wstring& path) {
	const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
	if (file == INVALID_HANDLE_VALUE) return {};
	LARGE_INTEGER size {};
	std::string   text;
	if (GetFileSizeEx(file, &size) && size.QuadPart > 0 && size.QuadPart < 4'000'000) {
		text.resize(static_cast<size_t>(size.QuadPart));
		DWORD read = 0;
		if (!::ReadFile(file, text.data(), static_cast<DWORD>(text.size()), &read, nullptr)) read = 0;
		text.resize(read);
	}
	CloseHandle(file);
	return text;
}

// All or nothing: the old file stays if anything fails.
bool WriteFile(const std::wstring& path, const std::string& text) {
	const auto   temporary = path + L".tmp";
	const HANDLE file      = CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
	DWORD        written   = 0;
	bool         ok        = file != INVALID_HANDLE_VALUE && ::WriteFile(file, text.data(), static_cast<DWORD>(text.size()), &written, nullptr) && written == text.size();
	if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
	ok = ok && MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING);
	if (!ok) Note("a settings file could not be written");
	return ok;
}

std::vector<std::string_view> Split(std::string_view text, char separator) {
	std::vector<std::string_view> parts;
	for (;;) {
		const auto at = text.find(separator);
		parts.push_back(text.substr(0, at));
		if (at == std::string_view::npos) return parts;
		text.remove_prefix(at + 1);
	}
}

void Measure(Tab& tab) {
	float y = 6;
	for (auto& row: tab.rows) {
		row.y      = y;
		row.height = row.option < 0 ? HeadingHeight : RowHeight;
		y += row.height;
	}
	tab.content = y + 10;
}

int FindChoice(const Option& option, std::string_view value) {
	for (size_t i = 0; i < option.choices.size(); i++) {
		if (option.choices[i].value == value) return static_cast<int>(i);
	}
	return -1;
}

// A preset shows the choice whose values are all in place, else the one that sets nothing ("own").
void MatchPresets(Model& model) {
	for (auto& preset: model.options) {
		if (!preset.Preset()) continue;
		int own = 0, match = -1;
		for (size_t i = 0; i < preset.choices.size(); i++) {
			const auto& sets = preset.choices[i].sets;
			if (sets.empty()) {
				own = static_cast<int>(i);
			} else if (match < 0 && std::ranges::all_of(sets, [&](const auto& set) {
				           const auto option = std::ranges::find(model.options, set.first, &Option::id);
				           return option == model.options.end() || option->choices[static_cast<size_t>(option->current)].value == set.second;
			           })) {
				match = static_cast<int>(i);
			}
		}
		preset.current = match < 0 ? own : match;
	}
}

bool Parse(const std::string& text, Model& model) {
	bool    header = false;
	Option* option = nullptr;
	for (auto line: Split(text, '\n')) {
		if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
		const auto f    = Split(line, '\t');
		const auto at   = [&](size_t i) { return i < f.size() ? f[i] : std::string_view {}; };
		const auto kind = at(0);
		if (kind == "saros-menu") {
			header = at(1) == "1";
		} else if (!header) {
			return false;
		} else if (kind == "text") {
			model.texts[std::string(at(1))] = Wide(at(2));
		} else if (kind == "tab") {
			model.tabs.push_back({.title = Wide(at(1))});
		} else if (kind == "group" && !model.tabs.empty()) {
			model.tabs.back().rows.push_back({.title = Wide(at(1))});
		} else if (kind == "option" && !model.tabs.empty()) {
			model.options.push_back({.id = std::string(at(1)), .toggle = at(2) == "toggle", .now = at(3) == "now" && at(2) != "key", .label = Wide(at(4)), .hint = Wide(at(5)), .key = at(2) == "key"});
			option = &model.options.back();
			model.tabs.back().rows.push_back({.option = static_cast<int>(model.options.size()) - 1});
		} else if (kind == "choice" && option != nullptr) {
			Choice choice {.value = std::string(at(1)), .label = Wide(at(2)), .later = at(4) == "start"};
			for (const auto part: Split(at(3), ';')) { // name=value or name=value?option=value|value
				const auto condition = part.find('?');
				const auto set       = part.substr(0, condition);
				const auto equal     = set.find('=');
				if (equal == std::string_view::npos) continue;
				const auto name = set.substr(0, equal), value = set.substr(equal + 1);
				if (name.starts_with("@set:")) {
					choice.sets.emplace_back(name.substr(5), value);
				} else if (name.starts_with("@also:")) {
					choice.also.emplace_back(name.substr(6), value);
				} else if (name == "@fps") {
					choice.fps_display = value == "1" ? 1 : 0;
				} else if (name == "@note") {
					choice.shader_note = value == "1" ? 1 : 0;
				} else if (name == "@dlss5") {
					choice.neural = std::atoi(std::string(value).c_str());
				} else if (name == "@dlss5strength") {
					choice.neural_percent = std::atoi(std::string(value).c_str());
				} else if (name.starts_with("@input:")) {
					choice.input.push_back({.name = Guest(name.substr(7)), .value = Guest(value)});
				} else {
					Assignment item {.name = Guest(name), .value = Guest(value)};
					if (condition != std::string_view::npos) {
						const auto test = part.substr(condition + 1);
						const auto is   = test.find('=');
						if (is == std::string_view::npos) continue;
						item.if_option = test.substr(0, is);
						for (const auto one: Split(test.substr(is + 1), '|')) item.if_values.emplace_back(one);
					}
					choice.variables.push_back(std::move(item));
				}
			}
			option->choices.push_back(std::move(choice));
		} else if (kind == "current" && option != nullptr) {
			if (option->key) {
				option->keys = option->keys_start = std::string(at(1));
			} else {
				option->current = option->start = std::max(0, FindChoice(*option, at(1)));
			}
		} else if (kind == "standard" && option != nullptr) {
			if (option->key) {
				option->keys_standard = std::string(at(1));
			} else {
				option->standard = FindChoice(*option, at(1));
			}
		} else if (kind == "takes" && option != nullptr) {
			option->takes_mouse = at(1).find("mouse") != std::string_view::npos;
			option->takes_wheel = at(1).find("wheel") != std::string_view::npos;
		}
	}
	std::erase_if(model.tabs, [](const Tab& tab) { return tab.rows.empty(); });
	for (auto& tab: model.tabs) {
		Measure(tab);
		for (size_t i = 0; i < tab.rows.size() && tab.selected < 0; i++) {
			if (tab.rows[i].option >= 0) tab.selected = static_cast<int>(i);
		}
	}
	for (const auto& item: model.options) {
		if (!item.key && item.choices.size() < 2) return false;
	}
	MatchPresets(model);
	for (auto& item: model.options) {
		if (item.Preset()) item.start = item.current;
	}
	return header && !model.tabs.empty() && model.tabs.size() <= 8;
}

// The choice whose console variables are in force: one that waits for the next start leaves the old ones.
const Choice& InForce(const Option& option) {
	return option.choices[static_cast<size_t>(option.Now() ? option.current : option.start)];
}

// What all options together want. A later option overrides an earlier one.
std::vector<Assignment> Wanted(const Model& model) {
	std::vector<Assignment> list;
	for (const auto& option: model.options) {
		if (!option.now) continue;
		for (const auto& item: InForce(option).variables) {
			if (!item.if_option.empty()) {
				const auto other = std::ranges::find(model.options, item.if_option, &Option::id);
				if (other == model.options.end() || std::ranges::find(item.if_values, InForce(*other).value) == item.if_values.end()) continue;
			}
			if (const auto at = std::ranges::find(list, item.name, &Assignment::name); at != list.end()) {
				at->value = item.value;
			} else {
				list.push_back({.name = item.name, .value = item.value});
			}
		}
	}
	return list;
}

// Only what differs from the start. The launcher reads the file when the game has ended.
void WriteResult(const Shared& state) {
	if (state.result_file.empty()) return;
	std::string text = "saros-menu-result\t1\n";
	for (const auto& option: state.model.options) {
		if (option.Changed() && !option.Preset() && !option.key) {
			text += option.id + "\t" + option.choices[static_cast<size_t>(option.current)].value + "\n";
		}
	}
	(void)WriteFile(state.result_file, text);
}

// Without spaces and tabs at both ends.
std::string_view Trimmed(std::string_view text) {
	while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
	while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
	return text;
}

// Names and keys compare as the runtime reads them: without case.
bool SameName(std::string_view a, std::string_view b) {
	return a.size() == b.size() && _strnicmp(a.data(), b.data(), a.size()) == 0;
}

// Mouse speed and the like, and the keys of actions: the lines in the runtime's key file. F1 makes the runtime read it again.
// A single wrong line would make the runtime ignore the whole file, so only known names go in (KeyNames, the launcher).
// Written at once: the launcher lets the runtime watch the file. What could not be written is tried again when the menu closes.
void WriteInput(Shared& state) {
	const auto& values   = state.input;
	const auto& bindings = state.bindings;
	if ((values.empty() && bindings.empty()) || state.input_file.empty()) return;
	const std::string text = ReadFile(state.input_file);
	if (text.empty()) return;
	const std::string        end = text.find("\r\n") != std::string::npos ? "\r\n" : "\n";
	std::vector<std::string> lines;
	for (auto line: Split(text, '\n')) {
		if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
		lines.emplace_back(line);
	}
	if (!lines.empty() && lines.back().empty()) lines.pop_back();
	if (!lines.empty() && lines.front().starts_with("\xEF\xBB\xBF")) lines.front().erase(0, 3); // a BOM would hide the first name
	const auto named = [](const std::string& line, std::string_view name) {
		const auto equal = line.find('=');
		return equal != std::string::npos && SameName(Trimmed(std::string_view(line).substr(0, equal)), name);
	};
	// The old lines of an action go and its new keys take the place of the first; a controller input stays.
	for (const auto& [action, keys]: bindings) {
		std::string note;
		size_t      at = lines.size();
		for (size_t i = lines.size(); i-- > 0;) {
			if (!named(lines[i], action) || Trimmed(std::string_view(lines[i]).substr(lines[i].find('=') + 1)).starts_with("PAD:")) continue;
			if (const auto hash = lines[i].find_first_of("#;"); hash != std::string::npos) note = "  " + lines[i].substr(hash);
			lines.erase(lines.begin() + static_cast<ptrdiff_t>(i));
			at = i;
		}
		at = std::min(at, lines.size());
		for (const auto part: Split(keys, '|')) {
			if (part.empty()) continue;
			lines.insert(lines.begin() + static_cast<ptrdiff_t>(at++), action + " = " + std::string(part) + std::exchange(note, {}));
		}
	}
	for (const auto& item: values) {
		const std::string name(item.name.begin(), item.name.end());
		const std::string line = name + " = " + std::string(item.value.begin(), item.value.end());
		const auto        at   = std::ranges::find_if(lines, [&](const std::string& one) { return named(one, name); });
		if (at != lines.end()) {
			*at = line;
		} else {
			lines.push_back(line);
		}
	}
	std::string result;
	for (const auto& line: lines) result += line + end;
	if (!WriteFile(state.input_file, result)) return;
	state.input.clear();
	state.bindings.clear();
}

// ---------------------------------------------------------------------------------------------- the game's console

// Fixed places of the game's program (version 01.005.002), checked before the first use.
#define GUEST_CALL __attribute__((sysv_abi))
constexpr uintptr_t ConsoleManagerPointer = 0x952b698, ConsoleManagerTable = 0x7f12490, FindVariableCode = 0x1684d62;
constexpr uintptr_t GameThreadId = 0x955d07c, CurrentThreadIdCode = 0x73821b0; // UE's GGameThreadId, not the thread of main()
constexpr uint32_t  SetByConsole = 0x0E000000;

template <typename T>
bool ReadGuest(uintptr_t address, T& value) {
	SIZE_T read = 0;
	return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address), &value, sizeof(T), &read) && read == sizeof(T);
}

// The console of this game version is where it is expected.
void* Console() {
	static void* const console = [] () -> void* {
		constexpr std::array<uint8_t, 16> code {0x55, 0x48, 0x89, 0xE5, 0x53, 0x50, 0x48, 0x8B, 0x07, 0xFF, 0x90, 0xC0, 0x00, 0x00, 0x00, 0x48};
		std::array<uint8_t, 16>           there {};
		uintptr_t                         manager = 0, table = 0, find = 0;
		if (!ReadGuest(FindVariableCode, there) || there != code || !ReadGuest(ConsoleManagerPointer, manager) || manager == 0 ||
		    !ReadGuest(manager, table) || table != ConsoleManagerTable || !ReadGuest(table + 0xb8, find) || find != FindVariableCode) {
			Note("the console of this game version is unknown: changes come with the next start");
			return nullptr;
		}
		Note("the game's console is ready");
		return reinterpret_cast<void*>(manager);
	}();
	return console;
}

std::string Plain(std::u16string_view text) {
	return {text.begin(), text.end()};
}

void* FindVariable(void* console, const std::u16string& name) {
	using Find = void*(GUEST_CALL*)(void*, const char16_t*, bool);
	return reinterpret_cast<Find>(FindVariableCode)(console, name.c_str(), true);
}
template <typename Function>
Function Method(void* object, size_t offset) {
	return reinterpret_cast<Function>((*static_cast<uintptr_t**>(object))[offset / sizeof(uintptr_t)]);
}
float Value(void* variable) {
	return Method<float(GUEST_CALL*)(void*)>(variable, 0xc0)(variable);
}
void Set(void* variable, const std::u16string& value) {
	Method<void(GUEST_CALL*)(void*, const char16_t*, uint32_t, uint64_t)>(variable, 0xa0)(variable, value.c_str(), SetByConsole, 0);
}

// Everything below runs on the game's own thread only.
struct Applied {
	void*      variable = nullptr;
	Assignment item;
	float      value = 0;
};
std::vector<Applied>& AppliedVariables() {
	static auto* list = new std::vector<Applied>;
	return *list;
}

void Apply(void* console, Assignment&& item) {
	void* const variable = FindVariable(console, item.name);
	if (variable == nullptr) {
		std::fprintf(stderr, "[menu] %s is not known to the game\n", Plain(item.name).c_str());
		return;
	}
	const float before = Value(variable);
	Set(variable, item.value);
	const float after = Value(variable);
	std::fprintf(stderr, "[menu] %s: %g -> %s (%g)\n", Plain(item.name).c_str(), static_cast<double>(before), Plain(item.value).c_str(), static_cast<double>(after));
	std::fflush(stderr);
	auto& list = AppliedVariables();
	auto  at   = std::ranges::find(list, variable, &Applied::variable);
	if (at == list.end()) at = list.insert(list.end(), Applied {});
	*at = {variable, std::move(item), after};
}

// The game writes its own settings again, e.g. after loading a level: the choices of the menu stay.
void Keep() {
	for (auto& applied: AppliedVariables()) {
		const float now = Value(applied.variable);
		if (now == applied.value) continue;
		Set(applied.variable, applied.item.value);
		applied.value = Value(applied.variable);
		std::fprintf(stderr, "[menu] %s: the game had set %g, now %g again\n", Plain(applied.item.name).c_str(), static_cast<double>(now), static_cast<double>(applied.value));
		std::fflush(stderr);
	}
}

// SAROS_MENU_DUMP=1: what every variable of the menu holds, for choosing the values of the launcher's file.
void Dump(void* console) {
	std::vector<std::u16string> names;
	{
		std::scoped_lock lock(State().mutex);
		for (const auto& option: State().model.options) {
			for (const auto& choice: option.choices) {
				for (const auto& item: choice.variables) {
					if (std::ranges::find(names, item.name) == names.end()) names.push_back(item.name);
				}
			}
		}
	}
	for (const auto& name: names) {
		void* const variable = FindVariable(console, name);
		const auto  flags    = variable == nullptr ? 0u : Method<uint32_t(GUEST_CALL*)(void*)>(variable, 0x20)(variable);
		std::fprintf(stderr, "[menu-dump] %s = %g (flags %08x)\n", Plain(name).c_str(), variable == nullptr ? -999.0 : static_cast<double>(Value(variable)), flags);
	}
	std::fflush(stderr);
}

// SAROS_CVAR_LIVE=<file>: a tool for comparing settings within one run. Whenever the text of the file changes, its lines
// "name = value" are set and "? name" only prints what the variable holds.
const std::wstring& LiveFile() {
	static const std::wstring file = Environment(L"SAROS_CVAR_LIVE");
	return file;
}
void LiveVariables() {
	static std::string last;
	if (LiveFile().empty()) return;
	const std::string text = ReadFile(LiveFile());
	if (text == last) return;
	last                = text;
	void* const console = Console();
	if (console == nullptr) return;
	for (auto line: Split(text, '\n')) {
		while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.remove_suffix(1);
		if (line.empty()) continue;
		if (line.front() == '?') {
			line.remove_prefix(1);
			while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
			void* const variable = FindVariable(console, std::u16string(line.begin(), line.end()));
			const auto  flags    = variable == nullptr ? 0u : Method<uint32_t(GUEST_CALL*)(void*)>(variable, 0x20)(variable);
			std::fprintf(stderr, "[cvar-live] %.*s = %g (flags %08x)\n", static_cast<int>(line.size()), line.data(),
			             variable == nullptr ? -999.0 : static_cast<double>(Value(variable)), flags);
			continue;
		}
		const auto equal = line.find('=');
		if (equal == std::string_view::npos) continue;
		auto name = line.substr(0, equal), value = line.substr(equal + 1);
		while (!name.empty() && name.back() == ' ') name.remove_suffix(1);
		while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
		Apply(console, Assignment {std::u16string(name.begin(), name.end()), std::u16string(value.begin(), value.end())});
	}
	std::fflush(stderr);
}

bool OnGameThread() {
	uint32_t game = 0;
	if (!ReadGuest(GameThreadId, game) || game == 0) return false;
	return reinterpret_cast<uint32_t(GUEST_CALL*)()>(CurrentThreadIdCode)() == game;
}

// The game's own thread reads the controller once per frame. The game's program calls these functions through a table of
// addresses; the entries below are replaced, so that every change runs on that thread and between two of its frames.
struct GameCall {
	uintptr_t   slot;
	const char* library;
	const char* name; // as the runtime exports it
	const char* what;
	int(GUEST_CALL* original)(void*, void*, void*) = nullptr;
};
std::array<GameCall, 2> g_game_calls {{{0x931bd60, "libScePad.prx", "YndgXqQVV7c", "scePadReadState"},
                                       {0x931bd58, "libScePad.prx", "q1cHNfGycLI", "scePadRead"}}};

void OnGameCall() {
	static std::atomic<int64_t> next_look {0};
	const int64_t               now = Clock::now().time_since_epoch().count();
	if ((!g_pending.load(std::memory_order_acquire) && now < next_look.load(std::memory_order_relaxed)) || !OnGameThread()) return;
	static bool busy = false; // a change may make the game ask again
	if (std::exchange(busy, true)) return;
	next_look.store(now + std::chrono::duration_cast<Clock::duration>(std::chrono::milliseconds(LiveFile().empty() ? 2000 : 200)).count(),
	                std::memory_order_relaxed);
	std::vector<Assignment> items;
	{
		std::scoped_lock lock(State().mutex);
		items.swap(State().pending);
		g_pending.store(false, std::memory_order_release);
	}
	static int dump = Environment(L"SAROS_MENU_DUMP") == L"1" ? 1 : 0;
	if (void* const console = items.empty() && dump == 0 ? nullptr : Console(); console != nullptr) {
		for (auto& item: items) Apply(console, std::move(item));
		if (std::exchange(dump, 0) == 1) Dump(console);
	}
	LiveVariables();
	Keep();
	busy = false;
}

template <size_t Index>
int GUEST_CALL GameCallHook(void* first, void* second, void* third) {
	const int result = g_game_calls[Index].original(first, second, third);
	// SAROS_MENU_DUMP=1 also shows on which threads the game asks, and how often.
	static const bool trace = Environment(L"SAROS_MENU_DUMP") == L"1";
	if (trace) {
		thread_local int calls = 0;
		if (++calls == 1 || calls == 1000 || calls == 5000) {
			std::fprintf(stderr, "[menu] %s, call %d on thread %lu: %s\n", g_game_calls[Index].what, calls, GetCurrentThreadId(),
			             OnGameThread() ? "the game's own" : "another one");
			std::fflush(stderr);
		}
	}
	OnGameCall();
	return result;
}

bool HookGame() {
	constexpr std::array<int(GUEST_CALL*)(void*, void*, void*), 2> hooks {&GameCallHook<0>, &GameCallHook<1>};
	int                                                            found = 0;
	for (size_t i = 0; i < g_game_calls.size(); i++) {
		auto&         call   = g_game_calls[i];
		const HMODULE module = GetModuleHandleA(call.library);
		const auto    target = module == nullptr ? 0 : reinterpret_cast<uintptr_t>(GetProcAddress(module, call.name));
		uintptr_t     there  = 0;
		if (target == 0 || !ReadGuest(call.slot, there) || there != target) continue; // another version of the game or the runtime
		call.original = reinterpret_cast<int(GUEST_CALL*)(void*, void*, void*)>(target);
		DWORD old = 0;
		if (!VirtualProtect(reinterpret_cast<void*>(call.slot), sizeof(void*), PAGE_READWRITE, &old)) continue;
		InterlockedExchangePointer(reinterpret_cast<void**>(call.slot), reinterpret_cast<void*>(hooks[i]));
		VirtualProtect(reinterpret_cast<void*>(call.slot), sizeof(void*), old, &old);
		found++;
	}
	return found != 0;
}

// ---------------------------------------------------------------------------------------------- choosing

void Clamp(Tab& tab) {
	tab.scroll = std::clamp(tab.scroll, 0.0f, std::max(0.0f, tab.content - (ListBottom - ListTop)));
}

void Reveal(Tab& tab) {
	if (tab.selected < 0) return;
	const auto& row  = tab.rows[static_cast<size_t>(tab.selected)];
	float       top  = row.y;
	if (tab.selected > 0 && tab.rows[static_cast<size_t>(tab.selected) - 1].option < 0) top = tab.rows[static_cast<size_t>(tab.selected) - 1].y;
	const float view = ListBottom - ListTop;
	if (top < tab.scroll) tab.scroll = top - 6;
	if (row.y + row.height > tab.scroll + view) tab.scroll = row.y + row.height - view + 8;
	Clamp(tab);
}

void Take(Shared& state, Option& option, int choice) {
	if (choice < 0 || choice >= static_cast<int>(option.choices.size()) || choice == option.current) return;
	option.current  = choice;
	const auto& now = option.choices[static_cast<size_t>(choice)];
	// What the frame pacer of the video output follows. A value that waits for the next start leaves what the start had,
	// like its console variables (InForce).
	if (option.id == "frame_limit") g_fps_limit.store(now.later ? -1 : std::atoi(now.value.c_str()));
	if (option.id == "frame_generation") g_frame_generation.store(now.later ? -1 : static_cast<int>(now.value != "off"));
	if (now.fps_display >= 0) g_fps_display.store(now.fps_display);
	if (now.shader_note >= 0) g_shader_note.store(now.shader_note);
	if (now.neural >= 0) g_neural_mode.store(now.neural);
	if (now.neural_percent >= 0) g_neural_percent.store(now.neural_percent);
	for (const auto& line: now.input) {
		std::erase_if(state.input, [&](const Assignment& old) { return old.name == line.name; });
		state.input.push_back(line);
	}
	WriteInput(state);
}

void Choose(Shared& state, Option& option, int choice) {
	if (choice < 0 || choice >= static_cast<int>(option.choices.size()) || choice == option.current) return;
	Take(state, option, choice);
	// A choice can take other options with it: frame generation its frame limit (at most 120 with it, 60 without).
	for (const auto& [id, value]: option.choices[static_cast<size_t>(choice)].also) {
		if (const auto other = std::ranges::find(state.model.options, id, &Option::id); other != state.model.options.end()) {
			if (const int found = FindChoice(*other, value); found >= 0) Take(state, *other, found);
		}
	}
	if (option.Preset()) {
		const auto value_for = [](const Choice& preset, const std::string& id) {
			const auto set = std::ranges::find_if(preset.sets, [&](const auto& one) { return one.first == id; });
			return set == preset.sets.end() ? nullptr : &set->second;
		};
		const auto& preset = option.choices[static_cast<size_t>(choice)];
		for (auto& other: state.model.options) {
			if (const auto* const value = value_for(preset, other.id); value != nullptr) {
				Take(state, other, FindChoice(other, *value));
			} else if (preset.sets.empty() && std::ranges::any_of(option.choices, [&](const Choice& one) { return value_for(one, other.id) != nullptr; })) {
				Take(state, other, other.start); // "own": as the game was started
			}
		}
	}
	MatchPresets(state.model);
	auto wanted = Wanted(state.model);
	for (const auto& item: wanted) {
		const auto before = std::ranges::find(state.wanted, item.name, &Assignment::name);
		if (before != state.wanted.end() && before->value == item.value) continue;
		std::erase_if(state.pending, [&](const Assignment& old) { return old.name == item.name; });
		state.pending.push_back(item);
	}
	state.wanted = std::move(wanted);
	if (!state.pending.empty()) g_pending.store(true, std::memory_order_release);
	WriteResult(state);
	Changed();
}

Option* Selected(Model& model) {
	auto& tab = model.tabs[static_cast<size_t>(model.tab)];
	return tab.selected < 0 ? nullptr : &model.options[static_cast<size_t>(tab.rows[static_cast<size_t>(tab.selected)].option)];
}

void Move(Model& model, int step) {
	auto& tab = model.tabs[static_cast<size_t>(model.tab)];
	for (int i = tab.selected + step; i >= 0 && i < static_cast<int>(tab.rows.size()); i += step) {
		if (tab.rows[static_cast<size_t>(i)].option >= 0) {
			tab.selected = i;
			break;
		}
	}
	Reveal(tab);
	Changed();
}

// ---------------------------------------------------------------------------------------------- keys of actions

// The runtime (SDL) names a key after its place on a US keyboard; the same table as the launcher, by scan code.
constexpr std::pair<uint32_t, const char*> KeyNames[] = {
	{0x01, "Escape"}, {0x02, "1"}, {0x03, "2"}, {0x04, "3"}, {0x05, "4"}, {0x06, "5"}, {0x07, "6"}, {0x08, "7"}, {0x09, "8"}, {0x0A, "9"}, {0x0B, "0"}, {0x0C, "-"}, {0x0D, "="}, {0x0E, "Backspace"}, {0x0F, "Tab"}, {0x10, "Q"}, {0x11, "W"}, {0x12, "E"}, {0x13, "R"}, {0x14, "T"}, {0x15, "Y"}, {0x16, "U"}, {0x17, "I"}, {0x18, "O"}, {0x19, "P"}, {0x1A, "["}, {0x1B, "]"}, {0x1C, "Return"}, {0x1D, "Left Ctrl"}, {0x1E, "A"}, {0x1F, "S"}, {0x20, "D"}, {0x21, "F"}, {0x22, "G"}, {0x23, "H"}, {0x24, "J"}, {0x25, "K"}, {0x26, "L"}, {0x28, "'"}, {0x29, "`"}, {0x2A, "Left Shift"}, {0x2B, "\\"}, {0x2C, "Z"}, {0x2D, "X"}, {0x2E, "C"}, {0x2F, "V"}, {0x30, "B"}, {0x31, "N"}, {0x32, "M"}, {0x33, ","}, {0x34, "."}, {0x35, "/"}, {0x36, "Right Shift"}, {0x37, "Keypad *"}, {0x38, "Left Alt"}, {0x39, "Space"}, {0x3A, "CapsLock"}, {0x3B, "F1"}, {0x3C, "F2"}, {0x3D, "F3"}, {0x3E, "F4"}, {0x3F, "F5"}, {0x40, "F6"}, {0x41, "F7"}, {0x42, "F8"}, {0x43, "F9"}, {0x44, "F10"}, {0x45, "Pause"}, {0x46, "ScrollLock"}, {0x47, "Keypad 7"}, {0x48, "Keypad 8"}, {0x49, "Keypad 9"}, {0x4A, "Keypad -"}, {0x4B, "Keypad 4"}, {0x4C, "Keypad 5"}, {0x4D, "Keypad 6"}, {0x4E, "Keypad +"}, {0x4F, "Keypad 1"}, {0x50, "Keypad 2"}, {0x51, "Keypad 3"}, {0x52, "Keypad 0"}, {0x53, "Keypad ."}, {0x57, "F11"}, {0x58, "F12"}, {0x11C, "Keypad Enter"}, {0x11D, "Right Ctrl"}, {0x135, "Keypad /"}, {0x138, "Right Alt"}, {0x145, "Numlock"}, {0x147, "Home"}, {0x148, "Up"}, {0x149, "PageUp"}, {0x14B, "Left"}, {0x14D, "Right"}, {0x14F, "End"}, {0x150, "Down"}, {0x151, "PageDown"}, {0x152, "Insert"}, {0x153, "Delete"},
};

const char* KeyName(LPARAM lparam) {
	const uint32_t scan = static_cast<uint32_t>((lparam >> 16) & 0xff) | ((lparam & (1 << 24)) != 0 ? 0x100u : 0u);
	for (const auto& [code, name]: KeyNames) {
		if (code == scan) return name;
	}
	return nullptr;
}

void Await(Shared& state, int option) {
	state.model.capture  = option;
	state.held_modifier = 0;
	state.waits_since   = Clock::now();
	Changed();
}

// The new keys of an action, into the key file.
void Bind(Shared& state, Option& option, std::string keys) {
	state.model.capture = -1;
	Changed();
	if (keys == option.keys) return;
	option.keys              = std::move(keys);
	const std::string action = option.id.substr(option.id.find(':') + 1);
	std::erase_if(state.bindings, [&](const auto& one) { return one.first == action; });
	state.bindings.emplace_back(action, option.keys);
	WriteInput(state);
}

bool HasKey(std::string_view keys, std::string_view key) {
	for (const auto one: Split(keys, '|')) {
		if (SameName(one, key)) return true;
	}
	return false;
}

// The key the player pressed. Overdrive is L3 and R3 together: while the two share a key, it stays on Reload when that gets
// a new one, and a new Overdrive key goes to Reload as well.
void Rebind(Shared& state, Option& option, const std::string& key) {
	const bool l3 = option.id == "@key:L3", r3 = option.id == "@key:R3";
	Option*    other = nullptr;
	for (auto& one: state.model.options) {
		if ((l3 && one.id == "@key:R3") || (r3 && one.id == "@key:L3")) other = &one;
	}
	std::string shared, rest;
	if (other != nullptr) {
		const Option& reload = r3 ? option : *other;
		const Option& burst  = r3 ? *other : option;
		for (const auto part: Split(reload.keys, '|')) {
			if (part.empty()) continue;
			auto& list = HasKey(burst.keys, part) ? shared : rest;
			list += (list.empty() ? "" : "|") + std::string(part);
		}
	}
	if (shared.empty()) {
		Bind(state, option, key);
	} else if (r3) {
		Bind(state, option, HasKey(shared, key) ? shared : key + "|" + shared);
	} else {
		Bind(state, option, key);
		Bind(state, *other, rest.empty() || HasKey(rest, key) ? (rest.empty() ? key : rest) : rest + "|" + key);
	}
}

// Whether the pointer is on the box that waits for a key.
bool OnWaitingBox(const Shared& state);

// Whether the player sees a pointer: the menu's own, or the one Windows shows. The keyboard and the controller hide the menu's.
bool PointerSeen(const Shared& state) {
	CURSORINFO cursor {.cbSize = sizeof(cursor)};
	return state.mouse_shown || (state.system_pointer && GetCursorInfo(&cursor) && (cursor.flags & CURSOR_SHOWING) != 0);
}

// A second press right after the one that started the waiting is a double click, not the new key.
bool DoubleClick(const Shared& state) {
	return Clock::now() - state.waits_since < std::chrono::milliseconds(GetDoubleClickTime());
}

// While an option waits for a key: the next key or mouse button becomes its binding, Esc cancels. Raw mouse input comes
// to RawMouse instead. False for messages that go their usual way.
bool Captured(Shared& state, const tagMSG& message, bool raw) {
	auto&      option = state.model.options[static_cast<size_t>(state.model.capture)];
	const auto left   = [](LPARAM lparam) { return (lparam & (1 << 24)) == 0; };
	const auto mouse  = [&](const char* button) {
		if (!raw && option.takes_mouse) Rebind(state, option, std::string("MOUSE:") + button);
		return true;
	};
	switch (message.message) {
		case WM_KEYDOWN:
		case WM_SYSKEYDOWN: {
			if ((message.lParam & (1 << 30)) != 0) return true; // repeats of the key that started the waiting
			if (message.wParam == VK_F4 && message.message == WM_SYSKEYDOWN) return false; // Alt + F4
			if (message.wParam == VK_ESCAPE) {
				state.model.capture = -1;
				Changed();
				return true;
			}
			// Left Ctrl and left Alt count when they are let go: keyboards with Alt Gr send a Ctrl first, Alt starts Alt + Tab.
			if ((message.wParam == VK_CONTROL || message.wParam == VK_MENU) && left(message.lParam)) {
				state.held_modifier = message.wParam;
				return true;
			}
			state.held_modifier = 0;
			if (const char* const name = KeyName(message.lParam); name != nullptr) Rebind(state, option, std::string("KEY:") + name);
			return true;
		}
		case WM_KEYUP:
		case WM_SYSKEYUP:
			if (message.wParam != state.held_modifier || state.held_modifier == 0 || !left(message.lParam)) return false;
			Rebind(state, option, message.wParam == VK_CONTROL ? "KEY:Left Ctrl" : "KEY:Left Alt");
			return true;
		case WM_CHAR:
		case WM_SYSCHAR: return true;
		case WM_LBUTTONDOWN:
		case WM_LBUTTONDBLCLK:
			if (DoubleClick(state)) return true;
			// Only on the waiting box is the left button the new key; elsewhere the click gives up and counts as a click.
			// Without a pointer to see (keyboard, controller) there is no elsewhere: it is the new key.
			if (!raw && PointerSeen(state) && !OnWaitingBox(state)) {
				state.model.capture = -1;
				Changed();
				return false;
			}
			return mouse("Left");
		case WM_RBUTTONDOWN: return mouse("Right");
		case WM_MBUTTONDOWN: return mouse("Middle");
		case WM_XBUTTONDOWN: return mouse(HIWORD(message.wParam) == XBUTTON1 ? "X1" : "X2");
		case WM_MOUSEWHEEL:
			if (!raw && option.takes_wheel) Rebind(state, option, GET_WHEEL_DELTA_WPARAM(message.wParam) > 0 ? "WHEEL:Up" : "WHEEL:Down");
			return true;
		default: return false;
	}
}

void Step(Shared& state, int step, bool wrap) {
	auto* const option = Selected(state.model);
	if (option == nullptr) return;
	if (option->key) {
		if (wrap) Await(state, static_cast<int>(option - state.model.options.data()));
		return;
	}
	const int count = static_cast<int>(option->choices.size());
	int       next  = option->current + step;
	if (wrap || option->toggle) next = (next + count) % count;
	Choose(state, *option, next);
}

// Reload's recommendation, with the key Overdrive is on in place of the recommended one (L3 and R3 together).
std::string ReloadStandard(const Shared& state, const Option& reload) {
	for (const auto& burst: state.model.options) {
		if (burst.id != "@key:L3") continue;
		std::string keys, shared;
		for (const auto part: Split(burst.keys, '|')) {
			if (!part.empty() && HasKey(reload.keys, part)) shared += (shared.empty() ? "" : "|") + std::string(part);
		}
		if (shared.empty()) break;
		for (const auto part: Split(reload.keys_standard, '|')) {
			if (!part.empty() && !HasKey(burst.keys_standard, part) && !HasKey(shared, part)) keys += std::string(part) + "|";
		}
		return keys + shared;
	}
	return reload.keys_standard;
}

// Back to the recommended value.
void Default(Shared& state, Option& option) {
	if (!option.key) {
		Choose(state, option, option.standard);
	} else if (option.id == "@key:L3") {
		Rebind(state, option, option.keys_standard); // stays on one key with Reload
	} else if (option.id == "@key:R3") {
		Bind(state, option, ReloadStandard(state, option));
	} else {
		Bind(state, option, option.keys_standard);
	}
}

void SwitchTab(Model& model, int step) {
	const int count = static_cast<int>(model.tabs.size());
	model.tab       = (model.tab + step + count) % count;
	Changed();
}

void Show(Shared& state, bool visible) {
	if (g_visible.exchange(visible) == visible) return;
	if (!visible) WriteInput(state);
	state.model.capture = -1;
	state.mouse_shown = false;
	state.pad_buttons = ~0u; // what is held while it opens counts only when pressed again
	state.pad_repeat  = 0;
	Changed();
}

// ---------------------------------------------------------------------------------------------- mouse

// From the output picture to the units of the menu.
std::pair<float, float> InMenu(const Shared& state) {
	return {(state.mouse_x - state.left) / state.scale, (state.mouse_y - state.top) / state.scale};
}

bool OnWaitingBox(const Shared& state) {
	const auto& tab = state.model.tabs[static_cast<size_t>(state.model.tab)];
	const auto [x, y] = InMenu(state);
	for (const auto& row: tab.rows) {
		if (row.option == state.model.capture) return y >= ListTop && y < ListBottom && StepperBox(ListTop + row.y - tab.scroll).Has(x, y);
	}
	return false;
}

int RowAt(const Tab& tab, float x, float y) {
	if (x < ListLeft || x >= ListRight || y < ListTop || y >= ListBottom) return -1;
	const float at = y - ListTop + tab.scroll;
	for (size_t i = 0; i < tab.rows.size(); i++) {
		if (tab.rows[i].option >= 0 && at >= tab.rows[i].y && at < tab.rows[i].y + tab.rows[i].height) return static_cast<int>(i);
	}
	return -1;
}

void MouseMoved(Shared& state) {
	state.mouse_x     = std::clamp(state.mouse_x, 0.0f, static_cast<float>(std::max(1, state.output_width) - 1));
	state.mouse_y     = std::clamp(state.mouse_y, 0.0f, static_cast<float>(std::max(1, state.output_height) - 1));
	state.mouse_shown = true;
	state.model.pad   = false;
	if (state.model.capture >= 0) return; // the row that waits for a key stays selected
	auto& tab         = state.model.tabs[static_cast<size_t>(state.model.tab)];
	const auto [x, y] = InMenu(state);
	if (const int row = RowAt(tab, x, y); row >= 0 && row != tab.selected) {
		tab.selected = row;
		Changed();
	}
}

void MouseWheel(Shared& state, int delta) {
	auto&       tab    = state.model.tabs[static_cast<size_t>(state.model.tab)];
	const float before = tab.scroll;
	tab.scroll -= static_cast<float>(delta) * 66.0f / WHEEL_DELTA;
	Clamp(tab);
	if (tab.scroll != before) Changed();
	if (state.mouse_shown) MouseMoved(state);
}

float DotWidth(int count) {
	return std::min(12.0f, 190.0f / static_cast<float>(count) - 3.0f);
}

void MouseClick(Shared& state) {
	auto&      model  = state.model;
	const auto [x, y] = InMenu(state);
	if (CloseBox().Has(x, y) || x < 0 || y < 0 || x > Width || y > Height) {
		Show(state, false);
		return;
	}
	for (size_t i = 0; i < model.tabs.size(); i++) {
		if (state.tab_boxes[i].Has(x, y)) {
			model.tab = static_cast<int>(i);
			Changed();
			return;
		}
	}
	auto&     tab = model.tabs[static_cast<size_t>(model.tab)];
	const int row = RowAt(tab, x, y);
	if (row < 0) return;
	tab.selected = row;
	Changed();
	auto&       option = model.options[static_cast<size_t>(tab.rows[static_cast<size_t>(row)].option)];
	const float top    = ListTop + tab.rows[static_cast<size_t>(row)].y - tab.scroll;
	if (option.key) {
		if (StepperBox(top).Has(x, y)) Await(state, static_cast<int>(&option - model.options.data()));
		return;
	}
	const int   count  = static_cast<int>(option.choices.size());
	if (option.toggle) {
		Choose(state, option, (option.current + 1) % count);
		return;
	}
	const auto box = StepperBox(top);
	if (!box.Has(x, y)) return;
	if (x < box.x + 40) {
		Choose(state, option, option.current - 1);
	} else if (x >= box.x + box.w - 40) {
		Choose(state, option, option.current + 1);
	} else if (y >= box.y + box.h - 14) { // the dots
		const float width = DotWidth(count) + 3;
		const float left  = box.x + box.w / 2 - width * static_cast<float>(count) / 2;
		Choose(state, option, std::clamp(static_cast<int>(std::floor((x - left) / width)), 0, count - 1));
	} else {
		Choose(state, option, (option.current + 1) % count);
	}
}

void RawMouse(Shared& state, HRAWINPUT handle) {
	RAWINPUT input {};
	UINT     size = sizeof(input);
	if (GetRawInputData(handle, RID_INPUT, &input, &size, sizeof(RAWINPUTHEADER)) == static_cast<UINT>(-1) || input.header.dwType != RIM_TYPEMOUSE) return;
	const auto& mouse = input.data.mouse;
	state.last_raw    = Clock::now();
	state.system_pointer = false;
	if ((mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 && (mouse.lLastX != 0 || mouse.lLastY != 0)) {
		const float speed = std::max(1.0f, static_cast<float>(state.output_height) / 1080.0f);
		state.mouse_x += static_cast<float>(mouse.lLastX) * speed;
		state.mouse_y += static_cast<float>(mouse.lLastY) * speed;
		MouseMoved(state);
	}
	// Raw input reports the buttons as they are on the mouse; the left-handed setting swaps them for everything else.
	USHORT flags = mouse.usButtonFlags;
	if (input.header.hDevice != nullptr && GetSystemMetrics(SM_SWAPBUTTON) != 0) {
		flags = static_cast<USHORT>((flags & ~0xF) | ((flags & 0x3) << 2) | ((flags & 0xC) >> 2));
	}
	if (state.model.capture >= 0 && DoubleClick(state)) flags = static_cast<USHORT>(flags & ~RI_MOUSE_LEFT_BUTTON_DOWN);
	if (state.model.capture >= 0 && (flags & RI_MOUSE_LEFT_BUTTON_DOWN) != 0 && PointerSeen(state) && !OnWaitingBox(state)) {
		state.model.capture = -1; // a click elsewhere gives up and counts as a click
		Changed();
	}
	if (state.model.capture >= 0) {
		auto&       option  = state.model.options[static_cast<size_t>(state.model.capture)];
		const char* binding = nullptr;
		if (option.takes_mouse) {
			binding = (flags & RI_MOUSE_LEFT_BUTTON_DOWN) != 0     ? "MOUSE:Left"
			          : (flags & RI_MOUSE_RIGHT_BUTTON_DOWN) != 0  ? "MOUSE:Right"
			          : (flags & RI_MOUSE_MIDDLE_BUTTON_DOWN) != 0 ? "MOUSE:Middle"
			          : (flags & RI_MOUSE_BUTTON_4_DOWN) != 0      ? "MOUSE:X1"
			          : (flags & RI_MOUSE_BUTTON_5_DOWN) != 0      ? "MOUSE:X2"
			                                                       : nullptr;
		}
		if (binding == nullptr && option.takes_wheel && (flags & (RI_MOUSE_WHEEL | RI_MOUSE_HWHEEL)) != 0) {
			const short turn = static_cast<short>(mouse.usButtonData);
			binding          = (flags & RI_MOUSE_WHEEL) != 0 ? (turn > 0 ? "WHEEL:Up" : "WHEEL:Down") : (turn > 0 ? "WHEEL:Right" : "WHEEL:Left");
		}
		if (binding != nullptr) Rebind(state, option, binding);
		return;
	}
	if ((flags & RI_MOUSE_WHEEL) != 0) MouseWheel(state, static_cast<short>(mouse.usButtonData));
	if ((flags & RI_MOUSE_LEFT_BUTTON_DOWN) != 0) MouseClick(state);
	if ((flags & RI_MOUSE_RIGHT_BUTTON_DOWN) != 0) Show(state, false);
}

// ---------------------------------------------------------------------------------------------- keys

bool Key(Shared& state, WPARAM key, bool repeat) {
	auto& model       = state.model;
	model.pad         = false;
	state.mouse_shown = false;
	switch (key) {
		case VK_UP:
		case 'W': Move(model, -1); return true;
		case VK_DOWN:
		case 'S': Move(model, 1); return true;
		case VK_LEFT:
		case 'A': Step(state, -1, false); return true;
		case VK_RIGHT:
		case 'D': Step(state, 1, false); return true;
		case VK_RETURN:
		case VK_SPACE:
			if (!repeat) Step(state, 1, true);
			return true;
		case VK_TAB: SwitchTab(model, GetKeyState(VK_SHIFT) < 0 ? -1 : 1); return true;
		case VK_NEXT: MouseWheel(state, -WHEEL_DELTA * 4); return true;
		case VK_PRIOR: MouseWheel(state, WHEEL_DELTA * 4); return true;
		case VK_BACK:
		case VK_DELETE:
			if (auto* const option = Selected(model); option != nullptr && !repeat) Default(state, *option);
			return true;
		case VK_ESCAPE:
			if (!repeat) Show(state, false);
			return true;
		default: Changed(); return true;
	}
}

// ---------------------------------------------------------------------------------------------- controller

enum PadButton : uint32_t { L3 = 0x2, Options = 0x8, Up = 0x10, Right = 0x20, Down = 0x40, Left = 0x80, L1 = 0x400, R1 = 0x800, Triangle = 0x1000, Circle = 0x2000, Cross = 0x4000, Square = 0x8000 };

struct HostPad {
	uint32_t buttons = 0;
	uint8_t  left_x  = 128;
	uint8_t  left_y  = 128;
	uint8_t  l2      = 0;
};

void PadPressed(Shared& state, uint32_t button, bool repeat) {
	auto& model = state.model;
	if (model.capture >= 0) { // keys come from the keyboard or the mouse; the controller only cancels
		if (button == Circle || button == Options) {
			model.capture = -1;
			Changed();
		}
		return;
	}
	switch (button) {
		case Up: Move(model, -1); break;
		case Down: Move(model, 1); break;
		case Left: Step(state, -1, false); break;
		case Right: Step(state, 1, false); break;
		case Cross:
			if (!repeat) Step(state, 1, true);
			break;
		case L1: SwitchTab(model, -1); break;
		case R1: SwitchTab(model, 1); break;
		case Square:
			if (auto* const option = Selected(model); option != nullptr && !repeat) Default(state, *option);
			break;
		case Circle:
		case Options:
			if (!repeat) Show(state, false);
			break;
		default: break;
	}
}

void OnPad(const HostPad& pad) {
	uint32_t buttons = pad.buttons;
	if (pad.left_y < 60) buttons |= Up;
	if (pad.left_y > 196) buttons |= Down;
	if (pad.left_x < 60) buttons |= Left;
	if (pad.left_x > 196) buttons |= Right;
	auto&            state = State();
	std::scoped_lock lock(state.mutex);
	const auto       pressed = buttons & ~state.pad_buttons;
	const auto       now     = Clock::now();
	state.pad_buttons        = buttons;
	if (pressed != 0) {
		state.model.pad   = true;
		state.mouse_shown = false;
		const uint32_t first = pressed & (~pressed + 1u);
		state.pad_repeat     = first;
		state.pad_next       = now + std::chrono::milliseconds(380);
		PadPressed(state, first, false);
	} else if ((buttons & state.pad_repeat) == 0) {
		state.pad_repeat = 0;
	} else if (now >= state.pad_next) {
		state.pad_next = now + std::chrono::milliseconds(85);
		PadPressed(state, state.pad_repeat, true);
	}
}

// ---------------------------------------------------------------------------------------------- hooks in the runtime

// While the menu is open, the runtime handles input as during one of its own dialogs: the game gets a resting
// controller, and the real one comes to PublishPadHook. (Imports of libSceVideoOut.prx.)
using Captures     = bool (*)();
using PublishPad   = void (*)(const HostPad&);
using PublishInput = void (*)(const void*);
Captures     g_captures      = nullptr;
PublishPad   g_publish_pad   = nullptr;
PublishInput g_publish_input = nullptr;

bool CapturesHook() {
	return g_visible.load(std::memory_order_acquire) || g_captures();
}

void PublishPadHook(const HostPad& pad) {
	if (g_visible.load(std::memory_order_acquire)) {
		OnPad(pad);
	} else {
		g_publish_pad(pad);
	}
}

// The controller on its way to the game: L3 held + Options opens the menu.
void PublishInputHook(const void* input) {
	static uint32_t before  = 0;
	uint32_t        buttons = 0;
	std::memcpy(&buttons, input, sizeof(buttons));
	if (!g_visible.load(std::memory_order_acquire) && (buttons & L3) != 0 && (buttons & Options) != 0 && (before & Options) == 0) {
		auto&            state = State();
		std::scoped_lock lock(state.mutex);
		state.model.pad = true;
		Show(state, true);
	}
	before = buttons;
	g_publish_input(input);
}

// Replaces one import of a loaded library and returns the old target.
void* ReplaceImport(HMODULE module, const char* library, const char* name, void* target) {
	auto* const base = reinterpret_cast<uint8_t*>(module);
	const auto& dos  = *reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
	const auto& nt   = *reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos.e_lfanew);
	const auto& data = nt.OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
	if (data.VirtualAddress == 0) return nullptr;
	for (auto* item = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + data.VirtualAddress); item->Name != 0; item++) {
		if (_stricmp(reinterpret_cast<const char*>(base + item->Name), library) != 0) continue;
		const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA64*>(base + (item->OriginalFirstThunk != 0 ? item->OriginalFirstThunk : item->FirstThunk));
		auto*       slots = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + item->FirstThunk);
		for (; names->u1.AddressOfData != 0; names++, slots++) {
			if (IMAGE_SNAP_BY_ORDINAL64(names->u1.Ordinal)) continue;
			const auto& by_name = *reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
			if (std::strcmp(reinterpret_cast<const char*>(by_name.Name), name) != 0) continue;
			DWORD old = 0;
			if (!VirtualProtect(&slots->u1.Function, sizeof(void*), PAGE_READWRITE, &old)) return nullptr;
			void* const before = InterlockedExchangePointer(reinterpret_cast<void**>(&slots->u1.Function), target);
			VirtualProtect(&slots->u1.Function, sizeof(void*), old, &old);
			return before;
		}
	}
	return nullptr;
}

template <typename Function>
bool Hook(Function& original, HMODULE module, const char* library, const char* name, Function hook) {
	// The old target must be known before the first call arrives.
	const HMODULE source = GetModuleHandleA(library);
	original             = source == nullptr ? nullptr : reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(source, name)));
	if (original == nullptr) return false;
	void* const before = ReplaceImport(module, library, name, reinterpret_cast<void*>(hook));
	if (before == nullptr) return false;
	original = reinterpret_cast<Function>(before);
	return true;
}

bool Install() {
	const HMODULE video = GetModuleHandleW(L"libSceVideoOut.prx"), pad = GetModuleHandleW(L"libScePad.prx");
	if (video == nullptr || pad == nullptr) return false;
	const bool input = Hook(g_captures, video, "libSceIme.prx", "12EC9ManV48", &CapturesHook) &&
	                   Hook(g_publish_pad, video, "libSceIme.prx", "8IfJVITm3pU", &PublishPadHook) &&
	                   Hook(g_publish_input, video, "libScePad.prx", "MCBKDgnIVB8", &PublishInputHook);
	if (!input) {
		Note("this runtime is unknown: the menu stays off");
		return false;
	}
	if (!HookGame()) Note("this version of the game is unknown: changes come with the next start");
	return true;
}

// ---------------------------------------------------------------------------------------------- drawing

struct Colour {
	float r, g, b;
};
constexpr Colour Hex(uint32_t value) {
	return {static_cast<float>((value >> 16u) & 255u) / 255.0f, static_cast<float>((value >> 8u) & 255u) / 255.0f, static_cast<float>(value & 255u) / 255.0f};
}
// The colours of the launcher's design "Eclipse": gold and embers on black. Later = a choice for the next start.
constexpr Colour Ground = Hex(0x0a0705), Raised = Hex(0x150e09), Surface = Hex(0x25180e), Border = Hex(0x3b2918), Strong = Hex(0x74522f),
                 White = Hex(0xfaf4ec), Muted = Hex(0xc4b19d), Accent = Hex(0xf59e0b), Bright = Hex(0xfbbf24), Pale = Hex(0xfef3c7),
                 Deep = Hex(0xea580c), OnAccent = Hex(0x1a0d04), Later = Hex(0x7fd3ee), Danger = Hex(0xf0524b);

enum class Align { Left, Center, Right };

template <typename T>
void Release(T*& pointer) {
	if (pointer != nullptr) pointer->Release();
	pointer = nullptr;
}

class Painter {
public:
	bool Begin(int width, int height, float scale) {
		if (!Prepare() || !Resize(width, height)) return false;
		const RECT area {0, 0, width, height};
		if (FAILED(m_target->BindDC(m_dc, &area))) return false;
		m_target->BeginDraw();
		m_target->SetTransform(D2D1::Matrix3x2F::Scale(scale, scale));
		m_target->Clear(D2D1::ColorF(0, 0, 0, 0));
		return true;
	}

	bool End(std::vector<uint32_t>& pixels) {
		const HRESULT result = m_target->EndDraw();
		GdiFlush();
		if (FAILED(result)) {
			Release(m_brush);
			Release(m_target);
			return false;
		}
		static constexpr auto Straight = [] { // 255 / alpha with 16 binary places
			std::array<uint32_t, 256> table {};
			for (uint32_t a = 1; a < 256; a++) table[a] = (255u * 65536u + a / 2) / a;
			return table;
		}();
		const size_t count = static_cast<size_t>(m_width) * static_cast<size_t>(m_height);
		pixels.resize(count);
		for (size_t i = 0; i < count; i++) {
			const uint32_t p = m_bits[i], a = p >> 24u, factor = Straight[a];
			const uint32_t r = std::min(255u, (((p >> 16u) & 255u) * factor + 32768u) >> 16u);
			const uint32_t g = std::min(255u, (((p >> 8u) & 255u) * factor + 32768u) >> 16u);
			const uint32_t b = std::min(255u, ((p & 255u) * factor + 32768u) >> 16u);
			pixels[i]        = r | (g << 8u) | (b << 16u) | (a << 24u);
		}
		return true;
	}

	void Fill(const Box& box, float radius, const Colour& colour, float alpha = 1) {
		m_target->FillRoundedRectangle(D2D1::RoundedRect(Rect(box), radius, radius), Brush(colour, alpha));
	}
	void Stroke(const Box& box, float radius, const Colour& colour, float width = 1, float alpha = 1) {
		const float half = width / 2;
		m_target->DrawRoundedRectangle(D2D1::RoundedRect(D2D1::RectF(box.x + half, box.y + half, box.x + box.w - half, box.y + box.h - half), radius - half, radius - half),
		                               Brush(colour, alpha), width);
	}
	void Line(float x0, float y0, float x1, float y1, const Colour& colour, float width = 1, float alpha = 1) {
		m_target->DrawLine(D2D1::Point2F(x0, y0), D2D1::Point2F(x1, y1), Brush(colour, alpha), width, m_round);
	}
	void Disc(float x, float y, float radius, const Colour& colour, float alpha = 1) {
		m_target->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x, y), radius, radius), Brush(colour, alpha));
	}
	struct Stop {
		float  at;
		Colour colour;
		float  alpha = 1;
	};
	// From left to right.
	void Blend(const Box& box, float radius, std::initializer_list<Stop> stops) {
		ID2D1GradientStopCollection* const collection = Stops(stops);
		ID2D1LinearGradientBrush*          brush      = nullptr;
		if (collection != nullptr && SUCCEEDED(m_target->CreateLinearGradientBrush(D2D1::LinearGradientBrushProperties(D2D1::Point2F(box.x, 0), D2D1::Point2F(box.x + box.w, 0)), collection, &brush))) {
			m_target->FillRoundedRectangle(D2D1::RoundedRect(Rect(box), radius, radius), brush);
		}
		Release(brush);
		if (collection != nullptr) collection->Release();
	}
	// From the middle outwards.
	void Glow(float x, float y, float radius, std::initializer_list<Stop> stops) {
		ID2D1GradientStopCollection* const collection = Stops(stops);
		ID2D1RadialGradientBrush*          brush      = nullptr;
		if (collection != nullptr && SUCCEEDED(m_target->CreateRadialGradientBrush(D2D1::RadialGradientBrushProperties(D2D1::Point2F(x, y), D2D1::Point2F(0, 0), radius, radius), collection, &brush))) {
			m_target->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x, y), radius, radius), brush);
		}
		Release(brush);
		if (collection != nullptr) collection->Release();
	}
	void Clip(const Box& box) { m_target->PushAxisAlignedClip(Rect(box), D2D1_ANTIALIAS_MODE_PER_PRIMITIVE); }
	void Unclip() { m_target->PopAxisAlignedClip(); }

	// Text in the middle of the height of the box; longer text ends with dots.
	void Text(Face face, float size, const Box& box, const std::wstring& text, const Colour& colour, Align align = Align::Left, float alpha = 1, float tracking = 0) {
		IDWriteTextLayout* const layout = Layout(face, size, text, box.w, box.h, false, tracking);
		if (layout == nullptr) return;
		layout->SetTextAlignment(align == Align::Left ? DWRITE_TEXT_ALIGNMENT_LEADING : align == Align::Center ? DWRITE_TEXT_ALIGNMENT_CENTER : DWRITE_TEXT_ALIGNMENT_TRAILING);
		layout->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
		m_target->DrawTextLayout(D2D1::Point2F(box.x, box.y), layout, Brush(colour, alpha), D2D1_DRAW_TEXT_OPTIONS_CLIP);
		layout->Release();
	}
	// Broken into lines from the top of the box; returns the height used.
	float Paragraph(Face face, float size, float line, const Box& box, const std::wstring& text, const Colour& colour, bool draw = true) {
		IDWriteTextLayout* const layout = Layout(face, size, text, box.w, box.h, true);
		if (layout == nullptr) return 0;
		layout->SetLineSpacing(DWRITE_LINE_SPACING_METHOD_UNIFORM, line, line * 0.76f);
		DWRITE_TEXT_METRICS metrics {};
		layout->GetMetrics(&metrics);
		if (draw) m_target->DrawTextLayout(D2D1::Point2F(box.x, box.y), layout, Brush(colour, 1), D2D1_DRAW_TEXT_OPTIONS_CLIP);
		layout->Release();
		return metrics.height;
	}
	float TextWidth(Face face, float size, const std::wstring& text, float tracking = 0) {
		IDWriteTextLayout* const layout = Layout(face, size, text, 4000, 100, false, tracking);
		if (layout == nullptr) return 0;
		DWRITE_TEXT_METRICS metrics {};
		layout->GetMetrics(&metrics);
		layout->Release();
		return metrics.widthIncludingTrailingWhitespace;
	}

private:
	static D2D1_RECT_F Rect(const Box& box) { return D2D1::RectF(box.x, box.y, box.x + box.w, box.y + box.h); }

	ID2D1GradientStopCollection* Stops(std::initializer_list<Stop> stops) {
		std::vector<D2D1_GRADIENT_STOP> list;
		for (const auto& stop: stops) list.push_back({stop.at, D2D1::ColorF(stop.colour.r, stop.colour.g, stop.colour.b, stop.alpha)});
		ID2D1GradientStopCollection* collection = nullptr;
		m_target->CreateGradientStopCollection(list.data(), static_cast<UINT32>(list.size()), D2D1_GAMMA_2_2, D2D1_EXTEND_MODE_CLAMP, &collection);
		return collection;
	}

	ID2D1SolidColorBrush* Brush(const Colour& colour, float alpha) {
		m_brush->SetColor(D2D1::ColorF(colour.r, colour.g, colour.b, alpha));
		return m_brush;
	}

	IDWriteTextLayout* Layout(Face face, float size, const std::wstring& text, float width, float height, bool wrap, float tracking = 0) {
		const auto&        font   = m_fonts[face];
		IDWriteTextFormat* format = nullptr;
		if (FAILED(m_write->CreateTextFormat(font.collection != nullptr ? font.family.c_str() : L"Segoe UI", font.collection, font.weight, DWRITE_FONT_STYLE_NORMAL, font.stretch, size, L"", &format)))
			return nullptr;
		format->SetWordWrapping(wrap ? DWRITE_WORD_WRAPPING_WRAP : DWRITE_WORD_WRAPPING_NO_WRAP);
		IDWriteTextLayout* layout = nullptr;
		if (SUCCEEDED(m_write->CreateTextLayout(text.c_str(), static_cast<UINT32>(text.size()), format, std::max(1.0f, width), std::max(1.0f, height), &layout)) && !wrap) {
			const DWRITE_TRIMMING trimming {DWRITE_TRIMMING_GRANULARITY_CHARACTER, 0, 0};
			IDWriteInlineObject*  dots = nullptr;
			if (SUCCEEDED(m_write->CreateEllipsisTrimmingSign(format, &dots))) {
				layout->SetTrimming(&trimming, dots);
				dots->Release();
			}
			if (IDWriteTextLayout1* spaced = nullptr; tracking != 0 && SUCCEEDED(layout->QueryInterface(__uuidof(IDWriteTextLayout1), reinterpret_cast<void**>(&spaced)))) {
				spaced->SetCharacterSpacing(0, tracking, 0, {0, static_cast<UINT32>(text.size())});
				spaced->Release();
			}
		}
		format->Release();
		return layout;
	}

	bool Prepare() {
		if (m_failed) return false;
		if (m_factory == nullptr && !Load()) {
			m_failed = true;
			Note("the menu cannot be drawn on this system");
			return false;
		}
		if (m_target == nullptr) {
			const auto properties = D2D1::RenderTargetProperties(D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED), 96, 96);
			if (FAILED(m_factory->CreateDCRenderTarget(&properties, &m_target))) return false;
			m_target->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
			if (FAILED(m_target->CreateSolidColorBrush(D2D1::ColorF(1, 1, 1), &m_brush))) {
				Release(m_target);
				return false;
			}
		}
		return true;
	}

	bool Load() {
		const HMODULE draw = LoadLibraryExW(L"d2d1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32), write = LoadLibraryExW(L"dwrite.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		if (draw == nullptr || write == nullptr) return false;
		using CreateDraw  = HRESULT(WINAPI*)(D2D1_FACTORY_TYPE, REFIID, const D2D1_FACTORY_OPTIONS*, void**);
		using CreateWrite = HRESULT(WINAPI*)(DWRITE_FACTORY_TYPE, REFIID, IUnknown**);
		const auto create_draw  = reinterpret_cast<CreateDraw>(reinterpret_cast<void*>(GetProcAddress(draw, "D2D1CreateFactory")));
		const auto create_write = reinterpret_cast<CreateWrite>(reinterpret_cast<void*>(GetProcAddress(write, "DWriteCreateFactory")));
		if (create_draw == nullptr || create_write == nullptr || FAILED(create_draw(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory), nullptr, reinterpret_cast<void**>(&m_factory))) ||
		    FAILED(create_write(DWRITE_FACTORY_TYPE_ISOLATED, __uuidof(IDWriteFactory5), reinterpret_cast<IUnknown**>(&m_write))))
			return false;
		const auto round = D2D1::StrokeStyleProperties(D2D1_CAP_STYLE_ROUND, D2D1_CAP_STYLE_ROUND, D2D1_CAP_STYLE_ROUND, D2D1_LINE_JOIN_ROUND);
		(void)m_factory->CreateStrokeStyle(&round, nullptr, 0, &m_round);
		LoadFonts();
		return true;
	}

	struct Font { // one collection per file: Windows sorts families of one collection by its own rules
		IDWriteFontCollection1* collection = nullptr;
		std::wstring            family;
		DWRITE_FONT_WEIGHT      weight  = DWRITE_FONT_WEIGHT_NORMAL;
		DWRITE_FONT_STRETCH     stretch = DWRITE_FONT_STRETCH_NORMAL;
	};

	// Without them the text appears in Segoe UI.
	void LoadFonts() {
		IDWriteInMemoryFontFileLoader* loader = nullptr;
		if (FAILED(m_write->CreateInMemoryFontFileLoader(&loader)) || FAILED(m_write->RegisterFontFileLoader(loader))) return;
		const std::array<std::pair<const void*, size_t>, FaceCount> files {{{FontRegular, sizeof(FontRegular)}, {FontSemiBold, sizeof(FontSemiBold)}, {FontHeading, sizeof(FontHeading)}}};
		for (size_t i = 0; i < files.size(); i++) {
			const auto& [bytes, size]                  = files[i];
			IDWriteFontSetBuilder1*  builder    = nullptr;
			IDWriteFontFile*         file       = nullptr;
			IDWriteFontSet*          set        = nullptr;
			IDWriteFontCollection1*  collection = nullptr;
			IDWriteFontFamily*       family     = nullptr;
			IDWriteLocalizedStrings* names      = nullptr;
			IDWriteFont*             font       = nullptr;
			std::array<wchar_t, 64>  name {};
			if (SUCCEEDED(m_write->CreateFontSetBuilder(&builder)) && SUCCEEDED(loader->CreateInMemoryFontFileReference(m_write, bytes, static_cast<UINT32>(size), nullptr, &file)) &&
			    SUCCEEDED(builder->AddFontFile(file)) && SUCCEEDED(builder->CreateFontSet(&set)) && SUCCEEDED(m_write->CreateFontCollectionFromFontSet(set, &collection)) &&
			    SUCCEEDED(static_cast<IDWriteFontCollection*>(collection)->GetFontFamily(0, &family)) && SUCCEEDED(family->GetFamilyNames(&names)) &&
			    SUCCEEDED(names->GetString(0, name.data(), static_cast<UINT32>(name.size()))) && SUCCEEDED(family->GetFont(0, &font))) {
				m_fonts[i] = {collection, name.data(), font->GetWeight(), font->GetStretch()};
				collection = nullptr;
			}
			Release(font);
			Release(names);
			Release(family);
			Release(collection);
			Release(set);
			Release(file);
			Release(builder);
		}
	}

	bool Resize(int width, int height) {
		if (m_bits != nullptr && width == m_width && height == m_height) return true;
		if (m_dc == nullptr) m_dc = CreateCompatibleDC(nullptr);
		BITMAPINFO info {};
		info.bmiHeader = {.biSize = sizeof(BITMAPINFOHEADER), .biWidth = width, .biHeight = -height, .biPlanes = 1, .biBitCount = 32, .biCompression = BI_RGB};
		void*         bits   = nullptr;
		const HBITMAP bitmap = CreateDIBSection(m_dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
		if (bitmap == nullptr) return false;
		SelectObject(m_dc, bitmap);
		if (m_bitmap != nullptr) DeleteObject(m_bitmap);
		m_bitmap = bitmap;
		m_bits   = static_cast<uint32_t*>(bits);
		m_width  = width;
		m_height = height;
		return true;
	}

	bool                   m_failed  = false;
	ID2D1Factory*          m_factory = nullptr;
	IDWriteFactory5*       m_write   = nullptr;
	std::array<Font, FaceCount> m_fonts {};
	ID2D1StrokeStyle*      m_round   = nullptr;
	ID2D1DCRenderTarget*   m_target  = nullptr;
	ID2D1SolidColorBrush*  m_brush   = nullptr;
	HDC                    m_dc      = nullptr;
	HBITMAP                m_bitmap  = nullptr;
	uint32_t*              m_bits    = nullptr;
	int                    m_width = 0, m_height = 0;
};

// Load and memory of the graphics card, from the driver's own library. Unknown on other cards.
struct Card {
	int   load  = -1; // percent
	float used  = 0;  // GiB, all programs
	float total = 0;
};
Card ReadCard() {
	struct Load { unsigned int gpu, memory; };
	struct Memory { unsigned long long total, free, used; };
	using Init    = int (*)();
	using ByIndex = int (*)(unsigned int, void**);
	using GetLoad = int (*)(void*, Load*);
	using GetMem  = int (*)(void*, Memory*);
	static void*   device = nullptr;
	static GetLoad load   = nullptr;
	static GetMem  memory = nullptr;
	static const bool ready = [] {
		const HMODULE nvml = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		if (nvml == nullptr) return false;
		const auto find = [nvml](const char* name) { return reinterpret_cast<void*>(GetProcAddress(nvml, name)); };
		const auto init = reinterpret_cast<Init>(find("nvmlInit_v2"));
		const auto by_index = reinterpret_cast<ByIndex>(find("nvmlDeviceGetHandleByIndex_v2"));
		load   = reinterpret_cast<GetLoad>(find("nvmlDeviceGetUtilizationRates"));
		memory = reinterpret_cast<GetMem>(find("nvmlDeviceGetMemoryInfo"));
		return init != nullptr && by_index != nullptr && load != nullptr && memory != nullptr && init() == 0 && by_index(0, &device) == 0;
	}();
	Card card;
	if (!ready) return card;
	Load   now {};
	Memory space {};
	if (load(device, &now) == 0) card.load = static_cast<int>(now.gpu);
	if (memory(device, &space) == 0) {
		card.used  = static_cast<float>(space.used) / 1073741824.0f;
		card.total = static_cast<float>(space.total) / 1073741824.0f;
	}
	return card;
}

std::wstring Number(float value, int digits, wchar_t point) {
	wchar_t text[32];
	swprintf(text, 32, L"%.*f", digits, static_cast<double>(value));
	std::wstring result = text;
	std::ranges::replace(result, L'.', point);
	return result;
}

class Picture {
public:
	Picture(Painter& paint, const Model& model, const Live& live, const Card& card): p(paint), m(model), live(live), card(card), point(T("point", L",")[0]) {}

	std::array<Box, 8> tab_boxes {};

	void All() {
		p.Fill({0, 0, Width, Height}, 12, Ground, 0.97f);
		p.Clip({0, 0, Width, 3});
		p.Blend({0, 0, Width, 24}, 12, {{0, Deep}, {0.5f, Bright}, {1, Deep}});
		p.Unclip();
		Head();
		Status();
		List();
		Cards();
		Foot();
		p.Stroke({0, 0, Width, Height}, 12, Strong, 1, 0.85f);
	}

private:
	const std::wstring& T(const char* key, const wchar_t* fallback) {
		if (const auto found = m.texts.find(key); found != m.texts.end()) return found->second;
		return m_fallback[key] = fallback;
	}

	void Head() {
		Eclipse(41, 29.5f);
		const std::wstring& name = T("name", L"SAROS");
		p.Text(Heading, 18, {64, 14, 160, 30}, name, White, Align::Left, 1, 3.4f);
		float x = 64 + p.TextWidth(Heading, 18, name, 3.4f) + 10;
		p.Line(x, 20, x, 39, Strong, 1, 0.8f);
		x += 12;
		for (size_t i = 0; i < m.tabs.size(); i++) {
			const float width = p.TextWidth(Heading, 15, m.tabs[i].title);
			const Box   box {x, 14, width + 24, 30};
			const bool  here = static_cast<int>(i) == m.tab;
			if (here) p.Blend(box, 7, {{0, Bright}, {1, Hex(0xf97316)}});
			p.Text(Heading, 15, {box.x + 12, box.y - 0.5f, width + 6, box.h}, m.tabs[i].title, here ? OnAccent : Muted);
			tab_boxes[i] = box;
			x += width + 24 + 5;
		}
		const float right = 1034;
		const float cap   = Cap(right, 29, m.pad ? T("pad_close", L"Kreis") : L"Esc", true);
		p.Text(Regular, 14.5f, {cap - 150, 14, 142, 30}, T("close", L"Schließen"), Muted, Align::Right);
		p.Line(26, HeadHeight, right, HeadHeight, Border);
	}

	// The sun behind the moon, with the bright point on its edge.
	void Eclipse(float x, float y) {
		p.Glow(x, y, 19, {{0, Accent, 0.9f}, {0.50f, Accent, 0.9f}, {0.66f, Deep, 0.34f}, {1, Deep, 0}});
		p.Disc(x, y, 9.9f, Pale);
		p.Disc(x - 0.5f, y + 0.5f, 9.3f, Hex(0x050302));
		const float gx = x + 9.4f * 0.652f, gy = y - 9.4f * 0.758f; // at -0.86 rad, as in the launcher's picture
		p.Glow(gx, gy, 7, {{0, Pale, 1}, {0.22f, Pale, 0.9f}, {0.5f, Bright, 0.3f}, {1, Accent, 0}});
	}

	// A key; x is its right or left edge. Returns the other edge.
	float Cap(float x, float middle, const std::wstring& text, bool from_right) {
		const float width = std::max(22.0f, p.TextWidth(SemiBold, 12, text) + 13);
		const Box   box {from_right ? x - width : x, middle - 10, width, 20};
		p.Stroke(box, 4.5f, Strong, 1.1f);
		p.Text(SemiBold, 12, {box.x, box.y - 0.5f, box.w, box.h}, text, White, Align::Center);
		return from_right ? box.x : box.x + box.w;
	}
	float ArrowCap(float x, float middle, int direction) { // 0 up, 1 down, 2 left, 3 right
		const Box box {x, middle - 10, 22, 20};
		p.Stroke(box, 4.5f, Strong, 1.1f);
		const float cx = box.x + 11, cy = middle;
		const float dx = direction == 2 ? -1.0f : direction == 3 ? 1.0f : 0.0f, dy = direction == 0 ? -1.0f : direction == 1 ? 1.0f : 0.0f;
		p.Line(cx - dx * 4.5f, cy - dy * 4.5f, cx + dx * 4.5f, cy + dy * 4.5f, White, 1.4f);
		p.Line(cx + dx * 4.5f, cy + dy * 4.5f, cx + dx * 1.2f + dy * 3.2f, cy + dy * 1.2f + dx * 3.2f, White, 1.4f);
		p.Line(cx + dx * 4.5f, cy + dy * 4.5f, cx + dx * 1.2f - dy * 3.2f, cy + dy * 1.2f - dx * 3.2f, White, 1.4f);
		return box.x + box.w;
	}

	void Status() {
		int later = 0;
		for (const auto& option: m.options) later += option.Changed() && !option.Now() ? 1 : 0;
		std::wstring title, text;
		Colour       colour = White;
		if (later != 0) {
			title  = later == 1 ? T("later_one", L"Eine Änderung wartet auf den nächsten Start") : std::to_wstring(later) + L" " + T("later_many", L"Änderungen warten auf den nächsten Start");
			text   = T("later_hint", L"Der Launcher übernimmt sie von selbst.");
			colour = Later;
		} else if (card.load >= 93) {
			title = T("limit_gpu", L"Die Grafikkarte ist das Limit");
			text  = std::to_wstring(card.load) + L" % " + T("limit_gpu_hint", L"ausgelastet. Render-Auflösung und Schatten bringen am meisten.");
		} else if (card.load >= 0) {
			title = T("limit_cpu", L"Die Grafikkarte hat noch Luft");
			text  = std::to_wstring(card.load) + L" % " + T("limit_cpu_hint", L"ausgelastet. Gerade bremst der Prozessor oder das FPS-Limit.");
		} else {
			title = T("title", L"Einstellungen");
			text  = T("title_hint", L"Die meisten Änderungen gelten sofort.");
		}
		p.Text(Heading, 17, {26, 64, 700, 25}, title, colour);
		p.Text(Regular, 14, {26, 86, 700, 22}, text, Muted);
		if (live.fps > 0) {
			const float unit = p.TextWidth(SemiBold, 14, L"FPS");
			p.Text(SemiBold, 14, {1034 - unit - 2, 77, unit + 4, 28}, L"FPS", Muted);
			p.Text(Heading, 32, {800, 64, 1034 - unit - 9 - 800, 44}, std::to_wstring(static_cast<int>(live.fps + 0.5f)), White, Align::Right);
		}
		p.Line(26, StatusEnd, 1034, StatusEnd, Border);
	}

	void Arrow(float x, float y, float direction, bool active) {
		const Colour& colour = active ? White : Strong;
		p.Line(x - direction * 2.2f, y - 4.4f, x + direction * 2.2f, y, colour, 1.7f, active ? 0.92f : 0.6f);
		p.Line(x - direction * 2.2f, y + 4.4f, x + direction * 2.2f, y, colour, 1.7f, active ? 0.92f : 0.6f);
	}

	void List() {
		const auto& tab = m.tabs[static_cast<size_t>(m.tab)];
		p.Clip({0, ListTop, 720, ListBottom - ListTop});
		for (size_t i = 0; i < tab.rows.size(); i++) {
			const auto& row = tab.rows[i];
			const float y   = ListTop + row.y - tab.scroll;
			if (y + row.height < ListTop || y > ListBottom) continue;
			if (row.option < 0) {
				p.Text(SemiBold, 14.5f, {26, y + row.height - 31, 600, 26}, row.title, White);
				continue;
			}
			const auto& option   = m.options[static_cast<size_t>(row.option)];
			const bool  selected = static_cast<int>(i) == tab.selected;
			if (selected) {
				p.Fill({ListLeft, y, ListRight - ListLeft, row.height}, 8, Surface);
				p.Fill({ListLeft + 2, y + 8, 3, row.height - 16}, 1.5f, Accent);
			}
			const float used = p.TextWidth(Regular, 15, option.label);
			p.Text(Regular, 15, {26, y, 430, row.height}, option.label, White);
			if (option.Changed()) p.Disc(26 + std::min(used, 420.0f) + 12, y + row.height / 2 + 1, 3.4f, option.Now() ? Accent : Later);
			if (option.key) {
				KeyBox(StepperBox(y), option, row.option == m.capture);
			} else if (option.toggle) {
				Toggle(ToggleBox(y), option.current == 1);
			} else {
				Stepper(StepperBox(y), option, selected);
			}
		}
		p.Unclip();
		const float view = ListBottom - ListTop;
		if (tab.content > view) {
			const float size = std::max(40.0f, view * view / tab.content);
			p.Fill({712, ListTop + (view - size) * tab.scroll / (tab.content - view), 4, size}, 2, Strong);
		}
	}

	void Toggle(const Box& box, bool on) {
		if (on) {
			p.Blend(box, 13, {{0, Hex(0xf97316)}, {1, Bright}});
		} else {
			p.Fill(box, 13, Surface);
			p.Stroke(box, 13, Strong, 1.2f);
		}
		p.Disc(on ? box.x + box.w - 13 : box.x + 13, box.y + 13, 9.6f, on ? OnAccent : White);
	}

	void Stepper(const Box& box, const Option& option, bool selected) {
		const int count = static_cast<int>(option.choices.size());
		p.Fill(box, 6, selected ? Ground : Surface);
		Arrow(box.x + 17, box.y + 17, -1, option.current > 0);
		Arrow(box.x + box.w - 17, box.y + 17, 1, option.current + 1 < count);
		p.Text(SemiBold, 14.5f, {box.x + 30, box.y + 2, box.w - 60, 22}, option.choices[static_cast<size_t>(option.current)].label, White, Align::Center);
		const float width = DotWidth(count);
		float       x     = box.x + box.w / 2 - (width + 3) * static_cast<float>(count) / 2 + 1.5f;
		for (int i = 0; i < count; i++, x += width + 3) {
			p.Fill({x, box.y + 26, width, 3}, 1.5f, i == option.current ? Accent : Strong);
		}
	}

	// The names of the bound keys as the launcher shows them.
	std::wstring KeyLabel(const std::string& keys) {
		std::wstring text;
		for (const auto part: Split(keys, '|')) {
			if (part.empty()) continue;
			std::string id = "k:" + std::string(part);
			for (size_t i = 2; i < id.size(); i++) id[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(id[i])));
			if (!text.empty()) text += L", ";
			if (const auto found = m.texts.find(id); found != m.texts.end()) {
				text += found->second;
			} else {
				const auto colon = part.find(':');
				text += Wide(colon == std::string_view::npos ? part : part.substr(colon + 1));
			}
		}
		return text.empty() ? std::wstring(L"–") : text;
	}

	void KeyBox(const Box& box, const Option& option, bool waiting) {
		p.Fill(box, 6, waiting ? Ground : Surface);
		if (waiting) p.Stroke(box, 6, Accent, 1.4f);
		p.Text(SemiBold, 14.5f, {box.x + 10, box.y + 2, box.w - 20, box.h - 4}, waiting ? T("press_key", L"Jetzt drücken …") : KeyLabel(option.keys), waiting ? Accent : White, Align::Center);
	}

	// Other actions that use one of the same keys.
	std::wstring AlsoOn(const Option& option) {
		std::wstring names;
		for (const auto& other: m.options) {
			if (!other.key || &other == &option) continue;
			bool shared = false;
			for (const auto part: Split(option.keys, '|')) {
				for (const auto one: Split(other.keys, '|')) shared = shared || (!part.empty() && SameName(part, one));
			}
			if (shared) names += (names.empty() ? L"" : L", ") + other.label;
		}
		return names;
	}

	// The card of a key option.
	void KeyCard(float y, const Option& option) {
		const std::wstring also  = AlsoOn(option);
		const bool         moved = option.Changed();
		const float        title = p.Paragraph(Heading, 17, 21, {756, 0, 260, 200}, option.label, White, false);
		const float        facts = 54.0f + (also.empty() ? 0.0f : 23.0f) + (moved ? 24.0f : 0.0f);
		const float        room  = FootTop - 12 - y;
		const float        hint  = std::min(p.Paragraph(Regular, 13.5f, 19, {756, 0, 260, 600}, option.hint, Muted, false), std::max(19.0f, room - title - facts - 34));
		Plate({738, y, 296, 16 + title + 6 + hint + facts});
		p.Paragraph(Heading, 17, 21, {756, y + 14, 260, title + 2}, option.label, White);
		p.Paragraph(Regular, 13.5f, 19, {756, y + 18 + title, 260, std::floor(hint / 19) * 19}, option.hint, Muted);
		float line = y + 24 + title + hint;
		Pair(line, T("applies", L"Gilt"), T("on_close", L"Nach dem Schließen"));
		line += 23;
		Pair(line, T("standard", L"Empfohlen"), KeyLabel(option.keys_standard));
		line += 23;
		if (moved) {
			Pair(line, T("before", L"Beim Start"), KeyLabel(option.keys_start));
			line += 23;
		}
		if (!also.empty()) Pair(line, T("also_on", L"Auch bei"), also, Later);
	}

	void Plate(const Box& box) {
		p.Fill(box, 9, Raised);
		p.Clip({box.x, box.y, box.w, 2});
		p.Blend({box.x, box.y, box.w, 20}, 9, {{0, Bright}, {1, Deep}});
		p.Unclip();
		p.Stroke(box, 9, Strong, 1, 0.9f);
	}
	void Pair(float y, const std::wstring& name, const std::wstring& value, const Colour& colour = White) {
		p.Text(Regular, 14, {756, y, 120, 22}, name, Muted);
		p.Text(SemiBold, 14, {836, y, 180, 22}, value, colour, Align::Right);
	}

	void Cards() {
		float y = 128;
		if (card.total > 0) {
			Plate({738, y, 296, 68});
			p.Text(SemiBold, 14.5f, {756, y + 12, 160, 22}, T("memory", L"Grafikspeicher"), White);
			p.Text(SemiBold, 14.5f, {860, y + 12, 156, 22}, Number(card.used, 1, point) + L" / " + Number(card.total, 1, point) + L" GB", White, Align::Right);
			const Box   track {756, y + 43, 260, 7};
			const float share = std::clamp(card.used / card.total, 0.0f, 1.0f);
			p.Fill(track, 3.5f, Strong, 0.75f);
			p.Fill({track.x, track.y, std::max(7.0f, track.w * share), track.h}, 3.5f, share > 0.95f ? Danger : share > 0.88f ? Deep : Accent);
			y += 78;
		}
		if (live.fps > 0) {
			const float height = live.real > 0 ? 88 : 64;
			Plate({738, y, 296, height});
			float line = y + 9;
			if (live.real > 0) {
				Pair(line, T("fps_real", L"Echte Bilder"), std::to_wstring(static_cast<int>(live.real + 0.5f)) + L" FPS");
				line += 23;
			}
			Pair(line, T("fps_low", L"Langsamste 1 %"), std::to_wstring(static_cast<int>(live.low + 0.5f)) + L" FPS");
			line += 23;
			Pair(line, T("fps_time", L"Bildzeit"), Number(1000.0f / live.fps, 1, point) + L" ms");
			y += height + 10;
		}
		const auto& tab = m.tabs[static_cast<size_t>(m.tab)];
		if (tab.selected < 0) return;
		const auto& option = m.options[static_cast<size_t>(tab.rows[static_cast<size_t>(tab.selected)].option)];
		if (option.key) {
			KeyCard(y, option);
			return;
		}
		const float title  = p.Paragraph(Heading, 17, 21, {756, 0, 260, 200}, option.label, White, false);
		const float room   = FootTop - 12 - y;
		const bool  moved  = option.Changed();
		const float facts  = moved ? 78.0f : 54.0f;
		const float hint   = option.hint.empty() ? 0 : std::min(p.Paragraph(Regular, 13.5f, 19, {756, 0, 260, 600}, option.hint, Muted, false), std::max(19.0f, room - title - facts - 34));
		Plate({738, y, 296, 16 + title + 6 + hint + facts});
		p.Paragraph(Heading, 17, 21, {756, y + 14, 260, title + 2}, option.label, White);
		if (hint > 0) p.Paragraph(Regular, 13.5f, 19, {756, y + 18 + title, 260, std::floor(hint / 19) * 19}, option.hint, Muted);
		float line = y + 24 + title + hint;
		Pair(line, T("applies", L"Gilt"), option.Now() ? T("now", L"Sofort") : T("restart", L"Ab dem nächsten Start"), option.Now() ? White : Later);
		line += 23;
		if (option.standard >= 0) Pair(line, T("standard", L"Empfohlen"), option.choices[static_cast<size_t>(option.standard)].label);
		line += 23;
		if (moved) Pair(line, T("before", L"Beim Start"), option.choices[static_cast<size_t>(option.start)].label);
	}

	void Foot() {
		p.Clip({0, FootTop, Width, Height - FootTop});
		p.Fill({0, FootTop - 40, Width, Height - FootTop + 40}, 12, Raised);
		p.Unclip();
		p.Line(1, FootTop, Width - 1, FootTop, Border);
		p.Text(SemiBold, 14, {26, FootTop + 1, 330, 50}, T("brand", L"SAROS Launcher"), Accent);
		const float middle = FootTop + 26;
		float       x      = 1034;
		const auto  hint   = [&](const std::wstring& text) {
            const float width = p.TextWidth(Regular, 14, text);
            p.Text(Regular, 14, {x - width - 1, middle - 13, width + 4, 26}, text, Muted);
            x -= width + 7;
		};
		if (m.capture >= 0) {
			hint(T("cancel", L"Abbrechen"));
			x = Cap(x, middle, m.pad ? T("pad_close", L"Kreis") : std::wstring(L"Esc"), true) - 16;
			hint(T("press_key", L"Jetzt drücken …"));
			return;
		}
		if (m.pad) {
			hint(T("close", L"Schließen"));
			x = Cap(x, middle, T("pad_close", L"Kreis"), true) - 16;
			hint(T("reset", L"Empfehlung"));
			x = Cap(x, middle, T("pad_reset", L"Viereck"), true) - 16;
			hint(T("next_tab", L"Reiter"));
			x = Cap(x, middle, L"R1", true) - 4;
			x = Cap(x, middle, L"L1", true) - 16;
			hint(T("choose", L"Wählen"));
			(void)Cap(x, middle, T("pad_cross", L"Steuerkreuz"), true);
			return;
		}
		hint(T("close", L"Schließen"));
		x = Cap(x, middle, L"F10", true) - 16;
		hint(T("reset", L"Empfehlung"));
		x = Cap(x, middle, T("key_delete", L"Entf"), true) - 16;
		hint(T("next_tab", L"Reiter"));
		x = Cap(x, middle, L"Tab", true) - 16;
		hint(T("change", L"Ändern"));
		(void)ArrowCap(x - 22, middle, 3);
		(void)ArrowCap(x - 48, middle, 2);
		x -= 64;
		hint(T("move", L"Bewegen"));
		(void)ArrowCap(x - 22, middle, 1);
		(void)ArrowCap(x - 48, middle, 0);
	}

	Painter&     p;
	const Model& m;
	const Live&  live;
	const Card&  card;
	std::unordered_map<std::string, std::wstring> m_fallback; // before point: T() fills it
	wchar_t      point;
};

}

void Tick() noexcept {
	static int step = 0; // 0 = the file, 1 = the hooks, 2 = done or off
	static int wait = 0;
	if (step == 2 || wait++ % 30 != 0) return;
	auto& state = State();
	if (step == 0) {
		step            = 2;
		const auto file = Environment(L"SAROS_MENU_FILE");
		if (file.empty()) return;
		Model model;
		if (!Parse(ReadFile(file), model)) {
			Note("the launcher's menu file cannot be read: F10 stays off");
			return;
		}
		std::scoped_lock lock(state.mutex);
		state.model       = std::move(model);
		state.wanted      = Wanted(state.model);
		state.result_file = Environment(L"SAROS_MENU_RESULT");
		state.input_file  = Environment(L"SAROS_MENU_INPUT");
		step              = 1;
	}
	if (GetModuleHandleW(L"libSceVideoOut.prx") == nullptr || GetModuleHandleW(L"libScePad.prx") == nullptr) return;
	step = 2;
	if (!Install()) return;
	g_ready.store(true, std::memory_order_release);
	std::fprintf(stderr, "[menu] ready: F10, on a controller L3 + Options (%zu settings)\n", state.model.options.size());
	std::fflush(stderr);
}

void OnMessage(tagMSG& message) noexcept {
	if (!g_ready.load(std::memory_order_acquire)) return;
	const bool down = message.message == WM_KEYDOWN || message.message == WM_SYSKEYDOWN;
	if (!(down && message.wParam == VK_F10) && !g_visible.load(std::memory_order_acquire)) return;
	auto&            state = State();
	std::scoped_lock lock(state.mutex);
	if (down && message.wParam == VK_F10) {
		if ((message.lParam & (1 << 30)) == 0) {
			state.model.pad = false;
			Show(state, !g_visible.load());
		}
		message.message = WM_NULL;
		return;
	}
	const bool       raw = Clock::now() - state.last_raw < std::chrono::seconds(2);
	const auto       drop = [&] { message.message = WM_NULL; };
	if (state.model.capture >= 0 && Captured(state, message, raw)) {
		drop();
		return;
	}
	switch (message.message) {
		case WM_INPUT: RawMouse(state, reinterpret_cast<HRAWINPUT>(message.lParam)); break; // the runtime ignores it meanwhile
		case WM_KEYDOWN:
			if (message.wParam >= VK_F1 && message.wParam <= VK_F24) break; // F6: the frame rate display
			if (Key(state, message.wParam, (message.lParam & (1 << 30)) != 0)) drop();
			break;
		case WM_SYSKEYDOWN: // Alt + F4 and Alt + Enter stay with the window
			if (message.wParam != VK_F4 && message.wParam != VK_RETURN) drop();
			break;
		case WM_CHAR:
		case WM_SYSCHAR:
		case WM_XBUTTONDOWN: drop(); break;
		case WM_MOUSEWHEEL:
			if (!raw) MouseWheel(state, GET_WHEEL_DELTA_WPARAM(message.wParam));
			drop();
			break;
		case WM_MOUSEMOVE:
			if (!raw) {
				RECT client {};
				GetClientRect(message.hwnd, &client);
				if (client.right > 0 && client.bottom > 0) {
					state.mouse_x = static_cast<float>(static_cast<short>(LOWORD(message.lParam))) * static_cast<float>(state.output_width) / static_cast<float>(client.right);
					state.mouse_y = static_cast<float>(static_cast<short>(HIWORD(message.lParam))) * static_cast<float>(state.output_height) / static_cast<float>(client.bottom);
					CURSORINFO cursor {.cbSize = sizeof(cursor)};
					state.system_pointer = GetCursorInfo(&cursor) && (cursor.flags & CURSOR_SHOWING) != 0;
					MouseMoved(state);
				}
			}
			break;
		case WM_LBUTTONDOWN:
		case WM_LBUTTONDBLCLK:
			if (!raw) MouseClick(state);
			drop();
			break;
		case WM_RBUTTONDOWN:
			if (!raw) Show(state, false);
			drop();
			break;
		default: break;
	}
}

bool Visible() noexcept {
	return g_visible.load(std::memory_order_acquire);
}

uint64_t Revision() noexcept {
	return g_revision.load(std::memory_order_acquire);
}

int FpsLimit() noexcept {
	return g_fps_limit.load(std::memory_order_relaxed);
}

int FrameGeneration() noexcept {
	return g_frame_generation.load(std::memory_order_relaxed);
}

int TakeFpsDisplay() noexcept {
	return g_fps_display.exchange(-1);
}

int TakeShaderNote() noexcept {
	return g_shader_note.exchange(-1);
}

int NeuralMode() noexcept {
	return g_neural_mode.load(std::memory_order_relaxed);
}

int NeuralStrength() noexcept {
	return g_neural_percent.load(std::memory_order_relaxed);
}

bool Pointer(int& x, int& y) noexcept {
	auto&            state = State();
	std::scoped_lock lock(state.mutex);
	x = static_cast<int>(state.mouse_x);
	y = static_cast<int>(state.mouse_y);
	return g_visible.load(std::memory_order_relaxed) && state.mouse_shown && !state.system_pointer;
}

bool Draw(int output_width, int output_height, const Live& live, int& width, int& height, std::vector<uint32_t>& pixels) {
	auto& state = State();
	Model model;
	float scale = 1;
	{
		std::scoped_lock lock(state.mutex);
		if (state.model.tabs.empty() || output_width < 320 || output_height < 200) return false;
		if (DWORD owner = 0; state.model.capture >= 0 && (GetWindowThreadProcessId(GetForegroundWindow(), &owner) == 0 || owner != GetCurrentProcessId())) {
			state.model.capture = -1;
			Changed();
		}
		// 1.25 at 1440 lines; never larger than the picture
		scale  = std::min({static_cast<float>(output_height) / 1152.0f, static_cast<float>(output_width) * 0.96f / Width, static_cast<float>(output_height) * 0.96f / Height});
		width  = static_cast<int>(std::ceil(Width * scale));
		height = static_cast<int>(std::ceil(Height * scale));
		if (state.output_width != output_width || state.output_height != output_height) {
			state.mouse_x = static_cast<float>(output_width) / 2;
			state.mouse_y = static_cast<float>(output_height) / 2;
		}
		state.output_width  = output_width;
		state.output_height = output_height;
		state.scale         = scale;
		state.left          = static_cast<float>((output_width - width) / 2);
		state.top           = static_cast<float>((output_height - height) / 2);
		model               = state.model;
	}
	static Card              card;
	static Clock::time_point card_read {};
	if (Clock::now() - card_read > std::chrono::milliseconds(700)) {
		card      = ReadCard();
		card_read = Clock::now();
	}
	static auto* painter = new Painter;
	if (!painter->Begin(width, height, scale)) return false;
	Picture picture(*painter, model, live, card);
	picture.All();
	if (!painter->End(pixels)) return false;
	std::scoped_lock lock(state.mutex);
	state.tab_boxes = picture.tab_boxes;
	return true;
}

}
#endif
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
