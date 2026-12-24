#include "graphics/host_gpu/renderer/upscaler/dlss.h"

#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/shaderBindings.h"

#include <SDL3/SDL_loadso.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#endif

namespace Libs::Graphics::Dlss {
namespace {

using Result = int;

constexpr int         SDK_VERSION    = 0x15;
constexpr int         ENGINE_CUSTOM  = 0;
constexpr int         SUPER_SAMPLING = 1;
constexpr const char* PROJECT_ID     = "a10e2777-9818-4681-b625-25d71ae45d72";

constexpr int DLAA = 5;

constexpr int IS_HDR         = 1 << 0;
constexpr int MV_LOW_RES     = 1 << 1;
constexpr int DEPTH_INVERTED = 1 << 3;
constexpr int AUTO_EXPOSURE  = 1 << 6;

struct FeatureCommonInfo {
	const wchar_t* const* paths;
	uint32_t              path_count;
	void*                 internal;
	void*                 log_callback;
	int32_t               log_level;
	uint8_t               log_callback_only;
};
static_assert(sizeof(FeatureCommonInfo) == 40);
static_assert(sizeof(Resource) == 56);

struct Api {
	Result (*required_extensions)(uint32_t*, const char***, uint32_t*, const char***);
	Result (*init)(const char*, int, const char*, const wchar_t*, VkInstance, VkPhysicalDevice,
	               VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, int,
	               const FeatureCommonInfo*);
	Result (*shutdown)(VkDevice, int*);
	Result (*capabilities)(Parameter**);
	Result (*allocate)(Parameter**);
	Result (*destroy)(Parameter*);
	Result (*create)(VkDevice, VkCommandBuffer, int, Parameter*, Feature**);
	Result (*release)(Feature*);
	Result (*evaluate)(VkCommandBuffer, const Feature*, Parameter*, void*);
};

SDL_SharedObject* g_module = nullptr;
Api               g_api {};
VkDevice          g_device       = nullptr;
Parameter*        g_capabilities = nullptr;
Parameter*        g_parameters   = nullptr;
bool              g_upscaling    = false; // PSSR upscaling is wanted
bool              g_neural       = false; // neural rendering is wanted
Parameter*        g_neural_parameters = nullptr;
std::vector<const char*> g_device_added; // device extensions asked for on NGX's behalf

constexpr int NEURAL_RENDERING = 18;

bool Succeeded(Result result) {
	return (static_cast<uint32_t>(result) & 0xfff00000u) != 0xbad00000u;
}

std::filesystem::path NeuralFolder() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const wchar_t* folder = _wgetenv(L"SAROS_DLSS5_DIR");
	return folder == nullptr ? std::filesystem::path {} : std::filesystem::path {folder};
#else
	return {};
#endif
}

// The NGX core and the model are built with Microsoft's compiler, which orders overloaded virtual functions the other way
// round than this build. Neural rendering therefore calls the parameter object by slot number (Set(void*) = 0, Set(int) = 3,
// Set(unsigned) = 4, Set(float) = 6, Get(float*) = 14) and checks that order once with a value there and back.
void** Slots(Parameter* parameters) {
	return *reinterpret_cast<void***>(parameters);
}
void SetPointer(Parameter* p, const char* name, void* value) {
	reinterpret_cast<void (*)(Parameter*, const char*, void*)>(Slots(p)[0])(p, name, value);
}
void SetInt(Parameter* p, const char* name, int value) {
	reinterpret_cast<void (*)(Parameter*, const char*, int)>(Slots(p)[3])(p, name, value);
}
void SetUint(Parameter* p, const char* name, unsigned value) {
	reinterpret_cast<void (*)(Parameter*, const char*, unsigned)>(Slots(p)[4])(p, name, value);
}
void SetFloat(Parameter* p, const char* name, float value) {
	reinterpret_cast<void (*)(Parameter*, const char*, float)>(Slots(p)[6])(p, name, value);
}
bool OrderChecks(Parameter* p) {
	float back = 0.0f;
	SetFloat(p, "Saros.Probe", 0.625f);
	const auto result = reinterpret_cast<Result (*)(const Parameter*, const char*, float*)>(Slots(p)[14])(p, "Saros.Probe", &back);
	return Succeeded(result) && back == 0.625f;
}

// Asked for by the model at creation: rendering is not upscaled.
Result ScalingRatio(Parameter* parameters) {
	SetFloat(parameters, "DLSSNR.ScalingRatio", 1.0f);
	return 1;
}

void Warn(std::string_view text) {
	Log::WriteToConsoleAndLog(fmt::format("WARNING: DLSS: {}; PSSR scales linearly.\n", text));
}

void OpenCore() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	wchar_t folder[MAX_PATH];
	DWORD   size = sizeof(folder);
	if (RegGetValueW(HKEY_LOCAL_MACHINE,
	                 L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore",
	                 L"NGXPath", RRF_RT_REG_SZ, nullptr, folder, &size) == ERROR_SUCCESS) {
		g_module = SDL_LoadObject(
		    Common::PathToString(std::filesystem::path(folder) / L"_nvngx.dll").c_str());
	}
#else
	g_module = SDL_LoadObject("libnvidia-ngx.so.1");
#endif
}

void CloseCore() {
	SDL_UnloadObject(g_module);
	g_module = nullptr;
}

template <typename Function>
bool Bind(Function& function, const char* name) {
	function = reinterpret_cast<Function>(SDL_LoadFunction(g_module, name));
	return function != nullptr;
}

}

bool Accepts(const Pssr::Request& request) {
	ShaderTextureResource depth {}, motion {};
	std::copy_n(request.depth, 8, depth.fields);
	std::copy_n(request.motion, 8, motion.fields);
	return (request.flags & Pssr::kSpatialOnly) == 0 && !depth.IsNull() && !motion.IsNull();
}

bool Takes(const Creation& creation, const Pssr::Request& request, const Inputs& inputs) {
	return creation.output_width == inputs.output.width &&
	       creation.output_height == inputs.output.height &&
	       creation.flags == (request.flags & FIXED_FLAGS) && request.width >= creation.min_width &&
	       request.width <= creation.max_width && request.height >= creation.min_height &&
	       request.height <= creation.max_height;
}

std::optional<Creation> Choose(Parameter& capabilities, const Pssr::Request& request,
                               const Inputs& inputs) {
	void* callback = nullptr;
	if (!Succeeded(capabilities.Get("DLSSOptimalSettingsCallback", &callback)) ||
	    callback == nullptr) {
		return std::nullopt;
	}
	const auto settings = reinterpret_cast<Result (*)(Parameter*)>(callback);
	const auto read     = [&](const char* name, uint32_t& value) {
		uint32_t found = 0;
		if (Succeeded(capabilities.Get(name, &found)) && found != 0) {
			value = found;
		}
	};
	std::optional<Creation> best;
	uint32_t                best_distance = 0;
	const uint32_t          flags         = request.flags & FIXED_FLAGS;
	for (int mode = 0; mode <= DLAA; ++mode) {
		capabilities.Set("Width", inputs.output.width);
		capabilities.Set("Height", inputs.output.height);
		capabilities.Set("PerfQualityValue", mode);
		capabilities.Set("RTXValue", 0);
		uint32_t optimal_width  = 0;
		uint32_t optimal_height = 0;
		if (!Succeeded(settings(&capabilities))) {
			continue;
		}
		read("OutWidth", optimal_width);
		read("OutHeight", optimal_height);
		if (optimal_width == 0 || optimal_height == 0) {
			continue;
		}
		Creation creation {
		    inputs.output.width, inputs.output.height, flags,         mode,
		    optimal_width,       optimal_height,       optimal_width, optimal_height};
		if (mode == DLAA) {
			creation.min_width = creation.max_width = inputs.output.width;
			creation.min_height = creation.max_height = inputs.output.height;
		} else {
			read("DLSS.Get.Dynamic.Min.Render.Width", creation.min_width);
			read("DLSS.Get.Dynamic.Min.Render.Height", creation.min_height);
			read("DLSS.Get.Dynamic.Max.Render.Width", creation.max_width);
			read("DLSS.Get.Dynamic.Max.Render.Height", creation.max_height);
		}
		const auto distance =
		    std::max(optimal_width, request.width) - std::min(optimal_width, request.width);
		if (Takes(creation, request, inputs) && (!best || distance < best_distance)) {
			best          = creation;
			best_distance = distance;
		}
	}
	return best;
}

void SetCreation(Parameter& parameters, const Creation& creation, uint32_t preset) {
	int flags = IS_HDR | MV_LOW_RES;
	if ((creation.flags & Pssr::kReverseDepth) != 0) {
		flags |= DEPTH_INVERTED;
	}
	if ((creation.flags & Pssr::kAutoExposure) != 0) {
		flags |= AUTO_EXPOSURE;
	}
	parameters.Set("CreationNodeMask", 1u);
	parameters.Set("VisibilityNodeMask", 1u);
	parameters.Set("Width", creation.max_width);
	parameters.Set("Height", creation.max_height);
	parameters.Set("OutWidth", creation.output_width);
	parameters.Set("OutHeight", creation.output_height);
	parameters.Set("PerfQualityValue", creation.mode);
	parameters.Set("DLSS.Feature.Create.Flags", flags);
	for (const char* hint:
	     {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality",
	      "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
	      "DLSS.Hint.Render.Preset.UltraPerformance", "DLSS.Hint.Render.Preset.UltraQuality"}) {
		parameters.Set(hint, preset);
	}
}

void SetEvaluation(Parameter& parameters, const Pssr::Request& request, Inputs& inputs,
                   bool reset) {
	parameters.Set("Color", static_cast<void*>(&inputs.color));
	parameters.Set("Depth", static_cast<void*>(&inputs.depth));
	parameters.Set("MotionVectors", static_cast<void*>(&inputs.motion));
	parameters.Set("ExposureTexture", static_cast<void*>(inputs.exposure));
	parameters.Set("Output", static_cast<void*>(&inputs.output));
	parameters.Set("Jitter.Offset.X", request.jitter[0]);
	parameters.Set("Jitter.Offset.Y", request.jitter[1]);
	parameters.Set("MV.Scale.X", request.motion_scale[0]);
	parameters.Set("MV.Scale.Y", request.motion_scale[1]);
	parameters.Set("DLSS.Pre.Exposure", request.pre_exposure);
	parameters.Set("Reset", reset ? 1 : 0);
	parameters.Set("DLSS.Render.Subrect.Dimensions.Width", request.width);
	parameters.Set("DLSS.Render.Subrect.Dimensions.Height", request.height);
	parameters.Set("DLSS.Input.Color.Subrect.Base.X", request.x);
	parameters.Set("DLSS.Input.Color.Subrect.Base.Y", request.y);
	parameters.Set("DLSS.Input.Depth.Subrect.Base.X", request.x);
	parameters.Set("DLSS.Input.Depth.Subrect.Base.Y", request.y);
	parameters.Set("DLSS.Input.MV.Subrect.Base.X", request.x);
	parameters.Set("DLSS.Input.MV.Subrect.Base.Y", request.y);
}

void Load() {
	g_upscaling = Config::Ps5ProEnabled() && Config::GetPssrUpscaler() == Config::PssrUpscaler::DLSS;
	if (g_upscaling && Config::GetDlssFolder().empty()) {
		Warn("no model folder is set");
		g_upscaling = false;
	}
	std::error_code missing;
	const auto      neural = NeuralFolder();
	g_neural = !neural.empty() && std::filesystem::is_regular_file(neural / "nvngx_dlssnr.dll", missing);
	if (!neural.empty() && !g_neural) {
		Log::WriteToConsoleAndLog("[dlss5] no nvngx_dlssnr.dll in SAROS_DLSS5_DIR; neural rendering stays off\n");
	}
	if (!g_upscaling && !g_neural) {
		return;
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// NGX brings CUDA interop along. In this process CUDA cannot start (cuInit returns 2, out of memory: the game holds its
	// address space), and when the driver finds that out while it creates the device, the creation fails. Finding it out
	// before makes the first creation succeed. Neural rendering works without CUDA.
	if (g_neural) {
		if (auto* const cuda = SDL_LoadObject("nvcuda.dll"); cuda != nullptr) {
			using Start = int(__stdcall*)(unsigned);
			if (const auto start = reinterpret_cast<Start>(SDL_LoadFunction(cuda, "cuInit")); start != nullptr) {
				Log::WriteToConsoleAndLog(fmt::format("[dlss5] CUDA start: {}\n", start(0)));
			}
		}
	}
#endif
	OpenCore();
	if (g_module == nullptr) {
		Warn("the NVIDIA driver has no NGX library");
		return;
	}
	if (!Bind(g_api.required_extensions, "NVSDK_NGX_VULKAN_RequiredExtensions") ||
	    !Bind(g_api.init, "NVSDK_NGX_VULKAN_Init_ProjectID_Ext") ||
	    !Bind(g_api.shutdown, "NVSDK_NGX_VULKAN_Shutdown1") ||
	    !Bind(g_api.capabilities, "NVSDK_NGX_VULKAN_GetCapabilityParameters") ||
	    !Bind(g_api.allocate, "NVSDK_NGX_VULKAN_AllocateParameters") ||
	    !Bind(g_api.destroy, "NVSDK_NGX_VULKAN_DestroyParameters") ||
	    !Bind(g_api.create, "NVSDK_NGX_VULKAN_CreateFeature1") ||
	    !Bind(g_api.release, "NVSDK_NGX_VULKAN_ReleaseFeature") ||
	    !Bind(g_api.evaluate, "NVSDK_NGX_VULKAN_EvaluateFeature")) {
		Warn("the NVIDIA driver's NGX library lacks an entry point");
		CloseCore();
	}
}

void AppendExtensions(std::vector<const char*>&                   out,
                      const std::vector<vk::ExtensionProperties>& available, bool device) {
	std::array<uint32_t, 2>     counts {};
	std::array<const char**, 2> names {};
	if (g_module == nullptr ||
	    !Succeeded(g_api.required_extensions(&counts[0], &names[0], &counts[1], &names[1]))) {
		return;
	}
	const auto add = [&](const char* name) {
		// Some NGX versions list the old EXT form of buffer device address. It must not be enabled together with the
		// Vulkan 1.2 feature, which the renderer always turns on.
		if (device && std::string_view(name) == "VK_EXT_buffer_device_address") {
			return;
		}
		const auto same = [&](std::string_view other) { return other == name; };
		if (std::ranges::any_of(available, same,
		                        [](const auto& properties) {
			                        return std::string_view(properties.extensionName.data());
		                        }) &&
		    std::ranges::none_of(out, same)) {
			out.push_back(name);
			if (device) g_device_added.push_back(name);
		}
	};
	for (const char* name: std::span(names[device], counts[device])) {
		add(name);
	}
	if (g_neural && device) { // what the driver asks for feature 18
		for (const char* name: {"VK_NVX_binary_import", "VK_NVX_image_view_handle", "VK_KHR_buffer_device_address",
		                        "VK_KHR_push_descriptor"}) {
			add(name);
		}
	}
}

bool AddedDeviceExtensions() {
	return !g_device_added.empty();
}

bool DropNeural(std::vector<const char*>& out) {
	if (!g_neural) {
		return false;
	}
	std::erase_if(out, [](const char* name) {
		return std::ranges::any_of(g_device_added, [name](const char* added) { return std::string_view(added) == name; });
	});
	g_device_added.clear();
	g_neural    = false;
	g_upscaling = false;
	CloseCore();
	Log::WriteToConsoleAndLog("[dlss5] the graphics card refused the extensions; neural rendering stays off\n");
	return true;
}

void Init(const GraphicContext& graphics, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
          PFN_vkGetDeviceProcAddr get_device_proc_addr) {
	if (g_module == nullptr) {
		return;
	}
	// The folders NGX searches for the models, and one it may write its logs and caches into.
	static std::vector<std::wstring>   folders;
	static std::vector<const wchar_t*> paths;
	folders.clear();
	paths.clear();
	if (g_upscaling) {
		folders.push_back(Config::GetDlssFolder().wstring());
	}
	if (g_neural) {
		folders.push_back(NeuralFolder().wstring());
	}
	for (const auto& folder: folders) {
		paths.push_back(folder.c_str());
	}
	static FeatureCommonInfo info {};
	info = {.paths = paths.data(), .path_count = static_cast<uint32_t>(paths.size())};
	std::error_code              ignored;
	static std::wstring          data;
	const std::filesystem::path  writable = std::filesystem::temp_directory_path(ignored) / "saros_ngx";
	std::filesystem::create_directories(writable, ignored);
	data = g_upscaling ? folders.front() : writable.wstring();
	if (const auto result = g_api.init(
	        PROJECT_ID, ENGINE_CUSTOM, "1.0", data.c_str(), static_cast<VkInstance>(graphics.instance),
	        static_cast<VkPhysicalDevice>(graphics.physical_device),
	        static_cast<VkDevice>(graphics.device), get_instance_proc_addr, get_device_proc_addr,
	        SDK_VERSION, &info);
	    !Succeeded(result)) {
		Warn(fmt::format("NGX did not start (0x{:08x})", static_cast<uint32_t>(result)));
		CloseCore();
		g_neural = false;
		return;
	}
	g_device = static_cast<VkDevice>(graphics.device);
	if (g_neural) {
		if (!Succeeded(g_api.allocate(&g_neural_parameters)) || !OrderChecks(g_neural_parameters)) {
			Log::WriteToConsoleAndLog("[dlss5] the NGX parameter object does not answer as expected; neural rendering stays off\n");
			g_neural = false;
		} else {
			Log::WriteToConsoleAndLog(fmt::format("[dlss5] neural rendering ready, model in {}\n",
			                                      Common::PathToString(NeuralFolder())));
		}
	}
	if (!g_upscaling) {
		if (!g_neural) {
			Shutdown();
		}
		return;
	}
	const auto folder    = Common::PathToString(Config::GetDlssFolder());
	int        available = 0;
	int        status    = 0;
	if (!Succeeded(g_api.capabilities(&g_capabilities)) ||
	    !Succeeded(g_capabilities->Get("SuperSampling.Available", &available)) || available == 0) {
		if (g_capabilities != nullptr) {
			(void)g_capabilities->Get("SuperSampling.FeatureInitResult", &status);
			g_api.destroy(g_capabilities);
			g_capabilities = nullptr;
		}
		Warn(fmt::format("super resolution is unavailable (0x{:08x}); check the model in {}",
		                 static_cast<uint32_t>(status), folder));
		if (!g_neural) {
			Shutdown();
		}
		return;
	}
	if (!Succeeded(g_api.allocate(&g_parameters))) {
		Warn("NGX parameters could not be allocated");
		Shutdown();
		return;
	}
	Log::WriteToConsoleAndLog(fmt::format("DLSS: upscaling PSSR with the model in {}\n", folder));
}

void Shutdown() {
	if (g_parameters != nullptr) {
		g_api.destroy(g_parameters);
		g_parameters = nullptr;
	}
	if (g_capabilities != nullptr) {
		g_api.destroy(g_capabilities);
		g_capabilities = nullptr;
	}
	if (g_neural_parameters != nullptr) {
		g_api.destroy(g_neural_parameters);
		g_neural_parameters = nullptr;
	}
	g_neural = false;
	if (g_device != nullptr) {
		int in_use = 0;
		g_api.shutdown(g_device, &in_use);
		g_device = nullptr;
	}
	CloseCore();
}

bool NrReady() {
	return g_neural && g_device != nullptr && g_neural_parameters != nullptr;
}

Feature* NrCreate(vk::CommandBuffer command, uint32_t width, uint32_t height) {
	if (!NrReady()) {
		return nullptr;
	}
	auto* const p = g_neural_parameters;
	for (const char* name: {"DLSSNR.Width", "DLSSNR.InputWidth", "DLSSNR.OutputWidth", "DLSSNR.Output.Width", "Width"}) {
		SetUint(p, name, width);
	}
	for (const char* name: {"DLSSNR.Height", "DLSSNR.InputHeight", "DLSSNR.OutputHeight", "DLSSNR.Output.Height", "Height"}) {
		SetUint(p, name, height);
	}
	SetUint(p, "DLSSNR.Upscaling", 0);
	SetFloat(p, "DLSSNR.Scale", 1.0f);
	SetFloat(p, "DLSSNR.ScalingRatio", 1.0f);
	SetPointer(p, "DLSSNRComputeScalingRatioCallback", reinterpret_cast<void*>(&ScalingRatio));
	SetInt(p, "DLSSNR.Hint.Render.Preset", 0);
	SetInt(p, "PerfQualityValue", 1);
	SetUint(p, "CreationNodeMask", 1);
	SetUint(p, "VisibilityNodeMask", 1);
	Feature* feature = nullptr;
	if (const auto result = g_api.create(g_device, static_cast<VkCommandBuffer>(command), NEURAL_RENDERING, p, &feature);
	    !Succeeded(result)) {
		Log::WriteToConsoleAndLog(fmt::format("[dlss5] creating {}x{} failed (0x{:08x})\n", width, height,
		                                      static_cast<uint32_t>(result)));
		return nullptr;
	}
	return feature;
}

bool NrEvaluate(vk::CommandBuffer command, const Feature* feature, Resource& color, Resource& output, Resource& motion,
                Resource& depth, float strength, bool reset) {
	auto* const p = g_neural_parameters;
	const std::pair<const char*, Resource*> images[] {
	    {"DLSSNR.Color", &color}, {"DLSSNR.Output", &output}, {"DLSSNR.MVec", &motion}, {"DLSSNR.Depth", &depth}};
	for (const auto& [name, image]: images) {
		SetPointer(p, name, image);
		const std::string prefix = name;
		SetUint(p, (prefix + "SubrectBaseX").c_str(), 0);
		SetUint(p, (prefix + "SubrectBaseY").c_str(), 0);
		SetUint(p, (prefix + "SubrectWidth").c_str(), image->width);
		SetUint(p, (prefix + "SubrectHeight").c_str(), image->height);
	}
	// No motion vectors or depth from the game: zero images, inverted depth as Unreal has it.
	SetFloat(p, "DLSSNR.MVecScaleX", 1.0f);
	SetFloat(p, "DLSSNR.MVecScaleY", 1.0f);
	SetInt(p, "DLSSNR.DepthInverted", 1);
	SetInt(p, "DLSS.Indicator.Invert.X.Axis", 0);
	SetInt(p, "DLSS.Indicator.Invert.Y.Axis", 0);
	SetInt(p, "DLSSNR.Enabled", 1);
	SetInt(p, "DLSSNR.Reset", reset ? 1 : 0);
	SetInt(p, "DLSSNR.Style", 0);
	SetFloat(p, "DLSSNR.Intensity", strength);
	SetFloat(p, "DLSSNR.LocalToneStrength", 1.0f);
	SetFloat(p, "DLSSNR.LocalStructureStrength", 1.0f);
	SetFloat(p, "DLSSNR.SkinStructureStrength", -1.0f);
	SetInt(p, "DLSSNR.UseAutoMask", 0);
	SetInt(p, "DLSSNR.UICorrection", 0);
	if (const auto result = g_api.evaluate(static_cast<VkCommandBuffer>(command), feature, p, nullptr);
	    !Succeeded(result)) {
		static bool said = false;
		if (!said) {
			said = true;
			Log::WriteToConsoleAndLog(fmt::format("[dlss5] computing failed (0x{:08x})\n", static_cast<uint32_t>(result)));
		}
		return false;
	}
	return true;
}

void NrRelease(Feature* feature) {
	if (feature != nullptr && g_device != nullptr) {
		g_api.release(feature);
	}
}

Parameter* Capabilities() {
	return g_capabilities;
}

Feature* CreateFeature(vk::CommandBuffer command, const Creation& creation) {
	SetCreation(*g_parameters, creation, Config::GetDlssPreset());
	Feature* feature = nullptr;
	if (const auto result = g_api.create(g_device, static_cast<VkCommandBuffer>(command),
	                                     SUPER_SAMPLING, g_parameters, &feature);
	    !Succeeded(result)) {
		Warn(fmt::format("creating a {}x{} to {}x{} feature failed (0x{:08x})", creation.max_width,
		                 creation.max_height, creation.output_width, creation.output_height,
		                 static_cast<uint32_t>(result)));
		return nullptr;
	}
	return feature;
}

bool Evaluate(vk::CommandBuffer command, const Feature* feature, const Pssr::Request& request,
              Inputs& inputs, bool reset) {
	SetEvaluation(*g_parameters, request, inputs, reset);
	if (const auto result =
	        g_api.evaluate(static_cast<VkCommandBuffer>(command), feature, g_parameters, nullptr);
	    !Succeeded(result)) {
		Warn(fmt::format("evaluation failed (0x{:08x})", static_cast<uint32_t>(result)));
		return false;
	}
	return true;
}

void ReleaseFeature(Feature* feature) {
	g_api.release(feature);
}

}
// Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
