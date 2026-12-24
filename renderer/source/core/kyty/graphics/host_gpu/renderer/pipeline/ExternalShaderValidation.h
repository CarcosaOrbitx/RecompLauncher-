#pragma once
#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <cstdint>

namespace ExternalShaderValidation {
namespace fs = std::filesystem;

inline int Run(const fs::path& program, const std::wstring& options, const fs::path& input) {
    if (!program.is_absolute()) return -1;
    std::wstring line = L"\"" + program.wstring() + L"\" " + options + L" \"" + input.wstring() + L"\"";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &child)) return -2;
    CloseHandle(child.hThread);
    DWORD code = 0;
    const bool ok = WaitForSingleObject(child.hProcess, INFINITE) == WAIT_OBJECT_0 &&
                    GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hProcess);
    return ok ? static_cast<int>(code) : -3;
}

inline int Validate(std::span<const uint32_t> words, bool maintenance8) {
    fs::path tool;
    if (const auto* custom = _wgetenv(L"KYTY_SPIRV_VAL")) tool = custom;
    else if (const auto* sdk = _wgetenv(L"VULKAN_SDK")) tool = fs::path(sdk) / L"Bin" / L"spirv-val.exe";
    if (!tool.is_absolute()) {
        std::fputs("Shader validation requires KYTY_SPIRV_VAL or VULKAN_SDK with an absolute path.\n", stderr);
        return -4;
    }
    std::error_code ec;
    const auto temp = fs::temp_directory_path(ec);
    if (ec) return -5;
    static std::atomic<uint64_t> count{0};
    fs::path dir;
    for (unsigned attempt = 0; attempt != 32; ++attempt) {
        dir = temp / (L"kyty-validate-" + std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(count.fetch_add(1, std::memory_order_relaxed)));
        if (fs::create_directory(dir, ec)) break;
        if (ec || attempt == 31) return -6;
    }
    const auto input = dir / L"module.spv";
    int status = -7;
    {
        std::ofstream stream(input, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size_bytes()));
        stream.close();
        if (stream) {
            status = Run(tool, maintenance8 ? L"--target-env vulkan1.3 --allow-offset-texture-operand" : L"--target-env vulkan1.3", input);
            const auto dis = tool.parent_path() / L"spirv-dis.exe";
            if (status > 0 && fs::is_regular_file(dis, ec)) Run(dis, L"--no-header --comment", input);
        }
    }
    fs::remove(input, ec);
    fs::remove(dir, ec);
    return status;
}
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
