#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/host_gpu/renderer/pipeline/ExternalShaderValidation.h"
#include "common/emulatorConfig.h"
#include <array>
#include <cstdio>

int main() {
    using namespace Libs::Graphics;
    namespace Recompiler = ShaderRecompiler;
    Config::Initialize();
    const std::array<uint32_t, 1> stop{0xbf810000u}; // Synthetic GCN s_endpgm.
    std::vector<uint32_t> first;
    for (const bool wide : {false, true}) {
        ShaderComputeInputInfo compute{};
        const uint32_t x = wide ? 8u : 1u;
        compute.threads_num[0] = x;
        compute.threads_num[1] = compute.threads_num[2] = 1;
        Recompiler::CompileOptions options{};
        options.dump_ir = false;
        options.input_info.compute = &compute;
        auto ir = Recompiler::TranslateProgram(stop, options);
        auto result = Recompiler::CompileProgram(std::move(ir), options, {});
        const auto& binary = result.spirv;
        if (binary.size() < 6 || binary[0] != 0x07230203u) return 1;
        bool local = false, entry = false, ret = false;
        for (size_t i = 5; i < binary.size();) {
            const auto count = binary[i] >> 16;
            const auto op = binary[i] & 65535u;
            if (!count || count > binary.size() - i) return 2;
            if (op == 15 && count >= 4 && binary[i+1] == 5) entry = true;
            if (op == 16 && count == 6 && binary[i+2] == 17 && binary[i+3] == x && binary[i+4] == 1 && binary[i+5] == 1) local = true;
            if (op == 253 && count == 1) ret = true;
            i += count;
        }
        if (!entry || !local || !ret || ExternalShaderValidation::Validate(binary, wide) != 0) return 3;
        if (!wide) first = binary;
        else if (first == binary) return 4;
        const auto name = wide ? "synthetic-eight.spv" : "synthetic-one.spv";
        auto* f = std::fopen(name, "wb");
        if (!f || std::fwrite(binary.data(), sizeof(uint32_t), binary.size(), f) != binary.size() || std::fclose(f)) return 5;
        std::printf("GCN to SPIR-V: GLCompute LocalSize %u,1,1; %zu words; standalone validator passed.\n", x, binary.size());
    }
    auto broken = first;
    broken[0] = 0;
    if (ExternalShaderValidation::Validate(broken, false) <= 0) return 6;
    if (GetModuleHandleW(L"vulkan-1.dll")) return 7;
    std::puts("Malformed module rejected; Vulkan loader absent.");
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
