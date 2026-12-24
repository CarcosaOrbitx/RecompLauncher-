#include "graphics/host_gpu/vulkanCommon.h"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>
namespace Common {
[[noreturn]] void DbgExitHandler(const char*, int, std::string_view) { std::abort(); }
[[noreturn]] void DbgExitIfHandler(const char*,const char*,int) { std::abort(); }
}
static const uint32_t* expected;
static size_t expected_size;
static unsigned events;
static VKAPI_ATTR VkResult VKAPI_CALL observe(VkDevice, const VkShaderModuleCreateInfo* ci,
                                              const VkAllocationCallbacks*, VkShaderModule* out) {
    if (!ci || ci->pCode!=expected || ci->codeSize!=expected_size || ci->sType!=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
        std::abort();
    ++events;
    *out=reinterpret_cast<VkShaderModule>(uintptr_t{1});
    return VK_SUCCESS;
}
int main() {
    if(GetModuleHandleW(L"vulkan-1.dll")) return 1;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateShaderModule=observe;
    for (size_t words : {32u,480914u}) {
        std::vector<uint32_t> sentinel(words,0x21436587u);
        expected=sentinel.data(); expected_size=sentinel.size()*sizeof(uint32_t);
        auto module=Libs::Graphics::CompileSPV(sentinel,vk::Device(reinterpret_cast<VkDevice>(uintptr_t{1})));
        if(!module) return 2;
    }
    if(events!=2 || GetModuleHandleW(L"vulkan-1.dll")) return 3;
    std::puts("Two synthetic spans, including legacy replacement length, reached mocked vkCreateShaderModule with identical pointer and byte length. Vulkan loader absent.");
}

// Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
