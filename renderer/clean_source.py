"""Remove exact-code substitutions while retaining ordinary translation/dispatch."""
from pathlib import Path
import hashlib
import json
import sys

root = Path(sys.argv[1]).resolve()
changes = {}
def edit(path, transform):
    file = root / path
    old = file.read_bytes()
    new = transform(old.decode("utf-8").replace("\r\n","\n")).encode("utf-8")
    assert new != old, path
    file.write_bytes(new)
    changes[path] = [hashlib.sha256(x).hexdigest() for x in (old,new)]
def cut(s, first, after, insert=""):
    assert s.count(first) == 1 and s.count(after) == 1, (first, after)
    a,b = s.index(first),s.index(after)
    assert a<b
    return s[:a] + insert + s[b:]
def remove_file(path):
    f = root / path
    changes[path] = [hashlib.sha256(f.read_bytes()).hexdigest(), None]
    f.unlink()
g="core/kyty/graphics/"
def live_module(s):
    s=cut(s,'#include "../../../shader/',"VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE","#include <array>\n\n")
    return cut(s,"\tstatic const auto selected =", "\tvk::ShaderModuleCreateInfo create_info")
edit(g+"host_gpu/vulkanCommon.cpp",live_module)
def psr(s):
    s=cut(s, "std::atomic<bool>       g_unknown_build_logged", "constexpr std::array NewerOpcodes")
    s=cut(s, "constexpr uint32_t Base515Revision", "Generation LibraryGeneration()", "}\n\n")
    s=cut(s, "static bool AcceptedRevision(", "Shader IdentifyShader(uint64_t", "CodeMatch IdentifyCode(std::span<const uint32_t>) {\n\treturn {};\n}\n\n")
    s=s.replace("RegisteredName(code_address);","ShaderRegisteredName(code_address);")
    s=s.replace("return LibraryNamed() ? Shader::None : IdentifyShaderCode(code_address);","return Shader::None;")
    s=s.replace("return IdentifyBase515(code_address, name);", "return Shader::Other;")
    s=s.replace("Base515 (its BLAS refits are replaced)", "Base515 (its shaders are emulated)")
    return s
edit(g+"guest_gpu/psrShaders.cpp",psr)
remove_file(g+"guest_gpu/psrShaderCodes.inc")
def fills_exact(s):
    s=cut(s,"UniformFillPlan RecognizePatternFill(", "void TrackResources(", "}\n\n")
    begin=s.index("\tprogram.uniform_fill = RecognizePatternFill(")
    assert s[begin:].rstrip().endswith("}\n\n}") and "RecognizeReplicateFill" in s[begin:]
    return s[:begin]+"\tprogram.uniform_fill = {};\n}\n\n}\n"
edit(g+"shader/recompiler/ir/passes/ResourceTracking.cpp",fills_exact)
def entry(s):
    a=s.index("constexpr uint64_t EntryTemplateHash")
    s=s[:a]+s[s.index("\n",a)+1:]
    a=s.index("bool MatchEntryWalk(");b=s.index("\n}\n",a)+3
    assert "EntryTemplateHash" in s[a:b]
    return s[:a]+"bool MatchEntryWalk(Program&, const NativeTraversalOptions&, PacketWalk&) {\n\treturn false;\n}\n"+s[b:]
edit(g+"shader/recompiler/ir/passes/RayQueryTraversal.cpp",entry)
def timer(s):
    s=cut(s,"// Private diagnostic", "inline vk::QueryPool BeginSarosDispatchSample")
    return s.replace("code != SarosTargetCode && code != extra","(extra == 0 || code != extra)")
edit(g+"host_gpu/renderer/SarosDispatchTimer.h",timer)
pgo="core/kyty/pgo/kyty_gpu.proftext"
if (root/pgo).exists():
    remove_file(pgo)
(root.parent/"clean-changes.json").write_text(json.dumps(changes,indent=2)+"\n")

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
