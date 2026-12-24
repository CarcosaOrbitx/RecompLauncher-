# Renderer attribution and release inputs

The AnyPS5 integration and this adaptation are distributed under GPL version 2. The original Kyty code carries the InoriRus MIT notice. The upstream alignment code credits Jannik Vogel under CC0, and the source for the fault-buffer processing shader credits the shadPS4 Emulator Project under GPL-2.0-or-later. See the included texts, the individual file headers and the pinned project description. [AnyPS5 license declaration](https://github.com/simnJS/AnyPS5/blob/35419f3c75ae73354fa551f52415cbd07c9c562c/README.md#license)

The two small-vector users use the project's own inline storage. Kyty emits guest SPIR-V. An external glslang executable compiles the renderer's own GLSL during the build. Optional CPU validation opens the user's selected standalone spirv-val executable and passes a SPIR-V file. The final PE imports, linker archives and compilation headers are recorded under `evidence/`.

The Vulkan header package is pinned to `b26454f3ccd67e704117a39295fa13935fd3804c`. This release uses the MIT option for the Vulkan C and C++ interface headers marked Apache-2.0 OR MIT. Both notice texts are supplied. The independent SPIRV-Headers project provides the SPIR-V definitions under the notices in its source. [Vulkan C headers](https://github.com/KhronosGroup/Vulkan-Headers/blob/b26454f3ccd67e704117a39295fa13935fd3804c/include/vulkan/vulkan_core.h)

Source, headers and license texts for fmt, xxHash, Zstandard, ZArchive, Tracy, Vulkan Memory Allocator, stb, magic_enum, xbyak and AMD FidelityFX are provided as applicable. Compiler-runtime and import-library inputs come from LLVM-MinGW UCRT. The LLVM runtimes carry their LLVM exceptions. MinGW-w64 and winpthreads retain their respective terms. Runtime and source notices are included in `licenses/`. Standalone shader tools have their own upstream licensing and execute as separate programs. The binary archive contains only the renderer PE and accompanying text.

This adaptation, packaging and verification used AI assistance. Pinned sources, tests and digests are supplied for independent review.

On November 22, 2026, the Saros-Recomp project revised this source companion. Dated change notices appear at the end of each locally modified or added source file, including changes integrated in the November 21 and 22 source revisions. See source-notices.json for individual paths and dates.
