# SAROS Launcher renderer (fi29)

This is the renderer source of the Saros-Recomp project with the changes of the SAROS Launcher project (December 2026).
Open tasks: [`../TODO.md`](../TODO.md). The text below is the original Saros-Recomp build guide; its digests and
`verify_source.py` describe the unchanged Saros-Recomp revision.

---

# Rebuild the Windows x64 Kyty renderer

Extract this archive to a short, writable directory. It contains the complete source inputs for the renderer target and its linked third-party libraries. It requires neither a game installation nor a compiler training or shader cache. Run the commands below in PowerShell.

## Public source revision of November 22, 2026

This companion corresponds to renderer SHA-256 `74e317db63a28e20ad3ed38a03ee510c5f363bba28dc7fd48cca2772f836e0ba`. The source tree is ready to build. Run `verify_source.py` before configuration to check both the source inventory and the dated notices in the actual files.

The 1,022 shipped source inputs were compared with their respective pinned Git blobs, allowing for Git line endings. The earlier local Windows integration accounts for 47 modified files and 14 additions. The source revision also changes the cache-stamp CMake script. Its calculation omits only the dated C++ notice trailer when hashing source text. The other 960 shipped inputs retain their sealed RC02 bytes. The public build and verification helpers carry their own notices.

`source-notices.json` identifies each affected file, its earlier and current hashes, and the dated source revisions. For a separately reconstructed pre-notice RC02 source tree, run `python -B apply_notice_revision.py <source-directory>` from this public kit. The tool verifies the earlier bytes before applying the change. It accepts an already corrected tree. The independent build and binary comparison for this source companion are recorded in `evidence/public-source-build.json`. Earlier evidence files record the original release build.

## Build tools

The recorded Windows build uses Python 3.14.4, CMake 4.3.1, Ninja 1.13.2 and the LLVM-MinGW UCRT 20261104 toolchain, with Clang 23.1.5. Set `LLVM_BIN` to its `bin` directory. Set `TOOLS_BIN` to a directory containing CMake and Ninja. The toolchain ZIP SHA-256 is `552191b5754c49a5a20723276a6fc56541ea1922c4c50b7b669022333fc1b40f`. [Official toolchain](https://github.com/mstorsjo/llvm-mingw/releases/download/20261104/llvm-mingw-20261104-ucrt-x86_64.zip)

The renderer build consumes a standalone glslang program and compiles its own GLSL helper shaders with Vulkan 1.3 and `-Os`. To build the separate Khronos tools, supply the three pinned source trees or fetch them into a new directory. Their source and licensing are independent of the renderer. The initial fetch requires network access. The remaining steps run offline.

```powershell
$env:PATH = "$env:LLVM_BIN;$env:TOOLS_BIN;$env:PATH"
python -B build-tools/fetch.py tool-deps
cmake -S build-tools -B tool-build -G Ninja "-DDEPS=$PWD/tool-deps" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_C_COMPILER=$env:LLVM_BIN/x86_64-w64-mingw32-clang.exe" "-DCMAKE_CXX_COMPILER=$env:LLVM_BIN/x86_64-w64-mingw32-clang++.exe" -DCMAKE_CXX_FLAGS_RELEASE=-O1 -DCMAKE_C_FLAGS_RELEASE=-O1
cmake --build tool-build --target glslang-standalone spirv-val spirv-dis --parallel 4
$glslang = (Get-ChildItem tool-build -Recurse -File -Filter glslang.exe).FullName
$validator = (Get-ChildItem tool-build -Recurse -File -Filter spirv-val.exe).FullName
```

## Build and test the renderer

```powershell
python -B verify_source.py
python -B build.py --work . --llvm-bin "$env:LLVM_BIN" --tools-bin "$env:TOOLS_BIN" --glslang "$glslang" --jobs 4
python -B check.py .
python -B check_shader.py . --validator "$validator"
python -B audit_pe.py build output-audit.json
Get-FileHash -Algorithm SHA256 build/kyty_gpu.prx
```

`build/kyty_gpu.prx` is the drop-in. The normal runtime uses the host, Vulkan and Kyty's live shader generator. The standalone validator is needed only for the generation test or when the user enables shader validation. The test compiles synthetic compute input, checks two different workgroup sizes in the emitted SPIR-V and uses an external validator as an independent reader. It also checks a malformed module. The ABI test runs without loading Vulkan.

## Compare a rebuild with the released PE

The clean build of this annotated source produced `1b29865a4a2488d31c0fafb2f824f2917db410bf9dab9076f1853e10265e90fe` in a different directory. Its only differing fields were displacements in 64 x86-64 instructions. LLVM ThinLTO assigned a different order to three internal thread-local initialization guards. Each instruction still referenced the guard belonging to the same translation unit. The executable headers, all other instruction bytes and all other sections matched. The verification reads the PE without changing it.

To check an ordinary build, run `python -B verify_rebuild.py <released-kyty_gpu.prx> build comparison.json`. An exact digest match uses only Python. For a layout difference, the verifier uses Python Capstone to decode the instructions and checks both linker maps against the reference offsets in the evidence file.

The reference-layout test produced the exact released PE, byte for byte. If you retain the original RC02 build at its original path and the verified public build, run the command below. The original build supplies path spellings and comparison hashes. A Clang virtual filesystem maps the source and generated includes to the public build. The linker uses the fresh public archives and objects. The scratch directory must be new.

```powershell
python -B replay_release_layout.py --work . --reference-work <original-RC02-work-directory> --out <new-scratch-directory>
```

## Provenance and verification

`source-pins.json` identifies the upstream revisions, patch kit, dependency revisions and Vulkan header override. The six patches and the region index header reconstruct the proven upload path and renderer features from the public sources. `prepare.py` and `clean_source.py` describe creation of the RC01 base. `rc02.patch` describes the additional renderer changes relative to that base. The released source tree already contains all changes. Source exclusions omit the historical shader replacement, generated LDS data, exact-code fingerprints and trained profile. Native resolution, quality groups and presentation options remain controlled by the compatible host and the user's game.

`source-files.json` maps shipped source files to their SHA-256. Under `evidence/`, the link inventory identifies the exact source-built and compiler-runtime inputs, the header inventory records the compiler's actual includes, and the PE audit reports embedded modules, imports, exports and private negative-control counts. The registered host helper shaders have source-generated binary matches. The tool comparison records the outcome of compiling their GLSL both ways. PE reproducibility has a byte-identical final-link replay from the recorded object inputs. The source kit supplies the build recipe and reference checks for other environments.

See the two license texts for Kyty, the upstream GPL declaration and the runtime dependency notices in `NOTICES.md` and `licenses/`. This is a renderer component for a user-supplied host and converted game. Gameplay and visual acceptance require testing the exact artifact.
