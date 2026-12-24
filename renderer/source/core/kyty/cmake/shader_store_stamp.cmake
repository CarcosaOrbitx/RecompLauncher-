cmake_minimum_required(VERSION 3.20)

file(STRINGS "${LIST_FILE}" sources ENCODING UTF-8)
list(SORT sources)
set(manifest "kyty-shader-store 1\n")
foreach(source IN LISTS sources)
    if(NOT EXISTS "${source}")
        continue()
    endif()
    file(READ "${source}" text)
    string(REPLACE "\r\n" "\n" text "${text}")
    # Preserve the release cache identity for the dated source notices alone.
    # A change to any other byte still contributes to the cache key.
    string(REGEX REPLACE "\n// Saros-Recomp change notice: Saros-Recomp (added|modified) this file for its Windows renderer[.] Recorded source revision(s)?: (2026-11-21(, 2026-11-22)?|2026-11-22)[.] Public source revision: 2026-11-22[.]\n$" "" text "${text}")
    string(SHA256 digest "${text}")
    file(RELATIVE_PATH relative "${ROOT}" "${source}")
    string(APPEND manifest "${relative} ${digest}\n")
endforeach()
string(SHA256 stamp "${manifest}")
string(SUBSTRING "${stamp}" 0 16 stamp)
# Sources that translate every shader exactly like an earlier release keep the identity of that release, so that nobody has
# to translate all shaders again. 3a2f9b55...: only where compiled pipelines are stored and when they are requested changed.
# 3dc8dd82..., 1884f86f...: the image heap can let go of images and take them back (ImageHeap::Sleep/Wake); no shader changed.
# fccfc2aa...: the shader screen counts progress and asks what is left to compile; no shader changed.
# c274a823...: what was compiled at the start is saved for the next one (pipeline cache on disk); no shader changed.
if(stamp STREQUAL "3a2f9b555c8469ac" OR stamp STREQUAL "3dc8dd828f95a9fc" OR stamp STREQUAL "1884f86fe1e55644" OR stamp STREQUAL "fccfc2aa6eca9323" OR stamp STREQUAL "c274a823c80c6f34")
    set(stamp "9a853d95093f132c")
endif()
if(NOT DEFINED NAME)
    set(NAME KYTY_SHADER_STORE_STAMP)
endif()
set(content "#ifndef ${NAME}\n#define ${NAME} 0x${stamp}ULL\n#endif\n")
set(previous "")
if(EXISTS "${OUTPUT}")
    file(READ "${OUTPUT}" previous)
endif()
if(NOT previous STREQUAL content)
    file(WRITE "${OUTPUT}" "${content}")
endif()

# Saros-Recomp change notice: Saros-Recomp modified this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
# Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
