"""Configure and build the DLL from the clean source in a new private work directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--work",type=Path,required=True)
ap.add_argument("--llvm-bin",type=Path,required=True)
ap.add_argument("--tools-bin",type=Path,required=True,help="CMake and Ninja directory")
ap.add_argument("--configure-only",action="store_true")
ap.add_argument("--jobs",type=int,default=4)
ap.add_argument("--glslang", required=True, type=Path, help="Standalone build-time GLSL compiler")
args=ap.parse_args()
work=args.work.resolve()
source=work/"source"
out=work/"build"
llvm=args.llvm_bin.resolve()
tools=args.tools_bin.resolve()
env=dict(os.environ,PATH=str(llvm)+os.pathsep+str(tools)+os.pathsep+os.environ["PATH"],SOURCE_DATE_EPOCH="1704067200", PYTHONDONTWRITEBYTECODE="1")
for k in ["CFLAGS","CXXFLAGS","CPPFLAGS","LDFLAGS","LIB","LIBRARY_PATH","CPATH","CPLUS_INCLUDE_PATH","C_INCLUDE_PATH","CMAKE_TOOLCHAIN_FILE","CMAKE_PREFIX_PATH","CMAKE_GENERATOR","CMAKE_CXX_COMPILER_LAUNCHER","CMAKE_C_COMPILER_LAUNCHER"]:
    env.pop(k,None)
if not (work/"clean-changes.json").is_file():
    sys.exit("Run clean_source.py first.")
pathmap=f"-ffile-prefix-map={work.as_posix()}=/renderer "
pathmap+=f"-ffile-prefix-map={llvm.parent.as_posix()}=/llvm-mingw"
cmake=str(tools/"cmake.exe")
def run(argv,log):
    print(log,flush=True)
    with (work/log).open("wb") as f:
        subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
jobs=str(args.jobs)
run([cmake,"-S",str(source/"core/kyty"),"-B",str(out),"-G","Ninja",
     "-DCMAKE_BUILD_TYPE=Release","-DBUILD_TESTING=OFF","-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
     "-DCMAKE_MAKE_PROGRAM="+str(tools/"ninja.exe"),"-DKYTY_GLSLANG="+str(args.glslang.resolve()),
     "-DCMAKE_C_COMPILER="+str(llvm/"x86_64-w64-mingw32-clang.exe"),
     "-DCMAKE_CXX_COMPILER="+str(llvm/"x86_64-w64-mingw32-clang++.exe"),
     "-DCMAKE_C_FLAGS="+pathmap,"-DCMAKE_CXX_FLAGS="+pathmap,
     "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--strip-all,--no-insert-timestamp,--thinlto-jobs="+jobs,
     "-DANYPS5_SOURCE_DIR="+str(source),"-DKYTY_DLL=ON","-DKYTY_DLL_THIN_LTO=ON","-DKYTY_THIN_LTO=OFF",
     "-DKYTY_PGO_GENERATE=OFF","-DKYTY_PGO_PROFILE=","-DKYTY_DLL_PGO=OFF","-DKYTY_DLL_PGO_PROFILE="],"configure.log")
if args.configure_only:
    sys.exit(0)
run([cmake,"--build",str(out),"--target","kyty_gpu_dll_bundle","--parallel",jobs],"build.log")

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
