"""Run CPU-only positive and negative ABI checks and the module forwarding fixture."""
import argparse
import ctypes as ct
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess

def windows_args(command):
    split=ct.windll.shell32.CommandLineToArgvW
    split.argtypes=[wintypes.LPCWSTR,ct.POINTER(ct.c_int)]
    split.restype=ct.POINTER(wintypes.LPWSTR)
    n=ct.c_int()
    buf=split(command,ct.byref(n))
    try:
        return [buf[i] for i in range(n.value)]
    finally:
        ct.windll.kernel32.LocalFree.argtypes=[ct.c_void_p]
        ct.windll.kernel32.LocalFree(buf)
def run(work, original=None):
    work=Path(work).resolve()
    here=Path(__file__).resolve().parent
    out=work/"build"
    src=work/"source"
    row,=[r for r in json.loads((out/"compile_commands.json").read_bytes()) if r["file"].endswith("/vulkanCommon.cpp")]
    argv=windows_args(row["command"])
    compiler=argv[0]
    fixture=work/"checks"
    fixture.mkdir(exist_ok=True)
    env=dict(os.environ,PATH=str(Path(compiler).parent)+os.pathsep+os.environ["PATH"])
    results={}
    def check(name,args,env=env):
        proc=subprocess.run(args,cwd=out,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (fixture/(name+".log")).write_bytes(proc.stdout)
        if proc.returncode:
            raise RuntimeError(name+" failed: "+proc.stdout.decode(errors="replace")[-1800:])
        results[name]=proc.stdout.decode(errors="replace").strip()
    a=fixture/"abi-check.exe"
    check("abi-compile",[compiler,"-std=c++20","-O2","-static","-I"+str(src/"3rdparty/Vulkan-Headers/include"),"-I"+str(src/"core/libs/prx/libSceAgcDriver/KytyShim/include"),str(here/"abi-check.cpp"),"-o",str(a)])
    if original:
        check("abi-reference",[a,Path(original).resolve()])
    check("abi-release",[a,out/"kyty_gpu.prx"])
    o=fixture/"module-check.obj"
    argv[argv.index("-o")+1]=str(o)
    argv[argv.index("-c")+1]=str(here/"module-check.cpp")
    check("module-compile",argv)
    exe=fixture/"module-check.exe"
    fmts=list((out/"3rdparty/fmt").rglob("libfmt.a"))
    assert len(fmts)==1
    check("module-link",[compiler,"-static","-fuse-ld=lld",str(o),row["output"],fmts[0],out/"3rdparty/xxHash/libxxhash.a",
                          out/"3rdparty/zstd/lib/libzstd.a","-o",exe])
    check("module-forward",[exe], dict(env,KYTY_SAROS_LDS_PRIVATE="1",KYTY_BLOCK_BALLOT_MODULE="1"))
    (fixture/"checks.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--reference",type=Path)
    a=parser.parse_args()
    run(a.work,a.reference)

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
# Modified for the SAROS Launcher project (CarcosaOrbitx), December 2026.
