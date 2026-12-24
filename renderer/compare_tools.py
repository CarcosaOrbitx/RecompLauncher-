"""Compile each renderer helper with a second standalone glslang and check its bytes."""
import argparse, hashlib, json, os, subprocess
from pathlib import Path
from check import windows_args

ap=argparse.ArgumentParser()
ap.add_argument('work',type=Path)
ap.add_argument('--glslang',required=True,type=Path)
ap.add_argument('--tool-bin',required=True,type=Path)
a=ap.parse_args()
w=a.work.resolve(); b=w/'build'; tmp=w/'tool-comparison'; tmp.mkdir(exist_ok=True)
cache=(b/'CMakeCache.txt').read_text().splitlines()
def setting(key):return next(l.partition('=')[2] for l in cache if l.startswith(key+':'))
ninja=setting('CMAKE_MAKE_PROGRAM')
cmds=subprocess.check_output([ninja,'-C',str(b),'-t','commands','kyty_gpu_dll_bundle']).decode().splitlines()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
refs={}; mismatches=[]
env=dict(os.environ, PATH=str(a.tool_bin.resolve())+os.pathsep+os.environ['PATH'])
for cmd in cmds:
    if ' -V --target-env vulkan1.3 -Os ' not in cmd:continue
    part=next(section for section in cmd.split('&&') if ' -V --target-env vulkan1.3 -Os ' in section)
    argv=windows_args(part.strip()); argv[0]=str(a.glslang.resolve())
    i=argv.index('-o')+1; original=Path(argv[i]);k=original.relative_to(b/'generated').as_posix()
    out=tmp/k;out.parent.mkdir(parents=True,exist_ok=True);argv[i]=str(out)
    subprocess.run(argv,env=env,cwd=b,check=True,stdout=subprocess.DEVNULL)
    equal=out.read_bytes()==original.read_bytes();refs[k]=dict(original=sha(original),standalone=sha(out),equal=equal)
    if not equal:mismatches.append(k)
assert len(refs)==33
receipt=dict(release_build_tool_sha256=sha(Path(setting('KYTY_GLSLANG'))),independent_tool_sha256=sha(a.glslang),programs_compared=len(refs),programs_equal=len(refs)-len(mismatches),different=mismatches,helpers=refs)
(w/'evidence/external-tools.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(f"{len(refs)-len(mismatches)}/{len(refs)} byte-identical host shaders",mismatches)

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
