"""Compile and run the CPU shader-generation fixture against actual renderer objects."""
import argparse,json,os,subprocess
from pathlib import Path
from check import windows_args
parser=argparse.ArgumentParser()
parser.add_argument("work",type=Path)
parser.add_argument("--validator",type=Path,required=True)
args=parser.parse_args()
work=args.work.resolve(); build=work/"build"; out=work/"checks";out.mkdir(exist_ok=True)
here=Path(__file__).resolve().parent
row,=[r for r in json.loads((build/"compile_commands.json").read_bytes()) if r['file'].endswith('/ShaderRecompiler.cpp')]
cmd=windows_args(row['command']);cmd[cmd.index('-c')+1]=str(here/'shader-fixture.cpp')
obj=out/'shader-fixture.obj';cmd[cmd.index('-o')+1]=str(obj)
env=dict(os.environ,PATH=str(Path(cmd[0]).parent)+os.pathsep+os.environ["PATH"],KYTY_SPIRV_VAL=str(args.validator.resolve()))
def run(name,args,cwd):
    with (out/(name+'.log')).open('wb') as f:subprocess.run(args,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
run('shader-compile',cmd,build)
ninja=next(l.partition('=')[2] for l in (build/'CMakeCache.txt').read_text().splitlines() if l.startswith('CMAKE_MAKE_PROGRAM:'))
line=subprocess.check_output([ninja,'-C',str(build),'-t','commands','kyty_gpu_dll_bundle']).decode().splitlines()[-1]
cmd=windows_args(line.split('&&')[1].strip());cmd=[a for a in cmd if a!='-shared' and not a.lower().endswith('.def') and not a.startswith(('-Wl,--out-implib,','-Wl,-Map='))]
exe=out/'shader-fixture.exe';cmd[cmd.index('-o')+1]=str(exe);cmd.insert(cmd.index('-o'),str(obj))
run('shader-link',cmd,build);run('shader-test',[exe],out)
print((out/'shader-test.log').read_text(errors='replace'))

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
