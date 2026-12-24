"""Replay the three ThinLTO input path spellings using the public source and the original CMake metadata."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys
from check import windows_args

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--work",type=Path,required=True,help="Built, verified public source kit")
parser.add_argument("--reference-work",type=Path,required=True,help="Original RC02 build directory's parent, at its original path")
parser.add_argument("--out",type=Path,required=True,help="Fresh scratch directory for this verification")
args=parser.parse_args()
w=src=args.work.resolve()
prior=args.reference_work.resolve()
side=args.out.resolve()
if not (w/'source-notices.json').is_file() or w==prior:
    raise SystemExit("Expected distinct annotated and original build trees.")
side.mkdir(parents=True,exist_ok=False)
b=w/'build'
roots=[]
for suffix in ['source','build/generated']:
    roots.append({'type':'directory-remap','name':(prior/suffix).as_posix(),'external-contents':(src/suffix).as_posix(),'use-external-name':False})
vfs=side/'public-overlay.json';vfs.write_text(json.dumps({'version':0,'case-sensitive':'false','use-external-names':False,'roots':roots}))
a=json.loads((prior/'build/compile_commands.json').read_bytes());results={}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for filename in ('memoryTracker.cpp','programLock.cpp','pipelineCache.cpp'):
    row=next(x for x in a if Path(x['file']).name==filename)
    argv=windows_args(row['command']);argv[argv.index('-c')+1]=Path(row['file']).as_posix();exe=Path(argv[0]);env=dict(os.environ,PATH=str(exe.parent)+os.pathsep+os.environ['PATH'])
    obj=side/(filename+'.obj');argv[argv.index('-o')+1]=str(obj)
    argv.extend(['-ivfsoverlay',str(vfs)])
    pp=argv.copy();pp[pp.index('-o')+1]=str(side/(filename+'.ii'));pp[pp.index('-c')]='-E';pp.append('-CC')
    with (side/(filename+'.pp.log')).open('wb') as log:subprocess.run(pp,env=env,cwd=prior/'build',check=True,stdout=log,stderr=subprocess.STDOUT)
    inp=(side/(filename+'.ii')).read_bytes()
    if b'Saros-Recomp change notice:' not in inp:
        # This TU and the include closure it uses have no local edits.
        import re
        files=set()
        for bname in re.findall(br'^# [0-9]+ "([^"]+)"',inp,re.M):
            name=Path(bname.decode(errors='replace').replace(chr(92)*2,chr(92)))
            if name.is_relative_to(prior/'source'):files.add(name.relative_to(prior/'source'))
        assert len(files)>1 and Path(row['file']).relative_to(prior/'source') in files,filename
        assert all((src/'source'/f).read_bytes()==(prior/'source'/f).read_bytes() for f in files),filename
    with (side/(filename+'.compile.log')).open('wb') as log:subprocess.run(argv,env=env,cwd=prior/'build',check=True,stdout=log,stderr=subprocess.STDOUT)
    ref=Path(row['output'])
    results[filename]=dict(prior=sha(ref),public=sha(obj),public_notice_occurrences_in_preprocessor=inp.count(b'Saros-Recomp change notice:'),object_same=sha(ref)==sha(obj))
    print(filename,results[filename],flush=True)
(side/'results.json').write_text(json.dumps(results,indent=2)+'\n')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def members(p):
    result=[]
    with p.open('rb') as f:
        assert f.read(8)==b'!<arch>\n'
        longnames=b''
        while hdr:=f.read(60):
            assert len(hdr)==60 and hdr[58:]==b'`\n';size=int(hdr[48:58]);data=f.read(size);assert len(data)==size
            tag=hdr[:16].decode().strip()
            if tag=='//':longnames=data
            elif tag!='/':
                if tag.startswith('/'):
                    start=int(tag[1:]);end=longnames.find(b'/\n',start)
                    if end<0:end=longnames.find(b'\x00',start)
                    assert end>=0;tag=longnames[start:end].decode()
                result.append((tag.rstrip('/'),hashlib.sha256(data).hexdigest()))
            if size&1:assert f.read(1)==b'\n'
    return result
x=json.loads((side/'results.json').read_bytes());assert all(q['object_same'] for q in x.values())
ninja=next(l.split('=',1)[1] for l in (b/'CMakeCache.txt').read_text().splitlines() if l.startswith('CMAKE_MAKE_PROGRAM:'))
cmd=subprocess.check_output([ninja,'-C',str(b),'-t','commands','kyty_gpu_dll_bundle']).decode().splitlines()[-1]
avery=windows_args(cmd.split('&&')[1].strip())
cc=Path(avery[0]);env=dict(os.environ,PATH=str(cc.parent)+os.pathsep+os.environ['PATH'],SOURCE_DATE_EPOCH='1704067200')
ar=side/'libkyty_gpu.a';shutil.copyfile(b/'libkyty_gpu.a',ar)
objects=[side/(k+'.obj') for k in x]
subprocess.run([cc.parent/'llvm-ar.exe','rcsD',ar,*objects],env=env,check=True)
original,current=members(b/'libkyty_gpu.a'),members(ar);assert [p[0] for p in original]==[p[0] for p in current]
by_name=dict(current)
assert all(by_name[p.name]==sha(p) for p in objects)
changes=[l[0] for l,k in zip(original,current) if l!=k]
assert set(changes)<=set(p.name for p in objects)
assert sum(a=='libkyty_gpu.a' for a in avery)==1
avery[avery.index('libkyty_gpu.a')]=str(ar)
avery[avery.index('-o')+1]=str(side/'kyty_gpu.prx')
for i,a in enumerate(avery):
    if a.startswith('-Wl,-Map='):avery[i]='-Wl,-Map='+str(side/'kyty_gpu.map')
    if a.startswith('-Wl,--out-implib,'):avery[i]='-Wl,--out-implib,'+str(side/'import.a')
with (side/'link.log').open('wb') as f:subprocess.run(avery,env=env,cwd=b,check=True,stdout=f,stderr=subprocess.STDOUT)
reference='74e317db63a28e20ad3ed38a03ee510c5f363bba28dc7fd48cca2772f836e0ba'
got=sha(side/'kyty_gpu.prx')
out=dict(reference_sha256=reference,actual_sha256=got,identical=got==reference,archive_members=len(current),recompiled_members=changes,all_other_archive_members_byte_identical=True,objects_from_public_overlay=x,other_inputs='From the fresh public source build and the pinned standard toolchain.')
(side/'exact-result.json').write_text(json.dumps(out,indent=2)+'\n');print(got,'same',got==reference)

if not out["identical"]:
    raise SystemExit("Reference-layout replay differs from the release PE")

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
