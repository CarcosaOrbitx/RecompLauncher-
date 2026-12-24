"""Compare a clean rebuild to the release and attribute any differences to map-confirmed TLS guard displacements."""
from bisect import bisect_right
import hashlib, json, re, struct, sys
from pathlib import Path

from audit_pe import Image

def digest(data):return hashlib.sha256(data).hexdigest()
def tls_guards(folder,img):
    base=next(va for name,va,sz,raw in img.sections if name=='.tls')
    pattern=r'^([0-9a-f]+) 00000001\s+1\s+\S+\.a([^ :]+\.obj):\(\.tls\$\$__tls_guard\.llvm\.\d+\)'
    addresses={obj:int(a,16)-base for a,obj in re.findall(pattern,(folder/'kyty_gpu.map').read_text(errors='replace'),re.M)}
    return addresses
def compare(reference,b):
    left,right=Image(reference),Image(b/'kyty_gpu.prx')
    published=json.loads((Path(__file__).resolve().parent/'evidence/normal-public-build-comparison.json').read_bytes())
    if digest(left.data)!=published['reference_sha256']:
        raise ValueError('The reference file must be the sealed RC02 renderer.')
    assert left.sections==right.sections and len(left.data)==len(right.data)
    guards=[published['tls_guard_offsets'][0],tls_guards(b,right)];assert set(guards[0])==set(guards[1]) and len(guards[0])==3
    first,second=left.data,right.data
    summary=dict(reference_sha256=digest(first),rebuild_sha256=digest(second),sizes_equal=True,sections=[],tls_guard_offsets=guards,confirmed_instructions=[])
    for (name,va,sz,raw) in left.sections:
        x,y=first[raw:raw+sz],second[raw:raw+sz]
        summary['sections'].append(dict(name=name,reference_sha256=digest(x),rebuild_sha256=digest(y),different_bytes=sum(m!=n for m,n in zip(x,y))))
    summary['identical']=first==second
    if summary['identical']:return summary
    import capstone
    from capstone.x86_const import X86_OP_MEM
    va,size=left.directories[3];raw=left.pos(va)
    funcs=[(s,e) for s,e,_ in struct.iter_unpack('<III',first[raw:raw+size]) if s]
    funcs.sort();begins=[s for s,e in funcs]
    text=next((v,n,p) for name,v,n,p in left.sections if name=='.text')
    v,textlen,o=text
    offs=[i for i,(m,n) in enumerate(zip(first[o:o+textlen],second[o:o+textlen])) if m!=n]
    fixed=bytearray(second)
    decoder=capstone.Cs(capstone.CS_ARCH_X86,capstone.CS_MODE_64);decoder.detail=True
    inv={val:k for k,val in guards[0].items()}
    if len(inv)!=len(guards[0]):raise ValueError('aliased guard mapping')
    for i in offs:
        if fixed[o+i]==first[o+i]:continue
        rva=v+i;idx=bisect_right(begins,rva)-1;s,e=funcs[idx]
        if not s<=rva<e:raise ValueError(f'No unwind function at {rva:x}')
        off=left.pos(s);inst=next((ins for ins in decoder.disasm(first[off:off+e-s],s) if ins.address<=rva<ins.address+ins.size),None)
        if inst is None:raise ValueError(f'No instruction at {rva:x}')
        ip=left.pos(inst.address);alt=next(decoder.disasm(second[ip:ip+inst.size],inst.address))
        assert inst.id==alt.id and inst.size==alt.size and inst.disp_size==alt.disp_size==4
        assert any(t.type==X86_OP_MEM and t.mem.disp==inst.disp for t in inst.operands)
        assert any(t.type==X86_OP_MEM and t.mem.disp==alt.disp for t in alt.operands)
        key=inv[inst.disp];assert guards[1][key]==alt.disp
        loc=ip+inst.disp_offset
        assert loc<=o+i<loc+4
        fixed[loc:loc+4]=struct.pack('<I',guards[0][key])
        assert fixed[ip:ip+inst.size]==first[ip:ip+inst.size]
        summary['confirmed_instructions'].append(dict(rva=hex(inst.address),function_start=hex(s),opcode=inst.mnemonic,owner=key,reference_tls_offset=hex(inst.disp),rebuild_tls_offset=hex(alt.disp)))
    assert bytes(fixed)==first,'Unexplained PE differences outside the verified instruction operands'
    summary['normalized_in_memory_sha256']=digest(fixed)
    return summary
if __name__=='__main__':
    a,b,out=map(Path,sys.argv[1:]);r=compare(a,b)
    out.write_text(json.dumps(r,indent=2)+'\n')
    print('PE byte identical',r['identical'],'mapped reference/rebuild TLS operand pairs',len(r['confirmed_instructions']))

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
