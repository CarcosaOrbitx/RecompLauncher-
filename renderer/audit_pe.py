"""Audit the final PE without executing it. Optional private controls produce counts only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

def sha(data):
    return hashlib.sha256(data).hexdigest()

class Image:
    def __init__(self, path):
        self.data = b = Path(path).read_bytes()
        pe = self.u32(60)
        assert b[:2] == b"MZ" and b[pe:pe+4] == b"PE\0\0"
        machine, count, self.timestamp = struct.unpack_from("<HHI", b, pe+4)
        off = pe+24
        assert machine==0x8664 and self.u16(off)==0x20b
        self.directories=[struct.unpack_from("<II",b,off+112+8*i) for i in range(16)]
        start=off+self.u16(pe+20)
        self.sections=[]
        for s in range(start,start+count*40,40):
            name=b[s:s+8].rstrip(b"\0").decode("ascii")
            vs,va,sz,raw=struct.unpack_from("<IIII",b,s+8)
            self.sections.append((name,va,sz,raw))
    def u16(self,off): return struct.unpack_from("<H",self.data,off)[0]
    def u32(self,off): return struct.unpack_from("<I",self.data,off)[0]
    def u64(self,off): return struct.unpack_from("<Q",self.data,off)[0]
    def pos(self,rva):
        for _,va,sz,raw in self.sections:
            if va<=rva<va+sz: return raw+rva-va
        raise ValueError(hex(rva))
    def string(self,off):
        return self.data[off:self.data.index(0,off)].decode("ascii")
    def imports(self):
        p=self.pos(self.directories[1][0])
        result={}
        while self.u32(p+12):
            lib=self.string(self.pos(self.u32(p+12))).lower()
            tab=self.pos(self.u32(p) or self.u32(p+16))
            names=[]
            while x:=self.u64(tab):
                names.append("#"+str(x&0xffff) if x>>63 else self.string(self.pos(x)+2))
                tab+=8
            result[lib]=sorted(names)
            p+=20
        return result
    def exports(self):
        x=self.pos(self.directories[0][0])
        base,functions,names,slots,ptrs,ords=struct.unpack_from("<IIIIII",self.data,x+16)
        assert functions==names
        return {self.string(self.pos(self.u32(self.pos(ptrs)+4*i))):base+self.u16(self.pos(ords)+2*i) for i in range(names)}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--lds-header",type=Path)
    parser.add_argument("--psr-codes",type=Path)
    parser.add_argument("--store",action="append",type=Path,default=[])
    parser.add_argument("--forbid-text", action="append", default=[], help="Additional local strings to reject in ASCII or UTF-16LE")
    args=parser.parse_args()
    im=Image(args.build/"kyty_gpu.prx")
    b=im.data
    ref=Image(args.reference) if args.reference else None
    assert im.exports()=={"KytyDllCreate":1} and im.directories[13]==(0,0)
    imports=im.imports()
    assert not any(x.endswith(".prx") or "vulkan" in x for x in imports)
    assert im.timestamp==0 and not any(n.startswith(".debug") for n,*_ in im.sections)
    for marker in ["SarosLds","KYTY_SAROS_LDS_PRIVATE","saros-lds-private","KYTY_BLOCK_BALLOT_MODULE",
                   "SarosNativeScale.hpp","PPSA07631.shaders","warm-cache-seed","filter-witness",
                   *args.forbid_text]:
        assert marker.lower().encode() not in b.lower() and marker.lower().encode("utf-16-le") not in b.lower(),marker
    assert b"[transfer-batches]" in b and b"[rgba16s-storage]" in b
    magic=struct.pack("<I",0x07230203)
    helpers={}
    for f in sorted((args.build/"generated").rglob("*.spv")):
        v=f.read_bytes()
        helpers.setdefault(v,[]).append(f.relative_to(args.build/"generated").as_posix())
    matched=[]
    pos=0
    rejected=0
    while (pos:=b.find(magic,pos))>=0:
        if pos+24>len(b): break
        version,gen,bound,schema,inst=struct.unpack_from("<IIIII",b,pos+4)
        if version in range(0x10000,0x10601,0x100) and 0<bound<0x400000 and schema==0 and (inst&65535) in (17,10,11,14):
            matches=[(v,names) for v,names in helpers.items() if b.startswith(v,pos)]
            assert len(matches)==1, f"unattributed SPIR-V header at {pos:#x}"
            v,names=matches[0]
            matched.append(dict(offset=pos,names=names,sha256=sha(v),bytes=len(v)))
        else: rejected+=1
        pos+=4
    assert matched
    evidence={"binary_sha256":sha(b),"bytes":len(b),"exports":im.exports(),"imports":imports,
              "timestamp":im.timestamp,"sections":[n for n,*_ in im.sections],"generated_helper_binaries":sum(map(len,helpers.values())),
              "embedded_modules":matched,"other_magic_without_plausible_header":rejected,"private_markers":0}
    if ref:
        evidence["reference_sha256"]=sha(ref.data)
        evidence["reference_exports_equal"]=(im.exports()==ref.exports())
        a={k+':'+v for k,n in ref.imports().items() for v in n}
        c={k+':'+v for k,n in imports.items() for v in n}
        evidence["imports_added"]=sorted(c-a); evidence["imports_removed"]=sorted(a-c)
    if args.lds_header:
        s=args.lds_header.read_text().split("uint32_t replacements[] = {")[1].split("};")[0]
        words=[int(v,0) for v in re.findall(r"\b(0[xX][0-9a-fA-F]+|[0-9]+)[uU]?\b",s)]
        table=struct.pack("<%sI"%len(words),*words)
        assert sha(table)=="93bda0115f0101d7dfd2b5d1399be364d0b611e707cbfb0c4cbee5077c6f2f64"
        assert ref and table in ref.data
        chunks=set(table[i:i+128] for i in range(0,len(table)-127,32))
        assert all(v not in b for v in chunks)
        evidence["lds_control"]={"table_sha256":sha(table),"bytes":len(table),"reference_offset":ref.data.index(table),
                                 "candidate_full_matches":b.count(table),"overlapping_128byte_windows_absent":len(chunks)}
    if args.psr_codes:
        keys=set(int(v,16) for v in re.findall(r"0x([0-9a-fA-F]{16})ull",args.psr_codes.read_text()))
        assert keys and all(struct.pack("<Q",v) not in b for v in keys)
        evidence["public_psr_fingerprints_absent"]=len(keys)
    if args.store:
        from compression import zstd
        records=programs=0; seen=set(); compressed_seen=set()
        for store in args.store:
            data=store.read_bytes(); i=data.index(bytes.fromhex("28b52ffd"))-16
            while i<len(data):
                size,raw_len,_=struct.unpack_from("<IIQ",data,i)
                payload=data[i+16:i+16+size];raw=zstd.decompress(payload)
                assert len(raw)==raw_len and len(payload)==size
                i+=16+size;records+=1
                if len(payload)>=64 and sha(payload) not in compressed_seen:
                    assert payload not in b
                    compressed_seen.add(sha(payload))
                q=4
                while (pos:=raw.find(magic,q))>=0:
                    n=struct.unpack_from("<I",raw,pos-4)[0]
                    if 5<n and n*4<=len(raw)-pos and raw[pos+16:pos+20]==b"\0"*4:
                        module=raw[pos:pos+n*4]; h=sha(module)
                        if h not in seen:
                            assert module not in b, h
                            seen.add(h)
                        programs+=1
                    q=pos+4
            assert i==len(data)
        assert programs>0
        evidence["private_cache_controls"]={"records":records,"distinct_compressed_records_checked":len(compressed_seen),
            "framed_spirv_vectors_checked":programs,"distinct_modules_absent":len(seen),
            "store_hashes":[sha(f.read_bytes()) for f in args.store]}
    args.output.write_text(json.dumps(evidence,indent=2)+"\n")
    print(evidence["binary_sha256"],"SPIR-V helpers mapped",len(matched))
if __name__=="__main__":
    main()

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
