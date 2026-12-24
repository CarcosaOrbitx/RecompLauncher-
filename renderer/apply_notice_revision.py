"""Apply the dated public notices to a source tree matching the sealed RC02 source hashes."""
from pathlib import Path
import argparse
import hashlib
import json

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Renderer source directory, containing core/ and 3rdparty/")
    source=parser.parse_args().source.resolve()
    here=Path(__file__).resolve().parent
    manifest=json.loads((here/"source-notices.json").read_bytes())
    pending=[]
    for name,entry in manifest["files"].items():
        if not name.startswith("source/"):
            continue
        path=source/name.removeprefix("source/")
        if not path.resolve().is_relative_to(source):
            raise ValueError(name)
        raw=path.read_bytes()
        if sha(raw)==entry["public_sha256"]:
            continue
        if sha(raw)!=entry["prior_sha256"]:
            raise ValueError("Unexpected source revision: "+name)
        nl=b"\r\n" if b"\r\n" in raw else b"\n"
        if name=="source/"+manifest["cache_stamp_script"]:
            anchor=b'    string(SHA256 digest "${text}")'
            if raw.count(anchor)!=1:
                raise ValueError("Cache stamp source differs")
            code=manifest["stamp_build_insert"].encode("utf-8").replace(b"\n",nl)
            raw=raw.replace(anchor,code+anchor)
        result=raw+nl+entry["notice"].encode("utf-8")+nl
        if sha(result)!=entry["public_sha256"]:
            raise ValueError("Notice reconstruction failed: "+name)
        pending.append((path,result))
    for path,data in pending:
        path.write_bytes(data)
    print(f"Applied the source revision to {len(pending)} files")
if __name__=="__main__":
    main()

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
