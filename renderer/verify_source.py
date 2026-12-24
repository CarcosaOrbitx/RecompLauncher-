"""Verify every corresponding source input against the release inventory."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
files = json.loads((base / "source-files.json").read_bytes())
source = base / "source"
found = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
if found != set(files):
    raise SystemExit(f"Source inventory differs: extra={sorted(found - files.keys())}, missing={sorted(files.keys() - found)}")
for name, expected in files.items():
    with (source / name).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}")
notices = json.loads((base / "source-notices.json").read_bytes())
for name, record in notices["files"].items():
    data = (base / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["public_sha256"]:
        raise SystemExit(f"Source or helper changed: {name}")
    lines = data.decode("utf-8").splitlines()
    if not lines or lines[-1] != record["notice"]:
        raise SystemExit(f"Missing dated change notice: {name}")
print(f"Verified {len(notices['files'])} in-file notices")
print(f"Verified {len(files)} source files")

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
