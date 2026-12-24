"""Fetch standalone shader tool sources into a new, empty directory."""
import argparse, subprocess
from pathlib import Path

pins = {
    "glslang": "ba1640446f3826a518721d1f083f3a8cca1120c3",
    "SPIRV-Tools": "262bdab48146c937467f826699a40da0fdfc0f1a",
    "SPIRV-Headers": "b824a462d4256d720bebb40e78b9eb8f78bbb305",
}
p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
dest = p.parse_args().directory.resolve()
dest.mkdir(parents=True, exist_ok=False)
for name, rev in pins.items():
    repo = dest / name
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", "--depth=1", f"https://github.com/KhronosGroup/{name}.git", rev], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "-q", rev], check=True)
    got = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if got != rev:
        raise RuntimeError(f"Wrong {name} revision: {got}")

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
