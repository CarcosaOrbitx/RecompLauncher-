"""Reconstruct the renderer build inputs from pinned Git objects, without a game installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

BASE = "35419f3c75ae73354fa551f52415cbd07c9c562c"
KIT = "f25530e7f941d69748c2e6ed886af7ba064086ce"
DEPS = set("SPIRV-Headers SPIRV-Tools Vulkan-Headers VulkanMemoryAllocator ZArchive fmt glslang magic_enum stb tracy xbyak xxHash zstd".split())
STAGES = ["renderer/patches/00-benchmark-from-upstream.patch", "renderer/patches/01-snapshot-from-benchmark.patch",
          "renderer/patches/02-region-buffer-index.patch", "experiments/interpolation/renderer.patch",
          "experiments/optical-flow/exit-readbacks.patch", "experiments/native-uploads/upload-mode.patch"]
def git(repo, *args, **kwargs):
    return subprocess.check_output(["git", "-C", str(repo), *args], **kwargs)
def blob(repo, path):
    return git(repo, "show", KIT + ":windows/" + path)
def unpack(repo, rev, dest, paths=(), env=None):
    proc = subprocess.Popen(["git", "-C", str(repo), "-c", "core.autocrlf=true", "archive", "--format=tar", rev, *paths], stdout=subprocess.PIPE, env=env)
    with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
        for member in archive:
            if not member.isfile():
                continue
            out = dest / member.name
            if not out.resolve().is_relative_to(dest.resolve()):
                raise ValueError(member.name)
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as f:
                out.write_bytes(f.read())
    while proc.stdout.read(1024*1024):
        pass
    proc.stdout.close()
    if proc.wait():
        raise RuntimeError("git archive failed: " + rev)
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    src = args.work.resolve() / "source"
    src.mkdir(parents=True, exist_ok=False)
    db = src.parent / "git-inputs"
    subprocess.run(["git", "init", "-q", str(db)], check=True)
    upstream_objects = git(args.upstream, "rev-parse", "--path-format=absolute", "--git-path", "objects").decode().strip()
    env = dict(os.environ, GIT_ALTERNATE_OBJECT_DIRECTORIES=upstream_objects)
    git(db, "read-tree", BASE, env=env)
    stages = []
    for p in STAGES:
        patch = blob(args.kit, p)
        git(db, "-c", "core.autocrlf=false", "apply", "--cached", "--whitespace=nowarn", "-", input=patch, env=env)
        stages.append({"patch": p, "sha256": hashlib.sha256(patch).hexdigest(), "tree": git(db,"write-tree",env=env).decode().strip()})
    target = stages[-1]["tree"]
    unpack(db, target, src, ["core/kyty", "core/libs", "core/shader/recompiler/PatchSpirvTools.cmake",
                             "3rdparty/FidelityFX-FSR", "3rdparty/ffx-api", "LICENSE"], env)
    index = "core/kyty/graphics/host_gpu/renderer/cache/regionBufferIndex.h"
    (src / index).write_bytes(blob(args.kit,"renderer/files/"+index))
    deps = json.loads(blob(args.kit, "renderer/dependencies.json"))["gitlinks"]
    pins = []
    for dep in deps:
        path = dep["path"]
        if Path(path).name not in DEPS:
            continue
        print("Exporting",path,flush=True)
        local = args.upstream / path
        check = subprocess.run(["git","-C",str(local),"cat-file","-e",dep["commit"]+"^{commit}"],capture_output=True)
        if check.returncode:
            local = db.parent / "mirrors" / Path(path).name
            local.mkdir(parents=True)
            git(local,"init","-q")
            git(local,"fetch","-q","--depth=1",dep["url"],dep["commit"])
        unpack(local,dep["commit"],src/path)
        pins.append({k:dep[k] for k in ("path","commit","url")})
    assert len(pins)==len(DEPS)
    (src.parent/"source-pins.json").write_text(json.dumps({"upstream":BASE,"kit":KIT,"stages":stages,"deps":pins},indent=2)+"\n")
    # Both the title-specific LDS hook and the display host patch are outside this target.
    assert not (src/"core/kyty/graphics/host_gpu/SarosLds.h").exists()
    assert "SarosLds" not in (src/"core/kyty/graphics/host_gpu/vulkanCommon.cpp").read_text()
if __name__ == "__main__":
    main()

# Saros-Recomp change notice: Saros-Recomp added this file for its Windows renderer. Recorded source revision: 2026-11-22. Public source revision: 2026-11-22.
