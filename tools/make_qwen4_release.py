"""The ready-made Qwen4 q4_lite engine (`strata[.exe]`) for Linux and Windows: built for other PCs (STRATA_PORTABLE:
AVX2 baseline, static MSVC runtime on Windows) and for every card from RTX 20 to RTX 50 with CUDA 13.x.  Packed with
a BUILD.json under the name setup.py asks the latest release for (`qwen4_asset()`), which carries the `source_hash()`
of `ENGINE_SOURCES`.

Run it on a clean checkout of the commit the release is made from, with setup's Python:

    .venv/bin/python tools/make_qwen4_release.py OUT_DIR          # Linux -> .tar.gz
    .venv\\Scripts\\python.exe tools\\make_qwen4_release.py OUT_DIR  # Windows -> .zip

and upload `OUT_DIR/strata-qwen4-{linux-x64-*.tar.gz,windows-x64-*.zip}` to that release.  The build folder stays
in `OUT_DIR`, so a second run compiles what changed."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

ARCHS = [75, 80, 86, 89, 120]   # RTX 20, A100 and A-series, RTX 30, RTX 40, RTX 50


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    # the hash covers every file under ENGINE_SOURCES, so a file git does not have would name a source no clone has
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--ignored", "--",
                            *setup.ENGINE_SOURCES], capture_output=True, text=True).stdout
    if dirty.strip():
        sys.exit("the engine sources are not those of a commit:\n" + dirty)
    nvcc, cuda_v = setup.find_nvcc()
    if nvcc is None or cuda_v < (13, 0):
        sys.exit(f"a CUDA 13.x nvcc is needed; found {cuda_v}")
    vcvars = setup.find_vcvars(cuda_v) if setup.WIN else None
    if setup.WIN and vcvars is None:
        sys.exit(f"Visual Studio vcvars64.bat is needed for CUDA {cuda_v[0]}.{cuda_v[1]}")
    defs = [
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_POLY=OFF",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_GEOMETRY=q4_lite",
        "-DSTRATA_Q6K_EXPERTS=ON",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_OWN_CPU_QUANT=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(f"{a}-real" for a in ARCHS),
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        *setup.toolkit_root_defs(nvcc),
        *setup.host_compiler_defs(True),
        "-DSTRATA_PORTABLE=ON",
    ]
    bdir = out / "build-qwen4"
    bdir.mkdir(parents=True, exist_ok=True)
    setup.cmake_build(ROOT, bdir, "strata", defs, vcvars, bdir / "build.bat")
    exe = bdir / setup.EXE
    if not exe.is_file():
        sys.exit(f"missing built Qwen4 engine: {exe}")

    src = setup.source_hash(setup.ENGINE_SOURCES)
    meta = {
        "source": "release",
        "version": setup.source_version(),
        "geometry": "q4_lite",
        "archs": ARCHS,
        "cuda": f"{cuda_v[0]}.{cuda_v[1]}",
        "toolkit": 13,
        "src": src,
        "portable": True,
        "vision": "none",
        "vision_src": None,
    }
    out.mkdir(parents=True, exist_ok=True)
    z = out / setup.qwen4_asset()
    if setup.WIN:
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            f.write(exe, setup.EXE)
            f.writestr("BUILD.json", json.dumps(meta, indent=1))
    else:
        with tarfile.open(z, "w:gz") as f:
            f.add(exe, setup.EXE, recursive=False)
            info = tarfile.TarInfo("BUILD.json")
            data = json.dumps(meta, indent=1).encode()
            info.size, info.mode = len(data), 0o644
            f.addfile(info, io.BytesIO(data))
    print(f"{z}\n  {z.stat().st_size:,} bytes, sha256 {hashlib.sha256(z.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
