"""Download whisper.cpp and its speech model so VIRA can hear on this PC (see hearing.py).

    python setup_whisper.py           install what's missing (NVIDIA build if the GPU supports it)
    python setup_whisper.py --cpu     skip the NVIDIA build (~735 MB download) and use the CPU
    python setup_whisper.py --check   only say what's installed and whether it starts

Everything goes in .cache/whisper/ (git ignores it; VIRA_WHISPER_DIR moves it):
    cpu/Release/    whisper-server + DLLs, ~10 MB download, ~2 s per command
    cuda/Release/   same with NVIDIA CUDA 12.4 (or 11.8 on older drivers), ~0.1-0.3 s per command
    models/ggml-small.en.bin  488 MB English model for the NVIDIA build (hears much better)
    models/ggml-base.en.bin   148 MB English model for the CPU

Each file is checked against the SHA-256 pinned below before it is unpacked or used, so a
corrupt or tampered download is thrown away instead of being run. To move to a newer
whisper.cpp release, update RELEASE and the hashes from its GitHub release page.
"""

from __future__ import annotations

import require_python  # noqa: F401  (first: stops an old Python with a clear message)
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hearing  # noqa: E402  (after the path fix, so this runs from any folder)

RELEASE = "b5907"
BASE = f"https://github.com/ggml-org/whisper.cpp/releases/download/{RELEASE}/"
BUILDS = {
    # build folder: (zip, size, sha256, minimum NVIDIA driver)
    "cpu": ("whisper-bin-x64.zip", 9168428,
            "ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b", None),
    "cuda": ("whisper-bin-win-cuda-12.4.0-x64.zip", 735571214,
             "34f872ce724ca1ff0a4afca481853e5ee74250f8cb22153e499f953562846039", (551, 61)),
    "cuda-11.8": ("whisper-bin-win-cuda-11.8.0-x64.zip", 766166703,
                  "0ac127220f4f2f97b93a183327a67d177cdbd8c755f0d5c91b56fda7196eff77", (522, 6)),
}
MODELS = {
    "ggml-small.en.bin": ("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin", 487614201,
                          "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d"),
    "ggml-base.en.bin": ("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin", 147964211,
                         "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002"),
}


def nvidia_driver() -> tuple[str, tuple[int, int]] | None:
    """(GPU name, driver version) from nvidia-smi, or None if there's no NVIDIA GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout.strip().splitlines()
        name, ver = (x.strip() for x in out[0].rsplit(",", 1))
        major, minor = (int(x) for x in ver.split(".")[:2])
        return name, (major, minor)
    except Exception:
        return None


def gpu_build() -> str | None:
    """Which CUDA build this PC's NVIDIA driver can run, or None."""
    gpu = nvidia_driver()
    if gpu is None:
        print("No NVIDIA GPU found: using the CPU build (~2 s per command).")
        return None
    name, driver = gpu
    for build in ("cuda", "cuda-11.8"):
        if driver >= BUILDS[build][3]:
            print(f"{name} (driver {driver[0]}.{driver[1]:02d}): using the {BUILDS[build][0]} build.")
            return build
    print(f"{name}: driver {driver[0]}.{driver[1]:02d} is too old for CUDA 11.8 (needs 522.06+). "
          "Update the NVIDIA driver and run this again; using the CPU build for now.")
    return None


def download(url: str, size: int, sha256: str, dest: Path) -> None:
    """Fetch url to dest, showing progress; raise if the size or SHA-256 is wrong."""
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    got, t0, shown = 0, time.monotonic(), 0.0
    req = urllib.request.Request(url, headers={"User-Agent": "vira-setup"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            digest.update(chunk)
            got += len(chunk)
            if time.monotonic() - shown > 0.5 or got == size:
                shown = time.monotonic()
                mbps = got / 1e6 / max(0.1, shown - t0)
                print(f"\r  {dest.name}: {got / 1e6:6.0f} / {size / 1e6:.0f} MB  ({mbps:.0f} MB/s)  ", end="", flush=True)
    print()
    if got != size or digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: download doesn't match the expected file (size {got}, sha256 "
                           f"{digest.hexdigest()[:12]}...); not using it. Try again.")
    part.replace(dest)


def install_build(build: str, root: Path) -> None:
    """Download a release zip and keep only whisper-server.exe and its DLLs in root/<folder>/Release."""
    zip_name, size, sha, _ = BUILDS[build]
    folder = "cuda" if build.startswith("cuda") else "cpu"
    target = root / folder / "Release"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        z = Path(tmp) / zip_name
        print(f"Downloading {zip_name} ({size / 1e6:.0f} MB)...")
        download(BASE + zip_name, size, sha, z)
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            server = next((n for n in names if n.replace("\\", "/").endswith("/whisper-server.exe")
                           or n == "whisper-server.exe"), None)
            if server is None:
                raise RuntimeError(f"{zip_name} has no whisper-server.exe")
            prefix = server[: -len("whisper-server.exe")]
            keep = [n for n in names if n.startswith(prefix) and "/" not in n[len(prefix):]
                    and (n.lower().endswith(".dll") or n == server)]
            staged = Path(tmp) / "Release"
            staged.mkdir()
            for n in keep:
                with zf.open(n) as src, open(staged / Path(n).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        hearing.stop()  # a running server would hold the old DLLs open
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(target)
    print(f"  installed {len(keep)} files in {target}")


def install_model(name: str, root: Path) -> None:
    url, size, sha = MODELS[name]
    dest = root / "models" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {name} ({size / 1e6:.0f} MB)...")
    download(url, size, sha, dest)


def wanted_models(root: Path) -> list[Path]:
    """The model files this PC should have: base.en always, small.en if the NVIDIA build is there."""
    if hearing.MODEL:
        return [hearing.model_path()]
    builds = ["cpu"] + (["cuda"] if hearing._exe("cuda").is_file() else [])
    return [root / "models" / hearing.MODELS[b] for b in builds]


def model_ok(path: Path) -> bool:
    """The model is there and is the pinned file (hashing takes ~0.3-1 s)."""
    if not path.is_file():
        return False
    pinned = MODELS.get(path.name)
    if pinned is None:
        return True  # a model you picked yourself (VIRA_WHISPER_MODEL): trust it
    if path.stat().st_size != pinned[1]:
        return False
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest() == pinned[2]


def try_server() -> bool:
    """Start whisper-server the way VIRA does and transcribe half a second of silence."""
    print("Starting whisper to check it works...")
    hearing.start()
    s = hearing._server
    ok = s is not None and s.ready.wait(hearing.LOAD_TIMEOUT_S * 2 + 5)
    print(("  " + hearing.status()) if ok else f"  whisper didn't start; see {hearing.WHISPER_DIR / 'server.log'}")
    if ok:
        t0 = time.monotonic()
        said = hearing.transcribe(hearing._silence_wav(1.0), timeout=30)
        print(f"  test request answered in {time.monotonic() - t0:.2f}s ({said!r} for silence)")
    hearing.stop()
    return bool(ok)


def main(argv: list[str]) -> int:
    root = hearing.WHISPER_DIR
    root.mkdir(parents=True, exist_ok=True)
    have = {b: hearing._exe(b).is_file() for b in ("cuda", "cpu")}
    print(f"whisper folder: {root}")
    print(f"  NVIDIA build: {'yes' if have['cuda'] else 'no'}   CPU build: {'yes' if have['cpu'] else 'no'}   "
          + "   ".join(f"{m.name}: {'yes' if m.is_file() else 'no'}" for m in wanted_models(root)))
    if "--check" in argv:
        return 0 if hearing.installed() and try_server() else 1

    try:
        if not have["cpu"]:
            install_build("cpu", root)  # small; the fallback if the GPU build won't start
        if not have["cuda"] and "--cpu" not in argv:
            build = gpu_build()
            if build:
                install_build(build, root)
        for model in wanted_models(root):
            if model_ok(model):
                continue
            if model.name not in MODELS:
                print(f"{model} is missing and isn't one this script can download (VIRA_WHISPER_MODEL).")
                return 1
            install_model(model.name, root)
    except Exception as e:
        print(f"\nSetup failed: {e}")
        return 1
    ok = try_server()
    print("\nDone: VIRA will hear with whisper next time it starts (config.yaml: hearing: whisper)." if ok
          else "\nwhisper is installed but didn't start; VIRA can only hear with a Gemini key until it does.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
