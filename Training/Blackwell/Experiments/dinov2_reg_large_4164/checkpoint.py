"""Fetch or verify the exact public DINOv2-L/14 register checkpoint for GoBreed."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import re
import time
from urllib import request, error

ROOT = Path(__file__).resolve().parents[2]
REPO = "facebook/dinov2-with-registers-large"
REVISION = "e4c89a4e05589de9b3e188688a303d0f3c04d0f3"
MODEL = ROOT / "Models" / REPO.split("/")[-1] / REVISION
# Git blob IDs for small files and the publisher's SHA-256 for the LFS object.
FILES = {
    "config.json": (1003, "dc71d43dde3e05bd955efcfff5ae298feddbefce"),
    "preprocessor_config.json": (436, "ff5b47c2edcd1d3556d63c01a65d93b58b9efce1"),
    "README.md": (3574, "c8cc95eac8a02d8660767ed90b37d346ce06431e"),
    "model.safetensors": (1217539376, "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b"),
}


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def local(p):
    require(p.is_relative_to(ROOT) and ".." not in p.parts and p.resolve() == p and not p.is_symlink(),
            "Unexpected project path " + str(p))
    return p


def verify(directory=MODEL):
    digests = {}
    for name, (size, expected) in FILES.items():
        path = local(directory / name)
        require(path.is_file() and path.stat().st_size == size, "Incomplete " + name)
        sha = hashlib.sha256()
        git = hashlib.sha1(usedforsecurity=False) if len(expected) == 40 else None
        if git:
            git.update(f"blob {size}\0".encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                sha.update(block)
                if git:
                    git.update(block)
        require((git or sha).hexdigest() == expected, "Digest mismatch for " + name)
        digests[name] = sha.hexdigest()
    cfg = json.loads((directory / "config.json").read_bytes())
    require(cfg["model_type"] == "dinov2_with_registers" and cfg["hidden_size"] == 1024
            and cfg["patch_size"] == 14 and cfg["num_register_tokens"] == 4, "Unexpected model")
    return digests


def download(directory, name, size):
    path = local(directory / name)
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}?download=true"
    start = time.monotonic()
    for _ in range(6):
        seen = path.stat().st_size if path.exists() else 0
        require(0 <= seen <= size, "Unexpected partial file")
        if seen == size:
            return
        headers = {"User-Agent": "GoBreed-checkpoint/1", "Accept-Encoding": "identity"}
        if seen:
            headers["Range"] = f"bytes={seen}-"
        try:
            with request.urlopen(request.Request(url, headers=headers), timeout=65) as resp:
                require(resp.url.startswith("https://"), "Non-HTTPS response")
                if resp.status == 206:
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers["Content-Range"])
                    require(m and int(m[1]) == seen and int(m[3]) == size, "Unexpected download range")
                else:
                    require(resp.status == 200 and seen == 0, "Unexpected response")
                with path.open("ab" if seen else "xb") as out:
                    for chunk in iter(lambda: resp.read(1 << 20), b""):
                        require(seen + len(chunk) <= size, "Unexpected file size")
                        out.write(chunk)
                        seen += len(chunk)
                        if seen % (128 << 20) < len(chunk) or seen == size:
                            print(name, seen, "/", size, "bytes", round(time.monotonic()-start, 2), "s", flush=True)
                    out.flush()
                    os.fsync(out.fileno())
        except error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"{name} returned HTTP {e.code}") from None
            time.sleep(3)
        except (error.URLError, TimeoutError, ConnectionError):
            time.sleep(3)
    require(path.is_file() and path.stat().st_size == size, "Incomplete transfer " + name)


def install():
    os.umask(0o077)
    with local(ROOT/".tmp"/"dinov2-reg-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if MODEL.exists():
            return verify()
        staging = local(ROOT / ".tmp" / ("reglarge-" + REVISION))
        staging.mkdir(mode=0o700, exist_ok=True)
        require(all(p.name in FILES and not p.is_symlink() for p in staging.iterdir()), "Unexpected contents")
        for name, (size, _) in FILES.items():
            download(staging, name, size)
        hashes = verify(staging)
        local(MODEL.parent).mkdir(mode=0o700, exist_ok=True)
        require(not os.path.lexists(local(MODEL)), "Destination exists")
        staging.rename(MODEL)
        require(verify() == hashes, "Final checkpoint mismatch")
        return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"repository": REPO, "revision": REVISION, "sha256": install() if args.fetch else verify()}, indent=2))
