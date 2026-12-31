"""Download only the official GoBreed experiment 21 checkpoint after approval."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
REVISION = "c807c9eeea853df70aec4069e6f56b28ddc82acc"
MODEL_DIR = ROOT / "Models" / REPOSITORY.split("/")[-1] / REVISION
# HF metadata for the pinned revision. Small files use Git blob IDs, LFS uses SHA-256.
FILES = {
    "config.json": (744, "136174e19cf92f5af441d1b42b4534a81e831b97"),
    "preprocessor_config.json": (585, "0126173c1ab7b75bbd9102e37de8a56ffe0a012b"),
    "LICENSE.md": (7503, "f531b1e6b5ab2318957bbf8ad1bda9f800a23e17"),
    "model.safetensors": (3362432800, "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d"),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def project_path(path):
    require(path.is_relative_to(ROOT) and path.resolve() == path and not path.is_symlink(),
            "Unexpected path " + str(path))
    return path


def check_file(path):
    project_path(path)
    size, expected = FILES[path.name]
    require(path.is_file() and path.stat().st_size == size, "Missing or incomplete " + path.name)
    sha = hashlib.sha256()
    git = hashlib.sha1(usedforsecurity=False) if len(expected) == 40 else None
    if git:
        git.update(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            sha.update(block)
            if git:
                git.update(block)
    require((git or sha).hexdigest() == expected, "Wrong official file digest for " + path.name)
    return sha.hexdigest()


def verify(directory=MODEL_DIR):
    result = {name: check_file(directory / name) for name in FILES}
    cfg = json.loads((directory / "config.json").read_bytes())
    require(cfg["model_type"] == "dinov3_vit" and cfg["patch_size"] == 16, "Wrong backbone")
    return result


def fetch():
    if MODEL_DIR.exists():
        return verify()
    os.umask(0o077)
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_ENDPOINT="https://huggingface.co")
    from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    try:
        for name in ("config.json", "model.safetensors"):
            meta = get_hf_file_metadata(hf_hub_url(REPOSITORY, name, revision=REVISION), timeout=20)
            require(meta.commit_hash == REVISION and meta.size == FILES[name][0]
                    and meta.etag.strip('"') == FILES[name][1], "Unexpected remote file " + name)
        stage = project_path(ROOT / ".tmp" / ("hplus-" + REVISION))
        stage.mkdir(mode=0o700, exist_ok=True)
        for name in FILES:
            path = project_path(stage / name)
            if not path.exists():
                print("Downloading", name, flush=True)
                hf_hub_download(repo_id=REPOSITORY, filename=name, revision=REVISION, local_dir=stage)
            check_file(path)
    except GatedRepoError:
        raise SystemExit("Access required for the official gated repository. No weights installed.") from None
    except HfHubHTTPError as exc:
        raise SystemExit("Hugging Face request failed, HTTP " + str(exc.response.status_code)) from None
    result = verify(stage)
    ready = project_path(ROOT / ".tmp" / ("hplus-ready-" + REVISION))
    ready.mkdir(mode=0o700, exist_ok=True)
    for name in FILES:
        dst = project_path(ready / name)
        if not dst.exists():
            os.link(stage / name, dst)
    verify(ready)
    project_path(MODEL_DIR.parent).mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not os.path.lexists(MODEL_DIR), "Destination already exists")
    ready.rename(MODEL_DIR)
    for name in FILES:
        src = project_path(stage / name)
        if src.samefile(MODEL_DIR / name):
            src.unlink()
    require(verify() == result, "Post-install integrity mismatch")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Use existing approved Hub access")
    args = parser.parse_args()
    print(json.dumps(fetch() if args.fetch else verify(), indent=2))
