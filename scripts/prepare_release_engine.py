#!/usr/bin/env python3
"""Prepare or verify the isolated vLLM-Omni release engine using a local Git source."""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

IMAGE_VAE = "vllm_omni/diffusion/models/minimax_h3/image_vae.py"
PATCH_DIR = "patches/vllm-omni"
PATCH_NAME = "fp32-vae-eager.patch"
MARKER = ".git/h3-release-engine.json"
IMAGE_PIPELINE = "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3_image.py"
RELEASE = {
    "pipeline_sha256": "145153136c14ba5447eab41c4bca86d9103eb2efda865624ea629035e0d8b07d",
    "engine_base_sha": "eb8b991ff692c3c304472044ef18772c65bc7eee",
    "patch_sha256": "e616cd0f17f23f7a086f1b9ce9a25d559efc45573a7b9cee4f22642065f0aee8",
    "image_vae_sha256": "f1b48e07c2930c377da2fcfed1098743fef2f50636cec7b5e667d94bc312a390",
}


def git(directory, *args):
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        env.pop(key, None)
    env.update(GIT_ALLOW_PROTOCOL="file", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", str(directory), *args], env=env,
                          check=True, capture_output=True, encoding="utf-8", errors="replace").stdout


def check_sha(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA256 {expected}, found {actual}")


@contextmanager
def prepare_lock(path):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            yield


def verify_engine(engine, release):
    marker = engine / MARKER
    if engine.is_symlink() or not (engine / ".git").is_dir() or not marker.is_file():
        raise ValueError(f"{engine}: missing release preparation marker or isolated Git checkout")
    if json.loads(marker.read_text(encoding="utf-8")) != release:
        raise ValueError(f"{engine}: preparation marker does not match the release manifest")
    if git(engine, "rev-parse", "HEAD").strip() != release["engine_base_sha"]:
        raise ValueError(f"{engine}: unexpected engine HEAD")
    check_sha(engine / IMAGE_VAE, release["image_vae_sha256"])
    check_sha(engine / IMAGE_PIPELINE, release["pipeline_sha256"])
    status = git(engine, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    changes = set(status.rstrip("\0").split("\0"))
    if changes != {f" M {IMAGE_VAE}", f" M {IMAGE_PIPELINE}"}:
        raise ValueError(f"{engine}: unexpected working-tree changes: {sorted(changes)}")


def prepare(repo, source, verify_only=False, *, expected=RELEASE):
    repo = Path(repo).resolve(strict=True)
    patch = repo / PATCH_DIR / PATCH_NAME
    manifest_path = patch.with_name("release.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{manifest_path}: manifest does not match the pinned release")
    check_sha(patch, expected["patch_sha256"])
    parent = repo / "local/engines/release-fp32"
    if parent.resolve() != parent:
        raise ValueError(f"{parent}: preparation directory must stay inside the repository")
    engine = parent / "vllm-omni"
    if verify_only:
        verify_engine(engine, expected)
        return engine
    parent.mkdir(parents=True, exist_ok=True)
    with prepare_lock(parent / ".prepare.lock"):
        if engine.exists() or engine.is_symlink():
            verify_engine(engine, expected)
            return engine
        source = Path(source).resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=parent) as temporary:
            staged = Path(temporary) / "vllm-omni"
            git(parent, "clone", "--local", "--no-hardlinks", "--no-checkout",
                "--config", "core.autocrlf=false", "--", str(source), str(staged))
            git(staged, "checkout", "--detach", expected["engine_base_sha"])
            git(staged, "apply", str(patch))
            (staged / MARKER).write_text(json.dumps(expected) + "\n", encoding="utf-8")
            verify_engine(staged, expected)
            if engine.exists() or engine.is_symlink():
                raise ValueError(f"{engine}: destination appeared while preparing the release")
            staged.rename(engine)
    return engine


def verify_import(engine):
    engine = Path(engine).resolve(strict=True)
    expected = engine / "vllm_omni/__init__.py"
    spec = importlib.util.find_spec("vllm_omni")
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    if origin != expected or not expected.is_file():
        raise ValueError(f"vllm_omni resolves to {origin}, expected {expected}")
    return origin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true", help="Verify an existing release checkout")
    modes.add_argument("--check-import", type=Path, metavar="ENGINE", help="Verify vllm_omni's import path")
    args = parser.parse_args()
    try:
        if args.check_import is not None:
            verify_import(args.check_import)
        else:
            repo = Path(__file__).resolve().parents[1]
            source = os.environ.get("H3_ENGINE_SOURCE") or "/vllm-workspace/vllm-omni"
            print(prepare(repo, source, args.verify_only))
    except subprocess.CalledProcessError as error:
        print(f"Release engine preparation failed: {error}\n{error.stderr.rstrip()}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Release engine preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
