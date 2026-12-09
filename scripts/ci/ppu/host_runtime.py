"""Filesystem operations for the Linux PPU launcher (never log runner paths)."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from prepare_runtime import InvalidInput, is_relative_to, mount_path, sha256

JIT_INPUTS = (
    "python/sglang/srt/platforms/sail.py",
    "python/sglang/srt/hardware_backend/sail",
    "python/sglang/srt/layers/deep_gemm_wrapper",
    "python/sglang/srt/layers/moe",
    "python/sglang/srt/layers/quantization",
    "python/sglang/srt/compilation",
    "python/sglang/kernels/jit",
    "python/sglang/kernels/ops",
)


def protected_paths(repo, mounts):
    paths = [repo, *(mounts[k] for k in ("wheel_dir", "artifact_parent", "eval_cache"))]
    paths.extend(m["source"] for m in mounts["mounts"])
    for key in ("RUNNER_TEMP", "GITHUB_WORKSPACE", "PPU_CI_HF_HUB_DIR"):
        if os.environ.get(key):
            paths.append(os.environ[key])
    return [Path(p).resolve() for p in paths]


def retention():
    values = []
    for suffix, default, minimum in (
        ("MAX_AGE_DAYS", "14", 0),
        ("MAX_ENTRIES", "8", 1),
    ):
        key = "PPU_CI_JIT_CACHE_" + suffix
        raw = os.environ.get(key) or default
        if not re.fullmatch(r"[0-9]+", raw) or int(raw) < minimum:
            raise InvalidInput(f"Invalid {key}")
        values.append(int(raw))
    return values


def jit_root(repo, mounts):
    retention()
    key = "PPU_CI_JIT_CACHE_ROOT"
    path = mount_path(Path(os.environ[key]), key)
    if not path.is_absolute():
        raise InvalidInput(f"{key} must be absolute")
    path = mount_path(path.resolve(), key)
    if any(
        is_relative_to(path, p) or is_relative_to(p, path)
        for p in protected_paths(repo, mounts)
    ):
        raise InvalidInput(f"{key} overlaps a protected path")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def cache_key(repo, image_id):
    repo = repo.resolve(strict=True)
    files = set()
    for pattern in JIT_INPUTS:
        for path in repo.glob(pattern):
            if path != path.resolve():
                continue  # Hash checkout files, not symlinked host inputs.
            if path.is_dir():
                files.update(
                    p for p in path.rglob("*") if not p.is_symlink() and p.is_file()
                )
            elif path.is_file():
                files.add(path)
    digest = hashlib.sha256(image_id.encode())
    for path in sorted(files, key=lambda p: p.as_posix()):
        digest.update(
            b"\0" + os.fsencode(path.relative_to(repo)) + b"\0" + sha256(path).encode()
        )
    return digest.hexdigest()[:32]


def prune(current):
    # The same root lock covers the mkdir -> shared .in_use lock handoff at
    # startup. Otherwise pruning could unlink the inode a new user just opened.
    days, entries = retention()
    with (current.parent / ".prune.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        siblings = []
        for path in current.parent.iterdir():
            if (
                not re.fullmatch("[a-f0-9]{32}", path.name)
                or path == current
                or path.is_symlink()
                or not path.is_dir()
            ):
                continue
            marker = path / ".last_used"
            stamp = marker.lstat() if marker.exists() else path.stat()
            siblings.append((stamp.st_mtime, path))
        cutoff = time.time() - days * 86400
        for index, (mtime, path) in enumerate(sorted(siblings, reverse=True), 1):
            if index < entries and mtime >= cutoff:
                continue
            fd = os.open(
                str(path / ".in_use"), os.O_NOFOLLOW | os.O_RDWR | os.O_CREAT, 0o600
            )
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                shutil.rmtree(str(path))
            finally:
                os.close(fd)


def pull_log(repo, mounts):
    home = Path(os.environ.get("HOME", ""))
    if not home.is_absolute():
        raise InvalidInput("Private image logs require an absolute HOME")
    home = mount_path(home.resolve(strict=True), "HOME")
    excluded = protected_paths(repo, mounts)
    if os.environ.get("PPU_CI_JIT_CACHE_ROOT"):
        excluded.append(Path(os.environ["PPU_CI_JIT_CACHE_ROOT"]).resolve())
    if any(is_relative_to(home, p) for p in excluded):
        raise InvalidInput(
            "Private image logs require HOME outside all inputs and outputs"
        )
    directory = tempfile.mkdtemp(prefix=".sglang-ppu-ci-pull.", dir=str(home))
    fd, log = tempfile.mkstemp(prefix="pull-", suffix=".log", dir=str(directory))
    os.close(fd)
    return log


def summarize(private, count):
    if count < 1:
        raise InvalidInput("Invalid shard count")
    paths = (
        [private / "summary-counts.txt"]
        if count == 1
        else [private / f"shard-{i}/summary-counts.txt" for i in range(count)]
    )
    results = []
    for i, path in enumerate(paths):
        if path.is_symlink() or not path.is_file():
            raise InvalidInput(f"Missing or invalid summary for shard {i}")
        match = re.fullmatch(rb"([1-9][0-9]*)/\1\n?", path.read_bytes())
        if not match:
            raise InvalidInput(f"Invalid summary for shard {i}")
        total = int(match[1])
        results.append(dict(shard=i, passed=total, total=total))
    if count > 1:
        total = sum(r["total"] for r in results)
        summary = dict(shards=results, passed=total, total=total)
        (private / "shards-summary.json").write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    action, path, *args = sys.argv[1:]
    try:
        if action == "jit-root":
            print(jit_root(Path(path), json.load(sys.stdin)))
        elif action == "cache-key":
            print(cache_key(Path(path), *args))
        elif action == "prune":
            prune(Path(path))
        elif action == "pull-log":
            print(pull_log(Path(path), json.load(sys.stdin)))
        elif action == "summarize":
            summarize(Path(path), int(args[0]))
        else:
            raise InvalidInput("Unknown host runtime operation")
    except InvalidInput as error:
        sys.exit(f"PPU CI: {error}")
    except (OSError, ValueError, RuntimeError):
        sys.exit(f"PPU CI: {action} failed")
