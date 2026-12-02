# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm-sail@0163924 (Apache-2.0).

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path

RESULT_FILES = ("results/summary.json", "provenance.json")
OPTIONAL_FILES = (
    "runtime.log",
    "scheduler-output",
    "scheduler-env",
    "scheduler-summary",
    "pod-status.json",
    "ownership.log",
    "image-pull.log",
    "ppu-memory-before.log",
    "ppu-memory-after.log",
    "ppu-inventory.log",
    "ppu-before.log",
    "ppu-processes-before.log",
    "ppu-after.log",
    "ppu-processes-after.log",
    "dependencies-before.json",
    "dependencies-after.json",
    *(
        f"results/bench-{phase}-{concurrency}.{ext}"
        for phase in ("warmup", "measure")
        for concurrency in (1, 16)
        for ext in ("log", "jsonl")
    ),
    "recipe-phase.txt",
    "worker-phase.txt",
    "results/chat-probe-response.json",
    "results/evalscope.log",
    "results/gsm8k-result.json",
    "results/gsm8k_per_question.jsonl",
    "results/page-cache-warm.log",
    "results/sglang_serve_fast_2l.log",
    "results/sglang_serve_fast_full.log",
    "results/sglang_serve_model_sanity.log",
)


RETENTION_SUBPATH = ("sglang", "logs", "sglang-for-sail")


def _safe_subdir(root: Path, parts: tuple[str, ...]) -> Path | None:
    current = root
    for part in parts:
        if not part or part in (".", ".."):
            return None
        current = current / part
        try:
            if not stat.S_ISDIR(current.lstat().st_mode):
                return None
        except OSError:
            return None
    return current


def _is_safe_relative_regular_file(root: Path, path: Path) -> bool:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return False
    parts = rel.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return False
    if len(parts) > 1 and _safe_subdir(root, parts[:-1]) is None:
        return False
    try:
        return stat.S_ISREG((root / rel).lstat().st_mode)
    except OSError:
        return False


def _open_safe_relative_regular_file(root_fd: int, relative_path: str):
    parts = Path(relative_path).parts
    if (
        not parts
        or Path(relative_path).is_absolute()
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ValueError("expected a relative recipe output")
    opened_dirs: list[int] = []
    cur_fd = root_fd
    try:
        for part in parts[:-1]:
            try:
                dir_info = os.stat(part, dir_fd=cur_fd, follow_symlinks=False)
            except (FileNotFoundError, PermissionError):
                raise
            except OSError as exc:
                raise ValueError("expected a regular recipe output directory") from exc
            if not stat.S_ISDIR(dir_info.st_mode):
                raise ValueError("expected a regular recipe output directory")
            try:
                next_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=cur_fd,
                )
            except (FileNotFoundError, PermissionError):
                raise
            except OSError as exc:
                # ELOOP / ENOTDIR indicate a symlink or non-directory component.
                raise ValueError("expected a regular recipe output directory") from exc
            try:
                if not stat.S_ISDIR(os.fstat(next_fd).st_mode):
                    os.close(next_fd)
                    raise ValueError("expected a regular recipe output directory")
            except Exception:
                try:
                    os.close(next_fd)
                except OSError:
                    pass
                raise
            opened_dirs.append(next_fd)
            cur_fd = next_fd

        try:
            file_info = os.stat(parts[-1], dir_fd=cur_fd, follow_symlinks=False)
        except (FileNotFoundError, PermissionError):
            raise
        except OSError as exc:
            raise ValueError("expected a regular recipe output") from exc
        if not stat.S_ISREG(file_info.st_mode):
            raise ValueError("expected a regular recipe output")
        try:
            fd = os.open(
                parts[-1],
                os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0),
                dir_fd=cur_fd,
            )
        except (FileNotFoundError, PermissionError):
            raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENOTDIR):
                raise ValueError("expected a regular recipe output") from exc
            raise
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                os.close(fd)
                raise ValueError("expected a regular recipe output")
            return os.fdopen(fd, "rb")
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
    finally:
        for dir_fd in reversed(opened_dirs):
            try:
                os.close(dir_fd)
            except OSError:
                pass


def _check_dir_mode(directory: Path, *allowed_modes: int) -> None:
    mode = directory.lstat().st_mode
    if not stat.S_ISDIR(mode) or stat.S_IMODE(mode) not in allowed_modes:
        raise ValueError("unexpected retention directory type or mode")


def validate_retention_root(raw_root: str, environ) -> Path:
    if not raw_root or any(ord(char) < 32 for char in raw_root):
        raise ValueError("expected an absolute retention root")
    root = Path(raw_root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("expected an absolute retention root")
    _check_dir_mode(root, 0o700, 0o755)
    root = root.resolve(strict=True)
    archive_base = root.joinpath(*RETENTION_SUBPATH)
    for key in ("RUNNER_TEMP", "GITHUB_WORKSPACE"):
        raw_ephemeral = environ.get(key)
        if not raw_ephemeral:
            raise ValueError("missing runner workspace path")
        ephemeral = Path(raw_ephemeral).resolve()
        if (
            ephemeral == root
            or ephemeral in root.parents
            or ephemeral == archive_base
            or ephemeral in archive_base.parents
            or archive_base in ephemeral.parents
        ):
            raise ValueError("retention root must not be job-local")
    return root


def ensure_retention_base(root: Path) -> Path:
    parent = root
    for component in RETENTION_SUBPATH:
        parent /= component
        try:
            _check_dir_mode(parent, 0o700, 0o755)
        except FileNotFoundError:
            parent.mkdir(mode=0o700, exist_ok=True)
            _check_dir_mode(parent, 0o700, 0o755)
    return parent


def probe_retention_writable(base_dir: Path) -> None:
    fd, probe_name = tempfile.mkstemp(prefix=".probe-", dir=base_dir)
    probe_path = Path(probe_name)
    closed = False
    try:
        os.fchmod(fd, 0o600)
        if os.write(fd, b"ok\n") != 3:
            raise OSError("short retention probe write")
        os.close(fd)
        closed = True
    finally:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            probe_path.unlink()
        except FileNotFoundError:
            pass


def retain(environ) -> None:
    index = {
        "checkout_sha": environ["PPU_CI_SOURCE_SHA"],
        "tier": environ["TIER"],
        "model_key": environ["MODEL_KEY"],
        "run_id": environ["GITHUB_RUN_ID"],
        "attempt": environ["GITHUB_RUN_ATTEMPT"],
    }
    if (
        index["tier"] not in {"fast_sanity", "model_sanity"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", index["model_key"])
        or not re.fullmatch(r"[0-9a-f]{40}", index["checkout_sha"])
        or not all(re.fullmatch(r"[0-9]+", index[key]) for key in ("run_id", "attempt"))
    ):
        raise ValueError("invalid retention metadata")

    root = validate_retention_root(environ["PPU_CI_PRIVATE_RESULTS_ROOT"], environ)
    parent = ensure_retention_base(root)
    for component in (
        f"{index['run_id']}-{index['attempt']}",
        index["checkout_sha"][:12],
        index["tier"],
    ):
        parent /= component
        try:
            _check_dir_mode(parent, 0o700)
        except FileNotFoundError:
            parent.mkdir(mode=0o700, exist_ok=True)
            _check_dir_mode(parent, 0o700)

    destination = parent / index["model_key"]
    if os.path.lexists(destination):
        raise FileExistsError("retention destination already exists")

    source_dir = Path(environ["PPU_CI_ARTIFACT_DIR"])
    partial = environ.get("RECIPE_OUTCOME") in ("failure", "cancelled")
    if partial:
        index["job_outcome"] = "fail"
    root_fd = os.open(source_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISDIR(os.fstat(root_fd).st_mode):
            raise ValueError("expected a recipe artifact directory")
        try:
            if not stat.S_ISDIR(
                os.stat("results", dir_fd=root_fd, follow_symlinks=False).st_mode
            ):
                raise ValueError("expected a recipe results directory")
        except FileNotFoundError:
            if not partial:
                raise
        required = {"launcher.log"}
        if not partial:
            required.update(RESULT_FILES)
        entries = ["launcher.log", *RESULT_FILES, *OPTIONAL_FILES]
        for path in sorted(source_dir.glob("pod-status-worker-*.json")):
            if _is_safe_relative_regular_file(source_dir, path):
                entries.append(path.relative_to(source_dir).as_posix())
        ranks_root = _safe_subdir(source_dir, ("ranks",))
        ranks_optional: set[str] = set()
        if ranks_root is not None:
            for pattern in (
                "rank-*.status",
                "barrier/rank0.done",
                "barrier/*.json",
                "rank-*/runtime.log",
                "rank-*/worker-phase.txt",
                "rank-*/results/page-cache-warm.log",
                "rank-*/results/sglang_serve_*.log",
            ):
                try:
                    matches = sorted(ranks_root.glob(pattern))
                except OSError:
                    continue
                for path in matches:
                    try:
                        if _is_safe_relative_regular_file(source_dir, path):
                            rel = path.relative_to(source_dir).as_posix()
                            entries.append(rel)
                            ranks_optional.add(rel)
                    except OSError:
                        continue
        try:
            evalscope_info = os.stat(
                "results/evalscope", dir_fd=root_fd, follow_symlinks=False
            )
        except FileNotFoundError:
            evalscope_info = None
        except PermissionError:
            if not partial:
                raise
            evalscope_info = None
        if evalscope_info is not None:
            if not stat.S_ISDIR(evalscope_info.st_mode):
                raise ValueError("expected a regular recipe output directory")
            review_root = source_dir / "results" / "evalscope"
            walk_errors: list[BaseException] = []

            def _on_walk_error(exc: OSError) -> None:
                if isinstance(exc, FileNotFoundError):
                    return
                if partial and isinstance(exc, PermissionError):
                    return
                walk_errors.append(exc)

            for dirpath, dirnames, filenames in os.walk(
                review_root, followlinks=False, onerror=_on_walk_error
            ):
                if walk_errors:
                    raise walk_errors[0]
                dirnames.sort()
                filenames.sort()
                current_dir = Path(dirpath)
                kept_dirs = []
                for dname in dirnames:
                    try:
                        dmode = (current_dir / dname).lstat().st_mode
                    except FileNotFoundError:
                        continue
                    except PermissionError:
                        if not partial:
                            raise
                        continue
                    if not stat.S_ISDIR(dmode):
                        raise ValueError("expected a regular recipe output directory")
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs
                for fname in filenames:
                    fpath = current_dir / fname
                    try:
                        fmode = fpath.lstat().st_mode
                    except FileNotFoundError:
                        continue
                    except PermissionError:
                        if not partial:
                            raise
                        continue
                    if not stat.S_ISREG(fmode):
                        raise ValueError("expected a regular recipe output")
                    if fpath.suffix in (".json", ".jsonl", ".log"):
                        entries.append(fpath.relative_to(source_dir).as_posix())
            if walk_errors:
                raise walk_errors[0]
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=parent) as staging_dir:
            staging = Path(staging_dir)
            published = staging / index["model_key"]
            published.mkdir(mode=0o700)
            files = {}
            for relative_path in entries:
                source = source_dir / relative_path
                name = (
                    relative_path
                    if relative_path.startswith(("results/evalscope/", "ranks/"))
                    else source.name
                )
                try:
                    stream = _open_safe_relative_regular_file(root_fd, relative_path)
                except FileNotFoundError:
                    if relative_path not in required:
                        continue
                    raise
                except PermissionError:
                    if relative_path in ranks_optional or (
                        partial and relative_path not in required
                    ):
                        continue
                    raise
                copied = published / name
                copied.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with stream, copied.open("wb") as out:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        out.write(chunk)
                        digest.update(chunk)
                copied.chmod(0o600)
                files[name] = digest.hexdigest()
            index_path = published / "index.json"
            index_path.write_text(
                json.dumps({**index, "files": files}, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            index_path.chmod(0o600)
            published.rename(destination)
    finally:
        os.close(root_fd)
