"""Engine-owned source tree, fast hardlink-first isolation, and atomic writes."""

from __future__ import annotations

import ast
import hashlib
import importlib
import os
import shutil
import tempfile
import weakref
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

from sglang_live_update.contracts import FORWARD_BOUNDARY_PREFIXES

IGNORED = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "build",
    "dist",
}
BYTECODE = (".pyc", ".pyo")


class InvalidSourcePathError(ValueError):
    """Not a canonical package file."""


class StaleTreeError(RuntimeError):
    """Source changed since the transaction began."""


class SourceRollbackFailedError(RuntimeError):
    """Partial publication followed by a failed restore."""


def _ignored(name: str) -> bool:
    return (
        name in IGNORED or name.startswith(".live_update_") or name.endswith(BYTECODE)
    )


def validate_rel_path(path: str) -> str:
    if (
        not isinstance(path, str)
        or any(c in path for c in ("\0", "\\", ":"))
        or any(p in ("", ".", "..") or _ignored(p) for p in path.split("/"))
    ):
        raise InvalidSourcePathError(f"Invalid source path {path!r}")
    return path


def _bytes(value: str | bytes | None) -> bytes | None:
    if value is None:
        return None
    return value.encode("utf-8", "surrogateescape") if isinstance(value, str) else value


def _encode(files: Mapping[str, str | bytes | None]) -> dict[str, bytes | None]:
    return {p: _bytes(v) for p, v in files.items()}


def _digest(domain: bytes, hashes: Mapping[str, bytes]) -> str:
    h = hashlib.sha256(domain)
    for name, sig in sorted(hashes.items()):
        h.update(os.fsencode(name) + b"\0" + sig)
    return h.hexdigest()


def _module(path: str) -> str:
    return "sglang." + path[:-3].replace("/", ".").removesuffix(".__init__")


def _atomic_write(target: Path, data: bytes) -> None:
    """Write via tempfile + os.replace so hardlinks are broken and readers see full files."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=".live_update_", delete=False
    ) as f:
        try:
            f.write(data)
            f.close()
            os.replace(f.name, target)
        finally:
            Path(f.name).unlink(missing_ok=True)


def _reflink_or_copy(src: str, dst: str) -> str:
    """Copy with Linux CoW reflink (FICLONE) when supported, never sharing a mutable inode."""
    try:
        import fcntl

        _FICLONE = 0x40049409
        with open(src, "rb") as sf, open(dst, "wb") as df:
            fcntl.ioctl(df.fileno(), _FICLONE, sf.fileno())
        shutil.copystat(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def import_bindings(node):
    if isinstance(node, ast.ImportFrom):
        module = "." * node.level + (node.module or "")
        for a in node.names:
            yield a.asname or a.name, module, a.name
    elif isinstance(node, ast.Import):
        for a in node.names:
            yield a.asname or a.name.partition(".")[0], a.name, None


def strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and ast.get_docstring(node, clean=False) is not None
        ):
            del node.body[0]


class _SourceTreeWatch:
    """Fast Linux inotify invalidation so unchanged trees skip full rescans."""

    def __init__(self):
        self._poll = None
        try:
            import ctypes
            import select

            libc = ctypes.CDLL(None)
            self._add = libc.inotify_add_watch
            self._fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
            if self._fd >= 0:
                weakref.finalize(self, os.close, self._fd)
                self._poll = select.poll()
                self._poll.register(self._fd, select.POLLIN)
        except (AttributeError, ImportError, OSError):
            self._poll = None

    def add(self, directory: str) -> None:
        mask = 0x002 | 0x004 | 0x008 | 0x040 | 0x080 | 0x100 | 0x200 | 0x400 | 0x800
        if (
            self._poll is not None
            and self._add(self._fd, os.fsencode(directory), mask) < 0
        ):
            self._poll = None

    def unchanged(self) -> bool:
        return self._poll is not None and not self._poll.poll(0)


class SourceTree:
    def __init__(self, root: str):
        if Path(root).is_symlink():
            raise InvalidSourcePathError(root)
        self._root = Path(root).resolve()
        self.root = str(self._root)
        self._cache: dict[str, tuple[tuple[int, int, int, int], bytes]] = {}
        self._manifest: tuple[str, dict[str, bytes]] | None = None
        self._watch: _SourceTreeWatch | None = None
        self._scratch = None
        self._origin: SourceTree | None = None
        self._base: SourceTree | None = None
        self._origin_digest: str | None = None
        self._expected: dict[str, bytes] | None = None
        self._patch: Mapping[str, bytes | None] = {}
        self._discarded = False

    @classmethod
    def copy_from(cls, package_root: str | Path, dest_root: str | Path) -> SourceTree:
        src = Path(package_root).resolve()
        dst = cls(str(dest_root))
        if dst._root.is_relative_to(src) or (
            dst._root.exists() and any(dst._root.iterdir())
        ):
            raise FileExistsError(dst.root)

        def ignore(directory, names):
            out = set()
            for name in names:
                p = Path(directory, name)
                if _ignored(name) or (
                    p.is_symlink()
                    and not (p.resolve().is_relative_to(src) and p.is_file())
                ):
                    out.add(name)
            return out

        shutil.copytree(
            src,
            dst.root,
            ignore=ignore,
            copy_function=_reflink_or_copy,
            dirs_exist_ok=True,
        )
        return dst

    def _target(self, path: str) -> Path:
        if self._discarded:
            raise RuntimeError("Discarded candidate")
        target = self._root
        for part in validate_rel_path(path).split("/"):
            if target.is_symlink() or (target.exists() and not target.is_dir()):
                raise InvalidSourcePathError(path)
            target /= part
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise InvalidSourcePathError(path)
        return target

    def _scan(self):
        self._watch = None
        if self._discarded or not self._root.is_dir() or self._root.is_symlink():
            raise InvalidSourcePathError(self.root)
        watch = _SourceTreeWatch()
        stack = [(self.root, "")]
        while stack:
            directory, prefix = stack.pop()
            watch.add(directory)
            with os.scandir(directory) as entries:
                for e in entries:
                    if _ignored(e.name):
                        continue
                    rel = prefix + e.name
                    if e.is_symlink():
                        raise InvalidSourcePathError(rel)
                    if e.is_dir():
                        stack.append((e.path, rel + "/"))
                    elif e.is_file():
                        yield validate_rel_path(rel), e
                    else:
                        raise InvalidSourcePathError(rel)
        self._watch = watch

    def _index_file(self, entry):
        path, e = entry
        st = e.stat(follow_symlinks=False)
        stamp = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        cached = self._cache.get(path)
        if cached and cached[0] == stamp:
            return path, cached
        data = Path(e.path).read_bytes()
        return path, (stamp, hashlib.sha256(data).digest())

    def _index(self):
        files = list(self._scan())
        if len(files) < 512:
            return dict(map(self._index_file, files))
        with ThreadPoolExecutor(max_workers=16) as executor:
            return dict(executor.map(self._index_file, files))

    def manifest(self) -> tuple[str, dict[str, bytes]]:
        if self._base is not None:
            self.verify_staged()
            if self._manifest is not None:
                return self._manifest[0], self._manifest[1].copy()
            hashes = self._expected.copy()
            for path, data in self._patch.items():
                if data is None:
                    hashes.pop(path, None)
                else:
                    hashes[path] = hashlib.sha256(data).digest()
        else:
            try:
                index = self._index()
            except BaseException:
                self._watch = None
                raise
            self._cache = index
            hashes = {path: sig for path, (_, sig) in index.items()}
        self._manifest = _digest(b"tree", hashes), hashes
        return self._manifest[0], hashes.copy()

    def _current(self) -> tuple[str, dict[str, bytes]]:
        if self._manifest is None or not self._watch or not self._watch.unchanged():
            self.manifest()
        return self._manifest

    def digest(self) -> str:
        return self.manifest()[0]

    def forward_digest(self) -> str:
        hashes = (self.manifest() if self._base else self._current())[1]
        return _digest(
            b"forward",
            {
                p: sig
                for p, sig in hashes.items()
                if p.startswith(FORWARD_BOUNDARY_PREFIXES)
            },
        )

    def read(self, path: str) -> str | None:
        raw = self.read_bytes(path)
        return None if raw is None else raw.decode("utf-8")

    def read_bytes(self, path: str) -> bytes | None:
        fp = self._target(path)
        if self._base is not None and path in self._patch:
            return self._patch[path]
        data = fp.read_bytes() if fp.exists() else None
        if self._base is not None:
            sig = hashlib.sha256(data).digest() if data is not None else None
            if sig != self._expected.get(path):
                raise StaleTreeError(path)
        return data

    def read_all_bytes(self) -> dict[str, bytes]:
        return {p: self.read_bytes(p) for p in self.manifest()[1]}

    def _preflight(self, files: Mapping[str, bytes | None], base_digest: str | None):
        if self._origin is not None or self._discarded:
            raise RuntimeError("Read-only candidate")
        for path, data in files.items():
            self._target(path)
            if data is not None and not isinstance(data, bytes):
                raise TypeError(f"Expected bytes for {path}")
            if any(str(parent) in files for parent in Path(path).parents):
                raise InvalidSourcePathError(path)
        if base_digest is not None:
            current, hashes = self._current()
            if current != base_digest:
                raise StaleTreeError("Stale base_digest")
            return hashes
        return None

    def stage_for_plan(
        self, files: Mapping[str, bytes | None], base_digest: str
    ) -> SourceTree:
        if not base_digest:
            raise StaleTreeError("Missing base_digest")
        view = SourceTree(self.root)
        files = dict(files)
        view._expected = self._preflight(files, base_digest)
        view._patch = MappingProxyType(
            {
                p: data
                for p, data in files.items()
                if view._expected.get(p)
                != (hashlib.sha256(data).digest() if data is not None else None)
            }
        )
        view._base = self
        view._origin = self
        return view

    def stage(self, files: Mapping[str, str | None], base_digest: str) -> SourceTree:
        return self.stage_bytes(_encode(files), base_digest)

    def stage_bytes(
        self, files: Mapping[str, bytes | None], base_digest: str
    ) -> SourceTree:
        preview = self.stage_for_plan(files, base_digest)
        scratch = tempfile.TemporaryDirectory(
            prefix=".live_update_", dir=self._root.parent
        )
        try:
            tree = self.copy_from(self.root, scratch.name)
            tree.write_bytes(preview._patch, base_digest)
            tree._scratch = scratch
            tree._origin = self
            tree._origin_digest = base_digest
            tree._patch = preview._patch
            tree._expected = preview.manifest()[1]
            tree.verify_staged()
            return tree
        except BaseException:
            scratch.cleanup()
            raise

    def active_paths(self):
        return (self._origin or self)._current()[1].keys()

    def active_digest(self) -> str:
        return (self._origin or self)._current()[0]

    def verify_changes(self, changes, *, pinned: bool = False) -> None:
        if self._origin is None and not pinned:
            return
        active = self._origin or self
        for path, change in changes.items():
            if active.read_bytes(path) != _bytes(change.old):
                raise StaleTreeError(path)
        if (
            self._origin
            and _encode({p: c.new for p, c in changes.items()}) != self._patch
        ):
            raise StaleTreeError("Candidate differs from requested changes")

    def verify_staged(self) -> None:
        if self._discarded:
            raise RuntimeError("Discarded candidate")
        if self._origin_digest and self.active_digest() != self._origin_digest:
            raise StaleTreeError("Active tree changed after staging")
        if self._expected is not None:
            current = (self._base or self)._current()[1]
            if current != self._expected:
                raise StaleTreeError("Staged source changed")

    def discard_staged(self) -> None:
        if self._expected is None:
            raise RuntimeError("Cannot discard active tree")
        if self._scratch:
            self._scratch.cleanup()
        self._discarded = True

    def _invalidate_pyc_for(self, target: Path) -> None:
        cache = target.parent / "__pycache__"
        if target.suffix == ".py" and cache.is_dir() and not cache.is_symlink():
            for fp in cache.iterdir():
                if fp.name.startswith(target.stem + ".") and fp.suffix in BYTECODE:
                    fp.unlink(missing_ok=True)

    def _replace(self, target: Path, data: bytes | None) -> None:
        self._manifest = None
        if data is None:
            target.unlink(missing_ok=True)
            for parent in target.parents:
                if parent == self._root:
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break
        else:
            _atomic_write(target, data)
        self._invalidate_pyc_for(target)

    def write(
        self, files: Mapping[str, str | None], base_digest: str | None = None
    ) -> dict[str, str | None]:
        undo = {p: self.read(p) for p in files}
        self.write_bytes(_encode(files), base_digest)
        return undo

    def write_bytes(
        self,
        files: Mapping[str, bytes | None],
        base_digest: str | None = None,
        *,
        expected_digest: str | None = None,
    ) -> dict[str, bytes | None]:
        self._preflight(files, base_digest)
        undo = {p: self.read_bytes(p) for p in files}
        applied = []
        try:
            for p, data in files.items():
                applied.append(p)
                self._replace(self._target(p), data)
            importlib.invalidate_caches()
            if expected_digest is not None and self.active_digest() != expected_digest:
                raise StaleTreeError("Published source digest mismatch")
        except BaseException as exc:
            failures = []
            for p in reversed(applied):
                try:
                    self._replace(self._target(p), undo[p])
                except Exception as failure:  # noqa: BLE001 - attempt every undo
                    failures.append((p, str(failure)))
            if expected_digest is not None:
                try:
                    importlib.invalidate_caches()
                    if self.active_digest() != base_digest:
                        raise StaleTreeError("Restored source digest mismatch")
                except Exception as failure:
                    failures.append(("verification", str(failure)))
            if failures:
                raise SourceRollbackFailedError(
                    f"Source rollback failed {failures}"
                ) from exc
            raise
        return undo
