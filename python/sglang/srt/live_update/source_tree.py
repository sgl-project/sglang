"""Engine-owned source, atomic writes and a read-only, digest-pinned planning view."""

from __future__ import annotations

import ast
import hashlib
import importlib
import os
import posixpath
import re
import shutil
import tempfile
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from importlib.util import resolve_name
from pathlib import Path
from types import MappingProxyType

# Each distinct edit can retain a whole source file or its parsed facts.
EDIT_CACHE_SIZE = 128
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
WEIGHT_BOUNDARY_PREFIXES = (
    "srt/configs/",
    "srt/models/",
    "srt/model_loader/",
    "srt/weight_cache/",
    "srt/layers/quantization/",
    "srt/layers/moe/utils.py",
    "srt/layers/modelopt_utils.py",
    "srt/layers/communication/kda_dwdp/",
    "srt/hf_transformers/config.py",
    "srt/model_executor/weight_checker.py",
    "srt/lora/",
    "srt/layers/moe/paged_experts/",
    "srt/layers/offloader.py",
    "srt/layers/ple_host_table.py",
    "srt/model_executor/model_runner_components/weight_",
    "kernels/ops/quantization/",
)
WEIGHT_PRODUCER_PREFIXES = tuple(
    p for p in WEIGHT_BOUNDARY_PREFIXES if p != "srt/models/"
)
FORWARD_BOUNDARY_PREFIXES = ("srt/", "kernels/")


class InvalidSourcePathError(ValueError):
    """Not a canonical package file."""


class StaleTreeError(RuntimeError):
    """Source changed since the transaction began."""


class SourceRollbackFailedError(RuntimeError):
    """Partial publication followed by a failed restore."""


def _ignored(name):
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


def _bytes(value):
    return value.encode("utf-8", "surrogateescape") if isinstance(value, str) else value


def _content_digest(data):
    return hashlib.sha256(data).digest() if data is not None else None


def _encode(files):
    return {p: _bytes(v) for p, v in files.items()}


def _atomic_write(target: Path, data: bytes):
    """Publish an entire file in its own directory. A failed publish must leave no candidate behind."""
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


def _digest(domain, hashes):
    h = hashlib.sha256(domain)
    for name, sig in sorted(hashes.items()):
        h.update(os.fsencode(name) + b"\0" + sig)
    return h.hexdigest()


def _module(path):
    return "sglang." + path[:-3].replace("/", ".").removesuffix(".__init__")


def _absolute(path, module):
    if not module.startswith("."):
        return module
    base = _module(path)
    try:
        return resolve_name(
            module, base if path.endswith("/__init__.py") else base.rpartition(".")[0]
        )
    except ImportError:
        return ""


NATIVE = (".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc")


def native_paths(path, name):
    """Resolve quoted relative includes and the JIT compiler's search roots."""
    for root in (
        posixpath.dirname(path),
        "kernels/jit/include",
        "kernels/jit/csrc",
        "kernels/jit",
        "",
    ):
        yield posixpath.normpath(posixpath.join(root, name))


def import_bindings(node):
    if isinstance(node, ast.ImportFrom):
        module = "." * node.level + (node.module or "")
        for a in node.names:
            yield a.asname or a.name, module, a.name
    elif isinstance(node, ast.Import):
        for a in node.names:
            yield a.asname or a.name.partition(".")[0], a.name, None


# The index supplies candidates only. Resolve the actual use in the AST on demand.
_IMPORT = re.compile(
    rb"\b(?:from[ \t]+([.\w]+)[ \t]+)?import\b[ \t]*(\([^)]*\)|[^\n#;]+)"
)
_SOURCE = re.compile(rb"""['"]([^'"\n]*\.(?:cuh?|h|hpp|cpp|cc))['"]""")
_ENV = re.compile(rb"""[.'"]([A-Z][A-Z0-9_]+)\b""")


def native_keys(path, literal):
    if "{" in literal:
        directory = literal.partition("{")[0].rpartition("/")[0]
        yield from ("dir:" + d for d in native_paths(path, directory))
    elif "/" not in literal:
        yield "file:" + literal
    else:
        yield from native_paths(path, literal)


def _imports(path, data):
    if path.endswith(NATIVE) and not path.startswith("kernels/aot/"):
        for raw in re.findall(rb'(?m)^\s*#\s*include\s*[<"]([^>"]+)[>"]', data):
            yield from native_paths(path, os.fsdecode(raw))
    if not path.endswith(".py"):
        return
    if b"import" in data:
        flat = data.replace(b"\\\r\n", b" ").replace(b"\\\n", b" ")
        for src, items in _IMPORT.findall(flat):
            if items.startswith(b"("):
                items = re.sub(rb"#[^\n]*", b"", items[1:-1])
            prefix = _absolute(path, os.fsdecode(src)) + "." if src else ""
            for part in items.split(b","):
                if token := part.split():
                    yield prefix + os.fsdecode(token[0])
    if b".cu" in data or b".h" in data or b".cc" in data or b".cpp" in data:
        for raw in _SOURCE.findall(data):
            yield from native_keys(path, os.fsdecode(raw))
    for name in _ENV.findall(data):
        yield "env:" + name.decode("ascii")


def _reverse_imports(cache):
    importers = defaultdict(set)
    for path, (_, _, targets) in cache.items():
        for target in targets:
            importers[target].add(path)
    return MappingProxyType({k: frozenset(v) for k, v in importers.items()})


class _SourceTreeWatch:
    """Local writes, watch loss and queue overflow all invalidate the index."""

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
            self._poll = None  # Rescan when notifications are unavailable.

    def add(self, directory):
        # Linux inotify: modify, attrib, close-write, moves, creates, deletes.
        mask = 0x002 | 0x004 | 0x008 | 0x040 | 0x080 | 0x100 | 0x200 | 0x400 | 0x800
        if (
            self._poll is not None
            and self._add(self._fd, os.fsencode(directory), mask) < 0
        ):
            self._poll = None

    def unchanged(self):
        return self._poll is not None and not self._poll.poll(0)


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and ast.get_docstring(node, clean=False) is not None
        ):
            del node.body[0]


def _semantic(data):
    try:
        tree = ast.parse(data)
    except (ValueError, SyntaxError, UnicodeError):
        return hashlib.sha256(data).digest()
    strip_docstrings(tree)
    return hashlib.sha256(ast.dump(tree).encode()).digest()


class SourceTree:
    def __init__(self, root: str):
        if Path(root).is_symlink():
            raise InvalidSourcePathError(root)
        self._root = Path(root).resolve()
        self.root = str(self._root)
        self._cache = {}
        self._manifest = None
        self._semantic_cache = OrderedDict()
        self._importers = None
        self._watch = None
        self._analyses = OrderedDict()
        self._edit_analyses = OrderedDict()
        self._last_patch = None
        self._scratch = None
        self._origin = None
        self._base = None
        self._origin_digest = None
        self._expected = None
        self._patch = {}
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
            for name in names:
                p = Path(directory, name)
                if _ignored(name) or (
                    p.is_symlink()
                    and not (p.resolve().is_relative_to(src) and p.is_file())
                ):
                    yield name

        shutil.copytree(
            src, dst.root, ignore=lambda d, n: set(ignore(d, n)), dirs_exist_ok=True
        )
        return dst

    def _target(self, path):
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
        # Publish the watch only after a successful walk. A rejected symlink
        # or failed read must not make an older index appear current again.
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
        return path, (
            stamp,
            hashlib.sha256(data).digest(),
            frozenset(_imports(path, data)),
        )

    def _index(self):
        files = list(self._scan())
        if len(files) < 512:
            return dict(map(self._index_file, files))
        with ThreadPoolExecutor(max_workers=16) as executor:
            return dict(executor.map(self._index_file, files))

    def manifest(self) -> tuple[str, dict[str, bytes]]:
        """Cache bytes by inode, size and both timestamps. Never trust mtime alone."""
        if self._base is not None:
            self.verify_staged()
            # The overlay is immutable. Check the base on every read, even on hits.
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
            if self._importers is None or index != self._cache:
                self._importers = _reverse_imports(index)
            self._cache = index
            hashes = {path: value[1] for path, value in index.items()}
        self._manifest = _digest(b"tree", hashes), hashes
        return self._manifest[0], hashes.copy()

    def _current(self):
        # The engine owns the directory. Re-scan on any local write, watch
        # failure or queue overflow. Write preflight uses this same fast path.
        if self._importers is None or not self._watch or not self._watch.unchanged():
            self.manifest()
        return self._manifest

    def base_importers(self):
        base = self._base or self
        base._current()
        return base._importers

    def dependency_analysis(self, path, analyze, source=None):
        """Share only content-derived facts, never path resolution or plan state."""
        base = self._base or self
        sig = (
            base._cache[path][1]
            if source is None
            else hashlib.sha256(_bytes(source)).digest()
        )
        owner = self._origin or self
        cache = owner._analyses if source is None else owner._edit_analyses
        if sig in cache:
            cache.move_to_end(sig)
            return cache[sig]
        if source is None:
            data = self.read_bytes(path)
            if data is None or hashlib.sha256(data).digest() != sig:
                base._importers = None
                raise StaleTreeError(path)
            source = data.decode("utf-8")
        cache[sig] = result = analyze(source)
        # Revisions of the edited files must not evict the shared importers.
        if len(cache) > (2048 if source is None else EDIT_CACHE_SIZE):
            cache.popitem(last=False)
        return result

    def digest(self) -> str:
        return self.manifest()[0]

    def _boundary(self, domain, prefixes):
        hashes = {}
        for path, sig in (self.manifest() if self._base else self._current())[
            1
        ].items():
            if path.startswith(prefixes):
                if domain != b"forward" and path.endswith(".py"):
                    if sig not in self._semantic_cache:
                        self._semantic_cache[sig] = _semantic(self.read_bytes(path))
                        if len(self._semantic_cache) > 2048:
                            self._semantic_cache.popitem(last=False)
                    self._semantic_cache.move_to_end(sig)
                    sig = self._semantic_cache[sig]
                hashes[path] = sig
        return _digest(domain, hashes)

    def weight_digest(self) -> str:
        """Conservative identity for unattested snapshots. Planning uses symbol dependencies."""
        return self._boundary(b"weights", WEIGHT_BOUNDARY_PREFIXES)

    def weight_producer_digest(self):
        return self._boundary(b"producers", WEIGHT_PRODUCER_PREFIXES)

    def forward_digest(self) -> str:
        return self._boundary(b"forward", FORWARD_BOUNDARY_PREFIXES)

    def read(self, path: str) -> str | None:
        raw = self.read_bytes(path)
        return None if raw is None else raw.decode("utf-8")

    def read_bytes(self, path: str) -> bytes | None:
        fp = self._target(path)
        if self._base is not None and path in self._patch:
            return self._patch[path]
        data = fp.read_bytes() if fp.exists() else None
        if self._base is not None and _content_digest(data) != self._expected.get(path):
            raise StaleTreeError(path)
        return data

    def read_all_bytes(self) -> dict[str, bytes]:
        return {p: self.read_bytes(p) for p in self.manifest()[1]}

    def _preflight(self, files, base_digest):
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

    def stage_for_plan(
        self, files: Mapping[str, bytes | None], base_digest: str
    ) -> SourceTree:
        """Overlay only modified bytes. No filesystem clone, links or scratch files."""
        if not base_digest:
            raise StaleTreeError("Missing base_digest")
        view = SourceTree(self.root)
        files = dict(files)
        view._expected = self._preflight(files, base_digest)
        view._patch = MappingProxyType(
            {
                p: data
                for p, data in files.items()
                if view._expected.get(p) != _content_digest(data)
            }
        )
        view._base = self
        view._origin = self
        view._semantic_cache = self._semantic_cache
        return view

    def stage(self, files: Mapping[str, str | None], base_digest: str) -> SourceTree:
        return self.stage_bytes(_encode(files), base_digest)

    def stage_bytes(
        self, files: Mapping[str, bytes | None], base_digest: str
    ) -> SourceTree:
        """Materialize only for consumers that need a real directory (e.g. compilers)."""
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

    def active_digest(self):
        return (self._origin or self)._current()[0]

    def verify_changes(self, changes, *, pinned=False):
        """A plain active tree supplies replay context. Transactions bind both sides."""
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

    def _invalidate_pyc_for(self, target):
        cache = target.parent / "__pycache__"
        if target.suffix == ".py" and cache.is_dir() and not cache.is_symlink():
            for fp in cache.iterdir():
                if fp.name.startswith(target.stem + ".") and fp.suffix in BYTECODE:
                    fp.unlink(missing_ok=True)

    def _replace(self, target, data):
        self._importers = None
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
        undo = {p: self.read(p) for p in files}  # reject binary before mutation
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
            # Keep the undo bytes until the post-write scan has succeeded.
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
