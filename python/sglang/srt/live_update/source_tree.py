"""The engine-owned copy of the sglang source tree (Part 1.2, 2.3, 2.4).

With ``--enable-live-update`` the engine imports from its own copy, never from
the files being edited: an edit reaches the engine only through a transaction,
and a warm restart starts the ranks from the tree the engine committed.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Optional

_IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
    }
)
_IGNORED_SUFFIXES = (".pyc", ".pyo", ".pyd")

WEIGHT_BOUNDARY_PREFIXES: tuple[str, ...] = (
    "srt/configs/",
    "srt/layers/quantization/",
    "srt/model_loader/",
    "srt/models/",
    "srt/weight_cache/",
)
FORWARD_BOUNDARY_PREFIXES: tuple[str, ...] = (
    "kernels/",
    "srt/",
)


class InvalidSourcePathError(ValueError):
    """Path is empty, absolute, traverses ``..``, or crosses a symlink."""


class StaleTreeError(RuntimeError):
    """The tree digest no longer matches the caller's ``base_digest``."""


def validate_rel_path(path: str) -> str:
    """Validate and normalize a relative POSIX path inside ``SourceTree.root``."""
    if not isinstance(path, str) or not path or "\x00" in path or "\\" in path:
        raise InvalidSourcePathError(f"Invalid source path: {path!r}")
    if path.startswith("/") or path.endswith("/"):
        raise InvalidSourcePathError(
            f"Path must be relative to root without leading/trailing '/': {path!r}"
        )
    parts = path.split("/")
    if any(
        not p
        or p in (".", "..")
        or p in _IGNORED_DIR_NAMES
        or p.startswith(".live_update_")
        for p in parts
    ):
        raise InvalidSourcePathError(f"Disallowed path segment in {path!r}")
    norm = PurePosixPath(*parts).as_posix()
    if norm.endswith(_IGNORED_SUFFIXES):
        raise InvalidSourcePathError(f"Bytecode artifact path refused: {path!r}")
    return norm


def _strip_docstrings(node: ast.AST) -> None:
    """Remove docstrings in place while preserving every executable AST node."""
    for sub in ast.walk(node):
        if isinstance(
            sub, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                sub.body
                and isinstance(sub.body[0], ast.Expr)
                and isinstance(sub.body[0].value, ast.Constant)
                and isinstance(sub.body[0].value.value, str)
            ):
                sub.body = sub.body[1:] or [ast.Pass()]


def _normalized_python_digest(raw: bytes) -> bytes:
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError):
        return b"raw:" + hashlib.sha256(raw).digest()
    _strip_docstrings(tree)
    dumped = ast.dump(tree, include_attributes=False).encode("utf-8")
    return b"ast:" + hashlib.sha256(dumped).digest()


def _copy_independent_file(src: str, dst: str) -> None:
    """Copy a regular file (dereferencing internal symlinks, never hardlinking)."""
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst)
    shutil.copymode(src, dst)


def _link_or_copy(src: str, dst: str) -> None:
    """Fast hardlink clone reserved strictly for private staging copies."""
    try:
        os.link(src, dst, follow_symlinks=True)
    except OSError:
        _copy_independent_file(src, dst)


def _remove_tree_files(target_dir: Path) -> None:
    """Remove a staging directory created by ``SourceTree.stage``."""
    if not target_dir.exists():
        return
    for cur, dirs, files in os.walk(target_dir, topdown=False, followlinks=False):
        cur_p = Path(cur)
        for fname in files:
            (cur_p / fname).unlink(missing_ok=True)
        for dname in dirs:
            dp = cur_p / dname
            if dp.is_symlink():
                dp.unlink(missing_ok=True)
            else:
                dp.rmdir()
    target_dir.rmdir()


class _StagedIndexOverlay:
    """Share unchanged parent-file parse facts while isolating candidate-only writes."""

    __slots__ = ("_parent", "_shared_keys", "_local")

    def __init__(
        self, parent: dict[str, tuple[bytes, object]], shared_keys: frozenset[str]
    ) -> None:
        self._parent = parent
        self._shared_keys = shared_keys
        self._local: dict[str, tuple[bytes, object]] = {}

    def get(self, key: str, default=None):
        if key in self._local:
            return self._local[key]
        if key in self._shared_keys:
            return self._parent.get(key, default)
        return default

    def __setitem__(self, key: str, value: tuple[bytes, object]) -> None:
        if key in self._shared_keys:
            self._parent[key] = value
        else:
            self._local[key] = value

    def pop(self, key: str, default=None):
        return self._local.pop(key, default)


# One signature per path: (stat_key, raw_sha, optional_sem_sig).
# sem_sig is computed lazily for weight/forward digests and reused whenever
# raw_sha matches, so os.link()/os.unlink() ctime bumps during staging never
# re-trigger AST parsing across unchanged files while st_ctime_ns still catches
# same-mtime same-size in-place overwrites.
_SignatureCache = dict[str, tuple[tuple[int, int, int, int], bytes, bytes | None]]


_TREE_DOMAIN = b"sglang-source-tree-v1\n"
_WEIGHT_DOMAIN = b"sglang-weight-boundary-v1\n"
_FORWARD_DOMAIN = b"sglang-forward-boundary-v1\n"


class _PlanView:
    """One read-only candidate for the built-in planner. No filesystem to publish."""

    def __init__(
        self, tree: SourceTree, changes: dict[str, bytes], base_digest: str
    ) -> None:
        self.base_root = tree._root
        self.files: dict[str, tuple[bytes, Path | bytes]] = {}
        live = hashlib.sha256(_TREE_DOMAIN)
        target = live.copy()
        weights = hashlib.sha256(_WEIGHT_DOMAIN)
        forward = hashlib.sha256(_FORWARD_DOMAIN)
        for rel, fp in tree._iter_tracked_files():
            is_weight = rel.startswith(WEIGHT_BOUNDARY_PREFIXES)
            is_forward = rel.startswith(FORWARD_BOUNDARY_PREFIXES)
            need_sem = is_weight or is_forward
            size, sha, sem = tree._file_signatures(rel, fp, need_sem=need_sem)
            _add_file(live, rel, size, sha)
            data = changes.get(rel)
            if data is not None:
                size, sha = len(data), hashlib.sha256(data).digest()
                if need_sem:
                    sem = _semantic_signature(rel, data, sha)
            _add_file(target, rel, size, sha)
            if is_weight:
                _add_boundary(weights, rel, sem)
            if is_forward:
                _add_boundary(forward, rel, sem)
            self.files[rel] = (sha, data if data is not None else fp)

        current = live.hexdigest()
        if current != base_digest or not changes.keys() <= self.files.keys():
            raise StaleTreeError(
                f"stale base_digest {base_digest!r} or missing file; current {current!r}"
            )
        self.file_cache = _StagedIndexOverlay(
            tree._file_index_cache, frozenset(self.files.keys() - changes.keys())
        )
        self._digest = target.hexdigest()
        self._weights = weights.hexdigest()
        self._forward = forward.hexdigest()

    def digest(self) -> str:
        return self._digest

    def weight_digest(self) -> str:
        return self._weights

    def forward_digest(self) -> str:
        return self._forward

    def discard_staged(self) -> None:
        self.files.clear()


def _semantic_signature(rel: str, data: bytes, raw_sha: bytes) -> bytes:
    if rel.endswith(".py"):
        return _normalized_python_digest(data)
    return b"bin:" + raw_sha


def _add_file(h, rel: str, size: int, sha: bytes) -> None:
    h.update(f"{len(rel)}:{rel}:{size}:".encode())
    h.update(sha)
    h.update(b"\n")


def _add_boundary(h, rel: str, sem: bytes | None) -> None:
    assert sem is not None
    h.update(f"{len(rel)}:{rel}:".encode())
    h.update(sem)
    h.update(b"\n")


class SourceTree:
    def __init__(
        self,
        root: str,
        *,
        _is_staged: bool = False,
        _sig_cache: Optional[_SignatureCache] = None,
    ):
        # The engine's copy of the sglang package directory.
        root_path = Path(root)
        if root_path.is_symlink():
            raise InvalidSourcePathError(
                f"SourceTree root cannot be a symlink: {root!r}"
            )
        self._root = root_path.resolve()
        self.root = str(self._root)
        self._is_staged = _is_staged
        # Reuse content-checked parse results across disposable staging trees.
        # Only one entry per relative path. Plan builds fresh reverse edges.
        self._file_index_cache: dict[str, tuple[bytes, object]] = {}
        self._sig_cache: _SignatureCache = (
            dict(_sig_cache) if _sig_cache is not None else {}
        )

    @classmethod
    def _clone_tree(
        cls,
        src_root: Path,
        dst_root: Path,
        *,
        use_hardlinks: bool,
        is_staged: bool = False,
        sig_cache: Optional[_SignatureCache] = None,
    ) -> SourceTree:
        src = src_root.resolve()
        if dst_root.exists() and any(dst_root.iterdir()):
            raise FileExistsError(
                f"Destination source tree already non-empty: {dst_root}"
            )

        def _ignore(_dir: str, names: list[str]) -> set[str]:
            ignored: set[str] = set()
            cur = Path(_dir)
            for name in names:
                if (
                    name in _IGNORED_DIR_NAMES
                    or name.startswith(".live_update_")
                    or name.endswith(_IGNORED_SUFFIXES)
                ):
                    ignored.add(name)
                    continue
                cand = cur / name
                if cand.is_symlink():
                    try:
                        resolved = cand.resolve(strict=True)
                        resolved.relative_to(src)
                        if resolved.is_dir():
                            ignored.add(name)
                    except (OSError, ValueError):
                        ignored.add(name)
            return ignored

        copy_fn = _link_or_copy if use_hardlinks else _copy_independent_file
        shutil.copytree(
            src,
            dst_root,
            symlinks=False,
            ignore=_ignore,
            dirs_exist_ok=True,
            copy_function=copy_fn,
        )
        return cls(str(dst_root), _is_staged=is_staged, _sig_cache=sig_cache)

    @classmethod
    def copy_from(cls, package_root: str | Path, dest_root: str | Path) -> SourceTree:
        """Populate an independent ``dest_root`` copy from ``package_root``.

        Always copies regular file bytes (dereferencing in-repo symlinks and
        never hardlinking ``package_root``), so in-place saves in the developer
        checkout cannot alter the engine's tree outside a transaction.
        """
        return cls._clone_tree(Path(package_root), Path(dest_root), use_hardlinks=False)

    def _checked_target(self, rel_path: str) -> tuple[str, Path]:
        norm = validate_rel_path(rel_path)
        cur = self._root
        for part in norm.split("/"):
            cur = cur / part
            if os.path.islink(cur):
                raise InvalidSourcePathError(
                    f"Symlink refused inside source tree: {rel_path!r}"
                )
        resolved_parent = cur.parent.resolve()
        if not resolved_parent.is_relative_to(self._root):
            raise InvalidSourcePathError(f"Path escapes source tree root: {rel_path!r}")
        return norm, cur

    def _iter_tracked_files(self) -> Iterable[tuple[str, Path]]:
        if not self._root.is_dir():
            raise FileNotFoundError(f"SourceTree root does not exist: {self.root}")
        entries: list[tuple[str, Path]] = []
        # Keep the directory-entry type information until after filtering. Calling
        # Path.is_symlink() and relative_to() for every file dominated hot scans.
        todo = [(str(self._root), "")]
        while todo:
            directory, prefix = todo.pop()
            with os.scandir(directory) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".live_update_"):
                        continue
                    rel = prefix + name
                    if entry.is_dir():
                        if name not in _IGNORED_DIR_NAMES and not entry.is_symlink():
                            todo.append((entry.path, rel + "/"))
                    elif not name.endswith(_IGNORED_SUFFIXES):
                        if entry.is_symlink():
                            raise InvalidSourcePathError(
                                f"Symlink found inside source tree: {entry.path}"
                            )
                        entries.append((rel, Path(entry.path)))
        entries.sort(key=lambda item: item[0])
        return entries

    def _file_signatures(
        self, rel: str, fp: Path, *, need_sem: bool = False
    ) -> tuple[int, bytes, Optional[bytes]]:
        st = fp.stat()
        key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        cached = self._sig_cache.get(rel)
        if (
            cached is not None
            and cached[0] == key
            and (not need_sem or cached[2] is not None)
        ):
            return st.st_size, cached[1], cached[2]
        data = fp.read_bytes()
        raw_sha = hashlib.sha256(data).digest()
        sem_sig: Optional[bytes] = (
            cached[2] if cached is not None and cached[1] == raw_sha else None
        )
        if need_sem and sem_sig is None:
            sem_sig = _semantic_signature(rel, data, raw_sha)
        self._sig_cache[rel] = (key, raw_sha, sem_sig)
        return len(data), raw_sha, sem_sig

    def digest(self) -> str:
        """Content digest of the tree; a commit names the digest it is based on."""
        h = hashlib.sha256(_TREE_DOMAIN)
        for rel, fp in self._iter_tracked_files():
            size, raw_sha, _ = self._file_signatures(rel, fp, need_sem=False)
            _add_file(h, rel, size, raw_sha)
        return h.hexdigest()

    def weight_digest(self) -> str:
        """Conservative AST/binary digest of ``WEIGHT_BOUNDARY_PREFIXES`` (Part 2.3).

        Strips only comments and docstrings, preserving all helper and loader
        bodies so helper changes (such as MoE parameter-mapping functions) are
        never missed.
        """
        h = hashlib.sha256(_WEIGHT_DOMAIN)
        for rel, fp in self._iter_tracked_files():
            if not rel.startswith(WEIGHT_BOUNDARY_PREFIXES):
                continue
            _, _, sem_sig = self._file_signatures(rel, fp, need_sem=True)
            _add_boundary(h, rel, sem_sig)
        return h.hexdigest()

    def forward_digest(self) -> str:
        """Digest of the forward and kernel boundary (Foundry archive key, Part 2.4)."""
        h = hashlib.sha256(_FORWARD_DOMAIN)
        for rel, fp in self._iter_tracked_files():
            if not rel.startswith(FORWARD_BOUNDARY_PREFIXES):
                continue
            _, _, sem_sig = self._file_signatures(rel, fp, need_sem=True)
            _add_boundary(h, rel, sem_sig)
        return h.hexdigest()

    def read(self, path: str) -> Optional[str]:
        """The exact UTF-8 text of ``path`` (preserving CRLF), or None if absent."""
        _, fp = self._checked_target(path)
        if not fp.is_file():
            return None
        return fp.read_bytes().decode("utf-8")

    def read_bytes(self, path: str) -> Optional[bytes]:
        """The exact raw bytes of ``path``, or None if absent."""
        _, fp = self._checked_target(path)
        if not fp.is_file():
            return None
        return fp.read_bytes()

    def read_all_bytes(self) -> dict[str, bytes]:
        """Snapshot raw bytes of every tracked file (including binary artifacts)."""
        return {rel: fp.read_bytes() for rel, fp in self._iter_tracked_files()}

    def stage(
        self, files: Mapping[str, Optional[str]], base_digest: str
    ) -> SourceTree:
        """Apply ``files`` into a scratch copy without mutating ``self``."""
        normalized = self._validate_text_patch(files)
        return self.stage_bytes(
            {
                k: (v.encode("utf-8") if v is not None else None)
                for k, v in normalized.items()
            },
            base_digest=base_digest,
        )

    def stage_for_plan(
        self, files: Mapping[str, bytes | None], base_digest: str
    ) -> SourceTree | _PlanView:
        """Overlay existing files only. Keep filesystem semantics for add/delete."""
        normalized = self._validate_bytes_patch(files)
        changes = {}
        for rel, data in normalized.items():
            if data is None or not (self._root / rel).is_file():
                return self.stage_bytes(normalized, base_digest=base_digest)
            changes[rel] = data
        return _PlanView(self, changes, base_digest)

    def stage_bytes(
        self, files: Mapping[str, Optional[bytes]], base_digest: str
    ) -> SourceTree:
        """Apply raw-byte ``files`` into a hardlink-backed scratch copy."""
        normalized = self._validate_bytes_patch(files)
        current = self.digest()
        if current != base_digest:
            raise StaleTreeError(
                f"stale base_digest {base_digest!r} != current {current!r}"
            )
        stage_dir = Path(
            tempfile.mkdtemp(prefix=".live_update_stage_", dir=str(self._root.parent))
        )
        try:
            staged = SourceTree._clone_tree(
                self._root,
                stage_dir,
                use_hardlinks=True,
                is_staged=True,
                sig_cache=self._sig_cache,
            )
            shared_keys = frozenset(self._sig_cache) - set(normalized)
            staged._sig_cache = _StagedIndexOverlay(self._sig_cache, shared_keys)
            staged._file_index_cache = _StagedIndexOverlay(
                self._file_index_cache, shared_keys
            )
            staged.write_bytes(normalized)
            return staged
        except Exception:
            _remove_tree_files(stage_dir)
            raise

    def discard_staged(self) -> None:
        """Delete a scratch tree created by ``stage()``; refuses on non-staged trees."""
        if not self._is_staged:
            raise RuntimeError("discard_staged() may only be called on a staged copy")
        _remove_tree_files(self._root)

    def _validate_text_patch(
        self, files: Mapping[str, Optional[str]]
    ) -> dict[str, Optional[str]]:
        normalized: dict[str, Optional[str]] = {}
        for raw_path, content in files.items():
            if content is not None and not isinstance(content, str):
                raise TypeError(
                    f"File content for {raw_path!r} must be str or None, got {type(content).__name__}"
                )
            norm, _ = self._checked_target(raw_path)
            if norm in normalized and normalized[norm] != content:
                raise InvalidSourcePathError(
                    f"Conflicting duplicate path in patch: {raw_path!r}"
                )
            normalized[norm] = content
        return normalized

    def _validate_bytes_patch(
        self, files: Mapping[str, Optional[bytes]]
    ) -> dict[str, Optional[bytes]]:
        normalized: dict[str, Optional[bytes]] = {}
        for raw_path, content in files.items():
            if content is not None and not isinstance(content, bytes):
                raise TypeError(
                    f"File content for {raw_path!r} must be bytes or None, got {type(content).__name__}"
                )
            norm, _ = self._checked_target(raw_path)
            if norm in normalized and normalized[norm] != content:
                raise InvalidSourcePathError(
                    f"Conflicting duplicate path in patch: {raw_path!r}"
                )
            normalized[norm] = content
        return normalized

    def _invalidate_pyc_for(self, target: Path) -> None:
        if target.suffix != ".py":
            return
        pycache = target.parent / "__pycache__"
        if not pycache.is_dir() or pycache.is_symlink():
            return
        prefix = f"{target.stem}."
        for entry in pycache.iterdir():
            if entry.name.startswith(prefix) and entry.suffix in _IGNORED_SUFFIXES:
                entry.unlink(missing_ok=True)

    def _prune_empty_parents(self, leaf_parent: Path) -> None:
        cur = leaf_parent
        while cur != self._root and cur.is_relative_to(self._root):
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent

    def _apply_one_bytes(
        self, target: Path, content: Optional[bytes], *, on_mutated=None
    ) -> None:
        if content is None:
            if target.is_file():
                target.unlink()
                if on_mutated is not None:
                    on_mutated()
                self._invalidate_pyc_for(target)
                self._prune_empty_parents(target.parent)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".live_update_tmp_", dir=str(target.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            os.replace(tmp_path, target)
            if on_mutated is not None:
                on_mutated()
            self._invalidate_pyc_for(target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def write_bytes(
        self,
        files: Mapping[str, Optional[bytes]],
        base_digest: Optional[str] = None,
    ) -> dict[str, Optional[bytes]]:
        """Write raw-byte ``files`` atomically and return exact raw undo bytes."""
        normalized = self._validate_bytes_patch(files)
        if base_digest is not None:
            current = self.digest()
            if current != base_digest:
                raise StaleTreeError(
                    f"stale base_digest {base_digest!r} != current {current!r}"
                )

        targets = {rel: self._checked_target(rel)[1] for rel in normalized}
        replaced: dict[str, Optional[bytes]] = {
            rel: (fp.read_bytes() if fp.is_file() else None)
            for rel, fp in targets.items()
        }

        applied: list[str] = []
        prev_idx = getattr(self, "_cached_tree_index", None)
        try:
            for rel, content in sorted(normalized.items()):
                self._sig_cache.pop(rel, None)
                if content is None:
                    self._file_index_cache.pop(rel, None)
                self._apply_one_bytes(
                    targets[rel],
                    content,
                    on_mutated=lambda r=rel: applied.append(r),
                )
            importlib.invalidate_caches()
        except Exception as orig_exc:
            self._cached_tree_index = None
            rb_errors: list[str] = []
            for rel in reversed(applied):
                try:
                    self._apply_one_bytes(targets[rel], replaced[rel])
                except Exception as rb_exc:
                    rb_errors.append(f"{rel}: {rb_exc}")
            if rb_errors:
                raise RuntimeError(
                    f"write_bytes failed ({orig_exc}) and rollback failed ({'; '.join(rb_errors)})"
                ) from orig_exc
            raise

        if prev_idx is not None and hasattr(prev_idx, "refresh_files"):
            try:
                prev_idx.refresh_files(list(normalized.keys()))
            except Exception:
                self._cached_tree_index = None
        else:
            self._cached_tree_index = None
        return replaced

    def write(
        self,
        files: Mapping[str, Optional[str]],
        base_digest: Optional[str] = None,
    ) -> dict[str, Optional[str]]:
        """Write UTF-8 ``files`` atomically, None deleting a file, and return what
        they replaced (preserving exact line endings)."""
        normalized = self._validate_text_patch(files)
        # Preflight UTF-8 decodability of existing replaced files BEFORE mutating disk!
        for rel in normalized:
            _, fp = self._checked_target(rel)
            if fp.is_file():
                fp.read_bytes().decode("utf-8")
        raw_undo = self.write_bytes(
            {
                k: (v.encode("utf-8") if v is not None else None)
                for k, v in normalized.items()
            },
            base_digest=base_digest,
        )
        return {
            k: (b.decode("utf-8") if b is not None else None)
            for k, b in raw_undo.items()
        }
