"""Content-addressed builds with rank-local activation and one-step inverses."""

from __future__ import annotations

import ast
import hashlib
import linecache
import sys
import textwrap
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from types import FunctionType

import msgspec

from sglang.srt.live_update import differ, swap
from sglang.srt.live_update.source_tree import SourceTree, _module


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False
    symbols: tuple[str, ...] = ()


class KernelAdapter(ABC):
    """One kernel family (for example SGLang JIT kernels or FlashInfer C++)."""

    family: str = ""

    requires_disk_staging = False

    @abstractmethod
    def owns(self, path: str) -> bool:
        """Whether ``path`` in the engine tree is a source or header of this family."""

    @abstractmethod
    def prepare(
        self,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str],
    ) -> list[KernelBuild]:
        """Build every specialization in ``active_kernels`` affected by ``changed_paths``.

        Runs once in an isolated subprocess from the parent coordinator against
        ``staged_tree``, never duplicated across TP ranks.
        """

    @abstractmethod
    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Switch to ``builds`` on this rank without compiling anything, and return
        the bindings they replaced (including ``is_baseline=True`` defaults):
        activating that list restores the previous kernels on rollback."""

    @abstractmethod
    def verify(self, builds: Sequence[KernelBuild]) -> None:
        """Raise if any specialization in ``builds`` is not bound to ``digest``."""

    def release(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        """Release host/Python-side resources for retired ``builds`` and return
        the ones released.

        Called only for builds that are neither active, kept for rollback, nor
        referenced by any captured CUDA graph. Adapters MUST NOT call
        ``dlclose`` on CUDA shared libraries in-process, because the CUDA
        driver/runtime retains global state for loaded device code; leave CUDA
        ``.so`` modules pinned until a warm restart frees them. Default is a
        no-op returning ``[]``.
        """
        return []


def validate_kernel_builds(builds, *, allow_baseline=False):
    if len({b.name for b in builds}) != len(builds):
        raise RuntimeError("Duplicate kernel bindings")
    for b in builds:
        if not (
            b.name
            and b.family
            and b.digest
            and (allow_baseline if b.is_baseline else b.path)
        ):
            raise RuntimeError(f"Invalid kernel build {b!r}")


def _chain(wrapper):
    while type(wrapper).__name__ in {
        "Autotuner",
        "Heuristics",
        "JITFunction",
        "CachedKernel",
    }:
        yield wrapper
        wrapper = wrapper.fn


def _triton_objects():
    from sglang.srt.live_update.stages import sglang_objects

    registry = getattr(
        sys.modules.get("triton.runtime.jit"), "_triton_jit_function_registry", {}
    )
    objects = {}
    for wrapper in (*sglang_objects(), *registry.values()):
        for item in _chain(wrapper):
            if getattr(item, "__module__", "").startswith("sglang.") or getattr(
                item.fn, "__module__", ""
            ).startswith("sglang."):
                objects[id(item)] = item
    return objects.values()


def _caches(obj):
    for key in ("device_caches", "cache", "kernel_cache"):
        cache = vars(obj).get(key)
        if isinstance(cache, dict):
            yield cache


def snapshot_triton_compiled_kernels():
    # Pin device modules, including the two cache maps in each device tuple.
    return [
        list(cache.values())
        for obj in _triton_objects()
        for cache in _caches(obj)
        if cache
    ]


def _invalidate_triton():
    # Callers may have inlined an edited device helper.
    for obj in _triton_objects():
        for cache in _caches(obj):
            cache.clear()
        for key in ("hash", "_hash"):
            if key in vars(obj):
                setattr(obj, key, None)


def _targets(module, source, symbols):
    codes = swap._codes(module, source)
    defs = dict(differ._functions(ast.parse(source)))
    lines = source.splitlines(keepends=True)
    for name in symbols:
        obj = module
        for part in name.split("."):
            obj = vars(obj)[part]
        chain = list(_chain(obj))
        if (
            not chain
            or not isinstance(fn := chain[-1].fn, FunctionType)
            or vars(module) is not fn.__globals__
        ):
            raise RuntimeError(f"Missing live Triton binding: {name}")
        if fn.__code__.co_freevars != codes[name].co_freevars:
            raise RuntimeError(f"Triton closure mismatch: {name}")
        node = defs[name]
        body = "".join(lines[node.lineno - 1 : node.end_lineno])
        yield chain[-1], fn, codes[name], textwrap.dedent(body)


class TritonKernelAdapter(KernelAdapter):
    """Retain the wrapper, registry identity, launch hooks and autotuner ABI."""

    family = "triton.jit"

    def __init__(self):
        self._saved = {}
        self._active = {}

    def owns(self, path):
        return path.endswith(".py") and path.startswith(("srt/", "kernels/"))

    def prepare(self, staged_tree, changed_paths, active_kernels=()):
        builds = []
        for path in changed_paths:
            raw = staged_tree.read_bytes(path)
            if raw is None or not self.owns(path):
                raise RuntimeError(f"Missing kernel source: {path}")
            compile(raw, path, "exec", dont_inherit=True)
            origin = staged_tree._origin
            old = (origin and origin.read(path)) or ""
            original = dict(differ._functions(ast.parse(old)))
            names = tuple(
                q
                for q, n in differ._functions(ast.parse(raw))
                if set(differ._decorators(n)) & {self.family, "JITFunction"}
                and q in original
                and ast.dump(original[q]) != ast.dump(n)
            )
            if not names:
                raise RuntimeError(f"No Triton definitions: {path}")
            builds.append(
                KernelBuild(
                    name=path,
                    path=path,
                    digest=hashlib.sha256(raw).hexdigest(),
                    family=self.family,
                    symbols=names,
                )
            )
        return builds

    @staticmethod
    def verify_baseline(module, source, symbols):
        for _, fn, code, _ in _targets(module, source, symbols):
            swap._validate(fn, code, code)

    def _install(self, build, module, changes):
        raw = Path(module.__file__).read_bytes()
        if hashlib.sha256(raw).hexdigest() != build.digest:
            raise RuntimeError(f"Triton digest drift: {build.name}")
        for jit, fn, code, src in _targets(module, raw.decode(), build.symbols):
            changes.append((jit, fn, fn.__code__, vars(jit).copy()))
            fn.__code__ = code
            if hasattr(jit, "_unsafe_update_src"):
                jit._unsafe_update_src(src)
            elif hasattr(jit, "_src"):
                jit._src = src
            jit.raw_src = src.splitlines(keepends=True)
            jit.starting_line_number = code.co_firstlineno
            jit._hash = None
        linecache.cache.pop(module.__file__, None)

    @staticmethod
    def _restore(entries):
        for jit, fn, code, state in reversed(entries):
            fn.__code__ = code
            vars(jit).clear()
            vars(jit).update(state)
            linecache.cache.pop(code.co_filename, None)

    def activate(self, builds):
        validate_kernel_builds(builds, allow_baseline=True)
        undo, journal, pending = [], [], {}
        previous = self._active.copy()
        try:
            for b in builds:
                if b.family != self.family or not b.symbols:
                    raise RuntimeError(f"Invalid Triton build: {b.name}")
                module = sys.modules.get(_module(b.name))
                if module is None:
                    raise RuntimeError(f"Triton module not loaded: {b.name}")
                key = (b.name, b.digest)
                if b.is_baseline:
                    old, changes = self._saved[key]
                    journal.extend(
                        (j, f, f.__code__, vars(j).copy()) for j, f, _, _ in changes
                    )
                    self._restore(changes)
                    self._active[b.name] = old
                    continue
                start = len(journal)
                self._install(b, module, journal)
                old = self._active.get(b.name, "initial")
                pending[b.name, old] = (old, journal[start:])
                self._active[b.name] = b.digest
                undo.append(
                    msgspec.structs.replace(b, path="", digest=old, is_baseline=True)
                )
            _invalidate_triton()
            self.verify(builds)
        except BaseException:
            self._restore(journal)
            self._active = previous
            raise
        self._saved = pending
        return undo

    def verify(self, builds):
        for b in builds:
            if self._active.get(b.name) != b.digest:
                raise RuntimeError(f"Missing Triton binding: {b.name}")
            if not b.is_baseline:
                module = sys.modules[_module(b.name)]
                for _, fn, expected, _ in _targets(
                    module, Path(module.__file__).read_text(), b.symbols
                ):
                    if swap._code_fingerprint(fn.__code__) != swap._code_fingerprint(
                        expected
                    ):
                        raise RuntimeError(f"Triton verification failed: {b.name}")
