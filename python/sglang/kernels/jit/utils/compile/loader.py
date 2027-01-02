"""``load_jit``: resolve a request, reuse a cached build, or make one."""

from __future__ import annotations

import contextlib
import fcntl
import functools
import logging
import os
import pathlib
import shlex
import shutil
import uuid
from typing import TYPE_CHECKING, List, Tuple

import msgspec
import torch

from sglang.kernels.jit.utils.arch import (
    CudaArchPolicy,
    NvccHostOptLevel,
    get_default_target_flags,
    resolve_compile_arch,
    resolve_nvcc_host_opt_flag,
)
from sglang.kernels.jit.utils.common import is_hip_runtime, is_sail_runtime
from sglang.kernels.jit.utils.compile import cache, ninja, toolchain
from sglang.kernels.jit.utils.compile.paths import (
    DEFAULT_CFLAGS,
    DEFAULT_INCLUDE,
    DEFAULT_LDFLAGS,
)
from sglang.kernels.jit.utils.compile.sail_flags import (
    filter_hgcc_flags as _filter_hgcc_flags,
)
from sglang.kernels.jit.utils.compile.sailify import convert_cuda_sources
from sglang.kernels.jit.utils.compile.spec import BuildSpec, resolve_sources
from sglang.kernels.jit.utils.deps import REGISTERED_DEPENDENCIES
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi import Module

    _DISABLE_TORCH_COMPILE = lambda f: f
else:

    def _DISABLE_TORCH_COMPILE(fn):
        disabled = torch.compiler.disable(fn)

        # Eager parallel builds must not toggle Dynamo's frame evaluator.
        return functools.wraps(fn)(
            lambda *a, **kw: (disabled if torch.compiler.is_compiling() else fn)(
                *a, **kw
            )
        )


logger = logging.getLogger(__name__)

_LOCK_FILE = ".lock"
# SGLANG_JIT_DEBUG_TRACE -> the macros sgl_kernel/debug/trace.cuh switches on.
_TRACE_FLAGS = {
    "iket": ["-DSGL_TRACE_IKET"],
    "iket-extended": ["-DSGL_TRACE_IKET", "-DSGL_TRACE_IKET_EXTENDED"],
    "naive": ["-DSGL_TRACE_NAIVE"],
    "naive-debug": ["-DSGL_TRACE_NAIVE", "-DSGL_TRACE_NAIVE_DEBUG"],
}
# Sub-tool forwarding flags whose next token is an operand for that stage, not
# a top-level nvcc driver flag.
_SUBTOOL_OPTION_FLAGS = frozenset(
    {
        "-Xcompiler",
        "-Xptxas",
        "-Xcicc",
        "-Xlinker",
        "--compiler-options",
        "--ptxas-options",
        "--linker-options",
    }
)


def _find_conflicting_opt_flag(flags: List[str]) -> str | None:
    skip_next = False
    for item in flags:
        try:
            tokens = shlex.split(item)
        except ValueError:
            tokens = item.split()
        for flag in tokens:
            if skip_next:
                skip_next = False
                continue
            if flag in _SUBTOOL_OPTION_FLAGS:
                skip_next = True
                continue
            if (
                flag.startswith("-O")
                or flag == "--optimize"
                or flag.startswith("--optimize=")
            ):
                return flag
    return None


def _prepare_build_spec(
    *args: str,
    cpp_files: List[str] | None = None,
    cuda_files: List[str] | None = None,
    cpp_wrappers: List[Tuple[str, str]] | None = None,
    cuda_wrappers: List[Tuple[str, str]] | None = None,
    extra_cflags: List[str] | None = None,
    extra_cuda_cflags: List[str] | None = None,
    extra_ldflags: List[str] | None = None,
    extra_include_paths: List[str] | None = None,
    extra_dependencies: List[str] | None = None,
    header_only: bool = True,
    cuda_units: List[List[str]] | None = None,
    cuda_arch_policy: CudaArchPolicy | None = None,
    nvcc_host_opt_level: NvccHostOptLevel | None = None,
) -> Tuple[BuildSpec, str]:
    if cuda_units and not (header_only and cuda_files):
        raise ValueError("cuda_units needs a header-only module with cuda_files.")
    # Validate before source conversion or probing so bad values fail fast.
    nvcc_opt_flag = resolve_nvcc_host_opt_flag(nvcc_host_opt_level)
    # A private copy, so the flags below never mutate the caller's list.
    extra_cuda_cflags = list(extra_cuda_cflags or [])
    if nvcc_opt_flag is not None:
        conflict = _find_conflicting_opt_flag(extra_cuda_cflags)
        if conflict is not None:
            raise ValueError(
                f"nvcc_host_opt_level={nvcc_host_opt_level} conflicts with "
                f"{conflict!r} in extra_cuda_cflags; remove the top-level "
                "optimization flag so it does not override nvcc_host_opt_level."
            )
    if is_hip_runtime():
        extra_cuda_cflags = [
            flag
            for flag in extra_cuda_cflags
            if flag not in ("--use_fast_math", "-use_fast_math")
        ]

    if envs.SGLANG_JIT_LOG_RESOURCE_USAGE.get():
        # nvcc reports through ptxas; hipcc through a clang remark pass.
        extra_cuda_cflags += (
            ["-Rpass-analysis=kernel-resource-usage"]
            if is_hip_runtime()
            else ["-Xptxas=-v"]
        )
    if envs.SGLANG_JIT_ENABLE_LINEINFO.get():
        extra_cuda_cflags += (
            ["-gline-tables-only"] if is_hip_runtime() else ["-lineinfo"]
        )
    trace = envs.SGLANG_JIT_DEBUG_TRACE.get()
    if trace:
        if trace not in _TRACE_FLAGS:
            raise ValueError(
                f"SGLANG_JIT_DEBUG_TRACE={trace!r}; expected one of {list(_TRACE_FLAGS)}"
            )
        extra_cuda_cflags += _TRACE_FLAGS[trace]

    includes = list(DEFAULT_INCLUDE) + (extra_include_paths or [])
    if is_sail_runtime():
        includes = toolchain.base_include_paths() + includes
    for dep in sorted(set(extra_dependencies or [])):
        if dep not in REGISTERED_DEPENDENCIES:
            raise ValueError(f"Dependency {dep} is not registered.")
        includes += REGISTERED_DEPENDENCIES[dep]()

    if is_sail_runtime() and cuda_files:
        resolved_cuda = list(resolve_sources(cuda_files))
        converted, sailify_flags = convert_cuda_sources(resolved_cuda, includes)
        cuda_files = converted  # absolute paths pass through resolve_sources below
        extra_cuda_cflags = _filter_hgcc_flags(extra_cuda_cflags) + sailify_flags

    # Build lists first so concurrent gc.get_objects() cannot crash tuple resize.
    module_args = tuple([str(arg) for arg in args])
    compile_arch = resolve_compile_arch(cuda_arch_policy, module_args[0])
    spec = BuildSpec(
        module_args=module_args,
        cpp_files=resolve_sources(cpp_files),
        cuda_files=resolve_sources(cuda_files),
        cpp_wrappers=tuple(cpp_wrappers or ()),
        cuda_wrappers=tuple(cuda_wrappers or ()),
        cflags=tuple(DEFAULT_CFLAGS + (extra_cflags or [])),
        cuda_cflags=tuple(extra_cuda_cflags),
        ldflags=tuple(DEFAULT_LDFLAGS + (extra_ldflags or [])),
        include_paths=tuple(includes),
        header_only=header_only,
        cuda_units=tuple([tuple(unit) for unit in cuda_units or ()]),
        compile_arch=compile_arch,
    )
    # On HIP the default flags probe the GPU, which only a module hipcc compiles needs.
    with_device = spec.has_device_code
    default_cuda_cflags = get_default_target_flags(
        compile_arch,
        with_device=with_device,
        nvcc_host_opt_level=nvcc_host_opt_level,
    )
    spec = msgspec.structs.replace(
        spec, cuda_cflags=tuple(default_cuda_cflags) + spec.cuda_cflags
    )

    # Generated once and threaded through: the cache key is taken over this
    # exact text, and this exact text is what gets compiled.
    build_file = ninja.generate(spec)
    return spec, build_file


# JIT compilation is pure Python/filesystem plumbing (path `.resolve()` calls
# `os.lstat`, etc.) that Dynamo cannot trace. When a lazily-loaded kernel is
# first reached from inside a `@torch.compile`d region, tracing into it produces
# spurious "Dynamo does not know how to trace the builtin `posix.lstat`" graph
# breaks. The load happens once and is memoized, so keep it out of the graph.
@_DISABLE_TORCH_COMPILE
def load_jit(
    *args: str,
    cpp_files: List[str] | None = None,
    cuda_files: List[str] | None = None,
    cpp_wrappers: List[Tuple[str, str]] | None = None,
    cuda_wrappers: List[Tuple[str, str]] | None = None,
    extra_cflags: List[str] | None = None,
    extra_cuda_cflags: List[str] | None = None,
    extra_ldflags: List[str] | None = None,
    extra_include_paths: List[str] | None = None,
    extra_dependencies: List[str] | None = None,
    header_only: bool = True,
    cuda_units: List[List[str]] | None = None,
    cuda_arch_policy: CudaArchPolicy | None = None,
    nvcc_host_opt_level: NvccHostOptLevel | None = None,
) -> Module:
    """Load a JIT module, compiling it if no cached build still applies.

    A wrapper is a ``(export_name, kernel_name)`` pair: ``export_name`` is what
    Python calls, ``kernel_name`` is the C++ class or function it resolves to.

    :param args: Unique marker of the module. Must differ between kernels.
    :param cpp_files: C++ sources. Relative names resolve against the in-tree
                      ``csrc/`` directory; pass an absolute path for a source
                      outside the tree.
    :param cuda_files: CUDA sources, resolved like `cpp_files`.
    :param cpp_wrappers: C++ exports to generate.
    :param cuda_wrappers: CUDA exports to generate.
    :param extra_cflags: Extra host compiler flags.
    :param extra_cuda_cflags: Extra device compiler flags.
    :param extra_ldflags: Extra linker flags.
    :param extra_include_paths: Extra include paths.
    :param extra_dependencies: Registered header-only dependencies, e.g. cutlass.
    :param header_only: Compile through a generated wrapper that exports the
                        given entry points. Otherwise the sources must export
                        from the C++ side themselves.
    :param cuda_units: Extra translation units of a header-only module, one
                       list of ``NAME=VALUE`` macros each. A unit defines its
                       macros, includes `cuda_files` and exports nothing; ninja
                       builds the units in parallel, so a module can split its
                       kernel instantiations across them.
    :param cuda_arch_policy: The CUDA target: "specific" (the local GPU's
                             arch-specific one, e.g. sm_103a) or "family" (its
                             family's, e.g. sm_100f, one build every device of
                             the family runs). None takes
                             ``SGLANG_JIT_CUDA_ARCH_POLICY``. A module that needs
                             the arch-specific target (its instructions, or
                             more than 48 KB of static shared memory) passes
                             "specific".
    :param nvcc_host_opt_level: Host-only C++ optimization level ``0``..``3``
                                passed to ``nvcc`` as ``-O<level>`` (device
                                ``cicc``/``ptxas`` stay at ``-O3``). Useful for
                                modules with many TVM-FFI host wrapper exports
                                where ``-O0`` cuts GCC compile time sharply.
                                Ignored on non-nvcc backends (HIP/MUSA/SAIL)
                                where ``-O0`` also disables device optimization.
    """
    spec, build_file = _prepare_build_spec(
        *args,
        cpp_files=cpp_files,
        cuda_files=cuda_files,
        cpp_wrappers=cpp_wrappers,
        cuda_wrappers=cuda_wrappers,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        extra_dependencies=extra_dependencies,
        header_only=header_only,
        cuda_units=cuda_units,
        cuda_arch_policy=cuda_arch_policy,
        nvcc_host_opt_level=nvcc_host_opt_level,
    )
    with_device = spec.has_device_code

    build_key = cache.compute_build_key(spec, build_file=build_file)
    scope = cache.build_key_dir(
        module_name=spec.module_name,
        build_key=build_key,
        arch=spec.compile_arch,
        with_device=with_device,
    )

    prebuilt = _find_prebuilt(spec=spec, scope=scope)
    if prebuilt is not None:
        try:
            return _load(prebuilt)
        except Exception as e:
            # Also the benign case where a concurrent GC unlinked the leaf
            # between the lookup and the load.
            logger.warning(
                "Cached JIT module %s failed to load; rebuilding. Got error: %s",
                spec.module_name,
                e,
            )

    # Before the lock: with the flag set no process ever publishes a build,
    # so waiting on the lock cannot turn this miss into a hit.
    if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
        raise RuntimeError(
            f"JIT module '{spec.module_name}' has no usable cached build under "
            f"{scope}, and SGLANG_CRASH_ON_JIT_COMPILE forbids compiling at "
            "runtime. Seed the cache with prebuilt artifacts matching this "
            "environment, or unset the flag."
        )

    with _build_lock(scope):
        # Re-check: whoever held the lock before us has very likely just
        # published exactly what we were about to build. This is what turns N
        # tensor-parallel ranks starting together into one compile plus N-1
        # cache hits instead of N identical compiles.
        prebuilt = _find_prebuilt(spec=spec, scope=scope)
        if prebuilt is not None:
            try:
                return _load(prebuilt)
            except Exception as e:
                logger.warning(
                    "Cached JIT module %s failed to load; rebuilding. Got error: %s",
                    spec.module_name,
                    e,
                )
                # A leaf is named after the dependency list it was built from,
                # so the rebuild below lands on this exact name and publishing
                # it would find the directory already there and keep the broken
                # one -- leaving every later process to fail twice and rebuild
                # for nothing. We hold the lock, so drop it now.
                shutil.rmtree(prebuilt.parent, ignore_errors=True)

        # Build into a private staging directory, then publish it by renaming.
        # Building in place would let another process observe a leaf that exists
        # but is still being linked — and that process is on the fast path, so it
        # takes no lock. A rename makes the leaf appear complete or not at all.
        #
        # The staging name is random rather than pid-based: the cache root is
        # meant to be a shared mount, where two machines can hold the same pid.
        staging = scope / f".staging-{uuid.uuid4().hex}"
        try:
            library = ninja.build(spec=spec, build_dir=staging, build_file=build_file)
            # Loaded before publishing, so a broken artifact never becomes a
            # leaf that later runs have to discover and discard.
            module = _load(library)
            cache.commit_build(
                spec,
                scope=scope,
                staging=staging,
                dependencies=ninja.scan_dependencies(staging),
            )
            return module
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def _find_prebuilt(*, spec: BuildSpec, scope: pathlib.Path) -> pathlib.Path | None:
    """The cached build to reuse, or None when there is nothing to reuse.

    Returns None unconditionally under `SGLANG_JIT_FORCE_RECOMPILE`, which is
    what makes the compiler run again. Both lookups go through here, so the flag
    cannot take effect on the fast path and not on the one behind the lock.
    """
    if envs.SGLANG_JIT_FORCE_RECOMPILE.get():
        return None
    return cache.find_prebuilt(scope=scope, module_name=spec.module_name)


@contextlib.contextmanager
def _build_lock(scope: pathlib.Path):
    """Serialize builds of one module variant across processes.

    Every tensor-parallel rank on a node reaches the same cold cache at the same
    moment. Without this they each run a full compile: measured at 8 ranks,
    14.0 s of CPU-oversubscribed nvcc against 9.0 s when one builds and the rest
    wait and then hit the cache.

    The lock only saves duplicated work; it is not what makes publication safe
    (the atomic rename is), and readers on the fast path deliberately do not
    take it — that would serialize every warm load. Deadlock is not reachable:
    one lock, never nested, and the kernel drops it if the holder dies.
    """
    scope.mkdir(parents=True, exist_ok=True)
    handle = os.open(scope / _LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)  # releases the lock


def _load(library: pathlib.Path) -> Module:
    from tvm_ffi import load_module

    module = load_module(str(library))
    if (envs.SGLANG_JIT_DEBUG_TRACE.get() or "").startswith("naive"):
        # The naive trace buffer is handed to every traced module at capture time.
        from sglang.kernels.jit.debug import trace

        trace.register_naive_module(library.stem, module)
    return module
