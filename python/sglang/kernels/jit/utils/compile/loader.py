"""``load_jit``: resolve a request, reuse a cached build, or make one."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import pathlib
import shutil
import uuid
from typing import TYPE_CHECKING, List, Tuple

import torch

from sglang.kernels.jit.utils.arch import (
    CudaArchPolicy,
    get_default_target_flags,
    resolve_compile_arch,
)
from sglang.kernels.jit.utils.common import is_hip_runtime, is_sail_runtime
from sglang.kernels.jit.utils.compile import cache, ninja, toolchain
from sglang.kernels.jit.utils.compile.paths import (
    DEFAULT_CFLAGS,
    DEFAULT_INCLUDE,
    DEFAULT_LDFLAGS,
)
from sglang.kernels.jit.utils.compile.sailify import convert_cuda_sources
from sglang.kernels.jit.utils.compile.spec import BuildSpec, resolve_sources
from sglang.kernels.jit.utils.deps import REGISTERED_DEPENDENCIES
from sglang.srt.environ import envs
from sglang.srt.presets.glm53_flash import C1, TP_C1, log_dispatch_once

if TYPE_CHECKING:
    from tvm_ffi import Module

    _DISABLE_TORCH_COMPILE = lambda f: f
else:
    # NOTE: this is not friendly to type checking
    _DISABLE_TORCH_COMPILE = torch.compiler.disable


logger = logging.getLogger(__name__)

_LOCK_FILE = ".lock"
_GLM53_SOURCES = (
    "deepseek_v4/topk_v2.cuh",
    "distributed/fused_all_reduce/push/residual_rms_norm.cuh",
    "layers/attention/dsa/h67_smla.cuh",
    "moe/nextn_bf16.cuh",
    "speculative/h53_stage_meta.cuh",
    "speculative/verify_topp_chain.cuh",
)
# SGLANG_JIT_DEBUG_TRACE -> the macros sgl_kernel/debug/trace.cuh switches on.
_TRACE_FLAGS = {
    "iket": ["-DSGL_TRACE_IKET"],
    "iket-extended": ["-DSGL_TRACE_IKET", "-DSGL_TRACE_IKET_EXTENDED"],
    "naive": ["-DSGL_TRACE_NAIVE"],
    "naive-debug": ["-DSGL_TRACE_NAIVE", "-DSGL_TRACE_NAIVE_DEBUG"],
}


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
    """
    if cuda_units and not (header_only and cuda_files):
        raise ValueError("cuda_units needs a header-only module with cuda_files.")
    # A private copy, so the flags below never mutate the caller's list.
    extra_cuda_cflags = list(extra_cuda_cflags or [])
    # Include the variant in ninja's compile command and therefore build_key,
    # without invalidating the cache of unrelated SGLang kernels.
    # H67 passes an absolute path, while csrc kernels normally use relative paths.
    glm53_sources = [str(f) for f in cuda_files or () if str(f).endswith(_GLM53_SOURCES)]
    if glm53_sources:
        extra_cuda_cflags += [
            f"-DSGLANG_GLM53_C1={int(C1)}",
            f"-DSGLANG_GLM53_TP_C1={TP_C1}",
        ]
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
        extra_cuda_cflags = _filter_hgcc_cuda_flags(extra_cuda_cflags) + sailify_flags

    module_args = tuple(str(arg) for arg in args)
    compile_arch = resolve_compile_arch(cuda_arch_policy, module_args[0])
    spec = BuildSpec(
        module_args=module_args,
        cpp_files=resolve_sources(cpp_files),
        cuda_files=resolve_sources(cuda_files),
        cpp_wrappers=tuple(cpp_wrappers or ()),
        cuda_wrappers=tuple(cuda_wrappers or ()),
        cflags=tuple(DEFAULT_CFLAGS + (extra_cflags or [])),
        cuda_cflags=tuple(get_default_target_flags(compile_arch) + extra_cuda_cflags),
        ldflags=tuple(DEFAULT_LDFLAGS + (extra_ldflags or [])),
        include_paths=tuple(includes),
        header_only=header_only,
        cuda_units=tuple(tuple(unit) for unit in cuda_units or ()),
        compile_arch=compile_arch,
    )

    # Generated once and threaded through: the cache key is taken over this
    # exact text, and this exact text is what gets compiled.
    build_file = ninja.generate(spec)

    build_key = cache.compute_build_key(spec, build_file=build_file)
    if glm53_sources:
        log_dispatch_once(
            f"jit_{module_args[0]}",
            __file__,
            source=",".join(sorted(glm53_sources)),
            tp_c1=TP_C1,
            key=build_key,
        )
    scope = cache.build_key_dir(
        module_name=spec.module_name, build_key=build_key, arch=spec.compile_arch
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


# Verified against hgcc 2.2: it is an nvcc-style driver and accepts
# -Xcompiler, --use_fast_math, --expt-relaxed-constexpr and
# --expt-extended-lambda; the genuinely unsupported options are the
# nvcc-specific code-generation and ptxas ones below.
_HGCC_DROP_WITH_ARG = frozenset({"-Xptxas"})
_HGCC_DROP_PREFIX = ("-gencode", "--generate-code")


def _filter_hgcc_cuda_flags(flags: List[str]) -> List[str]:
    """Drop nvcc-only flags hgcc would not understand; keep everything else."""
    kept: List[str] = []
    dropped: List[str] = []
    skip_next = False
    for flag in flags:
        if skip_next:
            skip_next = False
            dropped.append(flag)
            continue
        if flag in _HGCC_DROP_WITH_ARG:
            skip_next = True
            dropped.append(flag)
            continue
        if flag.startswith(_HGCC_DROP_PREFIX):
            dropped.append(flag)
            continue
        kept.append(flag)
    if dropped:
        logger.warning("Dropping nvcc-only flags hgcc does not accept: %s", dropped)
    return kept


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
