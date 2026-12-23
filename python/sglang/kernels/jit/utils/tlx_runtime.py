"""Runtime support for the vendored TLX kernels (``sglang.kernels.ops.<group>.tlx_*``) on stock ROCm Triton.

The kernels import ``triton.language.extra.tlx``. facebookexperimental/triton
("fbtriton" below) ships it. On stock ROCm Triton, the uTLX plugin built for that
Triton release registers it at interpreter start through its ``.pth`` hook.
Verified on MI355X:

    torch 2.14.1+rocm7.2, triton-rocm 3.8.0:   pip install --no-deps triton-utlx==3.8.0.post16
    torch 2.15.0+rocm7.14, triton-rocm 3.9.0:  pip install --no-deps triton-utlx==3.9.0.post4

``--no-deps`` because those wheels declare the CUDA ``triton`` package.
``triton-utlx-rocm`` builds do not work with PyTorch's ``triton-rocm``: 3.8.0.post1
fails at the first compile on a missing ``mlir::argSort``. With torch 2.15 and
``triton-utlx 3.9.0.post4``, loading uTLX before torch aborts with ``LLVM ERROR:
Option 'default' already exists!``; SGLang always imports torch first, and standalone
scripts must too.

uTLX adds fbtriton's extra ``HIPOptions`` codegen fields (``reverse_local_assignment``
and friends) but forwards their LLVM flags only through ``llvm.translate_*``, which
triton-rocm 3.9's ``make_amdgcn`` no longer calls, and it has no ``llvm_cl_opts``.
``add_missing_hip_options`` fills both gaps. ROCm Triton release/3.8 (the
``BUILD_UTLX=1`` build in ``docker/rocm.Dockerfile``) still compiles through
``llvm.translate_*``, so there only ``llvm_cl_opts`` is missing. uTLX also lacks fbtriton's intra-wave
``tlx.warp_pipeline_stage`` scope; see ``inline_intra_wave_pipeline_stages``.
"""

import contextvars
import dataclasses
import functools
import inspect

import triton
import triton.language as tl

# uTLX's HIPOptions fields and their LLVM flags, as in fbtriton's _get_codegen_flags.
_CODEGEN_FLAGS = {
    "reverse_local_assignment": "greedy-reverse-local-assignment",
    "sink_insts_to_avoid_spills": "sink-insts-to-avoid-spills",
    "regclass_priority_trumps_globalness": "greedy-regclass-priority-trumps-globalness",
    "disable_unclustered_high_rp_reschedule": "amdgpu-disable-unclustered-high-rp-reschedule",
}

_llvm_flags = contextvars.ContextVar("tlx_llvm_flags", default=())


class UnsupportedOp(RuntimeError):
    """Upstream ``tlx.ops`` ``UnsupportedOp``: a configuration the vendored TLX kernel does not implement."""


class InvalidInput(ValueError):
    """Upstream ``tlx.ops`` ``InvalidInput``: inputs outside the vendored TLX kernel's contract."""


_TLX_MODULE = "triton.language.extra.tlx"


def tlx_missing(error: ImportError) -> bool:
    """Whether ``error`` means this Triton has no TLX (neither fbtriton nor uTLX), so a TLX path may quietly fall back;
    any other import failure, such as a stale SGLang module path, is a bug the caller should re-raise."""
    return error.name is not None and (
        error.name == _TLX_MODULE or _TLX_MODULE.startswith(error.name + ".")
    )


@triton.jit
def _volatile_spin_probe(flags, out, N: tl.constexpr):
    lanes = tl.arange(0, N)
    while (
        tl.min(tl.load(flags + lanes, cache_modifier=".cv", volatile=True), axis=0) < 1
    ):
        pass
    tl.store(out + lanes, lanes)


@functools.cache
def volatile_spin_loops_kept() -> bool:
    """Whether this Triton keeps a spin-wait on a volatile tensor load, the per-program barrier of the ``tlx.ops``
    collectives. Stock triton-rocm 3.9's ConvertToBufferOps makes that load a side-effect-free buffer load and erases
    the loop; uTLX works around it from 3.9.0.post8 (triton-lang/triton-ext#201), but only once TLX is imported, and
    fbtriton never converts volatile loads. Compiles a probe kernel for the current device without launching it;
    raises ImportError when there is no TLX."""
    import torch
    import triton.language.extra.tlx  # noqa: F401

    buf = torch.zeros(8, dtype=torch.int32, device="cuda")
    compiled = _volatile_spin_probe.warmup(buf, buf, N=8, grid=(1,))
    return "scf.while" in compiled.asm["ttgir"]


class UnsupportedBackward(UnsupportedOp):
    """Upstream ``tlx.ops`` ``UnsupportedBackward``: the vendored TLX kernel has no autograd support."""


# The two envelopes below are copied from upstream ``tlx.ops._catalog``, which both the catalog and the kernels'
# own entry points check.
def tpmoe_mxfp4_accepts(T, H, topk, experts, world):
    """The envelope of ``tpmoe_mxfp4`` that its tests cover: H = 4096, world 2, 4 or 8, top 1-8 of 32 to 256
    experts (a power of two), 1-64 tokens."""
    return (
        1 <= T <= 64
        and H == 4096
        and world in (2, 4, 8)
        and 1 <= topk <= 8
        and 32 <= experts <= 256
        and experts & (experts - 1) == 0
    )


def mm_all_reduce_norm_residual_norm_accepts(T, H, K, world, route=False):
    """The envelope of ``mm_all_reduce_norm_residual_norm`` that its tests cover: 1-64 rows, world 2, 4 or 8, and
    (H, K) of (4096, 512), (4096, 1024) or (8192, 1024); with ``route``, (8192, 1024)."""
    shapes = ((8192, 1024),) if route else ((4096, 512), (4096, 1024), (8192, 1024))
    return 1 <= T <= 64 and world in (2, 4, 8) and (H, K) in shapes


# uTLX builds before 3.9.0.post8 drop the spin loops of the collectives' barriers.
COLLECTIVES_MIN_UTLX = "3.9.0.post8"


def tlx_build():
    """("fb", None) on fbtriton, ("utlx", version) with the uTLX plugin (its distribution version, None when
    unknown), None without TLX."""
    import importlib.metadata
    import importlib.util

    try:
        if importlib.util.find_spec("triton.language.extra.tlx") is None:
            return None
    except ModuleNotFoundError:
        return None
    if triton.__version__.endswith("+fb"):
        return ("fb", None)
    for dist_name in ("triton-utlx-rocm", "triton-utlx"):
        try:
            version = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        return ("utlx", version)
    return ("utlx", None)


def collectives_supported(build) -> bool:
    """Whether ``build`` (``tlx_build()``) runs the TLX collectives: fbtriton, or uTLX 3.9.0.post8 and later."""
    from packaging.version import InvalidVersion, Version

    if build is None:
        return False
    if build[0] == "fb":
        return True
    try:
        return Version(build[1]) >= Version(COLLECTIVES_MIN_UTLX)
    except (InvalidVersion, TypeError):
        return False


def tpmoe_mxfp4_supported_runtime(build) -> bool:
    """Whether ``build`` also runs ``tpmoe_mxfp4``: the collectives and ``tlx.local_gather`` / ``local_scatter`` /
    ``local_reshape``."""
    if not collectives_supported(build):
        return False
    import triton.language.extra.tlx as tlx

    return all(
        hasattr(tlx, n) for n in ("local_gather", "local_scatter", "local_reshape")
    )


@functools.cache
def add_missing_triton_knobs() -> None:
    """Define fbtriton-only instrumentation knobs as False on stock Triton; a no-op on fbtriton.

    tlx.ops kernels read them before their compiled-cache fast launch, and stock Triton
    has none of that instrumentation.
    """
    for group, name in (
        ("runtime", "sanitize_overflow"),
        ("compilation", "fpsan_homomorphic_casts"),
    ):
        knobs = getattr(triton.knobs, group)
        if not hasattr(knobs, name):
            # On the class: knobs.scope() resets instance dicts.
            setattr(type(knobs), name, False)


@functools.cache
def add_missing_hip_options() -> None:
    """Accept fbtriton's ``llvm_cl_opts`` launch option on stock ROCm Triton and pass it,
    with the uTLX codegen flags, to the AMDGPU code generator; a no-op on fbtriton.
    """
    import triton.backends.amd.compiler as hip

    # uTLX adds its HIPOptions fields when TLX is first imported; the subclass below must derive from those.
    import triton.language.extra.tlx  # noqa: F401

    base = hip.HIPOptions
    if "llvm_cl_opts" in base.__dataclass_fields__:
        return

    # Triton's options are a frozen dataclass; a subclass field reaches the compile-cache key.
    @dataclasses.dataclass(frozen=True)
    class HIPOptions(base):
        # "name[=value],..." (a bare name means true) or ((name, value), ...), as in fbtriton.
        llvm_cl_opts: str | tuple[tuple[str, str], ...] = ""

        def __post_init__(self):
            super().__post_init__()
            object.__setattr__(
                self, "llvm_cl_opts", _parse_llvm_cl_opts(self.llvm_cl_opts)
            )

    HIPOptions.__qualname__ = base.__qualname__
    HIPOptions.__module__ = base.__module__
    # parse_options reads the module global.
    hip.HIPOptions = HIPOptions

    orig_make_amdgcn = hip.HIPBackend.make_amdgcn
    if not hasattr(hip, "compile_amdgpu"):
        # ROCm Triton 3.8: make_amdgcn hands its flags to llvm.translate_*, where uTLX
        # already appends its codegen flags; add llvm_cl_opts there.
        hip.llvm = _ClOptsLLVM(hip.llvm)

        def make_amdgcn_38(src, metadata, options):
            cl_opts = (f"{name}={value}" for name, value in options.llvm_cl_opts)
            token = _llvm_flags.set(tuple(cl_opts))
            try:
                return orig_make_amdgcn(src, metadata, options)
            finally:
                _llvm_flags.reset(token)

        hip.HIPBackend.make_amdgcn = staticmethod(make_amdgcn_38)
        return
    orig_compile_amdgpu = hip.compile_amdgpu

    def make_amdgcn(src, metadata, options):
        token = _llvm_flags.set(_requested_llvm_flags(options))
        try:
            return orig_make_amdgcn(src, metadata, options)
        finally:
            _llvm_flags.reset(token)

    def compile_amdgpu(*args, flags, **kwargs):
        return orig_compile_amdgpu(*args, flags=[*flags, *_llvm_flags.get()], **kwargs)

    hip.HIPBackend.make_amdgcn = staticmethod(make_amdgcn)
    hip.compile_amdgpu = compile_amdgpu


# The llvm entry points Triton 3.8's make_amdgcn passes its flag list to, fifth positional argument.
_FLAGGED_LLVM_FUNCS = (
    "translate_to_mir",
    "dump_sched_dag",
    "translate_mir_to_asm",
    "translate_to_asm",
)


class _ClOptsLLVM:
    """Stand-in for ``libtriton.llvm`` that appends the active ``llvm_cl_opts``."""

    def __init__(self, llvm):
        self._llvm = llvm

    def __getattr__(self, name):
        fn = getattr(self._llvm, name)
        if name not in _FLAGGED_LLVM_FUNCS:
            return fn

        def call(src, triple, arch, features, flags, *args, **kwargs):
            return fn(
                src,
                triple,
                arch,
                features,
                [*flags, *_llvm_flags.get()],
                *args,
                **kwargs,
            )

        return call


def _parse_llvm_cl_opts(opts) -> tuple[tuple[str, str], ...]:
    if not isinstance(opts, str):
        return tuple(tuple(opt) for opt in opts)
    parsed = []
    for opt in opts.split(","):
        name, sep, value = opt.partition("=")
        if name.strip():
            parsed.append((name.strip(), value.strip() if sep else "true"))
    return tuple(parsed)


def _requested_llvm_flags(options) -> tuple[str, ...]:
    # fbtriton's order: codegen flags, then llvm_cl_opts so they override.
    codegen = [flag for name, flag in _CODEGEN_FLAGS.items() if getattr(options, name)]
    return (*codegen, *(f"{name}={value}" for name, value in options.llvm_cl_opts))


@functools.cache
def inline_intra_wave_pipeline_stages() -> None:
    """Emit ``tlx.warp_pipeline_stage(..., scope="intra_wave")`` bodies inline on uTLX,
    which rejects ``scope``; a no-op on fbtriton and on a uTLX that accepts it.

    fbtriton brackets such a stage with markers for an instruction-scheduling pass and
    adds no barriers or data movement, so the inline body computes the same result.
    """
    try:
        from utlx_plugin.compiler.dispatch import TLX_WITH_DISPATCH
    except ImportError:
        return
    import triton.language.extra.tlx as tlx
    from triton.language.core import _unwrap_if_constexpr

    stage_cls = tlx.warp_pipeline_stage
    if "scope" in inspect.signature(stage_cls).parameters:
        return
    visit_stage = TLX_WITH_DISPATCH[stage_cls]

    def visit_stage_or_inline(self, node):
        scope = next(
            (
                kw.value
                for kw in node.items[0].context_expr.keywords
                if kw.arg == "scope"
            ),
            None,
        )
        if (
            scope is not None
            and _unwrap_if_constexpr(self.visit(scope)) == "intra_wave"
        ):
            return self.visit_compound_statement(node.body)
        return visit_stage(self, node)

    TLX_WITH_DISPATCH[stage_cls] = visit_stage_or_inline
