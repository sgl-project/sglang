"""NVFP4 SwiGLU MoE built from CuTeDSL kernels.

The input arrives quantized (FlashInfer's per-token NVFP4 activation format: packed E2M1 [M, H / 2], linear E4M3
block scales [M, H / 16], row scales [M]; or, ``CuteMoE(per_token_scale=False)``, its per-tensor format: the same
values and block scales with a unit global scale, no row scales). The kernel sequences:

- direct (M <= 4 at 512 <= I <= 768; M <= 4 of other shapes where ``direct_unit_stages`` finds room): route + copy
  the input rows (``RouteInput``) -> gate/up GEMM per route (``DirectGemm``, SwiGLU; reads the caller's ids to load
  weights before its PDL wait) -> down GEMM per route (weights loaded before its wait) quantizing the BF16
  rows in shared memory (512 <= I <= 768), or loading the NVFP4 rows the gate/up quantized with block scales only ->
  ``ReduceRoutes``;
- grouped, short batches (M * topk < 8192, and longer ones with fewer routes per expert than ``long_rpe``; PDL):
  ``SelectExperts`` (with route ranks; at block_m <= 32 it also lists each expert's routes, ``eroute``) ->
  [``Scatter``, block_m 64 only: copies the input rows to the routed rows] -> gate/up ``GroupedGemm`` (every CTA
  places the tiles itself from the expert counts, ``place_tiles``, and CTA 0 publishes them for the down GEMM; at
  block_m <= 32 it gathers the input rows by token; its epilogue quantizes the SwiGLU output to NVFP4 with block
  scales only, a unit second-level scale as FlashInfer prims_ts: no BF16 intermediate) -> down
  ``GroupedGemm`` (no activation row scales) -> ``ReduceRoutes`` (zeroes the expert route counts for the next call).
  Where the gate/up's tile table does not fit its shared memory (block_m 64 with 4 stages), the Scatter places the
  routes;
- grouped, long batches (M * topk >= 8192 with at least ``long_rpe`` routes per expert on average: 56 gated, 40 / 48
  non-gated; no PDL): ``SelectExperts``
  with per-chunk counts -> ``ScanCounts`` (up to M = 4096 SelectExperts places the chunks with atomics instead,
  ``atomic_offsets``) -> ``ScatterChunks`` with in-kernel placement (row-major scales; experts
  padded to 128 rows, 256 for CTA pairs) -> token-major gate/up ``GroupedGemm`` (block_m 128; its epilogue quantizes
  the SwiGLU output to NVFP4 with block scales only; CTA pairs where ``two_cta_gate_up``) -> down (weight-major, or
  token-major CTA pairs over ScatterChunks' pair tiles where ``down_pairs``) -> reduce.

The schedule rules are in ``schedule`` (tuned on SM100); on sm_107a (Rubin) ``schedule_sm107``'s apply on top of
them (weight pairs in the short batches, MMAs of K 128 and other CTA-pair limits in the long batches, fewer direct-path
batches, the die schedule). The output bits are those of the other rules (only the fused finalize's order of adds
varies).

The intermediate is quantized per token (row scale amax / 2688) on the direct path at 512 <= I <= 768, with block
scales only (a unit second-level scale) everywhere else (``CuteMoE.mid_unit``).

``use_fused_finalize`` (FlashInfer's ``MoEFinalizeConfig`` option of that name): the down GEMM adds each route's output
times its routing weight into the token's output row and there is no ``ReduceRoutes`` (``CuteMoE.fused_finalize``).
On the direct path and the short batches with BF16 atomic adds (``DirectGemm(fused_out)``, weight-major
``GroupedGemm(fused_out)``; the output zeroed by ``RouteInput`` / ``Scatter`` / the gate/up's gather warps); on the
long batches the down GEMM is token-major and adds each tile row with one bulk reduce (``GroupedGemm(token_major,
fused_out)``, as CTA pairs of 256 tokens x 256 weight rows where ``down_pairs``; the output zeroed by the gate/up's
load warp, ``GroupedGemm(zero_rows)``). The sum is then rounded to BF16 after every add, in a varying
order: the output is not deterministic and its error is larger, and grows with topk as expected of one more BF16
rounding per add (relative RMSE ~0.004 at topk 8, ~0.006 at 22, ~0.007 at 32, against ~0.0025 unfused at any topk;
FlashInfer's cute_dsl fused finalize gives the same numbers).

``CuteMoE(E, topk, H, I, max_tokens)`` allocates one workspace for every batch size up to ``max_tokens``; a call
with the quantized input ``q`` [m, H / 2] uint8, ``sf`` [m, H / 16] (E4M3 as uint8 or float8_e4m3fn), ``gs`` [m]
FP32, the weights (``weights.KernelWeights``) and the pre-routed ``topk_ids`` / ``topk_weights`` launches the
sequence of that M (its ``Plan``, built on the first call of the M) on the current stream and returns the BF16 output [m, H]. Kernels with the same static configuration are compiled once per process; the batch
sizes of a power-of-two bucket (``token_bucket``) share them.

The routing is the caller's (FlashInfer's precomputed routing): the routing kernel (``SelectExperts`` / ``RouteInput``)
does no top-k and the kernels read the caller's ids (and our copy of its weights); the direct gate/up reads the ids
before its PDL wait. Ids outside this rank's experts are skipped as FlashInfer's TRT-LLM routing
skips them (no row, weight not read, a zero row in front of ``routed`` for ReduceRoutes); expert parallelism
(``local_expert_offset`` / ``local_num_experts``) only moves that range.

Per-tensor input (``per_token_scale=False``, FlashInfer's ``QuantConfig(per_token_scale=False)``): the same kernels
with ``unit_a_gs`` / ``row_scales=False``: no row scale is loaded, copied or multiplied, except by the short batches'
gate/up without Scatter (block_m <= 32), which keeps the per-token kernel and reads unit row scales (without its
row-scale loads that epilogue was 0.5-2% slower at H = 2048, M = 8-32). The outputs equal those of a per-token call
whose row scales are all 1. A calibrated activation scale is the caller's to fold into the gate/up's
per-expert ``w1_gs``, as FlashInfer's per-tensor backends fold it into their ``w1_alpha``.

Options matching FlashInfer's CuTe-DSL backend: ``activation=SiTU(...)``, ``enable_pdl=False`` (the same kernels
launched without PDL).

Locality domains (sm_107a, ``locality``): ``weights.localize_weights`` adds copies of the weights in the split layout
(w1d / w2d: each expert's first N / 2 rows in die 0's memory, the second half in die 1's). Where ``die_schedule``
holds, the grouped GEMMs read the copies and run each half's tiles on its die's SMs (``GroupedGemm(die, wsplit)``, from
the probed ``locality.sm_table``): the short batches' weight-major GEMMs, claiming per die, and the long batches'
token-major and CTA-pair GEMMs, in static per-die lists (not the 1-CTA down after a CTA-pair gate/up, which skips
the padding's empty row blocks); the direct path reads the ordinary weights. The plans are kept per split copies
present. The output bits do not depend on any of this.
"""

import contextlib
import dataclasses
import enum
import functools
import math
import weakref
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, NamedTuple

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr

from .activation import as_activation, is_gated
from .direct import DirectGemm, make_direct_descriptors
from .gemm import GroupedGemm, MaxnregPatchUnused
from .placement import ScanCounts
from .quantize import RouteInput
from .reduce import ReduceRoutes, reduce_shape
from .router import SelectExperts
from .scatter import Scatter, ScatterChunks
from .schedule import (
    DOWN_MMA_RPE,
    ROUTE_TOKENS,
    Rules,
    Tiles,
    atomic_offsets,
    cdiv,
    claim_tiles,
    down_l2_tiles,
    gate_up_4th_stage,
    select_schedule,
    sf_gather_mode,
    two_cta_down,
    weight_evict,
)
from .weights import check_weights, view_weights
from . import locality
from . import schedule_sm107 as rubin


def _require(ok, message, exc=ValueError):
    """Raise ``exc(message)`` unless ``ok``: argument checks that hold under ``python -O``."""
    if not ok:
        raise exc(message)


def _check_tensor(name, t, shape, dtypes):
    """A caller's tensor of ``shape`` and one of ``dtypes`` (ValueError / TypeError)."""
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: shape {tuple(t.shape)}, expected {tuple(shape)}")
    if t.dtype not in dtypes:
        raise TypeError(f"{name}: dtype {t.dtype}, expected one of {dtypes}")


# The compute capabilities (major * 10 + minor, as FlashInfer's ``XxxConfig.supported(arch)``) the kernels run on, all
# with tcgen05: datacenter Blackwell, sm_100a (B200 / GB200) and sm_103a (B300 / GB300), and Rubin, sm_107a. CuTeDSL
# compiles for the GPU it runs on; with the same schedule the GEMMs' PTX is the same for sm_100a and sm_107a (the
# block-scaled MMA with K 64 per instruction). The SM count and the shared memory per SM and per CTA come from the
# device (CuteMoE); the schedule rules were tuned on SM100 (B200: 148 SMs, 228 KB per SM, 227 KB per CTA), plus
# sm_107a's own (VR NVL72: 212 SMs, the same shared memory; schedule_sm107): weight pairs in the short batches,
# MMAs of K 128 (instruction descriptor bit 3, sm_107a only) and other CTA-pair limits in the long batches.
SUPPORTED_ARCHS = (100, 103, 107)


def supported(arch):
    """Whether the kernels run on compute capability ``arch`` (major * 10 + minor, e.g. 100)."""
    return arch in SUPPORTED_ARCHS


def check_support(experts, topk, hidden, inter):
    """Raise ValueError for a shape the kernels do not support: the hidden size H a multiple of 256 (the gate/up's K
    tile), the intermediate size I a multiple of 128 (the token-major gate/up's 256 rows; the down GEMM's K tile 128
    where 256 does not divide I), 1 <= topk <= min(E, 32) (SelectExperts ranks a token's routes in one warp), E <= 1024
    (ScatterChunks: a CTA's threads cover max(chunk, E))."""
    if (
        hidden % 256
        or inter % 128
        or not 1 <= topk <= min(experts, 32)
        or experts > 1024
    ):
        raise ValueError(
            f"unsupported MoE shape: H={hidden} (needs H % 256 == 0), I={inter} (I % 128 == 0), "
            f"topk={topk} (1 <= topk <= min(E, 32)), E={experts} (E <= 1024)"
        )


def _value_key(v):
    """``v`` if it compares by value (numbers, strings, None, enums, types, frozen dataclasses, tuples or lists of
    these), else ``_NO_KEY``."""
    if v is None or isinstance(v, (bool, int, float, str, enum.Enum, type)):
        return v
    if isinstance(v, (tuple, list)):
        items = tuple(_value_key(x) for x in v)
        return _NO_KEY if _NO_KEY in items else (type(v).__name__,) + items
    if dataclasses.is_dataclass(v) and v.__dataclass_params__.frozen:
        return v
    return _NO_KEY


_NO_KEY = object()


def _config_key(op):
    """A kernel object's configuration for the compile cache: its class and every attribute its constructor set that
    compares by value, so that a compiled kernel is reused only for an identically configured object (two CuteMoE
    objects of different E or topk share no kernel built for the other)."""
    return (type(op).__name__,) + tuple(
        (k, kv)
        for k, v in sorted(vars(op).items())
        if (kv := _value_key(v)) is not _NO_KEY
    )


def _spec_key(specs):
    """The launch arguments' types for the compile cache: pointers' element types and alignments (``make_ptr``'s
    assumed_align, kept only privately by CuTeDSL's pointer), scalars' types."""
    return tuple(
        (s.dtype, s.align)
        if isinstance(s, _A)
        else "call"
        if isinstance(s, _V)
        else (s.dtype, getattr(s, "_assumed_align", None))
        if hasattr(s, "dtype")
        else type(s).__name__
        for s in specs
    )


_COMPILED = {}  # (device index, argument types, configuration) -> (op, compiled): a device's own module


def _compile(key, op, *args):
    if key not in _COMPILED:
        try:
            fn = cute.compile(op, *args)
        except (
            MaxnregPatchUnused
        ):  # gemm.py's register cap: the public launch bounds from now on
            fn = cute.compile(op, *args)
        _COMPILED[key] = (op, fn)
    return _COMPILED[key]


_PTRS: dict[
    tuple, object
] = {}  # (address, dtype, align) -> pointer argument (make_ptr): launch arguments by address, any object
_PTRS_MAX = 8192  # cleared when full (the arguments in use stay valid: a pointer is only its address and type)


def _ptr_at(addr, dtype, align=16):
    k = (addr, dtype, align)
    p = _PTRS.get(k)
    if p is None:
        if len(_PTRS) >= _PTRS_MAX:
            _PTRS.clear()
        p = _PTRS[k] = make_ptr(
            dtype, addr, cute.AddressSpace.gmem, assumed_align=align
        )
    return p


def _ptr(t, dtype, align=16):
    return _ptr_at(t.data_ptr(), dtype, align)


def _dense(t):
    """``t`` if contiguous at a 16-byte aligned address, else such a copy: FlashInfer's packs guarantee neither, the
    kernels assume both (16-byte loads; their pointer arguments are declared 16-byte aligned)."""
    return (
        t
        if t.is_contiguous() and t.data_ptr() % 16 == 0
        else t.clone(memory_format=torch.contiguous_format)
    )


I32, F32, BF16, U8 = cutlass.Int32, cutlass.Float32, cutlass.BFloat16, cutlass.Uint8
# the caller's topk_weights types (as FlashInfer's cute_dsl: FP32, BF16, FP16), converted to FP32 by the routing kernel
ROUTE_WEIGHT_TYPES = {
    torch.float32: F32,
    torch.bfloat16: BF16,
    torch.float16: cutlass.Float16,
}
FP4, FP8 = cutlass.Float4E2M1FN, cutlass.Float8E4M3FN


def token_bucket(m, max_tokens):
    """The batch size whose static sizes a batch of ``m`` tokens uses (the gate/up's tile table and eroute's stride,
    ``GroupedGemm(max_tiles=, tokens=)``): the next power of two, at most ``max_tokens``. Powers of two compile exactly
    as a batch of their own size; other M reuse their bucket's kernels."""
    return min(1 << (m - 1).bit_length(), max_tokens)


class _V:
    """A launch argument taken from the call: ``f(call) -> argument`` (``_Call``)."""

    __slots__ = ("f",)

    def __init__(self, f):
        self.f = f


class _A(_V):
    """A launch argument: the call's tensor ``name`` as a pointer (``_arg``); ``Plan.args`` updates it from the
    tensor's address alone."""

    __slots__ = ("name", "dtype", "align")

    def __init__(self, name, dtype, align):
        super().__init__(lambda c: _ptr(getattr(c, name), dtype, align))
        self.name, self.dtype, self.align = name, dtype, align


@functools.cache  # (immutable: one per name, type and alignment)
def _arg(name, dtype, align=16):
    """The call's tensor ``name`` as a pointer argument."""
    return _A(name, dtype, align)


# the call tensors whose addresses make a call's key (CuteMoE.__call__), in its order; _Call's "wts" is the plan's
_KEY_FIELDS = (
    "q",
    "sf",
    "gs",
    "win",
    "ids",
    "out",
    "w1",
    "w1_sf",
    "w1_gs",
    "w2",
    "w2_sf",
    "w2_gs",
    "w1d",
    "w1d_sf",
    "w2d",
    "w2d_sf",
)
_KEY_INDEX = {n: i for i, n in enumerate(_KEY_FIELDS)}


class _Call(NamedTuple):
    """The tensors of one call: the input (q, sf, gs), the caller's routing weights (win) and ids, the weights the
    kernels read (the routing kernel's copy of the caller's, skipped routes zeroed), the output and the six weight
    tensors. ``dummy``: placeholders for compiling."""

    q: Any
    sf: Any
    gs: Any
    win: Any
    ids: Any
    wts: Any
    out: Any
    w1: Any
    w1_sf: Any
    w1_gs: Any
    w2: Any
    w2_sf: Any
    w2_gs: Any
    w1d: Any = None
    w1d_sf: Any = None
    w2d: Any = None
    w2d_sf: Any = None
    dummy: bool = False


class WeightLayout(NamedTuple):
    """The call's weights against the split layout (``CuteMoE._weights``): w1 / w2 in it on their dies' memory (the die
    schedule's: themselves or their split copies w1d / w2d), and w1 / w2 themselves split ("split"; else a copy or
    none). Plans are per layout (``CuteMoE.plan``)."""

    w1_die: bool = False
    w2_die: bool = False
    w1_split: bool = False
    w2_split: bool = False


ORDINARY = WeightLayout()  # the ordinary weights (no split layout)


class _Build(NamedTuple):
    """Per-plan values the builders share (``CuteMoE._build``)."""

    m: int
    base: int  # expert parallelism: local expert = id - base
    wdt: object  # the caller's routing weights' type
    g: dict  # CuteMoE._geometry(m)
    stream: object
    local: WeightLayout = ORDINARY


class _Choices(NamedTuple):
    """The grouped paths' launch choices for a batch (``CuteMoE._grouped_choices``)."""

    pdl: bool  # the short batches' PDL chain
    ranked: bool  # short batches: SelectExperts ranks the routes (ecount)
    gu_claim: int  # claim_tiles of the gate/up and down GEMMs (0: round-robin)
    dn_claim: int
    place: int  # the gate/up places its tiles (GroupedGemm place_tiles): 0 no (the Scatter), 1 no Scatter, 2 early
    ns: bool  # no Scatter (place 1)
    sf_gather: int  # the gate/up's activation block scales (GroupedGemm x_sf_gather)


class _GemmSpec(NamedTuple):
    """A grouped GEMM's launch decisions (``CuteMoE._gate_up_spec`` / ``_down_spec``): its tiles and GroupedGemm keyword
    arguments, whether it runs by die, the weights it reads ("w1" / "w2", or their split copies "w1d" / "w2d"); for the
    down GEMM also its accumulator stages and form."""

    tiles: Tiles
    kw: dict
    die: bool
    weights: str
    acc: int = 1
    token_major: bool = (
        False  # the long batches' token-major down (fused, or the CTA pairs)
    )
    pairs: bool = (
        False  # CTA pairs: token-major over the pair table, or weight-major (wm2)
    )
    wide: bool = False  # two N tiles per pair tile
    eroute: bool = False  # the fused down without Scatter: each row's token and weight through eroute


class _Workspace:
    """Zeroed byte buffers by name, each as large as any batch size up to ``max_tokens`` needs (``CuteMoE._sizes``);
    plans of different M share them (one call at a time: the counts are left at zero for the next call)."""

    def __init__(self, sizes, device):
        self.bufs = {
            k: torch.zeros(v, dtype=torch.uint8, device=device)
            for k, v in sizes.items()
            if v
        }

    # the buffers whose counts a call's kernels leave at zero for the next call: SelectExperts' per-expert ranks
    # (ecount) and atomic totals (partial), the grouped GEMMs' tile and rank claims (claims)
    COUNTERS = ("ecount", "partial", "claims")

    def view(self, name, shape, dtype=torch.uint8):
        n = math.prod(shape) * dtype.itemsize
        b = self.bufs[name]
        assert n <= b.numel(), f"workspace {name}: {n} > {b.numel()} bytes ({shape})"
        return b[:n].view(dtype).view(shape)

    def zero_counters(self):
        """Zero the counters (``COUNTERS``) on the current stream: after a call whose kernels were queued only in part
        (a launch raised), the kernels that would have zeroed them never run."""
        for name in self.COUNTERS:
            if name in self.bufs:
                self.bufs[name].zero_()


class Plan:
    """The kernels of one batch size and routing weights' type (``CuteMoE.plan``). ``sched``: the schedule (tiles and
    stages as launched); ``mid_unit``: the intermediate quantized with block scales only (else per token, the direct path at
    512 <= I <= 768); ``fused_finalize``."""

    def __init__(self, m, fused):
        self.m, self.fused_finalize = m, fused
        self.sched, self.mid_unit, self.rows = None, True, 0
        self.wts = None  # the routing kernel's copy of the caller's weights
        self.launches = []  # (compiled, argument specs: constants and _V)
        self.descs = {}  # direct path: TMA descriptors per weight tensors
        self.desc_of = {}  # which -> (gemm, a_q, a_sf, weight names)
        self._key = self._args = (
            None  # the last call's addresses and every launch's arguments (args)
        )
        self._by_key = self._other = None

    def desc(self, c, which, dummy):
        """The direct GEMM's TMA descriptors (make_direct_descriptors) for the call's weights, built on first use (so a
        CUDA graph capture needs ``CuteMoE.warmup(weights=)`` or a call with the same weight tensors first)."""
        if c.dummy:
            return _ptr(dummy, cutlass.Int64, 64)
        gemm, a_q, a_sf, wn, sfn = self.desc_of[which]
        w, w_sf = getattr(c, wn), getattr(c, sfn)
        key = (which, w.data_ptr(), w_sf.data_ptr())
        if key not in self.descs:
            if (
                torch.cuda.is_current_stream_capturing()
            ):  # (the copy would be captured as a graph node)
                raise RuntimeError(
                    "CuteMoE: the direct path's TMA descriptors of these weights are copied to the "
                    "device on their first call, which a CUDA graph capture cannot do: call "
                    "CuteMoE.warmup(ms, weights=) or call with these weights before capturing"
                )
            self.descs[key] = make_direct_descriptors(gemm, a_q, a_sf, w, w_sf)
        return _ptr(self.descs[key], cutlass.Int64, 64)

    def args(self, key, make_call):
        """Every launch's arguments for a call whose tensors are at the addresses ``key`` (``_KEY_FIELDS``): built on
        the first call; afterwards only the arguments of the tensors that moved are replaced (pointers cached by
        address, ``_ptr_at``), and the direct path's descriptors (other ``_V``) looked up again."""
        if key == self._key:
            return self._args
        if self._args is None:
            c = make_call()
            self._args = [
                [s.f(c) if isinstance(s, _V) else s for s in specs]
                for _, specs in self.launches
            ]
            self._by_key = [
                [] for _ in _KEY_FIELDS
            ]  # key index -> (launch, position, dtype, align)
            self._other = []  # (launch, position, _V): recomputed from the call when anything moved
            for li, (_, specs) in enumerate(self.launches):
                for pos, s in enumerate(specs):
                    if isinstance(s, _A):
                        if (
                            s.name in _KEY_INDEX
                        ):  # else the plan's own buffer (wts): fixed
                            self._by_key[_KEY_INDEX[s.name]].append(
                                (li, pos, s.dtype, s.align)
                            )
                    elif isinstance(s, _V):
                        self._other.append((li, pos, s))
        else:
            # the call-dependent arguments first (a direct descriptor lookup can raise, e.g. under a capture): nothing
            # is replaced unless all of them succeed, so the arguments always match self._key
            c = make_call() if self._other else None
            other = [(li, pos, s.f(c)) for li, pos, s in self._other or ()]
            args = self._args
            for i, (a, b) in enumerate(zip(key, self._key, strict=False)):
                if a != b:
                    for li, pos, dt, al in self._by_key[i]:
                        args[li][pos] = _ptr_at(a, dt, al)
            for li, pos, v in other:
                args[li][pos] = v
        self._key = key
        return self._args


_SIZES = {}


_SHARED: "weakref.WeakValueDictionary[Any, CuteMoE]" = weakref.WeakValueDictionary()


def shared_moe(num_experts, topk, hidden_size, intermediate_size, **kwargs):
    """The ``CuteMoE`` of these arguments on their device, shared by every caller asking for the same ones (FlashInfer:
    the runners of all the layers of a shape) while any of them holds it: one workspace, which is sized for
    ``max_tokens`` (for the unfused finalize it holds the padded routed BF16 rows), instead of one per layer. Its calls
    must not overlap: one stream at a time, as the layers of a model run."""
    dev = torch.device(kwargs.get("device") or "cuda")
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    kwargs["device"] = dev
    key = (
        num_experts,
        topk,
        hidden_size,
        intermediate_size,
        repr(sorted(kwargs.items())),
    )
    moe = _SHARED.get(key)
    if moe is None:
        moe = CuteMoE(num_experts, topk, hidden_size, intermediate_size, **kwargs)
        _SHARED[key] = moe
    return moe


class CuteMoE:
    """CuTeDSL NVFP4 MoE for every batch size up to ``max_tokens`` (see the module docstring).

    Args:
        num_experts, topk, hidden_size, intermediate_size: E, routes per token, H, I (``check_support``).
        max_tokens: The largest batch; the workspace is allocated once for it (FlashInfer's tune_max_num_tokens).
        use_fused_finalize: The fused finalize (module docstring; every batch size).
        activation: The gated activation (``activation.py``: SwiGLU(alpha, beta, limit), SwiGLUStep, GeGLU, GeGLUTanh,
            SiTU(gate_scale, linear_scale), or FlashInfer's objects of these names, as ``MoEConfig(activation=)``);
            None: the plain SwiGLU.
        enable_pdl: Launch with PDL (FlashInfer's ``ExecutionConfig(enable_pdl=)``; None: True). False: the same
            kernels without the PDL launch attribute (griddepcontrol a no-op, the kernels serialized).
        per_token_scale: The input's scales (FlashInfer's ``QuantConfig(per_token_scale=)``): True, per-token (a row
            scale per token, ``gs``); False, per-tensor (unit global scale, no row scales: ``gs`` is None).
        local_expert_offset, local_num_experts: Expert parallelism (FlashInfer's ``ExpertConfig`` fields): this rank
            holds experts [offset, offset + local) of ``num_experts``; the weights are those local experts, the
            ids global; routes to other ranks' experts are skipped, so the output is this rank's part of the sum (the
            communication between ranks is the caller's, as in FlashInfer).
        device: The CUDA device (default: the current one): the plans are compiled and the kernels launched there (on
            its current stream), whatever the current device; the call's tensors must be on it.

    Calls: ``moe(q, sf, gs, weights, topk_ids=, topk_weights=)``, see ``__call__``. The first call of a batch size and
    routing weights' type builds its ``Plan`` (compiling kernels not compiled yet in this process, and on the direct path the
    weights' TMA descriptors): ``warmup`` (or ``plan``, or a call) before capturing a CUDA graph. One call at a time per
    object (its workspace; the expert counts are left at zero for the next call), as one ``MoELayer`` per stream in
    FlashInfer; the weights come with each call, so one object can serve every layer of a shape.
    """

    def __init__(
        self,
        num_experts,
        topk,
        hidden_size,
        intermediate_size,
        max_tokens=8192,
        *,
        use_fused_finalize=False,
        activation=None,
        enable_pdl=None,
        per_token_scale=True,
        local_expert_offset=0,
        local_num_experts=None,
        device=None,
    ):
        # E: this rank's experts (the weights, counts and buffers); E_total: all experts (the routes per expert that
        # select_schedule's rules use, the routing width)
        self.E_total = num_experts
        self.E = num_experts if local_num_experts is None else local_num_experts
        self.base = local_expert_offset
        _require(
            self.base >= 0 and self.E >= 1 and self.base + self.E <= num_experts,
            f"local experts [{self.base}, {self.base + self.E}) outside the {num_experts} experts",
        )
        self.topk, self.H, self.I = topk, hidden_size, intermediate_size
        self.activation = as_activation(activation)
        # gated: gate/up weights of 2I rows (gate and up interleaved per 8); non-gated (ReLU2): the I up rows
        self.gated = is_gated(self.activation)
        self.N1 = 2 * intermediate_size if self.gated else intermediate_size
        check_support(num_experts, topk, hidden_size, intermediate_size)
        _require(max_tokens >= 1, f"max_tokens={max_tokens}: at least 1")
        self.max_tokens = max_tokens
        self.fused_finalize = use_fused_finalize
        self.enable_pdl = enable_pdl is not False
        # per-tensor input: the kernels take no row scales (GroupedGemm / DirectGemm unit_a_gs, Scatter /
        # ScatterChunks / RouteInput row_scales=False). Except the gate/up without Scatter (block_m <= 32, route_rows): there the per-token kernel reads unit row
        # scales from ``_ones`` (_queue_gate_up)
        self.row_scales = bool(per_token_scale)
        dev = torch.device("cuda") if device is None else torch.device(device)
        # an index-less "cuda" is the current device, so the weights' devices compare equal
        self.dev = (
            torch.device(dev.type, torch.cuda.current_device())
            if dev.index is None
            else dev
        )
        # (the object's device: its current stream fills the buffers below)
        with torch.cuda.device(self.dev):
            capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            # the workspace and the constants below are filled by kernels, which a capture only records: they would hold
            # nothing until a replay (a plan built inside a capture writes nothing to the device, _tokens_arg)
            raise RuntimeError(
                "CuteMoE: construct it before a CUDA graph capture (through FlashInfer: call the layer once first)"
            )
        props = torch.cuda.get_device_properties(self.dev)
        if not supported(props.major * 10 + props.minor):
            raise ValueError(
                f"CuteMoE: {props.name} (compute capability {props.major}.{props.minor}); the kernels need "
                f"datacenter Blackwell or Rubin (tcgen05): {', '.join(f'SM{a}' for a in SUPPORTED_ARCHS)}"
            )
        # the SM count, shared memory per SM and the most a CTA can opt in to (B200: 148, 233472, 232448)
        self.sms, self.sm_bytes = (
            props.multi_processor_count,
            props.shared_memory_per_multiprocessor,
        )
        self.cta_smem = props.shared_memory_per_block_optin
        # sm_107a: its own rules (weight pairs, K-128 MMAs, CTA-pair limits, by die), on top of SM100's
        self.sm107 = (props.major, props.minor) == (10, 7)
        self.rules = rubin.Rules() if self.sm107 else Rules()
        key = (
            num_experts,
            self.E,
            topk,
            hidden_size,
            intermediate_size,
            max_tokens,
            use_fused_finalize,
            self.sms,
            self.sm_bytes,
            self.cta_smem,
            self.gated,
            self.sm107,
        )
        if key not in _SIZES:
            sizes = {}
            for m in range(1, max_tokens + 1):
                for k, v in self._sizes(m).items():
                    sizes[k] = max(sizes.get(k, 0), v)
            _SIZES[key] = sizes
        self.ws = _Workspace(_SIZES[key], self.dev)
        self._dummy = torch.zeros(4, dtype=torch.int32, device=self.dev)
        self._mtab = torch.arange(
            max_tokens + 1, dtype=torch.int32, device=self.dev
        )  # M at index M (_tokens_arg)
        # per-tensor input: unit row scales for the gate/up without Scatter (_queue_gate_up)
        self._ones = (
            None
            if self.row_scales
            else torch.ones(max_tokens, dtype=torch.float32, device=self.dev)
        )
        d = self._dummy
        self._dc = _Call(*(d,) * (len(_Call._fields) - 1), dummy=True)
        self._plans = {}
        self._wok = {}  # the weights checked (addresses and layouts) -> their split copies on the dies (_weights)

    # ------------------------------------------------------------------------------------------------------ geometry

    def _geometry(self, m, local=ORDINARY):
        """The schedule and the grouped paths' row geometry of a batch of ``m`` tokens, for weights of the split layout
        ``local`` (``WeightLayout``), with whether each GEMM's weights run by die where they are split on the dies'
        memory (``die_w1`` / ``die_w2``: ``Rules.by_die``; the GEMMs also need the SM table, ``_die_table``). By die the
        long batches' gate/up pairs follow ``schedule_sm107.two_cta_gate_up(die=)``; the workspace is sized by the
        geometry without them, which pads no less."""
        E, N1, H, T, rules = self.E, self.N1, self.H, self.topk, self.rules
        # (routes per expert: of all experts)
        s = select_schedule(
            m,
            N1,
            T,
            H,
            self.E_total,
            direct=self.gated,
            gated=self.gated,
            sms=self.sms,
            sm_smem=self.sm_bytes,
            direct_ok=rules.direct_ok(local.w1_split),
        )
        g = dict(s=s, routes=m * T)
        if s.direct:
            return g
        bm, long = s.block_m, not s.launch_pdl
        by_die = (m, T, E, self.E_total, N1, H, self.I, long, bm, self.fused_finalize)
        die_w1 = local.w1_die and rules.by_die(*by_die, split=local.w1_split)
        die_w2 = local.w2_die and rules.by_die(*by_die, split=local.w2_split)
        # long batches: the token-major gate/up as CTA pairs where two_cta_gate_up, the experts padded to 256 rows;
        # non-gated with 256 not dividing I: 1-CTA (its last N tile's rows past I, GroupedGemm n_tail, 1-CTA only)
        two = (
            long
            and rules.two_cta_gate_up(m, T, H, N1, self.E_total, die_w1)
            and (self.gated or self.I % 256 == 0)
        )
        # long batches: the down GEMM as token-major CTA pairs (Rules.down_pairs); by die after a 1-CTA gate/up not
        # where schedule_sm107.die_long_down says so (then fused: 1-CTA token-major; unfused: weight-major, as CTA pairs
        # where two_cta_down)
        dpair = (
            long
            and rules.down_pairs(m, T, H, self.I, self.E_total, self.fused_finalize)
            and not (die_w2 and not rules.die_long_down(H, two))
        )
        pad = 2 * bm if two else bm
        rows = cdiv(m * T + E * (pad - 1), pad) * pad
        mb = token_bucket(m, self.max_tokens)
        g.update(
            bm=bm,
            long=long,
            two=two,
            dpair=dpair,
            die_w1=die_w1,
            die_w2=die_w2,
            pad=pad,
            rows=rows,
            tiles=rows // bm,
            chunks=cdiv(m, ROUTE_TOKENS),
            mb=mb,
            # the gate/up's tile table (place_tiles) holds the bucket's tiles
            tiles_cap=cdiv(mb * T + E * (pad - 1), pad) * pad // bm,
        )
        return g

    def _sizes(self, m):
        """Workspace bytes by buffer for a batch of ``m`` tokens (an upper bound of what ``_build`` views): on sm_107a
        for ordinary weights and the split layout's (``_geometry(local)``: the grouped path where the direct one would
        read the split layout)."""
        sz = self._sizes_of(m, ORDINARY)
        if self.sm107:
            for k, v in self._sizes_of(m, WeightLayout(True, True, True, True)).items():
                sz[k] = max(sz.get(k, 0), v)
        return sz

    def _sizes_of(self, m, local):
        g = self._geometry(m, local)
        E, N1, H, fused = self.E, self.N1, self.H, self.fused_finalize
        s, routes = g["s"], g["routes"]
        sz = dict(ids=routes * 4, wts=routes * 4)
        if s.direct:
            unit = not s.fuse_quantization
            sz.update(
                q=m * H // 2,
                sf=m * (H // 64) * 512,
                gs=m * 4,
                mid=routes * (N1 // 4 if unit else N1),
                mid_sf=routes * (N1 // 128) * 512 if unit else 0,
                routed=0 if fused else (routes + 1) * H * 2,
            )
            return sz
        rows, tiles, bm, long = g["rows"], g["tiles"], g["bm"], g["long"]
        sfm = 3 if long else sf_gather_mode(m, bm, H)
        k2 = self.I  # the intermediate's width (the down GEMM's K)
        sz.update(
            count=4,
            experts=tiles * 4,
            limits=tiles * 4,
            tbase=tiles * 4,
            inverse=routes * 4,
            tmaps=2 * self.sms * 512,
            # the tile counters (Rules.claim_words; _claims)
            claims=4 * self.rules.claim_words(self.sms),
            partial=(g["chunks"] + 1) * E * 4 if long else 0,
            eroute=E * g["mb"] * 4 if not long and bm <= 32 else 0,
            ecount=0 if long else E * 4,
            q=rows * 4 if long else rows * H // 2,
            sf=rows * H // 16
            if sfm == 3
            else rows * 4
            if sfm == 1
            else tiles * (H // 64) * 512,
            gs=rows * 4,
            q2=rows * k2 // 2,
            sf2=tiles * (k2 // 64) * 512,
            routed=0 if fused else (rows + 1) * H * 2,
            rtok=rows * 4 if fused else 0,
            rwt=rows * 4 if fused else 0,
            # the down GEMM's pair tiles (count, then each pair's first block; at most tiles of them)
            pairs=(tiles + 1) * 4 if g["dpair"] else 0,
        )
        return sz

    # ---------------------------------------------------------------------------------------------------------- plans

    def plan(self, m, weights_dtype=torch.float32, local=ORDINARY):
        """The ``Plan`` of a batch of ``m`` tokens whose routing weights (topk_weights) are of ``weights_dtype`` (FP32,
        BF16 or FP16) for weights of the split layout ``local`` (``_weights``: w1 / w2 split on their dies' memory, w1 /
        w2 themselves split), built on first use."""
        _require(
            1 <= m <= self.max_tokens,
            f"M={m} outside 1..{self.max_tokens} (max_tokens)",
        )
        _require(
            weights_dtype in ROUTE_WEIGHT_TYPES,
            f"routing weights of {weights_dtype}",
            TypeError,
        )
        local = WeightLayout(*local)
        key = (m, weights_dtype, local)
        if key not in self._plans:
            # compiled, and its buffers made, on this object's device
            with torch.cuda.device(self.dev):
                self._plans[key] = self._build(
                    m, ROUTE_WEIGHT_TYPES[weights_dtype], local
                )
        return self._plans[key]

    def warmup(
        self,
        ms=None,
        *,
        weights_dtypes=(torch.float32,),
        weights=None,
    ):
        """Build the plans of the batch sizes ``ms`` (default: every M up to max_tokens) for the routing weights' types
        ``weights_dtypes`` before their first call, compiling the kernels this
        process has not compiled yet; with ``weights`` (``KernelWeights`` or a weight view), also the direct path's
        TMA descriptors of those weights. A first call does both otherwise, and a CUDA graph capture cannot: the
        descriptors are copied to the device. The plans are per split copies of the weights (``_weights``): without
        ``weights``, those of weights without them. Returns the number of kernels compiled."""
        ms = range(1, self.max_tokens + 1) if ms is None else ms
        c = None
        local = ORDINARY
        if weights is not None:
            w, _, local = self._weights(weights)
            d = self._dummy
            c = _Call(d, d, d, d, d, d, d, *w)
        n = len(_COMPILED)
        with torch.cuda.device(self.dev):
            for m in ms:
                for wd in weights_dtypes:
                    pl = self.plan(m, wd, local)
                    for which in pl.desc_of if c is not None else ():
                        pl.desc(c, which, self._dummy)
        return len(_COMPILED) - n

    def _add(self, pl, op, specs, stream):
        """Queue the kernel ``op`` with the argument ``specs`` (constants and ``_V``), compiled once per process per
        device and configuration (the device, the arguments' types and ``_config_key(op)``; its placeholder arguments
        built only then); returns the op compiled for it."""
        if not self.enable_pdl:  # the same kernel launched without PDL (gemm.use_pdl)
            op.no_pdl = True
        key = (self.dev.index, _spec_key(specs), _config_key(op))
        if key in _COMPILED:
            op, compiled = _COMPILED[key]
        else:
            args = [s.f(self._dc) if isinstance(s, _V) else s for s in specs]
            op, compiled = _compile(key, op, *args, stream)
        pl.launches.append((compiled, list(specs)))
        return op

    def _build(self, m, wdt=F32, local=ORDINARY):
        """The ``Plan`` of a batch of ``m`` tokens: the direct path (``_build_direct``) or the grouped paths
        (``_build_grouped``), its kernels compiled and queued in launch order, for weights with the split copies
        ``local``."""
        g = self._geometry(m, local)
        pl = Plan(m, self.fused_finalize)
        pl.sched = g["s"]
        # the routing kernel's copy of the caller's weights (0 for skipped routes)
        pl.wts = self.ws.view("wts", (m, self.topk), torch.float32)
        # the caller's weights' type, read by the routing kernel (SelectExperts / RouteInput); expert parallelism:
        # local = id - base
        b = _Build(
            m,
            self.base,
            wdt,
            g,
            cuda.CUstream(torch.cuda.current_stream(self.dev).cuda_stream),
            local,
        )
        if g["s"].direct:
            self._build_direct(pl, b)
        else:
            self._build_grouped(pl, b)
        return pl

    def _build_direct(self, pl, b):
        """M <= 4 (``select_schedule``): RouteInput -> DirectGemm gate/up -> DirectGemm down [-> ReduceRoutes]."""
        E, N1, H, T = self.E, self.N1, self.H, self.topk
        m, base, wdt, stream = b.m, b.base, b.wdt, b.stream
        act, fused, ws, dummy = (
            self.activation,
            self.fused_finalize,
            self.ws,
            self._dummy,
        )
        s, routes = pl.sched, b.g["routes"]
        f32, bf16 = torch.float32, torch.bfloat16
        # fuse_quantization (512 <= I <= 768): the down GEMM quantizes the BF16 intermediate per token; else
        # (direct_unit_stages, select_schedule) the gate/up quantizes it with block scales only (DirectGemm unit_out,
        # the grouped paths' numbers) and the down loads it through the TMA
        unit = not s.fuse_quantization
        pl.mid_unit = unit
        q, sf, gs = (
            ws.view("q", (m, H // 2)),
            ws.view("sf", (m, H // 64, 512)),
            ws.view("gs", (m,), f32),
        )
        mid = (
            ws.view("mid", (routes, N1 // 4))
            if unit
            else ws.view("mid", (routes, N1 // 2), bf16)
        )
        mid_sf = ws.view("mid_sf", (routes, N1 // 128, 512)) if unit else dummy
        routed = (
            dummy if fused else ws.view("routed", (routes + 1, H), bf16)[1:]
        )  # row -1: zeros (skipped routes)
        # copy the input rows (bound at call time) and the routing weights; every weight load before its GEMM's PDL
        # wait: both GEMMs read the caller's ids before their wait (the gate/up triggers after its wait)
        op = RouteInput(
            H,
            num_experts=E,
            topk=T,
            fused=fused,
            base=base,
            win_dtype=wdt,
            row_scales=self.row_scales,
        )
        self._add(
            pl,
            op,
            [
                _arg("q", U8),
                _arg("sf", U8, 4),
                _arg("gs", F32, 4),
                _ptr(q, U8),
                _ptr(sf, U8),
                _ptr(gs, F32),
                _arg("ids", I32),
                _arg("wts", F32),
                _arg("out", BF16),
                _arg("win", wdt),
                I32(m),
            ],
            stream,
        )
        # no L2 evict_first on the direct path (the grouped paths: weight_evict)
        gu = DirectGemm(
            N1,
            H,
            s.gate_up.block_k,
            s.gate_up.stages,
            True,
            T,
            trigger_late=True,
            unit_out=unit,
            unit_a_gs=not self.row_scales,
            activation=act,
            num_experts=E,
            base=base,
            wsplit=b.local.w1_split,
        )
        pl.desc_of["gu"] = (gu, q, sf, "w1", "w1_sf")
        mid_t = U8 if unit else BF16
        self._add(
            pl,
            gu,
            [
                _ptr(gs, F32),
                _arg("w1_gs", F32),
                _arg("ids", I32),
                _ptr(mid, mid_t),
                _V(lambda c: pl.desc(c, "gu", dummy)),
                _ptr(mid_sf, U8) if unit else _ptr(gs, BF16),
                _ptr(dummy, F32),  # (rw_ptr: the down GEMM's)
                I32(routes),
                I32(E),
            ],
            stream,
        )
        kd = N1 // 2
        # (fused: the routes added into the output with their routing weights, rw_ptr)
        dn = DirectGemm(
            H,
            kd,
            s.down.block_k,
            s.down.stages if unit else kd // s.down.block_k,
            False,
            1,
            x_quant=not unit,
            unit_a_gs=unit,
            fused_out=T if fused else 0,
            num_experts=E,
            base=base,
            wsplit=b.local.w2_split,
        )
        pl.desc_of["dn"] = (
            dn,
            mid if unit else None,
            mid_sf if unit else None,
            "w2",
            "w2_sf",
        )
        self._add(
            pl,
            dn,
            [
                _arg("w2_gs", F32),
                _arg("w2_gs", F32),
                _arg("ids", I32),
                _arg("out", BF16) if fused else _ptr(routed, BF16),
                _V(lambda c: pl.desc(c, "dn", dummy)),
                _ptr(dummy, BF16) if unit else _ptr(mid, BF16),
                _arg("wts", F32) if fused else _ptr(dummy, F32),
                I32(routes),
                I32(E),
            ],
            stream,
        )
        if fused:
            return
        # (a skipped route's row is zeros and its weight 0)
        red = ReduceRoutes(H, T, 128, 1, inverse=False, launch_pdl=s.launch_pdl)
        self._add(
            pl,
            red,
            [
                _ptr(routed, BF16),
                _arg("wts", F32),
                _arg("out", BF16),
                _ptr(dummy, I32),
                _ptr(dummy, I32),
                I32(m),
            ],
            stream,
        )

    def _build_grouped(self, pl, b):
        """The short (PDL) and long batches: SelectExperts [-> ScanCounts] [-> Scatter / ScatterChunks] -> gate/up
        GEMM -> down GEMM [-> ReduceRoutes] (the module docstring): first every decision (the launch choices,
        ``_grouped_choices``; the GEMMs', ``_gate_up_spec`` / ``_down_spec``), then the workspace views
        (``_grouped_views``) and the kernels in launch order.

        The gate/up epilogue quantizes its SwiGLU output with a unit second-level scale (block scales only, as
        FlashInfer prims_ts; GroupedGemm act); the down GEMM then neither loads nor multiplies row scales (unit_a_gs)."""
        c = self._grouped_choices(b)
        gu, dn = self._gate_up_spec(b, c), self._down_spec(b, c)
        v = self._grouped_views(pl, b, c)
        self._queue_routing(pl, b, c, v)
        self._queue_gate_up(pl, b, c, v, gu)
        self._queue_down(pl, b, c, v, dn)

    def _grouped_choices(self, b):
        """The grouped paths' launch choices for a batch (``_Choices``): tile claiming, the gate/up's tile placement,
        the gate/up's activation block-scale source."""
        E, N1, H, T = self.E, self.N1, self.H, self.topk
        m, g = b.m, b.g
        s, routes, bm, long = g["s"], g["routes"], g["bm"], g["long"]
        pdl = s.launch_pdl
        # tiles from which the grouped GEMMs claim (claim_tiles), from an upper bound on the launch's row blocks. The
        # gate/up claims only while an expert's routes fit a token tile on average (routes < E * bm).
        sms = self.sms
        rb = routes // bm + min(routes, E)
        gu_claim = (
            claim_tiles(s.gate_up.block_n, H, sms, rb * cdiv(N1, s.gate_up.block_n))
            if pdl and s.gate_up.block_n == 128 and routes < self.E_total * bm
            else 0
        )
        if (
            not gu_claim
            and pdl
            and not long
            and not any(b.local)
            and self.rules.gate_up_claim(m, H)
        ):
            gu_claim = 1  # sm_107a: long tiles claimed from the first wave on (schedule_sm107.gate_up_claim)
        dn_claim = (
            claim_tiles(s.down.block_n, self.I, sms, rb * cdiv(H, s.down.block_n))
            if pdl
            else 0
        )
        # short batches: SelectExperts ranks each route within its expert (atomics on ecount, zero on entry); the
        # Scatter (block_m 64) or the gate/up through eroute (block_m <= 32) turns ranks into rows; ReduceRoutes, or
        # the down GEMM with the fused finalize, zeroes ecount for the next call.
        ranked = not long
        # short batches: every gate/up CTA places the tiles itself from the expert counts (GroupedGemm place_tiles;
        # CTA 0 publishes the table for the down GEMM), instead of the Scatter. block_m <= 32: no Scatter
        # (SelectExperts lists each expert's routes in eroute; the gate/up gathers rows and block scales by token);
        # block_m 64: the Scatter still copies the rows but triggers right after its wait. Only where the CTA's table
        # fits next to the gate/up's stages without fewer CTAs per SM, else the Scatter places (block_m 64 with 4
        # stages fills the shared memory).
        # The table and eroute's stride are static: sized for the batch's token_bucket (tiles_cap tiles, stride mb).
        place = 0
        if ranked and pdl:
            gu0 = s.gate_up
            if gate_up_4th_stage(gu_claim, bm, gu0.block_k, H):
                gu0 = gu0._replace(stages=4)

            def gu_smem(**kw):
                return GroupedGemm(
                    N1,
                    H,
                    bm,
                    gu0.block_n,
                    gu0.block_k,
                    gu0.stages,
                    True,
                    launch_pdl=pdl,
                    activation=self.activation,
                    **({"unit_a_gs": not self.row_scales} | kw),
                ).smem_bytes()

            b0 = gu_smem(x_sf_gather=sf_gather_mode(m, bm, H))
            b1 = (
                gu_smem(
                    x_sf_gather=2,
                    x_gather=True,
                    route_rows=T,
                    place_tiles=1,
                    max_tiles=g["tiles_cap"],
                    tokens=g["mb"],
                    place_experts=E,
                    unit_a_gs=False,  # (the per-token kernel, _queue_gate_up)
                )
                if bm <= 32
                else gu_smem(
                    x_sf_gather=sf_gather_mode(m, bm, H),
                    place_tiles=2,
                    max_tiles=g["tiles_cap"],
                    place_experts=E,
                )
            )
            if b1 <= self.cta_smem and min(2, self.sm_bytes // b1) == min(
                2, self.sm_bytes // b0
            ):
                place = 1 if bm <= 32 else 2
        ns = place == 1  # no Scatter
        # gate/up activation block scales (sf_gather_mode): the scatter's row-major copy for the long batches' token-
        # major GEMM (its MMA's A scales, rearranged by the scale warps) and for mode 3, packed per tile for mode 0;
        # mode 1: each row's token
        sf_gather = 3 if long else 2 if ns else sf_gather_mode(m, bm, H)
        return _Choices(pdl, ranked, gu_claim, dn_claim, place, ns, sf_gather)

    def _grouped_views(self, pl, b, c):
        """The grouped paths' workspace views for a batch (``_Workspace.view``; the plan's rows in ``pl.rows``)."""
        E, H = self.E, self.H
        g, ws, dummy, fused = b.g, self.ws, self._dummy, self.fused_finalize
        rows, tiles, long = g["rows"], g["tiles"], g["long"]
        i32, f32, bf16 = torch.int32, torch.float32, torch.bfloat16
        pl.rows = rows
        k2 = self.I  # the intermediate's width (the down GEMM's K)
        v = SimpleNamespace(
            count=ws.view("count", (1,), i32),
            experts=ws.view("experts", (tiles,), i32),
            limits=ws.view("limits", (tiles,), i32),
            inverse=ws.view("inverse", (g["routes"],), i32),
            # the tile counters (gate/up, down), each left at zero by its launch
            claims=ws.view("claims", (self.rules.claim_words(self.sms),), i32)
            if c.gu_claim or c.dn_claim or b.local.w1_die or b.local.w2_die
            else dummy,
            partial=ws.view("partial", ((g["chunks"] + 1) * E,), i32)
            if long
            else dummy,
            eroute=ws.view("eroute", (E * g["mb"],), i32) if c.ns else dummy,
            tbase=ws.view("tbase", (tiles,), i32) if c.place else dummy,
            pairs=ws.view("pairs", (tiles + 1,), i32) if g["dpair"] else dummy,
            ecount=ws.view("ecount", (E,), i32) if c.ranked else dummy,
            # long batches: the gate/up gathers the input rows by token (GroupedGemm x_gather) and ScatterChunks writes
            # each row's token (Int32, in q) instead of copying the FP4 row
            q=ws.view("q", (rows, 4)) if long else ws.view("q", (rows, H // 2)),
            sf=(
                ws.view("sf", (rows, H // 16))
                if c.sf_gather == 3
                else ws.view("sf", (rows,), i32)
                if c.sf_gather == 1
                else dummy
                if c.sf_gather == 2
                else ws.view("sf", (tiles, H // 64, 512))
            ),
            gs=ws.view("gs", (rows,), f32),
            # the NVFP4 intermediate (block scales packed per tile; no row scales)
            q2=ws.view("q2", (rows, k2 // 2)),
            sf2=ws.view("sf2", (tiles, k2 // 64, 512)),
            # row -1 (in front of the rows, never written): zeros, read by ReduceRoutes for skipped routes (inverse -1)
            routed=dummy if fused else ws.view("routed", (rows + 1, H), bf16)[1:],
            # fused finalize: each routed row's token and routing weight (Scatter(fused)), for the down GEMM's adds
            rtok=ws.view("rtok", (rows,), i32) if fused else dummy,
            rwt=ws.view("rwt", (rows,), f32) if fused else dummy,
        )
        v.counts = v.ecount if c.ranked else v.partial
        return v

    def _queue_routing(self, pl, b, c, v):
        """The routing kernel (the caller's ids), the long batches' ScanCounts and the scatter."""
        E, H, T = self.E, self.H, self.topk
        m, base, wdt, g, stream = b.m, b.base, b.wdt, b.g, b.stream
        bm, long, pad, mb, fused, pdl = (
            g["bm"],
            g["long"],
            g["pad"],
            g["mb"],
            self.fused_finalize,
            c.pdl,
        )
        rpc, warps = (ROUTE_TOKENS, 4) if long else (1, 1)
        # ids outside [0, E) are skipped (FlashInfer TRT-LLM's routing skips ids outside the rank's
        # experts): not counted or ranked, inverse -1 (ReduceRoutes reads the zero row in front of routed), their
        # weights copied as 0 (the caller's may be NaN); with the fused finalize and no Scatter, a token whose slot 0
        # is skipped has its output row zeroed here (the gate/up's gather warps zero the rows of slot-0 routes)
        zero = H if c.ns and fused else 0
        op = SelectExperts(
            E,
            T,
            rpc,
            warps,
            partial=long,
            launch_pdl=pdl,
            ranks=c.ranked,
            eroute=mb if c.ns else 0,
            zero_out=zero,
            base=base,
            win_dtype=wdt,
            atomic_offsets=atomic_offsets(m, long),
        )
        self._add(
            pl,
            op,
            [
                _arg("ids", I32),
                _arg("wts", F32),
                _ptr(v.count, I32),
                _ptr(v.counts, I32),
                _ptr(v.inverse, I32),
                _ptr(v.eroute, I32, 4),
                _arg("out", BF16),
                _arg("win", wdt),
                I32(m),
            ],
            stream,
        )
        if long and not atomic_offsets(m, long):
            op = ScanCounts(E)
            self._add(pl, op, [_ptr(v.partial, I32), I32(g["chunks"])], stream)
        # scatter of the input rows
        if long:  # per chunk (ScatterChunks); max(chunk, E) threads per CTA
            ch = ROUTE_TOKENS * T  # a routing CTA's routes (128 at topk 8)
            op = ScatterChunks(
                H,
                T,
                num_experts=E,
                chunk=ch,
                pad_m=pad,
                # at least 32 routes per CTA (ranks by warp match: ScatterChunks.warp_rank; Cohere North-Mini-Code 1.0,
                # topk 8: 4 tokens instead of 2, 0.977-0.996x the time at M = 1024-16384) and 64 threads per expert
                tokens_per_cta=max(
                    min(ROUTE_TOKENS, 1 << (-(-32 // T) - 1).bit_length()),
                    2,
                    1 << (-(-max(ch, E) // 64) - 1).bit_length(),
                ),
                fused=fused,
                base=base,
                row_scales=self.row_scales,
                pairs=g["dpair"],
                totals_first=atomic_offsets(m, long),
            )
        else:
            # about 128 CTAs (up to 8 tokens per CTA)
            op = Scatter(
                H,
                T,
                bm,
                tokens_per_cta=min(8, max(1, m // 128)),
                num_experts=E,
                rowtok=c.sf_gather == 1,
                sf_linear=c.sf_gather == 3,
                fused=fused,
                early=c.place == 2,
                base=base,
                row_scales=self.row_scales,
            )
        if not c.ns:
            # the scatter also takes the routing weights and stores the rows' tokens and weights (fused finalize; the
            # Scatter also zeroes the output rows there, ScatterChunks leaves that to the gate/up: zero_rows)
            self._add(
                pl,
                op,
                [
                    _arg("q", U8),
                    _arg("sf", U8, 4),
                    _arg("gs", F32, 4),
                    _ptr(v.inverse, I32),
                    _ptr(v.q, U8),
                    _ptr(v.sf, U8),
                    _ptr(v.gs, F32),
                    _arg("ids", I32),
                    _ptr(v.counts, I32),
                    _ptr(v.experts, I32),
                    _ptr(v.limits, I32),
                    _ptr(v.count, I32),
                    _arg("wts", F32, 4),
                    _ptr(v.rtok, I32, 4),
                    _ptr(v.rwt, F32, 4),
                    _arg("out", BF16),
                ]
                + (
                    [_ptr(v.pairs, I32, 4)] if long else []
                )  # ScatterChunks: the pair tiles
                + [I32(m)],
                stream,
            )

    def _tokens_arg(self, m):
        """An Int32 [1] holding M, for the long batches' gate/up that zeroes the output's M rows (zero_rows): a slice of
        the table filled at construction, so that building a plan writes nothing to the device (inside a CUDA graph
        capture such a write would only happen at a replay, and a call before it would read 0)."""
        return self._mtab[m : m + 1]

    @staticmethod
    def _most_stages(n, k, bm, tiles, act, cap, **kw):
        """The most stages (2-16) of ``tiles`` (block_n, block_k) whose ``GroupedGemm(n, k, bm, ..., act, **kw)`` fits
        ``cap`` bytes of shared memory."""
        return max(
            st
            for st in range(2, 17)
            if GroupedGemm(
                n, k, bm, tiles.block_n, tiles.block_k, st, act, **kw
            ).smem_bytes()
            <= cap
        )

    def _claims(self, v, gemm, die, pairs):
        """A grouped GEMM's tile counters (``claims``, Rules.claim_words Int32): ``gemm`` "gu" / "dn" at 0 / 1; by die
        (GroupedGemm(die), sm_107a) the 1-CTA GEMMs' blocks of 6 at 8 / 16 and the CTA pairs' (``pairs``) blocks of
        ``rubin.pair_claim_words`` (a rank slot per pair) from 32."""
        if not die:
            return v.claims[0:1] if gemm == "gu" else v.claims[1:2]
        if pairs:
            n = rubin.pair_claim_words(self.sms)
            return (
                v.claims[32 : 32 + n] if gemm == "gu" else v.claims[32 + n : 32 + 2 * n]
            )
        return v.claims[8:14] if gemm == "gu" else v.claims[16:22]

    def _gate_up_spec(self, b, c):
        """The gate/up GEMM's launch decisions (``_GemmSpec``): the schedule's tiles, 5 stages as CTA pairs, a 4th stage
        where it claims (gate_up_4th_stage); by die (``_die_table`` and the geometry's ``die_w1``) over the split
        layout, else ``wsplit`` over it (claiming from the first wave in short batches); on sm_107a's rules weight
        pairs (their K tile and the most stages that fit) or K 256 x 8 stages at block_m 16, and by die without weight
        pairs the most stages of die_cta_smem."""
        E, N1, H, T = self.E, self.N1, self.H, self.topk
        m, g, rules = b.m, b.g, self.rules
        bm, long, two, mb = g["bm"], g["long"], g["two"], g["mb"]
        fused, pdl, ns, place, sf_gather = (
            self.fused_finalize,
            c.pdl,
            c.ns,
            c.place,
            c.sf_gather,
        )
        gu = g["s"].gate_up
        if two:
            gu = gu._replace(
                stages=5
            )  # 2-CTA (half the weight rows per CTA): 5 stages fit
        if gate_up_4th_stage(c.gu_claim, bm, gu.block_k, H):
            # a 4th stage (it fits since the SwiGLU epilogue needs no scratch) where the launch claims its tiles and
            # the K loop has at least 8 stages of K 512 (gate_up_4th_stage)
            gu = gu._replace(stages=4)
        gu_ev = weight_evict("GU", m, H // 512 if gu.block_k == 512 else 0, long, bm)
        # per-tensor input: the gate/up loads no row scales (unit_a_gs), except without Scatter (route_rows): there the
        # per-token kernel reads unit row scales (self._ones), the one compiled for per-token input. Its epilogue
        # without the row-scale loads made cohere-nmc1.0 / qwen3.6-35b M=8-32 0.5-2% slower (the per-tensor A/B)
        unit_gs = not self.row_scales and not ns
        # long batches with the fused finalize: the gate/up's load warp zeroes the output (ScatterChunks' serial pass
        # did before: dsv3 M=16384 54 instead of 17 us), not its epilogue (where H is small the epilogue limits)
        zero_rows = long and fused
        gkw = dict(
            launch_pdl=pdl,
            evict_weights=gu_ev,
            claim_tiles=c.gu_claim,
            x_sf_gather=sf_gather,
            two_cta=two,
            x_gather=long or ns,
            activation=self.activation,
            route_rows=T if ns else 0,
            place_tiles=place,
            max_tiles=g["tiles_cap"] if place else 0,
            tokens=mb if ns else 0,
            zero_out=H if ns and fused else 0,
            zero_rows=H if zero_rows else 0,
            place_experts=E if place else 0,
            token_major=long,
            unit_a_gs=unit_gs,
            # SelectExperts' atomic totals, read by ScatterChunks: zero for the next call
            clear=E if atomic_offsets(m, long) else 0,
            k128=rules.k128(long),
            # sm_107a: the 1-CTA token-major gate/up's weights with the 128 B L2 promotion (not by die, below)
            w_l2_256=rules.gate_up_w_l2_256(H, long, two),
            worker_regs=rules.gate_up_worker_regs(long, self.gated),
        )
        # the split copy on its dies' memory: by die (short batches claiming per die; long batches in static per-die
        # lists)
        die = self._die_table(b, 0) is not None and g["die_w1"]
        if die:
            # (by die the weights' 256 B promotion stays: their memory is the SM's die's)
            gkw.update(die=self._die_table(b, 0), wsplit=E, w_l2_256=True)
        elif b.local.w1_split:
            gkw.update(wsplit=E)  # "split": the split layout without the die schedule
            if not long:
                gkw.update(claim_tiles=1)
        if not long and rules.weight_pair_gate_up(
            m, N1, sf_gather, self.E, self.E_total, self.topk, self.sms, die
        ):
            # weight pairs (not by die): the K tile of weight_pair_gate_up_k (256 at H >= 2048 and block_m <= 32), the
            # most stages that fit
            gkw["wpair"] = True
            gu = gu._replace(block_k=rules.weight_pair_gate_up_k(H, bm, gu.block_k))
            cap = (
                rules.die_cta_smem(H, self.cta_smem, False, fused)
                if die
                else self.cta_smem
            )
            gu = gu._replace(stages=self._most_stages(N1, H, bm, gu, True, cap, **gkw))
        elif not long and rules.gate_up_k256(bm, die, self.gated):
            gu = gu._replace(block_k=256, stages=8)
        if not long and die and "wpair" not in gkw and rules.die_gate_up_stages(m, H):
            # by die without weight pairs: the most stages that fit die_cta_smem
            cap = rules.die_cta_smem(H, self.cta_smem, False, fused)
            gu = gu._replace(stages=self._most_stages(N1, H, bm, gu, True, cap, **gkw))
        return _GemmSpec(gu, gkw, die, "w1d" if die and not b.local.w1_split else "w1")

    def _queue_gate_up(self, pl, b, c, v, spec):
        """The gate/up GEMM of ``spec`` (``_gate_up_spec``)."""
        N1, H = self.N1, self.H
        m, g, stream = b.m, b.g, b.stream
        bm, long, two, tiles = g["bm"], g["long"], g["two"], g["tiles"]
        fused, ns, place, sf_gather = self.fused_finalize, c.ns, c.place, c.sf_gather
        gu = spec.tiles
        pl.sched = pl.sched._replace(gate_up=gu)
        ones_gs = not self.row_scales and ns
        zero_rows = long and fused
        self._grouped(
            pl,
            GroupedGemm(
                N1,
                H,
                bm,
                gu.block_n,
                gu.block_k,
                gu.stages,
                True,
                **spec.kw,
            ),
            # the activation rows: the MoE input's (x_gather; no Scatter) or the scatter's copies; their
            # block scales: the input's (modes 1, 2) or the scatter's copy; row scales likewise
            _arg("q", FP4, 16) if long or ns else _ptr(v.q, FP4, 32),
            _arg("sf", FP8, 16) if sf_gather in (1, 2) else _ptr(v.sf, FP8, 16),
            spec.weights,
            (_ptr(self._ones, F32) if ones_gs else _arg("gs", F32))
            if ns
            else _ptr(v.gs, F32),
            _ptr(v.q2, U8),
            self._claims(v, "gu", spec.die, two),
            tiles * cdiv(N1, gu.block_n),
            stream,
            tok=v.eroute if ns else v.q if long else v.sf if sf_gather == 1 else None,
            osf=v.sf2,
            tb=self._tokens_arg(m) if zero_rows else v.tbase if place else None,
            inv=(_arg("out", I32, 4) if fused else _ptr(v.inverse, I32, 4))
            if ns or zero_rows
            else None,
            clr=v.partial if atomic_offsets(m, long) else v.ecount if place else None,
        )

    def _down_spec(self, b, c):
        """The down GEMM's launch decisions (``_GemmSpec``). Long batches, fused or as CTA pairs (``dpair``):
        token-major (GroupedGemm.pick_tiles_token_major), by die (the geometry's ``die_w2``) 1-CTA at bn 256 with the
        stages of die_long_down_smem, on sm_107a's rules the pairs over two N tiles (wide_down_pairs: K 256, the most
        stages of sm_107a's shared memory). Else weight-major (GroupedGemm.pick_tiles; unfused long batches as CTA pairs
        where two_cta_down), by die or ``wsplit``; on sm_107a's rules weight pairs (weight_pair_down) and the shared
        memory of short_down_smem / die_cta_smem / die_long_down_smem."""
        E, H, T, k2 = self.E, self.H, self.topk, self.I
        m, g, rules = b.m, b.g, self.rules
        bm, long, two = g["bm"], g["long"], g["two"]
        fused, pdl, ns = self.fused_finalize, c.pdl, c.ns
        # non-gated shapes with 256 not dividing I (e.g. Nemotron 3 Super): the down GEMM's K tiles of 512 / 256, the
        # last one past I filled with zeros by the TMA (GroupedGemm k_tail)
        ktk = {"k_tail": True} if not self.gated and k2 % 256 else {}
        # unfused long batches: the down GEMM as weight-major CTA pairs where its MMAs bound it (two_cta_down)
        wm2 = long and not fused and two_cta_down(m, T, H, k2, E)
        # weight-major (unfused) long batches with at least DOWN_MMA_RPE routes per expert: K tiles of 256 with a K
        # tail (less zero fill past I: Nemotron 3 Super from M=2979) or as CTA pairs with I >= 4096 a multiple of 256
        # (a gated I % 256 == 128 has no K tail: its K tiles stay 128)
        k256 = (
            long
            and m * T >= DOWN_MMA_RPE * E
            and (bool(ktk) or (wm2 and k2 >= 4096 and k2 % 256 == 0))
        )
        if long and (fused or g["dpair"]):
            # Long batches, fused: token-major (128 tokens x bn weight rows per tile, one CTA per SM, tiles from
            # GroupedGemm.pick_tiles_token_major), each tile row added into its token's output row with one bulk
            # reduce; as CTA pairs over ScatterChunks' pair tiles where down_pairs (else skipping the empty halves of
            # the gate/up pairs' padding). Unfused (down_pairs only): the same CTA pairs, each tile row stored into its
            # routed row with one bulk copy.
            dp = g["dpair"]
            pk = dict(two_cta=True, pair_table=True) if dp else dict(skip_empty=two)
            # by die over the split copy (not skip_empty); 1-CTA by die: bn 256 and the stages of die_long_down_smem
            die = (dp or not two) and self._die_table(b, 1) is not None and g["die_w2"]
            die1 = bool(die) and not dp
            dbn, dk, dst, acc = GroupedGemm.pick_tiles_token_major(
                H,
                k2,
                cta_smem=rules.die_long_down_smem() if die1 else self.cta_smem,
                bn=256 if die1 else None,
                **pk,
                **ktk,
            )
            pk = dict(pk, k128=rules.k128(long))
            if die:
                pk = dict(pk, die=self._die_table(b, 1), wsplit=E)
            elif b.local.w2_split:
                pk = dict(pk, wsplit=E)
            # sm_107a: two N tiles per pair tile, K 256 and the stages of 327 KB (wide_down_pairs)
            wide = dp and rules.wide_down_pairs(
                H, k2, dbn, bool(ktk), split=bool(die or b.local.w2_split), fused=fused
            )
            tm = dict(token_major=True, fused_out=fused, unit_a_gs=not fused)
            if wide:
                pk = dict(pk, wide=True)
                dk, acc = 256, 1
                dst = self._most_stages(
                    H,
                    k2,
                    bm,
                    Tiles(dbn, dk, 0),
                    False,
                    rules.max_cta_smem,
                    acc_stages=1,
                    **tm,
                    **pk,
                )
            # (pairs: the evict-first policy follows row blocks, not pair tiles)
            ev = weight_evict("DN", m) and fused and not dp
            kw = dict(evict_weights=ev, acc_stages=acc, **tm, **pk, **ktk)
            return _GemmSpec(
                Tiles(dbn, dk, dst),
                kw,
                die,
                "w2d" if die and not b.local.w2_split else "w2",
                acc,
                token_major=True,
                pairs=dp,
                wide=wide,
            )
        fkw = (
            dict(fused_out=True, clear=E, unit_a_gs=False)
            if fused
            else dict(unit_a_gs=True)
        )
        if wm2:
            fkw = dict(fkw, two_cta=True)
        fkw = dict(fkw, k128=rules.k128(long))
        # the split copy on its dies' memory: by die (not skip_empty; claiming per die, except the CTA pairs: static
        # per-die lists)
        die = not two and self._die_table(b, 1) is not None and g["die_w2"]
        claim = c.dn_claim
        if die:
            fkw = dict(fkw, die=self._die_table(b, 1), wsplit=E)
        elif b.local.w2_split:
            fkw = dict(fkw, wsplit=E)
            # claiming from the first wave; not as CTA pairs, nor after the gate/up pairs (skip_empty: the static
            # order skips the padding's empty row blocks)
            if not wm2 and not two:
                claim = 1
        wpair = not long and rules.weight_pair_down(m, k2, die)
        # the stages' shared memory: short batches short_down_smem, by die die_cta_smem; long batches by die 1-CTA
        # die_long_down_smem, else the device's
        if die:
            cap = (
                (rules.die_long_down_smem() if not wm2 else self.cta_smem)
                if long
                else rules.die_cta_smem(H, self.cta_smem, True, fused)
            )
        else:
            cap = (
                self.cta_smem
                if long
                else rules.short_down_smem(m, H, k2, bm, wpair, self.cta_smem)
            )
        dk, dst, acc = GroupedGemm.pick_tiles(
            H,
            k2,
            bm,
            False,
            tile_stages=long,
            sm_smem=self.sm_bytes,
            cta_smem=cap,
            claim_tiles=claim,
            skip_empty=two,
            launch_pdl=pdl,
            k256=k256,
            **fkw,
            **ktk,
        )
        if wpair:
            # weight pairs: K tiles of weight_pair_down_k, the most stages that fit, two accumulators; no L2 prefetch
            fkw = dict(fkw, wpair=True)
            dk, acc = rules.weight_pair_down_k(bm, k2, fused), 2
            dst = GroupedGemm.fit_stages(
                H,
                k2,
                bm,
                dk,
                False,
                capacity=cap,
                acc_stages=acc,
                claim_tiles=claim,
                skip_empty=two,
                launch_pdl=pdl,
                **fkw,
                **ktk,
            )
        # the fused down GEMM without Scatter takes each row's token and routing weight through eroute
        eroute = ns and fused
        kw = dict(
            launch_pdl=pdl,
            l2_tiles=down_l2_tiles(m, H, k2) if pdl and not wpair else 0,
            evict_weights=weight_evict("DN", m),
            claim_tiles=claim,
            skip_empty=two,
            acc_stages=acc,
            route_rows=T if eroute else 0,
            **fkw,
            **ktk,
        )
        return _GemmSpec(
            Tiles(128, dk, dst),
            kw,
            die,
            "w2d" if die and not b.local.w2_split else "w2",
            acc,
            pairs=wm2,
            eroute=eroute,
        )

    def _queue_down(self, pl, b, c, v, spec):
        """The down GEMM and, without the fused finalize, ReduceRoutes.

        The down GEMM's K tile, stages and accumulators follow from its shared memory (GroupedGemm.pick_tiles): two
        CTAs per SM where half the shared memory holds a whole tile's K loop, else one CTA with as many stages as fit
        (K 512 first), and two accumulators where the TMEM allows. Long batches' two-CTA launches keep just a tile's K
        loop in stages (short batches fill half the shared memory). Its activation row scales are all 1 (not read)
        except with the per-token intermediate. With the fused finalize (GroupedGemm fused_out) it takes the rows'
        routing weights as row scales, the rows' tokens and the output, and zeroes the expert counts (no ReduceRoutes);
        the same shared memory as without."""
        E, H, T, k2 = self.E, self.H, self.topk, self.I
        m, g, stream = b.m, b.g, b.stream
        bm, tiles, fused, pdl = g["bm"], g["tiles"], self.fused_finalize, c.pdl
        dn = spec.tiles
        pl.sched = pl.sched._replace(down=dn)
        op = GroupedGemm(H, k2, bm, dn.block_n, dn.block_k, dn.stages, False, **spec.kw)
        if spec.token_major:
            dp = spec.pairs
            self._grouped(
                pl,
                op,
                _ptr(v.q2, FP4, 32),
                _ptr(v.sf2, FP8, 16),
                spec.weights,
                _ptr(v.rwt if fused else self._dummy, F32),
                _arg("out", BF16) if fused else _ptr(v.routed, BF16),
                self._claims(v, "dn", spec.die, dp),
                # pairs: at most (tiles + E) / 2 pair tiles of two CTAs
                (2 * cdiv(tiles + E, 2) if dp else tiles)
                * cdiv(H, dn.block_n * (2 if spec.wide else 1)),
                stream,
                tok=v.rtok if fused else None,
                count=v.pairs if dp else None,
                tb=v.pairs[1:] if dp else None,
            )
        else:
            er = spec.eroute
            self._grouped(
                pl,
                op,
                _ptr(v.q2, FP4, 32),
                _ptr(v.sf2, FP8, 16),
                spec.weights,
                (_arg("wts", F32) if er else _ptr(v.rwt, F32))
                if fused
                else _ptr(self._dummy, F32),
                _arg("out", BF16) if fused else _ptr(v.routed, BF16),
                self._claims(v, "dn", spec.die, spec.pairs),
                tiles * cdiv(H, dn.block_n),
                stream,
                tok=(v.eroute if er else v.rtok) if fused else None,
                clr=v.ecount if fused else None,
                tb=v.tbase if er else None,
            )
        if fused:
            return
        rblock, rwarps, rvec = reduce_shape(m, H)
        # (a skipped route has inverse -1, the zero row in front of routed, and weight 0)
        clear = E if c.ranked else 0
        red = ReduceRoutes(
            H, T, rblock, rwarps, inverse=True, launch_pdl=pdl, vec=rvec, clear=clear
        )
        self._add(
            pl,
            red,
            [
                _ptr(v.routed, BF16),
                _arg("wts", F32),
                _arg("out", BF16),
                _ptr(v.inverse, I32),
                _ptr(v.ecount, I32),
                I32(m),
            ],
            stream,
        )

    def _die_table(self, b, which):
        """The SM table (``locality.sm_table``) where the batch's w1 (``which`` 0) / w2 (1) is in the split layout on
        its dies' memory (itself or a copy), else None."""
        if not (b.local[which] and self.sm107):
            return None
        return locality.sm_table(self.dev)

    def _grouped(
        self,
        pl,
        op,
        a,
        sfa,
        w,
        a_gs,
        out,
        claims,
        blocks,
        stream,
        tok=None,
        osf=None,
        clr=None,
        tb=None,
        inv=None,
        count=None,
    ):
        """Compile and queue a grouped GEMM. ``a``, ``sfa``, ``a_gs``, ``out``, ``inv``: pointer arguments (or the
        call's, ``_arg``); ``w``: "w1" or "w2", the call's weights (or their split copies "w1d", "w2d"). ``osf``: with act, the output's block scales;
        ``tok``, ``clr``: the rows' tokens (route_rows: eroute; x_gather / x_sf_gather 1: the scatter's row tokens)
        and the counts to zero; ``count``: the Int32 tile count the GEMM reads (default: the rows in use)."""
        d, ws, i32 = self._dummy, self.ws, torch.int32
        # (tmaps: per-CTA TMA descriptor copies of the grouped GEMMs, GroupedGemm l2_256: up to 2 CTAs per SM)
        specs = [
            a,
            sfa,
            _arg(w, FP4, 32),
            _arg(w + "_sf", FP8),
            a_gs,
            _arg(w[:2] + "_gs", F32),
            _ptr(ws.view("experts", (1,), i32), I32),
            _ptr(ws.view("count", (1,), i32) if count is None else count, I32),
            _ptr(ws.view("limits", (1,), i32), I32),
            out,
            _ptr(d if osf is None else osf, U8),
            _ptr(ws.view("tmaps", (2 * self.sms * 512,)), U8, 128),
            _ptr(claims, I32, 4),
            _ptr(d if tok is None else tok, I32, 4),
            _ptr(d if clr is None else clr, I32, 4),
            _ptr(d if tb is None else tb, I32, 4),
            _ptr(d, I32, 4) if inv is None else inv,
            I32(pl.rows),
            I32(self.E),
            I32(1),
        ]
        op = self._add(pl, op, specs, stream)
        # the grid: CTAs resident at once, at most 2 per SM by shared memory (at least 1: sm_107a's CTAs by die can use
        # more than the device attributes report, die_cta_smem)
        per_sm = max(1, self.sm_bytes // op.storage.size_in_bytes())
        grid = min(blocks, self.sms * min(per_sm, 2))
        assert not op.two_cta or grid % 2 == 0, "two_cta: whole CTA pairs"
        # CTA pairs by die: each pair's rank slot within its claims block (claims[8 + pair])
        assert not (op.two_cta and getattr(op, "die", False)) or (
            8 + grid // 2 <= rubin.pair_claim_words(self.sms)
        ), "the CTA pairs' rank slots"
        pl.launches[-1][1][-1] = I32(grid)
        return grid

    # ----------------------------------------------------------------------------------------------------------- call

    def _weights(self, weights):
        """A call's ``KernelWeights`` (also from a weight view) and their addresses; checked (``weights.check_weights``)
        the first time these tensors come (address, type, shape and strides: a view of the same storage with another
        layout is checked again): once per prepared weight set, not per call."""
        if isinstance(weights, Mapping):  # weights.prepare_view / weight_view
            if weights.get("gated", self.gated) != self.gated:
                raise ValueError(
                    f"a {'gated' if weights['gated'] else 'non-gated'} weight view for {self.activation!r}"
                )
            weights = view_weights(weights)
        waddr = tuple([0 if t is None else t.data_ptr() for t in weights])
        wkey = (
            waddr,
            tuple(
                [None if t is None else (t.dtype, t.shape, t.stride()) for t in weights]
            ),
        )
        local = self._wok.get(wkey)
        if local is None:
            check_weights(weights, self.E, self.H, self.I, self.gated, self.dev)
            # w1 / w2 split themselves ("split") or with a split copy w1d / w2d ("copy"); the split tensors' halves on
            # their dies' memory (a copy elsewhere keeps the layout, not the placement: no die schedule then)
            s1, s2 = weights.w1.dim() == 4, weights.w2.dim() == 4
            homed = tuple(
                t is not None
                and t_sf is not None
                and locality.is_split(t)
                and locality.is_split(t_sf)
                for t, t_sf in (
                    (weights.w1, weights.w1_sf)
                    if s1
                    else (weights.w1d, weights.w1d_sf),
                    (weights.w2, weights.w2_sf)
                    if s2
                    else (weights.w2d, weights.w2d_sf),
                )
            )
            local = self._wok[wkey] = WeightLayout(*homed, s1, s2)
        return weights, waddr, local

    def __call__(
        self,
        q,
        sf,
        gs,
        weights,
        *,
        topk_ids=None,
        topk_weights=None,
        out=None,
    ):
        """Launch the kernels on the current stream of the object's device (whatever the current device) and return the
        BF16 output [m, H] (``out`` if given, else a new tensor; contiguous, 16-byte aligned). The input, routing and
        output tensors on that device (ValueError otherwise, before any launch); the kernels read them
        contiguous at 16-byte aligned addresses, others are copied first (FlashInfer's packs guarantee neither):

        - the NVFP4 input of m <= max_tokens tokens (m = 0: no launch, an empty output): q [m, H / 2] uint8 (two E2M1
          values per byte, the even element in the low nibble), sf [m, H / 16] E4M3 block scales (linear layout; uint8
          or float8_e4m3fn), gs [m] FP32 row scales (x ~ e2m1 * sf * gs); per-tensor input (``per_token_scale=False``):
          gs None (x ~ e2m1 * sf);
        - ``weights``: ``weights.KernelWeights`` (``weights.prepare_weights``) or our FlashInfer weight view
          (``weights.prepare_view`` / ``weight_view``), prepared once: a call passes their addresses, nothing is
          converted. Checked (``weights.check_weights``, ValueError) on the first call with each set of addresses;
          never copied;
        - the routing: ``topk_ids`` [m, topk] int32 expert ids and ``topk_weights`` [m, topk] FP32, BF16 or
          FP16 (FlashInfer's PackedPrecomputed pack fields; used as given, no normalization; BF16 / FP16 converted to
          FP32 exactly, a separate ``Plan``). A route whose id is outside
          [0, E) is skipped, as FlashInfer's TRT-LLM routing skips ids outside the rank's experts (e.g. -1 for CUDA
          graph padding): it adds nothing and its weight is not read; a token without valid routes gets a zero row.
          A token's ids must name distinct experts, as a top-k selection does (not checked: repeated ids cause no
          out-of-bounds access, but their result is unspecified)."""
        m = q.shape[0]
        H, T = self.H, self.topk
        # every tensor the kernels touch on this object's device, checked before anything is launched (a kernel would
        # read host memory or another GPU's through the addresses; the weights: check_weights in _weights)
        for name, t in (
            ("q", q),
            ("sf", sf),
            ("gs", gs),
            ("topk_ids", topk_ids),
            ("topk_weights", topk_weights),
            ("out", out),
        ):
            if t is not None and t.device != self.dev:
                raise ValueError(
                    f"{name}: on {t.device}, expected {self.dev} (the CuteMoE's device)"
                )
        _check_tensor("q", q, (m, H // 2), (torch.uint8,))
        _check_tensor("sf", sf, (m, H // 16), (torch.uint8, torch.float8_e4m3fn))
        if self.row_scales:
            _require(
                gs is not None, "gs: the per-token row scales (per_token_scale=True)"
            )
            _check_tensor("gs", gs, (m,), (torch.float32,))
            gs = _dense(gs)
        else:
            _require(
                gs is None, "gs: None for per-tensor input (per_token_scale=False)"
            )
            gs = self._dummy  # (a placeholder argument: no kernel reads it)
        q, sf = _dense(q), _dense(sf)
        _require(
            topk_ids is not None and topk_weights is not None,
            "topk_ids and topk_weights",
        )
        _check_tensor("topk_ids", topk_ids, (m, T), (torch.int32,))
        _check_tensor("topk_weights", topk_weights, (m, T), tuple(ROUTE_WEIGHT_TYPES))
        ids, win = _dense(topk_ids), _dense(topk_weights)
        weights, waddr, local = self._weights(weights)
        if (
            m == 0
        ):  # no tokens (e.g. an expert-parallel rank without routes): nothing to launch
            return (
                torch.empty((0, H), dtype=torch.bfloat16, device=q.device)
                if out is None
                else out
            )
        pl = self.plan(m, win.dtype, local)
        if out is None:
            out = torch.empty((m, H), dtype=torch.bfloat16, device=q.device)
        else:
            _check_tensor("out", out, (m, H), (torch.bfloat16,))
            _require(
                out.is_contiguous() and out.data_ptr() % 16 == 0,
                "out: contiguous and 16-byte aligned",
            )
        key = (
            q.data_ptr(),
            sf.data_ptr(),
            gs.data_ptr(),
            win.data_ptr(),
            ids.data_ptr(),
            out.data_ptr(),
        ) + waddr  # in _KEY_FIELDS' order
        # this object's device and its current stream, whatever the current device
        with torch.cuda.device(self.dev):
            args = pl.args(
                key, lambda: _Call(q, sf, gs, win, ids, pl.wts, out, *weights)
            )
            stream = cuda.CUstream(torch.cuda.current_stream(self.dev).cuda_stream)
            try:
                for (compiled, _), a in zip(pl.launches, args, strict=False):
                    compiled(*a, stream)
            except BaseException:
                # a launch raised after earlier ones were queued: the counts those leave for later kernels of the
                # call (e.g. SelectExperts' atomic totals, which the gate/up zeroes) are zeroed after them, so that
                # the next call starts from zero
                with contextlib.suppress(Exception):
                    self.ws.zero_counters()
                raise
        return out
