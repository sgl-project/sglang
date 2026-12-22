"""The routed experts' two products of a Quark MXFP4 MoE layer on gfx942 (MI300X,
MI325X) for a large batch, a prefill: BF16 activations times MXFP4 weights,
hand-written in FlyDSL, laid out as grouped GEMMs.

``act[p] = swiglu(W13[expert of p] @ x[token of p])`` and ``down[slot of p] = weight of
p * W2[expert of p] @ act[p]`` for the (token, expert) pairs ``p`` in expert order:
the two grouped matmuls of the W4A16 fallback of ``QuarkW4A4MXFp4MoE`` and the SwiGLU
between them. They read the routing that path computes (sorted pairs, pair counts) and
the same weights in place, and hand its top-k reduction the rows it reads.

Each entry is two launches: ``plan`` (the groups, from the experts' pair counts) and
the product. A group is up to ROWS pairs of one expert; a workgroup takes a group
times a part of the expert's weight rows, stages the group's activations in the LDS
for its eight waves and keeps a 128 x 64 block of sums a wave in registers through the
whole K, so a weight dword is decoded once for 128 rows.

Coverage: what ``moe.w4a16_experts_gfx942`` covers (gfx942, hidden 6144, 768
intermediate columns a rank, clamped SwiGLU-OAI, up to 128 experts); ``prepare`` takes
that op's prepared layer. It takes the batches that op does not: MIN_ROWS rows and
more; above MAX_ROWS the caller keeps triton_kernels.

Numerics: bit-identical to the triton_kernels path. An output is one f32 accumulator
from +0.0 over the K ascending, 8 consecutive K a pass, which is the order that
path's kernels add in on gfx942 (``_gemm``). SwiGLU rounds to BF16 where that path
does and reads the same sigmoid table as ``moe.w4a16_experts_gfx942``, and the down
product multiplies its f32 sum by the weight once, as that path does. A pair's outputs
are the same bits whatever other rows are routed, however many, whichever group the
pair lands in, and whichever of the two paths the batch takes.
"""

import logging
from typing import Any, Optional

import msgspec
import torch

from ..w4a16_experts_gfx942 import HIDDEN, INTER, TOP_K, W4a16Experts

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_ROWS",
    "MIN_ROWS",
    "W4a16ExpertsGemm",
    "prepare",
    "w4a16_experts_gemm_down_gfx942",
    "w4a16_experts_gemm_gfx942",
]

TILE = 16  # the rows (or columns) of an MFMA operand
WIDTHS = (8, 4, 2, 1)  # X tiles of the variants of a task; a group takes the narrowest
ROWS = TILE * WIDTHS[0]  # the pairs of a group
# A launch is BLOCKS workgroups of THREADS: every compute unit of an MI300X.
# Measured there, the card at its power cap: 304 are 13% faster than 256 at 32768 rows.
BLOCKS = 304
THREADS = 512
WAVES = THREADS // 64
W_TILES = 4  # tiles of 16 weight rows a wave
TAB0 = 8
GROUP_WORDS = 4
# The fewest rows of a call: one more than moe.w4a16_experts_gfx942 takes.
# Measured on MI300X, 65 to 32768 rows: 1.05x to 2.5x faster than tuned triton_kernels.
MIN_ROWS = 65
# The most rows of a call: the launches reach x and act by 32-bit byte offsets.
MAX_ROWS = 1 << 18
assert MAX_ROWS * max(2 * HIDDEN, TOP_K * 2 * INTER) <= 1 << 32


def plan_words(pairs: int, experts: int) -> int:
    # A group every ROWS pairs, and at most one short group an expert.
    return TAB0 + GROUP_WORDS * (pairs // ROWS + experts)


class _Kernels(msgspec.Struct, frozen=True):
    plan: Any
    gate_up: Any
    down: Any


class W4a16ExpertsGemm(msgspec.Struct, frozen=True):
    """One layer as the two entries read it; from ``prepare``."""

    layer: W4a16Experts
    experts: int
    kernels: _Kernels


_compiled: dict = {}


def _build(*, alpha: float, limit: float, experts: int, device) -> _Kernels:
    import flydsl.compiler as flyc

    from . import down, gate_up, plan

    stream = torch.cuda.current_stream(device)
    # flyc.compile also runs the launch; with one expert of no pairs and an empty
    # table, every kernel returns before it reads another address.
    empty = torch.zeros(plan_words(0, 1), dtype=torch.int32, device=device)
    z = empty.data_ptr()
    kernels = _Kernels(
        plan=flyc.compile(plan.build_plan(), z, z, 1, 0, stream),
        gate_up=flyc.compile(
            gate_up.build_gate_up(alpha=alpha, limit=limit, experts=experts),
            *([z] * 7),
            1,
            1,
            stream,
        ),
        down=flyc.compile(down.build_down(experts=experts), *([z] * 7), 1, stream),
    )
    torch.cuda.synchronize(device)
    return kernels


def prepare(
    *, layer: W4a16Experts, num_experts: int, alpha: float, limit: float
) -> Optional[W4a16ExpertsGemm]:
    """Compile the kernels for a layer ``w4a16_experts_gfx942.prepare`` accepted (once
    a process). Returns None, and logs why, when they cannot be built here."""
    device = layer.sigmoid.device
    key = (float(alpha), float(limit), num_experts, device)
    if key not in _compiled:
        try:
            _compiled[key] = _build(
                alpha=float(alpha),
                limit=float(limit),
                experts=num_experts,
                device=device,
            )
        except Exception:  # whatever the compiler raises: the layers keep working
            logger.warning(
                "w4a16_experts_gemm_gfx942 did not build: "
                "its layers stay on triton_kernels",
                exc_info=True,
            )
            _compiled[key] = None
    if _compiled[key] is None:
        return None
    return W4a16ExpertsGemm(layer=layer, experts=num_experts, kernels=_compiled[key])


def w4a16_experts_gemm_gfx942(
    gemm: W4a16ExpertsGemm,
    x: torch.Tensor,
    gather: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """The SwiGLU of the gate/up product of every sorted pair, BF16 ``[P, 768]``.

    x: BF16 ``[S, hidden]``, S up to MAX_ROWS. gather: int32 ``[P]``, P up to 4 S, the
    token row of every pair, the pairs in expert order. counts: int32 ``[experts]``,
    the pairs of every expert; the pairs past their sum (those of other ranks'
    experts) are left unwritten, as the stock path leaves them unread.
    Captures into a CUDA graph: no host work depends on the routing."""
    rows, pairs = x.shape[0], gather.shape[0]
    if x.dtype != torch.bfloat16 or x.shape[1] != HIDDEN:
        raise ValueError(f"x {x.dtype} {tuple(x.shape)}")
    if rows > MAX_ROWS or pairs > TOP_K * rows:
        raise ValueError(f"{rows} rows, {pairs} pairs: at most {MAX_ROWS} rows a call")
    if gather.dtype != torch.int32 or counts.dtype != torch.int32:
        raise ValueError(f"gather {gather.dtype}, counts {counts.dtype}: int32 wanted")
    if counts.shape[0] != gemm.experts:
        raise ValueError(f"{counts.shape[0]} counts for {gemm.experts} experts")
    device = x.device
    x = x.contiguous()
    gather = gather.contiguous()
    counts = counts.contiguous()
    grp = torch.empty(plan_words(pairs, gemm.experts), dtype=torch.int32, device=device)
    act = torch.empty((pairs, INTER), dtype=torch.bfloat16, device=device)
    stream = torch.cuda.current_stream(device)
    k = gemm.kernels
    k.plan(counts.data_ptr(), grp.data_ptr(), gemm.experts, pairs, stream)
    k.gate_up(
        gemm.layer.w13, gemm.layer.s13, x.data_ptr(), gather.data_ptr(), grp.data_ptr(),
        gemm.layer.sigmoid.data_ptr(), act.data_ptr(), rows, pairs, stream,
    )  # fmt: skip
    return act


def w4a16_experts_gemm_down_gfx942(
    gemm: W4a16ExpertsGemm,
    act: torch.Tensor,
    combine: torch.Tensor,
    gammas: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """The weighted down product of every sorted pair, f32 ``[P, hidden]``, a row a
    flat slot: ``out[combine[p]] = gammas[p] * W2[expert of p] @ act[p]``.

    act: BF16 ``[P, 768]``, the pairs in expert order, as ``w4a16_experts_gemm_gfx942``
    returns it. combine: int32 ``[P]``, the flat slot of every sorted pair. gammas: f32
    ``[P]``, its routing weight. counts: int32 ``[experts]``, the pairs of every
    expert; the slots of the pairs past their sum are left unwritten, which the stock
    reduction masks. Captures into a CUDA graph: no host work depends on the routing."""
    pairs = act.shape[0]
    if act.dtype != torch.bfloat16 or act.shape[1] != INTER:
        raise ValueError(f"act {act.dtype} {tuple(act.shape)}")
    if pairs > TOP_K * MAX_ROWS:
        raise ValueError(f"{pairs} pairs: at most {TOP_K * MAX_ROWS} a call")
    if combine.dtype != torch.int32 or counts.dtype != torch.int32:
        raise ValueError(
            f"combine {combine.dtype}, counts {counts.dtype}: int32 wanted"
        )
    if gammas.dtype != torch.float32:
        raise ValueError(f"gammas {gammas.dtype}: float32 wanted")
    if combine.shape[0] != pairs or gammas.shape[0] != pairs:
        raise ValueError(
            f"{combine.shape[0]} slots, {gammas.shape[0]} weights: {pairs}"
        )
    if counts.shape[0] != gemm.experts:
        raise ValueError(f"{counts.shape[0]} counts for {gemm.experts} experts")
    device = act.device
    act = act.contiguous()
    combine = combine.contiguous()
    gammas = gammas.contiguous()
    counts = counts.contiguous()
    grp = torch.empty(plan_words(pairs, gemm.experts), dtype=torch.int32, device=device)
    out = torch.empty((pairs, HIDDEN), dtype=torch.float32, device=device)
    stream = torch.cuda.current_stream(device)
    k = gemm.kernels
    k.plan(counts.data_ptr(), grp.data_ptr(), gemm.experts, pairs, stream)
    k.down(
        gemm.layer.w2, gemm.layer.s2, act.data_ptr(), combine.data_ptr(),
        grp.data_ptr(), gammas.data_ptr(), out.data_ptr(), pairs, stream,
    )  # fmt: skip
    return out
