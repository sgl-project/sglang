"""The routed experts of a Quark MXFP4 MoE layer on gfx942 (MI300X, MI325X), for
batches of up to 64 rows (a decode step, or a prefill that short): BF16 activations
times MXFP4 weights, hand-written in FlyDSL.

One rank's ``out[token] = sum over its top-k experts of weight * W2[e] @ swiglu(W13[e]
@ x[token])``, in four launches (``prep``, ``gate_up`` with SwiGLU, ``down``,
``combine``). The weights are read in place, where the W4A16 fallback of
``QuarkW4A4MXFp4MoE`` keeps them for triton_kernels; nothing is copied or repacked.

Coverage. gfx942 only, the shapes it was measured on: hidden 6144 with the intermediate
columns a rank, top-k and expert counts of ``COVERED``, clamped SwiGLU-OAI or plain
SwiGLU, an expert's gate rows before its up rows in ``w13``. ``prepare`` returns None for
anything else and the caller keeps the triton_kernels path, which also serves every batch
of more than ``MAX_ROWS`` rows.

Numerics against the triton_kernels path. The two matrix products add the same exact
products in another order, so they differ by f32 reassociation only: an output is the
sum of 2 accumulators here, or of 32 where a wave reads one row front to back (the
diagonals of two MFMAs). Which of the two a gate/up output gets depends on whether
other rows of the batch route to its expert, so a token's output is not batch
invariant, and the caller keeps triton_kernels under deterministic inference. SwiGLU
and the top-k sum are bit-identical to that path on the same input. A row that no
expert is routed to (padding) comes out as +0; that path leaves +0 or -0 there.
"""

import logging
from typing import Any, Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

__all__ = ["MAX_ROWS", "W4a16Experts", "prepare", "w4a16_experts_gfx942"]

# The shapes the kernels are written and measured for.
HIDDEN = 6144
# (a rank's share of an expert's intermediate width, top-k) -> the most experts
COVERED = {
    (384, 4): 128,  # MiniMax-M3.1 at TP8
    (768, 4): 128,  # MiniMax-M3.1 at TP4, Mistral-Large-4 at TP8
    (1536, 4): 128,  # MiniMax-M3.1 at TP2
    (512, 8): 256,  # GLM-5.4 at TP4
}
# The E8M0 codes whose weights the byte tables turn into exact BF16.
SCALE_CODES = range(2, 253)
# The rows of one call: the slot table is built from a 64-bit row mask an expert.
MAX_ROWS = 64
# An expert's w13 rows as gate_up.py reads them: its gate rows, then its up rows.
GATE_ROWS_FIRST = "gate rows first"


class _Kernels(msgspec.Struct, frozen=True):
    prep: Any
    gate_up: Any
    down: Any
    sum: Any


class W4a16Experts(msgspec.Struct, frozen=True):
    """One layer's weights as ``w4a16_experts_gfx942`` reads them; from ``prepare``."""

    # Device addresses of row-major bytes: fp4x2 [E, N, K / 2], E8M0 [E, N, K / 32].
    w13: int
    s13: int
    w2: int
    s2: int
    # The f32 table gate_up reads, one for all layers: _sigmoid_table or _silu_table.
    # Not a weight: a caller that releases GPU memory has to restore its bytes in place.
    act_table: torch.Tensor
    kernels: _Kernels
    inter: int
    top_k: int
    # AITER's preshuffled layout, not triton_kernels': ``grouped`` reads this one alone.
    preshuffled: bool
    # The tensors that own the bytes behind the addresses.
    owners: tuple


_compiled: dict = {}
_sigmoid: dict = {}
_silu: dict = {}
_logged: set = set()


# f32 torch.sigmoid of every BF16 bit pattern, indexed by the pattern;
# the installed PyTorch fills it, so it is the sigmoid the triton_kernels path calls.
def _sigmoid_table(device) -> torch.Tensor:
    if device not in _sigmoid:
        bits = torch.arange(1 << 16, dtype=torch.int32, device=device)
        every_bf16 = bits.to(torch.int16).view(torch.bfloat16)
        _sigmoid[device] = torch.sigmoid(every_bf16).float().contiguous()
    return _sigmoid[device]


# BF16-rounded SiLU of every BF16 bit pattern, as f32. The silu_and_mul that the
# triton_kernels path calls fills it (with up = 1), so the two paths share its bits.
def _silu_table(device) -> torch.Tensor:
    if device not in _silu:
        from sgl_kernel import silu_and_mul

        bits = torch.arange(1 << 16, dtype=torch.int32, device=device)
        gates = bits.to(torch.int16).view(torch.bfloat16)
        gate_up = torch.cat([gates, torch.ones_like(gates)]).view(1, -1)
        out = torch.empty_like(gates).view(1, -1)
        silu_and_mul(gate_up, out)
        table = out.view(-1).float().contiguous()
        # Kernels on other streams read the table without waiting for this one.
        torch.cuda.current_stream(device).synchronize()
        _silu[device] = table
    return _silu[device]


def _build(
    *,
    alpha: Optional[float],
    limit: Optional[float],
    inter: int,
    top_k: int,
    preshuffled: bool,
    device,
) -> _Kernels:
    import flydsl.compiler as flyc

    from . import combine, down, gate_up, prep
    from ._isa import tab_words

    stream = torch.cuda.current_stream(device)
    # flyc.compile also runs the launch; with an empty slot table and zero rows,
    # every kernel returns before it reads another address.
    empty = torch.zeros(tab_words(0), dtype=torch.int32, device=device)
    z = empty.data_ptr()
    kernels = _Kernels(
        prep=flyc.compile(
            prep.build_prep(inter, top_k, COVERED[inter, top_k]),
            *([z] * 5),
            0,
            stream,
        ),
        gate_up=flyc.compile(
            gate_up.build_gate_up(
                alpha=alpha,
                limit=limit,
                inter=inter,
                top_k=top_k,
                preshuffled=preshuffled,
            ),
            *([z] * 6),
            stream,
        ),
        down=flyc.compile(
            down.build_down(inter, top_k, preshuffled=preshuffled),
            *([z] * 7),
            stream,
        ),
        sum=flyc.compile(combine.build_sum(top_k), z, z, z, z, 0, stream),
    )
    torch.cuda.synchronize(device)
    return kernels


# The kernels of this SwiGLU and width on this device, built once a process;
# None when they cannot be had here, which is reported once and not retried.
def _compile(
    *,
    alpha: Optional[float],
    limit: Optional[float],
    inter: int,
    top_k: int,
    preshuffled: bool,
    device,
) -> Optional[_Kernels]:
    key = (alpha, limit, inter, top_k, preshuffled, device)
    if key not in _compiled:
        try:
            _compiled[key] = _build(
                alpha=alpha,
                limit=limit,
                inter=inter,
                top_k=top_k,
                preshuffled=preshuffled,
                device=device,
            )
        except ImportError as e:  # an environment without FlyDSL, or an older AITER
            logger.info(
                "w4a16_experts_gfx942 is not used: FlyDSL or AITER is missing or too "
                "old (%s)",
                e,
            )
            _compiled[key] = None
        except Exception:  # whatever the compiler raises: the layers keep working
            logger.warning(
                "w4a16_experts_gfx942 did not build: its layers stay on triton_kernels",
                exc_info=True,
            )
            _compiled[key] = None
    return _compiled[key]


# Whether t is triton_kernels' [E, K, N] view of row-major u8 [E, N, K],
# from the start of its storage.
def _row_major_bytes(t: torch.Tensor, *, experts: int, n: int, k_bytes: int) -> bool:
    return (
        t.dtype == torch.uint8
        and t.is_cuda
        and tuple(t.shape) == (experts, k_bytes, n)
        and t.stride() == (n * k_bytes, 1, k_bytes)
        and t.storage_offset() == 0
    )


# Why this layer is not covered, or None. Imports nothing of FlyDSL or AITER.
def _rejection(
    *,
    w13,
    s13,
    w2,
    s2,
    w13_rows,
    num_experts,
    hidden_size,
    intermediate_size,
    top_k,
    alpha,
    limit,
):
    # The bytes of another row order look the same: the caller has to name its order.
    if w13_rows != GATE_ROWS_FIRST:
        return f"w13 rows are {w13_rows!r}: only {GATE_ROWS_FIRST!r} is covered"
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        return "not gfx942"
    shape = (intermediate_size, top_k)
    if hidden_size != HIDDEN or num_experts > COVERED.get(shape, 0):
        return (
            f"{num_experts} experts of hidden {hidden_size}, (intermediate, top-k) "
            f"{shape}: only hidden {HIDDEN} with up to {COVERED} is covered"
        )
    layouts = (
        (w13, 2 * intermediate_size, HIDDEN // 2),
        (s13, 2 * intermediate_size, HIDDEN // 32),
        (w2, HIDDEN, intermediate_size // 2),
        (s2, HIDDEN, intermediate_size // 32),
    )
    if not all(
        _row_major_bytes(t, experts=num_experts, n=n, k_bytes=k) for t, n, k in layouts
    ):
        return "the weights are not in triton_kernels' strided MXFP4 layout"
    for scale in (s13, s2):
        lo, hi = torch.aminmax(scale)
        if int(lo) not in SCALE_CODES or int(hi) not in SCALE_CODES:
            return f"E8M0 scale codes {int(lo)}..{int(hi)} leave the exact BF16 range"
    if (alpha is None) != (limit is None):
        return f"SwiGLU with alpha {alpha} and limit {limit} is not covered"
    # torch clamps a BF16 tensor at the BF16 of the limit; the kernel at its f32.
    if limit is not None and torch.tensor(limit, dtype=torch.bfloat16).item() != limit:
        return f"clamp limit {limit} is not a BF16 value"
    return None


def prepare(
    *,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    w13_rows: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: Optional[int],
    alpha: Optional[float],
    limit: Optional[float],
    preshuffle: bool = False,
) -> Optional[W4a16Experts]:
    """Check one layer against the coverage and compile the kernels (once a process).

    ``w13`` / ``w2`` and ``s13`` / ``s2`` are the u8 tensors under the layer's
    triton_kernels weights and scales (``.storage.data``): ``[E, K / 2, N]`` and
    ``[E, K / 32, N]`` views of row-major memory. ``w13_rows`` names the order of an
    expert's rows in ``w13``; only ``GATE_ROWS_FIRST`` is covered. ``alpha`` and ``limit``
    are SwiGLU-OAI's; both None is plain SwiGLU. Returns None, and logs why, when the
    layer is not covered or the kernels cannot be built here.

    With ``preshuffle`` the layer owns a copy of the weights in AITER's preshuffled
    layout, which ``grouped.grouped_experts_gfx942`` reads too, and the caller can drop
    the tensors it passed: every batch of the layer then runs from that one copy."""
    reason = _rejection(
        w13=w13,
        s13=s13,
        w2=w2,
        s2=s2,
        w13_rows=w13_rows,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        alpha=alpha,
        limit=limit,
    )
    if reason is not None:
        if reason not in _logged:  # once a reason, not once a layer
            _logged.add(reason)
            logger.info("w4a16_experts_gfx942 is not used: %s", reason)
        return None
    if limit is not None:
        alpha, limit = float(alpha), float(limit)
    kernels = _compile(
        alpha=alpha,
        limit=limit,
        inter=intermediate_size,
        top_k=top_k,
        preshuffled=preshuffle,
        device=w13.device,
    )
    if kernels is None:  # reported where it failed
        return None
    if preshuffle:
        from .grouped import preshuffle as to_aiter_layout

        w13, s13 = to_aiter_layout(w13, s13)
        w2, s2 = to_aiter_layout(w2, s2)
    owners = (w13, s13, w2, s2)
    return W4a16Experts(
        w13=w13.untyped_storage().data_ptr(),
        s13=s13.untyped_storage().data_ptr(),
        w2=w2.untyped_storage().data_ptr(),
        s2=s2.untyped_storage().data_ptr(),
        act_table=(_silu_table if limit is None else _sigmoid_table)(w13.device),
        kernels=kernels,
        inter=intermediate_size,
        top_k=top_k,
        preshuffled=preshuffle,
        owners=owners,
    )


def w4a16_experts_gfx942(
    layer: W4a16Experts,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """The routed experts' output of one rank, BF16 ``[S, hidden]``.

    x: BF16 ``[S, hidden]``, S up to MAX_ROWS. topk_ids: ``[S, top_k]`` expert indices; a
    pair whose index is negative (an expert of another rank) or whose weight is zero
    adds nothing, and a row that names an expert twice counts both weights, as the
    triton_kernels path does. topk_weights: ``[S, top_k]``.
    Captures into a CUDA graph: no host work depends on the routing, and one build
    serves every S."""
    from ._isa import tab_words

    rows, pairs = x.shape[0], x.shape[0] * layer.top_k
    if x.dtype != torch.bfloat16 or tuple(topk_ids.shape) != (rows, layer.top_k):
        raise ValueError(f"x {x.dtype} {tuple(x.shape)}, topk_ids {topk_ids.shape}")
    if rows > MAX_ROWS:
        raise ValueError(f"{rows} rows: at most {MAX_ROWS} a call")
    if rows == 0:
        return x.new_empty((0, HIDDEN))
    device = x.device
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    gam = topk_weights.to(torch.float32).contiguous()
    tab = torch.empty(tab_words(pairs), dtype=torch.int32, device=device)
    xp = torch.empty_like(x)
    act = torch.empty((pairs, layer.inter), dtype=torch.bfloat16, device=device)
    down = torch.empty((pairs, HIDDEN), dtype=torch.float32, device=device)
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    stream = torch.cuda.current_stream(device)
    k = layer.kernels
    k.prep(
        ids.data_ptr(), gam.data_ptr(), x.data_ptr(), tab.data_ptr(), xp.data_ptr(),
        rows, stream,
    )  # fmt: skip
    k.gate_up(
        layer.w13, layer.s13, xp.data_ptr(), tab.data_ptr(),
        layer.act_table.data_ptr(), act.data_ptr(), stream,
    )  # fmt: skip
    k.down(
        layer.w2, layer.s2, act.data_ptr(), tab.data_ptr(), ids.data_ptr(),
        gam.data_ptr(), down.data_ptr(), stream,
    )  # fmt: skip
    k.sum(down.data_ptr(), ids.data_ptr(), gam.data_ptr(), out.data_ptr(), rows, stream)
    return out
