# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Base (D=512, I=2048) specialized CDNA4 (gfx950) HIP/ASM MoE ops.

Coverage:
- Architecture: ROCm/HIP CDNA4 ``gfx950`` (MI350X / MI355X); non-gfx950
  architectures are rejected by ``_require_gfx950``.
- Shape: ``head_dim == 512``, ``intermediate_size == 2048``, any ``num_experts >= 1``
  and ``top_k >= 1`` (with ``m_slots <= 2**31 - 129``).
- Precision:
  - OCP MXFP4 A8W4 with MXFP8 activations and preshuffled MXFP4 weights.
  - Native rowwise FP8 ``A8W8`` (``float8_e4m3fn``, static-bound SwiGLU7
    intermediate, 16 waves/CU, 0 register spills, 64-bit addressing immune to
    Triton's 2 GiB ``pointer_range=32`` cliff, matching Triton FP8 within FP32
    accumulation rounding).
- On gfx950, non-(512, 2048) shapes fall back to the Triton M-tile kernels at
  the ``Magi2MultiHeadExperts`` dispatch layer for FP8 only; MXFP4 raises.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.common.platform import is_gfx950_device
from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import (
    _check_chunk_aliasing,
    _chunk_owned_rows,
    _hip_build_order_and_mtiles,
    _hip_compute_expert_ranks,
    _hip_launch_combine,
    _hip_moe_bf16_tail,
    _hip_quantize_mxfp8_2d,
    _normalize_tail_ranges,
    _quantize_mxfp4_3d,
    _require_gfx950,
    _tensors_may_overlap,
    _validate_moe_out_buffers,
)
from sglang.kernels.ops.diffusion.gemm.magi2_moe_workspace import (
    _MAGI2_HEAD_DIM,
    _MAGI2_INTER_SIZE,
    _MAX_M_SLOTS,
    _chunk_size,
    _hip_gfx950_chunk_tokens,
    _hip_scratch,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def can_use_magi2_moe_gfx950(
    device: torch.device,
    head_dim: int = _MAGI2_HEAD_DIM,
    inter: int = _MAGI2_INTER_SIZE,
) -> bool:
    """Return True when the specialized gfx950 HIP/ASM MoE kernels apply."""
    return (
        head_dim == _MAGI2_HEAD_DIM
        and inter == _MAGI2_INTER_SIZE
        and is_gfx950_device(device)
    )


@cache_once
def _module() -> Module:
    return load_jit(
        "magi2_moe_gfx950",
        cuda_files=["diffusion/magi2_moe_gfx950.cuh"],
        cuda_wrappers=[
            ("preshuffle_up_split", "magi2_moe_gfx950_preshuffle_up_split"),
            (
                "preshuffle_up_interleaved",
                "magi2_moe_gfx950_preshuffle_up_interleaved",
            ),
            ("preshuffle_dn", "magi2_moe_gfx950_preshuffle_dn"),
            ("dequant_w13_mxfp4", "magi2_moe_gfx950_dequant_w13_mxfp4"),
            ("dequant_w2_mxfp4", "magi2_moe_gfx950_dequant_w2_mxfp4"),
            ("quant_mxfp8_d512", "magi2_moe_gfx950_quant_mxfp8_d512"),
            ("up8", "magi2_moe_gfx950_up8<64, 16, 1, 4>"),
            ("dn8", "magi2_moe_gfx950_dn8"),
            ("preshuffle_up_fp8", "magi2_moe_gfx950_preshuffle_up_fp8"),
            ("preshuffle_dn_fp8", "magi2_moe_gfx950_preshuffle_dn_fp8"),
            ("quant_fp8_row_d512", "magi2_moe_gfx950_quant_fp8_row_d512"),
            ("up_fp8", "magi2_moe_gfx950_up_fp8"),
            ("dn_fp8", "magi2_moe_gfx950_dn_fp8"),
        ],
    )


def _weight_layout(mode: str, e: int):
    """One source of truth for allocation and validation of preshuffled weights."""
    d, inter = _MAGI2_HEAD_DIM, _MAGI2_INTER_SIZE
    up = (e, inter // 32, d // 128, 4)
    down = (e, inter // 128, d // 16)
    if mode == "fp8":
        return (
            ("wgu_sh", (*up, 64, 32), torch.uint8),
            ("w13_s", (e, 2 * inter), torch.float32),
            ("w2_sh", (*down, 64, 32), torch.uint8),
            ("w2_s", (e, d), torch.float32),
        )
    return (
        ("wgu_sh", (*up, 64, 16), torch.uint8),
        ("wgus_sh", (*up, 64), torch.uint8),
        ("w2_sh", (*down, 64, 16), torch.uint8),
        ("w2s_sh", (*down, 64), torch.uint8),
    )


def _check_expert_weights(w13: torch.Tensor, w2: torch.Tensor) -> int:
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            f"w13 and w2 must be 3D tensors, got {tuple(w13.shape)} and {tuple(w2.shape)}"
        )
    if w2.device != w13.device:
        raise ValueError(
            f"w13 ({w13.device}) and w2 ({w2.device}) must reside on the same device"
        )
    e, n2, d = w13.shape
    inter = n2 // 2
    if d != _MAGI2_HEAD_DIM or n2 != 2 * _MAGI2_INTER_SIZE:
        raise ValueError(
            f"gfx950 HIP/ASM MoE requires D={_MAGI2_HEAD_DIM}, "
            f"I={_MAGI2_INTER_SIZE}; got D={d}, 2I={n2}"
        )
    if tuple(w2.shape) != (e, d, inter):
        raise ValueError(
            f"w2 shape mismatch: expected ({e}, {d}, {inter}), got {tuple(w2.shape)}"
        )
    return e


@torch.no_grad()
def magi2_prepare_gfx950_mxfp4_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    interleaved: bool = True,
    chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``w13 [E, 2I, D]`` and ``w2 [E, D, I]`` directly into the
    gfx950 preshuffled MXFP4 layout for A8W4.

    Chunked along ``E`` so peak conversion scratch stays bounded while total
    persistent weight bytes equal the raw OCP MXFP4 representation.
    """
    if chunk <= 0:
        raise ValueError(f"chunk must be > 0, got {chunk}")
    _require_gfx950(w13.device, "magi2_prepare_gfx950_mxfp4_weights")
    e = _check_expert_weights(w13, w2)
    inter = _MAGI2_INTER_SIZE
    wgu_sh, wgus_sh, w2_sh, w2s_sh = (
        torch.empty(shape, dtype=dtype, device=w13.device)
        for _, shape, dtype in _weight_layout("a8w4", e)
    )
    mod = _module()
    for i in range(0, e, chunk):
        sl = slice(i, min(i + chunk, e))
        if interleaved:
            w13_q, w13_s = _quantize_mxfp4_3d(w13[sl].contiguous(), chunk=chunk)
            mod.preshuffle_up_interleaved(wgu_sh[sl], wgus_sh[sl], w13_q, w13_s)
        else:
            wg_q, wg_s = _quantize_mxfp4_3d(
                w13[sl, :inter, :].contiguous(), chunk=chunk
            )
            wu_q, wu_s = _quantize_mxfp4_3d(
                w13[sl, inter:, :].contiguous(), chunk=chunk
            )
            mod.preshuffle_up_split(wgu_sh[sl], wgus_sh[sl], wg_q, wg_s, wu_q, wu_s)
        w2_q, w2_s = _quantize_mxfp4_3d(w2[sl].contiguous(), chunk=chunk)
        mod.preshuffle_dn(w2_sh[sl], w2s_sh[sl], w2_q, w2_s)
    return wgu_sh, wgus_sh, w2_sh, w2s_sh


@torch.no_grad()
def magi2_preshuffle_gfx950_fp8_weights(
    w13_q: torch.Tensor,
    w2_q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preshuffle rowwise FP8 ``w13_q [E, 2I, D]`` and ``w2_q [E, D, I]`` into
    the gfx950 MFMA layout with identical total byte size (zero extra VRAM)."""
    _require_gfx950(w13_q.device, "magi2_preshuffle_gfx950_fp8_weights")
    e = _check_expert_weights(w13_q, w2_q)
    # FP8 scales are passed in by the caller.
    up, _, down, _ = _weight_layout("fp8", e)
    wgu_sh = torch.empty(up[1], dtype=up[2], device=w13_q.device)
    w2_sh = torch.empty(down[1], dtype=down[2], device=w13_q.device)
    mod = _module()
    mod.preshuffle_up_fp8(wgu_sh, w13_q.contiguous().view(torch.uint8))
    mod.preshuffle_dn_fp8(w2_sh, w2_q.contiguous().view(torch.uint8))
    return wgu_sh, w2_sh


def _is_bf16_16b_aligned(x: torch.Tensor) -> bool:
    return (
        x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and (x.data_ptr() % 16 == 0)
        and (x.shape[0] <= 1 or (x.stride(0) * 2) % 16 == 0)
    )


def _ensure_contig(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _has_internal_row_overlap(t: torch.Tensor) -> bool:
    return t.shape[0] > 1 and t.stride(0) < t.shape[1]


def _validate_tail_aliasing(
    op_name: str,
    tokens_src: torch.Tensor,
    out: torch.Tensor,
    own_out: torch.Tensor | None,
    own_rank: int,
    t_local: int,
    ranges: tuple[tuple[int, int], ...],
    label: str,
) -> None:
    if _has_internal_row_overlap(out):
        raise ValueError(
            f"{op_name}: out rows overlap internally (stride={out.stride()})"
        )
    if own_out is not None and _has_internal_row_overlap(own_out):
        raise ValueError(
            f"{op_name}: own_out rows overlap internally (stride={own_out.stride()})"
        )
    if own_out is not None and _tensors_may_overlap(out, own_out):
        own_lo = own_rank * t_local
        own_hi = own_lo + t_local
        own_slice = out[own_lo:own_hi]
        exact_owned_view = (
            own_slice.data_ptr() == own_out.data_ptr()
            and own_slice.shape == own_out.shape
            and own_slice.stride() == own_out.stride()
        )
        if not exact_owned_view:
            raise ValueError(
                f"{op_name}: own_out overlaps out outside the exact owned slice [{own_lo}, {own_hi})"
            )
    if not ranges:
        return
    n = tokens_src.shape[0]
    if _tensors_may_overlap(tokens_src, out):
        exact_inplace = (
            ranges == ((0, n),)
            and own_out is None
            and tokens_src.data_ptr() == out.data_ptr()
            and tokens_src.shape == out.shape
            and tokens_src.stride() == out.stride()
            and tokens_src.dtype == out.dtype
        )
        if not exact_inplace:
            raise ValueError(
                f"{op_name}: overlapping out/tokens views are unsupported with {label} "
                "(only exact in-place out=tokens on full-range bypass is permitted)"
            )
    if own_out is not None and _tensors_may_overlap(tokens_src, own_out):
        raise ValueError(
            f"{op_name}: own_out aliasing tokens is unsupported with {label}"
        )


def _dequant_active_mxfp4_weights(
    mod: Module,
    wgu_c: torch.Tensor,
    wgus_c: torch.Tensor,
    w2_c: torch.Tensor,
    w2s_c: torch.Tensor,
    topk_ids: torch.Tensor,
    ranges: tuple[tuple[int, int], ...],
    num_experts: int,
    id_offset: int,
    workspace: dict | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-host-sync GPU-predicated OCP MXFP4 -> BF16 dequantization for active tail experts."""
    dev = wgu_c.device
    rank_ws = (
        workspace.setdefault("_hip_w4a16_counts_ws", {})
        if workspace is not None
        else None
    )
    active_counts: torch.Tensor | None = None
    for lo, hi in ranges:
        _, c_r = _hip_compute_expert_ranks(
            topk_ids[lo:hi], num_experts, id_offset=id_offset, workspace=rank_ws
        )
        if active_counts is None:
            active_counts = c_r.clone() if len(ranges) > 1 else c_r
        else:
            active_counts.add_(c_r)
    assert active_counts is not None
    w13_deq = _hip_scratch(
        workspace,
        "hip_w4a16_w13",
        (num_experts, 2 * _MAGI2_INTER_SIZE, _MAGI2_HEAD_DIM),
        torch.bfloat16,
        dev,
    )
    w2_deq = _hip_scratch(
        workspace,
        "hip_w4a16_w2",
        (num_experts, _MAGI2_HEAD_DIM, _MAGI2_INTER_SIZE),
        torch.bfloat16,
        dev,
    )
    mod.dequant_w13_mxfp4(w13_deq, wgu_c, wgus_c, active_counts)
    mod.dequant_w2_mxfp4(w2_deq, w2_c, w2s_c, active_counts)
    return w13_deq, w2_deq


def _validate_common_ranked_tokens(
    op_name: str,
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor | None,
    counts: torch.Tensor | None,
    topk_weights: torch.Tensor,
    num_experts: int,
    id_offset: int,
) -> tuple[int, int, int]:
    if tokens.ndim != 2:
        raise ValueError(f"{op_name}: tokens must be 2D, got {tuple(tokens.shape)}")
    n, d = tokens.shape
    if d != _MAGI2_HEAD_DIM:
        raise ValueError(
            f"{op_name} requires D={_MAGI2_HEAD_DIM}, I={_MAGI2_INTER_SIZE}; got D={d}"
        )
    dev = tokens.device
    top_k = _validate_routing(
        op_name, n, dev, topk_ids, ranks, counts, topk_weights, num_experts, id_offset
    )
    return n, d, top_k


def _validate_routing(
    op_name: str,
    n: int,
    dev: torch.device,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor | None,
    counts: torch.Tensor | None,
    topk_weights: torch.Tensor,
    num_experts: int,
    id_offset: int,
) -> int:
    if topk_ids.ndim != 2 or topk_ids.shape[0] != n:
        raise ValueError(
            f"{op_name}: topk_ids must be ({n}, top_k), got {tuple(topk_ids.shape)}"
        )
    top_k = topk_ids.shape[1]
    if top_k <= 0:
        raise ValueError(f"{op_name}: top_k must be > 0, got {top_k}")
    if topk_ids.dtype != torch.int32 or topk_ids.device != dev:
        raise ValueError(
            f"{op_name}: topk_ids must be int32 on {dev}, "
            f"got {topk_ids.dtype} on {topk_ids.device}"
        )
    if tuple(topk_weights.shape) != (n, top_k) or topk_weights.device != dev:
        raise ValueError(
            f"{op_name}: topk_weights must be ({n}, {top_k}) on {dev}, "
            f"got {tuple(topk_weights.shape)} on {topk_weights.device}"
        )
    if (ranks is None) != (counts is None):
        raise ValueError(
            f"{op_name}: ranks and counts must both be provided or both be None"
        )
    if ranks is not None and counts is not None:
        if (
            tuple(ranks.shape) != (n, top_k)
            or ranks.dtype != torch.int32
            or ranks.device != dev
        ):
            raise ValueError(
                f"{op_name}: ranks must be ({n}, {top_k}) int32 on {dev}, "
                f"got {tuple(ranks.shape)} {ranks.dtype} on {ranks.device}"
            )
        if (
            tuple(counts.shape) != (num_experts,)
            or counts.dtype != torch.int32
            or counts.device != dev
        ):
            raise ValueError(
                f"{op_name}: counts must be ({num_experts},) int32 on {dev}, "
                f"got {tuple(counts.shape)} {counts.dtype} on {counts.device}"
            )
    if id_offset < 0:
        raise ValueError(f"{op_name}: id_offset must be >= 0, got {id_offset}")
    if num_experts == 0 and n > 0:
        raise ValueError(f"{op_name}: num_experts must be > 0 for non-empty tokens")
    return top_k


def _validate_bf16_tail_args(
    op_name: str,
    tokens_src: torch.Tensor,
    out: torch.Tensor,
    own_out: torch.Tensor | None,
    tail_start: int | None,
    tail_ranges: tuple[tuple[int, int], ...] | None,
    bf16_tail_w13: torch.Tensor | None,
    bf16_tail_w2: torch.Tensor | None,
    num_experts: int,
    d: int,
    inter: int,
) -> tuple[tuple[int, int], ...]:
    if (bf16_tail_w13 is None) != (bf16_tail_w2 is None):
        raise ValueError(
            f"{op_name}: bf16_tail_w13 and bf16_tail_w2 must be provided together"
        )
    if bf16_tail_w13 is None or bf16_tail_w2 is None:
        return ()
    n = tokens_src.shape[0]
    ranges = _normalize_tail_ranges(n, tail_start, tail_ranges)
    if not ranges:
        return ()
    dev = tokens_src.device
    for name, w, expected in (
        ("bf16_tail_w13", bf16_tail_w13, (num_experts, 2 * inter, d)),
        ("bf16_tail_w2", bf16_tail_w2, (num_experts, d, inter)),
    ):
        if w.dtype != torch.bfloat16 or w.device != dev or tuple(w.shape) != expected:
            raise ValueError(
                f"{op_name}: {name} must be bfloat16 {expected} on {dev}, "
                f"got {w.dtype} {tuple(w.shape)} on {w.device}"
            )
    if ranges != ((0, n),) and (
        _tensors_may_overlap(tokens_src, out)
        or (own_out is not None and _tensors_may_overlap(tokens_src, own_out))
    ):
        raise ValueError(
            f"{op_name}: in-place out/own_out aliasing tokens is unsupported "
            "with partial BF16 tail"
        )
    return ranges


def _run_bf16_tail_chunked(
    tokens_src: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    bf16_tail_w13: torch.Tensor,
    bf16_tail_w2: torch.Tensor,
    alpha: float,
    limit: float,
    num_experts: int,
    tail_start: int,
    out: torch.Tensor,
    *,
    tail_end: int | None = None,
    round_gu_bf16: bool,
    workspace: dict | None,
    own_out: torch.Tensor | None,
    own_rank: int,
    t_local: int,
    id_offset: int,
) -> None:
    """Run exact BF16 tail recomputation within the 16 GiB per-chunk workspace budget."""
    n = tokens_src.shape[0]
    end = n if tail_end is None else min(tail_end, n)
    n_tail = end - tail_start
    if n_tail <= 0:
        return
    top_k = topk_ids.shape[1]
    bf16_bytes_per_slot = (_MAGI2_INTER_SIZE + _MAGI2_HEAD_DIM) * 2
    chunk_t = _hip_gfx950_chunk_tokens(n_tail, top_k, bf16_bytes_per_slot)

    # Preserve unchunked BF16 routing, including the original local-rank offset.
    if chunk_t >= n_tail and tokens_src.dtype == torch.bfloat16:
        _hip_moe_bf16_tail(
            tokens_src,
            topk_ids,
            topk_weights,
            bf16_tail_w13,
            bf16_tail_w2,
            alpha,
            limit,
            num_experts,
            tail_start,
            out,
            tail_end=end,
            round_gu_bf16=round_gu_bf16,
            workspace=workspace,
            own_out=own_out,
            own_rank=own_rank,
            t_local=t_local,
            id_offset=id_offset,
        )
        return

    # Cast only the active interval. Split at both ownership boundaries, so
    # the send buffer never receives rows belonging to this rank.
    own_lo = own_rank * t_local if own_out is not None else 0
    own_hi = own_lo + t_local if own_out is not None else 0
    for c0 in range(tail_start, end, chunk_t):
        c1 = min(c0 + chunk_t, end)
        for lo, hi, local in (
            (c0, min(c1, own_lo), False),
            (max(c0, own_lo), min(c1, own_hi), True),
            (max(c0, own_hi), c1, False),
        ):
            if lo >= hi:
                continue
            _hip_moe_bf16_tail(
                tokens_src[lo:hi].bfloat16(),
                topk_ids[lo:hi],
                topk_weights[lo:hi],
                bf16_tail_w13,
                bf16_tail_w2,
                alpha,
                limit,
                num_experts,
                0,
                out[lo:hi],
                round_gu_bf16=round_gu_bf16,
                workspace=workspace,
                own_out=own_out[lo - own_lo : hi - own_lo] if local else None,
                own_rank=0 if local else -1,
                t_local=hi - lo if local else 0,
                id_offset=id_offset,
            )


def _mxfp4_gemm(mod, x, weights, up_tiles, dn_tiles, swiglu, workspace, slots):
    n, d = x.shape
    dev, inter = x.device, _MAGI2_INTER_SIZE
    y = _hip_scratch(workspace, "hip_down", (slots, d), torch.bfloat16, dev)
    if _is_bf16_16b_aligned(x):
        xq = _hip_scratch(workspace, "hip_mxfp8_xq", (n, d), torch.float8_e4m3fn, dev)
        xs = _hip_scratch(workspace, "hip_mxfp8_xs", (n, d // 32), torch.uint8, dev)
        mod.quant_mxfp8_d512(xq.view(torch.uint8), xs, x)
    else:
        xq, xs = _hip_quantize_mxfp8_2d(x, workspace=workspace)
    hq = _hip_scratch(
        workspace, "hip_mxfp8_hq", (slots, inter), torch.float8_e4m3fn, dev
    )
    hs = _hip_scratch(workspace, "hip_mxfp8_hs", (slots, inter // 32), torch.uint8, dev)
    xq, hq = xq.view(torch.uint8), hq.view(torch.uint8)
    mod.up8(hq, hs, xq, xs, *weights[:2], *up_tiles, *swiglu)
    mod.dn8(y, hq, hs, *weights[2:], *dn_tiles)
    return y


def _ranked_gemm(mode, x, weights, up_tiles, dn_tiles, swiglu, workspace, slots):
    """Quantize, apply the gated up projection, then project back to BF16."""
    mod = _module()
    if mode == "a8w4":
        return _mxfp4_gemm(
            mod, x, weights, up_tiles, dn_tiles, swiglu, workspace, slots
        )

    n, d = x.shape
    dev, inter = x.device, _MAGI2_INTER_SIZE
    if not _is_bf16_16b_aligned(x):
        x = x.bfloat16().contiguous()
        if (x.data_ptr() & 15) != 0:
            x = x.clone()
    xq = _hip_scratch(workspace, "hip_asm_fp8_xq", (n, d), torch.uint8, dev)
    xs = _hip_scratch(workspace, "hip_asm_fp8_xs", (n,), torch.float32, dev)
    mod.quant_fp8_row_d512(xq, xs, x)
    hq = _hip_scratch(workspace, "hip_asm_fp8_hq", (slots, inter), torch.uint8, dev)
    y = _hip_scratch(workspace, "hip_down", (slots, d), torch.bfloat16, dev)
    neg_alpha_log2e, g_floor, limit, top_k = swiglu
    h_bound = limit * (limit + 1.0)
    mod.up_fp8(
        hq,
        xq,
        xs,
        *weights[:2],
        *up_tiles,
        neg_alpha_log2e,
        g_floor,
        limit,
        448.0 / h_bound,
        top_k,
    )
    mod.dn_fp8(y, hq, *weights[2:], *dn_tiles, h_bound / 448.0)
    return y


def _run_quantized(
    mode,
    op_name,
    tokens,
    topk_ids,
    ranks,
    counts,
    topk_weights,
    weights,
    alpha,
    limit,
    out,
    workspace,
    own_out,
    own_rank,
    t_local,
    id_offset,
    bypass_ranges,
):
    n, top_k = topk_ids.shape
    num_experts = weights[0].shape[0]
    chunk = _chunk_size(mode, n, top_k)
    own_lo = own_rank * t_local if own_out is not None else 0
    own_hi = own_lo + t_local if own_out is not None else 0
    chunked = chunk < n
    limit_n = n
    if chunked:
        if mode == "a8w4":
            _check_chunk_aliasing(op_name, tokens, out, own_out, own_lo, own_hi)
        if len(bypass_ranges) == 1 and bypass_ranges[0][1] == n:
            limit_n = bypass_ranges[0][0]
    up_bm = 64 if mode == "a8w4" else 128
    swiglu = (
        -float(alpha) * 1.4426950408889634,
        -95.0 / max(abs(float(alpha)), 1e-6),
        float(limit),
        top_k,
    )

    def run_chunk(x, ids, probs, dst, local, rank, size, start=None):
        if chunked or ranks is None or counts is None:
            rank_ws = (
                workspace.setdefault("_hip_chunk_ranks_ws", {})
                if workspace is not None
                else None
            )
            chunk_ranks, chunk_counts = _hip_compute_expert_ranks(
                ids, num_experts, id_offset=id_offset, workspace=rank_ws
            )
        else:
            chunk_ranks, chunk_counts = ranks, counts
        up, _, dn, _ = _hip_build_order_and_mtiles(
            ids,
            chunk_ranks,
            chunk_counts,
            up_bm,
            128,
            workspace=workspace,
            id_offset=id_offset,
        )
        y = _ranked_gemm(mode, x, weights, up, dn, swiglu, workspace, ids.numel())
        _hip_launch_combine(
            y, probs, dst, own_out=local, own_rank=rank, t_local=size, own_start=start
        )

    if not chunked:
        run_chunk(tokens, topk_ids, topk_weights, out, own_out, own_rank, t_local)
        return

    for lo in range(0, limit_n, chunk):
        hi = min(lo + chunk, limit_n)
        # Chunks have independent routing and may straddle a rank boundary.
        local, start = _chunk_owned_rows(own_out, own_lo, own_hi, lo, hi)
        run_chunk(
            tokens[lo:hi],
            topk_ids[lo:hi],
            topk_weights[lo:hi],
            out[lo:hi],
            local,
            -1,
            0,
            start,
        )


def _ranked(
    mode,
    op_name,
    tokens,
    weights,
    *,
    routing,
    swiglu,
    out,
    workspace,
    owned,
    id_offset,
    tail_start,
    tail_ranges,
    bf16_tail,
    w4a16_nonvideo_bypass=False,
):
    _require_gfx950(tokens.device, op_name)
    topk_ids, ranks, counts, topk_weights = routing
    alpha, limit = swiglu
    own_out, own_rank, t_local = owned
    bf16_tail_w13, bf16_tail_w2, bf16_tail_round_gu = bf16_tail
    if mode == "fp8" and not (0.0 < float(limit) <= 20.0):
        raise ValueError(
            f"{op_name}: static-scale SwiGLU FP8 requires 0 < limit <= 20, got {limit}"
        )
    tokens_src = tokens if tokens.stride(1) == 1 else tokens.contiguous()
    dev = tokens_src.device
    up = weights[0]
    if up.ndim != 6:
        raise ValueError(
            f"{op_name}: expected 6D preshuffled tensor, got {tuple(up.shape)}"
        )
    num_experts = up.shape[0]
    for tensor, (name, shape, dtype) in zip(weights, _weight_layout(mode, num_experts)):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or tensor.device != dev
        ):
            raise ValueError(
                f"{op_name}: {name} must be {shape} {dtype} on {dev}, "
                f"got {tuple(tensor.shape)} {tensor.dtype} on {tensor.device}"
            )
    n, d, top_k = _validate_common_ranked_tokens(
        op_name,
        tokens_src,
        topk_ids,
        ranks,
        counts,
        topk_weights,
        num_experts,
        id_offset,
    )
    mxfp4 = mode == "a8w4"
    if mxfp4 and n * top_k > _MAX_M_SLOTS:
        raise ValueError(
            f"{op_name}: m_slots ({n * top_k}) exceeds int32 tile limit ({_MAX_M_SLOTS})"
        )
    _validate_moe_out_buffers(tokens_src, n, d, out, own_out, own_rank, t_local)
    if n == 0:
        return (
            torch.zeros((0, d), dtype=tokens.dtype, device=dev) if out is None else out
        )
    if out is None:
        out = torch.empty((n, d), dtype=tokens.dtype, device=dev)
    bf16_ranges = _validate_bf16_tail_args(
        op_name,
        tokens_src,
        out,
        own_out,
        tail_start,
        tail_ranges,
        bf16_tail_w13,
        bf16_tail_w2,
        num_experts,
        d,
        _MAGI2_INTER_SIZE,
    )
    w4a16_ranges: tuple[tuple[int, int], ...] = ()
    if not bf16_ranges and w4a16_nonvideo_bypass:
        w4a16_ranges = _normalize_tail_ranges(n, tail_start, tail_ranges)
    bypass_ranges = bf16_ranges or w4a16_ranges

    if mxfp4:
        _validate_tail_aliasing(
            op_name,
            tokens_src,
            out,
            own_out,
            own_rank,
            t_local,
            bypass_ranges,
            "BF16 tail" if bf16_ranges else "W4A16 tail",
        )

    if bypass_ranges != ((0, n),) or w4a16_ranges:
        weights = tuple(_ensure_contig(w) for w in weights)
    if bypass_ranges != ((0, n),):
        _run_quantized(
            mode,
            op_name,
            tokens_src,
            topk_ids,
            ranks,
            counts,
            topk_weights,
            weights,
            alpha,
            limit,
            out,
            workspace,
            own_out,
            own_rank,
            t_local,
            id_offset,
            bypass_ranges,
        )
    if w4a16_ranges:
        bf16_tail_w13, bf16_tail_w2 = _dequant_active_mxfp4_weights(
            _module(),
            *weights,
            topk_ids,
            w4a16_ranges,
            num_experts,
            id_offset,
            workspace,
        )
    for lo, hi in bypass_ranges:
        _run_bf16_tail_chunked(
            tokens_src,
            topk_ids,
            topk_weights,
            bf16_tail_w13,
            bf16_tail_w2,
            alpha,
            limit,
            num_experts,
            lo,
            out,
            tail_end=hi,
            round_gu_bf16=bf16_tail_round_gu,
            workspace=workspace,
            own_out=own_out,
            own_rank=own_rank,
            t_local=t_local,
            id_offset=id_offset,
        )
    return out


def magi2_moe_gfx950_mxfp4_a8w4_ranked(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor | None,
    counts: torch.Tensor | None,
    topk_weights: torch.Tensor,
    wgu_sh: torch.Tensor,
    wgus_sh: torch.Tensor,
    w2_sh: torch.Tensor,
    w2s_sh: torch.Tensor,
    alpha: float,
    limit: float,
    *,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    id_offset: int = 0,
    tail_start: int | None = None,
    tail_ranges: tuple[tuple[int, int], ...] | None = None,
    w4a16_nonvideo_bypass: bool = False,
    bf16_tail_w13: torch.Tensor | None = None,
    bf16_tail_w2: torch.Tensor | None = None,
    bf16_tail_round_gu: bool = True,
) -> torch.Tensor:
    """gfx950 A8W4 ranked MoE with bounded scratch and non-video bypass."""
    return _ranked(
        "a8w4",
        "magi2_moe_gfx950_mxfp4_a8w4_ranked",
        tokens,
        (wgu_sh, wgus_sh, w2_sh, w2s_sh),
        routing=(topk_ids, ranks, counts, topk_weights),
        swiglu=(alpha, limit),
        out=out,
        workspace=workspace,
        owned=(own_out, own_rank, t_local),
        id_offset=id_offset,
        tail_start=tail_start,
        tail_ranges=tail_ranges,
        bf16_tail=(bf16_tail_w13, bf16_tail_w2, bf16_tail_round_gu),
        w4a16_nonvideo_bypass=w4a16_nonvideo_bypass,
    )


def magi2_moe_gfx950_fp8_ranked(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor | None,
    counts: torch.Tensor | None,
    topk_weights: torch.Tensor,
    wgu_sh: torch.Tensor,
    w13_s: torch.Tensor,
    w2_sh: torch.Tensor,
    w2_s: torch.Tensor,
    alpha: float,
    limit: float,
    *,
    out: torch.Tensor | None = None,
    workspace: dict | None = None,
    own_out: torch.Tensor | None = None,
    own_rank: int = -1,
    t_local: int = 0,
    id_offset: int = 0,
    tail_start: int | None = None,
    tail_ranges: tuple[tuple[int, int], ...] | None = None,
    bf16_tail_w13: torch.Tensor | None = None,
    bf16_tail_w2: torch.Tensor | None = None,
    bf16_tail_round_gu: bool = True,
) -> torch.Tensor:
    """gfx950 FP8 ranked MoE with bounded scratch and non-video bypass."""
    return _ranked(
        "fp8",
        "magi2_moe_gfx950_fp8_ranked",
        tokens,
        (wgu_sh, w13_s, w2_sh, w2_s),
        routing=(topk_ids, ranks, counts, topk_weights),
        swiglu=(alpha, limit),
        out=out,
        workspace=workspace,
        owned=(own_out, own_rank, t_local),
        id_offset=id_offset,
        tail_start=tail_start,
        tail_ranges=tail_ranges,
        bf16_tail=(bf16_tail_w13, bf16_tail_w2, bf16_tail_round_gu),
    )
