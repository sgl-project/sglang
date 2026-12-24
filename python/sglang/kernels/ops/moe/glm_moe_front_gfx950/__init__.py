# SPDX-License-Identifier: Apache-2.0
"""GLM-5.x MoE front on gfx950 in one launch (glm_moe_front.hip), for 1..128 rows:

    router GEMV (bf16 logits, as F.linear) -> sigmoid noaux_tc top-8 (+ the fused shared-expert slot)
    -> this EP rank's aiter MoE sort -> + the stage1 1x128 FP8 quant of x -> + zeroing the MoE output

replacing, on the aiter runner: F.linear + fp32 cast + aiter biased_grouped_topk + 2x _fill_padded_rows
+ aiter moe_sorting + aiter's stage1 activation quant (7 launches). aiter's expert GEMMs are unchanged:
the sort reaches fused_moe through moe_sorting_small's sort wrapper (take_front_sort) and the quant as
fused_moe's prequantized input (take_front_quant), each only for the exact tensors this call returned.
A build/load failure disables it (callers fall back to the stock chain)."""

import ctypes
import logging
import os
import subprocess
from contextvars import ContextVar
from typing import NamedTuple, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glm_moe_front.hip")
NUM_EXPERTS, TOPK, HIDDEN, MAX_ROWS = 288, 8, 4096, 128
_ROW_TILES = NUM_EXPERTS // 16
_ARCHS = ("gfx950",)
_KS = (1, 2, 4, 8)
_BLOCK_MS = (16, 32, 64)
_kernels: dict = {}
_disabled = False
_ws: dict = {}
# (caller key, rows) -> the block_m aiter's fused_moe sorted with (learned from a mismatch)
_block_ms: dict = {}


class Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in (
                "x",
                "wg",
                "bias",
                "n_valid",
                "part",
                "cnt",
                "ids",
                "wts",
                "qx",
                "qs",
                "moe_buf",
                "s_ids",
                "s_w",
                "s_eids",
                "s_nv",
            )
        ]
        + [
            (n, ctypes.c_int32)
            for n in ("M", "x_stride", "block_m", "ep_rank", "ep_size", "n_shared")
        ]
        + [
            ("rsf", ctypes.c_float),
            ("shared_w", ctypes.c_float),
            ("dbg", ctypes.c_void_p),
        ]
    )


class FrontOut(NamedTuple):
    topk_ids: (
        torch.Tensor
    )  # [M, 8 + n_shared] int32: routed ids, shared slot 288 + row % ep_size
    topk_weights: torch.Tensor  # [M, 8 + n_shared] fp32
    qx: Optional[torch.Tensor]  # [M, 4096] fp8 e4m3fn
    qs: Optional[torch.Tensor]  # [M, 32] fp32 (1x128 group scales)
    sort: Optional[
        tuple
    ]  # (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids)
    moe_buf: Optional[torch.Tensor]  # [M, 4096] bf16, zeroed
    hidden_states: torch.Tensor  # the bf16 rows routed / quantized
    block_m: int
    num_global_experts: int
    key: object  # the caller's expert-config key for learning aiter's block_m, or None


def _load() -> bool:
    global _disabled
    if _kernels:
        return True
    if _disabled:
        return False
    try:
        mod = build_hip_module(
            _SRC, "sglang_glm_moe_front_", current_arch().hip.gcn_arch
        )
        for ks in _KS:
            _kernels[ks] = HipKernel(mod, f"glm_moe_front_ks{ks}")
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("glm_moe_front disabled: %s", getattr(e, "stderr", None) or e)
        _kernels.clear()
        _disabled = True
        return False
    return True


def supported(x: torch.Tensor) -> bool:
    hip = current_arch().hip
    return (
        not _disabled
        and hip is not None
        and hip.gcn_arch in _ARCHS
        and x.dim() == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == HIDDEN
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def default_ks(m: int) -> int:
    """K splits per row tile (measured on MI355X, layer weights of GLM-5.3-Flash)."""
    t = (m + 15) // 16
    return 4 if t <= 4 else 2


def sort_sizes(m: int, slots: int, num_global_experts: int, block_m: int) -> tuple:
    """aiter's moe_sorting buffer sizes: (sorted rows, blocks)."""
    max_pad = m * slots + num_global_experts * block_m - slots
    max_pad = (max_pad + block_m - 1) // block_m * block_m
    return max_pad, max_pad // block_m


def _workspace(device):
    ws = _ws.get(device)
    if ws is None:
        ws = _ws[device] = (
            torch.empty(8 * MAX_ROWS * NUM_EXPERTS, dtype=torch.float32, device=device),
            torch.zeros(64 * 16, dtype=torch.int32, device=device),
        )
    return ws


def prepare(device) -> bool:
    """Build the kernel and its workspace ahead of graph capture."""
    if not _load():
        return False
    _workspace(device)
    return True


def glm_moe_front(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    routed_scaling_factor: float,
    *,
    ep_rank: int = 0,
    ep_size: int = 1,
    n_shared: int = 0,
    shared_weight: float = 1.0,
    num_token_non_padded: Optional[torch.Tensor] = None,
    quant: bool = True,
    sort: bool = True,
    block_m: Optional[int] = None,
    key: object = None,
    moe_buf: Optional[torch.Tensor] = None,
    ks: Optional[int] = None,
    _dbg: Optional[torch.Tensor] = None,
) -> Optional[FrontOut]:
    """One launch; None when unavailable (build failure, or the first call under graph capture).

    gate_weight [288, 4096] bf16 and correction_bias [288] fp32 must be contiguous. Rows from
    num_token_non_padded (a 1-element device tensor) on get routed ids 0 / weight 0 and are left
    out of the sort. block_m None: the sort tile aiter's fused_moe used for this key and row count
    (16 until a hand-off mismatch teaches otherwise)."""
    dev = x.device
    if dev not in _ws and torch.cuda.is_current_stream_capturing():
        return None
    M = x.shape[0]
    if block_m is None:
        block_m = _block_ms.get((key, M), 16)
    if not _load() or block_m not in _BLOCK_MS:
        return None
    part, cnt = _workspace(dev)
    slots = TOPK + n_shared
    num_global = NUM_EXPERTS + ep_size * n_shared
    ids = torch.empty(M, slots, dtype=torch.int32, device=dev)
    wts = torch.empty(M, slots, dtype=torch.float32, device=dev)
    qx = qs = None
    if quant:
        qx = torch.empty(M, HIDDEN, dtype=torch.float8_e4m3fn, device=dev)
        qs = torch.empty(M, HIDDEN // 128, dtype=torch.float32, device=dev)
    sort_out = None
    if sort:
        rows, blocks = sort_sizes(M, slots, num_global, block_m)
        sort_out = (
            torch.empty(rows, dtype=torch.int32, device=dev),
            torch.empty(rows, dtype=torch.float32, device=dev),
            torch.empty(blocks, dtype=torch.int32, device=dev),
            torch.empty(2, dtype=torch.int32, device=dev),
        )
        if moe_buf is None:
            moe_buf = torch.empty(M, HIDDEN, dtype=torch.bfloat16, device=dev)
    n_valid = None
    if num_token_non_padded is not None:
        n_valid = num_token_non_padded
        if n_valid.dtype != torch.int32 or n_valid.device != dev:
            n_valid = n_valid.to(device=dev, dtype=torch.int32)
    ks = ks or default_ks(M)

    def p(t):
        return None if t is None else t.data_ptr()

    args = Args(
        x.data_ptr(),
        gate_weight.data_ptr(),
        correction_bias.data_ptr(),
        p(n_valid),
        part.data_ptr(),
        cnt.data_ptr(),
        ids.data_ptr(),
        wts.data_ptr(),
        p(qx),
        p(qs),
        p(moe_buf) if sort_out is not None else None,
        *((p(t) for t in sort_out) if sort_out is not None else (None,) * 4),
        M,
        x.stride(0),
        block_m,
        ep_rank,
        ep_size,
        n_shared,
        float(routed_scaling_factor),
        float(shared_weight),
        p(_dbg),
    )
    grid = _ROW_TILES * ((M + 15) // 16) * ks
    _kernels[ks].launch(grid, args, torch.cuda.current_stream().cuda_stream, block=1024)
    return FrontOut(ids, wts, qx, qs, sort_out, moe_buf, x, block_m, num_global, key)


# ---- hand-off to aiter.fused_moe (consumed by moe_sorting_small's wrappers) ----

_pending: ContextVar[Optional[FrontOut]] = ContextVar(
    "glm_moe_front_pending", default=None
)


def arm(out: FrontOut) -> None:
    """Offer out's sort and quant to the next aiter fused_moe call on its exact topk tensors."""
    _pending.set(out)


def disarm() -> None:
    _pending.set(None)


def take_front_quant(hidden_states: torch.Tensor, topk_ids: torch.Tensor):
    """(fp8 rows, 1x128 scales) the armed front wrote for hidden_states, or None."""
    out = _pending.get()
    if (
        out is None
        or out.qx is None
        or topk_ids is not out.topk_ids
        or hidden_states is not out.hidden_states
    ):
        return None
    return out.qx, out.qs


def take_front_sort(
    topk_ids,
    topk_weights,
    *,
    num_experts: int,
    model_dim: int,
    moebuf_dtype,
    block_size: int,
    accumulate: bool,
    num_local_tokens,
    output,
):
    """aiter _moe_sorting_impl result (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids,
    moe_buf) the armed front computed for exactly these routes, or None (aiter sorts them itself:
    sglang ids and its expert mask stay consistent)."""
    out = _pending.get()
    if out is None or topk_ids is not out.topk_ids:
        return None
    _pending.set(None)
    if (
        out.key is not None
        and int(block_size) != out.block_m
        and int(block_size) in _BLOCK_MS
    ):
        # aiter's config picked another tile for these rows: sort with it from now on
        _block_ms[(out.key, out.hidden_states.shape[0])] = int(block_size)
    if not (
        out.sort is not None
        and topk_weights is out.topk_weights
        and int(block_size) == out.block_m
        and int(num_experts) == out.num_global_experts
        and int(model_dim) == HIDDEN
        and moebuf_dtype == torch.bfloat16
        and accumulate
        and num_local_tokens is None
        and (output is None or output is out.moe_buf)
    ):
        return None
    return (*out.sort, out.moe_buf)
