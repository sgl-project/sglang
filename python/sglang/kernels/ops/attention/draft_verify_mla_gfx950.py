"""gfx950 HIP kernels for DFlash2 MLA draft verify (DCP=1) and DCP sliding-window
attention over raw FP8 E4M3 [N, 576] KV caches (H <= 16 heads, Dv = 512, Pe = 64)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ROW_BYTES = 576
_DV = 512
_PE = 64
_MAX_EXTEND = 16

_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def is_gfx950() -> bool:
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def _get_scratch(
    device: torch.device, need_acc: int, need_ml: int, need_barrier: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _SCRATCH.get(idx)
    if (
        entry is not None
        and entry[0].numel() >= need_acc
        and entry[1].numel() >= need_ml
        and entry[2].numel() >= need_barrier
    ):
        return entry
    if torch.cuda.is_current_stream_capturing():
        return None
    cap_acc = max(need_acc, 16 * 16 * 16 * _DV)
    cap_ml = max(need_ml, 2 * 16 * 16 * 16)
    cap_bar = max(need_barrier, 512 * 32)
    if entry is not None:
        cap_acc = max(cap_acc, entry[0].numel())
        cap_ml = max(cap_ml, entry[1].numel())
        cap_bar = max(cap_bar, entry[2].numel())
    part_acc = torch.empty(cap_acc, device=device, dtype=torch.float32)
    part_ml = torch.empty(cap_ml, device=device, dtype=torch.float32)
    barrier = torch.zeros(cap_bar, device=device, dtype=torch.int32)
    entry = (part_acc, part_ml, barrier)
    _SCRATCH[idx] = entry
    return entry


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "draft_verify_mla_gfx950",
        cuda_files=["attention/draft_verify_mla_gfx950.cuh"],
        cuda_wrappers=[
            ("run_draft_verify", "DraftVerifyMlaGfx950Kernel::run_draft_verify"),
            ("run_draft_verify_split", "DraftVerifyMlaGfx950Kernel::run_draft_verify_split"),
            ("run_dcp_window", "DraftVerifyMlaGfx950Kernel::run_dcp_window"),
        ],
    )


def supports_draft_verify_mla_gfx950(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    max_len_extend: int,
    bf16_dot: bool,
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
) -> bool:
    if not (is_gfx950() and bf16_dot and 1 <= int(max_len_extend) <= _MAX_EXTEND):
        return False
    if (
        q_extend.dtype != torch.bfloat16
        or k_extend.dtype != torch.bfloat16
        or v_extend.dtype != torch.bfloat16
        or o_extend.dtype != torch.bfloat16
    ):
        return False
    if k_buffer.dtype != torch.float8_e4m3fn or v_buffer.dtype != torch.float8_e4m3fn:
        return False
    if (
        q_extend.ndim != 3
        or k_extend.ndim != 3
        or v_extend.ndim != 3
        or o_extend.ndim != 3
    ):
        return False
    split_rope = q_rope is not None and k_rope is not None
    if split_rope:
        if (
            q_rope.dtype != torch.bfloat16
            or k_rope.dtype != torch.bfloat16
            or q_rope.ndim != 3
            or k_rope.ndim != 3
            or q_extend.shape[1] > 16
            or q_extend.shape[2] != _DV
            or q_rope.shape != (q_extend.shape[0], q_extend.shape[1], 64)
            or k_extend.shape[1] != 1
            or k_extend.shape[2] != _DV
            or k_rope.shape != (k_extend.shape[0], 1, 64)
            or v_extend.data_ptr() != k_extend.data_ptr()
            or o_extend.shape[2] != _DV
            or q_rope.stride(2) != 1
            or q_rope.stride(0) % 8 != 0
            or q_rope.stride(1) % 8 != 0
            or k_extend.stride(2) != 1
            or k_extend.stride(0) % 8 != 0
            or k_rope.stride(2) != 1
            or k_rope.stride(0) % 8 != 0
        ):
            return False
    else:
        if (
            q_extend.shape[1] > 16
            or q_extend.shape[2] != _ROW_BYTES
            or k_extend.shape[1] != 1
            or k_extend.shape[2] != _ROW_BYTES
            or v_extend.shape[1] != 1
            or v_extend.shape[2] != _DV
            or o_extend.shape[2] != _DV
        ):
            return False
    if (
        q_extend.stride(2) != 1
        or q_extend.stride(0) % 8 != 0
        or q_extend.stride(1) % 8 != 0
        or o_extend.stride(2) != 1
        or o_extend.stride(0) % 4 != 0
        or o_extend.stride(1) % 4 != 0
    ):
        return False
    # MLA shared KV cache: v_buffer is the leading 512 bytes of k_buffer.
    if (
        k_buffer.data_ptr() != v_buffer.data_ptr()
        or k_buffer.shape[-1] != _ROW_BYTES
        or k_buffer.stride(0) != _ROW_BYTES
        or k_buffer.stride(-1) != 1
        or v_buffer.stride(0) != _ROW_BYTES
    ):
        return False
    return True


def draft_verify_mla_gfx950(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    window: int = 0,
    is_causal: bool = True,
    q_rope: Optional[torch.Tensor] = None,
    k_rope: Optional[torch.Tensor] = None,
) -> None:
    T, H, _ = q_extend.shape
    if T == 0:
        return
    if T <= 8:
        splits = 16
    elif T <= 32:
        splits = 8
    elif T <= 64:
        splits = 4
    else:
        splits = 1

    kv_rows = k_buffer.view(torch.uint8).reshape(k_buffer.shape[0], _ROW_BYTES)
    qo_i = qo_indptr.to(torch.int32) if qo_indptr.dtype != torch.int32 else qo_indptr
    kv_i = kv_indptr.to(torch.int32) if kv_indptr.dtype != torch.int32 else kv_indptr
    kv_idx = (
        kv_indices.to(torch.int32) if kv_indices.dtype != torch.int32 else kv_indices
    )

    if splits > 1:
        scratch = _get_scratch(
            q_extend.device, T * splits * H * _DV, 2 * T * splits * H, T * 32
        )
        if scratch is None:
            splits = 1
            part_acc = part_ml = torch.empty(
                0, device=q_extend.device, dtype=torch.float32
            )
            barrier = torch.empty(0, device=q_extend.device, dtype=torch.int32)
        else:
            part_acc, part_ml, barrier = scratch
    else:
        part_acc = part_ml = torch.empty(
            0, device=q_extend.device, dtype=torch.float32
        )
        barrier = torch.empty(0, device=q_extend.device, dtype=torch.int32)

    if q_rope is not None and k_rope is not None:
        k_nope_2d = k_extend.squeeze(1)
        k_rope_2d = k_rope.squeeze(1)
        _jit_module().run_draft_verify_split(
            q_extend,
            q_rope,
            k_nope_2d,
            k_rope_2d,
            kv_rows,
            qo_i.contiguous(),
            kv_i.contiguous(),
            kv_idx.contiguous(),
            o_extend,
            part_acc,
            part_ml,
            barrier,
            float(sm_scale),
            float(k_scale),
            float(v_scale),
            int(window),
            1 if is_causal else 0,
            int(splits),
        )
        return

    k_ext_2d = k_extend.reshape(T, _ROW_BYTES).contiguous()
    v_ext_2d = v_extend.reshape(T, _DV).contiguous()
    _jit_module().run_draft_verify(
        q_extend,
        k_ext_2d,
        v_ext_2d,
        kv_rows,
        qo_i.contiguous(),
        kv_i.contiguous(),
        kv_idx.contiguous(),
        o_extend,
        part_acc,
        part_ml,
        barrier,
        float(sm_scale),
        float(k_scale),
        float(v_scale),
        int(window),
        int(bool(is_causal)),
        int(splits),
    )


def supports_dcp_window_mla_gfx950(
    q_nope: torch.Tensor, q_rope: torch.Tensor, kv: torch.Tensor
) -> bool:
    return (
        is_gfx950()
        and q_nope.dtype == torch.bfloat16
        and q_rope.dtype == torch.bfloat16
        and kv.dtype == torch.float8_e4m3fn
        and q_nope.ndim == 3
        and q_rope.ndim == 3
        and 1 <= q_nope.shape[1] <= 16
        and q_nope.shape[2] == _DV
        and q_rope.shape[2] == _PE
        and q_nope.stride(2) == 1
        and q_rope.stride(2) == 1
        and q_nope.stride(0) % 8 == 0
        and q_nope.stride(1) % 8 == 0
        and q_rope.stride(0) % 8 == 0
        and q_rope.stride(1) % 8 == 0
        and kv.shape[-1] == _ROW_BYTES
        and kv.stride(0) == _ROW_BYTES
        and kv.stride(-1) == 1
    )


def dcp_window_mla_gfx950(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (out [T, H, 512] bf16, base-2 lse [T, H] fp32)."""
    T, H, _ = q_nope.shape
    idx = indices.squeeze(1) if indices.dim() == 3 else indices
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    idx = idx.contiguous()
    kv_rows = kv.view(torch.uint8).reshape(kv.shape[0], _ROW_BYTES)
    out = torch.empty((T, H, _DV), device=q_nope.device, dtype=torch.bfloat16)
    lse = torch.empty((T, H), device=q_nope.device, dtype=torch.float32)
    if T == 0:
        return out, lse

    ntiles = (idx.shape[1] + 31) // 32
    if ntiles <= 1 or T >= 48:
        splits = 1
    elif T >= 16:
        splits = min(2, ntiles)
    else:
        splits = min(4, ntiles)

    if splits > 1:
        scratch = _get_scratch(
            q_nope.device, T * splits * H * _DV, 2 * T * splits * H, T * 32
        )
        if scratch is None:
            splits = 1
            part_acc = part_ml = torch.empty(
                0, device=q_nope.device, dtype=torch.float32
            )
            barrier = torch.empty(0, device=q_nope.device, dtype=torch.int32)
        else:
            part_acc, part_ml, barrier = scratch
    else:
        part_acc = part_ml = torch.empty(0, device=q_nope.device, dtype=torch.float32)
        barrier = torch.empty(0, device=q_nope.device, dtype=torch.int32)

    _jit_module().run_dcp_window(
        q_nope,
        q_rope,
        kv_rows,
        idx,
        out,
        lse,
        part_acc,
        part_ml,
        barrier,
        float(sm_scale),
        int(splits),
    )
    return out, lse
