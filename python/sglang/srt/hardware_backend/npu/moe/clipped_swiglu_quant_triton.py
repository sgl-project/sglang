"""Fused Ascend 910C (Atlas A3) persistent Triton kernels for MoE activations.

Accelerates the eager PyTorch fallback paths in
``sglang.srt.hardware_backend.npu.moe.activation``:
  1. ``_clipped_swiglu_quant``:
     - 3D expert-major low-latency decode buffers ``[E, C, 2H]`` with ``group_list``
       (``group_list_type=0`` cumulative end offsets or ``group_list_type=1`` counts)
     - 2D grouped or ungrouped buffers ``[M, 2H]`` (contiguous or row-strided zero-copy;
       inner non-unit ``stride(-1) != 1`` normalized via hardware DMA ``.contiguous()``)
     - 1D ungrouped buffer ``[2H]``
     Replaces fragmented eager PyTorch ops with a single persistent AIV Triton pass
     that never loads inactive capacity rows (avoiding stale-NaN reads and wasted HBM
     bandwidth on sparse low-latency decode).
  2. ``NPUSwigluStepAndMul._swiglustep_and_mul``:
     - Clip-after-SiLU floating-point activation ``F.silu(gate).clamp(max=limit) *
       up.clamp(min=-limit, max=limit)``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except (ImportError, RuntimeError):  # pragma: no cover - hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


_DEFAULT_AIV_CORES = 40
_MAX_SINGLE_TILE_K = 2048
_MULTI_TILE_BLOCK_K = 1024
_SUPPORTED_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_GROUP_DTYPES = (torch.int32, torch.int64)


def _align_up_64(n: int) -> int:
    """Round up to next power-of-two >= 64 (guarantees 64B vector alignment)."""
    if n <= 64:
        return 64
    p = 64
    while p < n:
        p <<= 1
    return p


@lru_cache(maxsize=16)
def get_ascend_aiv_core_count(device_index: int = 0) -> int:
    """Query physical Ascend AIV core count; fall back safely to 40 AIVs."""
    if HAS_TRITON:
        try:
            props = triton.runtime.driver.active.utils.get_device_properties(
                device_index
            )
            num_vec = int(props.get("num_vectorcore", 0))
            if num_vec > 0:
                return num_vec
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            num_vec = 0
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is not None:
        try:
            props = npu_mod.get_device_properties(device_index)
            cube_cores = int(getattr(props, "cube_core_num", 0))
            if cube_cores > 0:
                return cube_cores * 2
        except (AttributeError, RuntimeError, TypeError, ValueError):
            cube_cores = 0
    return _DEFAULT_AIV_CORES


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=(
            "limit",
            "num_rows",
            "cap_c",
            "num_groups",
            "H",
            "stride_e",
            "stride_r",
            "group_stride",
            "out_stride_e",
            "out_stride_r",
            "scale_stride_e",
            "scale_stride_r",
        )
    )
    def _clipped_swiglu_quant_kernel(
        hidden_ptr,
        group_list_ptr,
        out_ptr,
        scale_ptr,
        limit,
        num_rows,
        cap_c,
        num_groups,
        H,
        stride_e,
        stride_r,
        group_stride,
        out_stride_e,
        out_stride_r,
        scale_stride_e,
        scale_stride_r,
        MODE_3D: tl.constexpr,
        HAS_GROUP_LIST: tl.constexpr,
        GROUP_LIST_TYPE: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        h_i64 = tl.cast(H, tl.int64)
        cap_i64 = tl.cast(cap_c, tl.int64)
        stride_e_i64 = tl.cast(stride_e, tl.int64)
        stride_r_i64 = tl.cast(stride_r, tl.int64)
        group_stride_i64 = tl.cast(group_stride, tl.int64)
        out_stride_e_i64 = tl.cast(out_stride_e, tl.int64)
        out_stride_r_i64 = tl.cast(out_stride_r, tl.int64)
        scale_stride_e_i64 = tl.cast(scale_stride_e, tl.int64)
        scale_stride_r_i64 = tl.cast(scale_stride_r, tl.int64)

        # Precompute 2D valid row ceiling once per persistent AIV core.
        total_valid_2d = tl.cast(num_rows, tl.int64)
        if (not MODE_3D) and HAS_GROUP_LIST:
            if GROUP_LIST_TYPE == 0:
                last_off = tl.cast(num_groups - 1, tl.int64) * group_stride_i64
                total_valid_2d = tl.cast(tl.load(group_list_ptr + last_off), tl.int64)
            else:
                acc_valid = tl.full((), 0, tl.int64)
                for g_start in range(0, num_groups, 64):
                    g_offs = g_start + tl.arange(0, 64)
                    g_mask = g_offs < num_groups
                    # Ascend ReduceR supports int32 (not int64) vector reduce_sum.
                    g_vals = tl.load(
                        group_list_ptr + g_offs * group_stride_i64,
                        mask=g_mask,
                        other=0,
                    ).to(tl.int32)
                    acc_valid += tl.cast(tl.sum(g_vals, axis=0), tl.int64)
                total_valid_2d = acc_valid

        for row_id in range(pid, num_rows, num_progs):
            row_i64 = tl.cast(row_id, tl.int64)
            if MODE_3D:
                e_idx = row_i64 // cap_i64
                c_idx = row_i64 - e_idx * cap_i64
                if HAS_GROUP_LIST:
                    curr_val = tl.cast(
                        tl.load(group_list_ptr + e_idx * group_stride_i64),
                        tl.int64,
                    )
                    if GROUP_LIST_TYPE == 1:
                        valid_c = curr_val
                    else:
                        prev_idx = tl.where(e_idx > 0, e_idx - 1, 0)
                        prev_val = tl.cast(
                            tl.load(group_list_ptr + prev_idx * group_stride_i64),
                            tl.int64,
                        )
                        valid_c = tl.where(e_idx > 0, curr_val - prev_val, curr_val)
                    is_valid = c_idx < valid_c
                else:
                    is_valid = True
                in_base = hidden_ptr + e_idx * stride_e_i64 + c_idx * stride_r_i64
                out_base = out_ptr + e_idx * out_stride_e_i64 + c_idx * out_stride_r_i64
                scale_pos = (
                    scale_ptr + e_idx * scale_stride_e_i64 + c_idx * scale_stride_r_i64
                )
            else:
                is_valid = (row_i64 < total_valid_2d) if HAS_GROUP_LIST else True
                in_base = hidden_ptr + row_i64 * stride_r_i64
                out_base = out_ptr + row_i64 * out_stride_r_i64
                scale_pos = scale_ptr + row_i64 * scale_stride_r_i64

            if not is_valid:
                # Never load inactive capacity slots: avoids stale NaNs & saves HBM BW.
                zeros_i8 = tl.zeros([BLOCK_K], dtype=tl.int8)
                if SINGLE_TILE:
                    k_offs = tl.arange(0, BLOCK_K)
                    tl.store(out_base + k_offs, zeros_i8, mask=k_offs < H)
                else:
                    for k0 in range(0, H, BLOCK_K):
                        k_offs = k0 + tl.arange(0, BLOCK_K)
                        tl.store(out_base + k_offs, zeros_i8, mask=k_offs < H)
                tl.store(scale_pos, 1e-30)
            else:
                in_up_base = in_base + h_i64
                if SINGLE_TILE:
                    k_offs = tl.arange(0, BLOCK_K)
                    k_mask = k_offs < H
                    gate = tl.load(in_base + k_offs, mask=k_mask, other=0.0).to(
                        tl.float32
                    )
                    up = tl.load(in_up_base + k_offs, mask=k_mask, other=0.0).to(
                        tl.float32
                    )

                    g_c = tl.minimum(gate, limit)
                    u_c = tl.minimum(tl.maximum(up, -limit), limit)
                    exp_neg = tl.exp(-tl.abs(g_c))
                    sig = tl.where(g_c >= 0.0, 1.0, exp_neg) / (1.0 + exp_neg)
                    vals = tl.where(k_mask, (g_c * sig) * u_c, 0.0)

                    max_abs = tl.max(tl.abs(vals), axis=0)
                    row_scale = tl.maximum(max_abs / 127.0, 1e-30)
                    inv_scale = 1.0 / row_scale
                    q = tl.minimum(
                        tl.maximum(tl.floor(vals * inv_scale + 0.5), -128.0), 127.0
                    ).to(tl.int8)
                    tl.store(out_base + k_offs, q, mask=k_mask)
                    tl.store(scale_pos, row_scale)
                else:
                    # UB-safe 2-pass tiled reduction for very wide H > 2048.
                    max_abs = tl.full((), 0.0, tl.float32)
                    for k0 in range(0, H, BLOCK_K):
                        k_offs = k0 + tl.arange(0, BLOCK_K)
                        k_mask = k_offs < H
                        gate = tl.load(in_base + k_offs, mask=k_mask, other=0.0).to(
                            tl.float32
                        )
                        up = tl.load(in_up_base + k_offs, mask=k_mask, other=0.0).to(
                            tl.float32
                        )
                        g_c = tl.minimum(gate, limit)
                        u_c = tl.minimum(tl.maximum(up, -limit), limit)
                        exp_neg = tl.exp(-tl.abs(g_c))
                        sig = tl.where(g_c >= 0.0, 1.0, exp_neg) / (1.0 + exp_neg)
                        vals = tl.where(k_mask, (g_c * sig) * u_c, 0.0)
                        tile_max = tl.max(tl.abs(vals), axis=0)
                        max_abs = tl.maximum(max_abs, tile_max)

                    row_scale = tl.maximum(max_abs / 127.0, 1e-30)
                    inv_scale = 1.0 / row_scale
                    for k0 in range(0, H, BLOCK_K):
                        k_offs = k0 + tl.arange(0, BLOCK_K)
                        k_mask = k_offs < H
                        gate = tl.load(in_base + k_offs, mask=k_mask, other=0.0).to(
                            tl.float32
                        )
                        up = tl.load(in_up_base + k_offs, mask=k_mask, other=0.0).to(
                            tl.float32
                        )
                        g_c = tl.minimum(gate, limit)
                        u_c = tl.minimum(tl.maximum(up, -limit), limit)
                        exp_neg = tl.exp(-tl.abs(g_c))
                        sig = tl.where(g_c >= 0.0, 1.0, exp_neg) / (1.0 + exp_neg)
                        vals = (g_c * sig) * u_c
                        q = tl.minimum(
                            tl.maximum(tl.floor(vals * inv_scale + 0.5), -128.0), 127.0
                        ).to(tl.int8)
                        tl.store(out_base + k_offs, q, mask=k_mask)
                    tl.store(scale_pos, row_scale)

    @triton.jit(
        do_not_specialize=("limit", "num_rows", "H", "stride_r", "out_stride_r")
    )
    def _swiglustep_and_mul_kernel(
        x_ptr,
        out_ptr,
        limit,
        num_rows,
        H,
        stride_r,
        out_stride_r,
        BLOCK_K: tl.constexpr,
    ):
        """Fused clip-after-SiLU kernel for NPUSwigluStepAndMul._swiglustep_and_mul."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        h_i64 = tl.cast(H, tl.int64)
        stride_r_i64 = tl.cast(stride_r, tl.int64)
        out_stride_r_i64 = tl.cast(out_stride_r, tl.int64)

        for row_id in range(pid, num_rows, num_progs):
            row_i64 = tl.cast(row_id, tl.int64)
            in_base = x_ptr + row_i64 * stride_r_i64
            in_up_base = in_base + h_i64
            out_base = out_ptr + row_i64 * out_stride_r_i64
            for k0 in range(0, H, BLOCK_K):
                k_offs = k0 + tl.arange(0, BLOCK_K)
                k_mask = k_offs < H
                gate = tl.load(in_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                up = tl.load(in_up_base + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                exp_neg = tl.exp(-tl.abs(gate))
                sig = tl.where(gate >= 0.0, 1.0, exp_neg) / (1.0 + exp_neg)
                gate_act = tl.minimum(gate * sig, limit)
                up_c = tl.minimum(tl.maximum(up, -limit), limit)
                out_val = (gate_act * up_c).to(out_ptr.dtype.element_ty)
                tl.store(out_base + k_offs, out_val, mask=k_mask)


def try_clipped_swiglu_quant_triton(
    hidden_states: torch.Tensor,
    limit: float,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
    *,
    num_aiv_cores: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run the fused NPU Triton path for ``_clipped_swiglu_quant``, or return ``None``.

    Supports 1D ``[2H]``, 2D ``[M, 2H]``, and 3D ``[E, C, 2H]`` NPU buffers (zero-copy
    for contiguous and row/expert-strided layouts; inner ``stride(-1) != 1``
    normalized via DMA ``.contiguous()``) with ``group_list_type`` in ``{0, 1}``.
    Returns ``None`` when the caller should execute its eager PyTorch fallback.
    """
    limit_f = float(limit)
    if (
        not HAS_TRITON
        or not (math.isfinite(limit_f) and limit_f >= 0.0)
        or hidden_states.device.type != "npu"
        or hidden_states.requires_grad
        or hidden_states.dtype not in _SUPPORTED_FLOAT_DTYPES
        or hidden_states.ndim not in (1, 2, 3)
        or hidden_states.shape[-1] % 2 != 0
        or (
            group_list is not None
            and (
                group_list_type not in (0, 1)
                or group_list.ndim != 1
                or hidden_states.ndim == 1
                or group_list.device != hidden_states.device
                or group_list.dtype not in _SUPPORTED_GROUP_DTYPES
            )
        )
        or (
            group_list is not None
            and hidden_states.ndim == 3
            and group_list.shape[0] != hidden_states.shape[0]
        )
    ):
        return None

    orig_shape = hidden_states.shape
    h = orig_shape[-1] // 2
    out = torch.empty(
        (*orig_shape[:-1], h), dtype=torch.int8, device=hidden_states.device
    )
    scale = torch.empty(
        orig_shape[:-1], dtype=torch.float32, device=hidden_states.device
    )
    if hidden_states.numel() == 0 or h == 0:
        return out, scale
    if group_list is not None and group_list.numel() == 0:
        # Short-circuit empty group_list on host to avoid passing a null ptr to ACL.
        out.zero_()
        scale.fill_(1e-30)
        return out, scale

    # Keep row/expert-strided layouts zero-copy; normalize only inner stride(-1) != 1
    # via hardware DMA so Triton-Ascend always emits coalesced 64B vector loads.
    x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()

    mode_3d = x.ndim == 3
    if mode_3d:
        e_dim, c_dim, _ = orig_shape
        num_rows = e_dim * c_dim
        stride_e, stride_r, _ = x.stride()
        out_stride_e, out_stride_r, _ = out.stride()
        scale_stride_e, scale_stride_r = scale.stride()
    elif x.ndim == 2:
        num_rows = orig_shape[0]
        c_dim = 1
        stride_e = 0
        stride_r, _ = x.stride()
        out_stride_e = 0
        out_stride_r = out.stride(0)
        scale_stride_e = 0
        scale_stride_r = scale.stride(0)
    else:
        num_rows = 1
        c_dim = 1
        stride_e = 0
        stride_r = 0
        out_stride_e = 0
        out_stride_r = 0
        scale_stride_e = 0
        scale_stride_r = 0

    has_group_list = group_list is not None
    if has_group_list:
        gl_ptr = group_list
        num_groups = group_list.shape[0]
        group_stride = group_list.stride(0)
    else:
        # Unused valid non-null pointer placeholder (never dereferenced).
        gl_ptr = scale
        num_groups = 0
        group_stride = 1

    single_tile = h <= _MAX_SINGLE_TILE_K
    block_k = _align_up_64(h) if single_tile else _MULTI_TILE_BLOCK_K

    if num_aiv_cores is None:
        dev_idx = 0 if x.device.index is None else x.device.index
        num_aiv_cores = get_ascend_aiv_core_count(dev_idx)
    grid_size = max(1, min(num_rows, int(num_aiv_cores)))

    _clipped_swiglu_quant_kernel[(grid_size,)](
        x,
        gl_ptr,
        out,
        scale,
        limit_f,
        num_rows,
        c_dim,
        num_groups,
        h,
        stride_e,
        stride_r,
        group_stride,
        out_stride_e,
        out_stride_r,
        scale_stride_e,
        scale_stride_r,
        MODE_3D=mode_3d,
        HAS_GROUP_LIST=has_group_list,
        GROUP_LIST_TYPE=group_list_type if has_group_list else 1,
        SINGLE_TILE=single_tile,
        BLOCK_K=block_k,
    )
    return out, scale


def try_swiglustep_and_mul_triton(
    x: torch.Tensor,
    limit: float = 7.0,
    *,
    num_aiv_cores: int | None = None,
) -> torch.Tensor | None:
    """Run the fused NPU Triton path for ``_swiglustep_and_mul``, or return ``None``."""
    limit_f = float(limit)
    if (
        not HAS_TRITON
        or not (math.isfinite(limit_f) and limit_f >= 0.0)
        or x.device.type != "npu"
        or x.requires_grad
        or x.dtype not in _SUPPORTED_FLOAT_DTYPES
        or x.ndim < 1
        or x.shape[-1] % 2 != 0
    ):
        return None

    orig_shape = x.shape
    h = orig_shape[-1] // 2
    if x.numel() == 0 or h == 0:
        return torch.empty((*orig_shape[:-1], h), dtype=x.dtype, device=x.device)

    src = x if x.stride(-1) == 1 else x.contiguous()
    if src.ndim == 2:
        x_2d = src
    elif src.ndim == 1:
        x_2d = src.unsqueeze(0)
    else:
        try:
            x_2d = src.view(-1, orig_shape[-1])
        except RuntimeError:
            return None

    out = torch.empty((*orig_shape[:-1], h), dtype=x.dtype, device=x.device)
    out_2d = out.view(-1, h)
    num_rows = x_2d.shape[0]
    stride_r, _ = x_2d.stride()
    out_stride_r = out_2d.stride(0)
    block_k = _align_up_64(h) if h <= _MAX_SINGLE_TILE_K else _MULTI_TILE_BLOCK_K

    if num_aiv_cores is None:
        dev_idx = 0 if x.device.index is None else x.device.index
        num_aiv_cores = get_ascend_aiv_core_count(dev_idx)
    grid_size = max(1, min(num_rows, int(num_aiv_cores)))

    _swiglustep_and_mul_kernel[(grid_size,)](
        x_2d,
        out_2d,
        limit_f,
        num_rows,
        h,
        stride_r,
        out_stride_r,
        BLOCK_K=block_k,
    )
    return out
