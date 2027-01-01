# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Ascend NPU Triton kernels for diffusion modulation and residual gating.

Provides persistent-grid Ascend NPU implementations matching PyTorch eager bit-for-bit
(``torch.equal``) across:

- ``residual_gate_add_npu``: ``residual + update * gate`` (rounding ``update * gate``
  to storage dtype before adding ``residual``) for gate modes 0 (full ``[B, S, D]``),
  1 (shared row ``[1, ..., 1, D]``), 2 (per-token ``[B, S, 1]``), and 3 (batched row
  ``[B, 1, D]``, including non-contiguous AdaLN unbind views).
- ``modulate_scale_shift_npu``: ``x * (1 + scale[:, None]) + shift[:, None]``
  (preserving eager BF16/FP16 rounding boundaries after ``1 + scale`` and multiply).
- ``residual_gate_fp32_npu``: ``(x.float() + gate.float() * update.float()).to(x.dtype)``
  (single final cast with no intermediate rounding of the product).

All kernels use scalar ``(batch, s_block)`` task tiling so batched row broadcasts never
trigger 2D indirect gathers on Ascend Vector Cores, pure ``int64`` indexing, exact
power-of-2 column tiles, and persistent grids capped at ``<= 65535``.
"""

from __future__ import annotations

import importlib.util

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

# Plain row-major Ascend NPU storage formats safe for raw Triton pointer access
# (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID_DIM = 65535
_BIT_EXACT_DTYPES = (torch.float16, torch.bfloat16)
_FP32_GATE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# On Ascend 910B (A2), BF16/FP16 eager 2-op chains are faster than Triton launch
# overhead below ~32M elements (e.g. [1, 4096, 3072] = 12.6M), whereas Ascend 950
# wins across all measured diffusion shapes. residual_gate_fp32 eliminates 3 full
# FP32 cast buffers and wins strongly (3.2x-7.1x) even at small shapes on both.
_A2_MIN_NUMEL_BIT_EXACT = 32 * 1024 * 1024

_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_NPU_IS_950_CACHE: dict[int, bool] = {}
_ASCEND_TRITON_AVAILABLE: bool | None = None


def _has_ascend_triton() -> bool:
    """Return True only when the installed Triton runtime supports Ascend NPU."""
    global _ASCEND_TRITON_AVAILABLE
    if _ASCEND_TRITON_AVAILABLE is not None:
        return _ASCEND_TRITON_AVAILABLE
    if triton is None or hasattr(triton, "_children"):
        _ASCEND_TRITON_AVAILABLE = False
        return False
    try:
        from triton.runtime import driver

        target = driver.active.get_current_target()
        backend = getattr(target, "backend", None)
        if backend:
            _ASCEND_TRITON_AVAILABLE = backend == "npu"
            return _ASCEND_TRITON_AVAILABLE
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    try:
        _ASCEND_TRITON_AVAILABLE = (
            importlib.util.find_spec("triton.backends.ascend") is not None
        )
    except (ImportError, ValueError, AttributeError):
        _ASCEND_TRITON_AVAILABLE = False
    return _ASCEND_TRITON_AVAILABLE


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch_npu is None or torch.compiler.is_compiling():
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if get_fmt is None:
        return False
    for tensor in tensors:
        if (
            type(tensor) is not torch.Tensor
            or tensor.layout != torch.strided
            or tensor.is_meta
        ):
            return False
        if get_fmt(tensor) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _is_ascend_950(device_index: int) -> bool:
    cached = _NPU_IS_950_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        name = torch.npu.get_device_name(device_index)
    except (RuntimeError, AttributeError, TypeError, ValueError):
        name = ""
    is_950 = "950" in name
    _NPU_IS_950_CACHE[device_index] = is_950
    return is_950


def _pick_block_c(hidden_dim: int, max_c: int) -> int | None:
    if hidden_dim <= 0:
        return None
    block_c = min(max_c, hidden_dim & -hidden_dim)
    if block_c < 16:
        return None
    return block_c


def _pick_block_t(block_c: int, elem_budget: int) -> int:
    return max(1, min(16, elem_budget // block_c))


def _resolve_residual_gate_add_plan(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    *,
    enforce_a2_threshold: bool,
):
    if (
        not _has_ascend_triton()
        or torch_npu is None
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
    ):
        return None
    if not (
        type(residual) is torch.Tensor
        and type(update) is torch.Tensor
        and type(gate) is torch.Tensor
    ):
        return None
    if torch.is_grad_enabled() and (
        residual.requires_grad or update.requires_grad or gate.requires_grad
    ):
        return None
    if not (
        residual.device.type == "npu"
        and residual.device == update.device == gate.device
        and residual.dtype in _BIT_EXACT_DTYPES
        and residual.dtype == update.dtype == gate.dtype
        and residual.dim() >= 2
        and residual.numel() > 0
        and update.shape == residual.shape
        and residual.is_contiguous()
        and update.is_contiguous()
    ):
        return None
    if not _is_plain_npu_nd(residual, update, gate):
        return None

    hidden_dim = residual.shape[-1]
    block_c = _pick_block_c(hidden_dim, max_c=2048)
    if block_c is None:
        return None

    dev_idx = residual.device.index or 0
    if (
        enforce_a2_threshold
        and not _is_ascend_950(dev_idx)
        and residual.numel() < _A2_MIN_NUMEL_BIT_EXACT
    ):
        return None

    if gate.shape == residual.shape and gate.is_contiguous():
        gate_mode = 0
        batch = 1
        seq_len = residual.numel() // hidden_dim
        gate_b_stride = 0
    elif (
        gate.dim() == residual.dim()
        and gate.shape[-1] == hidden_dim
        and all(size == 1 for size in gate.shape[:-1])
    ):
        if gate.stride(-1) != 1:
            return None
        gate_mode = 1
        batch = 1
        seq_len = residual.numel() // hidden_dim
        gate_b_stride = 0
    elif (
        residual.dim() == 3
        and residual.shape[0] > 1
        and gate.shape == (residual.shape[0], 1, hidden_dim)
    ):
        if gate.stride(2) != 1:
            return None
        gate_mode = 1
        batch = residual.shape[0]
        seq_len = residual.shape[1]
        gate_b_stride = gate.stride(0)
    elif (
        gate.dim() == residual.dim()
        and gate.shape[-1] == 1
        and gate.shape[:-1] == residual.shape[:-1]
    ):
        if not gate.is_contiguous():
            return None
        gate_mode = 2
        batch = 1
        seq_len = residual.numel() // hidden_dim
        gate_b_stride = 0
    else:
        return None

    block_t = _pick_block_t(block_c, elem_budget=4096)
    return (batch, seq_len, hidden_dim, gate_mode, gate_b_stride, block_t, block_c)


def _resolve_modulate_scale_shift_plan(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    enforce_a2_threshold: bool,
):
    if (
        not _has_ascend_triton()
        or torch_npu is None
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
    ):
        return None
    if not (
        type(x) is torch.Tensor
        and type(scale) is torch.Tensor
        and type(shift) is torch.Tensor
    ):
        return None
    if torch.is_grad_enabled() and (
        x.requires_grad or scale.requires_grad or shift.requires_grad
    ):
        return None
    if not (
        x.device.type == "npu"
        and x.device == scale.device == shift.device
        and x.dtype in _BIT_EXACT_DTYPES
        and scale.dtype == x.dtype
        and shift.dtype == x.dtype
        and x.dim() == 3
        and x.numel() > 0
        and scale.shape == (x.shape[0], x.shape[2])
        and shift.shape == scale.shape
        and x.is_contiguous()
        and scale.stride(1) == 1
        and shift.stride(1) == 1
    ):
        return None
    if not _is_plain_npu_nd(x, scale, shift):
        return None

    batch, seq_len, hidden_dim = x.shape
    # Cap BLOCK_C at 1024 for 3-input modulation (x, scale, shift) so UB keeps
    # higher row-level parallelism (BLOCK_T=4 at D=4096) on Ascend 910B.
    block_c = _pick_block_c(hidden_dim, max_c=1024)
    if block_c is None:
        return None

    dev_idx = x.device.index or 0
    if (
        enforce_a2_threshold
        and not _is_ascend_950(dev_idx)
        and x.numel() < _A2_MIN_NUMEL_BIT_EXACT
    ):
        return None

    scale_b_stride = scale.stride(0) if batch > 1 else 0
    shift_b_stride = shift.stride(0) if batch > 1 else 0
    block_t = _pick_block_t(block_c, elem_budget=4096)
    return (
        batch,
        seq_len,
        hidden_dim,
        scale_b_stride,
        shift_b_stride,
        block_t,
        block_c,
    )


def _resolve_residual_gate_fp32_plan(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
):
    if (
        not _has_ascend_triton()
        or torch_npu is None
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
    ):
        return None
    if not (
        type(x) is torch.Tensor
        and type(update) is torch.Tensor
        and type(gate) is torch.Tensor
    ):
        return None
    if torch.is_grad_enabled() and (
        x.requires_grad or update.requires_grad or gate.requires_grad
    ):
        return None
    if not (
        x.device.type == "npu"
        and x.device == update.device == gate.device
        and x.dtype in _FP32_GATE_DTYPES
        and update.dtype == x.dtype
        and gate.dtype in (x.dtype, torch.float32)
        and x.ndim == 3
        and x.numel() > 0
        and update.shape == x.shape
        and x.is_contiguous()
        and update.is_contiguous()
        and gate.ndim == 3
        and gate.shape[0] in (1, x.shape[0])
        and gate.shape[1:] == (1, x.shape[2])
        and gate.stride(2) == 1
    ):
        return None
    if not _is_plain_npu_nd(x, update, gate):
        return None

    batch, seq_len, hidden_dim = x.shape
    max_c, elem_budget = (1024, 2048) if x.dtype == torch.float32 else (2048, 4096)
    block_c = _pick_block_c(hidden_dim, max_c=max_c)
    if block_c is None:
        return None

    gate_b_stride = gate.stride(0) if gate.shape[0] > 1 else 0
    block_t = _pick_block_t(block_c, elem_budget=elem_budget)
    return (batch, seq_len, hidden_dim, gate_b_stride, block_t, block_c)


if triton is not None and tl is not None:

    @triton.jit(
        do_not_specialize=[
            "batch_size",
            "seq_len",
            "gate_b_stride",
            "num_programs",
        ]
    )
    def _residual_gate_add_npu_kernel(
        res_ptr,
        upd_ptr,
        gate_ptr,
        out_ptr,
        batch_size,
        seq_len,
        gate_b_stride,
        num_programs,
        D: tl.constexpr,
        GATE_MODE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # GATE_MODE: 0=full [B*S, D], 1=row/batched-row [B or 1, 1, D], 2=per-token [B*S, 1]
        pid = tl.program_id(0).to(tl.int64)
        b64 = batch_size.to(tl.int64)
        s64 = seq_len.to(tl.int64)
        gbs64 = gate_b_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        dtype = out_ptr.dtype.element_ty

        s_blocks = tl.cdiv(s64, BLOCK_T)
        total_tasks = b64 * s_blocks
        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)

        task = pid
        while task < total_tasks:
            b = task // s_blocks
            sb = task % s_blocks
            s_idx = sb * BLOCK_T + t_offs
            smask = s_idx < s64
            m2 = smask[:, None]
            row_idx = b * s64 + s_idx

            if GATE_MODE == 2:
                g_tok = tl.load(gate_ptr + row_idx, mask=smask, other=0.0).to(
                    tl.float32
                )[:, None]
            elif GATE_MODE == 1:
                g_base = b * gbs64

            for c_tile in range(0, D, BLOCK_C):
                c_idx = c_tile + c_offs
                off = row_idx[:, None] * D + c_idx[None, :]
                r = tl.load(res_ptr + off, mask=m2, other=0.0).to(tl.float32)
                u = tl.load(upd_ptr + off, mask=m2, other=0.0).to(tl.float32)
                if GATE_MODE == 0:
                    g = tl.load(gate_ptr + off, mask=m2, other=0.0).to(tl.float32)
                elif GATE_MODE == 1:
                    g = tl.load(gate_ptr + g_base + c_idx).to(tl.float32)[None, :]
                else:
                    g = g_tok
                prod = (u * g).to(dtype).to(tl.float32)
                out = (r + prod).to(dtype)
                tl.store(out_ptr + off, out, mask=m2)

            task += np64

    @triton.jit(
        do_not_specialize=[
            "batch_size",
            "seq_len",
            "scale_b_stride",
            "shift_b_stride",
            "num_programs",
        ]
    )
    def _modulate_scale_shift_npu_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        out_ptr,
        batch_size,
        seq_len,
        scale_b_stride,
        shift_b_stride,
        num_programs,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b64 = batch_size.to(tl.int64)
        s64 = seq_len.to(tl.int64)
        sc_bs64 = scale_b_stride.to(tl.int64)
        sh_bs64 = shift_b_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        dtype = out_ptr.dtype.element_ty

        s_blocks = tl.cdiv(s64, BLOCK_T)
        total_tasks = b64 * s_blocks
        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)

        task = pid
        while task < total_tasks:
            b = task // s_blocks
            sb = task % s_blocks
            s_idx = sb * BLOCK_T + t_offs
            smask = s_idx < s64
            m2 = smask[:, None]
            row_idx = b * s64 + s_idx
            sc_base = b * sc_bs64
            sh_base = b * sh_bs64

            for c_tile in range(0, D, BLOCK_C):
                c_idx = c_tile + c_offs
                off = row_idx[:, None] * D + c_idx[None, :]
                xv = tl.load(x_ptr + off, mask=m2, other=0.0).to(tl.float32)
                sv = tl.load(scale_ptr + sc_base + c_idx).to(tl.float32)[None, :]
                shv = tl.load(shift_ptr + sh_base + c_idx).to(tl.float32)[None, :]
                one_plus_s = (1.0 + sv).to(dtype).to(tl.float32)
                prod = (xv * one_plus_s).to(dtype).to(tl.float32)
                out = (prod + shv).to(dtype)
                tl.store(out_ptr + off, out, mask=m2)

            task += np64

    @triton.jit(
        do_not_specialize=[
            "batch_size",
            "seq_len",
            "gate_b_stride",
            "num_programs",
        ]
    )
    def _residual_gate_fp32_npu_kernel(
        res_ptr,
        upd_ptr,
        gate_ptr,
        out_ptr,
        batch_size,
        seq_len,
        gate_b_stride,
        num_programs,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b64 = batch_size.to(tl.int64)
        s64 = seq_len.to(tl.int64)
        gbs64 = gate_b_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        dtype = out_ptr.dtype.element_ty

        s_blocks = tl.cdiv(s64, BLOCK_T)
        total_tasks = b64 * s_blocks
        t_offs = tl.arange(0, BLOCK_T).to(tl.int64)
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)

        task = pid
        while task < total_tasks:
            b = task // s_blocks
            sb = task % s_blocks
            s_idx = sb * BLOCK_T + t_offs
            smask = s_idx < s64
            m2 = smask[:, None]
            row_idx = b * s64 + s_idx
            g_base = b * gbs64

            for c_tile in range(0, D, BLOCK_C):
                c_idx = c_tile + c_offs
                off = row_idx[:, None] * D + c_idx[None, :]
                r = tl.load(res_ptr + off, mask=m2, other=0.0).to(tl.float32)
                u = tl.load(upd_ptr + off, mask=m2, other=0.0).to(tl.float32)
                g = tl.load(gate_ptr + g_base + c_idx).to(tl.float32)[None, :]
                out = (r + g * u).to(dtype)
                tl.store(out_ptr + off, out, mask=m2)

            task += np64


def _launch_residual_gate_add_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    plan: tuple[int, int, int, int, int, int, int],
) -> torch.Tensor:
    batch, seq_len, hidden_dim, gate_mode, gate_b_stride, block_t, block_c = plan
    out = torch.empty_like(residual)
    dev_idx = residual.device.index or 0
    total_tasks = batch * triton.cdiv(seq_len, block_t)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tasks, _MAX_GRID_DIM)
    with torch.npu.device(residual.device):
        _residual_gate_add_npu_kernel[(num_programs,)](
            residual,
            update,
            gate,
            out,
            batch,
            seq_len,
            gate_b_stride,
            num_programs,
            D=hidden_dim,
            GATE_MODE=gate_mode,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            enable_fp_fusion=False,
        )
    return out


def _launch_modulate_scale_shift_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    plan: tuple[int, int, int, int, int, int, int],
) -> torch.Tensor:
    (
        batch,
        seq_len,
        hidden_dim,
        scale_b_stride,
        shift_b_stride,
        block_t,
        block_c,
    ) = plan
    out = torch.empty_like(x)
    dev_idx = x.device.index or 0
    total_tasks = batch * triton.cdiv(seq_len, block_t)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tasks, _MAX_GRID_DIM)
    with torch.npu.device(x.device):
        _modulate_scale_shift_npu_kernel[(num_programs,)](
            x,
            scale,
            shift,
            out,
            batch,
            seq_len,
            scale_b_stride,
            shift_b_stride,
            num_programs,
            D=hidden_dim,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            enable_fp_fusion=False,
        )
    return out


def _launch_residual_gate_fp32_npu(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    plan: tuple[int, int, int, int, int, int],
) -> torch.Tensor:
    batch, seq_len, hidden_dim, gate_b_stride, block_t, block_c = plan
    out = torch.empty_like(x)
    dev_idx = x.device.index or 0
    total_tasks = batch * triton.cdiv(seq_len, block_t)
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tasks, _MAX_GRID_DIM)
    with torch.npu.device(x.device):
        _residual_gate_fp32_npu_kernel[(num_programs,)](
            x,
            update,
            gate,
            out,
            batch,
            seq_len,
            gate_b_stride,
            num_programs,
            D=hidden_dim,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            enable_fp_fusion=False,
        )
    return out


def can_use_residual_gate_add_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    """Return True if ``residual_gate_add_npu`` should be dispatched for these tensors."""
    return (
        _resolve_residual_gate_add_plan(
            residual, update, gate, enforce_a2_threshold=True
        )
        is not None
    )


def try_residual_gate_add_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor | None:
    """Single-check Ascend NPU dispatch returning ``None`` when unsupported."""
    plan = _resolve_residual_gate_add_plan(
        residual, update, gate, enforce_a2_threshold=True
    )
    if plan is None:
        return None
    return _launch_residual_gate_add_npu(residual, update, gate, plan)


def residual_gate_add_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Ascend NPU ``residual + update * gate``."""
    plan = _resolve_residual_gate_add_plan(
        residual, update, gate, enforce_a2_threshold=False
    )
    if plan is None:
        raise RuntimeError("unsupported input for residual_gate_add_npu")
    return _launch_residual_gate_add_npu(residual, update, gate, plan)


def can_use_modulate_scale_shift_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    """Return True if ``modulate_scale_shift_npu`` should be dispatched for these tensors."""
    return (
        _resolve_modulate_scale_shift_plan(x, scale, shift, enforce_a2_threshold=True)
        is not None
    )


def try_modulate_scale_shift_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor | None:
    """Single-check Ascend NPU dispatch returning ``None`` when unsupported."""
    plan = _resolve_modulate_scale_shift_plan(
        x, scale, shift, enforce_a2_threshold=True
    )
    if plan is None:
        return None
    return _launch_modulate_scale_shift_npu(x, scale, shift, plan)


def modulate_scale_shift_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Ascend NPU ``x * (1 + scale[:, None]) + shift[:, None]``."""
    plan = _resolve_modulate_scale_shift_plan(
        x, scale, shift, enforce_a2_threshold=False
    )
    if plan is None:
        raise RuntimeError("unsupported input for modulate_scale_shift_npu")
    return _launch_modulate_scale_shift_npu(x, scale, shift, plan)


def can_use_residual_gate_fp32_npu(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    """Return True if ``residual_gate_fp32_npu`` should be dispatched for these tensors."""
    return _resolve_residual_gate_fp32_plan(x, update, gate) is not None


def try_residual_gate_fp32_npu(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor | None:
    """Single-check Ascend NPU dispatch returning ``None`` when unsupported."""
    plan = _resolve_residual_gate_fp32_plan(x, update, gate)
    if plan is None:
        return None
    return _launch_residual_gate_fp32_npu(x, update, gate, plan)


def residual_gate_fp32_npu(
    x: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Ascend NPU ``(x.float() + gate.float() * update.float()).to(x.dtype)``."""
    plan = _resolve_residual_gate_fp32_plan(x, update, gate)
    if plan is None:
        raise RuntimeError("unsupported input for residual_gate_fp32_npu")
    return _launch_residual_gate_fp32_npu(x, update, gate, plan)


__all__ = [
    "can_use_modulate_scale_shift_npu",
    "can_use_residual_gate_add_npu",
    "can_use_residual_gate_fp32_npu",
    "modulate_scale_shift_npu",
    "residual_gate_add_npu",
    "residual_gate_fp32_npu",
    "try_modulate_scale_shift_npu",
    "try_residual_gate_add_npu",
    "try_residual_gate_fp32_npu",
]
