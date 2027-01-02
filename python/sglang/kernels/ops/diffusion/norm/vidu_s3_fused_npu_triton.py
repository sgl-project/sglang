# SPDX-License-Identifier: Apache-2.0
"""Persistent multi-pass Ascend NPU Triton kernels for Vidu S3 Dense & Refiner blocks.

Mirrors the numerical contract of ``vidu_s3_fused_triton.py`` (``lossless`` tier)
while fitting Ascend Unified Buffer limits via ``BLOCK_C <= 2048`` column tiling,
core-bounded persistent scheduling (no 65535 grid overflow), ``int64`` addressing,
and native ``tl.rsqrt``.
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor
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

# Plain ND ACL storage formats safe for raw Triton pointer arithmetic.
_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)
_SCALE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SELECTOR_DTYPES = (torch.bool, torch.int32, torch.int64)
_MAX_HIDDEN_SIZE = 8192
_MAX_BLOCK_C = 2048


def _is_plain_npu_nd(tensor: Tensor) -> bool:
    if torch_npu is None:
        return False
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


_NPUBACKEND_AVAILABLE = False


def _has_npu_triton_backend() -> bool:
    global _NPUBACKEND_AVAILABLE
    if _NPUBACKEND_AVAILABLE:
        return True
    if triton is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    if target.backend == "npu":
        _NPUBACKEND_AVAILABLE = True
        return True
    return False


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    num_vec = int(props["num_vectorcore"])
    return num_vec if num_vec > 0 else 40


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _check_common_npu_tensors(tensors: tuple[Tensor, ...]) -> bool:
    if triton is None or torch_npu is None or torch.compiler.is_compiling():
        return False
    if _get_current_dispatch_mode() is not None:
        return False
    if any(type(t) not in _PLAIN_TENSORS for t in tensors):
        return False
    dev = tensors[0].device
    if dev.type != "npu" or any(t.device != dev for t in tensors):
        return False
    if not _has_npu_triton_backend():
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    if any(not _is_plain_npu_nd(t) for t in tensors):
        return False
    return True


def can_use_vidu_refiner_residual_and_norm_npu(
    update: Tensor,
    gate_scale: Tensor,
    residual: Tensor,
    next_scale: Tensor,
    *,
    selector: Tensor | None = None,
) -> bool:
    tensors: tuple[Tensor, ...] = (
        (update, gate_scale, residual, next_scale)
        if selector is None
        else (update, gate_scale, residual, next_scale, selector)
    )
    if not _check_common_npu_tensors(tensors):
        return False
    if update.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return False
    if gate_scale.dtype not in _SCALE_DTYPES or next_scale.dtype not in _SCALE_DTYPES:
        return False
    if update.ndim < 1 or update.shape != residual.shape:
        return False
    c = update.shape[-1]
    if c <= 0 or c > _MAX_HIDDEN_SIZE:
        return False
    if selector is None:
        if (
            gate_scale.numel() != c
            or gate_scale.shape[-1] != c
            or next_scale.numel() != c
            or next_scale.shape[-1] != c
        ):
            return False
    else:
        if (
            selector.ndim != 1
            or selector.dtype not in _SELECTOR_DTYPES
            or selector.numel() == 0
        ):
            return False
        m = update.numel() // c
        if m % selector.numel() != 0:
            return False
        if (
            gate_scale.ndim != 2
            or gate_scale.shape[-1] != c
            or next_scale.ndim != 2
            or next_scale.shape[-1] != c
        ):
            return False
        if selector.dtype == torch.bool and (
            gate_scale.shape[0] < 2 or next_scale.shape[0] < 2
        ):
            return False
    return True


def can_use_vidu_dense_rms_affine_npu(
    x: Tensor,
    scale: Tensor,
    residual: Tensor | None = None,
) -> bool:
    tensors: tuple[Tensor, ...] = (
        (x, scale) if residual is None else (x, scale, residual)
    )
    if not _check_common_npu_tensors(tensors):
        return False
    if x.dtype != torch.bfloat16 or scale.dtype != torch.bfloat16:
        return False
    if residual is not None and (
        residual.dtype != torch.bfloat16 or residual.shape != x.shape
    ):
        return False
    if x.ndim < 1:
        return False
    c = x.shape[-1]
    if c <= 0 or c > _MAX_HIDDEN_SIZE or scale.numel() != c or scale.shape[-1] != c:
        return False
    return True


def can_use_vidu_dense_residual_and_norm_npu(
    update: Tensor,
    gate_scale: Tensor,
    residual: Tensor,
    next_scale: Tensor,
) -> bool:
    if not _check_common_npu_tensors((update, gate_scale, residual, next_scale)):
        return False
    if update.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        return False
    if gate_scale.dtype != torch.bfloat16 or next_scale.dtype != torch.bfloat16:
        return False
    if update.ndim < 1 or update.shape != residual.shape:
        return False
    c = update.shape[-1]
    if (
        c <= 0
        or c > _MAX_HIDDEN_SIZE
        or gate_scale.numel() != c
        or gate_scale.shape[-1] != c
        or next_scale.numel() != c
        or next_scale.shape[-1] != c
    ):
        return False
    return True


if triton is not None:

    @triton.jit(do_not_specialize=["M", "T", "gate_rows", "next_rows", "num_programs"])
    def _vidu_refiner_residual_and_norm_npu_kernel(
        UPD_ptr,
        GATE_ptr,
        RES_ptr,
        NEXT_SCALE_ptr,
        SEL_ptr,
        OUT_RES_ptr,
        OUT_NORM_ptr,
        M,
        T,
        gate_rows,
        next_rows,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_SELECTOR: tl.constexpr,
        EPS: tl.constexpr,
        num_programs,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m64 = M.to(tl.int64)
        t64 = T.to(tl.int64)
        gate_rows64 = gate_rows.to(tl.int64)
        next_rows64 = next_rows.to(tl.int64)
        offs = tl.arange(0, BLOCK_C)

        row = pid
        while row < m64:
            base = row * C
            if HAS_SELECTOR:
                tok = row % t64
                sel_idx = tl.load(SEL_ptr + tok).to(tl.int64)
                gate_sel = tl.where(sel_idx < 0, sel_idx + gate_rows64, sel_idx)
                next_sel = tl.where(sel_idx < 0, sel_idx + next_rows64, sel_idx)
                g_base = gate_sel * C
                n_base = next_sel * C
            else:
                g_base = 0
                n_base = 0

            # Pass 1: variance of update
            ss1 = 0.0
            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                u = tl.load(UPD_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                ss1 += tl.sum(u * u, axis=0)
            inv1 = tl.rsqrt(ss1 * (1.0 / C) + EPS)

            # Pass 2: new residual + variance of new residual
            ss2 = 0.0
            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                u = tl.load(UPD_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                g = tl.load(GATE_ptr + g_base + cols, mask=m, other=0.0).to(tl.float32)
                r = tl.load(RES_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                delta_bf16 = ((u * inv1) * g).to(tl.bfloat16)
                nr_bf16 = (r + delta_bf16.to(tl.float32)).to(tl.bfloat16)
                tl.store(OUT_RES_ptr + base + cols, nr_bf16, mask=m)
                nr = tl.where(m, nr_bf16.to(tl.float32), 0.0)
                ss2 += tl.sum(nr * nr, axis=0)
            inv2 = tl.rsqrt(ss2 * (1.0 / C) + EPS)

            # Pass 3: next pre-norm
            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                nr = tl.load(OUT_RES_ptr + base + cols, mask=m, other=0.0).to(
                    tl.float32
                )
                ns = tl.load(NEXT_SCALE_ptr + n_base + cols, mask=m, other=0.0).to(
                    tl.float32
                )
                next_in_bf16 = ((nr * inv2) * ns).to(tl.bfloat16)
                tl.store(OUT_NORM_ptr + base + cols, next_in_bf16, mask=m)

            row += num_programs

    @triton.jit(do_not_specialize=["M", "num_programs"])
    def _vidu_dense_rms_affine_npu_kernel(
        X_ptr,
        SCALE_ptr,
        RES_ptr,
        OUT_ptr,
        M,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        EPS: tl.constexpr,
        num_programs,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m64 = M.to(tl.int64)
        offs = tl.arange(0, BLOCK_C)

        row = pid
        while row < m64:
            base = row * C
            ss = 0.0
            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                x = tl.load(X_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                ss += tl.sum(x * x, axis=0)
            inv = tl.rsqrt(ss * (1.0 / C) + EPS)

            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                x = tl.load(X_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                norm_bf16 = (x * inv).to(tl.bfloat16)
                sc_bf16 = tl.load(SCALE_ptr + cols, mask=m, other=0.0).to(tl.bfloat16)
                delta_bf16 = (norm_bf16.to(tl.float32) * sc_bf16.to(tl.float32)).to(
                    tl.bfloat16
                )
                if HAS_RESIDUAL:
                    r = tl.load(RES_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                    out = (r + delta_bf16.to(tl.float32)).to(tl.bfloat16)
                else:
                    out = delta_bf16
                tl.store(OUT_ptr + base + cols, out, mask=m)

            row += num_programs

    @triton.jit(do_not_specialize=["M", "num_programs"])
    def _vidu_dense_residual_and_norm_npu_kernel(
        UPD_ptr,
        GATE_ptr,
        RES_ptr,
        NEXT_SCALE_ptr,
        OUT_RES_ptr,
        OUT_NORM_ptr,
        M,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        EPS: tl.constexpr,
        num_programs,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m64 = M.to(tl.int64)
        offs = tl.arange(0, BLOCK_C)

        row = pid
        while row < m64:
            base = row * C
            ss1 = 0.0
            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                u = tl.load(UPD_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                ss1 += tl.sum(u * u, axis=0)
            inv1 = tl.rsqrt(ss1 * (1.0 / C) + EPS)

            ss2 = 0.0
            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                u = tl.load(UPD_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                g_bf16 = tl.load(GATE_ptr + cols, mask=m, other=0.0).to(tl.bfloat16)
                r = tl.load(RES_ptr + base + cols, mask=m, other=0.0).to(tl.float32)
                n1_bf16 = (u * inv1).to(tl.bfloat16)
                delta_bf16 = (n1_bf16.to(tl.float32) * g_bf16.to(tl.float32)).to(
                    tl.bfloat16
                )
                nr_bf16 = (r + delta_bf16.to(tl.float32)).to(tl.bfloat16)
                tl.store(OUT_RES_ptr + base + cols, nr_bf16, mask=m)
                nr = tl.where(m, nr_bf16.to(tl.float32), 0.0)
                ss2 += tl.sum(nr * nr, axis=0)
            inv2 = tl.rsqrt(ss2 * (1.0 / C) + EPS)

            for c0 in tl.static_range(0, C, BLOCK_C):
                cols = c0 + offs
                m = cols < C
                nr = tl.load(OUT_RES_ptr + base + cols, mask=m, other=0.0).to(
                    tl.float32
                )
                ns_bf16 = tl.load(NEXT_SCALE_ptr + cols, mask=m, other=0.0).to(
                    tl.bfloat16
                )
                n2_bf16 = (nr * inv2).to(tl.bfloat16)
                out_n = (n2_bf16.to(tl.float32) * ns_bf16.to(tl.float32)).to(
                    tl.bfloat16
                )
                tl.store(OUT_NORM_ptr + base + cols, out_n, mask=m)

            row += num_programs


def vidu_refiner_residual_and_norm_npu(
    update: Tensor,
    gate_scale: Tensor,
    residual: Tensor,
    next_scale: Tensor,
    *,
    selector: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    if not can_use_vidu_refiner_residual_and_norm_npu(
        update, gate_scale, residual, next_scale, selector=selector
    ):
        raise ValueError(
            "Unsupported inputs for Ascend NPU vidu_refiner_residual_and_norm"
        )
    c = update.shape[-1]
    upd_c = update.contiguous()
    res_c = residual.contiguous()
    m = upd_c.numel() // c
    out_res = torch.empty_like(upd_c)
    out_norm = torch.empty_like(upd_c)
    if m == 0:
        return out_res, out_norm
    gate_c = gate_scale.contiguous()
    next_c = next_scale.contiguous()
    has_sel = selector is not None
    if has_sel:
        sel_c = (
            selector.to(torch.int32) if selector.dtype == torch.bool else selector
        ).contiguous()
        t = sel_c.numel()
        gate_rows = gate_c.shape[0]
        next_rows = next_c.shape[0]
    else:
        sel_c = upd_c
        t = 1
        gate_rows = 1
        next_rows = 1
    block_c = min(_MAX_BLOCK_C, max(64, triton.next_power_of_2(c)))
    num_cores = _npu_vector_core_count(_npu_device_index(upd_c.device))
    grid = min(num_cores, m)
    with torch.npu.device(upd_c.device):
        _vidu_refiner_residual_and_norm_npu_kernel[(grid,)](
            upd_c,
            gate_c,
            res_c,
            next_c,
            sel_c,
            out_res,
            out_norm,
            m,
            t,
            gate_rows,
            next_rows,
            C=c,
            BLOCK_C=block_c,
            HAS_SELECTOR=has_sel,
            EPS=float(eps),
            num_programs=grid,
        )
    return out_res, out_norm


def vidu_dense_rms_affine_npu(
    x: Tensor,
    scale: Tensor,
    residual: Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> Tensor:
    if not can_use_vidu_dense_rms_affine_npu(x, scale, residual):
        raise ValueError("Unsupported inputs for Ascend NPU vidu_dense_rms_affine")
    c = x.shape[-1]
    x_c = x.contiguous()
    m = x_c.numel() // c
    out = torch.empty_like(x_c)
    if m == 0:
        return out
    scale_c = scale.contiguous()
    res_c = x_c if residual is None else residual.contiguous()
    block_c = min(_MAX_BLOCK_C, max(64, triton.next_power_of_2(c)))
    num_cores = _npu_vector_core_count(_npu_device_index(x_c.device))
    grid = min(num_cores, m)
    with torch.npu.device(x_c.device):
        _vidu_dense_rms_affine_npu_kernel[(grid,)](
            x_c,
            scale_c,
            res_c,
            out,
            m,
            C=c,
            BLOCK_C=block_c,
            HAS_RESIDUAL=residual is not None,
            EPS=float(eps),
            num_programs=grid,
        )
    return out


def vidu_dense_residual_and_norm_npu(
    update: Tensor,
    gate_scale: Tensor,
    residual: Tensor,
    next_scale: Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    if not can_use_vidu_dense_residual_and_norm_npu(
        update, gate_scale, residual, next_scale
    ):
        raise ValueError(
            "Unsupported inputs for Ascend NPU vidu_dense_residual_and_norm"
        )
    c = update.shape[-1]
    upd_c = update.contiguous()
    res_c = residual.contiguous()
    m = upd_c.numel() // c
    out_res = torch.empty_like(upd_c)
    out_norm = torch.empty_like(upd_c)
    if m == 0:
        return out_res, out_norm
    gate_c = gate_scale.contiguous()
    next_c = next_scale.contiguous()
    block_c = min(_MAX_BLOCK_C, max(64, triton.next_power_of_2(c)))
    num_cores = _npu_vector_core_count(_npu_device_index(upd_c.device))
    grid = min(num_cores, m)
    with torch.npu.device(upd_c.device):
        _vidu_dense_residual_and_norm_npu_kernel[(grid,)](
            upd_c,
            gate_c,
            res_c,
            next_c,
            out_res,
            out_norm,
            m,
            C=c,
            BLOCK_C=block_c,
            EPS=float(eps),
            num_programs=grid,
        )
    return out_res, out_norm
