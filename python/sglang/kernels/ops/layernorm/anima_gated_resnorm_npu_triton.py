# SPDX-License-Identifier: Apache-2.0
"""Persistent Ascend NPU Triton kernel for Anima gated residual + LayerNorm + AdaLN.

Computes bit-exact ``res_out = residual + gate * update`` and centered FP32
``LayerNorm(res_out, eps) * (1 + scale) + shift`` in a single UB-resident pass
for ``BF16`` / ``FP16`` contiguous ``[B, S, 2048]`` activations (``B >= 1``).
Applies chip-aware row thresholds (``8192`` on Ascend 950 / ``2048`` on Ascend
A2) and rejects non-NPU devices, non-plain NPU formats, lazy-negative/conjugate
views, autograd when grad is enabled, ``torch.compile`` tracing, active
``__torch_dispatch__`` modes, and un-warmed ACLGraph stream capture.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import torch_npu
except ImportError:
    torch_npu = None


_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID = 65535
_ANIMA_HIDDEN = 2048
_A5_MIN_GRES_ROWS = 8192
_A2_MIN_GRES_ROWS = 2048

_HAS_NPU_TRITON: bool | None = None
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_IS_ASCEND_950_CACHE: dict[int, bool] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_npu_triton_backend() -> bool:
    global _HAS_NPU_TRITON
    if _HAS_NPU_TRITON is not None:
        return _HAS_NPU_TRITON
    if torch_npu is None or not hasattr(torch, "npu") or not torch.npu.is_available():
        _HAS_NPU_TRITON = False
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        _HAS_NPU_TRITON = target.backend == "npu"
    except Exception:
        _HAS_NPU_TRITON = False
    return _HAS_NPU_TRITON


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _is_ascend_950(device: torch.device) -> bool:
    dev_idx = _npu_device_index(device)
    cached = _IS_ASCEND_950_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        name = torch.npu.get_device_name(dev_idx)
        res = isinstance(name, str) and "950" in name
    except Exception:
        res = False
    _IS_ASCEND_950_CACHE[dev_idx] = res
    return res


def _get_num_vectorcore(device: torch.device) -> int:
    dev_idx = _npu_device_index(device)
    cached = _NUM_VECTORCORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    n_vc = 0
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        val = int(props.get("num_vectorcore", 0))
        if val > 0:
            n_vc = val
    except Exception:
        n_vc = 0
    if n_vc > 0:
        _NUM_VECTORCORE_CACHE[dev_idx] = n_vc
        return n_vc
    return 40


def _is_stream_capturing(device: torch.device) -> bool:
    with torch.npu.device(_npu_device_index(device)):
        return bool(torch.npu.is_current_stream_capturing())


def _is_plain_npu_tensor(
    t: object,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = _SUPPORTED_DTYPES,
) -> bool:
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if t.layout != torch.strided or t.is_nested:
        return False
    if t.device.type != "npu" or t.dtype not in allowed_dtypes:
        return False
    if t.numel() == 0 or t.is_neg() or t.is_conj():
        return False
    if torch.is_grad_enabled() and t.requires_grad:
        return False
    if not t.is_contiguous():
        return False
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


def _mod_batch_stride(
    t: object,
    batch: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> int | None:
    if type(t) not in (torch.Tensor, torch.nn.Parameter):
        return None
    if t.layout != torch.strided or t.is_nested:
        return None
    if t.device != device or t.dtype != dtype:
        return None
    if t.stride(-1) != 1 or t.is_neg() or t.is_conj():
        return None
    if torch.is_grad_enabled() and t.requires_grad:
        return None
    if t.shape in ((dim,), (1, dim), (1, 1, dim)):
        b_stride = 0
    elif t.shape == (batch, 1, dim) or t.shape == (batch, dim):
        b_stride = 0 if batch == 1 else t.stride(0)
    else:
        return None
    if torch_npu is None or int(torch_npu.get_npu_format(t)) not in _PLAIN_NPU_FORMATS:
        return None
    return b_stride


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "gate_b_stride",
        "scale_b_stride",
        "shift_b_stride",
        "total_blocks",
        "s_blocks",
    ]
)
def _anima_gated_resnorm_2048_npu_kernel(
    res_ptr,
    upd_ptr,
    gate_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    res_out_ptr,
    B,
    S,
    gate_b_stride,
    scale_b_stride,
    shift_b_stride,
    total_blocks,
    s_blocks,
    eps,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    stride_p = tl.num_programs(0)
    zero64 = tl.full((), 0, tl.int64)
    s64 = zero64 + S
    s_blocks64 = zero64 + s_blocks
    total64 = zero64 + total_blocks
    g_bs64 = zero64 + gate_b_stride
    sc_bs64 = zero64 + scale_b_stride
    sh_bs64 = zero64 + shift_b_stride

    d_offs64 = zero64 + tl.arange(0, 2048)
    m_offs64 = zero64 + tl.arange(0, BLOCK_M)

    task = zero64 + pid
    while task < total64:
        b = task // s_blocks64
        sb = task % s_blocks64
        row_s = sb * BLOCK_M + m_offs64
        m_mask = (row_s < s64)[:, None]

        # Scalar batch indexing avoids 2D indirect gathers on Ascend A2/A5.
        g_raw = tl.load(gate_ptr + b * g_bs64 + d_offs64)
        row_base = (b * s64 + row_s[:, None]) * 2048 + d_offs64[None, :]
        r_raw = tl.load(res_ptr + row_base, mask=m_mask, other=0.0)
        u_raw = tl.load(upd_ptr + row_base, mask=m_mask, other=0.0)

        # Bit-exact residual: res_out = residual + gate * update
        prod = (g_raw[None, :].to(tl.float32) * u_raw.to(tl.float32)).to(r_raw.dtype)
        res_new = (r_raw.to(tl.float32) + prod.to(tl.float32)).to(r_raw.dtype)
        tl.store(res_out_ptr + row_base, res_new, mask=m_mask)

        # Single-pass UB-resident centered LayerNorm (zero catastrophic cancellation)
        rv = res_new.to(tl.float32)
        mean = tl.sum(rv, axis=1, keep_dims=True) * (1.0 / 2048.0)
        diff = rv - mean
        var = tl.sum(diff * diff, axis=1, keep_dims=True) * (1.0 / 2048.0)
        rstd = tl.rsqrt(var + eps)
        normed = (diff * rstd).to(r_raw.dtype)

        # Defer scale/shift loads until after variance reduction to lower peak live UB.
        sc = tl.load(scale_ptr + b * sc_bs64 + d_offs64).to(tl.float32)
        sh = tl.load(shift_ptr + b * sh_bs64 + d_offs64).to(tl.float32)
        out = (normed.to(tl.float32) * (1.0 + sc[None, :]) + sh[None, :]).to(
            r_raw.dtype
        )
        tl.store(out_ptr + row_base, out, mask=m_mask)

        task += stride_p


def _gres_spec_key(
    res: torch.Tensor,
    upd: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    block_m: int,
) -> tuple:
    dev_idx = _npu_device_index(res.device)
    return (
        "anima_gresln",
        dev_idx,
        res.dtype,
        block_m,
        tuple(t.data_ptr() % 16 == 0 for t in (res, upd, gate, scale, shift)),
    )


def _choose_gres_block_m(device: torch.device) -> int:
    # 4 * 2048 * 4 B = 32 KiB per FP32 tile: fits comfortably in both Ascend A2
    # (192 KiB UB) and Ascend 950 (248 KiB UB) while amortizing 1D gate/scale/shift
    # loads across 4 rows and avoiding Triton-Ascend BLOCK_M=2 broadcast issues.
    return 4


def _validate_anima_gated_resnorm_npu(
    residual: object,
    update: object,
    gate: object,
    scale: object,
    shift: object,
    eps: float = 1e-6,
    *,
    min_rows: int | None = None,
) -> tuple[int, int, int, int] | None:
    if (
        torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
        or not _has_npu_triton_backend()
    ):
        return None
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        return None
    if not (isinstance(residual, torch.Tensor) and isinstance(update, torch.Tensor)):
        return None
    if residual.device.type != "npu" or residual.ndim != 3:
        return None
    b, s, d = residual.shape
    if b <= 0 or s <= 0 or d != _ANIMA_HIDDEN:
        return None
    if (
        update.shape != residual.shape
        or update.dtype != residual.dtype
        or update.device != residual.device
    ):
        return None
    # Check cheap row threshold BEFORE querying torch_npu.get_npu_format().
    req_rows = (
        min_rows
        if min_rows is not None
        else (
            _A5_MIN_GRES_ROWS if _is_ascend_950(residual.device) else _A2_MIN_GRES_ROWS
        )
    )
    if b * s < req_rows:
        return None
    if not (_is_plain_npu_tensor(residual) and _is_plain_npu_tensor(update)):
        return None
    g_bs = _mod_batch_stride(gate, b, d, residual.device, residual.dtype)
    sc_bs = _mod_batch_stride(scale, b, d, residual.device, residual.dtype)
    sh_bs = _mod_batch_stride(shift, b, d, residual.device, residual.dtype)
    if g_bs is None or sc_bs is None or sh_bs is None:
        return None
    block_m = _choose_gres_block_m(residual.device)
    if (
        _is_stream_capturing(residual.device)
        and _gres_spec_key(residual, update, gate, scale, shift, block_m)
        not in _WARMED_SPECS
    ):
        return None
    return g_bs, sc_bs, sh_bs, block_m


def can_use_anima_gated_resnorm_npu(
    residual: object,
    update: object,
    gate: object,
    scale: object,
    shift: object,
    eps: float = 1e-6,
    *,
    min_rows: int | None = None,
) -> bool:
    return (
        _validate_anima_gated_resnorm_npu(
            residual, update, gate, scale, shift, eps=eps, min_rows=min_rows
        )
        is not None
    )


def anima_gated_resnorm_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    min_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    validated = _validate_anima_gated_resnorm_npu(
        residual, update, gate, scale, shift, eps=eps, min_rows=min_rows
    )
    if validated is None:
        raise ValueError(
            "Unsupported inputs for Ascend NPU Anima gated resnorm kernel."
        )
    g_bs, sc_bs, sh_bs, block_m = validated
    b, s, _ = residual.shape
    s_blocks = triton.cdiv(s, block_m)
    total_blocks = b * s_blocks
    num_vc = _get_num_vectorcore(residual.device)
    grid = min(total_blocks, max(1, num_vc * 2), _MAX_GRID)
    out = torch.empty_like(residual)
    res_out = torch.empty_like(residual)
    dev_idx = _npu_device_index(residual.device)
    with torch.npu.device(dev_idx):
        _anima_gated_resnorm_2048_npu_kernel[(grid,)](
            residual,
            update,
            gate,
            scale,
            shift,
            out,
            res_out,
            b,
            s,
            g_bs,
            sc_bs,
            sh_bs,
            total_blocks,
            s_blocks,
            float(eps),
            BLOCK_M=block_m,
        )
    if not _is_stream_capturing(residual.device):
        _WARMED_SPECS.add(_gres_spec_key(residual, update, gate, scale, shift, block_m))
    return out, res_out
