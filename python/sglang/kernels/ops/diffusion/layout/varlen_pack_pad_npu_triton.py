# SPDX-License-Identifier: Apache-2.0
"""Persistent bit-exact Ascend NPU Triton pack/scatter kernels for masked FA.

Used by ``USPAttention._forward_npu_masked_fa`` on Ascend NPU:

- ``fused_pack_segmented_qkv_npu``: packs a virtual ``[prefix, main]`` joint
  sequence directly into ``[n_valid, H, D]`` for Q, K, and V in one launch,
  eliminating 3 full-size ``torch.cat`` buffers and 3 ``index_select`` launches
  (100% ``torch.equal`` on both Ascend 910B and Ascend 950).
- ``fused_scatter_to_padded_npu``: scatters packed ``[n_valid, H, D]`` output
  back to zero-padded ``[B, S, H, D]`` in one launch (auto-dispatched on
  non-950 / Ascend 910B devices where it delivers 3.1x-8.5x speedup over
  ``new_zeros + index_copy_``; Ascend 950 stays on native ``index_copy_``).

Both kernels use persistent grids (``grid <= 65535``), pure ``int64`` indexing,
and exact power-of-2 column tiles sized for Ascend UB.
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
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)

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
    for tensor in tensors:
        if (
            type(tensor) is not torch.Tensor
            or tensor.layout != torch.strided
            or tensor.is_meta
        ):
            return False
        if torch_npu.get_npu_format(tensor) not in _PLAIN_NPU_FORMATS:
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
        return False
    is_950 = "950" in name
    _NPU_IS_950_CACHE[device_index] = is_950
    return is_950


def _pick_block_hd(hd: int, dtype: torch.dtype) -> int | None:
    if hd <= 0:
        return None
    max_c = 1024 if dtype == torch.float32 else 2048
    block_hd = min(max_c, hd & -hd)
    if block_hd < 16:
        return None
    return block_hd


def _extract_4d_row_stride(
    t: torch.Tensor, batch_size: int, rows: int, num_heads: int, head_dim: int
) -> int | None:
    """Return canonical row stride across flattened ``(B * S)`` rows, or ``None``."""
    hd = num_heads * head_dim
    if t.is_contiguous():
        return hd
    st = t.stride()
    if st[3] != 1:
        return None
    if num_heads > 1 and st[2] != head_dim:
        return None
    if rows == 1:
        return st[0] if batch_size > 1 else hd
    if batch_size > 1 and st[0] != rows * st[1]:
        return None
    return st[1]


def _extract_3d_row_stride(
    t: torch.Tensor, n_rows: int, num_heads: int, head_dim: int
) -> int | None:
    """Return canonical row stride across ``[n_rows, H, D]``, or ``None``."""
    hd = num_heads * head_dim
    if t.is_contiguous():
        return hd
    st = t.stride()
    if st[2] != 1:
        return None
    if num_heads > 1 and st[1] != head_dim:
        return None
    return st[0] if n_rows > 1 else hd


def _resolve_pack_segmented_plan(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    v_main: torch.Tensor,
    indices: torch.Tensor,
):
    tensors = (q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices)
    if not all(type(t) is torch.Tensor for t in tensors):
        return None
    dev = q_prefix.device
    if dev.type != "npu":
        return None
    if (
        torch_npu is None
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
        or not _has_ascend_triton()
    ):
        return None
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (q_prefix, k_prefix, v_prefix, q_main, k_main, v_main)
    ):
        return None
    dtype = q_prefix.dtype
    if not (
        all(t.device == dev for t in tensors)
        and dtype in _SUPPORTED_DTYPES
        and all(t.dtype == dtype for t in (k_prefix, v_prefix, q_main, k_main, v_main))
        and indices.dtype in _SUPPORTED_INDEX_DTYPES
        and indices.ndim == 1
        and indices.is_contiguous()
        and q_prefix.ndim == 4
        and q_main.ndim == 4
        and q_prefix.shape == k_prefix.shape == v_prefix.shape
        and q_main.shape == k_main.shape == v_main.shape
        and q_prefix.shape[0] == q_main.shape[0]
        and q_prefix.shape[2:] == q_main.shape[2:]
        and q_prefix.shape[0] > 0
        and q_prefix.shape[1] >= 0
        and q_main.shape[1] >= 0
        and (q_prefix.shape[1] + q_main.shape[1]) > 0
    ):
        return None
    if not _is_plain_npu_nd(*tensors):
        return None

    batch_size, prefix_rows, num_heads, head_dim = q_prefix.shape
    main_rows = q_main.shape[1]
    hd = num_heads * head_dim
    n_valid = indices.shape[0]
    if n_valid == 0:
        return (0, prefix_rows, main_rows, num_heads, head_dim, hd, 0, 0, 0)

    block_hd = _pick_block_hd(hd, dtype)
    if block_hd is None:
        return None

    p_strides = [
        _extract_4d_row_stride(t, batch_size, prefix_rows, num_heads, head_dim)
        for t in (q_prefix, k_prefix, v_prefix)
    ]
    m_strides = [
        _extract_4d_row_stride(t, batch_size, main_rows, num_heads, head_dim)
        for t in (q_main, k_main, v_main)
    ]
    if any(s is None for s in p_strides) or any(s is None for s in m_strides):
        return None
    if not (p_strides[0] == p_strides[1] == p_strides[2]):
        return None
    if not (m_strides[0] == m_strides[1] == m_strides[2]):
        return None

    return (
        n_valid,
        prefix_rows,
        main_rows,
        num_heads,
        head_dim,
        hd,
        p_strides[0],
        m_strides[0],
        block_hd,
    )


def _resolve_scatter_plan(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
    *,
    enforce_a2_only: bool,
):
    if not (
        type(out_unpad) is torch.Tensor
        and type(inv_indices) is torch.Tensor
        and isinstance(batch_size, int)
        and not isinstance(batch_size, bool)
        and isinstance(seqlen, int)
        and not isinstance(seqlen, bool)
        and batch_size >= 0
        and seqlen >= 0
    ):
        return None
    dev = out_unpad.device
    if dev.type != "npu":
        return None
    if (
        torch_npu is None
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
        or not _has_ascend_triton()
    ):
        return None
    if torch.is_grad_enabled() and out_unpad.requires_grad:
        return None
    if not (
        inv_indices.device == dev
        and out_unpad.dtype in _SUPPORTED_DTYPES
        and inv_indices.dtype in _SUPPORTED_INDEX_DTYPES
        and out_unpad.ndim == 3
        and inv_indices.ndim == 1
        and inv_indices.is_contiguous()
        and inv_indices.shape[0] == batch_size * seqlen
    ):
        return None
    dev_idx = dev.index or 0
    if enforce_a2_only and _is_ascend_950(dev_idx):
        return None
    if not _is_plain_npu_nd(out_unpad, inv_indices):
        return None

    n_valid, num_heads, head_dim = out_unpad.shape
    hd = num_heads * head_dim
    total_rows = batch_size * seqlen
    if total_rows == 0:
        return (0, num_heads, head_dim, hd, 0, 0)

    block_hd = _pick_block_hd(hd, out_unpad.dtype)
    if block_hd is None:
        return None

    src_stride = _extract_3d_row_stride(out_unpad, n_valid, num_heads, head_dim)
    if src_stride is None:
        return None

    return (total_rows, num_heads, head_dim, hd, src_stride, block_hd)


if triton is not None and tl is not None:

    @triton.jit(
        do_not_specialize=[
            "n_valid",
            "prefix_rows",
            "main_rows",
            "prefix_stride",
            "main_stride",
            "dst_stride",
            "num_programs",
        ]
    )
    def _pack_segmented_qkv_npu_kernel(
        qp_ptr,
        kp_ptr,
        vp_ptr,
        qm_ptr,
        km_ptr,
        vm_ptr,
        oq_ptr,
        ok_ptr,
        ov_ptr,
        idx_ptr,
        n_valid,
        prefix_rows,
        main_rows,
        prefix_stride,
        main_stride,
        dst_stride,
        num_programs,
        HD: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        nv64 = n_valid.to(tl.int64)
        pr64 = prefix_rows.to(tl.int64)
        mr64 = main_rows.to(tl.int64)
        jr64 = pr64 + mr64
        ps64 = prefix_stride.to(tl.int64)
        ms64 = main_stride.to(tl.int64)
        ds64 = dst_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        c_offs = tl.arange(0, BLOCK_HD).to(tl.int64)

        row = pid
        while row < nv64:
            src_row = tl.load(idx_ptr + row).to(tl.int64)
            batch = src_row // jr64
            row_in_batch = src_row - batch * jr64
            dst_base = row * ds64
            if row_in_batch < pr64:
                p_base = (batch * pr64 + row_in_batch) * ps64
                for c_tile in range(0, HD, BLOCK_HD):
                    c_idx = c_tile + c_offs
                    tl.store(
                        oq_ptr + dst_base + c_idx, tl.load(qp_ptr + p_base + c_idx)
                    )
                    tl.store(
                        ok_ptr + dst_base + c_idx, tl.load(kp_ptr + p_base + c_idx)
                    )
                    tl.store(
                        ov_ptr + dst_base + c_idx, tl.load(vp_ptr + p_base + c_idx)
                    )
            else:
                m_base = (batch * mr64 + (row_in_batch - pr64)) * ms64
                for c_tile in range(0, HD, BLOCK_HD):
                    c_idx = c_tile + c_offs
                    tl.store(
                        oq_ptr + dst_base + c_idx, tl.load(qm_ptr + m_base + c_idx)
                    )
                    tl.store(
                        ok_ptr + dst_base + c_idx, tl.load(km_ptr + m_base + c_idx)
                    )
                    tl.store(
                        ov_ptr + dst_base + c_idx, tl.load(vm_ptr + m_base + c_idx)
                    )
            row += np64

    @triton.jit(
        do_not_specialize=[
            "total_rows",
            "src_stride",
            "dst_stride",
            "num_programs",
        ]
    )
    def _scatter_to_padded_npu_kernel(
        src_ptr,
        dst_ptr,
        inv_ptr,
        total_rows,
        src_stride,
        dst_stride,
        num_programs,
        HD: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tr64 = total_rows.to(tl.int64)
        ss64 = src_stride.to(tl.int64)
        ds64 = dst_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        c_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        zeros = tl.zeros((BLOCK_HD,), dtype=dst_ptr.dtype.element_ty)

        row = pid
        while row < tr64:
            inv_idx = tl.load(inv_ptr + row).to(tl.int64)
            dst_base = row * ds64
            if inv_idx >= 0:
                src_base = inv_idx * ss64
                for c_tile in range(0, HD, BLOCK_HD):
                    c_idx = c_tile + c_offs
                    tl.store(
                        dst_ptr + dst_base + c_idx, tl.load(src_ptr + src_base + c_idx)
                    )
            else:
                for c_tile in range(0, HD, BLOCK_HD):
                    c_idx = c_tile + c_offs
                    tl.store(dst_ptr + dst_base + c_idx, zeros)
            row += np64


def _launch_pack_segmented_qkv_npu(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    v_main: torch.Tensor,
    indices: torch.Tensor,
    plan: tuple[int, int, int, int, int, int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (
        n_valid,
        prefix_rows,
        main_rows,
        num_heads,
        head_dim,
        hd,
        prefix_stride,
        main_stride,
        block_hd,
    ) = plan
    if n_valid == 0:
        return (
            q_prefix.new_empty(0, num_heads, head_dim),
            k_prefix.new_empty(0, num_heads, head_dim),
            v_prefix.new_empty(0, num_heads, head_dim),
        )
    oq = torch.empty(
        n_valid, num_heads, head_dim, dtype=q_prefix.dtype, device=q_prefix.device
    )
    ok = torch.empty(
        n_valid, num_heads, head_dim, dtype=k_prefix.dtype, device=k_prefix.device
    )
    ov = torch.empty(
        n_valid, num_heads, head_dim, dtype=v_prefix.dtype, device=v_prefix.device
    )
    dev_idx = q_prefix.device.index or 0
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, n_valid, _MAX_GRID_DIM)
    with torch.npu.device(q_prefix.device):
        _pack_segmented_qkv_npu_kernel[(num_programs,)](
            q_prefix,
            k_prefix,
            v_prefix,
            q_main,
            k_main,
            v_main,
            oq,
            ok,
            ov,
            indices,
            n_valid,
            prefix_rows,
            main_rows,
            prefix_stride,
            main_stride,
            hd,
            num_programs,
            HD=hd,
            BLOCK_HD=block_hd,
        )
    return oq, ok, ov


def _launch_scatter_to_padded_npu(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
    plan: tuple[int, int, int, int, int, int],
) -> torch.Tensor:
    total_rows, num_heads, head_dim, hd, src_stride, block_hd = plan
    if total_rows == 0:
        return out_unpad.new_empty(batch_size, seqlen, num_heads, head_dim)
    out_padded = torch.empty(
        total_rows, num_heads, head_dim, dtype=out_unpad.dtype, device=out_unpad.device
    )
    dev_idx = out_unpad.device.index or 0
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_rows, _MAX_GRID_DIM)
    with torch.npu.device(out_unpad.device):
        _scatter_to_padded_npu_kernel[(num_programs,)](
            out_unpad,
            out_padded,
            inv_indices,
            total_rows,
            src_stride,
            hd,
            num_programs,
            HD=hd,
            BLOCK_HD=block_hd,
        )
    return out_padded.view(batch_size, seqlen, num_heads, head_dim)


def can_use_fused_pack_segmented_qkv_npu(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    v_main: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    """Return True if ``fused_pack_segmented_qkv_npu`` supports these inputs."""
    return (
        _resolve_pack_segmented_plan(
            q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices
        )
        is not None
    )


def try_fused_pack_segmented_qkv_npu(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    v_main: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Single-check Ascend NPU segmented pack returning ``None`` when unsupported."""
    plan = _resolve_pack_segmented_plan(
        q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices
    )
    if plan is None:
        return None
    return _launch_pack_segmented_qkv_npu(
        q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices, plan
    )


def fused_pack_segmented_qkv_npu(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    v_main: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact Ascend NPU segmented Q/K/V pack."""
    plan = _resolve_pack_segmented_plan(
        q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices
    )
    if plan is None:
        raise RuntimeError("unsupported input for fused_pack_segmented_qkv_npu")
    return _launch_pack_segmented_qkv_npu(
        q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices, plan
    )


def can_use_fused_scatter_to_padded_npu(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> bool:
    """Return True if ``fused_scatter_to_padded_npu`` should be auto-dispatched."""
    return (
        _resolve_scatter_plan(
            out_unpad, inv_indices, batch_size, seqlen, enforce_a2_only=True
        )
        is not None
    )


def try_fused_scatter_to_padded_npu(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
    *,
    enforce_a2_only: bool = True,
) -> torch.Tensor | None:
    """Single-check Ascend NPU scatter returning ``None`` when unsupported."""
    plan = _resolve_scatter_plan(
        out_unpad, inv_indices, batch_size, seqlen, enforce_a2_only=enforce_a2_only
    )
    if plan is None:
        return None
    return _launch_scatter_to_padded_npu(
        out_unpad, inv_indices, batch_size, seqlen, plan
    )


def fused_scatter_to_padded_npu(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> torch.Tensor:
    """Bit-exact Ascend NPU scatter to zero-padded ``[B, S, H, D]``."""
    plan = _resolve_scatter_plan(
        out_unpad, inv_indices, batch_size, seqlen, enforce_a2_only=False
    )
    if plan is None:
        raise RuntimeError("unsupported input for fused_scatter_to_padded_npu")
    return _launch_scatter_to_padded_npu(
        out_unpad, inv_indices, batch_size, seqlen, plan
    )


__all__ = [
    "can_use_fused_pack_segmented_qkv_npu",
    "can_use_fused_scatter_to_padded_npu",
    "fused_pack_segmented_qkv_npu",
    "fused_scatter_to_padded_npu",
    "try_fused_pack_segmented_qkv_npu",
    "try_fused_scatter_to_padded_npu",
]
