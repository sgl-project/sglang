# SPDX-License-Identifier: Apache-2.0
"""Fused Ascend NPU Triton kernel for destination-major Ulysses QKV packing.

Packs matching ``[rows, global_heads, head_size]`` Q, K, and V tensors into a
single contiguous ``[world_size, rows, local_heads, 3 * head_size]`` buffer so
Ulysses sequence-parallel attention executes one collective exchange instead of
three separate all-to-all operations.

Design notes for Ascend NPU (950PR / 910B):
- Uses 3D-burst tiles ``(BLOCK_R, BLOCK_H, BLOCK_D)`` with contiguous last-dim
  DMA transfers for both contiguous and strided fused-QKV slices.
- Widens scalar dimensions and strides to ``int64`` via ``tl.full((), 0, tl.int64)``
  and bounds the 1D grid to ``<= 65535`` programs for long video sequences.
- Pure data-movement permutation: bit-identical (``torch.equal``) to eager packing.
"""

from __future__ import annotations

import torch

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore
except ImportError:
    triton = None
    tl = None

try:
    import torch_npu
except ImportError:
    torch_npu = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Plain NPU tensor formats safe for raw Triton pointer access (ND / NCHW / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_NPU_GRID = 65535
MAX_FUSED_HEAD_SIZE = 512
_NPU_ARCH_CACHE: dict[int, bool] = {}


def _is_ascend_950(device_index: int) -> bool:
    cached = _NPU_ARCH_CACHE.get(device_index)
    if cached is not None:
        return cached
    is_950 = "950" in torch.npu.get_device_name(device_index)
    _NPU_ARCH_CACHE[device_index] = is_950
    return is_950


def _is_plain_npu_format(t: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "rows",
            "world_size",
            "local_heads",
            "stride_q_row",
            "stride_q_head",
            "stride_k_row",
            "stride_k_head",
            "stride_v_row",
            "stride_v_head",
            "steps",
        ]
    )
    def _pack_qkv_destination_major_npu_kernel(
        out_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        rows,
        world_size,
        local_heads,
        stride_q_row,
        stride_q_head,
        stride_k_row,
        stride_k_head,
        stride_v_row,
        stride_v_head,
        steps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = tl.program_id(0)
        n_h_blocks = tl.cdiv(local_heads, BLOCK_H)
        wr_group = pid // n_h_blocks
        h_block = pid % n_h_blocks

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        lh_offs = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
        lh_mask = lh_offs < local_heads

        rows64 = zero64 + rows
        lh64 = zero64 + local_heads
        total_wr = (zero64 + world_size) * rows64
        d64 = zero64 + D
        d3_64 = zero64 + (3 * D)
        sq_r = zero64 + stride_q_row
        sq_h = zero64 + stride_q_head
        sk_r = zero64 + stride_k_row
        sk_h = zero64 + stride_k_head
        sv_r = zero64 + stride_v_row
        sv_h = zero64 + stride_v_head

        wr_group64 = zero64 + wr_group
        steps64 = zero64 + steps
        for s_i in range(steps):
            wr_start = (wr_group64 * steps64 + s_i) * BLOCK_R
            wr64 = wr_start + tl.arange(0, BLOCK_R).to(tl.int64)
            wr_mask = wr64 < total_wr
            w_idx = wr64 // rows64
            r_idx = wr64 % rows64

            gh_idx = w_idx[:, None] * lh64 + (zero64 + lh_offs[None, :])
            mask3 = (
                wr_mask[:, None, None] & lh_mask[None, :, None] & d_mask[None, None, :]
            )

            q_offs = (
                r_idx[:, None, None] * sq_r
                + gh_idx[:, :, None] * sq_h
                + d_offs[None, None, :]
            )
            k_offs = (
                r_idx[:, None, None] * sk_r
                + gh_idx[:, :, None] * sk_h
                + d_offs[None, None, :]
            )
            v_offs = (
                r_idx[:, None, None] * sv_r
                + gh_idx[:, :, None] * sv_h
                + d_offs[None, None, :]
            )

            q_val = tl.load(q_ptr + q_offs, mask=mask3, other=0.0)
            k_val = tl.load(k_ptr + k_offs, mask=mask3, other=0.0)
            v_val = tl.load(v_ptr + v_offs, mask=mask3, other=0.0)

            out_base = (
                wr64[:, None, None] * lh64 + (zero64 + lh_offs[None, :, None])
            ) * d3_64 + d_offs[None, None, :]
            tl.store(out_ptr + out_base, q_val, mask=mask3)
            tl.store(out_ptr + out_base + d64, k_val, mask=mask3)
            tl.store(out_ptr + out_base + 2 * d64, v_val, mask=mask3)

else:
    _pack_qkv_destination_major_npu_kernel = None


def can_use_pack_qkv_destination_major_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    out: torch.Tensor | None = None,
) -> bool:
    """Return whether the Ascend NPU Triton QKV packer applies."""
    if triton is None or torch_npu is None:
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if q.dim() != 3 or q.shape != k.shape or q.shape != v.shape:
        return False
    if q.device.type != "npu" or k.device != q.device or v.device != q.device:
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    rows, global_heads, head_size = q.shape
    if world_size < 1 or global_heads % world_size != 0:
        return False
    if head_size < 1 or head_size > MAX_FUSED_HEAD_SIZE:
        return False
    if out is not None:
        expected_shape = (world_size, rows, global_heads // world_size, 3 * head_size)
        if not (
            out.shape == expected_shape
            and out.is_contiguous()
            and out.dtype == q.dtype
            and out.device == q.device
            and _is_plain_npu_format(out)
        ):
            return False
    if not (
        _is_plain_npu_format(q) and _is_plain_npu_format(k) and _is_plain_npu_format(v)
    ):
        return False
    return True


def pack_qkv_destination_major_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack matching ``[rows, global_heads, head_size]`` Q/K/V tensors on Ascend NPU."""
    if triton is None or torch_npu is None:
        raise RuntimeError(
            "triton and torch_npu are required for pack_qkv_destination_major_npu"
        )
    if q.dim() != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have the same 3D shape")
    if q.device.type != "npu" or k.device != q.device or v.device != q.device:
        raise ValueError(
            f"q, k, and v must be on the same NPU device, got "
            f"q={q.device}, k={k.device}, v={v.device}"
        )
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(
            f"Unsupported dtypes q={q.dtype}, k={k.dtype}, v={v.dtype}; "
            f"expected matching dtype in {_SUPPORTED_DTYPES}"
        )
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q, k, and v must be contiguous in head_size")
    if world_size < 1 or q.shape[1] % world_size != 0:
        raise ValueError("world_size must be positive and divide global_heads")

    rows, global_heads, head_size = q.shape
    if head_size < 1 or head_size > MAX_FUSED_HEAD_SIZE:
        raise ValueError(
            f"Unsupported head_size={head_size}; expected value in [1, {MAX_FUSED_HEAD_SIZE}]"
        )
    local_heads = global_heads // world_size
    expected_shape = (world_size, rows, local_heads, 3 * head_size)

    dev_idx = (
        q.device.index if q.device.index is not None else torch.npu.current_device()
    )
    if out is not None:
        if not (
            out.shape == expected_shape
            and out.is_contiguous()
            and out.dtype == q.dtype
            and out.device == q.device
        ):
            raise ValueError(
                "out must be a contiguous tensor with the expected shape, "
                "device, and dtype"
            )
        if not _is_plain_npu_format(out):
            raise ValueError("out must have a plain NPU tensor format (ND/NCHW/NCDHW)")
        output = out
    else:
        with torch.npu.device(dev_idx):
            output = torch.empty(expected_shape, dtype=q.dtype, device=q.device)

    if not (
        _is_plain_npu_format(q) and _is_plain_npu_format(k) and _is_plain_npu_format(v)
    ):
        raise ValueError(
            "q, k, and v must have plain NPU tensor formats (ND/NCHW/NCDHW)"
        )

    if rows == 0 or global_heads == 0:
        return output

    is_950 = _is_ascend_950(dev_idx)
    ub_elems = 8192 if is_950 else 4096
    if q.dtype == torch.float32:
        ub_elems //= 2

    block_d = triton.next_power_of_2(head_size)
    block_h = min(8, triton.next_power_of_2(local_heads))
    while block_h > 1 and block_h * block_d > ub_elems:
        block_h //= 2
    block_r = max(1, min(16, ub_elems // (block_h * block_d)))

    total_wr = world_size * rows
    n_h_blocks = triton.cdiv(local_heads, block_h)
    n_r_tiles = triton.cdiv(total_wr, block_r)
    target_progs = 1024 if is_950 else 160
    max_r_groups = max(1, min(_MAX_NPU_GRID, target_progs) // n_h_blocks)
    steps = max(1, triton.cdiv(n_r_tiles, max_r_groups))
    n_r_groups = triton.cdiv(n_r_tiles, steps)
    num_progs = n_r_groups * n_h_blocks

    with torch.npu.device(dev_idx):
        _pack_qkv_destination_major_npu_kernel[(num_progs,)](
            output,
            q,
            k,
            v,
            rows,
            world_size,
            local_heads,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            steps,
            D=head_size,
            BLOCK_D=block_d,
            BLOCK_H=block_h,
            BLOCK_R=block_r,
        )
    return output


__all__ = [
    "MAX_FUSED_HEAD_SIZE",
    "can_use_pack_qkv_destination_major_npu",
    "pack_qkv_destination_major_npu",
]
