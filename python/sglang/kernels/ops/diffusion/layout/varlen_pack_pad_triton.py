"""Fused Triton pack/scatter kernels for the varlen mask path.

Used by ``USPAttention.forward`` masked branch to gather Q/K/V at valid
positions and scatter the FA output back to the dense ``[B, S, H, D]`` layout.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

# ---------------------------------------------------------------------------
# Pack (unpad) — gather Q/K/V at indices into packed [total_valid, H, D]
# ---------------------------------------------------------------------------


@triton.jit
def _fused_pack_qkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Q_unpad_ptr,
    K_unpad_ptr,
    V_unpad_ptr,
    indices_ptr,
    HD,  # H * D, flattened feature dim
    src_row_stride,  # stride between rows in Q/K/V (B*S row -> next row)
    dst_row_stride,  # stride in Q_unpad/K_unpad/V_unpad
    BLOCK_HD: tl.constexpr,
):
    """One program per packed row; copies Q[src], K[src], V[src] to dst row."""
    out_row = tl.program_id(0)
    src_row = tl.load(indices_ptr + out_row).to(tl.int64)

    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HD

    src_offset = src_row * src_row_stride + cols
    dst_offset = out_row * dst_row_stride + cols

    q_val = tl.load(Q_ptr + src_offset, mask=col_mask)
    k_val = tl.load(K_ptr + src_offset, mask=col_mask)
    v_val = tl.load(V_ptr + src_offset, mask=col_mask)

    tl.store(Q_unpad_ptr + dst_offset, q_val, mask=col_mask)
    tl.store(K_unpad_ptr + dst_offset, k_val, mask=col_mask)
    tl.store(V_unpad_ptr + dst_offset, v_val, mask=col_mask)


def fused_pack_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[B, S, H, D]`` Q/K/V at ``indices`` into ``[total_valid, H, D]``.

    ``indices`` is the int64 flat ``B*S`` position for each kept token.
    Non-contiguous inputs are made contiguous internally.
    """
    assert q.shape == k.shape == v.shape, "Q/K/V must share shape"
    assert q.dtype == k.dtype == v.dtype, "Q/K/V must share dtype"
    assert q.dim() == 4, "Q/K/V must be [B, S, H, D]"
    assert indices.dtype in (torch.int32, torch.int64)
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    bs, seq, num_heads, head_dim = q.shape
    hd = num_heads * head_dim
    n_valid = indices.shape[0]

    if n_valid == 0:
        return (
            q.new_empty(0, num_heads, head_dim),
            k.new_empty(0, num_heads, head_dim),
            v.new_empty(0, num_heads, head_dim),
        )

    block_hd = triton.next_power_of_2(hd)
    q_flat = q.view(bs * seq, hd)
    k_flat = k.view(bs * seq, hd)
    v_flat = v.view(bs * seq, hd)
    q_unpad = torch.empty(n_valid, hd, dtype=q.dtype, device=q.device)
    k_unpad = torch.empty(n_valid, hd, dtype=k.dtype, device=k.device)
    v_unpad = torch.empty(n_valid, hd, dtype=v.dtype, device=v.device)

    with torch.get_device_module().device(q.device):
        _fused_pack_qkv_kernel[(n_valid,)](
            q_flat,
            k_flat,
            v_flat,
            q_unpad,
            k_unpad,
            v_unpad,
            indices,
            hd,
            q_flat.stride(0),
            q_unpad.stride(0),
            BLOCK_HD=block_hd,
        )

    return (
        q_unpad.view(n_valid, num_heads, head_dim),
        k_unpad.view(n_valid, num_heads, head_dim),
        v_unpad.view(n_valid, num_heads, head_dim),
    )


@triton.jit
def _fused_pack_segmented_qkv_kernel(
    Q_prefix_ptr,
    K_prefix_ptr,
    V_prefix_ptr,
    Q_main_ptr,
    K_main_ptr,
    V_main_ptr,
    Q_unpad_ptr,
    K_unpad_ptr,
    V_unpad_ptr,
    indices_ptr,
    PREFIX_ROWS,
    MAIN_ROWS,
    HD,
    prefix_row_stride,
    main_row_stride,
    dst_row_stride,
    BLOCK_HD: tl.constexpr,
):
    """Pack a virtual ``[prefix, main]`` sequence without materializing it."""
    out_row = tl.program_id(0)
    src_row = tl.load(indices_ptr + out_row).to(tl.int64)
    joint_rows = PREFIX_ROWS + MAIN_ROWS
    batch = src_row // joint_rows
    row_in_batch = src_row - batch * joint_rows
    from_prefix = row_in_batch < PREFIX_ROWS

    prefix_row = batch * PREFIX_ROWS + row_in_batch
    main_row = batch * MAIN_ROWS + row_in_batch - PREFIX_ROWS
    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HD
    prefix_mask = col_mask & from_prefix
    main_mask = col_mask & ~from_prefix

    prefix_offset = prefix_row * prefix_row_stride + cols
    main_offset = main_row * main_row_stride + cols
    dst_offset = out_row * dst_row_stride + cols

    q_val = tl.load(Q_prefix_ptr + prefix_offset, mask=prefix_mask, other=0.0)
    k_val = tl.load(K_prefix_ptr + prefix_offset, mask=prefix_mask, other=0.0)
    v_val = tl.load(V_prefix_ptr + prefix_offset, mask=prefix_mask, other=0.0)
    q_val += tl.load(Q_main_ptr + main_offset, mask=main_mask, other=0.0)
    k_val += tl.load(K_main_ptr + main_offset, mask=main_mask, other=0.0)
    v_val += tl.load(V_main_ptr + main_offset, mask=main_mask, other=0.0)

    tl.store(Q_unpad_ptr + dst_offset, q_val, mask=col_mask)
    tl.store(K_unpad_ptr + dst_offset, k_val, mask=col_mask)
    tl.store(V_unpad_ptr + dst_offset, v_val, mask=col_mask)


def fused_pack_segmented_qkv(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    v_main: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack Q/K/V from a virtual ``[prefix, main]`` joint sequence.

    This is bitwise equivalent to concatenating each prefix/main pair and
    calling :func:`fused_pack_qkv`, but skips the three dense concatenations.
    All inputs use ``[B, S, H, D]`` layout and share batch/head dimensions.
    """
    prefixes = (q_prefix, k_prefix, v_prefix)
    mains = (q_main, k_main, v_main)
    assert q_prefix.shape == k_prefix.shape == v_prefix.shape
    assert q_main.shape == k_main.shape == v_main.shape
    assert q_prefix.dim() == q_main.dim() == 4
    assert q_prefix.shape[0] == q_main.shape[0]
    assert q_prefix.shape[2:] == q_main.shape[2:]
    assert all(t.dtype == q_prefix.dtype for t in (*prefixes, *mains))
    assert indices.dtype in (torch.int32, torch.int64)

    batch_size, prefix_rows, num_heads, head_dim = q_prefix.shape
    main_rows = q_main.shape[1]
    hd = num_heads * head_dim
    n_valid = indices.shape[0]
    if n_valid == 0:
        return tuple(
            t.new_empty(0, num_heads, head_dim) for t in (q_prefix, k_prefix, v_prefix)
        )

    if q_prefix.device.type == "npu":
        if not torch.compiler.is_compiling():
            from sglang.kernels.ops.diffusion.layout.varlen_pack_pad_npu_triton import (
                try_fused_pack_segmented_qkv_npu,
            )

            out = try_fused_pack_segmented_qkv_npu(
                q_prefix, k_prefix, v_prefix, q_main, k_main, v_main, indices
            )
            if out is not None:
                return out
        idx = indices.to(dtype=torch.long)
        return tuple(
            torch.cat([p, m], dim=1)
            .reshape(-1, num_heads, head_dim)
            .index_select(0, idx)
            for p, m in zip(prefixes, mains)
        )

    def _to_row_strided_2d(
        tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor], rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def _is_row_strided(t: torch.Tensor) -> bool:
            st = t.stride()
            if st[3] != 1 or st[2] != head_dim:
                return False
            return batch_size == 1 or st[0] == rows * st[1]

        if all(_is_row_strided(t) for t in tensors) and (
            tensors[0].stride(1) == tensors[1].stride(1) == tensors[2].stride(1)
        ):
            row_stride = tensors[0].stride(1)
            return tuple(
                torch.as_strided(
                    t,
                    size=(batch_size * rows, hd),
                    stride=(row_stride, 1),
                    storage_offset=t.storage_offset(),
                )
                for t in tensors
            )
        return tuple(t.contiguous().view(batch_size * rows, hd) for t in tensors)

    prefix_flat = _to_row_strided_2d(prefixes, prefix_rows)
    main_flat = _to_row_strided_2d(mains, main_rows)
    outputs = tuple(
        torch.empty(n_valid, hd, dtype=q_prefix.dtype, device=q_prefix.device)
        for _ in range(3)
    )
    block_hd = triton.next_power_of_2(hd)
    with torch.get_device_module().device(q_prefix.device):
        _fused_pack_segmented_qkv_kernel[(n_valid,)](
            *prefix_flat,
            *main_flat,
            *outputs,
            indices,
            prefix_rows,
            main_rows,
            hd,
            prefix_flat[0].stride(0),
            main_flat[0].stride(0),
            outputs[0].stride(0),
            BLOCK_HD=block_hd,
        )

    return tuple(out.view(n_valid, num_heads, head_dim) for out in outputs)


# ---------------------------------------------------------------------------
# Scatter (pad) — write packed output to [B, S, H, D] with zeros at invalid
# ---------------------------------------------------------------------------


@triton.jit
def _fused_scatter_to_padded_kernel(
    Out_unpad_ptr,
    Out_padded_ptr,
    inv_indices_ptr,  # [B*S]: pack idx for valid row, -1 for invalid
    HD,
    src_row_stride,
    dst_row_stride,
    BLOCK_HD: tl.constexpr,
):
    """One program per padded row; writes from pack or zeros."""
    pad_row = tl.program_id(0)
    inv_idx = tl.load(inv_indices_ptr + pad_row).to(tl.int64)

    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HD
    valid = inv_idx >= 0

    safe_idx = tl.where(valid, inv_idx, 0)
    src_offset = safe_idx * src_row_stride + cols
    dst_offset = pad_row * dst_row_stride + cols

    val = tl.load(Out_unpad_ptr + src_offset, mask=col_mask & valid, other=0.0)
    tl.store(Out_padded_ptr + dst_offset, val, mask=col_mask)


def fused_scatter_to_padded(
    out_unpad: torch.Tensor,
    inv_indices: torch.Tensor,
    batch_size: int,
    seqlen: int,
) -> torch.Tensor:
    """Scatter packed varlen output back to ``[B, S, H, D]`` with zero padding.

    ``inv_indices`` is ``[B*S]`` giving the pack row index for each padded
    position (``-1`` for padding). Non-contiguous ``out_unpad`` is made contiguous.
    """
    assert out_unpad.dim() == 3, "out_unpad must be [total_valid, H, D]"
    assert inv_indices.shape == (batch_size * seqlen,)
    assert inv_indices.dtype in (torch.int32, torch.int64)
    if out_unpad.device.type == "npu":
        if not torch.compiler.is_compiling():
            from sglang.kernels.ops.diffusion.layout.varlen_pack_pad_npu_triton import (
                try_fused_scatter_to_padded_npu,
            )

            out = try_fused_scatter_to_padded_npu(
                out_unpad, inv_indices, batch_size, seqlen, enforce_a2_only=False
            )
            if out is not None:
                return out
        if batch_size * seqlen == 0 or out_unpad.shape[0] == 0:
            return out_unpad.new_zeros((batch_size, seqlen, *out_unpad.shape[-2:]))
        valid = (inv_indices >= 0).view(batch_size * seqlen, 1, 1)
        safe_idx = inv_indices.clamp_min(0).to(dtype=torch.long)
        gathered = out_unpad.index_select(0, safe_idx)
        return torch.where(valid, gathered, gathered.new_zeros(())).view(
            batch_size, seqlen, *out_unpad.shape[-2:]
        )
    out_unpad = out_unpad.contiguous()
    _, num_heads, head_dim = out_unpad.shape
    hd = num_heads * head_dim
    block_hd = triton.next_power_of_2(hd)

    out_padded = torch.empty(
        batch_size * seqlen, hd, dtype=out_unpad.dtype, device=out_unpad.device
    )
    out_unpad_flat = out_unpad.view(-1, hd)

    with torch.get_device_module().device(out_unpad.device):
        _fused_scatter_to_padded_kernel[(batch_size * seqlen,)](
            out_unpad_flat,
            out_padded,
            inv_indices,
            hd,
            out_unpad_flat.stride(0),
            out_padded.stride(0),
            BLOCK_HD=block_hd,
        )

    return out_padded.view(batch_size, seqlen, num_heads, head_dim)


# ---------------------------------------------------------------------------
# Inverse-index builder (called once per request alongside indices)
# ---------------------------------------------------------------------------


def build_inv_indices(indices: torch.Tensor, total_rows: int) -> torch.Tensor:
    """For each padded row in ``[B*S]``, return its pack index or ``-1``."""
    n_valid = indices.shape[0]
    inv = torch.full((total_rows,), -1, dtype=torch.int32, device=indices.device)
    inv[indices.long()] = torch.arange(
        n_valid, dtype=torch.int32, device=indices.device
    )
    return inv
