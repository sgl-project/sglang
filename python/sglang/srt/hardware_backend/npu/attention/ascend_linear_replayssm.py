from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _replayssm_snapshot_and_advance_kernel(
    mamba_indices_ptr,
    write_pos_buf_ptr,
    out_write_pos_ptr,
    force_flush_ptr,
    N,
    L,
    HAS_FORCE_FLUSH: tl.constexpr,
    ADVANCE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offs
        mask = idx < N
        slots = tl.load(mamba_indices_ptr + idx, mask=mask, other=-1).to(tl.int64)
        valid = mask & (slots >= 0)
        safe_slots = tl.where(valid, slots, 0)
        cur = tl.load(write_pos_buf_ptr + safe_slots, mask=valid, other=0)
        tl.store(out_write_pos_ptr + idx, cur, mask=mask)
        if ADVANCE:
            flushed = cur >= (L - 1)
            if HAS_FORCE_FLUSH:
                ff = tl.load(force_flush_ptr + idx, mask=valid, other=0)
                flushed = flushed | (ff != 0)
            nxt = tl.where(flushed, 0, cur + 1)
            tl.store(write_pos_buf_ptr + safe_slots, nxt, mask=valid)


def snapshot_and_advance_replayssm_write_pos(
    mamba_indices: torch.Tensor,
    write_pos_buf: torch.Tensor,
    out_write_pos: torch.Tensor,
    force_flush: Optional[torch.Tensor],
    *,
    cache_len: int,
    has_force_flush: bool,
    advance: bool,
) -> None:
    """Snapshot per-row ring cursors into ``out_write_pos`` and optionally advance.

    Caller contract: valid (``>= 0``) slots in ``mamba_indices`` must be unique
    per step; padded rows use ``-1`` and are skipped (no ``torch.unique`` is
    used so this stays ACLGraph-capture-safe). Invalid rows output ``0``.
    """
    n_rows = len(mamba_indices)
    if write_pos_buf.device.type == "npu":
        _replayssm_snapshot_and_advance_kernel[(1,)](
            mamba_indices,
            write_pos_buf,
            out_write_pos,
            force_flush if has_force_flush else out_write_pos,
            n_rows,
            cache_len,
            HAS_FORCE_FLUSH=has_force_flush,
            ADVANCE=advance,
            BLOCK_SIZE=256,
        )
        return

    slots = mamba_indices.to(torch.long)
    valid_mask = slots >= 0
    safe_slots = slots.clamp(min=0)
    cur_pos = torch.where(
        valid_mask,
        write_pos_buf[safe_slots],
        torch.zeros(n_rows, dtype=write_pos_buf.dtype, device=write_pos_buf.device),
    )
    out_write_pos[:n_rows].copy_(cur_pos)
    if advance:
        flushed = cur_pos >= (cache_len - 1)
        if has_force_flush:
            flushed = flushed | (force_flush[:n_rows] != 0)
        next_pos = torch.where(
            flushed,
            torch.zeros_like(cur_pos),
            (cur_pos + 1) % cache_len,
        )
        write_pos_buf[slots[valid_mask]] = next_pos[valid_mask].to(write_pos_buf.dtype)
