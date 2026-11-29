"""A DFLASH draft block's inputs in one launch: the block ids / positions / verify cache slots of
``_prepare_dflash_draft_block_unchecked``, the draft KV ring's locs of ``dflash_ring_block_locs`` (an unpaged
ring) and the block's noise embedding, read row by row from the vocab-parallel table's owner rank
(``layers/peer_embedding.py``: no all-reduce).

Every output is bitwise the separate ops' (the same integer arithmetic; the embedding rows are the owner's
rows, zero outside the vocabulary). Grid: (requests, block, hidden / 1024); the (b, i, 0) program writes token
i's indices, every program one 1024-wide chunk of its row.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_block_prep_kernel(
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    block_ids_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    ring_out_ptr,
    embeds_out_ptr,
    bases_ptr,
    req_to_token_row_stride,
    req_to_token_width,
    block_size,
    mask_token_id,
    shard_rows,
    vocab,
    rows_per_req,
    dcp_size,
    H: tl.constexpr,
    CHUNK: tl.constexpr,
    HAS_RING: tl.constexpr,
):
    b = tl.program_id(0)
    i = tl.program_id(1)
    c = tl.program_id(2)
    prefix_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
    bonus = tl.load(bonus_tokens_ptr + b).to(tl.int64)
    tok = tl.where(i == 0, bonus, mask_token_id)
    t = b * block_size + i
    if c == 0:
        req_idx = tl.load(req_pool_indices_ptr + b).to(tl.int64)
        pos = prefix_len + i
        slot = tl.load(
            req_to_token_ptr + req_idx * req_to_token_row_stride + pos,
            mask=pos < req_to_token_width,
            other=0,
        ).to(tl.int64)
        tl.store(block_ids_out_ptr + t, tok)
        tl.store(positions_out_ptr + t, pos)
        tl.store(cache_loc_out_ptr + t, slot)
        if HAS_RING:
            # dflash_ring_block_locs (floor division and remainder as torch's; positive divisors)
            q = pos // dcp_size
            r = pos - q * dcp_size
            q = tl.where(r < 0, q - 1, q)
            r = tl.where(r < 0, r + dcp_size, r)
            row = q % rows_per_req
            row = tl.where(row < 0, row + rows_per_req, row)
            tl.store(ring_out_ptr + t, (1 + req_idx * rows_per_req + row) * dcp_size + r)
    valid = (tok >= 0) & (tok < vocab)
    tok = tl.where(valid, tok, 0)
    owner = tok // shard_rows
    local = tok - owner * shard_rows
    base = tl.load(bases_ptr + owner).to(tl.pointer_type(embeds_out_ptr.dtype.element_ty))
    offs = c * CHUNK + tl.arange(0, CHUNK)
    m = offs < H
    v = tl.load(base + local * H + offs, mask=m & valid, other=0.0)
    tl.store(embeds_out_ptr + t.to(tl.int64) * H + offs, v, mask=m)


def prepare_dflash_draft_block_embed(
    *,
    bonus_tokens: torch.Tensor,
    prefix_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    block_ids_out: torch.Tensor,
    positions_out: torch.Tensor,
    cache_loc_out: torch.Tensor,
    mask_token_id: int,
    peer,
    ring_rows_per_req: int = 0,
    ring_dcp_size: int = 1,
):
    """(noise embeddings [bs * block, hidden], ring locs int64 [bs * block] or None). ``peer``: a
    ``PeerEmbeddingTable``; ``ring_rows_per_req`` > 0 also writes an unpaged ring's locs. The index outputs are
    contiguous [bs, block] (int64), as ``_prepare_dflash_draft_block_unchecked``'s."""
    bs, block = block_ids_out.shape
    device = block_ids_out.device
    embeds = torch.empty((bs * block, peer.hidden), dtype=peer.shard.dtype, device=device)
    ring = (
        torch.empty((bs * block,), dtype=torch.int64, device=device)
        if ring_rows_per_req > 0
        else None
    )
    if bs == 0:
        return embeds, ring
    for t in (bonus_tokens, prefix_lens, req_pool_indices):
        if t.dim() != 1 or (t.numel() > 1 and t.stride(0) != 1):
            raise ValueError("DFLASH block prep takes contiguous [bs] request tensors")
    for t in (block_ids_out, positions_out, cache_loc_out):
        if not t.is_contiguous() or t.dtype != torch.int64:
            raise ValueError("DFLASH block prep writes contiguous int64 [bs, block] outputs")
    if req_to_token.dim() != 2 or req_to_token.stride(1) != 1:
        raise ValueError("DFLASH block prep requires row-major req_to_token")
    _dflash_block_prep_kernel[(bs, block, triton.cdiv(peer.hidden, 1024))](
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        ring if ring is not None else block_ids_out,
        embeds,
        peer.bases,
        req_to_token.stride(0),
        int(req_to_token.shape[1]),
        int(block),
        int(mask_token_id),
        peer.shard_rows,
        peer.vocab,
        int(max(ring_rows_per_req, 1)),
        int(ring_dcp_size),
        H=peer.hidden,
        CHUNK=1024,
        HAS_RING=ring is not None,
        num_warps=4,
    )
    return embeds, ring
