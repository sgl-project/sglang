"""DFlash2 candidate lattice scoring on Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_edge_vectors(
    Pred,
    Succ,
    Ids,
    Hidden,
    Anchors,
    Queries,
    Keys,
    ANCHOR_STRIDE: tl.constexpr,
    SLOTS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, K)
    dims = tl.arange(0, RANK)
    # The worker passes block_ids[:, 0], with one anchor per request.
    anchor = tl.load(Anchors + (row // SLOTS) * ANCHOR_STRIDE).to(tl.int32)
    prev = tl.load(Ids + tl.maximum(row - 1, 0) * K + cols).to(tl.int32)
    pred = tl.where(row % SLOTS == 0, anchor, prev)
    succ = tl.load(Ids + row * K + cols).to(tl.int32)
    # Keep padded rows in bounds during graph capture and replay.
    pred = tl.maximum(0, tl.minimum(pred, VOCAB - 1))
    succ = tl.maximum(0, tl.minimum(succ, VOCAB - 1))
    p = tl.load(Pred + pred[:, None] * RANK + dims[None, :])
    s = tl.load(Succ + succ[:, None] * RANK + dims[None, :])
    h = tl.load(Hidden + row * RANK + dims)
    offsets = (row * K + cols[:, None]) * RANK + dims[None, :]
    tl.store(Queries + offsets, p.to(tl.float32) * h[None, :].to(tl.float32))
    tl.store(Keys + offsets, s)


def dflash2_score_edges_npu(
    *,
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor | None:
    """Return FP32 lattice scores, or None for layouts handled by PyTorch."""
    batch, slots, k = candidate_ids.shape
    vocab, rank = predecessor_table.shape
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (predecessor_table, successor_table, hidden)
    ):
        return None
    if not (
        top_k == k == 16
        and rank in (128, 256)
        and batch > 0
        and slots > 0
        and 0 < vocab <= (2**31 - 1) // rank
        and hidden.device.type == "npu"
        and hidden.shape == (batch, slots, rank)
        and successor_table.shape == predecessor_table.shape
        and unary_logits.shape == candidate_ids.shape
        and anchor_token_ids.shape == (batch,)
        and hidden.dtype == torch.bfloat16
        and predecessor_table.dtype == successor_table.dtype == hidden.dtype
        and unary_logits.dtype == torch.float32
        and candidate_ids.dtype == torch.int64
        and anchor_token_ids.dtype == torch.int64
        and anchor_token_ids.device == unary_logits.device == hidden.device
        and all(
            t.device == hidden.device and t.is_contiguous()
            for t in (predecessor_table, successor_table, candidate_ids, hidden)
        )
    ):
        return None

    # Preserve both BF16 rounding points in _score_edges. A vector reduction
    # in place of the batched matmul can change the greedy path on close scores.
    shape = (batch * slots, k, rank)
    queries = hidden.new_empty(shape)
    keys = hidden.new_empty(shape)
    _gather_edge_vectors[(batch * slots,)](
        predecessor_table,
        successor_table,
        candidate_ids,
        hidden,
        anchor_token_ids,
        queries,
        keys,
        anchor_token_ids.stride(0),
        slots,
        vocab,
        rank,
        k,
    )
    dots = torch.bmm(queries, keys.transpose(1, 2))
    return dots.view(batch, slots, k, k) + unary_logits.unsqueeze(2)
