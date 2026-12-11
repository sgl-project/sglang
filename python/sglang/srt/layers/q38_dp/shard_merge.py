# L49 SGLANG_Q38_HEAD_SHARD_MERGE: the HEAD_SHARD owner's merge of G*K candidates in one launch (replaces the permute copies,
# torch.topk and the gather). One program per row ranks its G*K candidates exactly (value desc, ties by candidate order
# g*K + k) and stores each of the top K at its rank: values fp32 [rows, K] sorted descending, ids int64 [rows, K].
import torch
import triton
import triton.language as tl


@triton.jit
def _merge_kernel(val_ptr, idx_ptr, out_val, out_idx, rows, G: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, B)
    m = c < G * K
    src = ((c // K) * rows + r) * K + c % K
    v = tl.load(val_ptr + src, mask=m, other=float("-inf"))
    i = tl.load(idx_ptr + src, mask=m, other=0)
    vi, vj = v[:, None], v[None, :]
    beats = ((vj > vi) | ((vj == vi) & (c[None, :] < c[:, None]))) & m[None, :]
    rank = tl.sum(beats.to(tl.int32), axis=1)
    keep = m & (rank < K)
    tl.store(out_val + r * K + rank, v, mask=keep)
    tl.store(out_idx + r * K + rank, i.to(tl.int64), mask=keep)


def merge_candidates(cand_val: torch.Tensor, cand_id: torch.Tensor, k: int):
    """cand_val fp32 / cand_id int32, both [G, rows, k] contiguous -> (values [rows, k], ids int64 [rows, k])."""
    G, rows, _ = cand_val.shape
    v = torch.empty((rows, k), dtype=torch.float32, device=cand_val.device)
    i = torch.empty((rows, k), dtype=torch.int64, device=cand_val.device)
    if rows:
        _merge_kernel[(rows,)](cand_val, cand_id, v, i, rows, G=G, K=k, B=triton.next_power_of_2(G * k), num_warps=4)
    return v, i
