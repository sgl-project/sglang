"""Prepare one local EP input for GLM MegaMoe on Ascend."""
import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_glm_moe_kernel(
    x, ids, weights, out_x, out_ids, out_weights,
    live, rows, scale, xs0, xs1, is0, is1, ws0, ws1,
    H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, BH: tl.constexpr,
    BR: tl.constexpr, COPY_X: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BK)
    valid = (row[:, None] < live) & (col[None, :] < K)
    id_values = tl.load(ids + row[:, None] * is0 + col[None, :] * is1, valid, other=0)
    scores = tl.load(weights + row[:, None] * ws0 + col[None, :] * ws1, valid, other=0)
    target = row[:, None] * K + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < K)
    tl.store(out_ids + target, tl.where(row[:, None] < live, id_values, col[None, :]), mask)
    tl.store(out_weights + target, scores.to(tl.float32) * scale, mask)
    if COPY_X:
        h = tl.arange(0, BH)
        values = tl.load(x + row[:, None] * xs0 + h[None, :] * xs1,
                         (row[:, None] < live) & (h[None, :] < H), other=0)
        tl.store(out_x + row[:, None] * H + h[None, :], values,
                 (row[:, None] < rows) & (h[None, :] < H))


def prepare_glm_moe_inputs(x, ids, weights, live, rows, scale):
    h, k = x.shape[1], ids.shape[1]
    copy_x = live != rows or not x.is_contiguous()
    out_x = x.new_empty((rows, h)) if copy_x else x
    out_ids = ids.new_empty((rows, k), dtype=torch.int32)
    out_weights = weights.new_empty((rows, k), dtype=torch.bfloat16)
    block_rows = 4
    _prepare_glm_moe_kernel[(triton.cdiv(rows, block_rows),)](
        x, ids, weights, out_x, out_ids, out_weights, live, rows, scale,
        *x.stride(), *ids.stride(), *weights.stride(), h, k, triton.next_power_of_2(k),
        triton.next_power_of_2(h), block_rows, copy_x,
    )
    return out_x, out_ids, out_weights
