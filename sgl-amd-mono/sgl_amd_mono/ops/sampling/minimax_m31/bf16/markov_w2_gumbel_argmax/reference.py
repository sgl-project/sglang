# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference for fused Markov W2 GEMM + base add + Philox4x32-10 Gumbel-max (BS <= 12)."""

import torch

V_TOTAL = 200064
V_SHARD = 50016
R = 256
NO_INDEX = 0x7FFFFFFF
_UNIFORM_SCALE = 2.3283064365386963e-10


def _mul32(a: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    product_lo = a * (b & 0xFFFF)
    product_hi = a * (b >> 16)
    high = (product_hi + (product_lo >> 16)) >> 16
    low = (((product_hi & 0xFFFF) << 16) + product_lo) & 0xFFFFFFFF
    return high, low


def philox4x32_10(key: int, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor):
    k0 = key & 0xFFFFFFFF
    k1 = (key >> 32) & 0xFFFFFFFF
    for _ in range(10):
        hi_b, lo_b = _mul32(c2, 0xCD9E8D57)
        hi_a, lo_a = _mul32(c0, 0xD2511F53)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


def reference_step(
    prev_tok: torch.Tensor,
    w1: torch.Tensor,
    w2_shard: torch.Tensor,
    base_step: torch.Tensor,
    temperatures: torch.Tensor,
    key: int,
    offset: torch.Tensor,
    step: int,
    vocab_start: int,
    *,
    sample: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference single-rank shard step -> (corrected_bf16[B, V_SHARD], max_val[B], max_idx[B])."""
    bs = prev_tok.shape[0]
    dev = base_step.device
    latent = w1[prev_tok.clamp(0, V_TOTAL - 1)]  # [B, 256] bf16
    bias = (latent.float() @ w2_shard.float().T).to(torch.bfloat16)  # [B, 50016] bf16
    corr = (base_step.float() + bias.float()).to(torch.bfloat16)
    vals = corr.float()
    if sample:
        quad = (vocab_start // 4) + torch.arange(V_SHARD // 4, device=dev, dtype=torch.int64)[None, :]
        row = torch.arange(bs, device=dev, dtype=torch.int64)[:, None]
        c0 = quad.expand(bs, -1)
        c1 = row.expand(-1, V_SHARD // 4)
        c2 = torch.full_like(c0, step)
        c3 = torch.full_like(c0, int(offset.item()) & 0xFFFFFFFF)
        w0, w1p, w2p, w3p = philox4x32_10(key, c0, c1, c2, c3)
        bits = torch.stack([w0, w1p, w2p, w3p], dim=-1).reshape(bs, V_SHARD).to(torch.float32)
        u = (bits + 0.5) * _UNIFORM_SCALE
        exp_noise = -torch.log1p(-u)
        gumbel = -torch.log(exp_noise)
        t = temperatures[:, None].float()
        keys = torch.where(t != 0.0, vals / torch.where(t != 0.0, t, torch.ones_like(t)) + gumbel, vals)
    else:
        keys = vals
    gids = vocab_start + torch.arange(V_SHARD, device=dev, dtype=torch.int32)[None, :].expand(bs, -1)
    is_nan = torch.isnan(keys)
    has_nan = is_nan.any(dim=-1, keepdim=True)
    finite = torch.where(~is_nan, keys, torch.full_like(keys, float("-inf")))
    mx = finite.amax(dim=-1, keepdim=True)
    wins = torch.where(has_nan, is_nan, finite == mx)
    idx = torch.where(wins, gids, torch.full_like(gids, NO_INDEX)).amin(dim=-1)
    val = torch.where(has_nan.squeeze(-1), torch.full((bs,), float("nan"), device=dev), mx.squeeze(-1))
    return corr, val, idx
