"""Masks of the DFlash draft-block split-KV attention on gfx95.

``extend_attention_fwd`` sends an 8-row draft block (head_dim 128, 1 or 2 KV heads) to
``dflash_block_splitkv``: a non-causal block over an FP8 cache with 8 Q heads per KV head
from any caller, and with ``bf16_dot`` (set only by the gfx95 DFlash-family draft backend)
causal blocks and BF16 caches with 8, 4 or 2 Q heads per KV head. Each row sees the prefix
through a left window anchored at its own position and, when causal, only the block rows up
to its own. The cases compare that against an FP32 reference where a mask error moves the
output well past rounding: empty and short prefixes for the in-block mask, a 16-token
window whose edge falls inside and across 128-key tiles, and the 2047-token window of a
real draft. The prefixes also cover every way a request uses the launched splits: one
split that writes the output itself, a few of them, and all. Every case runs at 1, 2, 8,
16 and 64 requests, which take every launch of the split-KV table on gfx950. Three more
cases must stay on the generic kernel: a target's causal block over a BF16 and an FP8
cache, and a non-causal FP8 block with 4 Q heads per KV head.
"""

import itertools
import unittest
from unittest import mock

import torch

import sglang.kernels.ops.attention.extend_attention as ea
from sglang.kernels.ops.attention.dflash_block_splitkv import dflash_block_splitkv
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

ROWS, HEAD_DIM = 8, 128
PREFIX_LENS = [
    0,
    1,
    9,
    16,
    17,
    23,
    127,
    128,
    129,
    143,
    300,
    2040,
    2047,
    2048,
    2055,
    5000,
]
# The same edges at the other launches: 8 requests spread over them, 1 request past the
# window (its first tile is not 0), 2 requests with a short and a full window, and 64.
BATCHES = (
    PREFIX_LENS,
    PREFIX_LENS[::2],
    [5000],
    [17, 2055],
    PREFIX_LENS * 4,
)
# Max abs error against the FP32 reference over three seeds on gfx950: 5.0e-3 with a BF16
# cache (same as the generic kernel), 2.1e-2 with FP8 when the prefix Q.K runs on FP8 Q.
ATOL = {torch.bfloat16: 1.5e-2, torch.float8_e4m3fn: 5e-2}


def _problem(prefix_lens, kv_heads, group, cache_dtype, device):
    batch = len(prefix_lens)
    total = sum(prefix_lens)
    pool = total + 64
    k_cache = (torch.randn(pool, kv_heads, HEAD_DIM, device=device) * 0.5).to(
        cache_dtype
    )
    v_cache = (torch.randn(pool, kv_heads, HEAD_DIM, device=device) * 0.5).to(
        cache_dtype
    )
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.tensor(prefix_lens, device=device).cumsum(0)
    kv_indices = torch.randperm(pool, device=device)[:total].to(torch.int64)
    qo_indptr = torch.arange(
        0, batch * ROWS + 1, ROWS, dtype=torch.int32, device=device
    )
    shape = (batch * ROWS, kv_heads, HEAD_DIM)
    q = torch.randn(
        batch * ROWS, group * kv_heads, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    k = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
    return q, k, v, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices


def _reference(q, k, v, k_cache, v_cache, kv_indptr, kv_indices, causal, window):
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    group = q.shape[1] // k.shape[1]
    for b in range(kv_indptr.numel() - 1):
        begin, end = int(kv_indptr[b]), int(kv_indptr[b + 1])
        prefix = end - begin
        slots = kv_indices[begin:end]
        rows = slice(b * ROWS, (b + 1) * ROWS)
        keys = torch.cat([k_cache[slots].float(), k[rows].float()])
        values = torch.cat([v_cache[slots].float(), v[rows].float()])
        keys = keys.repeat_interleave(group, dim=1)
        values = values.repeat_interleave(group, dim=1)
        score = torch.einsum("qhd,khd->hqk", q[rows].float(), keys) * HEAD_DIM**-0.5
        q_pos = prefix + torch.arange(ROWS, device=q.device)[:, None]
        k_pos = torch.arange(prefix + ROWS, device=q.device)[None, :]
        allowed = torch.ones_like(score[0], dtype=torch.bool)
        if causal:
            allowed &= k_pos <= q_pos
        if window > 0:
            allowed &= q_pos <= k_pos + window
        score = score.masked_fill(~allowed, float("-inf"))
        out[rows] = torch.einsum("hqk,khd->qhd", score.softmax(-1), values)
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and ea._use_dflash_block_splitkv,
    "DFlash split-KV runs on gfx95 with SGLANG_ROCM_MUSE_DFLASH_SPLITKV on",
)
class TestDFlashBlockSplitKV(CustomTestCase):
    def test_masks_match_reference(self):
        # (KV heads, Q heads per KV head, cache dtype, causal, window, bf16_dot, split-KV).
        fp8 = torch.float8_e4m3fn
        cases = [
            # A causal draft with bf16_dot: Qwen4 DFlash2 at TP1 with its window, a short
            # window and none, over an FP8 cache, and its shapes at TP2, TP4 and TP8.
            (2, 8, torch.bfloat16, True, 2047, True, True),
            (2, 8, torch.bfloat16, True, 16, True, True),
            (2, 8, torch.bfloat16, True, -1, True, True),
            (2, 8, fp8, True, 16, True, True),
            (1, 8, fp8, True, 2047, True, True),
            (1, 4, torch.bfloat16, True, 16, True, True),
            (1, 2, torch.bfloat16, True, 2047, True, True),
            # The non-causal FP8 draft path, with and without bf16_dot.
            (2, 8, fp8, False, 16, True, True),
            (1, 8, fp8, False, 2047, False, True),
            # Blocks that keep the generic kernel: a target's causal extend (no bf16_dot)
            # over a BF16 and an FP8 cache, and a non-causal FP8 block with 4 Q heads per
            # KV head.
            (2, 8, torch.bfloat16, True, -1, False, False),
            (2, 8, fp8, True, 16, False, False),
            (1, 4, fp8, False, 16, True, False),
        ]
        torch.manual_seed(0)
        for (
            kv_heads,
            group,
            cache_dtype,
            causal,
            window,
            bf16_dot,
            split_kv,
        ), prefix_lens in itertools.product(cases, BATCHES):
            with self.subTest(
                kv_heads=kv_heads,
                group=group,
                cache=cache_dtype,
                causal=causal,
                window=window,
                bf16_dot=bf16_dot,
                requests=len(prefix_lens),
            ):
                q, k, v, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices = _problem(
                    prefix_lens, kv_heads, group, cache_dtype, "cuda"
                )
                out = torch.empty_like(q)
                with mock.patch.object(
                    ea, "dflash_block_splitkv", wraps=dflash_block_splitkv
                ) as kernel:
                    ea.extend_attention_fwd(
                        q,
                        k,
                        v,
                        out,
                        k_cache,
                        v_cache,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        None,
                        causal,
                        None,
                        ROWS,
                        1.0,
                        1.0,
                        sliding_window_size=window,
                        bf16_dot=bf16_dot,
                    )
                self.assertEqual(kernel.call_count, int(split_kv))
                expected = _reference(
                    q, k, v, k_cache, v_cache, kv_indptr, kv_indices, causal, window
                )
                torch.testing.assert_close(
                    out.float(), expected, atol=ATOL[cache_dtype], rtol=0
                )


if __name__ == "__main__":
    unittest.main()
