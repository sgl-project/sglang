"""Masks and routing of the causal DFlash draft-block split-KV attention on gfx950.

With ``bf16_dot`` (set only by the gfx95 DFlash-family draft backend) ``extend_attention_fwd``
sends a causal 8-row draft block (head_dim 128, 1 or 2 KV heads, 8, 4 or 2 Q heads per KV
head, FP8 or BF16 prefix cache) to ``dflash_causal_block_gfx950``. Each row sees the prefix
through a left window anchored at its own position and only the block rows up to its own.
The cases compare that against an FP32 reference where a mask error moves the output well
past rounding: empty and short prefixes for the in-block mask, a 16-token window whose edge
falls inside and across key tiles, and the 2047-token window of a real draft. The prefixes
also cover every way a request uses the launched splits: one split that writes the output
itself, a few of them, and all. Every case runs at 1, 2, 4, 8, 16, 32 and 64 requests, which
take every launch of the kernel's table at 2 KV heads, for an FP8 and for a BF16 cache.
A second test puts very negative logits behind a key tile that is fully masked for a row.

The other blocks must keep their path: a non-causal block over an FP8 cache with 8 Q heads
per KV head stays on ``dflash_block_splitkv``, and the generic kernel keeps a target's
causal block (no ``bf16_dot``), a non-causal block over a BF16 cache, and a non-causal FP8
block with 4 Q heads per KV head.
"""

import itertools
import unittest
from unittest import mock

import torch

import sglang.kernels.ops.attention.extend_attention as ea
from sglang.kernels.ops.attention.dflash_block_splitkv import dflash_block_splitkv
from sglang.kernels.ops.attention.dflash_causal_block_gfx950 import (
    dflash_causal_block_gfx950,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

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
# The same edges at the other launches: 8 and 4 requests spread over them, 1 request past
# the window (its first tile is not 0), 2 requests with a short and a full window, 32 and 64.
BATCHES = (
    PREFIX_LENS,
    PREFIX_LENS[::2],
    PREFIX_LENS[1::4],
    [5000],
    [17, 2055],
    PREFIX_LENS * 2,
    PREFIX_LENS * 4,
)
# Max abs error against the FP32 reference over three seeds on gfx950: 5.3e-3 when the
# prefix dots run in BF16 (either cache), 2.4e-2 when the prefix Q.K runs on FP8 Q.
ATOL_BF16_DOT, ATOL_FP8_DOT = 1.5e-2, 5e-2
# Descales of an FP8 cache, so a dropped or swapped scale shows.
FP8_K_SCALE, FP8_V_SCALE = 0.75, 1.25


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


def _reference(
    q, k, v, k_cache, v_cache, kv_indptr, kv_indices, causal, window, k_scale, v_scale
):
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    group = q.shape[1] // k.shape[1]
    for b in range(kv_indptr.numel() - 1):
        begin, end = int(kv_indptr[b]), int(kv_indptr[b + 1])
        prefix = end - begin
        slots = kv_indices[begin:end]
        rows = slice(b * ROWS, (b + 1) * ROWS)
        keys = torch.cat([k_cache[slots].float() * k_scale, k[rows].float()])
        values = torch.cat([v_cache[slots].float() * v_scale, v[rows].float()])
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
    torch.cuda.is_available() and ea._use_dflash_causal_block_gfx950,
    "The causal DFlash split-KV runs on gfx950",
)
class TestDFlashCausalBlockGfx950(CustomTestCase):
    def test_masks_match_reference(self):
        # (KV heads, Q heads per KV head, cache dtype, causal, window, bf16_dot, kernel):
        # "causal" = dflash_causal_block_gfx950, "block" = dflash_block_splitkv, None = generic.
        fp8 = torch.float8_e4m3fn
        cases = [
            # A causal draft with bf16_dot: Qwen4 DFlash2 at TP1 with its window, a short
            # window and none, over an FP8 cache, and its shapes at TP2, TP4 and TP8.
            (2, 8, torch.bfloat16, True, 2047, True, "causal"),
            (2, 8, torch.bfloat16, True, 16, True, "causal"),
            (2, 8, torch.bfloat16, True, -1, True, "causal"),
            (2, 8, fp8, True, 2047, True, "causal"),
            (2, 8, fp8, True, 16, True, "causal"),
            (1, 8, fp8, True, 2047, True, "causal"),
            (1, 4, torch.bfloat16, True, 16, True, "causal"),
            (1, 2, torch.bfloat16, True, 2047, True, "causal"),
            # The non-causal FP8 draft block keeps its kernel, with and without bf16_dot.
            (2, 8, fp8, False, 16, True, "block"),
            (1, 8, fp8, False, 2047, False, "block"),
            # Blocks that keep the generic kernel: a target's causal extend (no bf16_dot)
            # over a BF16 and an FP8 cache, a non-causal block over a BF16 cache, and a
            # non-causal FP8 block with 4 Q heads per KV head.
            (2, 8, torch.bfloat16, True, -1, False, None),
            (2, 8, fp8, True, 16, False, None),
            (2, 8, torch.bfloat16, False, 16, True, None),
            (1, 4, fp8, False, 16, True, None),
        ]
        torch.manual_seed(0)
        for (
            kv_heads,
            group,
            cache_dtype,
            causal,
            window,
            bf16_dot,
            kernel,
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
                k_scale, v_scale = (
                    (FP8_K_SCALE, FP8_V_SCALE) if cache_dtype == fp8 else (1.0, 1.0)
                )
                with (
                    mock.patch.object(
                        ea,
                        "dflash_causal_block_gfx950",
                        wraps=dflash_causal_block_gfx950,
                    ) as causal_kernel,
                    mock.patch.object(
                        ea, "dflash_block_splitkv", wraps=dflash_block_splitkv
                    ) as block_kernel,
                ):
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
                        k_scale,
                        v_scale,
                        sliding_window_size=window,
                        bf16_dot=bf16_dot,
                    )
                self.assertEqual(
                    (causal_kernel.call_count, block_kernel.call_count),
                    (int(kernel == "causal"), int(kernel == "block")),
                )
                expected = _reference(
                    q,
                    k,
                    v,
                    k_cache,
                    v_cache,
                    kv_indptr,
                    kv_indices,
                    causal,
                    window,
                    k_scale,
                    v_scale,
                )
                # FP8 prefix dots: the non-causal FP8 kernel, and the generic one without
                # bf16_dot.
                fp8_dot = cache_dtype == fp8 and (kernel == "block" or not bf16_dot)
                torch.testing.assert_close(
                    out.float(),
                    expected,
                    atol=ATOL_FP8_DOT if fp8_dot else ATOL_BF16_DOT,
                    rtol=0,
                )

    def test_fully_masked_leading_tile(self):
        # (prefix, window): row 1's window starts on key 128, the edge of a 64- and of a
        # 128-key tile. Row 0 still reads the tile before it, which is fully masked for row 1.
        # All logits are near -57 and all values are 1, so every output must be 1.
        for (prefix, window), cache_dtype, prefix_lens in itertools.product(
            ((143, 16), (2174, 2047)), (torch.float8_e4m3fn, torch.bfloat16), BATCHES
        ):
            batch = len(prefix_lens)
            with self.subTest(
                prefix=prefix, window=window, cache=cache_dtype, requests=batch
            ):
                q, k, v, k_cache, v_cache, *indices = _problem(
                    [prefix] * batch, 2, 8, cache_dtype, "cuda"
                )
                q.fill_(1.0)
                for keys, values in ((k, v), (k_cache, v_cache)):
                    keys.fill_(-5.0)
                    values.fill_(1.0)
                out = dflash_causal_block_gfx950(
                    q, k, v, k_cache, v_cache, *indices, window_left=window
                ).float()
                torch.testing.assert_close(
                    out, torch.ones_like(out), atol=ATOL_BF16_DOT, rtol=0
                )


if __name__ == "__main__":
    unittest.main()
