"""AITER paged decode must give a request the same bits whatever else is in the batch.

The AITER backend's non-MLA decode on gfx950 (``paged_attention_ragged``) splits
each request's KV into fixed 256-token partitions, and the backend picks the
number of partitions from the batch's longest request; both a request alone and
the same request next to longer batchmates must give the same output.
"""

import random
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

_RUNNABLE = is_gfx95_supported()
if _RUNNABLE:
    from aiter import paged_attention_ragged

    from sglang.srt.layers.attention.aiter_backend import (
        _AITER_PARTITION_SIZE_ROCM,
        AiterAttnBackend,
    )

NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 32, 8, 128
# Long enough for every partition-count bucket the backend has (16, 128, all).
MAX_CONTEXT = 131072
# Target lengths cover one partial partition, partition edges and many partitions.
TARGET_LENS = (1, 255, 256, 257, 4000, 12000, 40000)
# Batchmate lengths per batch size. The 5,000-token mate raises targets up to 4,000
# tokens from 16 partitions to 128; the batch of 8 raises every target up to 12,000
# to the full count (40,000 takes it alone); the 33-row batch draws at random.
MATE_LENS = {2: (5000,), 8: (17, 300, 4097, 9000, 32769, 40000, 70000), 33: None}


def _production_partitions(max_seq_len):
    """The partition count AiterAttnBackend's decode launches a batch with."""
    backend = SimpleNamespace(
        use_mla=False,
        use_triton_unified_attention=False,
        kv_cache_is_vectorized_5d=False,
        max_kv_len=MAX_CONTEXT,
        max_num_partitions=-(-MAX_CONTEXT // _AITER_PARTITION_SIZE_ROCM),
    )
    backend._uses_paged_ragged_decode = lambda: (
        AiterAttnBackend._uses_paged_ragged_decode(backend)
    )
    backend._decode_partition_buckets = (
        AiterAttnBackend._build_decode_partition_buckets(backend)
    )
    return AiterAttnBackend._partitions_for_max_seq_len(backend, max_seq_len)


@unittest.skipUnless(_RUNNABLE, "needs gfx950")
class TestAiterDecodeBatchInvariance(CustomTestCase):
    def _decode(self, q, k_cache, v_cache, seq_lens, kv_cache_dtype, scale):
        """Decode one token per request; request i's KV is a contiguous slot range."""
        device = q.device
        bs = len(seq_lens)
        kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
        kv_indptr[1:] = torch.cumsum(
            torch.tensor(seq_lens, dtype=torch.int32, device=device), 0
        )
        kv_indices = torch.arange(sum(seq_lens), dtype=torch.int32, device=device)
        num_partitions = _production_partitions(max(seq_lens))
        # Sized as in AiterAttnBackend: fp32 partial outputs plus two fp32 stats.
        workspace = torch.empty(
            bs * NUM_HEADS * num_partitions * HEAD_DIM * 4
            + 2 * bs * NUM_HEADS * num_partitions * 4,
            dtype=torch.uint8,
            device=device,
        )
        out = torch.empty(bs, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
        one = torch.tensor([1.0], dtype=torch.float32, device=device)
        paged_attention_ragged(
            out,
            workspace,
            q,
            k_cache.view(-1, 1, NUM_KV_HEADS, HEAD_DIM),
            v_cache.view(-1, 1, NUM_KV_HEADS, HEAD_DIM),
            scale,
            kv_indptr,
            kv_indices,
            torch.ones(bs, dtype=torch.int32, device=device),
            1,
            num_partitions,
            None,
            kv_cache_dtype,
            "NHD",
            0.0,
            one,
            one,
            None,
            _AITER_PARTITION_SIZE_ROCM,
        )
        return out

    def _check(self, kv_cache_dtype, cache_dtype):
        device = "cuda"
        rng = random.Random(0)
        torch.manual_seed(0)
        scale = HEAD_DIM**-0.5

        def request(n):
            k = torch.randn(n, NUM_KV_HEADS, HEAD_DIM, device=device).to(cache_dtype)
            v = torch.randn(n, NUM_KV_HEADS, HEAD_DIM, device=device).to(cache_dtype)
            q = torch.randn(NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
            return q, k, v

        for target_len in TARGET_LENS:
            target = request(target_len)
            alone = self._decode(
                target[0][None],
                target[1],
                target[2],
                [target_len],
                kv_cache_dtype,
                scale,
            )[0]
            for bs, mate_lens in MATE_LENS.items():
                if mate_lens is None:
                    mate_lens = [rng.randrange(1, MAX_CONTEXT) for _ in range(bs - 1)]
                mates = [request(n) for n in mate_lens]
                pos = rng.randrange(bs)
                reqs = mates[:pos] + [target] + mates[pos:]
                out = self._decode(
                    torch.stack([r[0] for r in reqs]),
                    torch.cat([r[1] for r in reqs]),
                    torch.cat([r[2] for r in reqs]),
                    [r[1].shape[0] for r in reqs],
                    kv_cache_dtype,
                    scale,
                )
                self.assertTrue(
                    torch.equal(out[pos], alone),
                    f"{kv_cache_dtype}: a {target_len}-token request decoded at position "
                    f"{pos} of {bs} differs from the same request alone",
                )

    def test_bf16_kv_cache(self):
        self._check("auto", torch.bfloat16)

    def test_fp8_kv_cache(self):
        self._check("fp8_e4m3", torch.float8_e4m3fn)


if __name__ == "__main__":
    unittest.main()
