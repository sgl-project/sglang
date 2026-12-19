"""Split budget of an eager Triton MLA decode.

On SM100 the MLA cap raises max_kv_splits to 256 so a single request can spread over
every SM, and the eager attn_logits scratch used to be sized for that many splits per
row: (bs, 16 heads, 256, 512) fp32 is 8 MiB per request, so FlashInfer autotune's
dummy decode at bs=4096 asked for 32 GiB at startup and OOMed. The eager budget now
shrinks with the batch, bounded by what the split heuristic's occupancy term can ask
for, so that term (the only one that matters for an even batch) is unchanged.
"""

import unittest

import torch

from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
from sglang.srt.layers.attention.triton_backend import (
    TritonAttnBackend,
    _mla_decode_kv_splits_cap,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

# DeepSeek-V2-Lite at tp 1 on a B200: 16 query heads over one latent KV head,
# 148 SMs, a 163840-token context; the configured split count is the default 8.
_SM_COUNT = 148
_MAX_KV_LEN = 163840
_CONFIGURED = 8


def _backend(configured=_CONFIGURED, use_mla=True, num_head=16, num_kv_head=1):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.use_mla = use_mla
    backend.static_kv_splits = False
    backend.split_tile_size = None
    backend.device_core_count = _SM_COUNT
    backend.num_head = num_head
    backend.num_kv_head = num_kv_head
    backend.max_kv_len = _MAX_KV_LEN
    backend.max_kv_splits = (
        _mla_decode_kv_splits_cap(configured, _SM_COUNT, _MAX_KV_LEN)
        if use_mla
        else configured
    )
    backend.eager_min_kv_splits = min(backend.max_kv_splits, configured)
    return backend


class TestTritonMlaEagerKvSplits(CustomTestCase):
    def test_budget_shrinks_with_batch(self):
        backend = _backend()
        self.assertEqual(backend.max_kv_splits, 256)
        # A single request keeps the full MLA cap.
        self.assertEqual(backend._eager_max_kv_splits(1), 256)
        # The autotune dummy batch drops to the configured count: 1 GiB, not 32 GiB.
        self.assertEqual(backend._eager_max_kv_splits(4096), _CONFIGURED)

    def test_explicit_split_count_is_kept(self):
        # A user who asks for 256 splits gets them at any batch size.
        backend = _backend(configured=256)
        self.assertEqual(backend._eager_max_kv_splits(4096), 256)

    def test_non_mla_and_fixed_split_modes_keep_max(self):
        self.assertEqual(
            _backend(use_mla=False, num_head=32, num_kv_head=8)._eager_max_kv_splits(
                4096
            ),
            _CONFIGURED,
        )
        backend = _backend()
        backend.static_kv_splits = True
        self.assertEqual(backend._eager_max_kv_splits(4096), 256)
        backend = _backend()
        backend.split_tile_size = 256  # deterministic inference
        self.assertEqual(backend._eager_max_kv_splits(4096), 256)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU for the triton kernel")
    def test_even_batches_split_as_with_the_full_cap(self):
        backend = _backend()
        for num_seq in (1, 2, 3, 8, 37, 148, 512, 4096):
            budget = backend._eager_max_kv_splits(num_seq)
            for seq_len in (1, 64, 1000, 8192, 65536, _MAX_KV_LEN):
                seq_lens = torch.full((num_seq,), seq_len, dtype=torch.int32).cuda()
                splits = {}
                for cap in (backend.max_kv_splits, budget):
                    out = torch.empty((num_seq,), dtype=torch.int32, device="cuda")
                    get_num_kv_splits_triton[(1,)](
                        out,
                        seq_lens,
                        num_seq,
                        1,
                        backend.num_head,
                        backend.num_kv_head,
                        cap,
                        backend.device_core_count,
                        MAX_NUM_SEQ=max(256, 1 << (num_seq - 1).bit_length()),
                    )
                    splits[cap] = out
                with self.subTest(num_seq=num_seq, seq_len=seq_len):
                    torch.testing.assert_close(
                        splits[backend.max_kv_splits], splits[budget]
                    )
                    self.assertLessEqual(int(splits[budget].max()), budget)


if __name__ == "__main__":
    unittest.main()
