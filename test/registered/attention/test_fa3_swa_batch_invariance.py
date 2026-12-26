import unittest

import torch

from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.srt.layers.attention.flashattention_backend import _keep_fa3_window
from sglang.srt.utils import cdiv, get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-large")

# Gemma-2 sliding-window layer shapes; see sgl-project/sglang#56266.
WINDOW_LEFT = 4095
SHORT_LEN = 300
NUM_HEADS, NUM_KV_HEADS = 8, 4


def _first_request_output(seq_lens, *, head_dim, page_size):
    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda").bfloat16()

    pages = [cdiv(n, page_size) for n in seq_lens]
    page_table = torch.zeros(len(seq_lens), max(pages), dtype=torch.int32)
    k_cache = torch.zeros(
        1 + sum(pages), page_size, NUM_KV_HEADS, head_dim, device="cuda"
    ).bfloat16()
    v_cache = torch.zeros_like(k_cache)
    q, first_page = [], 1
    for row, (seq_len, num_pages) in enumerate(zip(seq_lens, pages)):
        page_ids = slice(first_page, first_page + num_pages)
        page_table[row, :num_pages] = torch.arange(page_ids.start, page_ids.stop)
        q.append(rand(seq_len, NUM_HEADS, head_dim))
        for cache in (k_cache, v_cache):
            cache[page_ids].flatten(0, 1)[:seq_len] = rand(
                seq_len, NUM_KV_HEADS, head_dim
            )
        first_page = page_ids.stop

    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    cu_seqlens = torch.nn.functional.pad(lens.cumsum(0, dtype=torch.int32), (1, 0))
    out = flash_attn_with_kvcache(
        q=torch.cat(q),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=_keep_fa3_window(
            page_table.cuda(), page_size=page_size, window_left=WINDOW_LEFT
        ),
        cache_seqlens=lens,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k_new=cu_seqlens,
        max_seqlen_q=max(seq_lens),
        softmax_scale=head_dim**-0.5,
        causal=True,
        window_size=(WINDOW_LEFT, 0),
        num_splits=1,
        ver=3,
    )
    return out[:SHORT_LEN]


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@unittest.skipIf(get_device_sm() >= 100, "FA3 requires SM 80-90")
class TestFA3SlidingWindowBatchInvariance(CustomTestCase):
    def test_short_request_ignores_longer_batchmate(self):
        """A request shorter than the window must get the same bits whether or not
        a request longer than the window shares its prefill batch."""
        for head_dim in (64, 128, 256):
            for page_size in (1, 16):
                with self.subTest(head_dim=head_dim, page_size=page_size):
                    # The longer batchmate fits the window, then exceeds it by one key.
                    fits, exceeds = (
                        _first_request_output(
                            (SHORT_LEN, other_len),
                            head_dim=head_dim,
                            page_size=page_size,
                        )
                        for other_len in (WINDOW_LEFT + 1, WINDOW_LEFT + 2)
                    )
                    self.assertTrue(torch.equal(fits, exceeds))


if __name__ == "__main__":
    unittest.main()
