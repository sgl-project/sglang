"""trtllm-gen context attention with a caller-held multi-CTAs KV counter.

TRTLLMHAAttnBackend passes its persistent counter buffer to every prefill call
instead of letting FlashInfer allocate and zero one per layer. That is only
sound if the kernels leave the counters zeroed, so one zero-fill at allocation
serves every later call, and if the output does not depend on where they live.
"""

import math
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# trtllm-gen kernels are sm100-only.
register_cuda_ci(est_time=20, stage="base-b", runner_config="4-gpu-b200")

DEVICE = "cuda"
PAGE_SIZE = 64
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
# A few short query chunks over long KV, so the kernel splits KV across CTAs.
Q_LENS = (3, 17, 1, 64)
KV_LENS = (8192, 4096, 12000, 6000)


def _build_inputs(seed=7):
    torch.manual_seed(seed)
    dtype = torch.bfloat16
    pages_per_req = [math.ceil(n / PAGE_SIZE) for n in KV_LENS]
    max_pages = max(pages_per_req)
    num_pages = sum(pages_per_req) + 1
    k_cache = torch.randn(
        num_pages, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=dtype, device=DEVICE
    )
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.zeros(len(KV_LENS), max_pages, dtype=torch.int32)
    start = 1
    for req, n in enumerate(pages_per_req):
        block_tables[req, :n] = torch.arange(start, start + n, dtype=torch.int32)
        start += n
    q = torch.randn(sum(Q_LENS), NUM_Q_HEADS, HEAD_DIM, dtype=dtype, device=DEVICE)
    cu_q = torch.tensor([0, *Q_LENS], device=DEVICE).cumsum(0).to(torch.int32)
    cu_kv = torch.tensor([0, *KV_LENS], device=DEVICE).cumsum(0).to(torch.int32)
    return dict(
        query=q,
        kv_cache=(k_cache, v_cache),
        workspace_buffer=torch.zeros(
            256 * 1024 * 1024, dtype=torch.uint8, device=DEVICE
        ),
        block_tables=block_tables.to(DEVICE),
        seq_lens=torch.tensor(KV_LENS, dtype=torch.int32, device=DEVICE),
        max_q_len=max(Q_LENS),
        max_kv_len=max(KV_LENS),
        bmm1_scale=1.0 / math.sqrt(HEAD_DIM),
        bmm2_scale=1.0,
        batch_size=len(Q_LENS),
        cum_seq_lens_q=cu_q,
        cum_seq_lens_kv=cu_kv,
        window_left=-1,
        out_dtype=torch.bfloat16,
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestTrtllmMhaPrefillKvCounter(CustomTestCase):
    def test_persistent_counter_matches_flashinfer_owned_one(self):
        import flashinfer

        from sglang.srt.layers.attention.trtllm_mla_backend import (
            make_persistent_multi_ctas_kv_counter_buffer,
        )

        kwargs = _build_inputs()
        context = flashinfer.prefill.trtllm_batch_context_with_kv_cache
        reference = context(**kwargs, multi_ctas_kv_counter_buffer=None)

        counter = make_persistent_multi_ctas_kv_counter_buffer(
            torch.device(DEVICE), num_q_heads=NUM_Q_HEADS, max_batch_size=len(Q_LENS)
        )
        for _ in range(3):
            out = context(**kwargs, multi_ctas_kv_counter_buffer=counter)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, reference))
            self.assertEqual(int(counter.count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
