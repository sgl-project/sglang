"""DFLASH prefix commits into the SM100 native NVFP4 KV pool."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    NVFP4KVCacheMethod,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="4-gpu-b200")

DEVICE = "cuda"
PAGE_SIZE = 16
HEAD_NUM = 2
HEAD_DIM = 128


def _make_pool():
    method = NVFP4KVCacheMethod(
        num_layers=1, device=DEVICE, page_size=PAGE_SIZE, native_scale_layout=True
    )
    method.configure_attention_backends("trtllm_mha", "trtllm_mha")
    pool = MHATokenToKVPool(
        size=4 * PAGE_SIZE,
        page_size=PAGE_SIZE,
        dtype=torch.float4_e2m1fn_x2,
        head_num=HEAD_NUM,
        head_dim=HEAD_DIM,
        layer_num=1,
        device=DEVICE,
        enable_memory_saver=False,
        enable_alt_stream=False,
        quant_method=method,
    )
    for buf in (
        pool.k_buffer[0],
        pool.v_buffer[0],
        pool.native_k_scale_buffer[0],
        pool.native_v_scale_buffer[0],
    ):
        buf.view(torch.uint8).zero_()
    return pool


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "native NVFP4 KV requires SM100",
)
class TestPrefixValidNVFP4Pool(CustomTestCase):
    def test_prefix_commit_matches_a_write_of_the_accepted_rows(self):
        """A prefix commit must store packed FP4 rows and native block scales for
        the accepted rows only, exactly as a plain write of those rows would,
        even when DFLASH passes the layer's checkpoint scales."""
        torch.manual_seed(0)
        committed, reference = _make_pool(), _make_pool()
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor(
            [[17, 18, 19, 20], [33, 34, 35, 36], [49, 50, 51, 52]], device=DEVICE
        )
        lengths = torch.tensor([2, 0, 4], dtype=torch.int32, device=DEVICE)
        k = torch.randn(loc.numel(), HEAD_NUM, HEAD_DIM, device=DEVICE).bfloat16()
        v = torch.randn_like(k)

        checkpoint_scale = torch.tensor([6.0], device=DEVICE)
        committed.set_kv_buffer_prefix_valid(
            layer, loc, lengths, k, v, checkpoint_scale, checkpoint_scale
        )
        accepted = torch.arange(loc.shape[1], device=DEVICE) < lengths[:, None]
        accepted = accepted.view(-1)
        reference.set_kv_buffer(
            layer,
            KVWriteLoc(loc.view(-1)[accepted], physical=True),
            k[accepted],
            v[accepted],
        )

        # Page 0 is reserved; rejected rows are sunk into slot 0.
        for name, first_row in (
            ("k_buffer", PAGE_SIZE),
            ("v_buffer", PAGE_SIZE),
            ("native_k_scale_buffer", 1),
            ("native_v_scale_buffer", 1),
        ):
            with self.subTest(buffer=name):
                got = getattr(committed, name)[0].view(torch.uint8)[first_row:]
                want = getattr(reference, name)[0].view(torch.uint8)[first_row:]
                self.assertTrue(want.any())
                self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
