"""Numerical regression for A3 eager sliding-window decode with paged KV."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="nightly-test-1-npu-a3", nightly=True)


class TestEagerSwaDecode(CustomTestCase):
    def test_paged_window_boundaries(self):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        if not is_npu_arch22():
            self.skipTest("This regression targets Ascend A2/A3")

        for lengths in ([127, 512], [513], [511, 513, 2049]):
            with self.subTest(lengths=lengths):
                self._check_decode(lengths)

    def _check_decode(self, lengths):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
            AscendAttnMaskBuilder,
        )

        rng = torch.Generator().manual_seed(1583)
        batch, page, window, heads, dim = len(lengths), 128, 512, 12, 128
        width = (max(lengths) + page - 1) // page
        table = torch.randperm(batch * width, dtype=torch.int32, generator=rng)
        table = table.view(batch, width)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=dim,
            v_head_dim=dim,
            scaling=dim**-0.5,
            sliding_window_size=window,
        )
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_mla = backend.graph_mode = backend.use_quant_flash_attn = False
        backend.is_hybrid_swa = backend.use_fia = True
        backend.page_size = page
        backend.sliding_window_size = backend.configured_sliding_window_size = window
        backend.fia_mask = AscendAttnMaskBuilder.generate_mask_flag(2048).to("npu:0")
        backend.forward_metadata = SimpleNamespace(
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device="npu:0"),
            seq_lens_cpu_list=lengths,
            seq_lens_cpu_int=None,
            block_tables_swa=table.to("npu:0"),
        )

        for mode in ("boundary", "random"):
            with self.subTest(mode=mode):
                q = torch.randn(batch, heads, dim, dtype=torch.bfloat16, generator=rng)
                k = torch.randn(
                    batch * width, page, dim, dtype=torch.bfloat16, generator=rng
                )
                v = torch.randn(k.shape, dtype=k.dtype, generator=rng)
                if mode == "boundary":
                    q.zero_()
                    k.zero_()
                    v.zero_()
                    for i, length in enumerate(lengths):
                        first = max(0, length - window)
                        # Mark the excluded key, first visible key and current key.
                        for channel, pos in enumerate((first - 1, first, length - 1)):
                            if pos >= 0:
                                v[table[i, pos // page], pos % page, channel] = 128
                kn, vn = k.to("npu:0"), v.to("npu:0")
                backend.token_to_kv_pool = SimpleNamespace(
                    get_key_buffer=lambda _: kn, get_value_buffer=lambda _: vn
                )
                out = backend.forward_decode(
                    q.to("npu:0"),
                    None,
                    None,
                    layer,
                    SimpleNamespace(batch_size=batch),
                    save_kv_cache=False,
                )
                self.assertEqual(out.shape, (batch, heads * dim))
                out = out.reshape_as(q).float().cpu()
                for i, length in enumerate(lengths):
                    indices = torch.arange(max(0, length - window), length)
                    rows = table[i, indices // page].long()
                    keys = k[rows, indices % page].float()
                    values = v[rows, indices % page].float()
                    weights = (q[i].float() @ keys.T * layer.scaling).softmax(-1)
                    reference = weights @ values
                    torch.testing.assert_close(out[i], reference, atol=0.01, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
