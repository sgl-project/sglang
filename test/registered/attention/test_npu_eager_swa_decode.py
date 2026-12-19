import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=30, suite="nightly-acc-test-4-npu-a5", nightly=True)


class TestEagerSwaDecode(CustomTestCase):
    def test_paged_window_boundaries(self):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.utils.common import temp_set_env

        cases = ([127, 512], [513], [511, 513, 2049])
        window = 512
        with (
            get_context().override_server_args(device="npu") as server_args,
            get_parallel().override(attn_dcp_rank=0),
            temp_set_env(ASCEND_USE_FIA=1),
        ):
            runner = SimpleNamespace(
                server_args=server_args,
                device="npu:0",
                dtype=torch.bfloat16,
                kv_cache_dtype=torch.bfloat16,
                page_size=128,
                is_draft_worker=False,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                use_mla_backend=False,
                is_hybrid_swa=True,
                sliding_window_size=window,
                model_config=SimpleNamespace(
                    dtype=torch.bfloat16,
                    attention_arch=AttentionArch.MHA,
                    hf_config=SimpleNamespace(architectures=["Step3p5ForCausalLM"]),
                    sliding_window_size=window,
                ),
                kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
                req_to_token_pool=SimpleNamespace(
                    req_to_token=None, row_width=max(map(max, cases))
                ),
                token_to_kv_pool=SimpleNamespace(full_to_swa_index_mapping=None),
            )
            backend = AscendAttnBackend(runner)
            for lengths in cases:
                with self.subTest(lengths=lengths):
                    self._check_decode(backend, lengths)

    def _check_decode(self, backend, lengths):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            ForwardMetadata,
        )

        rng = torch.Generator().manual_seed(1583)
        batch, heads, dim = len(lengths), 12, 128
        page, window = backend.page_size, backend.sliding_window_size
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
        backend.forward_metadata = ForwardMetadata(
            seq_lens=torch.tensor(lengths, dtype=torch.int32, device="npu:0"),
            seq_lens_cpu_list=lengths,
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
                        for channel, pos in enumerate((first - 1, first, length - 1)):
                            if pos >= 0:
                                v[table[i, pos // page], pos % page, channel] = 128
                kn, vn = k.to("npu:0"), v.to("npu:0")
                backend.token_to_kv_pool.get_key_buffer = lambda _: kn
                backend.token_to_kv_pool.get_value_buffer = lambda _: vn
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
