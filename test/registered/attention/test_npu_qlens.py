import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


class TestQlensPagedPrefill(CustomTestCase):
    def test_prefix_and_block_size(self):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.hardware_backend.npu.attention import ascend_backend
        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.utils.common import temp_set_env

        with (
            get_context().override_server_args(device="npu") as args,
            get_parallel().override(attn_dcp_rank=0),
            temp_set_env(ASCEND_USE_FIA=0, ASCEND_USE_FA=0),
        ):
            for page in (128, 16, 32, 64, 256):
                runner = SimpleNamespace(
                    server_args=args,
                    device="npu:0",
                    dtype=torch.bfloat16,
                    kv_cache_dtype=torch.bfloat16,
                    page_size=page,
                    is_draft_worker=False,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    use_mla_backend=False,
                    is_hybrid_swa=False,
                    model_config=SimpleNamespace(
                        dtype=torch.bfloat16,
                        attention_arch=AttentionArch.MHA,
                        hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
                    ),
                    kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(
                            1024, device="npu:0", dtype=torch.int32
                        ).view(2, 512),
                        row_width=512,
                    ),
                    token_to_kv_pool=SimpleNamespace(),
                )
                backend = ascend_backend.AscendAttnBackend(runner)
                cases = [(0, 128), (129, 128)]
                if page == 128:
                    cases.extend([(127, 128), (128, 128), (129, 64), (256, 64)])
                for prefix, dim in cases:
                    with self.subTest(page=page, prefix=prefix, dim=dim):
                        self._check(backend, prefix, dim)
                if page == 128:
                    for prefix in (128, 129):
                        with self.subTest(page=page, prefix=prefix, chunk=True):
                            self._check(backend, prefix, 128, chunk=True)
                    with self.subTest(page=page, prefix=129, padding=3):
                        self._check(backend, 129, 128, padding=3)

    def _check(self, backend, prefix, dim, chunk=False, padding=0):
        from sglang.srt.hardware_backend.npu.attention import ascend_backend
        from sglang.srt.layers.radix_attention import AttentionType
        from sglang.srt.model_executor.forward_mode import ForwardMode

        # A chunked prompt, or a fresh prompt mixed with a decode row.
        page = backend.page_size
        mixed = prefix > 0 and not chunk
        sizes = [16, 1] if mixed else [16]
        prefixes = [0, prefix] if mixed else [prefix]
        lengths = torch.tensor(sizes) + torch.tensor(prefixes)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.MIXED if mixed else ForwardMode.EXTEND,
            seq_lens=lengths.npu(),
            seq_lens_cpu=lengths,
            req_pool_indices=torch.arange(len(sizes), device="npu:0"),
            extend_seq_lens=torch.tensor(sizes, device="npu:0"),
            extend_seq_lens_cpu=sizes,
            extend_prefix_lens=torch.tensor(prefixes, device="npu:0"),
            extend_prefix_lens_cpu=prefixes,
            global_num_token_non_padded_cpu=sum(sizes),
            encoder_lens=None,
            spec_info=None,
            attn_cp_metadata=None,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=4,
            tp_k_head_num=2,
            tp_v_head_num=2,
            qk_head_dim=dim,
            v_head_dim=dim,
            scaling=dim**-0.5,
            sliding_window_size=-1,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            logit_cap=0,
            logit_capping_method="tanh",
        )
        # Zero logits give a uniform mean. Opposite signs distinguish the rows.
        q = torch.zeros(
            sum(sizes) + padding, 4, dim, dtype=torch.bfloat16, device="npu:0"
        )
        k = q.new_zeros(1024 // page, page, 2, dim)
        pos = torch.arange(512, device=q.device, dtype=q.dtype)
        v = torch.cat([pos, -pos])[:, None, None].expand(-1, 2, dim).reshape_as(k)
        backend.token_to_kv_pool.get_key_buffer = lambda _: k
        backend.token_to_kv_pool.get_value_buffer = lambda _: v.contiguous()
        backend.init_forward_metadata(batch)
        with (
            patch.object(
                ascend_backend,
                "flash_attention_qlens",
                wraps=ascend_backend.flash_attention_qlens,
            ) as qlens,
            patch.object(
                ascend_backend,
                "fused_infer_attention_score",
                wraps=ascend_backend.fused_infer_attention_score,
            ) as fia,
        ):
            output = backend.forward(q, None, None, layer, batch, save_kv_cache=False)
            aligned = page == 128 and prefix % 128 == 0
            self.assertEqual(qlens.call_count, int(aligned))
            self.assertEqual(fia.call_count, int(not aligned and dim == 128))
            if fia.called:
                self.assertEqual(fia.call_args.kwargs["input_layout"], "TND")

        expected = (torch.arange(16).float() + prefixes[0]) / 2
        if mixed:
            expected = torch.cat([expected, torch.tensor([-prefix / 2])])
        if padding:
            expected = torch.cat([expected, torch.zeros(padding)])
        torch.testing.assert_close(
            output.cpu().float(), expected[:, None].expand(-1, 4 * dim), rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()
