import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=5, suite="nightly-test-1-npu-a3", nightly=True)

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()

if HAS_NPU:
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.hardware_backend.npu.attention import ascend_backend
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


@unittest.skipUnless(HAS_NPU, "requires an Ascend NPU")
class TestNPUEncoderDecoderDecode(CustomTestCase):
    def test_self_and_cross_attention_on_noncontiguous_pages(self):
        page_size = 128
        row_page_count = 16
        request_row_count = 3
        pool_page_count = row_page_count * request_row_count
        head_count = 20
        head_width = 64
        batch_size = 2
        dtype = torch.float16
        device = "npu"
        generator = torch.Generator().manual_seed(23)
        page_ids_cpu = (
            torch.randperm(pool_page_count, generator=generator).view(
                request_row_count, row_page_count, 1
            )
            + 1
        )
        request_slots_cpu = (
            page_ids_cpu * page_size + torch.arange(page_size)
        ).flatten(1)
        pool = NPUMHATokenToKVPool(
            size=pool_page_count * page_size,
            page_size=page_size,
            dtype=dtype,
            head_num=head_count,
            head_dim=head_width,
            layer_num=2,
            device=device,
            enable_memory_saver=False,
        )
        key_caches_cpu = []
        value_caches_cpu = []
        cache_shape = ((pool_page_count + 1) * page_size, head_count, head_width)
        for layer_id in range(2):
            key_cache_cpu = torch.randn(cache_shape, generator=generator, dtype=dtype)
            value_cache_cpu = torch.randn(cache_shape, generator=generator, dtype=dtype)
            pool.get_key_buffer(layer_id).view(cache_shape).copy_(key_cache_cpu)
            pool.get_value_buffer(layer_id).view(cache_shape).copy_(value_cache_cpu)
            key_caches_cpu.append(key_cache_cpu.float())
            value_caches_cpu.append(value_cache_cpu.float())
        query_cpu = torch.randn(
            batch_size, head_count, head_width, generator=generator, dtype=dtype
        )
        query = query_cpu.to(device)
        layers = [
            RadixAttention(
                num_heads=head_count,
                num_kv_heads=head_count,
                head_dim=head_width,
                scaling=head_width**-0.5,
                layer_id=layer_id,
                is_cross_attention=is_cross_attention,
            )
            for layer_id, is_cross_attention in enumerate((False, True))
        ]
        model_runner = SimpleNamespace(
            device=device,
            dtype=dtype,
            is_draft_worker=False,
            page_size=page_size,
            kv_cache_dtype=dtype,
            is_hybrid_swa=False,
            use_mla_backend=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
            req_to_token_pool=SimpleNamespace(
                row_width=request_slots_cpu.size(1),
                req_to_token=request_slots_cpu.int().to(device),
            ),
            token_to_kv_pool=pool,
            model_config=SimpleNamespace(
                dtype=dtype,
                is_encoder_decoder=True,
                attention_arch=AttentionArch.MHA,
                hf_config=SimpleNamespace(
                    architectures=["WhisperForConditionalGeneration"]
                ),
            ),
            server_args=SimpleNamespace(dllm_algorithm=None),
        )
        with (
            get_parallel().override(
                dcp_enabled=False,
                attn_dcp_size=1,
                attn_dcp_rank=0,
                attn_tp_size=1,
                attn_cp_size=1,
                attn_dp_size=1,
            ),
            patch.object(
                ascend_backend,
                "get_spec",
                return_value=SimpleNamespace(speculative_num_draft_tokens=None),
            ),
        ):
            attention_backend = ascend_backend.AscendAttnBackend(model_runner)
            self.assertTrue(attention_backend.use_encoder_decoder_paged)
            with get_parallel().override(attn_dp_size=2):
                self.assertFalse(
                    ascend_backend.AscendAttnBackend(
                        model_runner
                    ).use_encoder_decoder_paged
                )
            model_runner.page_size = 64
            self.assertFalse(
                ascend_backend.AscendAttnBackend(model_runner).use_encoder_decoder_paged
            )

        fia = self.enterContext(
            patch.object(
                ascend_backend,
                "fused_infer_attention_score",
                wraps=ascend_backend.fused_infer_attention_score,
            )
        )
        for request_rows, encoder_lengths, decoder_lengths in (
            ([2, 1], [1500, 128], [5, 128]),
            ([1, 2], [129, 1500], [130, 36]),
            ([2, 0], [1500, 1499], [37, 6]),
        ):
            with self.subTest(
                encoder_lengths=encoder_lengths, decoder_lengths=decoder_lengths
            ):
                batch = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=batch_size,
                    input_ids=torch.zeros(batch_size, dtype=torch.int64, device=device),
                    req_pool_indices=torch.tensor(request_rows, device=device),
                    seq_lens=torch.tensor(decoder_lengths, device=device),
                    seq_lens_cpu=torch.tensor(decoder_lengths),
                    seq_lens_sum=sum(decoder_lengths),
                    encoder_lens=torch.tensor(encoder_lengths, device=device),
                    encoder_lens_cpu=encoder_lengths,
                    out_cache_loc=torch.zeros(
                        batch_size, dtype=torch.int64, device=device
                    ),
                )
                attention_backend.init_forward_metadata(batch)
                for layer in layers:
                    attention_output = attention_backend.forward_decode(
                        query, None, None, layer, batch, save_kv_cache=False
                    )
                    self.assertEqual(fia.call_count, 1)
                    self.assertEqual(
                        fia.call_args.kwargs["atten_mask"] is None,
                        layer.is_cross_attention,
                    )
                    fia.reset_mock()
                    expected_outputs = []
                    for batch_row, (
                        request_row,
                        encoder_length,
                        decoder_length,
                    ) in enumerate(zip(request_rows, encoder_lengths, decoder_lengths)):
                        request_slots = request_slots_cpu[request_row]
                        if layer.is_cross_attention:
                            attention_slots = request_slots[:encoder_length]
                        else:
                            attention_slots = request_slots[
                                encoder_length : encoder_length + decoder_length
                            ]
                        expected_outputs.append(
                            F.scaled_dot_product_attention(
                                query_cpu[batch_row].float().unsqueeze(1),
                                key_caches_cpu[layer.layer_id][
                                    attention_slots
                                ].transpose(0, 1),
                                value_caches_cpu[layer.layer_id][
                                    attention_slots
                                ].transpose(0, 1),
                            ).flatten()
                        )
                    torch.testing.assert_close(
                        attention_output.cpu().float(),
                        torch.stack(expected_outputs),
                        atol=0.002,
                        rtol=0.01,
                    )


if __name__ == "__main__":
    unittest.main()
