"""DeepseekV2AttentionMLA on intel_amx: a cached prefix per head and latent."""

import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt.runtime_context import get_exec, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="extra-test-cpu-intel")

HEADS, NOPE, ROPE, V, LORA, HIDDEN = 8, 128, 64, 128, 512, 1024


class TestDeepseekMLAIntelAMX(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", attention_backend="intel_amx"),
            role="test",
        )

    def _build_attention(self, kv_lora_rank=LORA):
        from sglang.srt.model_loader.loader import DefaultModelLoader
        from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
            DeepseekV2WeightLoaderMixin,
        )
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

        config = NS(
            rms_norm_eps=1e-6,
            qk_nope_head_dim=NOPE,
            qk_rope_head_dim=ROPE,
            v_head_dim=V,
            q_lora_rank=None,
            kv_lora_rank=kv_lora_rank,
        )
        # DeepSeek-V2-Lite's rope scaling
        rope_scaling = {
            "rope_type": "deepseek_yarn",
            "factor": 40,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
        }
        torch.set_default_dtype(torch.bfloat16)
        self.addCleanup(torch.set_default_dtype, torch.float32)
        attn = DeepseekV2AttentionMLA(
            config=config,
            hidden_size=HIDDEN,
            num_heads=HEADS,
            qk_nope_head_dim=NOPE,
            qk_rope_head_dim=ROPE,
            v_head_dim=V,
            q_lora_rank=None,
            kv_lora_rank=kv_lora_rank,
            rope_scaling=rope_scaling,
            layer_id=0,
            max_position_embeddings=163840,
            quant_config=None,
        )
        torch.set_default_dtype(torch.float32)
        with torch.no_grad():
            for name, param in attn.named_parameters():
                noise = torch.randn(param.shape)
                param.copy_(
                    1 + 0.1 * noise
                    if "norm" in name
                    else noise / param.shape[-1] ** 0.5
                )
        # In the model loader's order: w_kc and w_vc from the unpacked kv_b_proj,
        # then the AMX packing.
        loader = NS(
            model=NS(layers=[NS(self_attn=attn)], start_layer=0, end_layer=1),
            config=NS(num_hidden_layers=1, architectures=["DeepseekV2ForCausalLM"]),
            quant_config=None,
        )
        DeepseekV2WeightLoaderMixin.post_load_weights(loader)
        DefaultModelLoader.postprocess_weights(
            model=attn, target_device=torch.device("cpu")
        )
        self.assertTrue(attn.kv_b_proj.use_intel_amx_backend)
        return attn

    def test_choice_of_form(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common import attention_backend_handler
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
            AttnForwardMethod,
        )

        per_head, latent = AttnForwardMethod.MHA, AttnForwardMethod.MLA

        def form(attn, prefix_len=528, mode=ForwardMode.EXTEND):
            batch = NS(
                forward_mode=mode,
                extend_prefix_lens_cpu=[prefix_len],
                extend_seq_lens_cpu=[32],
            )
            return attention_backend_handler.handle_attention_intel_amx(attn, batch)

        attn = self._build_attention()
        # 32 new tokens on 528 cached keys: 32 * 528 pairs with those and
        # 32 * 33 / 2 = 528 among the new ones, exactly 33 per cached key.
        self.assertEqual(
            form(attn), per_head, "33 pairs per key, with mla_extend_attention_cpu"
        )
        self.assertEqual(form(attn, prefix_len=529), latent, "under 33 pairs per key")

        # The same batch stays latent in each of these cases.
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            self.assertEqual(form(attn, mode=mode), latent, mode.name)
        with mock.patch.object(
            attention_backend_handler,
            "_has_mla_extend_attention_cpu",
            return_value=False,
        ):
            self.assertEqual(form(attn), latent, "without mla_extend_attention_cpu")
        equal_widths = self._build_attention(kv_lora_rank=NOPE)
        self.assertEqual(form(equal_widths), latent, "kv_lora_rank == qk_nope_head_dim")
        with mock.patch.object(attn.kv_b_proj, "use_intel_amx_backend", False):
            self.assertEqual(form(attn), latent, "kv_b_proj not AMX-packed")
        attn.kv_b_proj.half()
        self.assertEqual(form(attn), latent, "kv_b_proj not bf16")

        # Without a prefix even weights that the kernel cannot read go per head.
        self.assertEqual(form(attn, prefix_len=0), per_head, "no cached prefix")

    def test_cached_prefix_per_head_matches_latent(self):
        from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.utils.common import BumpAllocator

        torch.manual_seed(0)
        attn = self._build_attention()
        prefix_lens, extend_lens = [200, 77], [40, 100]
        seq_lens = [p + t for p, t in zip(prefix_lens, extend_lens)]
        pool = MLATokenToKVPool(
            size=sum(seq_lens) + 64,
            page_size=1,
            dtype=torch.bfloat16,
            kv_lora_rank=LORA,
            qk_rope_head_dim=ROPE,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        # Requests in shuffled pool rows, tokens in shuffled slots; slot 0 is padding.
        req_pool_indices = torch.tensor([3, 0])
        req_to_token = torch.zeros((4, max(seq_lens)), dtype=torch.int32)
        slots = (torch.randperm(sum(seq_lens) + 63)[: sum(seq_lens)] + 1).int()
        for row, chunk in zip(req_pool_indices, slots.split(seq_lens)):
            req_to_token[row, : len(chunk)] = chunk
        backend = IntelAMXAttnBackend(
            NS(
                device="cpu",
                req_to_token_pool=NS(
                    req_to_token=req_to_token, row_width=max(seq_lens)
                ),
                token_to_kv_pool=pool,
                runner_ids=None,
                use_mla_backend=True,
                model_config=NS(num_attention_heads=HEADS),
            )
        )
        hidden = [torch.randn(n, HIDDEN, dtype=torch.bfloat16) for n in seq_lens]

        def forward(starts, ends):
            extend = torch.tensor(
                [e - s for s, e in zip(starts, ends)], dtype=torch.int32
            )
            start_loc = torch.cumsum(extend, dim=0, dtype=torch.int32) - extend
            forward_batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=2,
                input_ids=torch.zeros(int(extend.sum()), dtype=torch.long),
                req_pool_indices=req_pool_indices,
                seq_lens=torch.tensor(ends),
                seq_lens_cpu=torch.tensor(ends),
                seq_lens_sum=sum(ends),
                out_cache_loc=torch.cat(
                    [
                        req_to_token[r, s:e]
                        for r, s, e in zip(req_pool_indices, starts, ends)
                    ]
                ).long(),
                extend_prefix_lens=torch.tensor(starts, dtype=torch.int32),
                extend_prefix_lens_cpu=starts,
                extend_seq_lens=extend,
                extend_seq_lens_cpu=extend.tolist(),
                extend_start_loc=start_loc,
                positions=torch.cat(
                    [torch.arange(start=s, end=e) for s, e in zip(starts, ends)]
                ),
            )
            backend.init_forward_metadata(forward_batch)
            with forward_context(ForwardContext(attn_backend=backend)), torch.no_grad():
                return attn(
                    positions=forward_batch.positions,
                    hidden_states=torch.cat(
                        [h[s:e] for h, s, e in zip(hidden, starts, ends)]
                    ),
                    forward_batch=forward_batch,
                    zero_allocator=BumpAllocator(
                        buffer_size=256, dtype=torch.float32, device="cpu"
                    ),
                )

        forward(starts=[0, 0], ends=prefix_lens)
        prefix_cache = pool.kv_buffer[0].clone()
        with mock.patch.object(
            backend, "mla_extend_attention_fwd", wraps=backend.mla_extend_attention_fwd
        ) as kernel:
            per_head = forward(starts=prefix_lens, ends=seq_lens)
            kernel.assert_called_once()
            pool.kv_buffer[0].copy_(prefix_cache)
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                latent = forward(starts=prefix_lens, ends=seq_lens)
            kernel.assert_called_once()
        # Two bf16 roundings apart; each is 4.7e-3 (relative norm) from fp32.
        torch.testing.assert_close(per_head, latent, atol=2**-6, rtol=2**-6)


if __name__ == "__main__":
    unittest.main()
