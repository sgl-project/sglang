# SPDX-License-Identifier: Apache-2.0
"""gfx950 BF16 linears pre-shuffled for aiter's asm GEMM (gfx950 + AITER only)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers import linear

_HIDDEN = 256


def _layer(n: int, k: int, bias: bool = False) -> SimpleNamespace:
    torch.manual_seed(0)
    weight = torch.nn.Parameter(
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5,
        requires_grad=False,
    )
    return SimpleNamespace(
        weight=weight,
        bias=torch.zeros(n, device="cuda", dtype=torch.bfloat16) if bias else None,
        quant_method=linear.UnquantizedLinearMethod(),
    )


def _assert_matches_fp32(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor):
    ref = F.linear(x.float(), w.float())
    torch.testing.assert_close(out.float(), ref, atol=3e-2, rtol=2e-2)


def _apply_counting_asm(layer, x):
    import aiter

    with patch.object(aiter, "gemm_a16w16_asm", wraps=aiter.gemm_a16w16_asm) as gemm:
        out = layer.quant_method.apply(layer, x)
    return out, gemm.call_count


def _tiny_h3():
    """A one-block MiniMax-H3 DiT on the GPU whose qkv_proj and fc1 are
    eligible for the asm GEMM, with bf16 random weights in its linears."""
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
        MiniMaxH3DiTConfig,
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.multimodal_gen.runtime.layers.attention.selector import (
        global_force_attn_backend_context_manager,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        MiniMaxH3Attention,
        MiniMaxH3DiTModel,
        MiniMaxH3MLP,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
        ensure_distributed_env_defaults,
    )

    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    arch = MiniMaxH3DiTArchConfig(
        num_layers=1,
        token_refiner_num_layers=1,
        hidden_size=_HIDDEN,
        num_attention_heads=2,
        attention_head_dim=128,
        ffn_hidden_size=512,
        latents_dim=2,
        audio_latents_dim=32,
        patch_size=(1, 1, 1),
        text_dim=8,
        timestep_input_dim=8,
        time_embed_hidden_size=_HIDDEN,
        time_embed_dim=6,
        adaln_out_features=18 * _HIDDEN,
        final_adaln_out_features=2 * _HIDDEN,
    )
    with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
        model = MiniMaxH3DiTModel(MiniMaxH3DiTConfig(arch_config=arch), {}).eval()
    model = model.to("cuda")
    attentions = [m for m in model.modules() if isinstance(m, MiniMaxH3Attention)]
    mlps = [m for m in model.modules() if isinstance(m, MiniMaxH3MLP)]
    torch.manual_seed(0)
    for layer in [l for a in attentions for l in (a.qkv_proj, a.out_proj)] + [
        l for m in mlps for l in (m.fc1, m.fc2)
    ]:
        n, k = layer.weight.shape
        layer.weight.data = (
            torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
        )
    return model, attentions, mlps


class _PreshuffleEnabled(unittest.TestCase):
    def setUp(self):
        super().setUp()
        patcher = patch.object(
            linear.envs, "SGLANG_DIFFUSION_AITER_PRESHUFFLED_GEMM", True
        )
        patcher.start()
        self.addCleanup(patcher.stop)


@unittest.skipUnless(
    linear.USE_AITER_GFX95, "needs a gfx950 GPU with SGLANG_USE_AITER=1"
)
class TestGfx950PreshuffledLinear(_PreshuffleEnabled):
    def test_preshuffled_weight_runs_the_asm_gemm_and_matches_fp32(self):
        layer = _layer(n=768, k=512)
        plain = layer.weight.detach().clone()
        self.assertTrue(linear.preshuffle_linear_for_aiter_gemm(layer))
        self.assertTrue(layer.weight.aiter_preshuffled)
        x = torch.randn(2, 300, 512, device="cuda", dtype=torch.bfloat16)
        out, calls = _apply_counting_asm(layer, x)
        self.assertEqual(calls, 1)
        self.assertEqual(out.shape, (2, 300, 768))
        _assert_matches_fp32(out, x, plain)

    def test_column_slice_input_matches_fp32(self):
        layer = _layer(n=256, k=256)
        plain = layer.weight.detach().clone()
        linear.preshuffle_linear_for_aiter_gemm(layer)
        wide = torch.randn(300, 768, device="cuda", dtype=torch.bfloat16)
        x = wide[:, 256:512]
        out, calls = _apply_counting_asm(layer, x)
        self.assertEqual(calls, 1)
        _assert_matches_fp32(out, x, plain)

    def test_ineligible_layers_keep_the_default_gemm(self):
        cases = {
            "n not a multiple of 256": _layer(n=320, k=512),
            "k not a multiple of 64": _layer(n=256, k=96),
            "bias": _layer(n=256, k=512, bias=True),
        }
        for name, layer in cases.items():
            with self.subTest(name):
                plain = layer.weight.detach().clone()
                self.assertFalse(linear.preshuffle_linear_for_aiter_gemm(layer))
                self.assertFalse(getattr(layer.weight, "aiter_preshuffled", False))
                torch.testing.assert_close(layer.weight.data, plain, atol=0, rtol=0)
                x = torch.randn(64, plain.shape[1], device="cuda", dtype=torch.bfloat16)
                _, calls = _apply_counting_asm(layer, x)
                self.assertEqual(calls, 0)

    def test_env_off_keeps_the_default_gemm(self):
        layer = _layer(n=256, k=512)
        with patch.object(
            linear.envs, "SGLANG_DIFFUSION_AITER_PRESHUFFLED_GEMM", False
        ):
            self.assertFalse(linear.preshuffle_linear_for_aiter_gemm(layer))
        self.assertFalse(getattr(layer.weight, "aiter_preshuffled", False))

    def test_restore_gives_back_the_plain_weight_and_the_default_gemm(self):
        layer = _layer(n=768, k=512)
        plain = layer.weight.detach().clone()
        linear.preshuffle_linear_for_aiter_gemm(layer)
        module = torch.nn.Module()
        module.weight = layer.weight
        linear.restore_plain_linear_weights(module)
        self.assertFalse(layer.weight.aiter_preshuffled)
        torch.testing.assert_close(layer.weight.data, plain, atol=0, rtol=0)
        x = torch.randn(300, 512, device="cuda", dtype=torch.bfloat16)
        out, calls = _apply_counting_asm(layer, x)
        self.assertEqual(calls, 0)
        torch.testing.assert_close(out, F.linear(x, plain), atol=0, rtol=0)

    def test_restore_rejects_an_offloaded_preshuffled_weight(self):
        module = torch.nn.Module()
        module.weight = torch.nn.Parameter(
            torch.empty(1, device="cuda", dtype=torch.bfloat16), requires_grad=False
        )
        module.weight.aiter_preshuffled = True
        with self.assertRaisesRegex(
            NotImplementedError, "SGLANG_DIFFUSION_AITER_PRESHUFFLED_GEMM=0"
        ):
            linear.restore_plain_linear_weights(module)


@unittest.skipUnless(
    linear.USE_AITER_GFX95, "needs a gfx950 GPU with SGLANG_USE_AITER=1"
)
class TestMiniMaxH3PreshuffledGemm(_PreshuffleEnabled):
    def test_post_load_weights_preshuffles_only_qkv_proj_and_fc1(self):
        model, attentions, mlps = _tiny_h3()
        plain_qkv = attentions[0].qkv_proj.weight.detach().clone()

        model.post_load_weights()

        for attention in attentions:
            self.assertTrue(attention.qkv_proj.weight.aiter_preshuffled)
            self.assertFalse(
                getattr(attention.out_proj.weight, "aiter_preshuffled", False)
            )
        for mlp in mlps:
            self.assertTrue(mlp.fc1.weight.aiter_preshuffled)
            self.assertFalse(getattr(mlp.fc2.weight, "aiter_preshuffled", False))
        x = torch.randn(300, _HIDDEN, device="cuda", dtype=torch.bfloat16)
        out, _ = attentions[0].qkv_proj(x)
        _assert_matches_fp32(out, x, plain_qkv)

    def test_weight_update_of_a_preshuffled_dit_matches_the_plain_dit(self):
        from sglang.multimodal_gen.runtime.post_training.weights_updater import (
            _load_weights_into_module,
        )

        shuffled, shuffled_attn, shuffled_mlp = _tiny_h3()
        plain, plain_attn, plain_mlp = _tiny_h3()
        shuffled.post_load_weights()
        with patch.object(
            linear.envs, "SGLANG_DIFFUSION_AITER_PRESHUFFLED_GEMM", False
        ):
            plain.post_load_weights()
        names = {id(p): n for n, p in plain.named_parameters()}
        update = [
            (names[id(layer.weight)], torch.randn_like(layer.weight) * 0.05)
            for layer in (plain_attn[0].qkv_proj, plain_mlp[0].fc1)
        ]

        _load_weights_into_module(shuffled, iter(update))
        _load_weights_into_module(plain, iter(update))

        x = torch.randn(300, _HIDDEN, device="cuda", dtype=torch.bfloat16)
        for got_layer, want_layer in (
            (shuffled_attn[0].qkv_proj, plain_attn[0].qkv_proj),
            (shuffled_mlp[0].fc1, plain_mlp[0].fc1),
        ):
            self.assertFalse(got_layer.weight.aiter_preshuffled)
            got, _ = got_layer(x)
            want, _ = want_layer(x)
            torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_lora_conversion_restores_plain_weights_before_wrapping(self):
        from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
            LoRAPipeline,
        )

        model, attentions, mlps = _tiny_h3()
        plain_qkv = attentions[0].qkv_proj.weight.detach().clone()
        model.post_load_weights()

        class _Pipeline(LoRAPipeline):
            def create_pipeline_stages(self, server_args):
                pass

        pipeline = object.__new__(_Pipeline)
        pipeline.modules = {"transformer": model}
        pipeline.lora_initialized = False
        pipeline.lora_layers = {}
        seen = []

        def wrap(module, *args, **kwargs):
            seen.extend(
                getattr(layer.weight, "aiter_preshuffled", False)
                for layer in (attentions[0].qkv_proj, mlps[0].fc1)
            )
            return 0

        with (
            patch.object(
                LoRAPipeline, "_reject_lora_on_packed_weights", lambda self: None
            ),
            patch.object(LoRAPipeline, "convert_module_lora_layers", wrap),
        ):
            pipeline.convert_to_lora_layers()

        self.assertEqual(seen, [False, False])
        torch.testing.assert_close(
            attentions[0].qkv_proj.weight.data, plain_qkv, atol=0, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
