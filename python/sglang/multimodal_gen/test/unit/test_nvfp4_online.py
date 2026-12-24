"""Online NVFP4: which linears are quantized, and the quantized GEMM itself."""

import unittest
from types import SimpleNamespace

import torch

from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization import (
    ONLINE_QUANTIZATIONS,
    get_quantization_config,
)
from sglang.multimodal_gen.runtime.layers.quantization.nvfp4_online import (
    NVFP4OnlineConfig,
    NVFP4OnlineLinearMethod,
    NVFP4PerTokenLinearMethod,
    default_exclusion_reason,
    quantize_weight_nvfp4,
    try_apply_shared_nvfp4_pair,
)

_GROUP = SimpleNamespace(world_size=1, rank_in_group=0)


def _blackwell() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 10


def _per_tensor_buildable() -> bool:
    """The per-tensor method rejects pre-Blackwell GPUs when it is built."""
    return not torch.cuda.is_available() or _blackwell()


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


class TestDefaultExclusions(unittest.TestCase):
    def test_block_linears_are_quantized(self):
        for prefix in (
            "blocks.3.to_q",  # Wan
            "blocks.3.attn2.to_out",
            "blocks.3.ffn.fc_in",
            "transformer_blocks.7.attn.to_qkv",  # FLUX / Qwen-Image
            "transformer_blocks.7.img_mlp.net.2",
            "single_transformer_blocks.2.proj_mlp",
            "layers.11.feed_forward.w13",  # Z-Image
            "noise_refiner.0.attention.to_out.0",
        ):
            with self.subTest(prefix=prefix):
                self.assertIsNone(default_exclusion_reason(prefix))

    def test_layers_outside_blocks_keep_precision(self):
        for prefix in (
            "proj_out",
            "x_embedder",
            "condition_embedder.time_modulation.linear",
            "time_text_embed.timestep_embedder.linear_1",
            "all_x_embedder.2-1",
            "norm_out.linear",
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(default_exclusion_reason(prefix), "outside blocks")

    def test_modulation_inside_blocks_keeps_precision(self):
        for prefix in (
            "transformer_blocks.0.img_mod.1",  # Qwen-Image
            "transformer_blocks.0.norm1.linear",  # FLUX.1
            "transformer_blocks.0.norm1_context.linear",
            "single_transformer_blocks.0.norm.linear",
            "layers.0.adaLN_modulation.0",  # Z-Image
            "double_blocks.0.img_mod.linear",  # HunyuanVideo
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(default_exclusion_reason(prefix), "modulation")

    def test_norm_suffixes_are_not_modulation(self):
        self.assertIsNone(default_exclusion_reason("blocks.0.norm_q_proj"))


class TestNVFP4OnlineConfig(unittest.TestCase):
    def test_registered_as_online_method(self):
        self.assertIn("nvfp4", ONLINE_QUANTIZATIONS)
        self.assertIs(get_quantization_config("nvfp4"), NVFP4OnlineConfig)

    def _method(self, config, prefix, in_features=64, out_features=32):
        layer = ReplicatedLinear(
            in_features,
            out_features,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix=prefix,
        )
        return layer.quant_method

    @unittest.skipUnless(_per_tensor_buildable(), "needs Blackwell or no GPU")
    def test_selection_and_reasons(self):
        config = NVFP4OnlineConfig(ignored_layers=["attn2"], per_token=False)
        self.assertIsInstance(
            self._method(config, "blocks.0.to_q"), NVFP4OnlineLinearMethod
        )
        self.assertIsInstance(
            self._method(config, "blocks.0.attn2.to_q"), UnquantizedLinearMethod
        )
        self.assertIsInstance(self._method(config, "proj_out"), UnquantizedLinearMethod)
        self.assertIsInstance(
            self._method(config, "blocks.0.ffn.fc_in", in_features=72),
            UnquantizedLinearMethod,
        )
        self.assertEqual(config.selected, ["blocks.0.to_q"])
        self.assertEqual(config.skipped["ignored"], ["blocks.0.attn2.to_q"])
        self.assertEqual(config.skipped["outside blocks"], ["proj_out"])

    @unittest.skipUnless(_per_tensor_buildable(), "needs Blackwell or no GPU")
    def test_default_exclusions_can_be_disabled(self):
        config = NVFP4OnlineConfig(default_exclusions=False, per_token=False)
        self.assertIsInstance(self._method(config, "proj_out"), NVFP4OnlineLinearMethod)

    def test_first_and_last_block_of_each_list_keep_precision(self):
        config = NVFP4OnlineConfig(per_token=True)
        for prefix in (
            "transformer_blocks.0.attn.to_q",
            "transformer_blocks.1.attn.to_q",
            "transformer_blocks.2.attn.to_q",
            "single_transformer_blocks.0.proj_mlp",
            "single_transformer_blocks.1.proj_mlp",
            "single_transformer_blocks.5.proj_mlp",
        ):
            self._method(config, prefix)
        kept = [prefix for prefix in config.selected if config.keeps_edge_block(prefix)]
        self.assertEqual(
            kept,
            [
                "transformer_blocks.0.attn.to_q",
                "transformer_blocks.2.attn.to_q",
                "single_transformer_blocks.0.proj_mlp",
                "single_transformer_blocks.5.proj_mlp",
            ],
        )
        self.assertFalse(
            NVFP4OnlineConfig(
                per_token=True, default_exclusions=False
            ).keeps_edge_block("transformer_blocks.0.attn.to_q")
        )

    def test_per_token_path_needs_32_aligned_widths(self):
        config = NVFP4OnlineConfig(per_token=True)
        self.assertIsInstance(
            self._method(config, "blocks.0.to_q"), NVFP4PerTokenLinearMethod
        )
        self.assertIsInstance(
            self._method(config, "blocks.0.to_k", in_features=48),
            UnquantizedLinearMethod,
        )
        self.assertEqual(
            config.skipped["width not a multiple of 32"], ["blocks.0.to_k"]
        )

    def test_weights_load_in_checkpoint_dtype(self):
        layer = MergedColumnParallelLinear(
            64,
            [32, 32],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=NVFP4OnlineConfig(per_token=True),
            prefix="blocks.0.w13",
            tp_group=_GROUP,
        )
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (64, 64))


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequantize(packed, block_scales, global_scale):
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        packed.shape[0], -1
    )
    magnitude = torch.tensor(E2M1, device=packed.device)[(codes & 7).long()]
    values = torch.where(codes >= 8, -magnitude, magnitude)
    return values * block_scales.float().repeat_interleave(16, dim=1) * global_scale


@unittest.skipUnless(_blackwell(), "NVFP4 GEMM needs compute capability 10.0+")
class TestNVFP4OnlineGemm(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_weight_round_trip_is_within_fp4_error(self):
        weight = (torch.randn(256, 512, device="cuda") * 0.02).bfloat16()
        packed, block_scales, global_scale = quantize_weight_nvfp4(weight)
        restored = _dequantize(packed, block_scales, global_scale)
        error = (restored - weight.float()).norm() / weight.float().norm()
        self.assertLess(error.item(), 0.12)

    def test_gemm_matches_fake_quant_reference(self):
        """The kernel path must equal Q(x) @ Q(W)^T up to accumulation order."""
        weight = (torch.randn(256, 512, device="cuda") * 0.02).bfloat16()
        x = torch.randn(64, 512, device="cuda").bfloat16()
        x[:, :4] *= 40  # DiT activations carry a few large channels
        layer = ReplicatedLinear(
            512,
            256,
            bias=True,
            params_dtype=torch.bfloat16,
            quant_config=NVFP4OnlineConfig(default_exclusions=False, per_token=False),
            prefix="blocks.0.proj",
        ).cuda()
        layer.weight.data.copy_(weight)
        torch.nn.init.normal_(layer.bias, std=0.1)
        layer.quant_method.process_weights_after_loading(layer)
        output, _ = layer(x)

        reference = torch.nn.functional.linear(
            _dequantize(*quantize_weight_nvfp4(x)),
            _dequantize(*quantize_weight_nvfp4(weight)),
            layer.bias.float(),
        )
        error = (output.float() - reference).norm() / reference.norm()
        self.assertLess(error.item(), 1e-2)
        self.assertEqual(layer.weight.dtype, torch.uint8)


@unittest.skipUnless(_sm100(), "per-token NVFP4 needs SM100/SM103")
class TestNVFP4PerTokenGemm(unittest.TestCase):
    def test_matches_bf16_within_fp4_error(self):
        torch.manual_seed(0)
        weight = (torch.randn(256, 512, device="cuda") * 0.02).bfloat16()
        x = torch.randn(64, 512, device="cuda").bfloat16()
        x[:, :4] *= 40
        x[:8] *= 10  # loud tokens get their own scale
        layer = ReplicatedLinear(
            512,
            256,
            bias=True,
            params_dtype=torch.bfloat16,
            quant_config=NVFP4OnlineConfig(default_exclusions=False, per_token=True),
            prefix="blocks.0.proj",
        ).cuda()
        layer.weight.data.copy_(weight)
        torch.nn.init.normal_(layer.bias, std=0.1)
        reference = torch.nn.functional.linear(
            x.float(), weight.float(), layer.bias.float()
        )
        layer.quant_method.process_weights_after_loading(layer)
        output, _ = layer(x)
        self.assertEqual(layer.weight.dtype, torch.uint8)
        error = (output.float() - reference).norm() / reference.norm()
        self.assertLess(error.item(), 0.15)


class TestSharedNVFP4Pair(unittest.TestCase):
    """Shared online NVFP4 activation quantization across sibling gate/up projections."""

    @unittest.skipUnless(_blackwell(), "requires Blackwell GPU")
    def test_shared_pair_parity_and_quant_count_both_modes(self):
        import flashinfer

        from sglang.multimodal_gen.runtime.layers.quantization import (
            modelopt_quant as mq,
        )
        from sglang.multimodal_gen.runtime.layers.quantization import (
            nvfp4_online as nvo,
        )

        modes = [False]
        if _sm100():
            modes.append(True)

        for per_token in modes:
            with self.subTest(per_token=per_token):
                torch.manual_seed(7)
                cfg = NVFP4OnlineConfig(per_token=per_token, default_exclusions=False)
                gate = ReplicatedLinear(
                    256,
                    512,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                    prefix="transformer_blocks.3.img_mlp.gate_layer",
                ).cuda()
                up = ReplicatedLinear(
                    256,
                    512,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                    prefix="transformer_blocks.3.img_mlp.proj",
                ).cuda()
                with torch.no_grad():
                    gate.weight.normal_(0, 0.02)
                    up.weight.normal_(0, 0.02)
                    gate.quant_method.process_weights_after_loading(gate)
                    up.quant_method.process_weights_after_loading(up)

                x = torch.randn(1, 64, 256, device="cuda", dtype=torch.bfloat16)
                calls = [0]
                if per_token:
                    orig_q, sf_layout, fp4_gemm = nvo._get_per_token_fp4_ops()

                    def counting_q(*args, **kwargs):
                        calls[0] += 1
                        return orig_q(*args, **kwargs)

                    orig_fi = flashinfer.nvfp4_quantize
                    flashinfer.nvfp4_quantize = counting_q
                    nvo._CACHED_PER_TOKEN_OPS = (counting_q, sf_layout, fp4_gemm)
                else:
                    orig_getter = nvo._get_fp4_quantize_op
                    orig_op = orig_getter()

                    def counting_op(*args, **kwargs):
                        calls[0] += 1
                        return orig_op(*args, **kwargs)

                    nvo._get_fp4_quantize_op = lambda: counting_op
                    mq._get_fp4_quantize_op = lambda: counting_op

                try:
                    with torch.no_grad():
                        calls[0] = 0
                        g_ref = gate(x)[0]
                        u_ref = up(x)[0]
                        sep_calls = calls[0]

                        calls[0] = 0
                        shared = try_apply_shared_nvfp4_pair(gate, up, x)
                        shared_calls = calls[0]
                finally:
                    if per_token:
                        flashinfer.nvfp4_quantize = orig_fi
                        nvo._CACHED_PER_TOKEN_OPS = (orig_q, sf_layout, fp4_gemm)
                    else:
                        nvo._get_fp4_quantize_op = orig_getter
                        mq._get_fp4_quantize_op = orig_getter

                self.assertIsNotNone(shared)
                g_sh, u_sh = shared
                self.assertEqual(sep_calls, 2)
                self.assertEqual(shared_calls, 1)
                self.assertTrue(torch.equal(g_ref, g_sh))
                self.assertTrue(torch.equal(u_ref, u_sh))

                # Unquantized layer (e.g., edge block) safely falls back.
                gate.nvfp4_online_quantized = False
                self.assertIsNone(try_apply_shared_nvfp4_pair(gate, up, x))
                gate.nvfp4_online_quantized = True

                # Hooked layer safely falls back.
                handle = gate.register_forward_hook(lambda m, i, o: o)
                try:
                    self.assertIsNone(try_apply_shared_nvfp4_pair(gate, up, x))
                finally:
                    handle.remove()

                # Subclassed/adapter-wrapped layer safely falls back.
                class _AdapterWrapped(ReplicatedLinear):
                    pass

                wrapped = _AdapterWrapped(
                    256,
                    512,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=cfg,
                    prefix="transformer_blocks.3.img_mlp.gate_layer",
                ).cuda()
                with torch.no_grad():
                    wrapped.quant_method.process_weights_after_loading(wrapped)
                self.assertIsNone(try_apply_shared_nvfp4_pair(wrapped, up, x))


if __name__ == "__main__":
    unittest.main()
