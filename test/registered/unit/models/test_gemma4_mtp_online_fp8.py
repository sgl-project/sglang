import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import input_to_float8
from sglang.srt.models.gemma4_causal import Gemma4ForCausalLM
from sglang.srt.models.gemma4_mtp import Gemma4AssistantForCausalLM
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")


_SHARD_NAME = "model.layers.1.self_attn.q_proj.weight"
_PACKED_NAME = "model.layers.1.self_attn.qkv_proj.weight"


def make_assistant(projection, config):
    assistant = Gemma4AssistantForCausalLM.__new__(Gemma4AssistantForCausalLM)
    nn.Module.__init__(assistant)
    assistant.config = SimpleNamespace(tie_word_embeddings=False)
    assistant.quant_config = config
    assistant.use_ordered_embeddings = False
    assistant.pp_group = SimpleNamespace(world_size=1)

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = projection
    layer.self_attn.q_size = projection.q_proj_shard_size
    assistant.model = nn.Module()
    assistant.model.layers = nn.ModuleList([nn.Identity(), layer, nn.Identity()])
    assistant.model.start_layer = 1
    assistant.model.end_layer = 2
    return assistant


def make_projection(config, device, hidden_size=128):
    with torch.device(device):
        return QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=64,
            total_num_heads=4,
            total_num_kv_heads=1,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            parallel_group="replicated",
        )


class TestGemma4MTPOnlineFP8(unittest.TestCase):
    def test_initialization_guard_on_cpu(self):
        q = torch.arange(256 * 128, dtype=torch.float32).reshape(256, 128)
        q = (q.remainder(97) / 13).to(torch.bfloat16)

        for config in (None, Fp8Config(False), Fp8Config(True)):
            with self.subTest(config=config):
                projection = make_projection(None, "cpu")
                if config is not None:
                    # This test covers configuration guards without quantizing.
                    projection.quant_method = Fp8LinearMethod.__new__(Fp8LinearMethod)
                with torch.no_grad():
                    projection.weight.fill_(4096)
                assistant = make_assistant(projection, config)
                loaded = assistant.load_weights([(_SHARD_NAME, q)])
                self.assertIn(_PACKED_NAME, loaded)
                weight = projection.weight.detach()
                torch.testing.assert_close(weight[: q.shape[0]], q, rtol=0, atol=0)
                fill = (
                    0
                    if config is not None and not config.is_checkpoint_fp8_serialized
                    else 4096
                )
                torch.testing.assert_close(
                    weight[q.shape[0] :],
                    torch.full_like(weight[q.shape[0] :], fill),
                    rtol=0,
                    atol=0,
                )

    def test_already_postprocessed_weights_are_left_alone(self):
        config = Fp8Config(is_checkpoint_fp8_serialized=False)
        for hidden_size, dtype in ((320, torch.bfloat16), (384, torch.float8_e4m3fn)):
            with self.subTest(hidden_size=hidden_size, dtype=dtype):
                projection = make_projection(None, "cpu", hidden_size=hidden_size)
                projection.quant_method = Fp8LinearMethod.__new__(Fp8LinearMethod)
                transposed = torch.full_like(projection.weight, 2).t().to(dtype)
                projection.weight = nn.Parameter(transposed, requires_grad=False)
                assistant = make_assistant(projection, config)
                assistant.load_weights([])
                torch.testing.assert_close(
                    projection.weight.float(),
                    torch.full_like(projection.weight.float(), 2.0),
                    rtol=0,
                    atol=0,
                )

    @unittest.skipUnless(torch.version.hip is not None, "requires ROCm")
    def test_tensorwise_fp8_postprocess_matches_q_only(self):
        config = Fp8Config(is_checkpoint_fp8_serialized=False)
        with envs.SGLANG_USE_AITER_FP8_PER_TOKEN.override(False):
            projection = make_projection(config, "cuda")
        method = projection.quant_method
        self.assertIsInstance(method, Fp8LinearMethod)
        self.assertFalse(method.block_quant)
        self.assertFalse(method.cutlass_fp8_supported)
        self.assertFalse(method.use_aiter_fp8_per_token)
        self.assertFalse(method.use_marlin)

        generator = torch.Generator(device="cuda").manual_seed(44)
        q = torch.randn(
            (256, 128), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        expected_q, expected_scale = input_to_float8(q)
        with torch.no_grad():
            projection.weight.fill_(1e5)
        assistant = make_assistant(projection, config)
        loaded = assistant.load_weights([(_SHARD_NAME, q)])
        self.assertIn(_PACKED_NAME, loaded)
        method.process_weights_after_loading(projection)

        self.assertEqual(projection.weight_scale.numel(), 1)
        torch.testing.assert_close(
            projection.weight_scale, expected_scale, rtol=0, atol=0
        )
        actual = projection.weight.t()[: q.shape[0]].float()
        torch.testing.assert_close(actual, expected_q.float(), rtol=0, atol=0)

        # Exercise the real FP8 forward using an independently quantized Q-only
        # projection as the reference.
        reference = nn.Module()
        reference.weight = nn.Parameter(expected_q.t(), requires_grad=False)
        reference.weight_scale = nn.Parameter(expected_scale, requires_grad=False)
        reference.input_scale = None
        x = torch.randn(
            (8, 128), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        actual_q = method.apply(projection, x)[:, : q.shape[0]]
        expected_output = method.apply(reference, x)
        torch.testing.assert_close(actual_q, expected_output, rtol=0, atol=0)

    @unittest.skipUnless(
        torch.version.hip is not None and envs.SGLANG_USE_AITER.get(),
        "requires ROCm with AITER enabled",
    )
    def test_aiter_per_channel_q_scales_are_independent(self):
        config = Fp8Config(is_checkpoint_fp8_serialized=False)
        generator = torch.Generator(device="cuda").manual_seed(44)
        q = torch.randn(
            (256, 128), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        scales = []
        for fill in (0.0, 1e5):
            with envs.SGLANG_USE_AITER_FP8_PER_TOKEN.override(True):
                projection = make_projection(config, "cuda")
            method = projection.quant_method
            self.assertTrue(method.use_aiter_fp8_per_token)
            with torch.no_grad():
                projection.weight.fill_(fill)
            assistant = make_assistant(projection, config)
            Gemma4ForCausalLM.load_weights(assistant, [(_SHARD_NAME, q)])
            method.process_weights_after_loading(projection)
            scale = projection.weight_scale.flatten()
            self.assertEqual(scale.numel(), 384)
            scales.append(scale)

        torch.testing.assert_close(scales[0][:256], scales[1][:256], rtol=0, atol=0)
        self.assertFalse(torch.equal(scales[0][256:], scales[1][256:]))


if __name__ == "__main__":
    unittest.main()
