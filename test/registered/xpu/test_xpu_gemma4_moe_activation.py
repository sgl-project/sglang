import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import Gemma4TextConfig

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.dp_attention import initialize_dp_attention
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a16_mxfp4_moe import (
    CompressedTensorsW4A16Mxfp4MoE,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import can_use_xpu_fp8_moe
from sglang.srt.models.gemma4_causal import Gemma4ForCausalLM
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")

GEMMA4_MODULE = "sglang.srt.models.gemma4_causal"


def _config(hidden_activation):
    return Gemma4TextConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        global_head_dim=16,
        vocab_size=512,
        vocab_size_per_layer_input=512,
        hidden_size_per_layer_input=8,
        max_position_embeddings=32,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=128,
        hidden_activation=hidden_activation,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def _moe_activations(model):
    return [
        layer.moe.experts.moe_runner_config.activation
        for layer in model.model.layers
        if getattr(layer, "moe", None) is not None
    ]


@unittest.skipUnless(is_xpu(), "needs an XPU device")
class TestXpuGemma4MoeActivation(CustomTestCase):
    def setUp(self):
        if torch.distributed.is_initialized():
            self.skipTest("requires an isolated distributed test process")
        reset_context()
        self.addCleanup(reset_context)
        original = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, original)
        torch.set_default_dtype(torch.bfloat16)
        server = ServerArgs(model_path="dummy", device="xpu", tp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        torch.xpu.set_device(0)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        self.addCleanup(destroy_distributed_environment)
        initialize_model_parallel()
        self.addCleanup(destroy_model_parallel)
        initialize_dp_attention(server)

    def _build(self, hidden_activation, quant_config=None):
        with torch.device("xpu"):
            return Gemma4ForCausalLM(_config(hidden_activation), quant_config)

    def test_tanh_checkpoint_declares_gelu_tanh(self):
        fp8 = Fp8Config(is_checkpoint_fp8_serialized=False)
        for quant_config in (None, fp8):
            with self.subTest(fp8=quant_config is not None):
                model = self._build("gelu_pytorch_tanh", quant_config)
                self.assertEqual(_moe_activations(model), ["gelu_tanh"] * 2)

    def test_other_devices_keep_gelu(self):
        with mock.patch(f"{GEMMA4_MODULE}._is_xpu", False):
            model = self._build("gelu_pytorch_tanh")
        self.assertEqual(_moe_activations(model), ["gelu"] * 2)


def _runner_config(hidden_size, intermediate_size, activation="gelu_tanh"):
    return MoeRunnerConfig(
        num_experts=128,
        num_local_experts=128,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size,
        top_k=8,
        params_dtype=torch.bfloat16,
        activation=activation,
    )


def _topk_output(num_tokens, top_k=2):
    topk_ids = torch.arange(num_tokens * top_k, device="xpu", dtype=torch.int32)
    topk_ids = (topk_ids % 8).view(num_tokens, top_k)
    topk_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, device="xpu", dtype=torch.float32
    )
    return topk_weights, topk_ids, None


@unittest.skipUnless(is_xpu(), "needs an XPU device")
class TestXpuNativeMoeGuards(CustomTestCase):
    def test_fp8_gate_rejects_unaligned_tp_shards(self):
        for tp_size, expected in ((1, True), (2, True), (4, False), (8, False)):
            with self.subTest(tp_size=tp_size):
                config = _runner_config(2816, 704 // tp_size)
                self.assertEqual(can_use_xpu_fp8_moe(config, None), expected)

    def test_fp8_gate_requires_block_aligned_shards(self):
        block = [128, 128]
        self.assertFalse(can_use_xpu_fp8_moe(_runner_config(2048, 320, "silu"), block))
        self.assertTrue(can_use_xpu_fp8_moe(_runner_config(2048, 384, "silu"), block))
        self.assertTrue(
            can_use_xpu_fp8_moe(
                _runner_config(2048, 352, "silu"), [1, 32], use_mxfp8=True
            )
        )

    def test_fp8_gate_rejects_xe3(self):
        config = _runner_config(2816, 704)
        with mock.patch("sgl_kernel.is_xe3_arch", return_value=True):
            self.assertFalse(can_use_xpu_fp8_moe(config, None))

    def test_fp8_moe_skips_kernel_for_zero_tokens(self):
        hidden = torch.empty(0, 2816, device="xpu", dtype=torch.bfloat16)
        method = SimpleNamespace(
            moe_runner_config=_runner_config(2816, 704),
            is_fp4_expert=False,
            weight_block_size=None,
            use_mxfp8=False,
            block_quant=False,
            _configured_runner_backend=SimpleNamespace(is_triton=lambda: False),
        )
        dispatch_output = SimpleNamespace(
            hidden_states=hidden, topk_output=_topk_output(0)
        )
        with mock.patch("sgl_kernel.fused_experts") as fused_experts:
            output = Fp8MoEMethod.apply(method, SimpleNamespace(), dispatch_output)
        fused_experts.assert_not_called()
        self.assertEqual(tuple(output.hidden_states.shape), (0, 2816))

    def test_mxfp4_split_experts_map_gelu_tanh(self):
        from sgl_kernel import is_xe3_arch

        if is_xe3_arch():
            self.skipTest("the Xe3 W4A16 MXFP4 kernel supports silu only")
        generator = torch.Generator(device="xpu").manual_seed(0)

        def packed(*shape):
            return torch.randint(
                0, 256, shape, device="xpu", dtype=torch.uint8, generator=generator
            )

        def scales(*shape):
            return torch.full(shape, 127, device="xpu", dtype=torch.uint8)

        layer = SimpleNamespace(
            w13_weight_packed=packed(8, 128, 32),
            w2_weight_packed=packed(8, 64, 32),
            w13_weight_scale=scales(8, 128, 2),
            w2_weight_scale=scales(8, 64, 2),
        )
        hidden = 0.1 * torch.randn(
            4, 64, device="xpu", dtype=torch.bfloat16, generator=generator
        )
        dispatch_output = SimpleNamespace(
            hidden_states=hidden,
            topk_output=_topk_output(4),
            hidden_states_pre_quant=None,
        )

        def run(activation):
            method = SimpleNamespace(
                moe_runner_config=_runner_config(64, 64, activation)
            )
            return CompressedTensorsW4A16Mxfp4MoE.apply_weights(
                method, layer, dispatch_output
            ).hidden_states

        gelu_tanh = run("gelu_tanh")
        torch.testing.assert_close(gelu_tanh, run("gelu"), rtol=0, atol=0)
        self.assertFalse(torch.equal(gelu_tanh, run("silu")))


if __name__ == "__main__":
    unittest.main()
