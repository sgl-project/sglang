import socket
import unittest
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
from sglang.srt.layers.quantization.fp8 import Fp8Config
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


if __name__ == "__main__":
    unittest.main()
