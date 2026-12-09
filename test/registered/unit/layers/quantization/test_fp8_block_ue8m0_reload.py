"""Block-FP8 linears whose scales DeepGEMM repacks to UE8M0 reload checkpoint scales in place."""

import socket
import unittest

import torch
from transformers import Qwen3Config

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import initialize_dp_attention
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="4-gpu-b200")

DEVICE = torch.device("cuda")
# 640 = 5 K blocks, so the packed scales carry K padding.
HIDDEN, INTERMEDIATE, HEAD_DIM, HEADS, KV_HEADS = 640, 1024, 64, 8, 2
LINEARS = {
    "self_attn.q_proj": (HEADS * HEAD_DIM, HIDDEN),
    "self_attn.k_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.v_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
    "self_attn.o_proj": (HIDDEN, HEADS * HEAD_DIM),
    "mlp.gate_proj": (INTERMEDIATE, HIDDEN),
    "mlp.up_proj": (INTERMEDIATE, HIDDEN),
    "mlp.down_proj": (HIDDEN, INTERMEDIATE),
}


def block_fp8(shape, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(shape, device="cuda", generator=gen) / 16
    blocks = w.view(shape[0] // 128, 128, shape[1] // 128, 128)
    # Not powers of two, like a real checkpoint, so the UE8M0 requant is lossy.
    scale = blocks.abs().amax(dim=(1, 3)) / 448
    q = (blocks / scale[:, None, :, None]).reshape(shape).to(torch.float8_e4m3fn)
    return q, scale


def fp8_config():
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


def compressed_tensors_config():
    fp8 = {"num_bits": 8, "type": "float", "symmetric": True}
    return CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "quant_method": "compressed-tensors",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        **fp8,
                        "strategy": "block",
                        "block_structure": [128, 128],
                        "dynamic": False,
                    },
                    "input_activations": {
                        **fp8,
                        "strategy": "group",
                        "group_size": 128,
                        "dynamic": True,
                    },
                }
            },
        }
    )


# (quant config, checkpoint scale name)
FORMATS = {
    "fp8": (fp8_config, "weight_scale_inv"),
    "compressed-tensors": (compressed_tensors_config, "weight_scale"),
}


def checkpoint(version, scale_name="weight_scale_inv"):
    weights = [
        ("model.embed_tokens.weight", torch.ones(512, HIDDEN)),
        ("lm_head.weight", torch.ones(512, HIDDEN)),
        ("model.norm.weight", torch.ones(HIDDEN)),
        ("model.layers.0.input_layernorm.weight", torch.ones(HIDDEN)),
        ("model.layers.0.post_attention_layernorm.weight", torch.ones(HIDDEN)),
        ("model.layers.0.self_attn.q_norm.weight", torch.ones(HEAD_DIM)),
        ("model.layers.0.self_attn.k_norm.weight", torch.ones(HEAD_DIM)),
    ]
    for i, (name, shape) in enumerate(LINEARS.items()):
        q, scale = block_fp8(shape, seed=100 * version + i)
        weights.append((f"model.layers.0.{name}.weight", q))
        weights.append((f"model.layers.0.{name}.{scale_name}", scale))
    return weights


def build_model(weights, make_config=fp8_config):
    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=512,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    with DEVICE:
        model = Qwen3ForCausalLM(config, make_config())
    DefaultModelLoader.load_weights_and_postprocess(model, weights, DEVICE)
    return model


def reload(model, weights):
    DefaultModelLoader.restore_weights_before_loading(model, DEVICE)
    DefaultModelLoader.load_weights_and_postprocess(model, weights, DEVICE)


def _bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def forward(model, x):
    layer = model.model.layers[0]
    return [proj(x)[0] for proj in (layer.self_attn.qkv_proj, layer.mlp.gate_up_proj)]


@unittest.skipUnless(
    torch.cuda.is_available()
    and get_device_sm() // 10 == 10
    and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
    "needs DeepGEMM with UE8M0 scales (SM100)",
)
class TestFp8BlockUe8m0Reload(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        original = torch.get_default_dtype()
        self.addCleanup(torch.set_default_dtype, original)
        torch.set_default_dtype(torch.bfloat16)
        server = ServerArgs(model_path="dummy", device="cuda", tp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        torch.cuda.set_device(0)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
        )
        self.addCleanup(destroy_distributed_environment)
        initialize_model_parallel()
        self.addCleanup(destroy_model_parallel)
        initialize_dp_attention(server)

    def test_reload_matches_cold_load_in_place(self):
        for fmt, (make_config, scale_name) in FORMATS.items():
            with self.subTest(fmt=fmt):
                self._check_reload(make_config, scale_name)

    def _check_reload(self, make_config, scale_name):
        model = build_model(checkpoint(0, scale_name), make_config)
        scale = getattr(model.model.layers[0].mlp.gate_up_proj, scale_name)
        self.assertEqual(scale.dtype, torch.int32)  # the UE8M0 repack ran
        pointers = {n: p.data_ptr() for n, p in model.named_parameters()}

        reload(model, checkpoint(1, scale_name))

        cold = build_model(checkpoint(1, scale_name), make_config)
        expected = dict(cold.named_parameters())
        for name, param in model.named_parameters():
            # Captured CUDA graphs keep reading these storages.
            self.assertEqual(param.data_ptr(), pointers[name], name)
            self.assertEqual(param.dtype, expected[name].dtype, name)
            self.assertEqual(param.shape, expected[name].shape, name)
            self.assertEqual(param.stride(), expected[name].stride(), name)
            self.assertTrue(torch.equal(_bytes(param), _bytes(expected[name])), name)

    def test_partial_reload_keeps_untouched_layers(self):
        model = build_model(checkpoint(0))
        x = torch.randn(16, HIDDEN, device="cuda", dtype=torch.bfloat16)
        before = forward(model, x)

        # Only down_proj is updated; qkv and gate_up keep serving the same values
        # after their scales round-trip through the checkpoint form.
        reload(model, [(n, t) for n, t in checkpoint(1) if ".down_proj." in n])

        for got, want in zip(forward(model, x), before):
            self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
