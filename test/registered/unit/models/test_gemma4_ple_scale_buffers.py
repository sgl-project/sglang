"""Gemma4 PLE scale tensors must be non-persistent buffers to survive sleep mode."""

import socket
import unittest
from unittest.mock import patch

import torch
from transformers import Gemma4TextConfig

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    _export_static_state,
    _import_static_state,
)
from sglang.srt.models import gemma4_causal
from sglang.srt.models.gemma4_causal import Gemma4TextModel
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _build_text_config(*, hidden_size_per_layer_input: int) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        global_head_dim=4,
        vocab_size=32,
        vocab_size_per_layer_input=32,
        hidden_size_per_layer_input=hidden_size_per_layer_input,
        max_position_embeddings=16,
        sliding_window=8,
        layer_types=["sliding_attention"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


class TestGemma4PLEScaleBuffers(CustomTestCase):
    def setUp(self):
        if torch.distributed.is_initialized():
            self.skipTest("requires an isolated distributed test process")
        reset_context()
        self.addCleanup(reset_context)
        server = ServerArgs(model_path="dummy", device="cpu", tp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0, gpu_id=0))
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

    def _build_model(self, *, hidden_size_per_layer_input: int) -> Gemma4TextModel:
        config = _build_text_config(
            hidden_size_per_layer_input=hidden_size_per_layer_input
        )
        with patch.object(
            gemma4_causal,
            "make_pp_layers",
            return_value=(torch.nn.ModuleList(), 0, 0),
        ):
            return Gemma4TextModel(config)

    def test_ple_scales_are_non_persistent_buffers(self):
        model = self._build_model(hidden_size_per_layer_input=8)
        buffers = dict(model.named_buffers())
        params = dict(model.named_parameters())
        state = model.state_dict()

        for name in ("per_layer_input_scale", "per_layer_projection_scale"):
            self.assertIn(name, buffers)
            self.assertNotIn(name, params)
            self.assertNotIn(name, state)

        torch.testing.assert_close(
            model.per_layer_input_scale, torch.rsqrt(torch.tensor(2.0))
        )
        torch.testing.assert_close(
            model.per_layer_projection_scale, torch.tensor(16**-0.5)
        )

    def test_ple_scales_survive_static_state_export_import(self):
        model = self._build_model(hidden_size_per_layer_input=8)
        inputs_embeds = torch.ones(2, 16)
        per_layer_inputs = torch.ones(2, 1, 8)
        with torch.no_grad():
            expected_out = model.project_per_layer_inputs(
                inputs_embeds, per_layer_inputs
            )

        static_state = _export_static_state(model)

        # Simulate release/resume_memory_occupation zeroing the weights region.
        with torch.no_grad():
            model.per_layer_input_scale.zero_()
            model.per_layer_projection_scale.zero_()

        _import_static_state(model, static_state)

        torch.testing.assert_close(
            model.per_layer_input_scale, torch.rsqrt(torch.tensor(2.0))
        )
        torch.testing.assert_close(
            model.per_layer_projection_scale, torch.tensor(16**-0.5)
        )
        with torch.no_grad():
            restored_out = model.project_per_layer_inputs(
                inputs_embeds, per_layer_inputs
            )
        torch.testing.assert_close(restored_out, expected_out)

    def test_ple_scales_follow_module_dtype_moves(self):
        model = self._build_model(hidden_size_per_layer_input=8).to(torch.bfloat16)
        self.assertEqual(model.per_layer_input_scale.dtype, torch.bfloat16)
        self.assertEqual(model.per_layer_projection_scale.dtype, torch.bfloat16)

    def test_non_ple_model_keeps_scales_none(self):
        model = self._build_model(hidden_size_per_layer_input=0)
        self.assertIsNone(model.per_layer_input_scale)
        self.assertIsNone(model.per_layer_projection_scale)


if __name__ == "__main__":
    unittest.main()
