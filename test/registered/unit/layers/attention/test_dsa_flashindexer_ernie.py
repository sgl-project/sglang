import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.models import ernie55
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestErnieFlashIndexer(CustomTestCase):
    PREFIX = "model.layers.0."

    def test_gates_the_target_layers_and_loads_the_gate_tensors(self):
        pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
        decoder_layer = mock.Mock()
        patches = {
            "get_parallel": lambda: SimpleNamespace(pp_group=pp_group),
            "make_pp_layers": lambda num_layers, build, prefix: (
                [build(idx, f"{prefix}.{idx}") for idx in range(num_layers)],
                0,
                num_layers,
            ),
            "Ernie5_5DecoderLayer": decoder_layer,
        }
        for name, value in patches.items():
            self.enterContext(mock.patch.object(ernie55, name, value))
        # The side streams need a GPU.
        self.enterContext(envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False))
        for enabled in (False, True):
            decoder_layer.reset_mock()
            with get_context().override_server_args(enable_flashindexer=enabled):
                ernie55.Ernie5_5Model(
                    SimpleNamespace(num_hidden_layers=2), None, "model"
                )
            self.assertEqual(
                [
                    call.kwargs["enable_flashindexer"]
                    for call in decoder_layer.call_args_list
                ],
                [enabled, enabled],
            )

        gate = torch.nn.Parameter(torch.zeros(4, 8), requires_grad=False)
        bias = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
        indexer = f"{self.PREFIX}self_attn.indexer."
        loader = object.__new__(ernie55.Ernie5_5WeightLoader)
        loader.params = {
            f"{indexer}linear_gate.weight": gate,
            f"{indexer}flashindexer_bias": bias,
        }
        loader.loaded, loader.quant_config = set(), None
        loader.pending_indexer_wk, loader.fused_indexer_halves = {}, {}
        checkpoint = "self_attn.core_attention.indexer."
        for field, tensor in (
            ("linear_gate.weight", torch.ones(4, 8)),
            ("flashindexer_bias", torch.full((4,), 2.0)),
        ):
            loader._load_layer_tensor(self.PREFIX, 0, checkpoint + field, tensor)
        self.assertEqual(len(loader.loaded), 2)
        torch.testing.assert_close(gate, torch.ones(4, 8))
        torch.testing.assert_close(bias, torch.full((4,), 2.0))


if __name__ == "__main__":
    unittest.main()
