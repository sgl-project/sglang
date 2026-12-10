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


class _Mla:
    def __init__(self):
        self.indexer = mock.Mock()


class TestErnieFlashIndexer(CustomTestCase):
    PREFIX = "model.layers.0."

    def test_enables_stage_mla_indexers_and_loads_the_gate_tensors(self):
        layers = [
            SimpleNamespace(self_attn=_Mla()),  # out of this PP stage
            SimpleNamespace(self_attn=_Mla()),
            SimpleNamespace(self_attn=object()),  # HCA layer: no DSA indexer
            SimpleNamespace(self_attn=_Mla()),
        ]
        pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
        patches = {
            "get_parallel": lambda: SimpleNamespace(pp_group=pp_group),
            "make_pp_layers": lambda *args, **kwargs: (layers, 1, 4),
            "Ernie5_5MlaAttention": _Mla,
        }
        for name, value in patches.items():
            self.enterContext(mock.patch.object(ernie55, name, value))
        # The side streams need a GPU.
        self.enterContext(envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False))
        with get_context().override_server_args(enable_flashindexer=True):
            ernie55.Ernie5_5Model(SimpleNamespace(num_hidden_layers=4), None, "model")
        self.assertEqual(
            [
                layer.self_attn.indexer.enable_flashindexer.called
                for layer in layers
                if isinstance(layer.self_attn, _Mla)
            ],
            [False, True, True],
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
