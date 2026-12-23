"""A Qwen4-exp PLE layer reads its input on full attention rows."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers import layernorm_sp
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpPLELayer,
    Qwen4ExpVLModel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class _FakeTPGroup:
    world_size = 4
    rank_in_group = 3

    def all_gather_into_tensor(self, output, local):
        output.copy_(torch.cat([local] * self.world_size))


class TestQwen4ExpPleSequenceParallelRows(CustomTestCase):
    @staticmethod
    def _layer(embedding_rows):
        layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
        torch.nn.Module.__init__(layer)
        layer.hidden_size = 1
        layer.hc_count = 1
        layer._prefetch_state = None
        layer.ple_embedding = MagicMock(
            return_value=torch.arange(embedding_rows, dtype=torch.float32).unsqueeze(-1)
        )
        layer.ple_embedding.enable_ple_fusion = False
        layer.key_proj = MagicMock(side_effect=lambda value: (value, None))
        layer.value_proj = lambda value: (value, None)
        layer.norm_key = layer.norm_query = layer.norm_conv = None
        layer._apply_ple_norm = lambda norm, value: value
        layer._short_conv = lambda value, forward_batch, batch: torch.zeros_like(value)
        return layer

    @staticmethod
    def _batch(embedding_rows, physical_tokens):
        return SimpleNamespace(
            processed_tokens=embedding_rows,
            physical_tokens=physical_tokens,
            mode=SimpleNamespace(is_target_verify=lambda: False),
            use_decode_fast_path=False,
            valid_tokens=torch.ones(embedding_rows, dtype=torch.bool),
        )

    def test_ple_embeddings_pad_before_tp4_sharding(self):
        embedding_rows, physical_tokens = 17, 22
        group = _FakeTPGroup()
        local_rows = (physical_tokens + group.world_size - 1) // group.world_size
        layer = self._layer(embedding_rows)
        with (
            patch(
                "sglang.srt.models.qwen4_exp.get_parallel",
                return_value=SimpleNamespace(tp_group=group),
            ),
            patch(
                "sglang.srt.models.qwen4_exp.layernorm_sp.runs_sp",
                return_value=True,
            ),
        ):
            output = layer(
                torch.ones(local_rows, 1),
                SimpleNamespace(
                    _original_forward_mode=None,
                    forward_mode=SimpleNamespace(),
                ),
                self._batch(embedding_rows, physical_tokens),
            )

        full = torch.arange(embedding_rows, dtype=torch.float32).unsqueeze(-1)
        full = torch.nn.functional.pad(
            full, (0, 0, 0, physical_tokens - embedding_rows)
        )
        expected = layernorm_sp.shard_token_rows(full, group=group)
        torch.testing.assert_close(layer.key_proj.call_args.args[0], expected)
        self.assertEqual(output.shape, (local_rows, 1))

    def test_returned_hc_hidden_states_gather_all_tp4_rows(self):
        local_hc = torch.arange(2, dtype=torch.float32).unsqueeze(-1)
        forward_batch = SimpleNamespace(
            forward_mode=object(),
            capture_hidden_mode=SimpleNamespace(need_capture=lambda: True),
        )
        with (
            patch.object(layernorm_sp, "runs_sp", return_value=True),
            patch.object(
                layernorm_sp,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=_FakeTPGroup()),
            ),
        ):
            hidden_states = Qwen4ExpVLModel._captured_hc_hidden_states(
                local_hc, torch.arange(8), forward_batch
            )

        torch.testing.assert_close(hidden_states, local_hc.repeat(4, 1))


if __name__ == "__main__":
    unittest.main()
