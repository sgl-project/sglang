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

    def test_ple_masks_invalid_nan_and_inf(self):
        n = 7
        layer = self._layer(n)
        values = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), -0.0, 2, 4, -3]
        )
        layer._short_conv = lambda *args: values[:, None]
        fb = SimpleNamespace(_original_forward_mode=None, forward_mode=object())
        batch = self._batch(n, n)
        x = torch.ones(n, 1)
        with patch.object(layernorm_sp, "runs_sp", return_value=False):
            baseline = layer(x, fb, batch)
            for mask in (
                torch.tensor([False] * 4 + [True] * 3),
                torch.zeros(n, dtype=torch.bool),
                torch.ones(n, dtype=torch.bool),
            ):
                batch.valid_tokens = mask
                result = layer(x, fb, batch)
                ref = torch.where(mask[:, None], baseline, torch.zeros_like(baseline))
                self.assertTrue(
                    torch.equal(result.view(torch.int32), ref.view(torch.int32))
                )

    def test_breakable_ple_writes_all_rows_without_padding(self):
        from sglang.srt.models import qwen4_exp as q

        size = 8
        hidden = torch.arange(1, size + 1, dtype=torch.float32).view(-1, 1)
        hidden[-1] = -0.0
        original = hidden.clone()
        output = torch.full_like(hidden, float("nan"))
        ptr = output.data_ptr()
        with patch.object(layernorm_sp, "runs_sp", return_value=False):
            for n in (7, 3, 8, 1, 6):
                layer = self._layer(n)
                batch = self._batch(n, size)
                batch.mode.is_extend = lambda: True
                batch.valid_tokens[::2] = False
                fb = SimpleNamespace(
                    _original_forward_mode=None, forward_mode=batch.mode
                )
                expected = hidden + layer(hidden, fb, batch)
                with (
                    patch.object(
                        q,
                        "get_tc_piecewise_forward_context",
                        return_value=SimpleNamespace(forward_batch=fb),
                    ),
                    patch.object(q, "_pad_token_rows", wraps=q._pad_token_rows) as pad,
                ):
                    result = q._breakable_ple_forward(
                        layer, hidden, SimpleNamespace(batch=batch), output
                    )
                    if n < size:
                        pad.assert_not_called()
                self.assertIsNone(result)
                self.assertEqual(output.data_ptr(), ptr)
                self.assertTrue(
                    torch.equal(output.view(torch.int32), expected.view(torch.int32))
                )
                self.assertTrue(
                    torch.equal(hidden.view(torch.int32), original.view(torch.int32))
                )

    def test_breakable_ple_idle_preserves_collective(self):
        from sglang.srt.models import qwen4_exp as q

        hidden = torch.arange(8, dtype=torch.float32).view(-1, 1)
        out = torch.full_like(hidden, float("nan"))
        layer = MagicMock()
        ctx = SimpleNamespace(forward_batch=object())
        with patch.object(q, "get_tc_piecewise_forward_context", return_value=ctx):
            result = q._breakable_ple_forward(
                layer, hidden, SimpleNamespace(batch=None), out
            )
        self.assertIsNone(result)
        layer.forward_idle.assert_called_once_with(ctx.forward_batch)
        torch.testing.assert_close(out, hidden)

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
