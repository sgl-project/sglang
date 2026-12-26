"""Deterministic inference keeps the DeepSeek-V4 decoder tail eager.

``DecoderReplayTail`` runs the late layers eagerly until the first extend of a
full prefill chunk, then from CUDA graphs whose rows are padded to a multiple of
the SWA window. The same request then gives different bits before and after that
first long prompt, so ``--enable-deterministic-inference`` must not create it.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.models.deepseek_v4_replay_tail as replay_tail
from sglang.srt.environ import envs
from sglang.test.test_utils import CustomTestCase


def _model():
    return SimpleNamespace(
        tail_writes_source_kv=True, late_layer_start=40, end_layer=43
    )


def _exec(deterministic):
    return SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )


class TestTailGraphDeterministic(CustomTestCase):
    def _create(self, deterministic, max_rows=2048):
        with (
            # maybe_create reads the import-time flags, so patch those.
            patch.object(replay_tail, "_is_cuda", True),
            patch.object(replay_tail, "_is_hip", False),
            patch.object(replay_tail, "get_exec", return_value=_exec(deterministic)),
            envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS.override(max_rows),
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False),
        ):
            return replay_tail.DecoderReplayTail.maybe_create(_model())

    def test_created_by_default(self):
        tail = self._create(deterministic=False)
        self.assertIsInstance(tail, replay_tail.DecoderReplayTail)
        self.assertEqual(tail.runner.max_rows, 2048)

    def test_deterministic_inference_keeps_tail_eager(self):
        self.assertIsNone(self._create(deterministic=True))

    def test_zero_rows_still_disables(self):
        self.assertIsNone(self._create(deterministic=False, max_rows=0))


if __name__ == "__main__":
    unittest.main()
