"""The full prefill CUDA graph replays its captured body on static buffers
while the outer model.forward runs eagerly on the live batch. Outer wrappers
that rewrite positions (Gemma 3 makes them 1-indexed in place) must reach the
captured body, or every prompt key is rotated one position off.

CPU-only; drives ``_execute_body_capture`` with fakes.
"""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillGraphPositionsReplay(CustomTestCase):
    NUM_TOKENS = 8

    def _runner(self, replay, full_path):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = full_path
        runner.is_dsv41_model = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._use_draft_input_embeds = False
        runner._input_embeds_arg_idx = None
        runner.enable_cp_bcg_capture = False
        runner.buffer_registry = SimpleNamespace(has_slot=lambda _name: False)
        runner.backend = SimpleNamespace(replay=replay)
        runner.layer_model = SimpleNamespace(forward=None)
        runner._prefill_forward_context = lambda *_args, **_kwargs: nullcontext()
        return runner

    def _batch(self, positions):
        return SimpleNamespace(
            input_ids=torch.zeros_like(positions),
            positions=positions,
            mrope_positions=None,
            mm_input_embeds=None,
            attn_tp_sequence_sharded=False,
        )

    def _drive(self, runner, live, static, in_place, positional):
        def gemma3_like_forward(input_ids, positions, forward_batch, **_kwargs):
            if in_place:
                positions += 1
            else:
                positions = positions + 1
            if positional:
                return runner.layer_model.forward(input_ids, positions, forward_batch)
            return runner.layer_model.forward(
                input_ids=input_ids, positions=positions, forward_batch=forward_batch
            )

        runner.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True),
            model=SimpleNamespace(forward=gemma3_like_forward),
        )
        return runner._execute_body_capture(
            live,
            static,
            static_num_tokens=self.NUM_TOKENS,
            raw_num_tokens=live.positions.shape[0],
            shape_key=object(),
        )

    def _replay_recorder(self, num_rows):
        seen = {}

        def replay(_shape_key, static_batch, **_kwargs):
            seen["positions"] = static_batch.positions.clone()
            return torch.zeros(num_rows, 1)

        return seen, replay

    def _check_full(self, in_place, positional):
        seen, replay = self._replay_recorder(self.NUM_TOKENS)
        runner = self._runner(replay, full_path=True)
        live = self._batch(torch.arange(3))
        # Full path: the static batch holds its own copy, filled before the
        # wrapper runs, so it still has the raw 0-based positions; the rows
        # past the request are padding.
        static_positions = torch.zeros(self.NUM_TOKENS, dtype=torch.long)
        static_positions[:3] = live.positions
        static = self._batch(static_positions)
        self._drive(runner, live, static, in_place, positional)
        self.assertEqual(seen["positions"][:3].tolist(), [1, 2, 3])
        self.assertEqual(seen["positions"][3:].tolist(), [0] * (self.NUM_TOKENS - 3))

    def _check_breakable(self, in_place):
        seen, replay = self._replay_recorder(3)
        runner = self._runner(replay, full_path=False)
        batch = self._batch(torch.arange(3))
        self._drive(runner, batch, batch, in_place, positional=False)
        self.assertEqual(seen["positions"].tolist(), [1, 2, 3])

    def test_full_graph_in_place_rewrite_by_keyword(self):
        self._check_full(in_place=True, positional=False)

    def test_full_graph_in_place_rewrite_positional(self):
        # Gemma 3 passes positions to the body as the second positional arg.
        self._check_full(in_place=True, positional=True)

    def test_full_graph_out_of_place_rewrite(self):
        self._check_full(in_place=False, positional=False)

    def test_breakable_graph_in_place_rewrite(self):
        self._check_breakable(in_place=True)

    def test_breakable_graph_out_of_place_rewrite(self):
        # Gemma 4 with SGLANG_GEMMA_OUT_OF_PLACE_POSITION_MUTATION builds a new
        # tensor, which the breakable graph's serving batch never sees either.
        self._check_breakable(in_place=False)


if __name__ == "__main__":
    unittest.main()
