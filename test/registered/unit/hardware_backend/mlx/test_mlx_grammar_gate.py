"""The MLX backend must refuse constrained requests it cannot constrain."""

from __future__ import annotations

import os
import unittest
from http import HTTPStatus
from unittest.mock import MagicMock, patch

from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.managers.req import Req
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=5, suite="extra-unit-test-mlx")


class TestMlxGrammarGate(CustomTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"SGLANG_USE_MLX": "1"}))
        use_mlx.cache_clear()
        self.addCleanup(use_mlx.cache_clear)
        reset_context()
        self.addCleanup(reset_context)

    def test_regex_without_sampling_is_a_bad_request(self):
        """Without --mlx-enable-sampling the next token ignores the grammar, so the
        request must get a 400 up front instead of a 500 halfway through."""
        server_args = ServerArgs(
            model_path="dummy", grammar_backend="none", skip_tokenizer_init=True
        )
        publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=0))
        scheduler = MagicMock(pp_group=None)
        scheduler.dp_tp_group.world_size = 1
        manager = GrammarManager(scheduler)
        manager.grammar_backend = object()  # never reached
        req = Req(
            rid="r",
            origin_input_text="",
            origin_input_ids=[1],
            sampling_params=SamplingParams(regex="[a-z]+"),
        )

        self.assertFalse(manager.process_req_with_grammar(req))

        self.assertEqual(req.to_finish.status_code, HTTPStatus.BAD_REQUEST)
        self.assertIn("--mlx-enable-sampling", req.to_finish.message)


if __name__ == "__main__":
    unittest.main()
