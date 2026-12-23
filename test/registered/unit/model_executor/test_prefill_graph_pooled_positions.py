"""Which batches that read logits at token_indices_to_pool replay the prefill
CUDA graph (model_runner._prefill_cuda_graph_allows_pooled_positions)."""

import unittest
from types import SimpleNamespace

from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
from sglang.srt.model_executor.model_runner import (
    _prefill_cuda_graph_allows_pooled_positions as allows,
)
from sglang.srt.model_executor.runner import PrefillCudaGraphRunner
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _GraphRunner(PrefillCudaGraphRunner):
    def __init__(self, full_backend, is_generation=True):
        # Skips super().__init__, which needs a model runner; the gate reads two attributes.
        self._is_full_backend = full_backend
        self.model_runner = SimpleNamespace(is_generation=is_generation)


class _CpuRunner(CPUGraphRunner):  # has no full backend
    def __init__(self):
        pass


FULL, PIECEWISE = _GraphRunner(True), _GraphRunner(False)
EMBEDDING = _GraphRunner(True, is_generation=False)
CPU = _CpuRunner()
POSITIONS = [[3, 9]]
ONE_GPU, TP2, TP2_ATTENTION_DP, PP2 = (
    {"tp_size": 1, "pp_size": 1},
    {"tp_size": 2},
    {"tp_size": 2, "attn_dp_size": 2},  # leaves the attention TP size at 1
    {"tp_size": 1, "pp_size": 2},
)
CASES = [  # positions, runner, parallel sizes: replays the graph
    (POSITIONS, FULL, ONE_GPU, True),
    (POSITIONS, FULL, TP2, False),  # a sharded body can return a rank's share
    (POSITIONS, FULL, TP2_ATTENTION_DP, False),
    (POSITIONS, FULL, PP2, False),  # not validated under pipeline parallelism
    (POSITIONS, PIECEWISE, ONE_GPU, False),
    (POSITIONS, CPU, ONE_GPU, False),
    (POSITIONS, EMBEDDING, ONE_GPU, False),  # embedding and classification models
    (None, PIECEWISE, TP2, True),  # no positions: any runner
    (None, CPU, ONE_GPU, True),
]


class TestPrefillGraphPooledPositions(CustomTestCase):
    def test_which_batches_replay(self):
        for positions, runner, parallel, replays in CASES:
            with (
                self.subTest(
                    positions=positions, runner=type(runner).__name__, **parallel
                ),
                get_parallel().override(**parallel),
            ):
                batch = SimpleNamespace(
                    token_indices_to_pool=positions, decision_layouts=None
                )
                self.assertEqual(allows(runner, batch), replays)

    def test_a_packed_decision_read_stays_eager(self):
        # Nemotron Decision plans a packed read's attention per batch in Python,
        # which a replay of the captured body does not run.
        batch = SimpleNamespace(token_indices_to_pool=POSITIONS, decision_layouts=[[4]])
        with get_parallel().override(**ONE_GPU):
            self.assertFalse(allows(FULL, batch))


if __name__ == "__main__":
    unittest.main()
