"""End-to-end test of --cuda-graph-persistence: native, SAVE and LOAD on one GPU;
LOAD restores every archived graph and matches native's greedy tokens."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.foundry_graph_persistence import (
    FoundryGraphPersistenceBase,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=850, stage="extra-a", runner_config="1-gpu-large")


class TestFoundryGraphPersistence(FoundryGraphPersistenceBase, CustomTestCase):
    pass


class TestFoundryGraphPersistenceBreakablePrefill(
    FoundryGraphPersistenceBase, CustomTestCase
):
    """Breakable prefill graphs: every attention and linear-attention call is an eager
    break between persisted segments; LOAD restores the segments and runs no forward."""

    prefill_backend = "breakable"
    # Tokens per bucket; the smallest covers the 5-12 token prompts within 2x padding.
    prefill_bs = [8, 16, 32, 64]
    # Prefill's per-shape prep runs on LOAD too and is most of its capture loop.
    load_capture_ratio = 0.5


if __name__ == "__main__":
    unittest.main(verbosity=3)
