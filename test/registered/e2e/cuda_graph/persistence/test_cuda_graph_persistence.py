"""End-to-end test of --cuda-graph-persistence: native, SAVE and LOAD on one GPU;
LOAD restores every archived graph and matches native's greedy tokens."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.foundry_graph_persistence import (
    FoundryGraphPersistenceBase,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=613, stage="extra-a", runner_config="1-gpu-large")


class TestFoundryGraphPersistence(FoundryGraphPersistenceBase, CustomTestCase):
    pass


if __name__ == "__main__":
    unittest.main(verbosity=3)
