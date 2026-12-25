# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.utils import numa_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


def test_numa_binding_uses_the_resolved_node():
    args = SimpleNamespace(
        numa_node=[0, 1], _resolved_overrides=[("platform", {"numa_node": [4, 3]})]
    )
    assert numa_utils.get_numa_node_if_available(args, 1) == 3
    assert args.numa_node == [0, 1]


def test_numa_binding_still_queries_when_resolution_has_no_node(monkeypatch):
    monkeypatch.setattr(numa_utils.envs.SGLANG_AUTO_NUMA_BIND, "get", lambda: True)
    monkeypatch.setattr(numa_utils, "_is_numa_available", lambda: True)
    monkeypatch.setattr(
        numa_utils, "_query_numa_node_for_gpu", lambda gpu_id: [gpu_id + 2]
    )
    assert (
        numa_utils.get_numa_node_if_available(SimpleNamespace(numa_node=None), 1) == 3
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
