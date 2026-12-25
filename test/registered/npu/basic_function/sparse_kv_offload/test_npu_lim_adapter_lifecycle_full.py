"""Nightly graph-replay checks for LIMDecodeAdapter metadata and commit."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import lim_adapter_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=25, suite="extra-b-test-1-npu-a3", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_graph_replay_updates_device_metadata_without_python_reexecution():
    cases.test_graph_replay_updates_device_metadata_without_python_reexecution()


def test_graph_captures_select_and_commit_publish_last_prefix():
    cases.test_graph_captures_select_and_commit_publish_last_prefix()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
