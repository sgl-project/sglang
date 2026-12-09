"""Decode positions with a per-request ``MultimodalInputs.position_offset``."""

import sys
import types

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _decode_positions(seq_lens, mm_inputs):
    forward_batch = types.SimpleNamespace(
        positions=torch.tensor(seq_lens) - 1, mm_inputs=mm_inputs
    )
    ForwardBatch._add_position_offsets(forward_batch)
    return forward_batch.positions


def _mm(offset):
    return types.SimpleNamespace(position_offset=offset)


def test_no_mm_inputs_unchanged():
    positions = _decode_positions([5, 9], None)
    assert positions.tolist() == [4, 8]


def test_zero_offsets_keep_tensor():
    forward_batch = types.SimpleNamespace(
        positions=torch.tensor([4, 8]), mm_inputs=[None, _mm(0)]
    )
    before = forward_batch.positions
    ForwardBatch._add_position_offsets(forward_batch)
    assert forward_batch.positions is before


def test_each_request_adds_its_own_offset():
    positions = _decode_positions([5, 9, 3], [_mm(7), None, _mm(-1)])
    assert positions.tolist() == [11, 8, 1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
