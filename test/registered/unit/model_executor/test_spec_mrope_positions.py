"""mRoPE positions of a speculative forward when a ragged target verify packs a
different number of tokens per request."""

import sys
import types

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CPU = types.SimpleNamespace(device=torch.device("cpu"))


def _mrope_positions(*, positions, mm_inputs, verify_lens=None, seq_positions=None):
    layout = (
        None
        if verify_lens is None
        else RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=verify_lens,
            device=torch.device("cpu"),
            grid=[positions.numel()],
        )
    )
    forward_batch = types.SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        seq_lens=torch.zeros(len(mm_inputs)),
        ragged_verify_layout=layout,
    )
    batch = types.SimpleNamespace(
        reqs=[types.SimpleNamespace(eviction_request=None) for _ in mm_inputs],
        multimodal_inputs=mm_inputs,
        spec_info=types.SimpleNamespace(positions=positions),
    )
    ForwardBatch.compute_spec_mrope_positions(
        forward_batch, _CPU, batch, seq_positions=seq_positions
    )
    return forward_batch.mrope_positions


def _image(delta):
    return types.SimpleNamespace(mrope_position_delta=torch.tensor([[delta]]))


def test_text_only_ragged_verify():
    positions = torch.tensor([10, 11, 12, 20, 30, 31, 32])
    mrope = _mrope_positions(
        positions=positions, mm_inputs=[None, None, None], verify_lens=[3, 1, 3]
    )
    assert mrope.shape == (3, 7)
    assert (mrope == positions).all()


def test_multimodal_ragged_verify_adds_each_requests_delta():
    positions = torch.tensor([10, 11, 20, 30, 31, 32, 0, 0])
    mrope = _mrope_positions(
        positions=positions,
        mm_inputs=[_image(-4), None, _image(9)],
        verify_lens=[2, 1, 3],
    )
    expected = torch.tensor([6, 7, 20, 39, 40, 41, 0, 0])
    assert (mrope == expected).all()


def test_explicit_seq_positions_preserves_ragged_verify_layout():
    positions = torch.tensor([10, 11, 12, 20])
    mrope = _mrope_positions(
        positions=positions,
        seq_positions=positions,
        mm_inputs=[_image(-4), _image(5)],
        verify_lens=[3, 1],
    )
    assert torch.equal(mrope, torch.tensor([[6, 7, 8, 25]] * 3))
    from sglang.srt.model_executor.forward_batch_info import draft_input_position_shift
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    try:
        for algo, exp in (
            (SpeculativeAlgorithm.EAGLE, 1),
            (SpeculativeAlgorithm.FROZEN_KV_MTP, 0),
            (SpeculativeAlgorithm.EAGLE3, 0),
        ):
            mr = types.SimpleNamespace(is_draft_worker=True, spec_algorithm=algo)
            assert draft_input_position_shift(mr, ForwardMode.DECODE) == exp
    finally:
        reset_context()
    fake_mr = types.SimpleNamespace(spec_algorithm=types.SimpleNamespace(is_standalone=lambda: False))  # fmt: skip
    assert draft_input_position_shift(fake_mr, ForwardMode.DRAFT_EXTEND_V2) == 0
    assert draft_input_position_shift(types.SimpleNamespace(is_draft_worker=True, spec_algorithm=SpeculativeAlgorithm.EAGLE), ForwardMode.DRAFT_EXTEND_V2) == 1  # fmt: skip


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
