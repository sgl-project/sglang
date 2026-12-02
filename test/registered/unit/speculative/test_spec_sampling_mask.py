"""Speculative sampling-mask outputs own their accepted-token snapshots."""

import sys

import pytest
import torch

from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=3, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return request.param


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_greedy_output_survives_source_buffer_reuse(device, dtype):
    # Strided inputs and repeated, reordered rows also exercise the gather.
    tokens = torch.tensor(
        [[1, 9, 0, 9], [2, 9, 3, 9], [3, 9, 1, 9]],
        device=device,
        dtype=dtype,
    )[:, ::2]
    accept_lens = torch.tensor([2, 9, 1, 9, 2, 9], device=device)[::2]
    capture = SpeculativeSamplingMaskCapture(
        target_probs=None,
        batch_indices=torch.tensor([2, 0, 2], device=device),
        max_top_k=1,
        support_capture_indices=torch.tensor([2, 0], device=device),
    )

    output = capture.build_output(accept_tokens=tokens, accept_lens=accept_lens)
    tokens.fill_(-1)
    accept_lens.zero_()

    expected_tokens = torch.tensor(
        [[[3], [1]], [[1], [0]], [[3], [1]]],
        device=device,
        dtype=torch.int32,
    )
    torch.testing.assert_close(output.token_ids, expected_tokens, rtol=0, atol=0)
    torch.testing.assert_close(
        output.num_accept_tokens, torch.tensor([2, 2, 2], device=device)
    )
    assert torch.all(output.lengths == 1)
    assert torch.all(output.selected_logprobs == 0)
    assert torch.all(output.support_logprobs == 0)
    assert torch.all(output.statuses == SamplingMaskStatus.OK)


def test_mixed_output_survives_source_buffer_reuse(device):
    tokens = torch.tensor([[0, 1], [1, 2], [3, 0]], device=device)
    accept_lens = torch.tensor([2, 1, 2], device=device)
    target_probs = torch.tensor(
        [
            [[0.75, 0.25, 0.0, 0.0], [0.25, 0.75, 0.0, 0.0]],
            [[0.0, 0.75, 0.25, 0.0], [0.0, 0.25, 0.75, 0.0]],
            [[0.25, 0.0, 0.0, 0.75], [0.75, 0.0, 0.0, 0.25]],
        ],
        device=device,
    )
    greedy_mask = torch.tensor([False, False, True], device=device)
    capture = SpeculativeSamplingMaskCapture(
        target_probs=target_probs,
        batch_indices=torch.tensor([2, 0], device=device),
        max_top_k=2,
        greedy_mask=greedy_mask,
        support_capture_indices=torch.tensor([1, 0], device=device),
    )

    output = capture.build_output(accept_tokens=tokens, accept_lens=accept_lens)
    tokens.fill_(-1)
    accept_lens.zero_()
    greedy_mask.logical_not_()
    target_probs.zero_()

    expected_tokens = torch.tensor(
        [[[3, 3], [0, 0]], [[0, 1], [1, 0]]], device=device, dtype=torch.int32
    )
    torch.testing.assert_close(output.token_ids, expected_tokens, rtol=0, atol=0)
    torch.testing.assert_close(
        output.num_accept_tokens, torch.tensor([2, 2], device=device)
    )
    torch.testing.assert_close(
        output.lengths, torch.tensor([[1, 1], [2, 2]], device=device, dtype=torch.int32)
    )
    expected_logprobs = torch.tensor([[0.0, 0.0], [0.75, 0.75]], device=device)
    expected_logprobs[1].log_()
    torch.testing.assert_close(output.selected_logprobs, expected_logprobs)
    expected_support = torch.tensor(
        [[[0.75, 0.25], [0.75, 0.25]], [[1.0, 1.0], [1.0, 1.0]]], device=device
    ).log()
    torch.testing.assert_close(output.support_logprobs, expected_support)
    assert torch.all(output.statuses == SamplingMaskStatus.OK)


def test_empty_capture_rows(device):
    capture = SpeculativeSamplingMaskCapture(
        target_probs=None,
        batch_indices=torch.empty(0, dtype=torch.int64, device=device),
        max_top_k=1,
    )
    output = capture.build_output(
        accept_tokens=torch.zeros(3, 2, dtype=torch.int32, device=device),
        accept_lens=torch.ones(3, dtype=torch.int64, device=device),
    )
    assert output.token_ids.shape == (0, 2, 1)
    assert output.lengths.shape == (0, 2)
    assert output.selected_logprobs.shape == (0, 2)
    assert output.statuses.shape == (0, 2)
    assert output.num_accept_tokens.shape == (0,)
    assert output.support_logprobs is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
