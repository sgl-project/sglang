"""CUDA route and probability contracts for direct logits sampling."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import Sampler
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA FlashInfer sampling required",
)


def _sampler():
    instance = Sampler.__new__(Sampler)
    nn.Module.__init__(instance)
    instance.use_flashinfer_logits_sampling = True
    instance.use_ascend_backend = False
    instance.enable_deterministic = False
    instance.rl_on_policy_target = None
    instance.use_log_softmax_logprob = False
    return instance


def _info(rows, *, top_k=TOP_K_ALL, top_p=1.0):
    return SimpleNamespace(
        facts=SimpleNamespace(
            all_greedy=False,
            truncates=top_k != TOP_K_ALL or top_p != 1,
            need_min_p=False,
        ),
        temperatures=torch.full((rows, 1), 0.7, device="cuda"),
        top_ks=torch.full((rows,), top_k, dtype=torch.int32, device="cuda"),
        top_ps=torch.full((rows,), top_p, device="cuda"),
        sampling_seed=None,
        sampling_mask_batch_indices=None,
        sampling_support_logprobs_capture_indices=None,
        grammars=None,
    )


@pytest.mark.parametrize("rows,vocab_size", [(1, 128), (16, 4096), (33, 151936)])
def test_forward_direct_logits_route_and_temperature(rows, vocab_size):
    from flashinfer.sampling import sampling_from_logits

    logits = torch.randn(rows, vocab_size, device="cuda")
    expected_logits = logits / 0.7
    info = _info(rows)
    sampler = _sampler()
    torch.cuda.manual_seed(987)
    with (
        mock.patch.object(
            sampler, "_sample_from_probs", side_effect=AssertionError("probs route")
        ),
        mock.patch.object(sampler, "_sync_token_ids_across_tp") as synchronize,
    ):
        actual = sampler(
            LogitsProcessorOutput(next_token_logits=logits),
            info,
            False,
            [],
            [],
            torch.arange(rows, device="cuda"),
        )
    synchronize.assert_called_once()
    torch.cuda.manual_seed(987)
    expected = sampling_from_logits(expected_logits)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("top_k,top_p", [(20, 1.0), (20, 0.9), (TOP_K_ALL, 0.9)])
def test_truncated_sampling_keeps_probability_route(top_k, top_p):
    logits = torch.randn(16, 4096, device="cuda")
    expected_probs = (logits / 0.7).softmax(-1)
    info = _info(16, top_k=top_k, top_p=top_p)
    sampler = _sampler()
    tokens = torch.zeros(16, dtype=torch.int32, device="cuda")
    with (
        mock.patch.object(
            sampler, "_sample_from_probs", return_value=(tokens, None)
        ) as sample,
        mock.patch.object(sampler, "_sync_token_ids_across_tp"),
    ):
        actual = sampler(
            LogitsProcessorOutput(next_token_logits=logits),
            info,
            False,
            [],
            [],
            torch.arange(16, device="cuda"),
        )
    sample.assert_called_once()
    torch.testing.assert_close(sample.call_args.args[0], expected_probs)
    assert actual is tokens


@pytest.mark.parametrize(
    "case",
    ["logprob", "mask", "seed", "min_p", "deterministic", "rl", "backend", "empty"],
)
def test_required_fallbacks(case):
    logits = torch.randn(4, 128, device="cuda")
    info = _info(4)
    sampler = _sampler()
    return_logprob = case == "logprob"
    if case == "mask":
        info.sampling_mask_batch_indices = torch.tensor([0], device="cuda")
    if case == "seed":
        info.sampling_seed = torch.tensor([123] * 4, device="cuda")
    if case == "min_p":
        info.facts.need_min_p = True
        info.facts.truncates = True
    if case == "deterministic":
        sampler.enable_deterministic = True
    if case == "rl":
        sampler.rl_on_policy_target = "trainer"
    if case == "backend":
        sampler.use_flashinfer_logits_sampling = False
    if case == "empty":
        logits = logits[:0]
    assert not sampler._can_sample_from_logits(logits, info, return_logprob)


def test_filter_free_distribution():
    from flashinfer.sampling import sampling_from_logits

    probabilities = torch.tensor([0.05, 0.15, 0.3, 0.5], device="cuda")
    logits = probabilities.log().expand(20000, -1).contiguous()
    tokens = sampling_from_logits(logits)
    counts = torch.bincount(tokens.long(), minlength=4).float() / tokens.numel()
    torch.testing.assert_close(counts, probabilities, atol=0.02, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
