"""Speculative replay capture must describe the complete verification policy."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers import sampling_renorm
from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.layers.sampler import top_p_normalize_probs_torch
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import dflash_utils, spec_sampling_mask
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")


def _inclusive_top_k(probs, top_ks):
    cutoff = probs.sort(dim=-1, descending=True).values.gather(
        1, (top_ks.clamp(max=probs.shape[-1]) - 1).long()[:, None]
    )
    kept = probs.masked_fill(probs < cutoff, 0)
    return kept / kept.sum(-1, keepdim=True)


def _sampling_info(ks, top_p, known_bound):
    return SimpleNamespace(
        top_ks=torch.tensor(ks, dtype=torch.int32),
        top_ps=torch.full((len(ks),), top_p),
        temperatures=torch.full((len(ks), 1), 0.7),
        vocab_size=128,
        sampling_seeds=None,
        facts=SamplingFacts(
            need_top_k=True,
            need_top_p=top_p < 1,
            max_top_k=max(ks) if max(ks) < TOP_K_ALL else None,
            max_bounded_top_k=max((k for k in ks if k < 128), default=0)
            if known_bound
            else None,
        ),
        sampling_mask_batch_indices=torch.tensor([0]),
        sampling_mask_top_ks=[ks[0]] + [1] * (len(ks) - 1),
        sampling_support_logprobs_capture_indices=torch.tensor([0]),
    )


@pytest.mark.parametrize(
    "top_p,known_bound,replay_row",
    [(1.0, True, 0), (0.8, True, 1), (1.0, False, 1), (0.8, False, 0)],
)
def test_scoring_neighbor_does_not_expand_replay_support(
    monkeypatch, top_p, known_bound, replay_row
):
    monkeypatch.setattr(
        dflash_utils, "radix_topk", lambda logits, k: torch.topk(logits, k, dim=-1)
    )
    monkeypatch.setattr(dflash_utils, "_dflash_top_k_renorm_prob", _inclusive_top_k)
    monkeypatch.setattr(
        dflash_utils, "_dflash_top_p_renorm_prob", top_p_normalize_probs_torch
    )
    logits = torch.full((6, 128), -20.0)
    logits[:, :65] = 0.0
    alone = dflash_utils.build_speculative_verify_target_probs(
        next_token_logits=logits[:3],
        sampling_info=_sampling_info([64], top_p, known_bound),
        draft_token_num=3,
        bs=1,
        max_top_k=64,
        uniform_top_k_value=64,
    )
    ks = [64, TOP_K_ALL] if replay_row == 0 else [TOP_K_ALL, 64]
    logits[3 * (1 - replay_row) : 3 * (2 - replay_row)] = logits[:3].roll(17, dims=-1)
    info = _sampling_info(ks, top_p, known_bound)
    info.sampling_mask_batch_indices = torch.tensor([replay_row])
    info.sampling_mask_top_ks = [64 if row == replay_row else 1 for row in range(2)]
    draft = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    scope = patch.object(torch.Tensor, "item", side_effect=AssertionError("host sync"))
    with scope if known_bound else nullcontext():
        capture = SpeculativeSamplingMaskCapture.from_logits(
            info,
            next_token_logits=logits,
            draft_input=draft,
            draft_token_num=3,
            bs=2,
        )
    torch.testing.assert_close(capture.target_probs[replay_row], alone[0])
    expected_scoring = (logits.reshape(2, 3, 128)[1 - replay_row] / 0.7).softmax(-1)
    if top_p < 1:
        expected_scoring = top_p_normalize_probs_torch(
            expected_scoring, torch.full((3,), top_p)
        )
    torch.testing.assert_close(capture.target_probs[1 - replay_row], expected_scoring)
    chosen = capture.target_probs.argmax(-1)
    output = capture.build_output(
        accept_tokens=chosen, accept_lens=torch.tensor([3, 1])
    )
    assert (output.statuses == SamplingMaskStatus.OK).all()
    assert (output.lengths <= 64).all()
    torch.testing.assert_close(output.support_logprobs.exp().sum(-1), torch.ones(1, 3))


def test_unbounded_capture_uses_server_cap(monkeypatch):
    monkeypatch.setattr(
        dflash_utils, "_dflash_top_p_renorm_prob", top_p_normalize_probs_torch
    )
    monkeypatch.setattr(
        spec_sampling_mask,
        "get_exec",
        lambda: SimpleNamespace(features=SimpleNamespace(sampling_mask_max_tokens=2)),
    )
    info = _sampling_info([TOP_K_ALL], top_p=0.8, known_bound=True)
    info.facts = SamplingFacts(need_top_p=True, max_bounded_top_k=0)
    logits = torch.zeros(1, 128)
    capture = SpeculativeSamplingMaskCapture.from_logits(
        info,
        next_token_logits=logits,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        draft_token_num=1,
        bs=1,
    )
    output = capture.build_output(
        accept_tokens=capture.target_probs.argmax(-1), accept_lens=torch.tensor([1])
    )
    assert output.token_ids.shape[-1] == 2
    assert output.statuses.item() == SamplingMaskStatus.OVERFLOW


@pytest.mark.parametrize(
    "ties,greedy,support", [(64, False, False), (65, False, True), (65, True, True)]
)
def test_capture_detects_truncation_even_when_selected_token_is_finite(
    ties, greedy, support
):
    probs = torch.zeros(1, 2, 128)
    probs[..., :ties] = 1.0 / ties
    capture = SpeculativeSamplingMaskCapture(
        target_probs=probs,
        batch_indices=torch.tensor([0]),
        max_top_k=64,
        greedy_mask=torch.tensor([greedy]),
        support_capture_indices=torch.tensor([0]) if support else None,
    )
    output = capture.build_output(
        accept_tokens=torch.tensor([[0, 1]]), accept_lens=torch.tensor([2])
    )
    expected = (
        SamplingMaskStatus.OVERFLOW
        if ties > 64 and not greedy
        else SamplingMaskStatus.OK
    )
    assert (output.statuses == expected).all()
    if greedy:
        assert output.lengths.tolist() == [[1, 1]]
        assert output.token_ids[0, :, 0].tolist() == [0, 1]


def test_invalid_selected_token_takes_precedence_over_overflow():
    probs = torch.tensor([[[0.5, 0.5, 0.0]]])
    capture = SpeculativeSamplingMaskCapture(probs, torch.tensor([0]), max_top_k=1)
    output = capture.build_output(
        accept_tokens=torch.tensor([[2]]), accept_lens=torch.tensor([1])
    )
    assert output.statuses.item() == SamplingMaskStatus.INVALID


def test_unbounded_and_greedy_capture_still_work():
    probs = torch.ones(1, 2, 4) / 4
    for target in (probs, None):
        capture = SpeculativeSamplingMaskCapture(
            target_probs=target,
            batch_indices=torch.tensor([0]),
            max_top_k=4,
            support_capture_indices=torch.tensor([0]),
        )
        output = capture.build_output(
            accept_tokens=torch.tensor([[0, 1]]), accept_lens=torch.tensor([2])
        )
        assert (output.statuses == SamplingMaskStatus.OK).all()
        torch.testing.assert_close(
            output.support_logprobs.exp().sum(-1), torch.ones(1, 2)
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA sampling kernels"
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_cuda_mixed_batch_captures_complete_policy(monkeypatch, deterministic):
    ties, top_p = 65, 0.8
    monkeypatch.setattr(sampling_renorm, "renorm_deterministic", lambda: deterministic)
    info = _sampling_info([64, TOP_K_ALL], top_p, True)
    for name, value in vars(info).items():
        if isinstance(value, torch.Tensor):
            setattr(info, name, value.cuda())
    logits = torch.full((6, 128), -20.0, device="cuda")
    logits[:, :ties] = 0.0
    capture = SpeculativeSamplingMaskCapture.from_logits(
        info,
        next_token_logits=logits,
        draft_input=SimpleNamespace(max_top_k=TOP_K_ALL, uniform_top_k_value=None),
        draft_token_num=3,
        bs=2,
    )
    assert ((capture.target_probs[0] > 0).sum(-1) <= 64).all()
    expected = (logits[3:] / 0.7).softmax(-1)
    if top_p < 1:
        expected = dflash_utils._dflash_top_p_renorm_prob(
            expected, info.top_ps[1:].expand(3)
        )
    torch.testing.assert_close(capture.target_probs[1], expected)
    output = capture.build_output(
        accept_tokens=capture.target_probs.argmax(-1),
        accept_lens=torch.tensor([3, 1], device="cuda"),
    )
    assert (output.statuses == SamplingMaskStatus.OK).all()
    torch.testing.assert_close(
        output.support_logprobs.exp().sum(-1), torch.ones(1, 3, device="cuda")
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_dspark_top_p_capture_matches_acceptance(monkeypatch, device):
    from sglang.kernels.ops.speculative.dspark import dspark_accept

    info = _sampling_info([TOP_K_ALL], top_p=0.8, known_bound=True)
    info.facts = SamplingFacts(need_top_p=True, max_bounded_top_k=0)
    for name, value in vars(info).items():
        if isinstance(value, torch.Tensor):
            setattr(info, name, value.to(device))
    draft = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    logits = torch.full((2, 128), -30.0, device=device)
    logits[:, :3] = torch.tensor([1.0, 0.7, 0.0], device=device)
    monkeypatch.setattr(
        spec_sampling_mask,
        "get_exec",
        lambda: SimpleNamespace(features=SimpleNamespace(sampling_mask_max_tokens=2)),
    )
    monkeypatch.setattr(sampling_renorm, "renorm_deterministic", lambda: False)
    if device == "cpu":
        monkeypatch.setattr(
            dflash_utils, "_dflash_top_p_renorm_prob", top_p_normalize_probs_torch
        )

    class Captured(Exception):
        pass

    def verify(*, target_probs, **kwargs):
        capture = SpeculativeSamplingMaskCapture.from_logits(
            info,
            next_token_logits=logits,
            draft_input=draft,
            draft_token_num=2,
            bs=1,
        )
        torch.testing.assert_close(capture.target_probs, target_probs, rtol=0, atol=0)
        output = capture.build_output(
            accept_tokens=target_probs.argmax(-1),
            accept_lens=torch.tensor([2], device=device),
        )
        assert (output.statuses == SamplingMaskStatus.OK).all()
        assert (output.lengths == 2).all()
        raise Captured

    monkeypatch.setattr(dspark_accept, "chain_speculative_sampling_triton", verify)
    with (
        patch.object(
            dspark_accept.SoftmaxTemp,
            "execute",
            side_effect=AssertionError("different softmax"),
        ),
        pytest.raises(Captured),
    ):
        dspark_accept.AcceptSampling.execute(
            candidates=torch.tensor([[0, 1]], device=device),
            target_logits=logits,
            draft_probs=torch.zeros((1, 1, 128), device=device),
            sampling_info=info,
            draft_input=draft,
            gamma=1,
            verify_num_draft_tokens=2,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-x"]))
