"""Speculative verify target probabilities: selecting the top-k on the raw logits
and dividing only the selected values by the temperature must give the same
distribution as dividing the whole vocabulary first and running ``torch.topk``.

When several logits tie at a row's top-k boundary, which of them keep the mass
is chosen deterministically but may differ from ``torch.topk``; the kept count
and the probability values are the same."""

import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch
import torch.nn.functional as F

import sglang.kernels.ops.sampling.topk as topk_ops
from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.dflash_utils import (
    _adjust_top_p_for_top_k,
    _dflash_top_p_renorm_prob,
    build_speculative_verify_target_probs,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    _seeded_target_predictions,
    dspark_verify_target_probs,
)
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")
from sglang.test.verify_probs_utils import (
    _random_logits,
    _sampler_min_p,
)

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_DRAFT_TOKEN_NUM = 8


@pytest.fixture(autouse=True)
def _deterministic_renorm():
    override = get_context().override_server_args(
        tp_size=1, enable_deterministic_inference=True
    )
    override.install()
    yield
    override.restore()


def _skip_unsupported_top_p(device, need_top_p):
    # The top-p renormalization kernel is resolved for the accelerator only.
    if need_top_p and device == "cpu":
        pytest.skip("top-p renormalization needs the accelerator kernel")


def _case(device, logits, top_ks, *, need_top_p, seed, temperature=None):
    """Sampling params for ``len(top_ks)`` requests and the call kwargs."""
    bs = len(top_ks)
    g = torch.Generator(device=device).manual_seed(seed)
    if temperature is None:
        temperatures = 0.2 + 1.6 * torch.rand((bs,), generator=g, device=device)
    else:
        temperatures = torch.full((bs,), temperature, device=device)
    info = SimpleNamespace(
        temperatures=temperatures.view(-1, 1),
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=device),
        top_ps=0.5 + 0.5 * torch.rand((bs,), generator=g, device=device),
        facts=SamplingFacts(need_top_k=True, need_top_p=need_top_p),
        sampling_seeds=None,
    )
    uniform = top_ks[0] if len(set(top_ks)) == 1 else None
    return dict(
        next_token_logits=logits,
        sampling_info=info,
        draft_token_num=logits.shape[0] // bs,
        bs=bs,
        max_top_k=max(top_ks),
        uniform_top_k_value=uniform,
    )


def _reference(next_token_logits, sampling_info, draft_token_num, bs, max_top_k, **_):
    """The previous implementation: scale the whole vocabulary, then top-k."""
    info = sampling_info
    temperature = torch.repeat_interleave(info.temperatures, draft_token_num, dim=0)
    scaled = next_token_logits / temperature
    top_ks = torch.repeat_interleave(info.top_ks, draft_token_num, dim=0).long()
    top_vals, top_ids = torch.topk(scaled, k=max_top_k, dim=-1)
    ranks = torch.arange(max_top_k, device=scaled.device)[None, :]
    top_vals = top_vals.masked_fill(ranks >= top_ks[:, None], float("-inf"))
    top_probs = F.softmax(top_vals, dim=-1)
    if info.facts.need_top_p:
        top_ps = torch.repeat_interleave(info.top_ps, draft_token_num, dim=0)
        top_ps = _adjust_top_p_for_top_k(top_vals, scaled, top_ps[:, None])
        top_probs = _dflash_top_p_renorm_prob(top_probs, top_ps.squeeze(-1))
    probs = torch.zeros_like(scaled).scatter_(1, top_ids, top_probs)
    return probs.view(bs, draft_token_num, -1)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("need_top_p", [False, True])
@pytest.mark.parametrize(
    "vocab,top_ks",
    [
        (1000, [20, 20, 20, 20]),  # uniform top-k, no per-row mask
        (1000, [1, 20, 7, 64]),  # mixed, including a greedy row
        (151936, [1, 20, 7, 64]),
        (151936, [2048] * 4),
        (151936, [2049] * 4),
        (151936, [4096] * 4),
        (151936, [1, 4096, 2049, 20]),
    ],
)
def test_matches_full_vocab_temperature(device, need_top_p, vocab, top_ks):
    _skip_unsupported_top_p(device, need_top_p)
    rows = len(top_ks) * _DRAFT_TOKEN_NUM
    logits = _random_logits(device, rows, vocab, seed=vocab + max(top_ks))
    kwargs = _case(device, logits, top_ks, need_top_p=need_top_p, seed=max(top_ks))
    got = build_speculative_verify_target_probs(**kwargs)
    want = _reference(**kwargs)
    # Continuous random logits have no ties, so the selected sets agree and the
    # probabilities are computed from identical values.
    assert got.shape == want.shape and got.dtype == want.dtype
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    for i in (i for i, k in enumerate(top_ks) if k == 1):
        assert torch.equal(
            got[i].argmax(-1), logits.view(len(top_ks), -1, vocab)[i].argmax(-1)
        )
        assert torch.all(got[i].max(-1).values == 1)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("need_top_p", [False, True])
@pytest.mark.parametrize("top_ks", [[20] * 4, [1, 20, 2049, 5]])
def test_vocab_masked_rows(device, need_top_p, top_ks):
    """Grammar masks leave rows with fewer finite logits than k."""
    _skip_unsupported_top_p(device, need_top_p)
    rows, vocab = len(top_ks) * _DRAFT_TOKEN_NUM, 32000
    logits = _random_logits(device, rows, vocab, seed=3)
    g = torch.Generator(device=device).manual_seed(4)
    keep = torch.rand((rows, vocab), generator=g, device=device).argsort(-1)
    finite = torch.zeros_like(logits, dtype=torch.bool)
    for r in range(rows):
        finite[r, keep[r, : r % 15 + 1]] = True
    logits = logits.masked_fill(~finite, float("-inf"))
    kwargs = _case(device, logits, top_ks, need_top_p=need_top_p, seed=5)
    got = build_speculative_verify_target_probs(**kwargs)
    torch.testing.assert_close(got, _reference(**kwargs), rtol=0, atol=0)
    assert torch.all(got.view(rows, vocab)[~finite] == 0)


def _check_tied(got, want, logits, top_ks):
    """``got`` is an exact top-k distribution: the right count of kept ids per
    row, none of them below a dropped logit, and the reference probabilities."""
    rows, vocab = logits.shape
    got, want = got.view(rows, vocab), want.view(rows, vocab)
    row_k = torch.tensor(top_ks, device=logits.device).repeat_interleave(
        rows // len(top_ks)
    )
    kept = got > 0
    assert torch.equal(kept.sum(-1), row_k)
    min_kept = logits.masked_fill(~kept, float("inf")).min(-1).values
    max_dropped = logits.masked_fill(kept, float("-inf")).max(-1).values
    assert torch.all(min_kept >= max_dropped)
    torch.testing.assert_close(
        got.sort(-1, descending=True).values,
        want.sort(-1, descending=True).values,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("top_ks", [[20, 20], [3, 20], [1, 4096]])
def test_ties_at_the_k_boundary(device, top_ks):
    """Integer logits tie at every row's own boundary, also in a mixed batch
    where a row's k is below the selected max_top_k."""
    rows, vocab = len(top_ks) * _DRAFT_TOKEN_NUM, 50000
    g = torch.Generator(device=device).manual_seed(6)
    logits = torch.randint(0, 6, (rows, vocab), generator=g, device=device).float()
    kwargs = _case(device, logits, top_ks, need_top_p=False, seed=7)
    got = build_speculative_verify_target_probs(**kwargs)
    assert torch.equal(got, build_speculative_verify_target_probs(**kwargs))
    _check_tied(got, _reference(**kwargs), logits, top_ks)


@pytest.mark.parametrize("device", _DEVICES)
def test_ties_created_by_the_temperature(device):
    """Two logits one ulp apart can round to one value after the division.
    Selecting on the raw logits keeps the larger one, a valid top-k of the
    scaled logits, with the reference probabilities."""
    vocab, k, temperature = 4096, 8, 3.7
    # A tensor, not a Python scalar: CUDA multiplies by the reciprocal of a
    # scalar divisor, which rounds differently from the verify path.
    t = torch.full((1,), temperature, device=device)
    x = torch.tensor(1.9999, device=device)
    for _ in range(4096):
        y = torch.nextafter(x, x + 1)
        if x / t == y / t:
            break
        x = y
    assert x / t == y / t
    logits = _random_logits(device, 2, vocab, seed=8).clamp(max=1.0)
    logits[:, : k - 1] = torch.arange(10.0, 10.0 + k - 1, device=device)
    logits[:, 100], logits[:, 101] = y, x  # compete for the k-th place
    kwargs = _case(
        device, logits, [k], need_top_p=False, seed=9, temperature=temperature
    )
    got = build_speculative_verify_target_probs(**kwargs)
    want = _reference(**kwargs)
    _check_tied(got, want, logits / t, [k])
    assert torch.all((got.view(2, vocab)[:, 100:102] > 0).sum(-1) == 1)


@pytest.mark.parametrize("device", _DEVICES)
def test_torch_fallback(device, monkeypatch):
    monkeypatch.setattr(topk_ops, "_flashinfer_top_k", None)
    need_top_p = device != "cpu"
    top_ks = [5, 2049, 1]
    logits = _random_logits(device, 3 * _DRAFT_TOKEN_NUM, 32000, seed=11)
    kwargs = _case(device, logits, top_ks, need_top_p=need_top_p, seed=12)
    got = build_speculative_verify_target_probs(**kwargs)
    torch.testing.assert_close(got, _reference(**kwargs), rtol=0, atol=0)


def _dspark_accept_target_probs(logits, sampling_info, *, bs, width):
    """The distribution DSpark's accept hands its sampling kernel."""

    class _Stop(Exception):
        pass

    seen = []

    def sample(*, target_probs, **_):
        seen.append(target_probs)
        raise _Stop

    device, vocab = logits.device, logits.shape[-1]
    with (
        patch.object(dspark_accept, "chain_speculative_sampling_triton", sample),
        pytest.raises(_Stop),
    ):
        dspark_accept.accept_sampling(
            candidates=torch.zeros((bs, width), dtype=torch.int64, device=device),
            target_logits=logits,
            draft_probs=torch.zeros((bs, width - 1, vocab), device=device),
            sampling_info=sampling_info,
            draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
            gamma=width - 1,
            verify_num_draft_tokens=width,
        )
    return seen[0]


def test_dspark_accept_min_p_does_not_depend_on_the_batch():
    """A min-p request verifies against the same filtered distribution alone and
    batched with a top-k request (DSpark's accept, also DFlash's selector draft)."""
    # The accept picks its kernels by platform, not by tensor device.
    device = _DEVICES[-1]
    width, vocab = 3, 16
    # Unit-scale logits, so min-p keeps several tokens per row.
    logits = _random_logits(device, 2 * width, vocab, seed=41) / 4

    def verify_target_probs(bs):
        info = SimpleNamespace(
            temperatures=torch.ones((bs, 1), device=device),
            top_ks=torch.tensor([TOP_K_ALL, 4][:bs], dtype=torch.int32, device=device),
            top_ps=torch.ones(bs, device=device),
            min_ps=torch.tensor([0.2, 0.0][:bs], device=device),
            facts=SamplingFacts(need_top_k=bs == 2, need_min_p=True),
            sampling_seeds=None,
        )
        return _dspark_accept_target_probs(
            logits[: bs * width], info, bs=bs, width=width
        )[0]

    alone, batched = verify_target_probs(1), verify_target_probs(2)
    want = _sampler_min_p(
        torch.softmax(logits[:width], dim=-1), torch.full((width,), 0.2, device=device)
    )
    for got in (alone, batched):
        assert torch.equal(got > 0, want > 0)
        torch.testing.assert_close(got, want)


def test_dspark_capture_describes_the_top_p_accept():
    """DSpark's accept and the capture compute a top-p-only distribution
    separately; a captured logprob must be the log of what the accept drew from."""
    device = _DEVICES[-1]
    _skip_unsupported_top_p(device, True)
    bs, width, temperature = 2, 3, 0.9
    probs = torch.tensor([0.4, 0.3, 0.2, 0.1], device=device)
    rows = torch.stack([probs.roll(shift) for shift in range(bs * width)])
    logits = rows.log() * temperature
    info = SimpleNamespace(
        temperatures=torch.full((bs, 1), temperature, device=device),
        top_ps=torch.tensor([0.65, 0.85], device=device),
        facts=SamplingFacts(need_top_p=True),
        sampling_seeds=None,
        sampling_mask_batch_indices=torch.arange(bs, device=device),
        sampling_support_logprobs_capture_indices=None,
        sampling_mask_top_ks=[1] * bs,
    )
    drawn = _dspark_accept_target_probs(logits, info, bs=bs, width=width)
    assert (drawn > 0).sum(-1).tolist() == [[2] * width, [3] * width]

    capture = SpeculativeSamplingMaskCapture.from_logits(
        info,
        next_token_logits=logits,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        draft_token_num=width,
        bs=bs,
    )
    # A token outside the nucleus is -inf on both sides.
    for token in range(probs.numel()):
        output = capture.build_output(
            accept_tokens=torch.full((bs, width), token, device=device),
            accept_lens=torch.full((bs,), width, device=device),
        )
        torch.testing.assert_close(output.selected_logprobs, drawn[..., token].log())


@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("device", _DEVICES)
def test_capture_rebuilds_only_the_captured_rows(device, seeded):
    top_ks, top_ps = [5, 2049, 20, 64], [1.0, 0.9, 1.0, 0.7]
    bs, vocab = len(top_ks), 32000
    need_top_p = device != "cpu"
    info = SamplingBatchInfo(
        vocab_size=vocab,
        temperatures=torch.tensor([[0.5], [0.8], [1.0], [1.3]], device=device),
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=device),
        top_ps=torch.tensor(top_ps if need_top_p else [1.0] * bs, device=device),
        min_ps=torch.zeros(bs, device=device),
        sampling_seeds=torch.arange(bs, device=device) if seeded else None,
        sampling_mask_top_ks=[0] * bs,
        facts=SamplingFacts(
            need_top_k=True,
            need_top_p=need_top_p,
            top_p_one_skips_renorm=need_top_p,
            max_top_k=max(top_ks),
            seeded=seeded,
        ),
    )
    logits = _random_logits(device, bs * _DRAFT_TOKEN_NUM, vocab, seed=59)

    def capture(rows):
        return SpeculativeSamplingMaskCapture.from_logits(
            msgspec.structs.replace(
                info, sampling_mask_batch_indices=torch.tensor(rows, device=device)
            ),
            next_token_logits=logits,
            draft_input=SimpleNamespace(
                max_top_k=max(top_ks), uniform_top_k_value=None
            ),
            draft_token_num=_DRAFT_TOKEN_NUM,
            bs=bs,
            build_target_probs=dspark_verify_target_probs,
        ).target_probs

    rows = [1, 3]
    torch.testing.assert_close(capture(rows), capture(list(range(bs)))[rows])


def test_dspark_accept_and_capture_keep_the_tail_of_a_top_p_one_row():
    """The top-p kernel rounds the tail of a ``top_p=1`` row away."""
    device = _DEVICES[-1]
    _skip_unsupported_top_p(device, True)
    bs, width, vocab = 8, 4, 128256
    logits = _random_logits(device, bs * width, vocab, seed=53) / 4
    info = SimpleNamespace(
        temperatures=torch.ones((bs, 1), device=device),
        top_ps=torch.tensor([1.0] * (bs - 1) + [0.9], device=device),
        facts=SamplingFacts(need_top_p=True, top_p_one_skips_renorm=True),
        sampling_seeds=None,
    )
    drawn = _dspark_accept_target_probs(logits, info, bs=bs, width=width)
    captured = dspark_verify_target_probs(
        next_token_logits=logits, sampling_info=info, draft_token_num=width, bs=bs
    )
    for probs in (drawn, captured):
        assert torch.all(probs[:-1] > 0)
        assert torch.any(probs[-1] == 0)
    torch.testing.assert_close(drawn, captured)


@pytest.mark.skipif(not is_cuda(), reason="the seeded accept is CUDA only")
@pytest.mark.parametrize("top_k, top_p, kept", [(TOP_K_ALL, 0.3, 1), (2, 1.0, 2)])
def test_dspark_capture_cuts_ties_like_the_seeded_draw(top_k, top_p, kept):
    """Three tokens tie for the largest logit and the filter keeps ``kept`` of them."""
    bs, width, vocab = 64, 3, 32000
    logits = torch.zeros((bs * width, vocab), device="cuda")
    logits[:, [7, 900, 31000]] = 30.0
    info = SimpleNamespace(
        temperatures=torch.ones((bs, 1), device="cuda"),
        top_ks=torch.full((bs,), top_k, dtype=torch.int32, device="cuda"),
        top_ps=torch.full((bs,), top_p, device="cuda"),
        min_ps=torch.zeros(bs, device="cuda"),
        facts=SamplingFacts(
            need_top_k=top_k != TOP_K_ALL,
            need_top_p=top_p < 1,
            max_top_k=None if top_k == TOP_K_ALL else top_k,
            seeded=True,
        ),
        sampling_seeds=torch.arange(bs, device="cuda"),
        sampling_mask_batch_indices=torch.arange(bs, device="cuda"),
        sampling_support_logprobs_capture_indices=None,
        sampling_mask_top_ks=[0] * bs,
    )
    drawn = _seeded_target_predictions(
        logits, info, torch.arange(bs, device="cuda"), width
    )
    output = SpeculativeSamplingMaskCapture.from_logits(
        info,
        next_token_logits=logits,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        draft_token_num=width,
        bs=bs,
        build_target_probs=dspark_verify_target_probs,
    ).build_output(
        accept_tokens=drawn.long(),
        accept_lens=torch.full((bs,), width, device="cuda"),
    )
    want = torch.full((bs, width), -math.log(kept), device="cuda")
    torch.testing.assert_close(output.selected_logprobs, want, rtol=0, atol=1e-5)


@pytest.mark.skipif(not is_cuda(), reason="the seeded accept is CUDA only")
def test_dspark_capture_keeps_the_tail_of_an_unfiltered_seeded_draw():
    """In some rows the first two probabilities round to a sum above 1, yet the draw
    can still return the third token."""
    bs, width, vocab = 1024, 4, 3
    logits = torch.zeros((bs * width, vocab), device="cuda")
    logits[:, 1] = -torch.linspace(1, 5, bs * width, device="cuda")
    logits[:, 2] = -19
    info = SimpleNamespace(
        temperatures=torch.ones((bs, 1), device="cuda"),
        top_ks=torch.full((bs,), TOP_K_ALL, dtype=torch.int32, device="cuda"),
        top_ps=torch.ones(bs, device="cuda"),
        min_ps=torch.zeros(bs, device="cuda"),
        facts=SamplingFacts(seeded=True),
    )
    probs = dspark_verify_target_probs(
        next_token_logits=logits, sampling_info=info, draft_token_num=width, bs=bs
    )
    want = torch.softmax(logits, dim=-1).view(bs, width, vocab)
    assert (want.cumsum(dim=-1)[..., 1] > 1).any()
    assert torch.all(probs[..., 2] > 0)
    torch.testing.assert_close(probs, want)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
