"""Speculative verify target probabilities: selecting the top-k on the raw logits
and dividing only the selected values by the temperature must give the same
distribution as dividing the whole vocabulary first and running ``torch.topk``.

When several logits tie at a row's top-k boundary, which of them keep the mass
is chosen deterministically but may differ from ``torch.topk``; the kept count
and the probability values are the same."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import sglang.kernels.ops.sampling.topk as topk_ops
from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.layers import sampling_renorm
from sglang.srt.layers.sampler import top_k_top_p_min_p_filter_sorted_probs_torch
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative import dflash_utils, eagle_utils
from sglang.srt.speculative.dflash_utils import (
    _adjust_top_p_for_top_k,
    _dflash_top_p_renorm_prob,
    _verify_softmax,
    build_speculative_verify_target_probs,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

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


def _random_logits(device, rows, vocab, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return 4.0 * torch.randn((rows, vocab), generator=g, device=device)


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


def _sampler_min_p(probs, min_ps):
    """The sampler's min-p over already truncated probabilities, renormalized."""
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    top_k_top_p_min_p_filter_sorted_probs_torch(
        probs_sort,
        top_ks=torch.full_like(min_ps, probs.shape[-1], dtype=torch.int64),
        # Above 1: top-p cuts nothing, even where the cumulative sum rounds past 1.
        top_ps=torch.full_like(min_ps, 2.0),
        min_ps=min_ps,
        need_min_p_sampling=True,
    )
    filtered = torch.zeros_like(probs).scatter_(1, probs_idx, probs_sort)
    return filtered / filtered.sum(dim=-1, keepdim=True)


def test_eagle_dense_verify_applies_min_p():
    bs, width, vocab = 2, 3, 16
    probs = torch.softmax(_random_logits("cpu", bs * width, vocab, seed=31), dim=-1)
    info = SimpleNamespace(
        facts=SamplingFacts(need_min_p=True),
        min_ps=torch.tensor([0.2, 0.0]),
        temperatures=torch.ones((bs, 1)),
        sampling_seeds=None,
        penalties=None,
        logit_bias=None,
    )
    verify_input = SimpleNamespace(
        draft_token_num=width,
        max_tree_depth=width,
        tree_topk=1,
        draft_token=torch.zeros(bs * width, dtype=torch.int64),
        retrieve_index=torch.arange(bs * width).view(bs, width),
        retrieve_next_token=torch.tensor([[1, 2, -1]] * bs),
        retrieve_next_sibling=torch.full((bs, width), -1),
        draft_probs=None,
    )
    batch = SimpleNamespace(
        device="cpu",
        seq_lens=torch.tensor([4, 4]),
        sampling_info=info,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )
    logits_output = SimpleNamespace(
        next_token_logits=probs.log(), next_token_logits_vocab_shard=None
    )

    class _Stop(Exception):
        pass

    seen = []

    def sample(*, target_probs, **_):
        seen.append(target_probs.view(bs * width, vocab))
        raise _Stop

    with (
        patch.object(eagle_utils, "_is_cpu", False),
        patch.object(eagle_utils, "tree_speculative_sampling_target_only", sample),
        pytest.raises(_Stop),
    ):
        eagle_utils.eagle_sample(
            verify_input,
            batch,
            logits_output,
            logits_output.next_token_logits,
            info,
            watermark=False,
        )
    want = _sampler_min_p(probs, torch.repeat_interleave(info.min_ps, width))
    assert torch.equal(seen[0] > 0, want > 0)
    torch.testing.assert_close(seen[0], want)


def test_dspark_accept_min_p_does_not_depend_on_the_batch():
    """A min-p request verifies against the same filtered distribution alone and
    batched with a top-k request (DSpark's accept, also DFlash's selector draft)."""
    # The accept picks its kernels by platform, not by tensor device.
    device = _DEVICES[-1]
    width, vocab = 3, 16
    # Unit-scale logits, so min-p keeps several tokens per row.
    logits = _random_logits(device, 2 * width, vocab, seed=41) / 4

    class _Stop(Exception):
        pass

    def verify_target_probs(bs):
        info = SimpleNamespace(
            temperatures=torch.ones((bs, 1), device=device),
            top_ks=torch.tensor([TOP_K_ALL, 4][:bs], dtype=torch.int32, device=device),
            top_ps=torch.ones(bs, device=device),
            min_ps=torch.tensor([0.2, 0.0][:bs], device=device),
            facts=SamplingFacts(need_top_k=bs == 2, need_min_p=True),
            sampling_seeds=None,
        )
        seen = []

        def sample(*, target_probs, **_):
            seen.append(target_probs)
            raise _Stop

        with (
            patch.object(dspark_accept, "chain_speculative_sampling_triton", sample),
            pytest.raises(_Stop),
        ):
            dspark_accept.accept_sampling(
                candidates=torch.zeros((bs, width), dtype=torch.int64, device=device),
                target_logits=logits[: bs * width],
                draft_probs=torch.zeros((bs, width - 1, vocab), device=device),
                sampling_info=info,
                draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
                gamma=width - 1,
                verify_num_draft_tokens=width,
            )
        return seen[0][0]

    alone, batched = verify_target_probs(1), verify_target_probs(2)
    want = _sampler_min_p(
        torch.softmax(logits[:width], dim=-1), torch.full((width,), 0.2, device=device)
    )
    for got in (alone, batched):
        assert torch.equal(got > 0, want > 0)
        torch.testing.assert_close(got, want)


class _FakeCudaTensor:
    def __init__(self, tensor: torch.Tensor):
        self._t = tensor
        self.is_cuda = True
        self.ndim = tensor.ndim
        self.dtype = tensor.dtype
        self.shape = tensor.shape
        self.device = tensor.device

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    def __truediv__(self, other):
        return self._t / other


def test_dflash_top_p_renorm_uses_shared_determinism_policy(monkeypatch):
    """DFlash top-p verify routes directly through sampling_renorm's shared policy."""
    det_calls = []
    fast_calls = []
    det_out = torch.tensor([[1.0, 0.0]])
    fast_out = torch.tensor([[0.0, 1.0]])

    def fake_fi_top_p(probs, top_p, *, is_deterministic=False):
        det_calls.append((probs, top_p, is_deterministic))
        return det_out

    def fake_platform_top_p(probs, top_p):
        fast_calls.append((probs, top_p))
        return fast_out

    monkeypatch.setattr(
        dflash_utils, "top_p_renorm_prob", sampling_renorm._top_p_renorm_prob
    )
    monkeypatch.setattr(sampling_renorm, "_FI_TOP_P_DETERMINISTIC", True)
    monkeypatch.setattr(
        sampling_renorm,
        "_flashinfer_sampling",
        SimpleNamespace(top_p_renorm_probs=fake_fi_top_p),
    )
    monkeypatch.setattr(
        sampling_renorm,
        "_platform",
        SimpleNamespace(top_p_renorm_prob=fake_platform_top_p),
    )

    probs = _FakeCudaTensor(torch.full((2, 8), 0.125, dtype=torch.float32))
    top_ps = torch.tensor([0.9, 0.8], dtype=torch.float32)

    with get_context().override_server_args(
        tp_size=1, enable_deterministic_inference=True
    ):
        assert _dflash_top_p_renorm_prob(probs, top_ps) is det_out
    assert len(det_calls) == 1 and det_calls[0][2] is True
    assert not fast_calls

    det_calls.clear()
    with get_context().override_server_args(
        tp_size=2, enable_deterministic_inference=False
    ):
        assert _dflash_top_p_renorm_prob(probs, top_ps) is det_out
    assert len(det_calls) == 1 and det_calls[0][2] is True
    assert not fast_calls

    det_calls.clear()
    with get_context().override_server_args(
        tp_size=1, enable_deterministic_inference=False
    ):
        assert _dflash_top_p_renorm_prob(probs, top_ps) is fast_out
    assert len(fast_calls) == 1
    assert not det_calls

    fast_calls.clear()
    with get_context().override_server_args(
        tp_size=8,
        attn_dp_size=8,
        enable_deterministic_inference=False,
    ):
        assert _dflash_top_p_renorm_prob(probs, top_ps) is fast_out
    assert len(fast_calls) == 1
    assert not det_calls


def test_verify_softmax_ergo_fast_path_and_fallback(monkeypatch):
    """Ergo SM103 2D FP32 logits use FlashInfer softmax; ineligible inputs fall back."""
    raw = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.5]], dtype=torch.float32)
    logits = _FakeCudaTensor(raw)
    temps = torch.tensor([[0.5], [1.5]], dtype=torch.float16)
    expected = F.softmax(raw / temps, dim=-1)

    fi_calls = []

    def fake_fi_softmax(x, *, temperature):
        fi_calls.append((x, temperature))
        return F.softmax(x._t / temperature.unsqueeze(-1), dim=-1)

    ergo_cfg = SimpleNamespace(hf_config=SimpleNamespace(model_type="ergo"))
    dflash_utils._ergo_fast_probs_device_supported.cache_clear()
    try:
        monkeypatch.setattr(dflash_utils, "_flashinfer_softmax", fake_fi_softmax)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 3))
        monkeypatch.setattr(dflash_utils, "process_model_config", lambda: ergo_cfg)

        with get_context().override_server_args(model_path="ergo-test"):
            out = _verify_softmax(logits, temps)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(out.sum(dim=-1), torch.ones(2))
            assert len(fi_calls) == 1
            assert fi_calls[0][1].shape == (2,)
            assert fi_calls[0][1].dtype == torch.float32
            assert fi_calls[0][1].is_contiguous()

            monkeypatch.setattr(
                dflash_utils,
                "_flashinfer_softmax",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    TypeError("unsupported signature")
                ),
            )
            torch.testing.assert_close(_verify_softmax(logits, temps), expected)

        fi_calls.clear()
        monkeypatch.setattr(dflash_utils, "_flashinfer_softmax", fake_fi_softmax)
        monkeypatch.setattr(
            dflash_utils,
            "process_model_config",
            lambda: (_ for _ in ()).throw(OSError("dummy is not a local folder")),
        )
        with get_context().override_server_args(model_path="dummy"):
            torch.testing.assert_close(_verify_softmax(logits, temps), expected)
        assert not fi_calls

        monkeypatch.setattr(
            dflash_utils,
            "process_model_config",
            lambda: SimpleNamespace(hf_config=SimpleNamespace(model_type="llama")),
        )
        with get_context().override_server_args(model_path="llama-test"):
            torch.testing.assert_close(_verify_softmax(logits, temps), expected)
        assert not fi_calls

        dflash_utils._ergo_fast_probs_device_supported.cache_clear()
        monkeypatch.setattr(dflash_utils, "process_model_config", lambda: ergo_cfg)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
        with get_context().override_server_args(model_path="ergo-sm90"):
            torch.testing.assert_close(_verify_softmax(logits, temps), expected)
        assert not fi_calls
    finally:
        dflash_utils._ergo_fast_probs_device_supported.cache_clear()


def test_verify_softmax_caches_model_and_device_decision_per_context(monkeypatch):
    """Non-Ergo and Ergo runners resolve device capability once and model config per config."""
    raw = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.5]], dtype=torch.float32)
    logits = _FakeCudaTensor(raw)
    temps = torch.tensor([[0.5], [1.5]], dtype=torch.float32)
    expected = F.softmax(raw / temps, dim=-1)

    cap_calls = 0
    cfg_calls = 0
    fi_calls = 0
    model_type = "llama"

    def fake_capability(_dev):
        nonlocal cap_calls
        cap_calls += 1
        return (10, 0)

    def fake_model_config():
        nonlocal cfg_calls
        cfg_calls += 1
        return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))

    def fake_fi_softmax(x, *, temperature):
        nonlocal fi_calls
        fi_calls += 1
        return F.softmax(x._t / temperature.unsqueeze(-1), dim=-1)

    dflash_utils._ergo_fast_probs_device_supported.cache_clear()
    try:
        monkeypatch.setattr(dflash_utils, "_flashinfer_softmax", fake_fi_softmax)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", fake_capability)
        monkeypatch.setattr(dflash_utils, "process_model_config", fake_model_config)

        with get_context().override_server_args(model_path="non-ergo-b200"):
            for _ in range(4):
                torch.testing.assert_close(_verify_softmax(logits, temps), expected)
            assert cap_calls == 1
            assert cfg_calls == 1
            assert fi_calls == 0

            model_type = "ergo"
            get_context().override("test_reload", model_path="ergo-b200")
            for _ in range(4):
                torch.testing.assert_close(_verify_softmax(logits, temps), expected)
            assert cap_calls == 1
            assert cfg_calls == 2
            assert fi_calls == 4
    finally:
        dflash_utils._ergo_fast_probs_device_supported.cache_clear()


def test_verify_softmax_caches_unsupported_device_before_model_lookup(monkeypatch):
    """Unsupported GPUs cache capability and return before reading model or resources."""
    raw = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.5]], dtype=torch.float32)
    logits = _FakeCudaTensor(raw)
    temps = torch.tensor([[0.5]], dtype=torch.float32)
    expected = F.softmax(raw / temps.repeat_interleave(2, dim=0), dim=-1).view(1, 2, 3)

    cap_calls = 0
    fi_calls = 0

    def fake_capability(_dev):
        nonlocal cap_calls
        cap_calls += 1
        return (9, 0)

    def fake_fi_softmax(*_a, **_kw):
        nonlocal fi_calls
        fi_calls += 1
        raise AssertionError("FlashInfer softmax must not run on SM90")

    def fail_lookup(*_a, **_kw):
        raise AssertionError("unsupported GPU must return before model/resource lookup")

    dflash_utils._ergo_fast_probs_device_supported.cache_clear()
    try:
        monkeypatch.setattr(dflash_utils, "_flashinfer_softmax", fake_fi_softmax)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", fake_capability)
        monkeypatch.setattr(dflash_utils, "get_context", fail_lookup)
        monkeypatch.setattr(dflash_utils, "get_model", fail_lookup)
        monkeypatch.setattr(dflash_utils, "get_resources", fail_lookup)
        monkeypatch.setattr(dflash_utils, "process_model_config", fail_lookup)
        monkeypatch.setattr(
            dflash_utils, "_dflash_top_p_renorm_prob", lambda probs, _top_ps: probs
        )

        info = SimpleNamespace(
            temperatures=temps,
            top_ps=torch.tensor([0.9], dtype=torch.float32),
            facts=SamplingFacts(need_top_k=False, need_top_p=True),
            sampling_seeds=None,
        )
        for _ in range(4):
            got = build_speculative_verify_target_probs(
                next_token_logits=logits,
                sampling_info=info,
                draft_token_num=2,
                bs=1,
            )
            torch.testing.assert_close(got, expected)
        assert cap_calls == 1
        assert fi_calls == 0
    finally:
        dflash_utils._ergo_fast_probs_device_supported.cache_clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
