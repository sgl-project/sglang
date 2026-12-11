"""The rules the vision `auto` backend obeys: a candidate replaces the platform
default only when it is clearly faster back to back and no slower on the GPU,
each shape bucket is decided once for every layer of that shape, and calls no
other kernel could take stay on the default. Timing is stubbed so the rules, not
the GPU, are under test.
"""

import sys

import pytest
import torch

from sglang.srt.layers.attention import vision, vision_auto
from sglang.srt.layers.attention.measured_choice import Timing, choose_fastest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HEADS, HEAD_DIM = 2, 8


def _choose(timings: dict[str, Timing], outputs: dict[str, torch.Tensor] = None):
    reference = torch.ones(4)
    outputs = outputs or {}
    return choose_fastest(
        incumbent="default",
        runs={
            label: (lambda label=label: outputs.get(label, reference))
            for label in timings
        },
        timer=lambda runs, incumbent: {label: timings[label] for label in runs},
    ).winner


def test_a_candidate_slower_on_the_gpu_or_not_faster_back_to_back_stays_out():
    assert (
        _choose({"default": Timing(1.0, 1.0), "host_light": Timing(0.5, 1.05)})
        == "default"
    )
    assert (
        _choose({"default": Timing(1.0, 1.0), "gpu_light": Timing(1.0, 0.5)})
        == "default"
    )


def test_the_default_stays_without_a_clear_gain():
    assert _choose({"default": Timing(1.0, 1.0), "close": Timing(0.99, 0.99)}) == (
        "default"
    )


def test_the_candidate_with_the_largest_safe_gain_wins():
    winner = _choose(
        {
            "default": Timing(1.0, 1.0),
            "host_only": Timing(0.5, 1.0),
            "both": Timing(0.7, 0.7),
            "gpu_slower": Timing(0.3, 1.01),
        }
    )
    assert winner == "both"


def test_a_faster_candidate_that_disagrees_or_raises_is_skipped():
    def explode():
        raise RuntimeError("unsupported here")

    measurement = choose_fastest(
        incumbent="default",
        runs={
            "default": lambda: torch.ones(4),
            "wrong": lambda: torch.ones(4) * 5,
            "broken": explode,
        },
        timer=lambda runs, incumbent: {
            label: Timing(1.0, 1.0) if label == "default" else Timing(0.1, 0.1)
            for label in runs
        },
    )
    assert measurement.winner == "default"
    assert set(measurement.rejected) == {"wrong", "broken"}


def test_a_hopeless_candidate_is_dropped_but_the_default_is_timed_every_round():
    timed = []
    costs = {
        "default": Timing(3.0, 3.0),
        "fast": Timing(1.0, 1.0),
        "close": Timing(1.1, 1.1),
        "hopeless": Timing(2.0, 2.0),
    }

    def timer(runs, incumbent):
        timed.extend(runs)
        return {label: costs[label] for label in runs}

    measurement = choose_fastest(
        incumbent="default",
        runs={label: (lambda: torch.ones(4)) for label in costs},
        timer=timer,
    )
    assert measurement.winner == "fast"
    assert timed.count("hopeless") == 1
    assert timed.count("default") == timed.count("fast") == timed.count("close") == 3


def test_a_failed_timing_keeps_the_default():
    def timer(runs, incumbent):
        raise torch.OutOfMemoryError("timing")

    measurement = choose_fastest(
        incumbent="default",
        runs={"default": lambda: torch.ones(4), "fast": lambda: torch.ones(4)},
        timer=timer,
    )
    assert measurement.winner == "default"


class _Stub(torch.nn.Module):
    """A backend whose cost is a function of the call's token count."""

    cost = staticmethod(lambda tokens: 1.0)

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, q, k, v, **kwargs):
        return q * 1.0

    def timing(self, call) -> Timing:
        cost = self.cost(call["q"].shape[0])
        return Timing(cost, cost)


class _Default(_Stub):
    pass


class _GoodOnLongCalls(_Stub):
    cost = staticmethod(lambda tokens: 0.5 if tokens > 1024 else 1.5)


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "default", _Default)
    monkeypatch.setitem(vision_auto._IMPL, "long", _GoodOnLongCalls)
    monkeypatch.setattr(
        vision_auto, "candidate_backends", lambda incumbent, head_dim: ["long"]
    )
    monkeypatch.setattr(vision_auto, "_DECISIONS", {})
    monkeypatch.setattr(vision_auto, "_WARMED_UP", set())
    monkeypatch.setattr(vision_auto, "_WARMUP_LAYOUTS", ())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    timed = []

    def time_round(runs, incumbent):
        timings = {}
        for label, run in runs.items():
            timed.append(type(run.func.__self__).__name__)
            timings[label] = run.func.__self__.timing(run.keywords)
        return timings

    monkeypatch.setattr(vision_auto, "time_round", time_round)
    return timed


def _auto():
    return vision_auto.VisionAutoAttention(
        incumbent="default", head_dim=HEAD_DIM, num_heads=HEADS, num_kv_heads=HEADS
    )


def _call(lengths: list[int], **overrides):
    tokens = sum(lengths)
    qkv = torch.randn(tokens, 3, HEADS, HEAD_DIM)
    q, k, v = qkv.unbind(1)
    cu_seqlens = torch.tensor([0, *lengths]).cumsum(0).to(torch.int32)
    metadata = vision.prepare_vision_attention_metadata(
        cu_seqlens,
        device=torch.device("cpu"),
        max_seqlen=max(lengths),
        actual_seq_lengths_cpu=cu_seqlens[1:].tolist(),
    )
    call = dict(
        q=q.to(torch.bfloat16),
        k=k.to(torch.bfloat16),
        v=v.to(torch.bfloat16),
        cu_seqlens=metadata.cu_seqlens,
        bsz=tokens,
        seq_len=1,
        softmax_scale=None,
        forward_metadata=metadata,
        attention_mask=None,
        window_size=(-1, -1),
        s_aux=None,
    )
    return {**call, **overrides}


def _chosen(auto, call):
    return vision_auto._DECISIONS[auto._bucket_key(dict(call))]


def test_each_shape_bucket_gets_its_own_winner(stubbed):
    auto = _auto()
    small, large = _call([256]), _call([1936] * 4)
    auto.forward(**small)
    auto.forward(**large)
    assert _chosen(auto, small) == "default"
    assert _chosen(auto, large) == "long"


def test_a_bucket_is_timed_once_for_every_layer_of_its_shape(stubbed):
    first_layer, second_layer = _auto(), _auto()
    first_layer.forward(**_call([1936] * 4))
    timed = len(stubbed)
    second_layer.forward(**_call([1936] * 4))
    first_layer.forward(**_call([1900] * 4))  # same bucket
    assert len(stubbed) == timed


def test_masked_calls_stay_on_the_default_untimed(stubbed):
    auto = _auto()
    call = _call([1936] * 4, attention_mask=torch.ones(1, dtype=torch.bool))
    auto.forward(**call)
    assert stubbed == []
    assert vision_auto._DECISIONS == {}


def test_the_first_call_of_a_layer_shape_times_the_representative_layouts(
    stubbed, monkeypatch
):
    monkeypatch.setattr(vision_auto, "_WARMUP_LAYOUTS", ((256, 1), (1024, 4)))
    auto = _auto()
    auto.forward(**_call([256]))
    decided = {key[1:3] for key in vision_auto._DECISIONS}
    assert decided == {(8, 8), (10, 12)}
    assert _chosen(auto, _call([1024] * 4)) == "long"


def test_synthetic_layouts_keep_the_packed_qkv_strides():
    q, k, v = torch.randn(5, 3, HEADS, HEAD_DIM).unbind(1)
    synthetic = vision_auto._synthetic_like((q, k, v), 64)
    for real, fake in zip((q, k, v), synthetic):
        assert fake.shape == (64, HEADS, HEAD_DIM)
        assert fake.stride() == real.stride()
    assert len({t.untyped_storage().data_ptr() for t in synthetic}) == 1


def test_auto_measures_against_the_platform_default(monkeypatch):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (12, 0))
    assert vision._default_backend("auto") == "triton_attn"
    assert vision._default_backend(None) == "triton_attn"
    assert vision._default_backend("sdpa") == "sdpa"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
