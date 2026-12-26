"""The rules the vision `auto` backend obeys: a candidate replaces the platform
default only when it is clearly faster back to back and no slower on the GPU, at
the call and at the bucket's extremes, and repays any per-shape compile within a
forward; each shape bucket is decided once for every layer of that shape, only
in a layer shape's first forward; and calls no other kernel could take stay on
the default. Timing is stubbed so the rules, not the GPU, are under test.
"""

import sys

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import measured_choice, vision, vision_auto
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
    """A backend whose cost is a function of the call's token count, and whose
    first call of a new shape costs ``compile_ms`` more."""

    cost = staticmethod(lambda tokens: 1.0)
    compile_ms = 0.0

    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, q, k, v, **kwargs):
        return q * 1.0

    def timing(self, call) -> Timing:
        cost = self.cost(call["q"].shape[0])
        return Timing(cost, cost)

    def first_ms(self, call) -> float:
        return self.timing(call).wall_ms + self.compile_ms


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
    for name, empty in (("_DECISIONS", {}), ("_STATES", {}), ("_LAYER_SHAPES", {})):
        monkeypatch.setattr(vision_auto, name, empty)
    monkeypatch.setattr(vision_auto, "_last_choice", (None,) * 4)
    monkeypatch.setattr(vision_auto, "_WARMUP_LAYOUTS", ())
    monkeypatch.setattr(vision_auto, "_fits", lambda call, **kwargs: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        measured_choice,
        "_first_call",
        lambda run: (run(), run.func.__self__.first_ms(run.keywords)),
    )
    with envs.SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR.override(""):
        vision_auto._disk_cache.cache_clear()
        timed = []

        def time_round(runs, incumbent):
            timings = {}
            for label, run in runs.items():
                timed.append((type(run.func.__self__).__name__, run.keywords))
                timings[label] = run.func.__self__.timing(run.keywords)
            return timings

        monkeypatch.setattr(vision_auto, "time_round", time_round)
        yield timed
    vision_auto._disk_cache.cache_clear()


def _auto():
    return vision_auto.VisionAutoAttention(
        incumbent="default", head_dim=HEAD_DIM, num_heads=HEADS, num_kv_heads=HEADS
    )


def _call(
    lengths: list[int], metadata_type=vision.VisionAttentionMetadata, **overrides
):
    tokens = sum(lengths)
    qkv = torch.randn(tokens, 3, HEADS, HEAD_DIM)
    q, k, v = qkv.unbind(1)
    cu_seqlens = torch.tensor([0, *lengths]).cumsum(0).to(torch.int32)
    metadata = metadata_type.for_layout(
        cu_seqlens, max_seqlen=max(lengths), host_ends=cu_seqlens[1:].tolist()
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


@pytest.mark.parametrize("missing", ["best", "fallback"])
def test_missing_cached_backend_retimes_the_bucket(stubbed, monkeypatch, missing):
    layer = _auto()
    call = _call([2048])
    key = layer._bucket_key(dict(call))
    names = {"best": "default", "fallback": "default"}
    names[missing] = "unavailable"
    stale = vision_auto._Decision(**names)
    monkeypatch.setattr(
        vision_auto._disk_cache(), "load", lambda shape: ({key: stale}, [])
    )

    layer.forward(**call)

    assert _chosen(layer, call).best == "long"
    assert _chosen(layer, call).fallback in layer._backends


def test_each_shape_bucket_gets_its_own_winner(stubbed):
    small, large = _call([256]), _call([1936] * 4)
    _auto().forward(**small)
    _auto().forward(**large)
    assert _chosen(_auto(), small).best == "default"
    assert _chosen(_auto(), large).best == "long"


def test_a_bucket_is_timed_once_for_every_layer_of_its_shape(stubbed):
    first_layer, second_layer = _auto(), _auto()
    first_layer.forward(**_call([1936] * 4))
    timed = len(stubbed)
    second_layer.forward(**_call([1936] * 4))
    first_layer.forward(**_call([1900] * 4))  # same bucket
    assert len(stubbed) == timed


def test_a_candidate_slower_at_a_bucket_edge_stays_out(stubbed, monkeypatch):
    """Rankings flip inside a doubling as the number of waves changes: a kernel
    faster at the call that opened a bucket must not be slower at its extremes."""

    class FastOnlyNearTheCall(_Stub):
        cost = staticmethod(lambda tokens: 0.5 if tokens > 6000 else 1.5)

    monkeypatch.setitem(vision_auto._IMPL, "long", FastOnlyNearTheCall)
    call = _call([1936] * 4)  # 7744 tokens; the bucket's fewest are 4097
    _auto().forward(**call)
    assert _chosen(_auto(), call).best == "default"
    edge_tokens = {keywords["q"].shape[0] for _, keywords in stubbed}
    assert min(edge_tokens) <= 4100


@pytest.mark.parametrize(
    "lead_ms, expected, steady_timed_at_edges",
    [(0.49, "steady", True), (0.4, "leader", False)],
)
def test_a_lead_under_5_percent_at_the_call_is_settled_at_the_extremes(
    stubbed, monkeypatch, lead_ms, expected, steady_timed_at_edges
):
    """RTX PRO 6000, 128 frames of 1025-2048 patches: SDPA led FlashAttention-2 by
    1.7% at 2048 and took 2.6x its time at 1025. A lead that small must not decide
    the bucket; a clear lead must not cost the others a timing at the extremes."""

    class Leader(_Stub):
        cost = staticmethod(lambda tokens: lead_ms if tokens > 6000 else 0.9)

    class Steady(_Stub):
        cost = staticmethod(lambda tokens: 0.5)

    monkeypatch.setitem(vision_auto._IMPL, "leader", Leader)
    monkeypatch.setitem(vision_auto._IMPL, "steady", Steady)
    monkeypatch.setattr(
        vision_auto,
        "candidate_backends",
        lambda incumbent, head_dim: ["leader", "steady"],
    )
    call = _call([1936] * 4)  # 7744 tokens; the bucket's fewest are 4097
    _auto().forward(**call)
    decision = _chosen(_auto(), call)
    assert (decision.best, decision.fallback) == (expected, expected)
    steady_tokens = {
        keywords["q"].shape[0] for name, keywords in stubbed if name == "Steady"
    }
    assert (steady_tokens != {8192}) == steady_timed_at_edges


def test_a_compiling_candidate_must_repay_its_compile_within_one_forward(
    stubbed, monkeypatch
):
    """A kernel that compiles per new shape saves 0.5 ms a call and pays 32 ms per
    new shape: it needs 64 calls of a forward in the bucket, else the fastest
    kernel without a compile stands in, also before any forward is counted."""

    class Compiling(_Stub):
        cost = staticmethod(lambda tokens: 0.5)
        compile_ms = 32.0

    class Free(_Stub):
        cost = staticmethod(lambda tokens: 0.8)

    monkeypatch.setitem(vision_auto._IMPL, "compiling", Compiling)
    monkeypatch.setitem(vision_auto._IMPL, "free", Free)
    monkeypatch.setattr(
        vision_auto,
        "candidate_backends",
        lambda incumbent, head_dim: ["compiling", "free"],
    )
    layers = [_auto() for _ in range(3)]
    call = _call([1936] * 4)
    for layer in layers:
        layer.forward(**call)
    decision = _chosen(layers[0], call)
    assert (decision.best, decision.fallback, decision.required_calls) == (
        "compiling",
        "free",
        64,
    )
    assert type(layers[0]._select(dict(call))).__name__ == "Free"


def test_buckets_met_after_the_first_forward_run_the_default_until_the_next_start(
    stubbed, tmp_path, monkeypatch
):
    """Window and full layers share a layer shape but not cu_seqlens; the fewer
    of them bounds a forward's calls. Nothing is timed once a layer repeats: a new
    bucket runs the default, and the next start times it and loads the rest."""
    monkeypatch.setattr(vision_auto, "_software_stack", lambda: {"gpu": "stub"})
    with envs.SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR.override(str(tmp_path)):
        vision_auto._disk_cache.cache_clear()
        window, full = _call([64] * 32), _call([2048])
        layers = [_auto() for _ in range(3)]
        for layer, call in zip(layers, (window, window, full)):
            layer.forward(**call)
        layers[0].forward(**window)
        state = vision_auto._STATES[layers[0]._layer_shape]
        assert state.calls_per_forward == 1
        timed = len(stubbed)
        late = _call([1936] * 4)
        layers[1].forward(**late)
        assert len(stubbed) == timed
        assert _chosen(layers[1], late).best == "default"

        # a restart: the decided buckets load, the late one is timed
        for name in ("_DECISIONS", "_STATES", "_LAYER_SHAPES"):
            monkeypatch.setattr(vision_auto, name, {})
        stubbed.clear()
        restarted = _auto()
        restarted.forward(**window)
        assert {keywords["q"].shape[0] for _, keywords in stubbed} >= {8192}
        assert _chosen(restarted, full).best == "long"
        assert _chosen(restarted, late).best == "long"
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_a_mixed_bucket_is_timed_on_mixed_segments(stubbed, tmp_path, monkeypatch):
    """SDPA batches equal segments and loops over mixed ones: a bucket of images
    of different sizes, first met while serving, must be timed at the next start
    on segments of different lengths, not on equal ones."""

    class BatchesEqualSegments(_Stub):
        def timing(self, call):
            lengths = call["forward_metadata"].cu_seqlens.diff()
            cost = 0.5 if bool((lengths == lengths[0]).all()) else 3.0
            return Timing(cost, cost)

    monkeypatch.setitem(vision_auto._IMPL, "long", BatchesEqualSegments)
    monkeypatch.setattr(vision_auto, "_software_stack", lambda: {"gpu": "stub"})
    with envs.SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR.override(str(tmp_path)):
        vision_auto._disk_cache.cache_clear()
        layer = _auto()
        layer.forward(**_call([256]))
        layer.forward(**_call([256]))
        mixed = _call([1936] * 3 + [1000])
        layer.forward(**mixed)
        for name in ("_DECISIONS", "_STATES", "_LAYER_SHAPES"):
            monkeypatch.setattr(vision_auto, name, {})
        restarted = _auto()
        restarted.forward(**_call([256]))
        assert _chosen(restarted, mixed).best == "default"


class _HostBoundsMetadata(vision.VisionAttentionMetadata):
    @classmethod
    def for_layout(cls, cu_seqlens, *, max_seqlen, host_ends):
        return cls(
            cu_seqlens=cu_seqlens,
            seq_lens=cu_seqlens[1:] - cu_seqlens[:-1],
            max_seqlen=max_seqlen,
            actual_seq_lengths_cpu=host_ends,
        )


class _CallerKernel(vision.VisionAttentionBackend):
    accepts_strided_qkv = True

    def forward(
        self, q, k, v, cu_seqlens=None, attention_mask=None, forward_metadata=None
    ):
        assert type(forward_metadata) is _HostBoundsMetadata
        return q * 1.0


def test_a_caller_owned_incumbent_is_timed_with_its_own_metadata(stubbed, monkeypatch):
    """A caller-owned kernel reads fields of its own metadata type, so the
    synthetic layouts it is timed on must carry that type. Its caller passes the
    layout in the metadata alone, and the later layers of a forward still reuse
    the first one's choice."""
    monkeypatch.setattr(vision_auto, "_WARMUP_LAYOUTS", ((256, 1), (1024, 4)))
    monkeypatch.setattr(measured_choice, "_first_call", lambda run: (run(), 0.0))
    auto = vision_auto.VisionAutoAttention(
        incumbent="caller",
        incumbent_backend=_CallerKernel(),
        head_dim=HEAD_DIM,
        num_heads=HEADS,
        num_kv_heads=HEADS,
    )
    call = _call([256], metadata_type=_HostBoundsMetadata, cu_seqlens=None)
    auto.forward(**call)
    auto.forward(**call)
    assert {key[1:3] for key in vision_auto._DECISIONS} == {(8, 8), (10, 12)}
    assert auto.decided_for(call["forward_metadata"], None, None) is not None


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
    assert _chosen(auto, _call([1024] * 4)).best == "long"


def test_synthetic_layouts_keep_the_packed_qkv_strides():
    q, k, v = torch.randn(5, 3, HEADS, HEAD_DIM).unbind(1)
    synthetic = vision_auto._synthetic_like((q, k, v), 64)
    for real, fake in zip((q, k, v), synthetic):
        assert fake.shape == (64, HEADS, HEAD_DIM)
        assert fake.stride() == real.stride()
    assert len({t.untyped_storage().data_ptr() for t in synthetic}) == 1


@pytest.mark.parametrize("separate_qk", [True, False])
def test_synthetic_inputs_preserve_rng_and_rotary_strides(separate_qk):
    q, k, v = torch.randn(5, 3, HEADS, HEAD_DIM).unbind(1)
    if separate_qk:
        q, k = q.contiguous(), k.contiguous()
    state = torch.random.get_rng_state()
    synthetic = vision_auto._synthetic_like((q, k, v), 64)
    assert torch.equal(state, torch.random.get_rng_state())
    assert [x.stride() for x in synthetic] == [q.stride(), k.stride(), v.stride()]


def test_no_measured_edge_keeps_default(stubbed, monkeypatch):
    monkeypatch.setattr(vision_auto, "_edge_layouts", lambda key, timed: [])
    layer = _auto()
    call = _call([1936, 64])
    layer.forward(**call)
    assert _chosen(layer, call).best == "default"


def test_single_distinct_edge_keeps_incumbent(stubbed, monkeypatch):
    monkeypatch.setattr(_GoodOnLongCalls, "cost", staticmethod(lambda tokens: 0.5))
    layer = _auto()
    call = _call([100, 24])
    layer.forward(**call)
    assert _chosen(layer, call).best == "default"


def test_dense_probe_preserves_implicit_offsets(stubbed):
    call = _call([20, 20], bsz=2, seq_len=20, cu_seqlens=None, forward_metadata=None)
    probe = vision_auto._synthetic_call(call, lengths=[64] * 4, host_offsets=False)
    assert (probe["bsz"], probe["seq_len"]) == (4, 64)
    assert probe["cu_seqlens"] is None


@pytest.mark.parametrize("tiles", [1, 2])
def test_cached_uniform_tiles_are_measurable(stubbed, tiles):
    device = torch.device("cpu")
    cu = vision._get_cu_seqlens_for_shape(tiles, 20, device=device)
    metadata = vision.VisionAttentionMetadata.for_layout(
        cu, max_seqlen=20, host_ends=None
    )
    call = _call(
        [20] * tiles, bsz=tiles, seq_len=20, cu_seqlens=cu, forward_metadata=metadata
    )
    assert _auto()._measurable(call)
    probe = vision_auto._synthetic_call(call, lengths=[64] * 4, host_offsets=False)
    assert (probe["bsz"], probe["seq_len"]) == (4, 64)
    assert probe["forward_metadata"].cu_seqlens is vision._get_cu_seqlens_for_shape(
        4, 64, device=device
    )


def test_fresh_offsets_time_single_images_only(stubbed, monkeypatch):
    """A MiniCPM image brings fresh offsets, and an image batch with fresh
    offsets always runs the default: warmup must not time (or budget the SDPA
    masks of) batches no call can use."""
    monkeypatch.setattr(
        vision_auto, "_WARMUP_LAYOUTS", ((64, 256), (2048, 128), (4096, 1))
    )
    _auto().forward(**_call([4096], bsz=1, seq_len=4096), max_seqlen=None)
    probes = [keywords for _, keywords in stubbed]
    assert probes and all(probe["bsz"] == 1 for probe in probes)


def test_probe_mask_respects_container_headroom(monkeypatch):
    call = _call([8, 8], bsz=2, seq_len=8)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 30, 1 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    # Two 8192 x 8192 masks need 128 MiB on the host.
    kwargs = dict(lengths=[8192, 8192], flatten_batch=False, maskless_sdpa=False)
    monkeypatch.setattr(vision_auto, "host_memory_headroom_bytes", lambda: 80 << 20)
    assert not vision_auto._fits(call, **kwargs)
    monkeypatch.setattr(vision_auto, "host_memory_headroom_bytes", lambda: 128 << 20)
    assert vision_auto._fits(call, **kwargs)


def test_packed_video_only_budgets_a_mask_when_sdpa_needs_one(stubbed):
    call = _call([8] * 130, bsz=1, seq_len=1040)
    lengths = [1024] * 256
    assert vision_auto._probe_shape(call, lengths, True) == (1, 262144)
    assert (
        vision_auto._sdpa_mask_bytes(
            call, lengths, flatten_batch=True, maskless_sdpa=True
        )
        == 0
    )
    assert (
        vision_auto._sdpa_mask_bytes(
            call, lengths, flatten_batch=True, maskless_sdpa=False
        )
        == 262144**2
    )


class _OneImageSdpa(vision.VisionSdpaAttention):
    timing = _Stub.timing
    first_ms = _Stub.first_ms
    cost = staticmethod(_Stub.cost)
    compile_ms = 0.0

    def forward(self, q, k, v, bsz, **kwargs):
        assert bsz == 1, "flatten_batch is True, bsz must be 1"
        return q * 1.0


@pytest.mark.parametrize("incumbent", ["default", "sdpa"])
@pytest.mark.parametrize("one_image_per_call", [False, True])
def test_implicit_offsets_probe_the_segments_kernels_resolve(
    stubbed, monkeypatch, incumbent, one_image_per_call
):
    """Gemma 3 sends SigLIP one image at a time without offsets, so kernels split
    a probe by bsz and seq_len. A 256x64 probe sent as one 16384-row sequence
    with max_seqlen 64 left most of Triton's output unwritten. A flatten_batch
    SDPA default takes one image per call, and its warmup must not batch them."""
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "sdpa", _OneImageSdpa)
    monkeypatch.setattr(vision_auto, "_WARMUP_LAYOUTS", ((64, 256), (4096, 1)))
    layer = vision_auto.VisionAutoAttention(
        incumbent=incumbent,
        head_dim=HEAD_DIM,
        num_heads=HEADS,
        num_kv_heads=HEADS,
        flatten_batch=True,
        one_image_per_call=one_image_per_call,
    )
    call = _call([4096], bsz=1, seq_len=4096, cu_seqlens=None, forward_metadata=None)
    layer.forward(**call, max_seqlen=None)
    probes = [keywords for _, keywords in stubbed]
    for probe in probes:
        offsets = vision.resolve_seqlens(
            probe["cu_seqlens"], probe["bsz"], probe["seq_len"], device="cpu"
        )
        assert int(offsets[-1]) == probe["q"].shape[0]
        assert int(offsets.diff().max()) == probe["max_seqlen"]
    assert any(probe["bsz"] == 1 for probe in probes)
    assert any(probe["bsz"] > 1 for probe in probes) == (
        incumbent == "default" and not one_image_per_call
    )


@pytest.mark.parametrize("preflight_skip", [False, True])
def test_an_edge_out_of_memory_keeps_the_default_and_the_request(
    stubbed, tmp_path, monkeypatch, preflight_skip
):
    """A first forward's own bucket is timed on synthetic inputs inside the
    out-of-memory guard: an edge probe that cannot be allocated leaves the
    default in place instead of failing the request, and the forward's own
    tensors are never timed."""
    synthetic_call = vision_auto._synthetic_call

    def short_of_memory_at_the_lower_edge(call, *, lengths, **kwargs):
        if sum(lengths) < 7000:
            raise torch.OutOfMemoryError("lower edge")
        return synthetic_call(call, lengths=lengths, **kwargs)

    if preflight_skip:
        monkeypatch.setattr(
            vision_auto,
            "_fits",
            lambda call, *, lengths, **kwargs: sum(lengths) >= 7000,
        )
    else:
        monkeypatch.setattr(
            vision_auto, "_synthetic_call", short_of_memory_at_the_lower_edge
        )
    monkeypatch.setattr(vision_auto, "_software_stack", lambda: {"gpu": "stub"})
    with envs.SGLANG_VISION_ATTENTION_AUTO_CACHE_DIR.override(str(tmp_path)):
        vision_auto._disk_cache.cache_clear()
        layer = _auto()
        call = _call([1936] * 4)
        layer.forward(**call)
        assert _chosen(layer, call).best == "default"
        assert stubbed and all(
            keywords["q"] is not call["q"] for _, keywords in stubbed
        )

        # The next forward flushes the first forward's measurements to disk.
        layer.forward(**call)
        key = layer._bucket_key(dict(call))
        decisions, pending = vision_auto._disk_cache().load(layer._layer_shape)
        assert key not in decisions
        assert key in pending


def test_a_failed_cudnn_probe_releases_its_workspace(monkeypatch):
    class Raising:
        workspace_buffer = None

        def forward(self, **kwargs):
            raise RuntimeError("cuDNN rejected the layout")

    monkeypatch.setattr(vision_auto, "FLASHINFER_WORKSPACE_SIZE_BYTES", 16)
    monkeypatch.setattr(vision_auto._DenseFlashInferCudnn, "_cached", (None, 0, None))
    monkeypatch.setattr(
        vision_auto,
        "prepare_flashinfer_cudnn_vision_attention_metadata",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(vision_auto, "VisionFlashInferAttention", Raising)
    cudnn = vision_auto._DenseFlashInferCudnn()
    call = _call([64])
    with pytest.raises(RuntimeError):
        cudnn.forward(**call)
    assert cudnn._inner.workspace_buffer is None


class _TimedSdpa(vision.VisionSdpaAttention):
    timing = _Stub.timing
    first_ms = _Stub.first_ms
    cost = staticmethod(_Stub.cost)
    compile_ms = 0.0


def test_probe_masks_stay_out_of_the_serving_mask_cache(stubbed, monkeypatch):
    """InternVL tiles reach SDPA as a batch with cached offsets, so SDPA builds
    a host mask per layout; the masks of timed layouts must not stay cached."""
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "sdpa", _TimedSdpa)
    monkeypatch.setattr(vision_auto, "_WARMUP_LAYOUTS", ((64, 4), (32, 8)))
    vision.VisionSdpaAttention._generate_mask_cache.cache_clear()
    layer = vision_auto.VisionAutoAttention(
        incumbent="sdpa", head_dim=HEAD_DIM, num_heads=HEADS, num_kv_heads=HEADS
    )
    tiles = vision._get_cu_seqlens_for_shape(2, 64, device=torch.device("cpu"))
    call = _call([64, 64], bsz=2, seq_len=64, cu_seqlens=tiles, forward_metadata=None)
    layer.forward(**call, max_seqlen=None)
    # the call's bucket and both warmup layouts were timed through SDPA
    assert len(vision_auto._DECISIONS) == 3
    # the served call's own mask only
    assert vision.VisionSdpaAttention._generate_mask_cache.cache_info().currsize == 1


def test_physical_batches_keep_their_layout(stubbed):
    layer = _auto()
    call = _call([20, 20], bsz=2, seq_len=20)
    assert not layer._measurable(call)
    probe = vision_auto._synthetic_call(call, lengths=[64] * 4, host_offsets=True)
    assert (probe["bsz"], probe["seq_len"]) == (4, 64)


@pytest.mark.parametrize(
    "capability, expected",
    [
        ((8, 0), "triton_attn"),
        ((9, 0), "fa3"),
        ((10, 0), "fa4"),
        ((12, 0), "fa4"),
        ((12, 1), "fa4"),
    ],
)
def test_auto_measures_against_the_platform_default(monkeypatch, capability, expected):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: capability)
    monkeypatch.setattr(vision, "is_fa3_available", lambda: True)
    assert vision._default_backend("auto") == expected
    assert vision._default_backend(None) == expected
    assert vision._default_backend("sdpa") == "sdpa"


@pytest.mark.parametrize("has_fa3", [True, False])
def test_auto_offers_fa3_only_when_its_kernels_load(monkeypatch, has_fa3):
    """Without FA3 kernels `auto` must not offer fa3 as a candidate."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(vision_auto, "is_fa3_available", lambda: has_fa3)
    names = vision_auto.candidate_backends(incumbent="triton_attn", head_dim=64)
    assert ("fa3" in names) == has_fa3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
