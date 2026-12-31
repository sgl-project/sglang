import sys
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v41_vit
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _encode_dsv41_image_features,
)
from sglang.srt.models.deepseek_v41_vit import (
    ViT,
    _rms_norm,
    get_vision_cos_sin,
    rms_norm,
)
from sglang.srt.multimodal.deepseek_v41_vit_cuda_graph_runner import (
    DeepseekV41ViTCudaGraphRunner,
)
from sglang.srt.multimodal.vision_geometry_cache import BoundedVisionGeometryCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_rms_norm_matches_module():
    # The compiled encoder norm must keep RMSNorm.forward_native's arithmetic.
    norm = _rms_norm(16)
    torch.nn.init.normal_(norm.weight)
    x = torch.randn(5, 16, dtype=torch.bfloat16)

    # Compiled on ROCm only; check the Python function on every platform.
    python_fn = getattr(rms_norm, "_torchdynamo_orig_callable", rms_norm)
    out = python_fn(x, norm.weight, norm.variance_epsilon)

    assert out.dtype == x.dtype
    assert torch.equal(out, norm.forward_native(x))


def test_vision_inputs_are_cached_per_grid():
    # Repeated lookups of a grid reuse its device tensors.
    vit = SimpleNamespace(
        rope_dim=8, rope_theta=100.0, _geometry_cache=BoundedVisionGeometryCache()
    )
    device = torch.device("cpu")

    first = ViT.inputs(vit, 2, 3, device)
    assert ViT.inputs(vit, 2, 3, device) is first
    assert ViT.inputs(vit, 3, 2, device) is not first
    cos, sin = get_vision_cos_sin(2, 3, 8, 100.0)
    assert torch.equal(first[0], cos) and torch.equal(first[1], sin)
    assert first[2].max_seqlen == 6

    ViT.clear_geometry_cache(vit)
    assert ViT.inputs(vit, 2, 3, device) is not first


class _FakeGraph:
    def __init__(self):
        self.replay_fn = lambda: None

    def replay(self):
        self.replay_fn()


@pytest.fixture
def fake_cuda_graph(monkeypatch):
    """CPU stand-in: encode() registers what replay() recomputes in place."""
    state = {"graph": None, "stream": "caller"}

    @contextmanager
    def graph_context(graph, pool=None, capture_error_mode=None):
        state["graph"] = graph
        try:
            yield
        finally:
            state["graph"] = None

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", graph_context)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state["graph"] is not None
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: state["stream"])
    monkeypatch.setattr(
        torch.cuda, "set_stream", lambda stream: state.update(stream=stream)
    )

    calls = {"eager": 0, "capture": 0}

    def encode(patches, n_h, n_w, inputs=None):
        out = patches * 2
        graph = state["graph"]
        if graph is None:
            calls["eager"] += 1
        else:
            calls["capture"] += 1
            graph.replay_fn = lambda: torch.mul(patches, 2, out=out)
        return out

    return encode, calls


def test_graph_runner_captures_on_second_sighting(fake_cuda_graph):
    encode, calls = fake_cuda_graph
    runner = DeepseekV41ViTCudaGraphRunner(encode, lambda *_: None, min_hits=2)
    patches = torch.randn(6, 4)

    runner.run(patches, 2, 3)
    assert calls == {"eager": 1, "capture": 0}
    assert not runner.graphs

    for _ in range(3):
        assert torch.equal(runner.run(patches, 2, 3), patches * 2)
    assert calls == {"eager": 1, "capture": 1}
    assert list(runner.graphs) == [(2, 3)]


def test_graph_runner_returned_outputs_do_not_alias(fake_cuda_graph):
    # Callers may keep a result across later replays.
    encode, _ = fake_cuda_graph
    runner = DeepseekV41ViTCudaGraphRunner(encode, lambda *_: None, min_hits=1)
    first_patches, second_patches = torch.randn(2, 6, 4).unbind(0)

    first = runner.run(first_patches, 2, 3)
    second = runner.run(second_patches, 2, 3)

    assert torch.equal(first, first_patches * 2)
    assert torch.equal(second, second_patches * 2)


def test_graph_runner_failed_capture_stays_eager(fake_cuda_graph, monkeypatch):
    encode, calls = fake_cuda_graph
    runner = DeepseekV41ViTCudaGraphRunner(encode, lambda *_: None, min_hits=1)
    attempts = []
    outputs = []

    @contextmanager
    def failing_graph(graph, pool=None, capture_error_mode=None):
        attempts.append(True)
        raise RuntimeError("operation not permitted when stream is capturing")
        yield

    monkeypatch.setattr(torch.cuda, "graph", failing_graph)
    patches = torch.randn(6, 4)

    for _ in range(3):
        outputs.append(runner.run(patches, 2, 3))

    assert attempts == [True]
    assert calls["eager"] == 3
    assert runner.failed_keys == {(2, 3)}
    assert not runner.graphs
    assert all(torch.equal(out, patches * 2) for out in outputs)


@pytest.mark.parametrize("error", [RuntimeError, TypeError])
def test_graph_runner_restores_stream_when_capture_exit_raises(
    fake_cuda_graph, monkeypatch, error
):
    encode, _ = fake_cuda_graph
    streams = []

    def traced_encode(*args):
        streams.append(torch.cuda.current_stream())
        return encode(*args)

    @contextmanager
    def graph_failing_on_exit(graph, pool=None, capture_error_mode=None):
        # torch.cuda.graph restores the stream only after capture_end() returns.
        torch.cuda.set_stream("capture")
        yield
        raise error("capture_end failed")

    monkeypatch.setattr(torch.cuda, "graph", graph_failing_on_exit)
    runner = DeepseekV41ViTCudaGraphRunner(traced_encode, lambda *_: None, min_hits=1)
    patches = torch.randn(6, 4)

    if error is RuntimeError:
        assert torch.equal(runner.run(patches, 2, 3), patches * 2)
        assert streams == ["capture", "caller"]
        assert runner.failed_keys == {(2, 3)}
    else:
        # Not a capture or device failure: no eager retry.
        with pytest.raises(error):
            runner.run(patches, 2, 3)
        assert streams == ["capture"]
    assert torch.cuda.current_stream() == "caller"
    assert not runner.graphs


@pytest.mark.parametrize(("graph_memory_saving", "captures"), [(True, 0), (False, 1)])
def test_graph_runner_stays_eager_under_graph_memory_saving(
    fake_cuda_graph, graph_memory_saving, captures
):
    # A cuda_graph release cannot reach this runner's captures.
    encode, calls = fake_cuda_graph
    with envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.override(graph_memory_saving):
        runner = DeepseekV41ViTCudaGraphRunner(
            encode, lambda *_: None, min_hits=1, enable_memory_saver=True
        )
    patches = torch.randn(6, 4)

    for _ in range(3):
        assert torch.equal(runner.run(patches, 2, 3), patches * 2)

    assert calls["capture"] == captures
    assert len(runner.graphs) == captures


def test_graph_capture_does_not_rebuild_rejected_geometry(fake_cuda_graph, monkeypatch):
    # The cache does not store an entry over its byte cap, and building the
    # tensors during capture would record a host-to-device copy.
    built_in_capture = []
    build = deepseek_v41_vit.get_vision_cos_sin

    def traced_build(*args):
        built_in_capture.append(torch.cuda.is_current_stream_capturing())
        return build(*args)

    monkeypatch.setattr(deepseek_v41_vit, "get_vision_cos_sin", traced_build)
    vit = SimpleNamespace(
        rope_dim=8,
        rope_theta=100.0,
        _geometry_cache=BoundedVisionGeometryCache(max_entry_bytes=0),
        patch_embed=lambda x: x,
        blocks=[],
        norm=deepseek_v41_vit._rms_norm(4),
    )
    vit.inputs = partial(ViT.inputs, vit)
    zeros = torch.zeros(4)
    model = SimpleNamespace(
        vision=partial(ViT.forward, vit),
        aligner=lambda features, n_h, n_w: features,
        config=SimpleNamespace(vision_downsample_ratio=1),
        image_start=zeros,
        image_newline=zeros,
        image_end=zeros,
    )
    encode = partial(DeepseekV4ForCausalLM._encode_image, model)
    runner = DeepseekV41ViTCudaGraphRunner(encode, vit.inputs, min_hits=1)

    runner.run(torch.randn(6, 4), 2, 3)

    assert built_in_capture == [False]
    assert list(runner.graphs) == [(2, 3)]


def test_graph_runner_full_cache_keeps_other_grids_eager(fake_cuda_graph):
    encode, calls = fake_cuda_graph
    runner = DeepseekV41ViTCudaGraphRunner(
        encode, lambda *_: None, capacity=2, min_hits=1
    )

    # More sizes than the capacity, in rotation: no eviction, no recapture.
    for n_w in (1, 2, 3, 1, 2, 3, 1, 2, 3):
        patches = torch.randn(n_w, 4)
        assert torch.equal(runner.run(patches, 1, n_w), patches * 2)

    assert list(runner.graphs) == [(1, 1), (1, 2)]
    assert calls == {"eager": 3, "capture": 2}


@pytest.mark.parametrize("with_runner", [False, True])
def test_image_features_go_through_the_graph_runner(with_runner):
    # Local spans, the DP gather and the owner broadcast all encode here.
    graph_out = torch.randn(6, 4)
    calls = []
    model = SimpleNamespace(
        vit_graph_runner=None,
        _encode_image=lambda patches, n_h, n_w: patches * 2,
    )
    if with_runner:
        model.vit_graph_runner = SimpleNamespace(
            run=lambda patches, n_h, n_w: calls.append((n_h, n_w)) or graph_out
        )
    pixels = torch.randn(6, 4)
    item = SimpleNamespace(
        reconstruct=lambda device_index: None,
        n_vit_h=2,
        n_vit_w=3,
        feature=pixels,
        model_specific_data={},
    )

    features = _encode_dsv41_image_features(
        model, item, torch.device("cpu"), torch.float32
    )

    if with_runner:
        assert features is graph_out and calls == [(2, 3)]
    else:
        assert torch.equal(features, pixels * 2) and calls == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
