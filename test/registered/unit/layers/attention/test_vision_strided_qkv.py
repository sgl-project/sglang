"""CPU coverage for what VisionAttention hands its backend: strided qkv, a
caller-owned backend module, eager rotary, and the inline QKV-parallel path."""

import os
import socket

import pytest
import torch

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention import vision
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import publish_build_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

EMBED_DIM = 32
NUM_HEADS = 4
TOKENS = 6
CU_SEQLENS = torch.tensor([0, TOKENS], dtype=torch.int32)


class _RecordingBackend(vision.VisionAttentionBackend):
    """stands in for a real backend to observe what the layer hands it"""

    def __init__(self, **kwargs):
        super().__init__()
        self.received = None

    def forward(self, q, k, v, **kwargs):
        self.received = (q, k, v)
        return q


@pytest.fixture(scope="module")
def gloo_world():
    """a one-rank cpu process group, so the row-parallel proj can run"""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="gloo",
    )
    publish_build_topology(tp_size=1)
    initialize_model_parallel(backend="gloo")
    yield
    destroy_model_parallel()
    destroy_distributed_environment()


@pytest.fixture
def single_rank(monkeypatch, gloo_world):
    # only the resolved backend name is consulted for gating, so a backend does
    # not need its platform present to be built here
    monkeypatch.setattr(
        vision.VisionAttention,
        "_determine_attention_backend",
        lambda self, passed_backend, **_: passed_backend,
    )
    with (
        get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
        get_context().override_server_args(),
    ):
        yield


def _build(backend, **kwargs):
    """VisionAttention leaves its parameters uninitialized, so fill them in here"""
    layer = vision.VisionAttention(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        projection_size=EMBED_DIM,
        use_qkv_parallel=True,
        qkv_backend=backend,
        flatten_batch=True,
        **kwargs,
    )
    for parameter in layer.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    return layer


@pytest.mark.parametrize("num_kv_heads", [NUM_HEADS, 1])
def test_strided_qkv_carries_the_dense_values(monkeypatch, single_rank, num_kv_heads):
    """the strided views must hold exactly what the copies used to hold"""
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "fa3", _RecordingBackend)
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "sdpa", _RecordingBackend)
    torch.manual_seed(0)
    strided = _build("fa3", num_kv_heads=num_kv_heads)
    dense = _build("sdpa", num_kv_heads=num_kv_heads)
    dense.load_state_dict(strided.state_dict())
    assert strided.pass_strided_qkv and not dense.pass_strided_qkv
    x = torch.randn(1, TOKENS, EMBED_DIM)

    with torch.no_grad():
        strided(x, cu_seqlens=CU_SEQLENS)
        dense(x, cu_seqlens=CU_SEQLENS)

    packed = strided.qkv_backend.received[0].untyped_storage().data_ptr()
    for strided_tensor, dense_tensor in zip(
        strided.qkv_backend.received, dense.qkv_backend.received
    ):
        # one non-unit stride, over tokens, into the single buffer qkv_proj wrote
        assert not strided_tensor.is_contiguous()
        assert strided_tensor.stride(-1) == 1
        assert strided_tensor.untyped_storage().data_ptr() == packed
        assert dense_tensor.is_contiguous()
        assert torch.equal(strided_tensor, dense_tensor)


def test_strided_qkv_keeps_attention_output_bit_identical(monkeypatch, single_rank):
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "fa3", vision.VisionSdpaAttention)
    torch.manual_seed(0)
    strided = _build("fa3")
    dense = _build("sdpa")
    dense.load_state_dict(strided.state_dict())
    assert strided.pass_strided_qkv and not dense.pass_strided_qkv
    x = torch.randn(1, TOKENS, EMBED_DIM)

    with torch.no_grad():
        strided_output = strided(x, cu_seqlens=CU_SEQLENS)
        dense_output = dense(x, cu_seqlens=CU_SEQLENS)

    torch.testing.assert_close(strided_output, dense_output, rtol=0, atol=0)


@pytest.mark.parametrize("num_kv_heads", [NUM_HEADS, 1])
@pytest.mark.parametrize("backend", ["fa3", "sdpa"])
def test_inline_path_hands_the_backend_what_the_general_path_does(
    monkeypatch, single_rank, backend, num_kv_heads
):
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, backend, _RecordingBackend)
    # both paths call the module's rotary; keep it off the compiled op on CPU
    monkeypatch.setattr(
        vision, "apply_rotary_pos_emb", apply_rotary_pos_emb_native_eager
    )
    torch.manual_seed(0)
    layer = _build(backend, num_kv_heads=num_kv_heads)
    assert layer._fast_qkv_parallel
    angles = torch.randn(TOKENS, EMBED_DIM // NUM_HEADS // 2)
    cos, sin = angles.cos(), angles.sin()
    x = torch.randn(1, TOKENS, EMBED_DIM)

    def run():
        out = layer(
            x, cu_seqlens=CU_SEQLENS, rotary_pos_emb_cos=cos, rotary_pos_emb_sin=sin
        )
        return out, layer.qkv_backend.received

    with torch.no_grad():
        inline, inline_qkv = run()
        monkeypatch.setattr(layer, "_fast_qkv_parallel", False)
        general, general_qkv = run()

    assert torch.equal(inline, general)
    for inline_tensor, general_tensor in zip(inline_qkv, general_qkv):
        assert inline_tensor.stride() == general_tensor.stride()
        assert inline_tensor.storage_offset() == general_tensor.storage_offset()
        assert torch.equal(inline_tensor, general_tensor)


@pytest.mark.parametrize("backend", ["sdpa", "flashinfer_cudnn"])
def test_backends_that_sync_keep_the_general_path(monkeypatch, single_rank, backend):
    # sdpa reads cu_seqlens back with .tolist(), FlashInfer cuDNN checks its bounds
    # on the host; the cuDNN backend only stores its workspace at init
    monkeypatch.setattr(vision, "_is_cuda", True)
    layer = _build(backend)
    assert isinstance(
        layer.qkv_backend,
        (vision.VisionSdpaAttention, vision.VisionFlashInferAttention),
    )
    assert not layer._fast_qkv_parallel


class _StridedRecordingBackend(_RecordingBackend):
    accepts_strided_qkv = True


@pytest.mark.parametrize("backend_cls", [_RecordingBackend, _StridedRecordingBackend])
def test_caller_backend_module_is_used_as_given(monkeypatch, single_rank, backend_cls):
    def no_selection(self, passed_backend):
        raise AssertionError("a caller-owned backend skips backend selection")

    monkeypatch.setattr(
        vision.VisionAttention, "_determine_attention_backend", no_selection
    )
    backend = backend_cls()
    layer = _build(backend)
    assert layer.qkv_backend is backend
    assert layer.qkv_backend_name == backend_cls.__name__
    assert layer.pass_strided_qkv is backend_cls.accepts_strided_qkv

    x = torch.randn(1, TOKENS, EMBED_DIM)
    with torch.no_grad():
        layer(x, cu_seqlens=CU_SEQLENS)
    v = backend.received[2]
    assert v.is_contiguous() is not backend_cls.accepts_strided_qkv


def test_eager_rotary_keeps_transformers_arithmetic(monkeypatch, single_rank):
    def compiled_rotary(*args, **kwargs):
        raise AssertionError("eager_rotary must not take the compiled rotary")

    monkeypatch.setattr(vision, "apply_rotary_pos_emb", compiled_rotary)
    torch.manual_seed(0)
    layer = _build(_RecordingBackend(), eager_rotary=True)
    head_dim = EMBED_DIM // NUM_HEADS
    x = torch.randn(1, TOKENS, EMBED_DIM).bfloat16()
    layer.bfloat16()
    angles = torch.randn(TOKENS, head_dim // 2)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos(), angles.sin()

    with torch.no_grad():
        layer(x, cu_seqlens=CU_SEQLENS, position_embeddings=(cos, sin))
        qkv, _ = layer.qkv_proj(x)
    query = qkv[0, :, :EMBED_DIM].reshape(TOKENS, NUM_HEADS, head_dim).float()
    first, second = query.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    expected = query * cos[:, None] + rotated * sin[:, None]
    torch.testing.assert_close(
        layer.qkv_backend.received[0], expected.bfloat16(), rtol=0, atol=0
    )


@pytest.mark.parametrize("fast_path", [True, False])
@pytest.mark.parametrize(
    "eager_rotary, compiled_in_graph, expect_compiled",
    [(False, False, False), (False, True, True), (True, True, False)],
)
def test_cuda_graph_rotary_honors_compiled_rotary_in_cuda_graph(
    monkeypatch,
    single_rank,
    fast_path,
    eager_rotary,
    compiled_in_graph,
    expect_compiled,
):
    """With ViT CUDA graphs on, both forward paths take the eager rotary unless
    a runner that warms up every shape opts into the compiled one; a layer
    built with eager_rotary always stays eager."""
    if eager_rotary and not fast_path:
        pytest.skip("eager_rotary requires the QKV-parallel fast path")
    calls = []

    def recording(name, fn):
        def rotary(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        return rotary

    monkeypatch.setattr(
        vision,
        "apply_rotary_pos_emb",
        recording("compiled", apply_rotary_pos_emb_native_eager),
    )
    monkeypatch.setattr(
        vision,
        "apply_rotary_pos_emb_native_eager",
        recording("eager", apply_rotary_pos_emb_native_eager),
    )
    monkeypatch.setattr(
        vision,
        "_apply_rotary_pos_emb_eager",
        recording("eager", vision._apply_rotary_pos_emb_eager),
    )
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "fa3", _RecordingBackend)
    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
        layer = _build("fa3", eager_rotary=eager_rotary)
        assert layer._fast_qkv_parallel
        layer.compiled_rotary_in_cuda_graph = compiled_in_graph
        if not fast_path:
            monkeypatch.setattr(layer, "_fast_qkv_parallel", False)
        angles = torch.randn(TOKENS, EMBED_DIM // NUM_HEADS // 2)
        x = torch.randn(1, TOKENS, EMBED_DIM)
        with torch.no_grad():
            layer(
                x,
                cu_seqlens=CU_SEQLENS,
                rotary_pos_emb_cos=angles.cos(),
                rotary_pos_emb_sin=angles.sin(),
            )
    assert calls == ["compiled" if expect_compiled else "eager"]


def test_eager_rotary_bypasses_fused_triton_while_cuda_graph_fuses(
    monkeypatch, single_rank
):
    calls: list[str] = []
    monkeypatch.setattr(vision, "_is_cuda", True)
    monkeypatch.setattr(
        vision,
        "can_use_fused_qk_neox_rope",
        lambda q, k, cos, sin: True,
        raising=False,
    )
    monkeypatch.setattr(
        vision,
        "apply_fused_qk_neox_rope",
        lambda q, k, cos, sin: (calls.append("fused"), (q, k))[1],
        raising=False,
    )
    orig_rotate = vision._rotate_in_float
    monkeypatch.setattr(
        vision,
        "_rotate_in_float",
        lambda x_in, c, s: (calls.append("eager"), orig_rotate(x_in, c, s))[1],
    )

    head_dim = EMBED_DIM // NUM_HEADS
    x = torch.randn(1, TOKENS, EMBED_DIM, dtype=torch.bfloat16)
    cos = torch.ones(TOKENS, head_dim // 2, dtype=torch.float32)
    sin = torch.zeros(TOKENS, head_dim // 2, dtype=torch.float32)

    # diffusion encoders pass eager_rotary=True and must bypass fused Triton RoPE
    layer_eager = _build(_RecordingBackend(), eager_rotary=True).bfloat16()
    with torch.no_grad():
        layer_eager(x, cu_seqlens=CU_SEQLENS, position_embeddings=(cos, sin))
    assert calls == ["eager", "eager"]

    # CUDA-graph serving sets SGLANG_VIT_ENABLE_CUDA_GRAPH=1 with eager_rotary=False
    calls.clear()
    monkeypatch.setenv("SGLANG_VIT_ENABLE_CUDA_GRAPH", "1")
    layer_cg = _build(_RecordingBackend(), eager_rotary=False).bfloat16()
    assert layer_cg._rotary_eager is True
    with torch.no_grad():
        layer_cg(x, cu_seqlens=CU_SEQLENS, position_embeddings=(cos, sin))
    assert calls == ["fused"]


@pytest.mark.parametrize("cos_dtype", [torch.float32, torch.bfloat16])
def test_eager_rotary_matches_the_shared_eager_rotary(cos_dtype):
    torch.manual_seed(0)
    head_dim = EMBED_DIM // NUM_HEADS
    q = torch.randn(TOKENS, NUM_HEADS, head_dim).bfloat16()
    k = torch.randn(TOKENS, 1, head_dim).bfloat16()
    angles = torch.randn(TOKENS, head_dim // 2)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(cos_dtype), angles.sin().to(cos_dtype)

    expected = apply_rotary_pos_emb_native_eager(q, k, cos, sin)
    actual = vision._apply_rotary_pos_emb_eager(q, k, cos, sin)

    for actual_tensor, expected_tensor in zip(actual, expected):
        assert torch.equal(actual_tensor, expected_tensor)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
