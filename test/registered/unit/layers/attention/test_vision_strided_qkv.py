"""CPU coverage for handing the packed qkv projection output to the backend uncopied."""

import os
import socket

import pytest
import torch
import torch.nn as nn

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.attention import vision
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import publish_build_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

EMBED_DIM = 32
NUM_HEADS = 4
TOKENS = 6
CU_SEQLENS = torch.tensor([0, TOKENS], dtype=torch.int32)


class _RecordingBackend(nn.Module):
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
        lambda self, passed_backend: passed_backend,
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


@pytest.mark.parametrize("use_override", [False, True], ids=["native", "override"])
@torch.no_grad()
def test_vision_rotary_dispatch(monkeypatch, single_rank, use_override):
    """An override receives the original frequencies and replaces native rotary."""
    from sglang.kernels import fused_op
    from sglang.srt.environ import envs

    platform_key = "vision_rotary_test"
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    cos = torch.tensor([[0.0, 1.0]])
    sin = torch.tensor([[1.0, 0.0]])

    def override(_op, q, k, cos_arg, sin_arg):
        torch.testing.assert_close(cos_arg, cos)
        torch.testing.assert_close(sin_arg, sin)
        return q + 10, k - 10

    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "sdpa", _RecordingBackend)
    op_cls = getattr(vision, "VisionApplyRotaryPosEmb", None)
    if use_override and op_cls is not None:
        monkeypatch.setitem(
            fused_op.BaseFusedOp._oot_forward_registry, platform_key, {}
        )
        fused_op.BaseFusedOp.register_oot_forward(op_cls, override, platform_key)
    monkeypatch.setattr(
        fused_op, "_oot_dispatch_key", lambda: platform_key if use_override else None
    )
    attention = vision.VisionAttention(
        embed_dim=4,
        num_heads=1,
        projection_size=4,
        use_qkv_parallel=True,
        qkv_backend="sdpa",
        qkv_bias=False,
        proj_bias=False,
        use_data_parallel=True,
    )
    eye = torch.eye(4)
    attention.qkv_proj.weight.copy_(torch.cat((eye, 2 * eye, 3 * eye)))
    attention.proj.weight.copy_(eye)

    # Select the eager implementation without compiling on CPU.
    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
        attention(x, position_embeddings=(cos, sin))

    q, k, v = attention.qkv_backend.received
    if use_override:
        expected_q, expected_k = [11.0, 12.0, 13.0, 14.0], [-8.0, -6.0, -4.0, -2.0]
    else:
        expected_q, expected_k = [-3.0, 2.0, 1.0, 4.0], [-6.0, 4.0, 2.0, 8.0]
    torch.testing.assert_close(q, torch.tensor(expected_q).reshape_as(q))
    torch.testing.assert_close(k, torch.tensor(expected_k).reshape_as(k))
    torch.testing.assert_close(v, (3 * x).reshape_as(v))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
