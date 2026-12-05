"""The shared vision RoPE path: in-place kernels on the packed QKV output vs the unfused math."""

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
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# Two images of a packed batch, as the towers hand them to every layer.
SEQ_LENS = (100, 256)


class _RecordingBackend(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, q, k, v, **kwargs):
        self.received = (q.clone(), k.clone(), v.clone())
        self.storage = {t.untyped_storage().data_ptr() for t in (q, k, v)}
        return torch.zeros_like(q)


@pytest.fixture(scope="module")
def single_rank():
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
        backend="nccl",
    )
    publish_build_topology(tp_size=1)
    initialize_model_parallel(backend="nccl")
    with (
        get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0),
        get_context().override_server_args(),
    ):
        yield
    destroy_model_parallel()
    destroy_distributed_environment()


def _build(num_heads, head_dim, rope_is_neox, qk_norm):
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        layer = vision.VisionAttention(
            embed_dim=num_heads * head_dim,
            num_heads=num_heads,
            projection_size=num_heads * head_dim,
            use_qkv_parallel=True,
            qkv_backend="fa4",
            qk_normalization_by_head_size=qk_norm,
            rope_is_neox=rope_is_neox,
            use_data_parallel=True,
        )
    for parameter in layer.parameters():
        nn.init.normal_(parameter, std=0.05)
    return layer


# (heads, head_dim, rope_is_neox, qk_norm): DeepSeek-V4.1, Qwen3.5-3.8, GLM-5.3, Kimi K3
@pytest.mark.parametrize(
    "num_heads,head_dim,rope_is_neox,qk_norm",
    [
        (16, 64, True, False),
        (16, 72, True, False),
        (16, 64, True, True),
        (12, 128, False, False),
    ],
)
def test_rope_kernels_match_unfused_math_in_place(
    monkeypatch, single_rank, num_heads, head_dim, rope_is_neox, qk_norm
):
    """The kernels rotate q/k in the QKV buffer exactly as the unfused fallback does."""
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "fa4", _RecordingBackend)
    torch.manual_seed(0)
    layer = _build(num_heads, head_dim, rope_is_neox, qk_norm)
    assert layer.use_rope_kernels and layer.pass_strided_qkv
    tokens = sum(SEQ_LENS)
    angles = torch.rand(tokens, head_dim // 2, device="cuda") * 40
    rope = vision.vision_rope_from_cos_sin(angles.cos(), angles.sin())
    x = torch.randn(
        1, tokens, num_heads * head_dim, device="cuda", dtype=torch.bfloat16
    )

    with torch.no_grad():
        layer(x, rope=rope)
        fused, storage = layer.qkv_backend.received, layer.qkv_backend.storage
        layer.use_rope_kernels = False
        layer(x, rope=rope)
        unfused = layer.qkv_backend.received

    assert len(storage) == 1, "q, k and v must stay views of the QKV output"
    for got, want in zip(fused, unfused):
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


def test_dsv41_rope_table_matches_checkpoint_reference():
    """Each head's first half rotates by the patch row, the second by the column."""
    from sglang.srt.models.deepseek_v41_vit import get_vision_rope

    dim, theta, grids = 32, 10000.0, [(3, 5), (7, 2)]
    cos_sin, positions = get_vision_rope(grids, dim, theta, torch.device("cpu"))
    # The checkpoint's inference/vision.py get_vision_cos_sin, one image at a time.
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    expected = []
    for n_h, n_w in grids:
        hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
        wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
        freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
        freqs = freqs.flatten(1)
        expected.append(torch.cat([freqs.cos(), freqs.sin()], dim=-1))

    torch.testing.assert_close(cos_sin[positions], torch.cat(expected), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
