# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Cosmos3-LiDAR fused QK L2-norm + AxialRoPE + circular pad tests."""

import math
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_cosmos3_lidar_qknorm_rope_pad,
    cosmos3_lidar_qknorm_rope_pad,
)
from sglang.kernels.ops.diffusion.common import fast_launch
from sglang.multimodal_gen.runtime.models.vaes.cosmos3_lidar.layers import (
    LidarAxialRoPE,
    LidarCoordPyramid,
    LidarNeighborhoodAttention,
    _lidar_qkv_gate,
    _scaled_unit_qk,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


@pytest.fixture
def fresh_gate(monkeypatch):
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.vaes.cosmos3_lidar.layers._LIDAR_QKV_GATES",
        {},
    )
    yield


def _eager_qkv_ref(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    rope: LidarAxialRoPE,
    coords: torch.Tensor,
    eps: float,
    pad: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.unbind(dim=3)
    q, k = _scaled_unit_qk(q, k, scale, eps)
    theta = rope(coords)
    rotated = theta.shape[-1] * 2
    q = torch.cat(
        [rope.rotate(q[..., :rotated], theta).to(q.dtype), q[..., rotated:]],
        dim=-1,
    )
    k = torch.cat(
        [rope.rotate(k[..., :rotated], theta).to(k.dtype), k[..., rotated:]],
        dim=-1,
    )
    if pad:
        q = F.pad(q, (0, 0, 0, 0, pad, pad), mode="circular")
        k = F.pad(k, (0, 0, 0, 0, pad, pad), mode="circular")
        v = F.pad(v, (0, 0, 0, 0, pad, pad), mode="circular")
    return q, k, v


@pytest.mark.parametrize(
    "b,b_coords,h,w,heads,head_dim,pad,harmonics,scale_1d",
    [
        # Production-like head_dim=32 (Level 0) and head_dim=64 (Levels 1 & 2)
        (4, 1, 16, 113, 4, 32, 22, (32, 452), False),
        (3, 1, 16, 113, 4, 64, 22, (16, 226), False),
        (2, 1, 16, 113, 8, 64, 22, (8, 113), False),
        # head_dim=16 and non-power-of-two head counts
        (2, 1, 8, 32, 3, 16, 7, (8, 32), False),
        (2, 2, 7, 50, 6, 32, 11, (16, 64), True),
        # Unpadded (circular=False) and max-wrap (pad == W)
        (2, 1, 6, 33, 4, 64, 0, (8, 32), False),
        (1, 1, 4, 12, 4, 32, 12, (8, 16), False),
    ],
)
@torch.inference_mode()
def test_cosmos3_lidar_qknorm_rope_pad_bitexact(
    b, b_coords, h, w, heads, head_dim, pad, harmonics, scale_1d
):
    torch.manual_seed(123)
    device = torch.device("cuda")
    rope = LidarAxialRoPE(head_dim, heads, harmonics).to(device).eval()
    qkv = torch.randn(b, h, w, 3, heads, head_dim, device=device, dtype=torch.float32)
    coords = (
        torch.randn(b_coords, 2, h, w, device=device, dtype=torch.float32) * math.pi
    )
    scale = torch.empty(heads, 1, device=device, dtype=torch.float32).uniform_(
        -2.0, 6.0
    )
    scale_arg = scale.squeeze(-1).contiguous() if scale_1d else scale
    cos, sin = rope.cos_sin(coords)

    assert can_use_cosmos3_lidar_qknorm_rope_pad(qkv, scale_arg, cos, sin, pad)
    got = cosmos3_lidar_qknorm_rope_pad(qkv, scale_arg, cos, sin, eps=1e-6, pad=pad)
    ref = _eager_qkv_ref(qkv, scale, rope, coords, eps=1e-6, pad=pad)

    for name, actual, expected in zip(("q", "k", "v"), got, ref, strict=True):
        assert actual.is_contiguous(), name
        assert torch.equal(actual, expected), name
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), name


@torch.inference_mode()
def test_cosmos3_lidar_edge_values_and_scale_extremes():
    torch.manual_seed(7)
    device = torch.device("cuda")
    heads, head_dim, pad = 8, 64, 5
    rope = LidarAxialRoPE(head_dim, heads, (8, 64)).to(device).eval()
    qkv = torch.randn(2, 4, 16, 3, heads, head_dim, device=device, dtype=torch.float32)
    # Inject zeros, signed zeros, subnormals, NaN, +Inf, -Inf.
    qkv[0, 0, 0, :, :, :] = 0.0
    qkv[0, 0, 1, :, :, :] = -0.0
    qkv[0, 0, 2, :, :, :] = 1e-20
    qkv[0, 0, 3, 0, 0, 0] = float("nan")
    qkv[0, 0, 4, 1, 2, 5] = float("inf")
    qkv[0, 0, 5, 0, 3, 7] = float("-inf")

    scale = torch.tensor(
        [
            [-200.0],
            [-104.0],
            [-90.0],
            [-87.3365],
            [0.0],
            [math.log(10.0)],
            [50.0],
            [float("nan")],
        ],
        device=device,
        dtype=torch.float32,
    )
    coords = torch.randn(1, 2, 4, 16, device=device, dtype=torch.float32) * math.pi
    cos, sin = rope.cos_sin(coords)

    got = cosmos3_lidar_qknorm_rope_pad(qkv, scale, cos, sin, eps=1e-6, pad=pad)
    ref = _eager_qkv_ref(qkv, scale, rope, coords, eps=1e-6, pad=pad)

    for name, actual, expected in zip(("q", "k", "v"), got, ref, strict=True):
        assert torch.equal(actual.isnan(), expected.isnan()), name
        assert torch.equal(actual == float("inf"), expected == float("inf")), name
        assert torch.equal(actual == float("-inf"), expected == float("-inf")), name
        finite = expected.isfinite()
        assert torch.equal(actual[finite], expected[finite]), name


@pytest.mark.parametrize(
    "dim,heads,circular",
    [
        (128, 4, True),
        (256, 4, True),
        (512, 8, True),
        (128, 4, False),
    ],
)
@torch.inference_mode()
def test_lidar_neighborhood_attention_wiring_and_gate(fresh_gate, dim, heads, circular):
    torch.manual_seed(0)
    device = torch.device("cuda")
    attn = (
        LidarNeighborhoodAttention(
            dim=dim,
            num_heads=heads,
            kernel_size=(3, 7),
            dilation=(1, 1),
            max_harmonics=(8, 32),
            circular=circular,
        )
        .to(device)
        .eval()
    )
    attn.scale.uniform_(-1.0, 5.0)
    x = torch.randn(2, 6, 16, dim, device=device, dtype=torch.float32)
    coords = torch.randn(1, 2, 6, 16, device=device, dtype=torch.float32) * math.pi
    pad = attn.kernel_size[1] // 2 if circular else 0

    sig = (heads, dim // heads, pad > 0, False, torch.float32)
    gate = _lidar_qkv_gate(sig)
    with patch.object(gate, "disabled", True):
        eager_qkv = attn._prepare_qkv(x, coords, pad)
        eager_out = attn(x, coords)

    fused_qkv = attn._prepare_qkv(x, coords, pad)
    assert gate.verified
    assert not gate.disabled
    for actual, expected in zip(fused_qkv, eager_qkv, strict=True):
        assert torch.equal(actual, expected)

    fused_out = attn(x, coords)
    assert torch.equal(fused_out, eager_out)


@torch.inference_mode()
def test_gate_bounded_probe_oom_isolation_and_rocm_skip(monkeypatch, fresh_gate):
    torch.manual_seed(1)
    device = torch.device("cuda")
    attn = (
        LidarNeighborhoodAttention(
            dim=128,
            num_heads=4,
            kernel_size=(3, 7),
            dilation=(1, 1),
            max_harmonics=(8, 32),
            circular=True,
        )
        .to(device)
        .eval()
    )
    attn_l1 = (
        LidarNeighborhoodAttention(
            dim=256,
            num_heads=4,
            kernel_size=(3, 7),
            dilation=(1, 1),
            max_harmonics=(8, 32),
            circular=True,
        )
        .to(device)
        .eval()
    )
    x = torch.randn(4, 6, 16, 128, device=device, dtype=torch.float32)
    x_l1 = torch.randn(2, 6, 16, 256, device=device, dtype=torch.float32)
    coords = torch.randn(1, 2, 6, 16, device=device, dtype=torch.float32)
    pad = 3
    sig_l0 = (4, 32, True, False, torch.float32)
    sig_l1 = (4, 64, True, False, torch.float32)
    gate_l0 = _lidar_qkv_gate(sig_l0)
    gate_l1 = _lidar_qkv_gate(sig_l1)

    with patch.object(gate_l0, "disabled", True):
        expected = attn._prepare_qkv(x, coords, pad)
    with patch.object(gate_l1, "disabled", True):
        expected_l1 = attn_l1._prepare_qkv(x_l1, coords, pad)

    # Unverified signature during graph capture stays on eager without disabling.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    during_capture = attn._prepare_qkv(x, coords, pad)
    assert not gate_l0.verified
    assert not gate_l0.disabled
    for a, b in zip(during_capture, expected, strict=True):
        assert torch.equal(a, b)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # CPU fallback must not touch or disable the GPU gate.
    attn_cpu = LidarNeighborhoodAttention(
        dim=128,
        num_heads=4,
        kernel_size=(3, 7),
        dilation=(1, 1),
        max_harmonics=(8, 32),
        circular=True,
    ).eval()
    attn_cpu._prepare_qkv(x.cpu(), coords.cpu(), pad)
    assert not gate_l0.disabled
    assert not gate_l0.verified

    # ROCm short-circuits before importing/calling rope.cos_sin or populating cache.
    attn.rope.release_workspaces()
    monkeypatch.setattr(torch.version, "hip", "6.3.0")
    with patch.object(
        attn.rope,
        "cos_sin",
        side_effect=AssertionError("cos_sin must not run on ROCm"),
    ):
        rocm_out = attn._prepare_qkv(x, coords, pad)
    assert attn.rope._cos_sin_cache is None
    assert not gate_l0.verified
    for a, b in zip(rocm_out, expected, strict=True):
        assert torch.equal(a, b)
    monkeypatch.setattr(torch.version, "hip", None)

    # First-sight verification runs eager only on a bounded 1-row slice, not the full chunk.
    from sglang.kernels.ops import diffusion as diffusion_ops

    eager_shapes = []
    fused_shapes = []
    orig_eager = attn._eager_qkv_prep
    orig_fused = diffusion_ops.cosmos3_lidar_qknorm_rope_pad

    def record_eager(qkv, c, p):
        eager_shapes.append(tuple(qkv.shape[:2]))
        return orig_eager(qkv, c, p)

    def record_fused(qkv, *args, **kwargs):
        fused_shapes.append(tuple(qkv.shape[:2]))
        return orig_fused(qkv, *args, **kwargs)

    with (
        patch.object(attn, "_eager_qkv_prep", side_effect=record_eager),
        patch.object(
            diffusion_ops,
            "cosmos3_lidar_qknorm_rope_pad",
            side_effect=record_fused,
        ),
    ):
        first_out = attn._prepare_qkv(x, coords, pad)
    assert gate_l0.verified
    assert eager_shapes == [(1, 1)]
    assert fused_shapes == [(1, 1), (4, 6)]
    for a, b in zip(first_out, expected, strict=True):
        assert torch.equal(a, b)

    # Transient OOM propagates without disabling the verified gate or other signatures.
    with patch.object(
        diffusion_ops,
        "cosmos3_lidar_qknorm_rope_pad",
        side_effect=torch.OutOfMemoryError("simulated OOM"),
    ):
        with pytest.raises(torch.OutOfMemoryError):
            attn._prepare_qkv(x, coords, pad)
    assert gate_l0.verified
    assert not gate_l0.disabled

    # Forced mismatch on level 1 fails on the 1-row probe, disables only sig_l1,
    # and keeps the verified sig_l0 gate active.
    mismatch_shapes = []

    def bad_fused(qkv, *args, **kwargs):
        mismatch_shapes.append(tuple(qkv.shape[:2]))
        q, k, v = orig_fused(qkv, *args, **kwargs)
        return q + 1.0, k + 1.0, v + 1.0

    with patch.object(
        diffusion_ops,
        "cosmos3_lidar_qknorm_rope_pad",
        side_effect=bad_fused,
    ):
        recovered = attn_l1._prepare_qkv(x_l1, coords, pad)
    assert mismatch_shapes == [(1, 1)]
    assert gate_l1.disabled
    assert gate_l0.verified
    assert not gate_l0.disabled
    for a, b in zip(recovered, expected_l1, strict=True):
        assert torch.equal(a, b)

    # Level 0 still runs the fused path after level 1 was disabled.
    with patch.object(
        attn,
        "_eager_qkv_prep",
        side_effect=AssertionError("verified sig_l0 should stay fused"),
    ):
        still_fused = attn._prepare_qkv(x, coords, pad)
    for a, b in zip(still_fused, expected, strict=True):
        assert torch.equal(a, b)


def test_rope_cos_sin_and_coord_pyramid_caches(monkeypatch):
    device = torch.device("cuda")
    # Model buffers (coords, freqs_h, freqs_w) are allocated outside inference_mode.
    rope = LidarAxialRoPE(32, 4, (8, 32)).to(device).eval()
    coords = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
    full_coords = torch.randn(1, 2, 16, 32, device=device, dtype=torch.float32)

    with torch.inference_mode():
        c1, s1 = rope.cos_sin(coords)
        c2, s2 = rope.cos_sin(coords)
        assert c1.data_ptr() == c2.data_ptr()
        assert s1.data_ptr() == s2.data_ptr()

        # In-place mutation outside inference_mode invalidates cache via _version.
        with torch.inference_mode(False), torch.no_grad():
            coords.add_(0.5)
        c3, s3 = rope.cos_sin(coords)
        assert c3.data_ptr() != c1.data_ptr()
        assert torch.equal(c3, rope(coords).cos())
        assert torch.equal(s3, rope(coords).sin())

        # New non-inference coords object invalidates cache.
        with torch.inference_mode(False), torch.no_grad():
            coords_other = coords.clone()
        c4, _ = rope.cos_sin(coords_other)
        assert c4.data_ptr() != c3.data_ptr()

        # Buffer mutation invalidates cache.
        with torch.inference_mode(False), torch.no_grad():
            rope.freqs_h.mul_(2.0)
        c5, _ = rope.cos_sin(coords_other)
        assert c5.data_ptr() != c4.data_ptr()
        assert torch.equal(c5, rope(coords_other).cos())

        # Inference-mode-created coords do not crash and skip stale caching.
        inf_coords = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float32)
        assert inf_coords.is_inference()
        ci1, _ = rope.cos_sin(inf_coords)
        inf_coords.add_(1.0)
        ci2, _ = rope.cos_sin(inf_coords)
        assert torch.equal(ci2, rope(inf_coords).cos())
        assert not torch.equal(ci1, ci2)

        # Capture does not populate cache with graph-pool tensors.
        rope._cos_sin_cache = None
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        rope.cos_sin(coords_other)
        assert rope._cos_sin_cache is None
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

        # LidarCoordPyramid caches across chunks inside inference_mode and feeds
        # version-tracked level coords into LidarAxialRoPE.cos_sin.
        pyramid = LidarCoordPyramid((2, 2), 3)
        lv1 = pyramid.levels(full_coords)
        lv2 = pyramid.levels(full_coords)
        assert len(lv1) == 3
        assert all(a is b for a, b in zip(lv1, lv2, strict=True))
        assert not lv1[0].is_inference()
        rc1, _ = rope.cos_sin(lv1[0])
        rc2, _ = rope.cos_sin(lv2[0])
        assert rc1.data_ptr() == rc2.data_ptr()

        with torch.inference_mode(False), torch.no_grad():
            full_coords.add_(1.0)
        lv3 = pyramid.levels(full_coords)
        assert lv3[0] is not lv1[0]
        assert torch.equal(
            lv3[0], F.avg_pool2d(full_coords, kernel_size=(2, 2), stride=(2, 2))
        )


@pytest.mark.parametrize("kind", ["encoder", "decoder"])
def test_offload_and_memory_release_drop_lidar_caches(kind):
    """Offload and sleep must drop LiDAR RoPE tables and coord pyramids from the GPU."""
    pytest.importorskip("diffusers")
    from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
        _release_device_state,
    )
    from sglang.multimodal_gen.runtime.models.vaes.cosmos3_lidar.decoder import (
        LidarTransformerDecoder,
    )
    from sglang.multimodal_gen.runtime.models.vaes.cosmos3_lidar.encoder import (
        LidarTransformerEncoder,
    )

    module_cls = (
        LidarTransformerEncoder if kind == "encoder" else LidarTransformerDecoder
    )

    network = {
        "resolution": [16, 64],
        "patch_size": [2, 2],
        "depths": [1, 1, 1],
        "num_heads": [4, 4, 4],
        "window_size": [3, 7],
        "base_channels": 64,
        "z_dim": 4,
        "in_channels": 3,
        "bottleneck_3d": True,
        "bottleneck_3d_rope": True,
        "bottleneck_3d_max_t": 4,
    }
    # Built outside inference_mode, like the model buffers, so both caches fill.
    module = module_cls(network).cuda().eval()
    coords = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.float32)
    ropes = [m for m in module.modules() if isinstance(m, LidarAxialRoPE)]
    assert ropes

    def fill_caches():
        with torch.inference_mode():
            levels = module._coord_pyramid.levels(coords)
            for rope in ropes:
                rope.cos_sin(levels[-1])
        assert module._coord_pyramid._cache is not None
        assert all(rope._cos_sin_cache is not None for rope in ropes)

    def caches_empty():
        return module._coord_pyramid._cache is None and all(
            rope._cos_sin_cache is None for rope in ropes
        )

    # Sleep (release_memory_occupation) runs every submodule's release hooks.
    fill_caches()
    _release_device_state(module)
    assert caches_empty()

    # Component offload moves the whole module with .to("cpu").
    fill_caches()
    module.to("cpu")
    assert caches_empty()


@torch.inference_mode()
def test_replay_launches_and_cuda_graph(monkeypatch):
    monkeypatch.setattr(fast_launch, "_ENABLED", True)
    torch.manual_seed(9)
    device = torch.device("cuda")
    rope = LidarAxialRoPE(32, 4, (8, 32)).to(device).eval()
    qkv = torch.randn(2, 8, 24, 3, 4, 32, device=device, dtype=torch.float32)
    scale = torch.full((4, 1), math.log(10.0), device=device, dtype=torch.float32)
    coords = torch.randn(1, 2, 8, 24, device=device, dtype=torch.float32)
    cos, sin = rope.cos_sin(coords)

    from sglang.kernels.ops.diffusion.rope import cosmos3_lidar_qkv_triton as mod

    # Warmup records the @replay_launches plan; second call replays without predicate.
    cosmos3_lidar_qknorm_rope_pad(qkv, scale, cos, sin, eps=1e-6, pad=5)
    qkv2 = torch.randn_like(qkv)
    with patch.object(
        mod,
        "can_use_cosmos3_lidar_qknorm_rope_pad",
        side_effect=AssertionError("not replayed"),
    ):
        replayed = cosmos3_lidar_qknorm_rope_pad(qkv2, scale, cos, sin, eps=1e-6, pad=5)
    ref2 = _eager_qkv_ref(qkv2, scale, rope, coords, eps=1e-6, pad=5)
    for a, b in zip(replayed, ref2, strict=True):
        assert torch.equal(a, b)

    # CUDA graph capture and replay on mutated input buffer.
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        gq, gk, gv = cosmos3_lidar_qknorm_rope_pad(
            qkv, scale, cos, sin, eps=1e-6, pad=5
        )
    qkv.copy_(qkv2)
    graph.replay()
    for a, b in zip((gq, gk, gv), ref2, strict=True):
        assert torch.equal(a, b)


def test_guards_reject_unsupported_inputs():
    device = torch.device("cuda")
    qkv = torch.randn(2, 4, 8, 3, 4, 32, device=device, dtype=torch.float32)
    scale = torch.zeros(4, 1, device=device, dtype=torch.float32)
    cos = torch.ones(1, 4, 8, 4, 16, device=device, dtype=torch.float32)
    sin = torch.zeros_like(cos)

    assert not can_use_cosmos3_lidar_qknorm_rope_pad(
        qkv.cpu(), scale.cpu(), cos.cpu(), sin.cpu(), 2
    )
    assert not can_use_cosmos3_lidar_qknorm_rope_pad(
        qkv.bfloat16(), scale.bfloat16(), cos.bfloat16(), sin.bfloat16(), 2
    )
    assert not can_use_cosmos3_lidar_qknorm_rope_pad(
        qkv.transpose(1, 2), scale, cos.transpose(1, 2), sin.transpose(1, 2), 2
    )
    assert not can_use_cosmos3_lidar_qknorm_rope_pad(qkv, scale, cos, sin, -1)
    assert not can_use_cosmos3_lidar_qknorm_rope_pad(qkv, scale, cos, sin, 9)
    assert not can_use_cosmos3_lidar_qknorm_rope_pad(
        qkv, scale, cos, sin.expand(2, -1, -1, -1, -1).contiguous(), 2
    )
    qkv128 = torch.randn(1, 4, 8, 3, 4, 128, device=device, dtype=torch.float32)
    cos64 = torch.ones(1, 4, 8, 4, 64, device=device, dtype=torch.float32)
    assert not can_use_cosmos3_lidar_qknorm_rope_pad(qkv128, scale, cos64, cos64, 2)
    with torch.enable_grad():
        qkv_grad = qkv.clone().requires_grad_(True)
        assert not can_use_cosmos3_lidar_qknorm_rope_pad(qkv_grad, scale, cos, sin, 2)
    with pytest.raises(ValueError):
        cosmos3_lidar_qknorm_rope_pad(qkv, scale, cos, sin, eps=-1.0, pad=2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
