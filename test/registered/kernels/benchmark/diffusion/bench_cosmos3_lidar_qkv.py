# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 benchmark for Cosmos3-LiDAR fused QK L2-norm + AxialRoPE + circular pad."""

import collections
import math

import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import cosmos3_lidar_qknorm_rope_pad
from sglang.multimodal_gen.runtime.models.vaes.cosmos3_lidar.layers import (
    LidarAxialRoPE,
    _scaled_unit_qk,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

# Production Cosmos3-LiDAR V1.2 spatial pyramid levels (128x1808, patch 2x2, window [5, 45]):
# (B*T, H, W, num_heads, head_dim, pad, harmonics)
_CASES: dict[str, tuple[int, int, int, int, int, int, tuple[int, int]]] = {
    "level2_t20": (20, 16, 226, 8, 64, 22, (8, 113)),
    "level1_t20": (20, 32, 452, 4, 64, 22, (16, 226)),
    "level0_t9": (9, 64, 904, 4, 32, 22, (32, 452)),
    "level0_t20": (20, 64, 904, 4, 32, 22, (32, 452)),
}


def _rotate_outputs(fn, out_bytes: int):
    l2_bytes = current_arch().l2_cache_bytes
    if out_bytes >= 5 * l2_bytes:
        return fn
    keep = collections.deque(maxlen=min(100, math.ceil(5 * l2_bytes / out_bytes) + 1))

    def run(*args):
        out = fn(*args)
        keep.append(out)
        return out

    return run


def _eager_qkv_prep(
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


@marker.parametrize(
    "case",
    list(_CASES),
    ["level2_t20", "level0_t9"],
)
@marker.benchmark("provider", ["eager", "fused"], gate=["fused"])
def benchmark(case: str, provider: str):
    torch.cuda.empty_cache()
    b, h, w, heads, head_dim, pad, harmonics = _CASES[case]
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261207)

    qkv = torch.randn(
        b, h, w, 3, heads, head_dim, device=device, dtype=torch.float32, generator=gen
    )
    scale = torch.full((heads, 1), math.log(10.0), device=device, dtype=torch.float32)
    coords = (
        torch.randn(1, 2, h, w, device=device, dtype=torch.float32, generator=gen)
        * math.pi
    )
    rope = LidarAxialRoPE(head_dim, heads, harmonics).to(device).eval()
    out_bytes = 3 * b * h * (w + 2 * pad) * heads * head_dim * 4

    if provider == "eager":
        fn = lambda qkv_in, scale_in, coords_in: _eager_qkv_prep(
            qkv_in, scale_in, rope, coords_in, 1e-6, pad
        )
        args = (qkv, scale, coords)
    else:
        cos, sin = rope.cos_sin(coords)
        fn = lambda qkv_in, scale_in, cos_in, sin_in: cosmos3_lidar_qknorm_rope_pad(
            qkv_in, scale_in, cos_in, sin_in, eps=1e-6, pad=pad
        )
        args = (qkv, scale, cos, sin)

    return marker.do_bench(
        _rotate_outputs(fn, out_bytes),
        input_args=args,
        use_cuda_graph=False,
        warmup_iters=5,
        replay_iters=20,
        estimated_time_ms=200.0,
    )


if __name__ == "__main__":
    benchmark.run()
