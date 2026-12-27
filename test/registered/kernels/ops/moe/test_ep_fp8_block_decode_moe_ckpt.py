"""The EP block-FP8 decode MoE on checkpoint-layout experts (``ckpt=True``: [gate; up] W13, plain W2, fp32 128 x 128
power-of-two block scales) equals it on the trtllm-gen MXFP8 copy of the same weights bitwise: the per-32 weight
scales of that copy are the block scales repeated, and both feed the same per-32 token and intermediate scales.
Needs 8 SM100 GPUs with NVLink multicast.

Usage::

    python test/registered/kernels/ops/moe/test_ep_fp8_block_decode_moe_ckpt.py
"""

from __future__ import annotations

import atexit
import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="8-gpu-b300")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# Routed experts on 8 ranks
E, TOP_K, HIDDEN, INTER, TOKENS_PER_RANK = 32, 8, 6144, 2048, 32


def _quant_blocks(w: torch.Tensor, g: torch.Generator):
    """[E, M, K] f32 -> e4m3, power-of-two fp32 scales [E, M / 128, K / 128]; random block gains make scales vary."""
    e, m, k = w.shape
    blk = w.view(e, m // 128, 128, k // 128, 128)
    gain = torch.empty(e, m // 128, 1, k // 128, 1, device=w.device)
    blk = blk * gain.uniform_(-2.0, 2.0, generator=g).exp2()
    scale = (blk.abs().amax(dim=(2, 4), keepdim=True) / 448.0).log2().ceil().exp2()
    q = (blk / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(e, m, k), scale.view(e, m // 128, k // 128).contiguous()


def _weights(dev: torch.device, rank: int):
    g = torch.Generator(device=dev).manual_seed(4321 + rank)
    parts = {"w13": [], "s13": [], "w2": [], "s2": []}
    for _ in range(0, E, 8):  # chunks keep the fp32 transient small
        a = torch.randn(8, 2 * INTER, HIDDEN, device=dev, generator=g) * HIDDEN**-0.5
        b = torch.randn(8, HIDDEN, INTER, device=dev, generator=g) * INTER**-0.5
        for src, wn, sn in ((a, "w13", "s13"), (b, "w2", "s2")):
            q, s = _quant_blocks(src, g)
            parts[wn].append(q)
            parts[sn].append(s)
    return tuple(
        torch.cat(parts[n]) for n in ("w13", "s13", "w2", "s2")
    )  # W13 rows [up; gate]


def _trtllm_layout(w13_ug, s13_ug, w2, s2):
    import sglang.srt.layers.quantization.fp8_utils  # noqa: F401  (before the runner)
    from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

    def ue8m0(s):  # power-of-two block scales -> per-32 exponents [E, M, K / 32]
        e = (s.log2().round() + 127).to(torch.uint8)
        return e.repeat_interleave(128, 1).repeat_interleave(4, 2).contiguous()

    layer = torch.nn.Module()
    for name, t in (
        ("w13_weight", w13_ug.clone()),
        ("w2_weight", w2.clone()),
        ("w13_weight_scale_inv", ue8m0(s13_ug)),
        ("w2_weight_scale_inv", ue8m0(s2)),
    ):
        setattr(layer, name, torch.nn.Parameter(t, requires_grad=False))
    flashinfer_trtllm.align_mxfp8_moe_weights_for_flashinfer_trtllm(layer)
    return tuple(
        getattr(layer, n).data
        for n in (
            "w13_weight",
            "w13_weight_scale_inv",
            "w2_weight",
            "w2_weight_scale_inv",
        )
    )


@cache_once
def _setup():
    from sglang.kernels.ops.moe.ep_fp8_block_decode_moe import EPBuffers

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", device_id=dev)
    atexit.register(dist.destroy_process_group)
    w13_ug, s13_ug, w2, s2 = _weights(dev, rank)
    # MegaMoE keeps the checkpoint's [gate; up] order
    flip = lambda t: (
        t.view(E, 2, t.shape[1] // 2, -1).flip(1).reshape(t.shape).contiguous()
    )
    ckpt_w = (flip(w13_ug), flip(s13_ug), w2, s2)
    mx_w = _trtllm_layout(w13_ug, s13_ug, w2, s2)
    kw = dict(
        num_experts=E,
        top_k=TOP_K,
        hidden=HIDDEN,
        inter=INTER,
        tokens_per_rank=TOKENS_PER_RANK,
    )
    mx_bufs = EPBuffers(dist.group.WORLD, dev, **kw)
    ckpt_bufs = EPBuffers(dist.group.WORLD, dev, ckpt=True, **kw)
    return dev, rank, mx_w, ckpt_w, mx_bufs, ckpt_bufs


# a rank's token count; "uneven": each rank a different count; empty: some top-k slots unused
@pytest.mark.parametrize(
    "tokens,uneven,empty",
    [(1, False, False), (13, False, True), (32, False, False), (32, True, False)],
)
def test_ep_fp8_block_decode_moe_ckpt_matches_mxfp8(
    tokens: int, uneven: bool, empty: bool
) -> None:
    from sglang.kernels.ops.moe.ep_fp8_block_decode_moe import (
        ep_fp8_block_decode_moe as op,
    )

    dev, rank, mx_w, ckpt_w, mx_bufs, ckpt_bufs = _setup()
    world = dist.get_world_size()
    t = max(1, tokens - 3 * rank) if uneven else tokens
    g = torch.Generator(device=dev).manual_seed(7 + tokens + rank)
    x = (torch.randn(t, HIDDEN, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(E * world, generator=g, device=dev)[:TOP_K] for _ in range(t)]
    ).int()
    if empty:
        ids[::3, 1] = -1
    w = torch.softmax(torch.randn(t, TOP_K, generator=g, device=dev), -1)
    for _ in range(3):  # both epoch phases of the symmetric buffers
        y_mx = op(x, ids, w, *mx_w, mx_bufs, weight_scale=2.5)
        y_ckpt = op(x, ids, w, *ckpt_w, ckpt_bufs, weight_scale=2.5)
        torch.cuda.synchronize()
        assert torch.equal(y_mx, y_ckpt)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
