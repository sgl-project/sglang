# SPDX-License-Identifier: Apache-2.0
"""Routing, block scales and graph replay for SM90 block-FP8 experts."""

import functools
import math
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.jit.utils.common import get_ci_test_range
from sglang.kernels.ops.moe.routed_block_fp8 import (
    _SHAPES,
    _jit_routed_block_fp8,
    can_use_routed_block_fp8,
    routed_block_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SM90 required",
)


SHAPES = get_ci_test_range(
    sorted(_SHAPES), [(2048, 512, 8), (2048, 256, 8), (4096, 128, 10), (7168, 256, 9)]
)
TOKENS = get_ci_test_range([1, 2, 3, 4, 7, 8, 9, 16], [1, 2, 8, 16])


@pytest.fixture(scope="module", autouse=True)
def _compile():
    parallel_compile(
        functools.partial(_jit_routed_block_fp8, *shape) for shape in SHAPES
    )


def _inputs(tokens, h=2048, i=512, k=8):
    experts = 16
    rng = torch.Generator(device="cuda").manual_seed(31 + tokens)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=rng)

    def matrix(n, d):
        w = (rand(experts, n, d) * 76).clamp_(-448, 448).to(torch.float8_e4m3fn)
        scales = torch.rand(experts, n // 128, d // 128, generator=rng, device="cuda")
        return w, (scales + 0.5) / (76 * math.sqrt(d))

    w13, s13 = matrix(2 * i, h)
    w2, s2 = matrix(h, i)
    x = rand(tokens, h).bfloat16()
    if k == 9:
        # Eight routed experts and a fixed shared expert with unit weight.
        logits, ids = rand(tokens, experts - 1).topk(k - 1)
        ids = F.pad(ids, (0, 1), value=experts - 1)
        weights = F.pad(logits.softmax(-1), (0, 1), value=1.0)
    else:
        logits, ids = rand(tokens, experts).topk(k)
        weights = logits.softmax(-1)
    return x, w13, w2, s13, s2, weights, ids.int()


def _reference(x, w13, w2, s13, s2, weights, ids):
    def dequant(w, scale):
        n, d = w.shape
        blocks = w.float().view(n // 128, 128, d // 128, 128)
        return (blocks * scale[:, None, :, None]).view(n, d)

    out = torch.zeros_like(x, dtype=torch.float32)
    for e in range(w13.shape[0]):
        t, j = (ids == e).nonzero(as_tuple=True)
        if not t.numel():
            continue
        gate, up = (x[t].float() @ dequant(w13[e], s13[e]).T).chunk(2, dim=-1)
        down = (F.silu(gate) * up) @ dequant(w2[e], s2[e]).T
        out.index_add_(0, t, down * weights[t, j, None])
    return out


def _check(actual, expected, limit):
    assert torch.isfinite(actual).all()
    error = (actual.float() - expected).norm(dim=-1)
    assert torch.all(error <= limit * expected.norm(dim=-1)), error


@pytest.mark.parametrize("h,i,k", SHAPES)
@pytest.mark.parametrize("tokens", TOKENS)
@torch.inference_mode()
def test_graph_reroutes_experts(h, i, k, tokens):
    """Change group membership, spill past eight slots and drop entire rows in one graph."""
    args = _inputs(tokens, h, i, k)
    x, w13, w2, _, _, weights, ids = args
    assert can_use_routed_block_fp8(*args)
    scale = 0.625

    def launch():
        return routed_block_fp8(*args, routed_scaling_factor=scale)

    expected = launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch()
    graph.replay()
    assert torch.equal(out, expected)
    # Direct BF16 GEMV and group-quantized FP8 MMA have different rounding.
    direct = tokens == 1 or (tokens == 2 and h * i <= 512 * 1024)
    tolerance = 0.01 if direct else 0.08
    _check(out, _reference(*args) * scale, tolerance)
    original = ids.clone()
    ids.copy_(original[0].expand_as(ids))
    x.neg_()
    weights.copy_(weights.flip(1))
    graph.replay()
    _check(out, _reference(*args) * scale, tolerance)
    # Multiple slots can select the same expert even within one token.
    ids.zero_()
    graph.replay()
    _check(out, _reference(*args) * scale, tolerance)
    # No route selects expert zero. A masked slot must not leak
    # non-finite values from a speculative weight load at that address.
    w2[0].view(torch.uint8).fill_(0x7F)  # E4M3 NaN
    ids.copy_(original.clamp_min(1))
    ids[:, 1::2] = w13.shape[0]
    ids[0] = -1
    weights.masked_fill_((ids < 0) | (ids >= w13.shape[0]), float("nan"))
    graph.replay()
    _check(out, _reference(*args) * scale, tolerance)
    assert torch.count_nonzero(out[0]) == 0


@torch.inference_mode()
def test_fallback_for_incompatible_layouts():
    x, w13, w2, s13, s2, weights, ids = _inputs(1)
    shifted = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)[1:].view_as(x)
    for bad_x, bad_s, bad_ids in (
        (shifted, s13, ids),
        (x, s13.transpose(1, 2), ids),
        (x, s13.bfloat16(), ids),
        (x, s13, ids.long()),
    ):
        assert not can_use_routed_block_fp8(bad_x, w13, w2, bad_s, s2, weights, bad_ids)


@pytest.mark.parametrize("tokens", [0, 17])
@torch.inference_mode()
def test_unsupported_token_count(tokens):
    assert not can_use_routed_block_fp8(*_inputs(tokens))


@torch.inference_mode()
def test_grouped_quantization_rounding():
    # A peak of 192 and a value of 72 put the FP8 conversion at a tie.
    # Ordinary division and the runner's fast division round differently.
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.moe_runner.triton import fused_experts_none_to_triton
    from sglang.srt.runtime_context import get_context, get_parallel

    args = _inputs(8)
    x, w13, w2, s13, s2, weights, _ = args
    x.zero_()
    x[:, 0] = 192
    x[:, 1] = 72
    w13.zero_()
    w13[:, :, 1] = 1
    w2.zero_()
    w2[:, :, 0] = 1
    s13.fill_(2**-6)
    s2.fill_(1)
    weights.zero_()
    weights[:, 0] = 1
    with (
        get_context().override_server_args(model_path="dummy"),
        get_parallel().override(tp_group=None),
        envs.SGLANG_OPT_HOPPER_BLOCK_FP8_MOE.override(False),
    ):
        ref = fused_experts_none_to_triton(*_runner_args(args)).hidden_states
    assert torch.all(ref > 0)
    assert torch.equal(routed_block_fp8(*args), ref)


def _runner_args(args, *, inplace=False, factor=None):
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    x, w13, w2, s13, s2, weights, ids = args
    dispatch = StandardDispatchOutput(x, None, StandardTopKOutput(weights, ids, None))
    info = TritonMoeQuantInfo(
        w13_weight=w13,
        w2_weight=w2,
        w13_scale=s13,
        w2_scale=s2,
        use_fp8_w8a8=True,
        block_shape=[128, 128],
    )
    cfg = MoeRunnerConfig(
        num_experts=w13.shape[0],
        num_local_experts=w13.shape[0],
        top_k=ids.shape[1],
        inplace=inplace,
        routed_scaling_factor=factor,
    )
    return dispatch, info, cfg


@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_triton_runner_scaling_and_aliasing(tokens, inplace, packed):
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.moe_runner.triton import (
        _try_routed_block_fp8,
        fused_experts_none_to_triton,
    )
    from sglang.srt.layers.moe.topk import StandardTopKOutputPacked
    from sglang.srt.runtime_context import get_context, get_exec

    args = _inputs(tokens)
    x = args[0]
    dispatch, info, cfg = _runner_args(args, inplace=inplace, factor=0.5)
    if packed:
        # The standard format may also carry an auxiliary packed representation.
        topk = dispatch.topk_output
        dispatch = dispatch._replace(
            topk_output=StandardTopKOutputPacked(*topk, torch.zeros_like(topk.topk_ids))
        )
    with (
        get_context().override_server_args(model_path="dummy"),
        envs.SGLANG_OPT_HOPPER_BLOCK_FP8_MOE.override(True),
    ):
        with get_exec().deterministic.override(enable_deterministic_inference=True):
            assert _try_routed_block_fp8(dispatch, info, cfg) is None
        info.w2_block_shape = [128, 64]
        assert _try_routed_block_fp8(dispatch, info, cfg) is None
        info.w2_block_shape = None
        cfg.apply_router_weight_on_input = True
        assert _try_routed_block_fp8(dispatch, info, cfg) is None
        cfg.apply_router_weight_on_input = False
        expected = routed_block_fp8(*args, routed_scaling_factor=0.5)
        out = fused_experts_none_to_triton(dispatch, info, cfg).hidden_states
        assert (out.data_ptr() == x.data_ptr()) == inplace
        assert torch.equal(out, expected)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 GPUs")
@pytest.mark.parametrize("tokens", [1, 8])
@torch.inference_mode()
def test_multi_gpu_non_current_device_and_ep(tokens):
    """Verify non-current device dispatch, CUDA graph capture and 2-GPU EP sum."""
    assert torch.cuda.current_device() == 0
    args = _inputs(tokens)
    x, w13, w2, s13, s2, weights, ids = args
    expected = _reference(*args)
    tolerance = 0.01 if tokens == 1 else 0.08

    # Run on cuda:1 while cuda:0 remains the current device.
    dev1 = torch.device("cuda:1")
    args1 = tuple(t.to(dev1) for t in args)
    assert can_use_routed_block_fp8(*args1)
    eager1 = routed_block_fp8(*args1)
    assert eager1.device == dev1
    _check(eager1.cpu(), expected.cpu(), tolerance)

    with torch.cuda.device(dev1):
        torch.cuda.synchronize(dev1)
        stream1 = torch.cuda.Stream(device=dev1)
        with torch.cuda.stream(stream1):
            routed_block_fp8(*args1)
        graph1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph1, stream=stream1):
            captured1 = routed_block_fp8(*args1)
        graph1.replay()
        stream1.synchronize()
    assert torch.equal(captured1, eager1)

    # Split 16 experts evenly across cuda:0 and cuda:1 (non-local IDs are skipped).
    half = w13.shape[0] // 2
    ids0 = ids.clone()
    ids0[ids0 >= half] = -1
    out0 = routed_block_fp8(
        x,
        w13[:half].contiguous(),
        w2[:half].contiguous(),
        s13[:half].contiguous(),
        s2[:half].contiguous(),
        weights,
        ids0,
    )

    ids_dev1 = ids.to(dev1)
    ids1 = (ids_dev1 - half).to(torch.int32)
    ids1[(ids_dev1 < half) | (ids_dev1 >= w13.shape[0])] = -1
    out1 = routed_block_fp8(
        x.to(dev1),
        w13[half:].contiguous().to(dev1),
        w2[half:].contiguous().to(dev1),
        s13[half:].contiguous().to(dev1),
        s2[half:].contiguous().to(dev1),
        weights.to(dev1),
        ids1,
    )
    combined = out0.float() + out1.to(out0.device).float()
    _check(combined.bfloat16(), expected, tolerance)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
