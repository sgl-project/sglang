"""DualCol indexed projections, checkpoint layout and output contract."""

import gc
import os
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.srt.layers.moe import dualcol
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization.mxfp4_dualcol import Mxfp4DualColMethod
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@pytest.fixture(scope="module", autouse=True)
def nccl_group():
    if not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
        pytest.skip("Run this module directly to launch its two GPU workers")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(seconds=120), device_id=torch.device("cuda", rank)
    )
    yield
    gc.collect()
    torch.cuda.synchronize()
    dist.destroy_process_group()


def _weights(experts, n, k):
    return (
        torch.randint(256, (experts, n, k // 2), device="cuda", dtype=torch.uint8).view(
            torch.int8
        ),
        torch.randint(
            120, 125, (experts, n, k // 32), device="cuda", dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
    )


def _reference_routed(x, ids, packed, scales, routed=False):
    # Independent E2M1 lookup and E8M0 scaling; low nibble is element 2j.
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=x.device,
        dtype=torch.float64,
    )
    packed, scales = packed.view(torch.uint8), scales.view(torch.uint8)
    values = torch.stack((lut[(packed & 15).long()], lut[(packed >> 4).long()]), -1)
    weight = values.flatten(-2) * torch.exp2(scales.double() - 127).repeat_interleave(
        32, -1
    )
    result = torch.zeros(
        ids.numel(), packed.shape[1], device=x.device, dtype=torch.float64
    )
    for expert in range(packed.shape[0]):
        rows = (ids.flatten() == expert).nonzero().flatten()
        source = rows if routed else rows // ids.shape[1]
        result[rows] = x[source].double() @ weight[expert].T
    return result.to(x.dtype)


@pytest.mark.parametrize("tokens", [0, 5, 160])
@pytest.mark.parametrize("routed", [False, True])
def test_routed_projection(tokens, routed):
    torch.manual_seed(123)
    packed, scales = _weights(5, 104, 96)  # Both N and K require Humming padding.
    projection = dualcol.HummingProjection(packed, scales)
    x = torch.randn(
        tokens * 3 if routed else tokens, 96, device="cuda", dtype=torch.bfloat16
    )
    ids = torch.randint(5, (tokens, 3), device="cuda", dtype=torch.int32)
    ids[::3, 1] = -1

    actual = projection(x, ids, routed=routed)
    torch.testing.assert_close(
        actual, _reference_routed(x, ids, packed, scales, routed), rtol=1e-2, atol=2e-2
    )
    assert torch.count_nonzero(actual[ids.flatten() < 0]) == 0


@pytest.mark.parametrize("limit", [None, 10.0])
def test_activation_matches_native(limit):
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import act_and_mul_triton

    torch.manual_seed(456)
    z = (torch.randn(160 * 3, 288 * 2, device="cuda") * 5).bfloat16()
    expected = torch.empty_like(z[:, :288])
    up, gate = z.chunk(2, -1)
    act_and_mul_triton(
        torch.cat((gate, up), -1), expected, {}, activation="silu", swiglu_limit=limit
    )
    torch.testing.assert_close(dualcol._activate(z, limit), expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [0, 5, 40, 160])
def test_dualcol_owned_columns_and_graph_replay(tokens, monkeypatch):
    from sglang.srt import runtime_context
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2
    torch.manual_seed(456)
    hidden, intermediate = 128, 64
    w13, s13 = _weights(5, 2 * intermediate, hidden)
    w2, s2 = _weights(5, hidden, intermediate)
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(5, (tokens, 3), device="cuda", dtype=torch.int32)
    ids[:, -1] = -1
    weights = torch.softmax(torch.randn(tokens, 3, device="cuda"), -1)

    def shard_fc1(weight):
        up, gate = weight.view(torch.uint8).chunk(2, 1)
        return torch.cat(
            (up.chunk(world, 1)[rank], gate.chunk(world, 1)[rank]), 1
        ).view(weight.dtype)

    layer = torch.nn.Module()
    layer.moe_tp_size = world
    for name, value in (
        ("w13_weight", shard_fc1(w13)),
        ("w13_weight_scale_inv", shard_fc1(s13)),
        ("w2_weight", w2.chunk(world, 1)[rank].contiguous()),
        ("w2_weight_scale_inv", s2.chunk(world, 1)[rank].contiguous()),
    ):
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    method = Mxfp4DualColMethod(None, prefix="test")
    config = MoeRunnerConfig(
        num_experts=5,
        num_local_experts=5,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate // world,
        top_k=3,
        params_dtype=torch.bfloat16,
        swiglu_limit=10.0,
        layer=layer,
    )
    method.create_moe_runner(layer, config)
    assert method.runner.config is config
    assert method.runner.runner_backend == method.get_moe_runner_backend(layer)
    method.process_weights_after_loading(layer)
    assert not hasattr(layer, "w13_weight") and not hasattr(layer, "w2_weight")
    # Supply only the process group; projections and dispatcher tensors are real.
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(
            moe_tp_group=SimpleNamespace(device_group=dist.group.WORLD)
        ),
    )

    def reference():
        z = _reference_routed(x, ids, w13, s13).float()
        up, gate = z.chunk(2, -1)
        a = (
            up.clamp(-10, 10)
            * torch.nn.functional.silu(gate.clamp(max=10)).bfloat16().float()
        ).bfloat16()
        y = _reference_routed(a, ids, w2, s2, routed=True)
        return (
            (y.view(tokens, 3, hidden).float() * weights[..., None]).sum(1).bfloat16()
        )

    def run(assemble=False):
        dispatch = StandardDispatchOutput(x, None, StandardTopKOutput(weights, ids, x))
        output = method.apply(layer, dispatch).hidden_states
        if assemble:
            dist.all_reduce(output)
        return output

    owned = run()
    mask = torch.arange(hidden, device="cuda") // (hidden // world) != rank
    assert torch.count_nonzero(owned[:, mask]) == 0
    dist.all_reduce(owned)
    torch.testing.assert_close(owned, reference(), rtol=2e-2, atol=3e-3)
    if tokens:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(assemble=True)
        x.add_(0.25)
        ids.add_(1).remainder_(5)
        for _ in range(2):
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, reference(), rtol=2e-2, atol=3e-3)


@pytest.mark.parametrize(
    "case", ["weight", "scale", "shard", "presharded", "full", "shape"]
)
def test_fc2_checkpoint_layout(case):
    rank, world = dist.get_rank(), dist.get_world_size()
    valid = case in ("weight", "scale")
    rows, cols = 127 if case == "shape" else 128, 2 if case == "scale" else 32
    source = torch.arange(rows * cols, device="cuda").view(rows, cols)
    output = torch.empty(64, cols, device="cuda", dtype=source.dtype)
    layer = SimpleNamespace(
        _experimental_dualcol=True,
        moe_tp_rank=rank,
        moe_tp_size=world,
        use_presharded_weights=case == "presharded",
        use_padded_loading=False,
        quant_config=None,
    )
    with nullcontext() if valid else pytest.raises(ValueError):
        FusedMoE._load_w2(
            layer,
            output,
            1,
            "w1" if case == "shard" else "w2",
            source,
            load_full=case == "full",
        )
    if valid:
        torch.testing.assert_close(output, source.chunk(world, 0)[rank], rtol=0, atol=0)


def test_unsupported_configs():
    method = Mxfp4DualColMethod(None, prefix="test")
    for option, value in dict(
        activation="gelu",
        is_gated=False,
        apply_router_weight_on_input=True,
        no_combine=True,
        gemm1_alpha=1.7,
        gemm1_clamp_limit=10.0,
    ).items():
        config = MoeRunnerConfig(params_dtype=torch.bfloat16)
        setattr(config, option, value)
        with pytest.raises(ValueError, match="DualCol"):
            method.create_moe_runner(None, config)
    for option, value in dict(
        hidden_size=127,
        intermediate_size_per_partition=31,
        params_dtype=torch.float16,
        with_bias=True,
    ).items():
        args = dict(
            num_experts=5,
            hidden_size=128,
            intermediate_size_per_partition=32,
            params_dtype=torch.bfloat16,
        )
        args[option] = value
        with pytest.raises(ValueError, match="DualCol"):
            method.create_weights(SimpleNamespace(moe_ep_size=1, moe_tp_size=2), **args)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,), timeout=240)
