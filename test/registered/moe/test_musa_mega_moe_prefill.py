"""Numerical MATE adapter replay with real MP31 kernels and IPC collectives."""

import socket
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.srt.hardware_backend.musa import mega_moe as mega
from sglang.test.ci.ci_register import register_musa_ci

register_musa_ci(est_time=240, suite="nightly-test-1-gpu-musa", nightly=True)


def _weights(expert, device):
    w13 = torch.full(
        (512, 256), (expert + 1) / 64, dtype=torch.float8_e4m3fn, device=device
    )
    w2 = torch.full(
        (256, 256), 0.125 * (1 + expert % 4), dtype=torch.float8_e4m3fn, device=device
    )
    return w13, w2


def _experts(rank, world, device):
    layer = torch.nn.Module()
    pairs = [_weights(rank * 2 + i, device) for i in range(2)]
    for name, value in (
        ("w13_weight", torch.stack([p[0] for p in pairs])),
        ("w2_weight", torch.stack([p[1] for p in pairs])),
        ("w13_weight_scale_inv", torch.ones((2, 4, 2), device=device)),
        ("w2_weight_scale_inv", torch.full((2, 2, 2), 0.01, device=device)),
    ):
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    layer.w13_weight_scale_inv.format_ue8m0 = False
    layer.w2_weight_scale_inv.format_ue8m0 = False
    layer.num_experts = world * 2
    layer.moe_runner_config = SimpleNamespace(
        is_gated=True,
        activation="silu",
        apply_router_weight_on_input=False,
        num_fused_shared_experts=0,
        top_k=2,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
    )
    mega.stage_weights(layer)
    return layer


def _fp8_roundtrip(value, epsilon):
    groups = value.float().reshape(value.shape[0], -1, 128)
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(epsilon) / 448.0
    return ((groups / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(value)


def _reference(hidden, ids, weights):
    if hidden.shape[0] == 0:
        return torch.empty_like(hidden)
    x = _fp8_roundtrip(hidden, 1e-4)
    partials = torch.empty(
        (hidden.shape[0], 2, 256), dtype=torch.bfloat16, device=hidden.device
    )
    for expert in ids.unique().tolist():
        tokens, routes = torch.where(ids == expert)
        w13, w2 = _weights(expert, hidden.device)
        h = x[tokens] @ w13.float().t()
        gate, up = h[:, :256].bfloat16().float(), h[:, 256:].bfloat16()
        gate_act = (gate * torch.sigmoid(gate)).bfloat16()
        activation = (up * gate_act).float()
        quantized = _fp8_roundtrip(activation, 1e-10)
        partials[tokens, routes] = (quantized @ (w2.float() * 0.01).t()).bfloat16()
    return (partials.float() * weights.unsqueeze(-1)).sum(1).bfloat16()


def _worker(rank, world, port):
    import torch_musa  # noqa: F401

    torch.musa.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
    )
    device = torch.device("musa", rank)
    try:
        from sglang.srt.layers.moe.mega_moe import run_mega_routed_experts

        layer = _experts(rank, world, device)
        mega.prepare_experts([layer], group=dist.group.WORLD, capacity=256)
        buf = mega.get_buffer(layer, 2, 256, 256, group=dist.group.WORLD, capacity=256)
        patterns = [
            [129] * world,
            [0] + [257] * (world - 1),
            [1 + 128 * (r % 3) for r in range(world)],
            [128 if r % 2 else 257 for r in range(world)],
        ]
        for iteration, counts in enumerate(patterns):
            rows = counts[rank]
            torch.manual_seed(rank + iteration * world)
            hidden = (0.25 + 0.5 * torch.rand((rows, 256), device=device)).bfloat16()
            ids = (
                torch.arange(rows * 2, device=device).reshape(rows, 2)
                + rank
                + iteration
            ) % layer.num_experts
            weights = torch.rand((rows, 2), device=device)
            weights = weights / weights.sum(1, keepdim=True)
            actual = run_mega_routed_experts(
                layer,
                hidden,
                ids,
                weights,
                hidden_size=256,
                intermediate_size=256,
                top_k=2,
                num_tokens=rows,
                routed_scaling_factor=1.25,
                buf=buf,
            )
            reference = _reference(hidden, ids, weights * 1.25)
            error = (
                (actual.float() - reference.float()).abs()
                - (0.5 + 0.02 * reference.float().abs())
            ).clamp_min(0)
            violation = torch.tensor(float(error.max()) if rows else 0.0, device="cpu")
            dist.all_reduce(violation, op=dist.ReduceOp.MAX)
            assert violation.item() == 0.0, (
                f"MUSA prefill mismatch: iteration={iteration} violation={violation.item()}"
            )
    finally:
        for buf in mega._BUFFERS.values():
            buf.destroy()
        mega._BUFFERS.clear()
        dist.destroy_process_group()


def test_musa_mega_moe_prefill_reference_and_replay():
    pytest.importorskip("torch_musa")
    pytest.importorskip("mate.mega_moe")
    if not torch.musa.is_available() or torch.musa.get_device_capability() != (3, 1):
        pytest.skip("requires MP31")
    world = min(8, torch.musa.device_count())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(world, port), nprocs=world)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
