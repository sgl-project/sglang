"""One token of a Kimi K2.x int4 W4A16 MoE (TP8 and TP4 shapes) on gfx942:
same bits with the kernel on and off; two tokens stay on Triton."""

import os
import sys

import pytest
import torch

from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx942_supported(), reason="needs gfx942"
)

E, H, TOPK, G = 384, 7168, 8, 32


@pytest.fixture(scope="module", autouse=True)
def _runtime_scaffolding():
    """`fused_experts` needs global server args and a TP group (single rank, gloo)."""
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29643")
    if not torch.distributed.is_initialized():
        init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
    if not model_parallel_is_initialized():
        publish_build_topology(tp_size=1, ep_size=1, pp_size=1)
        initialize_model_parallel(backend="gloo")


def _weights(inter):
    g = torch.Generator(device="cuda").manual_seed(inter)
    w1 = torch.randint(
        0, 256, (E, 2 * inter, H // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    s1 = (
        torch.rand(E, 2 * inter, H // G, device="cuda", generator=g) * 0.02 + 0.001
    ).bfloat16()
    w2 = torch.randint(
        0, 256, (E, H, inter // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    s2 = (
        torch.rand(E, H, inter // G, device="cuda", generator=g) * 0.02 + 0.001
    ).bfloat16()
    return w1, s1, w2, s2


def _tokens(m, seed):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, H, generator=g) * 0.5).bfloat16().cuda()
    ids = (
        torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)])
        .int()
        .cuda()
    )
    tw = torch.rand(m, TOPK, generator=g)
    return x, ids, (tw / tw.sum(-1, keepdim=True)).float().cuda()


def _moe(weights, inter, x, ids, tw, *, kernel, inplace=False):
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    w1, s1, w2, s2 = weights
    config = MoeRunnerConfig(
        num_experts=E,
        num_local_experts=E,
        top_k=TOPK,
        intermediate_size_per_partition=inter,
        activation="silu",
        is_gated=True,
        inplace=inplace,
    )
    os.environ["SGLANG_ROCM_INT4_MOE_M1"] = "1" if kernel else "0"
    try:
        out = fused_experts(
            x.clone(),
            w1,
            w2,
            StandardTopKOutput(tw, ids, None),
            config,
            use_int4_w4a16=True,
            w1_scale=s1,
            w2_scale=s2,
            block_shape=[0, G],
        )
    finally:
        os.environ.pop("SGLANG_ROCM_INT4_MOE_M1", None)
    return out.clone()


def _count_kernel_runs(monkeypatch):
    import sglang.srt.layers.moe.rocm_int4_moe_m1 as m

    runs = [0]
    orig = m.maybe_int4_moe_m1

    def counted(*args, **kwargs):
        out = orig(*args, **kwargs)
        runs[0] += out is not None
        return out

    monkeypatch.setattr(m, "maybe_int4_moe_m1", counted)
    return runs


@pytest.mark.parametrize("inter", [256, 512])
@pytest.mark.parametrize("inplace", [False, True])
def test_one_token_bit_identical(inter, inplace, monkeypatch):
    runs = _count_kernel_runs(monkeypatch)
    weights = _weights(inter)
    for seed in range(8):
        x, ids, tw = _tokens(1, seed)
        ref = _moe(weights, inter, x, ids, tw, kernel=False, inplace=inplace)
        out = _moe(weights, inter, x, ids, tw, kernel=True, inplace=inplace)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (inter, seed)
    assert runs[0] == 8


@pytest.mark.parametrize("inter", [256, 512])
def test_two_tokens_use_triton(inter, monkeypatch):
    runs = _count_kernel_runs(monkeypatch)
    x, ids, tw = _tokens(2, 99)
    _moe(_weights(inter), inter, x, ids, tw, kernel=True)
    assert runs[0] == 0


@pytest.mark.parametrize("inter", [256, 512])
def test_bit_identical_while_gpu_is_busy(inter):
    weights = _weights(inter)
    ins = [_tokens(1, seed) for seed in range(8)]
    refs = [_moe(weights, inter, *i, kernel=False) for i in ins]
    other = torch.cuda.Stream()
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.empty_like(a)
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    for _ in range(50):
        with torch.cuda.stream(other):
            for _ in range(8):
                torch.mm(a, a, out=b)
        for _ in range(5):
            for i, ref in zip(ins, refs):
                out = _moe(weights, inter, *i, kernel=True)
                bad += (out.view(torch.int16) != ref.view(torch.int16)).any()
        torch.cuda.synchronize()
    assert int(bad) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
