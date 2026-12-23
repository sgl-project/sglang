"""Fused Inkling-2 EP routed_partial + Lamport push all-reduce tests.

Compares ``routed_partial_all_reduce`` (1-shot and 2-shot push) against the
unfused reference ``all_reduce(routed_partial(...)).to(torch.bfloat16)`` across
NVFP4-scaled FP32, unscaled FP32, and BF16 inputs, edge cases, interleaving
with plain CustomAllReduceV2, CUDA-graph capture/replay, and Inkling2MoE
dispatch integration.

Run with ``python <this file>``; it relaunches under torchrun on 2 and 4 GPUs.
"""

from __future__ import annotations

import atexit
import logging
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
from sglang.kernels.ops.communication.inkling2_comm import (
    routed_partial_all_reduce,
    routed_partial_all_reduce_fits,
)
from sglang.kernels.ops.moe.inkling2_moe import routed_partial
from sglang.kernels.ops.moe.inkling2_route import route_metadata
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.models.inkling_common import inkling2_moe as moe
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip),
    reason="CUDA-only kernel",
)

H = 4608
TOP_K = 8


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    world_coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    ps._WORLD = world_coord
    get_parallel().override_permanently(world_group=world_coord)
    coord = ps.GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=local_rank,
        torch_distributed_backend="nccl",
        use_pynccl=True,
        use_mscclpp=False,
        use_custom_allreduce=True,
        use_torch_symm_mem_all_reduce=False,
        use_hpu_communicator=False,
        use_xpu_communicator=False,
        group_name="tp",
    )
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    assert coord.ca_comm is not None and not coord.ca_comm.disabled
    assert coord.ca_comm.obj.push is not None
    register_comm_cleanup(coord.ca_comm)
    return coord, coord.ca_comm


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    coord, _ = _init()
    out = [torch.empty_like(t) for _ in range(coord.world_size)]
    dist.all_gather(out, t, group=coord.device_group)
    return out


def _rank_order_ref(partial_fp32: torch.Tensor) -> torch.Tensor:
    """Exact rank-order FP32 sum across all ranks, rounded once to BF16."""
    gathered = _gather(partial_fp32)
    acc = torch.zeros_like(partial_fp32)
    for t in gathered:
        acc = acc + t
    return acc.to(torch.bfloat16)


def _make_inputs(
    tokens: int,
    hidden: int = H,
    top_k: int = TOP_K,
    local_experts: int = 96,
    *,
    dtype: torch.dtype = torch.float32,
    scaled: bool = True,
    seed: int = 0,
    route_mode: str = "uniform",
):
    coord, _ = _init()
    world = coord.world_size
    rank = coord.rank_in_group
    experts = local_experts * world
    device = torch.device("cuda", rank)

    g_route = torch.Generator(device=device).manual_seed(1000 + seed)
    if route_mode == "uniform":
        ids = torch.stack(
            [
                torch.randperm(experts, device=device, generator=g_route)[:top_k]
                for _ in range(max(tokens, 1))
            ]
        )[:tokens].int()
    elif route_mode == "rank0_only":
        ids = torch.randint(
            0, local_experts, (tokens, top_k), device=device, generator=g_route
        ).int()
    elif route_mode == "single_expert_last_rank":
        ids = torch.full((tokens, top_k), experts - 1, device=device, dtype=torch.int32)
    else:
        raise ValueError(route_mode)
    weights = torch.rand(tokens, top_k, device=device, generator=g_route)
    if tokens > 0:
        src2dst, _, _, _, offsets, *_ = route_metadata(
            ids.flatten(),
            weights.flatten(),
            rank * local_experts,
            local_experts,
            experts,
        )
    else:
        src2dst = torch.empty(0, device=device, dtype=torch.int32)
        offsets = torch.zeros(local_experts + 1, device=device, dtype=torch.int32)

    g_x = torch.Generator(device=device).manual_seed(5000 + seed * 17 + rank)
    rows = tokens * top_k
    x = (torch.randn((rows, hidden), device=device, generator=g_x) * 16.0).to(dtype)
    if rows > 0:
        x[0, : min(64, hidden)] = 0.0
    if scaled:
        x_amax = (
            torch.rand((rows,), device=device, dtype=torch.float32, generator=g_x) * 2.0
            + 0.1
        )
        w_amax = (
            torch.rand(
                (local_experts,), device=device, dtype=torch.float32, generator=g_x
            )
            * 2.0
            + 0.1
        )
        w_denom = torch.tensor([2688.0], device=device, dtype=torch.float32)
        scales = (x_amax, w_amax, w_denom)
    else:
        scales = None
    return x, offsets, src2dst, scales


def _assert_matches(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    # Bit-exact match against the rank-order FP32 -> BF16 reference (including +0.0)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), (
        f"max diff {(actual.float() - expected.float()).abs().max().item()}"
    )
    # Bit-exact consistency across all ranks (uint8 because NCCL rejects int16)
    bits = actual.view(torch.uint8)
    for i, other in enumerate(_gather(bits)):
        assert torch.equal(other, bits), f"rank {i} bits differ"


@pytest.mark.parametrize(
    "tokens", [1, 2, 3, 7, 8, 16, 24, 32, 35, 36, 40, 48, 56, 64, 96, 128, 192, 256]
)
def test_parity_nvfp4_scaled(tokens: int):
    _, ca = _init()
    comm = ca.obj
    x, offsets, src2dst, scales = _make_inputs(tokens, seed=tokens)
    ref = _rank_order_ref(
        routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
    )

    out_auto = routed_partial_all_reduce(
        comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo="auto"
    )
    _assert_matches(out_auto, ref)

    out_2shot = routed_partial_all_reduce(
        comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo="2shot_push"
    )
    _assert_matches(out_2shot, ref)

    if routed_partial_all_reduce_fits(
        tokens, H, comm.world_size, comm.push.slot_bytes, "1shot_push"
    ):
        out_1shot = routed_partial_all_reduce(
            comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo="1shot_push"
        )
        _assert_matches(out_1shot, ref)
        # 1-shot and 2-shot must match bit for bit (batch invariance across crossover)
        assert torch.equal(out_1shot.view(torch.int16), out_2shot.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 8, 32, 64, 128])
@pytest.mark.parametrize("algo", ["1shot_push", "2shot_push"])
def test_parity_unscaled_dtypes(dtype: torch.dtype, tokens: int, algo: str):
    _, ca = _init()
    comm = ca.obj
    if not routed_partial_all_reduce_fits(
        tokens, H, comm.world_size, comm.push.slot_bytes, algo
    ):
        pytest.skip("exceeds push slot")
    x, offsets, src2dst, _ = _make_inputs(
        tokens,
        dtype=dtype,
        scaled=False,
        seed=tokens + (1 if dtype == torch.bfloat16 else 0),
    )
    ref = _rank_order_ref(routed_partial(x, offsets, src2dst, TOP_K))
    out = routed_partial_all_reduce(comm, x, offsets, src2dst, TOP_K, algo=algo)
    _assert_matches(out, ref)


@pytest.mark.parametrize(
    "hidden,top_k,tokens",
    [
        # total_warps = 1 < world_size (exercises empty chunks in 2-shot)
        (128, 1, 1),
        (256, 2, 7),
        (512, 16, 17),
        (4608, 8, 57),
    ],
)
@pytest.mark.parametrize("algo", ["1shot_push", "2shot_push"])
def test_shapes_and_topk(hidden: int, top_k: int, tokens: int, algo: str):
    _, ca = _init()
    comm = ca.obj
    x, offsets, src2dst, scales = _make_inputs(
        tokens,
        hidden=hidden,
        top_k=top_k,
        local_experts=16,
        seed=hidden + top_k + tokens,
    )
    ref = _rank_order_ref(
        routed_partial(x, offsets, src2dst, top_k, nvfp4_scales=scales)
    )
    out = routed_partial_all_reduce(
        comm, x, offsets, src2dst, top_k, nvfp4_scales=scales, algo=algo
    )
    _assert_matches(out, ref)


@pytest.mark.parametrize("algo", ["1shot_push", "2shot_push"])
def test_edge_cases(algo: str):
    coord, ca = _init()
    comm = ca.obj
    rank = coord.rank_in_group
    device = torch.device("cuda", rank)

    # 1. Empty ranks (all tokens routed to rank 0; non-zero ranks even get 0-row x)
    x, offsets, src2dst, scales = _make_inputs(
        16, local_experts=32, route_mode="rank0_only", seed=77
    )
    ref = _rank_order_ref(
        routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
    )
    if rank != 0:
        assert int(offsets[0]) == int(offsets[-1])
        x_empty = torch.empty((0, H), device=device, dtype=torch.float32)
        scales_empty = (
            torch.empty((0,), device=device, dtype=torch.float32),
            scales[1],
            scales[2],
        )
        out = routed_partial_all_reduce(
            comm, x_empty, offsets, src2dst, TOP_K, nvfp4_scales=scales_empty, algo=algo
        )
    else:
        out = routed_partial_all_reduce(
            comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo=algo
        )
    _assert_matches(out, ref)

    # 2. Skewed routing (all tokens to one expert on the last rank)
    x, offsets, src2dst, scales = _make_inputs(
        24, local_experts=32, route_mode="single_expert_last_rank", seed=88
    )
    ref = _rank_order_ref(
        routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
    )
    out = routed_partial_all_reduce(
        comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo=algo
    )
    _assert_matches(out, ref)

    # 3. All ranks empty / out-of-range src2dst (-1)
    bad_src2dst = torch.full((8 * TOP_K,), -1, device=device, dtype=torch.int32)
    out = routed_partial_all_reduce(
        comm, x, offsets, bad_src2dst, TOP_K, nvfp4_scales=scales, algo=algo
    )
    _assert_matches(out, torch.zeros((8, H), device=device, dtype=torch.bfloat16))

    # 4. All-zero inputs (+0.0 and -0.0)
    z = torch.zeros((8 * TOP_K, H), device=device, dtype=torch.float32)
    z[:, 1::2] = -0.0
    out = routed_partial_all_reduce(
        comm, z, offsets, src2dst[: 8 * TOP_K], TOP_K, algo=algo
    )
    _assert_matches(out, torch.zeros((8, H), device=device, dtype=torch.bfloat16))

    # 5. Non-16-byte-aligned BF16 input view (contiguous, 8-byte aligned)
    flat_buf = torch.randn((8 * TOP_K * H + 4,), device=device, dtype=torch.bfloat16)
    unaligned = flat_buf[4 : 4 + 8 * TOP_K * H].view(8 * TOP_K, H)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 16 == 8
    ref_u = _rank_order_ref(
        routed_partial(unaligned, offsets, src2dst[: 8 * TOP_K], TOP_K)
    )
    out_u = routed_partial_all_reduce(
        comm, unaligned, offsets, src2dst[: 8 * TOP_K], TOP_K, algo=algo
    )
    _assert_matches(out_u, ref_u)

    # 6. Empty token batch (T = 0)
    x0, off0, s2d0, sc0 = _make_inputs(0, local_experts=32, seed=99)
    out0 = routed_partial_all_reduce(
        comm, x0, off0, s2d0, TOP_K, nvfp4_scales=sc0, algo=algo
    )
    assert out0.shape == (0, H) and out0.dtype == torch.bfloat16


def test_interleaves_with_custom_all_reduce():
    _, ca = _init()
    comm = ca.obj
    device = torch.device("cuda", comm.rank)
    for step, (tokens, algo) in enumerate(
        [(8, "1shot_push"), (64, "2shot_push"), (32, "auto"), (128, "auto")]
    ):
        x, offsets, src2dst, scales = _make_inputs(tokens, seed=300 + step)
        ref = _rank_order_ref(
            routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
        )
        out = routed_partial_all_reduce(
            comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo=algo
        )
        _assert_matches(out, ref)

        plain_in = torch.randn((tokens, H), device=device, dtype=torch.float32)
        plain_ref = _rank_order_ref(plain_in)
        plain_out = ca.custom_all_reduce(plain_in).to(torch.bfloat16)
        _assert_matches(plain_out, plain_ref)


@pytest.mark.parametrize(
    "tokens,algo", [(8, "1shot_push"), (32, "auto"), (64, "auto"), (128, "2shot_push")]
)
def test_cuda_graph_capture_and_replay(tokens: int, algo: str):
    coord, ca = _init()
    comm = ca.obj
    stream = torch.cuda.Stream(device=coord.device)

    x, offsets, src2dst, scales = _make_inputs(tokens, seed=700 + tokens)
    x_amax, w_amax, w_denom = scales

    with coord.graph_capture(stream=stream):
        # Warmup outside capture
        _ = routed_partial_all_reduce(
            comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo=algo
        )
        stream.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = routed_partial_all_reduce(
                comm, x, offsets, src2dst, TOP_K, nvfp4_scales=scales, algo=algo
            )
        stream.synchronize()

    # Mutate all dynamic inputs across 4 replays and verify exact parity every time
    for replay_idx in range(4):
        nx, noff, ns2d, nscales = _make_inputs(
            tokens, seed=900 + tokens * 10 + replay_idx
        )
        x.copy_(nx)
        offsets.copy_(noff)
        src2dst.copy_(ns2d)
        x_amax.copy_(nscales[0])
        w_amax.copy_(nscales[1])
        w_denom.copy_(nscales[2])
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        ref = _rank_order_ref(
            routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
        )
        _assert_matches(captured, ref)


def test_try_routed_partial_all_reduce_dispatch_and_fallbacks(monkeypatch):
    coord, ca = _init()
    # Eligible cases: T = 1, 8, 16, 64, 128 (both NVFP4 scaled and BF16 unscaled)
    for tokens in (1, 8, 16, 64, 128):
        x, offsets, src2dst, scales = _make_inputs(tokens, seed=1200 + tokens)
        ref = _rank_order_ref(
            routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
        )
        out = moe._try_routed_partial_all_reduce(
            coord, x, offsets, src2dst, TOP_K, torch.bfloat16, nvfp4_scales=scales
        )
        assert out is not None
        _assert_matches(out, ref)

        x_bf16 = x.to(torch.bfloat16)
        ref_bf16 = _rank_order_ref(routed_partial(x_bf16, offsets, src2dst, TOP_K))
        out_bf16 = moe._try_routed_partial_all_reduce(
            coord, x_bf16, offsets, src2dst, TOP_K, torch.bfloat16
        )
        assert out_bf16 is not None
        _assert_matches(out_bf16, ref_bf16)

    # Full Inkling2Experts._routed_output integration (combine=True and combine=False)
    parallel = SimpleNamespace(moe_ep_group=coord)
    monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
    stub = SimpleNamespace(ep_size=coord.world_size)
    x, offsets, src2dst, scales = _make_inputs(8, seed=1300)
    ref = _rank_order_ref(
        routed_partial(x, offsets, src2dst, TOP_K, nvfp4_scales=scales)
    )
    route = (None, None, None, None)
    combined = moe.Inkling2Experts._routed_output(
        stub, x, offsets, src2dst, TOP_K, torch.bfloat16, scales, True, route
    )
    _assert_matches(combined, ref)
    uncombined = moe.Inkling2Experts._routed_output(
        stub, x, offsets, src2dst, TOP_K, torch.bfloat16, scales, False, route
    )
    assert isinstance(uncombined, moe.RoutedOutput)
    assert uncombined.src2dst is None and uncombined.top_k == 0
    _assert_matches(uncombined.rows, ref)

    # Ineligible cases cleanly return None
    assert (
        moe._try_routed_partial_all_reduce(
            coord, x, offsets, src2dst, TOP_K, torch.float32, nvfp4_scales=scales
        )
        is None
    )
    assert (
        moe._try_routed_partial_all_reduce(
            coord,
            x[:, :192].contiguous(),
            offsets,
            src2dst,
            TOP_K,
            torch.bfloat16,
            nvfp4_scales=scales,
        )
        is None
    )
    assert (
        moe._try_routed_partial_all_reduce(
            SimpleNamespace(ca_comm=None), x, offsets, src2dst, TOP_K, torch.bfloat16
        )
        is None
    )
    monkeypatch.setattr(ca, "forced_algo", AllReduceAlgo.ONE_SHOT_PULL)
    assert (
        moe._try_routed_partial_all_reduce(
            coord, x, offsets, src2dst, TOP_K, torch.bfloat16, nvfp4_scales=scales
        )
        is None
    )
    monkeypatch.setattr(ca, "forced_algo", None)
    monkeypatch.setattr(moe, "is_in_tc_piecewise_cuda_graph", lambda: True)
    assert (
        moe._try_routed_partial_all_reduce(
            coord, x, offsets, src2dst, TOP_K, torch.bfloat16, nvfp4_scales=scales
        )
        is None
    )
    monkeypatch.setattr(moe, "is_in_tc_piecewise_cuda_graph", lambda: False)
    # Huge token count exceeding push slot_bytes returns None
    huge_s2d = torch.zeros((4096 * TOP_K,), device=x.device, dtype=torch.int32)
    assert (
        moe._try_routed_partial_all_reduce(
            coord, x, offsets, huge_s2d, TOP_K, torch.bfloat16, nvfp4_scales=scales
        )
        is None
    )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4))
