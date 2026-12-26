"""CustomAllReduceV2 fused all-reduce + residual add + RMSNorm (gfx1250, 1shot_push
and 2shot_push) against the plain v2 all-reduce followed by an fp32 add + norm;
every rank must match bit for bit, eagerly and under CUDA-graph replay.

Run with ``python <this file>``; it relaunches under torchrun on 2, 4 and 8
GPUs. The routed tests skip sizes whose all-reduce leaves the push plane, such
as hier_2shot_push on DPX partition pairs.
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as carv2
import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.all_reduce import (
    AllReduceAlgo,
    custom_all_reduce,
    custom_all_reduce_rmsnorm,
    dp_decode_push,
    dp_decode_push_norm,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main

# No MI450 runner pool yet; skips elsewhere.
register_amd_ci(est_time=60, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

pytestmark = pytest.mark.skipif(not is_gfx1250_supported(), reason="gfx1250 only")

H = 7168
EPS = 1e-6
ROWS = [1, 5, 8, 9, 16, 18, 19, 31, 54, 64, 100, 256, 512]
ONE_SHOT = AllReduceAlgo.ONE_SHOT_PUSH
TWO_SHOT = AllReduceAlgo.TWO_SHOT_PUSH


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = CustomAllReduceV2(coord.cpu_group, torch.device(f"cuda:{local_rank}"))
    assert not comm.disabled
    register_comm_cleanup(comm)
    return coord, comm


def _skip_off_push_plane(comm: CustomAllReduceV2, x: torch.Tensor) -> None:
    # the fused path declines these sizes, e.g. hier_2shot_push on DPX pairs
    choice = carv2.choose_algo(
        comm.config, x.nbytes, can_use_graph=comm._can_use_graph()
    )
    if (
        choice is None
        or choice.use_hier
        or choice.algo is None
        or not choice.algo.is_push()
    ):
        pytest.skip(f"the all-reduce of {x.nbytes} bytes leaves the push plane")


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    coord, _ = _init()
    out = [torch.empty_like(t) for _ in range(coord.world_size)]
    dist.all_gather(out, t, group=coord.device_group)
    return out


def _rank_order_sum(t: torch.Tensor) -> torch.Tensor:
    total = 0.0
    for part in _gather(t):
        total = total + part.float()
    return total.to(t.dtype)


def _inputs(rows: int, seed: int, hidden: int = H):
    coord, _ = _init()
    g = torch.Generator(device="cuda").manual_seed(seed)
    residual = (4 * torch.randn(rows, hidden, device="cuda", generator=g)).bfloat16()
    gamma = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).bfloat16()
    g.manual_seed(seed * 100 + coord.rank + 1)
    x = torch.randn(rows, hidden, device="cuda", generator=g).bfloat16()
    return x, residual, gamma


def _check(out, residual_out, x, residual, gamma):
    _, comm = _init()
    ref_res = comm.custom_all_reduce(x).float() + residual.float()
    ref_out = ref_res * torch.rsqrt(ref_res.pow(2).mean(-1, keepdim=True) + EPS)
    ref_out = ref_out * gamma.float()
    assert torch.equal(residual_out, ref_res.bfloat16())
    torch.testing.assert_close(out.float(), ref_out, rtol=1e-2, atol=1e-2)
    for name, t in (("out", out), ("residual_out", residual_out)):
        for i, other in enumerate(_gather(t)):
            assert torch.equal(other, t), f"{name} differs on rank {i}"


def _fused(algo, x, residual, gamma):
    _, comm = _init()
    partials = comm._rmsnorm_partials if algo == ONE_SHOT else None
    return custom_all_reduce_rmsnorm(comm.obj, x, residual, gamma, EPS, algo, partials)


@pytest.mark.parametrize("rows", ROWS)
def test_fused_all_reduce_rmsnorm(rows: int):
    coord, comm = _init()
    x, residual, gamma = _inputs(rows, rows)
    _skip_off_push_plane(comm, x)
    small_tp_max = carv2._FUSED_RMSNORM_SMALL_TP_1SHOT_MAX_BYTES.get(coord.world_size)
    if small_tp_max is not None and x.nbytes > small_tp_max:
        assert comm.fused_allreduce_rmsnorm(x, residual, gamma, EPS) is None
        return
    # repeated calls cycle the push epoch and the slot reset
    for _ in range(3):
        out, residual_out = comm.fused_allreduce_rmsnorm(x, residual, gamma, EPS)
        _check(out, residual_out, x, residual, gamma)


@pytest.mark.parametrize("algo", [ONE_SHOT, TWO_SHOT])
@pytest.mark.parametrize("rows", [1, 8, 31, 64])
def test_fused_all_reduce_rmsnorm_algo(algo: AllReduceAlgo, rows: int):
    x, residual, gamma = _inputs(rows, rows + 1)
    for _ in range(3):
        _check(*_fused(algo, x, residual, gamma), x, residual, gamma)


@pytest.mark.parametrize("hidden", [2048, 4096, 16384])
@pytest.mark.parametrize("algo", [ONE_SHOT, TWO_SHOT])
@pytest.mark.parametrize("rows", [1, 8, 31])
def test_fused_all_reduce_rmsnorm_hidden(hidden: int, algo: AllReduceAlgo, rows: int):
    x, residual, gamma = _inputs(rows, rows + 2, hidden)
    for _ in range(3):
        _check(*_fused(algo, x, residual, gamma), x, residual, gamma)


def test_fused_interleaves_with_plain_all_reduce():
    _, comm = _init()
    sizes = [
        (1, ONE_SHOT),
        (8, TWO_SHOT),
        (16, ONE_SHOT),
        (64, TWO_SHOT),
        (3, ONE_SHOT),
    ]
    for step in range(4):
        for rows, algo in sizes:
            x, residual, gamma = _inputs(rows, 10 * step + rows)
            plain = custom_all_reduce(comm.obj, x, ONE_SHOT if step % 2 else TWO_SHOT)
            ref = torch.stack(_gather(x)).float().sum(0)
            torch.testing.assert_close(plain.float(), ref, rtol=1e-2, atol=1e-2)
            _check(*_fused(algo, x, residual, gamma), x, residual, gamma)


@pytest.mark.parametrize("rows", [1, 8, 10, 32])
def test_dp_decode_push(rows: int):
    coord, comm = _init()
    if coord.world_size not in (8, 16):
        pytest.skip("DP x attention TP2 requires TP8 or TP16")
    slots = coord.world_size // 2
    x, residual, gamma = _inputs(rows, rows)
    y, _, _ = _inputs(slots * rows, rows + 1)
    if not comm.fits_push_slot(x.nbytes):
        pytest.skip("DP slot does not fit the push plane")
    slot = slice(coord.rank // 2 * rows, (coord.rank // 2 + 1) * rows)
    # a partial per 32-vector segment; the caller declines the norm above this
    norm_dispatch = slots * rows * (H // 256) <= comm._rmsnorm_partials.numel()

    def run():
        # Odd number of push kernels exercises both epochs under replay.
        return (
            dp_decode_push(comm.obj, x, residual),
            comm.custom_all_reduce(y),
            dp_decode_push(comm.obj, y),
            dp_decode_push_norm(
                comm.obj, x, residual, gamma, EPS, comm._rmsnorm_partials, dispatch=True
            )
            if norm_dispatch
            else None,
            dp_decode_push_norm(
                comm.obj,
                y,
                residual,
                gamma,
                EPS,
                comm._rmsnorm_partials,
                dispatch=False,
            ),
        )

    def check(dispatch, dense, combine, fused_dispatch, fused_combine):
        packed = torch.zeros_like(y)
        packed[slot] = x if coord.rank % 2 else x + residual
        assert torch.equal(dispatch, _rank_order_sum(packed))
        assert torch.equal(combine, _rank_order_sum(y)[slot])
        # above the one-shot sizes the all-reduce rounds partial sums to bf16 too
        spread = sum(v.float().abs() for v in _gather(y))[slot]
        assert ((dense[slot].float() - combine.float()).abs() <= spread / 128).all()
        fused = [
            (fused_combine, combine.float() + residual.float(), combine + residual)
        ]
        if norm_dispatch:
            fused.append((fused_dispatch, dispatch.float(), dispatch[slot]))
        for (out, local), ref, expected in fused:
            assert torch.equal(local, expected)
            normalized = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + EPS)
            torch.testing.assert_close(
                out.float(), normalized * gamma.float(), rtol=5e-3, atol=1e-6
            )
        if norm_dispatch:
            assert all(
                torch.equal(v, fused_dispatch[0]) for v in _gather(fused_dispatch[0])
            )

    check(*run())
    graph = torch.cuda.CUDAGraph()
    with comm.capture():
        with torch.cuda.graph(graph):
            result = run()
    for step in range(4):
        x.normal_()
        y.normal_()
        residual.normal_()
        # Check that all-zero words cannot be mistaken for an empty mailbox.
        x[::2].zero_()
        residual[::2].zero_()
        y[step::4].zero_()
        graph.replay()
        check(*result)


@pytest.mark.parametrize("rows", [1, 8, 64])
def test_fused_all_reduce_rmsnorm_cuda_graph(rows: int):
    _, comm = _init()
    x, residual, gamma = _inputs(rows, rows)
    _skip_off_push_plane(comm, x)
    static_x, static_residual = torch.zeros_like(x), torch.zeros_like(residual)
    graph = torch.cuda.CUDAGraph()
    with comm.capture():
        comm.fused_allreduce_rmsnorm(static_x, static_residual, gamma, EPS)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            outs = [
                comm.fused_allreduce_rmsnorm(static_x, static_residual, gamma, EPS)
                for _ in range(3)
            ]
    for step in range(2):
        x, residual, _ = _inputs(rows, 7 * step + rows)
        static_x.copy_(x)
        static_residual.copy_(residual)
        graph.replay()
        torch.cuda.synchronize()
        for out, residual_out in outs:
            _check(out, residual_out, x, residual, gamma)


# fused algorithm per world size and row count (14 KB rows): 1shot up to
# 256 KB then 2shot at TP8, 1shot up to 1 MB at TP4 and 2 MB at TP2, else None
ROUTES = {
    8: {1: ONE_SHOT, 18: ONE_SHOT, 19: TWO_SHOT, 54: TWO_SHOT},
    4: {1: ONE_SHOT, 54: ONE_SHOT, 73: ONE_SHOT, 74: None},
    2: {1: ONE_SHOT, 73: ONE_SHOT, 146: ONE_SHOT, 147: None},
}


@pytest.mark.parametrize(
    "rows", sorted({r for by_rows in ROUTES.values() for r in by_rows})
)
def test_routing(rows: int, monkeypatch):
    coord, comm = _init()
    by_rows = ROUTES.get(coord.world_size, {})
    if rows not in by_rows:
        pytest.skip(f"no route for {rows} rows at TP{coord.world_size}")
    x, residual, gamma = _inputs(rows, 0)
    _skip_off_push_plane(comm, x)
    taken = []

    def spy(*args):
        taken.append(args[5])
        return custom_all_reduce_rmsnorm(*args)

    monkeypatch.setattr(carv2, "custom_all_reduce_rmsnorm", spy)
    result = comm.fused_allreduce_rmsnorm(x, residual, gamma, EPS)
    if by_rows[rows] is None:
        assert result is None and taken == []
    else:
        assert result is not None and taken == [by_rows[rows]]


def _misaligned_copy(t: torch.Tensor) -> torch.Tensor:
    out = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)[1:]
    out = out.view(t.shape).copy_(t)
    assert out.data_ptr() % 16
    return out


@pytest.mark.parametrize("rows", [1, 8])
def test_fused_misaligned_inputs(rows: int):
    _, comm = _init()
    x, residual, gamma = _inputs(rows, rows + 3)
    _skip_off_push_plane(comm, x)
    out, residual_out = comm.fused_allreduce_rmsnorm(
        _misaligned_copy(x), _misaligned_copy(residual), _misaligned_copy(gamma), EPS
    )
    _check(out, residual_out, x, residual, gamma)


@pytest.mark.parametrize("region", ["compile", "piecewise_graph"])
def test_fused_declines_in_traced_regions(region: str, monkeypatch):
    _, comm = _init()
    if region == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    else:
        monkeypatch.setattr(carv2, "is_in_tc_piecewise_cuda_graph", lambda: True)
    x, residual, gamma = _inputs(1, 0)
    assert comm.fused_allreduce_rmsnorm(x, residual, gamma, EPS) is None


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4, 8))
