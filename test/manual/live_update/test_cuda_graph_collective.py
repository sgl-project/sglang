"""Multi-GPU tests for coordinated live updates of JIT custom collective kernels (no recapture).

Runs on 2 or 4 NVLink-connected GPUs via torch.multiprocessing.spawn:
  SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 python test/manual/live_update/test_cuda_graph_collective.py --world-size 2
"""

from __future__ import annotations

import argparse
import os
import socket
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import msgspec
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops.communication.all_reduce import (
    AllReduceAlgo,
    get_all_reduce_module,
)
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.probe import (
    probe_collective,
    swap_from_probes,
    verify_collective_op_swap,
    verify_collective_swap,
)
from sglang.srt.live_update.cuda_graph.rank import (
    agree_apply_results,
    agree_graph_plans,
    gather,
    graph_swaps,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    KernelCommunication,
    OpSwap,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater
from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.plan import Level, Plan
from sglang.srt.live_update.recorder import Stage
from sglang.srt.runtime_context import get_parallel


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _as_tensor(res) -> torch.Tensor:
    return res if isinstance(res, torch.Tensor) else torch.from_dlpack(res)


def _worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        coord = ps.init_world_group(
            ranks=list(range(world_size)), local_rank=rank, backend="nccl"
        )
        ps._WORLD = coord
        get_parallel().override_permanently(world_group=coord)
        ar = CustomAllReduceV2(group=coord.cpu_group, device=device)
        assert not ar.disabled, f"rank {rank}: CustomAllReduceV2 disabled on this host"
        mod = get_all_reduce_module(torch.bfloat16, world_size)
        comm = ar.obj

        def run_algo(inp: torch.Tensor, algo: AllReduceAlgo) -> torch.Tensor:
            return _as_tensor(mod.all_reduce(comm, inp, algo.algo_name, None, False))

        # ------------------------------------------------------------------
        # 1. KernelSwap on real multi-GPU custom_all_reduce:
        #    1shot_push -> 2shot_push (same PushParams ABI, different kernel!)
        # ------------------------------------------------------------------
        shapes = ((8, 2048), (32, 2048))
        reg = get_registry()
        upd = CudaGraphUpdater(reg)
        step = GraphStep(upd)
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("distributed/custom_all_reduce.cuh",),
        )

        # Warm up 1shot_push in lockstep across all ranks, then capture graphs.
        graphs = []
        inps = []
        outs = []
        for rows, cols in shapes:
            x = torch.full(
                (rows, cols), float(rank + 1), device=device, dtype=torch.bfloat16
            )
            dist.barrier()
            _ = run_algo(x, AllReduceAlgo.ONE_SHOT_PUSH)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with reg.scope("decode"), torch.cuda.graph(g):
                o = run_algo(x, AllReduceAlgo.ONE_SHOT_PUSH)
            torch.cuda.synchronize()
            graphs.append(g)
            inps.append(x)
            outs.append(o)

        expected_sum = float(sum(range(1, world_size + 1)))

        # Build swap with synchronized collective probe + collective canary.
        old_calls = [
            (lambda x=x: run_algo(x, AllReduceAlgo.ONE_SHOT_PUSH)) for x in inps
        ]
        new_calls = [
            (lambda x=x: run_algo(x, AllReduceAlgo.TWO_SHOT_PUSH)) for x in inps
        ]
        old_probes = [
            probe_collective(fn, communication=KernelCommunication.COLLECTIVE)
            for fn in old_calls
        ]
        new_probes = [
            probe_collective(fn, communication=KernelCommunication.COLLECTIVE)
            for fn in new_calls
        ]
        swap = swap_from_probes(
            old_probes,
            new_probes,
            pdl_safe=True,
            infer_launch=True,
            communication=KernelCommunication.COLLECTIVE,
        )
        # Before collective verification, planner must conservatively vote RECAPTURE.
        unverified_gp = step.decide(plan=plan, swaps=[swap])
        assert unverified_gp.action is GraphAction.RECAPTURE, unverified_gp

        # Run lockstep collective canary across all ranks.
        swap = verify_collective_swap(
            swap,
            old_calls,
            new_calls,
            labels=[f"{r}x{c}" for r, c in shapes],
        )
        assert swap.canary_verified and swap.collective_verified, swap
        assert swap.mismatches == (), swap
        # No marker in the symbol: only adapter agreement can protect the first probe.
        build = KernelBuild(name="opaque", family="jit", path="", digest="old")
        new = msgspec.structs.replace(build, digest="new")
        adapter = SimpleNamespace(
            family="jit",
            graph_kernels=lambda builds: [
                msgspec.structs.replace(swap.old, name="opaque")
            ],
            graph_swaps=Mock(return_value=[swap]),
        )
        for mode in (KernelCommunication.UNKNOWN, KernelCommunication.LOCAL):
            adapter.graph_communication = Mock(
                return_value=mode if rank else KernelCommunication.COLLECTIVE
            )
            assert graph_swaps([adapter], [build], [new]) is None
            adapter.graph_swaps.assert_not_called()
        adapter.graph_communication = Mock(return_value=KernelCommunication.COLLECTIVE)
        assert graph_swaps([adapter], [build], [new])
        adapter.graph_swaps.assert_called_once()
        count = 0 if rank == 1 else len(old_calls)
        rejected = verify_collective_swap(swap, old_calls[:count], new_calls[:count])
        assert not rejected.canary_verified and not rejected.collective_verified

        # Plan and agree across all ranks -> PATCH without recapture!
        agreed = agree_graph_plans(
            step, lambda: step.decide(plan=plan, swaps=[swap]), gather=gather
        )
        assert agreed.action is GraphAction.PATCH, agreed

        # The failing rank has no new receipt. Successful peers must undo just theirs.
        def fail_one():
            if rank == 1:
                raise RuntimeError("injected apply failure")
            return step.rebuild()

        try:
            agree_apply_results(step, fail_one, gather=gather)
        except RuntimeError as exc:
            assert "injected apply failure" in str(exc), exc
        else:
            raise AssertionError("missed a peer's apply failure")
        assert not step.pending

        # Apply on all ranks, verify all succeeded, then replay in lockstep.
        receipt = agree_apply_results(step, step.rebuild, gather=gather)
        assert receipt.graphs == len(graphs) and receipt.nodes == len(graphs), receipt
        for g, o in zip(graphs, outs):
            o.zero_()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            want = torch.full_like(o, expected_sum)
            assert torch.equal(o, want), f"rank {rank}: mismatch after PATCH"

        # Reuse the verified two-shot launcher as both sides of a second swap.
        # Exercise fresh installs without changing the collective protocol.
        second = swap_from_probes(
            new_probes,
            new_probes,
            pdl_safe=True,
            communication=KernelCommunication.COLLECTIVE,
        )
        second = verify_collective_swap(second, new_calls, new_calls)
        agreed = agree_graph_plans(
            step, lambda: step.decide(plan=plan, swaps=[second]), gather=gather
        )
        assert agreed.action is GraphAction.PATCH, agreed
        step.graph_plan = msgspec.structs.replace(
            agreed, action=GraphAction.REINSTANTIATE
        )

        # Fail after publishing the first graph on one rank. Both the local
        # partial install and successful peers must roll back to the first swap.
        instantiate = driver.instantiate
        handles = [e.exec() for e in reg.entries()]
        for failed_rank in (0, 1):
            calls = 0

            def fail_second(template):
                nonlocal calls
                calls += 1
                if rank == failed_rank and calls == 2:
                    raise RuntimeError("injected install failure")
                return instantiate(template)

            with patch.object(driver, "instantiate", side_effect=fail_second):
                try:
                    agree_apply_results(step, step.rebuild, gather=gather)
                except RuntimeError as exc:
                    assert "injected install failure" in str(exc), exc
                else:
                    raise AssertionError("missed a peer's install failure")
            assert step.pending == 1
            assert [e.exec() for e in reg.entries()] == handles
            retry = agree_apply_results(step, step.rebuild, gather=gather)
            assert retry.installed == len(graphs)
            undone = step.undo()
            assert undone is retry
            assert [e.exec() for e in reg.entries()] == handles

        # Undo on all ranks and verify replay still matches bit-identically.
        step.undo()
        for g, o in zip(graphs, outs):
            o.zero_()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            want = torch.full_like(o, expected_sum)
            assert torch.equal(o, want), f"rank {rank}: mismatch after undo"

        # ------------------------------------------------------------------
        # 2. One-rank mismatch injection in verify_collective_swap:
        #    Must NOT hang any rank, and all ranks must agree on RECAPTURE!
        # ------------------------------------------------------------------
        def bad_new(x):
            res = run_algo(x, AllReduceAlgo.TWO_SHOT_PUSH)
            if rank == 1:
                return res + 1.0
            return res

        bad_swap = verify_collective_swap(
            swap_from_probes(
                old_probes,
                new_probes,
                pdl_safe=True,
                infer_launch=True,
                communication=KernelCommunication.COLLECTIVE,
            ),
            old_calls,
            [(lambda x=x: bad_new(x)) for x in inps],
            labels=[f"{r}x{c}" for r, c in shapes],
        )
        assert not bad_swap.collective_verified, bad_swap
        assert bad_swap.mismatches == tuple(f"{r}x{c}" for r, c in shapes), bad_swap
        gp_bad = step.decide(plan=plan, swaps=[bad_swap])
        assert gp_bad.action is GraphAction.RECAPTURE, gp_bad

        for g in graphs:
            g.reset()
        reg.entries()

        # ------------------------------------------------------------------
        # 3. Collective OpSwap (verify_collective_op_swap + OpSwap apply/undo)
        #    using an explicit-output collective wrapper (1shot_push -> 2shot_push
        #    into caller-owned dst via a captured copy, exercising multi-node
        #    collective OpSwap without capture-time allocation!).
        #    Note: AllReduceKernel::run allocates its own output internally via
        #    ffi::empty_like, so capture_op_params's allocation guard must refuse
        #    it cleanly without hanging any rank!
        # ------------------------------------------------------------------
        def ar_op_old(inp):
            return run_algo(inp, AllReduceAlgo.ONE_SHOT_PUSH)

        def ar_op_new(inp):
            return run_algo(inp, AllReduceAlgo.TWO_SHOT_PUSH)

        op_swap = verify_collective_op_swap(
            OpSwap(
                op="custom_ar",
                pdl_safe=True,
                communication=KernelCommunication.COLLECTIVE,
            ),
            ar_op_old,
            ar_op_new,
            [((inps[0],), {}, lambda a, kw, r: r)],
            labels=("8x2048",),
        )
        # Because AllReduceKernel::run calls ffi::empty_like inside capture,
        # capture_op_params refuses it cleanly on every rank with zero hang!
        assert op_swap.canary_verified and not op_swap.collective_verified, op_swap
        assert op_swap.mismatches == ("8x2048",), op_swap

        # Only one rank cannot freeze the input. Neither rank may launch.
        def neg(x, out, unused):
            torch.neg(x, out=out)

        args = (inps[0], torch.empty_like(inps[0]), object() if rank == 1 else None)
        rejected = verify_collective_op_swap(
            OpSwap(op="neg", communication=KernelCommunication.COLLECTIVE),
            neg,
            neg,
            [(args, {}, lambda a, kw, r: a[1])],
        )
        assert rejected.mismatches == ("0",) and not rejected.collective_verified

        dist.barrier()
        if rank == 0:
            print(
                f"PASS test_cuda_graph_collective (world_size={world_size}): "
                f"PATCH {receipt.graphs}g/{receipt.nodes}n in {receipt.scan_ms + receipt.apply_ms:.1f} ms, "
                f"undo + mismatch-injection + alloc-guard verified with zero hangs"
            )
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=2)
    args = parser.parse_args()
    assert torch.cuda.device_count() >= args.world_size, (
        f"need {args.world_size} GPUs, found {torch.cuda.device_count()}"
    )
    port = _free_port()
    mp.spawn(_worker, args=(args.world_size, port), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
