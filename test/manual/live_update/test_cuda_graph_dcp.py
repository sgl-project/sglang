"""Run on eight GPUs sharing one NVLink multicast domain, including two four-GPU hosts.

Set SGLANG_DCP_DIR to a directory containing {before,after}/dcp_topk_merge.cuh from
2c597c9225^ and 2c597c9225. Use torchrun with eight ranks, for example:
torchrun --standalone --nproc-per-node 8 test/manual/live_update/test_cuda_graph_dcp.py
"""

import os
import time
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from sglang.kernels.jit.utils import load_jit, make_cpp_args  # noqa: E402
from sglang.srt.distributed import parallel_state as ps  # noqa: E402
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import DcpTopKMerge  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    probe_collective,
    swap_from_probes,
    verify_collective_swap,
)
from sglang.srt.live_update.cuda_graph.rank import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    is_collective,
)
from sglang.srt.live_update.plan import Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

WORLD, K, SPAN = 8, 2048, 512
GRAPHS, LAYERS = 52, 28


def _gather(value):
    values = [None] * WORLD
    dist.all_gather_object(values, value)
    return values


def _require(ok, what):
    failures = [i for i, success in enumerate(_gather(bool(ok))) if not success]
    if failures:
        raise AssertionError(f"{what}: ranks {failures}")


class _Batch:
    def __init__(self, rank, rows):
        self.rows = rows
        self.rank = rank
        self.candidates = torch.empty((rows, K, 2), dtype=torch.int32, device="cuda")
        self.cpu_pages = torch.arange(K * WORLD // SPAN, dtype=torch.int32).flip(0)
        self.pages = self.cpu_pages.repeat(rows, 1).cuda()
        self.lengths = torch.full((rows,), K * WORLD, dtype=torch.int32, device="cuda")
        self.expected_flags = (torch.arange(rows, device="cuda") > 0).int()
        self.out = torch.empty((LAYERS, rows, K), device="cuda", dtype=torch.int32)
        self.flags = torch.empty((LAYERS, rows), device="cuda", dtype=torch.int32)
        self.fill(0)

    def fill(self, first_rank):
        """Rotate the dominant ranks between phases, retaining the captured input pointers."""
        length = K * WORLD
        pos = torch.arange(length)
        local = pos[self.rank :: WORLD]
        candidates, expected = [], []
        for owners in range(self.rows):
            # Disjoint, exactly representable scores. Row 0 needs no fallback; the other rows
            # force 1/2/3 ranks past the certificate (register and union-scratch paths).
            scores = (pos + ((pos - first_rank) % WORLD < owners) * length).float()
            candidates.append(
                torch.stack((scores[local].view(torch.int32), local.int()), dim=1)
            )
            winners = scores.topk(K).indices
            mine = winners[winners % WORLD == self.rank]
            slots = self.cpu_pages[mine // SPAN] * SPAN + mine % SPAN
            ref = torch.full((K,), -1, dtype=torch.int32)
            ref[: len(mine)] = slots.int()
            expected.append(ref.sort(descending=True).values)
        self.candidates.copy_(torch.stack(candidates))
        self.expected = torch.stack(expected).cuda()

    def call(self, module, merge, layer=0):
        module.run(
            self.candidates,
            merge.buffer,
            merge.multicast_ptr,
            merge.peer_ptrs,
            merge.counters,
            self.lengths,
            self.pages,
            self.out[layer],
            self.flags[layer],
            merge.union_scratch,
            self.rank,
            SPAN,
        )
        return self.out[layer]

    def reference(self, module, merge):
        result = self.call(module, merge).clone()
        valid = torch.equal(result.sort(descending=True).values, self.expected)
        valid &= torch.equal(result == -1, self.expected == -1)
        valid &= torch.equal(self.flags[0], self.expected_flags)
        return result, valid


def _run(local_rank):
    rank = dist.get_rank()
    assert dist.get_world_size() == WORLD
    ps._WORLD = ps.init_world_group(list(range(WORLD)), local_rank, "nccl")
    get_parallel().override_permanently(world_group=ps._WORLD)
    merge = DcpTopKMerge.create(ps._WORLD, 4, K, rank)
    _require(
        merge is not None and merge.cand_k == 384,
        "DCP multicast unavailable or unexpected layout",
    )
    if rank == 0:
        print("NVLink multicast ready, DCP=8, K=2048, cand_k=384", flush=True)
    args = make_cpp_args(WORLD, K, merge.cand_k)

    def build(side):
        path = Path(os.environ["SGLANG_DCP_DIR"]) / side / "dcp_topk_merge.cuh"
        return load_jit(
            f"live_dcp_{side}",
            *args,
            cuda_files=[str(path)],
            cuda_wrappers=[("run", f"DcpTopKMergeKernel<{args}>::run")],
        )

    old, new = build("before"), build("after")
    batches = [_Batch(rank, rows) for rows in (1, 2, 4)]
    old_calls = [lambda b=b: b.call(old, merge) for b in batches]
    new_calls = [lambda b=b: b.call(new, merge) for b in batches]
    swap = swap_from_probes(
        [probe_collective(fn) for fn in old_calls],
        [probe_collective(fn) for fn in new_calls],
    )
    _require(
        swap.old.func != swap.new.func and is_collective(swap.old.name),
        "distinct DCP kernels",
    )
    swap = verify_collective_swap(swap, old_calls, new_calls, labels=("1", "2", "4"))
    _require(swap.collective_verified and not swap.mismatches, "all-rank DCP canary")

    # Hold the same symmetric allocation and monotonically advancing row counters through
    # the entire test, including both transitions and repeated 8-bit tag wraparound.
    graphs = []
    for i in range(GRAPHS):
        b = batches[i % len(batches)]
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            for layer in range(LAYERS):
                b.call(old, merge, layer)
        graphs.append((g, b))

    step = GraphStep()

    def check(module, kernel, phase, first_rank):
        # Both builds export the same symbol and should give identical results. Check
        # the active templates (without pending undo receipts), not just the outputs.
        _require(
            step.updater.references() == {kernel.func: GRAPHS * LAYERS},
            phase + " kernel handles",
        )
        ok = True
        for b in batches:
            b.fill(first_rank)
            b.ref, valid = b.reference(module, merge)
            ok &= valid
        expected_counts = merge.counters.clone()
        dist.barrier()
        for g, b in graphs:
            b.out.fill_(-2)
            b.flags.fill_(-2)
            g.replay()
            expected_counts[: b.rows] += LAYERS
            ok &= torch.equal(b.out, b.ref.expand_as(b.out))
            ok &= torch.equal(b.flags, b.expected_flags.expand_as(b.flags))
        ok &= torch.equal(merge.counters, expected_counts)
        _require(ok, phase + " slots, flags and counters")
        counts = _gather(merge.counters.tolist())
        assert all(row == counts[0] for row in counts)
        if rank == 0:
            print(
                phase, "verified across all ranks; row counters:", counts[0], flush=True
            )

    check(old, swap.old, "before", 0)
    plan = Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        kernel_paths=("dsa/dcp_topk_merge.cuh",),
    )
    dist.barrier()
    start = time.perf_counter()
    gp = step.agree(_gather(step.decide(plan=plan, swaps=[swap])))
    _require(gp.action is GraphAction.PATCH, "expected PATCH")
    receipt = None
    error = None
    try:
        receipt = step.rebuild()
        if (receipt.graphs, receipt.nodes, receipt.installed) != (
            GRAPHS,
            GRAPHS * LAYERS,
            0,
        ):
            error = str(receipt.summary())
    except Exception as exc:
        error = str(exc)
    errors = _gather(error)
    elapsed = _gather((time.perf_counter() - start) * 1e3)
    try:
        if any(e is not None for e in errors):
            raise AssertionError(errors)
        if rank == 0:
            print(
                "DCP PATCH:",
                receipt.summary(),
                "max plan + agreement + rebuild ms:",
                round(max(elapsed), 1),
                flush=True,
            )
        check(new, swap.new, "patched", 4)
    finally:
        if receipt is not None:
            step.undo()
        dist.barrier()
    check(old, swap.old, "undo", 7)
    torch.cuda.synchronize()
    dist.barrier()


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    dist.init_process_group(
        backend="gloo",
        timeout=timedelta(minutes=3),
        init_method=os.environ.get("DCP_INIT_METHOD", "env://"),
        rank=int(os.environ["RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
    )
    try:
        _run(local_rank)
    finally:
        dist.destroy_process_group()
