"""gfx950, TP8: the column-split Muse finalize + two-shot all-reduce (SGLANG_ROCM_MUSE_FINALIZE_AR_TWOSHOT) must give
bit for bit the FlyDSL finalize of each rank's expert rows followed by a float32 sum of the 8 partials in rank order
0..7 with one BF16 rounding (aiter's two-shot all-reduce order), up to the sign of zero, at every row count it serves:
eagerly, in HIP graphs that mix row counts and are replayed with new inputs (its inbox slots and per-position call
counters must stay in step on every rank), and over 5,000 graph replays per row count while another kernel runs.
"""

import multiprocessing as mp
import socket
import time
import traceback
import unittest

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-c-test-large-8-gpu-amd-mi35x")

WORLD, HIDDEN, TOPK, E_LOCAL = 8, 4096, 8, 32
ROWS = tuple(range(16, 89, 8))
GRAPH_MIX = (16, 72, 40, 88)
STRESS_REPLAYS = 5000
DEADLINE_S = 1500
EPS, GAIN = 1e-6, 1.0


def _open_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _no_neg_zero(t):
    bits = t.view(torch.int16)
    return torch.where(bits == -32768, torch.zeros_like(bits), bits)


class _Case:
    """One call's inputs on this rank: the same routing on every rank, this rank's own expert rows."""

    def __init__(self, m, rank, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.ids = torch.randint(
            0, 256, (m, TOPK), device="cuda", dtype=torch.int32, generator=g
        )
        self.scores = torch.rand((m, TOPK), device="cuda", generator=g)
        self.gamma = torch.randn(HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
        g.manual_seed(seed * 1000 + rank + 1)
        self.y = torch.randn((m * TOPK, HIDDEN), device="cuda", generator=g).to(
            torch.bfloat16
        )
        self.local_start = rank * E_LOCAL

    def copy_from(self, other):
        for name in ("ids", "scores", "gamma", "y"):
            getattr(self, name).copy_(getattr(other, name))

    def run(self, op):
        return op(
            self.y,
            self.gamma,
            self.scores,
            self.ids,
            self.local_start,
            E_LOCAL,
            EPS,
            GAIN,
        )

    def reference(self):
        from sglang.srt.rocm_muse_spark.mxfp4_moe import _finalize_per_slot

        part = _finalize_per_slot(
            self.y,
            self.gamma,
            self.scores,
            self.ids,
            self.local_start,
            E_LOCAL,
            EPS,
            GAIN,
        )
        parts = [torch.empty_like(part) for _ in range(WORLD)]
        dist.all_gather(parts, part)
        acc = parts[0].float()
        for p in parts[1:]:
            acc = acc + p.float()
        return acc.to(torch.bfloat16)


def _check(out, case, what):
    if not torch.equal(_no_neg_zero(out), _no_neg_zero(case.reference())):
        raise AssertionError(f"{what}: not bitwise the finalize + rank-order sum")


def _worker(rank, port, failures):
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
        )
        from sglang.srt.rocm_muse_spark import finalize_allreduce as far

        op = far.ensure_finalize_allreduce(
            dist.new_group(backend="gloo"), torch.device("cuda", rank)
        )
        assert isinstance(op, far._MuseFinalizeAllreduceCols)
        for m in ROWS:
            for seed in range(3):
                case = _Case(m, rank, seed)
                _check(case.run(op), case, f"eager rows={m} call={seed}")

        cases = [_Case(m, rank, 100 + i) for i, m in enumerate(GRAPH_MIX)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = [case.run(op) for case in cases]
        for replay in range(4):
            for i, case in enumerate(cases):
                case.copy_from(_Case(case.ids.shape[0], rank, 200 + 10 * replay + i))
            graph.replay()
            for case, out in zip(cases, outs):
                _check(out, case, f"graph rows={case.ids.shape[0]} replay={replay}")

        # Four input sets in turn (not a multiple of the 3 inbox slots), so a reader that accepted a record left by
        # an earlier call, or a missed re-arm, would return another set's bits.
        side = torch.cuda.Stream()
        a = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
        for m in ROWS:
            sets = [_Case(m, rank, 300 + 4 * m + k) for k in range(4)]
            refs = [_no_neg_zero(c.reference()) for c in sets]
            case = _Case(m, rank, 300 + 4 * m)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = case.run(op)
            mismatches = torch.zeros((), device="cuda", dtype=torch.int64)
            for i in range(STRESS_REPLAYS):
                case.copy_from(sets[i % 4])
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    a = (a @ a).clamp_(
                        -1, 1
                    )  # runs beside the replay on another stream
                graph.replay()
                mismatches += (_no_neg_zero(out) != refs[i % 4]).sum()
            torch.cuda.synchronize()
            if mismatches.item():
                raise AssertionError(f"stress rows={m}: {mismatches.item()} mismatches")
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        failures.put(f"rank {rank}: {traceback.format_exc()}")


@unittest.skipUnless(
    is_gfx95_supported() and torch.cuda.device_count() >= WORLD, "8 gfx950 GPUs"
)
class TestMuseFinalizeAllreduceColsTp8(CustomTestCase):
    def test_bitwise_eager_graph_and_stress(self):
        ctx = mp.get_context("spawn")
        failures = ctx.Queue()
        port = _open_port()
        procs = [
            ctx.Process(target=_worker, args=(r, port, failures)) for r in range(WORLD)
        ]
        with envs.SGLANG_ROCM_MUSE_FINALIZE_AR_TWOSHOT.override(True):
            for p in procs:
                p.start()
        deadline = time.monotonic() + DEADLINE_S
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        hung = [r for r, p in enumerate(procs) if p.is_alive()]
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join()
        self.assertEqual(hung, [], "ranks still running at the deadline (a hang)")
        errors = []
        while not failures.empty():
            errors.append(failures.get())
        self.assertEqual(errors, [])
        self.assertEqual([p.exitcode for p in procs], [0] * WORLD)


if __name__ == "__main__":
    unittest.main()
