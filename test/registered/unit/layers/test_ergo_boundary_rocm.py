"""ErgoBoundary equals, bit for bit and on every rank, the pair it replaces: the TP
group's all-reduce, then ergo_norm_residual_norm (attention boundary) or
ergo_moe_out_norm_residual_norm (MoE boundary), eagerly and replayed from a graph,
attention one-shot and two-shot at both boundaries, at 5 to 238 rows, with every
partial changed between calls and graph replays. The sharded plans (57 to 448
rows) equal the pair on the owner's residual rows, every row of the next input
and the bf16 residual capture. Four gfx950 GPUs."""

import os
import socket
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, suite="base-c-test-4-gpu-amd")

WORLD = 4
H = 8192
EPS = 1e-6
ROWS = (5, 7, 9, 14, 21, 35, 56, 112, 238)
# rows with a short last owner (57: 15, 15, 15, 12) and the dispatch's band edges
SHARDED_ROWS = (57, 63, 175, 300, 301, 448)
# (attention plan, MoE plan) of the sharded layers; "dispatch": DISPATCH's
SHARDED_PLANS = ("dispatch", ("two2", "two4"), ("two1g2", "two8g4"))
# (attention plan, MoE plan); None: the pair at that boundary
PLANS = (
    ("one1", None),
    ("two2", None),
    ("two8", None),
    (None, "two1"),
    (None, "two2"),
    (None, "two8"),
    ("one1", "two2"),
    ("two4", "two16"),
)


def _plan(name, sharded=False):
    from sglang.kernels.ops.communication.ergo_boundary import Plan

    if name is None:
        return None
    chunks, _, gather = name[3:].partition("g")
    return Plan(
        two_shot=name.startswith("two"),
        chunks=int(chunks),
        sharded=sharded,
        gather_chunks=int(gather or 0),
    )


def _sharded_layer(boundary, rows, attn_plan, moe_plan, slot0, inputs, owned, capture):
    """One layer's two sharded boundaries from the owned residual rows: the
    attention boundary's (residual, next input), the MoE boundary's
    (residual, next input, capture)."""
    attn_src, moe_src, _, w, c = inputs
    boundary.attention_partial(rows).copy_(attn_src)
    attn = boundary.attention(
        rows,
        owned,
        slot=slot0,
        branch_norm_weight=w[0],
        branch_coefficient=c[0],
        residual_coefficient=c[1],
        next_norm_weight=w[1],
        eps=EPS,
        plan=attn_plan,
    )
    boundary.moe_partial(rows).copy_(moe_src)
    moe = boundary.moe(
        rows,
        attn[0],
        slot=slot0 + 1,
        shared_norm_weight=w[2],
        branch_norm_weight=w[3],
        branch_coefficient=c[2],
        residual_coefficient=c[3],
        next_norm_weight=w[4],
        eps=EPS,
        plan=moe_plan,
        capture=capture,
    )
    return [attn, (*moe, capture)]


def _pair_chain(rows, inputs):
    """The pair at both boundaries, the MoE boundary taking the attention
    boundary's residual: [(residual, next input) x 2]."""
    from sglang.kernels.ops.layernorm.ergo_norm_residual import (
        ergo_moe_out_norm_residual_norm,
        ergo_norm_residual_norm,
    )
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce as all_reduce,
    )

    attn_src, moe_src, residual, w, c = inputs
    attn = ergo_norm_residual_norm(
        all_reduce(attn_src.clone()),
        residual,
        branch_norm_weight=w[0],
        branch_coefficient=c[0],
        residual_coefficient=c[1],
        next_norm_weight=w[1],
        eps=EPS,
    )
    packed = all_reduce(moe_src.clone())
    moe = ergo_moe_out_norm_residual_norm(
        packed[:rows],
        packed[rows:],
        attn[0],
        shared_norm_weight=w[2],
        branch_norm_weight=w[3],
        branch_coefficient=c[2],
        residual_coefficient=c[3],
        next_norm_weight=w[4],
        eps=EPS,
        compute_dtype=torch.bfloat16,
    )
    return [attn, moe]


def _layer(boundary, rows, rank, attn_plan, moe_plan, slot0, inputs):
    """One layer's two boundaries: (residual, next input) of each."""
    from sglang.kernels.ops.layernorm.ergo_norm_residual import (
        ergo_moe_out_norm_residual_norm,
        ergo_norm_residual_norm,
    )
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce as all_reduce,
    )

    attn_src, moe_src, residual, w, c = inputs
    if attn_plan is None:
        attn = ergo_norm_residual_norm(
            all_reduce(attn_src.clone()),
            residual,
            branch_norm_weight=w[0],
            branch_coefficient=c[0],
            residual_coefficient=c[1],
            next_norm_weight=w[1],
            eps=EPS,
        )
    else:
        part = boundary.attention_partial(rows)
        part.copy_(attn_src)
        attn = boundary.attention(
            rows,
            residual,
            slot=slot0,
            branch_norm_weight=w[0],
            branch_coefficient=c[0],
            residual_coefficient=c[1],
            next_norm_weight=w[1],
            eps=EPS,
            plan=attn_plan,
        )
    if moe_plan is None:
        packed = all_reduce(moe_src.clone())
        moe = ergo_moe_out_norm_residual_norm(
            packed[:rows],
            packed[rows:],
            residual,
            shared_norm_weight=w[2],
            branch_norm_weight=w[3],
            branch_coefficient=c[2],
            residual_coefficient=c[3],
            next_norm_weight=w[4],
            eps=EPS,
            compute_dtype=torch.bfloat16,
        )
    else:
        part = boundary.moe_partial(rows)
        part.copy_(moe_src)
        moe = boundary.moe(
            rows,
            residual,
            slot=slot0 + 1,
            shared_norm_weight=w[2],
            branch_norm_weight=w[3],
            branch_coefficient=c[2],
            residual_coefficient=c[3],
            next_norm_weight=w[4],
            eps=EPS,
            plan=moe_plan,
        )
    return [attn, moe]


def _worker(rank, port, failures):
    from sglang.kernels.ops.communication.ergo_boundary import ErgoBoundary
    from sglang.srt.distributed import init_distributed_environment
    from sglang.srt.distributed.parallel_state import (
        get_tp_group,
        graph_capture,
        initialize_model_parallel,
    )
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from sglang.test.test_utils import publish_build_topology

    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=WORLD,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    publish_build_topology(tp_size=WORLD, ep_size=WORLD, world_rank=rank)
    initialize_model_parallel()
    set_global_server_args_for_scheduler(
        ServerArgs(model_path="dummy", tp_size=WORLD, ep_size=WORLD)
    )
    device = torch.device("cuda", rank)
    boundary = ErgoBoundary(
        get_tp_group().cpu_group, rank, device, max_rows=max(ROWS + SHARDED_ROWS)
    )

    def same_everywhere(outs, want):
        mine = all(
            torch.equal(a, b) for o, wo in zip(outs, want) for a, b in zip(o, wo)
        )
        digest = torch.stack([t.double().sum() for o in outs for t in o])
        everyone = [torch.empty_like(digest) for _ in range(WORLD)]
        dist.all_gather(everyone, digest)
        return mine and all(torch.equal(everyone[0], d) for d in everyone)

    for rows in ROWS:
        g = torch.Generator(device=device).manual_seed(rows)
        rand = lambda *s: torch.randn(*s, generator=g, device=device)
        residual = rand(rows, H) * 4
        w = [1 + 0.1 * rand(H) for _ in range(5)]
        c = [0.5 + 0.1 * rand(H) for _ in range(4)]
        # Partials differ by rank and by call, so a stale read of an earlier
        # call's partial shows.
        attn_src = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        moe_src = torch.empty(2 * rows, H, device=device)
        inputs = (attn_src, moe_src, residual, w, c)
        calls = iter(range(10**6))

        def fresh():
            gp = torch.Generator(device=device).manual_seed(
                1000 * rows + 10 * next(calls) + rank
            )
            attn_src.copy_(torch.randn(rows, H, generator=gp, device=device) * 0.3)
            moe_src.copy_(torch.randn(2 * rows, H, generator=gp, device=device) * 0.3)
            return _layer(boundary, rows, rank, None, None, 0, inputs)

        for names in PLANS:
            attn_plan, moe_plan = (_plan(n) for n in names)
            # A pair boundary's all-reduce separates two launches of a kind;
            # with both on the kernel, each kind's launch separates the other's.
            for step in range(2):
                want = fresh()
                boundary.begin_step()
                outs = _layer(boundary, rows, rank, attn_plan, moe_plan, 0, inputs)
                outs += _layer(boundary, rows, rank, attn_plan, moe_plan, 2, inputs)
                if not same_everywhere(outs, want * 2):
                    failures.append(f"eager rows {rows} {names}")
            if attn_plan is None or moe_plan is None:
                # Graphs with both boundaries on the kernel only: a captured
                # all-reduce registers its buffers with every peer at each
                # capture, which fails after many captures in one process.
                continue
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as ctx:
                torch.cuda.synchronize()
                with torch.cuda.graph(graph, stream=ctx.stream):
                    boundary.begin_step()
                    outs = _layer(boundary, rows, rank, attn_plan, moe_plan, 0, inputs)
                    outs += _layer(boundary, rows, rank, attn_plan, moe_plan, 2, inputs)
            for _ in range(3):
                want = [tuple(t.clone() for t in o) for o in fresh()]
                graph.replay()
                torch.cuda.synchronize()
                if not same_everywhere(outs, want * 2):
                    failures.append(f"graph rows {rows} {names}")
            del graph
    dist.barrier()
    _sharded(boundary, rank, device, same_everywhere, failures)
    dist.barrier()


def _sharded(boundary, rank, device, same_everywhere, failures):
    from sglang.kernels.ops.communication.ergo_boundary import (
        ATTENTION,
        MOE,
        owned_rows,
        plan_for,
    )
    from sglang.srt.distributed.parallel_state import graph_capture

    for rows in SHARDED_ROWS:
        first, count = owned_rows(rows, rank)
        g = torch.Generator(device=device).manual_seed(rows)
        rand = lambda *s: torch.randn(*s, generator=g, device=device)
        residual = rand(rows, H) * 4
        owned = torch.zeros(-(-rows // WORLD), H, device=device)
        owned[:count] = residual[first : first + count]
        w = [1 + 0.1 * rand(H) for _ in range(5)]
        c = [0.5 + 0.1 * rand(H) for _ in range(4)]
        attn_src = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        moe_src = torch.empty(2 * rows, H, device=device)
        capture = torch.empty(rows, H, dtype=torch.bfloat16, device=device)
        inputs = (attn_src, moe_src, residual, w, c)
        calls = iter(range(10**6))

        def fresh():
            gp = torch.Generator(device=device).manual_seed(
                1000 * rows + 10 * next(calls) + rank
            )
            attn_src.copy_(torch.randn(rows, H, generator=gp, device=device) * 0.3)
            moe_src.copy_(torch.randn(2 * rows, H, generator=gp, device=device) * 0.3)
            return [tuple(t.clone() for t in o) for o in _pair_chain(rows, inputs)]

        def matches(outs, want):
            # owned residual rows here, every next input row and the capture
            # equal on every rank (same_everywhere)
            mine = all(
                torch.equal(o[0][:count], wo[0][first : first + count])
                for o, wo in zip(outs, want)
            ) and torch.equal(outs[1][2], want[1][0].to(torch.bfloat16))
            mine = mine and all(torch.equal(o[1], wo[1]) for o, wo in zip(outs, want))
            replicated = [(o[1],) for o in outs] + [(outs[1][2],)]
            return same_everywhere(replicated, replicated) and mine

        for names in SHARDED_PLANS:
            if names == "dispatch":
                attn_plan, moe_plan = plan_for(ATTENTION, rows), plan_for(MOE, rows)
                if not (attn_plan.sharded and moe_plan.sharded):
                    failures.append(f"dispatch rows {rows}: not sharded")
                    continue
            else:
                attn_plan, moe_plan = (_plan(n, sharded=True) for n in names)
            for step in range(2):
                want = fresh()
                boundary.begin_step()
                outs = _sharded_layer(
                    boundary, rows, attn_plan, moe_plan, 0, inputs, owned, capture
                )
                if not matches(outs, want):
                    failures.append(f"sharded eager rows {rows} {names}")
            graph = torch.cuda.CUDAGraph()
            with graph_capture() as ctx:
                torch.cuda.synchronize()
                with torch.cuda.graph(graph, stream=ctx.stream):
                    boundary.begin_step()
                    outs = _sharded_layer(
                        boundary, rows, attn_plan, moe_plan, 0, inputs, owned, capture
                    )
            for _ in range(3):
                want = fresh()
                graph.replay()
                torch.cuda.synchronize()
                if not matches(outs, want):
                    failures.append(f"sharded graph rows {rows} {names}")
            del graph


def _run(rank, port, out_dir):
    failures = []
    _worker(rank, port, failures)
    with open(os.path.join(out_dir, f"rank{rank}"), "w") as f:
        f.write("\n".join(failures))


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.hip
    and torch.cuda.device_count() >= WORLD,
    "needs 4 ROCm GPUs",
)
class TestErgoBoundary(unittest.TestCase):
    def test_bitwise_to_all_reduce_and_norms(self) -> None:
        import tempfile

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as out_dir:
            mp.spawn(_run, args=(port, out_dir), nprocs=WORLD, join=True)
            failures = [
                line
                for r in range(WORLD)
                for line in open(os.path.join(out_dir, f"rank{r}")).read().splitlines()
            ]
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
