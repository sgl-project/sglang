"""Kimi-K3.1's gfx950 TP8 post-MoE junction (SGLANG_OPT_K3_MOE_AR_JUNCTION) must match the
served column tail it replaces, row by row: KimiK3MoEHip's env-off path
(_reduce_latent_and_shared + _column_tail_and_next_read over the LL communicator) against
its junction path (_junction_takes + _junction_tail_and_next_read), eagerly and replayed
from CUDA graphs. Launches itself under torchrun on 8 GPUs."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: gfx950 wave64 HIP kernels over HIP IPC peer memory.
register_amd_ci(est_time=120, suite="base-c-test-large-8-gpu-amd-mi35x")

WORLD = 8
# Kimi-K3.1: hidden 7168, latent 3584, 8 bank rows read and one written (9 slots).
H, L, NB, NVB, EPS = 7168, 3584, 9, 8, 1e-5
# every path (partials, split-K, pull) and both boundaries, then the pull and split-K
# again: epochs, scratch parities and the pool are reused across row counts
ROW_SEQUENCE = (16, 64, 65, 128, 129, 200, 80, 384, 16, 150)
# two graphs (the partials path and the pull path) replayed interleaved on new inputs
GRAPH_ROWS, GRAPH_REPLAYS = (40, 200), 50
# Per row, measured against the served tail on the same inputs (its hgemm and the junction's
# split-K round the up_proj differently, which moves the attention read's softmax and RMS by
# an ulp across many elements): at most 8 elements beyond 4 bf16 ulps of the summands' scale,
# and on the stream at most 64 beyond one. A wrong or stale 896-column slice breaks both.
MAX_FOUR_ULP_PER_ROW, MAX_ONE_ULP_PER_ROW = 8, 64


def _row_failures(got, want, scale, what, *, one_ulp_limit=None):
    """Failure messages of the per-row bound (empty when every row passes)."""
    d = (got.float() - want.float()).abs()
    one = (d > scale * 2**-7 + 1e-3).sum(-1)
    four = (d > scale * 2**-5 + 4e-3).sum(-1)
    bad = four > MAX_FOUR_ULP_PER_ROW
    if one_ulp_limit is not None:
        bad |= one > one_ulp_limit
    rows = bad.nonzero().flatten().tolist()
    return [
        f"{what}: row {r} has {int(one[r])} elements beyond 1 ulp and "
        f"{int(four[r])} beyond 4 ulps (max abs diff {float(d[r].max()):.4g})"
        for r in rows[:4]
    ]


def _bank(rows, g):
    return (torch.randn(rows, NB, H, generator=g, device="cuda") * 4).bfloat16()


class _Bank:
    """The attention-residual bank as the column tail reads it (AttnResidual's fields)."""

    def __init__(self, block):
        self.block_residual = block
        self.num_valid_blocks = NVB
        self.written_on_slice = False
        self.staged = None

    def require(self):
        return self


def _layer(junction, ll_comm, g):
    """One latent-MoE layer's KimiK3MoEHip with the next layer's attention read, built
    from the served modules' fields; ``junction`` None is the env-off path."""
    from aiter import rmsnorm2d_fwd

    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.models.kimi_k3_amd import moe as moe_mod

    lat_w = (torch.rand(L, generator=g, device="cuda") + 0.5).bfloat16()
    up = (torch.randn(H, L, generator=g, device="cuda") * L**-0.5).bfloat16()
    norm = SimpleNamespace(weight=lat_w, variance_epsilon=EPS)
    moe = SimpleNamespace(
        tp_size=WORLD,
        moe_hidden_size=L,
        routed_expert_norm=norm,
        routed_expert_up_proj=SimpleNamespace(weight=up),
        # the served RMSNorm kernel on gfx950 with AITER (KimiK3MoE._latent_norm)
        _latent_norm=lambda x: rmsnorm2d_fwd(x, lat_w, EPS),
        _reduce_latent_and_shared=tensor_model_parallel_all_reduce,
    )
    score_norm = SimpleNamespace(
        weight=(torch.rand(H, generator=g, device="cuda") + 0.5).bfloat16(),
        variance_epsilon=EPS,
    )
    out_norm = SimpleNamespace(
        weight=(torch.rand(H, generator=g, device="cuda") + 0.5).bfloat16(),
        variance_epsilon=EPS,
    )
    score_proj = SimpleNamespace(
        weight=(torch.randn(1, H, generator=g, device="cuda") * 0.05).bfloat16()
    )
    hip = object.__new__(moe_mod.KimiK3MoEHip)
    hip.moe = moe
    hip._fused_latent_tail_eligible = True
    hip.next_attn_read = moe_mod.NextAttnRead(
        bank=None,
        score_proj=score_proj,
        score_norm=score_norm,
        norm=out_norm,
        writes_block=True,
        comm=ll_comm,
        max_tokens=384,
        junction=junction,
    )
    return hip


def _with_bank(hip, bank):
    import msgspec

    hip.next_attn_read = msgspec.structs.replace(hip.next_attn_read, bank=bank)
    return hip


def _served(hip, bank, parts, prefix):
    """The env-off forward_fused tail on a copy of this rank's partials."""
    _with_bank(hip, bank)
    rows = prefix.shape[0]
    buf = hip.moe._reduce_latent_and_shared(parts.clone())
    latent = buf[: rows * L].view(rows, L)
    shared = buf[rows * L :].view(rows, H)
    stream = hip._column_tail_and_next_read(latent, shared, prefix)
    assert stream is not None, "the served column tail declined"
    return bank.staged.normed, stream, shared


def _junction_buffer(hip, bank, prefix):
    """The junction's communicator and the buffer forward_fused has the MoE GEMMs write
    for this batch (this rank's IPC pool on the pull rows)."""
    from sglang.kernels.ops.communication import k3_moe_ar_junction_hip as j

    _with_bank(hip, bank)
    rows = prefix.shape[0]
    # the prefix stands in for the MoE input: same [rows, 7168] bf16 shape
    comm = hip._junction_takes(prefix, prefix)
    assert comm is not None, f"the junction declined {rows} rows"
    if j.uses_pull(rows):
        return comm, j.partials_buffer(comm, rows)
    return comm, torch.empty(rows * (L + H), dtype=torch.bfloat16, device="cuda")


def _junction(hip, bank, parts, prefix):
    """The junction path on a copy of this rank's partials."""
    comm, buf = _junction_buffer(hip, bank, prefix)
    buf.copy_(parts)
    stream = hip._junction_tail_and_next_read(comm, buf, prefix)
    return bank.staged.normed, stream, buf


def _compare(rows, served, junction, prefix, block, got_block, what):
    normed_s, stream_s, shared_s = served
    normed_j, stream_j = junction
    proj = stream_s.float() - shared_s.float() - prefix.float()
    scale = proj.abs() + shared_s.float().abs() + prefix.float().abs()
    rms = normed_s.float().pow(2).mean(-1, keepdim=True).sqrt()
    fails = _row_failures(
        stream_j,
        stream_s,
        scale,
        f"{what} stream, {rows} rows",
        one_ulp_limit=MAX_ONE_ULP_PER_ROW,
    )
    fails += _row_failures(
        normed_j, normed_s, normed_s.float().abs() + rms, f"{what} normed, {rows} rows"
    )
    if not torch.equal(got_block[:, NVB], stream_j):
        fails.append(f"{what}: bank row {NVB} is not the stream at {rows} rows")
    if not torch.equal(got_block[:, :NVB], block[:, :NVB]):
        fails.append(f"{what}: bank rows read were written at {rows} rows")
    return fails


def _inputs(rows, rank, g):
    """This rank's partials (differ per rank), the prefix and bank (same on every rank)."""
    parts_all = (
        torch.randn(WORLD, rows * (L + H), generator=g, device="cuda") * 0.5
    ).bfloat16()
    prefix = (torch.randn(rows, H, generator=g, device="cuda") * 4).bfloat16()
    return parts_all[rank].contiguous(), prefix, _bank(rows, g)


def _eager(hip_s, hip_j, rank, g):
    import torch.distributed as dist

    fails = []
    for rows in ROW_SEQUENCE:
        parts, prefix, block = _inputs(rows, rank, g)
        served = _served(hip_s, _Bank(block.clone()), parts, prefix)
        got_block = block.clone()
        normed_j, stream_j, _ = _junction(hip_j, _Bank(got_block), parts, prefix)
        torch.cuda.synchronize()
        fails += _compare(
            rows, served, (normed_j, stream_j), prefix, block, got_block, "eager"
        )
        streams = [torch.empty_like(stream_j) for _ in range(WORLD)]
        dist.all_gather(streams, stream_j)
        if not all(torch.equal(s, stream_j) for s in streams):
            fails.append(f"eager: ranks disagree on the stream at {rows} rows")
    return fails


def _graphs(hip_s, hip_j, tp, rank, g):
    """Capture the junction at two row counts, then replay the graphs interleaved,
    each on new inputs copied into its captured buffers, against the eager served tail."""
    captured = {}
    for rows in GRAPH_ROWS:
        parts, prefix, block = _inputs(rows, rank, g)
        got_block = block.clone()
        bank = _Bank(got_block)
        comm, buf = _junction_buffer(hip_j, bank, prefix)
        buf.copy_(parts)
        # warm-up outside capture, as served; the graph then reads buf, prefix and the bank
        hip_j._junction_tail_and_next_read(comm, buf, prefix)
        with tp.graph_capture() as cap:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap.stream):
                stream = hip_j._junction_tail_and_next_read(comm, buf, prefix)
                normed = bank.staged.normed
        captured[rows] = (graph, buf, prefix, got_block, normed, stream)
    torch.cuda.synchronize()
    fails = []
    for i in range(GRAPH_REPLAYS):
        rows = GRAPH_ROWS[i % len(GRAPH_ROWS)]
        graph, buf, prefix, got_block, normed, stream = captured[rows]
        parts, new_prefix, block = _inputs(rows, rank, g)
        buf.copy_(parts)
        prefix.copy_(new_prefix)
        got_block.copy_(block)
        graph.replay()
        served = _served(hip_s, _Bank(block.clone()), parts, prefix)
        torch.cuda.synchronize()
        fails += _compare(
            rows, served, (normed, stream), prefix, block, got_block, f"replay {i}"
        )
    return fails


def _worker():
    import torch.distributed as dist

    from sglang.kernels.ops.communication.k3_ll_comm_hip import create_ll_comm
    from sglang.kernels.ops.communication.k3_moe_ar_junction_hip import (
        create_junction_comm,
    )
    from sglang.srt.distributed import parallel_state as ps
    from sglang.test.test_utils import publish_build_topology

    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    ps.set_custom_all_reduce(True)
    ps.init_distributed_environment(
        world_size=WORLD,
        rank=rank,
        local_rank=local,
        distributed_init_method="env://",
        backend="nccl",
    )
    publish_build_topology(tp_size=WORLD, world_rank=rank)
    ps.initialize_model_parallel()
    tp = ps.get_tp_group()
    ll_comm = create_ll_comm(tp.cpu_group, device)
    junction = create_junction_comm(tp.cpu_group, device)
    assert ll_comm is not None and junction is not None
    g = torch.Generator(device="cuda").manual_seed(5)
    # the same weights on both paths: the generator is re-seeded per layer
    hip_s = _layer(None, ll_comm, torch.Generator(device="cuda").manual_seed(7))
    hip_j = _layer(junction, ll_comm, torch.Generator(device="cuda").manual_seed(7))
    with torch.no_grad():
        fails = _eager(hip_s, hip_j, rank, g)
        fails += _graphs(hip_s, hip_j, tp, rank, g)
    # every rank runs the same collectives to the end, then all agree on the verdict
    flag = torch.tensor([float(bool(fails))], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    for f in fails[:40]:
        print(f"rank {rank}: {f}", flush=True)
    print(f"rank {rank}: {len(fails)} failures", flush=True)
    if flag.item() == 0 and rank == 0:
        print("ALL PASSED", flush=True)
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    sys.exit(1 if flag.item() else 0)


@unittest.skipUnless(
    is_gfx95_supported() and torch.cuda.device_count() >= WORLD, "8 gfx950 GPUs"
)
class TestK3MoeArJunction(CustomTestCase):
    def test_junction_matches_the_served_column_tail(self):
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={WORLD}",
            __file__,
            "--worker",
        ]
        # the served Kimi-K3.1 gfx950 configuration runs AITER
        env = dict(os.environ, SGLANG_USE_AITER="1")
        result = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parents[4]),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=900,
        )
        # every rank's verdict lines first: the tail of the log is teardown noise
        verdicts = [
            line for line in result.stdout.splitlines() if line.startswith("rank ")
        ]
        self.assertEqual(
            result.returncode,
            0,
            "\n".join(verdicts[:200]) + "\n...\n" + result.stdout[-6000:],
        )
        self.assertIn("ALL PASSED", result.stdout)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker()
    else:
        unittest.main()
