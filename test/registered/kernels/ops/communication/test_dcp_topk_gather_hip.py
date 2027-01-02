"""DCP8 top-2048 with the exchange inside the launch: bitwise equal, on every rank, to the
all-gather, dcp_global_slots_hip and localize-compact it replaces, eagerly and under
CUDA-graph replay."""

import multiprocessing
import socket
import time
import unittest
from typing import Optional

import torch
import torch.distributed as dist

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 8
PAGE = 64
SPAN = PAGE * WORLD_SIZE
# logits past a row's local length are undefined in production; this beats every real score
_GARBAGE = 1e30
_DIVERGENT_PER_RANK = 600


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


class _Group:
    """What init_dcp_ll_comm_hip reads of a GroupCoordinator."""

    def __init__(self, rank: int):
        self.world_size = WORLD_SIZE
        self.cpu_group = dist.group.WORLD
        self.rank_in_group = rank

    def destroy(self) -> None:
        pass


def _batches(gen: torch.Generator) -> list[tuple[list[int], str, Optional[bool]]]:
    """(global row lengths, score kind, whether rows pull the full rows: None for either)."""
    topk, reg = 2048, 16 * 1024
    edges = [0, 1, 1000, topk, topk + 1, 8 * topk, 8 * topk + 1, 8 * reg, 8 * 17500]
    random_lens = torch.randint(0, 300_000, (48,), generator=gen).tolist()
    long_lens = [8 * topk + 1, 8 * reg, 8 * 17500, 8 * 40000]
    return [
        # interleaved positions spread the winners over the ranks: the cut-ahead keys decide
        (edges, "distinct", False),  # one block per row
        (edges + [8 * 40000, 8 * 9 * reg], "distinct", False),  # chunks + merge
        (random_lens, "ties", True),  # threshold ties are cut in thread order
        # one rank holds every winner, so its withheld keys reach the threshold
        (long_lens, "skewed", True),
        ([3000 + 37 * i for i in range(128)], "distinct", None),
        ([3000 + 37 * i for i in range(129)], "distinct", None),
        ([3000 + 29 * i for i in range(288)], "ties", True),
        ([3000 + 19 * i for i in range(384)], "distinct", None),
        # one rank's withheld keys share the threshold's coarse bin with the last winners
        ([WORLD_SIZE * _DIVERGENT_PER_RANK], "divergent", True),
    ]


def _divergent_row(gen: torch.Generator) -> torch.Tensor:
    """Keys BASE + u span 22 bits, two 11-bit descent passes. Pass-0 bin D holds the last 10
    winners (u = D*2048 + 100..109) and 129 keys rank A withholds below its cut edge, the
    smallest winner D*2048 + 100. Only rank A could see those keys, so a rank selecting over
    its own full candidates would decide the cut differently from its peers."""
    n, a, d, base = _DIVERGENT_PER_RANK, 3, 1500, 0x3F000000

    def shuffled(keys: list[int]) -> list[int]:
        return [keys[i] for i in torch.randperm(len(keys), generator=gen).tolist()]

    above = shuffled(
        [b * 2048 + l for b in range(d + 1, 2048) for l in range(0, 2048, 64)]
    )
    below = shuffled([b * 2048 + l for b in range(100, d) for l in range(0, 2048, 64)])
    ranks = [[] for _ in range(WORLD_SIZE)]
    ranks[a] += [above.pop() for _ in range(383)]
    ranks[a] += [d * 2048 + 100]
    ranks[a] += [d * 2048 + 1 + i % 99 for i in range(129)]
    ranks[a] += [0]
    others = [r for r in range(WORLD_SIZE) if r != a]
    for i in range(2048 - 10 - 383):
        ranks[others[i % 7]].append(above.pop())
    for i in range(9):
        ranks[others[i % 7]].append(d * 2048 + 101 + i)
    u = torch.empty(WORLD_SIZE * n, dtype=torch.int64)
    for r in range(WORLD_SIZE):
        while len(ranks[r]) < n:
            ranks[r].append(below.pop())
        u[r::WORLD_SIZE] = torch.tensor(shuffled(ranks[r]))
    return (u + base).to(torch.int32).view(torch.float32)


def _scores(n: int, kind: str, gen: torch.Generator) -> torch.Tensor:
    if kind == "divergent":
        return _divergent_row(gen)
    if kind == "ties":
        return torch.randint(-40, 40, (n,), generator=gen).float() * 2**-3
    s = (torch.randperm(n, generator=gen).float() - n / 2) * 2**-8
    if kind == "skewed":
        s[::WORLD_SIZE] += n
    return s


def _rank_logits(scores, lens, rank: int, device) -> torch.Tensor:
    from sglang.srt.layers.dcp.layout import get_dcp_lens

    local = get_dcp_lens(lens, WORLD_SIZE, rank)
    logits = torch.full((len(scores), int(local.max()) + 64), _GARBAGE)
    for i, s in enumerate(scores):
        shard = s[rank::WORLD_SIZE]
        logits[i, : shard.numel()] = shard
    return logits.to(device), local.to(device)


def _reference(all_logits, lens, table, rank: int):
    """The unfused path on one device: every rank's local candidates, concatenated as the
    all-gather returns them, this rank's global slots, then localize-compact."""
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        TOPK,
        dcp_global_slots_hip,
        dcp_local_candidates_hip,
    )

    gathered, own_positions = [], None
    for r, (logits, local) in enumerate(all_logits):
        scores, positions = dcp_local_candidates_hip(logits, local, WORLD_SIZE, r)
        gathered.append(scores)
        if r == rank:
            own_positions = positions
    rows = lens.shape[0]
    slots = torch.empty((rows, TOPK), dtype=torch.int32, device=lens.device)
    dcp_global_slots_hip(
        torch.cat(gathered), own_positions, lens, table, slots, SPAN, WORLD_SIZE, rank
    )
    own = slots >= 0
    # own slots keep their order and move to the front
    order = torch.argsort((~own).to(torch.int8), dim=1, stable=True)
    compact = torch.gather(slots, 1, order)
    compact = torch.where(compact >= 0, compact // WORLD_SIZE, -1)
    return compact, own.sum(dim=1).to(torch.int32)


def _fused(logits, local, lens, table, rank: int, comm):
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        TOPK,
        dcp_local_candidates_hip,
    )
    from sglang.kernels.ops.communication.dcp_topk_gather_hip import dcp_topk_gather_hip

    rows = lens.shape[0]
    scores, positions = dcp_local_candidates_hip(logits, local, WORLD_SIZE, rank)
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=lens.device)
    out_len = torch.empty(rows, dtype=torch.int32, device=lens.device)
    dcp_topk_gather_hip(scores, positions, lens, table, out, out_len, SPAN, comm)
    return out, out_len


def _run(rank: int, port: int) -> None:
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import TOPK
    from sglang.kernels.ops.communication.dcp_topk_gather_hip import (
        GATHER_MAX_ROWS,
        supports_dcp_topk_gather_hip,
    )
    from sglang.srt.layers.attention.dsa.dcp_a2a_comm_hip import (
        destroy_all_dcp_ll_comms_hip,
        init_dcp_ll_comm_hip,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    group = _Group(rank)
    try:
        comm = init_dcp_ll_comm_hip(group, device)
        assert comm is not None
        for rows in (0, comm.topk_max_rows + 1):
            assert not supports_dcp_topk_gather_hip(
                rows, TOPK, WORLD_SIZE, comm, device
            )
        # every rank draws the same data
        gen = torch.Generator().manual_seed(7)
        for lengths, kind, full_rows in _batches(gen):
            rows = len(lengths)
            # the kernel serves up to comm.topk_max_rows; dispatch stops at GATHER_MAX_ROWS
            assert rows <= comm.topk_max_rows
            assert supports_dcp_topk_gather_hip(
                rows, TOPK, WORLD_SIZE, comm, device
            ) == (rows <= GATHER_MAX_ROWS)
            lens = torch.tensor(lengths, dtype=torch.int32)
            pages = -(-max(lengths) // SPAN)
            table = (
                torch.randperm(rows * pages, generator=gen)
                .view(rows, pages)
                .to(torch.int32)
                .to(device)
            )
            cases = []
            for _ in range(2):
                scores = [_scores(n, kind, gen) for n in lengths]
                all_logits = [
                    _rank_logits(scores, lens, r, device) for r in range(WORLD_SIZE)
                ]
                expected = _reference(all_logits, lens.to(device), table, rank)
                cases.append((all_logits[rank], expected))
            lens = lens.to(device)

            # consecutive launches alternate the two halves of the IPC buffer
            pulled_before = int(comm.topk_state[-1])
            for (logits, local), (want, want_len) in cases + cases[:1]:
                out, out_len = _fused(logits, local, lens, table, rank, comm)
                torch.cuda.synchronize()
                assert torch.equal(out_len, want_len), f"rank {rank} rows {rows}"
                assert torch.equal(out, want), f"rank {rank} rows {rows}"
            pulled = int(comm.topk_state[-1]) - pulled_before
            # a row pulls the full rows on every rank or on none
            all_pulled = [None] * WORLD_SIZE
            dist.all_gather_object(all_pulled, pulled)
            assert len(set(all_pulled)) == 1, f"{kind}: full rows {all_pulled}"
            if full_rows is not None:
                assert (pulled > 0) == full_rows, (
                    f"rank {rank} {kind}: {pulled} full rows"
                )

            (logits, local), _ = cases[0]
            static_logits = torch.zeros_like(logits)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out, out_len = _fused(static_logits, local, lens, table, rank, comm)
            for (logits, _), (want, want_len) in cases + cases:
                static_logits.copy_(logits)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_len, want_len), f"rank {rank} rows {rows} graph"
                assert torch.equal(out, want), f"rank {rank} rows {rows} graph"
            dist.barrier()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        dist.destroy_process_group()


class TestDcpTopkGatherHip(CustomTestCase):
    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= WORLD_SIZE,
        "needs eight gfx950 GPUs",
    )
    def test_matches_all_gather_global_slots_and_localize(self):
        port = _get_open_port()
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run, args=(rank, port))
            for rank in range(WORLD_SIZE)
        ]
        for process in processes:
            process.start()
        deadline = time.monotonic() + 900
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        if any(process.is_alive() for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.fail("dcp_topk_gather_hip test timed out")
        for rank, process in enumerate(processes):
            self.assertEqual(process.exitcode, 0, f"rank {rank} failed")

    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= WORLD_SIZE,
        "needs eight gfx950 GPUs",
    )
    def test_cu_masked_stream_fail_closed(self):
        import os

        configs = [
            ({"ROC_GLOBAL_CU_MASK": "ffffffffffffffff"}, ("HSA_CU_MASK",), True),
            ({"HSA_CU_MASK": "0-7:0-7"}, ("ROC_GLOBAL_CU_MASK",), False),
        ]
        for set_env, clear_env, use_stream_mask in configs:
            port = _get_open_port()
            saved = {k: os.environ.get(k) for k in (*set_env.keys(), *clear_env)}
            for k in clear_env:
                os.environ.pop(k, None)
            os.environ.update(set_env)
            context = multiprocessing.get_context("spawn")
            processes = [
                context.Process(
                    target=_run_cu_masked, args=(rank, port, use_stream_mask)
                )
                for rank in range(WORLD_SIZE)
            ]
            try:
                for process in processes:
                    process.start()
                deadline = time.monotonic() + 180
                for process in processes:
                    process.join(max(0, deadline - time.monotonic()))
                if any(process.is_alive() for process in processes):
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                            process.join()
                    self.fail(f"CU-masked test timed out for {set_env}")
                for rank, process in enumerate(processes):
                    self.assertEqual(
                        process.exitcode, 0, f"rank {rank} failed for {set_env}"
                    )
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


def _run_cu_masked(rank: int, port: int, use_stream_mask: bool) -> None:
    import ctypes

    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import TOPK
    from sglang.kernels.ops.communication.dcp_topk_gather_hip import _gather_module
    from sglang.srt.layers.attention.dsa.dcp_a2a_comm_hip import (
        _hip_runtime,
        destroy_all_dcp_ll_comms_hip,
        init_dcp_ll_comm_hip,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    group = _Group(rank)
    hip = _hip_runtime()
    stream_ptr = ctypes.c_void_p()
    try:
        comm = init_dcp_ll_comm_hip(group, device)
        assert comm is not None
        gen = torch.Generator().manual_seed(2026)
        lengths = [3000 + 37 * i for i in range(24)]
        lens_cpu = torch.tensor(lengths, dtype=torch.int32)
        pages = -(-max(lengths) // SPAN)
        table = (
            torch.randperm(len(lengths) * pages, generator=gen)
            .view(len(lengths), pages)
            .to(torch.int32)
            .to(device)
        )
        scores = [_scores(n, "distinct", gen) for n in lengths]
        all_logits = [
            _rank_logits(scores, lens_cpu, r, device) for r in range(WORLD_SIZE)
        ]
        lens = lens_cpu.to(device)
        want, want_len = _reference(all_logits, lens, table, rank)
        logits, local = all_logits[rank]
        probe_scores = torch.empty(
            (len(lengths), TOPK), dtype=torch.float32, device=device
        )
        torch.cuda.synchronize()
        if use_stream_mask:
            mask = (ctypes.c_uint32 * 1)(0xFF)
            rc = hip.hipExtStreamCreateWithCUMask(ctypes.byref(stream_ptr), 1, mask)
            assert rc == 0, f"hipExtStreamCreateWithCUMask failed: {rc}"
            run_stream = torch.cuda.ExternalStream(stream_ptr.value, device=device)
            with torch.cuda.stream(run_stream):
                assert _gather_module().grid_size(probe_scores) == 1
                out, out_len = _fused(logits, local, lens, table, rank, comm)
            run_stream.synchronize()
        else:
            assert _gather_module().grid_size(probe_scores) == 1
            out, out_len = _fused(logits, local, lens, table, rank, comm)
            torch.cuda.synchronize()
        assert torch.equal(out_len, want_len), f"rank {rank} cu-masked len mismatch"
        assert torch.equal(out, want), f"rank {rank} cu-masked out mismatch"
        dist.barrier()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        if stream_ptr.value:
            hip.hipStreamDestroy(stream_ptr)
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
