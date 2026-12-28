import copy
import multiprocessing
import os
import time
import traceback
import unittest
from collections.abc import Callable
from multiprocessing import Process
from pathlib import Path

import sgl_kernel  # noqa: F401
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.utils import reduce_scatter_single
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, find_available_port

register_cpu_ci(est_time=55, suite="extra-test-cpu-intel")


def run_distributed_test(
    rank, world_size, master_port, output_writer, fn, init_legacy_shm=True
):
    try:
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["LOCAL_SIZE"] = str(world_size)

        dist.init_process_group("gloo", rank=rank, world_size=world_size)

        if init_legacy_shm:
            torch.ops.sgl_kernel.initialize(world_size, rank)
        fn(rank, world_size)
        execution_ok = True
    except Exception as e:
        print(f"subprocess[{rank=}] has error: {e}", flush=True)
        traceback.print_exc()
        execution_ok = False

    output_writer.send(execution_ok)
    output_writer.close()

    if dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_fn(rank: int, world_size: int) -> None:
    op = dist.ReduceOp.SUM
    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        tensor = torch.randn(2, 10, dtype=dtype)
        tensor_shm = copy.deepcopy(tensor)

        dist.all_reduce(tensor, op=op)
        torch.ops.sgl_kernel.shm_allreduce(tensor_shm, op)

        torch.testing.assert_close(tensor, tensor_shm)


def shared_memory_cleanup_fn(rank: int, world_size: int) -> None:
    dist.barrier()
    prefix = (
        f"/dev/shm/deepspeed_allreduce_buffer_{os.getuid()}_localhost_"
        f"{os.environ['MASTER_PORT']}_default_"
    )
    path = Path(f"{prefix}{rank}")
    exists = path.exists()
    path.unlink(missing_ok=True)
    assert not exists, f"Shared memory still exists: {path}"
    all_reduce_fn(rank, world_size)
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            # The directory descriptor can close before readlink.
            continue
        assert not target.startswith(prefix), f"Open SHM descriptor: {fd} -> {target}"


def all_gather_fn(rank, world_size):
    dim = -1

    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        tensor = torch.randn(2, 10, dtype=dtype)

        if dim < 0:
            # Convert negative dim to positive.
            dim += tensor.dim()

        input_size = tensor.size()
        output_size = (input_size[0] * world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=tensor.dtype, device=tensor.device
        )
        dist.all_gather_into_tensor(output_tensor, tensor)
        output_tensor = output_tensor.reshape((world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        output_tensor = output_tensor.reshape(
            input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
        )

        output_shm = torch.ops.sgl_kernel.shm_allgather(tensor, dim)

        torch.testing.assert_close(output_tensor, output_shm)


def all_gather_into_tensor_fn(rank, world_size):
    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        tensor = torch.randn(2, 10, dtype=dtype)

        input_size = tensor.size()
        output_size = (input_size[0] * world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=tensor.dtype, device=tensor.device
        )
        output_shm = torch.empty(output_size, dtype=tensor.dtype, device=tensor.device)
        dist.all_gather_into_tensor(output_tensor, tensor)

        torch.ops.sgl_kernel.shm_allgather_into_tensor(output_shm, tensor)

        torch.testing.assert_close(output_tensor, output_shm)


def reduce_scatter_tensor_fn(rank, world_size):
    op = dist.ReduceOp.SUM

    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        # (2560, 4096) makes the input exceed the 32 MiB shm buffer, ending in a partial chunk.
        for N, D in [(4, 10), (2560, 4096)]:
            input_size = (world_size * N, D)
            tensor = torch.randn(input_size, dtype=dtype)

            output_size = (N, D)
            output_tensor = torch.empty(output_size, dtype=dtype)
            output_shm = torch.empty_like(output_tensor)

            reduce_scatter_single(output_tensor, tensor, op=op)

            torch.ops.sgl_kernel.shm_reduce_scatter_tensor(output_shm, tensor, op)

            torch.testing.assert_close(output_tensor, output_shm)


def init_group(rank):
    group_ranks_list = [[0, 2], [1, 3]]

    groups = [dist.new_group(ranks=ranks, backend="gloo") for ranks in group_ranks_list]

    group_idx = rank % 2
    group = groups[group_idx]
    group_ranks = group_ranks_list[group_idx]

    group_size = dist.get_world_size(group)
    group_rank = dist.get_rank(group)

    group_name = f"test_group_{os.environ['MASTER_PORT']}_" + "_".join(
        map(str, group_ranks)
    )

    handle = torch.ops.sgl_kernel.shm_group_initialize(
        group_name, group_size, group_rank
    )

    return group, handle


def group_all_reduce_fn(rank, world_size):
    group, handle = init_group(rank)

    op = dist.ReduceOp.SUM

    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        for size in [(2, 10), (600000,)]:
            tensor = torch.randn(size, dtype=dtype)
            tensor_shm = copy.deepcopy(tensor)

            dist.all_reduce(tensor, op=op, group=group)

            torch.ops.sgl_kernel.shm_allreduce(tensor_shm, op, handle)

            torch.testing.assert_close(tensor, tensor_shm)


def group_all_gather_fn(rank, world_size):
    group, handle = init_group(rank)

    group_size = dist.get_world_size(group)

    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        tensor = torch.randn(2, 10, dtype=dtype)

        input_size = tensor.size()
        output_size = (input_size[0] * group_size,) + input_size[1:]

        output_tensor = torch.empty(
            output_size,
            dtype=tensor.dtype,
            device=tensor.device,
        )
        output_shm = torch.empty(
            output_size,
            dtype=tensor.dtype,
            device=tensor.device,
        )

        dist.all_gather_into_tensor(output_tensor, tensor, group=group)

        torch.ops.sgl_kernel.shm_allgather_into_tensor(output_shm, tensor, handle)

        torch.testing.assert_close(output_tensor, output_shm)


def group_all_to_all_fn(rank, world_size):
    group, handle = init_group(rank)

    group_size = dist.get_world_size(group)

    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        tensor = torch.randn(group_size * 2, 10, dtype=dtype)
        output_tensor = torch.empty_like(tensor)
        output_shm = torch.empty_like(tensor)

        dist.all_to_all_single(output_tensor, tensor, group=group)

        torch.ops.sgl_kernel.shm_alltoall(output_shm, tensor, handle)

        torch.testing.assert_close(output_tensor, output_shm)


def _forked_case_child(fn, rank, result_queue):
    """Body of a forked rank: run fn(rank) and report the outcome."""
    # A forked child must not reuse the parent's OpenMP pool.
    torch.set_num_threads(1)
    try:
        fn(rank)
        result_queue.put((rank, "ok"))
    except Exception as e:
        result_queue.put((rank, f"error: {str(e).splitlines()[0]}"))


def fork_ranks_with_outcome(fn, world_size=2, timeout=15.0):
    """Run fn(rank) in forked ranks; return {rank: outcome}.

    Outcome is "ok", "error: <first line>", "hung" for a rank still alive
    after `timeout` seconds, or "crashed (exit N)" for a rank that died
    without reporting — the outcomes an unbounded SHM wait produces.
    """
    ctx = mp.get_context("fork")
    result_queue = ctx.SimpleQueue()
    procs = []
    for rank in range(world_size):
        p = ctx.Process(target=_forked_case_child, args=(fn, rank, result_queue))
        p.start()
        procs.append(p)
    deadline = time.monotonic() + timeout
    for p in procs:
        p.join(max(0.0, deadline - time.monotonic()))
    outcomes = {}
    for rank, p in enumerate(procs):
        if p.is_alive():
            p.terminate()
            p.join(5)
            outcomes[rank] = "hung"
    while not result_queue.empty():
        rank, outcome = result_queue.get()
        if outcomes.get(rank) != "hung":
            outcomes[rank] = outcome
    for rank, p in enumerate(procs):
        outcomes.setdefault(rank, f"crashed (exit {p.exitcode})")
    return outcomes


STALE_WORKSPACE_CASES = [
    # description, plant_rank, plant_size, planter_expected, peer_expected
    (
        "undersized file at the peer's name: the attach fails fast with "
        "remediation, not at the init deadline",
        1,
        4096,
        "fast_file_exists",  # the name's owner still hits EEXIST
        "fast_stale_size",  # the attacher sees a stale undersized file
    ),
    (
        "file at the owner's own name: the create fails fast with remediation",
        0,
        4096,
        "fast_file_exists",
        "fast_stale_size",  # the peer attaches the planted undersized file
    ),
    (
        "full-size stale file at the peer's name: both ranks error within "
        "the init deadline",
        1,
        512 << 20,
        "fast_file_exists",
        "bounded_by_deadline",
    ),
    (
        "no stale file: the group initializes and completes an allreduce",
        None,
        0,
        "ok",
        "ok",
    ),
]


def stale_workspace_case_fn(rank, port, expected):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_SIZE"] = "2"
    try:
        dist.init_process_group("gloo", rank=rank, world_size=2)
        started = time.monotonic()
        try:
            handle = torch.ops.sgl_kernel.shm_group_initialize("stale_case", 2, rank)
            elapsed = time.monotonic() - started
            assert expected == "ok", (
                f"initialize accepted a planted stale file after {elapsed:.1f}s"
            )
            out = torch.ones(8, dtype=torch.float32)
            torch.ops.sgl_kernel.shm_allreduce(out, dist.ReduceOp.SUM, handle)
            assert torch.allclose(out, torch.full((8,), 2.0))
        except RuntimeError as e:
            assert expected != "ok", f"initialize failed: {e}"
            message = str(e)
            elapsed = time.monotonic() - started
            if expected == "fast_file_exists":
                assert "File exists" in message and "stale_case" in message, message
                assert elapsed < 1.5, f"{elapsed:.1f}s: {message}"
            elif expected == "fast_stale_size":
                assert "bytes but at least" in message and "stale_case" in message, message
                assert elapsed < 1.5, f"{elapsed:.1f}s: {message}"
            else:  # bounded_by_deadline — the init deadline is 2s
                assert elapsed < 3.0, f"{elapsed:.1f}s: {message}"
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestComm(CustomTestCase):
    def _spawn_and_check(
        self,
        fn: Callable[[int, int], None],
        world_size: int = 2,
        init_legacy_shm: bool = True,
    ) -> None:
        mp.set_start_method("spawn", force=True)
        master_port = find_available_port(23456)

        processes = []
        output_reader, output_writer = multiprocessing.Pipe(duplex=False)

        for rank in range(world_size):
            p = Process(
                target=run_distributed_test,
                kwargs=dict(
                    rank=rank,
                    world_size=world_size,
                    master_port=master_port,
                    output_writer=output_writer,
                    fn=fn,
                    init_legacy_shm=init_legacy_shm,
                ),
            )
            p.start()
            processes.append(p)

        for _ in range(world_size):
            self.assertTrue(output_reader.recv(), "Subprocess fail. Check logs above.")

        for p in processes:
            p.join()

    def test_all_reduce(self):
        self._spawn_and_check(all_reduce_fn, init_legacy_shm=True)

    def test_shared_memory_cleanup(self) -> None:
        """CPU collectives must release SHM names and descriptors after mapping."""
        self._spawn_and_check(shared_memory_cleanup_fn, init_legacy_shm=True)

    def test_all_gather(self):
        self._spawn_and_check(all_gather_fn, init_legacy_shm=True)

    def test_all_gather_into_tensor(self):
        self._spawn_and_check(all_gather_into_tensor_fn, init_legacy_shm=True)

    def test_reduce_scatter_tensor(self):
        self._spawn_and_check(reduce_scatter_tensor_fn, init_legacy_shm=True)

    def test_group_all_reduce(self):
        self._spawn_and_check(group_all_reduce_fn, world_size=4, init_legacy_shm=False)

    def test_group_all_gather(self):
        self._spawn_and_check(group_all_gather_fn, world_size=4, init_legacy_shm=False)

    def test_group_all_to_all(self):
        self._spawn_and_check(group_all_to_all_fn, world_size=4, init_legacy_shm=False)

    def test_stale_workspace_fail_fast(self):
        """A stale /dev/shm workspace must fail the init fast, with remediation.

        An undersized file at a peer's name used to conflate with "peer
        not ready": the attach retried until the init deadline while the
        peer had already failed on the same file, so one rank spun on a
        file that would never grow. An undersized attach must instead
        fail at once naming the file.
        """
        for (
            description,
            plant_rank,
            plant_size,
            planter_expected,
            peer_expected,
        ) in STALE_WORKSPACE_CASES:
            with self.subTest(description):
                port = find_available_port(23456)
                # Plant before forking so the file outlives the failing rank
                # and the attacher is guaranteed to observe it.
                planted = None
                if plant_rank is not None:
                    planted = (
                        f"/dev/shm/deepspeed_allreduce_buffer_{os.getuid()}"
                        f"_localhost_{port}_stale_case_{plant_rank}"
                    )
                    with open(planted, "wb") as f:
                        f.truncate(plant_size)
                try:

                    def fn(
                        rank,
                        port=port,
                        plant_rank=plant_rank,
                        planter_expected=planter_expected,
                        peer_expected=peer_expected,
                    ):
                        expected = (
                            planter_expected if rank == plant_rank else peer_expected
                        )
                        stale_workspace_case_fn(rank, port, expected)

                    with envs.SGLANG_CPU_SHM_INIT_TIMEOUT_S.override(2.0):
                        outcomes = fork_ranks_with_outcome(fn, timeout=15.0)
                    for rank in (0, 1):
                        self.assertEqual(
                            outcomes[rank], "ok", f"rank {rank}: {outcomes[rank]}"
                        )
                finally:
                    if planted:
                        Path(planted).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
