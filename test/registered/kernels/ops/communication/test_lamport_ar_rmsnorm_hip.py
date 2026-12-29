"""`maybe_lamport_fused_allreduce_rmsnorm` gives the
residual of aiter's fused all-reduce + residual + RMSNorm kernel bit for bit and its normed output
to within one BF16 ulp, eagerly and under CUDA-graph replay, on 8 gfx950 ranks."""

import multiprocessing
import socket
import time
import unittest

import torch
import torch.distributed as dist

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 8
HIDDEN = 6144
EPS = 1e-5


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _run(rank: int, port: int) -> None:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    from sglang.srt.distributed.parallel_state_rocm import (
        maybe_lamport_fused_allreduce_rmsnorm,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    comm = CustomAllreduce(dist.group.WORLD, device)
    try:
        assert not comm.disabled and comm.lamport_enabled

        def composed(x, residual, weight):
            outputs = maybe_lamport_fused_allreduce_rmsnorm(
                comm, x, residual, weight, EPS
            )
            assert outputs is not None, "the Lamport path declined a small bf16 batch"
            return outputs

        shared = torch.Generator(device=device).manual_seed(7)
        weight = (
            torch.randn(HIDDEN, generator=shared, device=device) * 0.1 + 1
        ).bfloat16()
        own = torch.Generator(device=device).manual_seed(100 + rank)
        for rows in (1, 16):  # one-stage reference (<= 8 rows), and the row cap
            x = torch.randn(rows, HIDDEN, generator=own, device=device).bfloat16()
            residual = torch.randn(
                rows, HIDDEN, generator=shared, device=device
            ).bfloat16()
            want_out, want_res = comm.custom_fused_ar_rms(
                x, residual, weight, EPS, rows <= 8
            )
            out, res_out = composed(x, residual, weight)
            torch.cuda.synchronize()
            torch.testing.assert_close(res_out, want_res, rtol=0, atol=0)
            torch.testing.assert_close(out, want_out, rtol=2**-7, atol=2**-14)

            static_x = torch.zeros_like(x)
            graph = torch.cuda.CUDAGraph()
            with comm.capture():
                with torch.cuda.graph(graph):
                    for _ in range(3):
                        g_out, g_res = composed(static_x, residual, weight)
            static_x.copy_(x)
            graph.replay()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(g_out, out, rtol=0, atol=0)
            torch.testing.assert_close(g_res, res_out, rtol=0, atol=0)
            dist.barrier()
    finally:
        comm.close()
        dist.destroy_process_group()


class TestLamportArRmsnormHip(CustomTestCase):
    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= WORLD_SIZE,
        "needs eight gfx950 GPUs",
    )
    def test_matches_fused_allreduce_rmsnorm(self):
        port = _get_open_port()
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run, args=(rank, port))
            for rank in range(WORLD_SIZE)
        ]
        for process in processes:
            process.start()
        deadline = time.monotonic() + 600
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        if any(process.is_alive() for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.fail("lamport all-reduce + rmsnorm test timed out")
        for rank, process in enumerate(processes):
            self.assertEqual(process.exitcode, 0, f"rank {rank} failed")


if __name__ == "__main__":
    unittest.main()
