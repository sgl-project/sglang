"""QuickRsAg.all_gather_parts: bitwise equal to the concatenate / all_gather(RAW) / split path it replaces in the
Inkling2 prefill SP MoE-input gather, for the MXFP4 and MXFP8 row layouts and blocks of any row count; it counts as
an all-gather for the alternation rule (a plain all-gather right after it is refused)."""

import multiprocessing
import socket
import time
import unittest

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import quick_rs_ag_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

HIDDEN, TOP_K = 4608, 8


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _concat_gather(comm, parts):
    rows = parts[0].shape[0]
    flat = [p.reshape(rows, -1).contiguous().view(torch.uint8) for p in parts]
    full = comm.all_gather(torch.cat(flat, dim=1), level=quick_rs_ag_hip.RAW)
    out, col = [], 0
    for p, f in zip(parts, flat):
        out.append(
            full[:, col : col + f.shape[1]]
            .contiguous()
            .view(p.dtype)
            .view(-1, *p.shape[1:])
        )
        col += f.shape[1]
    return out


def _run(rank, world, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        comm = quick_rs_ag_hip.QuickRsAg(
            dist.group.WORLD, 2048 * world * 3 * HIDDEN * 2
        )
        dev = torch.device("cuda", rank)
        g = torch.Generator(device=dev).manual_seed(1234 + rank)

        def rs():
            comm.reduce_scatter(
                torch.randn((world * 64, 256), generator=g, device=dev).bfloat16()
            )

        for shard in (1, 7, 333, 2048):
            for q_width in (HIDDEN // 2, HIDDEN):  # MXFP4 (fp4x2 bytes) / MXFP8 rows
                parts = (
                    torch.randint(0, 256, (shard, q_width), generator=g, device=dev, dtype=torch.uint8),
                    torch.randint(0, 256, (shard, HIDDEN // 32), generator=g, device=dev, dtype=torch.uint8),
                    torch.rand((shard, TOP_K), generator=g, device=dev),
                    torch.randint(0, 384, (shard, TOP_K), generator=g, device=dev, dtype=torch.int32),
                )  # fmt: skip
                rs()
                new = comm.all_gather_parts(*parts)
                try:
                    comm.all_gather(parts[1].contiguous(), level=quick_rs_ag_hip.RAW)
                except RuntimeError as e:
                    assert "calls must alternate" in str(e), e
                else:
                    raise AssertionError(
                        "an all-gather right after all_gather_parts ran"
                    )
                rs()
                old = _concat_gather(comm, parts)
                torch.cuda.synchronize()
                for name, a, b in zip(("q", "scale", "weights", "ids"), new, old):
                    assert a.shape == b.shape and a.dtype == b.dtype, (
                        name,
                        a.shape,
                        b.shape,
                    )
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                        name,
                        shard,
                        q_width,
                    )
                assert torch.equal(new[0][rank * shard : (rank + 1) * shard], parts[0])
        comm.close()
    finally:
        dist.destroy_process_group()


def _spawn(test_case, world):
    port = _get_open_port()
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_run, args=(r, world, port)) for r in range(world)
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
        test_case.fail(f"world size {world} timed out")
    for rank, process in enumerate(processes):
        test_case.assertEqual(
            process.exitcode, 0, f"world size {world}: rank {rank} failed"
        )


class TestQuickRsAgParts(CustomTestCase):
    def _world(self, world):
        if not quick_rs_ag_hip.supported(world) or torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} gfx94x / gfx95x GPUs")
        _spawn(self, world)

    def test_world_size_2(self):
        self._world(2)

    def test_world_size_4(self):
        self._world(4)

    def test_world_size_8(self):
        self._world(8)


if __name__ == "__main__":
    unittest.main()
