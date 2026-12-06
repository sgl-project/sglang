"""Row-block reduce-scatter / all-gather built on quick reduce's two-shot phases (ROCm, JIT).

FP on integer-valued bf16 data is exact (the cast scale and the fp16 sums are), so it is checked bitwise
against the torch sum; the quantized levels are checked for error size, for every rank gathering the same
bytes, and for halo rows bitwise equal to the rows their owner reduced. Calls of one kind in a row raise.
"""

import multiprocessing
import socket
import time
import unittest

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.quick_all_reduce import (
    qr_rocm_arch_available,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

# 37 rows of 1920 B: no FP row block is a whole number of tiles (32 KB / W) at any world size,
# and the rows are multiples of the codecs' 128 B scale group, so any halo is aligned.
ROWS_PER_RANK = 37
FP_HIDDEN = 960
QUANT_HIDDEN = 2048
HALO_ROWS = 5
# Relative L2 error of all_gather(reduce_scatter(x)) on randn data;
# W=2 on gfx950 measures 0.008 / 0.030 / 0.122.
QUANT_TOLERANCE = {"INT8": 0.03, "INT6": 0.08, "INT4": 0.3}


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _all_inputs(world_size, shape, seed, integer):
    """Every rank's input, generated on the CPU so each rank can rebuild its peers'."""
    inputs = []
    for r in range(world_size):
        g = torch.Generator().manual_seed(seed * 64 + r)
        if integer:
            x = torch.randint(-64, 65, shape, generator=g)
        else:
            x = torch.randn(shape, generator=g)
        inputs.append(x.bfloat16())
    return inputs


def _gather_cpu(tensor):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, tensor.cpu())
    return out


def _bits(x):
    return x.contiguous().view(torch.int16)


def _expect_raises(fn, needle):
    try:
        fn()
    except (RuntimeError, ValueError) as e:
        assert needle in str(e), f"raised {e!r}, expected a message with {needle!r}"
    else:
        raise AssertionError(f"expected an error containing {needle!r}")


def _check_fp_and_raw(qr, rank, world_size, device):
    from sglang.kernels.ops.communication import quick_rs_ag_hip as m

    s = ROWS_PER_RANK
    inputs = _all_inputs(world_size, (world_size * s, FP_HIDDEN), seed=1, integer=True)
    ref = torch.stack(inputs).float().sum(0).bfloat16().to(device)
    full = inputs[rank].to(device)

    rs = qr.reduce_scatter(full)
    assert torch.equal(_bits(rs), _bits(ref[rank * s : (rank + 1) * s])), "FP RS"
    ag = qr.all_gather(rs)
    assert torch.equal(_bits(ag), _bits(ref)), "FP AG"

    halo = qr.reduce_scatter(full, halo_rows=HALO_ROWS)
    lo = rank * s if rank == 0 else rank * s - HALO_ROWS
    assert torch.equal(_bits(halo), _bits(ref[lo : lo + s + HALO_ROWS])), "FP RS halo"

    # RAW moves bytes of any dtype unchanged, NaN and inf patterns included
    raw = [
        torch.randint(
            0,
            256,
            (s, 48),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(100 + r),
        )
        for r in range(world_size)
    ]
    out = qr.all_gather(raw[rank].to(device), level=m.RAW)
    assert torch.equal(out.cpu(), torch.cat(raw)), "RAW AG"

    _expect_raises(
        lambda: qr.all_gather(raw[rank].to(device), level=m.RAW), "two all-gathers"
    )
    rs = qr.reduce_scatter(full)
    assert torch.equal(_bits(rs), _bits(ref[rank * s : (rank + 1) * s])), (
        "FP RS after a rejected call"
    )
    _expect_raises(lambda: qr.reduce_scatter(full), "two reduce-scatters")

    # segmented: (n, S, H) per rank gathers into (n, W * S, H), segment-major
    seg = [
        torch.randint(
            -(2**15),
            2**15,
            (3, s, 32),
            dtype=torch.int16,
            generator=torch.Generator().manual_seed(200 + r),
        )
        for r in range(world_size)
    ]
    out = qr.all_gather(seg[rank].to(device), level=m.RAW)
    assert torch.equal(out.cpu(), torch.cat(seg, dim=1)), "segmented RAW AG"

    _expect_raises(
        lambda: qr.all_gather(seg[rank].to(device), level=7),
        "unknown quick reduce level",
    )
    # the C++ entry point validates the level too instead of running FP
    flat = seg[rank].to(device).view(-1).view(torch.bfloat16)
    flat_out = torch.empty(
        flat.numel() * world_size, dtype=torch.bfloat16, device=device
    )
    _expect_raises(
        lambda: m._module().all_gather(qr._ptr, flat, flat_out, 7, 1),
        "unknown quick reduce level",
    )
    # a 64 B halo would split the codec's 128 B scale groups differently from the owner's
    narrow = full[:, :32].contiguous()
    _expect_raises(lambda: qr.reduce_scatter(narrow, halo_rows=1), "multiples of 128")


def _check_quantized(level_name, rank, world_size, device):
    from sglang.kernels.ops.communication import quick_rs_ag_hip as m

    s = ROWS_PER_RANK
    inputs = _all_inputs(
        world_size, (world_size * s, QUANT_HIDDEN), seed=2, integer=False
    )
    ref = torch.stack(inputs).float().sum(0).to(device)
    full = inputs[rank].to(device)
    with m.QuickRsAg(
        dist.group.WORLD, full.numel() * 2, level=getattr(m, level_name)
    ) as qr:
        rs = qr.reduce_scatter(full)
        ag = qr.all_gather(rs)
        torch.cuda.synchronize()
        err = ((ag.float() - ref).norm() / ref.norm()).item()
        assert err < QUANT_TOLERANCE[level_name], f"{level_name} relative error {err}"
        assert torch.isfinite(ag).all().item()
        for other in _gather_cpu(ag):
            assert torch.equal(_bits(other), _bits(ag.cpu())), (
                f"{level_name}: ranks gathered different bytes"
            )

        halo = qr.reduce_scatter(full, halo_rows=HALO_ROWS)
        owned = halo[:s] if rank == 0 else halo[HALO_ROWS:]
        assert torch.equal(_bits(owned), _bits(rs)), (
            f"{level_name}: a halo changed the owned rows"
        )
        blocks = _gather_cpu(rs)
        if rank == 0:
            want = blocks[1][:HALO_ROWS]
            got = halo[s:]
        else:
            want = blocks[rank - 1][s - HALO_ROWS :]
            got = halo[:HALO_ROWS]
        assert torch.equal(_bits(got.cpu()), _bits(want)), (
            f"{level_name}: halo rows differ from their owner's"
        )
        qr.all_gather(rs)
        torch.cuda.synchronize()
        dist.barrier()


def _run(rank: int, world_size: int, port: int) -> None:
    from sglang.kernels.ops.communication import quick_rs_ag_hip as m

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # max_bytes is exactly the FP call's tensor: its last tile is partial, so the padded tiles must fit anyway
        with m.QuickRsAg(
            dist.group.WORLD, world_size * ROWS_PER_RANK * FP_HIDDEN * 2, level=m.FP
        ) as qr:
            _check_fp_and_raw(qr, rank, world_size, device)
            torch.cuda.synchronize()
            dist.barrier()
        for level_name in QUANT_TOLERANCE:
            _check_quantized(level_name, rank, world_size, device)
        try:
            m.QuickRsAg(dist.group.WORLD, 1 << 20, level=9)
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown level was accepted")
    finally:
        dist.destroy_process_group()


def _spawn(test_case, world_size):
    port = _get_open_port()
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_run, args=(rank, world_size, port))
        for rank in range(world_size)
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
        test_case.fail(f"quick RS/AG at world size {world_size} timed out")
    for rank, process in enumerate(processes):
        test_case.assertEqual(
            process.exitcode, 0, f"world size {world_size}: rank {rank} failed"
        )


class TestQuickRsAgHip(CustomTestCase):
    def _world(self, world_size):
        if not qr_rocm_arch_available() or torch.cuda.device_count() < world_size:
            self.skipTest(f"needs {world_size} gfx94x / gfx95x GPUs")
        _spawn(self, world_size)

    def test_world_size_2(self):
        self._world(2)

    def test_world_size_4(self):
        self._world(4)

    def test_world_size_8(self):
        self._world(8)


if __name__ == "__main__":
    unittest.main()
