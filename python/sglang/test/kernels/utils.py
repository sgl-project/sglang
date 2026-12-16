import atexit
import os
import sys
from typing import Callable, List, Optional, Sequence

import pytest
import torch
import torch.distributed as dist

from sglang.srt.utils import get_device_module
from sglang.test.kernels.multigpu import multigpu_launch


def local_device_id() -> int:
    """This rank's accelerator index under torchrun, left current for the caller."""
    device_id = int(os.environ.get("LOCAL_RANK", 0))
    get_device_module().set_device(device_id)
    return device_id


def gloo_group() -> dist.ProcessGroup:
    """The world gloo group, initialized on first use and destroyed at exit."""
    if not dist.is_initialized():
        # the first collective must see this rank's device as current, or tensors a
        # case allocates without an explicit device land on device 0
        local_device_id()
        dist.init_process_group(backend="gloo")
        atexit.register(dist.destroy_process_group)
    return dist.group.WORLD


def multigpu_pytest_main(
    name: str,
    file: str,
    num_gpus: Sequence[int],
    *,
    pre_launch_fn: Optional[Callable[[List[int]], None]] = None,
    timeout: Optional[int] = 600,
) -> None:
    """Torchrun-based multi-GPU pytest entry point.

    Drop this at the bottom of a test file::

        multigpu_pytest_main(__name__, __file__, num_gpus=range(2, 9))

    When the file is run with ``python <file>``, it relaunches itself under
    ``torchrun --nproc_per_node=N <file>`` for each N in ``num_gpus``. Inside
    each worker, ``pytest.main([file, ...forwarded_args])`` runs the collected
    tests. Pass ``--num-gpu 2,4`` on the command line to override ``num_gpus``.

    ``pre_launch_fn`` (kw-only) runs once in the outer process before any
    torchrun child starts, receiving the runnable world sizes. Use it for
    parallel JIT precompilation so torchrun children hit a warm disk cache
    instead of compiling kernels on first call.

    ``timeout`` (kw-only, seconds) bounds each per-world-size torchrun
    invocation. The default budget covers the cold-cache first invocation
    (the worker pays the full triton + cutlass JIT compile cost, 60-180s
    observed on H200) plus the nightly full sweep, which runs every size x
    dtype x algo x graph-mode parametrisation rather than the reduced in-CI
    range. A worker that exceeds the budget is killed and the run fails. Pass
    ``None`` to wait indefinitely.
    """

    def inner() -> int:
        # CI's run_unittest_files invokes `python3 <file> -f` (legacy
        # unittest failfast). Translate to pytest's `-x` so it survives.
        pytest_args = ["-x" if a == "-f" else a for a in sys.argv[1:]]
        # Dump all thread stacks (every rank; stderr is not redirected) if a
        # single test exceeds half the harness budget, so a hung collective
        # is attributable from the CI log before the outer timeout kills the
        # process group. Non-fatal: the test keeps running after the dump.
        dump_after = (timeout // 2) if timeout else 300
        return pytest.main(
            [file, "-o", f"faulthandler_timeout={dump_after}"] + pytest_args
        )

    return multigpu_launch(
        name,
        file,
        num_gpus,
        env_key="_IS_TEST_MULTIGPU_SGLANG_JIT_KERNEL",
        inner=inner,
        kind="test",
        pre_launch_fn=pre_launch_fn,
        timeout=timeout,
    )


def cuda_event_us(fn, warmups: int, repeats: int, rounds: int) -> float:
    """Median over ``rounds`` of CUDA-event microseconds per call of ``fn``."""
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / repeats)
    samples.sort()
    return samples[len(samples) // 2]


def _ordered_bits(x: torch.Tensor) -> torch.Tensor:
    """Bit patterns as integers ordered like the floats, so a difference counts ULPs."""
    x = x.detach().contiguous()
    if x.dtype in (torch.bfloat16, torch.float16):
        bits = x.view(torch.int16).to(torch.int32)
        magnitude, negative = bits & 0x7FFF, bits < 0
    elif x.dtype == torch.float32:
        bits = x.view(torch.int32).to(torch.int64)
        magnitude, negative = bits & 0x7FFFFFFF, bits < 0
    else:
        raise TypeError(f"Unsupported dtype for ULP check: {x.dtype}")
    return torch.where(negative, -magnitude, magnitude)


def assert_max_ulp(
    out: torch.Tensor, ref: torch.Tensor, max_ulp: int, atol: float = 0.0
) -> None:
    """Every finite element within ``max_ulp`` ULPs or ``atol``; non-finite ones equal."""
    assert out.shape == ref.shape, f"shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert out.dtype == ref.dtype, f"dtype {out.dtype} != {ref.dtype}"
    out_f32, ref_f32 = out.detach().float(), ref.detach().float()
    finite = torch.isfinite(out_f32) & torch.isfinite(ref_f32)
    same_special = (out_f32 == ref_f32) | (torch.isnan(out_f32) & torch.isnan(ref_f32))
    num_special_mismatch = int((~finite & ~same_special).sum())
    assert num_special_mismatch == 0, f"non-finite mismatches: {num_special_mismatch}"
    if out.numel() == 0:
        return
    ulp_diff = (_ordered_bits(out) - _ordered_bits(ref)).abs()[finite]
    abs_diff = (out_f32 - ref_f32).abs()[finite]
    num_bad = int(((ulp_diff > max_ulp) & (abs_diff > atol)).sum())
    worst_ulp = int(ulp_diff.max()) if ulp_diff.numel() else 0
    assert num_bad == 0, (
        f"exceeded {max_ulp} ULP (atol={atol}): {num_bad}/{ulp_diff.numel()} elements, "
        f"worst={worst_ulp} ULP, max_abs={float(abs_diff.max()):.3e}"
    )
