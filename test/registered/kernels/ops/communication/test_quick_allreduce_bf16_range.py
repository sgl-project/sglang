import multiprocessing
import os
import socket
import time
import unittest

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.quick_all_reduce import (
    QuickAllReduce,
    QuickReduceRegime,
    create_quick_allreduce,
    qr_rocm_arch_available,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-c-test-4-gpu-amd")
register_amd_ci(est_time=120, suite="base-c-test-large-8-gpu-amd-mi35x")

_RELATIVE_L2_LIMITS = {
    "FP": 0.05,
    "INT8": 0.15,
    "INT6": 0.20,
    "INT4": 0.35,
}


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _run_bf16_range_test(rank: int, world_size: int, port: int) -> None:
    # Keep the AITER INT4 case independent of the separate TP4 JIT tests.
    os.environ["SGLANG_ROCM_QUICK_ALL_REDUCE_JIT"] = "0"
    os.environ["ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = "1"
    os.environ["AITER_QUICK_REDUCE_CAST_BF16_TO_FP16"] = "1"

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        numel = 1 << 20
        cases = [
            ("low", 2**-8, False),
            ("ordinary", 100.0, False),
            ("sum_above_fp16", 20_000.0, False),
            ("input_above_fp16", 80_000.0, False),
            ("negative_sum_above_fp16", -20_000.0, False),
            ("mixed_input_above_fp16", 1.0, True),
        ]
        for backend_name in ("bundled", "aiter"):
            os.environ["SGLANG_USE_AITER"] = str(int(backend_name == "aiter"))
            for quant_mode in ("FP", "INT8", "INT6", "INT4"):
                os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"] = quant_mode
                os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = (
                    "FP8" if quant_mode == "INT8" else quant_mode
                )
                quick_all_reduce = create_quick_allreduce(
                    group=dist.group.WORLD, device=device
                )
                assert quick_all_reduce is not None
                assert not quick_all_reduce.disabled
                communicator = quick_all_reduce._communicator
                # FP8 requests are served by the bundled INT8 codec.
                uses_bundled = backend_name == "bundled" or quant_mode == "INT8"
                if uses_bundled:
                    assert isinstance(communicator, QuickAllReduce)
                    assert communicator.use_fp16_kernels
                else:
                    assert type(communicator).__module__.startswith("aiter.")
                try:
                    # AITER's optional BF16-to-FP16 cast does not provide the
                    # bundled kernel's overflow handling. Exercise its real
                    # factory/kernel path within FP16 range, while retaining
                    # the full range regression coverage for the bundled
                    # implementation.
                    backend_cases = cases if uses_bundled else cases[:2]
                    for case_name, value, mixed in backend_cases:
                        inp = torch.full(
                            (numel,), value, dtype=torch.bfloat16, device=device
                        )
                        if mixed:
                            inp[::32] = 80_000.0
                        expected = (inp.float() * world_size).to(torch.bfloat16)

                        dist.barrier()
                        out = quick_all_reduce.quick_all_reduce(inp)
                        torch.cuda.synchronize()
                        context = f"{backend_name=} {quant_mode=} {case_name=}"
                        assert torch.isfinite(out).all().item(), (
                            f"{context} produced non-finite output"
                        )
                        assert torch.count_nonzero(out).item() > 0, (
                            f"{context} produced an all-zero output"
                        )
                        if quant_mode == "FP" or case_name in ("low", "ordinary"):
                            relative_l2 = (
                                torch.linalg.vector_norm(out.float() - expected.float())
                                / torch.linalg.vector_norm(expected.float())
                            ).item()
                            relative_l2_limit = _RELATIVE_L2_LIMITS[quant_mode]
                            assert relative_l2 <= relative_l2_limit, (
                                f"{context} relative L2 error {relative_l2:.6f} "
                                f"exceeds {relative_l2_limit:.6f}"
                            )
                        if uses_bundled and (
                            quant_mode == "FP" or case_name in ("low", "ordinary")
                        ):
                            torch.testing.assert_close(
                                out,
                                expected,
                                rtol=0,
                                atol=0,
                                msg=lambda msg: f"{context}\n{msg}",
                            )
                finally:
                    quick_all_reduce.close()
    finally:
        dist.destroy_process_group()


_INT8 = QuickReduceRegime.INT8.value
_INT6 = QuickReduceRegime.INT6.value
_INT4 = QuickReduceRegime.INT4.value


def _open_comms(rank: int, world_size: int) -> tuple[int, int]:
    import sgl_kernel.allreduce as aot

    from sglang.kernels.ops.communication import quick_all_reduce_hip as jit

    def open_comm(init, get_handle, open_handles):
        handle = init(rank, world_size, 128 << 20)
        handles = [None] * world_size
        dist.all_gather_object(handles, get_handle(handle))
        open_handles(handle, handles)
        return handle

    # sgl_kernel.allreduce takes (world_size, rank), the JIT module the reverse.
    aot_comm = open_comm(
        lambda r, w, m: aot.init_custom_qr(w, r, m),
        aot.qr_get_handle,
        aot.qr_open_handles,
    )
    jit_comm = open_comm(jit.init_custom_qr, jit.qr_get_handle, jit.qr_open_handles)
    return aot_comm, jit_comm


def _run_jit_bitwise_test(rank: int, world_size: int, port: int) -> None:
    import sgl_kernel.allreduce as aot

    from sglang.kernels.ops.communication import quick_all_reduce_hip as jit

    os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"] = "INT4"
    os.environ["ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = "1"
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        aot_comm, jit_comm = _open_comms(rank, world_size)
        generator = torch.Generator(device=device).manual_seed(rank)
        # (requested level, level it runs): asked for INT4, the JIT build runs INT8 below 64 MiB;
        # at 32 KB a tile, the last three have more tiles than blocks (grid-stride loop)
        for numel, level, runs in (
            (171 * 6144, _INT4, _INT8),  # a partial last tile
            (384 * 6144, _INT4, _INT8),
            (4096 * 6144, _INT4, _INT8),
            (6144 * 6144, _INT4, _INT4),
            (6144 * 6144, _INT8, _INT8),
        ):
            inp = torch.randn(numel, device=device, generator=generator).bfloat16()
            inp[::4099] *= 64
            # past fp16's range, where the bf16 -> fp16 cast must saturate as sgl-kernel's does
            inp[1::65537] = 80000.0
            expected, out = torch.empty_like(inp), torch.empty_like(inp)
            for _ in range(2):
                aot.qr_all_reduce(aot_comm, inp, expected, runs, True)
                jit.qr_all_reduce(jit_comm, inp, out, level, True)
            torch.cuda.synchronize()
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
                f"{numel=} {level=}: JIT quick all-reduce differs from sgl-kernel's"
            )
        try:
            jit.qr_all_reduce(jit_comm, inp, out, _INT6, True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("the INT4 / INT8 JIT build ran INT6")
        # a caller asks qr_supports() first, so a float16 model keeps another all-reduce
        assert jit.qr_supports(jit_comm, torch.bfloat16)
        assert not jit.qr_supports(jit_comm, torch.float16)
        try:
            jit.qr_all_reduce(jit_comm, inp.half(), out.half(), _INT8, True)
        except ValueError:
            pass
        else:
            raise AssertionError("the bf16-only JIT build took float16")
        jit.qr_destroy(jit_comm)
        aot.qr_destroy(aot_comm)

        # with the INT8 threshold at 0, an INT4 request runs INT4 at decode sizes too
        os.environ["SGLANG_ROCM_QUICK_REDUCE_INT8_BELOW_MB"] = "0"
        aot_comm, jit_comm = _open_comms(rank, world_size)
        inp = torch.randn(384 * 6144, device=device, generator=generator).bfloat16()
        expected, out = torch.empty_like(inp), torch.empty_like(inp)
        aot.qr_all_reduce(aot_comm, inp, expected, _INT4, True)
        jit.qr_all_reduce(jit_comm, inp, out, _INT4, True)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
            "with SGLANG_ROCM_QUICK_REDUCE_INT8_BELOW_MB=0 the JIT build did not run INT4"
        )
        jit.qr_destroy(jit_comm)
        aot.qr_destroy(aot_comm)
    finally:
        dist.destroy_process_group()


def _run_jit_fallback_test(rank: int, world_size: int, port: int) -> None:
    import sgl_kernel.allreduce as aot

    from sglang.kernels.ops.communication import quick_all_reduce_hip as jit

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        generator = torch.Generator(device=device).manual_seed(rank)
        inp = torch.randn(384 * 6144, device=device, generator=generator).bfloat16()
        # (level, cast) the JIT build does not serve: INT6, INT4 at TP2, no cast at TP4
        cases = [("INT6", "1", _INT6, True)]
        if world_size == 4:
            cases.append(("INT8", "0", _INT8, False))
        else:
            cases.append(("INT4", "1", _INT4, True))
        for level_name, cast, level, cast_bf2half in cases:
            os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"] = level_name
            os.environ["ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = cast
            aot_comm, jit_comm = _open_comms(rank, world_size)
            expected, out = torch.empty_like(inp), torch.empty_like(inp)
            aot.qr_all_reduce(aot_comm, inp, expected, level, cast_bf2half)
            jit.qr_all_reduce(jit_comm, inp, out, level, cast_bf2half)
            torch.cuda.synchronize()
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16)), (
                f"{world_size=} {level_name=} {cast=}: the fallback is not sgl-kernel's"
            )
            assert jit.qr_supports(jit_comm, torch.float16), (
                "sgl-kernel reduces float16"
            )
            jit.qr_destroy(jit_comm)
            aot.qr_destroy(aot_comm)
    finally:
        dist.destroy_process_group()


def _spawn(test_case, target, world_size, name):
    port = _get_open_port()
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=target, args=(rank, world_size, port))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + 300
    for process in processes:
        process.join(max(0, deadline - time.monotonic()))
    if any(process.is_alive() for process in processes):
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        test_case.fail(f"{name} timed out")
    for rank, process in enumerate(processes):
        test_case.assertEqual(process.exitcode, 0, f"{name} failed on rank {rank}")


class TestQuickAllReduceBf16Range(CustomTestCase):
    @unittest.skipUnless(
        qr_rocm_arch_available() and torch.cuda.device_count() >= 2,
        "QuickReduce range test requires at least two supported ROCm GPUs",
    )
    def test_bf16_range(self):
        for world_size in (2, 4, 8):
            if world_size > torch.cuda.device_count():
                continue
            with self.subTest(world_size=world_size):
                _spawn(
                    self,
                    _run_bf16_range_test,
                    world_size,
                    f"QuickReduce bf16 range test (TP{world_size})",
                )

    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= 4,
        "the JIT quick all-reduce is built and validated on four or more gfx950 GPUs",
    )
    def test_jit_matches_sgl_kernel(self):
        """On bf16 cast to fp16 the JIT build must reduce bit-identically to sgl-kernel's at
        the level it runs (INT8 below 64 MiB when asked for INT4) and refuse float16 input or any
        level but INT4 and INT8."""
        _spawn(self, _run_jit_bitwise_test, 4, "QuickReduce JIT bitwise test")

    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= 4,
        "the JIT quick all-reduce is built and validated on four or more gfx950 GPUs",
    )
    def test_jit_falls_back_to_sgl_kernel(self):
        """The JIT module stands in for every group's quick all-reduce, so a group it does not
        serve (TP2, INT6, no bf16 -> fp16 cast) must run sgl-kernel's instead of raising."""
        for world_size in (2, 4):
            _spawn(
                self,
                _run_jit_fallback_test,
                world_size,
                f"QuickReduce JIT fallback test (TP{world_size})",
            )


if __name__ == "__main__":
    unittest.main()
