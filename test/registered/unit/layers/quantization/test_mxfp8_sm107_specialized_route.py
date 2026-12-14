"""CPU coverage for the SM107 small-M route of the dense MXFP8 linear.

The kernel needs a Rubin GPU, so CI has no lane that executes it. What is
checkable on CPU is *which* calls of `flashinfer_mxfp8_blockscaled_linear` ask
FlashInfer for `backend="specialized"`.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import json  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
from importlib import resources  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization import fp8_utils  # noqa: E402
from sglang.srt.runtime_context import override_platform  # noqa: E402

LISTED_MNK = min(fp8_utils._SM107_SPECIALIZED_MXFP8_MNK)


def _fake_flashinfer(refusal):
    """`flashinfer.gemm.mxfp8_smallm_sm107` with a probe that answers `refusal`."""
    probe = types.ModuleType("flashinfer.gemm.mxfp8_smallm_sm107")
    probe.specialized_mm_mxfp8_eligible = mock.Mock(return_value=refusal)
    return {
        "flashinfer": types.ModuleType("flashinfer"),
        "flashinfer.gemm": types.ModuleType("flashinfer.gemm"),
        "flashinfer.gemm.mxfp8_smallm_sm107": probe,
    }


class TestSm107SpecializedMxfp8Route(CustomTestCase):
    def _backend(
        self,
        mnk=LISTED_MNK,
        backend="cute-dsl",
        loaded=True,
        refusal=None,
        device_sm=107,
    ):
        """The backend the linear hands to FlashInfer's mm_mxfp8 for one call."""
        m, n, k = mnk
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        scale = torch.zeros((128,), dtype=torch.uint8)
        gemm = mock.Mock(return_value=torch.zeros((m, n), dtype=torch.bfloat16))
        quantize = mock.Mock(
            return_value=(torch.zeros((m, k), dtype=torch.float8_e4m3fn), scale)
        )
        with (
            mock.patch.object(fp8_utils, "flashinfer_mm_mxfp8", gemm, create=True),
            mock.patch.object(
                fp8_utils, "flashinfer_mxfp8_quantize", quantize, create=True
            ),
            mock.patch.object(
                fp8_utils, "load_sm107_specialized_mxfp8", return_value=loaded
            ),
            mock.patch.dict(sys.modules, _fake_flashinfer(refusal)),
            override_platform(device_sm=device_sm),
        ):
            fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                x, weight, scale, backend=backend
            )
        return gemm.call_args.kwargs["backend"]

    def test_listed_shape_switches(self):
        self.assertEqual(self._backend(), "specialized")

    def test_unlisted_shape_keeps_cute_dsl(self):
        _, n, k = LISTED_MNK
        self.assertNotIn((3, n, k), fp8_utils._SM107_SPECIALIZED_MXFP8_MNK)
        self.assertEqual(self._backend(mnk=(3, n, k)), "cute-dsl")

    def test_other_backends_are_not_switched(self):
        self.assertEqual(self._backend(backend="cutlass"), "cutlass")

    def test_unloaded_kernel_keeps_cute_dsl(self):
        """FlashInfer raises on a "specialized" call it cannot serve, so a kernel
        that was not loaded (other GPU, kill switch at load, failed build) must
        leave the call on CuTe-DSL."""
        self.assertEqual(self._backend(loaded=False), "cute-dsl")

    def test_flashinfer_refusal_keeps_cute_dsl(self):
        """FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 is read by FlashInfer's probe
        at call time; a refusal there must not become an explicit call."""
        self.assertEqual(self._backend(refusal="kill_switch"), "cute-dsl")

    def _load(self, pdl, kernel_module=True, gemm_error=None):
        """`load_sm107_specialized_mxfp8` against a FlashInfer whose kernel
        launches with PDL (`pdl=True`), has PDL turned off (`pdl=False`), is a
        release without the PDL launch (`pdl=None`), or (`kernel_module=False`)
        has no such kernel; returns (result, probe GEMM)."""
        modules = _fake_flashinfer(None)
        probe = modules["flashinfer.gemm.mxfp8_smallm_sm107"]
        if pdl is not None:
            probe.pdl_launch_enabled = lambda: pdl
        if kernel_module:
            modules["flashinfer.gemm"].mxfp8_smallm_sm107 = probe
        else:
            # `from flashinfer.gemm import mxfp8_smallm_sm107` raises ImportError.
            modules["flashinfer.gemm.mxfp8_smallm_sm107"] = None
        gemm = mock.Mock(side_effect=gemm_error)
        with (
            mock.patch.object(fp8_utils, "_raw_flashinfer_mm_mxfp8", gemm, create=True),
            mock.patch.object(torch, "zeros", mock.Mock()),
            mock.patch.object(torch, "full", mock.Mock()),
            mock.patch.dict(sys.modules, modules),
            override_platform(device_sm=107),
        ):
            loaded = fp8_utils.load_sm107_specialized_mxfp8.__wrapped__()
        return loaded, gemm

    def test_flashinfer_without_the_kernel_is_not_loaded(self):
        """Older FlashInfer releases have no such module; the import must not
        escape and the CuTe-DSL path stays as it is."""
        loaded, gemm = self._load(pdl=None, kernel_module=False)
        self.assertFalse(loaded)
        gemm.assert_not_called()

    def test_flashinfer_without_pdl_launch_is_not_loaded(self):
        """Launched plain, the kernel stalls the decode graph's PDL chain and
        replays slower than CuTe-DSL, so a FlashInfer release whose kernel has
        no PDL launch must not be routed to; the kernel is not even built."""
        loaded, gemm = self._load(pdl=None)
        self.assertFalse(loaded)
        gemm.assert_not_called()

    def test_flashinfer_with_pdl_launch_turned_off_is_not_loaded(self):
        loaded, gemm = self._load(pdl=False)
        self.assertFalse(loaded)
        gemm.assert_not_called()

    def test_flashinfer_with_pdl_launch_is_loaded(self):
        loaded, gemm = self._load(pdl=True)
        self.assertTrue(loaded)
        self.assertEqual(gemm.call_args.kwargs["backend"], "specialized")

    def test_failed_kernel_load_is_not_loaded(self):
        loaded, _ = self._load(pdl=True, gemm_error=NotImplementedError("kill_switch"))
        self.assertFalse(loaded)

    def test_unexpected_flashinfer_errors_are_not_loaded(self):
        """The route is optional: whatever an older or differently built
        FlashInfer raises while the kernel is loaded (unknown backend, missing
        kernel symbol, failed build) must not escape into server start."""
        for error in (
            RuntimeError("kernel symbol not found"),
            AttributeError("run_pdl"),
            ValueError("unknown backend"),
            TypeError("unexpected keyword"),
            ImportError("tvm_ffi"),
            OSError("cannot load shared object"),
        ):
            with self.subTest(error=error):
                loaded, gemm = self._load(pdl=True, gemm_error=error)
                self.assertFalse(loaded)
                gemm.assert_called_once()

    def test_flashinfer_probe_error_is_not_loaded(self):
        def broken_probe():
            raise RuntimeError("no CUDA runtime")

        modules = _fake_flashinfer(None)
        probe = modules["flashinfer.gemm.mxfp8_smallm_sm107"]
        probe.pdl_launch_enabled = broken_probe
        modules["flashinfer.gemm"].mxfp8_smallm_sm107 = probe
        with (
            mock.patch.dict(sys.modules, modules),
            override_platform(device_sm=107),
        ):
            self.assertFalse(fp8_utils.load_sm107_specialized_mxfp8.__wrapped__())

    def test_flashinfer_kernel_module_without_call_probe_is_not_loaded(self):
        modules = _fake_flashinfer(None)
        probe = types.ModuleType("flashinfer.gemm.mxfp8_smallm_sm107")
        probe.pdl_launch_enabled = lambda: True
        modules["flashinfer.gemm.mxfp8_smallm_sm107"] = probe
        modules["flashinfer.gemm"].mxfp8_smallm_sm107 = probe
        gemm = mock.Mock()
        with (
            mock.patch.object(fp8_utils, "_raw_flashinfer_mm_mxfp8", gemm, create=True),
            mock.patch.dict(sys.modules, modules),
            override_platform(device_sm=107),
        ):
            self.assertFalse(fp8_utils.load_sm107_specialized_mxfp8.__wrapped__())
        gemm.assert_not_called()

    def test_shapes_are_on_flashinfer_allowlist(self):
        """FlashInfer raises on an explicit "specialized" call off its packaged
        allowlist, so every shape routed here has to be on it."""
        try:
            payload = json.loads(
                resources.files("flashinfer")
                .joinpath("mm_mxfp8_specialized_sm107_workloads.json")
                .read_text()
            )
        except (ImportError, OSError) as e:
            self.skipTest(f"FlashInfer allowlist is not readable: {e}")
        listed = {tuple(shape) for shape in payload["shapes_mnk"]}
        self.assertLessEqual(fp8_utils._SM107_SPECIALIZED_MXFP8_MNK, listed)


if __name__ == "__main__":
    unittest.main()
