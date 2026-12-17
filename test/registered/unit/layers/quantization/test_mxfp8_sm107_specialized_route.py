"""Which calls of the dense MXFP8 linear ask FlashInfer for `backend="specialized"`
on SM107; the kernel itself needs a Rubin GPU."""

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

from sglang.srt.layers.quantization import batch_invariant_quant as bi  # noqa: E402
from sglang.srt.layers.quantization import fp8_utils  # noqa: E402
from sglang.srt.runtime_context import override_platform  # noqa: E402

LISTED_MNK = min(fp8_utils._SM107_SPECIALIZED_MXFP8_MNK)


def _fake_flashinfer(refusal, tuning=False):
    """`flashinfer.gemm.mxfp8_smallm_sm107` with a probe that answers `refusal`."""
    probe = types.ModuleType("flashinfer.gemm.mxfp8_smallm_sm107")
    probe.specialized_mm_mxfp8_eligible = mock.Mock(return_value=refusal)
    autotuner = types.ModuleType("flashinfer.autotuner")
    autotuner.autotune = mock.MagicMock()
    autotuner.AutoTuner = mock.Mock()
    autotuner.AutoTuner.get.return_value.is_tuning_mode = tuning
    return {
        "flashinfer": types.ModuleType("flashinfer"),
        "flashinfer.autotuner": autotuner,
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
        deterministic=False,
        pin_tactic=False,
        tuning=False,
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
            mock.patch.dict(sys.modules, _fake_flashinfer(refusal, tuning)),
            mock.patch.object(
                bi, "batch_invariant_or_deterministic", return_value=deterministic
            ),
            # The opt-out of FlashInfer's batch-invariant kernels: CuTe-DSL with a
            # pinned tactic is then the deterministic path.
            mock.patch.object(bi, "flashinfer_bi_quant_device_ok", return_value=False),
            override_platform(device_sm=device_sm),
        ):
            fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                x, weight, scale, backend=backend, pin_tactic=pin_tactic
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

    def test_deterministic_mode_keeps_cute_dsl(self):
        """With FlashInfer's batch-invariant kernels opted out, the deterministic
        mode must not switch kernels by M."""
        self.assertEqual(self._backend(deterministic=True), "cute-dsl")

    def test_pinned_tactic_keeps_cute_dsl(self):
        """A pinned tactic must not switch kernels by M, also outside the
        deterministic mode."""
        self.assertEqual(self._backend(pin_tactic=True), "cute-dsl")

    def test_autotune_call_keeps_cute_dsl(self):
        """A routed FlashInfer autotune call would leave CuTe-DSL untuned for the
        unrouted M of the same (N, K)."""
        self.assertEqual(self._backend(tuning=True), "cute-dsl")

    def test_unloaded_kernel_keeps_cute_dsl(self):
        self.assertEqual(self._backend(loaded=False), "cute-dsl")

    def test_flashinfer_refusal_keeps_cute_dsl(self):
        """FlashInfer's kill switch is read by its probe at call time."""
        self.assertEqual(self._backend(refusal="kill_switch"), "cute-dsl")

    def _load(self, pdl, kernel_module=True, gemm_error=None):
        """(loaded, probe GEMM) for a FlashInfer with the PDL launch on or off
        (`pdl`), without it (`pdl=None`), or without the kernel module."""
        modules = _fake_flashinfer(None)
        probe = modules["flashinfer.gemm.mxfp8_smallm_sm107"]
        if pdl is not None:
            probe.pdl_launch_enabled = lambda: pdl
        if not kernel_module:
            # Makes the import of the kernel module raise ImportError.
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
        loaded, gemm = self._load(pdl=None, kernel_module=False)
        self.assertFalse(loaded)
        gemm.assert_not_called()

    def test_flashinfer_without_pdl_launch_is_not_loaded(self):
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

    def test_unexpected_flashinfer_error_is_not_loaded(self):
        """A failed kernel load must not stop the server from starting."""
        loaded, gemm = self._load(
            pdl=True, gemm_error=RuntimeError("kernel symbol not found")
        )
        self.assertFalse(loaded)
        gemm.assert_called_once()

    def test_flashinfer_probe_error_is_not_loaded(self):
        def broken_probe():
            raise RuntimeError("no CUDA runtime")

        modules = _fake_flashinfer(None)
        modules["flashinfer.gemm.mxfp8_smallm_sm107"].pdl_launch_enabled = broken_probe
        with (
            mock.patch.dict(sys.modules, modules),
            override_platform(device_sm=107),
        ):
            self.assertFalse(fp8_utils.load_sm107_specialized_mxfp8.__wrapped__())

    def test_shapes_are_on_flashinfer_allowlist(self):
        """A row FlashInfer's probe rejects is never routed, so a row listed here
        but not on FlashInfer's packaged list would be dead."""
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
