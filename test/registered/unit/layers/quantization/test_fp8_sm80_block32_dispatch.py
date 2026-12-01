"""--fp8-gemm-backend triton_sm80: dispatch and weight processing, on CPU.

The backend serves [32, 32] block-FP8 weights with UE8M0 scales on GPUs without FP8,
in place of the FP8 Marlin default, and refuses anything else. Auto keeps Marlin.
The kernels themselves are tested in test_fp8_block32_sm80.py.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization import fp8, fp8_utils  # noqa: E402
from sglang.srt.layers.quantization.fp8 import Fp8Config  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend  # noqa: E402


def _config(block=(32, 32), scale_fmt="ue8m0"):
    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=list(block),
        scale_fmt=scale_fmt,
    )


class _Sm80Case(CustomTestCase):
    """A CUDA SM80 device without FP8, with the given --fp8-gemm-backend."""

    def _patches(self, backend: str, sm80: bool = True) -> ExitStack:
        platform = SimpleNamespace(
            is_blackwell=False,
            is_sm90=False,
            is_sm100=False,
            is_sm110=False,
            is_sm120=False,
        )
        stack = ExitStack()
        for module in (fp8_utils, fp8):
            stack.enter_context(mock.patch.object(module, "_is_cuda", True))
            stack.enter_context(
                mock.patch.object(module, "can_auto_enable_marlin_fp8", lambda: sm80)
            )
        stack.enter_context(
            mock.patch.object(fp8_utils, "get_platform", return_value=platform)
        )
        stack.enter_context(
            mock.patch.object(fp8, "get_platform", return_value=platform)
        )
        stack.enter_context(
            mock.patch.object(fp8_utils.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False)
        )
        stack.enter_context(
            mock.patch.object(fp8, "cutlass_fp8_supported", return_value=False)
        )
        stack.enter_context(
            mock.patch.object(
                fp8_utils,
                "FP8_GEMM_RUNNER_BACKEND",
                Fp8GemmRunnerBackend(backend),
            )
        )
        return stack


class TestDispatch(_Sm80Case):
    def _dispatch(self, backend, block=(32, 32), ue8m0=True, sm80=True):
        with self._patches(backend, sm80):
            return fp8_utils.dispatch_w8a8_block_fp8_linear(
                weight_block_size=None if block is None else list(block),
                act_scale_ue8m0=ue8m0,
            )

    def test_block32_ue8m0_takes_the_backend(self):
        self.assertIs(self._dispatch("triton_sm80"), fp8_utils.sm80_block32_fp8_linear)

    def test_other_layouts_are_refused(self):
        for block, ue8m0, sm80 in (
            ((128, 128), True, True),
            ((32, 32), False, True),  # float32 scales
            ((32, 32), True, False),  # a GPU with FP8
        ):
            with self.assertRaisesRegex(ValueError, "triton_sm80"):
                self._dispatch("triton_sm80", block, ue8m0, sm80)

    def test_per_tensor_layers_are_not_refused(self):
        # They ask for a block GEMM at construction but never run it.
        self.assertIs(
            self._dispatch("triton_sm80", block=None),
            fp8_utils.triton_w8a8_block_fp8_linear,
        )

    def test_auto_does_not_take_the_backend(self):
        self.assertIsNot(self._dispatch("auto"), fp8_utils.sm80_block32_fp8_linear)

    def test_use_for_config(self):
        with self._patches("triton_sm80"):
            self.assertTrue(fp8_utils.use_sm80_block32_fp8_linear(_config()))
            self.assertFalse(
                fp8_utils.use_sm80_block32_fp8_linear(_config(block=(128, 128)))
            )
            self.assertFalse(
                fp8_utils.use_sm80_block32_fp8_linear(_config(scale_fmt=None))
            )
            self.assertFalse(fp8_utils.use_sm80_block32_fp8_linear(None))
        with self._patches("auto"):
            self.assertFalse(fp8_utils.use_sm80_block32_fp8_linear(_config()))
        with self._patches("triton_sm80", sm80=False):
            self.assertFalse(fp8_utils.use_sm80_block32_fp8_linear(_config()))


class TestLinearMethod(_Sm80Case):
    def test_backend_replaces_marlin(self):
        with self._patches("triton_sm80"):
            method = fp8.Fp8LinearMethod(_config())
        self.assertFalse(method.use_marlin)
        self.assertIs(method.w8a8_block_fp8_linear, fp8_utils.sm80_block32_fp8_linear)

    def test_auto_keeps_marlin(self):
        with self._patches("auto"):
            method = fp8.Fp8LinearMethod(_config())
        self.assertTrue(method.use_marlin)

    def _process(self, scale):
        layer = torch.nn.Module()
        n, k = scale.shape[0] * 32, scale.shape[1] * 32
        layer.weight = torch.nn.Parameter(
            torch.zeros(n, k, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
        layer.orig_dtype = torch.bfloat16
        with (
            self._patches("triton_sm80"),
            mock.patch.object(fp8, "_is_cpu", False),
            mock.patch.object(fp8, "_is_fp8_fnuz", False),
        ):
            method = fp8.Fp8LinearMethod(_config())
            method.process_weights_after_loading(layer)
        return layer

    def test_packed_decode_is_checked_at_load(self):
        small = torch.tensor([[2.0**-10, 2.0**7], [1.0, 2.0**-127]])
        self.assertTrue(self._process(small).weight_scale_inv.packed_decode)
        large = torch.tensor([[2.0**-10, 2.0**8], [1.0, 1.0]])
        self.assertFalse(self._process(large).weight_scale_inv.packed_decode)

    def test_non_power_of_two_scales_are_refused(self):
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            self._process(torch.tensor([[0.75, 1.0]]))


class TestLinear(CustomTestCase):
    def test_wrapper(self):
        x = torch.randn(2, 3, 64).bfloat16()
        weight = torch.zeros(96, 64, dtype=torch.float8_e4m3fn)
        scale = torch.nn.Parameter(torch.ones(3, 2), requires_grad=False)
        scale.packed_decode = True
        bias = torch.ones(96, dtype=torch.bfloat16)
        out = torch.full((6, 96), 2.0, dtype=torch.bfloat16)
        with mock.patch.object(
            fp8_utils, "fp8_block32_linear", return_value=out
        ) as linear:
            y = fp8_utils.sm80_block32_fp8_linear(
                x, weight, [32, 32], scale, None, bias
            )
        args, kwargs = linear.call_args
        self.assertEqual(tuple(args[0].shape), (6, 64))
        self.assertIs(args[1], weight)
        self.assertIs(args[2], scale)
        self.assertEqual(kwargs, {"packed": True})
        self.assertEqual(tuple(y.shape), (2, 3, 96))
        self.assertTrue(torch.equal(y, torch.full_like(y, 3.0)))

    def test_prequantized_input_is_refused(self):
        x = torch.zeros(2, 64, dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "pre-quantized"):
            fp8_utils.sm80_block32_fp8_linear(
                x, x, [32, 32], torch.ones(1, 2), torch.ones(2, 2)
            )


if __name__ == "__main__":
    unittest.main()
