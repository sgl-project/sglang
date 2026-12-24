"""Block-FP8 linear dispatch on ROCm under deterministic inference.

Auto runs 128-wide block-FP8 linears through the Triton GEMM instead of AITER,
whose kernel and split-K choice follow the token count; an explicit AITER
backend is refused. Normal mode keeps AITER.
"""

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

from sglang.srt.layers.quantization import fp8_utils  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend  # noqa: E402


class TestDeterministicRocmBlockFp8Dispatch(CustomTestCase):
    def _dispatch(
        self, backend: str, deterministic: bool, weight_block_size=(128, 128)
    ):
        platform = SimpleNamespace(
            is_blackwell=False, is_sm90=False, is_sm100=False, is_sm120=False
        )
        aiter_linear = object()
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(fp8_utils, "_use_aiter_ck", True))
            stack.enter_context(
                mock.patch.object(
                    fp8_utils, "aiter_w8a8_block_fp8_linear", aiter_linear, create=True
                )
            )
            stack.enter_context(
                mock.patch.object(
                    fp8_utils.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False
                )
            )
            stack.enter_context(
                mock.patch.object(fp8_utils, "get_platform", return_value=platform)
            )
            stack.enter_context(
                mock.patch.object(
                    fp8_utils,
                    "_deterministic_inference_enabled",
                    return_value=deterministic,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    fp8_utils,
                    "get_fp8_gemm_runner_backend",
                    return_value=Fp8GemmRunnerBackend(backend),
                )
            )
            linear = fp8_utils.dispatch_w8a8_block_fp8_linear(
                weight_block_size=None
                if weight_block_size is None
                else list(weight_block_size)
            )
        return linear, aiter_linear

    def test_auto_takes_triton_in_deterministic_mode(self):
        linear, _ = self._dispatch("auto", deterministic=True)
        self.assertIs(linear, fp8_utils.triton_w8a8_block_fp8_linear)

    def test_auto_keeps_aiter_in_normal_mode(self):
        linear, aiter_linear = self._dispatch("auto", deterministic=False)
        self.assertIs(linear, aiter_linear)

    def test_explicit_aiter_is_refused_in_deterministic_mode(self):
        with self.assertRaisesRegex(ValueError, "fp8-gemm-backend aiter"):
            self._dispatch("aiter", deterministic=True)

    def test_explicit_aiter_is_kept_for_per_tensor_layers(self):
        # Per-tensor FP8 layers ask for a block GEMM at construction but never run it.
        linear, aiter_linear = self._dispatch(
            "aiter", deterministic=True, weight_block_size=None
        )
        self.assertIs(linear, aiter_linear)

    def test_no_published_exec_config_reads_as_normal_mode(self):
        # Standalone layers (diffusion) are built without a published exec config.
        unpublished = SimpleNamespace(is_config_namespace_published=lambda name: False)
        with mock.patch.object(fp8_utils, "get_context", return_value=unpublished):
            self.assertFalse(fp8_utils._deterministic_inference_enabled())

    def test_compressed_tensors_block_fp8_refuses_explicit_aiter(self):
        # The scheme dispatches without a block size, then runs the block GEMM.
        from compressed_tensors.quantization import QuantizationArgs

        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w8a8_fp8 as scheme_mod,
        )

        args = QuantizationArgs(
            num_bits=8, type="float", strategy="block", block_structure=[128, 128]
        )
        with (
            mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=Fp8GemmRunnerBackend("aiter"),
            ),
            mock.patch.object(
                fp8_utils, "_deterministic_inference_enabled", return_value=True
            ),
            self.assertRaisesRegex(ValueError, "fp8-gemm-backend aiter"),
        ):
            scheme_mod.CompressedTensorsW8A8Fp8(args, is_static_input_scheme=False)

    def test_explicit_aiter_is_kept_in_normal_mode(self):
        linear, aiter_linear = self._dispatch("aiter", deterministic=False)
        self.assertIs(linear, aiter_linear)


if __name__ == "__main__":
    unittest.main()
