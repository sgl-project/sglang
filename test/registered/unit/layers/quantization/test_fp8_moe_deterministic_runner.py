"""On ROCm, --enable-deterministic-inference runs block-FP8 experts through the Triton
MoE runner instead of AITER, with weights laid out for Triton. Per-tensor FP8 (also
BF16 weights quantized at load), MXFP4 and MXFP8 experts, INT4 weights and an explicit
runner keep AITER, normal mode is unchanged, and a non-standard token dispatcher,
which has no Triton adapter, or a shard off the w13 scale grid is refused at startup."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _method(block_quant=True, is_fp4_expert=False, use_mxfp8=False):
    method = Fp8MoEMethod.__new__(Fp8MoEMethod)
    method.block_quant = block_quant
    method.is_fp4_expert = is_fp4_expert
    method.use_mxfp8 = use_mxfp8
    return method


def _exec(deterministic):
    return SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )


def _backend(auto=True, none=True, value="none"):
    return SimpleNamespace(is_auto=lambda: auto, is_none=lambda: none, value=value)


class TestDeterministicFp8MoeRunner(CustomTestCase):
    def _on_triton(self, method, det=True, int4=False, runner_auto=True, a2a=None):
        with (
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=_exec(det)),
            mock.patch.object(fp8_module, "_is_hip", True),
            mock.patch.object(fp8_module, "_use_aiter", True),
            mock.patch.object(fp8_module, "_use_hip_int4", int4),
            mock.patch.object(
                fp8_module,
                "get_moe_runner_backend",
                return_value=_backend(auto=runner_auto),
            ),
            mock.patch.object(
                fp8_module, "get_moe_a2a_backend", return_value=a2a or _backend()
            ),
        ):
            return method._deterministic_fp8_experts_on_triton()

    def test_block_fp8_experts_on_triton_only_in_deterministic_mode(self):
        self.assertTrue(self._on_triton(_method()))
        self.assertFalse(self._on_triton(_method(), det=False))

    def test_other_experts_and_explicit_runner_keep_aiter(self):
        # Per-tensor FP8 (BF16 weights quantized at load) is shuffled for AITER.
        self.assertFalse(self._on_triton(_method(block_quant=False)))
        self.assertFalse(self._on_triton(_method(is_fp4_expert=True)))
        self.assertFalse(self._on_triton(_method(use_mxfp8=True)))
        self.assertFalse(self._on_triton(_method(), int4=True))
        self.assertFalse(self._on_triton(_method(), runner_auto=False))

    def test_triton_experts_are_unpadded_and_off_grid_shards_refused(self):
        def layout(w13, w2, width, det):
            method = _method()
            method.weight_block_size, method.w2_weight_block_size = w13, w2
            with (
                mock.patch.object(
                    Fp8MoEMethod,
                    "_deterministic_fp8_experts_on_triton",
                    return_value=det,
                ),
                mock.patch.object(fp8_module, "_use_aiter", True),
            ):
                return method._lays_out_experts_for_aiter(width)

        # Refined TP>1 scales, and a partial K block in w2 only: Triton, unpadded.
        self.assertFalse(layout([64, 128], [128, 64], 192, True))
        self.assertFalse(layout([64, 128], None, 192, True))
        self.assertFalse(layout([128, 128], None, 768, True))
        # Normal mode keeps the AITER layout.
        self.assertTrue(layout([64, 128], [128, 64], 192, False))
        # Off the w13 grid (TP1, unrefined 128 x 128 scales): refused.
        with self.assertRaisesRegex(ValueError, "multiple of the weight scale block"):
            layout([128, 128], None, 192, True)

    def test_non_standard_dispatcher_is_refused(self):
        mori = _backend(none=False, value="mori")
        with self.assertRaisesRegex(ValueError, "moe-a2a-backend is mori"):
            self._on_triton(_method(), a2a=mori)
        # Normal mode keeps AITER with that dispatcher.
        self.assertFalse(self._on_triton(_method(), det=False, a2a=mori))


if __name__ == "__main__":
    unittest.main()
