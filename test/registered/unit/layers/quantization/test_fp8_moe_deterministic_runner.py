"""Deterministic inference on gfx950 runs block-FP8 MoE experts through the Triton runner
instead of AITER, laid out for Triton. Per-tensor FP8 (also BF16 weights quantized at
load), MXFP4 and MXFP8 experts, INT4 weights, an explicit runner, other platforms
(CUDA, gfx1250) and normal mode are unchanged. One startup check refuses a
non-standard token dispatcher, which has no Triton adapter, and a shard off the w13
scale grid."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _backend(auto=True, none=True, value="none"):
    return SimpleNamespace(is_auto=lambda: auto, is_none=lambda: none, value=value)


class TestRocmDeterministicFp8MoeRunner(CustomTestCase):
    def _on_triton(
        self,
        *,
        hip=True,
        gfx950=True,
        det=True,
        runner_auto=True,
        int4=False,
        block_quant=True,
        is_fp4_expert=False,
        use_mxfp8=False,
    ):
        exec_cfg = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=det)
        )
        with ExitStack() as stack:
            for name, value in (
                ("_is_hip", hip),
                ("_use_aiter", hip),
                ("_is_gfx95_supported", gfx950),
                ("_use_hip_int4", int4),
            ):
                stack.enter_context(mock.patch.object(fp8_module, name, value))
            stack.enter_context(
                mock.patch.object(
                    fp8_module,
                    "get_moe_runner_backend",
                    return_value=_backend(auto=runner_auto),
                )
            )
            stack.enter_context(
                mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_cfg)
            )
            fp8_module._rocm_deterministic_fp8_moe_on_triton.cache_clear()
            stack.callback(fp8_module._rocm_deterministic_fp8_moe_on_triton.cache_clear)
            return fp8_module._block_fp8_experts_on_triton(
                block_quant=block_quant,
                is_fp4_expert=is_fp4_expert,
                use_mxfp8=use_mxfp8,
            )

    def test_block_fp8_experts_on_triton_only_in_deterministic_mode_on_gfx950(self):
        self.assertTrue(self._on_triton())
        self.assertFalse(self._on_triton(det=False))

    def test_other_platforms_keep_their_runner(self):
        self.assertFalse(self._on_triton(hip=False))  # CUDA
        self.assertFalse(self._on_triton(gfx950=False))  # gfx1250 keeps its branch

    def test_other_experts_and_explicit_runner_keep_aiter(self):
        # Per-tensor FP8 (BF16 weights quantized at load) is shuffled for AITER.
        self.assertFalse(self._on_triton(block_quant=False))
        self.assertFalse(self._on_triton(is_fp4_expert=True))
        self.assertFalse(self._on_triton(use_mxfp8=True))
        self.assertFalse(self._on_triton(int4=True))
        self.assertFalse(self._on_triton(runner_auto=False))


class TestRocmDeterministicFp8MoeStartupCheck(CustomTestCase):
    def _check(self, width, block_n, a2a=None):
        with mock.patch.object(
            fp8_module, "get_moe_a2a_backend", return_value=a2a or _backend()
        ):
            fp8_module._check_rocm_deterministic_block_fp8_moe(
                intermediate_size_per_partition=width, block_n=block_n
            )

    def test_shards_on_the_w13_grid_pass(self):
        self._check(192, 64)  # TP>1, refined scales
        self._check(768, 128)

    def test_shard_off_the_w13_grid_is_refused(self):
        # TP1, unrefined 128 x 128 scales: only AITER's padded layout serves it.
        with self.assertRaisesRegex(ValueError, "multiple of the weight scale block"):
            self._check(192, 128)

    def test_non_standard_dispatcher_is_refused(self):
        with self.assertRaisesRegex(ValueError, "moe-a2a-backend is mori"):
            self._check(768, 128, a2a=_backend(none=False, value="mori"))


if __name__ == "__main__":
    unittest.main()
