import unittest

from test_glm_loop_server_args import make_hf_config, make_server_args

from sglang.srt.arg_groups.glm_loop_hook import validate_glm_loop_server_args
from sglang.srt.arg_groups.overrides import collect_model_override_declarations
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd-mi35x")


class TestGlmLoopServerArgsRocm(CustomTestCase):
    """ROCm reads both banks with the Triton split-K over a bf16 or raw fp8 cache."""

    def setUp(self):
        self._platform = override_platform(
            is_cuda=False, is_npu=False, is_xpu=False, is_hip=True, is_gfx95=True
        )
        self._platform.install()
        self.addCleanup(self._platform.restore)

    def _resolve(self, **overrides):
        args = make_server_args(**overrides)
        args._resolved_overrides = collect_model_override_declarations(
            "GlmLoopForConditionalGeneration", args, make_hf_config()
        )
        validate_glm_loop_server_args(args, make_hf_config())
        return {
            key: value
            for _, fields in args._resolved_overrides
            for key, value in fields.items()
        }

    def test_default_launch_resolves_onto_triton_with_a_bf16_cache(self):
        resolved = self._resolve(
            kv_cache_dtype="auto", dsa_prefill_backend=None, dsa_decode_backend=None
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "triton")
        self.assertEqual(resolved["dsa_decode_backend"], "triton")
        self.assertEqual(resolved["kv_cache_dtype"], "bfloat16")

    def test_triton_accepts_aiter_allreduce_fusion_on_gfx95(self):
        self._resolve(
            dsa_prefill_backend="triton",
            dsa_decode_backend="triton",
            enable_aiter_allreduce_fusion=True,
        )

    def test_tilelang_rejected_for_either_dual_bank_phase(self):
        for prefill, decode, phase in (
            ("tilelang", "triton", "prefill"),
            ("triton", "tilelang", "decode"),
            ("tilelang", "tilelang", "prefill"),
        ):
            with self.subTest(prefill=prefill, decode=decode):
                flag = f"--dsa-{phase}-backend"
                with self.assertRaisesRegex(
                    ValueError, f"{flag}='tilelang'.*{flag} triton"
                ):
                    self._resolve(
                        dsa_prefill_backend=prefill, dsa_decode_backend=decode
                    )

    def test_single_cycle_does_not_require_dual_bank_triton(self):
        validate_glm_loop_server_args(
            make_server_args(
                dsa_prefill_backend="tilelang", dsa_decode_backend="tilelang"
            ),
            make_hf_config(loop_cycles=1),
        )

    def test_aiter_fusion_requires_gfx95(self):
        with override_platform(is_npu=False, is_xpu=False, is_hip=True, is_gfx95=False):
            with self.assertRaisesRegex(ValueError, "enable-aiter-allreduce-fusion"):
                self._resolve(enable_aiter_allreduce_fusion=True)

    def test_an_fp8_cache_stays_on_triton(self):
        resolved = self._resolve(
            kv_cache_dtype="fp8_e4m3", dsa_prefill_backend=None, dsa_decode_backend=None
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "triton")
        self.assertEqual(resolved["dsa_decode_backend"], "triton")
        self.assertNotIn("kv_cache_dtype", resolved)

    def test_cuda_kernels_and_other_cache_dtypes_are_rejected(self):
        for overrides in (
            dict(dsa_prefill_backend="flashmla_sparse", dsa_decode_backend="triton"),
            dict(dsa_prefill_backend="triton", dsa_decode_backend="trtllm"),
            dict(
                dsa_prefill_backend="triton",
                dsa_decode_backend="triton",
                kv_cache_dtype="fp8_e5m2",
            ),
        ):
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    self._resolve(**overrides)


if __name__ == "__main__":
    unittest.main()
