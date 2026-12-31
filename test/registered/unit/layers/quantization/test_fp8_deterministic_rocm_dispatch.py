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


class TestMxfp8Aiter1x32Dispatch(CustomTestCase):
    def _resolve(self, backend: str, use_aiter: bool, has_1x32: bool, det: bool):
        from sglang.kernels.ops.gemm import mxfp8_aiter_gfx95
        from sglang.srt.environ import envs

        with (
            mock.patch.object(fp8_utils, "_is_hip", True),
            mock.patch.object(fp8_utils, "_is_gfx95_supported", True),
            mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=Fp8GemmRunnerBackend(backend),
            ),
            mock.patch.object(
                fp8_utils, "_deterministic_inference_enabled", return_value=det
            ),
            mock.patch.object(
                mxfp8_aiter_gfx95, "aiter_has_preshuffled_mxfp8", return_value=has_1x32
            ),
            envs.SGLANG_USE_AITER.override(use_aiter),
        ):
            return fp8_utils.resolve_mxfp8_dense_gemm_backend()

    def test_resolve_backend_and_deterministic_gate(self):
        from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend

        self.assertEqual(
            self._resolve("auto", True, True, False),
            Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER_1X32_AUTO,
        )
        self.assertEqual(
            self._resolve("auto", True, False, False),
            Mxfp8DenseGemmBackend.GFX95_DOT_SCALED,
        )
        self.assertEqual(
            self._resolve("triton", True, True, False),
            Mxfp8DenseGemmBackend.GFX95_DOT_SCALED,
        )
        self.assertEqual(
            self._resolve("auto", True, True, True),
            Mxfp8DenseGemmBackend.GFX95_DOT_SCALED,
        )
        with self.assertRaisesRegex(ValueError, "fp8-gemm-backend aiter"):
            self._resolve("aiter", True, True, True)

    def test_tuned_table_dual_regime_and_preshuffle_alignment(self):
        from sglang.kernels.ops.gemm import mxfp8_aiter_gfx95
        from sglang.srt.environ import envs

        table = {
            ("gfx950", 256, 8, 256, 512, "1x32"): {},
            ("gfx950", 256, 4096, 256, 512, "1x32"): {},
            ("gfx950", 256, 8, 128, 512, "1x32"): {},
        }
        self.assertEqual(
            mxfp8_aiter_gfx95._tuned_1x32_nk_from_table(table, "gfx951", 256, "gfx950"),
            frozenset({(256, 512)}),
        )
        with (
            mock.patch.object(
                mxfp8_aiter_gfx95, "aiter_has_preshuffled_mxfp8", return_value=True
            ),
            envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(None),
        ):
            self.assertTrue(
                mxfp8_aiter_gfx95.aiter_preshuffle_supported(32, 64, "1x32")
            )
            self.assertFalse(
                mxfp8_aiter_gfx95.aiter_preshuffle_supported(16, 64, "1x32")
            )
            self.assertFalse(
                mxfp8_aiter_gfx95.aiter_preshuffle_supported(16, 64, "32x32")
            )

    def test_fp16_bias_and_dot_scaled_retention(self):
        import torch

        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_blockscaled_linear,
        )
        from sglang.srt.layers.quantization import fp8_hip
        from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend

        layer = torch.nn.Module()
        layer.orig_dtype = torch.float16
        layer.weight = torch.nn.Parameter(
            torch.zeros(32, 64, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.weight_scale_inv = torch.nn.Parameter(
            torch.full((32, 2), 127, dtype=torch.uint8), requires_grad=False
        )
        method = SimpleNamespace(
            mxfp8_dense_backend=Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER_1X32,
            weight_block_size=[1, 32],
        )
        fp8_hip.process_dense_weights(method, layer, None)
        self.assertTrue(layer.mxfp8_aiter_use_dot_scaled)
        self.assertFalse(layer.mxfp8_aiter_preshuffled)
        self.assertFalse(layer.aiter_bpreshuffled)
        out = aiter_mxfp8_blockscaled_linear(
            input=torch.empty(0, 64, dtype=torch.float16),
            weight=layer.weight,
            weight_scale_ue8m0=layer.weight_scale_inv,
            bias=torch.ones(32, dtype=torch.float32),
            weight_preshuffled=False,
        )
        self.assertEqual(out.shape, (0, 32))
        self.assertEqual(out.dtype, torch.float16)

    def test_restore_predicate_and_shuffle_roundtrip(self):
        import torch

        from sglang.srt.layers.quantization import fp8 as fp8_mod
        from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend

        with mock.patch.object(
            fp8_utils,
            "resolve_mxfp8_dense_gemm_backend",
            return_value=Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER_1X32,
        ):
            mx_method = fp8_mod.Fp8LinearMethod(
                fp8_mod.Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True)
            )
        layer = torch.nn.Module()
        layer.aiter_bpreshuffled = True
        with mock.patch.object(fp8_mod, "_is_fp8_fnuz", False):
            self.assertTrue(mx_method._needs_restore_before_loading(layer))
        with mock.patch.object(fp8_mod, "_is_fp8_fnuz", True):
            self.assertFalse(mx_method._needs_restore_before_loading(layer))
        gfx1250 = fp8_mod.Fp8LinearMethod(
            fp8_mod.Fp8Config(
                is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
            )
        )
        gfx1250.w8a8_block_fp8_linear = fp8_utils.aiter_mxfp8_gfx1250_block_fp8_linear
        with mock.patch.object(fp8_mod, "_is_fp8_fnuz", False):
            self.assertFalse(gfx1250._needs_restore_before_loading(layer))

        w = (
            torch.arange(32 * 64, dtype=torch.int64)
            .remainder(127)
            .to(torch.uint8)
            .view(32, 64)
            .view(torch.float8_e4m3fn)
        )
        shuf = fp8_utils.shuffle_aiter_fp8_weight(w)
        unshuf = fp8_utils.unshuffle_aiter_fp8_weight(w)
        wu8, su8 = w.view(torch.uint8), shuf.view(torch.uint8)
        self.assertEqual(su8[0, 16].item(), wu8[1, 0].item())
        self.assertEqual(su8[4, 0].item(), wu8[0, 16].item())
        self.assertNotEqual(su8[0, 16].item(), wu8[0, 16].item())
        self.assertTrue(
            torch.equal(
                fp8_utils.unshuffle_aiter_fp8_weight(shuf).view(torch.uint8), wu8
            )
        )
        self.assertTrue(
            torch.equal(
                fp8_utils.shuffle_aiter_fp8_weight(unshuf).view(torch.uint8), wu8
            )
        )


if __name__ == "__main__":
    unittest.main()
