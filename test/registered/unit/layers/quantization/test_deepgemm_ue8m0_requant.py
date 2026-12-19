"""CPU guards for DeepGEMM UE8M0 weight-scale requantization decisions."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.fp8_utils as fp8_utils
import sglang.srt.model_loader.utils as model_loader_utils
from sglang.srt.layers import deep_gemm_wrapper
from sglang.test.test_utils import CustomTestCase

BLOCK_SIZE = [128, 128]


def _make_params(n: int = 64, k: int = 128):
    weight = torch.nn.Parameter(torch.zeros((n, k)), requires_grad=False)
    weight_scale = torch.nn.Parameter(torch.ones((1, 1)), requires_grad=False)
    weight_scale.format_ue8m0 = False
    return weight, weight_scale


def _fp8_block(shape, fill=0):
    """Allocate a float8 block without running any cast kernel."""
    t = torch.empty(shape, dtype=torch.float8_e4m3fn)
    t.view(torch.uint8).fill_(fill)
    return t


def _identity_scale(sf, mn=None, block_mn=128):
    return sf


def _grouped_stubs(seen):
    """Stub the fp8 math so grouped orchestration stays observable."""

    def fake_dequant(x_q_block, x_s, block_size, dtype):
        seen.append(int(x_q_block.shape[0]))
        marker = float(x_s.storage_offset())
        return torch.empty(x_q_block.shape, dtype=dtype).fill_(marker)

    def fake_quant(weight_dequant, weight_block_size):
        *batch, n, k = weight_dequant.shape
        marker = int(weight_dequant.reshape(-1)[0].item())
        scales = torch.empty(
            (*batch, -(-n // 128), -(-k // 128)), dtype=torch.float32
        ).fill_(marker)
        return _fp8_block((*batch, n, k), marker % 256), scales

    return fake_dequant, fake_quant


class TestDeepGemmUE8M0Requant(CustomTestCase):
    def _enabled_deepgemm_ue8m0(self):
        return patch.multiple(
            deep_gemm_wrapper,
            ENABLE_JIT_DEEPGEMM=True,
            DEEPGEMM_SCALE_UE8M0=True,
        )

    def test_helper_requants_supported_deepgemm_bf16_once(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )
            fired_again = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertTrue(fired)
        self.assertFalse(fired_again)
        self.assertTrue(weight_scale.format_ue8m0)
        requant.assert_called_once_with(weight, weight_scale, BLOCK_SIZE)

    def test_sm120_requants_grouped_moe_but_not_dense_weights(self):
        """SM120's DeepGEMM grouped MoE GEMM faults on FP32 block scales that are
        not powers of two; dense block-FP8 GEMMs there keep FP32 scales."""
        dense = _make_params()
        experts = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(model_loader_utils, "get_device_sm", return_value=120),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            dense_fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                *dense,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=dense[0].shape,
            )
            experts_fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                *experts,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=experts[0].shape,
                grouped_moe=True,
            )

        self.assertFalse(dense_fired)
        self.assertTrue(experts_fired)
        requant.assert_called_once_with(*experts, BLOCK_SIZE)

    def test_helper_skips_non_bf16_output(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.float16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_shape_deepgemm_will_not_run(self):
        weight, weight_scale = _make_params(n=96, k=128)

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_non_deepgemm_runner(self):
        weight, weight_scale = _make_params()

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                BLOCK_SIZE,
                use_deepgemm_runner=False,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def test_helper_skips_unsupported_block_size(self):
        weight, weight_scale = _make_params()
        unsupported_block_size = [128, 256]

        with (
            self._enabled_deepgemm_ue8m0(),
            patch.object(fp8_utils, "requant_weight_ue8m0_inplace") as requant,
        ):
            fired = fp8_utils.requant_block_scale_ue8m0_for_deepgemm(
                weight,
                weight_scale,
                unsupported_block_size,
                use_deepgemm_runner=True,
                output_dtype=torch.bfloat16,
                weight_shape=weight.shape,
            )

        self.assertFalse(fired)
        self.assertFalse(weight_scale.format_ue8m0)
        requant.assert_not_called()

    def _grouped(self, seen):
        fake_dequant, fake_quant = _grouped_stubs(seen)
        return patch.multiple(
            fp8_utils,
            block_quant_dequant=fake_dequant,
            quant_weight_ue8m0=fake_quant,
            transform_scale_ue8m0=_identity_scale,
        )

    def test_grouped_requant_batches_experts_and_reuses_pointer(self):
        n = k = 256
        num_groups = 40
        weight = torch.nn.Parameter(_fp8_block((num_groups, n, k)))
        scales = torch.nn.Parameter(torch.zeros((num_groups, 2, 2)))
        seen, step = [], max(1, min(32, (64 << 20) // (n * k * 14)))
        before = weight.data.data_ptr()

        with (
            self._grouped(seen),
            patch.object(fp8_utils.offloader, "update_param") as update,
        ):
            fp8_utils.requant_weight_ue8m0_inplace(weight, scales, BLOCK_SIZE)
            update.assert_not_called()

        self.assertEqual(weight.data.data_ptr(), before)
        self.assertEqual(
            seen, [min(step, num_groups - s) for s in range(0, num_groups, step)]
        )
        self.assertLess(len(seen), num_groups)
        self.assertEqual(scales.data.shape, (num_groups, 2, 2))
        for g in range(num_groups):
            marker = 4 * (g // step) * step
            self.assertEqual(float(scales.data[g, 0, 0]), float(marker))
            self.assertEqual(int(weight.data.view(torch.uint8)[g, 0, 0]), marker)

    def test_grouped_requant_row_padded_shard_keeps_per_expert_step(self):
        weight = _fp8_block((8, 192, 256), 7)
        scales = torch.zeros((8, 2, 2), dtype=torch.float32)
        seen = []

        with self._grouped(seen):
            out_w, out_s = fp8_utils.requant_weight_ue8m0(weight, scales, BLOCK_SIZE)

        self.assertEqual(seen, [1] * 8)
        self.assertEqual(out_w.shape, (8, 192, 256))
        self.assertEqual(out_s.shape, (8, 2, 2))
        self.assertNotEqual(out_w.data_ptr(), weight.data_ptr())
        self.assertTrue(bool((weight.view(torch.uint8) == 7).all()))

    def test_grouped_requant_handles_empty_expert_shard(self):
        weight = _fp8_block((0, 256, 256))
        scales = torch.zeros((0, 2, 2), dtype=torch.float32)
        seen = []

        with self._grouped(seen):
            out_w, out_s = fp8_utils.requant_weight_ue8m0(
                weight, scales, BLOCK_SIZE, inplace=True
            )

        self.assertEqual(seen, [])
        self.assertIs(out_w, weight)
        self.assertIs(out_s, scales)

    def test_grouped_requant_non_contiguous_input_copies_out(self):
        base = _fp8_block((6, 256, 256), 9)
        strided = base.transpose(1, 2)
        self.assertFalse(strided.is_contiguous())
        scales = torch.zeros((6, 2, 2), dtype=torch.float32)

        with self._grouped([]):
            out_w, out_s = fp8_utils.requant_weight_ue8m0(
                strided, scales, BLOCK_SIZE, inplace=True
            )

        self.assertNotEqual(out_w.data_ptr(), strided.data_ptr())
        self.assertEqual(out_w.shape, (6, 256, 256))
        self.assertEqual(out_s.shape, (6, 2, 2))
        self.assertTrue(bool((base.view(torch.uint8) == 9).all()))

    def test_grouped_requant_keeps_weights_and_scales_consistent_on_failure(self):
        n = k = 256
        num_groups = 40
        step = max(1, min(32, (64 << 20) // (n * k * 14)))
        gen = torch.Generator().manual_seed(0)
        raw_bf16 = (torch.rand((num_groups, n, k), generator=gen) - 0.5).to(
            torch.bfloat16
        ) * 3.0
        # Build non-power-of-two FP32 block scales so requant visibly changes scales.
        orig_scales = torch.full((num_groups, 2, 2), 0.015, dtype=torch.float32)
        orig_w = (raw_bf16.float() / 0.015).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        weight = torch.nn.Parameter(orig_w.clone(), requires_grad=False)
        scales = torch.nn.Parameter(orig_scales.clone(), requires_grad=False)
        scales.format_ue8m0 = False

        real_quant = fp8_utils.quant_weight_ue8m0
        with patch.object(
            fp8_utils, "transform_scale_ue8m0", side_effect=_identity_scale
        ):
            ref_w, ref_s = fp8_utils.requant_weight_ue8m0(
                orig_w, orig_scales, BLOCK_SIZE
            )
        calls = 0

        def fail_on_second_batch(weight_dequant, weight_block_size):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected batch failure")
            return real_quant(weight_dequant, weight_block_size)

        with (
            patch.object(
                fp8_utils, "quant_weight_ue8m0", side_effect=fail_on_second_batch
            ),
            patch.object(
                fp8_utils, "transform_scale_ue8m0", side_effect=_identity_scale
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected batch failure"):
                fp8_utils.requant_weight_ue8m0_inplace(weight, scales, BLOCK_SIZE)

        self.assertFalse(scales.format_ue8m0)
        self.assertEqual(scales.data.dtype, torch.float32)
        self.assertEqual(scales.data.shape, (num_groups, 2, 2))
        # Completed batch updated both weights and unpacked FP32 scales together.
        self.assertTrue(
            bool(
                (
                    weight.data[:step].view(torch.uint8)
                    == ref_w[:step].view(torch.uint8)
                ).all()
            )
        )
        self.assertTrue(bool(torch.equal(scales.data[:step], ref_s[:step])))
        self.assertFalse(bool(torch.equal(scales.data[:step], orig_scales[:step])))
        # Untouched batches kept their original weights and scales.
        self.assertTrue(
            bool(
                (
                    weight.data[step:].view(torch.uint8)
                    == orig_w[step:].view(torch.uint8)
                ).all()
            )
        )
        self.assertTrue(bool(torch.equal(scales.data[step:], orig_scales[step:])))

        # Retrying after the transient failure succeeds and matches a clean run.
        with patch.object(
            fp8_utils, "transform_scale_ue8m0", side_effect=_identity_scale
        ):
            fp8_utils.requant_weight_ue8m0_inplace(weight, scales, BLOCK_SIZE)

        self.assertTrue(
            bool((weight.data.view(torch.uint8) == ref_w.view(torch.uint8)).all())
        )
        self.assertTrue(bool(torch.equal(scales.data, ref_s)))

    def test_per_block_cast_padding_free_path_is_bit_identical(self):
        x = (torch.rand((256, 256), dtype=torch.bfloat16) - 0.5) * 6.0
        out, sf = fp8_utils.per_block_cast_to_fp8(x)
        strided = torch.zeros((256, 512), dtype=torch.bfloat16)
        strided[:, :256] = x
        strided = strided[:, :256]
        self.assertFalse(strided.is_contiguous())
        padded, padded_sf = fp8_utils.per_block_cast_to_fp8(strided)

        self.assertEqual(sf.shape, (2, 2))
        self.assertTrue(bool(torch.equal(sf, padded_sf)))
        self.assertTrue(bool((out.view(torch.uint8) == padded.view(torch.uint8)).all()))
        for shape in ((192, 256), (256, 192)):
            w = torch.zeros(shape, dtype=torch.bfloat16)
            fp8_w, fp8_s = fp8_utils.per_block_cast_to_fp8(w)
            self.assertEqual(fp8_w.shape, shape)
            self.assertEqual(
                fp8_s.shape,
                ((shape[0] + 127) // 128, (shape[1] + 127) // 128),
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
