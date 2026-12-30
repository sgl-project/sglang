"""CPU unit tests for FlashInfer TRT-LLM MoE weight alignment helpers.

Covers per-half gated W13 zero-padding for FP8 (`_align_fp8_moe_weights`),
MXFP8 weights and block scales (`_align_mxfp8_moe_weights`), non-gated /
already-aligned fast paths, and `_pad_w13_tensor` shape validation.
"""

import unittest

import torch

# Import quantization before flashinfer_trtllm; the reverse hits a pre-existing
# circular import through compressed_tensors. Keep the isort guard.
# isort: off
from sglang.srt.layers.quantization import fp8  # noqa: F401
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
    _align_fp8_moe_weights,
    _align_mxfp8_moe_weights,
    _pad_w13_tensor,
)

# isort: on
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _byte_sum(t: torch.Tensor) -> int:
    return t.view(torch.uint8).to(torch.int64).sum().item()


def _assert_w13_halves_padded(
    test_case: unittest.TestCase,
    padded: torch.Tensor,
    original: torch.Tensor,
    inter: int,
    padded_inter: int,
    orig_k: int,
) -> None:
    """Assert gated W13 (or its row-aligned scale) keeps both halves intact."""
    # Compare raw uint8 bytes so FP8 NaN bit patterns (0x7f) check bit-exact.
    padded_u8 = padded.view(torch.uint8)
    original_u8 = original.view(torch.uint8)
    torch.testing.assert_close(
        padded_u8[:, :inter, :orig_k], original_u8[:, :inter, :], rtol=0, atol=0
    )
    torch.testing.assert_close(
        padded_u8[:, padded_inter : padded_inter + inter, :orig_k],
        original_u8[:, inter:, :],
        rtol=0,
        atol=0,
    )
    test_case.assertEqual(
        torch.count_nonzero(padded_u8[:, inter:padded_inter, :]).item(),
        0,
    )
    test_case.assertEqual(
        torch.count_nonzero(padded_u8[:, padded_inter + inter :, :]).item(),
        0,
    )
    if padded.shape[2] > orig_k:
        test_case.assertEqual(
            torch.count_nonzero(padded_u8[:, :, orig_k:]).item(),
            0,
        )
    test_case.assertEqual(_byte_sum(padded), _byte_sum(original))


class TestAlignFp8AndMxfp8MoeWeights(CustomTestCase):
    def test_fp8_gated_pads_each_half_and_preserves_swiglu_output(self):
        # Unaligned intermediates (e.g., 88->96, 232->240, 360->368).
        gen = torch.Generator().manual_seed(0)
        hidden = 32
        x = torch.randn((3, hidden), dtype=torch.float32, generator=gen)
        for inter, padded_inter in ((88, 96), (232, 240), (360, 368)):
            with self.subTest(inter=inter):
                w13 = (torch.randn((2, 2 * inter, hidden), generator=gen) * 0.5).to(
                    torch.float8_e4m3fn
                )
                w2 = (torch.randn((2, hidden, inter), generator=gen) * 0.5).to(
                    torch.float8_e4m3fn
                )
                p_w13, p_w2, out_inter = _align_fp8_moe_weights(
                    w13, w2, is_gated=True, min_alignment=16
                )
                self.assertEqual(out_inter, padded_inter)
                self.assertEqual(p_w13.shape, (2, 2 * padded_inter, hidden))
                self.assertEqual(p_w2.shape, (2, hidden, padded_inter))
                _assert_w13_halves_padded(self, p_w13, w13, inter, padded_inter, hidden)
                torch.testing.assert_close(p_w2[:, :, :inter], w2, rtol=0, atol=0)
                self.assertEqual(
                    torch.count_nonzero(p_w2[:, :, inter:].view(torch.uint8)).item(), 0
                )

                # Splitting padded W13 at padded_inter (as
                # reorder_rows_for_gated_act_gemm does) must match unpadded.
                for e in range(2):
                    g0, u0 = (x @ w13[e].float().t()).chunk(2, dim=-1)
                    ref = (torch.nn.functional.silu(g0) * u0) @ w2[e].float().t()
                    g1, u1 = (x @ p_w13[e].float().t()).chunk(2, dim=-1)
                    act = (torch.nn.functional.silu(g1) * u1) @ p_w2[e].float().t()
                    torch.testing.assert_close(act, ref, rtol=1e-5, atol=1e-5)

    def test_fp8_non_gated_and_aligned_paths(self):
        w13 = torch.ones((2, 232, 32), dtype=torch.float8_e4m3fn)
        w2 = torch.ones((2, 32, 232), dtype=torch.float8_e4m3fn)
        p_w13, p_w2, out_inter = _align_fp8_moe_weights(
            w13, w2, is_gated=False, min_alignment=128
        )
        self.assertEqual(out_inter, 256)
        torch.testing.assert_close(p_w13[:, :232, :], w13, rtol=0, atol=0)
        self.assertEqual(
            torch.count_nonzero(p_w13[:, 232:, :].view(torch.uint8)).item(), 0
        )
        torch.testing.assert_close(p_w2[:, :, :232], w2, rtol=0, atol=0)

        w13_a = torch.ones((2, 2 * 96, 32), dtype=torch.float8_e4m3fn)
        w2_a = torch.ones((2, 32, 96), dtype=torch.float8_e4m3fn)
        res_w13, res_w2, res_inter = _align_fp8_moe_weights(
            w13_a, w2_a, is_gated=True, min_alignment=16
        )
        self.assertIs(res_w13, w13_a)
        self.assertIs(res_w2, w2_a)
        self.assertEqual(res_inter, 96)

    def test_mxfp8_gated_and_non_gated_pad_weights_and_scales_per_half(self):
        num_experts, hidden = 2, 64
        gen = torch.Generator().manual_seed(1)
        # Gated: both 32-aligned (96->128) and non-32-aligned (88->96, align=16)
        # intermediates must pad weights and block scales per half without
        # distorting ceil(padded_inter / 32) w2_scale width.
        for inter, min_align, padded_inter in ((96, 128, 128), (88, 16, 96)):
            with self.subTest(inter=inter, min_align=min_align):
                w2_scale_k = -(inter // -32)
                exp_w2_scale_k = -(padded_inter // -32)
                w13 = torch.randint(
                    1,
                    255,
                    (num_experts, 2 * inter, hidden),
                    dtype=torch.uint8,
                    generator=gen,
                ).view(torch.float8_e4m3fn)
                w13_scale = torch.randint(
                    1,
                    255,
                    (num_experts, 2 * inter, hidden // 32),
                    dtype=torch.uint8,
                    generator=gen,
                )
                w2 = torch.randint(
                    1,
                    255,
                    (num_experts, hidden, inter),
                    dtype=torch.uint8,
                    generator=gen,
                ).view(torch.float8_e4m3fn)
                w2_scale = torch.randint(
                    1,
                    255,
                    (num_experts, hidden, w2_scale_k),
                    dtype=torch.uint8,
                    generator=gen,
                )
                p_w13, p_w13_scale, p_w2, p_w2_scale, out_inter = (
                    _align_mxfp8_moe_weights(
                        w13,
                        w13_scale,
                        w2,
                        w2_scale,
                        is_gated=True,
                        min_alignment=min_align,
                    )
                )
                self.assertEqual(out_inter, padded_inter)
                _assert_w13_halves_padded(self, p_w13, w13, inter, padded_inter, hidden)
                _assert_w13_halves_padded(
                    self, p_w13_scale, w13_scale, inter, padded_inter, hidden // 32
                )
                self.assertEqual(p_w2.shape, (num_experts, hidden, padded_inter))
                torch.testing.assert_close(
                    p_w2[:, :, :inter].view(torch.uint8),
                    w2.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(
                    torch.count_nonzero(p_w2[:, :, inter:].view(torch.uint8)).item(),
                    0,
                )
                self.assertEqual(
                    p_w2_scale.shape, (num_experts, hidden, exp_w2_scale_k)
                )
                torch.testing.assert_close(
                    p_w2_scale[:, :, :w2_scale_k], w2_scale, rtol=0, atol=0
                )
                self.assertEqual(
                    torch.count_nonzero(p_w2_scale[:, :, w2_scale_k:]).item(), 0
                )

                # Non-gated: inter=96 padded to 128.
                if inter == 96:
                    w13_ng = w13[:, :inter, :].contiguous()
                    w13_s_ng = w13_scale[:, :inter, :].contiguous()
                    p_w13_ng, p_w13_s_ng, _, _, out_ng = _align_mxfp8_moe_weights(
                        w13_ng,
                        w13_s_ng,
                        w2,
                        w2_scale,
                        is_gated=False,
                        min_alignment=128,
                    )
                    self.assertEqual(out_ng, padded_inter)
                    torch.testing.assert_close(
                        p_w13_ng[:, :inter, :].view(torch.uint8),
                        w13_ng.view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                    self.assertEqual(
                        torch.count_nonzero(
                            p_w13_ng[:, inter:, :].view(torch.uint8)
                        ).item(),
                        0,
                    )
                    torch.testing.assert_close(
                        p_w13_s_ng[:, :inter, :], w13_s_ng, rtol=0, atol=0
                    )
                    self.assertEqual(
                        torch.count_nonzero(p_w13_s_ng[:, inter:, :]).item(), 0
                    )

    def test_invalid_w13_shapes_raise_value_error(self):
        w13 = torch.ones((2, 88, 32), dtype=torch.float8_e4m3fn)
        w2 = torch.ones((2, 32, 88), dtype=torch.float8_e4m3fn)
        with self.assertRaises(ValueError):
            _align_fp8_moe_weights(w13, w2, is_gated=True, min_alignment=16)

        with self.assertRaises(ValueError):
            _pad_w13_tensor(torch.ones((176, 32)), 88, 96, is_gated=True)

        with self.assertRaises(ValueError):
            _pad_w13_tensor(torch.ones((2, 176, 32)), 88, 80, is_gated=True)

        with self.assertRaises(ValueError):
            _pad_w13_tensor(
                torch.ones((2, 176, 32)), 88, 96, is_gated=True, padded_k=16
            )


if __name__ == "__main__":
    unittest.main()
