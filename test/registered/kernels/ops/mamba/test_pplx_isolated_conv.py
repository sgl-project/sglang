"""Validation, CUDA parity, and isolation tests for pplx_isolated_conv."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.pplx_isolated_conv import pplx_isolated_conv
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _build_prev(
    context_lengths: list[int],
    question_lengths: list[int],
    owners: list[int],
    taps: int,
    device: str | torch.device,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    total = sum(context_lengths) + sum(question_lengths)
    previous = [[-1] * total for _ in range(taps - 1)]
    offset = 0
    question = 0
    for owner, context in enumerate(context_lengths):
        for t in range(context):
            for shift in range(1, taps):
                if t >= shift:
                    previous[shift - 1][offset + t] = offset + t - shift
        begin = context
        while question < len(owners) and owners[question] == owner:
            size = question_lengths[question]
            for t in range(size):
                for shift in range(1, taps):
                    source = begin + t - shift if t >= shift else context + t - shift
                    if source >= 0:
                        previous[shift - 1][offset + begin + t] = offset + source
            begin += size
            question += 1
        offset += begin
    return torch.tensor(previous, dtype=dtype, device=device).reshape(taps - 1, total)


def _reference_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    prev: torch.Tensor,
    activation: str | None = None,
) -> torch.Tensor:
    if prev.numel() and bool(((prev < -1) | (prev >= x.shape[-1])).any()):
        raise ValueError("History index outside the packed sequence")
    value = x.float() * weight[:, -1, None].float()
    for shift in range(1, weight.shape[1]):
        index = prev[shift - 1]
        history = x.float()[..., index.clamp_min(0)]
        value = (
            value
            + torch.where(index >= 0, history, 0) * weight[:, -1 - shift, None].float()
        )
    value = value.to(x.dtype)
    return F.silu(value) if activation == "silu" else value


class TestPplxIsolatedConv(CustomTestCase):
    def test_validation_rejects_invalid_inputs_and_cpu(self):
        x = torch.randn(1, 4, 6, dtype=torch.bfloat16)
        weight = torch.randn(4, 3, dtype=torch.bfloat16)
        prev = torch.full((2, 6), -1, dtype=torch.int64)

        with self.assertRaisesRegex(ValueError, "Expected x"):
            pplx_isolated_conv(x.squeeze(0), weight, prev)
        with self.assertRaisesRegex(ValueError, "Expected x"):
            pplx_isolated_conv(torch.randn(2, 4, 6, dtype=torch.bfloat16), weight, prev)
        with self.assertRaisesRegex(ValueError, "matching channels"):
            pplx_isolated_conv(x, torch.randn(5, 3, dtype=torch.bfloat16), prev)
        with self.assertRaisesRegex(ValueError, "1..16 convolution taps"):
            pplx_isolated_conv(
                x,
                torch.randn(4, 17, dtype=torch.bfloat16),
                torch.full((16, 6), -1, dtype=torch.int64),
            )
        with self.assertRaisesRegex(ValueError, "Expected prev"):
            pplx_isolated_conv(x, weight, torch.full((1, 6), -1, dtype=torch.int64))
        with self.assertRaisesRegex(ValueError, "int32 or int64"):
            pplx_isolated_conv(x, weight, prev.to(torch.float32))
        with self.assertRaisesRegex(ValueError, "matching FP16, BF16 or FP32"):
            pplx_isolated_conv(x, weight.to(torch.float32), prev)
        with self.assertRaisesRegex(ValueError, "matching FP16, BF16 or FP32"):
            pplx_isolated_conv(x.double(), weight.double(), prev)
        with self.assertRaisesRegex(ValueError, "Supported activations"):
            pplx_isolated_conv(x, weight, prev, activation="relu")
        with self.assertRaisesRegex(ValueError, "inference-only"):
            x_grad = x.clone().requires_grad_(True)
            pplx_isolated_conv(x_grad, weight, prev)
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            pplx_isolated_conv(x, weight, prev)

    @unittest.skipUnless(
        torch.cuda.is_available(), "requires CUDA; CPU is not a GPU parity check"
    )
    def test_dtypes_strides_and_segment_boundaries(self):
        torch.manual_seed(123)
        context_lengths = [2, 1]
        question_lengths = [2, 1, 3, 1]
        owners = [0, 0, 0, 1]
        tokens = sum(context_lengths) + sum(question_lengths)

        with torch.inference_mode():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for prev_dtype in (torch.int32, torch.int64):
                    for channels in (1, 7, 65):
                        for taps in (1, 2, 4):
                            prev = _build_prev(
                                context_lengths,
                                question_lengths,
                                owners,
                                taps,
                                "cuda",
                                prev_dtype,
                            )
                            x = torch.randn(
                                tokens, channels, device="cuda", dtype=dtype
                            ).T.unsqueeze(0)
                            weight = torch.randn(
                                channels, taps, device="cuda", dtype=dtype
                            )
                            for value in (x, x.contiguous()):
                                for activation in (None, "silu"):
                                    with self.subTest(
                                        dtype=dtype,
                                        prev_dtype=prev_dtype,
                                        channels=channels,
                                        taps=taps,
                                        contiguous=value.is_contiguous(),
                                        activation=activation,
                                    ):
                                        actual = pplx_isolated_conv(
                                            value, weight, prev, activation
                                        )
                                        expected = _reference_conv(
                                            value, weight, prev, activation
                                        )
                                        torch.testing.assert_close(
                                            actual,
                                            expected,
                                            atol=(
                                                2e-6 if dtype == torch.float32 else 0.02
                                            ),
                                            rtol=(
                                                2e-6 if dtype == torch.float32 else 0.01
                                            ),
                                        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cross_question_and_cross_request_isolation(self):
        torch.manual_seed(456)
        context_lengths = [2, 1]
        question_lengths = [2, 1, 3, 1]
        owners = [0, 0, 0, 1]
        tokens = sum(context_lengths) + sum(question_lengths)
        prev = _build_prev(context_lengths, question_lengths, owners, 4, "cuda")
        x = torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16).T.unsqueeze(0)
        weight = torch.randn(32, 4, device="cuda", dtype=torch.bfloat16)

        with torch.inference_mode():
            baseline = pplx_isolated_conv(x, weight, prev, "silu")
            # Request 0: context [0:2], q0 [2:4], q1 [4:5], q2 [5:8];
            # Request 1: context [8:9], q3 [9:10].
            for mutated_token, unaffected, affected in (
                (2, [slice(0, 2), slice(4, 10)], slice(2, 4)),
                (5, [slice(0, 5), slice(8, 10)], slice(5, 8)),
                (8, [slice(0, 8)], slice(8, 10)),
            ):
                perturbed = x.clone()
                perturbed[:, :, mutated_token] += 5.0
                changed = pplx_isolated_conv(perturbed, weight, prev, "silu")
                for region in unaffected:
                    torch.testing.assert_close(
                        baseline[:, :, region],
                        changed[:, :, region],
                        atol=0,
                        rtol=0,
                    )
                self.assertFalse(
                    torch.equal(baseline[:, :, affected], changed[:, :, affected])
                )


if __name__ == "__main__":
    unittest.main()
