"""Regression tests for the FlashKDA extend return contract."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.kernels.kda_flashkda import FlashKDAKernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_NUM_HEADS = 2
_HEAD_DIM = 128


def _inputs(*, lower_bound=-5.0):
    num_tokens = 64
    q = torch.zeros(1, num_tokens, _NUM_HEADS, _HEAD_DIM, dtype=torch.bfloat16)
    return {
        "q": q,
        "k": q.clone(),
        "v": torch.ones_like(q),
        "g": q.clone(),
        "beta": torch.zeros(1, num_tokens, _NUM_HEADS, dtype=torch.bfloat16),
        "ssm_states": torch.zeros(
            1, _NUM_HEADS, _HEAD_DIM, _HEAD_DIM, dtype=torch.float32
        ),
        "cache_indices": torch.tensor([0], dtype=torch.int32),
        "query_start_loc": torch.tensor([0, num_tokens], dtype=torch.int32),
        "A_log": torch.zeros(1, 1, _NUM_HEADS, 1, dtype=torch.float32),
        "dt_bias": torch.zeros(_NUM_HEADS * _HEAD_DIM, dtype=torch.float32),
        "lower_bound": lower_bound,
        "extend_seq_lens_cpu": [num_tokens],
        "beta_is_raw": True,
    }


class _FlashKDA:
    @staticmethod
    def fwd(
        q,
        k,
        v,
        g,
        beta,
        scale,
        out_buf,
        A_log,
        dt_bias,
        lower_bound,
        *,
        initial_state,
        final_state,
        cu_seqlens,
    ):
        out_buf.copy_(v)
        final_state.copy_(initial_state)


class TestFlashKDAExtendReturnContract(CustomTestCase):
    """Untracked callers consume a packed tensor; tracked callers unpack a pair."""

    def test_untracked_fused_extend_returns_packed_tensor(self):
        inputs = _inputs()

        with patch(
            "sglang.srt.layers.attention.linear.kernels.kda_flashkda._load_flash_kda",
            return_value=_FlashKDA,
        ):
            result = FlashKDAKernel().extend(**inputs)

        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.shape, (1, 64, _NUM_HEADS, _HEAD_DIM))
        self.assertTrue(torch.equal(result, inputs["v"]))

    def test_tracked_fallback_returns_output_and_state(self):
        inputs = _inputs()
        expected_output = torch.ones_like(inputs["v"])
        expected_state = torch.ones(
            1, 64, _NUM_HEADS, _HEAD_DIM, _HEAD_DIM, dtype=torch.float32
        )

        with (
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashkda."
                "_triton_fallback",
                return_value=(expected_output, expected_state),
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashkda."
                "_load_flash_kda",
                side_effect=AssertionError("tracked extend used the fused kernel"),
            ),
        ):
            result = FlashKDAKernel().extend(
                **inputs,
                return_intermediate_states=True,
                track_state=torch.empty(1),
            )

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], expected_output)
        self.assertIs(result[1], expected_state)

    def test_untracked_fallbacks_return_packed_tensor(self):
        expected_output = torch.ones(1, 64, _NUM_HEADS, _HEAD_DIM)
        cases = (
            {"lower_bound": None},
            {"is_spec_decode": True},
            {"extend_seq_lens_cpu": [63]},
            {"extend_seq_lens_cpu": [2049]},
        )

        for overrides in cases:
            with (
                self.subTest(overrides=overrides),
                patch(
                    "sglang.srt.layers.attention.linear.kernels.kda_flashkda."
                    "_triton_fallback",
                    return_value=expected_output,
                ),
                patch(
                    "sglang.srt.layers.attention.linear.kernels.kda_flashkda."
                    "_load_flash_kda",
                    side_effect=AssertionError("fallback batch used the fused kernel"),
                ),
            ):
                result = FlashKDAKernel().extend(**(_inputs() | overrides))

            self.assertIs(result, expected_output)
            self.assertEqual(result.shape, (1, 64, _NUM_HEADS, _HEAD_DIM))


if __name__ == "__main__":
    unittest.main()
