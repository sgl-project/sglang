import unittest

import torch

from sglang.srt.hardware_backend.npu.moe.activation import _clipped_swiglu_quant
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestClippedSwigluQuant(unittest.TestCase):
    def test_grouped_masking(self):
        valid_rows = torch.tensor(
            [
                [4.0, 1.0, 5.0, -1.0],
                [-3.0, 3.0, -4.0, 1.0],
                [1.0, 2.0, 4.0, -5.0],
            ],
            dtype=torch.bfloat16,
        )
        # Expected results after clipping gate at 2 and up to [-2, 2].
        expected_quantized = torch.tensor(
            [[127, -26], [21, 127], [53, -127]], dtype=torch.int8
        )
        expected_scale = torch.tensor([3.5231883, 1.7615942, 3.5231883]) / 127

        packed_mask = torch.tensor([True, True, True, False, False])
        expert_mask = torch.tensor(
            [[True, False, False], [False, False, False], [True, True, False]]
        )
        for valid in (packed_mask, expert_mask):
            hidden_states = torch.full(
                (*valid.shape, 4), torch.nan, dtype=valid_rows.dtype
            )
            hidden_states[valid] = valid_rows

            # Counts [1, 0, 2], including an expert with no tokens.
            for group_list_type, group_list in ((0, [1, 1, 3]), (1, [1, 0, 2])):
                with self.subTest(
                    ndim=hidden_states.ndim, group_list_type=group_list_type
                ):
                    quantized, scale = _clipped_swiglu_quant(
                        hidden_states, 2.0, torch.tensor(group_list), group_list_type
                    )

                    self.assertEqual(quantized.shape, (*valid.shape, 2))
                    self.assertEqual(scale.shape, valid.shape)
                    torch.testing.assert_close(quantized[valid], expected_quantized)
                    torch.testing.assert_close(scale[valid], expected_scale)
                    torch.testing.assert_close(
                        quantized[~valid], torch.zeros_like(quantized[~valid])
                    )
                    torch.testing.assert_close(
                        scale[~valid],
                        torch.full_like(scale[~valid], 1e-30),
                        rtol=0,
                        atol=0,
                    )


if __name__ == "__main__":
    unittest.main()
