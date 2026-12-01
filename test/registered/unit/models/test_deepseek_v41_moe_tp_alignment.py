"""Fixed expert/down-projection shards and common BF16 MoE completion."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.models.deepseek_v4_moe import (
    project_shared_tp_aligned,
    split_expert_weights,
    sum_moe_tp_aligned,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMoeTpAlignment(CustomTestCase):
    def test_raw_fc1_fc2_and_scales_use_matching_halves(self):
        for intermediate in (2304, 2048):
            with self.subTest(intermediate=intermediate):
                self._check_matching_halves(intermediate)

    def _check_matching_halves(self, intermediate):
        shard_size = intermediate // 2
        w13 = torch.arange(2 * intermediate * 64).reshape(1, 2 * intermediate, 64)
        w2 = torch.arange(128 * (intermediate // 2)).reshape(1, 128, intermediate // 2)
        s13 = torch.arange(2 * intermediate * 4).reshape(1, 2 * intermediate, 4)
        s2 = torch.arange(128 * (intermediate // 32)).reshape(
            1, 128, intermediate // 32
        )
        first, second = split_expert_weights(w13, w2, s13, s2)
        for original, parts, dim in (
            (w2, (first[1], second[1]), 2),
            (s2, (first[3], second[3]), 2),
        ):
            torch.testing.assert_close(torch.cat(parts, dim), original, atol=0, rtol=0)
        for index, original in ((0, w13), (2, s13)):
            gate = torch.cat(
                (first[index][:, :shard_size], second[index][:, :shard_size]), 1
            )
            up = torch.cat(
                (first[index][:, shard_size:], second[index][:, shard_size:]), 1
            )
            torch.testing.assert_close(
                torch.cat((gate, up), 1), original, atol=0, rtol=0
            )
        self.assertTrue(
            all(part.is_contiguous() for half in (first, second) for part in half)
        )

    def test_shared_down_derives_tp8_shards_and_bf16_rounding(self):
        for intermediate in (2304, 2048):
            with self.subTest(intermediate=intermediate):
                self._check_shared_down(intermediate)

    def _check_shared_down(self, intermediate):
        shard_size = intermediate // 8
        scale_width = shard_size // 32
        x = torch.ones((2, 2 * shard_size), dtype=torch.bfloat16)
        weight = torch.zeros((32, 2 * shard_size), dtype=torch.bfloat16)
        weight[:, 0], weight[:, shard_size] = 1 + 1 / 256, -1
        scale = torch.ones((1, 2 * scale_width))
        for cached in (None, weight.clone()):
            with self.subTest(cache=cached is not None):
                calls = []

                def linear(**kwargs):
                    calls.append(kwargs)
                    self.assertEqual(kwargs["input"].shape[1], shard_size)
                    # Return unrounded values to check that each part is BF16
                    # before a later sum, even if a backend returns wider output.
                    return torch.full((2, 32), 1 + 1 / 256 if len(calls) == 1 else -1)

                method = SimpleNamespace(
                    weight_block_size=[32, 32], w8a8_block_fp8_linear=linear
                )
                layer = SimpleNamespace(
                    input_size=intermediate,
                    input_size_per_partition=2 * shard_size,
                    weight=weight,
                    weight_scale_inv=scale,
                    _block_fp8_bf16_weight=cached,
                )
                result = project_shared_tp_aligned(method, layer, x)
                self.assertEqual(result.dtype, torch.bfloat16)
                torch.testing.assert_close(
                    result.sum(0),
                    torch.zeros((2, 32)),
                    atol=0,
                    rtol=0,
                    check_dtype=False,
                )
                for index, call in enumerate(calls):
                    torch.testing.assert_close(
                        call["weight_scale"],
                        scale[:, index * scale_width : (index + 1) * scale_width],
                    )
                    if cached is not None:
                        torch.testing.assert_close(
                            call["weight_bf16"],
                            cached[:, index * shard_size : (index + 1) * shard_size],
                        )
                    else:
                        self.assertNotIn("weight_bf16", call)

    def test_tp4_tp8_keep_eight_partials_and_common_sum_order(self):
        # A premature local BF16 sum of 256 + 1 would lose the 1.
        eight = torch.tensor(
            [256.0, 1.0, -256.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16
        ).reshape(8, 1, 1)
        outputs = []
        for tp in (4, 8):
            for rank in range(tp):
                count = 8 // tp
                local = eight[rank * count : (rank + 1) * count]

                def gather(output, value):
                    torch.testing.assert_close(value, local, atol=0, rtol=0)
                    output.copy_(eight)

                group = SimpleNamespace(
                    world_size=tp, all_gather_into_tensor=Mock(side_effect=gather)
                )
                output = sum_moe_tp_aligned(local, group)
                group.all_gather_into_tensor.assert_called_once()
                self.assertEqual(output.dtype, torch.bfloat16)
                outputs.append(output)
        for output in outputs:
            torch.testing.assert_close(output, torch.ones_like(output), atol=0, rtol=0)

    def test_empty_and_invalid_inputs_do_not_enter_collectives(self):
        group = SimpleNamespace(world_size=4, all_gather_into_tensor=Mock())
        empty = sum_moe_tp_aligned(torch.empty((2, 0, 32), dtype=torch.bfloat16), group)
        self.assertEqual(empty.shape, (0, 32))
        group.all_gather_into_tensor.assert_not_called()
        for value in (
            torch.zeros(2, 1, 32),
            torch.zeros(1, 1, 32, dtype=torch.bfloat16),
        ):
            with self.assertRaises(ValueError):
                sum_moe_tp_aligned(value, group)
        group.all_gather_into_tensor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
