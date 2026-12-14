# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from sglang.kernels.ops.gemm.vidu_s3_w4a8 import unpack_w4a8_weight, w4a8_linear
from sglang.kernels.ops.moe.shuffle_weighted_sum import shuffle_weighted_sum
from sglang.kernels.ops.moe.vidu_s3_moe import (
    dispatch,
    grouped_w4a8_linear,
    try_grouped_fc2_tp2_sm90,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestViduS3MoE(CustomTestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
        "Native Vidu TP2 FC2 requires Hopper",
    )
    def test_tp2_fc2_matches_separately_rounded_slices(self):
        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
            GroupedW4A8Linear,
        )

        with torch.device("cuda"):
            layer = GroupedW4A8Linear(256, 512, 4096, slices=2)
        gen = torch.Generator(device="cuda").manual_seed(42)
        layer.weight.random_(0, 256, generator=gen)
        layer.group_scale.random_(1, 12, generator=gen)
        layer.channel_scale.uniform_(0.001, 0.01, generator=gen)
        layer.inv_smooth.uniform_(0.5, 1.5, generator=gen)
        weights = (
            layer.weight,
            layer.group_scale,
            layer.channel_scale,
            layer.inv_smooth,
        )
        # Hit all three dispatch tile sizes with empty experts, partial tiles
        # and a hot last expert. Inactive routes occupy padding in expert zero.
        for tokens in (37, 513, 1537):
            with self.subTest(tokens=tokens):
                ids = torch.randint(1, 128, (tokens, 8), device="cuda", generator=gen)
                ids[:, 0] = 255
                ids[0, 1] = -1
                routing = dispatch(ids, 256)
                x = torch.randn(
                    tokens * 8, 1024, device="cuda", dtype=torch.bfloat16, generator=gen
                )
                x[0].zero_()
                x[:, 512:] *= 16
                partials = [
                    grouped_w4a8_linear(part, *(w[i] for w in weights), routing)
                    for i, part in enumerate(x.chunk(2, dim=1))
                ]
                expected = (partials[0].float() + partials[1].float()).bfloat16()
                actual = try_grouped_fc2_tp2_sm90(x, *weights, routing)
                self.assertIsNotNone(actual)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        for unsupported in (x[:0], x[:, ::2], x.half()):
            self.assertIsNone(try_grouped_fc2_tp2_sm90(unsupported, *weights, routing))

    def test_dispatch_masks_inactive_routes(self):
        # The second token has no active expert. Large int64 IDs must not wrap
        # into a valid expert before the range check.
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                invalid = 2**32 if dtype == torch.int64 else 2
                ids = torch.tensor(
                    [[1, -1], [invalid, -1], [0, 1]], dtype=dtype, device="cuda"
                )
                routing = dispatch(ids, 2)
                active = (ids >= 0) & (ids < 2)
                reverse = routing.reverse_indices.long()
                torch.testing.assert_close(reverse < 0, ~active)
                torch.testing.assert_close(
                    routing.expert_indices[reverse[active]].long(), ids[active].long()
                )
                # Assign distinguishable values to both experts, including the
                # padding rows, and verify the public combine ignores padding.
                values = (
                    (1 + routing.expert_indices)
                    .to(torch.bfloat16)[:, None]
                    .expand(-1, 128)
                    .contiguous()
                )
                out = values.new_empty((3, 128))
                shuffle_weighted_sum(
                    values,
                    out,
                    routing.reverse_indices,
                    torch.ones_like(ids, dtype=torch.float32),
                )
                torch.testing.assert_close(
                    out, out.new_tensor([2, 0, 3])[:, None].expand_as(out)
                )
        with self.assertRaisesRegex(ValueError, "int32 or int64"):
            dispatch(ids.float(), 2)
        with self.assertRaisesRegex(ValueError, "positive"):
            dispatch(ids, 0)

    def test_grouped_w4a8_cancellation_with_uneven_experts(self):
        for k in (128, 4096):
            with self.subTest(k=k):
                self._check_grouped_w4a8_cancellation(k)

    def _check_grouped_w4a8_cancellation(self, k):
        tokens, experts, n = 129, 4, 513
        ids = torch.tensor([0] * 70 + [2] * 57 + [3] * 2, device="cuda")[:, None]
        routing = dispatch(ids, experts)
        x = torch.full((tokens, k), 127.0, device="cuda")
        x[:, -1] = torch.arange(tokens, device="cuda") % 128
        packed = torch.full(
            (experts, n, k // 2), 0x11, dtype=torch.uint8, device="cuda"
        )
        if k == 128:
            packed.fill_(0x91)
        else:
            packed[:, :, k // 4 :] = 0x99
        scales = torch.full(
            (experts, n, k // 16), 127, dtype=torch.uint8, device="cuda"
        )
        channels = (
            torch.arange(1, experts + 1, device="cuda", dtype=torch.float32)[:, None]
            .expand(experts, n)
            .contiguous()
        )
        channels[:, -1] *= 0.5
        # Every positive weight in the first half cancels its negative in the
        # second half, except at the modified last input. One expert is empty.
        expected = (127 - x[:, -1:]) * 127 * channels[ids[:, 0]]
        out = grouped_w4a8_linear(
            x,
            packed,
            scales,
            channels,
            torch.ones(experts, k, device="cuda"),
            routing,
            gather=True,
        )
        torch.testing.assert_close(
            out[routing.reverse_indices[:, 0].long()], expected, rtol=0, atol=0
        )
        unpacked = unpack_w4a8_weight(packed, scales, dtype=torch.int8)
        out_unpacked = grouped_w4a8_linear(
            x,
            packed,
            scales,
            channels,
            torch.ones(experts, k, device="cuda"),
            routing,
            gather=True,
            unpacked_weight=unpacked,
        )
        torch.testing.assert_close(
            out_unpacked[routing.reverse_indices[:, 0].long()], expected, rtol=0, atol=0
        )

    def test_dispatch_grouped_linear_and_combine_match_per_expert(self):
        gen = torch.Generator(device="cuda").manual_seed(47)
        experts, tokens, k, n = 4, 9, 135, 17
        x = torch.randn(tokens, k, device="cuda", generator=gen).bfloat16()
        packed = torch.randint(
            256, (experts, n, 128), device="cuda", dtype=torch.uint8, generator=gen
        )
        scales = torch.randint(
            1, 9, (experts, n, 16), device="cuda", dtype=torch.uint8, generator=gen
        )
        channels = torch.rand(experts, n, device="cuda", generator=gen)
        smooth = torch.rand(experts, 256, device="cuda", generator=gen) + 1
        indices = torch.stack(
            [torch.arange(tokens) % 3, (torch.arange(tokens) + 1) % 3], dim=1
        ).cuda()
        routing = dispatch(indices, experts)
        gate = torch.randn(tokens, 2, device="cuda", generator=gen).softmax(1)
        expected = [
            w4a8_linear(x, packed[e], scales[e], channels[e], smooth[e])
            for e in range(experts)
        ]
        expected = torch.stack(expected, dim=1)
        # Transposing the storage preserves values and shape but changes strides.
        strided = packed.transpose(0, 1).contiguous().transpose(0, 1)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            grouped_w4a8_linear(
                x, strided, scales, channels, smooth, routing, gather=True
            )
        with self.assertRaisesRegex(ValueError, "group_scale"):
            grouped_w4a8_linear(
                x, packed, scales[..., :-1], channels, smooth, routing, gather=True
            )
        with self.assertRaisesRegex(ValueError, "tile_offsets"):
            grouped_w4a8_linear(
                x,
                packed,
                scales,
                channels,
                smooth,
                routing._replace(tile_offsets=routing.tile_offsets.long()),
                gather=True,
            )
        by_slot = expected.gather(1, indices[..., None].expand(-1, -1, n))
        grouped = grouped_w4a8_linear(
            x, packed, scales, channels, smooth, routing, gather=True
        )
        torch.testing.assert_close(
            grouped[routing.reverse_indices.long()], by_slot, rtol=0, atol=0
        )
        unpacked = unpack_w4a8_weight(packed, scales, dtype=torch.int8)
        grouped_unpacked = grouped_w4a8_linear(
            x,
            packed,
            scales,
            channels,
            smooth,
            routing,
            gather=True,
            unpacked_weight=unpacked,
        )
        torch.testing.assert_close(
            grouped_unpacked[routing.reverse_indices.long()], by_slot, rtol=0, atol=0
        )
        combined = torch.zeros(tokens, n, device="cuda")
        for slot in range(2):
            combined = torch.addcmul(
                combined, by_slot[:, slot].float(), gate[:, slot, None]
            )
        output = grouped.new_empty((tokens, n))
        shuffle_weighted_sum(grouped, output, routing.reverse_indices, gate)
        torch.testing.assert_close(output, combined.bfloat16(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
