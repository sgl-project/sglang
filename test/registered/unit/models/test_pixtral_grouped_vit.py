"""Pixtral ViT: grouped attention and the DP encoder must match the masked path.

With grouped attention (SGLANG_ENABLE_PIXTRAL_GROUPED_VIT) the Mistral-format
Pixtral ViT runs per image (same-size images batched, no mask) instead of one
attention over all images with a block-diagonal mask. Both compute the same
function, so on a small random-weight ViT in fp32 the grouped path must be taken,
agree with the masked path to rounding and keep the token order, and an item
with stacked images (B > 1) must keep the masked path. With --mm-enable-dp-encoder
each attention-TP rank encodes a share of the images; the all-gather must restore
every image in order.

    python -m pytest test/registered/unit/models/test_pixtral_grouped_vit.py -v
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.models.pixtral import (
    VisionEncoderArgs,
    VisionTransformer,
    _use_dp_vit_encoder,
    _use_grouped_vit_attention,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PATCH = 4

# (H, W) in pixels, multiples of PATCH. Covers one image, repeated sizes that
# share a group, and interleaved sizes whose output order must be restored.
SIZE_CASES = {
    "single": [(16, 24)],
    "same_size": [(16, 16)] * 3,
    "mixed_interleaved": [(16, 24), (8, 8), (16, 24), (24, 12), (8, 8)],
}


def _make_vit(grouped: bool) -> VisionTransformer:
    args = VisionEncoderArgs(
        hidden_size=64,
        num_channels=3,
        image_size=64,
        patch_size=PATCH,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        rope_theta=10000.0,
        image_token_id=10,
    )
    torch.manual_seed(0)
    return VisionTransformer(args, grouped_attention=grouped).float().eval()


class TestPixtralGroupedViT(CustomTestCase):
    def setUp(self):
        self.masked = _make_vit(grouped=False)
        self.grouped = _make_vit(grouped=True)
        self.grouped.load_state_dict(self.masked.state_dict())

    def _images(self, sizes, batch=1):
        gen = torch.Generator().manual_seed(1)
        return [torch.randn(batch, 3, h, w, generator=gen) for h, w in sizes]

    def test_matches_masked_path(self):
        for name, sizes in SIZE_CASES.items():
            with self.subTest(case=name), torch.no_grad():
                images = self._images(sizes)
                ref = self.masked(images)
                with mock.patch.object(
                    self.grouped,
                    "_forward_grouped",
                    wraps=self.grouped._forward_grouped,
                ) as spy:
                    out = self.grouped(images)
                spy.assert_called_once()
                n_tokens = sum((h // PATCH) * (w // PATCH) for h, w in sizes)
                self.assertEqual(out.shape, (1, n_tokens, 64))
                self.assertEqual(ref.shape, out.shape)
                torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    def test_stacked_images_keep_masked_path(self):
        images = self._images([(8, 8), (16, 8)], batch=2)
        self.grouped._forward_grouped = lambda *_: self.fail(
            "an item with B > 1 must not take the grouped path"
        )
        with torch.no_grad():
            out = self.grouped(images)
        self.assertEqual(out.shape, (2, 4 + 8, 64))

    def test_deterministic_inference_keeps_masked_path(self):
        # The grouped path's fused SDPA is not bitwise repeatable; deterministic mode must opt out.
        for env_on, deterministic, expected in (
            (True, False, True),
            (True, True, False),
            (False, False, False),
        ):
            bag = SimpleNamespace(
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=deterministic
                )
            )
            with (
                self.subTest(env=env_on, deterministic=deterministic),
                envs.SGLANG_ENABLE_PIXTRAL_GROUPED_VIT.override(env_on),
                mock.patch("sglang.srt.models.pixtral.get_exec", return_value=bag),
            ):
                self.assertIs(_use_grouped_vit_attention(), expected)


class _CapturingGroup:
    """attn_tp_group stand-in: records each rank's share, replays the full gather."""

    def __init__(self, world, shares=None):
        self.world = world
        self.shares = shares
        self.calls = []

    def all_gather(self, local, dim):
        assert dim == 0
        self.calls.append(local.clone())
        if self.shares is None:  # capture pass: the output is discarded
            return local.new_zeros((self.world * local.shape[0], *local.shape[1:]))
        return torch.cat(self.shares, dim=0)


class TestPixtralDPEncoder(CustomTestCase):
    def setUp(self):
        self.ref = _make_vit(grouped=False)
        self.dp = _make_vit(grouped=False)
        self.dp.dp_encoder = True
        self.dp.load_state_dict(self.ref.state_dict())

    def _run_rank(self, images, rank, group):
        parallel = SimpleNamespace(
            attn_tp_size=group.world, attn_tp_rank=rank, attn_tp_group=group
        )
        with (
            mock.patch("sglang.srt.models.pixtral.get_parallel", return_value=parallel),
            torch.no_grad(),
        ):
            return self.dp(images)

    def test_sharded_images_reassemble_in_order(self):
        cases = {
            # Uneven sizes force uneven shares and a padded gather.
            "2_ranks": (2, [(16, 24), (8, 8), (24, 12), (8, 16), (16, 24)]),
            # Fewer images than ranks: one rank's share is empty.
            "4_ranks_3_images": (4, [(16, 24), (8, 8), (24, 12)]),
        }
        for name, (world, sizes) in cases.items():
            gen = torch.Generator().manual_seed(2)
            images = [torch.randn(1, 3, h, w, generator=gen) for h, w in sizes]
            with torch.no_grad():
                ref = self.ref(images)
            # Each rank's share runs the masked or the grouped path.
            for grouped in (False, True):
                self.dp.grouped_attention = grouped
                shares = []
                for rank in range(world):
                    capture = _CapturingGroup(world)
                    self._run_rank(images, rank, capture)
                    shares += capture.calls
                for rank in range(world):
                    with self.subTest(case=name, grouped=grouped, rank=rank):
                        out = self._run_rank(
                            images, rank, _CapturingGroup(world, shares)
                        )
                        self.assertEqual(out.shape, ref.shape)
                        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    def test_single_image_is_not_sharded(self):
        group = _CapturingGroup(2)
        images = [torch.randn(1, 3, 16, 16)]
        out = self._run_rank(images, 1, group)
        self.assertEqual(group.calls, [])
        self.assertEqual(out.shape, (1, 16, 64))

    def test_dp_encoder_needs_flag_and_attention_tp(self):
        for flag, attn_tp_size, expected in (
            (True, 2, True),
            (True, 1, False),
            (False, 2, False),
        ):
            with (
                self.subTest(flag=flag, attn_tp_size=attn_tp_size),
                mock.patch(
                    "sglang.srt.models.pixtral.get_mm",
                    return_value=SimpleNamespace(mm_enable_dp_encoder=flag),
                ),
                mock.patch(
                    "sglang.srt.models.pixtral.get_parallel",
                    return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
                ),
            ):
                self.assertIs(_use_dp_vit_encoder(), expected)


if __name__ == "__main__":
    unittest.main()
