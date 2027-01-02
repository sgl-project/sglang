"""Grouped Pixtral ViT attention must match the masked path.

With grouped attention (SGLANG_ENABLE_PIXTRAL_GROUPED_VIT) the Mistral-format
Pixtral ViT runs per image (same-size images batched, no mask) instead of one
attention over all images with a block-diagonal mask. Both compute the same
function, so on a small random-weight ViT in fp32 the grouped path must be taken,
agree with the masked path to rounding and keep the token order, and an item
with stacked images (B > 1) must keep the masked path.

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


if __name__ == "__main__":
    unittest.main()
