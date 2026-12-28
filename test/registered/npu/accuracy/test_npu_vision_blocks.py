"""Exact BF16 contracts for the Ascend 910C and 950 vision paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=60, suite="nightly-acc-test-4-npu-a5", nightly=True)


@torch.inference_mode()
def _make_tower(test):
    from sglang.srt.hardware_backend.npu.dsv4.vision_tower import AscendViT
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.runtime_context import get_parallel

    args = SimpleNamespace(
        vision_dim=1024,
        vision_inter_dim=2816,
        vision_n_heads=16,
        vision_n_layers=1,
        vision_rope_theta=10000,
        vision_patch_size=14,
    )
    with (
        get_parallel().override(tp_group=None, tp_size=1),
        patch(
            "sglang.srt.layers.attention.vision.get_mm",
            return_value=SimpleNamespace(mm_attention_backend="ascend_attn"),
        ),
        set_default_torch_dtype(torch.bfloat16),
    ):
        tower = AscendViT(args).eval()
    # Parallel projections leave their weights uninitialized before loading.
    rng = torch.Generator().manual_seed(1214)
    for p in tower.parameters():
        if p.ndim == 2:
            p.normal_(std=p.shape[1] ** -0.5, generator=rng)
        elif p.dtype == torch.bfloat16:
            p.zero_()
    tower.npu()
    test.assertTrue(tower.can_pack_images())
    with tower.norm.register_forward_hook(lambda *args: None):
        test.assertFalse(tower.can_pack_images())
    return tower, args, rng


@torch.inference_mode()
def _check_packed_tower(test):
    tower, args, rng = _make_tower(test)
    # Short unequal grids can change the first MLP matmul on 910C.
    # Transposed grids have equal lengths but different rotary coordinates.
    for grids in (
        [(8, 8), (8, 16)],
        [(34, 46), (46, 34)],
        [(30, 34), (34, 46), (46, 34)],
    ):
        patches = [
            torch.randn(
                h * w,
                3 * args.vision_patch_size**2,
                dtype=torch.bfloat16,
                generator=rng,
            ).npu()
            for h, w in grids
        ]
        expected = tuple(tower(x, *grid) for x, grid in zip(patches, grids))
        actual = tower.forward_packed(patches, grids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _replay_shard(lengths, rows, *tensors):
    """Check each local contribution before supplying the reference peer rows."""
    reference = iter(tensors)

    def gather(local, *, out=None):
        full = next(reference)
        torch.testing.assert_close(local, full[rows], rtol=0, atol=0)
        return full if out is None else out.copy_(full)

    return SimpleNamespace(rows=rows, lengths=lengths, gather=Mock(side_effect=gather))


class TestNativeVision(unittest.TestCase):
    @torch.inference_mode()
    def test_native_shard_matches_full_image(self):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

        if not is_npu_arch22():
            self.skipTest("Only 910C exchanges native K/V")

        tower, args, rng = _make_tower(self)
        # The 2400 x 1700 grid has an uneven tail. A 1050 x 1050 grid also
        # catches output projection rounding changes on interior shards.
        for h, w, rank, packed in [(78, 110, 3, False), (75, 75, 1, True)]:
            with self.subTest(grid=(h, w), rank=rank):
                self._check_native_shard(tower, args, rng, h, w, rank, packed)

    def _check_native_shard(self, tower, args, rng, h, w, rank, packed):
        from sglang.srt.hardware_backend.npu.dsv4 import vision_tower
        from sglang.srt.hardware_backend.npu.dsv4.vision import _query_lengths

        patches = torch.randn(
            h * w, 3 * args.vision_patch_size**2, dtype=torch.bfloat16, generator=rng
        ).npu()
        lengths = _query_lengths(h * w, args.vision_dim, 4)
        start = sum(lengths[:rank])
        rows = slice(start, start + lengths[rank])
        inputs = tower.prepare_grids(((h, w),), patches.device)
        with (
            patch.object(vision_tower, "_attend", wraps=vision_tower._attend) as attend,
            patch.object(tower.norm, "forward", wraps=tower.norm.forward) as norm,
        ):
            expected = tower._run_blocks(patches, *inputs)
        _, _, k, v, *_ = attend.call_args.args
        kv = (k.flatten(1), v.flatten(1))
        if packed:
            kv = (torch.cat(kv, dim=1),)
        shard = _replay_shard(lengths, rows, *kv, norm.call_args.args[0])
        actual = tower._run_blocks(patches, *inputs, shard=shard)
        self.assertEqual(shard.gather.call_count, len(kv) + 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_rotary_matches_half_split_reference(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            _rotary_tables,
            _split_rotary,
        )
        from sglang.srt.models.deepseek_v41_vit import apply_rotary, get_vision_cos_sin

        rng = torch.Generator().manual_seed(1214)
        for h, w in ((17, 23), (78, 110)):
            with self.subTest(grid=(h, w)):
                cos, sin = get_vision_cos_sin(h, w, 32, 10000.0)
                cos, sin = cos.npu(), sin.npu()
                qkv = torch.randn(
                    h * w, 3, 16, 64, generator=rng, dtype=torch.bfloat16
                ).npu()
                q, k, v = qkv.unbind(1)
                q_out, k_out, v_out = _split_rotary(
                    qkv.flatten(1), q.shape[1], *_rotary_tables(cos, sin)
                )
                torch.testing.assert_close(v_out, v, rtol=0, atol=0)
                for x, actual in ((q, q_out), (k, k_out)):
                    torch.testing.assert_close(
                        actual, apply_rotary(x, cos, sin), rtol=0, atol=0
                    )

    @torch.inference_mode()
    def test_patch_order_and_rounding_without_resize(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            materialize_image_npu,
            normalize_patches,
        )

        # Include every byte value and cross both patch boundaries.
        p = 14
        h, w = 2 * p, 3 * p
        pixels = torch.arange(h * w * 3).to(torch.uint8).view(h, w, 3)
        plan = dict(height=h, width=w, resize_h=h, resize_w=w, patch_size=p)
        patches = torch.stack(
            [
                pixels[y : y + p, x : x + p].permute(2, 0, 1)
                for y in range(0, h, p)
                for x in range(0, w, p)
            ]
        )
        actual = materialize_image_npu(pixels.npu(), plan)
        torch.testing.assert_close(
            actual.cpu(), normalize_patches(patches), rtol=0, atol=0
        )

    @torch.inference_mode()
    def test_resized_patches_match_pillow(self):
        import numpy as np
        from PIL import Image

        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            IMAGE_PAD_VALUE,
            materialize_image_npu,
            normalize_patches,
            pack_rgb_patches,
        )

        # Cover both axes, one unchanged axis, and a padded RGB canvas with
        # a partial final word. Sharp edges exercise bicubic saturation.
        rng = np.random.default_rng(1214)
        for h, w in [(13, 19), (13, 31), (25, 19), (25, 31), (1, 1)]:
            with self.subTest(height=h, width=w):
                pixels = rng.integers(0, 2, (h, w, 3), dtype=np.uint8) * 255
                image = Image.fromarray(pixels).resize(
                    (19, 13), Image.Resampling.BICUBIC
                )
                canvas = Image.new("RGB", (21, 15), (IMAGE_PAD_VALUE,) * 3)
                canvas.paste(image, (1, 1))
                plan = dict(
                    height=15,
                    width=21,
                    top=1,
                    left=1,
                    resize_h=13,
                    resize_w=19,
                    patch_size=3,
                )
                expected = normalize_patches(
                    pack_rgb_patches(torch.from_numpy(np.array(canvas)), 3)
                )
                actual = materialize_image_npu(torch.from_numpy(pixels).npu(), plan)
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_resize_rounding_at_pixel_boundaries(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            _PIL_PRECISION_BITS,
            _PIL_ROUNDING_BIAS,
            _round_pixels,
        )

        # Probe both sides of each half-integer, including clipping to uint8.
        scale = 1 << _PIL_PRECISION_BITS
        edges = torch.arange(-1, 257, dtype=torch.int32) * scale - _PIL_ROUNDING_BIAS
        acc = edges[:, None] + torch.arange(-1, 2, dtype=torch.int32)
        expected = ((acc + _PIL_ROUNDING_BIAS) >> _PIL_PRECISION_BITS).clamp(0, 255)
        for arch22 in (False, True):
            actual = _round_pixels(acc.npu(), arch22)
            torch.testing.assert_close(actual.cpu(), expected.byte(), rtol=0, atol=0)

    @torch.inference_mode()
    def test_native_packed_norm_matches_independent_reductions(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import _vision_norm
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22
        from sglang.srt.models.deepseek_v41_vit import _rms_norm

        width = 1024
        rng = torch.Generator().manual_seed(1214)
        layer = _rms_norm(width).npu()
        layer.weight.copy_(torch.randn(width, generator=rng).npu())
        for sizes in ([512, 512], [513, 768, 769]):
            x = torch.randn(sum(sizes), width, generator=rng)
            x *= (torch.randn(x.shape, generator=rng) * 2.3).exp()
            x = x.bfloat16().npu()
            expected = torch.cat([layer(part) for part in x.split(sizes)])
            torch.testing.assert_close(
                _vision_norm(layer, x, None if is_npu_arch22() else sizes),
                expected,
                rtol=0,
                atol=0,
            )

    def test_native_packed_tower_matches_independent_images(self):
        _check_packed_tower(self)

    @torch.inference_mode()
    def test_byte_normalization(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            normalize_patches,
        )

        # Include both sides of the gray padding value and both endpoints.
        pixels = torch.arange(256, dtype=torch.uint8)
        expected = ((pixels.float() / 255 - 0.5) * 2).bfloat16()
        actual = normalize_patches(pixels.npu())
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
