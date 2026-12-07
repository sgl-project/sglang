# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness and storage-lifetime checks for GPU RGB resampling."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.kernels.ops.mm.process.resize import (
    _upload,
    resize_rgb,
    torch_float_resize_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_PILLOW_FILTERS = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
}

# Odd sizes, up- and downscaling, one unchanged axis, single rows/columns,
# and a source taller than 100x its width (Pillow 12.2+ resizes those vertically first).
_SHAPES = [
    ((704, 1280), (480, 832)),
    ((480, 832), (704, 1280)),
    ((101, 73), (64, 96)),
    ((17, 31), (37, 21)),
    ((32, 32), (32, 32)),
    ((7, 9), (1, 1)),
    ((1, 1), (24, 40)),
    ((1, 43), (9, 17)),
    ((43, 1), (17, 9)),
    ((21, 17), (16, 16)),
    ((100, 101), (93, 93)),
    ((64, 64), (64, 100)),
    ((50, 64), (80, 64)),
    ((4000, 30), (3976, 28)),
]


def pillow_reference(
    array, height, width, *, filter="lanczos", crop=None, mean=None, std=None
):
    image = Image.fromarray(array)
    image = image.resize((width, height), _PILLOW_FILTERS[filter])
    if crop is not None:
        top, left, crop_h, crop_w = crop
        image = image.crop((left, top, left + crop_w, top + crop_h))
    array = np.asarray(image).copy()
    if mean is not None:
        array = (
            array.astype(np.float32) / 255.0 - np.asarray(mean, dtype=np.float32)
        ) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(array)


def torchvision_reference(array, height, width, *, filter):
    # torchvision resizes CPU uint8 bicubic (and bilinear on AVX2/AVX512/aarch64
    # hosts) with this integer interpolate call; unchanged sizes return the input.
    image = torch.from_numpy(array).permute(2, 0, 1)[None]
    if image.shape[-2:] != (height, width):
        image = F.interpolate(
            image,
            size=(height, width),
            mode=filter,
            align_corners=False,
            antialias=True,
        )
    return image[0].permute(1, 2, 0).contiguous()


def torch_float_reference(frames, size):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return torch.cat(
            [
                F.interpolate(
                    frame.permute(2, 0, 1)[None].float() / 255,
                    size=size,
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )
                for frame in frames
            ]
        )
    finally:
        torch.set_num_threads(threads)


def _patterns(rng, shape):
    random = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    checkerboard = ((np.indices(shape).sum(axis=0) % 2) * 255).astype(np.uint8)
    impulse = np.zeros((*shape, 3), dtype=np.uint8)
    impulse[shape[0] // 2, shape[1] // 2] = 255
    return {
        "random": random,
        "checkerboard": np.repeat(checkerboard[..., None], 3, axis=2),
        "impulse": impulse,
    }


_requires_torch_float_reference = unittest.skipUnless(
    torch_float_resize_supported(),
    "torch_float requires a supported ATen CPU reference",
)


class TestResizeRGB(CustomTestCase):
    def test_pillow_reference_matches_pillow(self):
        rng = np.random.default_rng(9843)
        for filter in _PILLOW_FILTERS:
            for source, target in _SHAPES:
                for pattern, array in _patterns(rng, source).items():
                    with self.subTest(
                        filter=filter, source=source, target=target, pattern=pattern
                    ):
                        output = resize_rgb(
                            torch.from_numpy(array).cuda(),
                            *target,
                            filter=filter,
                            reference="pillow",
                        )
                        expected = pillow_reference(array, *target, filter=filter)
                        self.assertTrue(torch.equal(output.cpu(), expected))
                        self.assertEqual(output.shape, (*target, 3))
                        self.assertEqual(output.dtype, torch.uint8)
                        self.assertTrue(output.is_contiguous())

    @_requires_torch_float_reference
    def test_torch_float_bilinear_fusions(self):
        rng = np.random.default_rng(81)
        normalize = dict(mean=(0.25, 0.5, 0.125), std=(0.5, 0.25, 0.75))
        round_pixels = dict(round_output_to_uint8_grid=True)
        pad = dict(pad=(2, 1, 0, 3))
        for source, size, options in (
            ((17, 31), (17, 31), normalize),
            ((21, 17), (16, 16), round_pixels | pad | normalize),
            ((7, 9), (18, 24), round_pixels),
            ((1, 11), (9, 11), {"pad": (2, 3)}),
            ((17, 7), (1, 1), pad),
        ):
            with self.subTest(source=source, size=size, options=options):
                # Slice the last two columns off each row to exercise padded strides.
                frames = torch.from_numpy(
                    rng.integers(
                        0, 256, (2, source[0], source[1] + 2, 3), dtype=np.uint8
                    )
                )
                images = frames.cuda()[:, :, :-2]
                expected = torch_float_reference(frames[:, :, :-2].contiguous(), size)
                if options.get("round_output_to_uint8_grid"):
                    expected = (expected * 255).round().clamp(0, 255) / 255
                if "pad" in options:
                    sides = options["pad"]
                    if len(sides) == 2:
                        bottom, right = sides
                        sides = (0, right, 0, bottom)
                    expected = F.pad(expected, sides)
                expected = expected.permute(0, 2, 3, 1)
                if "mean" in options:
                    expected = (
                        expected - torch.tensor(options["mean"])
                    ) / torch.tensor(options["std"])
                actual = resize_rgb(
                    images, *size, filter="bilinear", reference="torch_float", **options
                )
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    @_requires_torch_float_reference
    def test_torch_float_ignores_caller_thread_count(self):
        frames = torch.randint(
            256,
            (2, 256, 256, 3),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(73),
        )
        # At output row 3 the x86 DEFAULT reference lands exactly on 127.5.
        frames[1, :, :, 0] = 0
        frames[1, :4, :, 0] = 255
        size = (224, 224)
        expected = torch_float_reference(frames, size).permute(0, 2, 3, 1)
        images = frames.cuda()
        threads = torch.get_num_threads()
        try:
            for count in (1, 2):
                torch.set_num_threads(count)
                actual = resize_rgb(
                    images, *size, filter="bilinear", reference="torch_float"
                )
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        finally:
            torch.set_num_threads(threads)

    @_requires_torch_float_reference
    def test_torch_float_crop_padding_and_patch_output(self):
        frames = torch.arange(2 * 7 * 9 * 3, dtype=torch.uint8).reshape(2, 7, 9, 3)
        reference = torch_float_reference(frames, (6, 8))
        # Crop to 5x6, then pad to an 8x8 canvas; the 2x2 patches repeat twice.
        pixels = F.pad(reference[:, :, 1:6, 2:8], (1, 1, 2, 1))
        expected = (
            pixels.reshape(2, 3, 2, 2, 2, 2, 2, 2)
            .permute(0, 2, 5, 3, 6, 1, 4, 7)
            .unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
            .reshape(32, 24)
        )
        storage = torch.full((34, 24), float("nan"), device="cuda")
        out = storage[1:-1]
        actual = resize_rgb(
            frames.cuda(),
            6,
            8,
            filter="bilinear",
            reference="torch_float",
            crop=(1, 2, 5, 6),
            pad=(1, 1, 2, 1),
            patches=(2, 2, 2),
            out=out,
        )
        self.assertEqual(actual.data_ptr(), out.data_ptr())
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        self.assertTrue(storage[0].isnan().all() and storage[-1].isnan().all())

    def test_rgba_matches_pillow_premultiplied_resize(self):
        """RGBA resamples alpha-premultiplied values and divides them back out."""
        rng = np.random.default_rng(4096)
        for filter in _PILLOW_FILTERS:
            for source, target in _SHAPES:
                array = rng.integers(0, 256, (*source, 4), dtype=np.uint8)
                # Transparent and opaque regions take Pillow's no-divide branch.
                array[..., 3][rng.random(source) < 0.2] = 0
                array[..., 3][rng.random(source) < 0.2] = 255
                with self.subTest(filter=filter, source=source, target=target):
                    output = resize_rgb(
                        torch.from_numpy(array).cuda(),
                        *target,
                        filter=filter,
                        reference="pillow",
                    )
                    expected = Image.fromarray(array, "RGBA").resize(
                        target[::-1], _PILLOW_FILTERS[filter]
                    )
                    self.assertTrue(
                        torch.equal(output.cpu(), torch.from_numpy(np.array(expected)))
                    )
                    self.assertEqual(output.shape, (*target, 4))

    def test_pad_fills_lut_zero_in_navit_patches(self):
        """Padding is uint8 zero before the LUT, so padded pixels map to lut[c][0]."""
        rng = np.random.default_rng(14)
        patch = 14
        array = rng.integers(0, 256, (97, 61, 3), dtype=np.uint8)
        lut = torch.randn(3, 256)
        height, width, pad = 50, 33, (6, 9)
        output = resize_rgb(
            torch.from_numpy(array).cuda(),
            height,
            width,
            filter="bicubic",
            reference="pillow",
            pad=pad,
            lut=lut,
            patches=(patch, 1, 1),
        )
        padded = np.pad(
            pillow_reference(array, height, width, filter="bicubic").numpy(),
            ((0, pad[0]), (0, pad[1]), (0, 0)),
        )
        values = lut[torch.arange(3), torch.from_numpy(padded).long()]
        grid_h, grid_w = (height + pad[0]) // patch, (width + pad[1]) // patch
        expected = (
            values.reshape(grid_h, patch, grid_w, patch, 3)
            .permute(0, 2, 4, 1, 3)
            .reshape(grid_h * grid_w, 3 * patch * patch)
        )
        self.assertTrue(torch.equal(output.cpu(), expected))

    def test_torchvision_reference_matches_cpu_uint8_resize(self):
        """Torchvision's CPU uint8 weights carry int16 precision, not Pillow's 22 bits."""
        rng = np.random.default_rng(31)
        shapes = _SHAPES + [((2160, 3840), (2176, 3840)), ((1080, 1920), (1092, 1932))]
        for filter in ("bicubic", "bilinear"):
            for source, target in shapes:
                for pattern, array in _patterns(rng, source).items():
                    with self.subTest(
                        filter=filter, source=source, target=target, pattern=pattern
                    ):
                        output = resize_rgb(
                            torch.from_numpy(array).cuda(),
                            *target,
                            filter=filter,
                            reference="torchvision",
                        )
                        expected = torchvision_reference(array, *target, filter=filter)
                        self.assertTrue(torch.equal(output.cpu(), expected))

    def test_torchvision_reference_keeps_22_bit_weights_on_extreme_downscales(self):
        """Past ~256x downscaling torch's uint8 weights reach 22 bits; a 21-bit cap differs."""
        rng = np.random.default_rng(57)
        for source, target in (
            ((7168, 4), (28, 4)),
            ((4, 9000), (4, 35)),
            ((9000, 3), (35, 3)),
        ):
            edge = np.zeros((*source, 3), dtype=np.uint8)
            if source[0] > source[1]:
                edge[source[0] // 2 :] = 255
            else:
                edge[:, source[1] // 2 :] = 255
            random = rng.integers(0, 256, (*source, 3), dtype=np.uint8)
            for filter in ("bicubic", "bilinear"):
                for pattern, array in (("edge", edge), ("random", random)):
                    with self.subTest(
                        filter=filter, source=source, target=target, pattern=pattern
                    ):
                        output = resize_rgb(
                            torch.from_numpy(array).cuda(),
                            *target,
                            filter=filter,
                            reference="torchvision",
                        )
                        expected = torchvision_reference(array, *target, filter=filter)
                        self.assertTrue(torch.equal(output.cpu(), expected))

    def test_optional_fusions_match_resize_then_crop_and_normalize(self):
        """Crop uses full-resize coordinates; normalization is channel-specific."""
        rng = np.random.default_rng(139)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        # On Pillow 12.2+, the second source takes the vertical-first path. Crop and
        # normalization then run in the horizontal pass.
        for source, target, crop in (
            ((61, 93), (47, 101), (3, 5, 37, 71)),
            ((707, 6), (300, 5), (7, 1, 280, 3)),
        ):
            array = rng.integers(0, 256, (*source, 3), dtype=np.uint8)
            image = torch.from_numpy(array).cuda()
            for crop_option in (None, crop):
                for normalize in (False, True):
                    with self.subTest(
                        source=source, crop=crop_option, normalize=normalize
                    ):
                        options = dict(
                            crop=crop_option,
                            mean=mean if normalize else None,
                            std=std if normalize else None,
                        )
                        output = resize_rgb(
                            image,
                            *target,
                            filter="lanczos",
                            reference="pillow",
                            **options,
                        )
                        expected = pillow_reference(array, *target, **options)
                        self.assertTrue(torch.equal(output.cpu(), expected))
                        self.assertEqual(
                            output.dtype, torch.float32 if normalize else torch.uint8
                        )
                        self.assertTrue(output.is_contiguous())

    def test_lut_maps_resized_pixels_per_channel(self):
        rng = np.random.default_rng(5)
        array = rng.integers(0, 256, (45, 67, 3), dtype=np.uint8)
        image = torch.from_numpy(array).cuda()
        lut = torch.randn(3, 256, device="cuda")
        output = resize_rgb(
            image, 39, 50, filter="bicubic", reference="torchvision", lut=lut
        )
        pixels = torchvision_reference(array, 39, 50, filter="bicubic").long()
        expected = lut.cpu()[torch.arange(3), pixels]
        self.assertTrue(torch.equal(output.cpu(), expected))

    def test_patches_match_qwen2vl_patchify(self):
        """Fused layout equals HF Qwen2-VL patchify of the HWC result, per image."""
        rng = np.random.default_rng(77)
        patch, merge, temporal = 4, 2, 2
        for batch_size, (height, width) in ((1, (24, 40)), (3, (16, 8))):
            array = rng.integers(0, 256, (batch_size, 31, 45, 3), dtype=np.uint8)
            images = torch.from_numpy(array).cuda()
            lut = torch.randn(3, 256, device="cuda")
            options = dict(filter="bicubic", reference="torchvision", lut=lut)
            plain = resize_rgb(images, height, width, **options).permute(0, 3, 1, 2)
            grid_h, grid_w = height // patch, width // patch
            expected = (
                plain.reshape(
                    batch_size,
                    3,
                    grid_h // merge,
                    merge,
                    patch,
                    grid_w // merge,
                    merge,
                    patch,
                )
                .permute(0, 2, 5, 3, 6, 1, 4, 7)
                .unsqueeze(6)
                .expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
                .reshape(batch_size * grid_h * grid_w, 3 * temporal * patch * patch)
            )
            # Write into a slice of a larger buffer, as a multi-image caller does.
            storage = torch.full(
                (expected.shape[0] + 5, expected.shape[1]), float("nan"), device="cuda"
            )
            out = storage[2 : 2 + expected.shape[0]]
            result = resize_rgb(
                images,
                height,
                width,
                patches=(patch, merge, temporal),
                out=out,
                **options,
            )
            self.assertEqual(result.data_ptr(), out.data_ptr())
            self.assertTrue(torch.equal(out, expected))
            self.assertTrue(storage[:2].isnan().all() and storage[-3:].isnan().all())

    def test_padded_rows_and_borrowed_input_lifetime(self):
        rng = np.random.default_rng(72)
        array = rng.integers(0, 256, (61, 93, 3), dtype=np.uint8)
        storage = torch.empty((61, 110, 3), device="cuda", dtype=torch.uint8)
        borrowed = storage[:, :93]
        borrowed.copy_(torch.from_numpy(array))
        self.assertFalse(borrowed.is_contiguous())
        output = resize_rgb(borrowed, 40, 56, filter="lanczos", reference="pillow")
        # The output must own its pixels when a producer reuses its allocation.
        torch.cuda.current_stream().synchronize()
        borrowed.zero_()
        self.assertTrue(torch.equal(output.cpu(), pillow_reference(array, 40, 56)))

    def test_parameter_validation(self):
        image = torch.zeros((8, 8, 3), device="cuda", dtype=torch.uint8)
        options = dict(filter="lanczos", reference="pillow")
        for crop in ((0, 0, 9, 8), (-1, 0, 8, 8), (0, 0, 0, 8)):
            with self.subTest(crop=crop), self.assertRaises(ValueError):
                resize_rgb(image, 8, 8, crop=crop, **options)
        with self.assertRaises(ValueError):
            resize_rgb(
                image, 8, 8, mean=(0.5, 0.5, 0.5), std=(1.0, 0.0, 1.0), **options
            )
        for reference in ("pillow", "torchvision"):
            kwargs = dict(filter="bilinear", reference=reference)
            for extra, message in (
                (
                    {"round_output_to_uint8_grid": True},
                    "Omit round_output_to_uint8_grid",
                ),
                ({"pad": (0, 1, 1, 0)}, "accepts pad="),
            ):
                with (
                    self.subTest(reference=reference, extra=extra),
                    self.assertRaisesRegex(
                        ValueError, f"reference='{reference}'.*{message}"
                    ),
                ):
                    resize_rgb(image, 4, 4, **kwargs, **extra)
        for pad in ((0, 0, 1, -1), (1, 0, 2)):
            with self.subTest(pad=pad), self.assertRaisesRegex(ValueError, "pad"):
                resize_rgb(
                    image, 4, 4, filter="bilinear", reference="torch_float", pad=pad
                )
        lut = torch.zeros((3, 256), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "reference='torch_float'.*Omit lut"):
            resize_rgb(image, 4, 4, filter="bilinear", reference="torch_float", lut=lut)
        # Torchvision's CUDA path silently swaps Lanczos for bicubic; never do that.
        for filter, reference in (
            ("lanczos", "torchvision"),
            ("bicubic", "cv2"),
            ("bicubic", "torch_float"),
        ):
            with (
                self.subTest(filter=filter, reference=reference),
                self.assertRaises(ValueError),
            ):
                resize_rgb(image, 4, 4, filter=filter, reference=reference)
        with self.assertRaises(ValueError):
            resize_rgb(image, 6, 8, patches=(4, 2, 2), **options)
        with self.assertRaises(ValueError):
            resize_rgb(image, 8, 8, pad=(-1, 0), **options)
        rgba = torch.zeros((8, 8, 4), device="cuda", dtype=torch.uint8)
        for extra in (
            dict(filter="bicubic", reference="torchvision"),
            dict(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), **options),
            dict(pad=(0, 8), **options),
        ):
            with self.subTest(**extra), self.assertRaises(ValueError):
                resize_rgb(rgba, 4, 4, **extra)

    def test_tables_start_on_16_byte_boundaries(self):
        """Table views must not change Triton's pointer specialization with image size."""
        arrays = [np.arange(n, dtype=np.int32) for n in (5, 3, 6)]
        arrays.append(np.linspace(-1.0, 1.0, 21, dtype=np.float32).reshape(3, 7))
        views = _upload(arrays, torch.device("cuda"))
        for array, view in zip(arrays, views):
            self.assertEqual(view.data_ptr() % 16, 0)
            np.testing.assert_array_equal(view.cpu().numpy(), array.ravel())

    def test_batch_matches_independent_frames_with_padded_strides(self):
        """Batch offsets must not mix frames, including gaps between rows/images."""
        rng = np.random.default_rng(458)
        for batch_size in (1, 2, 5, 8):
            array = rng.integers(0, 256, (batch_size, 31, 47, 3), dtype=np.uint8)
            storage = torch.empty(
                (batch_size * 2, 35, 53, 3), device="cuda", dtype=torch.uint8
            )
            images = storage[::2, :31, :47]
            images.copy_(torch.from_numpy(array))
            for crop in (None, (2, 3, 17, 29)):
                for normalize in (False, True):
                    with self.subTest(
                        batch_size=batch_size, crop=crop, normalize=normalize
                    ):
                        options = dict(
                            crop=crop,
                            mean=(0.485, 0.456, 0.406) if normalize else None,
                            std=(0.229, 0.224, 0.225) if normalize else None,
                        )
                        output = resize_rgb(
                            images,
                            23,
                            39,
                            filter="lanczos",
                            reference="pillow",
                            **options,
                        )
                        expected = torch.stack(
                            [
                                pillow_reference(frame, 23, 39, **options)
                                for frame in array
                            ]
                        )
                        self.assertTrue(torch.equal(output.cpu(), expected))
                        self.assertTrue(output.is_contiguous())
                        self.assertEqual(
                            output.dtype, torch.float32 if normalize else torch.uint8
                        )


if __name__ == "__main__":
    unittest.main()
