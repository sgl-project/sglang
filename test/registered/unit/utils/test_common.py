import io
import os
import subprocess
import sys
import unittest
from array import array
from unittest import mock

import numpy as np
import torch
from PIL import ExifTags, Image, ImageOps

import sglang.srt.utils.common as sglang_common
from sglang.srt.multimodal.media_io import _load_image, load_image
from sglang.srt.utils.common import cached_const_arange, flatten_arrays_to_int64_tensor
from sglang.srt.utils.device import (
    _get_device_sm_via_nvml,
    async_h2d_tensor,
    is_cuda,
    is_gfx95_supported,
    is_gfx115_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    is_hip,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestFlattenArraysToInt64Tensor(CustomTestCase):
    """`flatten_arrays_to_int64_tensor` is invoked by `prepare_for_extend`
    to build the per-batch input_ids tensor (pinned, async H2D) from a
    list of array.array('q') per-req get_fill_ids() slices. Tests the
    full matrix of (device, pin) the production code paths through.
    """

    DEVICES = ("cpu", "cuda")
    PIN_OPTIONS = (False, True)

    def _check(self, parts: list, expected: list[int]) -> None:
        for device in self.DEVICES:
            for pin in self.PIN_OPTIONS:
                with self.subTest(device=device, pin=pin):
                    out = flatten_arrays_to_int64_tensor(parts, device, pin)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    self.assertEqual(out.dtype, torch.int64)
                    self.assertEqual(out.device.type, device)
                    self.assertEqual(out.shape, (len(expected),))
                    self.assertEqual(out.cpu().tolist(), expected)

    def test_single_part(self):
        parts = [array("q", [1, 2, 3, 4, 5])]
        self._check(parts, [1, 2, 3, 4, 5])

    def test_multiple_parts(self):
        parts = [
            array("q", [10, 20, 30]),
            array("q", [100, 200]),
            array("q", [1000]),
        ]
        self._check(parts, [10, 20, 30, 100, 200, 1000])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestAsyncH2dTensor(CustomTestCase):
    """`async_h2d_tensor` moves host tensors to the device through pinned memory."""

    def test_copies_values_from_pageable_and_pinned_hosts(self):
        src = torch.arange(1024, dtype=torch.int64)
        for host in (src, src.pin_memory()):
            out = async_h2d_tensor(host, device=torch.device("cuda"))
            self.assertEqual(out.device.type, "cuda")
            self.assertTrue(torch.equal(out.cpu(), src))

    def test_device_tensor_stays_on_device(self):
        src = torch.arange(8, device="cuda")
        out = async_h2d_tensor(src, device=torch.device("cuda"))
        self.assertTrue(torch.equal(out, src))

    def test_copies_without_pinned_memory(self):
        src = torch.arange(16, dtype=torch.int64)
        with (
            mock.patch(
                "sglang.srt.utils.device.is_pin_memory_available", return_value=False
            ),
            mock.patch.object(
                torch.Tensor, "pin_memory", side_effect=AssertionError("pinned")
            ),
        ):
            out = async_h2d_tensor(src, device=torch.device("cuda"))
        self.assertTrue(torch.equal(out.cpu(), src))


class TestLoadImage(CustomTestCase):
    def test_corrupt_image_bytes_raise_value_error(self):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (10, 120, 200)).save(buf, format="PNG")
        valid_png = buf.getvalue()

        broken_chunk_png = bytearray(valid_png)
        idat_pos = broken_chunk_png.index(b"IDAT")
        broken_chunk_png[idat_pos - 1] -= 6

        img = _load_image(image_bytes=valid_png, gpu_image_decode=False)
        self.assertEqual(img.size, (16, 16))

        cases = [
            b"not an image",
            b"",
            valid_png[: len(valid_png) // 2],
            bytes(broken_chunk_png),
        ]
        for image_bytes in cases:
            with self.subTest(length=len(image_bytes)):
                with self.assertRaisesRegex(ValueError, "Could not decode image"):
                    _load_image(
                        image_bytes=image_bytes,
                        gpu_image_decode=False,
                    )


def _gradient_jpeg(size=(64, 32), mode="RGB", orientation=None) -> bytes:
    width, height = size
    x = np.linspace(0, 255, width, dtype=np.uint8)[None, :].repeat(height, axis=0)
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None].repeat(width, axis=1)
    img = Image.fromarray(np.stack([x, y, 255 - x], axis=-1), "RGB").convert(mode)
    kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = orientation
        kwargs["exif"] = exif
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, **kwargs)
    return buf.getvalue()


@unittest.skipUnless(is_cuda(), "GPU JPEG decoding requires CUDA")
class TestLoadImageGpuJpeg(CustomTestCase):
    def test_grayscale_jpeg_decodes_to_rgb(self):
        """Non-regression test for https://github.com/sgl-project/sglang/issues/44748.

        A grayscale JPEG must come back with 3 channels like every other image;
        a 1-channel tensor breaks stacking and RGB normalization downstream.
        """
        image, _ = load_image(_gradient_jpeg(mode="L"), gpu_image_decode=True)
        self.assertIsInstance(image, torch.Tensor)
        self.assertTrue(image.is_cuda)
        self.assertEqual(tuple(image.shape), (3, 32, 64))

    def test_exif_orientation_matches_pil(self):
        """Non-regression test for https://github.com/sgl-project/sglang/issues/33464 (GPU path).

        GPU and PIL decodes of the same photo must agree on its orientation.
        """
        data = _gradient_jpeg(size=(128, 64), orientation=6)
        image, _ = load_image(data, gpu_image_decode=True)
        reference = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        reference = torch.from_numpy(np.array(reference)).permute(2, 0, 1)

        self.assertIsInstance(image, torch.Tensor)
        self.assertEqual(image.shape, reference.shape)
        # nvJPEG and PIL upsample chroma differently (~1 mean abs diff here);
        # the opposite rotation is ~128 off.
        diff = (image.cpu().int() - reference.int()).abs().float().mean().item()
        self.assertLess(diff, 10.0)

    def test_decode_waits_for_work_queued_on_the_current_stream(self):
        """Non-regression test for https://github.com/sgl-project/sglang/issues/43075.

        The decoder may be handed memory that queued kernels still read; writing
        it before they run corrupts their results (e.g. NaN pixel_values).
        """
        data = _gradient_jpeg(size=(512, 512))
        num_bytes = 3 * 512 * 512
        values = (1, 2, 3, 4)
        expected = float(sum(value * num_bytes for value in values))

        landed_on_freed = 0
        for _ in range(10):
            victims = [
                torch.full((num_bytes,), value, dtype=torch.uint8, device="cuda")
                for value in values
            ]
            pointers = {victim.data_ptr() for victim in victims}
            torch.cuda.synchronize()

            torch.cuda._sleep(100_000_000)
            total = torch.zeros((), dtype=torch.float64, device="cuda")
            for victim in victims:
                total = total + victim.sum(dtype=torch.float64)
            victims.clear()

            image, _ = load_image(data, gpu_image_decode=True)
            self.assertIsInstance(image, torch.Tensor)
            landed_on_freed += image.data_ptr() in pointers
            torch.cuda.synchronize()
            self.assertEqual(float(total), expected)

        if not landed_on_freed:
            self.skipTest("the allocator never reused a freed block")


class _FakePynvml:
    """Records the NVML index it was asked for, so a test can tell which
    physical GPU the helper would have reported."""

    def __init__(self, capability=(9, 0)):
        self.capability = capability
        self.requested_index = None
        self.initialized = False

    def nvmlInit(self):
        self.initialized = True

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetHandleByIndex(self, index):
        self.requested_index = index
        return f"handle-{index}"

    def nvmlDeviceGetCudaComputeCapability(self, handle):
        return self.capability


class TestGetDeviceSmViaNvml(CustomTestCase):
    """The torch ordinal and the NVML index differ under CUDA_VISIBLE_DEVICES
    and MIG; without that mapping the helper must return None, not GPU 0."""

    def test_maps_the_torch_ordinal_to_the_nvml_index(self):
        fake = _FakePynvml(capability=(9, 0))
        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: 3, create=True
            ),
        ):
            self.assertEqual(_get_device_sm_via_nvml(), 90)
        self.assertEqual(fake.requested_index, 3)

    def test_returns_none_when_the_mapping_api_is_absent(self):
        fake = _FakePynvml()
        saved = torch.cuda.__dict__.pop("_get_nvml_device_index", None)
        try:
            with mock.patch.dict(sys.modules, {"pynvml": fake}):
                self.assertIsNone(_get_device_sm_via_nvml())
        finally:
            if saved is not None:
                torch.cuda._get_nvml_device_index = saved
        self.assertFalse(fake.initialized, "must not query NVML without the mapping")

    def test_returns_none_when_the_mapping_api_raises(self):
        fake = _FakePynvml()

        def boom(index):
            raise RuntimeError("no such device")

        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.object(torch.cuda, "_get_nvml_device_index", boom, create=True),
        ):
            self.assertIsNone(_get_device_sm_via_nvml())
        self.assertFalse(fake.initialized, "must not query NVML without the mapping")


class TestHipProbes(CustomTestCase):
    """These probes run at import time; a ROCm build with no visible GPU
    (CPU-only workers, routers) must get False instead of a CUDA init error."""

    PROBES = (
        is_hip,
        is_gfx95_supported,
        is_gfx115_supported,
        is_gfx942_supported,
        is_gfx1250_supported,
    )

    def setUp(self):
        for probe in self.PROBES:
            probe.cache_clear()
            self.addCleanup(probe.cache_clear)

    def test_arch_families(self):
        with (
            mock.patch.object(torch.version, "hip", "7.2.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties") as props,
        ):
            for arch, expected in (
                ("gfx942:sramecc+:xnack-", is_gfx942_supported),
                ("gfx950:sramecc+:xnack-", is_gfx95_supported),
                ("gfx1150", is_gfx115_supported),
                ("gfx1151", is_gfx115_supported),
                ("gfx1250", is_gfx1250_supported),
                ("gfx1100", None),
            ):
                props.return_value.gcnArchName = arch
                for probe in self.PROBES[1:]:
                    probe.cache_clear()
                    with self.subTest(arch=arch, probe=probe.__name__):
                        self.assertEqual(probe(), probe is expected)

    def test_returns_false_without_querying_the_device(self):
        def boom(device):
            raise RuntimeError("No CUDA GPUs are available")

        with (
            mock.patch.object(torch.version, "hip", "7.2.0"),
            mock.patch.object(torch.cuda, "is_available", lambda: False),
            mock.patch.object(torch.cuda, "get_device_properties", boom),
        ):
            for probe in self.PROBES:
                with self.subTest(probe=probe.__name__):
                    self.assertFalse(probe())


class TestDeclaredBoolEnvSpellings(CustomTestCase):
    """These variables are declared as ``EnvBool``, so ``yes`` must mean true
    wherever they are read, as it does for the other readers of ``envs``."""

    def test_torch_inference_mode_accepts_yes(self):
        # The flag is read once at import, so it needs a fresh interpreter.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from sglang.srt.utils import common\n"
                "print(common._ENABLE_TORCH_INFERENCE_MODE)",
            ],
            env={**os.environ, "SGLANG_ENABLE_TORCH_INFERENCE_MODE": "yes"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "True")


class TestCachedConstArange(CustomTestCase):
    """cached_const_arange must reuse bounded, capture-safe arange buffers."""

    def setUp(self):
        sglang_common._CONST_ARANGE_BUFFERS.clear()
        self.addCleanup(sglang_common._CONST_ARANGE_BUFFERS.clear)

    def test_same_key_reuses_tensor(self):
        first = cached_const_arange(16, dtype=torch.int32)
        second = cached_const_arange(16, dtype=torch.int32)
        self.assertIs(first, second)
        self.assertEqual(first.dtype, torch.int32)
        self.assertEqual(first.tolist(), list(range(16)))

    def test_cpu_string_and_device_share_key(self):
        first = cached_const_arange(12, dtype=torch.int32, device="cpu")
        second = cached_const_arange(12, dtype=torch.int32, device=torch.device("cpu"))
        self.assertEqual(
            first.untyped_storage().data_ptr(), second.untyped_storage().data_ptr()
        )

    def test_start_and_length_form_the_key(self):
        a = cached_const_arange(8, start=4, dtype=torch.int64)
        b = cached_const_arange(12, start=4, dtype=torch.int64)
        c = cached_const_arange(8, start=0, dtype=torch.int64)
        self.assertIsNot(a, b)
        self.assertNotEqual(
            a.untyped_storage().data_ptr(), c.untyped_storage().data_ptr()
        )
        self.assertEqual(a.tolist(), [4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(b.tolist(), list(range(4, 16)))

    def test_growth_keeps_old_buffers_alive_and_stays_bounded(self):
        small = cached_const_arange(8, dtype=torch.int32)
        old_ptr = small.data_ptr()
        large = cached_const_arange(1024, dtype=torch.int32)
        self.assertNotEqual(small.data_ptr(), large.data_ptr())
        self.assertEqual(small.tolist(), list(range(8)))
        self.assertEqual(large[-1].item(), 1023)
        reused = cached_const_arange(8, dtype=torch.int32)
        self.assertEqual(reused.data_ptr(), large.data_ptr())
        self.assertEqual(len(sglang_common._CONST_ARANGE_BUFFERS), 1)
        (buffers,) = sglang_common._CONST_ARANGE_BUFFERS.values()
        retained = sum(buf.numel() for buf in buffers)
        self.assertLessEqual(retained, 2 * 1024)
        self.assertEqual(buffers[0].data_ptr(), old_ptr)

    def test_many_growth_steps_stay_bounded(self):
        widths = range(1, 513)
        for width in widths:
            tensor = cached_const_arange(width, dtype=torch.int32)
            self.assertEqual(tensor.numel(), width)
            self.assertEqual(tensor[-1].item(), width - 1)
        (buffers,) = sglang_common._CONST_ARANGE_BUFFERS.values()
        self.assertLessEqual(sum(buf.numel() for buf in buffers), 4 * max(widths))
        self.assertEqual(buffers[-1].numel(), 512)

    def test_zero_length_is_empty(self):
        empty = cached_const_arange(0, dtype=torch.int32)
        self.assertEqual(empty.numel(), 0)
        self.assertEqual(empty.dtype, torch.int32)
        self.assertFalse(sglang_common._CONST_ARANGE_BUFFERS)

    def test_capture_created_buffer_is_not_cached(self):
        with mock.patch(
            "sglang.srt.utils.device.is_device_stream_capturing", return_value=True
        ):
            captured = cached_const_arange(16, dtype=torch.int32)
        self.assertEqual(captured.tolist(), list(range(16)))
        self.assertFalse(sglang_common._CONST_ARANGE_BUFFERS)
        second = cached_const_arange(16, dtype=torch.int32)
        self.assertIsNot(captured, second)
        self.assertTrue(sglang_common._CONST_ARANGE_BUFFERS)

    def test_accelerator_buffer_is_published_after_initialization(self):
        device = torch.device("cuda:0")
        real_arange = torch.arange
        cache_sizes_at_sync = []

        def cpu_arange(*args, **kwargs):
            kwargs["device"] = "cpu"
            return real_arange(*args, **kwargs)

        class _FakeStream:
            def synchronize(self):
                cache_sizes_at_sync.append(
                    (device, len(sglang_common._CONST_ARANGE_BUFFERS))
                )

        with (
            mock.patch.object(
                sglang_common, "_resolve_const_arange_device", return_value=device
            ),
            mock.patch(
                "sglang.srt.utils.device.is_device_stream_capturing", return_value=False
            ),
            mock.patch(
                "sglang.srt.utils.device.current_device_stream",
                return_value=_FakeStream(),
            ) as current_stream,
            mock.patch.object(sglang_common.torch, "arange", side_effect=cpu_arange),
        ):
            first = cached_const_arange(16, dtype=torch.int32)
            second = cached_const_arange(16, dtype=torch.int32)

        current_stream.assert_called_once_with(device)
        self.assertEqual(cache_sizes_at_sync, [(device, 0)])
        self.assertIs(first, second)
        self.assertEqual(first.tolist(), list(range(16)))
        self.assertEqual(len(sglang_common._CONST_ARANGE_BUFFERS), 1)

    def test_capture_created_buffer_is_not_synchronized(self):
        device = torch.device("cuda:0")
        real_arange = torch.arange

        def cpu_arange(*args, **kwargs):
            kwargs["device"] = "cpu"
            return real_arange(*args, **kwargs)

        with (
            mock.patch.object(
                sglang_common, "_resolve_const_arange_device", return_value=device
            ),
            mock.patch(
                "sglang.srt.utils.device.is_device_stream_capturing", return_value=True
            ),
            mock.patch.object(
                sglang_common, "_synchronize_const_arange_initialization"
            ) as sync_mock,
            mock.patch.object(sglang_common.torch, "arange", side_effect=cpu_arange),
        ):
            captured = cached_const_arange(16, dtype=torch.int32)

        sync_mock.assert_not_called()
        self.assertEqual(captured.tolist(), list(range(16)))
        self.assertFalse(sglang_common._CONST_ARANGE_BUFFERS)

    def test_cpu_and_meta_arange_do_not_query_device_stream(self):
        with mock.patch(
            "sglang.srt.utils.device.current_device_stream"
        ) as current_stream:
            cpu_out = cached_const_arange(8, dtype=torch.int32, device="cpu")
            meta_out = cached_const_arange(8, dtype=torch.int32, device="meta")

        self.assertEqual(cpu_out.tolist(), list(range(8)))
        self.assertEqual(tuple(meta_out.shape), (8,))
        self.assertEqual(meta_out.device.type, "meta")
        current_stream.assert_not_called()

    def test_narrow_int_dtype_does_not_overflow_power_of_two(self):
        res = cached_const_arange(28, start=100, dtype=torch.int8, device="cpu")
        self.assertEqual(res.tolist(), list(range(100, 128)))
        key = (100, torch.int8, torch.device("cpu"))
        buffers = sglang_common._CONST_ARANGE_BUFFERS[key]
        self.assertEqual(buffers[-1].numel(), 28)

    def test_torch_compile_skips_cache(self):
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            res = cached_const_arange(8, dtype=torch.int32, device="cpu")
        self.assertEqual(res.tolist(), list(range(8)))
        self.assertFalse(sglang_common._CONST_ARANGE_BUFFERS)

    def test_failed_initialization_sync_does_not_publish_buffer(self):
        device = torch.device("cuda:0")
        real_arange = torch.arange

        def cpu_arange(*args, **kwargs):
            kwargs["device"] = "cpu"
            return real_arange(*args, **kwargs)

        with (
            mock.patch.object(
                sglang_common, "_resolve_const_arange_device", return_value=device
            ),
            mock.patch(
                "sglang.srt.utils.device.is_device_stream_capturing", return_value=False
            ),
            mock.patch.object(
                sglang_common,
                "_synchronize_const_arange_initialization",
                side_effect=RuntimeError("sync failed"),
            ),
            mock.patch.object(sglang_common.torch, "arange", side_effect=cpu_arange),
        ):
            with self.assertRaisesRegex(RuntimeError, "sync failed"):
                cached_const_arange(16, dtype=torch.int32)

        self.assertFalse(sglang_common._CONST_ARANGE_BUFFERS)


if __name__ == "__main__":
    unittest.main()
