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

from sglang.srt.multimodal.media_io import _load_image, load_image
from sglang.srt.platforms.cuda import (
    CudaDeviceMixin,
    get_cuda_device_capability_via_nvml,
    get_cuda_device_name_via_nvml,
)
from sglang.srt.platforms.sail import is_sail_available
from sglang.srt.utils.common import flatten_arrays_to_int64_tensor
from sglang.srt.utils.device import (
    _get_device_sm_via_nvml,
    async_h2d_tensor,
    get_device_capability,
    get_device_name,
    is_cuda,
    is_gfx95_supported,
    is_gfx115_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    is_hip,
    is_sail,
    is_sm120,
    is_sm121,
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

    def __init__(self, capability=(9, 0), name=b"NVIDIA H200", devices=None):
        if devices is None:
            devices = [(capability, name)]
        self.devices = list(devices)
        self.requested_index = None
        self.initialized = False

    def nvmlInit(self):
        self.initialized = True

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetCount(self):
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, index):
        if self.requested_index is None:
            self.requested_index = index
        return index

    def nvmlDeviceGetCudaComputeCapability(self, handle):
        return self.devices[handle % len(self.devices)][0]

    def nvmlDeviceGetName(self, handle):
        return self.devices[handle % len(self.devices)][1]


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

    def test_mixed_gpu_host_falls_back_without_uuid_or_pci_bus_order(self):
        fake = _FakePynvml(
            devices=[
                ((8, 9), b"NVIDIA L40S"),
                ((9, 0), b"NVIDIA H100"),
            ]
        )
        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: index, create=True
            ),
        ):
            os.environ.pop("CUDA_DEVICE_ORDER", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertIsNone(_get_device_sm_via_nvml())
            self.assertIsNone(get_cuda_device_name_via_nvml(0))

        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.dict(
                os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, clear=False
            ),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: 1, create=True
            ),
        ):
            self.assertEqual(_get_device_sm_via_nvml(), 90)
            self.assertEqual(get_cuda_device_name_via_nvml(0), "NVIDIA H100")

        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.dict(
                os.environ,
                {"CUDA_VISIBLE_DEVICES": "GPU-11111111-2222-3333-4444-555555555555"},
                clear=False,
            ),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: 1, create=True
            ),
        ):
            os.environ.pop("CUDA_DEVICE_ORDER", None)
            self.assertEqual(_get_device_sm_via_nvml(), 90)
            self.assertEqual(get_cuda_device_name_via_nvml(0), "NVIDIA H100")

    def test_homogeneous_multi_gpu_host_uses_nvml_without_pci_order(self):
        fake = _FakePynvml(
            devices=[
                ((10, 0), b"NVIDIA B200"),
                ((10, 0), b"NVIDIA B200"),
            ]
        )
        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: index, create=True
            ),
        ):
            os.environ.pop("CUDA_DEVICE_ORDER", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(_get_device_sm_via_nvml(), 100)
            self.assertEqual(get_cuda_device_name_via_nvml(0), "NVIDIA B200")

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


class TestNoEagerCudaInitViaNvml(CustomTestCase):
    """Import-time platform and device queries must not initialize torch.cuda
    when NVML can answer, so non-GPU processes and pre-fork launchers stay
    CUDA-context-free."""

    CACHED_PROBES = (is_sail_available, is_sail, is_sm120, is_sm121, is_cuda)

    def setUp(self):
        for probe in self.CACHED_PROBES:
            probe.cache_clear()
            self.addCleanup(probe.cache_clear)

    def test_probes_use_nvml_without_calling_torch_cuda_when_uninitialized(self):
        def boom(*args, **kwargs):
            raise AssertionError("torch.cuda query must not run when NVML succeeds")

        fake = _FakePynvml(capability=(12, 0), name=b"NVIDIA RTX PRO 6000")
        mixin = CudaDeviceMixin()
        with (
            mock.patch.dict(sys.modules, {"pynvml": fake}),
            mock.patch.object(torch.version, "cuda", "12.8"),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: index, create=True
            ),
            mock.patch.object(torch.cuda, "get_device_name", boom),
            mock.patch.object(torch.cuda, "get_device_capability", boom),
        ):
            self.assertFalse(is_sail_available())
            self.assertFalse(is_sail())
            self.assertEqual(get_cuda_device_name_via_nvml(0), "NVIDIA RTX PRO 6000")
            self.assertEqual(get_cuda_device_capability_via_nvml(0), (12, 0))
            self.assertEqual(get_device_name(0), "NVIDIA RTX PRO 6000")
            self.assertEqual(get_device_capability(0), (12, 0))
            self.assertEqual(mixin.get_device_name(0), "NVIDIA RTX PRO 6000")
            self.assertEqual(mixin.get_device_capability(0), (12, 0))
            self.assertTrue(is_sm120())
            self.assertFalse(is_sm121())

    def test_sail_detected_via_nvml_and_falls_back_when_nvml_unavailable(self):
        fake_sail = _FakePynvml(name=b"T-HEAD ZW-SAIL")
        with (
            mock.patch.dict(sys.modules, {"pynvml": fake_sail}),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.object(
                torch.cuda, "_get_nvml_device_index", lambda index: 0, create=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_name",
                side_effect=AssertionError("should not fall back when NVML answers"),
            ),
        ):
            self.assertTrue(is_sail_available())
            self.assertTrue(is_sail())

        for probe in (is_sail_available, is_sail):
            probe.cache_clear()
        with (
            mock.patch.dict(sys.modules, {"pynvml": None}),
            mock.patch.object(torch.version, "hip", None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.object(
                torch.cuda, "get_device_name", return_value="T-HEAD ZW-SAIL"
            ) as fallback_name,
        ):
            self.assertTrue(is_sail_available())
            self.assertTrue(is_sail())
            self.assertEqual(fallback_name.call_count, 1)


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


if __name__ == "__main__":
    unittest.main()
