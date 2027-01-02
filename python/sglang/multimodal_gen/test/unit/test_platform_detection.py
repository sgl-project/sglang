# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.multimodal_gen.runtime import platforms
from sglang.multimodal_gen.runtime.platforms.xpu import XpuPlatform


class NVMLUnavailableError(Exception):
    pass


class TestXpuMemory(unittest.TestCase):
    def test_device_query_clamp_fallback_and_cache(self):
        total = 16 << 30
        props = SimpleNamespace(total_memory=total)
        cases = (
            ("cross_process", 1 << 30, (3 << 30, total), None, 3.0),
            ("clamp_214_overreport", 10 << 30, (total, total), None, 6.0),
            (
                "sysman_runtime_error_fallback",
                4 << 30,
                None,
                RuntimeError("Sysman unavailable"),
                12.0,
            ),
        )
        for name, allocated, mem_info, side_effect, expected_gib in cases:
            for empty_cache in (True, False):
                with (
                    self.subTest(case=name, empty_cache=empty_cache),
                    patch.object(torch.xpu, "is_available", return_value=True),
                    patch.object(torch.xpu, "device_count", return_value=2),
                    patch.object(torch.xpu, "current_device", return_value=1),
                    patch.object(
                        torch.xpu, "get_device_properties", return_value=props
                    ),
                    patch.object(torch.xpu, "memory_allocated", return_value=allocated),
                    patch.object(
                        torch.xpu,
                        "mem_get_info",
                        return_value=mem_info,
                        side_effect=side_effect,
                    ) as mem_get_info,
                    patch.object(torch.xpu, "empty_cache") as clear_cache,
                ):
                    self.assertEqual(
                        XpuPlatform.get_available_gpu_memory(
                            1, empty_cache=empty_cache
                        ),
                        expected_gib,
                    )
                    mem_get_info.assert_called_once_with(1)
                    if empty_cache:
                        clear_cache.assert_called_once_with()
                    else:
                        clear_cache.assert_not_called()


class TestNvmlFreeMemory(unittest.TestCase):
    def test_reads_nvml_by_uuid_or_falls_back_to_the_cuda_query(self):
        cuda = importlib.import_module("sglang.multimodal_gen.runtime.platforms.cuda")
        pynvml = cuda.pynvml
        mig_off = (0, 0)
        mig_on = (pynvml.NVML_DEVICE_MIG_ENABLE, pynvml.NVML_DEVICE_MIG_ENABLE)
        not_supported = pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)
        unknown = pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)
        cases = (
            # name, integrated, mig mode, memory info error, expected GiB
            ("nvml", False, mig_off, None, 30.0),
            ("mig_query_not_supported", False, not_supported, None, 30.0),
            ("mig_enabled", False, mig_on, None, 12.0),
            ("nvml_error", False, mig_off, unknown, 12.0),
            ("integrated", True, mig_off, None, 12.0),
        )
        for name, integrated, mig_mode, memory_error, expected_gib in cases:
            with (
                self.subTest(case=name),
                patch.object(cuda, "_device_is_integrated", return_value=integrated),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(uuid="abc"),
                ),
                patch.object(pynvml, "nvmlInit"),
                patch.object(pynvml, "nvmlShutdown"),
                patch.object(
                    pynvml, "nvmlDeviceGetHandleByUUID", return_value="handle"
                ) as by_uuid,
                patch.object(
                    pynvml,
                    "nvmlDeviceGetMigMode",
                    **(
                        {"side_effect": mig_mode}
                        if isinstance(mig_mode, Exception)
                        else {"return_value": mig_mode}
                    ),
                ),
                patch.object(
                    pynvml,
                    "nvmlDeviceGetMemoryInfo",
                    return_value=SimpleNamespace(free=30 << 30),
                    side_effect=memory_error,
                ),
                patch.object(
                    cuda.NvmlCudaPlatform, "get_available_gpu_memory", return_value=12.0
                ) as cuda_query,
            ):
                platform = cuda.NvmlCudaPlatform()
                self.assertEqual(
                    platform.get_available_gpu_memory_without_context(1), expected_gib
                )
                if integrated:
                    by_uuid.assert_not_called()
                else:
                    by_uuid.assert_called_once_with("GPU-abc")
                if expected_gib == 30.0:
                    cuda_query.assert_not_called()
                else:
                    cuda_query.assert_called_once_with(device_id=1, empty_cache=False)


def _entry_point(name: str, result: str | None, dist: str | None = None):
    entry_point = MagicMock(name=f"entry_point_{name}")
    entry_point.name = name
    entry_point.value = f"test_plugin:{name}"
    entry_point.dist = SimpleNamespace(name=dist) if dist else None
    entry_point.load.return_value = MagicMock(return_value=result)
    return entry_point


class TestCudaPlatformDetection(unittest.TestCase):
    def test_torch_fallback_excludes_hip(self):
        cases = (
            ("6.0", None),
            (
                None,
                "sglang.multimodal_gen.runtime.platforms.cuda.CudaPlatform",
            ),
        )

        for hip_version, expected in cases:
            with (
                self.subTest(hip_version=hip_version),
                patch(
                    "sglang.multimodal_gen.runtime.platforms.pynvml.nvmlInit",
                    side_effect=NVMLUnavailableError,
                ),
                patch.object(os.path, "isfile", return_value=False),
                patch.object(os.path, "exists", return_value=False),
                patch.object(torch.version, "hip", hip_version, create=True),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=1),
            ):
                self.assertEqual(platforms.cuda_platform_plugin(), expected)


class TestRocmPlatformDetection(unittest.TestCase):
    def test_automatic_detection_when_amdsmi_unavailable(self):
        amdsmi_error = SimpleNamespace(
            amdsmi_init=MagicMock(side_effect=RuntimeError("initialization failed")),
        )
        for amdsmi in (None, amdsmi_error):
            with (
                self.subTest(amdsmi=amdsmi),
                patch.dict(os.environ, {"SGLANG_DIFFUSION_PLATFORM_OVERRIDE": ""}),
                patch.dict("sys.modules", {"amdsmi": amdsmi}),
                patch.object(platforms, "entry_points", return_value=[]),
                patch.dict(
                    platforms.builtin_platform_plugins,
                    {"mps": lambda: None, "xpu": lambda: None},
                ),
                patch.object(torch.version, "hip", "7.2", create=True),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "device_count", return_value=1),
            ):
                self.assertEqual(
                    platforms.resolve_current_platform_cls_qualname(),
                    "sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform",
                )

    def test_fallback_requires_a_hip_device(self):
        for hip_version, available, count in (
            (None, True, 1),
            ("7.2", False, 0),
            ("7.2", True, 0),
        ):
            with (
                self.subTest(hip_version=hip_version, available=available, count=count),
                patch.dict("sys.modules", {"amdsmi": None}),
                patch.object(torch.version, "hip", hip_version, create=True),
                patch.object(torch.cuda, "is_available", return_value=available),
                patch.object(torch.cuda, "device_count", return_value=count),
            ):
                self.assertIsNone(platforms.rocm_platform_plugin())

    def test_amdsmi_zero_devices_does_not_use_torch_fallback(self):
        amdsmi = SimpleNamespace(
            amdsmi_init=MagicMock(),
            amdsmi_get_processor_handles=MagicMock(return_value=[]),
            amdsmi_shut_down=MagicMock(),
        )
        with (
            patch.dict("sys.modules", {"amdsmi": amdsmi}),
            patch.object(torch.version, "hip", "7.2", create=True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
        ):
            self.assertIsNone(platforms.rocm_platform_plugin())

    def test_device_shares_host_memory_detects_integrated_and_strix_halo(self):
        rocm = importlib.import_module("sglang.multimodal_gen.runtime.platforms.rocm")
        cases = (
            ("discrete_mi350x", 0, "gfx950:sramecc+:xnack-", False),
            ("integrated_apu", 1, "gfx942:sramecc+:xnack-", True),
            ("strix_halo_fallback", 0, "gfx1151", True),
        )
        for name, is_integrated, gcn_arch, expected in cases:
            rocm._device_is_integrated.cache_clear()
            try:
                with (
                    self.subTest(case=name),
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(torch.cuda, "current_device", return_value=0),
                    patch.object(
                        torch.cuda,
                        "get_device_properties",
                        return_value=SimpleNamespace(
                            is_integrated=is_integrated, gcnArchName=gcn_arch
                        ),
                    ),
                ):
                    self.assertIs(
                        rocm.RocmPlatform.device_shares_host_memory(), expected
                    )
            finally:
                rocm._device_is_integrated.cache_clear()


class TestDiffusionPlatformPlugins(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            {"SGLANG_DIFFUSION_PLATFORM_OVERRIDE": ""},
        )
        self.env.start()
        self.addCleanup(self.env.stop)

        current_platform = platforms._current_platform
        current_selection = platforms._current_platform_selection
        self.addCleanup(setattr, platforms, "_current_platform", current_platform)
        self.addCleanup(
            setattr, platforms, "_current_platform_selection", current_selection
        )
        self._reset_current_platform()

    @patch.object(platforms, "entry_points")
    def test_selected_platform_records_its_distribution(self, entry_points):
        class _FakeOot(platforms.Platform):
            _enum = platforms.PlatformEnum.OOT
            device_name = "fake"
            device_type = "fake"

        cases = (("selected", "explicit override"), ("", "automatic discovery"))
        for override, description in cases:
            with (
                self.subTest(description=description),
                patch.object(platforms, "resolve_name", return_value=_FakeOot),
            ):
                self._reset_current_platform()
                entry_points.return_value = [
                    _entry_point("selected", "vendor.platform.Platform", "vendor-pkg"),
                    _entry_point("inactive", None, "other-pkg"),
                ]
                os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = override

                self.assertEqual(platforms.get_selected_platform_dist(), "vendor-pkg")
                self.assertIsInstance(platforms._current_platform, _FakeOot)

    def test_accessor_reports_no_distribution_for_a_builtin(self):
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "cpu"
        self._reset_current_platform()

        self.assertIsNone(platforms.get_selected_platform_dist())

    def _reset_current_platform(self):
        platforms._current_platform = None
        platforms._current_platform_selection = None

    @patch.object(platforms, "entry_points")
    def test_explicit_selection_loads_only_selected_plugin(self, entry_points):
        selected = _entry_point("selected", "vendor.platform.Platform")
        ignored = [
            _entry_point("duplicate", None),
            _entry_point("duplicate", None),
            _entry_point("cuda", "squatter.Platform"),
        ]
        entry_points.return_value = [selected, *ignored]
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "selected"

        self.assertEqual(
            platforms.resolve_current_platform_cls_qualname(),
            "vendor.platform.Platform",
        )
        selected.load.assert_called_once_with()
        for entry_point in ignored:
            entry_point.load.assert_not_called()

    @patch.object(platforms, "entry_points")
    def test_auto_detection_requires_one_active_plugin(self, entry_points):
        entry_points.return_value = [
            _entry_point("inactive", None),
            _entry_point("active", "vendor.platform.Platform"),
        ]
        self.assertEqual(
            platforms.resolve_current_platform_cls_qualname(),
            "vendor.platform.Platform",
        )

        entry_points.return_value = [
            _entry_point("first", "first.Platform"),
            _entry_point("second", "second.Platform"),
        ]
        with self.assertRaisesRegex(RuntimeError, "Multiple platform plugins"):
            platforms.resolve_current_platform_cls_qualname()

    @patch.object(platforms, "entry_points")
    def test_invalid_entry_point_names_fail_before_import(self, entry_points):
        cases = (
            ([_entry_point("same", None), _entry_point("same", None)], "", "unique"),
            (
                [_entry_point("same", None), _entry_point("same", None)],
                "same",
                "unique",
            ),
            ([_entry_point("XPU", None)], "", "built-in"),
        )
        for entries, selected, message in cases:
            with self.subTest(message=message):
                entry_points.return_value = entries
                os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = selected
                with self.assertRaisesRegex(RuntimeError, message):
                    platforms.resolve_current_platform_cls_qualname()
                for entry_point in entries:
                    entry_point.load.assert_not_called()

    @patch.object(platforms, "entry_points")
    def test_explicit_selection_requires_active_match(self, entry_points):
        cases = (
            ([], ValueError, "not found"),
            ([_entry_point("selected", None)], RuntimeError, "returned None"),
        )
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "selected"
        for entries, error_type, message in cases:
            with self.subTest(message=message):
                entry_points.return_value = entries
                with self.assertRaisesRegex(error_type, message):
                    platforms.resolve_current_platform_cls_qualname()

    def test_builtin_override_bypasses_plugin_selection(self):
        expected = {
            "cpu": "sglang.multimodal_gen.runtime.platforms.cpu.CpuPlatform",
            "cuda": "sglang.multimodal_gen.runtime.platforms.cuda.CudaPlatform",
            "rocm": "sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform",
            "mps": "sglang.multimodal_gen.runtime.platforms.mps.MpsPlatform",
            "npu": "sglang.multimodal_gen.runtime.platforms.npu.NPUPlatformBase",
            "musa": "sglang.multimodal_gen.runtime.platforms.musa.MusaPlatform",
            "xpu": "sglang.multimodal_gen.runtime.platforms.xpu.XpuPlatform",
        }

        for name, qualname in expected.items():
            with (
                self.subTest(name=name),
                patch.object(platforms, "entry_points") as entry_points,
            ):
                os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = name
                self.assertEqual(
                    platforms.resolve_current_platform_cls_qualname(),
                    qualname,
                )
                entry_points.assert_not_called()

    @patch.object(platforms, "entry_points", return_value=[])
    def test_xpu_keeps_automatic_detection_priority(self, _entry_points):
        xpu_qualname = "sglang.multimodal_gen.runtime.platforms.xpu.XpuPlatform"
        detectors = {
            "mps": MagicMock(return_value=None),
            "xpu": MagicMock(return_value=xpu_qualname),
            "rocm": MagicMock(return_value=None),
            "cuda": MagicMock(return_value=None),
            "npu": MagicMock(return_value=None),
            "musa": MagicMock(return_value=None),
            "cpu": MagicMock(return_value=None),
        }
        with patch.object(platforms, "builtin_platform_plugins", detectors):
            self.assertEqual(
                platforms.resolve_current_platform_cls_qualname(), xpu_qualname
            )
        detectors["mps"].assert_called_once_with()
        detectors["xpu"].assert_called_once_with()
        for name in ("rocm", "cuda", "npu", "musa", "cpu"):
            detectors[name].assert_not_called()

    @patch.object(platforms, "entry_points")
    def test_external_plugin_cannot_return_a_builtin_platform(self, entry_points):
        entry_points.return_value = [
            _entry_point(
                "selected",
                "sglang.multimodal_gen.runtime.platforms.cpu.CpuPlatform",
                "vendor-pkg",
            )
        ]
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "selected"

        with self.assertRaisesRegex(TypeError, "PlatformEnum.OOT"):
            platforms.get_selected_platform_dist()

        self.assertIsNone(platforms._current_platform)
        self.assertIsNone(platforms._current_platform_selection)

    def test_external_platform_identity_is_validated_before_publication(self):
        class BadPlatform(platforms.Platform):
            _enum = platforms.PlatformEnum.OOT
            device_name = "fake"
            device_type = "fake"

        selection = platforms._PlatformSelection(
            "vendor.BadPlatform", "selected", "vendor-pkg"
        )
        for attribute in ("device_name", "device_type"):
            with (
                self.subTest(attribute=attribute),
                patch.object(BadPlatform, attribute, " "),
                patch.object(
                    platforms, "_select_current_platform", return_value=selection
                ),
                patch.object(
                    platforms, "_load_platform_class", return_value=BadPlatform
                ),
                self.assertRaisesRegex(TypeError, attribute),
            ):
                platforms._resolve_current_platform()

            self.assertIsNone(platforms._current_platform)
            self.assertIsNone(platforms._current_platform_selection)

    @patch.object(platforms, "entry_points")
    def test_explicit_plugin_must_return_a_class_qualname(self, entry_points):
        entry_points.return_value = [_entry_point("selected", 42, "vendor-pkg")]
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "selected"

        with self.assertRaisesRegex(TypeError, "non-empty class qualname"):
            platforms.resolve_current_platform_cls_qualname()

    @patch.object(platforms, "entry_points")
    def test_a_failing_activation_is_not_downgraded_to_a_builtin(self, entry_points):
        # Skipping the plugin here would run the whole job on the wrong hardware.
        broken = _entry_point("broken", None)
        broken.load.return_value = MagicMock(
            side_effect=RuntimeError("vendor runtime is broken")
        )
        entry_points.return_value = [broken]

        with self.assertRaisesRegex(RuntimeError, "vendor runtime is broken"):
            platforms.resolve_current_platform_cls_qualname()


def test_use_aiter_accepts_every_declared_boolean_spelling(monkeypatch):
    """SGLANG_USE_AITER is a declared boolean: a spelling that turns AITER on in
    the LLM layers ("yes") must turn it on in the diffusion layers too."""
    import sglang.srt.utils as srt_utils
    from sglang.multimodal_gen.runtime.platforms import aiter

    with monkeypatch.context() as patched:
        patched.setenv("SGLANG_USE_AITER", "yes")
        patched.setattr(srt_utils, "is_hip", lambda: True)
        patched.setattr(srt_utils, "is_gfx95_supported", lambda: True)
        patched.setattr(srt_utils, "is_gfx1250_supported", lambda: False)
        try:
            assert importlib.reload(aiter).USE_AITER is True
        finally:
            patched.undo()
            importlib.reload(aiter)


if __name__ == "__main__":
    unittest.main()
