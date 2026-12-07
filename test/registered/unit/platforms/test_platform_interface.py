"""
Unit tests for SGLang platform abstraction layer.

Tests DeviceMixin, SRTPlatform, PlatformEnum, CpuArchEnum, DeviceCapability,
and the platform discovery / lazy initialization mechanism.
"""

import os
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.platforms import _load_platform_class, _resolve_platform, interface
from sglang.srt.platforms import xpu as xpu_mod
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import (
    CpuArchEnum,
    DeviceMixin,
    PlatformEnum,
)
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.mps import MpsSRTPlatform
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform, is_sail_available
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# Helpers: factory functions to reduce boilerplate
# ---------------------------------------------------------------------------


def _make_device_mixin(enum, name, dtype):
    """Create a concrete DeviceMixin subclass for testing."""

    class M(DeviceMixin):
        _enum = enum
        device_name = name
        device_type = dtype

        def get_device_total_memory(self, device_id=0):
            return 10**9

        def get_current_memory_usage(self, device=None):
            return 5 * 10**8

    return M()


def _make_platform_ep(name, load_fn=None):
    """Create a mock entry point for platform plugins."""
    ep = MagicMock()
    ep.name = name
    if load_fn is not None:
        ep.load.return_value = load_fn
    else:
        ep.load.return_value = MagicMock()
    return ep


# ---------------------------------------------------------------------------
# DeviceCapability
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# DeviceMixin
# ---------------------------------------------------------------------------

# Platform identity test data: (enum, name, dtype, true_method)
_PLATFORM_IDENTITY = [
    (PlatformEnum.CUDA, "cuda", "cuda", "is_cuda"),
    (PlatformEnum.ROCM, "rocm", "hip", "is_rocm"),
    (PlatformEnum.CPU, "cpu", "cpu", "is_cpu"),
    (PlatformEnum.XPU, "xpu", "xpu", "is_xpu"),
    (PlatformEnum.MUSA, "musa", "musa", "is_musa"),
    (PlatformEnum.NPU, "npu", "npu", "is_npu"),
    (PlatformEnum.MLU, "mlu", "mlu", "is_mlu"),
    (PlatformEnum.TPU, "tpu", "tpu", "is_tpu"),
    (PlatformEnum.MPS, "mps", "mps", "is_mps"),
]

# is_cuda_alike test data: (enum, name, dtype, expected)
_CUDA_ALIKE = [
    (PlatformEnum.CUDA, "cuda", "cuda", True),
    (PlatformEnum.ROCM, "rocm", "hip", True),
    (PlatformEnum.MUSA, "musa", "musa", True),
    (PlatformEnum.MLU, "mlu", "mlu", False),
    (PlatformEnum.CPU, "cpu", "cpu", False),
    (PlatformEnum.NPU, "npu", "npu", False),
]


class TestDeviceMixin(CustomTestCase):
    """Tests for DeviceMixin base class."""

    def test_sail_detection_keeps_hip_context_uninitialized(self):
        with (
            patch.object(torch.version, "hip", "7.0"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_name") as get_device_name,
        ):
            self.assertFalse(is_sail_available.__wrapped__())
            self.assertFalse(is_sail.__wrapped__())
            get_device_name.assert_not_called()

    def test_platform_identity_methods(self):
        """Each platform type returns True for its identity method."""
        for enum_val, name, dtype, method in _PLATFORM_IDENTITY:
            with self.subTest(method=method, enum=enum_val.name):
                mixin = _make_device_mixin(enum_val, name, dtype)
                self.assertTrue(getattr(mixin, method)())

    def test_is_cuda_alike(self):
        """is_cuda_alike is True for CUDA/ROCM/MUSA, False otherwise."""
        for enum_val, name, dtype, expected in _CUDA_ALIKE:
            with self.subTest(enum=enum_val.name):
                mixin = _make_device_mixin(enum_val, name, dtype)
                self.assertEqual(mixin.is_cuda_alike(), expected)

    def test_is_out_of_tree(self):
        oot = _make_device_mixin(PlatformEnum.OOT, "custom", "custom")
        self.assertTrue(oot.is_out_of_tree())
        cuda = _make_device_mixin(PlatformEnum.CUDA, "cuda", "cuda")
        self.assertFalse(cuda.is_out_of_tree())

    @patch("platform.machine")
    def test_get_cpu_architecture(self, mock_machine):
        """get_cpu_architecture maps common strings to CpuArchEnum."""
        cases = [
            ("x86_64", CpuArchEnum.X86),
            ("amd64", CpuArchEnum.X86),
            ("i386", CpuArchEnum.X86),
            ("i686", CpuArchEnum.X86),
            ("X86_64", CpuArchEnum.X86),  # case insensitive
            ("arm64", CpuArchEnum.ARM),
            ("aarch64", CpuArchEnum.ARM),
            ("unknown_arch", CpuArchEnum.UNSPECIFIED),
        ]
        for machine_str, expected in cases:
            with self.subTest(machine=machine_str):
                mock_machine.return_value = machine_str
                self.assertEqual(DeviceMixin.get_cpu_architecture(), expected)


# ---------------------------------------------------------------------------
# SRTPlatform
# ---------------------------------------------------------------------------


class TestFlashInferAvailability(CustomTestCase):
    class OutOfTreePlatform(SRTPlatform):
        _enum = PlatformEnum.OOT

    class FlashInferPlatform(OutOfTreePlatform):
        capabilities = PlatformCapabilities(supports_flashinfer=True)

    def test_platform_capability_package_and_environment(self):
        from sglang.srt.runtime_context import get_platform
        from sglang.srt.utils import device

        cases = (
            (CudaSRTPlatform(), True, True, True),
            (self.OutOfTreePlatform(), True, True, False),
            (self.FlashInferPlatform(), True, True, True),
            (self.FlashInferPlatform(), False, True, False),
            (self.FlashInferPlatform(), True, False, False),
        )
        self.addCleanup(device.is_flashinfer_available.cache_clear)
        for platform, installed, enabled, expected in cases:
            with (
                self.subTest(
                    platform=type(platform).__name__,
                    installed=installed,
                    enabled=enabled,
                ),
                patch.object(device, "current_platform", platform),
                patch.object(
                    device, "find_spec", return_value=object() if installed else None
                ),
                patch.dict(
                    "os.environ", SGLANG_IS_FLASHINFER_AVAILABLE=str(int(enabled))
                ),
            ):
                device.is_flashinfer_available.cache_clear()
                self.assertEqual(device.is_flashinfer_available(), expected)
                self.assertEqual(get_platform().has_flashinfer, expected)

    def test_cuda_arch_export_uses_platform_identity(self):
        from sglang.srt.utils import device

        for probe in (device.is_cuda, device.is_flashinfer_available):
            probe.cache_clear()
            self.addCleanup(probe.cache_clear)

        cases = (
            (CudaSRTPlatform(), "9.0a"),
            (SailSRTPlatform(), "9.0a"),
            (self.FlashInferPlatform(), None),
        )
        for platform, expected in cases:
            with (
                self.subTest(platform=type(platform).__name__),
                patch.object(device, "current_platform", platform),
                patch.object(device, "find_spec", return_value=object()),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.version, "cuda", "12.8"),
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
                patch.dict(os.environ, SGLANG_IS_FLASHINFER_AVAILABLE="1"),
            ):
                device.is_flashinfer_available.cache_clear()
                os.environ.pop("FLASHINFER_CUDA_ARCH_LIST", None)
                self.assertTrue(device.is_cuda())
                self.assertTrue(device.is_flashinfer_available())
                device.set_cuda_arch()
                self.assertEqual(os.environ.get("FLASHINFER_CUDA_ARCH_LIST"), expected)


class TestNpuDeviceMixin(CustomTestCase):
    """Tests for NPU device operation defaults."""

    def setUp(self):
        # torch.device("npu", ...) requires the "npu" device type, which
        # torch_npu registers via the privateuse1 backend rename; CPU-only
        # builds lack it. Register it per-test so only this suite carries
        # the process-wide side effect.
        try:
            torch.utils.rename_privateuse1_backend("npu")
        except Exception:
            # Re-registration with a different name raises on some versions;
            # real NPU machines may have already renamed the backend.
            pass
        super().setUp()

    def test_seed_everything_none_seed_is_noop(self):
        mock_npu = MagicMock()
        with (
            patch.object(torch, "npu", mock_npu, create=True),
            patch("torch.manual_seed") as mock_torch_seed,
            patch("sglang.srt.platforms.device_mixin.np.random.seed") as mock_np_seed,
            patch("sglang.srt.platforms.device_mixin.random.seed") as mock_random_seed,
        ):
            NPUSRTPlatform.seed_everything(None)
        mock_random_seed.assert_not_called()
        mock_np_seed.assert_not_called()
        mock_torch_seed.assert_not_called()
        mock_npu.manual_seed_all.assert_not_called()


class TestCpuDeviceMixin(CustomTestCase):
    """Tests for CPU device operation defaults (covers both x86 and ARM)."""

    @patch("sglang.srt.platforms.cpu.psutil.virtual_memory")
    def test_default_get_current_memory_usage_is_system_used(self, mock_vm):
        mock_vm.return_value.total = 1000
        mock_vm.return_value.available = 300
        base = CpuSRTPlatform()
        # system-used == total - available (not per-process RSS)
        self.assertEqual(base.get_current_memory_usage(), 700.0)

    @patch("sglang.srt.platforms.cpu.psutil.virtual_memory")
    def test_memory_free_contract_yields_available(self, mock_vm):
        # The [Active] contract free = total - used must yield psutil.available.
        mock_vm.return_value.total = 1000
        mock_vm.return_value.available = 300
        base = CpuSRTPlatform()
        free = base.get_device_total_memory() - base.get_current_memory_usage()
        self.assertEqual(free, 300)

    def test_default_set_device_does_not_flip_default(self):
        base = CpuSRTPlatform()
        # Must not call torch.set_default_device — process-wide default stays put.
        before = torch.empty(0).device
        base.set_device(torch.device("cpu"))
        after = torch.empty(0).device
        self.assertEqual(before, after)

    @patch("platform.machine", return_value="aarch64")
    def test_cpu_arch_property_resolves_and_caches(self, mock_machine):
        base = CpuSRTPlatform()
        self.assertEqual(base.cpu_arch, CpuArchEnum.ARM)
        # cached_property: second access must not re-query platform.machine
        call_count = mock_machine.call_count
        self.assertEqual(base.cpu_arch, CpuArchEnum.ARM)
        self.assertEqual(mock_machine.call_count, call_count)


class TestLegacyKvPoolHookDeprecation(CustomTestCase):
    """get_kv_pool_cls() still serves platforms on the removed class hooks.

    get_{mha,mla,dsa}_kv_pool_cls were the out-of-tree contract before
    get_kv_pool_cls replaced them. An OOT platform pinned to an older sglang
    overrides them and nothing else, so dropping the hooks outright would
    silently build the CUDA-assuming in-tree pool on its device.
    """

    def test_legacy_hook_is_used_and_warns_once_per_kind(self):
        sentinel = type("VendorMHAPool", (), {})

        class LegacyPlatform(SRTPlatform):
            def get_mha_kv_pool_cls(self):
                return sentinel

        platform = LegacyPlatform()
        with self.assertLogs("sglang.srt.platforms.interface", "WARNING") as logs:
            self.assertIs(platform.get_kv_pool_cls(kind="mha"), sentinel)
        self.assertIn("get_mha_kv_pool_cls", logs.output[0])

        # The warning is per (class, hook); a hot path must not re-log it.
        with patch.object(interface.logger, "warning") as mock_warning:
            self.assertIs(platform.get_kv_pool_cls(kind="mha"), sentinel)
        mock_warning.assert_not_called()

    def test_kinds_without_a_legacy_hook_stay_none(self):
        class LegacyPlatform(SRTPlatform):
            def get_mha_kv_pool_cls(self):
                return type("VendorMHAPool", (), {})

        platform = LegacyPlatform()
        self.assertIsNone(platform.get_kv_pool_cls(kind="mla"))
        self.assertIsNone(platform.get_kv_pool_cls(kind="dsa"))

    def test_platform_on_neither_api_gets_the_in_tree_pool(self):
        base = SRTPlatform()
        for kind in ("mha", "mla", "dsa"):
            self.assertIsNone(base.get_kv_pool_cls(kind=kind))


class TestMpsDeviceMixin(CustomTestCase):
    """Tests for the built-in Apple MPS platform contract."""

    @patch("torch.mps.driver_allocated_memory")
    @patch("torch.mps.recommended_max_memory")
    def test_common_device_helpers_handle_mps_inline(
        self, mock_recommended, mock_driver
    ):
        """Handle MPS directly instead of using OOT dispatch."""
        from sglang.srt.utils import device as device_utils

        mock_recommended.return_value = 8 << 30
        mock_driver.return_value = 5 << 30

        with (
            patch.object(device_utils, "is_mps", return_value=True),
            patch.object(device_utils, "is_mlu", return_value=False),
            patch.object(device_utils, "is_cuda", return_value=False),
            patch.object(device_utils, "is_hip", return_value=False),
            patch.object(device_utils, "is_cpu", return_value=False),
            patch.object(device_utils, "is_npu", return_value=False),
            patch.object(device_utils, "is_musa", return_value=False),
            patch.object(device_utils, "is_habana_available", return_value=False),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch.xpu, "is_available", return_value=False),
            patch.object(torch.mps, "is_available", return_value=True),
            patch.object(torch.mps, "device_count", return_value=1),
            patch.object(device_utils, "empty_device_cache"),
            # The Linux CPU suite has no MPS device name.
            patch("torch.backends.mps.get_name", return_value="Apple M-series"),
            patch(
                "sglang.srt.hardware_backend.mlx.runtime.use_mlx",
                return_value=False,
            ),
        ):
            device_utils.get_device_count.cache_clear()
            device_utils.get_device.cache_clear()
            try:
                self.assertEqual(device_utils.get_device_memory_capacity("mps"), 8192)
                self.assertEqual(device_utils.get_device_name(), "Apple M-series")
                self.assertEqual(device_utils.get_device_count(), 1)
                self.assertEqual(device_utils.get_device(), "mps")
                self.assertEqual(device_utils.get_device(0), "mps:0")
                self.assertEqual(device_utils.get_compiler_backend(), "eager")

                # Metal headroom is the tighter limit.
                with patch.object(device_utils.psutil, "virtual_memory") as mock_vm:
                    mock_vm.return_value.available = 6 << 30
                    self.assertEqual(
                        device_utils.get_available_gpu_memory("mps", 0), 3.0
                    )

                    # Host memory can be the tighter limit.
                    mock_vm.return_value.available = 1 << 30
                    self.assertEqual(
                        device_utils.get_available_gpu_memory("mps", 0), 1.0
                    )

                    # Clamp negative Metal headroom.
                    mock_driver.return_value = 9 << 30
                    self.assertEqual(
                        device_utils.get_available_gpu_memory("mps", 0), 0.0
                    )
            finally:
                device_utils.get_device_count.cache_clear()
                device_utils.get_device.cache_clear()


class TestXpuAvailableMemory(CustomTestCase):
    """Regression tests for XpuSRTPlatform.get_available_memory."""

    def test_xpu_platform_memory_query_guards(self):
        total = 16 << 30
        props = MagicMock(total_memory=total)
        cases = (
            ("cross_process", 1 << 30, (3 << 30, total), None, 3 << 30),
            ("clamp_214_overreport", 10 << 30, (total, total), None, 6 << 30),
            (
                "sysman_runtime_error_fallback",
                4 << 30,
                None,
                RuntimeError("Sysman unavailable"),
                12 << 30,
            ),
            ("missing_query_fallback", 4 << 30, None, AttributeError(), 12 << 30),
        )

        for name, allocated, mem_info, side_effect, expected_free in cases:
            with (
                self.subTest(case=name),
                patch.object(torch.xpu, "is_available", return_value=True),
                patch.object(torch.xpu, "device_count", return_value=2),
                patch.object(torch.xpu, "current_device", return_value=1),
                patch.object(torch.xpu, "get_device_properties", return_value=props),
                patch.object(torch.xpu, "memory_allocated", return_value=allocated),
                patch.object(
                    torch.xpu,
                    "mem_get_info",
                    return_value=mem_info,
                    side_effect=side_effect,
                ) as mem_get_info,
            ):
                self.assertEqual(
                    XpuSRTPlatform().get_available_memory(1),
                    (expected_free, total),
                )
                mem_get_info.assert_called_once_with(1)


class TestPinMemoryAvailability(CustomTestCase):
    """Tests for common pin-memory helper dispatch through platforms."""

    def test_srt_platform_does_not_shadow_device_mixin_pin_memory_override(self):
        class M(DeviceMixin):
            def is_pin_memory_available(self, device=None):
                return device == "custom"

        class P(SRTPlatform, M):
            pass

        self.assertTrue(P().is_pin_memory_available(device="custom"))

    def test_device_mixin_can_precede_srt_platform_for_pin_memory_override(self):
        class M(DeviceMixin):
            def is_pin_memory_available(self, device=None):
                return device == "custom"

        class P(M, SRTPlatform):
            pass

        self.assertTrue(P().is_pin_memory_available(device="custom"))

    def test_common_wrapper_dispatches_to_current_platform_with_device(self):
        from sglang.srt.utils import device as device_utils

        class P(SRTPlatform):
            _enum = PlatformEnum.OOT
            device_name = "custom"
            device_type = "custom"

            def __init__(self):
                self.calls = []

            def is_pin_memory_available(self, device=None):
                self.calls.append(device)
                return True

        platform = P()
        device = torch.device("cuda", 0)
        with patch.object(device_utils, "current_platform", platform):
            self.assertTrue(device_utils.is_pin_memory_available(device))

        self.assertEqual(platform.calls, [device])

    def test_common_wrapper_dispatches_to_current_platform_without_device(self):
        from sglang.srt.utils import device as device_utils

        class P(SRTPlatform):
            _enum = PlatformEnum.OOT
            device_name = "custom"
            device_type = "custom"

            def __init__(self):
                self.calls = []

            def is_pin_memory_available(self, device=None):
                self.calls.append(device)
                return True

        platform = P()
        with patch.object(device_utils, "current_platform", platform):
            self.assertTrue(device_utils.is_pin_memory_available())

        self.assertEqual(platform.calls, [None])

    def test_oot_platform_without_override_uses_conservative_default(self):
        from sglang.srt.utils import device as device_utils

        class P(SRTPlatform):
            _enum = PlatformEnum.OOT
            device_name = "custom"
            device_type = "custom"

        with (
            patch.object(device_utils, "current_platform", P()),
            patch("torch.cuda.is_available", return_value=True) as mock_cuda_available,
        ):
            self.assertFalse(device_utils.is_pin_memory_available())

        mock_cuda_available.assert_not_called()


# ---------------------------------------------------------------------------
# Platform Discovery: _resolve_platform
# ---------------------------------------------------------------------------


class TestResolvePlatformWithEnv(CustomTestCase):
    """Tests for _resolve_platform when SGLANG_PLATFORM is set."""

    @patch("sglang.srt.platforms.entry_points")
    @patch("sglang.srt.platforms.envs")
    def test_selected_plugin_activates(self, mock_envs, mock_ep):
        """When SGLANG_PLATFORM matches an entry point, it activates that plugin."""
        mock_envs.SGLANG_PLATFORM.get.return_value = "my_hardware"
        plugin_fn = MagicMock(return_value="pkg.Mod:MyPlatform")
        mock_ep.return_value = [_make_platform_ep("my_hardware", plugin_fn)]
        with patch("sglang.srt.platforms._load_platform_class") as mock_load:
            mock_instance = MagicMock()
            mock_load.return_value = MagicMock(return_value=mock_instance)
            result = _resolve_platform()
            mock_load.assert_called_once_with("pkg.Mod:MyPlatform")
            self.assertEqual(result, mock_instance)

    @patch("sglang.srt.platforms.entry_points")
    @patch("sglang.srt.platforms.envs")
    def test_selected_plugin_not_found(self, mock_envs, mock_ep):
        """When SGLANG_PLATFORM names a nonexistent plugin, raise RuntimeError."""
        mock_envs.SGLANG_PLATFORM.get.return_value = "nonexistent"
        mock_ep.return_value = []
        with self.assertRaises(RuntimeError):
            result = _resolve_platform()

    @patch("sglang.srt.platforms.entry_points")
    @patch("sglang.srt.platforms.envs")
    def test_selected_plugin_hardware_unavailable(self, mock_envs, mock_ep):
        """When activate() returns None, hardware is not available."""
        mock_envs.SGLANG_PLATFORM.get.return_value = "my_hardware"
        plugin_fn = MagicMock(return_value=None)
        mock_ep.return_value = [_make_platform_ep("my_hardware", plugin_fn)]
        with self.assertRaises(RuntimeError):
            _resolve_platform()

    @patch("sglang.srt.platforms.entry_points")
    @patch("sglang.srt.platforms.envs")
    def test_selected_plugin_load_exception(self, mock_envs, mock_ep):
        """When ep.load() or activate() throws, exception is re-raised."""
        mock_envs.SGLANG_PLATFORM.get.return_value = "my_hardware"
        plugin_fn = MagicMock(side_effect=ImportError("missing dep"))
        mock_ep.return_value = [_make_platform_ep("my_hardware", plugin_fn)]
        with self.assertRaises(ImportError):
            _resolve_platform()

    @patch("sglang.srt.platforms.entry_points")
    @patch("sglang.srt.platforms.envs")
    def test_other_plugins_not_loaded(self, mock_envs, mock_ep):
        """When SGLANG_PLATFORM is set, other plugins are not imported."""
        mock_envs.SGLANG_PLATFORM.get.return_value = "target_hw"
        target_fn = MagicMock(return_value="pkg.Mod:TargetPlatform")
        other_ep = _make_platform_ep("other_hw")  # default load returns MagicMock
        target_ep = _make_platform_ep("target_hw", target_fn)
        mock_ep.return_value = [other_ep, target_ep]
        with patch("sglang.srt.platforms._load_platform_class") as mock_load:
            mock_load.return_value = MagicMock(return_value=MagicMock())
            _resolve_platform()
            # Only the target entry point should be loaded
            target_ep.load.assert_called_once()
            other_ep.load.assert_not_called()


class TestResolvePlatformAutoDiscover(CustomTestCase):
    """Tests for _resolve_platform auto-discovery when SGLANG_PLATFORM is not set."""

    @patch("sglang.srt.platforms.torch")
    def test_is_cuda_available_excludes_rocm(self, mock_torch):
        """ROCm exposes torch.cuda, but should not use the CUDA platform identity."""
        mock_torch.cuda.is_available.return_value = True
        mock_torch.version.hip = "6.0"

        import sglang.srt.platforms as plat_mod

        self.assertFalse(plat_mod._is_cuda_available())

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms.envs")
    def test_single_plugin_activates(self, mock_envs, mock_load):
        """When exactly one plugin activates, return its platform instance."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        plugin_fn = MagicMock(return_value="pkg.Mod:MyPlatform")
        mock_load.return_value = {"my_hw": (plugin_fn, "my-hw-dist")}
        with patch("sglang.srt.platforms._load_platform_class") as mock_resolve:
            mock_instance = MagicMock()
            mock_resolve.return_value = MagicMock(return_value=mock_instance)
            result = _resolve_platform()
            mock_resolve.assert_called_once_with("pkg.Mod:MyPlatform")
            self.assertEqual(result, mock_instance)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms._is_cuda_available")
    @patch("sglang.srt.platforms._is_cpu_available", return_value=False)
    @patch("sglang.srt.platforms.envs")
    def test_no_plugin_activates_cuda_fallback(
        self, mock_envs, _mock_is_cpu, mock_is_cuda_available, mock_load
    ):
        """When CUDA is available and no plugin activates, return CUDA defaults."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_is_cuda_available.return_value = True
        mock_load.return_value = {}
        result = _resolve_platform()
        self.assertIsInstance(result, CudaSRTPlatform)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms._is_mps_available", return_value=False)
    @patch("sglang.srt.platforms._is_cuda_available")
    @patch("sglang.srt.platforms._is_cpu_available", return_value=False)
    @patch("sglang.srt.platforms.envs")
    def test_no_plugin_no_cuda_activates_base_fallback(
        self,
        mock_envs,
        _mock_is_cpu,
        mock_is_cuda_available,
        _mock_is_mps_available,
        mock_load,
    ):
        """When no plugin or CUDA is available, return the abstract base platform."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_is_cuda_available.return_value = False
        mock_load.return_value = {}
        result = _resolve_platform()
        self.assertIsInstance(result, SRTPlatform)
        self.assertNotIsInstance(result, CudaSRTPlatform)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms._is_mps_available", return_value=True)
    @patch("sglang.srt.platforms._is_xpu_available", return_value=False)
    @patch("sglang.srt.platforms._is_rocm_available", return_value=False)
    @patch("sglang.srt.platforms._is_cuda_available", return_value=False)
    @patch("sglang.srt.platforms._is_cpu_available", return_value=False)
    @patch("sglang.srt.platforms.envs")
    def test_no_plugin_activates_mps_fallback(
        self,
        mock_envs,
        _mock_is_cpu,
        _mock_is_cuda,
        _mock_is_rocm,
        _mock_is_xpu,
        _mock_is_mps,
        mock_load,
    ):
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_load.return_value = {}
        self.assertIsInstance(_resolve_platform(), MpsSRTPlatform)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms.torch")
    @patch("sglang.srt.platforms._is_cpu_available", return_value=False)
    @patch("sglang.srt.platforms.envs")
    def test_no_plugin_rocm_does_not_activate_cuda_fallback(
        self, mock_envs, _mock_is_cpu, mock_torch, mock_load
    ):
        """ROCm exposes torch.cuda but must not use the CUDA fallback platform."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_torch.cuda.is_available.return_value = True
        mock_torch.version.hip = "6.0"
        mock_load.return_value = {}

        result = _resolve_platform()

        self.assertIsInstance(result, SRTPlatform)
        self.assertNotIsInstance(result, CudaSRTPlatform)

    def test_cpu_fallback_requires_the_cpu_install_or_legacy_flag(self):
        from sglang.srt.utils.device import is_cpu

        self.addCleanup(is_cpu.cache_clear)
        cases = [
            ("0", True, CpuSRTPlatform),
            ("1", False, CpuSRTPlatform),
            ("0", False, CudaSRTPlatform),
        ]
        for flag, cpu_installed, expected in cases:
            with (
                self.subTest(flag=flag, cpu_installed=cpu_installed),
                envs.SGLANG_PLATFORM.override(""),
                envs.SGLANG_USE_CPU_ENGINE.override(flag),
                patch("sglang.srt.platforms.distribution") as lookup,
                patch("sglang.srt.platforms.load_plugins_by_group", return_value={}),
                patch("sglang.srt.platforms._is_cuda_available", return_value=True),
                patch("sglang.srt.platforms.is_sail_available", return_value=False),
            ):
                if cpu_installed:
                    lookup.return_value = MagicMock(version="0.0.1")
                else:
                    lookup.side_effect = PackageNotFoundError("sglang-cpu")
                platform = _resolve_platform()
                self.assertIsInstance(platform, expected)
                is_cpu.cache_clear()
                with patch("sglang.srt.utils.device.current_platform", platform):
                    self.assertEqual(is_cpu(), expected is CpuSRTPlatform)

    def test_legacy_cpu_flag_does_not_override_active_platform_plugin(self):
        from sglang.srt.utils.device import is_cpu

        activate = MagicMock(return_value="plugin.Platform")
        with (
            envs.SGLANG_PLATFORM.override(""),
            envs.SGLANG_USE_CPU_ENGINE.override("1"),
            patch(
                "sglang.srt.platforms.load_plugins_by_group",
                return_value={"plugin": (activate, "plugin-dist")},
            ),
            patch(
                "sglang.srt.platforms._load_platform_class",
                return_value=CudaSRTPlatform,
            ),
        ):
            platform = _resolve_platform()
        self.assertIsInstance(platform, CudaSRTPlatform)
        is_cpu.cache_clear()
        self.addCleanup(is_cpu.cache_clear)
        with patch("sglang.srt.utils.device.current_platform", platform):
            self.assertFalse(is_cpu())

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms._is_cuda_available")
    @patch("sglang.srt.platforms._is_cpu_available")
    @patch("sglang.srt.platforms.envs")
    def test_no_plugin_cpu_engine_enabled_activates_cpu_fallback(
        self, mock_envs, mock_is_cpu, mock_is_cuda, mock_load
    ):
        """SGLANG_USE_CPU_ENGINE=1 + no plugins → CpuSRTPlatform."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_is_cpu.return_value = True
        mock_is_cuda.return_value = False
        mock_load.return_value = {}
        result = _resolve_platform()
        self.assertIsInstance(result, CpuSRTPlatform)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms._is_cuda_available")
    @patch("sglang.srt.platforms._is_cpu_available")
    @patch("sglang.srt.platforms.envs")
    def test_cpu_engine_wins_over_cuda(
        self, mock_envs, mock_is_cpu, mock_is_cuda, mock_load
    ):
        """When both CPU engine and CUDA are available, explicit opt-in wins."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_is_cpu.return_value = True
        mock_is_cuda.return_value = True
        mock_load.return_value = {}
        result = _resolve_platform()
        self.assertIsInstance(result, CpuSRTPlatform)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms._is_cuda_available")
    @patch("sglang.srt.platforms._is_cpu_available")
    @patch("sglang.srt.platforms.envs")
    def test_no_plugin_cpu_engine_disabled_prefers_cuda(
        self, mock_envs, mock_is_cpu, mock_is_cuda, mock_load
    ):
        """Regression: CPU opt-out leaves the existing CUDA fallback path intact."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        mock_is_cpu.return_value = False
        mock_is_cuda.return_value = True
        mock_load.return_value = {}
        result = _resolve_platform()
        self.assertIsInstance(result, CudaSRTPlatform)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms.envs")
    def test_multiple_plugins_activate_raises(self, mock_envs, mock_load):
        """When multiple plugins activate, raise RuntimeError."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        fn1 = MagicMock(return_value="pkg1.Mod:Platform1")
        fn2 = MagicMock(return_value="pkg2.Mod:Platform2")
        mock_load.return_value = {"hw1": (fn1, "hw1-dist"), "hw2": (fn2, "hw2-dist")}
        with self.assertRaises(RuntimeError):
            _resolve_platform()

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms.envs")
    def test_plugin_exception_does_not_crash(self, mock_envs, mock_load):
        """When a plugin's activate() throws, it is skipped, others continue."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        bad_fn = MagicMock(side_effect=RuntimeError("broken"))
        good_fn = MagicMock(return_value="pkg.Mod:GoodPlatform")
        mock_load.return_value = {
            "bad": (bad_fn, "bad-dist"),
            "good": (good_fn, "good-dist"),
        }
        with patch("sglang.srt.platforms._load_platform_class") as mock_resolve:
            mock_instance = MagicMock()
            mock_resolve.return_value = MagicMock(return_value=mock_instance)
            result = _resolve_platform()
            mock_resolve.assert_called_once_with("pkg.Mod:GoodPlatform")
            self.assertEqual(result, mock_instance)

    @patch("sglang.srt.platforms.load_plugins_by_group")
    @patch("sglang.srt.platforms.envs")
    def test_plugin_returns_none_is_skipped(self, mock_envs, mock_load):
        """When a plugin's activate() returns None, it is skipped (hardware unavailable)."""
        mock_envs.SGLANG_PLATFORM.get.return_value = ""
        none_fn = MagicMock(return_value=None)
        good_fn = MagicMock(return_value="pkg.Mod:GoodPlatform")
        mock_load.return_value = {
            "unavailable": (none_fn, "unavail-dist"),
            "good": (good_fn, "good-dist"),
        }
        with patch("sglang.srt.platforms._load_platform_class") as mock_resolve:
            mock_instance = MagicMock()
            mock_resolve.return_value = MagicMock(return_value=mock_instance)
            result = _resolve_platform()
            # Only the good plugin activated; single activation succeeds
            mock_resolve.assert_called_once_with("pkg.Mod:GoodPlatform")


# ---------------------------------------------------------------------------
# Platform Discovery: _load_platform_class
# ---------------------------------------------------------------------------


class TestLoadPlatformClass(CustomTestCase):
    """Tests for _load_platform_class qualname resolution."""

    @patch("sglang.srt.platforms.pkgutil.resolve_name")
    def test_valid_subclass(self, mock_resolve):
        """Valid SRTPlatform subclass resolves successfully."""
        mock_resolve.return_value = type("MyPlatform", (SRTPlatform,), {})
        result = _load_platform_class("pkg.Mod:MyPlatform")
        self.assertTrue(issubclass(result, SRTPlatform))

    @patch("sglang.srt.platforms.pkgutil.resolve_name")
    def test_non_subclass_raises_type_error(self, mock_resolve):
        """Non-SRTPlatform class raises TypeError."""
        mock_resolve.return_value = str
        with self.assertRaises(TypeError):
            _load_platform_class("builtins.str")

    @patch("sglang.srt.platforms.pkgutil.resolve_name")
    def test_non_type_raises_type_error(self, mock_resolve):
        """Non-type object raises TypeError."""
        mock_resolve.return_value = "not a class"
        with self.assertRaises(TypeError):
            _load_platform_class("something")


# ---------------------------------------------------------------------------
# Platform Discovery: current_platform lazy init
# ---------------------------------------------------------------------------


class TestCurrentPlatformLazyInit(CustomTestCase):
    """Tests for current_platform lazy initialization via module __getattr__."""

    def setUp(self):
        """Reset module-level cache before each test."""
        import sglang.srt.platforms as plat_mod

        self._saved_platform = plat_mod._current_platform
        plat_mod._current_platform = None

    def tearDown(self):
        """Restore original _current_platform after each test."""
        import sglang.srt.platforms as plat_mod

        plat_mod._current_platform = self._saved_platform

    @patch("sglang.srt.platforms._resolve_platform")
    def test_first_access_triggers_resolve(self, mock_resolve):
        """First access to current_platform calls _resolve_platform."""
        mock_instance = MagicMock(spec=SRTPlatform)
        mock_resolve.return_value = mock_instance
        import sglang.srt.platforms as plat_mod

        result = plat_mod.current_platform
        mock_resolve.assert_called_once()
        self.assertEqual(result, mock_instance)

    @patch("sglang.srt.platforms._resolve_platform")
    def test_subsequent_access_uses_cache(self, mock_resolve):
        """Subsequent accesses return cached instance without re-resolving."""
        mock_instance = MagicMock(spec=SRTPlatform)
        mock_resolve.return_value = mock_instance
        import sglang.srt.platforms as plat_mod

        _ = plat_mod.current_platform
        _ = plat_mod.current_platform
        mock_resolve.assert_called_once()

    def test_other_attribute_raises_error(self):
        """Accessing non-existent module attribute raises AttributeError."""
        import sglang.srt.platforms as plat_mod

        with self.assertRaises(AttributeError):
            _ = plat_mod.nonexistent_attribute


_TRANSPORT_PLATFORMS = (
    CudaSRTPlatform,
    RocmSRTPlatform,
    MusaSRTPlatform,
    SailSRTPlatform,
    NPUSRTPlatform,
)
_NO_TRANSPORT_PLATFORMS = (
    CpuSRTPlatform,
    MluSRTPlatform,
    MpsSRTPlatform,
)


class TestWeightCachePlatformHooks(CustomTestCase):
    def test_platforms_the_daemon_served_before_still_declare_a_transport(self):
        for platform_cls in _TRANSPORT_PLATFORMS:
            self.assertTrue(
                platform_cls().weight_cache_transports(),
                f"{platform_cls.__name__} would lose the weight cache daemon",
            )

    def test_platforms_without_a_transport_declare_none(self):
        for platform_cls in _NO_TRANSPORT_PLATFORMS:
            self.assertEqual(platform_cls().weight_cache_transports(), ())

    def test_a_device_opts_in_by_overriding_the_hook(self):
        class FakeCpu(CpuSRTPlatform):
            def weight_cache_transports(self):
                return ("torch_ipc",)

        self.assertEqual(CpuSRTPlatform().weight_cache_transports(), ())
        self.assertEqual(FakeCpu().weight_cache_transports(), ("torch_ipc",))

    def test_xpu_declares_vmm_fd_only_when_the_driver_can_share_memory(self):
        """The Level Zero spec documents dma-buf export for zeMemAlloc*
        allocations, not the zePhysicalMemCreate ones vmm_fd shares, so the
        driver is probed instead of assumed: a daemon that started on a driver
        without it would fail partway through its export. XPU never declares
        torch_ipc, since torch-xpu registers no storage reducer."""
        from sglang.srt.platforms import xpu as xpu_platform

        for reason, expected in ((None, ("vmm_fd",)), ("no dma-buf fd", ())):
            with (
                self.subTest(reason=reason),
                patch.object(
                    xpu_platform, "_weight_cache_vmm_unsupported_reason", lambda: reason
                ),
            ):
                self.assertEqual(XpuSRTPlatform().weight_cache_transports(), expected)

    def test_cuda_alike_platforms_reject_expandable_segments(self):
        for platform_cls in _TRANSPORT_PLATFORMS:
            for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
                with self.subTest(platform=platform_cls.__name__, var=var):
                    with patch.dict(
                        "os.environ",
                        {var: "max_split_size_mb:128,expandable_segments:True"},
                        clear=True,
                    ):
                        with self.assertRaises(RuntimeError) as ctx:
                            platform_cls().validate_weight_cache_allocator()
                        self.assertIn("expandable_segments", str(ctx.exception))

    def test_allocator_check_accepts_exportable_configs(self):
        for conf in (
            {},
            {"PYTORCH_CUDA_ALLOC_CONF": ""},
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"},
            {"PYTORCH_ALLOC_CONF": "max_split_size_mb:128"},
        ):
            with self.subTest(conf=conf):
                with patch.dict("os.environ", conf, clear=True):
                    CudaSRTPlatform().validate_weight_cache_allocator()

    def test_allocator_check_is_overridable(self):
        class FakeXpu(XpuSRTPlatform):
            def validate_weight_cache_allocator(self):
                pass

        with patch.dict(
            "os.environ", {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}, clear=True
        ):
            with self.assertRaises(RuntimeError):
                XpuSRTPlatform().validate_weight_cache_allocator()
            FakeXpu().validate_weight_cache_allocator()

    def test_a_platform_without_an_override_keeps_the_cuda_verified_methods(self):
        """Every device reached this set before the gate was per-platform, so a
        platform that does not override must still reach it unchanged."""
        from sglang.srt.weight_cache.protocol import CUDA_IPC_QUANT_SUPPORT

        for platform_cls in (*_TRANSPORT_PLATFORMS, CpuSRTPlatform):
            with self.subTest(platform=platform_cls.__name__):
                self.assertIs(
                    platform_cls().weight_cache_quant_support(),
                    CUDA_IPC_QUANT_SUPPORT,
                )

    def test_xpu_verified_only_unquantized_weights(self):
        """XPU carries weights over Level Zero vmm_fd, not CUDA IPC, so it names
        its own table; block-wise FP8 is verified for the CUDA transport and must
        not come along."""
        from sglang.srt.weight_cache.protocol import XPU_VMM_QUANT_SUPPORT

        table = XpuSRTPlatform().weight_cache_quant_support()
        self.assertIs(table, XPU_VMM_QUANT_SUPPORT)
        self.assertEqual(set(table), {""})
        self.assertTrue(table[""].dense)
        self.assertFalse(table[""].moe)

    def test_quant_support_is_overridable(self):
        class FakeXpu(XpuSRTPlatform):
            def weight_cache_quant_support(self):
                return {}

        self.assertEqual(FakeXpu().weight_cache_quant_support(), {})
        self.assertNotEqual(XpuSRTPlatform().weight_cache_quant_support(), {})


class TestWeightCacheMemoryAccounting(CustomTestCase):
    def test_platforms_without_an_override_read_the_active_accelerator(self):
        for platform_cls in _TRANSPORT_PLATFORMS:
            with self.subTest(platform=platform_cls.__name__):
                with (
                    patch(
                        "torch.accelerator.memory_reserved", return_value=4096
                    ) as mock_acc,
                    patch("torch.cuda.memory_reserved", return_value=99) as mock_cuda,
                ):
                    self.assertEqual(platform_cls().memory_reserved(3), 4096)
                mock_acc.assert_called_once_with(3)
                mock_cuda.assert_not_called()

    def test_xpu_reads_the_xpu_allocator_and_not_cuda(self):
        with (
            patch("torch.xpu.memory_reserved", return_value=2048) as mock_xpu,
            patch("torch.cuda.memory_reserved", return_value=99) as mock_cuda,
        ):
            self.assertEqual(XpuSRTPlatform().memory_reserved(1), 2048)
        mock_xpu.assert_called_once_with(1)
        mock_cuda.assert_not_called()

    def test_zero_is_never_substituted_for_an_unavailable_allocator(self):
        with patch(
            "torch.accelerator.memory_reserved", side_effect=RuntimeError("no acc")
        ):
            with self.assertRaises(RuntimeError):
                DeviceMixin().memory_reserved(0)


class TestWeightCacheMemorySnapshot(CustomTestCase):
    """``memory_snapshot`` dispatches on ``device_type``, unlike its sibling.

    ``memory_reserved`` goes through ``torch.accelerator``, which has no
    ``memory_snapshot``, so this one has to pick the module itself. These tests
    pin that it picks the *device's* allocator and never falls back to CUDA's,
    which would report another device's blocks as owning an address.
    """

    SEGMENTS = [{"address": 4096, "total_size": 2048, "blocks": []}]

    def test_each_platform_reads_its_own_allocator(self):
        for platform_cls in _TRANSPORT_PLATFORMS:
            platform = platform_cls()
            module = getattr(torch, platform.device_type, None)
            if getattr(module, "memory", None) is None:
                continue
            with self.subTest(platform=platform_cls.__name__):
                # The CUDA sentinel only means anything for a device whose
                # allocator is not CUDA's; for the cuda-alike platforms
                # ``device_type`` *is* "cuda", and patching it twice would just
                # overwrite the first patch.
                sentinel = (
                    patch(
                        "torch.cuda.memory.memory_snapshot",
                        return_value=[{"address": 999}],
                    )
                    if platform.device_type != "cuda"
                    else nullcontext()
                )
                with (
                    patch.object(
                        module.memory, "memory_snapshot", return_value=self.SEGMENTS
                    ) as mock_own,
                    sentinel,
                ):
                    self.assertEqual(platform.memory_snapshot(), self.SEGMENTS)
                mock_own.assert_called_once_with()

    def test_xpu_reads_the_xpu_allocator_and_not_cuda(self):
        with (
            patch(
                "torch.xpu.memory.memory_snapshot", return_value=self.SEGMENTS
            ) as mock_xpu,
            patch(
                "torch.cuda.memory.memory_snapshot", return_value=[{"address": 999}]
            ) as mock_cuda,
        ):
            self.assertEqual(XpuSRTPlatform().memory_snapshot(), self.SEGMENTS)
        mock_xpu.assert_called_once_with()
        mock_cuda.assert_not_called()

    def test_a_device_without_such_an_allocator_reports_nothing_owned(self):
        """Empty, not an exception: "nothing is allocator-owned" is an answer.

        A caller asking which allocation owns a pointer can act on an empty
        snapshot -- it refuses the registration. An exception here would instead
        turn an ordinary CPU-only platform into a crash.
        """

        class NoAllocator(DeviceMixin):
            device_type = "definitely_not_a_torch_module"

        self.assertEqual(NoAllocator().memory_snapshot(), [])

    def test_the_result_is_a_list_the_caller_may_keep(self):
        """The snapshot is copied, so a caller iterating it is not aliasing
        allocator-owned state that the next allocation could mutate."""
        source = [{"address": 1, "total_size": 2, "blocks": []}]
        with patch("torch.xpu.memory.memory_snapshot", return_value=source):
            out = XpuSRTPlatform().memory_snapshot()
        self.assertEqual(out, source)
        self.assertIsNot(out, source)


class TestXpuWeightCacheEnvStamp(CustomTestCase):
    CAPS = {
        "architecture": 21479031808,
        "device_id": 57873,
        "driver_version": "1.15.39122+11",
    }

    def _stamp(self, caps=None, pkg_version="0.5.0"):
        with (
            patch("torch.xpu.current_device", return_value=0),
            patch(
                "torch.xpu.get_device_capability",
                return_value=self.CAPS if caps is None else caps,
            ),
            patch.object(xpu_mod, "_sgl_kernel_xpu_version", return_value=pkg_version),
        ):
            return XpuSRTPlatform().weight_cache_env_stamp()

    def test_stamp_carries_architecture_driver_and_kernel_version(self):
        self.assertEqual(
            self._stamp(),
            {
                "xpu_architecture": "21479031808",
                "xpu_device_id": "57873",
                "xpu_driver_version": "1.15.39122+11",
                "sgl_kernel_xpu_version": "0.5.0",
            },
        )

    def test_stamp_does_not_depend_on_the_optional_kernel_op(self):
        with patch.object(
            XpuSRTPlatform,
            "get_device_capability",
            side_effect=AttributeError("query_device absent"),
        ) as mock_cap:
            stamp = self._stamp()
        self.assertEqual(stamp["xpu_architecture"], "21479031808")
        mock_cap.assert_not_called()

    def test_missing_identity_fails_explicitly(self):
        for field in ("architecture", "device_id", "driver_version"):
            with self.subTest(missing=field):
                caps = {k: v for k, v in self.CAPS.items() if k != field}
                with self.assertRaises(RuntimeError) as ctx:
                    self._stamp(caps=caps)
                self.assertIn(f"xpu_{field}", str(ctx.exception))

    def test_absent_kernel_package_fails_explicitly(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._stamp(pkg_version="")
        self.assertIn("sgl_kernel_xpu_version", str(ctx.exception))

    def test_different_architecture_or_runtime_changes_the_stamp(self):
        base = self._stamp()
        for label, caps, pkg in (
            ("architecture", {**self.CAPS, "architecture": 11476656128}, "0.5.0"),
            ("driver", {**self.CAPS, "driver_version": "1.14.38000+5"}, "0.5.0"),
            ("kernel", self.CAPS, "0.6.0"),
        ):
            with self.subTest(differs=label):
                self.assertNotEqual(base, self._stamp(caps=caps, pkg_version=pkg))

    def test_platforms_needing_no_extra_identity_contribute_nothing(self):
        for platform_cls in _TRANSPORT_PLATFORMS + _NO_TRANSPORT_PLATFORMS:
            if platform_cls is XpuSRTPlatform:
                continue
            with self.subTest(platform=platform_cls.__name__):
                self.assertEqual(platform_cls().weight_cache_env_stamp(), {})


class TestMLUGraphBackendValidation(CustomTestCase):
    def test_async_assert_keeps_mlu_graphs_eager(self):
        """CPU assertion fallbacks in KV writes and embeddings cannot be captured."""
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.platform_hook import handle_mlu_backends
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
        from sglang.srt.server_args import ServerArgs

        for device, enabled, backends, expected in (
            ("mlu", True, ("full", "breakable"), ("disabled", "disabled")),
            ("mlu", True, ("disabled", "breakable"), ("disabled", "disabled")),
            ("mlu", True, ("full", "disabled"), ("disabled", "disabled")),
            ("mlu", False, ("full", "breakable"), ("full", "breakable")),
            ("cuda", True, ("full", "breakable"), ("full", "breakable")),
            ("mlu", True, ("disabled", "disabled"), ("disabled", "disabled")),
        ):
            with (
                self.subTest(device=device, enabled=enabled, backends=backends),
                envs.SGLANG_ENABLE_ASYNC_ASSERT.override(enabled),
            ):
                args = ServerArgs(
                    model_path="unused",
                    device=device,
                    cuda_graph_config=CudaGraphConfig.from_dict(
                        {
                            "decode": {"backend": backends[0]},
                            "prefill": {"backend": backends[1]},
                        }
                    ),
                )
                handle_mlu_backends(args)
                graph_config = resolving_view(args).cuda_graph_config
                self.assertEqual(
                    (graph_config.decode.backend, graph_config.prefill.backend),
                    expected,
                )
                self.assertEqual(envs.SGLANG_ENABLE_ASYNC_ASSERT.get(), enabled)

    def test_metadata_glue_is_rejected(self):
        """Reject CUDA-only metadata capture before initializing the MLU runner."""
        from sglang.srt.arg_groups.platform_hook import handle_mlu_backends
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
        from sglang.srt.server_args import ServerArgs

        with envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.override(True):
            for backend in (Backend.FULL, Backend.DISABLED):
                with self.subTest(decode_backend=backend):
                    args = ServerArgs(
                        model_path="unused",
                        device="mlu",
                        cuda_graph_config=CudaGraphConfig.from_dict(
                            {"decode": {"backend": backend}}
                        ),
                    )
                    if backend == Backend.FULL:
                        with self.assertRaisesRegex(ValueError, "METADATA_GLUE_GRAPH"):
                            handle_mlu_backends(args)
                    else:
                        handle_mlu_backends(args)

    def test_unsupported_graph_backends_are_rejected(self):
        """Reject full prefill and breakable decode during argument validation."""
        from sglang.srt.arg_groups.platform_hook import handle_mlu_backends
        from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
        from sglang.srt.server_args import ServerArgs

        for phase, backend, error in (
            ("prefill", Backend.FULL, "MLU prefill graph.*breakable"),
            ("decode", Backend.BREAKABLE, "MLU decode graph.*full.*disabled"),
        ):
            with self.subTest(phase=phase, backend=backend):
                args = ServerArgs(
                    model_path="unused",
                    device="mlu",
                    cuda_graph_config=CudaGraphConfig.from_dict(
                        {phase: {"backend": backend}}
                    ),
                )
                with self.assertRaisesRegex(ValueError, error):
                    handle_mlu_backends(args)


if __name__ == "__main__":
    import unittest

    unittest.main()
