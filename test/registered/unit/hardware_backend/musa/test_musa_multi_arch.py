"""MUSA multi-arch invariants across build targets, platform gates, and runtime guards.

Wrong-arch MUSA native binaries can fail silently on device launch without raising
from ``musaDeviceSynchronize``, so build-time env validation, table-driven FP8/FP4
capability gating, and worker startup device-vs-build checks must all agree on
``torchada.arch.ARCHS`` (including ``mp_31`` and ``mp_32``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pymtml

# isort: off
import torchada  # noqa: F401
import torch
from torchada import arch as musa_arch

# isort: on
from sglang.kernels.arch._musa import MusaDeviceArch
from sglang.multimodal_gen.runtime.platforms.interface import (
    DeviceCapability as MMDeviceCapability,
)
from sglang.multimodal_gen.runtime.platforms.musa import (
    MtmlMusaPlatform,
    MusaPlatformBase,
)
from sglang.srt.hardware_backend.musa import native_arch
from sglang.srt.platforms.device_mixin import DeviceCapability as SRTDeviceCapability
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.test.ci.ci_register import register_musa_ci
from sglang.test.test_utils import CustomTestCase

register_musa_ci(est_time=15, suite="nightly-test-1-gpu-musa", nightly=True)

_REPO_ROOT = Path(__file__).resolve().parents[5]


def _load_module_from_path(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMusaArchTableAndPlatform(CustomTestCase):
    """FP8/FP4 capability gates follow torchada.arch.ARCHS and fail closed off-table."""

    def setUp(self):
        super().setUp()
        MtmlMusaPlatform.get_device_capability.cache_clear()
        MtmlMusaPlatform.has_device_capability.cache_clear()

    def test_arch_table_includes_mp31_and_mp32(self):
        names = tuple(a.name for a in musa_arch.ARCHS)
        self.assertIn("mp_31", names)
        self.assertIn("mp_32", names)
        mp31 = musa_arch.MusaArch(3, 1)
        mp32 = musa_arch.MusaArch(3, 2)
        self.assertTrue(mp31.fp8)
        self.assertTrue(mp32.fp8)
        self.assertTrue(mp32.fp4)

    def test_srt_platform_fp8_and_fp4_follow_arch_table_and_fail_closed(self):
        platform = MusaSRTPlatform()
        for entry in musa_arch.ARCHS:
            cap = SRTDeviceCapability(*entry.capability)
            with patch.object(platform, "get_device_capability", return_value=cap):
                self.assertEqual(platform.supports_fp8(), entry.fp8)
                self.assertEqual(platform.supports_fp4(), entry.fp4)

        for unlisted in ((2, 2), (4, 0), None):
            cap = SRTDeviceCapability(*unlisted) if unlisted is not None else None
            with patch.object(platform, "get_device_capability", return_value=cap):
                self.assertFalse(platform.supports_fp8())
                self.assertFalse(platform.supports_fp4())

    def test_multimodal_platform_fp8_and_fp4_follow_arch_table_and_fail_closed(self):
        for entry in musa_arch.ARCHS:
            cap = MMDeviceCapability(*entry.capability)
            with patch.object(
                MusaPlatformBase, "get_device_capability", return_value=cap
            ):
                self.assertEqual(MusaPlatformBase.supports_fp8(), entry.fp8)
                self.assertEqual(MusaPlatformBase.supports_fp4(), entry.fp4)

        for unlisted in ((2, 2), (4, 0), None):
            cap = MMDeviceCapability(*unlisted) if unlisted is not None else None
            with patch.object(
                MusaPlatformBase, "get_device_capability", return_value=cap
            ):
                self.assertFalse(MusaPlatformBase.supports_fp8())
                self.assertFalse(MusaPlatformBase.supports_fp4())

    def test_mtml_platform_fails_closed_on_runtime_error_and_propagates_bugs(self):
        with (
            patch.object(pymtml, "nvmlInit"),
            patch.object(pymtml, "nvmlShutdown"),
            patch.object(pymtml, "nvmlDeviceGetHandleByIndex", return_value="h0"),
        ):
            for entry in musa_arch.ARCHS:
                MtmlMusaPlatform.get_device_capability.cache_clear()
                with patch.object(
                    pymtml,
                    "nvmlDeviceGetCudaComputeCapability",
                    return_value=entry.capability,
                ):
                    self.assertEqual(MtmlMusaPlatform.supports_fp8(0), entry.fp8)
                    self.assertEqual(MtmlMusaPlatform.supports_fp4(0), entry.fp4)

            MtmlMusaPlatform.get_device_capability.cache_clear()
            with patch.object(
                pymtml,
                "nvmlDeviceGetCudaComputeCapability",
                side_effect=RuntimeError("MTML unavailable"),
            ):
                self.assertFalse(MtmlMusaPlatform.supports_fp8(0))
                self.assertFalse(MtmlMusaPlatform.supports_fp4(0))

            MtmlMusaPlatform.get_device_capability.cache_clear()
            with patch.object(
                pymtml,
                "nvmlDeviceGetCudaComputeCapability",
                side_effect=TypeError("programmer bug"),
            ):
                with self.assertRaises(TypeError):
                    MtmlMusaPlatform.supports_fp8(0)

    def test_musa_device_arch_exposes_mp32_properties(self):
        fake_props = SimpleNamespace(
            name="MTT S6000",
            major=3,
            minor=2,
            multi_processor_count=32,
            warp_size=32,
            L2_cache_size=64 * 1024 * 1024,
            shared_memory_per_block_optin=128 * 1024,
            shared_memory_per_multiprocessor=128 * 1024,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
        )
        fake_musa_mod = SimpleNamespace(get_device_properties=lambda: fake_props)
        with patch.object(torch, "musa", fake_musa_mod, create=True):
            dev_arch = MusaDeviceArch()
            self.assertIs(dev_arch.musa, dev_arch)
            self.assertIsNone(dev_arch.cuda)
            self.assertIsNone(dev_arch.hip)
            self.assertEqual(dev_arch.capability, (3, 2))
            self.assertEqual(dev_arch.arch_name, "mp_32")
            self.assertEqual(dev_arch.mp_version, 32)
            self.assertTrue(dev_arch.supports_fp8)
            self.assertTrue(dev_arch.supports_fp4)
            self.assertTrue(dev_arch.is_mp(3))
            self.assertTrue(dev_arch.is_mp(3, 2))
            self.assertFalse(dev_arch.is_mp(3, 1))
            self.assertTrue(dev_arch.is_mp_at_least(3, 1))
            self.assertTrue(dev_arch.is_mp_at_least(3, 2))
            self.assertFalse(dev_arch.is_mp_at_least(3, 3))


class TestMusaNativeArchGuard(CustomTestCase):
    """Runtime device-vs-build check prevents silent wrong-arch kernel launches."""

    def test_write_build_info_round_trips_through_built_archs(self):
        build_info_mod = _load_module_from_path(
            "_sgl_aot_build_info",
            _REPO_ROOT / "python/sglang/kernels/aot/build_info.py",
        )
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "sgl_kernel"
            build_info_mod.write_build_info(pkg_dir, ((3, 2),))
            generated = _load_module_from_path(
                "sgl_kernel._build_info", pkg_dir / "_build_info.py"
            )
            fake_pkg = ModuleType("sgl_kernel")
            fake_pkg._build_info = generated
            with patch.dict(
                sys.modules,
                {"sgl_kernel": fake_pkg, "sgl_kernel._build_info": generated},
            ):
                self.assertEqual(native_arch.built_archs(), (musa_arch.MusaArch(3, 2),))

    def _fake_build_info_context(self, capabilities: tuple[tuple[int, int], ...]):
        fake_info = ModuleType("sgl_kernel._build_info")
        fake_info.MUSA_ARCHS = capabilities
        fake_pkg = ModuleType("sgl_kernel")
        fake_pkg._build_info = fake_info
        return patch.dict(
            sys.modules,
            {"sgl_kernel": fake_pkg, "sgl_kernel._build_info": fake_info},
        )

    def test_check_device_arch_accepts_matching_and_rejects_mismatched_arch(self):
        fake_s6000 = SimpleNamespace(
            current_device=lambda: 0,
            get_device_capability=lambda idx: (3, 2),
            get_device_name=lambda idx: "MTT S6000",
        )
        with patch.object(torch, "musa", fake_s6000, create=True):
            with self._fake_build_info_context(((3, 2),)):
                native_arch.check_device_arch(torch.device("cpu"))

            with self._fake_build_info_context(((3, 1), (3, 2))):
                native_arch.check_device_arch(0)

            with self._fake_build_info_context(((3, 1),)):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"built for \[mp_31\], but 0 is mp_32.*"
                    r"Rebuild sglang-kernel with MTGPU_TARGET=mp_32",
                ):
                    native_arch.check_device_arch(0)

        fake_s4000 = SimpleNamespace(
            current_device=lambda: 0,
            get_device_capability=lambda idx: (2, 2),
            get_device_name=lambda idx: "MTT S4000",
        )
        with (
            patch.object(torch, "musa", fake_s4000, create=True),
            self._fake_build_info_context(((3, 1),)),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"sglang-kernel builds only for \[mp_31, mp_32\]",
            ) as ctx:
                native_arch.check_device_arch(0)
            self.assertNotIn("MTGPU_TARGET=mp_22", str(ctx.exception))

    def test_check_device_arch_skips_when_build_info_missing(self):
        fake_pkg = ModuleType("sgl_kernel")
        with patch.dict(
            sys.modules,
            {"sgl_kernel": fake_pkg, "sgl_kernel._build_info": None},
        ):
            self.assertIsNone(native_arch.built_archs())
            native_arch.check_device_arch(0)


class TestDockerMusaArchEnv(CustomTestCase):
    """Docker pre-build gate enforces consistent single-arch environment variables."""

    def setUp(self):
        super().setUp()
        self.mod = _load_module_from_path(
            "_check_musa_arch_env",
            _REPO_ROOT / "docker/check_musa_arch_env.py",
        )

    def _run_check(self, env: dict[str, str]):
        base = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "MTGPU_TARGET",
                "TORCH_MUSA_ARCH_LIST",
                "MATE_MUSA_ARCH_LIST",
            )
        }
        base.update(env)
        with patch.dict(os.environ, base, clear=True):
            problems, target = self.mod.check()
            rc = self.mod.main()
            return problems, target, rc

    def test_valid_mp31_and_mp32_envs_pass(self):
        problems, target, rc = self._run_check(
            {
                "MTGPU_TARGET": "mp_31",
                "TORCH_MUSA_ARCH_LIST": "31",
                "MATE_MUSA_ARCH_LIST": "3.1",
            }
        )
        self.assertEqual(rc, 0)
        self.assertEqual(problems, [])
        self.assertEqual(target, (musa_arch.MusaArch(3, 1),))

        problems, target, rc = self._run_check(
            {
                "MTGPU_TARGET": "mp_32",
                "TORCH_MUSA_ARCH_LIST": "32",
                "MATE_MUSA_ARCH_LIST": "3.2",
            }
        )
        self.assertEqual(rc, 0)
        self.assertEqual(problems, [])
        self.assertEqual(target, (musa_arch.MusaArch(3, 2),))

    def test_invalid_or_disagreeing_envs_fail_before_native_build(self):
        bad_cases = (
            # Missing variable
            {"MTGPU_TARGET": "mp_32", "TORCH_MUSA_ARCH_LIST": "32"},
            # Misspelled token
            {
                "MTGPU_TARGET": "mp_32",
                "TORCH_MUSA_ARCH_LIST": "320",
                "MATE_MUSA_ARCH_LIST": "3.2",
            },
            # Disagreeing architectures across components
            {
                "MTGPU_TARGET": "mp_32",
                "TORCH_MUSA_ARCH_LIST": "31",
                "MATE_MUSA_ARCH_LIST": "3.2",
            },
            # Multi-arch image builds are rejected for single-arch native wheel
            {
                "MTGPU_TARGET": "mp_31;mp_32",
                "TORCH_MUSA_ARCH_LIST": "31;32",
                "MATE_MUSA_ARCH_LIST": "3.1;3.2",
            },
            # Arch outside torchada.arch.ARCHS
            {
                "MTGPU_TARGET": "mp_22",
                "TORCH_MUSA_ARCH_LIST": "22",
                "MATE_MUSA_ARCH_LIST": "2.2",
            },
        )
        for bad_env in bad_cases:
            with self.subTest(env=bad_env):
                problems, _target, rc = self._run_check(bad_env)
                self.assertEqual(rc, 1)
                self.assertTrue(problems)


@unittest.skipUnless(
    hasattr(torch, "musa") and torch.musa.is_available(),
    "MUSA GPU hardware required",
)
class TestMusaHardwareIntegration(CustomTestCase):
    """End-to-end MUSA hardware checks for current_arch, sgl_kernel, and TileLang."""

    def test_current_arch_and_native_arch_match_live_musa_device(self):
        from sglang.kernels.arch import current_arch

        cap = torch.musa.get_device_capability(0)
        expected = musa_arch.MusaArch(*cap)
        self.assertIn(expected, musa_arch.ARCHS)

        dev_arch = current_arch()
        self.assertIsNotNone(dev_arch.musa)
        self.assertEqual(dev_arch.musa.capability, cap)
        self.assertEqual(dev_arch.musa.arch_name, expected.name)

        native_arch.check_device_arch(torch.device("musa", 0))

    def test_tilelang_target_resolves_live_musa_arch(self):
        try:
            import tilelang  # noqa: F401
            from tvm.target import Target
        except ImportError:
            self.skipTest("tilelang is not installed")

        major, minor = torch.musa.get_device_capability(0)
        target = Target("musa")
        self.assertEqual(str(target.attrs["arch"]), f"mp_{major}{minor}")
        self.assertIn(f'"arch":"mp_{major}{minor}"', str(target))

    def test_sgl_kernel_fused_add_rmsnorm_executes_accurately_on_live_arch(self):
        import sgl_kernel

        torch.manual_seed(0)
        device = torch.device("musa:0")
        for dtype in (torch.float16, torch.bfloat16):
            hidden_size = 1024
            x = torch.randn(8, hidden_size, device=device, dtype=dtype)
            res = torch.randn(8, hidden_size, device=device, dtype=dtype)
            weight = torch.randn(hidden_size, device=device, dtype=dtype)
            eps = 1e-6

            ref_res = (x.float() + res.float()).to(dtype)
            rms = torch.rsqrt(ref_res.float().pow(2).mean(dim=-1, keepdim=True) + eps)
            ref_out = (ref_res.float() * rms * weight.float()).to(dtype)

            sgl_kernel.fused_add_rmsnorm(x, res, weight, eps)
            torch.musa.synchronize()
            torch.testing.assert_close(res, ref_res, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(x, ref_out, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
