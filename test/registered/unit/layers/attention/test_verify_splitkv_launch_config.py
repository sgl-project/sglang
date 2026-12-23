import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import verify_splitkv as vs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_HIP_KWARGS = {"waves_per_eu": 4, "matrix_instr_nonkdim": 16}


def _patch_arch(is_hip, is_gfx942):
    return (
        mock.patch.object(vs, "_IS_HIP", is_hip),
        mock.patch.object(vs, "_IS_GFX942", is_gfx942),
        mock.patch.object(vs, "_AMD_LAUNCH_KWARGS", _HIP_KWARGS if is_hip else {}),
    )


class TestVerifySplitKVLaunchConfig(CustomTestCase):
    def _launch_config(self, is_hip, is_gfx942, head_dim):
        p_hip, p_942, p_kw = _patch_arch(is_hip, is_gfx942)
        with (
            p_hip,
            p_942,
            p_kw,
            mock.patch.object(
                vs.envs.SGLANG_ROCM_GFX942_SPLITKV_VERIFY, "get", return_value=True
            ),
        ):
            return vs.launch_config(head_dim)

    def _vk(self, is_hip, is_gfx942, head_dim, **kwargs):
        p_hip, p_942, p_kw = _patch_arch(is_hip, is_gfx942)
        with (
            p_hip,
            p_942,
            p_kw,
            mock.patch.object(
                vs.envs.SGLANG_ROCM_GFX942_SPLITKV_VERIFY, "get", return_value=True
            ),
        ):
            return vs.VerifySplitKV(
                2, 16, 2, head_dim, head_dim, 4, device="cpu", n_splits=4, **kwargs
            )

    def test_gfx942_tiles(self):
        self.assertEqual(self._launch_config(True, True, 512), (32, 8, 2, 4))
        p_hip, p_942, p_kw = _patch_arch(True, True)
        with (
            p_hip,
            p_942,
            p_kw,
            mock.patch.object(
                vs.envs.SGLANG_ROCM_GFX942_SPLITKV_VERIFY, "get", return_value=True
            ),
        ):
            self.assertEqual(vs.block_config(512), (32, 8))
        self.assertEqual(self._launch_config(True, True, 256), (32, 8, 4, 4))
        self.assertEqual(self._launch_config(True, True, 128), (32, 4, 4, 4))

    def test_other_archs_unchanged(self):
        for head_dim in (64, 128, 256, 512):
            with self.subTest(head_dim=head_dim):
                self.assertEqual(
                    self._launch_config(True, False, head_dim), (32, 4, 4, 1)
                )
                self.assertEqual(
                    self._launch_config(False, False, head_dim), (32, 4, None, 1)
                )
                for is_hip in (True, False):
                    p_hip, p_942, p_kw = _patch_arch(is_hip, False)
                    with p_hip, p_942, p_kw:
                        self.assertEqual(vs.block_config(head_dim), (32, 4))

    def test_prefix_launch_kwargs(self):
        vk = self._vk(True, True, 512)
        self.assertEqual(
            vk.prefix_launch_kwargs, {"waves_per_eu": 2, "matrix_instr_nonkdim": 16}
        )
        self.assertEqual((vk.block_n, vk.num_warps, vk.combine_num_warps), (32, 8, 4))
        self.assertEqual(self._vk(True, False, 512).prefix_launch_kwargs, _HIP_KWARGS)
        self.assertEqual(self._vk(False, False, 512).prefix_launch_kwargs, {})

    def test_explicit_tile_overrides_table(self):
        vk = self._vk(True, True, 512, block_n=16, num_warps=4, combine_num_warps=1)
        self.assertEqual((vk.block_n, vk.num_warps, vk.combine_num_warps), (16, 4, 1))

    def test_gfx942_flag_off_keeps_default_tiles(self):
        p_hip, p_942, p_kw = _patch_arch(True, True)
        with (
            p_hip,
            p_942,
            p_kw,
            mock.patch.object(
                vs.envs.SGLANG_ROCM_GFX942_SPLITKV_VERIFY, "get", return_value=False
            ),
        ):
            for head_dim in (128, 256, 512):
                self.assertEqual(vs.launch_config(head_dim), (32, 4, 4, 1))

    def test_fp8_cutoff_boundary(self):
        # Use one KV head to test both integer products 28 and 29 exactly.
        for bs in (28, 29):
            for dtype in (torch.float8_e4m3fnuz, torch.bfloat16):
                for enabled in (False, True):
                    with self.subTest(bs=bs, dtype=dtype, enabled=enabled):
                        q = torch.empty((bs * 4, 2, 512))
                        kv = torch.empty((bs * 4, 1, 512))
                        buffer = torch.empty((1, 1, 512), dtype=dtype)
                        ptr = torch.empty(bs + 1, dtype=torch.int32)
                        with (
                            mock.patch.object(vs, "_IS_GFX942", True),
                            mock.patch.object(
                                vs.envs.SGLANG_ROCM_GFX942_SPLITKV_VERIFY,
                                "get",
                                return_value=enabled,
                            ),
                        ):
                            handled = vs.can_handle(
                                q,
                                kv,
                                kv,
                                buffer,
                                buffer,
                                ptr,
                                ptr,
                                torch.empty(0, dtype=torch.int32),
                                None,
                                True,
                                None,
                                4,
                            )
                        self.assertEqual(
                            handled,
                            not (
                                enabled and dtype == torch.float8_e4m3fnuz and bs == 29
                            ),
                        )


if __name__ == "__main__":
    unittest.main()
