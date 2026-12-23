import contextlib
import unittest
from unittest import mock

from sglang.kernels.ops.attention import extend_attention as ea
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextlib.contextmanager
def _hip_arch(is_gfx942=False, is_gfx95=False):
    with (
        mock.patch.object(ea, "_is_hip", True),
        mock.patch.object(ea, "_is_gfx942", is_gfx942),
        mock.patch.object(ea, "_is_gfx95", is_gfx95),
    ):
        yield


class TestExtendAttentionBlockSizes(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._flag = envs.SGLANG_ROCM_GFX942_D512_TILES.override(True)
        self._flag.__enter__()
        self.addCleanup(self._flag.__exit__, None, None, None)

    def _tile(self, lq, lv, **arch):
        with _hip_arch(**arch):
            return ea._get_block_sizes_for_extend_attention(lq, lv)[3:]

    def test_default_off_retains_original_tile(self):
        with envs.SGLANG_ROCM_GFX942_D512_TILES.override(False):
            self.assertEqual(self._tile(512, 512, is_gfx942=True), (64, 64, 4))

    def test_gfx942_head_dim_512(self):
        self.assertEqual(self._tile(512, 512, is_gfx942=True), (64, 32, 4))

    def test_gfx942_other_shapes_unchanged(self):
        for lq, lv in ((64, 64), (128, 128), (256, 256), (576, 512), (576, 576)):
            with self.subTest(lq=lq, lv=lv):
                self.assertEqual(self._tile(lq, lv, is_gfx942=True), (64, 64, 4))

    def test_other_hip_archs_unchanged(self):
        self.assertEqual(self._tile(512, 512), (64, 64, 4))
        self.assertEqual(self._tile(512, 512, is_gfx95=True), (64, 64, 4))
        self.assertEqual(self._tile(256, 256, is_gfx95=True), (128, 64, 8))


if __name__ == "__main__":
    unittest.main()
