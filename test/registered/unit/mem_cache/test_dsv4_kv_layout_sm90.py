"""Check Hopper KV dispatch without a GPU or the optional FlashMLA build."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHopperKVLayout(CustomTestCase):
    def _select(self, mode, *, reader=None, attention="flashmla"):
        arch = SimpleNamespace(is_sm=lambda major: major == 9)
        config = SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend=attention))
        with (
            patch.object(pool, "_is_hip", False),
            patch.object(pool, "current_arch", return_value=arch),
            patch.object(pool, "get_exec", return_value=config),
            patch.dict(sys.modules, {"flash_mla_sm90": reader}),
            envs.SGLANG_DSV4_KV_LAYOUT.override(mode),
            envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("auto"),
        ):
            return pool.select_dsv4_kv_layout()

    def test_v4_does_not_require_extension(self):
        for mode in ("auto", "v4"):
            with self.subTest(mode=mode):
                self.assertEqual(self._select(mode), (KVLayout.V4, None))

    def test_interleaved_pages_and_metadata(self):
        metadata = object()
        reader = SimpleNamespace(
            flash_mla_with_kvcache=Mock(),
            get_mla_metadata=Mock(return_value=(metadata, None)),
        )
        main, option = self._select("v41_new", reader=reader)
        self.assertIs(main, KVLayout.V41_NEW)
        for ratio in (1, 2):
            self.assertIs(
                pool.resolve_compressed_kv_layout(main, ratio, option),
                KVLayout.V41_FP4_NEW,
            )
            self.assertIs(
                pool.resolve_compressed_kv_layout(main, ratio, "fp8"), KVLayout.V41_NEW
            )
        platform = SimpleNamespace(is_sm90=True, is_sm120=False)
        with (
            patch.object(backend, "get_platform", return_value=platform),
            patch.object(backend, "_is_xpu", False),
            patch.dict(sys.modules, {"flash_mla_sm90": reader}),
            envs.SGLANG_DSV4_KV_LAYOUT.override("v41_new"),
        ):
            self.assertIs(backend._create_flashmla_metadata(), metadata)

    def test_missing_or_incomplete_reader(self):
        for reader in (None, SimpleNamespace(get_mla_metadata=Mock())):
            with (
                self.subTest(reader=reader),
                self.assertRaisesRegex(RuntimeError, "flash_mla_sm90"),
            ):
                self._select("v41_new", reader=reader)

    def test_unsupported_backend(self):
        with self.assertRaisesRegex(
            ValueError, "requires --dsv4-attn-backend flashmla"
        ):
            self._select("v41_new", attention="flashmla_mega")


if __name__ == "__main__":
    unittest.main()
