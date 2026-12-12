"""DeepSeek-V4 KV layout selection on SM120.

V4.1 layouts are opt-in there: `auto` keeps V4 even when FlashInfer reads V4.1, since
the Triton / Torch fallbacks, HiSparse and the direct SWA writer read only V4; an
explicit `v41` needs the FlashInfer backend.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

from sglang.kernels.ops.attention import flash_mla_sm120  # noqa: E402
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool_mod  # noqa: E402


class TestSm120Dsv4KvLayout(CustomTestCase):
    def _select(self, *, mode: str, backend: str = "flashinfer"):
        arch = SimpleNamespace(is_sm=lambda major: major == 12)
        exec_ctx = SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend="auto"))
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(pool_mod, "_is_hip", False))
            stack.enter_context(
                mock.patch.object(pool_mod, "current_arch", return_value=arch)
            )
            stack.enter_context(
                mock.patch.object(pool_mod, "get_exec", return_value=exec_ctx)
            )
            stack.enter_context(
                mock.patch.object(
                    flash_mla_sm120, "flashinfer_supports_dsv41_kv", return_value=True
                )
            )
            stack.enter_context(envs.SGLANG_DSV4_KV_LAYOUT.override(mode))
            stack.enter_context(envs.SGLANG_SM120_FLASHMLA_BACKEND.override(backend))
            return pool_mod.select_dsv4_kv_layout()

    def test_auto_keeps_v4_with_flashinfer_v41(self):
        self.assertEqual(self._select(mode="auto")[0], KVLayout.V4)

    def test_explicit_v41_on_flashinfer(self):
        self.assertEqual(self._select(mode="v41")[0], KVLayout.V41)

    def test_explicit_v41_rejects_triton_fallback(self):
        with self.assertRaises(AssertionError):
            self._select(mode="v41", backend="triton")


if __name__ == "__main__":
    unittest.main()
