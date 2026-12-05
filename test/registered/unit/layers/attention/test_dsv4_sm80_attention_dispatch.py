"""CPU checks of the DeepSeek-V4 SM80 attention wiring: SM80 takes the Triton
sparse MLA without touching FlashMLA, gets the block-split V4.1 KV layout, keeps
the per-rank head count, and keeps the batch-independent sparse prefill."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.mem_cache import deepseek_v4_memory_pool
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Arch:
    def __init__(self, major: int, minor: int = 0):
        self.major, self.minor = major, minor

    def is_sm(self, major, minor=None):
        return self.major == major and (minor is None or self.minor == minor)


def _platform(device_sm: int):
    return override_platform(
        device_sm=device_sm,
        is_sm90=device_sm // 10 == 9,
        is_sm120=device_sm // 10 == 12,
    )


class TestSelectKVLayout(CustomTestCase):
    def select(self, arch, mode="auto", option="auto", backend="flashmla"):
        module = deepseek_v4_memory_pool
        with (
            patch.object(module, "current_arch", return_value=arch),
            patch.object(module, "_is_hip", False),
            patch.object(
                module,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(dsv4_attn_backend=backend)
                ),
            ),
            envs.SGLANG_DSV4_KV_LAYOUT.override(mode),
            envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override(option),
        ):
            return module.select_dsv4_kv_layout()

    def test_sm80_takes_the_block_split_v41_layout(self):
        for mode in ("auto", "v41"):
            for option in ("auto", "fp8", "fp4"):
                with self.subTest(mode=mode, option=option):
                    self.assertEqual(
                        self.select(_Arch(8), mode, option), (KVLayout.V41, option)
                    )

    def test_sm80_default_env_takes_v41(self):
        # SGLANG_DSV4_KV_LAYOUT defaults to "v4"; unset, SM80 still takes V41.
        module = deepseek_v4_memory_pool
        with (
            patch.object(module, "current_arch", return_value=_Arch(8)),
            patch.object(module, "_is_hip", False),
            patch.object(
                module,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(dsv4_attn_backend="flashmla")
                ),
            ),
            patch.dict("os.environ"),
        ):
            os.environ.pop("SGLANG_DSV4_KV_LAYOUT", None)
            os.environ.pop("SGLANG_DSV4_COMPRESSED_KV_LAYOUT", None)
            self.assertFalse(envs.SGLANG_DSV4_KV_LAYOUT.is_set())
            self.assertEqual(module.select_dsv4_kv_layout(), (KVLayout.V41, "auto"))

    def test_sm80_rejects_layouts_its_kernel_cannot_read(self):
        for mode in ("v4", "v41_new"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.select(_Arch(8), mode)

    def test_other_gpus_unchanged(self):
        self.assertEqual(self.select(_Arch(9)), (KVLayout.V4, None))
        self.assertEqual(self.select(_Arch(8, 6)), (KVLayout.V4, None))
        self.assertEqual(self.select(_Arch(10)), (KVLayout.V41, "auto"))


class TestBackendDispatch(CustomTestCase):
    def test_triton_sparse_mla_on_sm80_only(self):
        for cuda, device_sm, expected in (
            (True, 80, True),
            (True, 86, False),
            (True, 90, False),
            (True, 100, False),
            (False, 80, False),
        ):
            with (
                self.subTest(cuda=cuda, device_sm=device_sm),
                patch.object(deepseek_v4_backend, "_is_cuda", cuda),
                _platform(device_sm),
            ):
                self.assertEqual(deepseek_v4_backend._use_triton_sparse_mla(), expected)

    def test_sm80_builds_no_flashmla_metadata(self):
        # get_mla_metadata would import the FlashMLA wheel, which has no SM80 build.
        with (
            patch.object(deepseek_v4_backend, "_is_cuda", True),
            _platform(80),
            patch.dict("sys.modules", {"flash_mla": None}),
        ):
            self.assertIsNone(deepseek_v4_backend._create_flashmla_metadata())

    def test_sm80_keeps_sparse_prefill_for_every_extend(self):
        # Every extend, however few tokens, takes the dequantize-then-attend
        # path: a choice that depended on the batch would change a request's bits.
        backend = SimpleNamespace(
            trtllm_attn=False,
            is_dsv41=True,
            mega_attn=False,
            dsv4_prefill_backend="auto",
            token_to_kv_pool=SimpleNamespace(request_window=None),
            forward_metadata=SimpleNamespace(late_layer_tail=None),
        )
        forward_batch = SimpleNamespace(
            forward_mode=MagicMock(
                is_extend_without_speculative=MagicMock(return_value=True)
            ),
            attn_cp_metadata=None,
        )
        with (
            patch.object(deepseek_v4_backend, "is_cp_active", return_value=False),
            _platform(80),
        ):
            for num_qo_tokens in (1, 7, 4096):
                with self.subTest(num_qo_tokens=num_qo_tokens):
                    self.assertTrue(
                        deepseek_v4_backend.DeepseekV4AttnBackend._use_sparse_prefill(
                            backend, forward_batch, num_qo_tokens=num_qo_tokens
                        )
                    )


class TestModelHeadsAndPrewarm(CustomTestCase):
    def setUp(self):
        from sglang.srt.models import deepseek_v4

        self.model = deepseek_v4

    def test_sm80_keeps_the_per_rank_head_count(self):
        attention = SimpleNamespace(
            attn_tp_size=4, n_local_heads=16, n_heads=64, is_dsv41=True
        )
        # A backend without `supports_unpadded_dsv41_q`, as on CUDA.
        backend = SimpleNamespace()
        kernel_num_heads = self.model.MqaAttentionBase._kernel_num_heads
        with _platform(80):
            self.assertEqual(kernel_num_heads(attention, 4, backend), 16)
        with _platform(90):
            self.assertEqual(kernel_num_heads(attention, 4, backend), 64)

    def test_sm80_skips_the_v4_mhc_pre_prewarm_for_v41(self):
        def causal_lm(model_type):
            # No `model`: a prewarm that goes on raises AttributeError.
            return SimpleNamespace(
                _mhc_prewarmed_at_load=False,
                config=SimpleNamespace(model_type=model_type),
            )

        prewarm = self.model.DeepseekV4ForCausalLM._prewarm_mhc_kernels
        with envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True):
            with _platform(80):
                lm = causal_lm("deepseek_v41")
                self.assertIsNone(prewarm(lm))
                self.assertTrue(lm._mhc_prewarmed_at_load)
                with self.assertRaises(AttributeError):
                    prewarm(causal_lm("deepseek_v4"))
            with _platform(90), self.assertRaises(AttributeError):
                prewarm(causal_lm("deepseek_v41"))


if __name__ == "__main__":
    unittest.main(verbosity=3)
