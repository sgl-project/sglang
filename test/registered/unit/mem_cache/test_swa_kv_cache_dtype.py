# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_OPT_SWA_KV_CACHE_DTYPE: the sliding-window sub-pool's KV dtype."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.mem_cache.kv_cache_dtype import (
    bf16_swa_kv_default,
    kv_cache_dtype_str,
    pool_layer_kv_dtype,
    resolve_swa_kv_cache_dtype,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16
TRTLLM = ("trtllm_mha", "trtllm_mha")


def _resolve(setting: str, kv=FP8, label="fp8_e4m3", **kw):
    with envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.override(setting):
        kw.setdefault("attention_backends", TRTLLM)
        return resolve_swa_kv_cache_dtype(kv, kv_cache_dtype_str=label, **kw)


class TestSwaKvCacheDtype(CustomTestCase):
    def test_default_is_bf16_for_ergo_next_to_fp8(self):
        self.assertEqual(_resolve("", bf16_default=True), (BF16, None))
        self.assertEqual(_resolve("auto", bf16_default=True), (BF16, None))
        # Other models keep the global dtype silently.
        self.assertEqual(_resolve(""), (None, None))

    def test_default_falls_back_with_a_reason(self):
        dtype, why = _resolve("", bf16_default=True, attention_backends=("fa3",) * 2)
        self.assertIsNone(dtype)
        self.assertIn("fa3", why)
        dtype, why = _resolve("", bf16_default=True, unified_memory=True)
        self.assertIsNone(dtype)
        self.assertIn("unified", why)
        dtype, why = _resolve("", torch.float8_e5m2, "fp8_e5m2", bf16_default=True)
        self.assertIsNone(dtype)
        self.assertIn("fp8_e5m2", why)

    def test_explicit_bf16(self):
        for setting in ("bf16", "bfloat16", " BF16 "):
            self.assertEqual(_resolve(setting), (BF16, None))
        # A BF16 global pool or a model without a window sub-pool: nothing to do.
        self.assertEqual(_resolve("bf16", BF16, "bf16"), (None, None))
        self.assertEqual(_resolve("bf16", is_hybrid_swa=False), (None, None))
        with self.assertRaisesRegex(ValueError, "trtllm_mha"):
            _resolve("bf16", attention_backends=("trtllm_mha", "fa3"))
        with self.assertRaisesRegex(ValueError, "unified"):
            _resolve("bf16", unified_memory=True)
        with self.assertRaisesRegex(ValueError, "fp8_e4m3"):
            _resolve("bf16", mha_window_pool=False)

    def test_rejects_unknown_values(self):
        for setting in ("fp8_e4m3", "fp16"):
            with self.assertRaisesRegex(ValueError, "expected one of"):
                _resolve(setting)

    def test_helpers(self):
        self.assertEqual(kv_cache_dtype_str(FP8), "fp8_e4m3")
        self.assertEqual(kv_cache_dtype_str(torch.float16), "float16")
        ergo = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["ErgoForCausalLM"])
        )
        self.assertTrue(bf16_swa_kv_default(ergo))
        self.assertFalse(bf16_swa_kv_default(SimpleNamespace(hf_config=None)))
        mixed = SimpleNamespace(
            dtype=FP8, layer_kv_dtype=lambda lid: BF16 if lid % 2 else FP8
        )
        self.assertEqual(pool_layer_kv_dtype(mixed, 1), BF16)
        self.assertEqual(pool_layer_kv_dtype(mixed, 2), FP8)
        self.assertEqual(pool_layer_kv_dtype(SimpleNamespace(dtype=FP8), 1), FP8)

    def test_cuda_hybrid_builder_passes_swa_dtype(self):
        # The CUDA hybrid-SWA builder (the path VR takes) must hand the window
        # dtype to the pool; without it SWAKVPool builds the window in FP8.
        cfg = SimpleNamespace(
            is_hybrid_swa_compress=False,
            kv_cache_dtype_str="fp8_e4m3",
            kv_cache_dtype=FP8,
            swa_kv_cache_dtype=BF16,
            layer_info=SimpleNamespace(
                swa_attention_layer_ids=[0], full_attention_layer_ids=[1]
            ),
            draft_swa_full_capacity=False,
            pool_page_size=64,
            post_capture_kv_active=False,
            model_config=SimpleNamespace(
                get_num_kv_heads=lambda tp, dcp: 1, head_dim=64
            ),
            device="cpu",
        )
        pool = mock.MagicMock(name="SWAKVPool")
        ctx = SimpleNamespace(
            attn_tp_size=1,
            attn_dcp_size=1,
            speculative_algorithm=None,
            features=SimpleNamespace(enable_memory_saver=False),
        )
        with mock.patch.multiple(
            kv_cache_configurator,
            SWAKVPool=pool,
            get_parallel=lambda: ctx,
            get_spec=lambda: ctx,
            get_exec=lambda: ctx,
        ):
            kv_cache_configurator.KVCacheConfigurator._build_hybrid_swa_kv_pool(
                cfg,
                full_max_total_num_tokens=128,
                swa_max_total_num_tokens=64,
                mha_pool_class=object,
            )
        kwargs = pool.call_args.kwargs
        self.assertEqual(kwargs["dtype"], FP8)
        self.assertEqual(kwargs["swa_dtype"], BF16)


class TestSwaKvCacheDtypeServerArg(CustomTestCase):
    """--swa-kv-cache-dtype mirrors into SGLANG_OPT_SWA_KV_CACHE_DTYPE."""

    def _apply(self, value):
        from sglang.srt.arg_groups.kv_cache_hook import _apply_swa_kv_cache_dtype

        _apply_swa_kv_cache_dtype(SimpleNamespace(swa_kv_cache_dtype=value))

    def test_arg_mirrors_into_env(self):
        for value in ("bf16", "bfloat16"):
            with envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.override(""):
                self._apply(value)
                self.assertEqual(envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.get(), "bf16")
                # Explicit BF16 from the mirrored env, also for a model
                # without the BF16-SWA default.
                self.assertEqual(
                    resolve_swa_kv_cache_dtype(
                        FP8, kv_cache_dtype_str="fp8_e4m3", attention_backends=TRTLLM
                    ),
                    (BF16, None),
                )

    def test_unset_and_auto_leave_env(self):
        for value in (None, "auto"):
            for env in ("", "bf16"):
                with envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.override(env):
                    self._apply(value)
                    self.assertEqual(envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.get(), env)

    def test_same_value_in_env_and_arg(self):
        # The GB300 release configs set both (env bf16, --swa-kv-cache-dtype bf16).
        for env in ("bf16", "bfloat16", "BF16"):
            with envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.override(env):
                self._apply("bf16")
                self.assertEqual(envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.get(), "bf16")

    def test_conflict_raises(self):
        with envs.SGLANG_OPT_SWA_KV_CACHE_DTYPE.override("fp8_e4m3"):
            with self.assertRaises(ValueError):
                self._apply("bf16")

    def test_arg_choices_are_env_settings(self):
        import typing

        from sglang.srt.arg_groups.arg_utils import Arg
        from sglang.srt.arg_groups.fields.memory import Memory
        from sglang.srt.mem_cache.kv_cache_dtype import _SWA_KV_CACHE_DTYPE_SETTINGS

        hint = typing.get_type_hints(Memory, include_extras=True)["swa_kv_cache_dtype"]
        (arg,) = [m for m in hint.__metadata__ if isinstance(m, Arg)]
        self.assertEqual(set(arg.choices), set(_SWA_KV_CACHE_DTYPE_SETTINGS) - {""})


if __name__ == "__main__":
    unittest.main()
