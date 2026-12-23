"""Sliding-window KV dtype overrides for FP8 and NVFP4 caches."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import kv_cache_hook
from sglang.srt.arg_groups.kv_cache_hook import handle_cache_compatibility
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache.kv_cache_dtype import swa_kv_dtype_override
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_SWA_LAYER_IDS = [0, 1, 2, 4, 5, 6]


def _model_config(**overrides):
    fields = dict(
        is_hybrid_swa=True,
        is_hybrid_swa_compress=False,
        swa_attention_layer_ids=list(_SWA_LAYER_IDS),
        full_attention_layer_ids=[3, 7],
        attention_arch=AttentionArch.MHA,
        head_dim=64,
        v_head_dim=64,
        swa_head_dim=64,
        swa_v_head_dim=64,
        num_kv_heads=8,
        swa_num_kv_heads=8,
    )
    fields.update(overrides)
    num_kv_heads = fields.pop("num_kv_heads")
    swa_num_kv_heads = fields.pop("swa_num_kv_heads")
    return SimpleNamespace(
        get_num_kv_heads=lambda tp_size: num_kv_heads // tp_size,
        get_swa_num_kv_heads=lambda tp_size: swa_num_kv_heads // tp_size,
        **fields,
    )


class TestKVCacheDtypeSkipLayersArgs(CustomTestCase):
    def setUp(self):
        self.enterContext(override_platform(is_cuda=True, is_sm100=True))
        self.gpu_sms = {}
        self.get_device_sm = self.enterContext(
            patch.object(
                kv_cache_hook,
                "get_device_sm",
                side_effect=lambda gpu_id: self.gpu_sms.get(gpu_id, 100),
            )
        )
        self.enterContext(
            patch.object(kv_cache_hook, "mambaish_config", return_value=None)
        )

    def _make_args(self, skip_layers=("sliding_window",), model_config=None, **fields):
        fields = {
            "kv_cache_dtype": "fp8_e4m3",
            "attention_backend": "trtllm_mha",
            **fields,
        }
        args = ServerArgs(
            model_path="dummy",
            kv_cache_dtype_skip_layers=list(skip_layers),
            **fields,
        )
        # A supplied configuration short-circuits model_config_of().
        args._model_config = model_config or _model_config()
        return args

    def test_unset_flag_is_ignored(self):
        args = ServerArgs(model_path="dummy")
        with patch.object(kv_cache_hook, "model_config_of") as model_config_of:
            handle_cache_compatibility(args)
        model_config_of.assert_not_called()

    def test_sliding_window_accepted(self):
        handle_cache_compatibility(self._make_args())

    def test_fp8_windows_require_native_nvfp4_and_a_separate_pool(self):
        fields = dict(
            skip_layers=(), kv_cache_dtype="nvfp4", swa_kv_cache_dtype="fp8_e4m3"
        )
        handle_cache_compatibility(self._make_args(**fields))
        for changes, message in (
            (dict(kv_cache_dtype="fp8_e4m3"), "requires --kv-cache-dtype nvfp4"),
            (dict(skip_layers=["sliding_window"]), "cannot be combined"),
            (dict(disable_hybrid_swa_memory=True), "disable-hybrid-swa-memory"),
            (dict(enable_unified_memory=True), "enable-unified-memory"),
            (dict(prefill_attention_backend="flashinfer"), "backend"),
            (
                dict(model_config=_model_config(is_hybrid_swa=False)),
                "hybrid sliding-window",
            ),
        ):
            with self.subTest(**changes), self.assertRaisesRegex(ValueError, message):
                handle_cache_compatibility(self._make_args(**(fields | changes)))

    def test_exact_sliding_window_layer_indices_accepted(self):
        handle_cache_compatibility(
            self._make_args(skip_layers=[str(i) for i in _SWA_LAYER_IDS])
        )

    def test_other_layer_indices_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly the model's sliding-window"):
            handle_cache_compatibility(self._make_args(skip_layers=["0", "3"]))

    def test_unknown_entry_rejected(self):
        with self.assertRaisesRegex(ValueError, "0-based layer indices"):
            handle_cache_compatibility(self._make_args(skip_layers=["global"]))

    def test_requires_fp8_kv_cache(self):
        for kv_cache_dtype in ("auto", "bf16", "nvfp4", "mxfp8", "fp8_e5m2"):
            with self.subTest(kv_cache_dtype=kv_cache_dtype):
                with self.assertRaisesRegex(ValueError, "requires --kv-cache-dtype"):
                    handle_cache_compatibility(
                        self._make_args(kv_cache_dtype=kv_cache_dtype)
                    )

    def test_unsupported_modes_rejected(self):
        cases = (
            (dict(disable_hybrid_swa_memory=True), "disable-hybrid-swa-memory"),
            (dict(enable_unified_memory=True), "enable-unified-memory"),
            (dict(enable_hierarchical_cache=True), "enable-hierarchical-cache"),
            (dict(disaggregation_mode="prefill"), "PD disaggregation"),
            (dict(disaggregation_mode="decode"), "PD disaggregation"),
        )
        for fields, message in cases:
            with self.subTest(**fields):
                with self.assertRaisesRegex(ValueError, message):
                    handle_cache_compatibility(self._make_args(**fields))

    def test_unsupported_models_rejected(self):
        cases = (
            dict(is_hybrid_swa=False),
            dict(swa_attention_layer_ids=None),
            dict(attention_arch=AttentionArch.MLA),
            dict(is_hybrid_swa_compress=True),
            dict(swa_num_kv_heads=4),
            dict(swa_head_dim=32, swa_v_head_dim=32),
        )
        for overrides in cases:
            with self.subTest(**overrides):
                with self.assertRaisesRegex(ValueError, "hybrid sliding-window"):
                    handle_cache_compatibility(
                        self._make_args(model_config=_model_config(**overrides))
                    )

    def test_mamba_hybrid_rejected(self):
        with patch.object(kv_cache_hook, "mambaish_config", return_value=object()):
            with self.assertRaisesRegex(ValueError, "hybrid sliding-window"):
                handle_cache_compatibility(self._make_args())

    def test_backend_reading_one_dtype_rejected(self):
        for fields in (
            dict(attention_backend="flashinfer"),
            dict(prefill_attention_backend="fa3"),
            dict(decode_attention_backend="triton"),
        ):
            with self.subTest(**fields):
                with self.assertRaisesRegex(ValueError, "attention backend"):
                    handle_cache_compatibility(self._make_args(**fields))

    def test_requires_sm100(self):
        with override_platform(is_cuda=True, is_sm100=False, is_sm90=True):
            with self.assertRaisesRegex(ValueError, "requires Blackwell SM100"):
                handle_cache_compatibility(self._make_args())

    def test_requires_sm100_on_the_assigned_gpus(self):
        self.gpu_sms = {0: 100, 1: 90}
        handle_cache_compatibility(self._make_args())
        for fields in (dict(base_gpu_id=1), dict(tp_size=2)):
            with self.subTest(**fields):
                with self.assertRaisesRegex(ValueError, "requires Blackwell SM100"):
                    handle_cache_compatibility(self._make_args(**fields))

    def test_probes_every_gpu_the_launcher_places_a_worker_on(self):
        cases = (
            (dict(tp_size=4, pp_size=2), range(8)),
            (dict(tp_size=8, pp_size=2, nnodes=2, node_rank=0), range(8)),
            (dict(tp_size=8, pp_size=2, nnodes=2, node_rank=1), range(8)),
            (dict(tp_size=8, attn_dp_size=8), range(8)),
            (dict(tp_size=2, dp_size=2), range(4)),
        )
        for fields, gpu_ids in cases:
            with self.subTest(**fields):
                self.get_device_sm.reset_mock()
                handle_cache_compatibility(self._make_args(**fields))
                probed = {call.args[0] for call in self.get_device_sm.call_args_list}
                self.assertEqual(probed, set(gpu_ids))

        self.gpu_sms = {5: 90}
        with self.assertRaisesRegex(ValueError, "requires Blackwell SM100"):
            handle_cache_compatibility(self._make_args(tp_size=4, pp_size=2))


class TestKVCacheDtypeSkipLayersPool(CustomTestCase):
    def _publish(self, skip_layers):
        override = get_context().override_server_args(
            kv_cache_dtype_skip_layers=skip_layers
        )
        override.install()
        self.addCleanup(override.restore)

    def _swa_dtype(self, kv_cache_dtype=torch.float8_e4m3fn, is_draft_worker=False):
        return swa_kv_dtype_override(
            kv_cache_dtype=kv_cache_dtype,
            model_dtype=torch.bfloat16,
            is_draft_worker=is_draft_worker,
        )

    def test_fp8_window_override_follows_nvfp4_storage(self):
        override = get_context().override_server_args(swa_kv_cache_dtype="fp8_e4m3")
        override.install()
        self.addCleanup(override.restore)
        for draft in (False, True):
            self.assertEqual(
                self._swa_dtype(torch.float4_e2m1fn_x2, draft), torch.float8_e4m3fn
            )
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            self.assertIsNone(self._swa_dtype(dtype, is_draft_worker=True))

    def test_swa_dtype_is_the_model_dtype(self):
        self._publish(["sliding_window"])
        self.assertEqual(self._swa_dtype(), torch.bfloat16)

    def test_swa_dtype_unset_without_the_flag(self):
        self._publish(None)
        self.assertIsNone(self._swa_dtype())

    def test_swa_dtype_unset_for_a_draft_runner(self):
        self._publish(["sliding_window"])
        self.assertIsNone(self._swa_dtype(is_draft_worker=True))

    def test_swa_dtype_unset_when_the_cache_stores_the_model_dtype(self):
        self._publish(["sliding_window"])
        self.assertIsNone(self._swa_dtype(kv_cache_dtype=torch.bfloat16))

    def _make_pool(self, **kwargs):
        return SWAKVPool(
            size=64,
            size_swa=32,
            page_size=1,
            dtype=torch.float8_e4m3fn,
            head_num=2,
            head_dim=8,
            swa_attention_layer_ids=[0, 1, 2],
            full_attention_layer_ids=[3],
            device="cpu",
            **kwargs,
        )

    def test_sub_pools_share_a_dtype_by_default(self):
        pool = self._make_pool()
        self.assertEqual(pool.full_kv_pool.dtype, torch.float8_e4m3fn)
        self.assertEqual(pool.swa_kv_pool.dtype, torch.float8_e4m3fn)
        self.assertEqual(pool.swa_dtype, torch.float8_e4m3fn)

    def test_swa_sub_pool_takes_its_own_dtype(self):
        shared = self._make_pool()
        mixed = self._make_pool(swa_dtype=torch.bfloat16)

        self.assertEqual(mixed.dtype, torch.float8_e4m3fn)
        self.assertEqual(mixed.swa_dtype, torch.bfloat16)
        self.assertEqual(mixed.full_kv_pool.dtype, torch.float8_e4m3fn)
        self.assertEqual(mixed.swa_kv_pool.dtype, torch.bfloat16)
        self.assertEqual(
            sum(mixed.full_kv_pool.get_kv_size_bytes()),
            sum(shared.full_kv_pool.get_kv_size_bytes()),
        )
        self.assertEqual(
            sum(mixed.swa_kv_pool.get_kv_size_bytes()),
            2 * sum(shared.swa_kv_pool.get_kv_size_bytes()),
        )


if __name__ == "__main__":
    unittest.main()
