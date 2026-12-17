# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.kv_cache_hook import _check_kvarn
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestKVarNConfig(CustomTestCase):
    def test_blackwell_hybrid_gdn_backends(self):
        from sglang.srt.layers.attention.attention_registry import (
            HYBRID_GDN_SM100_BACKENDS,
            HYBRID_GDN_SM120_BACKENDS,
        )

        self.assertIn("kvarn", HYBRID_GDN_SM120_BACKENDS)
        self.assertIn("kvarn", HYBRID_GDN_SM100_BACKENDS)
        self.assertNotIn("fa4", HYBRID_GDN_SM120_BACKENDS)
        self.assertIn("fa4", HYBRID_GDN_SM100_BACKENDS)

    def test_preset_defaults(self):
        from sglang.srt.arg_groups.choices import KVARN_PRESETS
        from sglang.srt.arg_groups.overrides import (
            _attention_backend_default,
            _page_size_default,
        )

        for name, (_, group) in KVARN_PRESETS.items():
            with self.subTest(name=name):
                view = SimpleNamespace(
                    kv_cache_dtype=name,
                    attention_backend=None,
                    prefill_attention_backend=None,
                    page_size=None,
                )
                self.assertEqual(
                    _attention_backend_default(view), {"attention_backend": "kvarn"}
                )
                self.assertEqual(_page_size_default(view), {"page_size": group})
                view.page_size = 128 if group == 64 else 64
                self.assertEqual(_page_size_default(view), {"page_size": group})
                view.attention_backend = "triton"
                self.assertEqual(_attention_backend_default(view), {})

    def test_request_defaults(self):
        from sglang.srt.arg_groups.kv_cache_hook import _kvarn_defaults

        model = SimpleNamespace(is_hybrid_swa=False, context_len=129)
        cfg = SimpleNamespace(
            kv_cache_dtype="kvarn_k4v2_g128",
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=8)),
            max_running_requests=None,
            max_total_tokens=None,
        )
        self.assertEqual(
            _kvarn_defaults(cfg, model),
            {"max_running_requests": 8, "max_total_tokens": 2048},
        )
        cfg.cuda_graph_config.decode.max_bs = None
        cfg.max_total_tokens = 8192
        self.assertEqual(_kvarn_defaults(cfg, model), {"max_running_requests": 256})
        cfg.max_running_requests = 4
        self.assertEqual(_kvarn_defaults(cfg, model), {})
        model.is_hybrid_swa = True
        with self.assertRaisesRegex(ValueError, "disable-hybrid-swa-memory"):
            _kvarn_defaults(cfg, model)

    def test_hybrid_swa(self):
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        with self.assertRaisesRegex(ValueError, "disable-hybrid-swa-memory"):
            KVCacheConfigurator(
                device="cuda",
                gpu_id=0,
                attn_dp_size=1,
                pp_size=1,
                pp_group=None,
                model=None,
                model_config=None,
                server_args=None,
                kv_cache_dtype=torch.float16,
                kv_cache_dtype_str="kvarn_k4v2_g128",
                model_dtype=torch.float16,
                page_size=128,
                sliding_window_size=4096,
                spec_algorithm=None,
                is_draft_worker=False,
                post_capture_kv_active=False,
                spec_aux_config=None,
                is_hybrid_swa=True,
                is_hybrid_swa_compress=False,
                use_mla_backend=False,
                layer_info=None,
                forward_stream=None,
                req_to_token_pool=None,
                sampling_params_pool=None,
                token_to_kv_pool_allocator=None,
                memory_pool_config=None,
            )

    def test_mamba_conv_dtype(self):
        from sglang.srt.configs.mamba_utils import mamba2_state_dtype

        config = SimpleNamespace(text_config=SimpleNamespace(dtype=torch.float16))
        with envs.SGLANG_MAMBA_CONV_DTYPE.override(None):
            self.assertEqual(mamba2_state_dtype(config).conv, torch.float16)
            self.assertEqual(mamba2_state_dtype().conv, torch.bfloat16)
        with envs.SGLANG_MAMBA_CONV_DTYPE.override("bfloat16"):
            self.assertEqual(mamba2_state_dtype(config).conv, torch.bfloat16)

    def test_kvarn_environment(self):
        for field, default, override in [
            (envs.SGLANG_KVARN_COUNT, False, True),
            (envs.SGLANG_KVARN_NVTX, False, True),
            (envs.SGLANG_KVARN_WARMUP, True, False),
            (envs.SGLANG_KVARN_AUTOTUNE, True, False),
            (envs.SGLANG_KVARN_DECODE_SPLITS, "auto", "8"),
        ]:
            with self.subTest(name=field.name):
                self.assertEqual(field.default, default)
                with field.override(override):
                    self.assertEqual(field.get(), override)

    def test_tp_layout(self):
        from sglang.srt.mem_cache.kvarn_pool import KVarNLayout

        config = SimpleNamespace(
            head_dim=128,
            v_head_dim=128,
            context_len=8192,
            get_total_num_kv_heads=lambda: 2,
            get_num_kv_heads=lambda tp: max(1, 2 // tp),
            get_num_attention_heads=lambda tp: 12 // tp,
        )
        kvc = SimpleNamespace(
            model_config=config,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            use_mla_backend=False,
            is_hybrid_swa=False,
            kv_cache_dtype_str="kvarn_k4v4_g128",
        )
        schedule = SimpleNamespace(
            page_size=128,
            max_running_requests=4,
            max_prefill_tokens=1024,
            chunked_prefill_size=512,
        )
        with (
            patch("sglang.srt.runtime_context.get_schedule", return_value=schedule),
            patch("sglang.srt.runtime_context.get_parallel") as parallel,
        ):
            for tp, q, kv in [(1, 12, 2), (2, 6, 1), (4, 3, 1)]:
                parallel.return_value = SimpleNamespace(attn_tp_size=tp)
                layout = KVarNLayout.from_config(kvc, 6)
                self.assertEqual((layout.queries, layout.heads), (q, kv))
                if tp == 1:
                    full = layout
                else:
                    self.assertEqual(layout.page_bytes * 2, full.page_bytes)
                    self.assertLess(layout.workspace_bytes, full.workspace_bytes)
            with envs.SGLANG_KVARN_DECODE_SPLITS.override("8"):
                fixed = KVarNLayout.from_config(kvc, 6)
                self.assertEqual(fixed.splits, 8)
                self.assertFalse(fixed.adaptive)
            with envs.SGLANG_KVARN_DECODE_SPLITS.override("bad"):
                with self.assertRaisesRegex(ValueError, "SGLANG_KVARN_DECODE_SPLITS"):
                    KVarNLayout.from_config(kvc, 6)
            kvc.spec_algorithm.is_none = lambda: False
            with patch(
                "sglang.srt.runtime_context.max_speculative_num_draft_tokens",
                return_value=4,
            ):
                spec = KVarNLayout.from_config(kvc, 6)
            self.assertEqual(spec.page_bytes, layout.page_bytes)
            self.assertEqual(
                spec.fixed_bytes - layout.fixed_bytes,
                4 * 6 * 4 * 4 * kv * 128 + (2 << 20),
            )
            self.assertEqual(spec.capacity(spec.fixed_bytes + spec.page_bytes), 128)
            for tp in (3, 8):
                parallel.return_value = SimpleNamespace(attn_tp_size=tp)
                with self.assertRaisesRegex(ValueError, "heads"):
                    KVarNLayout.from_config(kvc, 6)

    def test_incompatible_settings(self):
        args = dict(
            attention_backend="kvarn",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            kv_cache_dtype="kvarn_k4v4",
            device="cuda",
            page_size=64,
            max_running_requests=4,
            chunked_prefill_size=1024,
            tp_size=1,
            pp_size=1,
            dp_size=1,
            dcp_size=1,
            speculative_algorithm=None,
            enable_hierarchical_cache=False,
            cpu_offload_gb=0,
            disaggregation_mode="null",
            enable_unified_memory=False,
            enable_memory_saver=False,
            enable_page_major_kv_layout=False,
            enable_kv_cache_sharding=False,
            enable_hisparse=False,
            enable_mixed_chunk=False,
            enable_two_batch_overlap=False,
            enable_streaming_session=False,
            prefill_only_disable_kv_cache=False,
        )
        with patch(
            "sglang.srt.arg_groups.kv_cache_hook.get_platform",
            return_value=SimpleNamespace(is_cuda=True, device_sm=86),
        ):
            _check_kvarn(SimpleNamespace(**args))
            for g, mismatch in [(64, 128), (128, 64)]:
                for bits in (2, 4):
                    cfg = SimpleNamespace(**args)
                    cfg.kv_cache_dtype = f"kvarn_k4v{bits}_g{g}"
                    cfg.page_size = g
                    _check_kvarn(cfg)
                    cfg.page_size = mismatch
                    with self.assertRaisesRegex(ValueError, "page-size"):
                        _check_kvarn(cfg)
            for tp in (2, 4):
                _check_kvarn(SimpleNamespace(**(args | {"tp_size": tp})))
            for algo in ("EAGLE", "EAGLE3", "STANDALONE", "DFLASH"):
                _check_kvarn(
                    SimpleNamespace(
                        **(
                            args
                            | {
                                "speculative_algorithm": algo,
                                "speculative_eagle_topk": 1,
                            }
                        )
                    )
                )
            for override in [
                dict(prefill_attention_backend="triton"),
                dict(kv_cache_dtype="auto"),
                dict(page_size=1),
                dict(enable_hierarchical_cache=True),
                {"speculative_algorithm": "EAGLE", "speculative_eagle_topk": 2},
                {"speculative_algorithm": "NGRAM"},
                {
                    "speculative_algorithm": "EAGLE",
                    "speculative_draft_kv_cache_dtype": "auto",
                },
                {
                    "attention_backend": "triton",
                    "kv_cache_dtype": "auto",
                    "speculative_draft_attention_backend": "kvarn",
                },
                dict(enable_unified_memory=True),
                dict(cpu_offload_gb=1),
                dict(disaggregation_mode="decode"),
                {"pp_size": 2},
                {"dp_size": 2},
                {"dcp_size": 2},
                dict(chunked_prefill_size=-1),
                dict(max_running_requests=None),
                {"max_running_requests": -1},
            ]:
                with (
                    self.subTest(override=override),
                    self.assertRaisesRegex(ValueError, "[Kk][Vv]ar[Nn]|kvarn"),
                ):
                    _check_kvarn(SimpleNamespace(**(args | override)))
            _check_kvarn(
                SimpleNamespace(
                    **(
                        args
                        | dict(
                            attention_backend="triton",
                            kv_cache_dtype="auto",
                            page_size=1,
                        )
                    )
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
