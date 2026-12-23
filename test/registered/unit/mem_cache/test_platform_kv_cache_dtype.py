"""KV cache dtypes that out-of-tree platform plugins register."""

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.choices import KV_CACHE_DTYPE_CHOICES
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache import platform_kv_cache_dtype
from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_NAME = "example_platform_kv"


class TestPlatformKVCacheDtype(CustomTestCase):
    def setUp(self):
        # The registry and the CLI choices are process-global.
        choices = list(KV_CACHE_DTYPE_CHOICES)
        self.addCleanup(KV_CACHE_DTYPE_CHOICES.__setitem__, slice(None), choices)
        registry = patch.dict(
            platform_kv_cache_dtype._REGISTERED_KV_CACHE_DTYPES, clear=True
        )
        registry.start()
        self.addCleanup(registry.stop)

    def test_registration_adds_the_cli_choice_once(self):
        """General plugins load in every process, so registration repeats."""
        platform_kv_cache_dtype.register_kv_cache_dtype(_NAME)
        platform_kv_cache_dtype.register_kv_cache_dtype(_NAME)
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(["--model-path", "dummy", "--kv-cache-dtype", _NAME])
        self.assertEqual(args.kv_cache_dtype, _NAME)
        self.assertEqual(KV_CACHE_DTYPE_CHOICES.count(_NAME), 1)

    def test_registration_rejects_built_in_and_conflicting_names(self):
        with self.assertRaisesRegex(ValueError, "already built in"):
            platform_kv_cache_dtype.register_kv_cache_dtype("fp8_e4m3")
        platform_kv_cache_dtype.register_kv_cache_dtype(_NAME)
        with self.assertRaisesRegex(ValueError, "already registered"):
            platform_kv_cache_dtype.register_kv_cache_dtype(
                _NAME, storage_dtype=torch.float8_e4m3fn
            )

    @staticmethod
    def _build_pool(
        platform,
        *,
        use_mla_backend,
        attention_backend="triton",
        is_hybrid_swa=True,
        is_unlimited_ocr_v2=False,
    ):
        """Run the real pool dispatch for a hybrid DSA + SWA layout by default."""
        configurator = _configurator(kv_cache_dtype_str=_NAME)
        configurator.use_mla_backend = use_mla_backend
        configurator.is_hybrid_swa = is_hybrid_swa
        configurator.mambaish_config = None
        configurator.device = "cpu"
        configurator.model_config = SimpleNamespace(
            hf_config=None,
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            swa_kv_lora_rank=16,
            swa_qk_rope_head_dim=8,
        )
        configurator.layer_info = SimpleNamespace(
            full_attention_layer_ids=[0], swa_attention_layer_ids=[1]
        )
        with (
            patch.object(kcc, "current_platform", platform),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(
                    enable_page_major_kv_layout=False,
                    enable_unified_memory=False,
                    enable_hisparse=False,
                ),
            ),
            patch.object(kcc, "max_speculative_num_draft_tokens", return_value=None),
            patch.object(kcc, "_should_elide_dsa_index_k", return_value=False),
            patch.object(
                kcc,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(
                        attention_backend=attention_backend, enable_fp4_indexer=False
                    ),
                    features=SimpleNamespace(enable_memory_saver=False),
                ),
            ),
            patch.object(
                kcc, "get_schedule", return_value=SimpleNamespace(page_size=1)
            ),
            patch.object(kcc, "is_minimax_sparse", return_value=False),
            patch.object(kcc, "is_unlimited_ocr_v2", return_value=is_unlimited_ocr_v2),
            patch.object(kcc, "get_dsa_index_head_dim", return_value=8),
            patch.object(kcc, "calculate_mla_kv_cache_dim", return_value=24),
        ):
            configurator._build_token_to_kv_pool(
                sizes=SimpleNamespace(
                    max_total_num_tokens=8,
                    full_max_total_num_tokens=8,
                    swa_max_total_num_tokens=8,
                ),
                is_dsa_model=True,
                is_compressed_kv_model=False,
                req_to_token_pool=SimpleNamespace(
                    req_to_token=torch.zeros((1, 8), dtype=torch.int32)
                ),
            )

    @staticmethod
    def _configure(name):
        return configure_kv_cache_dtype(
            server_args_kv_cache_dtype=name,
            quant_config=None,
            model_dtype=torch.bfloat16,
            is_draft_worker=False,
            is_dflash=False,
            speculative_draft_attention_backend=None,
        )


def _configurator(*, kv_cache_dtype_str):
    configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    configurator.is_draft_worker = False
    configurator.kv_cache_dtype = torch.uint8
    configurator.kv_cache_dtype_str = kv_cache_dtype_str
    return configurator


if __name__ == "__main__":
    unittest.main()
