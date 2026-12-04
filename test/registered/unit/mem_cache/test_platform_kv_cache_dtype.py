"""KV cache dtypes that out-of-tree platform plugins register."""

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.choices import (
    KV_CACHE_DTYPE_CHOICES,
    QSA_INDEXER_DTYPE_CHOICES,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache import platform_kv_cache_dtype
from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    UnquantizedKVCacheMethod,
)
from sglang.srt.mem_cache.qsa_kv_pool import (
    QSATokenToKVPool,
    resolve_qsa_indexer_dtype,
)
from sglang.srt.model_executor import pool_configurator as pc
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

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
                    enable_page_major_kv_layout=False, enable_unified_memory=False
                ),
            ),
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
                req_to_token_pool=None,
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


_QSA_NAME = "example_platform_qsa_int8"


class TestPlatformQSAIndexerDtype(CustomTestCase):
    def setUp(self):
        choices = list(QSA_INDEXER_DTYPE_CHOICES)
        self.addCleanup(QSA_INDEXER_DTYPE_CHOICES.__setitem__, slice(None), choices)
        registry = patch.dict(
            platform_kv_cache_dtype._REGISTERED_QSA_INDEXER_DTYPES, clear=True
        )
        registry.start()
        self.addCleanup(registry.stop)

    def test_registration_adds_cli_choice_once_and_resolves(self):
        platform_kv_cache_dtype.register_qsa_indexer_dtype(
            _QSA_NAME, storage_dtype=torch.int8
        )
        platform_kv_cache_dtype.register_qsa_indexer_dtype(
            _QSA_NAME, storage_dtype=torch.int8
        )
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(
            ["--model-path", "dummy", "--qsa-indexer-dtype", _QSA_NAME]
        )
        self.assertEqual(args.qsa_indexer_dtype, _QSA_NAME)
        self.assertEqual(QSA_INDEXER_DTYPE_CHOICES.count(_QSA_NAME), 1)
        self.assertEqual(resolve_qsa_indexer_dtype(_QSA_NAME), torch.int8)

    def test_registration_rejects_built_in_and_conflicting_names(self):
        for built_in in ("auto", "bfloat16", "fp8_e4m3"):
            with self.subTest(built_in=built_in), self.assertRaisesRegex(
                ValueError, "already built in"
            ):
                platform_kv_cache_dtype.register_qsa_indexer_dtype(
                    built_in, storage_dtype=torch.int8
                )
        platform_kv_cache_dtype.register_qsa_indexer_dtype(
            _QSA_NAME, storage_dtype=torch.int8
        )
        with self.assertRaisesRegex(ValueError, "already registered"):
            platform_kv_cache_dtype.register_qsa_indexer_dtype(
                _QSA_NAME, storage_dtype=torch.float8_e4m3fn
            )
        with self.assertRaisesRegex(ValueError, "Unsupported --qsa-indexer-dtype"):
            resolve_qsa_indexer_dtype("unknown_qsa_dtype")

    def test_resolve_qsa_kv_pool_class_and_cell_size(self):
        class CustomQSAPool(QSATokenToKVPool):
            @classmethod
            def qsa_bytes_per_token(
                cls,
                *,
                kv_heads: int,
                head_dim: int,
                compress_ratio: int,
                num_layers: int,
                compressed_dtype: torch.dtype = torch.bfloat16,
            ) -> int:
                base = super().qsa_bytes_per_token(
                    kv_heads=kv_heads,
                    head_dim=head_dim,
                    compress_ratio=compress_ratio,
                    num_layers=num_layers,
                    compressed_dtype=compressed_dtype,
                )
                return base + 4 * num_layers

        platform_kv_cache_dtype.register_qsa_indexer_dtype(
            _QSA_NAME, storage_dtype=torch.int8
        )
        platform = SimpleNamespace(get_kv_pool_cls=lambda *, kind: None)
        with patch.object(kcc, "current_platform", platform):
            self.assertIs(
                kcc.KVCacheConfigurator._resolve_qsa_kv_pool_class(QSATokenToKVPool),
                QSATokenToKVPool,
            )

        platform = SimpleNamespace(
            get_kv_pool_cls=lambda *, kind: CustomQSAPool if kind == "qsa" else None
        )
        with patch.object(kcc, "current_platform", platform):
            self.assertIs(
                kcc.KVCacheConfigurator._resolve_qsa_kv_pool_class(QSATokenToKVPool),
                CustomQSAPool,
            )

        bad_platform = SimpleNamespace(get_kv_pool_cls=lambda *, kind: object)
        with (
            patch.object(kcc, "current_platform", bad_platform),
            self.assertRaisesRegex(TypeError, "expected a subclass of QSATokenToKVPool"),
        ):
            kcc.KVCacheConfigurator._resolve_qsa_kv_pool_class(QSATokenToKVPool)

        qsa_profile = SimpleNamespace(kv_heads=2, head_dim=64, compress_ratio=4)
        with (
            patch.object(pc, "current_platform", platform),
            patch.object(
                pc, "get_model", return_value=SimpleNamespace(qsa_indexer_dtype=_QSA_NAME)
            ),
            patch(
                "sglang.srt.layers.attention.qsa.config.parse_qsa_profile",
                return_value=qsa_profile,
            ),
        ):
            cell_size = pc.DefaultPoolConfigurator._compute_qsa_cell_size(
                hf_config=object(),
                num_layers=3,
                kv_shard_size=2,
            )
        # 2 * ((2 * 64 * 1 // 4 * 3) + 4 * 3) = 2 * (96 + 12) = 216
        self.assertEqual(cell_size, 216)

    def test_qwen_sparse_backend_accepts_qsa_pool_subclass(self):
        class CustomQSAPool(QSATokenToKVPool):
            pass

        full_pool = MHATokenToKVPool.__new__(MHATokenToKVPool)
        full_pool.quant_method = UnquantizedKVCacheMethod()
        full_pool.dtype = torch.bfloat16

        pool = CustomQSAPool.__new__(CustomQSAPool)
        pool.full_kv_pool = full_pool

        self.assertTrue(QwenSparseAttnBackend._supports_fused_kv_pool(pool))


if __name__ == "__main__":
    unittest.main()
