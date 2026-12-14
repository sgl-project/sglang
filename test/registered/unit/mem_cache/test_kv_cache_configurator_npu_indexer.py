"""CPU regressions for DSA pool layer layout: NPU indexer ownership, shared-KV elision."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.cp.utils as cp_utils_mod
from sglang.srt.hardware_backend.npu import memory_pool_npu
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
    _quantize_npu_indexer_activation,
)
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_TOKEN_INT8,
    resolve_indexer_quant_mode,
)
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestNPUIndexerLayerLayout(CustomTestCase):
    def test_non_arch35_dsa_pool_uses_only_active_indexer_layers(self):
        """Shared layers must not consume indexer slots on non-arch35 NPU."""
        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.modelslim_cache_layout = None
        configurator.device = "cpu"
        configurator.is_draft_worker = False
        configurator.kv_cache_dtype = torch.bfloat16
        configurator.layer_info = SimpleNamespace(
            start_layer=10,
            end_layer=14,
            num_effective_layers=4,
        )
        configurator.model_config = SimpleNamespace(
            hf_config=object(),
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            index_head_dim=32,
        )
        configurator.server_args = SimpleNamespace(indexer_kv_cache_dtype="int8")
        pool = object()

        with (
            patch.object(
                kcc,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=2),
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_parallel",
                return_value=SimpleNamespace(enable_dsa_cache_layer_split=False),
            ),
            patch.object(
                kcc,
                "get_schedule",
                return_value=SimpleNamespace(page_size=16),
            ),
            patch.object(
                kcc,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_memory_saver=False)
                ),
            ),
            patch.object(kcc, "_should_elide_dsa_index_k", return_value=True),
            patch.object(
                kcc,
                "dsa_layer_skips_topk",
                side_effect=lambda _config, layer_id: layer_id in (11, 13),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.memory_pool_npu.NPUMLATokenToKVPool",
                return_value=pool,
            ) as pool_class,
        ):
            result = configurator._build_ascend_mla_kv_pool(
                max_total_num_tokens=64,
                max_running_requests=4,
                is_dsa_model=True,
            )

        self.assertIs(result, pool)
        self.assertEqual(pool_class.call_args.args, (64,))
        self.assertEqual(pool_class.call_args.kwargs["index_size"], 128)
        self.assertEqual(pool_class.call_args.kwargs["indexer_layer_ids"], (10, 12))
        self.assertEqual(
            pool_class.call_args.kwargs["indexer_quant_mode"], QUANT_MODE_TOKEN_INT8
        )


class TestNPUIndexerMemorySizing(CustomTestCase):
    def test_npu_indexer_cell_size_matches_storage(self):
        from sglang.srt.model_executor import pool_configurator as pc

        configurator = pc.DefaultPoolConfigurator.__new__(pc.DefaultPoolConfigurator)
        cases = [
            (None, torch.bfloat16, 1, 256),
            (None, torch.bfloat16, 4, 64),
            ("int8", torch.bfloat16, 1, 130),
            (None, torch.int8, 1, 130),
            (None, torch.int8, 4, 33),
            ("int8", torch.bfloat16, 4, 33),
            (None, torch.float8_e4m3fn, 1, 132),
            (None, torch.float8_e4m3fn, 4, 33),
        ]  # (indexer_kv_cache_dtype, kv_cache_dtype, index_kpool, expected bytes/token/layer)
        for indexer_dtype, kv_dtype, kpool, expected in cases:
            with self.subTest(
                indexer_dtype=indexer_dtype, kv_dtype=kv_dtype, kpool=kpool
            ):
                kvc = SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(
                            architectures=["DeepseekV32ForCausalLM"],
                            index_topk=2048,
                            index_head_dim=128,
                            index_kpool=kpool,
                        )
                    ),
                    kv_cache_dtype=kv_dtype,
                    server_args=SimpleNamespace(indexer_kv_cache_dtype=indexer_dtype),
                    is_draft_worker=False,
                )
                with (
                    patch.object(pc, "_is_npu", True),
                    patch.object(kcc, "_should_elide_dsa_index_k", return_value=False),
                    patch.object(
                        pc,
                        "get_exec",
                        return_value=SimpleNamespace(
                            kernel=SimpleNamespace(
                                enable_fp4_indexer=False, enable_dsa_fp4_indexer=False
                            )
                        ),
                    ),
                    patch.object(
                        pc,
                        "get_memory",
                        return_value=SimpleNamespace(enable_hisparse=False),
                    ),
                ):
                    actual = configurator._compute_dsa_indexer_cell_size(
                        kvc=kvc, num_layers=1
                    )
                self.assertEqual(actual, expected)


class TestNPUIndexerInt8Cache(CustomTestCase):
    """--indexer-kv-cache-dtype=int8 may replace only the BF16 indexer cache."""

    def _build_pool(
        self,
        dtype,
        kv_cache_dim=None,
        indexer_quant_mode=None,
        hierarchical=False,
        index_kpool=1,
    ):
        with (
            get_context().override_server_args(enable_hierarchical_cache=hierarchical),
            get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0),
        ):
            page_size = 128 * index_kpool
            return memory_pool_npu.NPUMLATokenToKVPool(
                2 * page_size,
                page_size=page_size,
                dtype=dtype,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
                index_head_dim=128,
                kv_cache_dim=kv_cache_dim,
                indexer_quant_mode=indexer_quant_mode,
                index_kpool=index_kpool,
                index_kpool_compress=index_kpool > 1,
                max_running_requests=4 if index_kpool > 1 else None,
            )

    def test_int8_mode_supports_hierarchical_cache_in_server_args(self):
        from sglang.srt.arg_groups import kv_cache_hook

        args = ServerArgs(
            model_path="dummy",
            kv_cache_dtype="int8",
            indexer_kv_cache_dtype="int8",
            enable_hierarchical_cache=True,
        )
        with (
            override_platform(is_npu=True),
            patch.object(
                kv_cache_hook,
                "model_config_of",
                return_value=SimpleNamespace(index_head_dim=128),
            ),
        ):
            kv_cache_hook.handle_indexer_kv_cache_compatibility(args)

    def test_int8_mode_supports_hierarchical_cache_in_pool(self):
        pool = self._build_pool(
            torch.bfloat16,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
            hierarchical=True,
        )
        self.assertEqual(pool.index_k_buffer.dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float16)

    def test_int8_mode_swaps_only_the_bf16_indexer_cache(self):
        fp8_kv_cache_dim = 512 + 512 // 128 * 4 + 64 * 2
        cases = [
            # quant mode, kv dtype, kv_cache_dim, index K dtype, scale dtype
            (None, torch.bfloat16, None, torch.bfloat16, None),
            (QUANT_MODE_TOKEN_INT8, torch.bfloat16, None, torch.int8, torch.float16),
            # The FP8 KV cache already has an FP8 indexer; resolve rejects
            # int8 on top of it, and the pool must keep the FP8 indexer even
            # if the mode is passed in directly.
            (
                QUANT_MODE_TOKEN_INT8,
                torch.float8_e4m3fn,
                fp8_kv_cache_dim,
                torch.float8_e4m3fn,
                torch.float32,
            ),
        ]
        for quant_mode, dtype, kv_cache_dim, key_dtype, scale_dtype in cases:
            with self.subTest(quant_mode=quant_mode, dtype=dtype):
                # The packed FP8 pool only builds on arch35.
                arch35 = (
                    patch(
                        "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                        return_value=True,
                    )
                    if dtype == torch.float8_e4m3fn
                    else contextlib.nullcontext()
                )
                with arch35:
                    pool = self._build_pool(dtype, kv_cache_dim, quant_mode)
                scale = pool.index_k_scale_buffer
                self.assertEqual(pool.index_k_buffer.dtype, key_dtype)
                self.assertEqual(None if scale is None else scale.dtype, scale_dtype)

    def test_int8_mode_with_kpool_stores_int8_pooled_keys(self):
        pool = self._build_pool(
            torch.int8,
            kv_cache_dim=512 + 512 // 128 * 4 + 64 * 2,
            index_kpool=4,
        )
        self.assertEqual(pool.index_k_buffer.dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float16)
        self.assertEqual(pool.index_page_size, 128)
        self.assertEqual(
            pool.index_k_scale_buffer.shape,
            (*pool.index_k_buffer.shape[:-2], 1),
        )

    def test_kpool_bf16_accepts_int8_indexer_recipe(self):
        pool = self._build_pool(
            torch.bfloat16,
            indexer_quant_mode=QUANT_MODE_TOKEN_INT8,
            index_kpool=4,
        )
        self.assertEqual(pool.index_k_buffer.dtype, torch.int8)
        self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float16)

    def test_int8_main_defaults_lightning_indexer_to_int8(self):
        for hierarchical in (False, True):
            with self.subTest(hierarchical=hierarchical):
                pool = self._build_pool(
                    torch.int8,
                    kv_cache_dim=512 + 512 // 128 * 4 + 64 * 2,
                    hierarchical=hierarchical,
                )
                self.assertEqual(pool.index_k_buffer.dtype, torch.int8)
                self.assertEqual(pool.index_k_scale_buffer.dtype, torch.float16)

    def test_resolve_indexer_quant_mode(self):
        self.assertIsNone(resolve_indexer_quant_mode(None, torch.bfloat16))
        self.assertIsNone(resolve_indexer_quant_mode(None, torch.float8_e4m3fn))
        self.assertEqual(
            resolve_indexer_quant_mode("int8", torch.bfloat16), QUANT_MODE_TOKEN_INT8
        )
        with self.assertRaises(ValueError):
            resolve_indexer_quant_mode("int8", torch.float8_e4m3fn)
        with self.assertRaises(ValueError):
            resolve_indexer_quant_mode("fp8_e4m3", torch.bfloat16)

    def test_empty_input_scale_matches_int8_cache(self):
        """A batch with no tokens still writes its (empty) scale to the pool,
        whose INT8 scale buffer rejects anything but FP16."""
        x = torch.empty(0, 128, dtype=torch.bfloat16)
        k, scale = _quantize_npu_indexer_activation(x, None, torch.int8, torch.float16)
        self.assertEqual((k.dtype, scale.dtype), (torch.int8, torch.float16))


# Mistral Large 4: consumer layers read provider layer 35's latent KV.
_ML4_CONSUMER_LAYERS = {39, 43, 47, 51, 55, 59, 63, 67, 71}


def _ml4_configurator() -> SimpleNamespace:
    sources = [
        "35" if layer in _ML4_CONSUMER_LAYERS else str(layer) for layer in range(72)
    ]
    hf_config = SimpleNamespace(
        architectures=["MistralLarge4ForCausalLM"],
        index_topk=2048,
        kv_sharing_config={"source_layers_str": ",".join(sources)},
    )
    return SimpleNamespace(
        use_mla_backend=True,
        is_hybrid_swa=False,
        mambaish_config=None,
        is_draft_worker=False,
        model_config=SimpleNamespace(hf_config=hf_config),
        layer_info=SimpleNamespace(start_layer=0, end_layer=72),
    )


class TestDSASharedKVElision(CustomTestCase):
    def _elided_layers(self, **server_args):
        server_args = (
            dict(
                disaggregation_mode="null",
                disaggregation_transfer_backend="mooncake",
                enable_hierarchical_cache=False,
                enable_hisparse=False,
                enable_unified_cache_external_linker=False,
            )
            | server_args
        )
        with (
            get_context().override_server_args(**server_args),
            patch.object(
                cp_utils_mod,
                "get_glm_dsa_cp_layer_shard_info",
                return_value=(None, 1),
            ),
        ):
            flags = kcc.dsa_shared_kv_layer_flags(_ml4_configurator())
        return None if flags is None else {i for i, flag in enumerate(flags) if flag}

    def test_pd_backends_that_skip_zero_row_entries_elide_consumers(self):
        for mode in ("prefill", "decode"):
            for backend in ("mooncake", "nixl", "fake"):
                with self.subTest(mode=mode, backend=backend):
                    self.assertEqual(
                        self._elided_layers(
                            disaggregation_mode=mode,
                            disaggregation_transfer_backend=backend,
                        ),
                        _ML4_CONSUMER_LAYERS,
                    )
            # MoRI forbids 0-row non-state buffers.
            with self.subTest(mode=mode, backend="mori"):
                self.assertIsNone(
                    self._elided_layers(
                        disaggregation_mode=mode,
                        disaggregation_transfer_backend="mori",
                    )
                )

    def test_hicache_elides_consumers(self):
        self.assertEqual(
            self._elided_layers(enable_hierarchical_cache=True), _ML4_CONSUMER_LAYERS
        )

    def test_hicache_unified_key_scheme_keeps_consumers(self):
        """The unified key scheme rejects a host pool whose layer count skips elided layers."""
        self.assertIsNone(
            self._elided_layers(
                enable_hierarchical_cache=True, hicache_storage_key_scheme="unified"
            )
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
