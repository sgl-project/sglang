"""CPU regressions for NPU DSA indexer pool layer ownership."""

import contextlib
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import memory_pool_npu
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
    _quantize_npu_indexer_activation,
)
from sglang.srt.mem_cache.kv_cache_configurator import configurator as kcc
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
    QUANT_MODE_TOKEN_INT8,
    resolve_indexer_quant_mode,
)
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestNPUIndexerLayerLayout(CustomTestCase):
    def test_mooncake_pp_prefill_pairs_packed_kv_and_compact_indexer_layers(self):
        from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

        owners = (0, 1, 2, *range(6, 78, 4))
        config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            indexer_types=["full" if i in owners else "shared" for i in range(78)],
        )

        def build_pool(role, start, end):
            prefill = role == "prefill"
            model = SimpleNamespace(
                hf_config=config,
                index_head_dim=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            )
            with (
                get_context().override_server_args(
                    disaggregation_mode=role,
                    disaggregation_transfer_backend="mooncake",
                    disaggregation_decode_host_receive_threshold=1,
                    tp_size=2,
                    pp_size=2 if prefill else 1,
                    enable_prefill_cp=prefill,
                    attn_cp_size=2 if prefill else 1,
                    attention_backend="ascend",
                    moe_a2a_backend="ascend_ops",
                    page_size=128,
                    max_running_requests=1,
                ) as args,
                get_parallel().override(attn_dcp_rank=0),
                envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(not prefill),
                envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(not prefill),
                patch.object(kcc.sizing_helpers, "_is_npu", True),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                    return_value=True,
                ),
            ):
                kvc = SimpleNamespace(
                    model_config=model,
                    kv_cache_dtype=torch.float8_e4m3fn,
                    kv_cache_dtype_str="fp8_e4m3",
                    server_args=args,
                    is_draft_worker=False,
                    use_combined_kv_buffer=False,
                    use_mla_backend=True,
                    layer_info=SimpleNamespace(
                        start_layer=start,
                        end_layer=end,
                        num_effective_layers=end - start,
                    ),
                    device="cpu",
                    modelslim_cache_layout=None,
                )
                return kcc.KVCacheConfigurator._build_ascend_mla_kv_pool(
                    kvc,
                    max_total_num_tokens=128,
                    max_running_requests=1,
                    is_dsa_model=True,
                )

        prefill = [build_pool("prefill", 0, 39), build_pool("prefill", 39, 78)]
        copy_sfa_module = (
            "sgl_kernel_npu.operators.attention."
            "fused_quant_scatter_copy_sparse_flash_attention_v2"
        )
        copy_sfa = Mock(spec=["validate_fused_fp8_kv_layout"])
        with patch.dict("sys.modules", {copy_sfa_module: copy_sfa}):
            decode = build_pool("decode", 0, 78)
        copy_sfa.validate_fused_fp8_kv_layout.assert_called_once_with(
            kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, page_size=128
        )
        self.assertEqual(
            prefill[0].indexer_layer_ids + prefill[1].indexer_layer_ids, owners
        )
        self.assertEqual(decode.indexer_layer_ids, owners)
        # Supply a CPU stand-in for the packed FP8 host pages registered by decode.
        host_kv = torch.empty((78, 1, 128, 1, 656), dtype=torch.uint8)
        decode.pd_host_pool = SimpleNamespace(buffers=[host_kv])

        def packed_kv(pool):
            _, _, page_sizes = pool.get_contiguous_buf_infos()
            return pool.get_kv_layer_ids(), page_sizes

        def indexer_state(pool):
            ptrs, _, page_sizes = pool.get_state_buf_infos()
            buffers = [*pool.index_k_buffer, *pool.index_k_scale_buffer]
            self.assertEqual(ptrs, [buf.data_ptr() for buf in buffers])
            return pool.get_state_layer_ids(), page_sizes

        def assert_paired(entries, expected_ids):
            dst_ids, dst_sizes = entries(decode)
            self.assertEqual(dst_ids, expected_ids)
            received = []
            for stage in prefill:
                src_ids, src_sizes = entries(stage)
                for src, dst in build_transfer_entry_pairs(
                    src_ids, dst_ids, len(src_sizes), len(dst_sizes)
                ):
                    self.assertEqual(
                        (src_ids[src], src_sizes[src]), (dst_ids[dst], dst_sizes[dst])
                    )
                    received.append(dst)
            self.assertCountEqual(received, range(len(dst_ids)))

        # Mooncake pairs packed KV and replicated DSA state independently.
        assert_paired(packed_kv, list(range(78)))
        assert_paired(indexer_state, [*owners, *owners])

    def test_arch35_pd_compact_layout_uses_same_owners_on_both_roles(self):
        memory = SimpleNamespace(
            enable_hierarchical_cache=False,
            enable_hisparse=False,
            enable_unified_cache_external_linker=False,
        )
        with (
            patch.object(kcc.sizing_helpers, "_is_npu", True),
            patch.object(kcc.sizing_helpers, "get_memory", return_value=memory),
            patch.object(kcc.sizing_helpers, "get_disagg") as disagg,
            patch.object(kcc.sizing_helpers, "get_parallel") as parallel,
            patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch35") as arch35,
        ):
            for role, backend in product(("prefill", "decode"), ("ascend", "mooncake")):
                disagg.return_value = SimpleNamespace(
                    disaggregation_mode=role, disaggregation_transfer_backend=backend
                )
                fp8 = torch.float8_e4m3fn
                for is_arch35, pp, dcp, dtype, offload, fused, compact in (
                    (True, 1, 1, fp8, True, True, True),
                    (True, 1, 1, fp8, True, False, True),
                    (True, 1, 1, fp8, False, True, True),
                    (True, 1, 1, fp8, False, False, True),
                    (True, 1, 1, torch.bfloat16, True, True, False),
                    (
                        True,
                        2,
                        1,
                        fp8,
                        False,
                        False,
                        (role, backend) == ("prefill", "mooncake"),
                    ),
                    (True, 1, 2, fp8, True, True, False),
                    (False, 1, 1, fp8, True, True, False),
                ):
                    with (
                        self.subTest(
                            role=role,
                            backend=backend,
                            is_arch35=is_arch35,
                            pp=pp,
                            dcp=dcp,
                            dtype=dtype,
                            offload=offload,
                            fused=fused,
                        ),
                        envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(offload),
                        envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(fused),
                    ):
                        arch35.return_value = is_arch35
                        parallel.return_value = SimpleNamespace(
                            pp_size=pp, attn_dcp_size=dcp
                        )
                        self.assertEqual(
                            kcc.sizing_helpers.should_elide_dsa_index_k(
                                is_draft_worker=False, kv_cache_dtype=dtype
                            ),
                            compact,
                        )
                        self.assertFalse(
                            kcc.sizing_helpers.should_elide_dsa_index_k(
                                is_draft_worker=True, kv_cache_dtype=dtype
                            )
                        )

    def test_non_arch35_dsa_pool_uses_only_active_indexer_layers(self):
        """Shared layers must not consume indexer slots on non-arch35 NPU."""
        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.modelslim_cache_layout = None
        configurator.device = "cpu"
        configurator.is_draft_worker = False
        configurator.kv_cache_dtype = torch.bfloat16
        configurator.kv_cache_dtype_str = "bf16"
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
            patch.object(
                kcc.sizing_helpers, "should_elide_dsa_index_k", return_value=True
            ),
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
        from sglang.srt.mem_cache.kv_cache_configurator import pool_sizing as pc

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
                    patch.object(kcc.sizing_helpers, "_is_npu", True),
                    patch.object(
                        kcc.sizing_helpers,
                        "should_elide_dsa_index_k",
                        return_value=False,
                    ),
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
                        return_value=SimpleNamespace(
                            enable_hisparse=False, hisparse_backend="private"
                        ),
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
        # An FP8 DSA main inherits the MXFP8 quantized-indexer recipe when no
        # explicit --indexer-kv-cache-dtype is given.
        self.assertEqual(
            resolve_indexer_quant_mode(None, torch.float8_e4m3fn), QUANT_MODE_MXFP8
        )
        self.assertEqual(
            resolve_indexer_quant_mode("int8", torch.bfloat16), QUANT_MODE_TOKEN_INT8
        )
        with self.assertRaises(ValueError):
            resolve_indexer_quant_mode("int8", torch.float8_e4m3fn)
        # An explicit v2 recipe may quantize the indexer cache over a BF16
        # main store (arch35; enforced at argument-resolution time).
        self.assertEqual(
            resolve_indexer_quant_mode("fp8_e4m3", torch.bfloat16),
            QUANT_MODE_TOKEN_FP8,
        )

    def test_empty_input_scale_matches_int8_cache(self):
        """A batch with no tokens still writes its (empty) scale to the pool,
        whose INT8 scale buffer rejects anything but FP16."""
        x = torch.empty(0, 128, dtype=torch.bfloat16)
        k, scale = _quantize_npu_indexer_activation(
            x, None, torch.int8, torch.float16, quant_mode=QUANT_MODE_TOKEN_INT8
        )
        self.assertEqual((k.dtype, scale.dtype), (torch.int8, torch.float16))


if __name__ == "__main__":
    import unittest

    unittest.main()
