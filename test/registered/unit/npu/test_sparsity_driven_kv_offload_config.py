import importlib
import os
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
    get_sparse_kv_budget,
    get_sparse_kv_offload_mode,
    get_sparsity_driven_kv_offload_cell_size,
    get_sparsity_driven_kv_offload_sparse_context_len,
    is_fused_sparse_kv_offload_enabled,
    is_sparsity_driven_kv_offload_enabled,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context, get_parallel, get_server_args
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")


def _make_glm51_model_config():
    hf_config = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"],
        index_head_dim=128,
        index_topk=1536,
    )
    hf_config.get_text_config = lambda: hf_config
    return SimpleNamespace(
        hf_config=hf_config,
        index_head_dim=128,
    )


def _glm_indexer_types():
    full_layers = {0, 1, *range(2, 78, 4)}
    return ["full" if layer_id in full_layers else "shared" for layer_id in range(78)]


class TestSparsityDrivenKVOffloadConfig(CustomTestCase):
    def test_fused_pd_decode_transport_and_parallelism(self):
        from sglang.srt.environ import envs

        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config."
        parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, dcp_enabled=False)
        disagg = SimpleNamespace(
            disaggregation_mode="decode",
            disaggregation_decode_enable_local_prefill=False,
            enable_pd_role_switch=False,
            disaggregation_transfer_backend="ascend",
            disaggregation_decode_host_receive_threshold=1,
        )
        model = _make_glm51_model_config()

        def enabled():
            return is_fused_sparse_kv_offload_enabled(
                model_config=model, use_mla_backend=True
            )

        with (
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            patch(prefix + "is_npu", return_value=True),
            patch(prefix + "attention_backends", return_value=("ascend", "ascend")),
            patch(prefix + "get_disagg", return_value=disagg),
            patch(prefix + "get_parallel", return_value=parallel),
            patch(
                prefix + "get_schedule",
                return_value=SimpleNamespace(max_running_requests=8),
            ),
            patch(
                prefix + "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="NONE"),
            ),
        ):
            for backend in ("ascend", "mooncake"):
                disagg.disaggregation_transfer_backend = backend
                self.assertTrue(enabled())
            for field in ("index_init_tokens", "index_local_tokens"):
                with (
                    self.subTest(field=field),
                    patch.object(model.hf_config, field, 1, create=True),
                    self.assertRaisesRegex(ValueError, field),
                ):
                    enabled()
            with (
                patch.object(disagg, "disaggregation_mode", "null"),
                patch.object(disagg, "enable_pd_role_switch", True),
                self.assertRaisesRegex(ValueError, "role switching"),
            ):
                enabled()
            for obj, attribute, value, message in (
                (disagg, "disaggregation_transfer_backend", "fake", "transfer backend"),
                (
                    disagg,
                    "disaggregation_decode_host_receive_threshold",
                    0,
                    "host receive threshold",
                ),
                (parallel, "pp_size", 2, "PP=1"),
                (parallel, "attn_cp_size", 2, "context parallelism"),
                (parallel, "dcp_enabled", True, "DCP disabled"),
                (disagg, "enable_pd_role_switch", True, "role switching"),
            ):
                with (
                    self.subTest(attribute=attribute),
                    patch.object(obj, attribute, value),
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        enabled()

    def test_fused_prefill_keeps_full_kv_pool_and_legacy_mode(self):
        from sglang.srt.environ import envs

        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config."
        model = _make_glm51_model_config()
        model.hf_config.index_topk = 2048
        disagg = SimpleNamespace(
            disaggregation_mode="prefill",
            enable_pd_role_switch=False,
            disaggregation_transfer_backend="ascend",
            disaggregation_decode_host_receive_threshold=1,
        )
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            patch(prefix + "is_npu", return_value=True),
            patch(prefix + "attention_backends", return_value=("ascend", "ascend")),
            patch(prefix + "get_disagg", return_value=disagg),
            patch(
                prefix + "get_schedule",
                return_value=SimpleNamespace(max_running_requests=8, page_size=64),
            ),
            patch(
                prefix + "get_parallel",
                return_value=SimpleNamespace(
                    pp_size=1, attn_cp_size=1, dcp_enabled=False
                ),
            ),
            patch(
                prefix + "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="NONE"),
            ),
        ):
            for mode in ("prefill", "decode", "null"):
                disagg.disaggregation_mode = mode
                with self.subTest(mode=mode):
                    self.assertEqual(
                        is_fused_sparse_kv_offload_enabled(
                            model_config=model, use_mla_backend=True
                        ),
                        mode != "prefill",
                    )
                    self.assertEqual(
                        get_sparse_kv_offload_mode(
                            model_config=model, use_mla_backend=True
                        ),
                        None if mode == "prefill" else "fused",
                    )
            disagg.disaggregation_mode = "prefill"
            self.assertTrue(
                is_sparsity_driven_kv_offload_enabled(
                    model_config=model, use_mla_backend=True
                )
            )
            with envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(False):
                self.assertEqual(
                    get_sparse_kv_offload_mode(
                        model_config=model, use_mla_backend=True
                    ),
                    "legacy",
                )

    def test_copy_sfa_heads_follow_model_and_attention_tp(self):
        from sglang.srt.environ import envs

        model = _make_glm51_model_config()
        model.kv_lora_rank, model.qk_rope_head_dim = 512, 64
        model.num_attention_heads = 80
        model.hf_config.index_n_heads = 32
        model.hf_config.index_topk = 2048
        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config."
        with (
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0),
            patch(
                prefix + "get_parallel", return_value=SimpleNamespace(attn_tp_size=8)
            ),
            patch(
                prefix + "get_schedule",
                return_value=SimpleNamespace(
                    page_size=128,
                    prefill_max_requests=None,
                    max_running_requests=2,
                    max_total_tokens=None,
                ),
            ),
            patch(
                prefix + "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode="null", enable_pd_role_switch=False
                ),
            ),
            patch(prefix + "get_sparse_kv_max_query_width", return_value=1),
        ):
            for total_heads, native_heads in ((80, 10), (384, 48), (768, 128)):
                with self.subTest(total_heads=total_heads):
                    model.num_attention_heads = total_heads
                    plan = get_sparse_kv_budget(
                        model_config=model,
                        available_bytes=1 << 30,
                        index_k_and_draft_bytes_per_token=2 * 256,
                        context_len=4097,
                        num_layers=2,
                        top_k=2048,
                        kv_bytes_per_token=1152,
                    )
                    self.assertEqual(plan.copy_sfa_query_heads, native_heads)
                    self.assertNotIn("query_scale", plan.adapter_buffers)

    def test_budget_sizes_batch_metadata_from_resident_rows(self):
        from sglang.srt.environ import envs

        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config."
        with (
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0),
            patch(
                prefix + "get_parallel", return_value=SimpleNamespace(attn_tp_size=1)
            ),
            patch(
                prefix + "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode="null", enable_pd_role_switch=False
                ),
            ),
            patch(
                prefix + "get_schedule",
                return_value=SimpleNamespace(
                    page_size=128,
                    prefill_max_requests=None,
                    max_running_requests=17,
                    max_total_tokens=None,
                ),
            ),
            patch(
                prefix + "get_spec",
                return_value=SimpleNamespace(speculative_num_draft_tokens=1),
            ),
        ):
            plan = get_sparse_kv_budget(
                model_config=SimpleNamespace(
                    num_attention_heads=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    index_head_dim=128,
                    hf_config=SimpleNamespace(
                        architectures=["GlmMoeDsaForCausalLM"],
                        index_head_dim=128,
                        index_n_heads=64,
                        index_topk=2048,
                    ),
                ),
                available_bytes=1 << 30,
                index_k_and_draft_bytes_per_token=2 * 256,
                context_len=4097,
                num_layers=2,
                top_k=2048,
                kv_bytes_per_token=1152,
            )
        self.assertEqual(plan.resident_rows, 18)
        self.assertEqual(plan.adapter_buffers["miss_counts"].shape, (18,))
        self.assertEqual(plan.prefill_workspace_tokens, 4224)

    def test_prefill_workspace_role_and_request_cap(self):
        from sglang.srt.environ import envs

        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config."
        for mode, cap, rows in (
            ("null", None, 1),
            ("null", 8, 8),
            ("null", 0, 1),
            ("decode", 8, 0),
        ):
            with (
                self.subTest(mode=mode, cap=cap),
                envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
                envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0),
                patch(
                    prefix + "get_disagg",
                    return_value=SimpleNamespace(
                        disaggregation_mode=mode,
                        disaggregation_decode_enable_local_prefill=False,
                        disaggregation_decode_extra_slots=3,
                    ),
                ),
                patch(
                    prefix + "get_schedule",
                    return_value=SimpleNamespace(
                        page_size=128,
                        prefill_max_requests=cap,
                        max_running_requests=None,
                        max_total_tokens=None,
                    ),
                ),
                patch(
                    prefix + "get_parallel",
                    return_value=SimpleNamespace(attn_tp_size=1),
                ),
                patch(prefix + "get_sparse_kv_max_query_width", return_value=1),
            ):
                plan = get_sparse_kv_budget(
                    model_config=SimpleNamespace(
                        num_attention_heads=8,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        index_head_dim=128,
                        hf_config=SimpleNamespace(index_n_heads=64, index_topk=2048),
                    ),
                    available_bytes=2 * (2048 * 1152 + 256 * (256 + 4)) + 2 * 256 * 4,
                    index_k_and_draft_bytes_per_token=256,
                    context_len=129,
                    num_layers=1,
                    top_k=2048,
                    kv_bytes_per_token=1152,
                )
                self.assertEqual(plan.resident_rows, 3)
                self.assertEqual(plan.request_rows, 6 if mode == "decode" else 3)
                self.assertEqual(plan.prefill_workspace_tokens, rows * 256)

    def test_sparse_offload_cell_size_matches_compact_owner_count(self):
        model_config = _make_glm51_model_config()
        model_config.hf_config.indexer_types = _glm_indexer_types()
        with (
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_sparsity_driven_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.should_elide_dsa_index_k",
                return_value=True,
            ),
        ):
            cases = (
                (0, 78, 21),
                (20, 20, 5),
                (3, 3, 0),
            )
            for start_layer, num_layers, owner_layers in cases:
                with self.subTest(start_layer=start_layer, num_layers=num_layers):
                    self.assertEqual(
                        get_sparsity_driven_kv_offload_cell_size(
                            model_config=model_config,
                            use_mla_backend=True,
                            num_layers=num_layers,
                            element_size=2,
                            start_layer=start_layer,
                        ),
                        128 * owner_layers * 2,
                    )

        with (
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_sparsity_driven_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.should_elide_dsa_index_k",
                return_value=False,
            ) as should_elide,
        ):
            self.assertEqual(
                get_sparsity_driven_kv_offload_cell_size(
                    model_config=model_config,
                    use_mla_backend=True,
                    num_layers=78,
                    element_size=2,
                    kv_cache_dtype=torch.bfloat16,
                    is_draft_worker=True,
                ),
                128 * 78 * 2,
            )
            should_elide.assert_called_once_with(
                is_draft_worker=True, kv_cache_dtype=torch.bfloat16
            )

    def test_fp8_sparse_mtp_prices_kv_rows_compact_scales_and_native_draft(
        self,
    ):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv_cache_configurator import DefaultPoolConfigurator

        page_size = 128
        packed_row_bytes = 656
        copy_sfa_module = (
            "sgl_kernel_npu.operators.attention."
            "fused_quant_scatter_copy_sparse_flash_attention_v2"
        )
        copy_sfa = Mock(spec=["validate_fused_fp8_kv_layout"])
        model = _make_glm51_model_config()
        model.context_len = 8192
        model.kv_lora_rank = 512
        model.qk_rope_head_dim = 64
        model.num_attention_heads = 4
        model.linear_attn_registry_result = None
        model.hf_config.model_type = "glm_moe_dsa"
        model.hf_config.index_topk = 2048
        model.hf_config.index_n_heads = 64
        model.hf_config.indexer_types = ["normal", "shared", "normal", "shared"]
        mr = SimpleNamespace(
            model_config=model,
            layer_info=SimpleNamespace(
                start_layer=0, end_layer=4, num_effective_layers=4
            ),
            use_mla_backend=True,
            is_draft_worker=False,
            modelslim_cache_layout=None,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_dtype_str="fp8_e4m3",
            page_size=page_size,
            attn_dp_size=1,
            sparse_kv_budget_plan=None,
            spec_algorithm=SimpleNamespace(
                is_eagle=lambda: True, is_dflash_family=lambda: False
            ),
            draft_runners=(
                SimpleNamespace(
                    model_config=model,
                    layer_info=SimpleNamespace(num_effective_layers=1),
                    kv_cache_dtype=torch.float8_e4m3fn,
                    kv_cache_dtype_str="fp8_e4m3",
                    use_mla_backend=True,
                    spec_algorithm=SimpleNamespace(
                        is_eagle=lambda: True, is_dflash_family=lambda: False
                    ),
                ),
            ),
            fused_entry_bytes=lambda _: None,
        )

        with (
            get_context().override_server_args(
                attention_backend="ascend",
                enable_dsa_cache_layer_split=False,
                enable_hisparse=False,
                enable_hierarchical_cache=False,
                disaggregation_mode="decode",
                disaggregation_transfer_backend="ascend",
                disaggregation_decode_extra_slots=3,
                max_running_requests=4,
                page_size=page_size,
                speculative_algorithm="EAGLE",
                speculative_num_steps=2,
                speculative_num_draft_tokens=3,
                speculative_eagle_topk=1,
            ),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(8192),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers._is_npu",
                True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True
            ),
            get_parallel().override(
                tp_size=1, attn_tp_size=1, attn_dp_size=1, attn_cp_size=1
            ),
        ):
            mr.server_args = get_server_args()
            cfg = DefaultPoolConfigurator(mr)

            # Two compact target Indexer-K owners retain one FP32 scale per
            # token. The native one-layer draft keeps a packed 656-byte KV row
            # and its own full 132-byte quantized Indexer-K row.
            target_indexer_bytes = 2 * (128 + torch.float32.itemsize)
            draft_bytes = packed_row_bytes + 128 + torch.float32.itemsize
            self.assertEqual(
                cfg._compute_cell_size(mr, num_layers=4), target_indexer_bytes
            )
            self.assertEqual(cfg._cell_size, target_indexer_bytes + draft_bytes)
            self.assertEqual(cfg._fixed_overhead_bytes, 0)

            with patch.dict("sys.modules", {copy_sfa_module: copy_sfa}):
                cfg.calculate_pool_sizes(1 << 30, page_size)
            copy_sfa.validate_fused_fp8_kv_layout.assert_called_with(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                index_head_dim=128,
                page_size=page_size,
            )
            plan = mr.sparse_kv_budget_plan
            self.assertTrue(plan.uses_fp8_kv)
            self.assertEqual(plan.kv_cache_dim, 576)
            self.assertEqual(plan.kv_bytes_per_token, packed_row_bytes)
            self.assertEqual(plan.prefill_workspace_bytes, 0)
            self.assertEqual(plan.copy_sfa_query_heads, 8)
            self.assertEqual(plan.request_rows, 8)
            self.assertEqual(plan.resident_rows, 5)
            self.assertEqual(
                plan.resident_buffers["device_k_buffer"].shape,
                (5, 8192, 1, packed_row_bytes),
            )
            self.assertEqual(plan.resident_buffers["device_k_buffer"].dtype, torch.int8)
            self.assertNotIn("device_v_buffer", plan.resident_buffers)
            self.assertEqual(plan.device_kv_bytes, 5 * 4 * 8192 * packed_row_bytes)

            index_pages = 3
            index_k = torch.empty(
                (index_pages, page_size, 1, 128), dtype=torch.float8_e4m3fn
            )
            index_pool = SimpleNamespace(
                start_layer=0,
                kv_cache_dim=plan.kv_cache_dim,
                indexer_layer_ids=(0, 2),
                get_index_k_buffer=lambda layer_id: index_k,
            )
            with self.assertRaisesRegex(ValueError, "Packed FP8 KV row width"):
                plan.bind_index_k_pool(index_pool)
            index_pool.kv_cache_dim = packed_row_bytes
            plan.bind_index_k_pool(index_pool)
            self.assertEqual(
                plan.host_kv_spec.shape,
                (index_pages * page_size, 1, packed_row_bytes),
            )
            self.assertEqual(plan.host_kv_spec.dtype, torch.int8)
            self.assertEqual(
                plan.host_kv_bytes,
                index_pages * page_size * 4 * packed_row_bytes,
            )

    def test_fp8_fused_lim_rejects_mx_indexer_recipes_at_bind(self):
        """The fused FP8 LIM kernel only ships the token-wise recipe."""
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
            BudgetPlan,
        )
        from sglang.srt.mem_cache.kv_cache_dtype import (
            QUANT_MODE_MXFP4,
            QUANT_MODE_MXFP8,
            QUANT_MODE_TOKEN_FP8,
        )

        page_size = 4
        row_bytes = 656

        def make_plan(uses_fp8_kv):
            return BudgetPlan(
                request_rows=4,
                resident_rows=4,
                context_len=4 * page_size,
                num_layers=2,
                top_k=3,
                kv_dtype=torch.float8_e4m3fn if uses_fp8_kv else torch.bfloat16,
                kv_bytes_per_token=row_bytes,
                copy_sfa_query_heads=1,
                max_query_width=4,
                cache_tokens=2 * page_size,
                page_size=page_size,
                kv_head_num=1,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                index_head_dim=128,
                uses_fp8_kv=uses_fp8_kv,
            )

        def bind(plan, indexer_quant_mode):
            pool = SimpleNamespace(
                start_layer=0,
                indexer_layer_ids=(0,),
                kv_cache_dim=row_bytes,
                get_index_k_buffer=lambda _: torch.empty(
                    (6, page_size, 1, 128),
                    dtype=plan.kv_dtype,
                ),
            )
            if indexer_quant_mode is not None:
                pool.indexer_quant_mode = indexer_quant_mode
            plan.bind_index_k_pool(pool)

        for mode in (QUANT_MODE_MXFP8, QUANT_MODE_MXFP4):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "token-wise indexer recipe"):
                    bind(make_plan(True), mode)
        for mode in (QUANT_MODE_TOKEN_FP8, None):
            with self.subTest(mode=mode):
                bind(make_plan(True), mode)
        # The MX recipes stay legal for the BF16 (non-FP8) offload plan.
        bind(make_plan(False), QUANT_MODE_MXFP8)

    def test_glm_dsa_model_enables_sparse_kv_offload(self):
        with (
            patch.dict(
                os.environ,
                {"SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD": "1"},
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.attention_backends",
                return_value=("ascend", "ascend"),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_schedule",
                return_value=SimpleNamespace(max_running_requests=8),
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.get_memory",
                return_value=SimpleNamespace(
                    enable_hierarchical_cache=False,
                    enable_hisparse=False,
                    enable_unified_cache_external_linker=False,
                ),
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
        ):
            model_config = _make_glm51_model_config()
            model_config.hf_config.indexer_types = ["full", "full"]

            self.assertTrue(
                is_sparsity_driven_kv_offload_enabled(
                    model_config=model_config,
                    use_mla_backend=True,
                )
            )
            self.assertEqual(
                get_sparsity_driven_kv_offload_sparse_context_len(
                    model_config=model_config
                ),
                1536,
            )
            self.assertEqual(
                get_sparsity_driven_kv_offload_cell_size(
                    model_config=model_config,
                    use_mla_backend=True,
                    num_layers=2,
                    element_size=2,
                ),
                512,
            )

    def test_split_attention_backend_rejects_sparse_kv_offload(self):
        with (
            patch.dict(
                os.environ,
                {"SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD": "1"},
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.attention_backends",
                return_value=("ascend", "torch_native"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "Ascend MLA attention backend"):
                is_sparsity_driven_kv_offload_enabled(
                    model_config=_make_glm51_model_config(),
                    use_mla_backend=True,
                )

    def test_missing_request_capacity_uses_fused_hbm_fit(self):
        from sglang.srt.environ import envs

        prefix = "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config."
        disagg = SimpleNamespace(
            disaggregation_mode="null",
            enable_pd_role_switch=False,
            disaggregation_transfer_backend="ascend",
            disaggregation_decode_host_receive_threshold=1,
        )
        args = dict(model_config=_make_glm51_model_config(), use_mla_backend=True)
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            patch(prefix + "is_npu", return_value=True),
            patch(prefix + "attention_backends", return_value=("ascend", "ascend")),
            patch(prefix + "get_disagg", return_value=disagg),
            patch(
                prefix + "get_schedule",
                return_value=SimpleNamespace(max_running_requests=None),
            ),
            patch(
                prefix + "get_parallel",
                return_value=SimpleNamespace(
                    pp_size=1, attn_cp_size=1, dcp_enabled=False
                ),
            ),
            patch(
                prefix + "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="NONE"),
            ),
        ):
            with envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(False):
                with self.assertRaisesRegex(ValueError, "max_running_requests"):
                    get_sparse_kv_offload_mode(**args)
            with envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True):
                with self.assertRaisesRegex(ValueError, "max_running_requests"):
                    is_sparsity_driven_kv_offload_enabled(**args)
                for mode in ("null", "decode"):
                    with self.subTest(mode=mode):
                        disagg.disaggregation_mode = mode
                        self.assertEqual(get_sparse_kv_offload_mode(**args), "fused")
                disagg.disaggregation_mode = "prefill"
                with self.assertRaisesRegex(ValueError, "max_running_requests"):
                    get_sparse_kv_offload_mode(**args)


def _import_manager_module():
    # The manager imports the Ascend kernel package at module level.
    module_name = "sgl_kernel_npu.operators.mem_cache"
    vendor = ModuleType(module_name)
    for name in ("create_shm_tensor", "slot_map_lookup", "unidex_copy_inplace"):
        setattr(vendor, name, Mock(side_effect=AssertionError(f"Unexpected {name}")))
    with patch.dict(
        "sys.modules",
        {
            "sgl_kernel_npu": ModuleType("sgl_kernel_npu"),
            module_name: vendor,
        },
    ):
        return importlib.import_module(
            "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.manager"
        )


class TestSparseKVRequestAllocHook(CustomTestCase):
    def test_alloc_resets_slot_maps_of_newly_allocated_rows_only(self):
        """Allocating request rows through the hooked pool must reset the sparse
        slot map of each fresh row and keep the map of a request that keeps its row."""
        manager_module = _import_manager_module()
        pool = ReqToTokenPool(
            size=3, row_width=8, device="cpu", enable_memory_saver=False
        )
        manager = manager_module.SparseKVCacheManager.__new__(
            manager_module.SparseKVCacheManager
        )
        manager.device = "cpu"
        manager.layer_num = 2
        manager.device_slot_map = [
            torch.full((pool.req_to_token.shape[0], 16), -1, dtype=torch.int32)
            for _ in range(manager.layer_num)
        ]
        manager._install_req_alloc_hook(pool)

        chunked = SimpleNamespace(kv=ReqKvInfo())
        (chunked_row,) = pool.alloc([chunked])
        chunked.kv.kv_allocated_len = 4
        for slot_map in manager.device_slot_map:
            slot_map.fill_(7)

        rows = pool.alloc([chunked, SimpleNamespace(kv=ReqKvInfo())])

        self.assertEqual(rows[0], chunked_row)
        for slot_map in manager.device_slot_map:
            self.assertTrue(torch.all(slot_map[rows[1]] == -1))
            self.assertTrue(torch.all(slot_map[chunked_row] == 7))


if __name__ == "__main__":
    unittest.main()
