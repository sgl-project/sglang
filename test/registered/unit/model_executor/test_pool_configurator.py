"""CPU-only tests for pool_configurator.py: available_bytes -> MemoryPoolConfig."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    get_schedule,
    get_server_args,
    get_spec,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextlib.contextmanager
def mock_cpu_env(kv_size=2, tp_size=1, swa_eviction_interval=4):
    """Mock GPU-dependent state; swa_eviction_interval is kept small so the
    chunk-cap formula stays hand-computable."""
    from sglang.srt.environ import envs

    with (
        patch("torch._utils._element_size", return_value=kv_size),
        patch(
            "sglang.srt.model_executor.pool_configurator.is_float4_e2m1fn_x2",
            side_effect=lambda dtype: dtype == torch.float4_e2m1fn_x2,
        ),
        patch(
            "sglang.srt.mem_cache.kv_cache_configurator.is_float4_e2m1fn_x2",
            side_effect=lambda dtype: dtype == torch.float4_e2m1fn_x2,
        ),
        get_parallel().override(
            tp_size=tp_size,
            attn_tp_size=tp_size,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=1,
            moe_ep_group=None,
            moe_dp_size=1,
            moe_tp_size=tp_size,
        ),
        envs.SGLANG_SWA_EVICTION_INTERVAL.override(swa_eviction_interval),
    ):
        yield


def _publish_config(testcase, **fields):
    """Restored on the case's cleanup, so a failed case cannot leak a partial
    publish into a later file of a monolithic run."""
    override = get_context().override_server_args(**fields)
    override.install()
    testcase.addCleanup(override.restore)


def _make_model_runner(
    testcase,
    *,
    num_kv_heads=4,
    head_dim=64,
    v_head_dim=64,
    num_layers=32,
    use_mla_backend=False,
    is_hybrid_swa=False,
    full_attention_layer_ids=None,
    swa_attention_layer_ids=None,
    swa_num_kv_heads=None,
    swa_head_dim=None,
    swa_v_head_dim=None,
    swa_full_tokens_ratio=0.5,
    page_size=1,
    mambaish_config=None,
    disable_radix_cache=False,
    chunked_prefill_size=None,
    disable_overlap_schedule=False,
    sliding_window_size=None,
    speculative_num_draft_tokens=None,
    speculative_algorithm=None,
    speculative_num_steps=None,
    speculative_eagle_topk=None,
    disaggregation_mode="null",
    max_running_requests=None,
    disaggregation_decode_extra_slots=0,
    enable_unified_memory=False,
    enable_hisparse=False,
    hisparse_host_to_device_ratio=1,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    swa_kv_lora_rank=128,
    swa_qk_rope_head_dim=32,
):
    """Create a mock ModelRunner with the fields configurators need."""
    mr = MagicMock()

    mr.use_mla_backend = use_mla_backend
    mr.modelslim_cache_layout = None
    mr.is_draft_worker = False
    mr.sparse_kv_budget_plan = None
    mr.dflash_draft_cell_size_per_token = None
    mr.dflash_draft_loc_space_scale = 1
    mr.num_effective_layers = num_layers
    mr.start_layer = 0
    mr.end_layer = num_layers
    mr.dp_size = 1
    mr.page_size = page_size
    mr.mambaish_config = mambaish_config
    mr.is_hybrid_swa = is_hybrid_swa
    mr.sliding_window_size = sliding_window_size

    mc = SimpleNamespace()
    mc.head_dim = head_dim
    mc.num_attention_heads = 128
    mc.v_head_dim = v_head_dim
    mc.kv_lora_rank = kv_lora_rank
    mc.qk_rope_head_dim = qk_rope_head_dim
    mc.swa_kv_lora_rank = swa_kv_lora_rank
    mc.swa_qk_rope_head_dim = swa_qk_rope_head_dim
    mc.attention_arch = AttentionArch.MLA if use_mla_backend else AttentionArch.MHA
    mc.is_hybrid_swa = is_hybrid_swa
    mc.full_attention_layer_ids = (
        full_attention_layer_ids
        if full_attention_layer_ids is not None
        else list(range(num_layers))
    )
    mc.swa_attention_layer_ids = (
        swa_attention_layer_ids if swa_attention_layer_ids is not None else []
    )
    mc.swa_head_dim = swa_head_dim or head_dim
    mc.swa_v_head_dim = swa_v_head_dim or v_head_dim
    mc.get_num_kv_heads = lambda tp_size, dcp_size=1: num_kv_heads
    mc.get_swa_num_kv_heads = lambda tp_size: swa_num_kv_heads or num_kv_heads
    mc.hf_config = SimpleNamespace(architectures=["LlamaForCausalLM"])
    mc.hf_config.model_type = "llama"
    mc.hf_config.get_text_config = lambda: mc.hf_config
    mc.linear_attn_registry_result = None
    mc.context_len = 8192
    mc.is_draft_model = False
    mr.model_config = mc
    mr.kv_cache_dtype = "fake_bf16"

    # The configurator reads the published bags; mr.server_args still backs its
    # whole-object hand-offs.
    _publish_config(
        testcase,
        max_total_tokens=None,
        swa_full_tokens_ratio=swa_full_tokens_ratio,
        page_size=page_size,
        disable_radix_cache=disable_radix_cache,
        chunked_prefill_size=chunked_prefill_size,
        disable_overlap_schedule=disable_overlap_schedule,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        speculative_algorithm=speculative_algorithm,
        speculative_num_steps=speculative_num_steps,
        speculative_eagle_topk=speculative_eagle_topk,
        disaggregation_mode=disaggregation_mode,
        max_running_requests=max_running_requests,
        disaggregation_decode_extra_slots=disaggregation_decode_extra_slots,
        enable_unified_memory=enable_unified_memory,
        enable_hisparse=enable_hisparse,
        hisparse_config=(
            f'{{"host_to_device_ratio": {hisparse_host_to_device_ratio}}}'
        ),
        enable_hierarchical_cache=False,
        enable_dsa_cache_layer_split=False,
        kv_cache_dtype="auto",
    )
    mr.server_args = get_server_args()

    spec = MagicMock()
    spec.is_eagle.return_value = False
    spec.is_standalone.return_value = False
    spec.is_dflash.return_value = False
    spec.is_dflash_family.return_value = False
    spec.is_dspark.return_value = False
    spec.is_none.return_value = True
    mr.spec_algorithm = spec

    # Single stage: the runner's local hybrid-SWA view is the whole model's split.
    mr.layer_info = SimpleNamespace(
        start_layer=0,
        end_layer=num_layers,
        num_effective_layers=num_layers,
        swa_attention_layer_ids=list(mc.swa_attention_layer_ids),
        full_attention_layer_ids=list(mc.full_attention_layer_ids),
        draft_owns_its_depth=False,
    )
    mr.attn_dp_size = 1
    mr.pp_size = 1
    mr.pp_group = SimpleNamespace(rank_in_group=0)
    mr.spec_aux_config = SimpleNamespace(
        eagle_draft_num_layers=None,
        eagle_draft_swa_num_layers=None,
        dflash_draft_num_layers=None,
        draft_model_config=None,
    )
    # Fused draft KV is off unless a test opts in (a bare MagicMock return
    # would read as a truthy entry size and take the fused pricing branch).
    mr.fused_entry_bytes.return_value = None

    return mr


def _configure_dsa_model(model_runner):
    hf_config = model_runner.model_config.hf_config
    hf_config.architectures = ["GlmMoeDsaForCausalLM"]
    hf_config.index_topk = 2048
    hf_config.index_head_dim = 128
    hf_config.index_n_heads = 64
    model_runner.model_config.index_head_dim = 128


KV_SIZE = 2  # bf16


def _full_per_token(mr):
    mc = mr.model_config
    return mc.get_num_kv_heads(1) * (mc.head_dim + mc.v_head_dim) * KV_SIZE


def _swa_per_token(mr):
    mc = mr.model_config
    return mc.get_swa_num_kv_heads(1) * (mc.swa_head_dim + mc.swa_v_head_dim) * KV_SIZE


def _actual_memory_used(mr, config):
    """Compute actual memory consumed by the pool sizes in config."""
    mc = mr.model_config
    full_pt = _full_per_token(mr)
    swa_pt = _swa_per_token(mr)
    nf = len(mc.full_attention_layer_ids)
    ns = len(mc.swa_attention_layer_ids)

    if mr.is_hybrid_swa:
        full = config.full_max_total_num_tokens or 0
        swa = config.swa_max_total_num_tokens or 0
        return full * full_pt * nf + swa * swa_pt * ns
    else:
        return config.max_total_num_tokens * full_pt * (nf + ns)


class TestDefaultConfigurator(CustomTestCase):
    """Default (MHA): available_bytes -> tokens, memory invariant holds."""

    def _run(self, available_bytes, page_size=1, **kwargs):
        mr = _make_model_runner(self, page_size=page_size, **kwargs)
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available_bytes, page_size)
        return mr, cfg, config

    def test_memory_utilization(self):
        """Memory used should be <= available and within 1% of available."""
        available = 10_000_000
        mr, cfg, config = self._run(available)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_constraint_respected(self):
        """calculate_pool_sizes_from_max_tokens respects the limit."""
        mr, cfg, config = self._run(10_000_000)
        with mock_cpu_env():
            constrained = cfg.calculate_pool_sizes_from_max_tokens(100, page_size=1)
        self.assertEqual(constrained.max_total_num_tokens, 100)

    def test_constraint_page_aligned(self):
        mr, cfg, _ = self._run(10_000_000, page_size=128)
        with mock_cpu_env():
            constrained = cfg.calculate_pool_sizes_from_max_tokens(1000, page_size=128)
        self.assertEqual(constrained.max_total_num_tokens, 896)  # 1000 // 128 * 128

    def test_npu_bf16_dsa_indexer_sizes_match_target_owners_and_draft_layers(self):
        from sglang.srt.model_executor import pool_configurator

        _publish_config(
            self,
            enable_hisparse=False,
            enable_hierarchical_cache=False,
            enable_unified_memory=False,
        )
        # GLM-5.2's candidate config marks 0, 1, 2, then every fourth layer
        # from 6 as "full" and the intervening layers as "shared".
        owner_ids = {0, 1, 2, *range(6, 78, 4)}
        hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            index_head_dim=128,
            indexer_types=[
                "full" if layer_id in owner_ids else "shared" for layer_id in range(78)
            ],
        )

        def make_kvc(*, start_layer, end_layer, is_draft_worker):
            return SimpleNamespace(
                model_config=SimpleNamespace(hf_config=hf_config),
                layer_info=SimpleNamespace(
                    start_layer=start_layer, end_layer=end_layer
                ),
                kv_cache_dtype=torch.bfloat16,
                server_args=SimpleNamespace(
                    enable_hisparse=False, indexer_kv_cache_dtype=None
                ),
                is_draft_worker=is_draft_worker,
                mambaish_config=None,
            )

        configurator = object.__new__(pool_configurator.DefaultPoolConfigurator)
        target = make_kvc(start_layer=0, end_layer=78, is_draft_worker=False)
        draft = make_kvc(start_layer=78, end_layer=79, is_draft_worker=True)
        # The MTP draft uses the target's config but has one local layer at 78.
        # Its existing all-layers policy remains independent of target sharing.
        with (
            mock_cpu_env(kv_size=2),
            patch.object(pool_configurator, "_is_npu", True),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(0, 1),
            ),
        ):
            target_bytes = configurator._compute_dsa_indexer_cell_size(
                kvc=target, num_layers=78
            )
            draft_bytes = configurator._compute_dsa_indexer_cell_size(
                kvc=draft, num_layers=1, allocate_all_layers=True
            )

        self.assertEqual(len(owner_ids), 21)
        self.assertEqual(target_bytes, 21 * 128 * 2)
        self.assertEqual(draft_bytes, 1 * 128 * 2)

    def test_sparse_offload_cell_size_uses_compact_target_indexer_and_draft(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
            get_sparse_kv_budget,
        )
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(
            self,
            num_layers=78,
            use_mla_backend=True,
            page_size=128,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
        )
        _configure_dsa_model(mr)
        owner_ids = {0, 1, 2, *range(6, 78, 4)}
        mr.model_config.hf_config.indexer_types = [
            "full" if layer_id in owner_ids else "shared" for layer_id in range(78)
        ]
        mr.model_config.index_head_dim = 128
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_standalone.return_value = False
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1

        with (
            get_context().override_server_args(
                attention_backend="ascend",
                max_running_requests=2,
                page_size=128,
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_num_draft_tokens=4,
                speculative_eagle_topk=1,
            ),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(12288),
            mock_cpu_env(kv_size=2),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_fused_sparse_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparsity_driven_kv_offload_sparse_context_len",
                return_value=2048,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                wraps=get_sparse_kv_budget,
            ) as mock_sparse_budget,
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(None, 1),
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_layer_split_effective_num_layers",
                side_effect=lambda kvc, count: count,
            ),
        ):
            cfg = DefaultPoolConfigurator(mr)
            self.assertIsNone(mr.sparse_kv_budget_plan)
            second_cfg = DefaultPoolConfigurator(mr)
            mock_sparse_budget.assert_not_called()
            available = cfg._cell_size * 1_000_000
            sizes = cfg.calculate_pool_sizes(available, 128)
            selected_plan = mr.sparse_kv_budget_plan
            self.assertEqual(second_cfg.calculate_pool_sizes(available, 128), sizes)
            self.assertIs(mr.sparse_kv_budget_plan, selected_plan)

        # The compact target Indexer K and the draft's CKV/KPE and Indexer K
        # stay in HBM. BF16 LIM uses unscaled keys.
        self.assertEqual(len(owner_ids), 21)
        self.assertEqual(cfg._cell_size, (21 + 1) * 128 * 2 + 576 * 2)
        self.assertEqual(
            cfg.get_sparse_kv_hbm_sizing(
                available, sizes.max_total_num_tokens
            ).planned_bytes,
            cfg._fixed_overhead_bytes
            + selected_plan.managed_hbm_bytes
            + sizes.max_total_num_tokens * cfg._cell_size,
        )
        self.assertEqual(mock_sparse_budget.call_count, 1)

    def test_legacy_offload_does_not_reserve_fused_buffers(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(self, num_layers=2, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.model_config.index_head_dim = 128
        mr.kv_cache_dtype = torch.bfloat16
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(False),
            mock_cpu_env(kv_size=2),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_sparsity_driven_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                side_effect=AssertionError("Legacy must not resolve a fused budget"),
            ),
        ):
            cfg = DefaultPoolConfigurator(mr)
            sizes = cfg.calculate_pool_sizes(1 << 20, 128)

        self.assertEqual(sizes.max_total_num_tokens, 2048)
        self.assertEqual(cfg._cell_size, 2 * 128 * 2)
        self.assertEqual(cfg._fixed_overhead_bytes, 0)
        self.assertIsNone(mr.sparse_kv_budget_plan)


class TestHybridSWAConfigurator(CustomTestCase):
    """Hybrid SWA: full/swa split, ratio, memory invariant."""

    def _make_swa_runner(
        self,
        full_layers=16,
        swa_layers=16,
        ratio=0.5,
        page_size=1,
        enable_unified_memory=False,
    ):
        return _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=4,
            page_size=page_size,
            swa_full_tokens_ratio=ratio,
            enable_unified_memory=enable_unified_memory,
        )

    def _run(self, available_bytes, **kwargs):
        mr = self._make_swa_runner(**kwargs)
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available_bytes, get_schedule().page_size)
        return mr, cfg, config

    def test_memory_utilization(self):
        """Memory used should be <= available and within 1% of available."""
        available = 10_000_000
        mr, _, config = self._run(available)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_step5_budget_leaves_room_for_request_slot_rings(self):
        from sglang.srt.configs.step5 import Step5Config
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        mr = self._make_swa_runner(full_layers=4, swa_layers=12)
        mr.model_config.hf_config = Step5Config(
            sparse_config={
                "proxy_dim": 256,
                "sparse_indexer_num_heads": 16,
                "sparse_indexer_rope_dim": 32,
                "sparse_indexer_num_k_heads": 1,
                "num_provider_groups": 4,
                "region_block_size": 8,
                "topk": 512,
            }
        )
        mr.attn_dp_size = 1
        mr._unified_sized = None
        mr.post_capture_kv_active = False
        mr._post_capture_decode_graph_max_bs = lambda: (
            KVCacheConfigurator._post_capture_decode_graph_max_bs(mr)
        )
        mr.resolve_max_num_reqs = lambda token_capacity: (
            KVCacheConfigurator.resolve_max_num_reqs(mr, token_capacity)
        )
        slot_bytes = (2 * 8 * 256 * 2 + 8 * 8) * 4

        def used_bytes(config, full_tokens):
            index_keys = full_tokens * (256 // 8) * 4
            rings = (mr.resolve_max_num_reqs(full_tokens) + 1) * slot_bytes
            return _actual_memory_used(mr, config) + index_keys + rings

        for available in (10_000_000, 256 * 1024 * 1024):
            with self.subTest(available=available):
                with mock_cpu_env():
                    from sglang.srt.model_executor.pool_configurator import (
                        create_memory_pool_configurator,
                    )

                    cfg = create_memory_pool_configurator(mr)
                    config = cfg.calculate_pool_sizes(available, 1)
                full_tokens = config.full_max_total_num_tokens
                self.assertGreater(full_tokens, 0)
                used = used_bytes(config, full_tokens)
                self.assertLessEqual(used, available)
                self.assertGreater(used, available * 0.99)

    def test_draft_does_not_inherit_target_shared_byte_budget(self):
        """A separate draft pool must not allocate the target's byte envelope again."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        mr, _, config = self._run(1 << 20, enable_unified_memory=True)
        self.assertIsNotNone(config.unified_memory_pool_bytes)
        configurator = object.__new__(KVCacheConfigurator)
        configurator.model_config = mr.model_config
        configurator.is_hybrid_swa = True
        configurator.use_mla_backend = False
        configurator.is_draft_worker = False
        target = configurator._derive_pool_sizes(config=config)
        configurator.is_draft_worker = True
        draft = configurator._derive_pool_sizes(config=config)
        self.assertEqual(
            target.unified_memory_pool_bytes, config.unified_memory_pool_bytes
        )
        self.assertIsNone(draft.unified_memory_pool_bytes)
        self.assertEqual(
            draft.full_max_total_num_tokens, config.full_max_total_num_tokens
        )
        self.assertEqual(
            draft.swa_max_total_num_tokens, config.swa_max_total_num_tokens
        )

    def test_unified_capacity_is_maximal_with_draft_pool(self):
        page_size = 8
        full_layers = 2
        swa_layers = 1
        draft_layers = 2
        draft_swa_layers = 1
        ratio = 0.5
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=ratio,
            page_size=page_size,
            enable_unified_memory=True,
            speculative_algorithm="EAGLE",
        )
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = draft_layers
        mr.spec_aux_config.eagle_draft_swa_num_layers = draft_swa_layers

        full_bytes_per_token = _full_per_token(mr)
        swa_bytes_per_token = _swa_per_token(mr)
        target_full_bytes_per_token = full_bytes_per_token * full_layers
        draft_bytes_per_token = (
            full_bytes_per_token * (draft_layers - draft_swa_layers)
            + swa_bytes_per_token * draft_swa_layers
        )

        def allocation_bytes(full_tokens, *, include_reserved_draft_page=True):
            swa_tokens = int(full_tokens * ratio) // page_size * page_size
            target_bytes = (
                full_tokens * target_full_bytes_per_token
                + swa_tokens * swa_bytes_per_token * swa_layers
            )
            virtual_span = max(target_bytes // target_full_bytes_per_token - 1, 0)
            draft_tokens = (virtual_span + page_size - 1) // page_size * page_size
            if include_reserved_draft_page:
                draft_tokens += page_size
            return target_bytes + draft_tokens * draft_bytes_per_token

        expected_full_tokens = 10 * page_size
        available = allocation_bytes(
            expected_full_tokens + page_size,
            include_reserved_draft_page=False,
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size)

        full_tokens = config.full_max_total_num_tokens
        self.assertEqual(full_tokens % page_size, 0)
        self.assertEqual(full_tokens, expected_full_tokens)
        self.assertLessEqual(allocation_bytes(full_tokens), available)
        self.assertGreater(allocation_bytes(full_tokens + page_size), available)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_mla_uses_full_and_swa_latent_geometry(
        self,
        mock_calculate_mla_kv_cache_dim,
    ):
        """Hybrid MLA pools must not be sized from MHA head geometry."""
        available = 10_000_000
        full_layers = 2
        swa_layers = 3
        swa_kv_lora_rank = 128
        swa_qk_rope_head_dim = 32
        mr = _make_model_runner(
            self,
            num_kv_heads=32,
            head_dim=256,
            v_head_dim=256,
            use_mla_backend=True,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(full_layers)),
            swa_attention_layer_ids=list(range(full_layers, full_layers + swa_layers)),
            swa_num_kv_heads=16,
            swa_head_dim=128,
            swa_v_head_dim=128,
            swa_kv_lora_rank=swa_kv_lora_rank,
            swa_qk_rope_head_dim=swa_qk_rope_head_dim,
            swa_full_tokens_ratio=0.5,
        )

        with mock_cpu_env(kv_size=2):
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        expected_full_per_token = 576 * 2
        expected_swa_per_token = (swa_kv_lora_rank + swa_qk_rope_head_dim) * 2
        self.assertEqual(cfg._full_per_token, expected_full_per_token)
        self.assertEqual(cfg._swa_per_token, expected_swa_per_token)
        mock_calculate_mla_kv_cache_dim.assert_called_once()

        used = (
            config.full_max_total_num_tokens * expected_full_per_token * full_layers
            + config.swa_max_total_num_tokens * expected_swa_per_token * swa_layers
        )
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_ratio_respected(self):
        """swa_tokens ~= full_tokens * ratio (within page alignment)"""
        available = 10_000_000
        for ratio in [0.25, 0.5, 0.75, 1.0]:
            mr, _, config = self._run(available, ratio=ratio, page_size=1)
            full = config.full_max_total_num_tokens
            swa = config.swa_max_total_num_tokens
            self.assertEqual(swa, int(full * ratio), f"ratio={ratio}")

    def test_ratio_with_page_alignment(self):
        """With page alignment, swa_tokens = align(full_tokens * ratio)"""
        available = 10_000_000
        mr, _, config = self._run(available, ratio=0.5, page_size=128)
        full = config.full_max_total_num_tokens
        swa = config.swa_max_total_num_tokens
        self.assertEqual(full % 128, 0)
        self.assertEqual(swa % 128, 0)
        self.assertEqual(swa, (int(full * 0.5) // 128) * 128)

    def test_constraint_respected(self):
        """full_tokens = constrained value after re-run"""
        mr, cfg, _ = self._run(10_000_000, page_size=1)
        with mock_cpu_env():
            config = cfg.calculate_pool_sizes_from_max_tokens(200, page_size=1)
        self.assertEqual(config.full_max_total_num_tokens, 200)
        self.assertEqual(config.swa_max_total_num_tokens, 100)

    def test_constraint_memory_within_budget(self):
        """After constraint, memory <= original budget (but less than profiled due to constraint)."""
        available = 10_000_000
        mr, cfg, original = self._run(available, page_size=1)
        user_limit = original.full_max_total_num_tokens // 2
        with mock_cpu_env():
            config = cfg.calculate_pool_sizes_from_max_tokens(
                user_limit, get_schedule().page_size
            )
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        # constrained should use roughly half the memory
        original_used = _actual_memory_used(mr, original)
        self.assertAlmostEqual(used / original_used, 0.5, delta=0.01)

    def test_different_layer_counts(self):
        """Asymmetric full/swa layer counts"""
        available = 10_000_000
        mr, _, config = self._run(available, full_layers=24, swa_layers=8, ratio=0.5)
        used = _actual_memory_used(mr, config)
        self.assertLessEqual(used, available)
        self.assertEqual(
            config.swa_max_total_num_tokens,
            int(config.full_max_total_num_tokens * 0.5),
        )

    def test_swa_request_cap_accounts_for_spec_topk_page_rounding(self):
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=4,
            sliding_window_size=8,
            page_size=4,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_eagle_topk=2,
            speculative_num_draft_tokens=5,
            disable_overlap_schedule=True,
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=4)

        # decode_alloc = reach = 2 * max(2 pages * 4 * topk 2, 5) + 3 = 35;
        # per req = trailing 32 + 35 = 67; cap = 67 * 2 + chunk 4 + page 4 = 142,
        # page-aligned to 144.
        self.assertEqual(config.swa_max_total_num_tokens, 144)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_with_overlap_counts_two_chunks(self):
        # decode_alloc = reach = 2 * max(6, 5) = 12 (page 1); per req = trailing
        # 29 + 12 = 41; cap = 41 * 2 + 2 chunks * 4 + page 1 = 91.
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=4,
            sliding_window_size=8,
            page_size=1,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_eagle_topk=2,
            speculative_num_draft_tokens=5,
            disable_overlap_schedule=False,
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        self.assertEqual(config.swa_max_total_num_tokens, 91)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_accounts_for_draft_swa_layers(self):
        """Draft SWA tensors consume the same fixed-capacity pool as target SWA."""
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            disable_radix_cache=True,
            chunked_prefill_size=4,
            sliding_window_size=8,
            page_size=1,
            max_running_requests=2,
        )
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        mr.spec_aux_config.eagle_draft_swa_num_layers = 1

        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        full_tokens = config.full_max_total_num_tokens
        swa_tokens = config.swa_max_total_num_tokens
        used = full_tokens * _full_per_token(mr) + swa_tokens * _swa_per_token(mr) * 2
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_swa_request_cap_drops_prefill_for_disagg_decode(self):
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=1000,
            sliding_window_size=4,
            page_size=1,
            max_running_requests=10,
            disaggregation_mode="decode",
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        # disagg decode drops the prefill term: per req = 4 + 1 + 4 + 1 = 10.
        self.assertEqual(config.swa_max_total_num_tokens, 100)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_prefill_holds_window_plus_chunk(self):
        available = 1_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=16,
            sliding_window_size=8,
            page_size=4,
            max_running_requests=2,
            disaggregation_mode="prefill",
            disable_overlap_schedule=False,  # overlap -> 2 chunks in flight
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=4)

        # per req = trailing(window(8) + eviction(4) + page(4)) + decode_alloc(4)
        # = 20. Global prefill = 2*chunk(16) + page(4) = 36.
        # cap = 20 * max_running_requests(2) + 36 = 76.
        self.assertEqual(config.swa_max_total_num_tokens, 76)
        self.assertLessEqual(_actual_memory_used(mr, config), available)

    def test_swa_request_cap_disagg_decode_pre_alloc(self):
        # decode adds disaggregation_decode_extra_slots in-transfer slots to the
        # request count (num_reserved_decode_tokens is a full-pool concern, not SWA).
        available = 2_000_000
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=0.5,
            disable_radix_cache=True,
            chunked_prefill_size=1000,
            sliding_window_size=4,
            page_size=1,
            max_running_requests=10,
            disaggregation_mode="decode",
            disaggregation_decode_extra_slots=2,
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        # active per req = 4 + 1 + 4 + 1 = 10 for the 10 running requests; the 2
        # in-transfer extra slots hold only window + page = 4 + 1 = 5 each.
        # cap = 10 * 10 + 5 * 2 = 110.
        self.assertEqual(config.swa_max_total_num_tokens, 110)
        self.assertLessEqual(_actual_memory_used(mr, config), available)


class TestPerWorkerRequestSplit(CustomTestCase):
    """A --max-running-requests cap below the attention DP size must still leave
    every worker one request slot, not zero."""

    def test_max_num_reqs_keeps_one_slot_below_dp_size(self):
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        _publish_config(self, max_running_requests=1)
        kvc = SimpleNamespace(
            attn_dp_size=4,
            mambaish_config=None,
            model_config=SimpleNamespace(context_len=8192),
        )
        self.assertEqual(KVCacheConfigurator.resolve_max_num_reqs(kvc, 1 << 20), 1)

    def test_chunk_cache_cap_sizes_one_request_below_dp_size(self):
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
            swa_num_kv_heads=4,
            disable_radix_cache=True,
            chunked_prefill_size=1000,
            sliding_window_size=4,
            page_size=1,
            max_running_requests=1,
            disaggregation_mode="decode",
        )
        mr.attn_dp_size = 4
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(1_000_000, page_size=1)

        # One request per worker at 4 + 1 + 4 + 1 = 10 SWA tokens, the same
        # per-request cost as test_chunk_cache_cap_drops_prefill_for_disagg_decode.
        self.assertEqual(config.swa_max_total_num_tokens, 10)


class TestAllSWAConfigurator(CustomTestCase):
    """All-SWA (full_layers=0): special case."""

    def _run(self, available_bytes, ratio=0.5, page_size=1, **kwargs):
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=[],
            swa_attention_layer_ids=list(range(32)),
            swa_num_kv_heads=4,
            swa_full_tokens_ratio=ratio,
            page_size=page_size,
            **kwargs,
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available_bytes, page_size)
        return mr, cfg, config

    def test_memory_utilization(self):
        """Memory used should be <= available and within 1% of available."""
        available = 10_000_000
        mr, _, config = self._run(available)
        swa_pt = _swa_per_token(mr)
        ns = len(mr.model_config.swa_attention_layer_ids)
        used = config.swa_max_total_num_tokens * swa_pt * ns
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)

    def test_constraint_respected(self):
        mr, cfg, _ = self._run(10_000_000, page_size=1)
        with mock_cpu_env():
            config = cfg.calculate_pool_sizes_from_max_tokens(500, page_size=1)
        self.assertEqual(config.max_total_num_tokens, 500)
        self.assertEqual(config.swa_max_total_num_tokens, 500)


class TestEagleConfigurator(CustomTestCase):
    """EAGLE: draft KV cache must be accounted for so total allocation fits in budget."""

    def test_sparse_mtp_reserves_target_manager_and_full_draft_kv(self):
        """Target admission reserves full draft KV alongside the target offload manager."""
        import torch

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
            get_sparse_kv_budget,
        )
        from sglang.srt.mem_cache.allocation_sizing import (
            get_req_to_token_row_width,
        )
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(
            self,
            num_layers=4,
            use_mla_backend=True,
            page_size=128,
            max_running_requests=2,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        with (
            get_context().override_server_args(
                attention_backend="ascend",
                max_running_requests=2,
                page_size=128,
                speculative_algorithm="EAGLE",
                speculative_num_steps=2,
                speculative_num_draft_tokens=3,
                speculative_eagle_topk=1,
            ),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(8192),
            # Isolate the hardware predicate; all config decisions are real.
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            mock_cpu_env(),
        ):
            cfg = DefaultPoolConfigurator(mr)
            options = dict(
                model_config=mr.model_config,
                available_bytes=1 << 40,
                index_k_and_draft_bytes_per_token=5 * 128 * 2 + 576 * 2,
                context_len=get_req_to_token_row_width(mr.model_config.context_len),
                top_k=2048,
                kv_bytes_per_token=576 * 2,
            )
            unpadded = get_sparse_kv_budget(num_layers=4, **options)
            manager_bytes = unpadded.managed_hbm_bytes
            # Five BF16 index-K layers and the draft's full KV. Only the
            # target owns bounded residency; BF16 index keys have no scales.
            cell_size = 5 * 128 * 2 + 576 * 2
            self.assertEqual(cfg._cell_size, cell_size)
            available = manager_bytes + 2 * unpadded.context_len * cell_size
            sizes = cfg.calculate_pool_sizes(available, 128)
            self.assertEqual(sizes.max_total_num_tokens, 2 * unpadded.context_len)
            self.assertEqual(mr.sparse_kv_budget_plan.managed_hbm_bytes, manager_bytes)
            self.assertEqual(
                cfg.get_sparse_kv_hbm_sizing(
                    available, sizes.max_total_num_tokens
                ).planned_bytes,
                manager_bytes + sizes.max_total_num_tokens * cell_size,
            )

            # With automatic C, charge the plan for query width times TopK.
            with envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0):
                mr.sparse_kv_budget_plan = None
                automatic = DefaultPoolConfigurator(mr)
                automatic.calculate_pool_sizes(available, 128)
                plan = mr.sparse_kv_budget_plan
                self.assertEqual(plan.cache_tokens, 3 * 2048)
                self.assertEqual(plan.device_kv_bytes, 3 * 4 * (3 * 2048) * 1152)

            # Eager MLP-sync alignment does not change the allocated budget.
            with get_parallel().override(
                tp_size=16,
                attn_tp_size=8,
                attn_dp_size=2,
                attn_cp_size=1,
                attn_dp_enabled=True,
                moe_ep_size=16,
                moe_dp_size=1,
                moe_tp_size=1,
            ):
                padded = get_sparse_kv_budget(num_layers=4, **options)
                self.assertEqual(padded.device_kv_bytes, 3 * 4 * 8192 * 1152)
                self.assertEqual(padded.resident_rows, unpadded.resident_rows)
                self.assertEqual(padded.copy_sfa_query_heads, 16)
                self.assertEqual(padded.managed_hbm_bytes, unpadded.managed_hbm_bytes)

    def test_sparse_mtp_budget_rows_follow_attention_dp_worker_capacity(self):
        """Budget the target manager per attention-DP worker, including PD slots."""
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config import (
            get_sparse_kv_budget,
        )
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        mr = _make_model_runner(
            self,
            num_layers=4,
            use_mla_backend=True,
            page_size=128,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1

        cases = (
            # requested, attention-DP, outer DP, PD extras, expected rows
            (8, 1, 1, 0, 9),
            (8, 2, 1, 0, 5),
            (8, 4, 1, 0, 3),
            (8, 1, 2, 0, 9),
            (2, 4, 1, 0, 2),
            (10, 4, 1, 3, 6),
        )
        with (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(8192),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator._should_elide_dsa_index_k",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                return_value=(None, 1),
            ),
            patch(
                "sglang.srt.layers.cp.utils.get_glm_dsa_layer_split_effective_num_layers",
                side_effect=lambda kvc, count: count,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_fused_sparse_kv_offload_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparsity_driven_kv_offload_sparse_context_len",
                return_value=2048,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.get_sparse_kv_budget",
                wraps=get_sparse_kv_budget,
            ) as mock_sparse_budget,
            mock_cpu_env(tp_size=16),
        ):
            for requested, attn_dp, dp, extra, expected_rows in cases:
                with self.subTest(
                    requested=requested,
                    attn_dp=attn_dp,
                    dp=dp,
                    extra=extra,
                ):
                    mock_sparse_budget.reset_mock()
                    with (
                        get_context().override_server_args(
                            attention_backend="ascend",
                            max_running_requests=requested,
                            page_size=128,
                            speculative_algorithm="EAGLE",
                            speculative_num_steps=2,
                            speculative_num_draft_tokens=3,
                            speculative_eagle_topk=1,
                            disaggregation_mode="decode" if extra else "null",
                            disaggregation_decode_extra_slots=extra,
                        ),
                        get_parallel().override(
                            dp_size=dp,
                            tp_size=16,
                            attn_tp_size=16 // attn_dp,
                            attn_dp_size=attn_dp,
                        ),
                    ):
                        mr.dp_size = dp
                        mr.attn_dp_size = attn_dp
                        mr.sparse_kv_budget_plan = None
                        configurator = DefaultPoolConfigurator(mr)
                        self.assertIsNone(mr.sparse_kv_budget_plan)
                        mock_sparse_budget.assert_not_called()
                        configurator.calculate_pool_sizes(1 << 30, 128)
                        plan = mr.sparse_kv_budget_plan
                        self.assertEqual(plan.request_rows, expected_rows)
                        self.assertEqual(plan.resident_rows, expected_rows - extra)
                        self.assertEqual(plan.num_layers, 4)

                    mock_sparse_budget.assert_called_once()

    def test_pd_sparse_best_effort_sets_the_running_limit(self):
        self._check_sparse_running_limit("decode", 3)

    def test_mixed_sparse_best_effort_sets_the_running_limit(self):
        self._check_sparse_running_limit("null", 0)

    def _check_sparse_running_limit(self, mode, extra_rows):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
            resolve_sparse_kv_budget,
        )
        from sglang.srt.mem_cache.allocation_sizing import (
            get_req_to_token_row_width,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        page_size = 128
        max_running_requests, attn_dp_size = 8, 2
        cache_tokens = 6144
        mr = _make_model_runner(
            self,
            num_layers=4,
            use_mla_backend=True,
            page_size=page_size,
            max_running_requests=max_running_requests,
            disaggregation_mode=mode,
            disaggregation_decode_extra_slots=extra_rows,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        mr.attn_dp_size = attn_dp_size
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        mr.config_from_budget.side_effect = lambda budget: (
            KVCacheConfigurator.config_from_budget(mr, budget)
        )
        mr._apply_token_constraints.side_effect = lambda tokens: (
            KVCacheConfigurator._apply_token_constraints(mr, tokens)
        )
        mr.resolve_max_num_reqs.side_effect = lambda tokens: (
            KVCacheConfigurator.resolve_max_num_reqs(mr, tokens)
        )
        mr._req_pool_pre_alloc_size.side_effect = lambda: (
            KVCacheConfigurator._req_pool_pre_alloc_size(mr)
        )

        server_args = dict(
            attention_backend="ascend",
            disaggregation_mode=mode,
            disaggregation_transfer_backend="ascend",
            prefill_max_requests=0,
            disaggregation_decode_extra_slots=extra_rows,
            page_size=page_size,
            max_running_requests=max_running_requests,
            num_reserved_decode_tokens=8192,
            speculative_algorithm="EAGLE",
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        with (
            get_context().override_server_args(**server_args, max_total_tokens=None),
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
            envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
            envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(cache_tokens),
            patch(
                "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.is_npu",
                return_value=True,
            ),
            patch("sglang.srt.model_executor.pool_configurator._is_npu", True),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            mock_cpu_env(tp_size=attn_dp_size),
            get_parallel().override(
                dp_size=attn_dp_size, attn_tp_size=1, attn_dp_size=attn_dp_size
            ),
        ):
            # Target and draft Indexer K plus the draft's full MLA KV.
            index_k_and_draft_bytes_per_token = 5 * 128 * 2 + 576 * 2

            context_len = get_req_to_token_row_width(mr.model_config.context_len)
            aligned_context_len = (context_len + page_size - 1) // page_size * page_size
            slot_map_bytes_per_request = aligned_context_len * 4 * torch.int32.itemsize
            fixed_slot_map_bytes = 2 * slot_map_bytes_per_request
            request_bytes = (
                cache_tokens * 4 * 576 * 2
                + aligned_context_len * index_k_and_draft_bytes_per_token
                + slot_map_bytes_per_request
            )

            # The tightest of HBM, complete contexts and the per-rank request limit wins.
            for available, cap, bs in (
                (2 * request_bytes + fixed_slot_map_bytes - 1, None, 1),
                (2 * request_bytes + fixed_slot_map_bytes, None, 2),
                (5 * request_bytes + fixed_slot_map_bytes, 3 * aligned_context_len, 3),
                (
                    5 * request_bytes + fixed_slot_map_bytes,
                    3 * aligned_context_len - 1,
                    2,
                ),
                (2 * request_bytes + fixed_slot_map_bytes, 5 * aligned_context_len, 2),
                (5 * request_bytes + fixed_slot_map_bytes, None, 4),
            ):
                with self.subTest(available=available, cap=cap):
                    mr.sparse_kv_budget_plan = None
                    mr._profile_available_bytes.return_value = available
                    with (
                        get_schedule().override(max_total_tokens=cap),
                        patch(
                            "sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.config.resolve_sparse_kv_budget",
                            wraps=resolve_sparse_kv_budget,
                        ) as resolve_plan,
                    ):
                        sizes, sizing = KVCacheConfigurator._resolve_memory_pool_config(
                            mr, pre_model_load_memory=0
                        )
                    self.assertEqual(resolve_plan.call_count, 1)
                    self.assertEqual(sizes.max_running_requests, bs)
                    plan = mr.sparse_kv_budget_plan
                    tokens = (
                        available - plan.managed_hbm_bytes
                    ) // index_k_and_draft_bytes_per_token
                    if cap is not None:
                        tokens = min(tokens, cap)
                    tokens = tokens // page_size * page_size
                    self.assertEqual(sizes.max_total_num_tokens, tokens)
                    index_k_and_draft_bytes = tokens * index_k_and_draft_bytes_per_token
                    planned_bytes = plan.managed_hbm_bytes + index_k_and_draft_bytes
                    self.assertEqual(
                        sizing.full_context_bytes_per_request, request_bytes
                    )
                    self.assertEqual(sizing.available_bytes, available)
                    self.assertEqual(sizing.planned_bytes, planned_bytes)
                    self.assertEqual(
                        sizing.index_k_and_draft_bytes, index_k_and_draft_bytes
                    )
                    self.assertEqual(plan.resident_rows, bs + 1)
                    self.assertEqual(plan.request_rows, bs + extra_rows + 1)
                    for name in ("device_k_buffer", "device_v_buffer"):
                        self.assertEqual(plan.resident_buffers[name].shape[0], bs + 1)
                    self.assertEqual(
                        plan.resident_buffers["device_slot_map"].shape[0],
                        bs + 2,
                    )
                    self.assertEqual(
                        plan.slot_map_bytes,
                        (bs + 2) * slot_map_bytes_per_request,
                    )
                    self.assertEqual(
                        plan.resident_buffers["last_prefix"].shape[0], bs + 2
                    )

            for available, cap, error in (
                (
                    5 * request_bytes + fixed_slot_map_bytes,
                    aligned_context_len - 1,
                    rf"max_total_tokens={aligned_context_len - 1}",
                ),
                (
                    request_bytes + fixed_slot_map_bytes - 1,
                    None,
                    "one sparse KV resident row",
                ),
                (request_bytes + fixed_slot_map_bytes, None, "Not enough memory"),
            ):
                with self.subTest(available=available, cap=cap):
                    mr.sparse_kv_budget_plan = None
                    mr._profile_available_bytes.return_value = available
                    with get_schedule().override(max_total_tokens=cap):
                        with self.assertRaisesRegex(RuntimeError, error):
                            KVCacheConfigurator._resolve_memory_pool_config(
                                mr, pre_model_load_memory=0
                            )
                    self.assertIsNone(mr.sparse_kv_budget_plan)

    def test_eagle_does_not_exceed_budget(self):
        """Total memory (target + draft KV cache) must not exceed available."""
        available = 10_000_000
        num_layers = 32
        eagle_draft_num_layers = 4

        mr = _make_model_runner(self, num_layers=num_layers)
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_standalone.return_value = False
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = eagle_draft_num_layers

        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, 1)

        full_pt = _full_per_token(mr)
        total_layers = num_layers + eagle_draft_num_layers
        used = config.max_total_num_tokens * full_pt * total_layers
        self.assertLessEqual(used, available)

    def _fp4_eagle_config(
        self,
        *,
        prefill_backend,
        native_scale_layout=True,
        draft_layers=4,
        implicit_mtp=False,
        draft_backend=None,
        draft_dtype=None,
        fused_entry=None,
        dcp_size=1,
    ):
        mr = _make_model_runner(self, num_layers=32)
        mr.kv_cache_dtype = torch.float4_e2m1fn_x2
        mr.kv_cache_dtype_str = "nvfp4"
        mr.model_config.get_num_kv_heads = lambda tp_size, dcp_size=1: 4 * dcp_size
        mr.device = "cpu"
        mr.model_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = (
            None if implicit_mtp else draft_layers
        )
        mr.spec_aux_config.draft_kv_num_layers = draft_layers
        mr.spec_aux_config.draft_model_config = SimpleNamespace(dtype=torch.bfloat16)
        mr.fused_entry_bytes.return_value = fused_entry
        _publish_config(
            self,
            kv_cache_dtype="nvfp4",
            attention_backend=None,
            prefill_attention_backend=prefill_backend,
            decode_attention_backend="trtllm_mha",
            speculative_draft_attention_backend=draft_backend,
            speculative_draft_kv_cache_dtype=draft_dtype,
        )
        mr.server_args = get_server_args()
        with (
            mock_cpu_env(kv_size=1, tp_size=dcp_size),
            get_parallel().override(attn_dcp_size=dcp_size),
            # Respect dtype overrides in the draft while keeping all tensors on CPU.
            patch(
                "torch._utils._element_size", side_effect=lambda dtype: dtype.itemsize
            ),
            patch(
                "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
                return_value=SimpleNamespace(is_sm100=native_scale_layout),
            ),
        ):
            from sglang.srt.model_executor.pool_configurator import (
                DefaultPoolConfigurator,
            )

            cfg = DefaultPoolConfigurator(mr)
            config = cfg.calculate_pool_sizes(10_000_000, page_size=1)
        return cfg, config

    def test_fp4_eagle_prices_each_workers_selected_buffers(self):
        # Four heads * 64 elements. SM100 mixed mode owns linear/native scales
        # and a shared FP8 workspace. SM120 reuses linear scales for native reads.
        for prefill, native_layout, expected in [
            ("flashinfer", True, 12_544),
            ("flashinfer", False, 11_392),
            ("trtllm_mha", True, 10_368),
            ("trtllm_mha", False, 10_368),
        ]:
            with self.subTest(prefill=prefill, native_layout=native_layout):
                cfg, config = self._fp4_eagle_config(
                    prefill_backend=prefill, native_scale_layout=native_layout
                )
                self.assertEqual(cfg._cell_size, expected)
                self.assertLessEqual(config.max_total_num_tokens * expected, 10_000_000)

    def test_fp4_eagle_reserves_implicit_mtp_private_pool(self):
        # The resolver keeps eagle_draft_num_layers=None for path-less MTP.
        # Its draft-mode KV layer count must still reserve a separate FP4 pool.
        for prefill, native_layout, expected in [
            ("flashinfer", True, 11_584),
            ("flashinfer", False, 10_528),
            ("trtllm_mha", True, 9_504),
            ("trtllm_mha", False, 9_504),
        ]:
            with self.subTest(prefill=prefill, native_layout=native_layout):
                cfg, config = self._fp4_eagle_config(
                    prefill_backend=prefill,
                    native_scale_layout=native_layout,
                    draft_layers=1,
                    implicit_mtp=True,
                )
                self.assertEqual(cfg._cell_size, expected)
                self.assertLessEqual(config.max_total_num_tokens * expected, 10_000_000)

    def test_fp4_eagle_draft_backend_keeps_allocator_selected_buffers(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        for target_prefill, draft_backend, target_cost, expected in [
            ("flashinfer", "trtllm_mha", 10_752, 12_544),
            ("trtllm_mha", "flashinfer", 9_216, 10_368),
        ]:
            with self.subTest(target=target_prefill, draft=draft_backend):
                cfg, _ = self._fp4_eagle_config(
                    prefill_backend=target_prefill, draft_backend=draft_backend
                )
                # Exercise the actual allocation recipe: the configurator reads
                # the shared server_args, regardless of the draft execution backend.
                allocator = object.__new__(KVCacheConfigurator)
                allocator.kv_cache_dtype = torch.float4_e2m1fn_x2
                allocator.kv_cache_dtype_str = "nvfp4"
                allocator.device = "cpu"
                allocator.page_size = 1
                allocator.server_args = get_server_args()
                allocator.model = None
                with (
                    mock_cpu_env(kv_size=1),
                    patch(
                        "sglang.srt.layers.quantization.fp4_kv_cache_quant_method."
                        "get_platform",
                        return_value=SimpleNamespace(is_sm100=True),
                    ),
                    patch.object(NVFP4KVCacheMethod, "load_scales_from_model"),
                ):
                    method = allocator._build_fp4_quant_method(num_layers=4)
                    allocated_draft_cost = method.compute_cell_size(4, 64, 4, 1)
                self.assertEqual(cfg._cell_size, expected)
                self.assertEqual(cfg._cell_size, target_cost + allocated_draft_cost)
                self.assertEqual(
                    method.needs_dequant_workspace(), target_prefill == "flashinfer"
                )

    def test_fp4_eagle_respects_draft_dtype_override(self):
        for draft_dtype, expected in [
            ("bf16", 14_848),
            ("fp8_e4m3", 12_800),
            # The draft's loaded quant config may reduce this conservative cost.
            ("auto", 14_848),
        ]:
            with self.subTest(draft_dtype=draft_dtype):
                cfg, _ = self._fp4_eagle_config(
                    prefill_backend="flashinfer", draft_dtype=draft_dtype
                )
                self.assertEqual(cfg._cell_size, expected)
                from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

                # This is the loaded draft's dtype resolution. For auto, a model
                # quant config can choose FP8; reserving BF16 must still fit it.
                loaded_draft = SimpleNamespace(
                    quant_config=SimpleNamespace(kv_cache_quant_algo="FP8")
                )
                _, allocated_dtype = configure_kv_cache_dtype(
                    server_args_kv_cache_dtype="nvfp4",
                    speculative_draft_kv_cache_dtype=draft_dtype,
                    quant_config=loaded_draft.quant_config,
                    model_dtype=torch.bfloat16,
                    is_draft_worker=True,
                    is_dflash=False,
                    speculative_draft_attention_backend=None,
                )
                actual_draft_cost = 4 * (64 + 64) * 4 * allocated_dtype.itemsize
                self.assertGreaterEqual(cfg._cell_size, 10_752 + actual_draft_cost)
                if draft_dtype != "auto":
                    self.assertEqual(cfg._cell_size, 10_752 + actual_draft_cost)

    def test_fp4_eagle_dcp_keeps_full_private_workspace_without_head_replication(self):
        # SM120, four per-rank draft heads of width64,32 target and4 draft
        # layers. DCP widens draft slot space, not its head count. Each worker
        # owns a full FP8 workspace rather than a layer-proportional share.
        for dtype, bytes_per_slot in [
            (None, 11392),
            ("fp8_e4m3", 11776),
            ("bf16", 13824),
        ]:
            for dcp in (1, 4):
                with self.subTest(dtype=dtype, dcp=dcp):
                    cfg, config = self._fp4_eagle_config(
                        prefill_backend="flashinfer",
                        native_scale_layout=False,
                        draft_dtype=dtype,
                        dcp_size=dcp,
                    )
                    self.assertEqual(cfg._cell_size, bytes_per_slot * dcp)
                    self.assertLessEqual(
                        config.max_total_num_tokens * cfg._cell_size, 10_000_000
                    )

    def test_fp4_eagle_fused_entry_is_not_charged_a_private_pool(self):
        for implicit_mtp in [False, True]:
            with self.subTest(implicit_mtp=implicit_mtp):
                cfg, config = self._fp4_eagle_config(
                    prefill_backend="flashinfer",
                    implicit_mtp=implicit_mtp,
                    fused_entry=12_000,
                )
                self.assertEqual(cfg._cell_size, 12_000)
                self.assertLessEqual(config.max_total_num_tokens * 12_000, 10_000_000)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_eagle_dcp_replicated_draft_does_not_exceed_budget(
        self,
        _mock_calculate_mla_kv_cache_dim,
    ):
        """The EAGLE draft pool spans every DCP virtual location with its own KV
        heads: GQA heads replicate over DCP on the target only, an MLA latent has none.
        """
        available = 10_000_000
        num_layers = 32
        eagle_draft_num_layers = 1
        tp_size = 8
        total_kv_heads = 8

        def num_kv_heads(tensor_parallel_size, dcp_size=1):
            return total_kv_heads // (tensor_parallel_size // dcp_size)

        for use_mla_backend in (True, False):
            for dcp_size in (1, 4):
                with self.subTest(use_mla_backend=use_mla_backend, dcp_size=dcp_size):
                    mr = _make_model_runner(
                        self, num_layers=num_layers, use_mla_backend=use_mla_backend
                    )
                    mr.model_config.get_num_kv_heads = num_kv_heads
                    mr.spec_algorithm.is_eagle.return_value = True
                    mr.spec_algorithm.is_standalone.return_value = False
                    mr.spec_algorithm.is_none.return_value = False
                    mr.spec_aux_config.eagle_draft_num_layers = eagle_draft_num_layers

                    with (
                        mock_cpu_env(tp_size=tp_size),
                        get_parallel().override(attn_dcp_size=dcp_size),
                    ):
                        from sglang.srt.model_executor.pool_configurator import (
                            create_memory_pool_configurator,
                        )

                        cfg = create_memory_pool_configurator(mr)
                        config = cfg.calculate_pool_sizes(available, 1)

                    if use_mla_backend:
                        target_per_layer = draft_per_layer = 576 * KV_SIZE
                    else:
                        mc = mr.model_config
                        head_bytes = (mc.head_dim + mc.v_head_dim) * KV_SIZE
                        target_per_layer = num_kv_heads(tp_size, dcp_size) * head_bytes
                        draft_per_layer = num_kv_heads(tp_size) * head_bytes
                    per_token = (
                        target_per_layer * num_layers
                        + draft_per_layer * eagle_draft_num_layers * dcp_size
                    )
                    used = config.max_total_num_tokens * per_token
                    self.assertLessEqual(used, available)
                    self.assertGreater(used, available * 0.99)

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_dsa_draft_full_indexer_cost_does_not_exceed_budget(
        self,
        _mock_calculate_mla_kv_cache_dim,
    ):
        """A sharing-enabled target must not discount the draft's full index-K."""
        available = 10_000_000
        num_layers = 78
        draft_num_layers = 1
        active_indexer_layers = 21
        indexer_bytes_per_token = 132

        mr = _make_model_runner(self, num_layers=num_layers, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.model_config.hf_config.index_topk_freq = 4
        mr.model_config.hf_config.index_skip_topk_offset = 3
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = draft_num_layers

        with mock_cpu_env(kv_size=1):
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        actual_bytes_per_token = (
            576 * num_layers
            + indexer_bytes_per_token * active_indexer_layers
            + (576 + indexer_bytes_per_token) * draft_num_layers
        )
        self.assertEqual(cfg._cell_size, actual_bytes_per_token)
        self.assertLessEqual(
            config.max_total_num_tokens * actual_bytes_per_token,
            available,
        )

    @patch(
        "sglang.srt.mem_cache.kv_cache_configurator.calculate_mla_kv_cache_dim",
        return_value=576,
    )
    def test_hisparse_draft_expanded_id_space_is_budgeted(
        self,
        _mock_calculate_mla_kv_cache_dim,
    ):
        """The dense draft pool spans HiSparse's host-expanded logical IDs."""
        available = 10_000_000
        num_layers = 78
        draft_num_layers = 1
        indexer_bytes_per_token = 132
        host_to_device_ratio = 4

        mr = _make_model_runner(
            self,
            num_layers=num_layers,
            use_mla_backend=True,
            enable_hisparse=True,
            hisparse_host_to_device_ratio=host_to_device_ratio,
        )
        _configure_dsa_model(mr)
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = draft_num_layers

        with mock_cpu_env(kv_size=1):
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        actual_bytes_per_token = (
            576 * num_layers
            + indexer_bytes_per_token * num_layers * host_to_device_ratio
            + (576 + indexer_bytes_per_token) * draft_num_layers * host_to_device_ratio
        )
        self.assertEqual(cfg._cell_size, actual_bytes_per_token)
        self.assertLessEqual(
            config.max_total_num_tokens * actual_bytes_per_token,
            available,
        )

    def test_int8_draft_reserves_the_packed_record(self):
        """An INT8 target and draft reserve packed rows and INT8 indexers."""
        import torch

        from sglang.srt.model_executor import pool_configurator

        num_layers = 78
        draft_num_layers = 1
        mr = _make_model_runner(self, num_layers=num_layers, use_mla_backend=True)
        _configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.int8
        mr.model_dtype = torch.bfloat16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = draft_num_layers
        mr.spec_aux_config.draft_model_config = None

        with (
            get_parallel().override(attn_tp_size=1, attn_cp_size=1),
            patch.object(pool_configurator, "_is_npu", True),
        ):
            cfg = pool_configurator.create_memory_pool_configurator(mr)

        int8_index_k = 128 + 2  # INT8 key and FP16 scale
        self.assertEqual(
            cfg._cell_size,
            (656 + int8_index_k) * (num_layers + draft_num_layers),
        )

    def test_hybrid_swa_draft_uses_swa_geometry_and_capacity(self):
        """SWA draft layers use SWA KV geometry and capacity."""
        available = 10_000_000
        ratio = 0.25
        mr = _make_model_runner(
            self,
            num_kv_heads=8,
            head_dim=64,
            v_head_dim=64,
            num_layers=4,
            is_hybrid_swa=True,
            full_attention_layer_ids=[0, 1],
            swa_attention_layer_ids=[2, 3],
            swa_num_kv_heads=2,
            swa_head_dim=32,
            swa_v_head_dim=32,
            swa_full_tokens_ratio=ratio,
        )
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.spec_aux_config.eagle_draft_num_layers = 1
        mr.spec_aux_config.eagle_draft_swa_num_layers = 1

        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            config = cfg.calculate_pool_sizes(available, page_size=1)

        full_tokens = config.full_max_total_num_tokens
        swa_tokens = config.swa_max_total_num_tokens
        full_pt = _full_per_token(mr)
        swa_pt = _swa_per_token(mr)
        used = full_tokens * full_pt * 2 + swa_tokens * swa_pt * 3
        self.assertLessEqual(used, available)
        self.assertGreater(used, available * 0.99)


class TestDflashDraftKvBudget(CustomTestCase):
    """DFLASH draft KV pool as a flat bytes/token term on the target's budget."""

    def _ring_target_configurator(self, *, page_size, mha=False, **publish):
        import torch

        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            SpecAuxHiddenStateConfig,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        runner = _make_model_runner(
            self,
            page_size=page_size,
            speculative_num_draft_tokens=8,
            **publish,
        )
        draft = SimpleNamespace(
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            attention_arch=AttentionArch.MLA,
            hf_config={
                "architectures": ["DFlashDraftModel"],
                "num_hidden_layers": 5,
                "dflash_config": {"attention_mode": "mla"},
                "layer_types": ["sliding_attention"] * 5,
                "sliding_window": 1024,
            },
        )
        if mha:
            draft = SimpleNamespace(
                dtype=torch.bfloat16,
                head_dim=128,
                v_head_dim=128,
                get_num_kv_heads=lambda tp: 8 // tp,
                attention_arch=AttentionArch.MHA,
                hf_config={
                    "architectures": ["DFlashDraftModel"],
                    "num_hidden_layers": 5,
                    "layer_types": ["sliding_attention"] * 5,
                    "sliding_window": 2048,
                },
            )
        return KVCacheConfigurator(
            device="cpu",
            gpu_id=0,
            attn_dp_size=1,
            pp_size=1,
            pp_group=runner.pp_group,
            model=None,
            model_config=runner.model_config,
            server_args=get_server_args(),
            kv_cache_dtype=torch.bfloat16,
            model_dtype=torch.bfloat16,
            page_size=page_size,
            sliding_window_size=None,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            is_draft_worker=False,
            post_capture_kv_active=False,
            spec_aux_config=SpecAuxHiddenStateConfig(
                draft_model_config=draft, dflash_draft_num_layers=5
            ),
            draft_parallel_layout=None,
            is_hybrid_swa=False,
            is_hybrid_swa_compress=False,
            use_mla_backend=False,
            layer_info=runner.layer_info,
            forward_stream=None,
            req_to_token_pool=None,
            sampling_params_pool=None,
            token_to_kv_pool_allocator=None,
            memory_pool_config=None,
        )

    def test_draft_kv_ring_charge_matches_the_ring_pool(self):
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_pool_rows_from_config,
        )

        for dcp_size, page_size, publish in (
            (8, 1, {}),
            (1, 64, {}),
            (
                8,
                64,
                dict(disaggregation_mode="decode", disaggregation_decode_extra_slots=6),
            ),
        ):
            with (
                self.subTest(dcp=dcp_size, page=page_size, **publish),
                mock_cpu_env(tp_size=8),
                get_parallel().override(attn_dcp_size=dcp_size),
            ):
                config = self._ring_target_configurator(
                    page_size=page_size, max_running_requests=48, **publish
                )
                with get_spec().override(speculative_dflash_draft_kv_ring=True):
                    charged = config._dflash_draft_kv_ring_bytes()
                req_pool = config._build_req_to_token_pool(
                    max_num_reqs=config._req_pool_rows(48)
                )
                rows = draft_kv_ring_pool_rows_from_config(
                    config.spec_aux_config.draft_model_config.hf_config,
                    req_to_token_rows=req_pool.req_to_token.shape[0],
                    page_size=page_size,
                )
                # 5 layers of a (512 + 64)-wide bf16 latent row.
                self.assertEqual(config.dflash_draft_cell_size_per_token, 5 * 576 * 2)
                self.assertEqual(
                    charged,
                    (rows + page_size) * config.dflash_draft_cell_size_per_token,
                )

    def test_paged_mha_draft_kv_ring_charge_matches_the_ring_pool(self):
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_paged_rows_per_req,
            draft_kv_ring_pool_rows_from_config,
        )

        page_size = 64
        with mock_cpu_env(tp_size=4):
            config = self._ring_target_configurator(
                page_size=page_size, mha=True, max_running_requests=32
            )
            with get_spec().override(speculative_dflash_draft_kv_ring=True):
                charged = config._dflash_draft_kv_ring_bytes()
            req_rows = config._build_req_to_token_pool(
                max_num_reqs=config._req_pool_rows(32)
            ).req_to_token.shape[0]
            rows = draft_kv_ring_pool_rows_from_config(
                config.spec_aux_config.draft_model_config.hf_config,
                req_to_token_rows=req_rows,
                page_size=page_size,
            )
        rows_per_req = draft_kv_ring_paged_rows_per_req(
            window_left=2047, block_size=8, page_size=page_size
        )
        self.assertEqual(rows, page_size + req_rows * rows_per_req)
        self.assertEqual(
            charged, (rows + page_size) * config.dflash_draft_cell_size_per_token
        )

    def test_hybrid_swa_budget_shrinks_by_draft_pool(self):
        """The HybridSWA budget must charge the DFLASH draft pool."""
        available = 10_000_000

        def _tokens(draft_kv_per_token):
            mr = _make_model_runner(
                self,
                is_hybrid_swa=True,
                full_attention_layer_ids=list(range(16)),
                swa_attention_layer_ids=list(range(16, 32)),
                swa_num_kv_heads=4,
            )
            mr.spec_algorithm.is_dflash_family.return_value = True
            mr.dflash_draft_cell_size_per_token = draft_kv_per_token
            mr.spec_aux_config = SimpleNamespace(
                eagle_draft_num_layers=None,
                dflash_draft_num_layers=5,
                draft_model_config=None,
            )
            with mock_cpu_env():
                from sglang.srt.model_executor.pool_configurator import (
                    create_memory_pool_configurator,
                )

                cfg = create_memory_pool_configurator(mr)
                config = cfg.calculate_pool_sizes(available, get_schedule().page_size)
            return config.full_max_total_num_tokens

        self.assertLess(_tokens(10240), _tokens(None))


class TestSWAPoolFloor(CustomTestCase):
    """An SWA pool below the prefill admission floor must fail here, not livelock
    the scheduler at warmup."""

    def _hybrid_swa_from_max_tokens(self, max_tokens, ratio, page_size, window):
        mr = _make_model_runner(
            self,
            is_hybrid_swa=True,
            full_attention_layer_ids=list(range(16)),
            swa_attention_layer_ids=list(range(16, 32)),
            swa_num_kv_heads=4,
            page_size=page_size,
            swa_full_tokens_ratio=ratio,
            sliding_window_size=window,
        )
        with mock_cpu_env():
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )

            cfg = create_memory_pool_configurator(mr)
            return cfg.calculate_pool_sizes_from_max_tokens(max_tokens, page_size)

    def test_hybrid_swa_rejects_single_page_pool(self):
        with self.assertRaisesRegex(ValueError, "cannot hold even one request"):
            self._hybrid_swa_from_max_tokens(
                max_tokens=4096, ratio=0.1, page_size=256, window=128
            )

    def _dsv4_sizes(self, max_tokens, page_size, unified=False):
        """Exercise the DSV4 size arithmetic without a full V4 model fixture:
        _compute_dsv4_sizes reads only these attributes."""
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

        cfg = object.__new__(DSV4PoolConfigurator)
        cfg.swa_ratio = 0.1
        cfg.sliding_window_size = 128
        cfg.ring_sizes = {4: 8}
        cfg.c4_shrink_factor = 1
        cfg._unified = unified
        cfg.operator_swa_ratio = None
        cfg.swa_cap_tokens = None
        cfg.swa_prefix_tails = 0
        return cfg._compute_dsv4_sizes(max_tokens, page_size)

    def test_dsv4_rejects_single_page_pool(self):
        # DeepSeek-V4-Flash defaults (page 256, ratio 0.1): int(4096 * 0.1) aligns
        # down to one page, below the 128 + 256 floor.
        with self.assertRaisesRegex(ValueError, "cannot hold even one request"):
            self._dsv4_sizes(max_tokens=4096, page_size=256)

    def test_dsv4_token_cap_never_grows_total_footprint(self):
        """Capping the budget-derived token count must not grow the total footprint."""
        cfg = self._dsv4_configurator_for_budget()
        page_size = 128
        budget = 256 * (1 << 30)
        base = cfg.calculate_pool_sizes(budget, page_size)
        base_bytes = self._dsv4_total_bytes(cfg, base.max_total_num_tokens)
        self.assertLessEqual(base_bytes, budget)
        for numerator in (999, 900, 500, 100, 1):
            capped_tokens = (
                base.max_total_num_tokens * numerator // 1000 // page_size * page_size
            )
            if capped_tokens <= 0:
                continue
            capped = cfg.calculate_pool_sizes_from_max_tokens(capped_tokens, page_size)
            capped_bytes = self._dsv4_total_bytes(cfg, capped.max_total_num_tokens)
            with self.subTest(numerator=numerator):
                self.assertLessEqual(capped_bytes, base_bytes)

    # White-box 671B-class shape: the byte arithmetic runs without a model fixture.
    def _dsv4_configurator_for_budget(self):
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

        cfg = object.__new__(DSV4PoolConfigurator)
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim = 128, 64
        cfg.attn_head_dim = 192
        cfg.indexer_head_dim = 128
        cfg.num_layers_total = 61
        # Every layer owns both a c4 and a c128 store: an upper bound, not a model.
        cfg.stage_owner_layers = {4: list(range(61)), 128: list(range(61))}
        cfg.ring_sizes = {4: 8, 128: 128}
        cfg._swa_ring_size = 128
        cfg._spec_infl = 1.0
        cfg.context_len = 65536
        cfg.bytes_per_full_token = 576.0
        cfg.requested_max_running_requests_per_worker = None
        cfg.swa_ratio = 0.1
        cfg.sliding_window_size = 4096
        cfg.page_size = 128
        cfg.c4_shrink_factor = 1
        cfg.online_c128_mtp_max_draft_tokens = 0
        cfg.disaggregation_mode = None
        cfg.disaggregation_decode_extra_slots = 0
        cfg._unified = True
        cfg.operator_swa_ratio = None
        cfg.swa_cap_tokens = None
        cfg.swa_prefix_tails = 0
        cfg.request_window_bytes = 0
        cfg.bytes_per_swa_token = 0.0
        cfg._unified_fp8 = False
        cfg._dspark_draft_on_bf16 = False
        # object.__new__ skips __init__; bf16 unified row is 2B * latent
        cfg._unified_row_bytes = cfg.attn_head_dim * 2
        return cfg

    # Token pool plus the request-scoped fixed pools, sized from the
    # concurrency resolve_max_num_reqs derives from this token count.
    def _dsv4_total_bytes(self, cfg, tokens):
        estimated = max(min(int(tokens / cfg.context_len * 512), 4096), 2048)
        max_running_requests = min(estimated, tokens // 2)
        return int(
            tokens * cfg.bytes_per_full_token
            + cfg._fixed_swa_bytes(max_running_requests)
            + cfg._fixed_c4_state_bytes(max_running_requests)
            + cfg._get_c128_state_fixed_bytes(max_running_requests)
            + cfg._get_c2_state_fixed_bytes(max_running_requests)
        )

    def _dspark_replay_planner(self, *, draft_ring):
        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator

        _publish_config(
            self,
            enable_encoder_swa_bounded_replay=True,
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=6,
            speculative_dspark_block_size=5,
            page_size=256,
            max_running_requests=2,
            chunked_prefill_size=256,
        )
        cfg = SimpleNamespace(
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            index_head_dim=128,
            context_len=131072,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            window_size=128,
            hf_config=SimpleNamespace(kv_source_layer_ids=[2, 8, 14, 20]),
        )
        spec = SimpleNamespace(is_dspark=lambda: True, is_none=lambda: False)
        kvc = SimpleNamespace(
            kv_cache_dtype_str="fp8_e4m3",
            model_config=cfg,
            layer_info=SimpleNamespace(start_layer=0, end_layer=40),
            pp_size=1,
            attn_dp_size=1,
            sliding_window_size=128,
            page_size=256,
            spec_algorithm=spec,
            spec_aux_config=SimpleNamespace(
                dflash_draft_num_layers=40, dspark_num_stages=3
            ),
        )
        with patch(
            "sglang.srt.model_executor.pool_configurator.uses_draft_swa_ring",
            return_value=draft_ring,
        ):
            return DSV4PoolConfigurator(kvc)


class TestDSV4LowRatioBudget(CustomTestCase):
    """Price the real CPU tensors built by the FlashMLA pool factories.

    These tests select an already-supported layout at the device boundary; they
    exercise allocation and sizing, not whether a CPU can run the GPU readers.
    """

    @contextlib.contextmanager
    def _planner(
        self,
        layout,
        option,
        page_size,
        index_page_size,
        ratios,
        sources,
        stage=None,
        *,
        npu=False,
    ):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.model_executor import pool_configurator

        mr = _make_model_runner(
            self,
            num_layers=len(ratios),
            page_size=page_size,
            is_hybrid_swa=True,
            sliding_window_size=128,
            max_running_requests=2,
        )
        _publish_config(
            self,
            dsv4_attn_backend="flashmla",
            enable_encoder_swa_bounded_replay=False,
            page_size=page_size,
            max_running_requests=2,
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
            disaggregation_mode="null",
            disaggregation_decode_extra_slots=0,
            chunked_prefill_size=None,
            enable_hisparse=False,
        )
        mr.server_args = get_server_args()
        mr.kv_cache_dtype_str = "fp8_e4m3"
        mr.model_config.qk_nope_head_dim = 448
        mr.model_config.qk_rope_head_dim = 64
        mr.model_config.index_head_dim = 128
        mr.model_config.compress_ratios = ratios
        mr.model_config.mla_layer_ids = []
        mr.model_config.window_size = 128
        mr.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
        mr.model_config.hf_config.kv_source_layer_ids = sources
        if stage is not None:
            mr.layer_info.start_layer, mr.layer_info.end_layer = stage
            mr.pp_size = 2
        module = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
        with (
            patch.object(pool_configurator, "_is_npu", npu),
            patch(
                f"{module}.select_dsv4_kv_layout",
                return_value=(KVLayout(layout), option),
            ),
            patch(f"{module}.DSV41_INDEX_PAGE_SIZE", index_page_size),
        ):
            planner = pool_configurator.create_memory_pool_configurator(mr)
            # Isolate global KV and its request-scoped pair state. SWA's existing
            # ratio/cap/replay tests above cover its separate budget contract.
            planner.swa_cap_tokens = 0
            planner.request_window_bytes = 0
            planner.bytes_per_full_token = planner._get_bytes_per_full_token()
            yield planner

    def _allocated_bytes(self, planner, full_tokens, layout, option):
        import torch

        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4SingleKVPool,
            DeepSeekV4TokenToKVPool,
        )

        # Run the production factories, including their page rounding and
        # dummy pages, without allocating unrelated SWA or model weights.
        pool = object.__new__(DeepSeekV4TokenToKVPool)
        pool._unified_kv = False
        pool.uniform_fp8 = False
        pool.compressed_pool_configs = {}
        pool.sources_by_ratio = planner.stage_owner_layers
        pool.full_size = full_tokens
        pool.qk_nope_head_dim = 448
        pool.qk_rope_head_dim = 64
        pool.indexer_head_dim = 128
        pool.kv_layout = KVLayout(layout)
        pool.compressed_kv_layout_option = option
        pool.device = "cpu"
        pool.num_req_slots = planner.requested_max_running_requests_per_worker + 1
        pool._init_compressed_pools(
            stage_ratios=planner.stage_compress_ratios,
            page_size=planner.page_size,
            dtype=torch.float8_e4m3fn,
            device="cpu",
            enable_memory_saver=False,
            enable_hisparse=False,
            kv_pool_cls=DeepSeekV4SingleKVPool,
        )
        main = sum(b.nbytes for p in pool.kv_pools.values() for b in p.kv_buffer)
        index = sum(
            b.nbytes
            for p in pool.index_pools.values()
            for b in p.contiguous_page_row_buffers()
        )
        state = sum(
            pool._make_pair_state_pool(False).kv_score_buffer.kv_score.nbytes
            for _ in pool.sources_by_ratio.get(2, ())
        )
        return main, index, state

    def test_low_ratio_coefficient_matches_allocated_growth(self):
        for layout, option in (("v4", None), ("v41", "fp8"), ("v41", None)):
            with (
                self.subTest(layout=layout, option=option),
                self._planner(
                    layout, option, 256, 128, [2, 2, 2, 1], [0, 1, 2, 3]
                ) as planner,
            ):
                # V4 page padding, V41 FP8, and default V41 FP4 pricing.
                small = self._allocated_bytes(planner, 0, layout, option)
                large = self._allocated_bytes(planner, 512, layout, option)
                self.assertEqual(
                    planner.bytes_per_full_token * 512, sum(large) - sum(small)
                )
                self.assertEqual(small[2], large[2])

    def test_low_ratio_capacity_matches_allocated_page_boundaries(self):
        # At full page 128 / ratio 2, 256 tokens plus both reserved pages
        # need 320 index slots, rounded up to 384. The one-byte-under check
        # catches omitting that rounding as well as omitting reserved pages.
        for page, tokens in ((256, 512), (128, 256)):
            with (
                self.subTest(page=page, tokens=tokens),
                self._planner(
                    "v41", "fp4", page, 128, [2, 2, 2, 1], [0, 1, 2, 3]
                ) as planner,
            ):
                budget = sum(self._allocated_bytes(planner, tokens, "v41", "fp4"))
                config = planner.calculate_pool_sizes(budget, page)
                self.assertEqual(config.max_total_num_tokens, tokens)
                smaller = planner.calculate_pool_sizes(budget - 1, page)
                self.assertEqual(smaller.max_total_num_tokens, tokens - page)

    def test_npu_v4_budget_uses_bf16_kv_rows(self):
        npu_utils = "sglang.srt.hardware_backend.npu.utils"
        with (
            patch(f"{npu_utils}.is_npu_arch35", return_value=False),
            self._planner("v4", None, 128, 128, [4, 128], [], npu=True) as planner,
        ):
            planner.swa_cap_tokens = 1280
            planner.bytes_per_full_token = planner._get_bytes_per_full_token()
            logical_swa = 1280 * 1024 * 2 + 80 * (512 + 128) * 4 * 4
            self.assertEqual(planner._get_swa_fixed_bytes(), logical_swa)
            budget = logical_swa + 3200 * (1024 + 130) + 100 * 1024 + 640 * 512 * 2 * 4
            self.assertEqual(
                planner.calculate_pool_sizes(budget, 128).max_total_num_tokens, 12800
            )
            self.assertEqual(
                planner.calculate_pool_sizes(budget - 1, 128).max_total_num_tokens,
                12672,
            )
            planner.swa_cap_tokens = None
            planner.swa_ratio = 0.1
            self.assertEqual(
                planner._get_low_ratio_kv_padding_bytes(12800),
                128 * 1024 * 2,
            )

    def test_npu_v41_budget_uses_distinct_swa_and_compressed_rows(self):
        npu_utils = "sglang.srt.hardware_backend.npu.utils"
        with (
            patch(f"{npu_utils}.is_npu_arch35", return_value=True),
            self._planner(
                "v41", None, 128, 128, [1, 2, 2], [0, 1], npu=True
            ) as planner,
        ):
            planner.swa_cap_tokens = 384
            planner.bytes_per_full_token = planner._get_bytes_per_full_token()
            # All three layers own SWA; only the two sources own compressed
            # rows. Indexer storage includes the reserved FULL and index pages.
            budget = (
                512 * 544 * 3 + (640 + 320) * 320 + (768 + 384) * 68 + 10 * 512 * 2 * 4
            )
            self.assertEqual(
                planner.calculate_pool_sizes(budget, 128).max_total_num_tokens, 512
            )
            self.assertEqual(
                planner.calculate_pool_sizes(budget - 1, 128).max_total_num_tokens, 384
            )

    def test_a3_v41_c2_state_uses_padded_slots_and_ring_alignment(self):
        npu_utils = "sglang.srt.hardware_backend.npu.utils"
        npu_layout = "sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout"
        with (
            patch(f"{npu_utils}.is_npu_arch35", return_value=False),
            patch(f"{npu_layout}.get_a3_c2_state_bank_count", return_value=6),
            self._planner("v41", None, 128, 128, [2], [0], npu=True) as planner,
        ):
            planner.ring_sizes[2] = 8
            # Six banks, one guard ring, and one guard row round to eight rings.
            self.assertEqual(planner._get_c2_state_fixed_bytes(2), 64 * 2 * 512 * 4)


if __name__ == "__main__":
    unittest.main()
