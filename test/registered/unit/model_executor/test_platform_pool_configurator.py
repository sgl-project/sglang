import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import LlamaConfig

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.moe.paged_experts.sizing import ExpertSlotSizing
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.model_executor import pool_configurator as pc
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _kvc() -> SimpleNamespace:
    return SimpleNamespace(
        is_hybrid_swa=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            mla_layer_ids=[],
        ),
    )


class _Recorder(pc.MemoryPoolConfigurator):
    constructed = 0

    def __init__(self, kvc):
        type(self).constructed += 1
        self.kvc = kvc


def _platform(cls):
    platform = mock.Mock()
    platform.get_pool_configurator_cls.return_value = cls
    return mock.patch.object(pc, "current_platform", platform)


class TestPlatformPoolConfigurator(CustomTestCase):
    def test_none_constructs_the_in_tree_class(self):
        kvc = _kvc()
        _Recorder.constructed = 0
        with (
            _platform(None),
            mock.patch.object(pc, "DefaultPoolConfigurator", _Recorder),
        ):
            configurator = pc.create_memory_pool_configurator(kvc)
        self.assertIsInstance(configurator, _Recorder)
        self.assertIs(configurator.kvc, kvc)
        self.assertEqual(_Recorder.constructed, 1)

    def test_the_platform_class_is_constructed_with_the_kv_configurator(self):
        kvc = _kvc()
        with _platform(_Recorder) as platform:
            configurator = pc.create_memory_pool_configurator(kvc)
        self.assertIsInstance(configurator, _Recorder)
        self.assertIs(configurator.kvc, kvc)
        platform.get_pool_configurator_cls.assert_called_once_with(
            kvc, default=pc.DefaultPoolConfigurator
        )

    def test_a_class_that_is_not_a_configurator_is_rejected(self):
        with (
            _platform(dict),
            self.assertRaisesRegex(TypeError, "MemoryPoolConfigurator"),
        ):
            pc.create_memory_pool_configurator(_kvc())


PAGE = 16
HEADS = 2
HEAD_DIM = 64
LAYERS = (0, 1, 2, 3)
CONTEXT = 4096
# bf16 K and V on each of the dense model's 4 layers: 2 heads x 128 x 4 x 2 B.
DENSE_CELL = HEADS * 2 * HEAD_DIM * 4 * 2
BUDGET = DENSE_CELL * 30_000 + 100
RESERVE = DENSE_CELL * 6_000


class _SizingKVC(SimpleNamespace):
    """The pool-sizing entry points of `KVCacheConfigurator` over a small dense
    model that the in-tree configurators size on CPU."""

    _resolve_memory_pool_config = KVCacheConfigurator._resolve_memory_pool_config
    config_from_budget = KVCacheConfigurator.config_from_budget
    _apply_token_constraints = KVCacheConfigurator._apply_token_constraints
    resolve_max_num_reqs = KVCacheConfigurator.resolve_max_num_reqs

    def _profile_available_bytes(self, pre_model_load_memory):
        return BUDGET

    def fused_entry_bytes(self, sub_pool):
        return None

    def target_window_sub_pool(self):
        return None


def _sizing_kvc() -> _SizingKVC:
    model_config = SimpleNamespace(
        context_len=CONTEXT,
        hf_config=LlamaConfig(architectures=["LlamaForCausalLM"]),
        linear_attn_registry_result=None,
        mla_layer_ids=[],
        attention_arch=AttentionArch.MHA,
        head_dim=HEAD_DIM,
        v_head_dim=HEAD_DIM,
        swa_head_dim=HEAD_DIM,
        swa_v_head_dim=HEAD_DIM,
        get_num_kv_heads=lambda tp_size, dcp_size=1: HEADS,
        get_swa_num_kv_heads=lambda tp_size: HEADS,
    )
    return _SizingKVC(
        model_config=model_config,
        server_args=SimpleNamespace(enable_hisparse=False),
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        model_dtype=torch.bfloat16,
        use_mla_backend=False,
        modelslim_cache_layout=None,
        is_hybrid_swa=False,
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(
            is_eagle=lambda: False,
            is_standalone=lambda: False,
            is_dflash_family=lambda: False,
            is_dspark=lambda: False,
        ),
        spec_aux_config=SimpleNamespace(),
        mambaish_config=None,
        layer_info=SimpleNamespace(
            start_layer=0,
            end_layer=len(LAYERS),
            num_effective_layers=len(LAYERS),
            full_attention_layer_ids=list(LAYERS),
            swa_attention_layer_ids=[],
        ),
        sliding_window_size=None,
        page_size=PAGE,
        attn_dp_size=1,
        pp_size=1,
        kv_shard_size=1,
        sparse_kv_budget_plan=None,
        _unified_sized=None,
    )


def _server_args(**fields):
    return get_context().override_server_args(
        page_size=PAGE, chunked_prefill_size=256, **fields
    )


class _FixedReserve(pc.DefaultPoolConfigurator):
    """A dense KV pool with a fixed buffer beside it."""

    finalized = []

    def calculate_pool_sizes(self, available_bytes, page_size):
        return super().calculate_pool_sizes(available_bytes - RESERVE, page_size)

    def finalize_with_max_running_requests(self, config):
        type(self).finalized.append(config.max_running_requests)
        return super().finalize_with_max_running_requests(config)


class TestPlatformOverrideKeepsCapAndFinalize(CustomTestCase):
    """Every configurator-backed sizing step of `KVCacheConfigurator` uses the
    platform's class: the profiled split, the token cap and the finalization."""

    def test_custom_dense_pool(self):
        uncapped = (BUDGET - RESERVE) // DENSE_CELL // PAGE * PAGE
        for cap in (None, 480):
            with self.subTest(cap=cap):
                _FixedReserve.finalized = []
                with (
                    _server_args(max_total_tokens=cap),
                    _platform(_FixedReserve) as platform,
                ):
                    config, _ = _sizing_kvc()._resolve_memory_pool_config(0)
                defaults = [
                    call.kwargs["default"]
                    for call in platform.get_pool_configurator_cls.call_args_list
                ]
                self.assertEqual(defaults, [pc.DefaultPoolConfigurator] * 2)
                self.assertEqual(
                    config.max_total_num_tokens,
                    uncapped if cap is None else cap // PAGE * PAGE,
                )
                self.assertEqual(_FixedReserve.finalized, [config.max_running_requests])


class _PlatformTokenCost(pc.MemoryPoolConfigurator):
    """A KV pool that costs ``COST`` bytes per token."""

    COST = 2 * DENSE_CELL

    def __init__(self, kvc):
        pass

    def calculate_pool_sizes(self, available_bytes, page_size):
        tokens = available_bytes // self.COST // page_size * page_size
        return pc.MemoryPoolConfig(max_total_num_tokens=tokens)


class TestPagedExpertsAutoSizing(CustomTestCase):
    """For a Mamba-like model, auto sizing searches the state slots that fit
    beside one full-length request's KV; the KV size comes from the
    configurator the platform chose."""

    def test_mamba_state_slots_follow_the_kv_cost(self):
        per_slot = 1 << 20
        context = 1024
        budget = 3 * per_slot + (context + PAGE) * _PlatformTokenCost.COST
        # Four requested requests: at DENSE_CELL bytes per KV token all four
        # states fit; at the platform's 2 * DENSE_CELL only two do.
        for platform_cls, slots in ((None, 4), (_PlatformTokenCost, 2)):
            kvc = _sizing_kvc()
            kvc.model_config.context_len = context
            kvc.mambaish_config = SimpleNamespace(
                mamba2_cache_params=SimpleNamespace(mamba_cache_per_req=per_slot)
            )
            kvc.extra_mamba_cache_bytes_per_req = 0
            kvc._calculate_mamba_ratio = lambda: 1
            with self.subTest(platform=platform_cls):
                with (
                    _server_args(
                        max_running_requests=4,
                        _max_running_requests_explicitly_set=True,
                        mamba_full_memory_ratio=100.0,
                    ),
                    _platform(platform_cls) as platform,
                ):
                    sizing = ExpertSlotSizing([], kvc, 0.0, budget)
                platform.get_pool_configurator_cls.assert_called_with(
                    kvc, default=pc.DefaultPoolConfigurator
                )
                self.assertEqual(sizing.mamba_slots, slots)


if __name__ == "__main__":
    unittest.main()
