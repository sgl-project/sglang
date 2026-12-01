import unittest
from datetime import timedelta

from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=33, suite="base-a-test-cpu")
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist


def worker(rank, path):
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    setup_allocator_context()
    from sglang.srt.configs.qwen3_next import Qwen3NextConfig
    from sglang.srt.mem_cache.kv.decl import MHAGeometry, StateGeometry, kv_layer_decls
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

    mc = Qwen3NextConfig(full_attention_interval=4)
    lo, hi = ((0, 20), (20, 48))[rank]
    full = tuple(i for i in mc.full_attention_layer_ids if lo <= i < hi)
    state = tuple(i for i in mc.linear_layer_ids if lo <= i < hi)
    cfg = object.__new__(KVCacheConfigurator)
    cfg._unified_plan = plan_kv_storage(
        kv_layer_decls(
            full_layer_ids=full,
            full_geometry=MHAGeometry(
                head_num=mc.num_key_value_heads,
                head_dim=mc.head_dim,
                v_head_dim=mc.head_dim,
                kv_cache_dtype=torch.bfloat16,
            ),
            state_layer_ids=state,
            state_geometry=StateGeometry.of(mc.mamba2_cache_params),
        ),
        page_size=4,
    )
    cfg._unified_sized = None
    cfg.mambaish_config = mc
    cfg.is_hybrid_swa = False
    cfg.attn_dp_size = 1
    cfg.model_config = NS(context_len=8192, sliding_window_size=None)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    with (
        get_parallel().override(
            pp_size=2, pp_rank=rank, world_group=NS(cpu_group=dist.group.WORLD)
        ),
        get_schedule().override(
            page_size=4,
            max_running_requests=128,
            mamba_full_memory_ratio=1 / 9,
            launches_before_result=True,
        ),
        get_exec().mamba.override(enable_mamba_extra_buffer=True),
    ):
        initial = cfg._unified_config_from_budget(8 << 30)
        initial_rows = cfg._unified_sized.request_rows
        resized = cfg._unified_config_from_budget(
            6 << 30, cap_tokens=initial.max_total_num_tokens
        )
        record = dict(
            initial_rows=initial_rows,
            resized_rows=cfg._unified_sized.request_rows,
            rank=rank,
            full_layers=len(full),
            state_layers=len(state),
            initial_tokens=initial.max_total_num_tokens,
            initial_requests=initial.max_running_requests,
            microbatch=max(1, initial.max_running_requests // 2),
            resized_tokens=resized.max_total_num_tokens,
            resized_requests=resized.max_running_requests,
        )
        results = [None, None]
        dist.all_gather_object(results, record)
        for key in (
            "initial_tokens",
            "initial_requests",
            "microbatch",
            "resized_tokens",
            "resized_requests",
            "initial_rows",
            "resized_rows",
        ):
            assert results[0][key] == results[1][key], (key, results)
        assert record["initial_requests"] == 3, results
        assert record["resized_requests"] == 2, results
        assert record["initial_rows"] == record["resized_rows"], results
    dist.destroy_process_group()


def _small_configurator(rank, state_counts=(6, 9)):
    from sglang.srt.mem_cache.kv.decl import MHAGeometry, StateGeometry, kv_layer_decls
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    full_count = (2, 3)[rank]
    full = tuple(range(full_count))
    state = tuple(range(full_count, full_count + state_counts[rank]))
    cfg = object.__new__(KVCacheConfigurator)
    cfg._unified_plan = plan_kv_storage(
        kv_layer_decls(
            full_layer_ids=full,
            full_geometry=MHAGeometry(
                head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
            ),
            state_layer_ids=state,
            state_geometry=StateGeometry(
                conv_state_shapes=((3, 8),),
                conv_dtype=torch.float16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            ),
        ),
        page_size=4,
    )
    cfg._unified_sized = None
    cfg.mambaish_config = NS()
    cfg.is_hybrid_swa = False
    cfg.attn_dp_size = 1
    cfg.model_config = NS(context_len=4096, sliding_window_size=None)
    return cfg


def _build_storage(cfg):
    import msgspec

    from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage

    return build_kv_storage(
        cfg._unified_plan,
        # The table's rows carry four columns of headroom past the context.
        msgspec.structs.replace(
            cfg._unified_sized, req_to_token_row_width=cfg.model_config.context_len + 4
        ),
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=max(i for s in cfg._unified_plan.sub_pools for i in s.layer_ids)
            + 1,
            enable_memory_saver=False,
            need_sort=False,
            head_num=1,
            head_dim=8,
            state_cache_params=NS(layers=cfg._unified_plan.sub_pool("mamba").layer_ids),
        ),
    )


def _admission(allocator, input_tokens, max_requests):
    tree = NS(
        supports_mamba=lambda: True,
        supports_prefix_sharing=lambda: True,
        window_checkpoint_interval=lambda: 0,
        window_reprefill_tail_tokens=lambda req=None: 0,
        transfers_in_flight=lambda: False,
        full_evictable_size=lambda: 0,
        mamba_evictable_size=lambda: 0,
    )
    budget = create_prefill_budget(allocator, tree)
    admitted = 0
    for _ in range(max_requests):
        fits, _ = budget.check_prefill(
            extend_input_len=input_tokens,
            total_tokens=input_tokens + 1,
            max_new_tokens=1,
            input_tokens=input_tokens,
            chunk_limit=None,
            state_slots=1,
        )
        if not fits or not budget.state_slots_fit(1):
            break
        if not budget.can_allocate_prefill(
            paged_input=budget.ceil_paged_tokens(input_tokens),
            extend_input_len=input_tokens,
            max_new_tokens=1,
            chunk_limit=None,
            state_slots=1,
        ):
            break
        budget.reserve(input_tokens, 1, state_slots=1)
        admitted += 1
    assert admitted > 0
    slots = allocator.alloc_state_slots(admitted)
    assert slots is not None
    tokens = allocator.alloc(admitted * budget.ceil_paged_tokens(input_tokens + 1))
    assert tokens is not None
    assert allocator.verify_byte_accounting() == []
    allocator.free(tokens)
    allocator.mamba_allocator.free(slots)
    return admitted


def _resize_cpu_storage(storage, config):
    # Only CUDA physical backing is replaced; production finalization and resize
    # update the real CPU arena, views and allocation/admission policies.
    arena = storage.allocator.arena
    arena.backed_after_capture = True
    arena._vmm_owner = NS(ensure_prefix=lambda _: None)
    storage.allocator.get_kvcache().finalize_backing(config)
    storage.allocator.resize(config)


def admission_worker(rank, path):
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    setup_allocator_context()
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        with (
            get_parallel().override(
                pp_size=2, pp_rank=rank, world_group=NS(cpu_group=dist.group.WORLD)
            ),
            get_schedule().override(
                page_size=4,
                max_running_requests=8,
                max_total_tokens=None,
                mamba_full_memory_ratio=1 / 9,
                launches_before_result=False,
            ),
            get_exec().mamba.override(enable_mamba_extra_buffer=False),
        ):
            cfg = _small_configurator(rank)
            initial = cfg._unified_config_from_budget(1 << 20)
            storage = _build_storage(cfg)
            allocator = storage.allocator
            for phase in ("initial", "resized"):
                config = initial
                if phase == "resized":
                    config = cfg._unified_config_from_budget(
                        3 << 18, cap_tokens=initial.max_total_num_tokens
                    )
                    _resize_cpu_storage(storage, config)
                    assert config.max_total_num_tokens < initial.max_total_num_tokens
                input_tokens = config.max_total_num_tokens // 3 + 8
                alone = _admission(allocator, input_tokens, 8)
                # Every stage shares its geometry as sized now, after the
                # resize too, and each asks every question of both.
                geometries = [None, None]
                dist.all_gather_object(geometries, allocator.stage_geometry())
                allocator.install_stage_capacity(rank, geometries)
                decided = _admission(allocator, input_tokens, 8)
                held = allocator.stage_counts()
                allocator.stage_capacity = None
                record = dict(
                    tokens=config.max_total_num_tokens,
                    requests=config.max_running_requests,
                    alone=alone,
                    held=held,
                    admitted=decided,
                )
                results = [None, None]
                dist.all_gather_object(results, record)
                shared = [{k: v for k, v in r.items() if k != "alone"} for r in results]
                assert shared[0] == shared[1], (phase, results)
                # Alone, each stage admits what fits its own arena; together
                # they admit what fits both.
                alone = [r["alone"] for r in results]
                assert alone[0] != alone[1], (phase, results)
                assert record["admitted"] == min(alone), (phase, results)
    finally:
        dist.destroy_process_group()


def estimated_concurrency_worker(rank, path, out):
    """One stage of two that differ in FULL bytes per token: radix off, the
    running limit unset, so state targets follow the memory share."""
    import json

    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    setup_allocator_context()
    from sglang.srt.mem_cache.kv.decl import MHAGeometry, StateGeometry, kv_layer_decls
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.runtime_context import (
        get_exec,
        get_memory,
        get_parallel,
        get_schedule,
    )

    cfg = object.__new__(KVCacheConfigurator)
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=MHAGeometry(
            head_num=(8, 16)[rank],
            head_dim=1024,
            v_head_dim=1024,
            kv_cache_dtype=torch.bfloat16,
        ),
        state_layer_ids=(1,),
        state_geometry=StateGeometry(
            conv_state_shapes=((1,),),
            conv_dtype=torch.float32,
            temporal_state_shape=(96, 512, 512),
            temporal_dtype=torch.float32,
        ),
    )
    cfg._unified_plan = plan_kv_storage(decls, page_size=1)
    cfg._unified_sized = None
    cfg.mambaish_config = NS()
    cfg.is_hybrid_swa = False
    cfg.attn_dp_size = 1
    cfg.model_config = NS(context_len=131072, sliding_window_size=None)
    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        with (
            get_parallel().override(
                pp_size=2, pp_rank=rank, world_group=NS(cpu_group=dist.group.WORLD)
            ),
            get_schedule().override(
                page_size=1,
                max_running_requests=None,
                max_total_tokens=None,
                mamba_full_memory_ratio=0.9,
                launches_before_result=False,
            ),
            get_memory().override(disable_radix_cache=True),
            get_exec().mamba.override(enable_mamba_extra_buffer=False),
        ):
            config = cfg._unified_config_from_budget(8 << 30)
            sized = cfg._unified_sized
            record = dict(
                tokens=config.max_total_num_tokens,
                requests=config.max_running_requests,
                state_bytes=sized.units("mamba")
                * cfg._unified_plan.sub_pool("mamba").spec.entry_bytes(),
                total_bytes=sized.total_bytes,
            )
            results = [None, None]
            dist.all_gather_object(results, record)
            if rank == 0:
                with open(out, "w") as f:
                    json.dump(results, f)
    finally:
        dist.destroy_process_group()


def _reconcile():
    import json
    import os
    import tempfile

    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.json")
        mp.spawn(
            estimated_concurrency_worker,
            args=(os.path.join(tmp, "rendezvous"), out),
            nprocs=2,
        )
        with open(out) as f:
            return json.load(f)


class _FakeFoundry:
    """SAVE records the resolved pool config; LOAD replays it."""

    def __init__(self, replayed=None):
        self.replayed = replayed
        self.recorded = None

    def replay_saved_memory_pool_config(self):
        return self.replayed

    def record_memory_pool_config(self, config):
        self.recorded = config


class TestPersistedUnifiedSizing(CustomTestCase):
    def _resolve(self, foundry, budget_bytes):
        from unittest import mock

        from sglang.srt.mem_cache import kv_cache_configurator as module
        from sglang.srt.runtime_context import get_exec, get_memory, get_schedule

        cfg = _small_configurator(1)
        cfg.is_draft_worker = False
        with (
            get_memory().override(enable_unified_memory=True),
            get_schedule().override(
                page_size=4,
                max_running_requests=8,
                max_total_tokens=None,
                mamba_full_memory_ratio=1 / 9,
                disable_overlap_schedule=True,
            ),
            get_exec().mamba.override(enable_mamba_extra_buffer=False),
            mock.patch.object(module, "get_foundry_adapter", return_value=foundry),
            mock.patch.object(
                module.KVCacheConfigurator,
                "_profile_available_bytes",
                lambda self, pre_model_load_memory: budget_bytes,
            ),
        ):
            config, _ = cfg._resolve_memory_pool_config(pre_model_load_memory=0)
            return cfg, config

    def test_load_rebuilds_the_saved_storage_plan(self):
        """LOAD profiles a different budget than SAVE; the pools must still be
        built from the plan sized with SAVE's budget."""
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        setup_allocator_context()
        save = _FakeFoundry()
        save_cfg, saved = self._resolve(save, 1 << 20)
        self.assertIs(save.recorded, saved)
        self.assertEqual(saved.unified_budget_bytes, 1 << 20)

        load_cfg, loaded = self._resolve(_FakeFoundry(replayed=saved), 3 << 18)
        self.assertIs(loaded, saved)
        self.assertEqual(load_cfg._unified_sized, save_cfg._unified_sized)

    def test_load_refuses_a_config_the_saved_budget_does_not_give(self):
        import dataclasses

        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        setup_allocator_context()
        _, saved = self._resolve(_FakeFoundry(), 1 << 20)
        mismatched = dataclasses.replace(
            saved, max_total_num_tokens=saved.max_total_num_tokens - 4
        )
        with self.assertRaisesRegex(RuntimeError, "differs from the saved config"):
            self._resolve(_FakeFoundry(replayed=mismatched), 1 << 20)


class TestPipelineAdmission(CustomTestCase):
    def test_single_stage_token_limit_sizes_the_arena_after_resize(self):
        """A token limit sizes the shared arena, as it sizes separate pools;
        FULL is not capped at it and keeps borrowing the arena's free bytes,
        before and after the post-capture resize."""
        from sglang.srt.runtime_context import get_exec, get_schedule
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        setup_allocator_context()
        arena_bytes, admitted = {}, {}
        for user_cap in (None, 20000, 6000):
            with (
                self.subTest(user_cap=user_cap),
                get_schedule().override(
                    page_size=4,
                    max_running_requests=8,
                    max_total_tokens=user_cap,
                    mamba_full_memory_ratio=1 / 9,
                    launches_before_result=False,
                ),
                get_exec().mamba.override(enable_mamba_extra_buffer=False),
            ):
                cfg = _small_configurator(1)
                initial = cfg._unified_config_from_budget(1 << 20)
                storage = _build_storage(cfg)
                final = cfg._unified_config_from_budget(
                    3 << 18, cap_tokens=initial.max_total_num_tokens
                )
                _resize_cpu_storage(storage, final)
                self.assertIsNone(storage.allocator.full_attn_allocator.max_live_tokens)
                if user_cap is not None:
                    self.assertLessEqual(final.max_total_num_tokens, user_cap)
                self.assertGreaterEqual(
                    storage.allocator.available_size(), final.max_total_num_tokens
                )
                # Three requests of a third of the FULL tokens and more: FULL
                # borrows the arena's free state bytes to admit all three.
                input_tokens = final.max_total_num_tokens // 3 + 8
                admitted[user_cap] = _admission(storage.allocator, input_tokens, 8)
                arena_bytes[user_cap] = final.unified_total_bytes
        self.assertLess(arena_bytes[6000], arena_bytes[None])
        # A limit above what the budget yields leaves the arena as it is.
        self.assertEqual(arena_bytes[20000], arena_bytes[None])
        self.assertEqual(admitted, {None: 3, 20000: 3, 6000: 3}, arena_bytes)

    def test_stage_reconciliation_keeps_estimated_state_targets(self):
        """Stages that re-solve under the agreed concurrency keep their
        memory share of state instead of reserving state for every agreed
        request, and agree on tokens and requests."""
        results = _reconcile()
        self.assertEqual(results[0]["tokens"], results[1]["tokens"], results)
        self.assertEqual(results[0]["requests"], results[1]["requests"], results)
        self.assertEqual(results[0]["requests"], 2048, results)
        for record in results:
            self.assertLessEqual(
                record["state_bytes"], record["total_bytes"] * 0.9 / 1.9, results
            )


if __name__ == "__main__":
    unittest.main()
