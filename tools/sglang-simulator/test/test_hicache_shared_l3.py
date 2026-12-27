"""Cross-process shared L3 key scoping, global LRU eviction, write visibility, and clock frontier invariants."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang_simulator.simulation.sglang.hicache_storage import (
    C_StorageBackendFactory,
    MockHiCacheStorage,
)
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
)
from sglang_simulator.simulation.sglang.parallel import iter_folded_parallel_layouts

install_simulator_runtime_hooks()

from sglang.srt.mem_cache.hicache_key_scheme import (  # noqa: E402
    UnifiedPoolPlan,
    plan_unified_kv,
)
from sglang.srt.mem_cache.hicache_storage import (  # noqa: E402
    HiCacheStorage,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout  # noqa: E402
from sglang.srt.mem_cache.storage.backend_factory import (  # noqa: E402
    StorageBackendFactory,
)


def _make_storage_config(
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
    attn_cp_rank: int = 0,
    attn_cp_size: int = 1,
    is_mla_model: bool = False,
    rank_replicated: bool | None = None,
    model_name: str = "qwen3-8b-bf16",
    unified_suffixes: list[str] | None = None,
    unified_chunk_spans: list[tuple[int, int]] | None = None,
    unified_pool_plans: dict[str, UnifiedPoolPlan] | None = None,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    logical_page_size: int | None = None,
) -> HiCacheStorageConfig:
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        attn_cp_rank=attn_cp_rank,
        attn_cp_size=attn_cp_size,
        is_mla_model=is_mla_model,
        rank_replicated=rank_replicated,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
        unified_suffixes=unified_suffixes,
        unified_chunk_spans=unified_chunk_spans,
        unified_pool_plans=unified_pool_plans,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        logical_page_size=logical_page_size,
    )


def _child_storage_worker(
    storage_path: str,
    cfg: HiCacheStorageConfig,
    cmd_queue: mp.Queue,
    reply_queue: mp.Queue,
) -> None:
    store = MockHiCacheStorage(storage_config=cfg, storage_path=storage_path)
    try:
        while True:
            cmd, payload = cmd_queue.get()
            if cmd == "stop":
                reply_queue.put(("stopped", None))
                return
            if cmd == "batch_exists":
                reply_queue.put(("ok", store.batch_exists(payload)))
            elif cmd == "batch_set_v1":
                dummy_idx = torch.arange(len(payload), dtype=torch.int64)
                reply_queue.put(("ok", store.batch_set_v1(payload, dummy_idx)))
            elif cmd == "clear":
                reply_queue.put(("ok", store.clear()))
    finally:
        store.close()


def test_cross_process_live_visibility_and_clear(tmp_path: Path):
    storage_path = str(tmp_path / "shared_l3.sqlite")
    cfg = _make_storage_config(tp_rank=0, tp_size=1, model_name="qwen3-8b-bf16")

    ctx = mp.get_context("fork")
    cmd_q = ctx.Queue()
    reply_q = ctx.Queue()
    proc = ctx.Process(
        target=_child_storage_worker, args=(storage_path, cfg, cmd_q, reply_q)
    )
    proc.start()

    parent_store = MockHiCacheStorage(storage_config=cfg, storage_path=storage_path)
    try:
        cmd_q.put(("batch_exists", ["p0", "p1", "p2"]))
        assert reply_q.get(timeout=10) == ("ok", 0)

        assert parent_store.batch_set(["p0", "p1"])
        cmd_q.put(("batch_exists", ["p0", "p1", "p2"]))
        assert reply_q.get(timeout=10) == ("ok", 2)

        cmd_q.put(("batch_set_v1", ["p2"]))
        assert reply_q.get(timeout=10) == ("ok", [True])
        assert parent_store.batch_exists(["p0", "p1", "p2"]) == 3

        cmd_q.put(("clear", None))
        assert reply_q.get(timeout=10) == ("ok", True)
        assert parent_store.batch_exists(["p0", "p1", "p2"]) == 0
    finally:
        cmd_q.put(("stop", None))
        reply_q.get(timeout=10)
        proc.join(timeout=10)
        parent_store.close()


def test_legacy_plaintext_key_file_migrates_cleanly(tmp_path: Path):
    keys_path = tmp_path / "hicache_storage_keys.txt"
    keys_path.write_text("legacy_k0\nlegacy_k1\n\n", encoding="utf-8")

    store = MockHiCacheStorage(storage_path=str(keys_path))
    try:
        assert isinstance(store, HiCacheStorage)
        assert store.batch_exists(["legacy_k0", "legacy_k1", "legacy_k2"]) == 2
        assert store.get("legacy_k0") is not None
        assert store.get("legacy_k2") is None
        dst = torch.zeros(4)
        assert store.batch_get(["legacy_k0", "legacy_k2"], [dst, dst]) == [dst, None]
    finally:
        store.close()


def test_backend_factory_supports_registered_backends_and_rejects_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(
        "SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH",
        str(tmp_path / "factory_l3.db"),
    )
    original_create = StorageBackendFactory.create_backend
    C_StorageBackendFactory.hook(StorageBackendFactory)
    try:
        cfg = _make_storage_config(model_name="qwen3-8b-bf16")
        mooncake = StorageBackendFactory.create_backend("mooncake", cfg, None)
        file_store = StorageBackendFactory.create_backend("file", cfg, None)
        try:
            idx = torch.arange(2, dtype=torch.int64)
            assert mooncake.batch_set_v1(["h0", "h1"], idx) == [True, True]
            assert file_store.batch_get_v1(["h0", "h1", "h2"], idx) == [
                True,
                True,
                False,
            ]
        finally:
            mooncake.close()
            file_store.close()

        with pytest.raises(ValueError, match="Unknown storage backend"):
            StorageBackendFactory.create_backend("nonexistent_backend", cfg, None)
    finally:
        StorageBackendFactory.create_backend = original_create


def test_v2_all_pages_trailing_pages_and_block_groups(tmp_path: Path):
    storage_path = str(tmp_path / "v2_policies.db")
    cfg = _make_storage_config(model_name="hybrid-model-bf16")
    store = MockHiCacheStorage(storage_config=cfg, storage_path=storage_path)
    try:
        pages = [f"k{i}" for i in range(6)]
        store.batch_set_v2(
            [
                PoolTransfer(name=PoolName.KV, keys=pages),
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["k0", "k1", "k4", "k5"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["k1", "k3", "k5"],
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=2,
                ),
            ]
        )

        res = store.batch_exists_v2(
            pages,
            [
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["placeholder_0", "placeholder_1"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["b0", "b1", "b2"],
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=2,
                ),
            ],
        )
        assert res.kv_hit_pages == 6
        assert res.restorable_prefix_pages == [2, 6]

        store.clear()
        store.batch_set_v2(
            [
                PoolTransfer(name=PoolName.KV, keys=pages),
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["k0", "k1", "k4", "k5"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["k1", "k3"],
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=2,
                ),
            ]
        )
        res_capped = store.batch_exists_v2(
            pages,
            [
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["w0", "w1"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["b0", "b1", "b2"],
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=2,
                ),
            ],
        )
        assert res_capped.kv_hit_pages == 2
        assert res_capped.extra_pool_hit_pages[PoolName.DEEPSEEK_V4_C128] == 4
        assert res_capped.restorable_prefix_pages == [2]
    finally:
        store.close()


def test_rank_suffix_isolation_and_folded_tp_parity(tmp_path: Path):
    storage_path = str(tmp_path / "scoping.db")

    tp2_r0 = _make_storage_config(tp_rank=0, tp_size=2, model_name="qwen3-8b-bf16")
    tp2_r1 = _make_storage_config(tp_rank=1, tp_size=2, model_name="qwen3-8b-bf16")
    tp2_folded = _make_storage_config(tp_rank=0, tp_size=2, model_name="qwen3-8b-bf16")
    tp2_folded._sim_folded_configs = (tp2_r0, tp2_r1)

    fp8_cfg = _make_storage_config(tp_rank=0, tp_size=2, model_name="qwen3-8b-fp8_e4m3")
    pp_stage0 = _make_storage_config(
        tp_rank=0, tp_size=2, pp_rank=0, pp_size=2, model_name="qwen3-8b-bf16"
    )
    pp_stage1 = _make_storage_config(
        tp_rank=0, tp_size=2, pp_rank=1, pp_size=2, model_name="qwen3-8b-bf16"
    )
    tp4_r0 = _make_storage_config(tp_rank=0, tp_size=4, model_name="qwen3-8b-bf16")

    folded_writer = MockHiCacheStorage(tp2_folded, storage_path=storage_path)
    unfolded_r0 = MockHiCacheStorage(tp2_r0, storage_path=storage_path)
    unfolded_r1 = MockHiCacheStorage(tp2_r1, storage_path=storage_path)
    fp8_reader = MockHiCacheStorage(fp8_cfg, storage_path=storage_path)
    pp0_store = MockHiCacheStorage(pp_stage0, storage_path=storage_path)
    pp1_store = MockHiCacheStorage(pp_stage1, storage_path=storage_path)
    tp4_reader = MockHiCacheStorage(tp4_r0, storage_path=storage_path)
    try:
        assert folded_writer.set("page_a")
        assert unfolded_r0.exists("page_a")
        assert unfolded_r1.exists("page_a")
        assert not fp8_reader.exists("page_a")
        assert not tp4_reader.exists("page_a")
        assert not pp0_store.exists("page_a")

        assert unfolded_r0.set("page_b")
        assert unfolded_r0.exists("page_b")
        assert not unfolded_r1.exists("page_b")
        assert not folded_writer.exists("page_b")

        assert pp0_store.set("page_pp")
        assert pp0_store.exists("page_pp")
        assert not pp1_store.exists("page_pp")
    finally:
        for s in (
            folded_writer,
            unfolded_r0,
            unfolded_r1,
            fp8_reader,
            pp0_store,
            pp1_store,
            tp4_reader,
        ):
            s.close()


def test_unified_key_scheme_shares_across_heterogeneous_folded_tp(tmp_path: Path):
    storage_path = str(tmp_path / "unified_hetero_tp.db")
    tp2_lanes = []
    for rank in range(2):
        layout = PageUnifiedLayout(
            page_size=16,
            layer_num=4,
            head_num=4,
            head_group_num=2,
            head_dim=64,
            itemsize=2,
        )
        plan = plan_unified_kv(
            model_id="qwen3-8b",
            dtype="bfloat16",
            page_size=16,
            rank_replicated=False,
            local_kv_heads=4,
            attn_tp_rank=rank,
            attn_tp_size=2,
            attn_cp_size=1,
            start_layer=0,
            end_layer=4,
            is_final_stage=True,
            head_group=2,
        )
        tp2_lanes.append(
            _make_storage_config(
                tp_rank=rank,
                tp_size=2,
                unified_suffixes=plan.suffixes,
                unified_chunk_spans=plan.chunk_spans(layout),
            )
        )
    tp2_folded = tp2_lanes[0]
    tp2_folded._sim_folded_configs = tuple(tp2_lanes)

    tp4_lanes = []
    for rank in range(4):
        layout = PageUnifiedLayout(
            page_size=16,
            layer_num=4,
            head_num=2,
            head_group_num=1,
            head_dim=64,
            itemsize=2,
        )
        plan = plan_unified_kv(
            model_id="qwen3-8b",
            dtype="bfloat16",
            page_size=16,
            rank_replicated=False,
            local_kv_heads=2,
            attn_tp_rank=rank,
            attn_tp_size=4,
            attn_cp_size=1,
            start_layer=0,
            end_layer=4,
            is_final_stage=True,
            head_group=2,
        )
        tp4_lanes.append(
            _make_storage_config(
                tp_rank=rank,
                tp_size=4,
                unified_suffixes=plan.suffixes,
                unified_chunk_spans=plan.chunk_spans(layout),
            )
        )
    tp4_folded = _make_storage_config(
        tp_rank=0,
        tp_size=4,
        unified_suffixes=tp4_lanes[0].unified_suffixes,
        unified_chunk_spans=tp4_lanes[0].unified_chunk_spans,
    )
    tp4_folded._sim_folded_configs = tuple(tp4_lanes)

    writer_tp2 = MockHiCacheStorage(tp2_folded, storage_path=storage_path)
    reader_tp4_folded = MockHiCacheStorage(tp4_folded, storage_path=storage_path)
    readers_tp4_ranks = [
        MockHiCacheStorage(cfg, storage_path=storage_path) for cfg in tp4_lanes
    ]
    try:
        idx = torch.arange(32, dtype=torch.int64)
        assert writer_tp2.batch_set_v1(["u0", "u1"], idx) == [True, True]

        assert reader_tp4_folded.batch_exists(["u0", "u1", "u2"]) == 2
        for rank_reader in readers_tp4_ranks:
            assert rank_reader.batch_exists(["u0", "u1", "u2"]) == 2

        for r in range(3):
            assert readers_tp4_ranks[r].set("partial_page")
        assert not readers_tp4_ranks[3].exists("partial_page")
        assert not reader_tp4_folded.exists("partial_page")
        assert not writer_tp2.exists("partial_page")
    finally:
        writer_tp2.close()
        reader_tp4_folded.close()
        for r in readers_tp4_ranks:
            r.close()


def test_iter_folded_parallel_layouts_enumerates_replica_lanes():
    from sglang.srt.runtime_context import get_parallel

    topology = SimpleNamespace(
        tp_size=8,
        ep_size=2,
        attn_dp_size=2,
        attn_cp_size=2,
        dcp_size=1,
        enable_cp_tp_group_sharing=False,
        ep_join_rank_offset=0,
    )
    server_args = SimpleNamespace(_simulator_parallel=topology)
    cpu_group = SimpleNamespace(world_size=2, ranks=[0, 1])
    seen = []
    with get_parallel().override(
        pp_size=1,
        pp_rank=0,
        tp_size=2,
        tp_rank=1,
        attn_dp_size=2,
        attn_dp_rank=1,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_tp_size=1,
        attn_tp_rank=0,
        tp_group=cpu_group,
        attn_tp_group=SimpleNamespace(),
        attn_cp_group=SimpleNamespace(),
        moe_ep_group=SimpleNamespace(),
        moe_tp_group=SimpleNamespace(),
    ):
        for ctx in iter_folded_parallel_layouts(server_args):
            with ctx:
                p = get_parallel()
                seen.append((p.tp_rank, p.attn_cp_rank, p.attn_tp_rank, p.attn_tp_size))

    assert seen == [(4, 0, 0, 2), (5, 0, 1, 2), (6, 1, 0, 2), (7, 1, 1, 2)]
