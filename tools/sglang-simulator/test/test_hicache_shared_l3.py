"""Cross-process shared L3 key scoping, global LRU eviction, write visibility, and clock frontier invariants."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest
import torch
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.sglang.hicache_storage import (
    C_StorageBackendFactory,
    MockHiCacheStorage,
)
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
)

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


def _make_folded_unified_configs(
    tp_size: int, *, total_kv_heads: int = 8, head_group: int = 2
) -> tuple[HiCacheStorageConfig, list[HiCacheStorageConfig]]:
    local_heads = total_kv_heads // tp_size
    layout = PageUnifiedLayout(
        page_size=16,
        layer_num=4,
        head_num=local_heads,
        head_group_num=local_heads // head_group,
        head_dim=64,
        itemsize=2,
    )
    lanes = []
    for rank in range(tp_size):
        plan = plan_unified_kv(
            model_id="qwen3-8b",
            dtype="bfloat16",
            page_size=16,
            rank_replicated=False,
            local_kv_heads=local_heads,
            attn_tp_rank=rank,
            attn_tp_size=tp_size,
            attn_cp_size=1,
            start_layer=0,
            end_layer=4,
            is_final_stage=True,
            head_group=head_group,
        )
        lanes.append(
            _make_storage_config(
                tp_rank=rank,
                tp_size=tp_size,
                unified_suffixes=plan.suffixes,
                unified_chunk_spans=plan.chunk_spans(layout),
            )
        )
    folded = _make_storage_config(
        tp_rank=0,
        tp_size=tp_size,
        unified_suffixes=lanes[0].unified_suffixes,
        unified_chunk_spans=lanes[0].unified_chunk_spans,
    )
    folded._sim_folded_configs = tuple(lanes)
    return folded, lanes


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


def _delayed_offline_writer(
    storage_path: str,
    cfg: HiCacheStorageConfig,
    inst_dir: str,
    ready_event: mp.Event,
) -> None:
    os.environ["SGLANG_SIMULATOR_OUTPUT_MODE"] = "OFFLINE"
    store = MockHiCacheStorage(
        storage_config=cfg, storage_path=storage_path, default_page_bytes=100
    )
    try:
        StateManager.set_global_clock(0.10)
        store.on_offline_profile_start(inst_dir)
        ready_event.set()
        time.sleep(0.05)
        with store.scheduled_write(free_at=0.10, bandwidth=1000.0):
            store.set("coord_page")
        StateManager.set_global_clock(0.60)
        store.publish_offline_frontier()
        store.on_offline_profile_stop()
    finally:
        store.close()
        StateManager.reset()


def test_cross_process_live_visibility_and_clear(tmp_path: Path):
    storage_path = str(tmp_path / "shared_l3.sqlite")
    cfg = _make_storage_config()

    ctx = mp.get_context("fork")
    cmd_q, reply_q = ctx.Queue(), ctx.Queue()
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
    original_do_create = StorageBackendFactory._do_create_backend
    C_StorageBackendFactory.hook(StorageBackendFactory)
    try:
        cfg = _make_storage_config()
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
        StorageBackendFactory._do_create_backend = original_do_create


def test_v2_all_pages_trailing_pages_and_block_groups(tmp_path: Path):
    store = MockHiCacheStorage(
        storage_config=_make_storage_config(model_name="hybrid-model-bf16"),
        storage_path=str(tmp_path / "v2_policies.db"),
    )
    pages = [f"k{i}" for i in range(6)]
    queries = [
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
    ]
    try:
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
        res = store.batch_exists_v2(pages, queries)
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
        res_capped = store.batch_exists_v2(pages, queries)
        assert res_capped.kv_hit_pages == 2
        assert res_capped.extra_pool_hit_pages[PoolName.DEEPSEEK_V4_C128] == 4
        assert res_capped.restorable_prefix_pages == [2]
    finally:
        store.close()


def test_rank_suffix_isolation_and_folded_tp_parity(tmp_path: Path):
    storage_path = str(tmp_path / "scoping.db")
    tp2_r0 = _make_storage_config(tp_rank=0, tp_size=2)
    tp2_r1 = _make_storage_config(tp_rank=1, tp_size=2)
    tp2_folded = _make_storage_config(tp_rank=0, tp_size=2)
    tp2_folded._sim_folded_configs = (tp2_r0, tp2_r1)

    stores = [
        folded_writer := MockHiCacheStorage(tp2_folded, storage_path=storage_path),
        unfolded_r0 := MockHiCacheStorage(tp2_r0, storage_path=storage_path),
        unfolded_r1 := MockHiCacheStorage(tp2_r1, storage_path=storage_path),
        fp8_reader := MockHiCacheStorage(
            _make_storage_config(tp_rank=0, tp_size=2, model_name="qwen3-8b-fp8_e4m3"),
            storage_path=storage_path,
        ),
        pp0_store := MockHiCacheStorage(
            _make_storage_config(tp_rank=0, tp_size=2, pp_rank=0, pp_size=2),
            storage_path=storage_path,
        ),
        pp1_store := MockHiCacheStorage(
            _make_storage_config(tp_rank=0, tp_size=2, pp_rank=1, pp_size=2),
            storage_path=storage_path,
        ),
        tp4_reader := MockHiCacheStorage(
            _make_storage_config(tp_rank=0, tp_size=4),
            storage_path=storage_path,
        ),
    ]
    try:
        assert folded_writer.set("page_a")
        assert unfolded_r0.exists("page_a") and unfolded_r1.exists("page_a")
        assert not fp8_reader.exists("page_a")
        assert not tp4_reader.exists("page_a")
        assert not pp0_store.exists("page_a")

        assert unfolded_r0.set("page_b")
        assert unfolded_r0.exists("page_b")
        assert not unfolded_r1.exists("page_b")
        assert not folded_writer.exists("page_b")

        assert pp0_store.set("page_pp")
        assert pp0_store.exists("page_pp") and not pp1_store.exists("page_pp")
    finally:
        for s in stores:
            s.close()


def test_unified_key_scheme_shares_across_heterogeneous_folded_tp(tmp_path: Path):
    storage_path = str(tmp_path / "unified_hetero_tp.db")
    tp2_folded, _ = _make_folded_unified_configs(2)
    tp4_folded, tp4_lanes = _make_folded_unified_configs(4)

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


def test_platform_config_wires_and_validates_disk_and_memory_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_path = tmp_path / "sim_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "platform": {
                    "accelerator": {"name": "a100_sxm", "hbm_capacity_gb": 80},
                    "disk_capacity_gb": 2.5,
                    "memory_capacity_gb": 64.0,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    ConfigManager.reset_config_cache()
    try:
        platform = ConfigManager.get_platform_config()
        assert platform.disk_capacity == pytest.approx(2.5e9)
        assert platform.memory_capacity == pytest.approx(64.0e9)

        cfg_path.write_text(
            json.dumps(
                {
                    "platform": {
                        "accelerator": {"name": "a100_sxm"},
                        "disk_capacity_gb": -1,
                    }
                }
            ),
            encoding="utf-8",
        )
        ConfigManager.reset_config_cache()
        with pytest.raises(ValueError, match="platform.disk_capacity_gb"):
            ConfigManager.get_platform_config()
    finally:
        ConfigManager.reset_config_cache()


def test_shared_l3_global_lru_eviction_read_touch_and_oversized_rejection(
    tmp_path: Path,
):
    storage_path = str(tmp_path / "lru_shared.db")
    tp2_folded = _make_storage_config(tp_rank=0, tp_size=2)
    tp2_folded._sim_folded_configs = (
        _make_storage_config(tp_rank=0, tp_size=2),
        _make_storage_config(tp_rank=1, tp_size=2),
    )

    inst_a = MockHiCacheStorage(
        tp2_folded,
        storage_path=storage_path,
        max_capacity_bytes=600,
        default_page_bytes=100,
    )
    inst_b = MockHiCacheStorage(
        tp2_folded,
        storage_path=storage_path,
        max_capacity_bytes=600,
        default_page_bytes=100,
    )
    idx = torch.arange(1, dtype=torch.int64)
    try:
        assert inst_a.batch_set_v1(["p0", "p1"], idx) == [True, True]
        assert inst_b.batch_set_v1(["p2"], idx) == [True]
        assert inst_a.get_used_bytes() == 600

        assert inst_b.batch_get_v1(["p0"], idx) == [True]
        assert inst_a.batch_set_v1(["p3"], idx) == [True]
        assert inst_b.get_used_bytes() == 600
        assert inst_b.exists("p0") and not inst_b.exists("p1")
        assert inst_b.exists("p2") and inst_b.exists("p3")

        oversized_val = torch.empty(350, dtype=torch.uint8, device="meta")
        assert not inst_a.set("too_big", oversized_val)
        assert inst_b.get_used_bytes() == 600
        assert inst_b.exists("p0") and inst_b.exists("p2") and inst_b.exists("p3")
    finally:
        inst_a.close()
        inst_b.close()


def test_serialized_write_ready_at_and_snapshot_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    storage_path = str(tmp_path / "write_timing.db")
    cfg = _make_storage_config()
    writer = MockHiCacheStorage(
        cfg,
        storage_path=storage_path,
        max_capacity_bytes=300,
        default_page_bytes=100,
    )
    reader = MockHiCacheStorage(
        cfg,
        storage_path=storage_path,
        max_capacity_bytes=300,
        default_page_bytes=100,
    )
    idx = torch.arange(2, dtype=torch.int64)
    try:
        StateManager.set_global_clock(1.00)
        with writer.scheduled_write(free_at=0.0, bandwidth=1000.0) as s1:
            assert writer.batch_set_v1(["w0", "w1"], idx) == [True, True]
        assert s1.free_at == pytest.approx(1.20)

        StateManager.set_global_clock(1.05)
        with writer.scheduled_write(free_at=s1.free_at, bandwidth=1000.0) as s2:
            assert writer.batch_set_v1(["w2"], idx[:1]) == [True]
        assert s2.free_at == pytest.approx(1.30)

        for ts, expected in ((1.09, 0), (1.10, 1), (1.25, 2), (1.30, 3)):
            StateManager.set_global_clock(ts)
            assert reader.batch_exists(["w0", "w1", "w2"]) == expected

        # Re-writing an already-visible page preserves its earlier ready_at.
        with writer.scheduled_write(free_at=5.0, bandwidth=1000.0):
            assert writer.set("w0")
        assert reader.exists("w0")

        writer.on_offline_profile_stop()
        StateManager.set_global_clock(0.0)
        assert reader.batch_exists(["w0", "w1", "w2"]) == 3

        # Snapshot/restore preserves both residency and LRU recency order.
        snapshot = MockHiCacheStorage.snapshot_state(storage_path)
        assert writer.set("trial_evicts_w1")
        assert not reader.exists("w1")

        MockHiCacheStorage.restore_state(storage_path, snapshot)
        assert reader.batch_exists(["w0", "w1", "w2"]) == 3
        assert writer.set("post_restore")
        assert reader.exists("w0") and not reader.exists("w1")
    finally:
        writer.close()
        reader.close()
        StateManager.reset()


def test_offline_pass_coordination_synchronizes_clocks_and_excludes_barrier_sleep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    storage_path = str(tmp_path / "frontier_sync.db")
    cfg = _make_storage_config()
    inst_writer = str(tmp_path / "inst_writer")
    inst_reader = str(tmp_path / "inst_reader")

    ctx = mp.get_context("fork")
    ready_ev = ctx.Event()
    writer_proc = ctx.Process(
        target=_delayed_offline_writer,
        args=(storage_path, cfg, inst_writer, ready_ev),
    )

    reader: MockHiCacheStorage | None = None
    try:
        with MockHiCacheStorage.offline_pass_coordination(
            storage_path, {inst_writer: 0.10, inst_reader: 0.50}
        ):
            writer_proc.start()
            assert ready_ev.wait(timeout=10)

            reader = MockHiCacheStorage(
                cfg, storage_path=storage_path, default_page_bytes=100
            )
            StateManager.set_global_clock(0.50)
            reader.on_offline_profile_start(inst_reader)
            tick_start = time.time()
            StateManager.set_last_real_time_ts(tick_start)

            reader.wait_for_offline_frontier(timeout_s=10.0)
            after_wait = time.time()

            assert reader.exists("coord_page")
            assert StateManager._prediction_time_since_tick > 0.01
            assert StateManager.elapsed_without_prediction(after_wait) < (
                after_wait - tick_start
            )
            reader.on_offline_profile_stop()
            writer_proc.join(timeout=10)
            assert writer_proc.exitcode == 0
    finally:
        if writer_proc.is_alive():
            writer_proc.terminate()
            writer_proc.join(timeout=5)
        if reader is not None:
            reader.close()
        StateManager.reset()
