"""Cross-process shared L3 key store, deployment key scoping, and BLOCKING cross-instance KV reuse invariants."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import sglang_simulator.simulation.sglang.hicache_storage as storage_mod
import torch
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.cache_controller import (
    _complete_sidecar_prefetch,
)
from sglang_simulator.simulation.sglang.hicache_storage import (
    C_StorageBackendFactory,
    MockHiCacheStorage,
)
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
)

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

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
    PoolTransferResult,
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


def test_legacy_plaintext_key_file_migrates_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    keys_path = tmp_path / "hicache_storage_keys.txt"
    seed_content = "legacy_k0\nlegacy_k1\n\n"
    keys_path.write_text(seed_content, encoding="utf-8")

    def _fail_import(_conn):
        raise sqlite3.OperationalError("simulated staging import failure")

    with monkeypatch.context() as m:
        m.setattr(storage_mod, "_write_tx", _fail_import)
        with pytest.raises(sqlite3.OperationalError, match="simulated staging"):
            MockHiCacheStorage(storage_path=str(keys_path))

    assert keys_path.read_text(encoding="utf-8") == seed_content
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    store = MockHiCacheStorage(storage_path=str(keys_path))
    try:
        assert isinstance(store, HiCacheStorage)
        assert store.batch_exists(["legacy_k0", "legacy_k1", "legacy_k2"]) == 2
        assert store.get("legacy_k0") is not None and store.get("legacy_k2") is None
        dst = torch.zeros(4)
        assert store.batch_get(["legacy_k0", "legacy_k2"], [dst, dst]) == [dst, None]

        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(store.exists, "legacy_k0").result()
            store.close()
            assert pool.submit(store.exists, "legacy_k0").result()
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
            assert mooncake.rank_keyed_mha_drafts is True
            assert file_store.rank_keyed_mha_drafts is False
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

        empty_dyn_cfg = _make_storage_config()
        empty_dyn_cfg.extra_config = {}
        with pytest.raises(ValueError, match="Missing required field 'backend_name'"):
            StorageBackendFactory.create_backend("dynamic", empty_dyn_cfg, None)

        valid_dyn_cfg = _make_storage_config()
        valid_dyn_cfg.extra_config = {
            "backend_name": "custom_ext",
            "module_path": "external_pkg.store",
            "class_name": "ExternalStore",
        }
        dyn_store = StorageBackendFactory.create_backend("dynamic", valid_dyn_cfg, None)
        try:
            assert dyn_store.backend_name == "custom_ext"
            assert dyn_store.set("dyn_k0") and dyn_store.exists("dyn_k0")
        finally:
            dyn_store.close()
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
        assert res.kv_hit_pages == 6 and res.restorable_prefix_pages == [2, 6]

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

        # Verify scheduler-driven hybrid prefetch populates extra_pool_hit_pages
        # and marks pool_transfers_done so UnifiedRadixCache retains sidecar hits.
        swa_transfer = PoolTransfer(
            name=PoolName.SWA,
            keys=["k0", "k1"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        op = SimpleNamespace(
            completed_tokens=32,
            hash_value=["k0", "k1"],
            sidecar_hash_values=None,
            sidecar_hit_pages=0,
            pool_transfers=[swa_transfer],
            pool_storage_result=PoolTransferResult.empty(),
            pool_transfers_done=False,
        )
        ctrl = SimpleNamespace(
            page_size=16,
            storage_backend=store,
            _sync_trailing_keys=lambda transfers, hashes, hit_pages: None,
            _resolve_sidecar_nonkv_derived_pool_transfers=lambda _op: None,
        )
        _complete_sidecar_prefetch(ctrl, op)
        assert op.pool_transfers_done is True
        assert op.pool_storage_result.extra_pool_hit_pages == {PoolName.SWA: 2}
    finally:
        store.close()

    # Logical-only KV anchor (mem_pool_host.kv_buffer is None, e.g. DeepSeek-V4
    # on Mooncake): only v2 sidecar pools are written, yet batch_exists_v2 must
    # still report the sidecar-bounded prefix and Mooncake must reject unified_pool_plans.
    anchor_store = MockHiCacheStorage(
        storage_config=_make_storage_config(model_name="dsv4-mla-bf16"),
        mem_pool_host=SimpleNamespace(kv_buffer=None),
        storage_path=str(tmp_path / "logical_anchor.db"),
        backend_name="mooncake",
    )
    try:
        idx = torch.arange(4, dtype=torch.int64)
        assert anchor_store.batch_set_v1(pages[:2], idx) == [True, True]
        assert anchor_store.batch_get_v1(pages[:2], idx) == [True, True]
        anchor_store.batch_set_v2(
            [
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C128,
                    keys=["k1", "k3"],
                    hit_policy=PoolHitPolicy.BLOCK_GROUPS,
                    block_pages=2,
                )
            ]
        )
        anchor_res = anchor_store.batch_exists_v2(pages, [queries[1]])
        assert anchor_res.kv_hit_pages == 4
        assert anchor_res.restorable_prefix_pages == [2, 4]
    finally:
        anchor_store.close()

    with pytest.raises(NotImplementedError, match="requires the file backend"):
        MockHiCacheStorage(
            storage_config=_make_storage_config(
                unified_pool_plans={PoolName.KV: SimpleNamespace(suffixes=["s0"])}
            ),
            storage_path=str(tmp_path / "invalid_mc_unified.db"),
            backend_name="mooncake",
        )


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
        assert not unfolded_r1.exists("page_b") and not folded_writer.exists("page_b")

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


def test_blocking_mode_cross_instance_shared_l3_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from benchmark.simulator.bench_runner import SGLangBlockingBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    l3_path = tmp_path / "blocking_shared_l3.db"
    table_path = tmp_path / "replay.json"
    table_path.write_text(
        json.dumps(
            {
                "[[1025, 0]]": 0.250,
                "[[1, 1024]]": 0.005,
                "[[1, 1025]]": 0.005,
            }
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "sim_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "platform": {
                    "accelerator": {"name": "a100_sxm", "hbm_capacity_gb": 80},
                    "disk_read_bandwidth_gb": 64.0,
                    "disk_write_bandwidth_gb": 16.0,
                    "memory_read_bandwidth_gb": 64,
                    "memory_write_bandwidth_gb": 64,
                    "num_device_per_node": 8,
                },
                "predictor": {
                    "name": "replay",
                    "database_path": str(table_path),
                    "miss_strategy": "knn",
                    "miss_knn_k": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH", str(l3_path))
    ConfigManager.reset_config_cache()

    def _make_args():
        return ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            port=get_free_port_below_ephemeral(),
            load_format="dummy",
            device="cpu",
            enable_hierarchical_cache=True,
            hicache_ratio=2,
            hicache_storage_backend="file",
            hicache_write_policy="write_through",
            hicache_storage_prefetch_policy="wait_complete",
            max_total_tokens=4 * 1024,
            page_size=256,
            skip_tokenizer_init=True,
        )

    prefix = [100 + (i % 500) for i in range(1024)]
    engine_a = SGLangBlockingBenchmarkRunner(
        _make_args(), output_dir=str(tmp_path / "blk_a")
    )
    engine_b = SGLangBlockingBenchmarkRunner(
        _make_args(), output_dir=str(tmp_path / "blk_b")
    )
    bench_cfg = BenchmarkConfig(ignore_request_timestamp=False)
    try:
        engine_a.clear_hicache_storage()
        assert (
            engine_a.benchmark(
                bench_cfg,
                SimpleDataset(
                    reqs=[
                        GenericRequest(
                            token_ids=[*prefix, 9401],
                            input_length=len(prefix) + 1,
                            output_length=2,
                            custom_params={"created_time": 0.0},
                        )
                    ]
                ),
            )["completed"]
            == 1
        )
        ttft_a = engine_a.get_request_stats()[0]["ttft"]

        assert (
            engine_b.benchmark(
                bench_cfg,
                SimpleDataset(
                    reqs=[
                        GenericRequest(
                            token_ids=[*prefix, 9402],
                            input_length=len(prefix) + 1,
                            output_length=2,
                            custom_params={"created_time": 0.0},
                        )
                    ]
                ),
            )["completed"]
            == 1
        )
        ttft_b = engine_b.get_request_stats()[0]["ttft"]
        assert ttft_a >= 0.20 and ttft_b < ttft_a * 0.6
    finally:
        engine_b.shutdown()
        engine_a.shutdown()
        ConfigManager.reset_config_cache()
