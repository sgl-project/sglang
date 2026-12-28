"""Cross-process shared L3 key store, deployment key scoping, and BLOCKING cross-instance KV reuse invariants."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
import sglang_simulator.simulation.sglang.hicache_storage as storage_mod
import torch
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.cache_controller import (
    C_HiCacheController,
    _complete_sidecar_prefetch,
)
from sglang_simulator.simulation.sglang.hicache_storage import (
    C_StorageBackendFactory,
    MockHiCacheStorage,
    _write_tx,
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
    tp_lcm_size: int | None = None,
    should_split_heads: bool = False,
    extra_config: dict | None = None,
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
        tp_lcm_size=tp_lcm_size,
        should_split_heads=should_split_heads,
        extra_config=extra_config,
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
        empty_loc_res = store.batch_get(["legacy_k0", "legacy_k2"], [])
        assert empty_loc_res[0] is not None and empty_loc_res[1] is None

        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(store.exists, "legacy_k0").result()
            store.close()
            assert pool.submit(store.exists, "legacy_k0").result()

        # BaseException (e.g. asyncio.CancelledError) must roll back BEGIN IMMEDIATE
        # so the cached thread connection never stays locked in a transaction.
        conn = store._conn()
        with pytest.raises(BaseException, match="cancelled"):
            with _write_tx(conn):
                conn.execute(
                    "INSERT INTO hicache_entries (storage_key) VALUES (?)",
                    ("rolled_back_key",),
                )
                raise BaseException("cancelled")
        assert not conn.in_transaction
        assert not store.exists("rolled_back_key")
    finally:
        store.close()

    # Migrating a legacy plain-text seed file through a deployment-scoped engine
    # (folded TP + sidecar pool) must hit under that engine's HiCacheStorageConfig.
    scoped_seed = tmp_path / "scoped_legacy_seed.txt"
    scoped_seed.write_text("seed_p0\nseed_p0.swa\n", encoding="utf-8")
    tp2_folded = _make_storage_config(tp_rank=0, tp_size=2)
    tp2_folded._sim_folded_configs = (
        _make_storage_config(tp_rank=0, tp_size=2),
        _make_storage_config(tp_rank=1, tp_size=2),
    )
    scoped_store = MockHiCacheStorage(tp2_folded, storage_path=str(scoped_seed))
    try:
        res = scoped_store.batch_exists_v2(
            ["seed_p0", "seed_p1"],
            [
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["seed_p0"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        assert res.kv_hit_pages == 1
    finally:
        scoped_store.close()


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

    with pytest.raises(ValueError, match="without DCP"):
        MockHiCacheStorage(
            storage_config=_make_storage_config(
                tp_rank=0,
                tp_size=4,
                is_mla_model=True,
                dcp_size=2,
                dcp_rank=0,
                logical_page_size=16,
                unified_suffixes=["s0"],
                unified_chunk_spans=[(0, 64)],
            ),
            storage_path=str(tmp_path / "invalid_dcp_unified.db"),
            backend_name="file",
        )

    # Verify Mamba sidecar v1/v2 key parity (".mamba") and Mooncake MHA draft
    # TP-sharding on an MLA target (PoolName enum lookup in Python 3.11+).
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

    fake_mha_draft = MHATokenToKVPoolHost.__new__(MHATokenToKVPoolHost)
    mla_r0 = _make_storage_config(tp_rank=0, tp_size=2, is_mla_model=True)
    mla_r1 = _make_storage_config(tp_rank=1, tp_size=2, is_mla_model=True)
    mc_r0 = MockHiCacheStorage(
        mla_r0, storage_path=str(tmp_path / "mla_sidecar.db"), backend_name="mooncake"
    )
    mc_r1 = MockHiCacheStorage(
        mla_r1, storage_path=str(tmp_path / "mla_sidecar.db"), backend_name="mooncake"
    )
    file_r0 = MockHiCacheStorage(
        mla_r0, storage_path=str(tmp_path / "mla_file.db"), backend_name="file"
    )
    file_r1 = MockHiCacheStorage(
        mla_r1, storage_path=str(tmp_path / "mla_file.db"), backend_name="file"
    )
    try:
        for s in (mc_r0, mc_r1, file_r0, file_r1):
            s.register_mem_host_pool_v2(fake_mha_draft, PoolName.DRAFT)

        # Mamba state is always TP-sharded across both v1 ("k.mamba") and v2 (PoolName.MAMBA).
        mc_r0.batch_set_v2([PoolTransfer(name=PoolName.MAMBA, keys=["m0"])])
        assert mc_r0.exists("m0.mamba") and not mc_r1.exists("m0.mamba")

        # Mooncake shards MHA draft sidecars per TP rank, whereas file replicates them on MLA.
        mc_r0.batch_set_v2([PoolTransfer(name=PoolName.DRAFT, keys=["d0"])])
        assert mc_r0.batch_get_v2([PoolTransfer(name=PoolName.DRAFT, keys=["d0"])])[
            PoolName.DRAFT
        ] == [True]
        assert mc_r1.batch_get_v2([PoolTransfer(name=PoolName.DRAFT, keys=["d0"])])[
            PoolName.DRAFT
        ] == [False]

        file_r0.batch_set_v2([PoolTransfer(name=PoolName.DRAFT, keys=["d0"])])
        assert file_r1.batch_get_v2([PoolTransfer(name=PoolName.DRAFT, keys=["d0"])])[
            PoolName.DRAFT
        ] == [True]
    finally:
        for s in (mc_r0, mc_r1, file_r0, file_r1):
            s.close()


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

    # Mooncake tp_lcm_size head-splitting shares between folded TP=2 (split_factor=2)
    # and TP=4, while isolating tenants with distinct extra_backend_tag.
    lcm_path = str(tmp_path / "mooncake_lcm.db")
    tp2_lcm_lanes = tuple(
        _make_storage_config(
            tp_rank=r,
            tp_size=2,
            tp_lcm_size=4,
            should_split_heads=True,
            extra_config={"extra_backend_tag": "tenant_a"},
        )
        for r in range(2)
    )
    tp2_lcm_folded = tp2_lcm_lanes[0]
    tp2_lcm_folded._sim_folded_configs = tp2_lcm_lanes
    tp4_lanes = tuple(
        _make_storage_config(
            tp_rank=r,
            tp_size=4,
            extra_config={"extra_backend_tag": "tenant_a"},
        )
        for r in range(4)
    )
    tp4_folded = tp4_lanes[0]
    tp4_folded._sim_folded_configs = tp4_lanes
    other_tenant = _make_storage_config(
        tp_rank=0,
        tp_size=4,
        extra_config={"extra_backend_tag": "tenant_b"},
    )
    mc_tp2 = MockHiCacheStorage(
        tp2_lcm_folded, storage_path=lcm_path, backend_name="mooncake"
    )
    mc_tp4 = MockHiCacheStorage(
        tp4_folded, storage_path=lcm_path, backend_name="mooncake"
    )
    mc_other = MockHiCacheStorage(
        other_tenant, storage_path=lcm_path, backend_name="mooncake"
    )
    try:
        assert mc_tp2.set("lcm_page")
        assert mc_tp4.exists("lcm_page")
        assert not mc_other.exists("lcm_page")
    finally:
        mc_tp2.close()
        mc_tp4.close()
        mc_other.close()


def test_controller_folded_cp_handoff_queue_chunked_alignment_and_reset(
    monkeypatch: pytest.MonkeyPatch,
):
    from sglang.srt.runtime_context import get_parallel

    released = []

    class _StubController:
        page_size = 16

        def __init__(self):
            self.enable_storage = True
            self.backup_skip = True
            self.prefetch_threshold = 32
            self.prefetch_queue = Queue()
            self.prefetch_hit_queue = Queue()
            self.prefetch_buffer = None
            self.backup_queue = Queue()
            self.ack_backup_queue = Queue()
            self.prefetch_hits_sync_groups = []
            self.mem_pool_host = SimpleNamespace(size_per_token=100)
            self._backed_up = 0

        def _page_backup_or_log(self, op):
            self._backed_up += 1

        def reset(self):
            self.prefetch_queue.queue.clear()
            self.prefetch_hit_queue.queue.clear()

        def terminate_prefetch(self, op):
            op._terminated_flag = True
            return op.completed_tokens, op.hash_value

        def _storage_hit_query(self, op):
            return ["h0", "h1", "h2", "h3"], op._hit_tokens

        def append_host_mem_release(self, host_indices=None, extra_pools=None):
            released.append((host_indices, extra_pools))

        def get_attn_cp_rank_and_size(self):
            return 0, 1

        def _generate_storage_config(
            self, model_name=None, storage_backend_extra_config=None, **kwargs
        ):
            cp_rank, cp_size = self.get_attn_cp_rank_and_size()
            p = get_parallel()
            return SimpleNamespace(
                tp_rank=p.tp_rank,
                tp_size=p.tp_size,
                attn_cp_rank=cp_rank,
                attn_cp_size=cp_size,
                _sim_folded_configs=None,
            )

    C_HiCacheController.hook(_StubController)
    ctrl = _StubController()

    # 1. Standalone fallback when ConfigManager.get_scheduler_config() is None,
    # followed by folded CP=2 x TP=4 lane enumeration returning real CP ranks/sizes.
    monkeypatch.setattr(
        ConfigManager, "get_scheduler_config", classmethod(lambda cls: None)
    )
    assert ctrl.get_attn_cp_rank_and_size() == (0, 1)
    assert ctrl._generate_storage_config().attn_cp_size == 1

    topology = SimpleNamespace(
        tp_size=4,
        ep_size=1,
        attn_dp_size=1,
        attn_cp_size=2,
        dcp_size=1,
        enable_cp_tp_group_sharing=False,
        ep_join_rank_offset=0,
    )
    monkeypatch.setattr(
        ConfigManager,
        "get_scheduler_config",
        classmethod(
            lambda cls: SimpleNamespace(
                server_info=SimpleNamespace(_simulator_parallel=topology)
            )
        ),
    )
    groups = {
        f"{name}_group": SimpleNamespace(world_size=1, ranks=[0])
        for name in ("tp", "attn_tp", "attn_cp", "moe_ep", "moe_tp")
    }
    with get_parallel().override(
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        attn_dp_size=1,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_tp_size=1,
        attn_tp_rank=0,
        **groups,
    ):
        folded_cfg = ctrl._generate_storage_config()
    assert [
        (c.tp_rank, c.attn_cp_rank, c.attn_cp_size)
        for c in folded_cfg._sim_folded_configs
    ] == [(0, 0, 2), (1, 0, 2), (2, 1, 2), (3, 1, 2)]

    # 2. Below-threshold hits on UnifiedRadixCache still flow into prefetch_hit_queue.
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setattr(C_HiCacheController, "DISK_READ_BANDWIDTH_BYTES", 2560.0)
    from sglang_simulator.simulation.manager import StateManager

    monkeypatch.setattr(StateManager, "get_current_inference_dur", lambda: 1.0)
    miss_op = SimpleNamespace(
        request_id="r_miss",
        _terminated_flag=False,
        _hit_tokens=16,
        hash_value=[],
        storage_hit_count=0,
    )
    ctrl.prefetch_queue.put(miss_op)
    ctrl.handle_prefetch_operation()
    queued = ctrl.prefetch_hit_queue.get_nowait()
    assert queued is miss_op and queued.storage_hit_count == 16

    # 3. Base StorageOperation/PrefetchOperation without pool_transfers work
    # cleanly on backup_skip=True and prefetch completion, and residual remain_dur
    # carries over to the next queued operation in the unified transfer loop.
    base_backup_op = SimpleNamespace(id=1)
    ctrl.backup_queue.put(base_backup_op)
    ctrl.handle_backup_operation()
    assert ctrl.ack_backup_queue.get_nowait() is base_backup_op
    assert ctrl._backed_up == 0

    def _make_base_op(rid, num_tokens):
        op = SimpleNamespace(
            request_id=rid,
            _terminated_flag=False,
            completed_tokens=0,
            host_indices=torch.arange(num_tokens),
            hash_value=[f"h{i}" for i in range(num_tokens // 16)],
        )
        op.mark_terminate = lambda: setattr(op, "_terminated_flag", True)
        return op

    carry_a = _make_base_op("r_carry_a", 16)
    carry_b = _make_base_op("r_carry_b", 16)
    ctrl.prefetch_buffer.put(carry_a)
    ctrl.prefetch_buffer.put(carry_b)
    # 25.6-token budget completes carry_a (16 tokens) and starts carry_b (9.6 -> 0 aligned).
    ctrl.handle_prefetch_operation()
    assert carry_a.completed_tokens == 16 and carry_a._terminated_flag
    assert not carry_b._terminated_flag and ctrl.chunked_prefetch_operation is not None
    ctrl.handle_prefetch_operation()
    assert carry_b.completed_tokens == 16 and carry_b._terminated_flag
    assert ctrl.chunked_prefetch_operation is None

    # 4. Mid-chunk progress keeps completed_tokens page-aligned across ticks,
    # completes accurately on the second tick, releases untransferred KV + sidecars
    # on early termination, and reset() clears simulator buffers.
    def _make_op(rid, num_tokens, *, pools=None):
        op = SimpleNamespace(
            request_id=rid,
            _terminated_flag=False,
            completed_tokens=0,
            host_indices=torch.arange(num_tokens),
            hash_value=[f"h{i}" for i in range(num_tokens // 16)],
            pool_transfers=pools,
            pool_transfers_done=pools is None,
        )
        op.mark_terminate = lambda: setattr(op, "_terminated_flag", True)
        return op

    two_tick_op = _make_op("r_2tick", 48)
    ctrl.prefetch_buffer.put(two_tick_op)
    ctrl.handle_prefetch_operation()
    # Tick 1: 2560 B/s * 1.0 s / 100 B/tok = 25.6 tokens -> page-aligned to 16.
    assert two_tick_op.completed_tokens == 16 and not two_tick_op._terminated_flag
    ctrl.handle_prefetch_operation()
    assert two_tick_op.completed_tokens == 48 and two_tick_op._terminated_flag
    assert ctrl.chunked_prefetch_operation is None

    released.clear()
    sidecar = [PoolTransfer(name=PoolName.SWA, host_indices=torch.arange(16))]
    chunk_op = _make_op("r_chunk", 64, pools=sidecar)
    ctrl.prefetch_buffer.put(chunk_op)
    ctrl.handle_prefetch_operation()
    assert chunk_op.completed_tokens == 16
    assert ctrl.chunked_prefetch_operation is not None

    chunk_op.mark_terminate()
    ctrl.handle_prefetch_operation()
    assert ctrl.chunked_prefetch_operation is None
    assert len(released) == 1
    assert released[0][0].tolist() == list(range(16, 64))
    assert released[0][1] is sidecar

    ctrl.sim_prefetch_buffer.put(chunk_op)
    ctrl.sim_last_prefetch_wall_ts = 123.0
    ctrl.reset()
    assert ctrl.sim_prefetch_buffer.empty()
    assert ctrl.chunked_prefetch_operation is None
    assert ctrl.sim_last_prefetch_wall_ts is None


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
