"""Placement contracts, load-feedback re-routing, and 2-replica CPU execution for ClusterBenchmarkRunner."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.manager import ConfigManager

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PAGE_SIZE = 256
PREFIX_A = [100 + (i % 500) for i in range(4 * PAGE_SIZE)]


def test_cluster_router_and_recorded_cluster_router_contracts():
    from benchmark.simulator.cluster_bench_runner import (
        ClusterBenchmarkRunner,
        ClusterRouter,
        RecordedClusterRouter,
    )

    reqs = [
        GenericRequest(
            token_ids=[1, 2, 3],
            input_length=3,
            output_length=1,
            extra_args={"rid": f"r{i}"},
            custom_params={"created_time": i * 0.1},
        )
        for i in range(4)
    ]

    rr = ClusterRouter(policy="round_robin")
    assert rr.assign(reqs, 2) == [0, 1, 0, 1]

    p2 = ClusterRouter(policy="power_of_two", end_times={"r0": 1.0, "r1": 1.0})
    assert len(set(p2.assign(reqs[:2], 2))) == 2

    rec = RecordedClusterRouter({"r0": 1, "r1": 0, "r2": 1, "r3": 0})
    assert rec.assign(reqs, 2) == [1, 0, 1, 0]

    with pytest.raises(ValueError, match="Unsupported routing policy"):
        ClusterRouter(policy="unknown")
    with pytest.raises(ValueError, match="Unsupported policy arguments"):
        ClusterRouter(policy="round_robin", extra_knob=1)
    with pytest.raises(ValueError, match="Duplicate worker URL"):
        ClusterRouter(worker_urls=["http://w0:30000", "http://w0:30000"]).assign(
            reqs, 2
        )
    with pytest.raises(ValueError, match="non-decreasing"):
        ClusterRouter().assign([reqs[1], reqs[0]], 2)
    with pytest.raises(ValueError, match="outside the instance pool"):
        RecordedClusterRouter({"r0": 2}).assign(reqs[:1], 2)
    with pytest.raises(ValueError, match="Missing, duplicate or unrecorded"):
        RecordedClusterRouter({"r0": 0}).assign([reqs[0], reqs[0]], 2)
    with pytest.raises(ValueError, match="at least one instance"):
        ClusterBenchmarkRunner([])


def test_cluster_bench_runner_rejects_non_offline_mode(
    monkeypatch: pytest.MonkeyPatch,
):
    import benchmark.simulator.cluster_bench_runner as cluster_mod
    from benchmark.simulator.cluster_bench_runner import ClusterBenchmarkRunner
    from benchmark.simulator.pd_bench_runner import (
        _clear_runners_hicache_storage,
        _flush_runners_cache,
        _offline_l3_clock_barrier,
        _restore_hicache_l3_keys,
        _snapshot_hicache_l3_keys,
    )
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path=str(ASSETS / "qwen3-8b"),
        device="cpu",
        load_format="dummy",
        skip_tokenizer_init=True,
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    with pytest.raises(ValueError, match="OFFLINE"):
        ClusterBenchmarkRunner([args])

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    with pytest.raises(ValueError, match="routing_rounds"):
        ClusterBenchmarkRunner([args], routing_rounds=0)

    started, closed = [], []

    def _fail_second_replica(_args, output_dir=None):
        if len(started) == 1:
            raise RuntimeError("replica-1 startup failed")
        started.append(output_dir)
        return SimpleNamespace(shutdown=lambda: closed.append(output_dir))

    with monkeypatch.context() as m:
        m.setattr(cluster_mod, "SGLangBenchmarkRunner", _fail_second_replica)
        with pytest.raises(RuntimeError, match="replica-1 startup failed"):
            ClusterBenchmarkRunner([args, args])
    assert closed == started and len(closed) == 1

    # Multi-round L3 snapshot/restore clears exploratory Round-0 keys on every
    # replica while preserving any pre-warmed SQLite WAL keys in-place.
    l3_db = cluster_mod.SGLANG_SIMULATOR_OUTPUT_DIR + "_l3_round_snap.sqlite"
    monkeypatch.setenv("SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH", l3_db)
    conn = sqlite3.connect(l3_db, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hicache_entries (storage_key TEXT PRIMARY KEY)"
        )
        conn.execute(
            "INSERT INTO hicache_entries (storage_key) VALUES (?)", ("prewarmed_k0",)
        )
        cleared_replicas = []

        def _clear(idx: int):
            cleared_replicas.append(idx)
            conn.execute("DELETE FROM hicache_entries")

        l3_args = SimpleNamespace(
            enable_hierarchical_cache=True, hicache_storage_backend="file"
        )
        fake_runners = [
            SimpleNamespace(
                server_args=l3_args, clear_hicache_storage=lambda i=i: _clear(i)
            )
            for i in range(2)
        ]
        snap = _snapshot_hicache_l3_keys(fake_runners)
        conn.execute(
            "INSERT INTO hicache_entries (storage_key) VALUES (?)",
            ("round0_exploratory_k1",),
        )
        _restore_hicache_l3_keys(snap)
        remaining = [
            r[0]
            for r in conn.execute("SELECT storage_key FROM hicache_entries").fetchall()
        ]
        assert cleared_replicas == [0, 1]
        assert remaining == ["prewarmed_k0"]

        # Mixed Prefill/Decode pools only clear HiCache-enabled runners.
        cleared_replicas.clear()
        decode_no_hicache = SimpleNamespace(
            server_args=SimpleNamespace(
                enable_hierarchical_cache=False, enable_lmcache=False
            ),
            clear_hicache_storage=lambda: cleared_replicas.append(99),
        )
        _clear_runners_hicache_storage([fake_runners[0], decode_no_hicache])
        assert cleared_replicas == [0]

        # Multi-stage PP flush waits with a non-zero timeout and fails loudly on timeout.
        seen_timeouts = []
        ok_runner = SimpleNamespace(
            engine=SimpleNamespace(
                loop=SimpleNamespace(run_until_complete=lambda coro: coro),
                tokenizer_manager=SimpleNamespace(
                    flush_cache=lambda timeout_s=None: (
                        seen_timeouts.append(timeout_s) or SimpleNamespace(success=True)
                    )
                ),
            )
        )
        _flush_runners_cache([ok_runner])
        assert seen_timeouts == [30.0]
        bad_runner = SimpleNamespace(
            engine=SimpleNamespace(
                loop=SimpleNamespace(run_until_complete=lambda coro: coro),
                tokenizer_manager=SimpleNamespace(
                    flush_cache=lambda timeout_s=None: SimpleNamespace(
                        success=False, message="busy"
                    )
                ),
            )
        )
        with pytest.raises(RuntimeError, match="Failed to flush"):
            _flush_runners_cache([bad_runner])

        # Multi-stage PP (pp_size=2) registers per-stage frontier rows when >= 2
        # L3 instances run concurrently, and stays inactive for a single instance.
        pp2_l3_args = SimpleNamespace(
            enable_hierarchical_cache=True, hicache_storage_backend="file", pp_size=2
        )
        pp2_runners = [
            SimpleNamespace(server_args=pp2_l3_args, output_dir=f"/tmp/pp2_rep_{i}")
            for i in range(2)
        ]
        sample_req = SimpleNamespace(custom_params={"created_time": 1.5})
        with _offline_l3_clock_barrier(pp2_runners, [(0, [sample_req])]):
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert "hicache_clock_frontier" not in tables
        with _offline_l3_clock_barrier(
            pp2_runners, [(0, [sample_req]), (1, [sample_req])]
        ):
            frontier_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT instance_id FROM hicache_clock_frontier ORDER BY instance_id"
                ).fetchall()
            ]
            assert len(frontier_ids) == 4
            assert sum("#pp1" in fid for fid in frontier_ids) == 2
        assert (
            conn.execute("SELECT COUNT(*) FROM hicache_clock_frontier").fetchone()[0]
            == 0
        )
    finally:
        conn.close()
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(l3_db + suffix):
                os.unlink(l3_db + suffix)


def test_cluster_bench_runner_two_replica_routing_and_load_feedback_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    table_path = tmp_path / "replay.json"
    table_path.write_text(
        json.dumps(
            {
                "[[1, 1024]]": 0.002,
                "[[1025, 0]]": 0.050,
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
                    "memory_read_bandwidth_gb": 64.0,
                    "memory_write_bandwidth_gb": 64.0,
                    "num_device_per_node": 8,
                },
                "predictor": {
                    "name": "replay",
                    "database_path": str(table_path),
                    "miss_strategy": "knn",
                    "miss_knn_k": 1,
                },
                "scheduler": {"ignore_cpu_overhead": True},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv(
        "SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH",
        str(tmp_path / "cluster_l3_keys.db"),
    )
    ConfigManager.reset_config_cache()

    from benchmark.simulator.cluster_bench_runner import (
        ClusterBenchmarkRunner,
        ClusterRouter,
        RecordedClusterRouter,
    )
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    def _make_args(*, with_l3: bool = False):
        return ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            port=get_free_port_below_ephemeral(),
            load_format="dummy",
            device="cpu",
            enable_hierarchical_cache=with_l3,
            hicache_ratio=2 if with_l3 else 2.0,
            hicache_storage_backend="file" if with_l3 else None,
            hicache_write_policy="write_through",
            hicache_storage_prefetch_policy="wait_complete",
            max_total_tokens=4 * 1024,
            page_size=PAGE_SIZE,
            skip_tokenizer_init=True,
        )

    runner = ClusterBenchmarkRunner(
        [_make_args(), _make_args()],
        output_dir=str(tmp_path / "cluster_out"),
        router=RecordedClusterRouter({"c0": 0, "c1": 1, "c2": 0}),
    )
    bench_cfg = BenchmarkConfig(ignore_request_timestamp=False)
    try:
        # 1. Explicit placement: c0 and c2 share Replica 0's local radix cache,
        # while c1 on Replica 1 sees a cold local prefix cache.
        ds = SimpleDataset(
            reqs=[
                GenericRequest(
                    token_ids=[*PREFIX_A, 9001],
                    input_length=len(PREFIX_A) + 1,
                    output_length=1,
                    extra_args={"rid": "c0"},
                    custom_params={"created_time": 0.00},
                ),
                GenericRequest(
                    token_ids=[*PREFIX_A, 9002],
                    input_length=len(PREFIX_A) + 1,
                    output_length=1,
                    extra_args={"rid": "c1"},
                    custom_params={"created_time": 0.10},
                ),
                GenericRequest(
                    token_ids=[*PREFIX_A, 9003],
                    input_length=len(PREFIX_A) + 1,
                    output_length=1,
                    extra_args={"rid": "c2"},
                    custom_params={"created_time": 0.20},
                ),
            ]
        )
        metrics = runner.benchmark(bench_cfg, ds)
        assert metrics["completed"] == 3
        assert len(metrics["instances"]) == 2
        stats = {row["rid"]: row for row in runner.get_request_stats()}
        assert stats["c0"]["instance"] == 0
        assert stats["c0"]["final_device_hit_len"] == 0
        assert stats["c1"]["instance"] == 1
        assert stats["c1"]["final_device_hit_len"] == 0
        assert stats["c2"]["instance"] == 0
        assert stats["c2"]["final_device_hit_len"] == len(PREFIX_A)

        # Re-routing a different workload must not corrupt recorded request_stats.
        runner.router = ClusterRouter(policy="round_robin")
        runner.route_requests(
            SimpleDataset(
                reqs=[
                    GenericRequest(
                        token_ids=[1, 2],
                        input_length=2,
                        output_length=1,
                        extra_args={"rid": "other"},
                        custom_params={"created_time": 0.0},
                    )
                ]
            )
        )
        assert {row["rid"]: row["instance"] for row in runner.get_request_stats()} == {
            "c0": 0,
            "c1": 1,
            "c2": 0,
        }

        # 2. Multi-round power_of_two load-feedback routing flushes caches
        # between Round 0 and Round 1 and spreads overlapping arrivals across replicas.
        runner.flush_cache()
        runner.router = ClusterRouter(policy="power_of_two")
        runner.routing_rounds = 2
        p2_ds = SimpleDataset(
            reqs=[
                GenericRequest(
                    token_ids=[*PREFIX_A, 9101],
                    input_length=len(PREFIX_A) + 1,
                    output_length=2,
                    custom_params={"created_time": 0.00},
                ),
                GenericRequest(
                    token_ids=[*PREFIX_A, 9102],
                    input_length=len(PREFIX_A) + 1,
                    output_length=2,
                    custom_params={"created_time": 0.01},
                ),
            ]
        )
        p2_metrics = runner.benchmark(bench_cfg, p2_ds)
        assert p2_metrics["completed"] == 2
        p2_stats = {row["rid"]: row for row in runner.get_request_stats()}
        assert {
            p2_stats["cluster-0"]["instance"],
            p2_stats["cluster-1"]["instance"],
        } == {
            0,
            1,
        }
        assert p2_stats["cluster-0"]["final_device_hit_len"] == 0
        assert p2_stats["cluster-1"]["final_device_hit_len"] == 0

        # 3. Single-request power_of_two runs skip a redundant second round +
        # flush_cache() (preserving warm device prefix cache on both replicas),
        # idle replicas / empty workloads succeed, and failed active replicas
        # clear stale request_stats before raising RuntimeError.
        assert (
            runner.benchmark(bench_cfg, SimpleDataset(reqs=[next(iter(ds))]))[
                "completed"
            ]
            == 1
        )
        assert runner.get_request_stats()[0]["final_device_hit_len"] == len(PREFIX_A)
        assert runner.benchmark(bench_cfg, SimpleDataset(reqs=[]))["completed"] == 0
        runner.clear_hicache_storage()

        runner.routing_rounds = 1
        runner.router = RecordedClusterRouter({"c0": 0})
        idle_metrics = runner.benchmark(bench_cfg, SimpleDataset(reqs=[next(iter(ds))]))
        assert idle_metrics["completed"] == 1
        assert idle_metrics["instances"][1] is None
        assert len(runner.get_request_stats()) == 1

        runner.router = RecordedClusterRouter({"c0": 0, "c1": 1, "c2": 0})

        async def _missing_metrics(config, dataset):
            return None

        with monkeypatch.context() as m:
            m.setattr(runner.runners[1], "async_benchmark", _missing_metrics)
            with pytest.raises(
                RuntimeError,
                match=r"failed replicas=\[1\], missing 1/3 request stats",
            ):
                runner.benchmark(bench_cfg, ds)
        assert runner.get_request_stats() == []

        with monkeypatch.context() as m:
            m.setattr(runner.runners[1], "get_request_stats", lambda: [])
            with pytest.raises(
                RuntimeError,
                match=r"failed replicas=\[\], missing 1/3 request stats",
            ):
                runner.benchmark(bench_cfg, ds)
    finally:
        runner.shutdown()

    # 4. Multi-round power_of_two with HiCache L3 enabled must roll back
    # exploratory Round-0 L3 writes so cold prompts never report fake L3 hits.
    l3_cluster = ClusterBenchmarkRunner(
        [_make_args(with_l3=True), _make_args(with_l3=True)],
        output_dir=str(tmp_path / "cluster_l3_out"),
        router=ClusterRouter(policy="power_of_two"),
        routing_rounds=2,
    )
    try:
        l3_cluster.clear_hicache_storage()
        cold_ds = SimpleDataset(
            reqs=[
                GenericRequest(
                    token_ids=[200 + 600 * k + (i % 400) for i in range(4 * PAGE_SIZE)]
                    + [9500 + k],
                    input_length=4 * PAGE_SIZE + 1,
                    output_length=2,
                    custom_params={"created_time": k * 0.01},
                )
                for k in range(3)
            ]
        )
        assert l3_cluster.benchmark(bench_cfg, cold_ds)["completed"] == 3
        assert [
            row["final_storage_hit_len"] for row in l3_cluster.get_request_stats()
        ] == [0, 0, 0]
    finally:
        l3_cluster.shutdown()
        ConfigManager.reset_config_cache()
