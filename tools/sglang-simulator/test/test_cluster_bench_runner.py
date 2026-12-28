"""Placement contracts, load-feedback re-routing, and 2-replica CPU execution for ClusterBenchmarkRunner."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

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
    from types import SimpleNamespace

    import benchmark.simulator.cluster_bench_runner as cluster_mod
    from benchmark.simulator.cluster_bench_runner import ClusterBenchmarkRunner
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
    ConfigManager.reset_config_cache()

    from benchmark.simulator.cluster_bench_runner import (
        ClusterBenchmarkRunner,
        ClusterRouter,
        RecordedClusterRouter,
    )
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    def _make_args():
        return ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            port=get_free_port_below_ephemeral(),
            load_format="dummy",
            device="cpu",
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

        # 3. Idle replicas and empty workloads succeed (without redundant
        # load-feedback rounds on 0/1-request inputs), while missing metrics or
        # missing request stats on an active replica clear stale stats and fail
        # even when a stale request.jsonl from an earlier pass exists on disk.
        flushes = []
        with monkeypatch.context() as m:
            m.setattr(runner, "flush_cache", lambda: flushes.append(1))
            assert (
                runner.benchmark(bench_cfg, SimpleDataset(reqs=[next(iter(ds))]))[
                    "completed"
                ]
                == 1
            )
            assert runner.benchmark(bench_cfg, SimpleDataset(reqs=[]))["completed"] == 0
        assert flushes == []

        cleared = []
        with monkeypatch.context() as m:
            for idx, sub in enumerate(runner.runners):
                m.setattr(sub, "clear_hicache_storage", lambda i=idx: cleared.append(i))
            runner.clear_hicache_storage()
        assert cleared == [0, 1]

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
        ConfigManager.reset_config_cache()
