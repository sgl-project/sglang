"""Cross-instance shared L3 KV reuse, write-bandwidth causality, and L3 rollback on CPU engines."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.hicache_storage import MockHiCacheStorage

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PAGE_SIZE = 256
# SGLang matches prefixes on input_ids[:-1]; 1 tail token aligns reusable
# prefixes onto 4-page (1024-token) and 6-page (1536-token) boundaries.
PREFIX_A = [100 + (i % 500) for i in range(4 * PAGE_SIZE)]
SUFFIX_B = [700 + (i % 500) for i in range(2 * PAGE_SIZE)]


def _write_sim_config(
    tmp_path: Path,
    *,
    disk_write_bandwidth_gb: float = 8.0,
    disk_read_bandwidth_gb: float = 16.0,
    disk_capacity_gb: float | None = None,
    replay_entries: dict[str, float] | None = None,
    with_kv_transfer: bool = False,
) -> Path:
    table_path = tmp_path / "replay.json"
    table_path.write_text(
        json.dumps(
            replay_entries
            or {
                "[[1, 1024]]": 0.002,
                "[[513, 1024]]": 0.006,
                "[[1025, 0]]": 0.012,
                "[[1537, 0]]": 0.018,
            }
        ),
        encoding="utf-8",
    )
    platform: dict[str, object] = {
        "accelerator": {"name": "a100_sxm", "hbm_capacity_gb": 80},
        "disk_read_bandwidth_gb": disk_read_bandwidth_gb,
        "disk_write_bandwidth_gb": disk_write_bandwidth_gb,
        "memory_read_bandwidth_gb": 64,
        "memory_write_bandwidth_gb": 64,
        "num_device_per_node": 8,
    }
    if disk_capacity_gb is not None:
        platform["disk_capacity_gb"] = disk_capacity_gb

    config: dict[str, object] = {
        "platform": platform,
        "predictor": {
            "name": "replay",
            "database_path": str(table_path),
            "miss_strategy": "knn",
            "miss_knn_k": 1,
        },
        "scheduler": {"ignore_cpu_overhead": True},
    }
    if with_kv_transfer:
        config["kv_transfer_config"] = {
            "network": "EXAMPLE_RDMA",
            "network_profiles": {
                "EXAMPLE_RDMA": {"alpha_us": 100.0, "bandwidth_gbps": 10.0}
            },
            "seed": 0,
            "bootstrap_alpha_s": 0.0,
        }
    config_path = tmp_path / "sim_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def _replica_server_args(**extra):
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    return ServerArgs(
        model_path=str(ASSETS / "qwen3-8b"),
        port=get_free_port_below_ephemeral(),
        load_format="dummy",
        device="cpu",
        enable_hierarchical_cache=True,
        hicache_ratio=2,
        hicache_storage_backend="mooncake",
        hicache_write_policy="write_through",
        hicache_storage_prefetch_policy="wait_complete",
        max_total_tokens=4 * 1024,
        page_size=PAGE_SIZE,
        skip_tokenizer_init=True,
        **extra,
    )


def _run_coordinated_offline_pass(
    runners,
    subsets: list[list[GenericRequest]],
    bench_cfg: BenchmarkConfig,
    l3_path: Path,
) -> tuple[list[dict], dict[str, dict]]:
    from benchmark.simulator.bench_runner import _gather_with_cleanup

    first_arrivals = {
        os.path.realpath(runner.output_dir): min(
            float(req.custom_params.get("created_time", 0.0)) for req in reqs
        )
        for runner, reqs in zip(runners, subsets, strict=True)
        if reqs
    }

    async def _run_all():
        return await _gather_with_cleanup(
            *(
                runner.async_benchmark(bench_cfg, SimpleDataset(reqs=reqs))
                for runner, reqs in zip(runners, subsets, strict=True)
                if reqs
            )
        )

    with MockHiCacheStorage.offline_pass_coordination(str(l3_path), first_arrivals):
        metrics_list = runners[0].engine.loop.run_until_complete(_run_all())

    stats_by_rid: dict[str, dict] = {}
    for idx, (runner, reqs) in enumerate(zip(runners, subsets, strict=True)):
        if not reqs:
            continue
        for row in runner.get_request_stats():
            if row.get("rid"):
                stats_by_rid[row["rid"]] = {**row, "instance": idx}
    return metrics_list, stats_by_rid


def test_offline_multi_instance_shared_l3_reuse_write_delay_and_snapshot_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    l3_path = tmp_path / "offline_shared_l3.db"
    # At TP=1 BF16, 4 pages (1024 tokens) of Qwen3-8B KV = 150,994,944 B (~151 MB).
    # At 0.3 GB/s write bandwidth, page 0 takes ~0.126s and all 4 pages take ~0.503s.
    cfg_path = _write_sim_config(
        tmp_path,
        disk_write_bandwidth_gb=0.3,
        disk_read_bandwidth_gb=16.0,
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH", str(l3_path))
    ConfigManager.reset_config_cache()

    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner

    runners = [
        SGLangBenchmarkRunner(
            _replica_server_args(), output_dir=str(tmp_path / "replica_0")
        ),
        SGLangBenchmarkRunner(
            _replica_server_args(), output_dir=str(tmp_path / "replica_1")
        ),
    ]
    bench_cfg = BenchmarkConfig(ignore_request_timestamp=False)
    try:
        runners[0].clear_hicache_storage()

        # 1. In-flight causal write-delay miss: Replica 1 queries at t=0.05s
        # before Replica 0's first page finishes committing (~0.126s).
        _, miss_stats = _run_coordinated_offline_pass(
            runners,
            [
                [
                    GenericRequest(
                        token_ids=[*PREFIX_A, 9001],
                        input_length=len(PREFIX_A) + 1,
                        output_length=1,
                        extra_args={"rid": "m0"},
                        custom_params={"created_time": 0.00},
                    )
                ],
                [
                    GenericRequest(
                        token_ids=[*PREFIX_A, 9002],
                        input_length=len(PREFIX_A) + 1,
                        output_length=1,
                        extra_args={"rid": "m1"},
                        custom_params={"created_time": 0.05},
                    )
                ],
            ],
            bench_cfg,
            l3_path,
        )
        assert miss_stats["m0"]["instance"] == 0
        assert miss_stats["m1"]["instance"] == 1
        assert miss_stats["m1"]["recv_storage_hit_len"] == 0
        assert miss_stats["m1"]["final_storage_hit_len"] == 0

        # 2. Snapshot & restore rollback across trial routing passes.
        for r in runners:
            r.flush_cache()
        runners[0].clear_hicache_storage()
        snap = MockHiCacheStorage.snapshot_state(str(l3_path))
        trial_subsets = [
            [
                GenericRequest(
                    token_ids=[*PREFIX_A, 9101],
                    input_length=len(PREFIX_A) + 1,
                    output_length=2,
                    extra_args={"rid": "p0"},
                    custom_params={"created_time": 0.00},
                )
            ],
            [
                GenericRequest(
                    token_ids=[*PREFIX_A, 9102],
                    input_length=len(PREFIX_A) + 1,
                    output_length=2,
                    extra_args={"rid": "p1"},
                    custom_params={"created_time": 1.00},
                )
            ],
        ]
        _run_coordinated_offline_pass(runners, trial_subsets, bench_cfg, l3_path)
        for r in runners:
            r.flush_cache()
        MockHiCacheStorage.restore_state(str(l3_path), snap)
        _, replay_stats = _run_coordinated_offline_pass(
            runners, trial_subsets, bench_cfg, l3_path
        )
        assert replay_stats["p0"]["final_storage_hit_len"] == 0
        assert replay_stats["p0"]["final_device_hit_len"] == 0
        assert replay_stats["p1"]["final_storage_hit_len"] == len(PREFIX_A)

        # 3. Bidirectional cross-replica prefix and suffix L3 reuse.
        for r in runners:
            r.flush_cache()
        runners[0].clear_hicache_storage()
        metrics_list, hit_stats = _run_coordinated_offline_pass(
            runners,
            [
                [
                    GenericRequest(
                        token_ids=[*PREFIX_A, 9201],
                        input_length=len(PREFIX_A) + 1,
                        output_length=1,
                        extra_args={"rid": "b0"},
                        custom_params={"created_time": 0.00},
                    ),
                    GenericRequest(
                        token_ids=[*PREFIX_A, *SUFFIX_B, 9204],
                        input_length=len(PREFIX_A) + len(SUFFIX_B) + 1,
                        output_length=1,
                        extra_args={"rid": "b3"},
                        custom_params={"created_time": 3.50},
                    ),
                ],
                [
                    GenericRequest(
                        token_ids=[*PREFIX_A, 9202],
                        input_length=len(PREFIX_A) + 1,
                        output_length=1,
                        extra_args={"rid": "b1"},
                        custom_params={"created_time": 1.00},
                    ),
                    GenericRequest(
                        token_ids=[*PREFIX_A, *SUFFIX_B, 9203],
                        input_length=len(PREFIX_A) + len(SUFFIX_B) + 1,
                        output_length=1,
                        extra_args={"rid": "b2"},
                        custom_params={"created_time": 2.00},
                    ),
                ],
            ],
            bench_cfg,
            l3_path,
        )
        assert sum(m["completed"] for m in metrics_list) == 4
        assert hit_stats["b0"]["recv_device_hit_len"] == 0
        assert hit_stats["b0"]["final_storage_hit_len"] == 0

        assert hit_stats["b1"]["instance"] == 1
        assert hit_stats["b1"]["recv_device_hit_len"] == 0
        assert hit_stats["b1"]["recv_host_hit_len"] == 0
        assert hit_stats["b1"]["final_storage_hit_len"] == len(PREFIX_A)
        assert hit_stats["b1"]["final_device_hit_len"] == len(PREFIX_A)

        assert hit_stats["b2"]["instance"] == 1
        assert hit_stats["b2"]["recv_device_hit_len"] == len(PREFIX_A)
        assert hit_stats["b2"]["final_storage_hit_len"] == 0
        assert hit_stats["b2"]["final_device_hit_len"] == len(PREFIX_A)

        assert hit_stats["b3"]["instance"] == 0
        assert hit_stats["b3"]["recv_device_hit_len"] == len(PREFIX_A)
        assert hit_stats["b3"]["final_storage_hit_len"] == len(SUFFIX_B)
        assert hit_stats["b3"]["final_device_hit_len"] == len(PREFIX_A) + len(SUFFIX_B)
    finally:
        for r in reversed(runners):
            r.shutdown()
        ConfigManager.reset_config_cache()


def test_pd_disagg_2p1d_cross_prefill_shared_l3_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    l3_path = tmp_path / "pd_shared_l3.db"
    cfg_path = _write_sim_config(
        tmp_path,
        disk_write_bandwidth_gb=4.0,
        disk_read_bandwidth_gb=16.0,
        with_kv_transfer=True,
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH", str(l3_path))
    ConfigManager.reset_config_cache()

    from benchmark.simulator.pd_bench_runner import PDDisaggBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    prefill_args = [
        _replica_server_args(
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            disaggregation_bootstrap_port=get_free_port_below_ephemeral(),
        )
        for _ in range(2)
    ]
    decode_args = ServerArgs(
        model_path=str(ASSETS / "qwen3-8b"),
        port=get_free_port_below_ephemeral(),
        load_format="dummy",
        device="cpu",
        max_total_tokens=4 * 1024,
        page_size=PAGE_SIZE,
        skip_tokenizer_init=True,
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_retraction_backup="cpu_tensor",
    )

    runner = PDDisaggBenchmarkRunner(
        prefill_args,
        decode_args,
        output_dir=str(tmp_path / "pd_out"),
        routing_rounds=1,
    )
    try:
        runner.prefill_runners[0].clear_hicache_storage()
        dataset = SimpleDataset(
            reqs=[
                GenericRequest(
                    token_ids=[*PREFIX_A, 9301],
                    input_length=len(PREFIX_A) + 1,
                    output_length=2,
                    custom_params={"created_time": 0.00},
                ),
                GenericRequest(
                    token_ids=[*PREFIX_A, 9302],
                    input_length=len(PREFIX_A) + 1,
                    output_length=2,
                    custom_params={"created_time": 1.00},
                ),
            ]
        )
        with MockHiCacheStorage.offline_pass_coordination(
            str(l3_path),
            {
                os.path.realpath(runner.prefill_runners[0].output_dir): 0.00,
                os.path.realpath(runner.prefill_runners[1].output_dir): 1.00,
            },
        ):
            metrics = runner.benchmark(
                BenchmarkConfig(ignore_request_timestamp=False), dataset
            )
        assert metrics["completed"] == 2
        assert metrics["paired_requests"] == 2
        assert metrics["kv_cache_storage_hit_ratio"] > 0.45
        assert metrics["prefill"][1]["kv_cache_storage_hit_ratio"] > 0.95

        combined = {row["rid"]: row for row in runner.get_request_stats()}
        assert combined["pd-0"]["prefill_instance"] == 0
        assert combined["pd-0"]["final_storage_hit_len"] == 0
        assert combined["pd-1"]["prefill_instance"] == 1
        assert combined["pd-1"]["final_storage_hit_len"] == len(PREFIX_A)
    finally:
        runner.shutdown()
        ConfigManager.reset_config_cache()


def test_blocking_mode_cross_instance_shared_l3_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    l3_path = tmp_path / "blocking_shared_l3.db"
    cfg_path = _write_sim_config(
        tmp_path,
        disk_write_bandwidth_gb=16.0,
        disk_read_bandwidth_gb=64.0,
        disk_capacity_gb=1.0,
        replay_entries={
            "[[1025, 0]]": 0.250,
            "[[1, 1024]]": 0.005,
            "[[1, 1025]]": 0.005,
        },
    )
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH", str(l3_path))
    with_scheduler_overhead = json.loads(cfg_path.read_text(encoding="utf-8"))
    with_scheduler_overhead.pop("scheduler", None)
    cfg_path.write_text(json.dumps(with_scheduler_overhead), encoding="utf-8")
    ConfigManager.reset_config_cache()

    from benchmark.simulator.bench_runner import SGLangBlockingBenchmarkRunner

    engine_a = SGLangBlockingBenchmarkRunner(
        _replica_server_args(), output_dir=str(tmp_path / "blk_a")
    )
    engine_b = SGLangBlockingBenchmarkRunner(
        _replica_server_args(), output_dir=str(tmp_path / "blk_b")
    )
    inspector = MockHiCacheStorage(storage_path=str(l3_path))
    bench_cfg = BenchmarkConfig(ignore_request_timestamp=False)
    try:
        engine_a.clear_hicache_storage()
        assert inspector.get_used_bytes() == 0

        metrics_a = engine_a.benchmark(
            bench_cfg,
            SimpleDataset(
                reqs=[
                    GenericRequest(
                        token_ids=[*PREFIX_A, 9401],
                        input_length=len(PREFIX_A) + 1,
                        output_length=2,
                        custom_params={"created_time": 0.0},
                    )
                ]
            ),
        )
        assert metrics_a["completed"] == 1
        ttft_a = engine_a.get_request_stats()[0]["ttft"]

        expected_4_page_bytes = 4 * PAGE_SIZE * 36 * 8 * 128 * 2 * 2
        assert inspector.get_used_bytes() == expected_4_page_bytes
        seq_after_write = (
            inspector._conn()
            .execute("SELECT MAX(access_seq) FROM hicache_entries")
            .fetchone()[0]
        )

        # Wait past the ~9.4ms (151 MB @ 16 GB/s) simulated L3 write completion.
        time.sleep(0.02)

        metrics_b = engine_b.benchmark(
            bench_cfg,
            SimpleDataset(
                reqs=[
                    GenericRequest(
                        token_ids=[*PREFIX_A, 9402],
                        input_length=len(PREFIX_A) + 1,
                        output_length=2,
                        custom_params={"created_time": 0.0},
                    )
                ]
            ),
        )
        assert metrics_b["completed"] == 1
        ttft_b = engine_b.get_request_stats()[0]["ttft"]
        seq_after_hit = (
            inspector._conn()
            .execute("SELECT MAX(access_seq) FROM hicache_entries")
            .fetchone()[0]
        )

        assert seq_after_hit > seq_after_write
        assert ttft_a >= 0.20
        assert ttft_b < ttft_a * 0.6
    finally:
        inspector.close()
        engine_b.shutdown()
        engine_a.shutdown()
        ConfigManager.reset_config_cache()
