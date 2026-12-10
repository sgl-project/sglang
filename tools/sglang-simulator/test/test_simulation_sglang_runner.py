import atexit
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def make_fixed_dataset(
    start_token: int,
    count: int,
    *,
    input_length: int = 1025,
    output_length: int = 1,
) -> SimpleDataset:
    return SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[start_token + i] * input_length,
                input_length=input_length,
                output_length=output_length,
                custom_params={"created_time": i / 10},
            )
            for i in range(count)
        ]
    )


def _write_sim_config(tmp_path: Path) -> Path:
    table_path = tmp_path / "replay.json"
    table_path.write_text(
        json.dumps({"[[1, 1024]]": 0.001, "[[1025, 0]]": 0.01}),
        encoding="utf-8",
    )
    config = {
        "platform": {
            "accelerator": {"name": "a100_sxm", "hbm_capacity_gb": 80},
            "disk_read_bandwidth_gb": 8,
            "disk_write_bandwidth_gb": 8,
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
    config_path = tmp_path / "sim_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def make_sglang_runner(tmp_path: Path, attention_dp_size: int = 1, *, runner_cls=None):
    os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = str(_write_sim_config(tmp_path))

    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    runner_cls = runner_cls or SGLangBenchmarkRunner
    runner = runner_cls(
        server_args=ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            port=get_free_port_below_ephemeral(),
            load_format="dummy",
            device="cpu",
            tp_size=attention_dp_size,
            attn_dp_size=attention_dp_size,
            enable_hierarchical_cache=True,
            hicache_ratio=2,
            hicache_storage_backend="file",
            hicache_storage_prefetch_policy="wait_complete",
            max_total_tokens=4 * 1024,
            page_size=256,
            skip_tokenizer_init=True,
        ),
        output_dir=str(tmp_path / "output"),
    )
    runner.clear_hicache_storage()
    return runner


def _assert_cache_tier_hits(runner, benchmark_config):
    cached_ds = make_fixed_dataset(1000, 3)
    evict_l1_ds = make_fixed_dataset(2000, 5)
    evict_l2_ds = make_fixed_dataset(3000, 10)

    metrics = runner.benchmark(benchmark_config, dataset=cached_ds)
    assert metrics["completed"] == len(cached_ds)
    assert metrics["prefix_cache_reused_ratio"] == 0

    metrics = runner.benchmark(benchmark_config, dataset=cached_ds)
    assert metrics["kv_cache_device_hit_ratio"] > 0.95

    runner.benchmark(benchmark_config, dataset=evict_l1_ds)
    metrics = runner.benchmark(benchmark_config, dataset=cached_ds)
    assert metrics["kv_cache_host_hit_ratio"] > 0.95
    assert metrics["kv_cache_storage_hit_ratio"] == 0
    restored = [
        step for step in runner.get_iteration_stats() if step["h2d_load_bytes"] > 0
    ]
    assert restored
    assert all(step["l2_load_latency"] > 0 and step["requests"] for step in restored)

    runner.benchmark(benchmark_config, dataset=evict_l2_ds)
    metrics = runner.benchmark(benchmark_config, dataset=cached_ds)
    assert metrics["kv_cache_storage_hit_ratio"] > 0.95


@pytest.mark.parametrize(
    "attention_dp_size,explicit_blocking",
    [(1, False), (2, False), (2, True)],
    ids=["offline-cache-tiers", "blocking-from-env", "blocking-runner"],
)
def test_benchmark_sglang_runs_paged_decode(
    tmp_path, attention_dp_size, explicit_blocking, monkeypatch
):
    monkeypatch.setenv(
        "SGLANG_SIMULATOR_OUTPUT_MODE",
        "BLOCKING" if attention_dp_size > 1 and not explicit_blocking else "OFFLINE",
    )
    if attention_dp_size > 1:
        cpus = sorted(os.sched_getaffinity(0))
        monkeypatch.setenv("SGLANG_CPU_OMP_THREADS_BIND", f"{cpus[0]}|{cpus[-1]}")
    from benchmark.simulator.bench_runner import SGLangBlockingBenchmarkRunner

    runner = make_sglang_runner(
        tmp_path,
        attention_dp_size,
        runner_cls=SGLangBlockingBenchmarkRunner if explicit_blocking else None,
    )
    dataset = make_fixed_dataset(
        4000,
        2,
        input_length=1024,
        output_length=2,
    )

    benchmark_config = BenchmarkConfig(request_rate=10, ignore_request_timestamp=False)
    try:
        if attention_dp_size == 1:
            _assert_cache_tier_hits(runner, benchmark_config)
        metrics = runner.benchmark(benchmark_config, dataset=dataset)
        request_stats = runner.get_request_stats()
        if attention_dp_size > 1:
            assert runner.get_iteration_stats() == []
            assert not list((tmp_path / "output").glob("*.json*"))
            assert all(req["ttft"] > 0 for req in request_stats)
    finally:
        with patch.object(atexit, "unregister", wraps=atexit.unregister) as unregister:
            runner.shutdown()
            runner.shutdown()

        unregister.assert_called_once_with(runner.engine.shutdown)

    assert metrics["completed"] == len(dataset)
    assert metrics["total_input"] == 2 * 1024
    assert metrics["total_output"] == 2 * 2
    assert metrics["mean_tpot_ms"] > 0
    assert len(request_stats) == len(dataset)
    assert all(
        idx == 0 or req["created_time"] > 0 for idx, req in enumerate(request_stats)
    )
