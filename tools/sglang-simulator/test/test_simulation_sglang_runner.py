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


def _write_sim_config(tmp_path: Path, energy: dict | None = None, **generation) -> Path:
    table_path = tmp_path / "replay.json"
    table_path.write_text(
        json.dumps({"[[1, 1024]]": 0.001, "[[1025, 0]]": 0.01}),
        encoding="utf-8",
    )
    config = {
        **generation,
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
    if energy is not None:
        config["predictor"]["energy"] = energy
    config_path = tmp_path / "sim_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def make_sglang_runner(
    tmp_path: Path,
    attention_dp_size: int = 1,
    *,
    server_options=None,
    energy: dict | None = None,
    **generation,
):
    os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = str(
        _write_sim_config(tmp_path, energy=energy, **generation)
    )

    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    runner = SGLangBenchmarkRunner(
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
            **(server_options or {}),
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
    "attention_dp_size,speculative",
    [
        pytest.param(1, False, id="offline-cache-tiers"),
        pytest.param(2, True, id="speculative-blocking-from-env"),
        pytest.param(1, True, id="speculative-offline"),
    ],
)
def test_benchmark_sglang_runs_paged_decode(
    tmp_path, attention_dp_size, speculative, monkeypatch
):
    monkeypatch.setenv(
        "SGLANG_SIMULATOR_OUTPUT_MODE",
        "BLOCKING" if attention_dp_size > 1 else "OFFLINE",
    )
    if attention_dp_size > 1:
        cpus = sorted(os.sched_getaffinity(0))
        monkeypatch.setenv("SGLANG_CPU_OMP_THREADS_BIND", f"{cpus[0]}|{cpus[-1]}")

    speculative_offline = speculative and attention_dp_size == 1
    # Energy needs OFFLINE mode.
    with_energy = attention_dp_size == 1
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps(
            {
                "format_version": 1,
                "idle_power_w": 50.0,
                "prefill": {"intercept_w": 300.0},
                "decode": {"intercept_w": 300.0},
            }
        ),
        encoding="utf-8",
    )
    runner = make_sglang_runner(
        tmp_path,
        attention_dp_size,
        energy={"calibration_path": str(calibration)} if with_energy else None,
        # This seed puts the first two draws in the single two-draft slot.
        server_options={
            "speculative_algorithm": "NEXTN",
            "speculative_num_steps": 3,
            "random_seed": 16494,
            "context_length": 1028,  # Leave six output tokens after the 1022-token prompt.
        }
        if speculative_offline
        else None,
        **(
            {
                "output_length": (
                    {
                        "distribution": "lognormal_mixture",
                        "weights": [1],
                        "mu": [1000],
                        "sigma": [0],
                    }
                    if speculative_offline
                    else {"distribution": "constant", "value": 6}
                ),
                "spec_correct_drafts_histogram": [0, 0.999, 0.001]
                if speculative_offline
                else [0, 0, 1],
            }
            if speculative
            else {}
        ),
    )
    input_length = 1022 if speculative_offline else 1024
    dataset = make_fixed_dataset(4000, 2, input_length=input_length, output_length=2)
    if speculative_offline:
        dataset[1].custom_params["created_time"] = 0

    benchmark_config = BenchmarkConfig(request_rate=10, ignore_request_timestamp=False)
    try:
        if attention_dp_size == 1 and not speculative:
            _assert_cache_tier_hits(runner, benchmark_config)
        response_histograms = []
        if speculative:
            assert not runner.server_args.disable_overlap_schedule
        if speculative_offline:
            generate = runner.engine.async_generate

            async def record_histogram(*args, **kwargs):
                response = await generate(*args, **kwargs)
                meta = response["meta_info"]
                assert meta["spec_verify_ct"] == 2
                assert meta["spec_num_correct_drafts"] == 3
                assert meta["spec_num_proposed_drafts"] == 6
                assert meta["spec_accept_rate"] == 0.5
                assert meta["spec_accept_length"] == 3
                response_histograms.append(meta["spec_correct_drafts_histogram"])
                return response

            monkeypatch.setattr(runner.engine, "async_generate", record_histogram)

        metrics = runner.benchmark(benchmark_config, dataset=dataset)
        request_stats = runner.get_request_stats()
        forward_s = sum(it["forward_latency"] for it in runner.get_iteration_stats())
        if speculative_offline:
            assert response_histograms == [[0, 1, 1]] * len(dataset)
            assert all(len(row["gen_token_latencies"]) == 6 for row in request_stats)
            assert all(
                row["gen_token_latencies"].count(0) == 3 for row in request_stats
            )
            verify_rows = sorted(
                (width, past, count)
                for step in runner.get_iteration_stats()
                if "num_correct_drafts_per_req" in step
                for (width, past), count in zip(
                    step["requests"], step["num_correct_drafts_per_req"], strict=True
                )
            )
            assert verify_rows[:4] == [(4, 1022, 2)] * 2 + [(4, 1025, 1)] * 2
            # Overlap can profile one more launch per row before retirement.
            assert verify_rows[4:] in ([], [(4, 1027, 0)], [(4, 1027, 0)] * 2)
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
    assert metrics["total_input"] == len(dataset) * input_length
    assert metrics["total_output"] == 2 * (6 if speculative else 2)
    assert metrics["mean_tpot_ms"] > 0
    assert len(request_stats) == len(dataset)
    assert speculative_offline or all(
        idx == 0 or req["created_time"] > 0 for idx, req in enumerate(request_stats)
    )

    if with_energy:
        assert forward_s > 0
        extra_s = metrics["energy_busy_s"] - forward_s
        if speculative:
            # The profile can end before the overlap loop processes its last 0.001 s
            # verify step, which energy has already charged.
            assert round(extra_s, 6) in (0.0, 0.001)
        else:
            assert extra_s == pytest.approx(0.0, abs=1e-9)
        assert metrics["energy_busy_j"] == pytest.approx(
            300.0 * metrics["energy_busy_s"]
        )
        assert metrics["energy_prefill_j"] > 0
        assert metrics["energy_decode_j"] > 0
        assert metrics["energy_j_per_output_token"] == pytest.approx(
            metrics["energy_total_j"] / metrics["total_output"]
        )
        if not speculative:
            # The second request arrives 0.1 s after the first, which finishes sooner.
            assert metrics["energy_idle_s"] > 0
