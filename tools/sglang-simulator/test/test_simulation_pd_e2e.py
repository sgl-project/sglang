"""Disaggregated workloads through the OFFLINE runner and live BLOCKING workers.

Runs prefill and decode instances on the bundled model config and checks that
every request survives both passes, that its chunked prefill becomes one KV wave
per chunk with a Prefill prefix hit sent ahead of them, and that the decode pass
starts at the end of its own prefill rather than at the request's arrival.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest
import requests
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

CHUNKED_PREFILL_SIZE = 512
SHARED_PREFIX = 256
INPUT_LENGTH = 3 * CHUNKED_PREFILL_SIZE
# A request that hits an earlier request's one-page prefix on its prefill
# instance sends that prefix on its own as its first batch starts, then computes
# the rest in chunks of 512, 512 and 256 tokens.
COLD = [512, 512, 512]
WARM = [SHARED_PREFIX, 512, 512, 256]


@pytest.fixture(scope="module")
def sim_config(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("sim")
    table_path = tmp_path / "replay.json"
    table_path.write_text(
        json.dumps({"[[1, 1023]]": 0.001, "[[1024, 0]]": 0.01}),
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
        "scheduler": {
            "ignore_cpu_overhead": True,
        },
        "kv_transfer_config": {
            "network": "EXAMPLE_RDMA",
            "network_profiles": {
                "EXAMPLE_RDMA": {"alpha_us": 100.0, "bandwidth_gbps": 10.0}
            },
            "seed": 0,
            # Release every chunk immediately so the wave split is deterministic.
            "bootstrap_alpha_s": 0.0,
        },
    }
    config_path = tmp_path / "sim_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    # The simulator reads this once per process, so every test shares it.
    os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = str(config_path)
    return config_path


def _server_args(mode: str, index: int):
    from sglang.srt.server_args import ServerArgs

    return ServerArgs(
        model_path=str(ASSETS / "qwen3-8b"),
        load_format="dummy",
        tp_size=2,
        device="cpu",
        max_total_tokens=10 * 1024,
        page_size=256,
        chunked_prefill_size=CHUNKED_PREFILL_SIZE,
        skip_tokenizer_init=True,
        disaggregation_mode=mode,
        # The prefill instance must not carry the fake transport (SGLang asserts
        # against it); the simulator swaps in a FakeKVSender at construction.
        disaggregation_transfer_backend="mooncake",
        disaggregation_bootstrap_port=18998 + index,
        # No request is retracted here. A host_pool backup would size a HiCache
        # pool per decode instance, and the CPU runner has too little host
        # memory for that once several instances are up.
        disaggregation_decode_retraction_backup=(
            "cpu_tensor" if mode == "decode" else None
        ),
    )


def _dataset(count: int, output_length: int) -> SimpleDataset:
    return SimpleDataset(
        reqs=[
            GenericRequest(
                token_ids=[999] * SHARED_PREFIX
                + [1000 + i] * (INPUT_LENGTH - SHARED_PREFIX),
                input_length=INPUT_LENGTH,
                output_length=output_length,
                custom_params={"created_time": i / 10},
            )
            for i in range(count)
        ]
    )


@pytest.mark.parametrize(
    (
        "num_prefill",
        "num_decode",
        "output_length",
        "expected_waves",
        "recorded",
        "modeled_length",
    ),
    [
        # The second request hits the first one's prefix.
        (1, 1, 1, [COLD, WARM], False, None),
        # Round robin sends requests 0 and 2 to prefill 0 and 1 and 3 to
        # prefill 1, so only the later request on each instance hits a prefix.
        # Prefill 1 first sees a request at 0.1 s, not at 0.
        (2, 2, 2, [COLD, COLD, WARM, WARM], False, None),
        pytest.param(2, 1, 2, [COLD, COLD, WARM, WARM], True, 6, id="speculative-2p1d"),
        (1, 2, 2, [COLD, WARM, WARM, WARM], True, None),
        (1, 3, 2, [COLD, WARM, WARM, WARM, WARM, WARM], True, None),
    ],
)
def test_pd_disagg_runs_every_instance(
    sim_config,
    tmp_path,
    num_prefill,
    num_decode,
    output_length,
    expected_waves,
    recorded,
    modeled_length,
    monkeypatch,
):
    from benchmark.simulator.pd_bench_runner import (
        PDDisaggBenchmarkRunner,
        PDRouter,
        RecordedPDRouter,
    )

    count = len(expected_waves)
    if modeled_length is not None:
        config = json.loads(sim_config.read_text())
        config.update(
            output_length={"distribution": "constant", "value": modeled_length},
            spec_correct_drafts_histogram={"request_profiles": [[1, 0, 0], [0, 0, 1]]},
        )
        path = tmp_path / "speculative.json"
        path.write_text(json.dumps(config))
        monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(path))
    if recorded:
        router = RecordedPDRouter(
            {f"pd-{i}": (i % num_prefill, i % num_decode) for i in range(count)}
        )
    elif num_decode == 2:
        # Keep requests in flight so each pair goes to different decode workers.
        router = PDRouter(end_times={f"pd-{i}": 1.0 for i in range(count)})
    else:
        router = None  # Exercise the runner's default router and feedback rounds.
    runner = PDDisaggBenchmarkRunner(
        [_server_args("prefill", i) for i in range(num_prefill)],
        [_server_args("decode", i) for i in range(num_decode)],
        output_dir=str(tmp_path / "out"),
        router=router,
    )
    try:
        dataset = _dataset(count, output_length)
        arrivals = [req.custom_params["created_time"] for req in dataset]

        metrics = runner.benchmark(
            BenchmarkConfig(ignore_request_timestamp=False), dataset
        )

        assert metrics["prefill_rebased"] == metrics["paired_requests"] == count
        assert metrics["completed"] == count
        expected_length = modeled_length or output_length
        assert metrics["total_output"] == count * expected_length
        assert (
            metrics["missing_prefill_request_ids"]
            == metrics["missing_decode_request_ids"]
            == []
        )
        assert len(metrics["prefill"]) == num_prefill
        # Qwen3-8B has 36 layers, four local KV heads at TP2, and BF16 K/V.
        for instance in metrics["prefill"]:
            assert instance["kv_layout"]["bytes_per_token"] == 36 * 4 * 128 * 2 * 2
        assert len(metrics["decode"]) == num_decode
        prefill = {stat["rid"]: stat for stat in runner.get_prefill_request_stats()}
        decode = {stat["rid"]: stat for stat in runner.get_decode_request_stats()}
        combined = {stat["rid"]: stat for stat in runner.get_request_stats()}
        assert len(prefill) == len(decode) == len(combined) == count
        if modeled_length is not None:
            # The single decode instance assigns both profiles once per pair.
            # Half advance singly and half in groups of three and two.
            assert sorted(
                row["gen_token_latencies"].count(0) for row in decode.values()
            ) == [0, 0, 3, 3]

        assert [
            combined[f"pd-{i}"]["kv_xfer_wave_tokens"] for i in range(count)
        ] == expected_waves
        for index, (req, arrival) in enumerate(zip(dataset, arrivals)):
            assert req.extra_args == {} and req.custom_params == {
                "created_time": arrival
            }
            rid = f"pd-{index}"
            assert len(combined[rid]["gen_token_latencies"]) == expected_length
            assert combined[rid]["prefill_instance"] == index % num_prefill
            if recorded or num_decode == 1:
                assert combined[rid]["decode_instance"] == index % num_decode
            elif index % 2 == 1:
                assert {
                    combined[f"pd-{index - 1}"]["decode_instance"],
                    combined[rid]["decode_instance"],
                } == {0, 1}
            # Every instance reports on the workload's timeline.
            assert prefill[rid]["created_time"] == pytest.approx(arrival)
            visible = combined[rid]["kv_xfer_visible_s"]
            assert visible > 0
            # Decode cannot run before the modelled KV transfer completes.
            assert decode[rid]["queue_end"] - decode[rid]["created_time"] >= (
                visible - 1e-9
            )
            # The client-visible TTFT includes that wait.
            assert (
                combined[rid]["gen_token_latencies"][0]
                > prefill[rid]["gen_token_latencies"][0]
            )
            # Prefill takes simulated time, so every request must enter the
            # decode pass strictly later than it arrived. Equality would mean
            # the pairing silently fell back to the arrival time.
            assert decode[rid]["created_time"] > arrival
    finally:
        runner.shutdown()


def test_blocking_pd_with_sgl_router(tmp_path, monkeypatch):
    from test_simulation_sglang_serving import (
        EXAMPLES,
        REPLAY_CONFIG,
        SGLangServingRunner,
        assert_decode_metrics,
    )

    from sglang.srt.environ import envs
    from sglang.srt.utils.network import get_free_port
    from sglang.utils import wait_for_http_ready

    cpus = sorted(os.sched_getaffinity(0))
    monkeypatch.setenv("SGLANG_CPU_OMP_THREADS_BIND", f"{cpus[0]}|{cpus[-1]}")
    config = json.loads(REPLAY_CONFIG.read_text())
    config["predictor"]["database_path"] = str(
        EXAMPLES / "assets" / "replay_table.json"
    )
    transfer = {"alpha_us": 300_000, "bandwidth_gbps": 0.2}
    config["kv_transfer_config"] = transfer
    config_path = tmp_path / "pd.json"
    config_path.write_text(json.dumps(config))
    with ExitStack() as stack:
        workers = []
        for role, parallel_args in (
            ("prefill", ("--tp-size", "2", "--attn-dp-size", "2")),
            ("decode", ()),
        ):
            worker = SGLangServingRunner(
                config_path,
                tmp_path / role,
                mode="blocking",
                engine_args=(
                    *parallel_args,
                    "--disaggregation-mode",
                    role,
                    "--disaggregation-bootstrap-port",
                    str(get_free_port()),
                    "--disaggregation-decode-retraction-backup",
                    "cpu_tensor",
                ),
            )
            stack.callback(worker.shutdown)
            workers.append(worker)

        port = get_free_port()
        router_url = f"http://127.0.0.1:{port}"
        with subprocess.Popen(
            [
                envs.SGLANG_TEST_PD_ROUTER_BINARY.get(),
                "--shutdown-drain-secs",
                "0",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--model-id",
                str(ASSETS / "qwen3-8b"),
                "--tokenizer-path",
                str(EXAMPLES / "assets" / "tokenizer" / "tokenizer.json"),
                "--worker-urls",
                *(worker.base_url for worker in workers),
            ]
        ) as router:
            try:
                wait_for_http_ready(router_url + "/readyz", timeout=60, process=router)
                metrics = workers[1].benchmark(
                    tmp_path / "benchmark.json", base_url=router_url
                )
                assert_decode_metrics(metrics)
                assert metrics["mean_ttft_ms"] >= 300

                prompt_length = 512
                num_requests = 3

                def generate(i):
                    response = requests.post(
                        router_url + "/generate",
                        json={
                            "input_ids": [1000 + i] * prompt_length,
                            "sampling_params": {
                                "max_new_tokens": 4,
                                "ignore_eos": True,
                            },
                        },
                        timeout=30,
                    )
                    response.raise_for_status()
                    assert response.json()["meta_info"]["completion_tokens"] == 4

                start = time.monotonic()
                with ThreadPoolExecutor(num_requests) as pool:
                    list(pool.map(generate, range(num_requests)))
                elapsed = time.monotonic() - start
                # Both attention DP ranks send through one Prefill link. Each
                # stores all Qwen3-8B KV heads in BF16.
                model = json.loads((ASSETS / "qwen3-8b" / "config.json").read_text())
                bytes_per_token = (
                    2
                    * 2
                    * model["num_hidden_layers"]
                    * model["num_key_value_heads"]
                    * model["head_dim"]
                )
                shared_data_s = (
                    num_requests
                    * prompt_length
                    * bytes_per_token
                    / (transfer["bandwidth_gbps"] * 1e9)
                )
                assert elapsed >= transfer["alpha_us"] * 1e-6 + shared_data_s
            finally:
                router.terminate()
