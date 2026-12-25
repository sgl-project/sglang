"""End-to-end BLOCKING PD serving through the native sgl-router."""

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest
import requests

pytestmark = pytest.mark.pd_e2e


def test_blocking_pd_with_sgl_router(tmp_path, monkeypatch):
    from test_simulation_sglang_serving import (
        ASSETS,
        EXAMPLES,
        REPLAY_CONFIG,
        SGLangServingRunner,
        assert_decode_metrics,
    )

    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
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
            if role == "decode":
                monkeypatch.setenv("SGLANG_TEST_RETRACT", "1")
                monkeypatch.setenv("SGLANG_TEST_RETRACT_INTERVAL", "16")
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

        # Submit together so the Decode scheduler has a victim to retract
        # even when the shared Prefill link would serialize their arrivals.
        response = requests.post(
            workers[1].base_url + "/generate",
            json={
                "input_ids": [[1000] * 64, [1001] * 64],
                "bootstrap_host": FAKE_BOOTSTRAP_HOST,
                "bootstrap_room": [100, 101],
                "sampling_params": {"max_new_tokens": 48, "ignore_eos": True},
            },
            timeout=30,
        )
        response.raise_for_status()
        stats = [row["meta_info"] for row in response.json()]
        assert [row["completion_tokens"] for row in stats] == [48, 48]
        assert any(row["num_retractions"] > 0 for row in stats)
