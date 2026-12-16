"""GPU example: start collection, generate responses, export the traces."""

import json
import os
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests

pytestmark = pytest.mark.gpu

ADMIN_API_KEY = "sk-admin-for-test"


@pytest.fixture(params=[1, 2], ids=["single", "attention-dp"])
def collection_server(tmp_path, request):
    with _collection_server(tmp_path, request.param) as server:
        yield server


@contextmanager
def _collection_server(tmp_path, size=1, extra_args=()):
    import torch

    if torch.cuda.device_count() < size:
        pytest.skip(f"Baseline collection requires {size} CUDA devices")
    simulator_root = Path(__file__).resolve().parents[1]
    model = tmp_path / "model"
    model.mkdir()
    config = json.loads(
        (simulator_root / "test/assets/qwen3-8b/config.json").read_text()
    )
    # Small dummy model: this tests lifecycle and data contracts, not accuracy.
    config.update(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_window_layers=2,
        vocab_size=1024,
        bos_token_id=1,
        eos_token_id=2,
    )
    (model / "config.json").write_text(json.dumps(config))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    output = tmp_path / "baseline"
    command = [
        "sglang-simulator-collect",
        f"--collection-output-dir={output}",
        f"--model-path={model}",
        "--load-format=dummy",
        "--skip-tokenizer-init",
        "--disable-overlap-schedule",
        "--device=cuda",
        f"--tp-size={size}",
        f"--attn-dp-size={size}",
        "--cuda-graph-backend-decode=disabled",
        "--cuda-graph-backend-prefill=disabled",
        "--chunked-prefill-size=128",
        "--max-total-tokens=4096",
        "--mem-fraction-static=0.1",
        "--host=127.0.0.1",
        f"--port={port}",
        f"--admin-api-key={ADMIN_API_KEY}",
        *extra_args,
    ]
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                assert server.poll() is None, log_path.read_text()
                try:
                    if requests.get(url + "/health", timeout=1).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.2)
            else:
                raise AssertionError(log_path.read_text())

            def post(path, payload=None):
                response = requests.post(
                    url + path,
                    json=payload or {},
                    headers={"Authorization": f"Bearer {ADMIN_API_KEY}"},
                    timeout=60,
                )
                assert response.ok, response.text + "\n" + log_path.read_text()

            yield post, output, size
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def test_baseline_collection(collection_server, tmp_path):
    post, output, size = collection_server

    post("/start_profile")
    for inputs in ([10] * 256, [20] * 192, [[30] * 128, [40] * 200]):
        post(
            "/generate",
            {
                "input_ids": inputs,
                "sampling_params": {"max_new_tokens": 4, "ignore_eos": True},
            },
        )
    post("/stop_profile")

    def read(kind):
        prefixes = ["TP0"] if size == 1 else ["TP0-ADP0", "TP1-ADP1"]
        parts = [output / f"{prefix}.{kind}.jsonl" for prefix in prefixes]
        rows = [
            [json.loads(line) for line in path.read_text().splitlines()]
            for path in parts
        ]
        assert all(rows)
        return [row for group in rows for row in group]

    requests_trace, raw, steps = (
        read("request"),
        read("raw_request"),
        read("schedule_batch"),
    )
    request_ids = {r["rid"] for r in raw}
    assert len(requests_trace) == len(raw) == len(request_ids) == 4
    assert sorted(r["input_length"] for r in requests_trace) == [128, 192, 200, 256]
    assert all(r["output_length"] == 4 for r in requests_trace)
    assert all(r["completed"] and len(r["output_ids"]) == 4 for r in raw)
    assert {r["rid"] for r in requests_trace} == request_ids
    assert {r["rid"] for step in steps for r in step["request_infos"]} == request_ids
    assert {step["forward_mode"] for step in steps if step["request_infos"]} == {1, 2}
    assert all(step["iter_latency"] > 0 for step in steps)

    if size > 1:
        ranks_by_step = {}
        for row in steps:
            assert row["attn_dp_size"] == size
            ranks_by_step.setdefault(row["step_id"], []).append(row["attn_dp_rank"])
        assert all(
            sorted(ranks) == list(range(size)) for ranks in ranks_by_step.values()
        )

        from sglang_simulator.tools.train_ml_time_predictor.train import main as train

        bundle = tmp_path / "bundle"
        train(
            [
                "--data-root",
                str(output),
                "--out-dir",
                str(bundle),
                "--forward-modes",
                "1",
                "2",
                "--loss",
                "l2",
            ]
        )
        summary = json.loads((bundle / "summary.json").read_text())
        active_steps = {row["step_id"] for row in steps if row["request_infos"]}
        assert summary["final_fit_rows"] == len(active_steps)

    # The AIS observation export is opt-in and absent by default.
    assert not (output / "TP0.ais_observations.json").exists()


def test_ais_observation_export_with_mixed_steps(tmp_path):
    with _collection_server(
        tmp_path,
        extra_args=("--collection-export-ais-observations", "--enable-mixed-chunk"),
    ) as (post, output, _):

        def generate(token, length, new_tokens):
            post(
                "/generate",
                {
                    "input_ids": [token] * length,
                    "sampling_params": {
                        "max_new_tokens": new_tokens,
                        "ignore_eos": True,
                    },
                },
            )

        post("/start_profile")
        # Keep the short request decoding while the long one prefills in chunks.
        with ThreadPoolExecutor(max_workers=2) as pool:
            short = pool.submit(generate, 10, 64, 32)
            long = pool.submit(generate, 20, 1024, 4)
            short.result()
            long.result()
        post("/stop_profile")

        observations = json.loads((output / "TP0.ais_observations.json").read_text())
        steps = [
            json.loads(line)
            for line in (output / "TP0.schedule_batch.jsonl").read_text().splitlines()
        ]
        active = [step for step in steps if step["request_infos"]]
        assert {step["forward_mode"] for step in active} == {1, 2, 3}
        for (obs,), step in zip(observations, active, strict=True):
            assert obs["wall_time"] == step["iter_latency"] > 0
            work = obs["scheduled_requests"]
            assert work["num_prefill_requests"] == step["prefill_count"]
            assert (
                work["num_decode_requests"]
                == len(step["request_infos"]) - step["prefill_count"]
            )
