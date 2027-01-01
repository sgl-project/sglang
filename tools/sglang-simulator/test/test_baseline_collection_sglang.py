"""GPU example: start collection, generate responses, export the traces."""

import json
import math
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import pytest
import requests

pytestmark = pytest.mark.gpu

ADMIN_API_KEY = "sk-admin-for-test"


@pytest.fixture(params=[1, 2], ids=["single", "attention-dp"])
def collection_server(tmp_path, request):
    import torch

    size = request.param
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
        "--max-running-requests=8",
        "--chunked-prefill-size=128",
        "--max-total-tokens=4096",
        "--mem-fraction-static=0.1",
        "--host=127.0.0.1",
        f"--port={port}",
        f"--admin-api-key={ADMIN_API_KEY}",
    ]
    if size > 1:
        # Pool capacity limits the actual capture to four requests per rank.
        command.extend(
            [
                "--cuda-graph-backend-prefill=breakable",
                "--cuda-graph-bs-prefill",
                "16",
                "32",
                "64",
                "128",
                "--cuda-graph-bs-decode",
                "1",
                "2",
                "4",
                "8",
            ]
        )
    else:
        command.extend(
            [
                "--cuda-graph-backend-prefill=disabled",
                "--cuda-graph-backend-decode=disabled",
            ]
        )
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

            yield url, output, log_path, size
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def test_baseline_collection(collection_server, tmp_path):
    url, output, log_path, size = collection_server
    headers = {"Authorization": f"Bearer {ADMIN_API_KEY}"}

    def post(path, payload=None):
        response = requests.post(
            url + path,
            json=payload or {},
            headers=headers,
            timeout=60,
        )
        assert response.ok, response.text + "\n" + log_path.read_text()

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
        by_step = {}
        for row in steps:
            assert row["attn_dp_size"] == size
            assert "cuda_graph_bs_prefill" not in row
            assert "cuda_graph_bs_decode" not in row
            by_step.setdefault(row["step_id"], []).append(row)
        assert all(
            sorted(row["attn_dp_rank"] for row in group) == list(range(size))
            for group in by_step.values()
        )

        import joblib
        from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest
        from sglang_simulator.time_predictor.ml import MLTimePredictor
        from sglang_simulator.tools.train_ml_time_predictor.train import main as train

        response = requests.get(url + "/server_info", headers=headers, timeout=30)
        response.raise_for_status()
        info = response.json()
        prefill = info["cuda_graph_config"]["prefill"]["bs"]
        decode = info["internal_states"][0]["decode_cuda_graph_bs"]
        assert all(
            state["decode_cuda_graph_bs"] == decode for state in info["internal_states"]
        )

        bundle = tmp_path / "bundle"
        train(
            [
                "--data-root",
                str(output),
                "--out-dir",
                str(bundle),
                "--cuda-graph-bs-prefill",
                *map(str, prefill),
                "--cuda-graph-bs-decode",
                *map(str, decode),
            ]
        )
        summary = json.loads((bundle / "summary.json").read_text())
        active_steps = {row["step_id"] for row in steps if row["request_infos"]}
        assert summary["final_fit_rows"] == len(active_steps)
        assert summary["fit"] == "dp"
        assert summary["cuda_graph_bs_prefill"] == [16, 32, 64, 128]
        assert summary["cuda_graph_bs_decode"] == [1, 2, 4]
        assert math.isfinite(summary["metrics"]["dp"]["MAPE_pct"])

        model_path = bundle / "latency_model_dp.pkl"
        saved = joblib.load(model_path)
        assert saved["model"].cuda_graph_bs == (16, 32, 64, 128)
        assert saved["decode_model"].cuda_graph_bs == (1, 2, 4)

        predictor = MLTimePredictor(None, None, None, str(model_path))
        for step_id in active_steps:
            batches = tuple(
                ScheduleBatch(
                    [
                        ScheduleRequest(
                            req["extend_input_len"], req["prefix_indices_len"]
                        )
                        for req in row["request_infos"]
                    ],
                    prefill_count=row["prefill_count"],
                )
                for row in by_step[step_id]
            )
            latency = predictor.predict_step(batches)
            assert 0 < latency < math.inf
            assert predictor.predict_step(batches[::-1]) == pytest.approx(latency)
            if all(batch.is_decode() for batch in batches if batch.reqs):
                # Simulation represents three proposed drafts plus the next
                # token as width four for each of the same Decode requests.
                for batch in batches:
                    for req in batch.reqs:
                        req.extend_length = 4
                assert predictor.predict_step(batches) == pytest.approx(latency)
                # Keep the batch size fixed and lengthen every prefix. A
                # tiny calibration run may learn zero cost for additional KV.
                for batch in batches:
                    for req in batch.reqs:
                        req.past_kv_length += 1024
                assert predictor.predict_step(batches) >= latency
