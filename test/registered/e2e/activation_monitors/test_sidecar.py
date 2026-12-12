"""Real Engine -> feature transport -> separate scorer -> HTTP/SSE delivery."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec
import requests
import torch
from safetensors.torch import save_file
from sglang_activation_monitor_sidecar.checkpoint import MLPCheckpoint, ProbeCheckpoint
from sglang_activation_monitor_sidecar.recover import recover, request
from transformers import Qwen3Config

from sglang import Engine
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    CustomTestCase,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=240, stage="base-b", runner_config="1-gpu-small")


class SidecarFixture:
    """Deterministic local model/probes and a scorer shared with the engine GPU."""

    @classmethod
    def model_config(cls):
        return Qwen3Config(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=256,
            architectures=["Qwen3ForCausalLM"],
        )

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        temporary = tempfile.TemporaryDirectory(prefix="sidecar-e2e-")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = root = Path(temporary.name)
        model = root / "model"
        cls.model_config().save_pretrained(model)
        probes = []
        for architecture, schema in (
            ("linear", None),
            ("mlp", MLPCheckpoint),
            ("mingru", ProbeCheckpoint),
        ):
            path = root / architecture
            path.mkdir()
            config = {
                "format_version": 1,
                "architecture": architecture,
                "base_model": {"id": str(model), "revision": None},
                "weights": "model.safetensors",
                "tap_ids": ["layer.1.input"],
                "outputs": [{"name": "risk", "score_type": "logit"}],
                "hidden_size": 128,
                "feature_size": 8,
                "compute_dtype": "float32",
            }
            if architecture == "mingru":
                config.update(memory_size=8, input_dtype="bfloat16", pool_window=3)
            if architecture == "linear":
                config.pop("feature_size")
                config.pop("compute_dtype")
                shapes = {"layers.1.weight": (1, 128), "bias": (1,)}
            else:
                shapes = msgspec.convert(config, type=schema).tensor_shapes()
            generator = torch.Generator().manual_seed(43)
            weights = {
                name: torch.randn(shape, generator=generator) * 0.1
                for name, shape in shapes.items()
            }
            for name, value in weights.items():
                if "norm.weight" in name:
                    value.add_(1)
            save_file(weights, path / "model.safetensors")
            (path / "config.json").write_text(json.dumps(config))
            probes.append({"name": architecture, "checkpoint": str(path)})

        feature_port, http_port = find_available_port(20000), find_available_port(30000)
        endpoint = f"tcp://127.0.0.1:{feature_port}"
        cls.url = f"http://127.0.0.1:{http_port}"
        cls.sidecar_log = open(root / "sidecar.log", "w+")
        cls.addClassCleanup(cls.sidecar_log.close)
        cls.sidecar_command = [
            sys.executable,
            "-m",
            "sglang_activation_monitor_sidecar",
            "--feature-endpoint",
            endpoint,
            "--host",
            "127.0.0.1",
            "--port",
            str(http_port),
            "--device",
            "cuda:0",
            "--wait-seconds",
            "15",
            *[
                arg
                for p in probes
                for arg in ("--monitor", f"{p['name']}={p['checkpoint']}")
            ],
        ]
        cls.start_sidecar()

        cls.engine_options = dict(
            model_path=str(model),
            load_format="dummy",
            revision="synthetic-v1",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            random_seed=42,
            max_total_tokens=1024,
            max_running_requests=4,
            chunked_prefill_size=32,
            max_prefill_tokens=128,
            context_length=256,
            mem_fraction_static=0.3,
            attention_backend="flashinfer",
            stream_interval=2,
            cuda_graph_config={
                "decode": {"backend": "full", "bs": [1, 2, 4], "max_bs": 4},
                "prefill": {"backend": "disabled"},
            },
            activation_monitor_sidecar_probes=probes,
            activation_monitor_sidecar_endpoint=endpoint,
        )

    @classmethod
    def start_sidecar(cls):
        cls.sidecar_process = process = subprocess.Popen(
            cls.sidecar_command,
            stdout=cls.sidecar_log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        cls.addClassCleanup(
            terminate_and_kill_process_tree, process, terminate_timeout=10
        )
        deadline = time.monotonic() + 60
        while process.poll() is None and time.monotonic() < deadline:
            try:
                if requests.get(cls.url + "/health", timeout=1).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.1)
        cls.sidecar_log.seek(0)
        raise AssertionError(
            "Sidecar failed to become healthy:\n" + cls.sidecar_log.read()
        )

    def snapshot(self, rid, complete=True):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            response = requests.get(f"{self.url}/v1/monitor_scores/{rid}", timeout=5)
            if response.status_code != 404:
                response.raise_for_status()
                value = response.json()
                if not complete or value["complete"]:
                    return value
            time.sleep(0.02)
        self.fail(f"Timed out waiting for scores: {rid}")

    def check_scores(self, value, length):
        self.assertEqual(value["status"], "completed", value)
        self.assertTrue(value["complete"])
        self.assertIsNone(value["reason"])
        self.assertEqual(set(value["monitors"]), {"linear", "mlp", "mingru"})
        for monitor in value["monitors"].values():
            self.assertEqual(monitor["valid"], [True] * length)
            scores = torch.tensor(monitor["scores"])
            self.assertEqual(scores.shape, (length, 1))
            self.assertTrue(torch.isfinite(scores).all())


class TestActivationMonitorSidecar(SidecarFixture, CustomTestCase):
    engine_class = Engine
    extra_engine_options = {}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine_options["activation_monitor_sidecar_input_scores"] = True
        cls.engine = cls.engine_class(**(cls.engine_options | cls.extra_engine_options))
        cls.addClassCleanup(cls.engine.shutdown)

    def test_snapshot_prefix_branch_and_flush(self):
        prefix = uuid.uuid4().hex
        prompt = list(range(1, 81))
        params = {"max_new_tokens": 12, "temperature": 0, "ignore_eos": True}
        self.engine.flush_cache()
        parent_inputs = None
        for name, tokens in (("parent", prompt), ("branch", prompt[:64] + [91, 92])):
            rid = f"{prefix}-{name}"
            output = self.engine.generate(
                input_ids=tokens, sampling_params=params, rid=rid
            )
            self.assertEqual(len(output["output_ids"]), 12)
            value = self.snapshot(rid)
            self.check_scores(value, len(output["output_ids"]))
            response = requests.get(
                f"{self.url}/v1/monitor_scores/{rid}?scope=input", timeout=5
            )
            response.raise_for_status()
            inputs = response.json()
            self.check_scores(inputs, len(tokens))
            for monitor in inputs["monitors"]:
                self.assertEqual(
                    inputs["monitors"][monitor]["scores"][-1],
                    value["monitors"][monitor]["scores"][0],
                )
            if name == "branch":
                self.assertGreater(output["meta_info"]["cached_tokens"], 0)
                cached = output["meta_info"]["cached_tokens"]
                for monitor in inputs["monitors"]:
                    self.assertEqual(
                        inputs["monitors"][monitor]["scores"][:cached],
                        parent_inputs["monitors"][monitor]["scores"][:cached],
                    )
            else:
                parent_inputs = inputs

        # Identical cold execution shapes isolate score/history alignment from
        # legitimate cached-vs-recomputed BF16 activation differences.
        cold = []
        for name in ("recomputed-1", "recomputed-2"):
            rid = f"{prefix}-{name}"
            self.engine.flush_cache()
            output = self.engine.generate(
                input_ids=prompt, sampling_params=params, rid=rid
            )
            self.assertEqual(len(output["output_ids"]), 12)
            value = self.snapshot(rid)
            self.check_scores(value, len(output["output_ids"]))
            cold.append((output, value))
        self.assertEqual(cold[0][0]["output_ids"], cold[1][0]["output_ids"])
        for name in ("linear", "mlp", "mingru"):
            torch.testing.assert_close(
                torch.tensor(cold[0][1]["monitors"][name]["scores"]),
                torch.tensor(cold[1][1]["monitors"][name]["scores"]),
                rtol=2e-3,
                atol=2e-3,
            )

    def test_stream_alignment(self):
        rid = f"{uuid.uuid4().hex}-stream"

        def read_scores():
            self.snapshot(rid, complete=False)
            result = {name: [] for name in ("linear", "mlp", "mingru")}
            with requests.get(
                f"{self.url}/v1/monitor_scores/{rid}/stream?limit=7",
                stream=True,
                timeout=30,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(chunk_size=1):
                    if line == b"data: [DONE]":
                        return result
                    if not line.startswith(b"data: "):
                        continue
                    value = json.loads(line[6:])
                    self.assertIsNone(value["reason"], value)
                    for name, monitor in value["monitors"].items():
                        self.assertEqual(value["offset"], len(result[name]))
                        self.assertTrue(all(monitor["valid"]))
                        result[name].extend(monitor["scores"])
            self.fail("Score stream closed without [DONE]")

        self.engine.flush_cache()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(read_scores)
            for chunk in self.engine.generate(
                input_ids=list(range(10, 90)),
                sampling_params={
                    "max_new_tokens": 32,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                stream=True,
                rid=rid,
            ):
                self.assertNotIn("activation_monitors", chunk["meta_info"])
            streamed = future.result(timeout=30)
        final = self.snapshot(rid)
        self.assertEqual(len(chunk["output_ids"]), 32)
        self.check_scores(final, len(chunk["output_ids"]))
        for name in streamed:
            self.assertEqual(streamed[name], final["monitors"][name]["scores"])


class TestActivationMonitorSidecarRecovery(SidecarFixture, CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine_url = f"http://127.0.0.1:{find_available_port(40000)}"
        options = cls.engine_options.copy()
        model = options.pop("model_path")
        arguments = []
        for name, value in options.items():
            arguments.append("--" + name.replace("_", "-"))
            if value is not True:
                arguments.append(
                    json.dumps(value) if isinstance(value, (dict, list)) else str(value)
                )
        # Pausing and resuming generation require the admin key.
        cls.admin_key = uuid.uuid4().hex
        arguments += ["--admin-api-key", cls.admin_key]
        log = open(cls.root / "engine.log", "w+")
        cls.addClassCleanup(log.close)
        cls.engine_process = popen_launch_server(
            model,
            cls.engine_url,
            timeout=120,
            other_args=arguments,
            return_stdout_stderr=(log, log),
        )
        cls.addClassCleanup(
            terminate_and_kill_process_tree, cls.engine_process, terminate_timeout=10
        )

    def test_scorer_restart_recovery(self):
        prompt = list(range(1, 81))
        params = {"max_new_tokens": 8, "temperature": 0, "ignore_eos": True}

        def engine(path, body=None):
            # Keep the existing tokenizer-free tiny model; every recovery RPC
            # still uses the real HTTP endpoint, including its idle barrier.
            if path == "/generate":
                body = {**body, "input_ids": prompt}
                body.pop("text", None)
            return request(self.engine_url, path, body, key=self.admin_key)

        for policy in ("fail-closed", "fail-open"):
            with self.subTest(policy=policy):
                engine("/flush_cache", {})
                previous = request(self.url, "/health")["scorer_instance_id"]
                for warm in (False, True):
                    rid = "before-restart-" + uuid.uuid4().hex
                    output = engine(
                        "/generate", {"rid": rid, "sampling_params": params}
                    )
                    self.assertEqual(len(output["output_ids"]), 8)
                    self.assertEqual(output["meta_info"]["cached_tokens"] > 0, warm)
                    scores = self.snapshot(rid)
                    self.check_scores(scores, 8)
                    self.assertEqual(scores["scorer_instance_id"], previous)

                # This test is the only ingress client. Stop issuing requests
                # while the scorer is killed and the recovery helper runs.
                self.sidecar_process.kill()  # SIGKILL: no graceful state handoff.
                self.sidecar_process.wait(timeout=10)
                self.start_sidecar()
                current = request(self.url, "/health")["scorer_instance_id"]
                self.assertNotEqual(current, previous)
                self.assertEqual(
                    requests.get(
                        f"{self.url}/v1/monitor_scores/{rid}", timeout=5
                    ).status_code,
                    404,
                )

                result = recover(
                    engine,
                    lambda path: request(self.url, path),
                    previous_instance_id=previous,
                    ingress_paused=True,
                    policy=policy,
                    timeout=60,
                )
                self.assertEqual(result["scorer_instance_id"], current)
                self.assertEqual(result["previous_scorer_instance_id"], previous)
                self.assertEqual(result["policy"], policy)
                self.assertEqual(
                    set(result["max_score_diff"]), {"linear", "mlp", "mingru"}
                )
                self.assertEqual(result["cached_tokens"][0], 0)
                self.assertGreater(result["cached_tokens"][1], 0)
                for rid in result["canary_rids"]:
                    scores = self.snapshot(rid)
                    self.check_scores(scores, 8)
                    self.assertEqual(scores["scorer_instance_id"], current)

                rid = "after-recovery-" + uuid.uuid4().hex
                output = engine("/generate", {"rid": rid, "sampling_params": params})
                self.assertEqual(len(output["output_ids"]), 8)
                self.assertGreater(output["meta_info"]["cached_tokens"], 0)
                scores = self.snapshot(rid)
                self.check_scores(scores, 8)
                self.assertEqual(scores["scorer_instance_id"], current)
                print(f"sidecar recovery {policy}: {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    unittest.main()
