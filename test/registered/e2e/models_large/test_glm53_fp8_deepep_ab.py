"""Validation-only, same-node GLM-5.3 FP8 benchmark for SGLang PR #52236."""

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from deep_ep import Buffer
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
    try_cached_model,
)

register_cuda_ci(est_time=2700, stage="weekly", runner_config="8-gpu-b200")

MODEL = "zai-org/GLM-5.3"
REVISION = "ba32f8c19c8738e2c57c71798c601d477a7bf844"
INDEX_SHA256 = "e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf"
MODEL_BYTES = 755617140416
SELECTION_LOG = "Single-host SM100 TP8: DeepEP normal dispatch/combine at 64 SMs."
FIELDS = (
    "num_sms",
    "num_max_nvl_chunked_send_tokens",
    "num_max_nvl_chunked_recv_tokens",
    "num_max_rdma_chunked_send_tokens",
    "num_max_rdma_chunked_recv_tokens",
)


def complete_snapshot(path):
    index = path / "model.safetensors.index.json"
    if (
        not index.is_file()
        or hashlib.sha256(index.read_bytes()).hexdigest() != INDEX_SHA256
    ):
        return False
    shards = {
        path / name for name in json.loads(index.read_text())["weight_map"].values()
    }
    # safetensors headers add a few bytes beyond the indexed tensor payload.
    return (
        all(p.is_file() for p in shards)
        and sum(p.stat().st_size for p in shards) >= MODEL_BYTES
    )


def model_path(cache):
    staged = Path(try_cached_model(MODEL))
    if complete_snapshot(staged):
        return staged
    try:
        cached = Path(
            snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        )
        if complete_snapshot(cached):
            return cached
    except LocalEntryNotFoundError:
        pass

    cache.mkdir(exist_ok=True, parents=True)
    free = shutil.disk_usage(cache).free
    if free < MODEL_BYTES + 100 * 1024**3:
        raise RuntimeError(
            f"No complete GLM-5.3 snapshot; cache only has {free / 1024**3:.1f} GiB free"
        )
    print(
        f"Staging pinned GLM-5.3 in a job-scoped temporary cache ({free / 1024**3:.1f} GiB free)",
        flush=True,
    )
    with patch.dict(
        os.environ,
        {"HF_XET_CACHE": str(cache / "xet"), "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0"},
    ):
        fetched = Path(
            snapshot_download(
                MODEL,
                revision=REVISION,
                cache_dir=cache,
                allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            )
        )
    if not complete_snapshot(fetched):
        raise RuntimeError("Pinned GLM-5.3 download is incomplete")
    return fetched


def installed_defaults():
    # DeepEP's pybind Config doesn't expose its fields. Ask the installed
    # recommendation functions for their constructor arguments in this test
    # process. No corresponding change is made in either server process.
    defaults = {}
    for name, get_config in (
        ("normal_dispatch", Buffer.get_dispatch_config),
        ("normal_combine", Buffer.get_combine_config),
    ):
        with patch.dict(get_config.__globals__, {"Config": lambda *args: args}):
            defaults[name] = dict(zip(FIELDS, get_config(8), strict=True))
    return defaults


class TestGLM53DeepEP(unittest.TestCase):
    def test_controlled_ab(self):
        self.assertEqual(torch.cuda.device_count(), 8)
        for ordinal in range(8):
            gpu = torch.cuda.get_device_properties(ordinal)
            self.assertIn("B200", gpu.name)
            self.assertEqual((gpu.major, gpu.minor), (10, 0))
        defaults = installed_defaults()
        self.assertEqual(
            list(defaults["normal_dispatch"].values()), [20, 6, 256, 6, 128]
        )
        self.assertEqual(
            list(defaults["normal_combine"].values()), [20, 4, 256, 6, 128]
        )

        launch = [
            "--tp",
            "8",
            "--attn-dp-size",
            "8",
            "--moe-a2a-backend",
            "deepep",
            "--speculative-algorithm",
            "EAGLE",
            "--speculative-num-steps",
            "1",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "2",
            "--mem-fraction-static",
            "0.80",
            "--chunked-prefill-size",
            "32768",
            "--max-running-requests",
            "256",
            "--reasoning-parser",
            "auto",
            "--tool-call-parser",
            "auto",
        ]
        summaries = {}
        with tempfile.TemporaryDirectory(
            prefix="glm53-deepep-ab-", dir=os.environ.get("RUNNER_TEMP")
        ) as tmp:
            directory = Path(tmp)
            model = str(model_path(directory / "hf-hub"))
            for arm, extra in (
                ("default20", ["--deepep-config", json.dumps(defaults)]),
                ("candidate64", []),
            ):
                stdout = directory / f"{arm}.stdout"
                stderr = directory / f"{arm}.stderr"
                samples = []
                with stdout.open("w") as out, stderr.open("w") as err:
                    server = popen_launch_server(
                        model,
                        DEFAULT_URL_FOR_TEST,
                        timeout=720,
                        other_args=launch + extra,
                        return_stdout_stderr=(out, err),
                    )
                    try:
                        for seed in (52236, 52237):
                            full = directory / f"{arm}-{seed}.jsonl"
                            steady = directory / f"{arm}-{seed}-steady.jsonl"
                            subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "sglang.benchmark.steady_state_serving",
                                    "--backend",
                                    "sglang",
                                    "--base-url",
                                    DEFAULT_URL_FOR_TEST,
                                    "--model",
                                    model,
                                    "--dataset-name",
                                    "random-ids",
                                    "--tokenize-prompt",
                                    "--num-prompts",
                                    "256",
                                    "--random-input-len",
                                    "8192",
                                    "--random-output-len",
                                    "1024",
                                    "--random-range-ratio",
                                    "1",
                                    "--max-concurrency",
                                    "64",
                                    "--seed",
                                    str(seed),
                                    "--flush-cache",
                                    "--warmup-requests",
                                    "4",
                                    "--disable-tqdm",
                                    "--output-file",
                                    str(full),
                                    "--steady-state-concurrency-ratio",
                                    "0.8",
                                    "--steady-state-output-file",
                                    str(steady),
                                ],
                                check=True,
                                timeout=420,
                            )
                            result = json.loads(full.read_text().strip())
                            window = json.loads(steady.read_text().strip())
                            self.assertEqual(result["completed"], 256)
                            self.assertEqual(result["total_input_tokens"], 256 * 8192)
                            self.assertEqual(result["total_output_tokens"], 256 * 1024)
                            self.assertEqual(window["peak_concurrency"], 64)
                            measurement = {
                                "arm": arm,
                                "seed": seed,
                                "model": MODEL,
                                "steady_total_tok_s_gpu": (
                                    window["input_throughput"]
                                    + window["output_throughput"]
                                )
                                / 8,
                                "full_total_tok_s_gpu": result["total_throughput"] / 8,
                                "p90_ttft_ms": result["p90_ttft_ms"],
                                "p90_tpot_ms": result["p90_tpot_ms"],
                                "steady_seconds": window["duration"],
                            }
                            print(
                                "PR52236_SAMPLE "
                                + json.dumps(measurement, sort_keys=True),
                                flush=True,
                            )
                            samples.append(measurement["steady_total_tok_s_gpu"])
                    finally:
                        terminate_and_kill_process_tree(server)
                logs = stdout.read_text() + stderr.read_text()
                if arm == "default20":
                    self.assertIn("Use DeepEP Config:", logs)
                    self.assertNotIn(SELECTION_LOG, logs)
                else:
                    self.assertIn(SELECTION_LOG, logs)
                summaries[arm] = statistics.mean(samples)
        summaries["steady_gain_percent"] = (
            summaries["candidate64"] / summaries["default20"] - 1
        ) * 100
        print("PR52236_COMPARISON " + json.dumps(summaries, sort_keys=True), flush=True)


if __name__ == "__main__":
    unittest.main()
