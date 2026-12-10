import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
import requests

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
BENCH_SERVING = SGLANG_ROOT / "benchmark" / "simulator" / "bench_serving.py"
EXAMPLES = Path(__file__).parent.parent / "examples"
ADMIN_API_KEY = "sk-admin-for-test"

REPLAY_CONFIG = EXAMPLES / "sim_configs" / "replay.json"


class SGLangServingRunner:
    def __init__(
        self,
        config_path: Path,
        tmp_path: Path,
        mode: str = "offline",
        *,
        engine_args=("--disable-overlap-schedule",),
        nnodes=1,
    ):
        from sglang.srt.utils.network import (
            get_free_port,
            get_free_port_below_ephemeral,
        )

        self.mode = mode
        self.port = get_free_port()

        self.output_dir = tmp_path / "output"
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES="",
            SGLANG_USE_CPU_ENGINE="1",
            SGLANG_SIMULATOR_CONFIG_PATH=str(config_path),
            SGLANG_SIMULATOR_OUTPUT_MODE=mode.upper(),
            SGLANG_SIMULATOR_OUTPUT_DIR=str(self.output_dir),
        )
        cmd = [
            sys.executable,
            "-m",
            "sglang_simulator.simulation.sglang.launch_server",
            "--model-path",
            str(ASSETS / "qwen3-8b"),
            "--sim-config-path",
            str(config_path),
            "--tokenizer-path",
            str(EXAMPLES / "assets" / "tokenizer"),
            "--max-total-tokens",
            "8192",
            "--max-running-requests",
            "8",
            *engine_args,
            f"--admin-api-key={ADMIN_API_KEY}",
        ]
        if nnodes > 1:
            cmd.extend(
                [
                    "--nnodes",
                    str(nnodes),
                    "--dist-init-addr",
                    f"127.0.0.1:{get_free_port_below_ephemeral()}",
                ]
            )
        self.servers = []
        try:
            for rank in reversed(range(nnodes)):
                # Each emulated host needs its own HTTP or health-check port.
                port = get_free_port() if rank else self.port
                node_cmd = [*cmd, "--port", str(port), "--node-rank", str(rank)]
                self.servers.append(
                    subprocess.Popen(node_cmd, env=env, start_new_session=True)
                )
                if rank:
                    self._wait_for_follower_workers(self.servers[-1])
            for _ in range(120):
                if any(server.poll() is not None for server in self.servers):
                    raise RuntimeError("SGLang Simulator server exited during startup")
                try:
                    if requests.get(self.base_url, timeout=1).status_code < 500:
                        return
                except requests.RequestException:
                    pass
                time.sleep(1)
            raise RuntimeError("SGLang Simulator server did not become ready")
        except BaseException:
            self.shutdown()
            raise

    @staticmethod
    def _wait_for_follower_workers(server):
        # On loopback the primary can bind the rendezvous ports while a follower
        # is still checking them. Workers spawn after the follower's port checks.
        parent = psutil.Process(server.pid)
        deadline = time.monotonic() + 120
        while server.poll() is None and time.monotonic() < deadline:
            for child in parent.children(recursive=True):
                try:
                    if "--multiprocessing-fork" in child.cmdline():
                        return
                except psutil.NoSuchProcess:
                    continue
            time.sleep(0.1)
        raise RuntimeError("Follower did not start its workers")

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def benchmark(
        self,
        output_file: Path,
        workload: str = "sharegpt",
        request_rate=None,
        seed=42,
    ) -> dict:
        client = (
            ["-m", "sglang.benchmark.serving"]
            if self.mode == "blocking"
            else [str(BENCH_SERVING), "--simulator-mode=offline"]
        )
        cmd = [
            sys.executable,
            *client,
            "--backend=sglang",
            f"--base-url={self.base_url}",
            f"--model={ASSETS / 'qwen3-8b'}",
            f"--tokenizer={EXAMPLES / 'assets' / 'tokenizer'}",
            "--num-prompts=3",
            "--disable-tqdm",
            "--warmup-requests=0",
            f"--admin-api-key={ADMIN_API_KEY}",
            f"--output-file={output_file}",
        ]
        env = os.environ.copy()
        if self.mode == "offline":
            env["SGLANG_SIMULATOR_OUTPUT_DIR"] = str(self.output_dir)
        if request_rate is not None:
            cmd.extend([f"--request-rate={request_rate}", f"--seed={seed}"])

        if workload in ("sharegpt", "random"):
            cmd.extend(
                [
                    f"--dataset-name={workload}",
                    f"--dataset-path={EXAMPLES / 'workloads' / 'sharegpt-example.json'}",
                ]
            )
            if workload == "random":
                cmd.extend(
                    [
                        "--random-input-len=4096",
                        "--random-output-len=32",
                        "--random-range-ratio=1",
                        "--tokenize-prompt",
                    ]
                )
            else:
                cmd.append("--sharegpt-output-len=4")
        else:
            assert workload == "timestamp_trace"
            cmd.extend(
                [
                    "--dataset-name=autobench",
                    f"--dataset-path={EXAMPLES / 'workloads' / 'timestamp-trace-example.jsonl'}",
                    "--use-trace-timestamps",
                ]
            )

        subprocess.run(cmd, check=True, env=env, timeout=180)
        assert output_file.is_file()
        if self.mode == "blocking":
            for name in ("request.jsonl", "iteration.jsonl", "metrics.json"):
                assert not (self.output_dir / name).exists()
            return json.loads(output_file.read_text().splitlines()[-1])
        return json.loads(
            (self.output_dir / "metrics.json").read_text(encoding="utf-8")
        )

    def shutdown(self):
        for server in self.servers:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
        for server in self.servers:
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def assert_decode_metrics(metrics, *, total_output_tokens=12):
    assert metrics["completed"] == 3
    assert (
        metrics.get("total_output_tokens", metrics.get("total_output"))
        == total_output_tokens
    )
    assert metrics["mean_ttft_ms"] >= 0
    assert metrics["mean_tpot_ms"] > 0
    assert metrics["mean_itl_ms"] > 0
    assert metrics["input_throughput"] > 0


def test_speculative_decode_with_beam_request(tmp_path):
    config_path = tmp_path / "sim.json"
    config_path.write_text(
        json.dumps(
            {
                "platform": {"accelerator": {"name": "H20"}},
                "predictor": {"name": "linear", "base_ms": 2},
                "output_length": {"distribution": "constant", "value": 6},
                "spec_correct_drafts_histogram": [0, 0, 1],
            }
        )
    )
    server = SGLangServingRunner(
        config_path, tmp_path, mode="blocking", engine_args=("--page-size", "1")
    )
    try:
        response = requests.post(
            f"{server.base_url}/generate",
            json={
                "input_ids": [[13] * 6, [14] * 6],
                "sampling_params": [
                    {"beam_width": 2, "max_new_tokens": 2},
                    {"max_new_tokens": 3},
                ],
            },
            timeout=45,
        )
        response.raise_for_status()
        beam, normal = response.json()
        assert len(beam["meta_info"]["beam_results"][0]["output_ids"]) == 6
        assert normal["meta_info"]["completion_tokens"] == 6
        assert normal["meta_info"]["spec_num_correct_drafts"] > 0
    finally:
        server.shutdown()


@pytest.mark.parametrize("topology", ["dp", "attention_dp"])
def test_blocking_dp_benchmark(topology, tmp_path, monkeypatch):
    if topology == "attention_dp":
        engine_args = (
            "--tp-size",
            "4",
            "--attn-dp-size",
            "2",
            "--enable-dp-attention-local-control-broadcast",
        )
        workers, nnodes = 4, 2
    else:
        engine_args = ("--dp-size", "2")
        workers, nnodes = 2, 1

    cpus = sorted(os.sched_getaffinity(0))
    monkeypatch.setenv(
        "SGLANG_CPU_OMP_THREADS_BIND",
        "|".join(str(cpus[i % len(cpus)]) for i in range(workers)),
    )
    runner = SGLangServingRunner(
        REPLAY_CONFIG,
        tmp_path,
        mode="blocking",
        engine_args=engine_args,
        nnodes=nnodes,
    )
    try:
        metrics = runner.benchmark(tmp_path / "benchmark.json")
    finally:
        runner.shutdown()

    assert_decode_metrics(metrics)


@pytest.mark.parametrize(
    ("scheduler", "server_options", "expected"),
    [
        (
            {"cp_size": 1},
            ["--tp-size", "2"],
            ("ERROR", "scheduler.cp_size", "--attn-cp-size"),
        ),
        ({}, ["--dp-size", "2"], ("ValueError", "require BLOCKING mode")),
        (
            {},
            ["--tp-size", "2", "--attn-dp-size", "2"],
            ("ValueError", "require BLOCKING mode"),
        ),
        (
            {},
            ["--tp-size", "2", "--nnodes", "2", "--attn-dp-size", "2"],
            ("ValueError", "require BLOCKING mode"),
        ),
        (
            {},
            ["--tp-size", "2", "--nnodes", "2"],
            ("NotImplementedError", "--nnodes=2 requires Attention DP"),
        ),
        (
            {},
            ["--tp-size", "4", "--dcp-size", "2"],
            ("NotImplementedError", "--dcp-size=2"),
        ),
    ],
    ids=[
        "legacy-scheduler-cp",
        "offline-dp",
        "offline-attention-dp",
        "offline-multinode-attention-dp",
        "multinode-tp",
        "tp4-dcp",
    ],
)
def test_reject_parallel_options(
    tmp_path, monkeypatch, scheduler, server_options, expected
):
    monkeypatch.delenv("SGLANG_SIMULATOR_CONFIG_PATH", raising=False)
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    config = tmp_path / "sim.json"
    config.write_text(json.dumps({"scheduler": scheduler}))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sglang_simulator.simulation.sglang.launch_server",
            "--model-path",
            str(ASSETS / "qwen3-8b"),
            *server_options,
            "--sim-config-path",
            str(config),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "SGLANG_USE_CPU_ENGINE": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode != 0
    assert any(
        all(fragment in line for fragment in expected)
        for line in result.stderr.splitlines()
    )


@pytest.mark.parametrize(
    ("extra_env", "expected_cpu"),
    [
        ({}, True),
        ({"SGLANG_PLATFORM": "custom"}, False),
    ],
)
def test_launch_server_and_usercustomize_autodetect_sglang_cpu(
    tmp_path, extra_env, expected_cpu
):
    dist_info = tmp_path / "sglang_cpu-0.0.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: sglang-cpu\nVersion: 0.0.0\n",
        encoding="utf-8",
    )

    sim_src = Path(__file__).parent.parent / "src"
    env = os.environ.copy()
    env.pop("SGLANG_USE_CPU_ENGINE", None)
    env.pop("SGLANG_PLATFORM", None)
    env["SGLANG_SIMULATOR_BOOTSTRAP"] = "1"
    pythonpath_parts = [str(sim_src), str(tmp_path)]
    if existing_pythonpath := env.get("PYTHONPATH"):
        pythonpath_parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    env.update(extra_env)

    script = (
        "import argparse, importlib, torch, usercustomize\n"
        "orig = lambda *_a, **_kw: (-1, -1)\n"
        "torch.cuda.get_device_capability = orig\n"
        "importlib.reload(usercustomize)\n"
        f"assert (torch.cuda.get_device_capability() == (10, 0)) is {expected_cpu!r}\n"
        "from sglang_simulator.simulation.sglang import launch_server\n"
        "raw_args = argparse.Namespace(\n"
        "    load_format='auto', device='cuda', attention_backend=None,\n"
        "    sampling_backend='flashinfer', disable_decode_cuda_graph=False, disable_prefill_cuda_graph=False,\n"
        ")\n"
        "launch_server.apply_simulator_defaults(raw_args, [])\n"
        "assert raw_args.load_format == 'dummy'\n"
        f"assert (raw_args.device == 'cpu') is {expected_cpu!r}\n"
        f"assert (raw_args.attention_backend == 'torch_native') is {expected_cpu!r}\n"
        f"assert (raw_args.sampling_backend == 'pytorch') is {expected_cpu!r}\n"
        f"assert raw_args.disable_decode_cuda_graph is {expected_cpu!r}\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
