import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
BENCH_SERVING = SGLANG_ROOT / "benchmark" / "simulator" / "bench_serving.py"
EXAMPLES = Path(__file__).parent.parent / "examples"
ADMIN_API_KEY = "sk-admin-for-test"

SIM_CONFIGS = {
    "aisimulate_sol": EXAMPLES / "sim_configs" / "aisimulate_sol.json",
    "aisimulate_silicon": EXAMPLES / "sim_configs" / "aisimulate_silicon.json",
    "ml": EXAMPLES / "sim_configs" / "ml.json",
    "replay": EXAMPLES / "sim_configs" / "replay.json",
}


class SGLangServingRunner:
    def __init__(self, config_path: Path, tmp_path: Path, mode: str = "offline"):
        self.mode = mode
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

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
            "--port",
            str(self.port),
            "--tokenizer-path",
            str(EXAMPLES / "assets" / "tokenizer"),
            "--max-total-tokens",
            "8192",
            "--max-running-requests",
            "8",
            "--disable-overlap-schedule",
            f"--admin-api-key={ADMIN_API_KEY}",
        ]
        self.server_proc = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)
        for _ in range(120):
            if self.server_proc.poll() is not None:
                raise RuntimeError("SGLang Simulator server exited during startup")
            try:
                if requests.get(self.base_url, timeout=1).status_code < 500:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        self.shutdown()
        raise RuntimeError("SGLang Simulator server did not become ready")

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
        cmd = [
            sys.executable,
            str(BENCH_SERVING),
            f"--simulator-mode={self.mode}",
            "--backend=sglang",
            f"--base-url={self.base_url}",
            f"--model={ASSETS / 'qwen3-8b'}",
            f"--tokenizer={EXAMPLES / 'assets' / 'tokenizer'}",
            "--num-prompts=3",
            "--disable-tqdm",
            "--profile",
            f"--admin-api-key={ADMIN_API_KEY}",
            f"--output-file={output_file}",
        ]
        if request_rate is not None:
            cmd.extend([f"--request-rate={request_rate}", f"--seed={seed}"])

        if workload == "sharegpt":
            cmd.extend(
                [
                    "--dataset-name=sharegpt",
                    f"--dataset-path={EXAMPLES / 'workloads' / 'sharegpt-example.json'}",
                    "--sharegpt-output-len=4",
                ]
            )
        else:
            assert workload == "timestamp_trace"
            cmd.extend(
                [
                    "--dataset-name=autobench",
                    f"--dataset-path={EXAMPLES / 'workloads' / 'timestamp-trace-example.jsonl'}",
                    "--use-trace-timestamps",
                ]
            )

        subprocess.run(cmd, check=True)
        assert output_file.is_file()
        return json.loads(
            (self.output_dir / "metrics.json").read_text(encoding="utf-8")
        )

    def shutdown(self):
        if self.server_proc.poll() is not None:
            return
        os.killpg(self.server_proc.pid, signal.SIGTERM)
        try:
            self.server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(self.server_proc.pid, signal.SIGKILL)
            self.server_proc.wait()


def assert_decode_metrics(metrics):
    assert metrics["completed"] == 3
    assert metrics["total_output"] == 12
    assert metrics["mean_ttft_ms"] >= 0
    assert metrics["mean_tpot_ms"] > 0
    assert metrics["mean_itl_ms"] > 0
    assert metrics["input_throughput"] > 0


@pytest.mark.parametrize("config_name", SIM_CONFIGS)
def test_benchmark(config_name, tmp_path):
    runner = SGLangServingRunner(SIM_CONFIGS[config_name], tmp_path)
    try:
        metrics = runner.benchmark(tmp_path / "benchmark.json")
    finally:
        runner.shutdown()

    assert_decode_metrics(metrics)


def test_launcher_import_defers_runtime_platform_resolution():
    # An explicit platform name need not be registered just to probe defaults.
    # Actually starting the runtime will still validate that platform.
    env = os.environ.copy()
    env.pop("SGLANG_USE_CPU_ENGINE", None)
    env.update(CUDA_VISIBLE_DEVICES="", SGLANG_PLATFORM="custom")
    sim_src = Path(__file__).parent.parent / "src"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(sim_src), str(SGLANG_ROOT / "python"), env.get("PYTHONPATH", "")]
    )
    script = (
        "import sys\n"
        "from sglang_simulator.simulation.sglang import launch_server, disaggregation\n"
        "assert 'sglang.srt.disaggregation.utils' not in sys.modules\n"
        "assert not disaggregation._TRANSPORT_HOOKS_INSTALLED\n"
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


def test_timestamp_trace(tmp_path):
    runner = SGLangServingRunner(SIM_CONFIGS["replay"], tmp_path)
    try:
        metrics = runner.benchmark(
            tmp_path / "benchmark.json", workload="timestamp_trace"
        )
    finally:
        runner.shutdown()

    assert_decode_metrics(metrics)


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
        "    sampling_backend='flashinfer', disable_cuda_graph=False,\n"
        ")\n"
        "launch_server.apply_simulator_defaults(raw_args, [])\n"
        "assert raw_args.load_format == 'dummy'\n"
        f"assert (raw_args.device == 'cpu') is {expected_cpu!r}\n"
        f"assert (raw_args.attention_backend == 'torch_native') is {expected_cpu!r}\n"
        f"assert (raw_args.sampling_backend == 'pytorch') is {expected_cpu!r}\n"
        f"assert raw_args.disable_cuda_graph is {expected_cpu!r}\n"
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
