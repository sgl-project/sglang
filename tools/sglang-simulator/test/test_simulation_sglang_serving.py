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

SIM_CONFIGS = {
    "aisimulate_sol": EXAMPLES / "sim_configs" / "aisimulate_sol.json",
    "aisimulate_silicon": EXAMPLES / "sim_configs" / "aisimulate_silicon.json",
    "ml": EXAMPLES / "sim_configs" / "ml.json",
    "replay": EXAMPLES / "sim_configs" / "replay.json",
}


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
            f"--output-file={output_file}",
        ]
        env = os.environ.copy()
        if self.mode == "offline":
            cmd.append(f"--admin-api-key={ADMIN_API_KEY}")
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


@pytest.mark.parametrize("config_name", [*SIM_CONFIGS, "ml_blocking", "replay_dp"])
def test_benchmark(config_name, tmp_path, monkeypatch):
    config_path = SIM_CONFIGS[config_name.removesuffix("_blocking").removesuffix("_dp")]
    decode_latency = 0.125
    if config_name.startswith("ml"):
        import joblib
        from sklearn.dummy import DummyRegressor

        config = json.loads(config_path.read_text(encoding="utf-8"))
        bundle = joblib.load(config_path.parent / config["predictor"]["database_path"])
        decode = DummyRegressor(strategy="constant", constant=decode_latency)
        decode.fit([[0.0] * len(bundle["features"])], [decode_latency])
        bundle["decode_model"] = decode
        database_path = tmp_path / "phase-predictor.pkl"
        joblib.dump(bundle, database_path)
        config["predictor"]["database_path"] = str(database_path)
        config_path = tmp_path / "sim-config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
    engine_args = ("--disable-overlap-schedule",)
    if config_name == "replay":
        engine_args = (
            "--tp-size",
            "4",
            "--attn-dp-size",
            "2",
            "--enable-dp-attention-local-control-broadcast",
        )
    elif config_name == "replay_dp":
        engine_args = ("--dp-size", "2")
    if config_name.startswith("replay"):
        cpus = sorted(os.sched_getaffinity(0))
        workers = 4 if config_name == "replay" else 2
        monkeypatch.setenv(
            "SGLANG_CPU_OMP_THREADS_BIND",
            "|".join(str(cpus[i % len(cpus)]) for i in range(workers)),
        )
    mode = (
        "blocking"
        if config_name in ("ml_blocking", "replay", "replay_dp")
        else "offline"
    )
    runner = SGLangServingRunner(
        config_path,
        tmp_path,
        mode=mode,
        engine_args=engine_args,
        nnodes=2 if config_name == "replay" else 1,
    )
    try:
        metrics = runner.benchmark(tmp_path / "benchmark.json")
    finally:
        runner.shutdown()

    assert_decode_metrics(metrics)
    if config_name == "ml_blocking":
        assert metrics["mean_tpot_ms"] >= decode_latency * 1000 * 0.9
    if config_name == "ml":
        decode_steps = []
        prefill_steps = []
        with (runner.output_dir / "iteration.jsonl").open() as steps:
            for row in map(json.loads, steps):
                if row["requests"]:
                    pure_decode = all(extend == 1 for extend, _ in row["requests"])
                    steps_by_phase = decode_steps if pure_decode else prefill_steps
                    steps_by_phase.append(row["forward_latency"])
        assert decode_steps and prefill_steps
        assert decode_steps == pytest.approx([decode_latency] * len(decode_steps))
        assert all(
            latency != pytest.approx(decode_latency) for latency in prefill_steps
        )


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
