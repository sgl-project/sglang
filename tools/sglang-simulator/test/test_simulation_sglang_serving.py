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
from sglang_simulator.compat import serving_benchmark_module_name

ASSETS = Path(__file__).parent / "assets"
SGLANG_ROOT = Path(__file__).parents[3]
SERVER_TRAFFIC_ADAPTER = SGLANG_ROOT / "benchmark" / "simulator" / "server_traffic.py"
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
        base_url=None,
    ) -> dict:
        client = (
            ["-m", serving_benchmark_module_name()]
            if self.mode == "blocking"
            else [str(SERVER_TRAFFIC_ADAPTER), "--simulator-mode=offline"]
        )
        cmd = [
            sys.executable,
            *client,
            "--backend=sglang",
            f"--base-url={base_url or self.base_url}",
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


def test_blocking_attention_dp_benchmark(tmp_path, monkeypatch):
    tp_size = 4
    cpus = sorted(os.sched_getaffinity(0))
    monkeypatch.setenv(
        "SGLANG_CPU_OMP_THREADS_BIND",
        "|".join(str(cpus[i % len(cpus)]) for i in range(tp_size)),
    )
    runner = SGLangServingRunner(
        REPLAY_CONFIG,
        tmp_path,
        mode="blocking",
        engine_args=(
            "--tp-size",
            str(tp_size),
            "--attn-dp-size",
            "2",
            "--enable-dp-attention-local-control-broadcast",
        ),
        nnodes=2,
    )
    try:
        metrics = runner.benchmark(tmp_path / "benchmark.json")
    finally:
        runner.shutdown()

    assert_decode_metrics(metrics)


def test_offline_afd_serving_e2e(tmp_path):
    """Single-process native OFFLINE HTTP serving benchmark with AFDTimePredictor."""
    model_dir = tmp_path / "afd_model"
    model_dir.mkdir()
    model_cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 64,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "intermediate_size": 12288,
        "max_position_embeddings": 40960,
        "vocab_size": 151936,
        "torch_dtype": "bfloat16",
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "rope_theta": 1000000,
        "tie_word_embeddings": False,
        "use_cache": True,
    }
    (model_dir / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")

    sim_path = tmp_path / "afd_sim.json"
    sim_cfg = {
        "platform": {"accelerator": {"name": "h200_sxm"}, "num_device_per_node": 8},
        "scheduler": {"backend_name": "sglang"},
        "predictor": {"name": "aisimulate", "fixture_duration_ns": 10000},
        "afd": {
            "stages": 2,
            "lanes": 4,
            "attention_lanes": 4,
            "ffn_backend": "direct",
            "attention_backend": "fa3",
        },
    }
    sim_path.write_text(json.dumps(sim_cfg), encoding="utf-8")

    engine_args = (
        "--model-path",
        str(model_dir),
        "--context-length",
        "128",
        "--max-total-tokens",
        "256",
        "--max-running-requests",
        "8",
        "--disable-overlap-schedule",
    )
    runner = SGLangServingRunner(
        sim_path, tmp_path, mode="offline", engine_args=engine_args
    )
    try:
        cmd = [
            sys.executable,
            str(SERVER_TRAFFIC_ADAPTER),
            "--simulator-mode=offline",
            "--backend=sglang",
            f"--base-url={runner.base_url}",
            f"--model={model_dir}",
            f"--tokenizer={EXAMPLES / 'assets' / 'tokenizer'}",
            "--dataset-name=random-ids",
            "--tokenize-prompt",
            "--random-input-len=8",
            "--random-output-len=4",
            "--random-range-ratio=0.5",
            "--num-prompts=6",
            "--max-concurrency=6",
            "--request-rate=inf",
            "--warmup-requests=0",
            "--profile",
            "--disable-tqdm",
            f"--admin-api-key={ADMIN_API_KEY}",
            f"--output-file={tmp_path / 'afd_bench.json'}",
        ]
        subprocess.run(
            cmd,
            check=True,
            timeout=180,
            env={**os.environ, "SGLANG_SIMULATOR_OUTPUT_DIR": str(runner.output_dir)},
        )
        metrics = json.loads((runner.output_dir / "metrics.json").read_text())
        assert metrics["completed"] == 6 and metrics["mean_tpot_ms"] > 0
        iters = [
            json.loads(ln)
            for ln in (runner.output_dir / "iteration.jsonl").read_text().splitlines()
            if ln.strip()
        ]
        assert iters and all("critical_path" in row.get("afd", {}) for row in iters)
    finally:
        runner.shutdown()


def test_launch_server_rejects_legacy_scheduler_cp(tmp_path, monkeypatch):
    monkeypatch.delenv("SGLANG_SIMULATOR_CONFIG_PATH", raising=False)
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    config = tmp_path / "sim.json"
    config.write_text(json.dumps({"scheduler": {"cp_size": 1}}))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sglang_simulator.simulation.sglang.launch_server",
            "--model-path",
            str(ASSETS / "qwen3-8b"),
            "--tp-size",
            "2",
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
        all(
            fragment in line
            for fragment in ("ERROR", "scheduler.cp_size", "--attn-cp-size")
        )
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


@pytest.mark.parametrize(
    "options,error,message",
    [
        pytest.param(
            {"dp_size": 2}, ValueError, "require BLOCKING mode", id="offline-dp"
        ),
        pytest.param(
            {"tp_size": 2, "attn_dp_size": 2},
            ValueError,
            "require BLOCKING mode",
            id="offline-attention-dp",
        ),
        pytest.param(
            {"tp_size": 2, "nnodes": 2, "attn_dp_size": 2},
            ValueError,
            "require BLOCKING mode",
            id="offline-multinode-attention-dp",
        ),
        pytest.param(
            {"tp_size": 2, "nnodes": 2},
            NotImplementedError,
            "--nnodes=2 requires Attention DP",
            id="multinode-tp",
        ),
        pytest.param(
            {"tp_size": 4, "attn_cp_size": 2, "moe_dp_size": 2},
            NotImplementedError,
            "--moe-dp-size=2",
            id="tp4-moe-dp",
        ),
    ],
)
def test_reject_parallel_options(options, error, message, monkeypatch):
    from sglang_simulator.simulation.manager import ConfigManager
    from sglang_simulator.simulation.sglang.hook_bootstrap import (
        install_simulator_runtime_hooks,
    )
    from sglang_simulator.simulation.sglang.parallel import simulation_server_args

    install_simulator_runtime_hooks()
    from sglang.srt.server_args import ServerArgs

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setattr(ConfigManager, "_raw_config", {})
    args = ServerArgs(
        model_path=str(ASSETS / "qwen3-8b"),
        device="cpu",
        load_format="dummy",
        **options,
    )
    with pytest.raises(error, match=message):
        simulation_server_args(args)
