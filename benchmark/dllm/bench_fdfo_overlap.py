"""Benchmark fixed-width FDFO with overlap on, off, or both.

From the SGLang root, use an idle CUDA GPU and a trusted checkpoint.
Omit --run to inspect the commands for the first repetition.
"""

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from urllib.request import urlopen


def commands(a, directory, tag, overlap):
    py = [sys.executable, "-m"]
    server = py + [
        "sglang.launch_server",
        "--model-path",
        a.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--trust-remote-code",
        "--tp-size",
        str(a.tp_size),
        "--random-seed",
        str(a.seed),
        "--attention-backend",
        a.attention_backend,
        "--disable-radix-cache",
        "--dllm-fdfo",
        "--dllm-algorithm",
        a.dllm_algorithm,
        "--cuda-graph-backend-decode",
        "full",
        "--max-running-requests",
        str(a.concurrency),
    ]
    if a.dllm_algorithm_config:
        server += ["--dllm-algorithm-config", a.dllm_algorithm_config]
    if not overlap:
        server.append("--disable-overlap-schedule")
    client = py + [
        "sglang.benchmark.server_traffic",
        "--backend",
        "sglang",
        "--base-url",
        f"http://127.0.0.1:{a.port}",
        "--model",
        a.model,
        "--dataset-name",
        "sharegpt",
        "--seed",
        str(a.seed),
        "--sharegpt-output-len",
        str(a.length),
        "--num-prompts",
        str(a.prompts),
        "--max-concurrency",
        str(a.concurrency),
        "--request-rate",
        "inf",
        "--warmup-requests",
        str(min(32, a.concurrency)),
        "--output-file",
        str(directory / f"{tag}.jsonl"),
        "--output-details",
    ]
    if a.dataset:
        client += ["--dataset-path", a.dataset]
    if a.respect_eos:
        client.append("--disable-ignore-eos")
    return server, client


def get_state(process, port):
    for _ in range(600):
        if process.poll() is not None:
            raise RuntimeError("server exited during startup, check server log")
        try:
            with urlopen(f"http://127.0.0.1:{port}/server_info", timeout=4) as r:
                return json.load(r)["internal_states"][0]
        except OSError:
            time.sleep(2)
    raise TimeoutError("server startup timeout")


def stop(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


def run_trial(a, directory, tag, overlap):
    server, client = commands(a, directory, tag, overlap)
    with socket.socket() as s:
        s.bind(("127.0.0.1", a.port))
    with (directory / f"{tag}.server.log").open("w") as log:
        proc = subprocess.Popen(
            server, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            state = get_state(proc, a.port)
            if state["cuda_graph_config"]["decode"]["backend"] != "full":
                raise ValueError(f"{tag} full CUDA Graph is disabled")
            expected = {
                "disable_overlap_schedule": not overlap,
                "dllm_fdfo": True,
                "dllm_algorithm": a.dllm_algorithm,
                "disable_radix_cache": True,
                "attention_backend": a.attention_backend,
                "tp_size": a.tp_size,
                "max_running_requests": a.concurrency,
            }
            for key, val in expected.items():
                if state.get(key) != val:
                    raise ValueError(
                        f"{tag} expected {key}={val}, got {state.get(key)}"
                    )
            with (directory / f"{tag}.client.log").open("w") as client_log:
                subprocess.run(
                    client,
                    stdout=client_log,
                    stderr=subprocess.STDOUT,
                    timeout=3600,
                    check=True,
                )
        finally:
            stop(proc)
    raw = json.loads((directory / f"{tag}.jsonl").read_text())
    if (
        raw["completed"] != a.prompts
        or any(raw["errors"])
        or len(raw["generated_texts"]) != a.prompts
        or raw["output_throughput"] <= 0
    ):
        raise ValueError(f"{tag} incomplete results, check logs")
    if not a.respect_eos and raw["total_output_tokens"] != a.length * a.prompts:
        raise ValueError(f"{tag} generated a different token count than requested")
    return raw


def metrics(raw):
    keys = [
        "completed",
        "duration",
        "total_input_tokens",
        "total_output_tokens",
        "output_throughput",
        "p95_ttft_ms",
        "p95_e2e_latency_ms",
        "p95_tpot_ms",
    ]
    return {k: raw[k] for k in keys}


def compare(baseline, overlap):
    if baseline["input_lens"] != overlap["input_lens"]:
        raise ValueError("different prompt lengths or order")
    return {
        "off": metrics(baseline),
        "on": metrics(overlap),
        "delta_pct": 100
        * (overlap["output_throughput"] / baseline["output_throughput"] - 1),
        "different_texts": sum(
            x != y
            for x, y in zip(
                baseline["generated_texts"], overlap["generated_texts"], strict=True
            )
        ),
    }


def trial_args(args, repeat, overlap):
    # A just-stopped server may leave connections in TIME_WAIT.
    trial = argparse.Namespace(**vars(args))
    offset = 2 * repeat + int(overlap) if args.overlap == "both" else repeat
    trial.port += offset
    return trial


def run_benchmark(args, directory):
    paired = args.overlap == "both"
    modes = (False, True) if paired else (args.overlap == "on",)
    results = []
    for i in range(args.repeats):
        runs = {}
        order = modes if i % 2 == 0 else reversed(modes)
        for on in order:
            trial = trial_args(args, i, on)
            tag = f"{i + 1:02}-{'on' if on else 'off'}"
            if not args.run:
                for cmd in commands(trial, directory, tag, on):
                    print(shlex.join(cmd))
                continue
            print("Running", tag, flush=True)
            runs[on] = run_trial(trial, directory, tag, on)
        if not args.run:
            return

        if paired:
            results.append(compare(runs[False], runs[True]))
            summary = {
                "pairs": results,
                "median_paired_delta_pct": median(p["delta_pct"] for p in results),
            }
        else:
            results.append(metrics(runs[modes[0]]))
            summary = {
                "overlap": args.overlap,
                "runs": results,
                "median_output_throughput": median(
                    r["output_throughput"] for r in results
                ),
            }
        print(json.dumps(results[-1]), flush=True)
        (directory / "summary.json").write_text(json.dumps(summary, indent=2))

    if paired:
        print(
            "Median paired throughput change (%):", summary["median_paired_delta_pct"]
        )
        print(
            "Pairs with text differences:",
            sum(p["different_texts"] > 0 for p in results),
        )
    else:
        print("Median output tokens/s:", summary["median_output_throughput"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run",
        action="store_true",
        help="launch CUDA servers and benchmark, including trusted model code",
    )
    ap.add_argument("--model", default="inclusionAI/LLaDA2.1-mini")
    ap.add_argument(
        "--dataset",
        help="local ShareGPT JSON, otherwise use the benchmark's default HF dataset",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--dllm-algorithm", default="JointThreshold")
    ap.add_argument("--dllm-algorithm-config", help="Path to the algorithm YAML")
    ap.add_argument(
        "--overlap",
        choices=("on", "off", "both"),
        default="both",
        help="Run one mode or compare both (default)",
    )
    ap.add_argument(
        "--repeats",
        "--pairs",
        type=int,
        help="Repetitions (default: 6 pairs or 1 single-mode run)",
    )
    ap.add_argument("--prompts", type=int, default=50)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--respect-eos", action="store_true")
    ap.add_argument(
        "--port", type=int, default=30343, help="First server port, one per launch"
    )
    ap.add_argument("--out", default=time.strftime("dllm-overlap-%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    a.attention_backend = (
        "triton" if a.dllm_algorithm == "Gemma4Renoise" else "flashinfer"
    )
    if a.tp_size < 1:
        ap.error("--tp-size must be positive")
    paired = a.overlap == "both"
    if a.repeats is None:
        a.repeats = 6 if paired else 1
    if a.length < 4 or min(a.repeats, a.prompts, a.concurrency) < 1:
        ap.error("positive repeats, prompts and concurrency and length >=4 required")
    launches = a.repeats * (2 if paired else 1)
    if a.port < 1 or a.port + launches - 1 > 65535:
        ap.error("the requested port range must fit within 1..65535")

    directory = Path(a.out).resolve()
    if a.dllm_algorithm_config is None and a.dllm_algorithm == "JointThreshold":
        a.dllm_algorithm_config = str(Path(__file__).with_name("joint_threshold.yaml"))
    if a.dllm_algorithm_config and not Path(a.dllm_algorithm_config).is_file():
        ap.error(f"algorithm config not found: {a.dllm_algorithm_config}")
    if not a.run:
        return run_benchmark(a, directory)
    if not Path("python/sglang/srt/dllm/overlap.py").is_file():
        ap.error("run from the root of the patched SGLang checkout")
    python_root = str(Path("python").resolve())
    os.environ["PYTHONPATH"] = (
        python_root + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    if python_root not in sys.path:
        sys.path.insert(0, python_root)
    import torch

    from sglang.srt.environ import envs

    if not torch.cuda.is_available():
        ap.error("CUDA required for --run")
    if a.tp_size > torch.cuda.device_count():
        ap.error("--tp-size exceeds the number of visible GPUs")
    directory.mkdir(parents=True, exist_ok=False)
    if a.dllm_algorithm_config:
        # Freeze one copy for all launches and retain it with the results.
        snapshot = directory / "algorithm.yaml"
        shutil.copyfile(a.dllm_algorithm_config, snapshot)
        a.dllm_algorithm_config = str(snapshot)
    (directory / "run.json").write_text(
        json.dumps(
            dict(
                options=vars(a),
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                git_head=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
            ),
            indent=2,
        )
    )
    print("Results:", directory, flush=True)
    with (
        envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(False),
        envs.SGLANG_FLASHINFER_USE_PAGED.override(False),
    ):
        run_benchmark(a, directory)


if __name__ == "__main__":
    main()
