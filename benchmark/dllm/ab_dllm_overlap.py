"""Run from the patched SGLang root on an otherwise idle CUDA GPU.

    python benchmark/dllm/ab_dllm_overlap.py --run --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json

The default is a dry run. The two arms both use vectorized JointThreshold,
FDFO, FlashInfer, full decode graphs, no radix cache and no profiling.
Each paired trial starts a fresh server per arm. Runtime includes warmup
in the process logs, but throughput excludes startup and warmup.
Use --respect-eos if prior experiments allowed early EOS.
"""

import argparse
import json
import os
import shlex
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
        "1",
        "--random-seed",
        str(a.seed),
        "--attention-backend",
        "flashinfer",
        "--disable-radix-cache",
        "--dllm-fdfo",
        "--dllm-algorithm",
        "JointThreshold",
        "--dllm-algorithm-config",
        str(directory / "joint.yaml"),
        "--cuda-graph-backend-decode",
        "full",
        "--max-running-requests",
        str(a.concurrency),
    ]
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


def run_arm(a, directory, tag, overlap):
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
                "dllm_algorithm": "JointThreshold",
                "disable_radix_cache": True,
                "attention_backend": "flashinfer",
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


def compare(baseline, overlap):
    if baseline["input_lens"] != overlap["input_lens"]:
        raise ValueError("different prompt lengths or order")
    d = {
        "delta_pct": 100
        * (overlap["output_throughput"] / baseline["output_throughput"] - 1),
        "different_texts": sum(
            x != y
            for x, y in zip(
                baseline["generated_texts"], overlap["generated_texts"], strict=True
            )
        ),
    }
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
    for name, arm in [("off", baseline), ("on", overlap)]:
        d[name] = {k: arm[k] for k in keys}
    return d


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
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--prompts", type=int, default=50)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--respect-eos", action="store_true")
    ap.add_argument(
        "--port", type=int, default=30343, help="First of two ports per pair"
    )
    ap.add_argument("--out", default=time.strftime("dllm-ab-%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    if a.length < 4 or min(a.pairs, a.prompts, a.concurrency) < 1:
        ap.error("positive pairs, prompts and concurrency and length >=4 required")
    if a.port < 1 or a.port + 2 * a.pairs - 1 > 65535:
        ap.error("the requested port range must fit within 1..65535")

    def arm_args(pair, on):
        # A just-stopped server may leave connections in TIME_WAIT.
        args = argparse.Namespace(**vars(a))
        args.port += 2 * pair + int(on)
        return args

    directory = Path(a.out).resolve()
    if not a.run:
        for on in (False, True):
            for cmd in commands(arm_args(0, on), directory, "on" if on else "off", on):
                print(shlex.join(cmd))
        return
    if not Path("python/sglang/srt/dllm/overlap.py").is_file():
        ap.error("run from the root of the patched SGLang checkout")
    os.environ["PYTHONPATH"] = (
        str(Path("python").resolve()) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    os.environ["SGLANG_DISABLE_OVERLAP_AFTER_PREFILL"] = "0"
    os.environ["SGLANG_FLASHINFER_USE_PAGED"] = "0"
    import torch

    if not torch.cuda.is_available():
        ap.error("CUDA required for --run")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "joint.yaml").write_text("block_size: 32\nvectorized_decoding: true\n")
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
    pairs = []
    for i in range(a.pairs):
        arms = {}
        for on in (False, True) if i % 2 == 0 else (True, False):
            tag = f"{i + 1:02}-{'on' if on else 'off'}"
            print("Running", tag, flush=True)
            arms[on] = run_arm(arm_args(i, on), directory, tag, on)
        pair = compare(arms[False], arms[True])
        pairs.append(pair)
        print(json.dumps(pair), flush=True)
        (directory / "summary.json").write_text(
            json.dumps(
                {
                    "pairs": pairs,
                    "median_paired_delta_pct": median(p["delta_pct"] for p in pairs),
                },
                indent=2,
            )
        )
    print("Median paired throughput change (%):", median(p["delta_pct"] for p in pairs))
    print("Pairs with text differences:", sum(p["different_texts"] > 0 for p in pairs))


if __name__ == "__main__":
    main()
