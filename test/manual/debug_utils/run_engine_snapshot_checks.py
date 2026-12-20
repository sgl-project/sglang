"""One-GPU checks for worker death and the serving cost of engine snapshots."""

import argparse
import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from sglang.srt.debug_utils.engine_snapshot.storage import read_json, steps


def _crashing_scheduler(*args, **kwargs):
    from sglang.srt.debug_utils.engine_snapshot.recorder import Recorder
    from sglang.srt.managers.scheduler import run_scheduler_process

    dispatch = Recorder.dispatch
    decodes = 0

    def interrupt(recorder, kind, key):
        nonlocal decodes
        dispatch(recorder, kind, key)
        if kind == "decode_graph":
            decodes += 1
            if decodes == 2:
                # The step and its route are visible, but the graph has not run.
                (recorder.step / "injected-sigkill").touch()
                os.kill(os.getpid(), signal.SIGKILL)

    with patch.object(Recorder, "dispatch", interrupt):
        run_scheduler_process(*args, **kwargs)


def _generate_until_crash(model, root):
    os.setsid()
    from sglang.srt.entrypoints.engine import Engine

    class CrashEngine(Engine):
        run_scheduler_process_func = staticmethod(_crashing_scheduler)

    with CrashEngine(
        model_path=model,
        enable_engine_snapshot=True,
        engine_snapshot_dir=str(root),
        engine_snapshot_steps=2,
        cuda_graph_bs_decode=[1, 2, 4],
    ) as engine:
        engine.generate(
            "The capital of France is",
            {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
        )
        raise AssertionError("Expected the scheduler to die during decode")


def check_recovery(model, root):
    from sglang.srt.utils import kill_process_tree
    from sglang.test.test_utils import DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH

    # The native watchdog tears down the engine when its scheduler dies.
    engine = mp.get_context("spawn").Process(
        target=_generate_until_crash, args=(model, root)
    )
    engine.start()
    try:
        engine.join(DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH)
        if engine.is_alive():
            raise TimeoutError("Engine did not exit after fault injection")
    finally:
        if engine.is_alive():
            kill_process_tree(engine.pid)
            engine.join()

    assert engine.exitcode != 0, "Engine exited normally despite fault injection"
    (run,) = root.glob("run-*")
    previous, interrupted = steps(run)
    assert (previous / "reference.safetensors").is_file()
    assert (interrupted / "injected-sigkill").is_file(), (
        "Did not reach second decode graph"
    )
    assert not (interrupted / "reference.safetensors").exists()
    route = read_json(interrupted / "route.json")
    assert route["kind"] == "decode_graph"

    report = root / "replay.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sglang.srt.debug_utils.engine_snapshot.replay",
            "--snapshot-dir",
            str(run),
            "--step",
            interrupted.name.removeprefix("step-"),
            "--repeat",
            "2",
            "--report",
            str(report),
        ],
        check=True,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    )
    (row,) = read_json(report)
    assert row["step"] == interrupted.name and row["route"] == route
    assert row["status"] == "NO_REFERENCE" and row["repeat"] == 2
    assert row["mode"] == "DECODE" and row["token_rows"] == 1
    return row


def benchmark(model, root, enabled):
    from sglang.benchmark.server_traffic import run_benchmark
    from sglang.benchmark.traffic_args import TrafficArgs
    from sglang.test.test_utils import (
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        DEFAULT_URL_FOR_TEST,
        popen_launch_server,
        terminate_and_kill_process_tree,
    )

    flags = ["--random-seed", "42", "--engine-snapshot-dir", str(root)]
    if enabled:
        flags.append("--enable-engine-snapshot")
    server = popen_launch_server(
        model, DEFAULT_URL_FOR_TEST, DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, other_args=flags
    )
    try:
        args = TrafficArgs(
            base_url=DEFAULT_URL_FOR_TEST,
            model=model,
            dataset_name="random-ids",
            tokenize_prompt=True,
            random_range_ratio=1.0,
            random_input_len=128,
            random_output_len=32,
            num_prompts=32,
            max_concurrency=4,
            seed=42,
            warmup_requests=4,
            flush_cache=True,
            output_file=os.devnull,
        )
        result = run_benchmark(args)
    finally:
        terminate_and_kill_process_tree(server)

    assert result["completed"] == args.num_prompts
    assert result["total_input_tokens"] == args.num_prompts * args.random_input_len
    assert result["total_output_tokens"] == args.num_prompts * args.random_output_len
    metrics = {
        key: result[key]
        for key in (
            "completed",
            "total_input_tokens",
            "total_output_tokens",
            "output_throughput",
            "mean_ttft_ms",
            "mean_tpot_ms",
            "mean_e2e_latency_ms",
        )
    }
    if enabled:
        (run,) = root.glob("run-*")
        retained = steps(run)
        assert len(retained) == 4
        assert all((s / "reference.safetensors").is_file() for s in retained)
        size = sum(f.stat().st_size for s in retained for f in s.iterdir())
        metrics["retained_steps"] = len(retained)
        metrics["mean_step_bytes"] = size / len(retained)
        metrics["retained_bytes"] = size + (run / "engine.json").stat().st_size
    else:
        assert not list(root.glob("run-*"))
        metrics["retained_bytes"] = 0
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=["recovery", "overhead", "all"], default="all"
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    model = os.getenv("SGLANG_SNAPSHOT_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    results = {"model": model}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.case != "overhead":
            results["recovery"] = check_recovery(model, root / "recovery")
        if args.case != "recovery":
            for label, enabled in [("off", False), ("on", True)]:
                results[label] = benchmark(model, root / label, enabled)
    summary = json.dumps(results, indent=2)
    print(summary)
    if args.report:
        args.report.write_text(summary + "\n")


if __name__ == "__main__":
    main()
