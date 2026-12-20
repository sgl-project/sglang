"""One-GPU checks for worker death and the serving cost of engine snapshots."""

import argparse
import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from unittest.mock import patch

from sglang.srt.debug_utils.engine_snapshot.storage import read_json, steps

WORKLOADS = {
    # Input tokens, output tokens
    "short-decode": (128, 32),
    "long-decode": (4096, 32),
    "short-prefill": (128, 1),
    "long-prefill": (4096, 1),
    "prefix-hit": (4096 + 128, 1),
}


def _crashing_scheduler(*args, target, **kwargs):
    from sglang.srt.debug_utils.engine_snapshot.recorder import Recorder
    from sglang.srt.managers.scheduler import run_scheduler_process

    dispatch = Recorder.dispatch
    matches = 0

    def interrupt(recorder, kind, key):
        nonlocal matches
        dispatch(recorder, kind, key)
        if kind == target:
            matches += 1
            if matches == 2:
                # The step and its route are visible, but the graph has not run.
                (recorder.step / "injected-sigkill").touch()
                os.kill(os.getpid(), signal.SIGKILL)

    with patch.object(Recorder, "dispatch", interrupt):
        run_scheduler_process(*args, **kwargs)


def _generate_until_crash(model, root, target):
    os.setsid()
    from sglang.srt.entrypoints.engine import Engine

    class CrashEngine(Engine):
        run_scheduler_process_func = staticmethod(
            partial(_crashing_scheduler, target=target)
        )

    with CrashEngine(
        model_path=model,
        enable_engine_snapshot=True,
        engine_snapshot_dir=str(root),
        engine_snapshot_steps=2,
        cuda_graph_bs_decode=[1, 2, 4],
    ) as engine:
        prefix = list(range(1000, 1128))
        if target == "prefill_graph":
            engine.generate(
                input_ids=prefix,
                sampling_params={"temperature": 0, "max_new_tokens": 1},
            )
        engine.generate(
            input_ids=prefix + list(range(1200, 1232)),
            sampling_params={"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
        )
        raise AssertionError(f"Expected the scheduler to die during {target}")


def check_recovery(model, root, target):
    from sglang.srt.utils import kill_process_tree
    from sglang.test.test_utils import DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH

    # The native watchdog tears down the engine when its scheduler dies.
    engine = mp.get_context("spawn").Process(
        target=_generate_until_crash, args=(model, root, target)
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
        f"Did not reach the second {target} dispatch"
    )
    assert not (interrupted / "reference.safetensors").exists()
    route = read_json(interrupted / "route.json")
    assert route["kind"] == target
    if target == "prefill_graph":
        batch = read_json(interrupted / "batch.json")["batch"]
        assert any(batch["extend_prefix_lens_cpu"])
    else:
        assert (interrupted / "base.safetensors").samefile(
            previous / "state.safetensors"
        )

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
    assert row["mode"] == ("EXTEND" if target == "prefill_graph" else "DECODE")
    assert row["token_rows"] == 1
    return row


def measure(model, root, name, interval):
    from sglang.benchmark.server_traffic import run_benchmark
    from sglang.benchmark.traffic_args import TrafficArgs
    from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

    input_len, output_len = WORKLOADS[name]
    args = TrafficArgs(
        base_url=DEFAULT_URL_FOR_TEST,
        model=model,
        dataset_name="random-ids",
        tokenize_prompt=True,
        random_range_ratio=1.0,
        random_input_len=input_len,
        random_output_len=output_len,
        num_prompts=32,
        max_concurrency=4,
        seed=42,
        warmup_requests=4,
        flush_cache=True,
        output_file=os.devnull,
    )
    if name == "prefix-hit":
        args.dataset_name = "generated-shared-prefix"
        args.gsp_num_groups = 1
        args.gsp_prompts_per_group = args.num_prompts
        args.gsp_system_prompt_len = 4096
        args.gsp_question_len = 128
        args.gsp_output_len = output_len

    result = run_benchmark(args)
    assert result["completed"] == args.num_prompts
    assert result["total_input_tokens"] == args.num_prompts * input_len
    assert result["total_output_tokens"] == args.num_prompts * output_len
    metrics = {
        key: result[key]
        for key in (
            "completed",
            "total_input_tokens",
            "total_output_tokens",
            "output_throughput",
            "mean_ttft_ms",
            "mean_e2e_latency_ms",
        )
    }
    if output_len > 1:
        metrics["mean_tpot_ms"] = result["mean_tpot_ms"]
    if interval:
        (run,) = root.glob("run-*")
        retained = steps(run)
        assert len(retained) == 4
        assert all((s / "reference.safetensors").is_file() for s in retained)
        if name == "prefix-hit":
            assert any(
                n >= args.gsp_system_prompt_len
                for step in retained
                for n in read_json(step / "batch.json")["batch"][
                    "extend_prefix_lens_cpu"
                ]
            )
        # Count shared checkpoints only once, even after their original steps expire.
        files = {f: f.stat() for s in retained for f in s.iterdir()}
        unique = {stat.st_ino: stat.st_size for stat in files.values()}
        size = sum(
            stat.st_size for f, stat in files.items() if f.name != "base.safetensors"
        )
        metrics["retained_steps"] = len(retained)
        metrics["mean_step_bytes"] = size / len(retained)
        metrics["retained_bytes"] = (
            sum(unique.values()) + (run / "engine.json").stat().st_size
        )
    else:
        assert not list(root.glob("run-*"))
        metrics["retained_bytes"] = 0
    return metrics


def benchmark(model, root, interval, workloads):
    from sglang.test.test_utils import (
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        DEFAULT_URL_FOR_TEST,
        popen_launch_server,
        terminate_and_kill_process_tree,
    )

    flags = ["--random-seed", "42", "--engine-snapshot-dir", str(root)]
    if interval:
        flags.extend(
            ["--enable-engine-snapshot", "--engine-snapshot-kv-interval", str(interval)]
        )
    server = popen_launch_server(
        model, DEFAULT_URL_FOR_TEST, DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, other_args=flags
    )
    try:
        return {name: measure(model, root, name, interval) for name in workloads}
    finally:
        terminate_and_kill_process_tree(server)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=["recovery", "overhead", "all"], default="all"
    )
    parser.add_argument(
        "--workload", choices=WORKLOADS, nargs="+", default=list(WORKLOADS)
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    model = os.getenv("SGLANG_SNAPSHOT_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    results = {"model": model}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.case != "overhead":
            results["recovery"] = {
                target: check_recovery(model, root / target, target)
                for target in ("decode_graph", "prefill_graph")
            }
        if args.case != "recovery":
            for label, interval in [("off", None), ("full", 1), ("interval_10", 10)]:
                results[label] = benchmark(model, root / label, interval, args.workload)
    summary = json.dumps(results, indent=2)
    print(summary)
    if args.report:
        args.report.write_text(summary + "\n")


if __name__ == "__main__":
    main()
