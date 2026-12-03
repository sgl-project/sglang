"""Shared harness for the MI35x fixed-length benchmark (random ISL/OSL sweeps).

A config is one server configuration and the concurrencies it is measured at,
a block of ``test/registered/amd/perf/mi35x/fixed_length_bench_mi35x.yaml``.
``fixed-length-bench-amd.yml`` runs one job per config and concurrency
(FIXED_LENGTH_BENCH_CONFIG, FIXED_LENGTH_BENCH_CONC), which measures one cell:

1. start the server with the cell's flags and env;
2. gate on GSM8K (sgl-eval, GSM8K_EXAMPLES examples, thinking off, greedy):
   below the config's threshold the cell measures nothing, so a broken build
   never reports numbers;
3. run ``sglang.benchmark.serving`` on the random dataset for each workload,
   ``prompts_per_conc * conc`` prompts after ``warmups_per_conc * conc`` warmup
   requests, at ``--max-concurrency conc``;
4. write one record (``fixed_length_bench_report`` renders it) to
   CI_ARTIFACT_DIR.

The record lists every point of the cell from the start and is rewritten at
each step, so a cell killed from outside still says how far it got. Reports
rather than gates on performance: a cell fails only when the server, GSM8K or
a benchmark point fails.
"""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import msgspec
import requests
import yaml

from sglang.srt.utils import find_local_repo_dir, kill_process_tree
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, popen_launch_server

CONFIG = os.environ.get("FIXED_LENGTH_BENCH_CONFIG", "")
CONC = int(os.environ.get("FIXED_LENGTH_BENCH_CONC", "0"))
# One cell, server start included. With HEALTH_RECOVERY_TIMEOUT it stays under
# the workflow's --timeout-per-file (12600 s), so the cell ends itself.
CELL_BUDGET = 11400
SERVER_LAUNCH_TIMEOUT = 5400
# The longest point, 70K/300 at the highest concurrency, prefills tens of
# millions of tokens.
POINT_TIMEOUT = 5400
# A point with less of the cell's budget left than this is not started.
# Arbitrary; the shortest point measured took a few minutes.
MIN_POINT_TIME = 300
# A point with more failed requests than this is marked failed; the report
# flags any point that lost a request.
MAX_FAILED_FRACTION = 0.05
# Distinct request errors a point keeps, so a lost request has a cause.
MAX_ERROR_SAMPLES = 3
GSM8K_EXAMPLES = 200
# After a point fails, how long the server gets to generate again (its
# backlog of aborted requests drains first) before the sweep stops.
HEALTH_RECOVERY_TIMEOUT = 600
# Thinking off keeps the gate to a few minutes.
GSM8K_MAX_TOKENS = 1024


class Workload(msgspec.Struct, frozen=True):
    isl: int
    osl: int
    prompts_per_conc: int
    warmups_per_conc: int
    range_ratio: float


# 1K/1K, 8K/1K and 70K/300, in the order a cell runs them.
WORKLOADS = (
    Workload(
        isl=1024, osl=1024, prompts_per_conc=10, warmups_per_conc=2, range_ratio=0.8
    ),
    Workload(
        isl=8192, osl=1024, prompts_per_conc=10, warmups_per_conc=2, range_ratio=0.8
    ),
    Workload(
        isl=70000, osl=300, prompts_per_conc=4, warmups_per_conc=1, range_ratio=1.0
    ),
)


class Gsm8k(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    threshold: float
    # Turns the model's thinking off.
    chat_template_kwargs: dict


class Config(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One block of ``fixed_length_bench_mi35x.yaml``."""

    # Configs with the same recipe share one section of the report.
    recipe: str
    title: str
    model: str
    # One server each.
    concurrencies: list[int]
    gsm8k: Gsm8k
    env: dict[str, str]
    # A shell-style command line; ``{conc}`` is the cell's concurrency.
    server_args: str


def run_cell(
    test_case: unittest.TestCase, *, configs_path: Path, name: str, conc: int
) -> None:
    """Serve config ``name`` of ``configs_path`` at ``conc``, gate it on GSM8K,
    measure the workloads and write the cell's record."""
    deadline = time.monotonic() + CELL_BUDGET
    configs = msgspec.convert(
        yaml.safe_load(configs_path.read_text()), dict[str, Config]
    )
    test_case.assertIn(name, configs, f"not a config of {configs_path.name}")
    config = configs[name]
    test_case.assertIn(conc, config.concurrencies, f"not a concurrency of {name}")
    server_args = shlex.split(config.server_args.replace("{conc}", str(conc)))
    record = _new_record(config=config, name=name, conc=conc, server_args=server_args)
    base_url = DEFAULT_URL_FOR_TEST
    server = None
    stage = "server start"
    try:
        # Saved as stopped before each stage: a kill from outside leaves that.
        _save(record, error=f"stopped during {stage}")
        server = popen_launch_server(
            config.model,
            base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            # A copy: the launcher appends its own flags to the list.
            other_args=list(server_args),
            env=config.env,
        )
        stage = "GSM8K"
        _save(record, error=f"stopped during {stage}")
        local_dir = find_local_repo_dir(config.model)
        record["model_revision"] = Path(local_dir).name if local_dir else None
        record["gsm8k"] = _gsm8k(
            base_url=base_url,
            model=config.model,
            chat_template_kwargs=config.gsm8k.chat_template_kwargs,
            threshold=config.gsm8k.threshold,
        )
        print(f"[fixed-length-bench] GSM8K {record['gsm8k']}", flush=True)
        stage = "points"
        _save(record, error=None)
        if record["gsm8k"]["passed"]:
            _run_points(
                record=record,
                conc=conc,
                server=server,
                base_url=base_url,
                tokenizer=local_dir or config.model,
                deadline=deadline,
            )
    except BaseException as e:
        record["error"] = f"{stage}: {type(e).__name__}: {e}"[:300]
        raise
    finally:
        # Before the kill, which raises when the server outlives its timeout.
        _save(record)
        if server is not None:
            kill_process_tree(server.pid)

    test_case.assertTrue(
        record["gsm8k"]["passed"],
        f"GSM8K {record['gsm8k']['accuracy']:.3f} < {config.gsm8k.threshold}",
    )
    failed = [p for p in record["points"] if p["error"]]
    test_case.assertFalse(
        failed,
        "Failed points: "
        + ", ".join(f"{p['isl']}/{p['osl']}@{p['conc']}: {p['error']}" for p in failed),
    )


def _run_points(
    record: dict,
    conc: int,
    server: subprocess.Popen,
    base_url: str,
    tokenizer: str,
    deadline: float,
) -> None:
    points = record["points"]
    skip = None  # why the remaining points do not run
    for i, workload in enumerate(WORKLOADS):
        timeout = min(POINT_TIMEOUT, deadline - time.monotonic())
        if skip is None and timeout < MIN_POINT_TIME:
            skip = "the cell's time budget ran out"
        if skip is not None:
            points[i]["error"] = f"not run: {skip}"
            continue
        points[i]["error"] = "stopped while running"
        _save(record)
        points[i] = _run_point(
            base_url=base_url,
            model=record["model"],
            tokenizer=tokenizer,
            workload=workload,
            conc=conc,
            timeout=timeout,
        )
        _save(record)
        # A hung or dead server would make every later point wait out its
        # timeout too.
        if points[i]["error"] and not _server_healthy(base_url, server):
            print(
                "[fixed-length-bench] server unhealthy; skipping the rest", flush=True
            )
            skip = "server unhealthy after an earlier point"


def _new_record(config: Config, name: str, conc: int, server_args: list) -> dict:
    gpus = int(server_args[server_args.index("--tp") + 1])
    return {
        "id": f"{name}-c{conc}",
        "recipe": config.recipe,
        "title": config.title,
        "cell": f"tp{gpus}-c{conc}",
        "model": config.model,
        "model_revision": None,
        "gpus": gpus,
        "server_args": server_args,
        "server_env": config.env,
        "sglang_commit": _sglang_commit(),
        "image": os.environ.get("CI_IMAGE", ""),
        "error": None,
        "gsm8k": None,
        "points": [
            _new_point(workload=workload, conc=conc, error="not run")
            for workload in WORKLOADS
        ],
    }


def _new_point(workload: Workload, conc: int, error: str | None = None) -> dict:
    return {
        "isl": workload.isl,
        "osl": workload.osl,
        "conc": conc,
        "num_prompts": workload.prompts_per_conc * conc,
        "warmups": workload.warmups_per_conc * conc,
        "range_ratio": workload.range_ratio,
        "result": None,
        "error": error,
        "error_samples": [],
    }


def _sglang_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _gsm8k(
    base_url: str, model: str, chat_template_kwargs: dict, threshold: float
) -> dict:
    metrics = run_sgl_eval(
        SimpleNamespace(
            eval_name="gsm8k",
            base_url=base_url,
            model=model,
            num_examples=GSM8K_EXAMPLES,
            num_threads=64,
            max_tokens=GSM8K_MAX_TOKENS,
            temperature=0.0,
            chat_template_kwargs=chat_template_kwargs,
        )
    )
    return {
        "accuracy": metrics["score"],
        "num_examples": GSM8K_EXAMPLES,
        "threshold": threshold,
        "passed": metrics["score"] >= threshold,
    }


def _server_healthy(base_url: str, server: subprocess.Popen) -> bool:
    """Whether the server generates a token within HEALTH_RECOVERY_TIMEOUT."""
    deadline = time.monotonic() + HEALTH_RECOVERY_TIMEOUT
    while server.poll() is None:
        try:
            # /health alone answers 200 without reaching the scheduler.
            url = f"{base_url}/health_generate"
            if requests.get(url, timeout=30).status_code == 200:
                return True
        except requests.RequestException:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(15)
    return False


# What a record keeps of a bench_serving result (it also carries server_info).
_RESULT_KEYS = (
    "duration",
    "completed",
    "total_input_tokens",
    "total_output_tokens",
    "request_throughput",
    "input_throughput",
    "output_throughput",
    "total_throughput",
    "concurrency",
    "accept_length",
    *(
        f"{stat}_{metric}_ms"
        for metric in ("ttft", "tpot", "itl", "e2e_latency")
        for stat in ("mean", "median", "p90", "p99")
    ),
)


def _run_point(
    base_url: str,
    model: str,
    tokenizer: str,
    workload: Workload,
    conc: int,
    timeout: float,
) -> dict:
    """Run the client for one point; the point carries its result or its error."""
    point = _new_point(workload=workload, conc=conc)
    print(
        f"[fixed-length-bench] {workload.isl}/{workload.osl} conc={conc} "
        f"prompts={point['num_prompts']} warmups={point['warmups']}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="fixed-length-bench-") as tmp:
        output_file = Path(tmp) / "result.jsonl"
        command = [
            *(sys.executable, "-m", "sglang.benchmark.serving"),
            *("--backend", "sglang-oai", "--base-url", base_url),
            *("--model", model, "--tokenizer", tokenizer),
            *("--dataset-name", "random"),
            *("--random-input-len", str(workload.isl)),
            *("--random-output-len", str(workload.osl)),
            *("--random-range-ratio", str(workload.range_ratio)),
            *("--num-prompts", str(point["num_prompts"])),
            *("--warmup-requests", str(point["warmups"])),
            *("--max-concurrency", str(conc), "--request-rate", "inf"),
            # The flush after warmup also resets the server's accept-length
            # counters, which otherwise average since the server started.
            "--flush-cache",
            # --output-details adds each request's error to the result.
            *("--output-file", str(output_file), "--output-details"),
            "--disable-tqdm",
        ]
        try:
            subprocess.run(command, check=True, timeout=timeout)
            result = json.loads(output_file.read_text().splitlines()[-1])
        except subprocess.TimeoutExpired:
            point["error"] = f"timed out after {timeout:.0f} s"
            return point
        except subprocess.CalledProcessError as e:
            point["error"] = f"client exited {e.returncode}"
            return point
        except (OSError, ValueError, IndexError) as e:
            point["error"] = f"no readable result: {type(e).__name__}"
            return point
    point["result"] = {key: result.get(key) for key in _RESULT_KEYS}
    errors = (str(e)[:300] for e in result.get("errors") or [] if e)
    point["error_samples"] = list(dict.fromkeys(errors))[:MAX_ERROR_SAMPLES]
    # The client exits 0 when some requests fail and reports over the rest.
    failed = point["num_prompts"] - (result.get("completed") or 0)
    if failed > MAX_FAILED_FRACTION * point["num_prompts"]:
        point["error"] = (
            f"{result.get('completed')}/{point['num_prompts']} requests completed"
        )
    return point


def _save(record: dict, **updates) -> None:
    record.update(updates)
    artifact_dir = Path(
        os.environ.get("CI_ARTIFACT_DIR", "fixed_length_bench_artifacts")
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / f"fixed-length-bench-{record['id']}.json"
    # Replaced in one step: a kill mid-write must not leave half a record.
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(record, indent=1))
    os.replace(partial, path)
