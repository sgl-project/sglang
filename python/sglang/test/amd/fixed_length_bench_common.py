"""Shared harness for the MI35x fixed-length benchmark (random ISL/OSL sweeps).

Each model has its own file,
``test/registered/amd/perf/mi35x/test_<model>_fixed_length_bench_mi35x.py``,
with its server cells: a cell is one server configuration (flags and env) and
the (workload, concurrency) points measured on it. ``nightly-benchmark-amd.yml``
runs one job per model (FIXED_LENGTH_BENCH_MODEL), which runs the model's cells
one after another on one node. For each cell:

1. start the server with the cell's flags and env;
2. gate on GSM8K (sgl-eval, GSM8K_EXAMPLES examples, thinking off, greedy):
   below the model's threshold the cell measures nothing, so a broken build
   never reports numbers;
3. run ``sglang.benchmark.serving`` on the random dataset for each point,
   ``prompts_per_conc * conc`` prompts after ``warmups_per_conc * conc`` warmup
   requests, at ``--max-concurrency conc``.

The model's record and its report (``fixed_length_bench_report``) go to
CI_ARTIFACT_DIR. They list every cell and point from the start and are
rewritten at each step, so a run killed from outside still says how far it
got. A cell that fails does not stop the ones after it. Reports rather than
gates on performance: the run fails only when a server, GSM8K or a benchmark
point fails.
"""

import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import msgspec
import requests

from sglang.srt.utils import find_local_repo_dir
from sglang.test.amd.fixed_length_bench_report import COMPONENTS, render_markdown
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# The model whose test file runs, and optionally the one cell of it to run.
SELECTED_MODEL = os.environ.get("FIXED_LENGTH_BENCH_MODEL", "")
SELECTED_CELL = os.environ.get("FIXED_LENGTH_BENCH_CELL", "")
# All the cells of a model. It stays under the workflow's --timeout-per-file
# (27000 s) with room for the step in flight, so the run ends itself.
RUN_BUDGET = 24000
SERVER_LAUNCH_TIMEOUT = 5400
# The longest point, 70K/300 at the highest concurrency, prefills tens of
# millions of tokens.
POINT_TIMEOUT = 5400
# A cell or point with less of the budget left than this is not started.
# Arbitrary; the shortest point measured took a few minutes.
MIN_STEP_TIME = 300
# A point with more failed requests than this is marked failed; the report
# flags any point that lost a request.
MAX_FAILED_FRACTION = 0.05
# Distinct request errors a point keeps, so a lost request has a cause.
MAX_ERROR_SAMPLES = 3
GSM8K_EXAMPLES = 200
# After a point fails, how long the server gets to generate again (its
# backlog of aborted requests drains first) before the cell stops.
HEALTH_RECOVERY_TIMEOUT = 600
# Thinking off keeps the gate to a few minutes.
GSM8K_MAX_TOKENS = 1024


class Workload(msgspec.Struct, frozen=True):
    isl: int
    osl: int
    prompts_per_conc: int
    warmups_per_conc: int
    range_ratio: float


WORKLOAD_1K1K = Workload(
    isl=1024, osl=1024, prompts_per_conc=10, warmups_per_conc=2, range_ratio=0.8
)
WORKLOAD_8K1K = Workload(
    isl=8192, osl=1024, prompts_per_conc=10, warmups_per_conc=2, range_ratio=0.8
)
WORKLOAD_70K300 = Workload(
    isl=70000, osl=300, prompts_per_conc=4, warmups_per_conc=1, range_ratio=1.0
)
WORKLOADS = (WORKLOAD_1K1K, WORKLOAD_8K1K, WORKLOAD_70K300)


class Cell(msgspec.Struct, frozen=True):
    server_args: list[str]
    env: dict[str, str]
    # (workload, concurrency), in the order they run.
    points: list[tuple[Workload, int]]


def run_cells(
    test_case: unittest.TestCase,
    *,
    name: str,
    title: str,
    model: str,
    cells: dict[str, Cell],
    gsm8k_threshold: float,
    gsm8k_chat_template_kwargs: dict,
) -> None:
    """Serve each of the model's ``cells`` in turn, gate it on GSM8K, measure
    its points, and write the model's record and report as ``name``; ``title``
    heads the report. ``gsm8k_chat_template_kwargs`` turns the model's thinking
    off."""
    if SELECTED_CELL:
        test_case.assertIn(SELECTED_CELL, cells, f"not a cell of {name}")
        cells = {SELECTED_CELL: cells[SELECTED_CELL]}
    deadline = time.monotonic() + RUN_BUDGET
    commit, image = _git_commit(Path(__file__).parent), os.environ.get("CI_IMAGE", "")
    versions = {name: _component_version(source) for name, _, source in COMPONENTS}
    records = [
        _new_record(
            title=title,
            model=model,
            cell_name=cell_name,
            cell=cell,
            commit=commit,
            image=image,
            versions=versions,
        )
        for cell_name, cell in cells.items()
    ]

    def save() -> None:
        _save(name=name, records=records)

    save()
    for record, cell in zip(records, cells.values()):
        _run_cell(
            record=record,
            cell=cell,
            model=model,
            gsm8k_threshold=gsm8k_threshold,
            gsm8k_chat_template_kwargs=gsm8k_chat_template_kwargs,
            deadline=deadline,
            save=save,
        )
    failed = [f"{r['cell']}: {r['error']}" for r in records if r["error"]] + [
        f"{r['cell']} {p['isl']}/{p['osl']}@{p['conc']}: {p['error']}"
        for r in records
        if not r["error"]
        for p in r["points"]
        if p["error"]
    ]
    test_case.assertFalse(failed, "Failed:\n" + "\n".join(failed))


def _run_cell(
    record: dict,
    cell: Cell,
    model: str,
    gsm8k_threshold: float,
    gsm8k_chat_template_kwargs: dict,
    deadline: float,
    save: Callable[[], None],
) -> None:
    """Fill ``record`` with the cell's GSM8K gate and points. A failure is
    recorded, not raised, so the next cell still runs."""
    if deadline - time.monotonic() < MIN_STEP_TIME:
        record["error"] = "not run: the time budget ran out"
        save()
        return
    base_url = DEFAULT_URL_FOR_TEST
    server = None
    stage = "server start"
    try:
        # Saved as stopped before each stage: a kill from outside leaves that.
        record["error"] = f"stopped during {stage}"
        save()
        server = popen_launch_server(
            model,
            base_url,
            # Half of what is left: in CI the launcher can start the server
            # twice, offline and then online, each with this timeout.
            timeout=min(SERVER_LAUNCH_TIMEOUT, (deadline - time.monotonic()) / 2),
            # A copy: the launcher appends its own flags to the list.
            other_args=list(cell.server_args),
            env=cell.env,
        )
        stage = "GSM8K"
        record["error"] = f"stopped during {stage}"
        save()
        local_dir = find_local_repo_dir(model)
        record["model_revision"] = Path(local_dir).name if local_dir else None
        record["gsm8k"] = _gsm8k(
            base_url=base_url,
            model=model,
            chat_template_kwargs=gsm8k_chat_template_kwargs,
            threshold=gsm8k_threshold,
        )
        print(f"[fixed-length-bench] GSM8K {record['gsm8k']}", flush=True)
        stage = "points"
        record["error"] = None
        save()
        if record["gsm8k"]["passed"]:
            _run_points(
                record=record,
                cell=cell,
                model=model,
                server=server,
                base_url=base_url,
                tokenizer=local_dir or model,
                deadline=deadline,
                save=save,
            )
        else:
            accuracy = record["gsm8k"]["accuracy"]
            record["error"] = f"GSM8K {accuracy:.3f} < {gsm8k_threshold}"
    except BaseException as e:
        record["error"] = f"{stage}: {type(e).__name__}: {e}"[:300]
        # An interrupt or exit ends the run; anything else only this cell.
        if not isinstance(e, Exception):
            raise
    finally:
        save()
        if server is not None:
            try:
                # SIGTERM first: the next cell needs this server's GPU memory back.
                terminate_and_kill_process_tree(server)
            except Exception as e:
                shutdown = f"shutdown: {type(e).__name__}: {e}"[:300]
                record["error"] = record["error"] or shutdown
                save()


def _run_points(
    record: dict,
    cell: Cell,
    model: str,
    server: subprocess.Popen,
    base_url: str,
    tokenizer: str,
    deadline: float,
    save: Callable[[], None],
) -> None:
    points = record["points"]
    skip = None  # why the remaining points do not run
    for i, (workload, conc) in enumerate(cell.points):
        timeout = min(POINT_TIMEOUT, deadline - time.monotonic())
        if skip is None and timeout < MIN_STEP_TIME:
            skip = "the time budget ran out"
        if skip is not None:
            points[i]["error"] = f"not run: {skip}"
            continue
        points[i]["error"] = "stopped while running"
        save()
        points[i] = _run_point(
            base_url=base_url,
            model=model,
            tokenizer=tokenizer,
            workload=workload,
            conc=conc,
            timeout=timeout,
        )
        save()
        # A hung or dead server would make every later point wait out its
        # timeout too.
        if points[i]["error"] and not _server_healthy(base_url, server):
            print(
                "[fixed-length-bench] server unhealthy; skipping the rest", flush=True
            )
            skip = "server unhealthy after an earlier point"


def _new_record(
    title: str,
    model: str,
    cell_name: str,
    cell: Cell,
    commit: str,
    image: str,
    versions: dict[str, str],
) -> dict:
    return {
        "title": title,
        "cell": cell_name,
        "model": model,
        "model_revision": None,
        "gpus": int(cell.server_args[cell.server_args.index("--tp") + 1]),
        "server_args": cell.server_args,
        "server_env": cell.env,
        "sglang_commit": commit,
        "versions": versions,
        "image": image,
        "error": "not run",
        "gsm8k": None,
        "points": [
            _new_point(workload=workload, conc=conc, error="not run")
            for workload, conc in cell.points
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


def _git_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _component_version(source: str) -> str:
    """Of a git checkout (a path), its commit; of a pip distribution, the
    commit it was installed from, else its version. Empty when unknown."""
    if source.startswith("/"):
        return _git_commit(Path(source))
    # Any failure is "unknown": the report must not stop a benchmark run.
    try:
        dist = importlib.metadata.distribution(source)
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        if "vcs_info" in direct_url:
            return direct_url["vcs_info"]["commit_id"]
        # An editable install: the commit of the checkout it points at.
        if direct_url.get("url", "").startswith("file://"):
            checkout = Path(direct_url["url"].removeprefix("file://"))
            return _git_commit(checkout) or dist.version
        return dist.version
    except Exception:
        return ""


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


def _save(name: str, records: list) -> None:
    """Write the model's record and its report."""
    artifact_dir = Path(
        os.environ.get("CI_ARTIFACT_DIR", "fixed_length_bench_artifacts")
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for suffix, text in (
        (".json", json.dumps(records, indent=1)),
        (".md", render_markdown(records)),
    ):
        path = artifact_dir / f"fixed-length-bench-{name}{suffix}"
        # Replaced in one step: a kill mid-write must not leave half a file.
        partial = path.with_suffix(".partial")
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
