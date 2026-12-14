"""Run local Ascend on-demand vs next-layer pairs. See README.md."""

import argparse
import asyncio
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import aiohttp

from counters import interval, page_state
from stream_client import first_difference, timing, tokenize, workload

ROOT = Path(__file__).resolve().parents[2]
MODES = ("on-demand", "next-layer")
TEMPLATE = "Question: {question}\nAnswer: Let's think step by step."
WARMUP = "Question: What is two plus three?\nAnswer: Let's think step by step."


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def save_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(root, paths):
    entries = {str(f.relative_to(root)): sha(f) for f in sorted(paths) if f.is_file()}
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": entries}


def provenance(args):
    # Hash local model/tokenizer files once, entirely before any server starts.
    model = args.model
    if not (model / "config.json").is_file():
        raise ValueError("--model must point at a local checkpoint with config.json")
    files = [
        p
        for p in model.rglob("*")
        if not any(s.startswith(".") for s in p.relative_to(model).parts)
    ]
    save(args.out / "checkpoint.json", fingerprint(model, files))
    py = ROOT / "python" / "sglang"
    # resolve() 必须与 ROOT 一致：远端部署树在符号链接后，未解析的 __file__ 前缀不同会使
    # relative_to 抛 ValueError（本地无法复现，仅在 symlink 后的运行树上出现）。
    bench = Path(__file__).resolve().parent
    save(
        args.out / "source.json",
        fingerprint(ROOT, [*py.rglob("*.py"), *bench.glob("*.py")]),
    )
    rev = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    versions = {}
    for name in ("aiohttp", "torch", "torch-npu", "transformers", "sglang"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[name] = importlib.metadata.version(name)
    save(
        args.out / "manifest.json",
        {
            "args": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            "argv": sys.argv,
            "python": sys.version,
            "platform": platform.platform(),
            "packages": versions,
            "git_commit": rev.stdout.strip() if rev.returncode == 0 else None,
            "dataset_sha256": sha(args.dataset),
            "template": TEMPLATE,
            "warmup": WARMUP,
            "sampling": sampling_params(args),
            "python_executable": sys.executable,
        },
    )


def read_dataset(args):
    rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
    ]
    rows = rows[: args.limit]
    if len(rows) != args.limit or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("missing or duplicate questions")
    if any(
        type(r["id"]) is not int
        or not isinstance(r["question"], str)
        or not r["question"].strip()
        for r in rows
    ):
        raise ValueError("expected integer id and nonempty question string")
    return [
        {"id": r["id"], "prompt": TEMPLATE.format(question=r["question"])} for r in rows
    ]


def sampling_params(args):
    return {
        "temperature": 0,
        "top_k": 1,
        "max_new_tokens": args.max_new_tokens,
        "sampling_seed": args.seed,
        "stream_interval": 1,
        "no_stop_trim": True,
    }


def expected_args(args, mode):
    return {
        "model_path": str(args.model),
        "device": "npu",
        "dtype": "bfloat16",
        "tp_size": 1,
        "moe_runner_backend": "auto",
        "moe_a2a_backend": "none",
        "attention_backend": "ascend",
        **{
            key: getattr(args, key)
            for key in ("max_total_tokens", "max_running_requests")
            if getattr(args, key, None) is not None
        },
        "enable_paged_experts": True,
        "paged_experts_num_resident": args.resident,
        "paged_experts_staging_slots": args.staging,
        "paged_experts_prefetch_mode": mode,
        "disable_decode_cuda_graph": True,
        "disable_prefill_cuda_graph": True,
        "skip_server_warmup": True,
        "random_seed": args.seed,
        "stream_interval": 1,
    }


def server_command(args, mode):
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    for k, v in expected_args(args, mode).items():
        cmd.append("--" + k.replace("_", "-"))
        if v is not True:
            cmd.append(str(v))
    return cmd


def check_config(info, args, mode):
    for k, want in {
        **expected_args(args, mode),
        "incremental_streaming_output": False,
        "paged_experts_enable_disk": False,
    }.items():
        if info.get(k) != want:
            raise ValueError(
                f"/server_info {k}: expected {want!r}, got {info.get(k)!r}"
            )
    for phase in ("decode", "prefill"):
        if info["cuda_graph_config"][phase]["backend"] != "disabled":
            raise ValueError(f"{phase} graph is enabled")


def server_env(folder):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join(
            filter(None, [str(ROOT / "python"), env.get("PYTHONPATH")])
        ),
        SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="1",
        HF_HUB_OFFLINE="1",
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="0",
        PYTHONHASHSEED="0",
        SGLANG_TORCH_PROFILER_DIR=str(folder / "traces"),
        SGLANG_PROFILE_V2="0",
    )
    return env


async def endpoint(session, method, path, **kwargs):
    async with session.request(method, path, **kwargs) as resp:
        text = await resp.text()
        auth = session.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[7:]:
            text = text.replace(auth[7:], "<redacted>")
        if resp.status != 200:
            raise RuntimeError(f"{method} {path} HTTP {resp.status}: {text}")
        return text


@contextlib.contextmanager
def server_log(path, key):
    with path.open("wb") as log:
        if key is None:
            yield log
            return
        # Some installed server versions echo environment values at startup.
        # Keep the unfiltered bytes in a pipe, including across partial writes.
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as source:

            def redact():
                for line in source:
                    log.write(line.replace(key.encode(), b"<redacted>"))
                    log.flush()

            reader = threading.Thread(target=redact)
            reader.start()
            try:
                with os.fdopen(write_fd, "wb") as output:
                    yield output
            finally:
                reader.join()


@contextlib.asynccontextmanager
async def running_server(args, mode, folder):
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind(("127.0.0.1", args.port))
    cmd = server_command(args, mode)
    env = server_env(folder)
    headers = {}
    if args.profile:
        # Local per-arm key for the loopback server's protected profiler endpoints.
        env["SGLANG_ADMIN_API_KEY"] = secrets.token_urlsafe(32)
        headers = {"Authorization": "Bearer " + env["SGLANG_ADMIN_API_KEY"]}
        # Label copy submissions and compute-stream waits for trace attribution.
        env["SGLANG_PAGED_EXPERTS_PROFILE_MARKERS"] = "1"
    # Only explicitly relevant variables. Do not archive credentials.
    env_keys = (
        "PYTHONPATH",
        "PYTHONHASHSEED",
        "HF_HUB_OFFLINE",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_VISIBLE_DEVICES",
        "ASCEND_HOME_PATH",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
        "SGLANG_TORCH_PROFILER_DIR",
        "SGLANG_PROFILE_V2",
        "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
        "SGLANG_PAGED_EXPERTS_PROFILE_MARKERS",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION",
    )
    save(
        folder / "launch.json",
        {"argv": cmd, "cwd": str(ROOT), "env": {k: env.get(k) for k in env_keys}},
    )
    with server_log(folder / "server.log", env.get("SGLANG_ADMIN_API_KEY")) as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            async with aiohttp.ClientSession(
                f"http://127.0.0.1:{args.port}",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=args.timeout),
            ) as session:
                deadline = time.monotonic() + args.startup_timeout
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            f"server exited with {proc.returncode}; see {folder / 'server.log'}"
                        )
                    try:
                        await endpoint(
                            session,
                            "GET",
                            "/health",
                            timeout=aiohttp.ClientTimeout(total=3),
                        )
                    except (aiohttp.ClientError, TimeoutError, RuntimeError):
                        await asyncio.sleep(0.5)
                    else:
                        break
                else:
                    raise TimeoutError("server startup exceeded timeout")
                yield session, proc.pid
        finally:
            # Terminate only the process group created for this arm, including
            # workers left behind by a crashed launcher. Never attach to a server.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                pass
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)


async def trace_artifacts(folder, timeout):
    directory = folder / "traces"
    deadline = time.monotonic() + timeout
    while True:
        statuses = [
            json.loads(p.read_text()) for p in directory.rglob("sglang_analysis.json")
        ]
        if any(s["state"] == "failed" for s in statuses):
            raise RuntimeError(f"NPU trace analysis failed: {statuses}")
        traces = [
            p
            for p in directory.rglob("ASCEND_PROFILER_OUTPUT/trace_view.json")
            if p.is_file() and p.stat().st_size
        ]
        if traces and all(s["state"] == "succeeded" for s in statuses):
            return {str(p.relative_to(folder)): p.stat().st_size for p in traces}
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"No completed trace_view.json under {directory}; inspect parser logs"
            )
        await asyncio.sleep(1)


async def snapshot(session, folder, name):
    data = json.loads(await endpoint(session, "GET", "/server_info"))
    save(folder / f"server-{name}.json", data)
    return data


async def run_arm(args, prompts, canonical, mode, concurrency, folder):
    folder.mkdir()
    sample = sampling_params(args)
    is_profile = args.profile
    async with running_server(args, mode, folder) as (session, pid):
        initial = await snapshot(session, folder, "ready")
        check_config(initial, args, mode)
        worker = page_state(initial)["worker"]["pid"]
        if os.getpgid(worker) != pid:
            raise RuntimeError(
                f"worker {worker} does not belong to server process group {pid}"
            )
        all_prompts = [
            {**p, "input_ids": await tokenize(session, p["prompt"])}
            for p in [*prompts, {"id": "warmup", "prompt": WARMUP}]
        ]
        save_rows(folder / "inputs.jsonl", all_prompts)
        if canonical and canonical != all_prompts:
            raise ValueError(
                "/tokenize differs from canonical inputs; compare inputs.jsonl"
            )
        if not canonical:
            canonical.extend(all_prompts)
            save_rows(args.out / "canonical-inputs.jsonl", canonical)
        warm = await workload(
            session, [canonical[-1]] * concurrency, sample, concurrency
        )
        save_rows(folder / "warmup.jsonl", warm)
        timing(warm)
        before = await snapshot(session, folder, "before")
        if is_profile:
            (folder / "profile-start.txt").write_text(
                await endpoint(
                    session,
                    "POST",
                    "/start_profile",
                    json={
                        "output_dir": str(folder / "traces"),
                        "activities": ["CPU", "GPU"],
                        "with_stack": True,
                    },
                )
            )
        rows = []
        try:
            rows = await workload(session, canonical[:-1], sample, concurrency)
            after = await snapshot(session, folder, "after")
        finally:
            save_rows(folder / "requests.jsonl", rows)
            if is_profile:
                (folder / "profile-stop.txt").write_text(
                    await endpoint(session, "POST", "/stop_profile")
                )
        failures = [(r["id"], r["error"]) for r in rows if "error" in r]
        if failures:
            raise RuntimeError(f"generation failure(s): {failures}")
        data = interval(before, after, mode)
        if is_profile:
            data["trace_files_bytes"] = await trace_artifacts(folder, args.timeout)
        else:
            data.update(timing(rows))
            checks = {
                "requested_pages_observed": data["total_delta"]["requested_pages"] > 0,
                "paging_observed": data["total_delta"]["demand_h2d_bytes"] > 0
                or data["total_delta"]["d2d_bytes"] > 0,
                "prefetch_observed_when_enabled": mode != "next-layer"
                or data["total_delta"]["prefetch_h2d_bytes"] > 0,
                "zero_worker_storage_reads_and_major_faults": all(
                    v == 0 for v in data["worker_io_delta"].values()
                ),
                "worker_memory_peaks_available": all(
                    v is not None for v in data["worker_lifetime_peaks"].values()
                ),
            }
            data["checks"] = checks
        save(folder / "metrics.json", data)
        slim = [
            {k: row[k] for k in ("id", "input_ids", "output_ids", "finish_reason")}
            for row in rows
        ]
        return data, slim


def series(values):
    if not values or any(v is None for v in values):
        return {"values": values}
    return {
        "values": values,
        "median": statistics.median(values),
        "range": [min(values), max(values)],
        "sample_stdev": statistics.stdev(values) if len(values) > 1 else None,
    }


def summarize(runs, concurrencies):
    groups = {}
    for c in concurrencies:
        for mode in MODES:
            by_round = [
                r
                for r in runs
                if r["concurrency"] == c and r["mode"] == mode and not r["profile"]
            ]
            if by_round:
                groups[f"c{c}-{mode}"] = {
                    k: series([r["metrics"][k] for r in by_round])
                    for k in ("tokens_per_s", "itl_p50_ms", "itl_p95_ms")
                }
    return groups


async def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        prompts = read_dataset(args)
        provenance(args)
        canonical, results = [], []
        budgets = None
        references = {}
        differences = []
        for rd in range(1, args.rounds + 1):
            for c in args.concurrency:
                for mode in MODES if rd % 2 else reversed(MODES):
                    tag = f"r{rd:02d}-c{c}-{mode}"
                    folder = args.out / tag
                    print(f"Starting {tag}", flush=True)
                    try:
                        data, rows = await run_arm(
                            args, prompts, canonical, mode, c, folder
                        )
                    except Exception:
                        # Isolate a failed arm (e.g. profiler export OOM after the
                        # parsed CSVs are already on disk) so later arms still run.
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / "failure.txt").write_text(traceback.format_exc())
                        print(f"ARM FAILED {tag}", flush=True)
                        continue
                    if budgets is None:
                        budgets = data["budget_bytes_by_layer"]
                    if budgets != data["budget_bytes_by_layer"]:
                        raise ValueError(f"per-layer budgets differ: {tag}")
                    # Compare each pair directly, and repeatability within c.
                    for key in (("pair", rd, c), ("repeat", c, mode)):
                        if key not in references:
                            references[key] = tag, rows
                        else:
                            prev, ref = references[key]
                            diff = first_difference(ref, rows)
                            if diff:
                                differences.append(
                                    {"left_arm": prev, "right_arm": tag, **diff}
                                )
                                save(args.out / "divergences.json", differences)
                    results.append(
                        {
                            "round": rd,
                            "concurrency": c,
                            "mode": mode,
                            "profile": args.profile,
                            "metrics": data,
                        }
                    )
                    save(
                        args.out / "summary.json",
                        {
                            "runs": results,
                            "variability": summarize(results, args.concurrency),
                            "first_divergence": next(iter(differences), None),
                            "complete": False,
                        },
                    )
        failed_checks = [
            {
                "round": r["round"],
                "concurrency": r["concurrency"],
                "mode": r["mode"],
                "check": key,
            }
            for r in results
            if not r["profile"]
            for key, passed in r["metrics"]["checks"].items()
            if not passed
        ]
        save(
            args.out / "summary.json",
            {
                "runs": results,
                "variability": summarize(results, args.concurrency),
                "first_divergence": next(iter(differences), None),
                "timing_checks_passed": (
                    None if args.profile else not (failed_checks or differences)
                ),
                "timing_check_failures": failed_checks,
                "complete": True,
            },
        )
        if differences:
            raise ValueError(
                "token/finish divergence; see divergences.json and paired request files"
            )
    except BaseException:
        (args.out / "failure.txt").write_text(traceback.format_exc())
        raise


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new results directory")
    p.add_argument("--resident", type=positive, default=32)
    p.add_argument("--staging", type=positive, default=2)
    p.add_argument("--rounds", type=positive, default=3)
    p.add_argument("--concurrency", type=positive, nargs="+", default=[1, 4])
    p.add_argument("--limit", type=positive, default=100)
    p.add_argument("--max-new-tokens", type=positive, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--max-total-tokens", type=positive, help="KV pool token limit per server"
    )
    p.add_argument(
        "--max-running-requests", type=positive, help="server request capacity"
    )
    p.add_argument("--port", type=positive, default=31000)
    p.add_argument("--startup-timeout", type=positive, default=1800)
    p.add_argument(
        "--timeout", type=positive, default=600, help="per-request timeout in seconds"
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="capture profiles instead of formal timings",
    )
    args = p.parse_args()
    args.model, args.dataset, args.out = (
        v.expanduser().resolve() for v in (args.model, args.dataset, args.out)
    )
    if len(set(args.concurrency)) != len(args.concurrency):
        p.error("duplicate concurrency values")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
