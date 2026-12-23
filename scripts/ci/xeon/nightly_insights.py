#!/usr/bin/env python3
"""Report-only analysis for the Xeon nightly.

Subcommands:

  trend            Compare this run's performance with the median of recent
                   nightly runs on the SAME runner (machine), using the
                   uploaded xeon-nightly-* artifacts. ITL increases above the
                   notice / warning percentages are flagged; FTL and output
                   throughput are shown for context only.

  monitor-summary  Summarise host_monitor.sh telemetry for every model test
                   and every benchmark window found in the model batch logs.

Neither subcommand changes the job result: they always exit 0 and print
GitHub ::notice/::warning annotations instead. Standard library only.
"""

import argparse
import csv
import io
import json
import os
import re
import statistics
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

API = "https://api.github.com"
# (kind, model, config)
MetricKey = Tuple[str, str, str]


# --------------------------------------------------------------------------
# Metric extraction (shared by the current run and downloaded artifacts)
# --------------------------------------------------------------------------
def _stamp(name: str) -> int:
    m = re.search(r"_(\d+)\.json$", name)
    return int(m.group(1)) if m else 0


def extract_metrics(files: Dict[str, bytes]) -> Dict[MetricKey, dict]:
    """files: relative path -> content, relative to the report directory."""
    out: Dict[MetricKey, Tuple[int, dict]] = {}

    def keep(key, stamp, value):
        if key not in out or stamp >= out[key][0]:
            out[key] = (stamp, value)

    for path, data in files.items():
        base = os.path.basename(path)
        try:
            if path.startswith("performance/") and base.startswith("results_"):
                rows = json.loads(data)
                rows = [r for r in rows if r.get("output_throughput")]
                if not rows:
                    continue
                r = max(rows, key=lambda r: r.get("batch_size", 0))
                bs = r["batch_size"]
                key = (
                    "one-batch",
                    r["model_path"],
                    f"bs{bs} {r.get('input_len')}/{r.get('output_len')}",
                )
                keep(
                    key,
                    _stamp(base),
                    {
                        # Same derivation as the performance gate.
                        "itl_ms": 1000.0 * bs / r["output_throughput"],
                        "ftl_s": r.get("last_ttft"),
                        "output_tps": r["output_throughput"],
                    },
                )
            elif path.startswith("serving/") and base.startswith("result_"):
                r = json.loads(data)
                if not r.get("passed") or not r.get("mean_itl_ms"):
                    continue
                key = ("serving", r["model_path"], r["config"])
                ttft = r.get("mean_ttft_ms")
                keep(
                    key,
                    _stamp(base),
                    {
                        "itl_ms": r["mean_itl_ms"],
                        "ftl_s": ttft / 1000.0 if ttft is not None else None,
                        "output_tps": r.get("output_throughput"),
                    },
                )
        except (ValueError, KeyError, TypeError) as e:
            print(f"skip unreadable metric file {path}: {e}", file=sys.stderr)
    return {k: v for k, (_, v) in out.items()}


def read_report_dir(report_dir: str) -> Dict[str, bytes]:
    files = {}
    for sub in ("performance", "serving"):
        d = os.path.join(report_dir, sub)
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if name.endswith(".json"):
                with open(os.path.join(d, name), "rb") as f:
                    files[f"{sub}/{name}"] = f.read()
    return files


# --------------------------------------------------------------------------
# GitHub API
# --------------------------------------------------------------------------
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class GitHub:
    def __init__(self, repo: str, token: str):
        self.repo = repo
        self.token = token
        self.no_redirect = urllib.request.build_opener(_NoRedirect)

    def _req(self, url: str, auth: bool = True):
        headers = {"Accept": "application/vnd.github+json"}
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return urllib.request.Request(url, headers=headers)

    def get_json(self, path: str):
        with urllib.request.urlopen(self._req(f"{API}/{path}"), timeout=60) as r:
            return json.load(r)

    def download(self, url: str) -> bytes:
        # Artifact downloads redirect to pre-signed storage URLs; do not send
        # the token there.
        try:
            with self.no_redirect.open(self._req(url), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                raise
            location = e.headers["Location"]
        with urllib.request.urlopen(self._req(location, auth=False), timeout=300) as r:
            return r.read()


def runner_label(job_name: str) -> Optional[str]:
    m = re.search(r"\((gnr\d+)", job_name)
    return m.group(1) if m else None


def collect_history(gh: GitHub, workflow: str, current_run: int, max_runs: int):
    """Return [(run, runner_name, metrics)] for recent completed main runs."""
    runs = gh.get_json(
        f"repos/{gh.repo}/actions/workflows/{workflow}/runs"
        f"?branch=main&status=completed&per_page={max_runs + 1}"
    )["workflow_runs"]
    history = []
    for run in runs:
        if run["id"] == current_run:
            continue
        if len({h[0]["id"] for h in history}) >= max_runs:
            break
        try:
            jobs = gh.get_json(
                f"repos/{gh.repo}/actions/runs/{run['id']}/jobs?per_page=50"
            )["jobs"]
            label_runner = {
                runner_label(j["name"]): j.get("runner_name")
                for j in jobs
                if runner_label(j["name"]) and j.get("runner_name")
            }
            arts = gh.get_json(
                f"repos/{gh.repo}/actions/runs/{run['id']}/artifacts?per_page=50"
            )["artifacts"]
            for art in arts:
                label = art["name"].replace("xeon-nightly-", "")
                if art.get("expired") or label not in label_runner:
                    continue
                blob = gh.download(art["archive_download_url"])
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    files = {
                        n: z.read(n)
                        for n in z.namelist()
                        if n.endswith(".json")
                        and (n.startswith("performance/") or n.startswith("serving/"))
                    }
                metrics = extract_metrics(files)
                if metrics:
                    history.append((run, label_runner[label], metrics))
        except Exception as e:  # keep going with whatever history is available
            print(f"::notice::Skipped history run {run['id']}: {e}")
    return history


# --------------------------------------------------------------------------
# trend
# --------------------------------------------------------------------------
def _pct(now, ref):
    if now is None or ref in (None, 0):
        return None
    return 100.0 * (now - ref) / ref


def _fmt(v, d=2, signed=False):
    if v is None:
        return "-"
    return f"{v:+.{d}f}" if signed else f"{v:.{d}f}"


def cmd_trend(args) -> None:
    current = extract_metrics(read_report_dir(args.report_dir))
    os.makedirs(args.report_dir, exist_ok=True)
    md_path = os.path.join(args.report_dir, "trend.md")
    if not current:
        with open(md_path, "w") as f:
            f.write("### Performance trend\n\nNo performance results in this run.\n")
        return

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN", "")
    history = []
    error = None
    try:
        history = collect_history(
            GitHub(args.repo, token), args.workflow, args.run_id, args.max_runs
        )
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"::warning title=Xeon nightly trend::History unavailable: {error}")

    rows = []
    for key in sorted(current):
        now = current[key]
        same = [m[key] for _, r, m in history if r == args.runner and key in m]
        other = [m[key] for _, r, m in history if r != args.runner and key in m]
        same = same[: args.window]
        row = {
            "kind": key[0],
            "model": key[1],
            "config": key[2],
            "now": now,
            "same_runner_n": len(same),
            "other_runner_n": len(other),
        }
        for metric in ("itl_ms", "ftl_s", "output_tps"):
            vals = [h[metric] for h in same if h.get(metric) is not None]
            ref = statistics.median(vals) if len(vals) >= args.min_samples else None
            row[f"{metric}_median"] = ref
            row[f"{metric}_delta_pct"] = _pct(now.get(metric), ref)
            ovals = [h[metric] for h in other if h.get(metric) is not None]
            row[f"{metric}_other_median"] = statistics.median(ovals) if ovals else None
        d = row["itl_ms_delta_pct"]
        if d is None:
            row["status"] = "history"
        elif d >= args.warn_pct:
            row["status"] = "warn"
        elif d >= args.notice_pct:
            row["status"] = "notice"
        else:
            row["status"] = "ok"
        rows.append(row)

    icon = {"warn": "🔴", "notice": "🟡", "ok": "✅", "history": "⚪"}
    lines = [
        "### Performance trend (same machine, report-only)",
        "",
        f"Runner `{args.runner}`; reference = median of up to {args.window} recent "
        f"main nightly runs on this runner (needs ≥{args.min_samples}). "
        f"ITL ≥ +{args.notice_pct:g}% 🟡, ≥ +{args.warn_pct:g}% 🔴. "
        "FTL and throughput are context only. Thresholds are unchanged; "
        "this table never fails the job.",
        "",
        "| | model | config | ITL ms | ref ITL (n) | ΔITL % | FTL s | ref FTL | ΔFTL % "
        "| out tok/s | Δtok/s % | other-machine ITL |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(
        rows,
        key=lambda r: (
            r["status"] != "warn",
            r["status"] != "notice",
            r["kind"],
            r["model"],
        ),
    ):
        n = r["now"]
        lines.append(
            f"| {icon[r['status']]} | {r['model']} | {r['kind']} {r['config']} | "
            f"{_fmt(n.get('itl_ms'))} | {_fmt(r['itl_ms_median'])} ({r['same_runner_n']}) | "
            f"{_fmt(r['itl_ms_delta_pct'], 1, True)} | {_fmt(n.get('ftl_s'))} | "
            f"{_fmt(r['ftl_s_median'])} | {_fmt(r['ftl_s_delta_pct'], 1, True)} | "
            f"{_fmt(n.get('output_tps'), 1)} | {_fmt(r['output_tps_delta_pct'], 1, True)} | "
            f"{_fmt(r['itl_ms_other_median'])} ({r['other_runner_n']}) |"
        )
    if error:
        lines += ["", f"History could not be loaded: `{error}`"]
    elif not history:
        lines += ["", "No earlier nightly artifacts were found."]
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.report_dir, "trend.json"), "w") as f:
        json.dump(
            {
                "runner": args.runner,
                "history_runs": [
                    {"run_id": run["id"], "sha": run["head_sha"], "runner": rn}
                    for run, rn, _ in history
                ],
                "rows": rows,
            },
            f,
            indent=2,
        )
    for r in rows:
        if r["status"] in ("warn", "notice"):
            level = "warning" if r["status"] == "warn" else "notice"
            print(
                f"::{level} title=Xeon nightly ITL trend::{r['model']} "
                f"({r['kind']} {r['config']}) ITL {r['now']['itl_ms']:.2f} ms is "
                f"{r['itl_ms_delta_pct']:+.1f}% vs median {r['itl_ms_median']:.2f} ms "
                f"of {r['same_runner_n']} recent runs on {args.runner}"
            )
    print("\n".join(lines))


# --------------------------------------------------------------------------
# monitor-summary
# --------------------------------------------------------------------------
TS_RE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
TEST_RE = re.compile(r"python3 /sglang-checkout/test/registered/cpu/(test_\w+)\.py")
BENCH_RE = re.compile(
    r"Running command: .*sglang\.benchmark\.(server_batch|server_traffic)\b.*--model[= ](\S+)"
)
BENCH_END_RE = re.compile(r"[✓✗] FTL|Serving Benchmark Result|Running command:")

COUNTERS = [
    ("numa_miss", "NUMA miss"),
    ("numa_foreign", "NUMA foreign"),
    ("pgscan_direct", "direct scan"),
    ("allocstall_normal", "alloc stall"),
    ("compact_stall", "compact stall"),
    ("pgmajfault", "major faults"),
    ("thp_fault_fallback", "THP fallback"),
    ("core_throttle", "core throttle"),
    ("pkg_throttle", "pkg throttle"),
]


def _epoch(ts: str) -> float:
    return (
        datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def parse_windows(log_paths: List[str]):
    """Return [(label, kind, start_epoch, end_epoch)] from model batch logs."""
    windows = []
    for path in log_paths:
        if not os.path.exists(path):
            continue
        test = None
        test_start = test_last = None
        bench = None  # [label, start, last]
        request_start = latency = accuracy = None
        with open(path, errors="ignore") as f:
            for line in f:
                m = TEST_RE.search(line)
                if (
                    m
                    and "test/registered/cpu/" in line
                    and line.lstrip().startswith("python3")
                ):
                    if bench and bench[1]:
                        windows.append((bench[0], "benchmark", bench[1], bench[2]))
                    if test and test_start:
                        windows.append((test, "test", test_start, test_last))
                    test, test_start, test_last = m.group(1), None, None
                    bench = None
                    accuracy = None
                    continue
                ends_bench = BENCH_END_RE.search(line) or any(
                    marker in line
                    for marker in (
                        "serving benchmark failed:",
                        "Error running benchmark for ",
                    )
                )
                if bench and ends_bench and bench[1]:
                    windows.append((bench[0], "benchmark", bench[1], bench[2]))
                    bench = None
                m = BENCH_RE.search(line)
                if m:
                    bench = [f"{test} · {m.group(1)} · {m.group(2)}", None, None]
                    request_start = latency = None
                    continue
                if line.startswith("Running ACCURACY test for "):
                    accuracy = [line.split()[-1], None, None]
                if accuracy and re.search(r"[✓✗] Accuracy", line):
                    if accuracy[1] and accuracy[2] > accuracy[1]:
                        windows.append(
                            (accuracy[0], "accuracy", accuracy[1], accuracy[2])
                        )
                    accuracy = None
                if bench and request_start:
                    if line.startswith("[METRIC] bench_latency="):
                        latency = _num(line.split()[1].split("=")[1])
                    if latency and line.startswith("[METRIC] bench_last_ttft="):
                        ttft = _num(line.split()[1].split("=")[1])
                        if ttft and 0 < ttft < latency:
                            model = bench[0].split(" · ")[-1]
                            boundary = request_start + ttft
                            windows.append((model, "prefill", request_start, boundary))
                            windows.append(
                                (model, "decode", boundary, request_start + latency)
                            )
                m = TS_RE.search(line)
                if m:
                    t = _epoch(m.group(1))
                    if accuracy:
                        accuracy[1] = accuracy[1] or t
                        accuracy[2] = t
                    if test:
                        test_start = test_start or t
                        test_last = t
                    if bench:
                        bench[1] = bench[1] or t
                        bench[2] = t
                        # server_batch logs warmup first; only the last request is timed.
                        if (
                            "server_batch" in bench[0]
                            and '"POST /generate HTTP/' in line
                        ):
                            request_start = t
        if bench and bench[1]:
            windows.append((bench[0], "benchmark", bench[1], bench[2]))
        if test and test_start:
            windows.append((test, "test", test_start, test_last))
    return windows


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def perf_intervals(path):
    """perf -x ';' -I emits interval counts but cumulative elapsed seconds."""
    origin = elapsed = previous = None
    with open(path, errors="replace") as stream:
        for line in stream:
            if line.startswith("# epoch="):
                origin = _num(line.partition("=")[2])
                elapsed = 0.0
                continue
            fields = line.strip().split(";")
            if origin is None or len(fields) < 6:
                continue
            stamp, socket, _, count, unit, event = (v.strip() for v in fields[:6])
            stamp, count = _num(stamp), _num(count)
            if not stamp or not re.fullmatch(r"S\d+", socket):
                continue
            if stamp != elapsed:
                previous, elapsed = elapsed, stamp
            if count is None or unit or elapsed <= previous:
                continue
            yield (
                origin + (previous + elapsed) / 2,
                socket,
                elapsed - previous,
                event,
                count,
            )


def socket_stats(counts, seconds):
    def ratio(num, denom, scale):
        if not counts.get(denom) or seconds[num] != seconds[denom]:
            return None
        return scale * counts[num] / counts[denom]

    def bandwidth(mask):
        keys = [f"uncore_imc/event={event},umask={mask}/" for event in ("0x05", "0x06")]
        if not seconds[keys[0]] or seconds[keys[0]] != seconds[keys[1]]:
            return None
        # Raw GNR CAS counters, not perf's pre-scaled MiB aliases.
        return sum(counts[k] / seconds[k] for k in keys) * 64 / 1024**3

    read, write = bandwidth("0xcf"), bandwidth("0xf0")
    local = "ocr.demand_data_rd.local_dram"
    return {
        "read_gib_s": read,
        "write_gib_s": write,
        "total_gib_s": read + write if read is not None and write is not None else None,
        "ipc": ratio("instructions", "cycles", 1),
        "cache_miss_pct": ratio("cache-misses", "cache-references", 100),
        "mpki": ratio("cache-misses", "instructions", 1000),
        "local_dram_reads_s": counts[local] / seconds[local]
        if seconds.get(local)
        else None,
        "seconds": dict(seconds),
    }


def perf_report(mon, windows):
    path = os.path.join(mon, "perf-stat.csv")
    if not os.path.isfile(path):
        return []
    rows = []
    for label, kind, start, end in windows:
        if kind == "test" or end <= start:
            continue
        rows.append(dict(label=label, kind=kind, start=start, end=end, sockets={}))
    totals = defaultdict(lambda: (Counter(), Counter()))
    for mid, socket, duration, event, count in perf_intervals(path):
        for index, row in enumerate(rows):
            if row["start"] <= mid < row["end"]:
                counts, seconds = totals[index, socket]
                counts[event] += count
                seconds[event] += duration
    for (index, socket), (counts, seconds) in sorted(totals.items()):
        rows[index]["sockets"][socket] = socket_stats(counts, seconds)
    with open(os.path.join(mon, "perf.json"), "w") as f:
        json.dump(rows, f, indent=2)
    lines = [
        "",
        "### Xeon socket counters (report-only)",
        "",
        "Host-wide, 1 s intervals assigned by midpoint. Estimated prefill ends at "
        "last TTFT; short windows may have no sample. Per-PID resident MiB (including "
        "shared mappings) in host-monitor/numa.csv.",
        "",
        "| Model | Phase | UTC | Socket | Read / Write / Total GiB/s | IPC | Cache miss % | MPKI | Local DRAM reads/s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    if not totals:
        print("::warning::No usable perf intervals; see host-monitor/perf-stat.csv")
        return lines[:4] + ["", "No usable perf samples."]
    for row in sorted(rows, key=lambda r: r["start"]):
        label = row["label"].split(" · ")[-1]
        start = datetime.fromtimestamp(row["start"], timezone.utc).strftime("%H:%M:%S")
        for socket, st in row["sockets"].items():
            bw = " / ".join(_fmt(st[f"{k}_gib_s"]) for k in ("read", "write", "total"))
            lines.append(
                f"| {label} | {row['kind']} | {start} | {socket} | {bw} | "
                f"{_fmt(st['ipc'])} | {_fmt(st['cache_miss_pct'])} | {_fmt(st['mpki'])} | "
                f"{_fmt(st['local_dram_reads_s'], 0)} |"
            )
    return lines


def window_stats(samples, tops, t0, t1, busy_threshold):
    ws = [s for s in samples if t0 <= s["epoch"] <= t1]
    if not ws:
        return None
    busy = [s for s in ws if (_num(s.get("busy_pct_all")) or 0) >= busy_threshold]
    mhz = [_num(s["eff_mhz_all"]) for s in busy if _num(s.get("eff_mhz_all"))]
    nodes = sorted(
        {k[len("eff_mhz_n") :] for k in ws[0] if k.startswith("eff_mhz_n")}, key=int
    )
    node_mhz = []
    for n in nodes:
        v = [
            _num(s[f"eff_mhz_n{n}"])
            for s in ws
            if (_num(s.get(f"busy_pct_n{n}")) or 0) >= busy_threshold
            and _num(s.get(f"eff_mhz_n{n}"))
        ]
        node_mhz.append(min(v) if v else None)
    # Counter deltas use the samples just around the window.
    before = [s for s in samples if s["epoch"] <= t0]
    first = before[-1] if before else ws[0]
    deltas = {}
    for key, _ in COUNTERS:
        a, b = _num(first.get(key)), _num(ws[-1].get(key))
        deltas[key] = (b - a) if a is not None and b is not None else None
    memfree = [
        min(
            _num(s[k])
            for k in s
            if k.startswith("memfree_mb_n") and _num(s[k]) is not None
        )
        for s in ws
        if any(k.startswith("memfree_mb_n") and _num(s[k]) is not None for k in s)
    ]
    psi_mem = [
        _num(s.get("psi_mem_some10"))
        for s in ws
        if _num(s.get("psi_mem_some10")) is not None
    ]
    foreign: Dict[str, float] = {}
    for t in tops:
        if t0 <= t["epoch"] <= t1 and t["in_container"] == "0":
            cpu = _num(t["cpu_pct"]) or 0
            name = f"{t['command']}({t['user']})"
            foreign[name] = max(foreign.get(name, 0), cpu)
    return {
        "samples": len(ws),
        "busy_samples": len(busy),
        "mean_busy_mhz": statistics.mean(mhz) if mhz else None,
        "min_busy_mhz": min(mhz) if mhz else None,
        "min_node_mhz": node_mhz,
        "deltas": deltas,
        "min_memfree_mb": min(memfree) if memfree else None,
        "max_psi_mem_some10": max(psi_mem) if psi_mem else None,
        "foreign_top": sorted(foreign.items(), key=lambda x: -x[1])[:3],
    }


def cmd_monitor_summary(args) -> None:
    mon = args.monitor_dir
    out_md = os.path.join(mon, "summary.md")
    samples_path = os.path.join(mon, "samples.csv")
    if not os.path.exists(samples_path):
        os.makedirs(mon, exist_ok=True)
        with open(out_md, "w") as f:
            f.write("### Host telemetry\n\nNo host telemetry was recorded.\n")
        return
    with open(samples_path) as f:
        samples = [dict(r, epoch=float(r["epoch"])) for r in csv.DictReader(f)]
    tops = []
    top_path = os.path.join(mon, "top.csv")
    if os.path.exists(top_path):
        with open(top_path) as f:
            tops = [dict(r, epoch=float(r["epoch"])) for r in csv.DictReader(f)]

    windows = parse_windows(args.logs)
    results = []
    for label, kind, t0, t1 in windows:
        st = window_stats(samples, tops, t0, t1, args.busy_threshold)
        if st:
            results.append({"label": label, "kind": kind, "start": t0, "end": t1, **st})
    # Each test row first, followed by its benchmark windows.
    results.sort(key=lambda r: (r["start"], r["kind"] != "test"))

    def fmt_time(t):
        return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M")

    lines = [
        "### Host telemetry (report-only)",
        "",
        f"{len(samples)} samples. MHz = busy-weighted effective frequency over samples "
        f"with ≥{args.busy_threshold:g}% CPU busy; counters are deltas over the window; "
        "foreign = top processes outside the test container.",
        "",
        "| window | UTC | mean / min MHz | min node MHz | direct scan | alloc stall "
        "| compact stall | major faults | THP fallback | NUMA miss/foreign | throttle core/pkg | min free MB (node) "
        "| PSI mem | foreign top CPU % |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def d(v):
        return "-" if v is None else f"{int(v):,}"

    for r in results:
        dl = r["deltas"]
        node = [m for m in r["min_node_mhz"] if m]
        foreign = ", ".join(f"{n} {c:.0f}" for n, c in r["foreign_top"]) or "-"
        label = r["label"]
        if r["kind"] == "test":
            label = f"**{label}**"
        elif r["kind"] != "benchmark":
            label = f"{label} · {r['kind']}"
        lines.append(
            f"| {label} | {fmt_time(r['start'])}–{fmt_time(r['end'])} | "
            f"{_fmt(r['mean_busy_mhz'], 0)} / {_fmt(r['min_busy_mhz'], 0)} | "
            f"{_fmt(min(node), 0) if node else '-'} | {d(dl['pgscan_direct'])} | "
            f"{d(dl['allocstall_normal'])} | {d(dl['compact_stall'])} | "
            f"{d(dl['pgmajfault'])} | {d(dl['thp_fault_fallback'])} | "
            f"{d(dl['numa_miss'])}/{d(dl['numa_foreign'])} | "
            f"{d(dl['core_throttle'])}/{d(dl['pkg_throttle'])} | "
            f"{d(r['min_memfree_mb'])} | {_fmt(r['max_psi_mem_some10'])} | {foreign} |"
        )
    if not results:
        lines += ["", "No test windows matched the telemetry time range."]
    try:
        lines.extend(perf_report(mon, windows))
    except OSError as exc:
        print(f"::warning::Could not process perf telemetry: {exc}")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(mon, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n".join(lines))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("trend")
    t.add_argument("--report-dir", required=True)
    t.add_argument("--runner", required=True)
    t.add_argument(
        "--repo", default=os.environ.get("GITHUB_REPOSITORY", "sgl-project/sglang")
    )
    t.add_argument("--workflow", default="nightly-test-xeon.yml")
    t.add_argument(
        "--run-id", type=int, default=int(os.environ.get("GITHUB_RUN_ID", "0"))
    )
    t.add_argument("--max-runs", type=int, default=14, help="recent runs to scan")
    t.add_argument(
        "--window", type=int, default=7, help="same-runner samples for the median"
    )
    t.add_argument("--min-samples", type=int, default=3)
    t.add_argument("--notice-pct", type=float, default=3.0)
    t.add_argument("--warn-pct", type=float, default=5.0)

    m = sub.add_parser("monitor-summary")
    m.add_argument("--monitor-dir", required=True)
    m.add_argument("--logs", nargs="*", default=[])
    m.add_argument("--busy-threshold", type=float, default=20.0)

    args = p.parse_args(argv)
    try:
        if args.cmd == "trend":
            cmd_trend(args)
        else:
            cmd_monitor_summary(args)
    except Exception as e:  # report-only: never fail the nightly
        print(
            f"::warning title=Xeon nightly insights::{args.cmd} failed: {type(e).__name__}: {e}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
