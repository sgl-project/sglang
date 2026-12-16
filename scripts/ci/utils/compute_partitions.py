"""Sum est_time per per-commit suite and emit one $GITHUB_OUTPUT line
keyed by suite name. Consumed by pr-test.yml stage jobs as
`fromJson(needs.check-changes.outputs.partitions)['<suite>']`.

    partitions={"base-b-test-1-gpu-small": {"size": 8, "arr": [0,...,7], "max_parallel": 2}, ...}

A lane (a stage job with `test_group`, such as vlm-test-1-gpu-small) runs the
group's files out of `suites`; its entry also names `suites` and `test_group`.
"""

import argparse
import glob
import importlib.util
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timedelta

import yaml  # PyYAML; preinstalled on ubuntu-latest GHA runners.

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

# Load ci_register.py directly: `import sglang.test...` pulls torch/meteorjson via
# sglang.__init__ but check-changes runs on bare ubuntu-latest. ci_register
# itself is stdlib-only (AST).
_CI_REGISTER_PATH = os.path.join(
    REPO_ROOT, "python", "sglang", "test", "ci", "ci_register.py"
)
_spec = importlib.util.spec_from_file_location("ci_register", _CI_REGISTER_PATH)
_ci_register = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ci_register)
collect_tests = _ci_register.collect_tests
HWBackend = _ci_register.HWBackend

_RERUN_GROUPS_PATH = os.path.join(REPO_ROOT, "scripts", "ci", "rerun_groups.py")
_spec = importlib.util.spec_from_file_location("rerun_groups", _RERUN_GROUPS_PATH)
_rerun_groups = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rerun_groups)

# pr-test-amd.yml / pr-test-npu.yml have their own dispatch.
_TARGET_BACKENDS = {HWBackend.CUDA, HWBackend.CPU}

# Single-shard sanity gate on the critical path; pinned rather than sized
# from est_time. max_parallel = size (no throttle).
_BASE_A_OVERRIDES = {
    "base-a-test-1-gpu-small": 1,
}

# Every stage dispatches through one of these; CPU has its own because its
# hosted-runner install shares no step with the self-hosted GPU stages.
_REUSABLE_STAGE_USES = {
    "./.github/workflows/_pr-test-stage.yml",
    "./.github/workflows/_pr-test-stage-cpu.yml",
}


_MATRIX_REF = re.compile(r"\$\{\{\s*matrix\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def _resolve_matrix_refs(value, row: dict):
    """Substitute `${{ matrix.key }}` from one `strategy.matrix.include` row.

    A caller may declare its runners as a matrix instead of one job each, which
    leaves `self_name` and `run_timeout_minutes` as expressions here -- GitHub
    resolves them at dispatch, this static read has to do it itself."""
    return _MATRIX_REF.sub(lambda m: str(row[m.group(1)]), str(value))


def load_run_timeouts(pr_test_yml_path: str) -> dict:
    """Map each suite to its smallest execution budget in one pr-test*.yml.

    The input is required in both reusable stage workflows -- KeyError surfaces
    missing values. Multiple execution profiles may reuse the same suite.
    """
    with open(pr_test_yml_path) as f:
        wf = yaml.safe_load(f)
    jobs = wf.get("jobs") or {}
    timeouts = {}
    for job_id, job in jobs.items():
        if not isinstance(job, dict) or job.get("uses") not in _REUSABLE_STAGE_USES:
            continue
        with_ = job.get("with") or {}
        rows = ((job.get("strategy") or {}).get("matrix") or {}).get("include") or [
            None
        ]
        for row in rows:
            if row is None:
                suite = with_.get("self_name", job_id)
                timeout = with_["run_timeout_minutes"]
            else:
                suite = _resolve_matrix_refs(with_.get("self_name", job_id), row)
                timeout = _resolve_matrix_refs(with_["run_timeout_minutes"], row)
            timeout = int(timeout)
            if timeout <= 0:
                raise ValueError(
                    f"Suite {suite!r}: run_timeout_minutes must be positive"
                )
            # All executions share one partition plan. A slower pool's larger
            # execution budget must not enlarge shards on the existing pool.
            timeouts[suite] = min(timeouts.get(suite, timeout), timeout)
    if not timeouts:
        raise RuntimeError(
            f"load_run_timeouts: no jobs matched uses in {_REUSABLE_STAGE_USES!r} "
            f"in {pr_test_yml_path}. A reusable workflow path likely "
            "changed -- update _REUSABLE_STAGE_USES."
        )
    return timeouts


def load_lanes(pr_test_yml_path: str) -> list:
    """The lane rows of one pr-test*.yml: `{name, suites, test_group, run_timeout}`
    for every `_pr-test-stage.yml` job row that sets `test_group`."""
    with open(pr_test_yml_path) as f:
        wf = yaml.safe_load(f)
    lanes = []
    for job_id, job in (wf.get("jobs") or {}).items():
        if not isinstance(job, dict) or job.get("uses") not in _REUSABLE_STAGE_USES:
            continue
        with_ = job.get("with") or {}
        if not with_.get("test_group"):
            continue
        rows = ((job.get("strategy") or {}).get("matrix") or {}).get("include") or [{}]
        for row in rows:
            lanes.append(
                {
                    "name": _resolve_matrix_refs(with_.get("self_name", job_id), row),
                    "suites": _resolve_matrix_refs(with_["suites"], row).split(","),
                    "test_group": with_["test_group"],
                    "run_timeout": int(
                        _resolve_matrix_refs(with_["run_timeout_minutes"], row)
                    ),
                }
            )
    return lanes


def per_shard_target_seconds(suite: str, run_timeouts: dict) -> float:
    """Per-shard wall budget = 0.75 * stage timeout. 0.75 is the inverse
    of LPT's 4/3 worst-case approximation ratio, so the most imbalanced
    LPT shard fills exactly the timeout.

    A stage's `run_timeout_minutes` therefore drives its fanout rather than
    capping it: shrinking it buys more shards, not shorter ones."""
    return 0.75 * run_timeouts[suite] * 60


def discover_files(repo_root: str) -> list[str]:
    test_dir = os.path.join(repo_root, "test")
    files = [
        f
        for f in glob.glob(
            os.path.join(test_dir, "registered", "**", "*.py"), recursive=True
        )
        # Same exclusion as run_suite.py: pytest+package structure files.
        if os.path.basename(f) not in ("conftest.py", "__init__.py")
    ]
    return files


def load_partition_model(path):
    """Read sglang-ci-stats' model.json; None on missing/unparsable.
    Cross-repo schema -- guard against non-dict top-level."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def compute_max_parallel(size: int) -> int:
    return max(size // 3, 1)


def shard_count(
    suite: str, total: float, n_files: int, target: float, fit: dict
) -> int:
    """Shards needed for `total` est seconds within `target` per shard, after
    the fit's per-shard `bias`."""
    coeff = fit.get("coeff", 1.0)
    bias = fit.get("bias", 0.0)
    # Defense in depth: a non-positive slope is regression noise (more
    # work cannot reduce wall time), and its runaway intercept can push
    # every shard budget negative. Fall back to the static estimate.
    if coeff <= 0:
        coeff, bias = 1.0, 0.0

    # Each shard pays `bias` once, so size >= coeff*total / (target-bias).
    budget = target - bias
    if budget <= 0:
        raise RuntimeError(
            f"Suite {suite!r}: fit bias={bias}s >= target={target}s. "
            "Investigate the fit or raise the stage's run_timeout_minutes."
        )
    ideal_size = math.ceil(coeff * total / budget)
    # ideal_size > n_files -> slowest single file alone exceeds
    # the per-shard budget; surface via raise instead of empty shard.
    if ideal_size > n_files:
        raise RuntimeError(
            f"Suite {suite!r}: needs {ideal_size} shards but has only "
            f"{n_files} test file(s). target={target:.0f}s, "
            f"coeff={coeff}, bias={bias}s, total_est={total:.0f}s."
        )
    return max(1, ideal_size)


def compute_partitions(
    tests, repo_root, run_timeouts, partition_model=None, full_parallel=False
):
    """Group per-commit tests by suite and emit partition metadata.

    `run_timeouts`: `suite -> minutes` from `load_run_timeouts`.
    `partition_model`: optional sglang-ci-stats `model.json`; per-file
    `est` and per-suite `(coeff, bias)` each fall back independently to
    in-source `est_time` / `(1.0, 0.0)`.
    `full_parallel=True` lifts the matrix-fanout throttle.
    """
    # Allowlist of the stages this workflow dispatches -- what keeps stress /
    # weekly / nightly out, since CUDA/CPU registrations never carry
    # `nightly=True` (scripts/lint/check_registered_tests.py rejects it).
    dispatched_suites = set(run_timeouts) | set(_BASE_A_OVERRIDES)
    suite_tests = defaultdict(list)
    for t in tests:
        if t.backend not in _TARGET_BACKENDS:
            continue
        if t.nightly or t.disabled is not None:
            continue
        if t.effective_suite not in dispatched_suites:
            continue
        suite_tests[t.effective_suite].append(t)

    est_table = (partition_model or {}).get("est", {})
    fit_table = (partition_model or {}).get("fit", {})

    result = {}
    for suite, group in suite_tests.items():
        live_est = est_table.get(suite, {})
        total = 0.0
        for t in group:
            relpath = os.path.relpath(t.filename, repo_root)
            total += live_est.get(relpath, t.est_time)

        if suite in _BASE_A_OVERRIDES:
            size = _BASE_A_OVERRIDES[suite]
            max_parallel = size
        else:
            size = shard_count(
                suite,
                total=total,
                n_files=len(group),
                target=per_shard_target_seconds(suite, run_timeouts),
                fit=fit_table.get(suite) or {},
            )
            # The throttle rations scarce self-hosted GPU runners; hosted
            # ubuntu-latest is elastic, so capping CPU shards only serializes
            # them.
            unthrottled = full_parallel or all(
                t.backend == HWBackend.CPU for t in group
            )
            max_parallel = size if unthrottled else compute_max_parallel(size)
        result[suite] = {
            "size": size,
            "arr": list(range(size)),
            "max_parallel": max_parallel,
        }
    return result


def compute_lane_partitions(
    tests, repo_root, lanes, partition_model=None, main_package=False
):
    """Partition each lane over its group's files in its suites. With
    `main_package` the base stages already run the base-* suites, so a lane
    keeps only the rest. A lane left with no files gets no entry, which skips it."""
    est_table = (partition_model or {}).get("est", {})
    fit_table = (partition_model or {}).get("fit", {})
    result = {}
    for lane in lanes:
        suites = [
            s for s in lane["suites"] if not (main_package and s.startswith("base-"))
        ]
        group_files = set(_rerun_groups.resolve_group(lane["test_group"], repo_root))
        picked = [
            t
            for t in tests
            if t.backend in _TARGET_BACKENDS
            and not t.nightly
            and t.disabled is None
            and t.effective_suite in suites
            and os.path.relpath(t.filename, repo_root) in group_files
        ]
        if not picked:
            continue
        total = sum(
            est_table.get(t.effective_suite, {}).get(
                os.path.relpath(t.filename, repo_root), t.est_time
            )
            for t in picked
        )
        size = shard_count(
            lane["name"],
            total=total,
            n_files=len(picked),
            target=0.75 * lane["run_timeout"] * 60,
            fit=fit_table.get(lane["name"]) or {},
        )
        # A lane is a few shards; throttling it would serialize them.
        result[lane["name"]] = {
            "size": size,
            "arr": list(range(size)),
            "max_parallel": size,
            "suites": ",".join(suites),
            "test_group": lane["test_group"],
        }
    return result


def format_fit_window(model: dict) -> str:
    """Render the model's fit window as `[start, end)` for the step summary.

    Surfacing the whole span keeps the lower-bound date from reading as a
    staleness marker (it trails today by fit_window_days)."""
    start = model.get("fit_window_start")
    days = model.get("fit_window_days")
    if not start or not isinstance(days, int):
        return f"fit_window_start={start}"
    end = (datetime.strptime(start[:10], "%Y-%m-%d") + timedelta(days=days)).strftime(
        "%Y-%m-%d"
    )
    return f"fit over [{start[:10]}, {end}) ({days}d window)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=REPO_ROOT)
    parser.add_argument(
        "--output-format",
        choices=("gha", "json"),
        default="gha",
        help="`gha` emits `partitions=<json>` for $GITHUB_OUTPUT; `json` is raw",
    )
    parser.add_argument(
        "--full-parallel",
        choices=("true", "false"),
        default="false",
        help="Lift the max_parallel throttle (set by schedule / `max-concurrency`)",
    )
    parser.add_argument(
        "--partition-model-file",
        default=None,
        help="Path to sglang-ci-stats model.json (omit/missing -> static fallback)",
    )
    parser.add_argument(
        "--pr-test-yml",
        default=os.path.join(REPO_ROOT, ".github", "workflows", "pr-test.yml"),
        help="Path to pr-test*.yml; per-stage `run_timeout_minutes` is read from here.",
    )
    parser.add_argument(
        "--main-package",
        choices=("true", "false"),
        default="false",
        help="The base stages run; lanes then drop the base-* suites they share",
    )
    args = parser.parse_args()

    files = discover_files(args.repo_root)
    # Warn-not-fail on unregistered files: run_suite.py catches this at
    # test-execution time with sanity_check=True; dispatch should keep going.
    all_tests = collect_tests(files, sanity_check=False)
    partition_model = load_partition_model(args.partition_model_file)
    run_timeouts = load_run_timeouts(args.pr_test_yml)

    result = compute_partitions(
        all_tests,
        repo_root=args.repo_root,
        run_timeouts=run_timeouts,
        partition_model=partition_model,
        full_parallel=(args.full_parallel == "true"),
    )
    result.update(
        compute_lane_partitions(
            all_tests,
            repo_root=args.repo_root,
            lanes=load_lanes(args.pr_test_yml),
            partition_model=partition_model,
            main_package=(args.main_package == "true"),
        )
    )
    payload = json.dumps(result, separators=(",", ":"), sort_keys=True)
    if args.output_format == "gha":
        print(f"partitions={payload}")
    else:
        print(payload)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a") as f:
            f.write("## Partitions\n\n")
            if partition_model is None:
                src_note = "no live model -- static est_time + (coeff=1, bias=0)"
            else:
                src_note = (
                    f"live model: {format_fit_window(partition_model)}, "
                    f"`n_runs={partition_model.get('n_runs')}`"
                )
            f.write(
                f"`full_parallel={args.full_parallel}` "
                f"(`size//3` throttle is lifted when true); {src_note}\n\n"
            )
            f.write("| Suite | size | max_parallel |\n")
            f.write("|---|---:|---:|\n")
            for suite, info in sorted(result.items()):
                f.write(f"| `{suite}` | {info['size']} | {info['max_parallel']} |\n")


if __name__ == "__main__":
    main()
