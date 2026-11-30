import argparse
import json
import math
import re
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath

# pr-test-amd.yml passes partition-model-<runner_arch>-<rocm_version>.json to this suite,
# so adding one file per lane needs no workflow change.
SUITE = "base-b-test-1-gpu-small-amd"
# The Actions jobs API reports this suite's shards under either job name.
JOB_SUITE_NAMES = (SUITE, "stage-b-test-1-gpu-small-amd")
REPOSITORY = "sgl-project/sglang"
# ci_utils.py logs these delimiters around the per-file timing records.
TIMINGS_BEGIN = "========== TIMINGS BEGIN =========="
TIMINGS_END = "========== TIMINGS END =========="
MODEL_DIR = Path(__file__).resolve().parent


def runner_name(runner_arch):
    return f"linux-{runner_arch}-1gpu-sglang"


def validated_timing(*, filename, elapsed):
    filename = filename.removeprefix("/sglang-checkout/")
    path = PurePosixPath(filename)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.parts[:2] != ("test", "registered")
        or len(path.parts) < 3
    ):
        raise ValueError(f"Unexpected test path in timing record: {filename!r}")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        raise ValueError(f"Invalid elapsed time for {filename!r}: {elapsed!r}")
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"Invalid elapsed time for {filename!r}: {elapsed!r}")
    # run_suite.py looks keys up verbatim, so store the canonical spelling.
    return path.as_posix(), max(float(elapsed), 1.0)


def parse_test_timings(log):
    timings = {}
    block = None
    for line in log.splitlines():
        line = re.sub(pattern=r"\x1b\[[0-?]*[ -/]*[@-~]", repl="", string=line)
        if line.rstrip().endswith(TIMINGS_BEGIN):
            block = []
            continue
        if line.rstrip().endswith(TIMINGS_END):
            # A summary cut off by a killed job is incomplete, so only closed blocks are validated and kept.
            for filename, elapsed in block or []:
                filename, elapsed = validated_timing(filename=filename, elapsed=elapsed)
                timings[filename] = elapsed
            block = None
            continue
        if block is None:
            continue
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if (
            not isinstance(record, dict)
            or not {"file", "passed", "elapsed"}.issubset(record)
            or record["passed"] is not True
            or not isinstance(record["file"], str)
        ):
            continue
        block.append((record["file"], record["elapsed"]))
    return timings


def build_model(*, traces, source_runs, runner_arch, rocm_version):
    if len(traces) != len(source_runs) or not traces:
        raise ValueError("Supply one non-empty timing trace per source run")
    if len(source_runs) != len(set(source_runs)):
        raise ValueError("Each source run must be unique")
    samples = defaultdict(list)
    for trace in traces:
        if not trace:
            raise ValueError("A source run contains no successful test timings")
        for filename, elapsed in trace.items():
            samples[filename].append(elapsed)
    estimates = {
        filename: round(statistics.median(values), 2)
        for filename, values in sorted(samples.items())
    }
    return {
        "version": 1,
        "metadata": {
            "backend": "amd",
            "runner": runner_name(runner_arch),
            "rocm_version": rocm_version,
            "source_runs": source_runs,
            "samples": {
                filename: len(values) for filename, values in sorted(samples.items())
            },
        },
        "est": {SUITE: estimates},
    }


def github_api(endpoint, *, raw=False):
    command = ["gh", "api"]
    if raw:
        command.append("--allow-escape-sequences")
    command.append(f"repos/{REPOSITORY}/{endpoint}")
    response = subprocess.check_output(command, text=True)
    return response if raw else json.loads(response)


def collect_run_timings(*, run_id, runner_arch, rocm_version, expected_shards):
    runner = runner_name(runner_arch)
    names = "|".join(re.escape(name) for name in JOB_SUITE_NAMES)
    pattern = re.compile(
        rf"(?:{names}) \({re.escape(rocm_version)}, {re.escape(runner)}, (\d+)\)"
    )
    jobs = []
    page = 1
    while True:
        batch = github_api(f"actions/runs/{run_id}/jobs?per_page=100&page={page}")[
            "jobs"
        ]
        jobs.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    selected = [job for job in jobs if pattern.fullmatch(job["name"])]
    parts = [int(pattern.fullmatch(job["name"]).group(1)) for job in selected]
    if sorted(parts) != list(range(expected_shards)) or any(
        job["conclusion"] != "success" for job in selected
    ):
        raise ValueError(
            f"Run {run_id} needs {expected_shards} successful {rocm_version}/{runner} shards"
        )
    trace = {}
    for job in selected:
        timings = parse_test_timings(
            github_api(f"actions/jobs/{job['id']}/logs", raw=True)
        )
        if not timings:
            raise ValueError(f"Job {job['id']} contains no successful test timings")
        duplicate = trace.keys() & timings.keys()
        if duplicate:
            raise ValueError(
                f"Run {run_id} repeats files across shards: {sorted(duplicate)}"
            )
        trace.update(timings)
    return trace


def main():
    parser = argparse.ArgumentParser(
        description=f"Build {SUITE} shard estimates for one runner/ROCm lane from completed CI runs."
    )
    parser.add_argument("--runner-arch", default="mi300")
    parser.add_argument("--rocm-version", default="rocm10")
    parser.add_argument("--run-id", type=int, action="append", required=True)
    parser.add_argument("--expected-shards", type=int, default=8)
    args = parser.parse_args()
    if args.expected_shards <= 0 or any(run_id <= 0 for run_id in args.run_id):
        parser.error("run IDs and expected shard count must be positive")
    if len(args.run_id) != len(set(args.run_id)):
        parser.error("each --run-id must be unique")
    traces = [
        collect_run_timings(
            run_id=run_id,
            runner_arch=args.runner_arch,
            rocm_version=args.rocm_version,
            expected_shards=args.expected_shards,
        )
        for run_id in args.run_id
    ]
    model = build_model(
        traces=traces,
        source_runs=args.run_id,
        runner_arch=args.runner_arch,
        rocm_version=args.rocm_version,
    )
    output = MODEL_DIR / f"partition-model-{args.runner_arch}-{args.rocm_version}.json"
    output.write_text(json.dumps(model, indent=2) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
