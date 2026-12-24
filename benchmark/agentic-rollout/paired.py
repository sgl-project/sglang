"""Paired TTFT analysis of completed synthetic recordings, entirely offline."""

import json
import math
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile


def sample(manifest, rows):
    """Use one observation per conversation, never treat turns as independent."""
    if manifest["status"] != "completed" or not rows:
        return None
    args = manifest["arguments"]
    if not manifest.get("script_sha256") or not manifest["server_info"].get(
        "model_path"
    ):
        return None
    if not {"conversations", "turns", "seed", "tokenizer"} <= args.keys():
        return None
    n, turns = args["conversations"], args["turns"]
    if n <= 0 or turns <= 0 or len(rows) != n * turns:
        return None
    times = {}
    for r in rows:
        t = r.get("ttft_s")
        if (
            "rank" not in r
            or "error" in r
            or t is None
            or not math.isfinite(t)
            or t < 0
        ):
            return None
        times[r["conversation"], r["turn"]] = (r["rank"], t)
    keys = sorted(times)
    if keys != [(i, j) for i in range(n) for j in range(turns)]:
        return None
    workload = {
        k: v
        for k, v in args.items()
        if k not in {"mode", "output_dir", "base_url", "metrics_url"}
    }
    signature = (
        manifest["script_sha256"],
        manifest["server_info"]["model_path"],
        workload,
        [times[key][0] for key in keys],
    )
    return signature, [
        statistics.mean(times[i, j][1] for j in range(turns)) for i in range(n)
    ]


def compare(samples, output):
    """Produce one replayable comparison alongside the existing plots."""
    if len(samples) < 2:
        return
    archive = output.with_suffix(".ttft.zip")
    # Bound the cost of the paired bootstrap without dropping observations.
    if len(samples) > 8 or any(x is not None and len(x[1]) > 512 for x in samples):
        reason = "Skipping paired TTFT analysis: limit of 8 runs and 512 conversations."
    elif any(value is None or value[0] != samples[0][0] for value in samples):
        reason = "Skipping paired TTFT analysis: incomplete or unmatched workloads."
    else:
        reason = None
    if reason:
        with ZipFile(archive, "w") as bundle:
            bundle.writestr("report.txt", reason)
        print(reason)
        return

    binary = shutil.which("throng")
    if not binary:
        raise RuntimeError("Matched rollout comparisons require Throng 0.5.20 on PATH")
    from blake3 import blake3

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def run(*args):
            return subprocess.run(
                [binary, *args],
                cwd=root,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                timeout=120,
            ).stdout.strip()

        if run("--version") != "throng 0.5.20":
            raise RuntimeError(
                "Expected Throng 0.5.20 for reproducible TTFT comparisons"
            )
        run(
            "decide",
            "init",
            "ttft",
            "--incumbent",
            "run0",
            "--objective",
            "Reduce mean TTFT by conversation",
            "--utility",
            "0 - seconds",
            "--metric",
            "seconds:continuous",
        )
        with (root / "results.jsonl").open("w") as file:
            for i, (_, observations) in enumerate(samples):
                arm = f"run{i}"
                if i:
                    run(
                        "decide",
                        "arm",
                        "ttft",
                        arm,
                        "--origin",
                        "human",
                        "--description",
                        f"Input directory {i + 1}",
                    )
                payload = json.dumps(observations).encode()
                name = f"{arm}.json"
                (root / name).write_bytes(payload)
                digest = blake3(payload).hexdigest()
                for task, seconds in enumerate(observations):
                    row = dict(
                        run_id=arm,
                        suite="rollout",
                        arm=arm,
                        task=str(task),
                        trial=0,
                        models=["sglang"],
                        metrics={"seconds": seconds},
                        output_file=name,
                        output_blake3=digest,
                        commit="unknown",
                    )
                    print(json.dumps(row), file=file)
        run("decide", "import", "ttft", "--results", "results.jsonl")
        report = run("decide", "run", "ttft")
        (root / "report.txt").write_text(report + "\n")
        with ZipFile(archive, "w") as bundle:
            for path in root.rglob("*"):
                if path.is_file():
                    bundle.write(path, path.relative_to(root))
        print(report)
        record = next((root / ".throng/decide/ttft/decisions").glob("*.json"))
        return caption(json.loads(record.read_text())["result"])


def caption(result):
    """Use observed differences, with uncertainty conditional on these recordings."""
    lines = []
    for row in result["per_arm"]:
        if row["arm"] == "run0":
            continue
        # Utility is negative TTFT, so reverse the sign for a time delta.
        lines.append(
            f"{row['arm']}: {-1000 * row['mean_diff']:+.2f} ms "
            f"(n={row['n_paired']}, P(lower)={row['p_lift']:.3f})"
        )
    return "\n".join(
        ["Mean TTFT vs run0 (baseline) by paired conversation"]
        + ["    ".join(lines[i : i + 2]) for i in range(0, len(lines), 2)]
    )
