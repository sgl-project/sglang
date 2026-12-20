import argparse
import json
import os
import re
import sys
from datetime import datetime
from itertools import chain
from typing import Any, Dict, List, Optional, Tuple


def calculate_diff(base: float, new: float) -> Tuple[float, Optional[float]]:
    """Returns (diff, diff_percent)."""
    diff = new - base
    if base == 0:
        return diff, 0.0 if new == 0 else None
    return diff, (diff / base) * 100


def calculate_upper_bound(baseline: float, rel_tol: float, min_abs_tol: float) -> float:
    """Calculates the upper bound for performance regression check."""
    rel_limit = baseline * (1 + rel_tol)
    abs_limit = baseline + min_abs_tol
    return max(rel_limit, abs_limit)


def calculate_lower_bound(baseline: float, rel_tol: float, min_abs_tol: float) -> float:
    """Calculates the lower bound for performance improvement check."""
    rel_lower = baseline * (1 - rel_tol)
    abs_lower = baseline - min_abs_tol
    return min(rel_lower, abs_lower)


def get_perf_status_emoji(
    baseline: float,
    new: float,
    rel_tol: float = 0.1,
    min_abs_tol: float = 120.0,
) -> str:
    """
    Determines the status emoji based on performance difference.

    Logic:
      Upper bound (Slower): max(baseline * (1 + rel_tol), baseline + min_abs_tol)
      Lower bound (Faster): min(baseline * (1 - rel_tol), baseline - min_abs_tol)
    """
    upper_bound = calculate_upper_bound(
        baseline=baseline, rel_tol=rel_tol, min_abs_tol=min_abs_tol
    )
    lower_bound = calculate_lower_bound(
        baseline=baseline, rel_tol=rel_tol, min_abs_tol=min_abs_tol
    )

    if new > upper_bound:
        return "🔴"
    elif new < lower_bound:
        return "🟢"
    else:
        return "⚪️"


def consolidate_steps(
    steps_list: List[Dict[str, Any]],
) -> Tuple[Dict[str, float], List[str], Dict[str, int]]:
    """
    Aggregates specific repeating steps (like denoising_step_*) into groups.
    Returns:
        - aggregated_durations: {name: duration_ms}
        - ordered_names: list of names in execution order
        - counts: {name: count_of_steps_aggregated}
    """
    durations = {}
    counts = {}
    ordered_names = []
    seen_names = set()

    # Regex for steps to group
    # Group "denoising_step_0", "denoising_step_1" -> "Denoising Loop"
    denoise_pattern = re.compile(r"^denoising_step_(\d+)$")
    denoising_group_name = "Denoising Loop"

    for step in steps_list:
        name = step.get("name", "unknown")
        dur = step.get("duration_ms", 0.0)

        match = denoise_pattern.match(name)
        if match:
            key = denoising_group_name
            if key not in durations:
                durations[key] = 0.0
                counts[key] = 0
                if key not in seen_names:
                    ordered_names.append(key)
                    seen_names.add(key)
            durations[key] += dur
            counts[key] += 1
        else:
            # Standard stage (preserve order)
            if name not in durations:
                durations[name] = 0.0
                counts[name] = 0
                if name not in seen_names:
                    ordered_names.append(name)
                    seen_names.add(name)
            durations[name] += dur
            counts[name] += 1

    return durations, ordered_names, counts


def _load_benchmark_file(file_path: str) -> Dict[str, Any]:
    with open(file_path, mode="r", encoding="utf-8") as f:
        return json.load(f)


def _format_diff_percent(diff_pct: Optional[float]) -> str:
    return "n/a" if diff_pct is None else f"{diff_pct:+.1f}%"


def _get_status_emoji_from_diff_percent(diff_pct: Optional[float]) -> str:
    if diff_pct is None:
        return "-"
    if diff_pct < -2.0:
        return "✅"
    elif diff_pct > 2.0:
        return "❌"
    else:
        return "⚪️"


def _print_single_comparison_summary(base_e2e: float, new_e2e: float):
    diff_ms, diff_pct = calculate_diff(base=base_e2e, new=new_e2e)
    status = _get_status_emoji_from_diff_percent(diff_pct)
    percent = _format_diff_percent(diff_pct)

    print("#### 1. High-level Summary")
    print("| Metric | Baseline | New | Diff | Status |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    print(
        f"| **E2E Latency** | {base_e2e:.2f} ms | {new_e2e:.2f} ms | **{diff_ms:+.2f} ms ({percent})** | {status} |"
    )
    print(
        f"| **Throughput** | {1000 / base_e2e if base_e2e else 0:.2f} req/s | {1000 / new_e2e if new_e2e else 0:.2f} req/s | - | - |"
    )
    print("\n")


def _print_multi_comparison_summary(
    base_e2e: float, other_e2e: List[float], other_labels: List[str]
):
    print("#### 1. High-level Summary")
    header = "| Metric | Baseline | " + " | ".join(other_labels) + " |"
    sep = "| :--- | :--- | " + " | ".join([":---"] * len(other_labels)) + " |"
    print(header)
    print(sep)

    row_e2e = f"| **E2E Latency** | {base_e2e:.2f} ms |"
    for val in other_e2e:
        _, diff_pct = calculate_diff(base=base_e2e, new=val)
        status = _get_status_emoji_from_diff_percent(diff_pct)
        percent = _format_diff_percent(diff_pct)
        row_e2e += f" {val:.2f} ms ({percent}) {status} |"
    print(row_e2e)
    print("\n")


def _format_stage_row(stage: str, durations: List[float], counts: List[int]) -> str:
    if stage == "Denoising Loop":
        count_label = (
            str(counts[0]) if len(set(counts)) == 1 else "->".join(map(str, counts))
        )
        stage = f"{stage} ({count_label} steps)"

    baseline, *comparisons = durations
    cells = [stage, f"{baseline:.2f}"]
    for new in comparisons:
        diff, diff_pct = calculate_diff(base=baseline, new=new)
        percent = _format_diff_percent(diff_pct)
        status = get_perf_status_emoji(baseline=baseline, new=new)
        if len(comparisons) == 1:
            cells.extend((f"{new:.2f}", f"{diff:+.2f}", percent, status))
        else:
            cells.append(f"{new:.2f} ({percent}) {status}")
    return "| " + " | ".join(cells) + " |"


def _print_stage_breakdown(other_labels, base_processed, others_processed):
    _, base_order, _ = base_processed
    other_orders = [order for _, order, _ in others_processed]

    print("#### 2. Stage Breakdown")
    if len(others_processed) == 1:
        print(
            "| Stage Name | Baseline (ms) | New (ms) | Diff (ms) | Diff (%) | Status |"
        )
        print("| :--- | :--- | :--- | :--- | :--- | :--- |")
        # NOTE: The two-file report keeps the new run's execution order.
        orders = [*other_orders, base_order]
    else:
        print("| Stage Name | Baseline | " + " | ".join(other_labels) + " |")
        print("| :--- | :--- | " + " | ".join([":---"] * len(other_labels)) + " |")
        orders = [base_order, *other_orders]

    processed = [base_processed, *others_processed]
    for stage in dict.fromkeys(chain.from_iterable(orders)):
        print(
            _format_stage_row(
                stage=stage,
                durations=[durations.get(stage, 0.0) for durations, _, _ in processed],
                counts=[counts.get(stage, 0) for _, _, counts in processed],
            )
        )


def compare_benchmarks(file_paths: List[str], output_format: str = "markdown") -> int:
    """
    Compares benchmark JSON files and prints a report.
    First file is baseline, others will be compared against it.
    """
    if len(file_paths) < 2:
        print("Error: Need at least 2 files to compare.", file=sys.stderr)
        return 2

    try:
        data_list = [_load_benchmark_file(f) for f in file_paths]
    except (OSError, ValueError) as e:
        print(f"Error loading benchmark files: {e}", file=sys.stderr)
        return 1

    base_data = data_list[0]
    others_data = data_list[1:]

    other_labels = [os.path.basename(p) for p in file_paths[1:]]

    base_e2e = base_data.get("total_duration_ms", 0)
    other_e2e = [d.get("total_duration_ms", 0) for d in others_data]

    base_processed = consolidate_steps(base_data.get("steps", []))
    others_processed = [consolidate_steps(d.get("steps", [])) for d in others_data]

    if output_format == "markdown":
        print("### Performance Comparison Report\n")

        if len(others_data) == 1:
            _print_single_comparison_summary(base_e2e=base_e2e, new_e2e=other_e2e[0])
        else:
            _print_multi_comparison_summary(
                base_e2e=base_e2e, other_e2e=other_e2e, other_labels=other_labels
            )
        _print_stage_breakdown(
            other_labels=other_labels,
            base_processed=base_processed,
            others_processed=others_processed,
        )

        print("\n")
        # Metadata
        print("<details>")
        print("<summary>Metadata</summary>\n")
        print(f"- Baseline Commit: `{base_data.get('commit_hash', 'N/A')}`")
        for i, d in enumerate(others_data):
            label = "New" if len(others_data) == 1 else other_labels[i]
            print(f"- {label} Commit: `{d.get('commit_hash', 'N/A')}`")
        print(f"- Timestamp: {datetime.now().isoformat()}")
        print("</details>")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare sglang-diffusion performance JSON files."
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="List of JSON files. First is baseline, others are compared against it.",
    )
    args = parser.parse_args()

    sys.exit(compare_benchmarks(args.files))
