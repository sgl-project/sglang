"""将 SGLang (`steady-prefill`) 或 DeepInfer 扫点 JSONL 绘制成吞吐-延迟 Pareto 曲线。

同时兼容 `sglang.benchmark.offline_throughput steady-prefill` 原生字段与 DeepInfer 基线 JSONL：
  python3 plot_pareto.py --mode prefill --result_jsonl sweeps/sglang/results.jsonl \
      --baseline_jsonl /path/to/deepinfer/sweeps/npu-prefill-128k/results.jsonl --device_type NPU
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


def _point_key(record: dict) -> int:
    for k in ("chunksize", "chunked_prefill_size_per_dp", "prefill_batch_size"):
        if k in record and record[k] is not None:
            return int(record[k])
    raise KeyError(f"Missing chunksize key in record: {list(record)}")


def _has_metric(record: dict) -> bool:
    return "prefill_tokens_per_s_per_device" in record or "prefill_tokens_per_s_per_gpu" in record


def load_points(path: Path) -> list[dict]:
    latest: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not _has_metric(record):
            continue
        latest[_point_key(record)] = record
    if not latest:
        raise ValueError(f"{path} 中未找到包含 prefill 吞吐指标的有效记录")
    return [latest[v] for v in sorted(latest)]


def extract_xy(points: list[dict]) -> tuple[list[float], list[float], list[str]]:
    xs = [
        float(p["prefill_avg_step_ms"])
        if "prefill_avg_step_ms" in p
        else (p["prefill_window_seconds"] / p["prefill_window_steps"] * 1000.0)
        for p in points
    ]
    ys = [
        float(
            p["prefill_tokens_per_s_per_device"]
            if "prefill_tokens_per_s_per_device" in p
            else p["prefill_tokens_per_s_per_gpu"]
        )
        for p in points
    ]
    labels = [f"{_point_key(p):,}" for p in points]
    return xs, ys, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="prefill", choices=["prefill"])
    parser.add_argument("--result_jsonl", required=True, type=Path)
    parser.add_argument("--baseline_jsonl", default=None, type=Path, help="可选：叠加对比的基线 results.jsonl")
    parser.add_argument("--label", default="SGLang (Native Scheduler)", help="主曲线图例名称")
    parser.add_argument("--baseline_label", default="DeepInfer", help="基线曲线图例名称")
    parser.add_argument("--out", default=None, type=Path)
    parser.add_argument("--device_type", default="NPU", choices=["GPU", "NPU"])
    args = parser.parse_args()

    pts = load_points(args.result_jsonl)
    xs, ys, labels = extract_xy(pts)

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ax.plot(xs, ys, marker="o", markersize=7, linewidth=2.2, color="#2a6fd6", label=args.label)
    for idx, (x, y, lb) in enumerate(zip(xs, ys, labels, strict=True)):
        offset = (0, -14) if idx == 0 else (0, 10)
        ax.annotate(lb, (x, y), textcoords="offset points", xytext=offset, ha="center", fontsize=9.5, color="#2a6fd6")

    max_x, max_y = max(xs), max(ys)
    if args.baseline_jsonl is not None:
        b_pts = load_points(args.baseline_jsonl)
        b_xs, b_ys, b_labels = extract_xy(b_pts)
        ax.plot(
            b_xs,
            b_ys,
            marker="s",
            markersize=6.5,
            linewidth=2.0,
            linestyle="--",
            color="#e05a2b",
            label=args.baseline_label,
        )
        for x, y, lb in zip(b_xs, b_ys, b_labels, strict=True):
            ax.annotate(lb, (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, color="#e05a2b")
        max_x = max(max_x, max(b_xs))
        max_y = max(max_y, max(b_ys))
        ax.legend(frameon=False, fontsize=11)

    head = pts[0]
    ctx_len = head.get("context_length", head.get("input_len", 131072))
    non_cached = head.get("non_cached_tokens", head.get("suffix_len", 4096))
    ep_sz = head.get("ep_size", head.get("tp_size", 8))
    dp_sz = head.get("dp_size", head.get("dp", 8))
    title = "Prefill: Non-cached Input Throughput vs. Latency"
    replay = f"Bounded Replay ({head.get('yoco_clip')})" if head.get("yoco_clip", 140) else "Full Replay"
    subtitle = f"EP{ep_sz}DP{dp_sz} | context {ctx_len:,} | non_cached {non_cached:,} | {replay}"
    xlabel = "Latency (ms / prefill step)"
    ylabel = f"Non-cached Input Throughput (tokens/s/{args.device_type})"

    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.06, ha="left")
    ax.set_title(subtitle, fontsize=11, color="#666666", loc="left", pad=12)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlim(left=0, right=max_x * 1.14)
    ax.set_ylim(bottom=0, top=max_y * 1.16)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))

    out = args.out or args.result_jsonl.with_name(f"{args.mode}_pareto.png")
    fig.savefig(out, dpi=150)
    print(f"Saved Pareto plot -> {out.resolve()}")


if __name__ == "__main__":
    main()
