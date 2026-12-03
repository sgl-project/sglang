"""Render one model's records of the MI35x fixed-length benchmark as markdown.

A record is one server cell, as ``fixed_length_bench_common`` writes it: its
GSM8K gate and the ``bench_serving`` result of each (ISL, OSL, concurrency)
point it ran. Standard library only, so it runs on a bare runner:

    python3 fixed_length_bench_report.py --recipe NAME rec1.json ... > report.md
"""

import argparse
import json
import sys
from pathlib import Path

POINT_HEADER = (
    "| conc | server | total tok/s/GPU | output tok/s/GPU | tok/s/user "
    "| TTFT p50 / p99 (s) | TPOT p50 / p99 (ms) | E2E p50 (s) | accept len "
    "| done |\n"
    "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
)


def _workload(isl: int, osl: int) -> str:
    def short(n: int) -> str:
        return f"{n // 1024}K" if n % 1024 == 0 else f"{n / 1000:g}K"

    return f"{short(isl)}/{osl if osl < 1000 else short(osl)}"


def _num(value, fmt: str, scale: float = 1) -> str:
    if not isinstance(value, (int, float)):
        return "–"
    return format(value * scale, fmt)


def _cell_text(text: str) -> str:
    """``text`` made safe for one markdown table cell."""
    return " ".join(text.split()).replace("|", "/")


def _server_line(record: dict) -> str:
    gsm8k = record.get("gsm8k") or {}
    if record.get("error"):
        status = f"❌ {_cell_text(record['error'])}"
    else:
        mark = "✅" if gsm8k.get("passed") else "❌"
        status = f"{mark} {_num(gsm8k.get('accuracy'), '.3f')}"
    return (
        f"| {record['cell']} | {status} | {_num(gsm8k.get('threshold'), '.2f')} "
        f"| `{record.get('image') or '?'}` "
        f"| `{(record.get('sglang_commit') or '?')[:10]}` |\n"
    )


def _point_line(record: dict, point: dict) -> str:
    start = f"| {point['conc']} | {record['cell']} "
    if point.get("error"):
        return f"{start}| ❌ {_cell_text(point['error'])} | | | | | | | |\n"
    result = point.get("result") or {}
    scale = 1 / record["gpus"]
    tpot = result.get("median_tpot_ms")
    accept_length = result.get("accept_length")
    completed, sent = result.get("completed"), point["num_prompts"]
    if completed is None:
        done = f"–/{sent}"
    else:
        done = f"{'⚠️ ' if completed < sent else ''}{completed}/{sent}"
    return (
        f"{start}"
        f"| {_num(result.get('total_throughput'), ',.0f', scale)} "
        f"| {_num(result.get('output_throughput'), ',.0f', scale)} "
        f"| {_num(1000 / tpot if tpot else None, '.1f')} "
        f"| {_num(result.get('median_ttft_ms'), '.2f', 1e-3)} / "
        f"{_num(result.get('p99_ttft_ms'), '.2f', 1e-3)} "
        f"| {_num(tpot, '.1f')} / {_num(result.get('p99_tpot_ms'), '.1f')} "
        f"| {_num(result.get('median_e2e_latency_ms'), '.1f', 1e-3)} "
        f"| {_num(accept_length, '.2f') if accept_length else '–'} "
        f"| {done} |\n"
    )


def _server_order(record: dict) -> tuple:
    """By the cell's lowest concurrency, so tp4-c8 sorts before tp4-c16."""
    concs = [point["conc"] for point in record.get("points", [])]
    return (min(concs, default=0), record["cell"])


def render_markdown(records: list) -> str:
    """The GSM8K gate of each server, then one table per workload with every
    concurrency, whichever server cell measured it."""
    if not records:
        return "No fixed-length results.\n"
    head = records[0]
    revision = next(
        (r["model_revision"] for r in records if r.get("model_revision")), "?"
    )
    out = [
        "tok/s/user = 1000 / median TPOT. Per GPU = divided by the server's TP size.\n"
        f"\n## {head['title']}\n\n`{head['model']}` @ `{revision[:10]}`\n\n"
        "| server | GSM8K | threshold | image | sglang |\n"
        "| --- | ---: | ---: | --- | --- |\n"
    ]
    out += [_server_line(record) for record in sorted(records, key=_server_order)]
    points = [(r, p) for r in records for p in r.get("points", [])]
    for isl, osl in sorted({(p["isl"], p["osl"]) for _, p in points}):
        rows = sorted(
            ((r, p) for r, p in points if (p["isl"], p["osl"]) == (isl, osl)),
            key=lambda row: (row[1]["conc"], row[0]["cell"]),
        )
        out.append(f"\n### {_workload(isl, osl)} (ISL {isl}, OSL {osl})\n\n")
        out.append(POINT_HEADER)
        out += [_point_line(r, p) for r, p in rows]
        notes = [
            f"- conc {p['conc']} ({r['cell']}) request errors: "
            f"{_cell_text('; '.join(p['error_samples']))}\n"
            for r, p in rows
            if p.get("error_samples")
        ]
        if notes:
            out.append("\n" + "".join(notes))
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", nargs="*", type=Path)
    parser.add_argument("--recipe", required=True, help="The model to render")
    args = parser.parse_args()
    records = [json.loads(path.read_text()) for path in args.records]
    records = [r for r in records if r["recipe"] == args.recipe]
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(render_markdown(sorted(records, key=lambda r: r["cell"])))


if __name__ == "__main__":
    main()
