"""Render one model's record of the MI35x fixed-length benchmark as markdown.

The record is a list with one entry per server cell, as
``fixed_length_bench_common`` writes it: the cell's GSM8K gate and the
``bench_serving`` result of each (ISL, OSL, concurrency) point it ran.
Standard library only.
"""

import html
import shlex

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


def _server_words(record: dict) -> list:
    """The env assignments, then one word per option with its values."""
    words = [f"{k}={shlex.quote(v)}" for k, v in record["server_env"].items()]
    options = []
    for arg in record["server_args"]:
        if arg.startswith("--") or not options:
            options.append([arg])
        else:
            options[-1].append(arg)
    return words + [shlex.join(option) for option in options]


def _config_block(records: list) -> str:
    """The server command, collapsed: what every cell shares as one command,
    then one line per cell with what only it adds."""
    words = {record["cell"]: _server_words(record) for record in records}
    shared = [
        word
        for word in words[records[0]["cell"]]
        if all(word in other for other in words.values())
    ]
    command = f"sglang serve --model-path {shlex.quote(records[0]['model'])}"
    lines = [
        " \\\n  ".join(
            [word for word in shared if not word.startswith("--")]
            + [command]
            + [word for word in shared if word.startswith("--")]
        )
    ]
    if any(word not in shared for cell_words in words.values() for word in cell_words):
        width = max(len(cell) for cell in words)
        lines.append("# Each server adds these env vars and flags:")
        lines += [
            f"# {cell.ljust(width)}  "
            + " ".join(word for word in cell_words if word not in shared)
            for cell, cell_words in words.items()
        ]
    text = html.escape("\n".join(lines), quote=False)
    # <pre> after a blank line is a raw HTML block, so only HTML needs escaping.
    return (
        "\n<details><summary>Server command</summary>\n\n"
        f"<pre>\n{text}\n</pre>\n\n</details>\n"
    )


def _server_order(record: dict) -> tuple:
    """By the cell's lowest concurrency, so tp4-c8 sorts before tp4-c16."""
    concs = [point["conc"] for point in record.get("points", [])]
    return (min(concs, default=0), record["cell"])


def render_markdown(records: list) -> str:
    """The GSM8K gate and the command of each server, then one table per
    workload with every concurrency, whichever server cell measured it."""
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
    by_server = sorted(records, key=_server_order)
    out += [_server_line(record) for record in by_server]
    out.append(_config_block(by_server))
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
