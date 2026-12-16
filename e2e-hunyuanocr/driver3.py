"""GPU session 3 for HunyuanOCR: recheck the final code before the PR.

The code now uses Tencent's XD-RoPE layout and is merged with upstream main.
Session 2 ran the same model code before the merge (its sgl_orig run), so this
run compares with it page by page instead of sending all 1651 pages again.

Put session 2's archive at $WORK/session2.tgz first. Steps, each resumable:
    data      OmniDocBench and the page sets (driver2)
    final     c=1 and c=16 timed rounds, the 16 pages without penalty, then
              Tencent's client on every 6th page (276) and the scorer
    pytest    the CPU unit file and the GPU server file
    cookbook  `sglang serve` and the two examples of the cookbook page
    compare   final against session 2 on the same pages, and both scores

    python driver3.py all
"""

import json
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path

# driver2 reads these when it is imported.
os.environ.setdefault("FULL_EVERY", "6")
os.environ.setdefault("SPEED_ROUNDS", "1:A 16:B")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import driver2 as s2  # noqa: E402
from score import text_distance  # noqa: E402

s1 = s2.s1
WORK, RES, LOGS, REPO, PREDS = s2.WORK, s2.RES, s2.LOGS, s2.REPO, s2.PREDS
say, save_step, load_step, _fmt, _mean = (
    s2.say,
    s2.save_step,
    s2.load_step,
    s2._fmt,
    s2._mean,
)
SESSION2_TGZ = WORK / "session2.tgz"
SESSION2 = WORK / "session2"
OLD = "s2_orig"


def session2():
    """Session 2's orig run: results/sgl_orig.json and preds/sgl_orig/."""
    marker = SESSION2 / ".extracted"
    if not marker.exists():
        if not SESSION2_TGZ.exists():
            raise RuntimeError(f"put session 2's archive at {SESSION2_TGZ}")
        SESSION2.mkdir(parents=True, exist_ok=True)
        with tarfile.open(SESSION2_TGZ) as tar:
            members = [
                m
                for m in tar.getmembers()
                if m.name.lstrip("./").startswith(
                    ("preds/sgl_orig/", "results/sgl_orig.json")
                )
            ]
            tar.extractall(SESSION2, members=members, filter="data")
        marker.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    preds = SESSION2 / "preds/sgl_orig"
    if not any(preds.glob("*.md")):
        raise RuntimeError(f"no session 2 predictions under {preds}")
    link = PREDS / OLD
    if not link.exists():
        PREDS.mkdir(parents=True, exist_ok=True)
        link.symlink_to(preds)
    return json.loads((SESSION2 / "results/sgl_orig.json").read_text())


def code_state():
    head = s2.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]
    ).stdout.strip()
    dirty = s2.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--", "python"]
    ).stdout
    return f"{head} {'clean' if not dirty.strip() else 'MODIFIED'}"


def step_final():
    data = s2.pages()
    image_dir = Path(data["image_dir"])
    old = session2()
    record = s2.resume("final", {"code": code_state()})
    engine = s2.sglang_engine("final")
    try:
        if not engine.start():
            return record
        record["server_info"] = s2.sglang_info(engine)
        s2.wait_scorers("the timed rounds")
        s2.attempt(record, "speed", lambda: s2.speed_rounds(image_dir, data["sets"]))
        s2.attempt(
            record,
            "pages16_none",
            lambda: s2.pages16_round("16 pages, no penalty", 1.0),
        )
        if "pages16_none" in record:
            same = s2.compare_texts(
                record["pages16_none"]["pages"], old["pages16_none"]["pages"]
            )
            record["pages16_vs_session2"] = same
            say(f"  16 pages vs session 2: {same['same_text']}/{same['compared']} same")
        record["engine"] = engine.record
        save_step("final.partial", record)
        # Session 2's answers scored on the same pages, beside the run below.
        if not s2.score_paths(OLD)[1].exists():
            s2.start_scorer(OLD)
        record["full_run"] = s2.official_run("final")
        record["alive_at_end"] = engine.alive()
        s2.start_scorer("final")
    except Exception:
        record["error"] = traceback.format_exc()
        say(record["error"])
    finally:
        engine.stop()
        record["engine"] = engine.record
        if record.get("error") or not engine.record.get("ready"):
            record["log_tail"] = engine.log_text().splitlines()[-80:]
    return record


def page_texts(run_name, names):
    out = {}
    for name in names:
        md = PREDS / run_name / (name.rsplit(".", 1)[0] + ".md")
        if md.exists():
            out[name] = md.read_text(errors="replace")
    return out


def step_compare():
    session2()
    s2.wait_scorers("the comparison", timeout=3600)
    _, _, names = s2.full_set()
    new, old = page_texts("final", names), page_texts(OLD, names)
    both = sorted(set(new) & set(old))
    distances = {name: text_distance(new[name], old[name]) for name in both}
    differ = sorted(((d, n) for n, d in distances.items() if d > 0), reverse=True)
    out = {
        "pages": len(names),
        "compared": len(both),
        "same_text": sum(d == 0 for d in distances.values()),
        "mean_distance": round(_mean(list(distances.values())) or 0, 5),
        "differ": [[name, round(d, 4)] for d, name in differ[:12]],
        "scores": {run: s2.collect_score(run) for run in ("final", OLD)},
    }
    pairs = {}
    for element in ("text_block", "reading_order"):
        pairs[element] = s2.paired(
            s2.per_page("final", element), s2.per_page(OLD, element)
        )
    out["paired_final_minus_session2"] = pairs
    say(f"compare: {out['same_text']}/{out['compared']} pages with the same text")
    return out


STEPS = [
    ("data", s2.step_data),
    ("final", step_final),
    ("pytest", s2.step_pytest),
    ("cookbook", s2.step_cookbook),
    ("compare", step_compare),
]


def _speed_rows(final, lines):
    lines += [
        "| concurrency | pages | s/page | pages/s | output tokens/s |",
        "|---|---|---|---|---|",
    ]
    for concurrency, rnd in (final.get("speed") or {}).items():
        stats = rnd.get("stats") or {}
        lines.append(
            f"| {concurrency} | {stats.get('ok')}/{stats.get('pages')} | {stats.get('avg_latency_s')} "
            f"| {stats.get('pages_per_s')} | {stats.get('tokens_per_s')} |"
        )


def write_summary():
    env = (WORK / "env.txt").read_text() if (WORK / "env.txt").exists() else ""
    final = load_step("final") or load_step("final.partial") or {}
    lines = [
        "# HunyuanOCR on sglang, GPU session 3 (final code)",
        "",
        "```",
        env.strip(),
        "```",
        "",
    ]
    engine = final.get("engine") or {}
    lines.append(f"- code: {final.get('code')}")
    lines.append(
        f"- server: ready {engine.get('ready')}, start-up {engine.get('startup_s')}s, "
        f"GPU {engine.get('gpu_used_mib')} MiB, {final.get('server_info')}"
    )
    for key in ("error", "speed_error", "pages16_none_error"):
        if final.get(key):
            lines.append(f"- {key}: {final[key].strip().splitlines()[-1][:300]}")
    lines += [
        "",
        "## Speed (Tencent's speed setup: max_tokens 8000, greedy, no penalty)",
        "",
    ]
    _speed_rows(final, lines)
    same = final.get("pages16_vs_session2") or {}
    lines += [
        "",
        f"16 pages without penalty, same text as session 2: {same.get('same_text')}/{same.get('compared')}, differ {same.get('differ')}",
    ]
    full = final.get("full_run") or {}
    lines += [
        "",
        "## Every 6th OmniDocBench page, Tencent's client",
        "",
        f"- run: {json.dumps({k: v for k, v in full.items() if k not in ('cmd', 'first_errors')})}",
    ]
    if full.get("first_errors"):
        lines.append(f"- first errors: {full['first_errors']}")
    compare = load_step("compare") or {}
    if compare:
        lines.append(
            f"- same text as session 2 on {compare.get('same_text')}/{compare.get('compared')} pages, "
            f"mean distance {compare.get('mean_distance')}, most different {compare.get('differ')}"
        )
        lines += [
            "",
            "| run | text edit | formula edit | TEDS | TEDS-S | reading order |",
            "|---|---|---|---|---|---|",
        ]
        for run, score in (compare.get("scores") or {}).items():
            lines.append(
                f"| {run} | {_fmt(score.get('text_edit'))} | {_fmt(score.get('formula_edit'))} | {_fmt(score.get('table_teds'))} "
                f"| {_fmt(score.get('table_teds_s'))} | {_fmt(score.get('reading_order_edit'))} |"
            )
        lines += [
            "",
            f"paired final - session 2: {json.dumps(compare.get('paired_final_minus_session2'))}",
        ]
    pytest = load_step("pytest") or {}
    lines += ["", "## pytest", ""]
    for key in ("unit", "server"):
        rec = pytest.get(key) or {}
        lines.append(
            f"- {key}: exit {rec.get('exit_code')}, {rec.get('summary')} {rec.get('failures') or ''}"
        )
    cookbook = load_step("cookbook") or {}
    lines += ["", "## Cookbook", "", f"- server: {cookbook.get('engine')}"]
    for name, rec in (cookbook.get("examples") or {}).items():
        lines += [
            "",
            f"### {name}: exit {rec.get('exit_code')}",
            "",
            "```",
            (rec.get("stdout") or "").rstrip(),
            "```",
        ]
        if rec.get("exit_code"):
            lines += ["```", (rec.get("stderr") or "")[-1500:], "```"]
    for name, _ in STEPS:
        rec = load_step(name) or {}
        if rec.get("step_error"):
            lines += [
                "",
                f"step {name} error: {rec['step_error'].strip().splitlines()[-1][:300]}",
            ]
    (RES / "SUMMARY3.md").write_text("\n".join(lines) + "\n")


def pack():
    with tarfile.open(WORK / "results3.tgz", "w:gz") as tar:
        for path in (RES, LOGS, PREDS / "final", WORK / "env.txt", WORK / "run.out"):
            if path.exists():
                tar.add(path, arcname=str(path.relative_to(WORK)))
        for run_name in ("final", OLD):
            for path in (s2.SCORES / run_name).glob("**/*"):
                if path.is_file() and path.name.endswith(
                    (
                        "config.yaml",
                        "scorer.log",
                        "_metric_result.json",
                        "_run_summary.json",
                        "_per_page_edit.json",
                    )
                ):
                    tar.add(path, arcname=str(path.relative_to(WORK)))


def main():
    for path in (RES, LOGS, PREDS, s2.SCORES):
        path.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["all"]
    names = [name for name, _ in STEPS]
    unknown = [name for name in wanted if name not in names + ["all", "summary"]]
    if unknown:
        raise SystemExit(
            f"unknown step(s) {unknown}; choose from {names + ['summary']}"
        )
    for name, fn in STEPS:
        if "all" not in wanted and name not in wanted:
            continue
        if s1.step_done(name) and not (s1.FORCE and name in wanted):
            say(f"step {name}: already done, skipped")
            continue
        say(f"step {name}: start")
        start = time.time()
        try:
            data = fn()
        except Exception:
            data = dict(load_step(name) or {}, step_error=traceback.format_exc())
            say(f"step {name} failed:\n{data['step_error']}")
        data["step_seconds"] = round(time.time() - start, 1)
        save_step(name, data)
        say(f"step {name}: done in {data['step_seconds']}s")
        write_summary()
    write_summary()
    pack()
    say(f"summary: {RES / 'SUMMARY3.md'}; archive: {WORK / 'results3.tgz'}")


if __name__ == "__main__":
    main()
