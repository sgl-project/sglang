"""GPU session 2 for HunyuanOCR on sglang: OmniDocBench accuracy, speed, vLLM.

Accuracy uses Tencent's own client (inference/vLLM/batch_infer.py) and the
OmniDocBench scorer, so only the server differs between the rows of the table.

Steps are independent and resumable: a finished step leaves results/<step>.json
and is skipped on a restart. FORCE=1 reruns the named steps. A restarted
server step keeps the checks it finished and sends only the pages without an
answer. FULL_EVERY=6 sends every 6th page (276) instead of all 1651.

    python driver2.py all
    FORCE=1 python driver2.py sgl_orig score
"""

import base64
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import driver as s1  # noqa: E402
from score import text_distance  # noqa: E402

WORK, RES, LOGS, REPO = s1.WORK, s1.RES, s1.LOGS, s1.REPO
PORT, URL, PY, FORCE, FAKE_SERVER = s1.PORT, s1.URL, s1.PY, s1.FORCE, s1.FAKE_SERVER
say, run, save_step, load_step = s1.say, s1.run, s1.save_step, s1.load_step
_fmt, _mean = s1._fmt, s1._mean

BENCH = WORK / "bench"
PREDS = WORK / "preds"
SCORES = WORK / "scores"
PAGES16 = WORK / "pages16"
TENCENT = Path(os.environ.get("TENCENT_DIR", str(BENCH / "HunyuanOCR")))
OMNI = Path(os.environ.get("OMNI_CODE_DIR", str(BENCH / "OmniDocBench")))
EVAL_PY = Path(os.environ.get("EVAL_PY", str(BENCH / "eval-venv/bin/python")))
TENCENT_URL = "https://github.com/Tencent-Hunyuan/HunyuanOCR.git"
TENCENT_SHA = "1ef4179e53cf860f7e6fd8276a292e5d05b3e927"
OMNI_URL = "https://github.com/opendatalab/OmniDocBench.git"
OMNI_SHA = "ae0617a6d15daadc7f80ccb26dfee7f25503bca3"
OMNI_DATASET = "opendatalab/OmniDocBench"

SERVED = "tencent/HunyuanOCR"
# doc_parse of inference/utils/tasks.py; step_data checks it against that file.
DOC_PROMPT = (
    "提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，"
    "表格用html格式表达，文档中公式用latex格式表示，按照阅读顺序组织进行解析。"
)
PENALTY = 1.08
PAGES16_MAX_TOKENS = int(os.environ.get("PAGES16_MAX_TOKENS", "1536"))
# Pages past the 4096-token prefill chunk: 13 moderate pages and 3 of these.
LARGE_PAGE_PIXELS = (5_000_000, 9_000_000)
PROBE_CASES = ("text_only", "dense_page", "scattered_spot")
# "concurrency:page set"; the sets are disjoint so no round hits the prefix cache.
SPEED_ROUNDS = os.environ.get("SPEED_ROUNDS", "1:A 16:B 64:C").split()
FULL_CONCURRENCY = int(os.environ.get("FULL_CONCURRENCY", "64"))
FULL_LIMIT = int(os.environ.get("FULL_LIMIT", "0"))
FULL_EVERY = int(os.environ.get("FULL_EVERY", "1"))
# The 1651 pages took about 3 hours on a 4090 at 32768 max tokens.
FULL_TIMEOUT = int(os.environ.get("FULL_TIMEOUT", "21600"))
VLLM_VERSIONS = os.environ.get("VLLM_VERSIONS", "0.35.0 0.28.0").split()
READY_TIMEOUT = s1.READY_TIMEOUT
SMALL_POOL_TOKENS = 24000


def vllm_run_name(version):
    return "vllm" + version.replace(".", "")


# ----------------------------------------------------------------------------
# Servers
# ----------------------------------------------------------------------------


class Engine:
    def __init__(self, name, cmd, ready_text="", env=None):
        self.name = name
        self.cmd = [str(part) for part in cmd]
        self.ready_text = ready_text
        self.env = dict(os.environ, **(env or {}))
        self.log_path = LOGS / f"{name}.log"
        self.proc = None
        self.record = {"name": name, "cmd": " ".join(self.cmd)}

    def start(self):
        if not s1.port_free():
            raise RuntimeError(f"port {PORT} is busy before {self.name}")
        if not s1.wait_gpu_idle():
            raise RuntimeError(f"the GPU still holds memory before {self.name}")
        say(f"launch {self.name}: {self.record['cmd']}")
        log = open(self.log_path, "w")
        start = time.time()
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=str(WORK),
            env=self.env,
            start_new_session=True,
        )
        while time.time() - start < READY_TIMEOUT:
            if self.proc.poll() is not None:
                return self._failed(f"exited with {self.proc.returncode}")
            if self.ready_text in self.log_text() and self._healthy():
                break
            time.sleep(2)
        else:
            self.stop()
            return self._failed(f"not ready after {READY_TIMEOUT}s")
        self.record["ready"] = True
        self.record["startup_s"] = round(time.time() - start, 1)
        self.record["gpu_used_mib"] = s1.gpu_used_mib()
        say(
            f"{self.name} ready in {self.record['startup_s']}s, GPU {self.record['gpu_used_mib']} MiB"
        )
        return True

    def _healthy(self):
        try:
            return requests.get(URL + "/health", timeout=10).status_code == 200
        except requests.RequestException:
            return False

    def _failed(self, why):
        self.record["ready"] = False
        self.record["launch_error"] = why
        self.record["log_tail"] = self.log_text().splitlines()[-60:]
        say(f"{self.name} did not start: {why}")
        for line in self.record["log_tail"][-25:]:
            say("    " + line[:300])
        return False

    def log_text(self):
        try:
            return self.log_path.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def get_json(self, path):
        try:
            return requests.get(URL + path, timeout=30).json()
        except Exception as e:
            return {"error": repr(e)}

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is None:
            return
        self.record["gpu_used_mib_end"] = s1.gpu_used_mib() if self.alive() else None
        pgid = self.proc.pid
        for sig, wait in ((signal.SIGTERM, 40), (signal.SIGKILL, 20)):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.time() + wait
            while time.time() < deadline and self.proc.poll() is None:
                time.sleep(1)
            if self.proc.poll() is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
        deadline = time.time() + 60
        while time.time() < deadline and not s1.port_free():
            time.sleep(1)
        s1.wait_gpu_idle()


def sglang_engine(name, extra=()):
    if FAKE_SERVER:
        return Engine(name, [PY, FAKE_SERVER, "--port", PORT], ready_text="fired up")
    cmd = [PY, "-m", "sglang.launch_server", "--model-path", s1.MODEL_ID]
    cmd += ["--served-model-name", SERVED, "--host", "127.0.0.1", "--port", PORT]
    cmd += ["--enable-cache-report", *extra]
    return Engine(name, cmd, ready_text="fired up and ready to roll")


def vllm_engine(name, venv):
    if FAKE_SERVER:
        return Engine(name, [PY, FAKE_SERVER, "--port", PORT], ready_text="fired up")
    # The flags of inference/vLLM/serve.sh in Tencent's repository.
    cmd = [venv / "bin/vllm", "serve", s1.SNAPSHOT, "--served-model-name", SERVED]
    cmd += ["--host", "127.0.0.1", "--port", PORT, "-tp", "1"]
    cmd += ["--limit-mm-per-prompt", '{"image":4,"video":0}', "--trust-remote-code"]
    # serve.sh uses 131072; a 24 GB card fits about 109k, so VLLM_MAX_LEN can lower it.
    max_len = os.environ.get("VLLM_MAX_LEN", "131072")
    cmd += ["--gpu-memory-utilization", "0.9", "--max-model-len", max_len]
    cmd += ["--max-num-batched-tokens", max_len, *os.environ.get("VLLM_EXTRA", "").split()]
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    return Engine(name, cmd, env=env)


def sglang_info(engine):
    info = engine.get_json("/server_info")
    (LOGS / f"{engine.name}.server_info.json").write_text(json.dumps(info, indent=1))
    keep = (
        "mem_fraction_static",
        "max_total_num_tokens",
        "attention_backend",
        "version",
    )
    out = {key: info[key] for key in keep if key in info}
    states = info.get("internal_states") or []
    if states and isinstance(states[0], dict) and "max_total_num_tokens" in states[0]:
        out.setdefault("max_total_num_tokens", states[0]["max_total_num_tokens"])
    return out


# ----------------------------------------------------------------------------
# Pages and requests
# ----------------------------------------------------------------------------


def pages():
    return json.loads((BENCH / "pages.json").read_text())


def image_part(path):
    mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def bench_body(path):
    """The request of docs/benchmark.md in Tencent's repository."""
    content = [image_part(path), {"type": "text", "text": DOC_PROMPT}]
    payload = {
        "model": SERVED,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 8000,
        "top_k": 1,
    }
    return json.dumps(payload).encode()


def official_body(paths, prompt, max_tokens, penalty, logprobs=False):
    """The request of Tencent's client: an empty system turn, images, task prompt."""
    content = [image_part(path) for path in paths] + [{"type": "text", "text": prompt}]
    payload = {
        "model": SERVED,
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": max_tokens,
        "repetition_penalty": penalty,
        "skip_special_tokens": True,
    }
    if logprobs:
        payload.update(logprobs=True, top_logprobs=5)
    return json.dumps(payload).encode()


_thread = threading.local()


def post_chat(body, timeout=1800):
    if "session" not in _thread.__dict__:
        _thread.session = requests.Session()
    start = time.time()
    try:
        resp = _thread.session.post(
            URL + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
    except requests.RequestException as e:
        return {
            "status": None,
            "error": repr(e)[:300],
            "seconds": round(time.time() - start, 3),
        }
    record = {"status": resp.status_code, "seconds": round(time.time() - start, 3)}
    if resp.status_code != 200:
        record["error"] = resp.text[:500]
        return record
    try:
        answer = resp.json()
        choice = answer["choices"][0]
        choice["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        return dict(record, status=None, error="unreadable answer: " + resp.text[:300])
    usage = answer.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    record.update(
        text=choice["message"].get("content") or "",
        finish=choice.get("finish_reason"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cached_tokens=details.get("cached_tokens"),
    )
    steps = (choice.get("logprobs") or {}).get("content")
    if steps:
        record["steps"] = [
            {
                "token": step.get("token"),
                "logprob": step.get("logprob"),
                "top": [
                    [t.get("token"), t.get("logprob")]
                    for t in step.get("top_logprobs") or []
                ],
            }
            for step in steps
        ]
    return record


def _percentile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, int(share * len(values)))] if values else None


def run_round(label, names, concurrency, body_of):
    """Send one request per page; the bodies are built before the clock starts."""
    bodies = [body_of(name) for name in names]
    start = time.time()
    if concurrency == 1:
        records = [post_chat(body) for body in bodies]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            records = list(pool.map(post_chat, bodies))
    wall = time.time() - start
    ok = [record for record in records if record.get("status") == 200]
    tokens = sum(record.get("completion_tokens") or 0 for record in ok)
    finishes = {}
    for record in ok:
        finishes[str(record.get("finish"))] = (
            finishes.get(str(record.get("finish")), 0) + 1
        )
    stats = {
        "pages": len(names),
        "ok": len(ok),
        "concurrency": concurrency,
        "wall_s": round(wall, 2),
        "avg_latency_s": round(_mean([record["seconds"] for record in ok]) or 0, 3),
        "p50_latency_s": _percentile([record["seconds"] for record in ok], 0.5),
        "p90_latency_s": _percentile([record["seconds"] for record in ok], 0.9),
        "pages_per_s": round(len(ok) / max(wall, 1e-6), 3),
        "completion_tokens": tokens,
        "tokens_per_s": round(tokens / max(wall, 1e-6), 1),
        "prompt_tokens": sum(record.get("prompt_tokens") or 0 for record in ok),
        "cached_tokens": sum(record.get("cached_tokens") or 0 for record in ok),
        "finish": finishes,
    }
    say(
        f"  {label}: {stats['ok']}/{stats['pages']} ok, c={concurrency}, wall {stats['wall_s']}s, "
        f"{stats['avg_latency_s']} s/page, {stats['pages_per_s']} pages/s, "
        f"{stats['tokens_per_s']} tokens/s, finish {finishes}"
    )
    errors = [record.get("error") for record in records if record.get("status") != 200]
    if errors:
        say(f"  {label}: first error: {str(errors[0])[:300]}")
        stats["first_error"] = str(errors[0])[:500]
    return {"stats": stats, "pages": dict(zip(names, records))}


def compare_texts(mine, base):
    """How many pages have the same text in two rounds over the same pages."""
    rows = {}
    for name, record in mine.items():
        other = base.get(name) or {}
        if record.get("status") != 200 or other.get("status") != 200:
            continue
        rows[name] = text_distance(record["text"], other["text"])
    differ = sorted(((d, name) for name, d in rows.items() if d > 0), reverse=True)
    return {
        "compared": len(rows),
        "same_text": sum(d == 0 for d in rows.values()),
        "mean_distance": round(_mean(list(rows.values())) or 0, 5),
        "differ": [[name, d] for d, name in differ[:12]],
    }


def speed_rounds(image_dir, sets):
    out = {}
    for spec in SPEED_ROUNDS:
        concurrency, set_name = spec.split(":")
        names = sets[set_name]
        out[concurrency] = run_round(
            f"speed c={concurrency} set {set_name}",
            names,
            int(concurrency),
            lambda name: bench_body(image_dir / name),
        )
        out[concurrency]["set"] = set_name
    return out


# ----------------------------------------------------------------------------
# Tencent's client and the OmniDocBench scorer
# ----------------------------------------------------------------------------


def full_set():
    """Every FULL_EVERY-th page: an image folder and the ground truth of its pages."""
    data = pages()
    names = data["names"][::FULL_EVERY]
    if FULL_EVERY == 1:
        return data["image_dir"], data["gt_json"], names
    base = BENCH / f"every{FULL_EVERY}"
    image_dir, gt_json = base / "images", base / "OmniDocBench.json"
    if not gt_json.exists():
        image_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            if not (image_dir / name).is_symlink():
                (image_dir / name).symlink_to(Path(data["image_dir"]) / name)
        keep = set(names)
        gt = [
            page
            for page in json.loads(Path(data["gt_json"]).read_text())
            if os.path.basename(page["page_info"]["image_path"]) in keep
        ]
        gt_json.write_text(json.dumps(gt, ensure_ascii=False))
    return str(image_dir), str(gt_json), names


def answered(out_dir, names):
    """Pages with a non-empty .md, the test batch_infer.py uses to skip a page."""
    out = set()
    for name in names:
        md = out_dir / (name.rsplit(".", 1)[0] + ".md")
        if md.exists() and md.stat().st_size > 0:
            out.add(name)
    return out


def official_run(run_name):
    """Tencent's batch client over the page set, one .md per page."""
    image_dir, _, names = full_set()
    out_dir = PREDS / run_name
    if out_dir.exists() and FORCE:
        out_dir.rename(
            out_dir.with_name(f"{run_name}.{time.strftime('%H%M%S', time.gmtime())}")
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    # The client skips pages that already have an answer, so a restart resumes.
    before = answered(out_dir, names)
    cmd = [PY, str(TENCENT / "inference/vLLM/batch_infer.py")]
    cmd += ["--image-dir", image_dir, "--out-dir", str(out_dir)]
    cmd += ["--host", "127.0.0.1", "--ports", str(PORT), "--model", SERVED]
    cmd += ["--task-type", "doc_parse", "--max-tokens", "32768"]
    cmd += ["--concurrency", str(FULL_CONCURRENCY)]
    if FULL_LIMIT:
        cmd += ["--limit", str(FULL_LIMIT)]
    say("run " + " ".join(cmd))
    start = time.time()
    timed_out = False
    with open(LOGS / f"client_{run_name}.log", "w") as log:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        timer = threading.Timer(FULL_TIMEOUT, proc.kill)
        timer.start()
        for line in proc.stdout:
            log.write(line)
            if line.startswith(("[info]", "[done]")) or "00/" in line or "ERR" in line:
                say("  client: " + line.strip()[:300])
        code = proc.wait()
        timed_out = not timer.is_alive()
        timer.cancel()
    wall = time.time() - start
    rows = []
    results = out_dir / "results.jsonl"
    if results.exists():
        rows = [
            json.loads(line)
            for line in results.read_text().splitlines()
            if line.strip()
        ]
    keep = set(names)
    rows = [row for row in rows if row.get("image") in keep]
    done = {row["image"]: row for row in rows if row.get("ok")}
    errors = [row for row in rows if not row.get("ok") and row["image"] not in done]
    markdown = answered(out_dir, names)
    record = {
        "cmd": " ".join(cmd),
        "exit_code": code,
        "timed_out": timed_out,
        "wall_s": round(wall, 1),
        "page_set": f"every {FULL_EVERY}th page",
        "answered_before": len(before),
        "ok": len(done),
        "errors": len(errors),
        "first_errors": [
            f"{row['image']}: {row.get('error')}"[:300] for row in errors[:5]
        ],
        "early_stopped": sum(bool(row.get("early_stopped")) for row in done.values()),
        "normalized": sum(
            bool(row.get("normalize_doc_parse_markdown")) for row in done.values()
        ),
        "avg_latency_s": round(
            _mean([row["latency"] for row in done.values()]) or 0, 2
        ),
        "pages_per_s": round(len(markdown - before) / max(wall, 1e-6), 3),
        "markdown_files": len(markdown),
        "gt_pages": len(names),
        "gt_pages_without_markdown": len(names) - len(markdown),
    }
    say(f"  {run_name}: {json.dumps({k: v for k, v in record.items() if k != 'cmd'})}")
    return record


SCORE_CONFIG = """end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
      - Edit_dist
    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: {workers}
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: {gt}
    prediction:
      data_path: {pred}
    match_method: quick_match
    match_workers: {workers}
    quick_match_truncated_timeout_sec: 300
    match_timeout_sec: 420
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""


def score_paths(run_name):
    base = SCORES / run_name
    stem = base / "result" / f"{run_name}_quick_match"
    return base, Path(f"{stem}_run_summary.json"), Path(f"{stem}_metric_result.json")


def scorer_alive(run_name):
    pid_file = SCORES / run_name / "pid"
    if not pid_file.exists():
        return False
    try:
        # A finished child stays a zombie until reaped; reap it if it is ours.
        pid = int(pid_file.read_text())
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return False
        except ChildProcessError:
            pass
        os.kill(pid, 0)
        return True
    except (ValueError, ProcessLookupError, PermissionError):
        return False


def ground_truth_for(run_name):
    """The page set's ground truth, or only the pages sent in a limited run."""
    _, gt_json, _ = full_set()
    if not FULL_LIMIT:
        return gt_json
    have = {path.stem for path in (PREDS / run_name).glob("*.md")}
    subset = [
        page
        for page in json.loads(Path(gt_json).read_text())
        if os.path.basename(page["page_info"]["image_path"]).rsplit(".", 1)[0] in have
    ]
    path = SCORES / run_name / "gt_subset.json"
    path.write_text(json.dumps(subset, ensure_ascii=False))
    return str(path)


def start_scorer(run_name):
    """The scorer only needs CPUs, so it runs beside the next GPU step."""
    base, summary, _ = score_paths(run_name)
    if base.exists() and FORCE:
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    workers = max(2, min(8, (os.cpu_count() or 4) // 3))
    config = SCORE_CONFIG.format(
        gt=ground_truth_for(run_name), pred=PREDS / run_name, workers=workers
    )
    (base / "config.yaml").write_text(config)
    env = dict(os.environ, PYTHONPATH=str(OMNI))
    log = open(base / "scorer.log", "w")
    proc = subprocess.Popen(
        [str(EVAL_PY), str(OMNI / "pdf_validation.py"), "--config", "config.yaml"],
        cwd=str(base),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (base / "pid").write_text(str(proc.pid))
    say(f"scorer for {run_name} started, pid {proc.pid}, {workers} workers")


def wait_scorers(why, timeout=5400):
    """Timed rounds must not share the CPUs with a scorer."""
    deadline = time.time() + timeout
    waited = False
    while time.time() < deadline:
        running = [path.name for path in SCORES.glob("*") if scorer_alive(path.name)]
        if not running:
            break
        if not waited:
            say(f"waiting for the scorer of {running} before {why}")
            waited = True
        time.sleep(10)


def collect_score(run_name):
    _, summary_path, metric_path = score_paths(run_name)
    if not summary_path.exists() or not metric_path.exists():
        log = SCORES / run_name / "scorer.log"
        tail = (
            log.read_text(errors="replace").splitlines()[-15:] if log.exists() else []
        )
        return {"error": "no result files", "log_tail": tail}
    summary = json.loads(summary_path.read_text())
    metric = json.loads(metric_path.read_text())
    notebook = summary["notebook_metric_summary"]["metrics"]

    def by_prefix(element, prefix):
        table = metric[element]["page"].get("Edit_dist") or {}
        return {
            key[len(prefix) :]: value
            for key, value in table.items()
            if key.startswith(prefix)
        }

    match = summary.get("stage_execution", {}).get("page_match", {})
    out = {
        "text_edit": notebook["text_block_Edit_dist"]["notebook_value"],
        "formula_edit": metric["display_formula"]["all"]["Edit_dist"].get(
            "ALL_page_avg"
        ),
        "table_teds": notebook["table_TEDS"]["notebook_value"],
        "table_teds_s": notebook["table_TEDS_structure_only"]["notebook_value"],
        "reading_order_edit": notebook["reading_order_Edit_dist"]["notebook_value"],
        "pages": {
            key: (value.get("Edit_dist") or value.get("TEDS") or {}).get("ALL")
            for key, value in summary["page_denominators"].items()
        },
        "reading_order_by_layout": by_prefix("reading_order", "layout: "),
        "text_by_source": by_prefix("text_block", "data_source: "),
        "text_by_language": by_prefix("text_block", "language: "),
        "match_fallbacks": {
            key: value.get("count")
            for key, value in (match.get("fallbacks") or {}).items()
        },
    }
    return out


def per_page(run_name, element):
    stem = (
        SCORES
        / run_name
        / "result"
        / f"{run_name}_quick_match_{element}_per_page_edit.json"
    )
    return json.loads(stem.read_text()) if stem.exists() else {}


def paired(first, second, seed=0, rounds=2000):
    """Per-page difference first - second with a bootstrap interval of its mean."""
    names = sorted(set(first) & set(second))
    diffs = [first[name] - second[name] for name in names]
    if not diffs:
        return None
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(rounds)
    )
    return {
        "pages": len(diffs),
        "mean_first": round(_mean([first[name] for name in names]), 5),
        "mean_second": round(_mean([second[name] for name in names]), 5),
        "mean_diff": round(sum(diffs) / len(diffs), 5),
        "ci95": [
            round(means[int(0.025 * rounds)], 5),
            round(means[int(0.975 * rounds)], 5),
        ],
        "first_lower": sum(d < 0 for d in diffs),
        "second_lower": sum(d > 0 for d in diffs),
        "equal": sum(d == 0 for d in diffs),
    }


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------


def must(cmd, timeout, cwd=None, log=None):
    out = run([str(part) for part in cmd], timeout=timeout, cwd=cwd)
    if log:
        (LOGS / log).write_text(out.stdout + "\n" + out.stderr)
    if out.returncode != 0:
        raise RuntimeError(
            f"{' '.join(str(p) for p in cmd)[:200]}\n{(out.stdout + out.stderr)[-1500:]}"
        )
    return out.stdout


def clone_at(path, url, sha, keep):
    """Only the folders in `keep`, at one fixed commit."""
    if not (path / ".git").exists():
        must(
            [
                "git",
                "clone",
                "--quiet",
                "--filter=blob:none",
                "--no-checkout",
                url,
                path,
            ],
            900,
        )
        must(["git", "-C", path, "sparse-checkout", "set", *keep], 120)
    must(["git", "-C", path, "checkout", "--quiet", "--detach", sha], 900)
    head = must(["git", "-C", path, "rev-parse", "HEAD"], 60).strip()
    if head != sha:
        raise RuntimeError(f"{path} is at {head}, wanted {sha}")
    return sha


def dataset_dir():
    override = os.environ.get("OMNIDOC_DIR")
    if override:
        return Path(override)
    code = (
        "from huggingface_hub import snapshot_download;"
        f"print(snapshot_download({OMNI_DATASET!r}, repo_type='dataset',"
        "allow_patterns=['OmniDocBench.json', 'images/*']))"
    )
    return Path(
        must([PY, "-c", code], 3600, log="dataset_download.log")
        .strip()
        .splitlines()[-1]
    )


def build_page_sets(root):
    image_dir, gt_json = root / "images", root / "OmniDocBench.json"
    meta, missing = {}, []
    for page in json.loads(gt_json.read_text()):
        info = page["page_info"]
        name = os.path.basename(info["image_path"])
        if not (image_dir / name).exists():
            missing.append(name)
            continue
        attribute = info.get("page_attribute") or {}
        meta[name] = {
            "w": info.get("width") or 0,
            "h": info.get("height") or 0,
            "source": str(attribute.get("data_source")),
            "language": str(attribute.get("language")),
            "layout": str(attribute.get("layout")),
        }
    names = sorted(meta)

    def pixels(name):
        return meta[name]["w"] * meta[name]["h"]

    # Residues that never meet: A is 0 mod 24, B is 6 mod 12, C is 3 mod 6.
    sets = {
        "A": [name for i, name in enumerate(names) if i % 24 == 0],
        "B": [name for i, name in enumerate(names) if i % 12 == 6],
        "C": [name for i, name in enumerate(names) if i % 6 == 3],
        "largest": sorted(names, key=pixels, reverse=True)[:5],
    }
    # transformers decodes about 35 tokens a second: keep most of its pages moderate.
    by_source = {}
    for name in names:
        if pixels(name) <= 4_000_000:
            by_source.setdefault(meta[name]["source"], []).append(name)
    picked = []
    for position in (0.0, 0.5, 0.25, 0.75):
        for source in sorted(by_source):
            group = by_source[source]
            name = group[min(len(group) - 1, int(position * len(group)))]
            if name not in picked and len(picked) < 13:
                picked.append(name)
    low, high = LARGE_PAGE_PIXELS
    large = sorted((name for name in names if low < pixels(name) <= high), key=pixels)
    large_picked = []
    for position in (0.25, 0.5, 1.0):
        if large:
            name = large[min(len(large) - 1, int(position * len(large)))]
            if name not in large_picked:
                large_picked.append(name)
    sets["pages16"] = picked + large_picked
    sets["pages16_large"] = large_picked
    return {
        "image_dir": str(image_dir),
        "gt_json": str(gt_json),
        "names": names,
        "missing_images": missing,
        "meta": meta,
        "sets": sets,
    }


def pages16_max_tokens(data, name):
    # A long prompt slows transformers down: half the answer budget on large pages.
    large = name in data["sets"]["pages16_large"]
    return PAGES16_MAX_TOKENS // 2 if large else PAGES16_MAX_TOKENS


def write_pages16(data):
    """The 16 pages as a manifest that hf_ref.py reads."""
    if PAGES16.exists():
        shutil.rmtree(PAGES16)
    PAGES16.mkdir(parents=True)
    cases = []
    for name in data["sets"]["pages16"]:
        (PAGES16 / name).symlink_to(Path(data["image_dir"]) / name)
        cases.append(
            {
                "name": name,
                "images": [name],
                "sizes": [[data["meta"][name]["w"], data["meta"][name]["h"]]],
                "prompt": DOC_PROMPT,
                "max_tokens": pages16_max_tokens(data, name),
                "gt_text": "",
                "gt_lines": [],
                "order_free": True,
            }
        )
    (PAGES16 / "manifest.json").write_text(
        json.dumps({"cases": cases}, ensure_ascii=False)
    )


def step_data():
    for path in (BENCH, PREDS, SCORES):
        path.mkdir(parents=True, exist_ok=True)
    out = {}
    if "TENCENT_DIR" not in os.environ:
        out["tencent_client"] = clone_at(
            TENCENT, TENCENT_URL, TENCENT_SHA, ["inference"]
        )
    if "OMNI_CODE_DIR" not in os.environ:
        keep = ["src", "metrics", "configs", "tools"]
        out["omnidocbench_code"] = clone_at(OMNI, OMNI_URL, OMNI_SHA, keep)
    tasks = (TENCENT / "inference/utils/tasks.py").read_text()
    if DOC_PROMPT not in tasks:
        raise RuntimeError(
            "the doc_parse prompt of this script is not the one in tasks.py"
        )
    if not EVAL_PY.exists():
        venv = EVAL_PY.parent.parent
        must(["uv", "venv", "--python", "3.10", "--managed-python", venv], 900)
        must(
            ["uv", "pip", "install", "--python", EVAL_PY, "-e", OMNI],
            1800,
            log="eval_env.log",
        )
    check = f"import sys; sys.path.insert(0, {str(OMNI)!r}); import src.core.pipeline"
    must([EVAL_PY, "-c", check], 300)
    say("scorer environment ready")
    root = dataset_dir()
    data = build_page_sets(root)
    (BENCH / "pages.json").write_text(json.dumps(data, ensure_ascii=False))
    write_pages16(data)
    out.update(
        dataset=str(root),
        pages=len(data["names"]),
        missing_images=len(data["missing_images"]),
        sets={key: len(value) for key, value in data["sets"].items()},
        sources=sorted({item["source"] for item in data["meta"].values()}),
        largest=[
            [n, data["meta"][n]["w"], data["meta"][n]["h"]]
            for n in data["sets"]["largest"]
        ],
        pages16=[
            [n, data["meta"][n]["w"], data["meta"][n]["h"], data["meta"][n]["source"]]
            for n in data["sets"]["pages16"]
        ],
        pages16_large=data["sets"]["pages16_large"],
    )
    say(
        f"dataset: {out['pages']} pages, sets {out['sets']}, missing images {out['missing_images']}"
    )
    out["synthetic"] = s1.step_images()
    return out


def pages16_round(label, penalty):
    data = pages()
    image_dir = Path(data["image_dir"])
    return run_round(
        label,
        data["sets"]["pages16"],
        1,
        lambda name: official_body(
            [image_dir / name], DOC_PROMPT, pages16_max_tokens(data, name), penalty
        ),
    )


def probe_round():
    """The session-1 cases that differed under repetition_penalty, with logprobs."""
    cases = {
        case["name"]: case for case in s1.manifest() if case["name"] in PROBE_CASES
    }
    out = {}
    for name, case in cases.items():
        paths = [s1.IMAGES / image for image in case["images"]]
        for label, penalty in (("none", 1.0), ("penalty", PENALTY)):
            body = official_body(
                paths, case["prompt"], case["max_tokens"], penalty, logprobs=True
            )
            out[f"{name}/{label}"] = post_chat(body)
    return out


# Checks that a restarted server step keeps from results/<name>.partial.json.
RESUMABLE = ("speed", "batching", "largest", "probe", "pages16_penalty", "pages16_none")


def resume(name, record):
    earlier = {} if FORCE else (load_step(f"{name}.partial") or {})
    keys = RESUMABLE + tuple(f"{key}_error" for key in RESUMABLE)
    kept = {key: earlier[key] for key in keys if key in earlier}
    if kept:
        record.update(kept, resumed=sorted(kept))
        say(f"{name}: kept {sorted(kept)} from the earlier run")
    return record


def attempt(record, key, fn):
    """A side check that fails must not cost the benchmark run after it."""
    if key in record or f"{key}_error" in record:
        return
    try:
        record[key] = fn()
    except Exception:
        record[f"{key}_error"] = traceback.format_exc()
        say(f"{key} failed:\n{record[f'{key}_error']}")


def sglang_step(name, layout, full):
    """One sglang server: timed rounds and checks when `full`, then the benchmark run."""
    data = pages()
    image_dir = Path(data["image_dir"])
    record = resume(name, {"layout": layout, "code": s1.set_sglang_layout(layout)})
    engine = sglang_engine(name)

    def checkpoint():
        record["engine"] = engine.record
        save_step(f"{name}.partial", record)

    def bench(n):
        return bench_body(image_dir / n)

    def batching():
        # The same pages again, batched, and now with their prefix in the cache.
        again = run_round("set A again at c=32", data["sets"]["A"], 32, bench)
        out = compare_texts(again["pages"], record["speed"]["1"]["pages"])
        out["stats"] = again["stats"]
        say(f"  batching: {out['same_text']}/{out['compared']} same text")
        return out

    try:
        if not engine.start():
            return record
        record["server_info"] = sglang_info(engine)
        if full:
            wait_scorers("the timed rounds")
            attempt(record, "speed", lambda: speed_rounds(image_dir, data["sets"]))
            checkpoint()
            attempt(record, "batching", batching)
            attempt(
                record,
                "largest",
                lambda: run_round("largest pages", data["sets"]["largest"], 1, bench),
            )
            attempt(record, "probe", probe_round)
            attempt(
                record,
                "pages16_penalty",
                lambda: pages16_round("16 pages, penalty 1.08", PENALTY),
            )
        attempt(
            record, "pages16_none", lambda: pages16_round("16 pages, no penalty", 1.0)
        )
        checkpoint()
        record["full_run"] = official_run(name)
        record["alive_at_end"] = engine.alive()
        start_scorer(name)
    except Exception:
        record["error"] = traceback.format_exc()
        say(record["error"])
    finally:
        engine.stop()
        record["engine"] = engine.record
        if record.get("error") or not engine.record.get("ready"):
            record["log_tail"] = engine.log_text().splitlines()[-80:]
        s1.set_sglang_layout("hf5")
    return record


def step_sgl_hf5():
    return sglang_step("sgl_hf5", "hf5", full=True)


def step_sgl_orig():
    return sglang_step("sgl_orig", "orig", full=False)


def hf_script(script, out_name, args):
    out_path = RES / out_name
    cmd = [PY, str(HERE / script), "--model", str(s1.SNAPSHOT), "--out", str(out_path)]
    cmd += ["--device", s1.HF_DEVICE, "--dtype", s1.HF_DTYPE, *args]
    say("run " + " ".join(cmd))
    with open(LOGS / f"{out_name}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
    if not out_path.exists():
        return {"errors": [{"where": "process", "trace": f"exit code {code}"}]}
    return json.loads(out_path.read_text())


def step_hf_pages():
    """transformers on 16 real pages and on the probe cases, against sglang."""
    s1.wait_gpu_idle()
    pages_ref = hf_script(
        "hf_ref.py",
        "hf_pages.raw.json",
        ["--images", str(PAGES16), "--tag", "pages16", "--layouts", "hf5"]
        + ["--penalty-modes", "none,official,output_only", "--max-time", "300"],
    )
    probe = hf_script(
        "hf_probe.py",
        "hf_probe.raw.json",
        ["--images", str(s1.IMAGES), "--cases", ",".join(PROBE_CASES)],
    )
    sgl = load_step("sgl_hf5") or {}
    runs = pages_ref.get("runs", {})
    out = {
        "transformers": pages_ref.get("transformers"),
        "errors": [
            e["where"] for e in pages_ref.get("errors", []) + probe.get("errors", [])
        ],
        "hf_finish": {
            key: sorted({record["finish"] for record in records.values()})
            for key, records in runs.items()
        },
    }
    none = (sgl.get("pages16_none") or {}).get("pages")
    penalized = (sgl.get("pages16_penalty") or {}).get("pages")
    if none:
        out["none"] = s1.compare_runs(none, runs.get("hf5/none"))
    if penalized:
        out["penalty_vs_output_only"] = s1.compare_runs(
            penalized, runs.get("hf5/output_only")
        )
        out["penalty_vs_official"] = s1.compare_runs(
            penalized, runs.get("hf5/official")
        )
    out["probe"] = probe_report(probe.get("traces", {}), sgl.get("probe") or {})
    return out


def first_split(hf_steps, sgl_steps):
    """The first step where the two token streams differ, with both candidate lists."""
    for i, (a, b) in enumerate(zip(hf_steps, sgl_steps)):
        if a["token"] != b["token"]:
            return {
                "step": i,
                "before": "".join(
                    step["token"] for step in hf_steps[max(0, i - 6) : i]
                ),
                "transformers": {
                    "token": a["token"],
                    "raw_top": a["raw_top"],
                    "top": a["top"],
                },
                "sglang": {
                    "token": b["token"],
                    "logprob": b["logprob"],
                    "top": b["top"],
                },
            }
    if len(hf_steps) != len(sgl_steps):
        return {
            "step": min(len(hf_steps), len(sgl_steps)),
            "length": [len(hf_steps), len(sgl_steps)],
        }
    return None


def probe_report(hf_traces, sgl_records):
    out = {}
    for case in PROBE_CASES:
        for hf_mode, sgl_mode in (
            ("none", "none"),
            ("output_only", "penalty"),
            ("official", "penalty"),
        ):
            hf = hf_traces.get(f"{case}/{hf_mode}")
            sgl = sgl_records.get(f"{case}/{sgl_mode}") or {}
            if not hf or not sgl.get("steps"):
                continue
            out[f"{case}: transformers {hf_mode} vs sglang {sgl_mode}"] = {
                "same_text": hf["text"] == sgl.get("text"),
                "transformers_text": hf["text"][:160],
                "sglang_text": (sgl.get("text") or "")[:160],
                "prompt_tokens": [hf["prompt_tokens"], sgl.get("prompt_tokens")],
                "first_split": first_split(hf["steps"], sgl["steps"]),
            }
    return out


def step_robust():
    data = pages()
    image_dir = Path(data["image_dir"])
    base = ((load_step("sgl_hf5") or {}).get("speed") or {}).get("1", {}).get(
        "pages"
    ) or {}
    out = {"code": s1.set_sglang_layout("hf5")}

    def with_engine(name, extra, work):
        engine = sglang_engine(name, extra)
        record = {}
        try:
            if engine.start():
                record["server_info"] = sglang_info(engine)
                work(record)
                record["alive_at_end"] = engine.alive()
        except Exception:
            record["error"] = traceback.format_exc()
            say(record["error"])
        finally:
            engine.stop()
            record["engine"] = engine.record
        return record

    def no_graph(record):
        names = data["sets"]["A"][:24]
        again = run_round(
            "CUDA graphs off", names, 1, lambda n: bench_body(image_dir / n)
        )
        record["stats"] = again["stats"]
        record["vs_default"] = compare_texts(again["pages"], base)
        say(f"  CUDA graphs off: {record['vs_default']}")

    def small_pool(record):
        large = run_round(
            "small pool, largest pages",
            data["sets"]["largest"],
            1,
            lambda n: bench_body(image_dir / n),
        )
        mixed = run_round(
            "small pool, c=8",
            data["sets"]["A"][:16],
            8,
            lambda n: bench_body(image_dir / n),
        )
        record["largest"] = {
            "stats": large["stats"],
            "pages": strip_text(large["pages"]),
        }
        record["mixed"] = {
            "stats": mixed["stats"],
            "vs_default": compare_texts(mixed["pages"], base),
        }

    out["cuda_graph_off"] = with_engine(
        "sgl_nograph",
        ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"],
        no_graph,
    )
    out["small_pool"] = with_engine(
        "sgl_small", ["--max-total-tokens", str(SMALL_POOL_TOKENS)], small_pool
    )
    return out


def strip_text(records):
    return {
        name: {k: v for k, v in record.items() if k != "text"}
        for name, record in records.items()
    }


def step_pytest():
    out = {}
    for key, path, timeout, hide_gpu in (
        ("unit", "test/registered/unit/models/test_hunyuan_vl.py", 900, True),
        ("server", "test/registered/vlm/test_hunyuan_ocr_server.py", 1500, False),
    ):
        if FAKE_SERVER and key == "server":
            continue
        env = dict(os.environ)
        env.pop("SGLANG_IS_IN_CI", None)
        if hide_gpu:
            # The unit file is in the CPU suite: with a GPU its norm picks the CUDA kernel.
            env["CUDA_VISIBLE_DEVICES"] = ""
        s1.wait_gpu_idle()
        start = time.time()
        try:
            proc = run(
                [PY, "-m", "pytest", path, "-q", "-p", "no:cacheprovider"],
                timeout=timeout,
                env=env,
                cwd=str(REPO),
            )
            text, code = proc.stdout + "\n" + proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as e:
            text, code = f"timeout after {timeout}s\n{e.stdout or ''}", -1
        (LOGS / f"pytest2_{key}.log").write_text(text)
        lines = [line for line in text.splitlines() if line.strip()]
        summary = [line for line in lines if " passed" in line or " failed" in line]
        out[key] = {
            "exit_code": code,
            "seconds": round(time.time() - start, 1),
            "summary": summary[-1] if summary else (lines[-1] if lines else ""),
            "failures": [
                line for line in lines if line.startswith(("FAILED", "ERROR", "E "))
            ][:25],
        }
        say(f"pytest {key}: exit {code}, {out[key]['summary']}")
    return out


def step_cookbook():
    """The cookbook draft: its launch command and its examples, run as written."""
    if FAKE_SERVER:
        cmd, ready = [PY, FAKE_SERVER, "--port", PORT], "fired up"
    else:
        cmd = [Path(PY).parent / "sglang", "serve", "--model-path", s1.MODEL_ID]
        cmd += ["--host", "127.0.0.1", "--port", PORT]
        ready = "fired up and ready to roll"
    engine = Engine("cookbook", cmd, ready_text=ready)
    out = {"engine": engine.record, "examples": {}}
    if not engine.start():
        return out
    try:
        out["info"] = sglang_info(engine)
        for script in sorted((HERE / "cookbook_examples").glob("*.py")):
            try:
                proc = run([PY, str(script)], timeout=600)
                record = {"exit_code": proc.returncode, "stdout": proc.stdout}
                record["stderr"] = proc.stderr[-2000:]
            except subprocess.TimeoutExpired:
                record = {"exit_code": -1, "stdout": "", "stderr": "timeout after 600s"}
            out["examples"][script.stem] = record
            say(f"cookbook {script.stem}: exit {record['exit_code']}")
    finally:
        engine.stop()
    return out


def install_vllm(version):
    venv = BENCH / f"vllm-{version}"
    python = venv / "bin/python"
    if FAKE_SERVER:
        return venv, {"fake": True}
    if not (venv / ".installed").exists():
        if venv.exists():
            shutil.rmtree(venv)
        must(["uv", "venv", "--python", "3.12", "--managed-python", venv], 900)
        install = ["uv", "pip", "install", "--python", python, f"vllm=={version}"]
        try:
            must(
                install + ["--torch-backend", "auto"],
                3600,
                log=f"vllm-{version}.install.log",
            )
        except RuntimeError as e:
            say(
                f"vLLM {version}: install with --torch-backend auto failed, retrying without: {str(e)[-300:]}"
            )
            must(install, 3600, log=f"vllm-{version}.install2.log")
        (venv / ".installed").write_text("ok")
    code = (
        "import torch, transformers, vllm;"
        "print(vllm.__version__, torch.__version__, transformers.__version__, torch.cuda.is_available())"
    )
    versions = must([python, "-c", code], 600).strip().splitlines()[-1].split()
    return venv, dict(zip(("vllm", "torch", "transformers", "cuda"), versions))


def vllm_step(version):
    name = vllm_run_name(version)
    data = pages()
    record = resume(name, {"version": version})
    start = time.time()
    venv, record["versions"] = install_vllm(version)
    record["install_s"] = round(time.time() - start, 1)
    say(f"vLLM {version}: {record['versions']}, install {record['install_s']}s")
    engine = vllm_engine(name, venv)
    try:
        if not engine.start():
            return record
        record["models"] = engine.get_json("/v1/models")
        wait_scorers("the timed rounds")
        attempt(
            record, "speed", lambda: speed_rounds(Path(data["image_dir"]), data["sets"])
        )
        record["engine"] = engine.record
        save_step(f"{name}.partial", record)
        attempt(
            record, "pages16_none", lambda: pages16_round("16 pages, no penalty", 1.0)
        )
        record["full_run"] = official_run(name)
        record["alive_at_end"] = engine.alive()
        start_scorer(name)
    except Exception:
        record["error"] = traceback.format_exc()
        say(record["error"])
    finally:
        engine.stop()
        record["engine"] = engine.record
        if record.get("error") or not engine.record.get("ready"):
            record["log_tail"] = engine.log_text().splitlines()[-80:]
    return record


def all_runs():
    return ["sgl_hf5", "sgl_orig"] + [
        vllm_run_name(version) for version in VLLM_VERSIONS
    ]


def step_score():
    """Score what has predictions and no score yet, wait, then read the numbers."""
    for name in all_runs():
        _, summary, _ = score_paths(name)
        has_predictions = (
            any((PREDS / name).glob("*.md")) if (PREDS / name).exists() else False
        )
        if has_predictions and not summary.exists() and not scorer_alive(name):
            start_scorer(name)
    wait_scorers("reading the scores")
    out = {"scores": {}, "paired": {}}
    for name in all_runs():
        if not (SCORES / name).exists():
            continue
        try:
            out["scores"][name] = collect_score(name)
        except Exception:
            out["scores"][name] = {"error": traceback.format_exc()[-800:]}
        say(f"score {name}: {json.dumps(out['scores'][name])[:400]}")
    pairs = [("sgl_hf5", "sgl_orig")]
    pairs += [("sgl_hf5", vllm_run_name(version)) for version in VLLM_VERSIONS]
    pairs += [("sgl_orig", vllm_run_name(version)) for version in VLLM_VERSIONS]
    for first, second in pairs:
        for element in ("text_block", "reading_order", "table", "display_formula"):
            result = paired(per_page(first, element), per_page(second, element))
            if result:
                out["paired"][f"{first} - {second}: {element} edit"] = result
    return out


STEPS = [("data", step_data), ("sgl_hf5", step_sgl_hf5), ("hf_pages", step_hf_pages)]
STEPS += [("sgl_orig", step_sgl_orig), ("robust", step_robust), ("pytest", step_pytest)]
STEPS += [("cookbook", step_cookbook)]
STEPS += [(vllm_run_name(v), lambda v=v: vllm_step(v)) for v in VLLM_VERSIONS]
STEPS += [("score", step_score)]


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

ROW_TITLES = {
    "sgl_hf5": "sglang, as committed (hf5)",
    "sgl_orig": "sglang, orig layout",
}


def title_of(name):
    for version in VLLM_VERSIONS:
        if name == vllm_run_name(version):
            return f"vLLM {version}"
    return ROW_TITLES.get(name, name)


def summarize_accuracy(lines):
    score = load_step("score") or {}
    lines.append(
        "| server | text edit | formula edit | table TEDS | table TEDS-S | reading order edit "
        "| pages ok | errors | early stop |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name in all_runs():
        row = (score.get("scores") or {}).get(name)
        full = (load_step(name) or {}).get("full_run") or {}
        if not row and not full:
            continue
        row = row or {}
        lines.append(
            f"| {title_of(name)} | {_fmt(row.get('text_edit'), 4)} | {_fmt(row.get('formula_edit'), 4)} "
            f"| {_fmt(row.get('table_teds'), 2)} | {_fmt(row.get('table_teds_s'), 2)} "
            f"| {_fmt(row.get('reading_order_edit'), 4)} | {full.get('ok', '-')} "
            f"| {full.get('errors', '-')} | {full.get('early_stopped', '-')} |"
        )
        if row.get("error"):
            lines.append(
                f"  - {name}: scorer failed: {row['error']} {row.get('log_tail')}"
            )
    lines.append("")
    lines.append(
        f"Pages: {len(full_set()[2])} of the {len(pages()['names'])} pages of OmniDocBench v1.6. "
        "Lower is better for the edit columns, higher for TEDS. Formulas are scored by edit distance, not CDM, so there is no Overall number."
    )
    for key in ("reading_order_by_layout", "text_by_source", "text_by_language"):
        tables = {
            n: (score.get("scores") or {}).get(n, {}).get(key) for n in all_runs()
        }
        tables = {n: t for n, t in tables.items() if t}
        if not tables:
            continue
        columns = sorted({column for table in tables.values() for column in table})
        lines += ["", f"{key}:", "", "| server | " + " | ".join(columns) + " |"]
        lines.append("|---|" + "---|" * len(columns))
        for name, table in tables.items():
            lines.append(
                f"| {title_of(name)} | "
                + " | ".join(_fmt(table.get(c), 4) for c in columns)
                + " |"
            )
    if score.get("paired"):
        lines += [
            "",
            "Per-page differences (first minus second; a negative mean favours the first):",
            "",
        ]
        lines.append(
            "| pair | pages | mean first | mean second | mean diff | 95% interval | first lower | second lower | equal |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for key, p in score["paired"].items():
            lines.append(
                f"| {key} | {p['pages']} | {p['mean_first']} | {p['mean_second']} | {p['mean_diff']} "
                f"| {p['ci95']} | {p['first_lower']} | {p['second_lower']} | {p['equal']} |"
            )


def summarize_speed(lines):
    lines.append(
        "| server | concurrency | pages | s/page | pages/s | output tokens/s | start-up s | GPU MiB |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in ["sgl_hf5"] + [vllm_run_name(v) for v in VLLM_VERSIONS]:
        record = load_step(name) or {}
        engine = record.get("engine") or {}
        for concurrency, entry in (record.get("speed") or {}).items():
            stats = entry["stats"]
            lines.append(
                f"| {title_of(name)} | {concurrency} | {stats['ok']}/{stats['pages']} "
                f"| {stats['avg_latency_s']} | {stats['pages_per_s']} | {stats['tokens_per_s']} "
                f"| {engine.get('startup_s')} | {engine.get('gpu_used_mib')} |"
            )
        full = record.get("full_run")
        if full:
            lines.append(
                f"| {title_of(name)} | full run, c={FULL_CONCURRENCY}, official client "
                f"| {full['ok']} | {full['avg_latency_s']} | {full['pages_per_s']} | - | - "
                f"| {engine.get('gpu_used_mib_end')} |"
            )
    lines.append("")
    lines.append(
        "Timed rounds follow docs/benchmark.md of Tencent's repository: max_tokens 8000, temperature 0, top_k 1, no penalty. Each round uses its own pages. tokens/s is not comparable across tokenizers, pages/s is."
    )


def summarize_alignment(title, rows, lines):
    valid = {name: row for name, row in (rows or {}).items() if row}
    if not valid:
        return
    equal = sum(row["equal"] for row in valid.values())
    tokens = sum(row["prompt_tokens_equal"] for row in valid.values())
    lines.append(
        f"- {title}: same text {equal}/{len(valid)}, same prompt token count {tokens}/{len(valid)}, "
        f"mean text distance {_fmt(_mean([row['distance'] for row in valid.values()]), 4)}"
    )
    differ = [
        f"{name} ({row['distance']})" for name, row in valid.items() if not row["equal"]
    ]
    if differ:
        lines.append(f"  - differ: {', '.join(differ[:10])}")
    bad = [
        f"{n} {row['prompt_tokens']}"
        for n, row in valid.items()
        if not row["prompt_tokens_equal"]
    ]
    if bad:
        lines.append(f"  - prompt tokens [sglang, transformers]: {', '.join(bad[:10])}")


def summarize_checks(lines):
    hf5 = load_step("sgl_hf5") or {}
    robust = load_step("robust") or {}
    engine = hf5.get("engine") or {}
    lines.append(f"- server: `{engine.get('cmd')}`")
    lines.append(
        f"- start-up {engine.get('startup_s')}s, GPU {engine.get('gpu_used_mib')} MiB after start-up, "
        f"{engine.get('gpu_used_mib_end')} MiB after the run, {hf5.get('server_info')}"
    )
    if hf5.get("batching"):
        b = hf5["batching"]
        lines.append(
            f"- same pages at c=1 and again at c=32: same text {b['same_text']}/{b['compared']}, "
            f"mean distance {b['mean_distance']}, cached prompt tokens {b['stats']['cached_tokens']} "
            f"of {b['stats']['prompt_tokens']}; differ {b['differ'][:6]}"
        )
    for name, record in ((hf5.get("largest") or {}).get("pages") or {}).items():
        lines.append(
            f"- largest page {name}: status {record.get('status')}, {record.get('prompt_tokens')} prompt "
            f"tokens, {record.get('completion_tokens')} output tokens, {record.get('seconds')}s, "
            f"{record.get('finish')}"
        )
    graph = robust.get("cuda_graph_off") or {}
    if graph:
        lines.append(
            f"- CUDA graphs off: {(graph.get('stats') or {})}; vs default {graph.get('vs_default')}; "
            f"ready {graph.get('engine', {}).get('ready')}"
        )
    small = robust.get("small_pool") or {}
    if small:
        lines.append(
            f"- --max-total-tokens {SMALL_POOL_TOKENS}: GPU {small.get('engine', {}).get('gpu_used_mib')} MiB "
            f"after start-up, {small.get('engine', {}).get('gpu_used_mib_end')} MiB after the run; "
            f"largest pages {(small.get('largest') or {}).get('stats')}; "
            f"16 pages at c=8 {(small.get('mixed') or {}).get('stats')}, "
            f"vs default {(small.get('mixed') or {}).get('vs_default')}"
        )
        for name, record in ((small.get("largest") or {}).get("pages") or {}).items():
            lines.append(f"  - {name}: {record}")
    for key in ("error",):
        for name, record in (
            ("sgl_hf5", hf5),
            ("cuda_graph_off", graph),
            ("small_pool", small),
        ):
            if record.get(key):
                lines.append(f"- {name} ERROR: {record[key][-600:]}")


def _write_summary():
    lines = ["# HunyuanOCR on sglang, GPU session 2", ""]
    env = WORK / "env.txt"
    if env.exists():
        lines += ["```", env.read_text().strip(), "```", ""]
    data = load_step("data") or {}
    lines.append(
        f"Benchmark: OmniDocBench, {data.get('pages')} pages, scorer {OMNI_SHA[:8]}, "
        f"client {TENCENT_SHA[:8]} of Tencent-Hunyuan/HunyuanOCR (doc_parse, repetition_penalty "
        f"{PENALTY}, max_tokens 32768, concurrency {FULL_CONCURRENCY})."
    )
    lines.append(
        "hf5 = layout of transformers 5.13+. orig = layout of the first release and of vLLM up to 0.28."
    )
    lines += ["", "## 1. Accuracy", ""]
    summarize_accuracy(lines)
    lines += ["", "## 2. Speed", ""]
    summarize_speed(lines)
    lines += ["", "## 3. sglang against transformers on 16 real pages", ""]
    hf = load_step("hf_pages") or {}
    large = (load_step("data") or {}).get("pages16_large") or []
    lines.append(
        f"transformers {hf.get('transformers')}, max_tokens {PAGES16_MAX_TOKENS}, and "
        f"{PAGES16_MAX_TOKENS // 2} on the {len(large)} pages larger than one prefill chunk; "
        f"finish reasons {hf.get('hf_finish')}, errors {hf.get('errors')}"
    )
    summarize_alignment("no penalty", hf.get("none"), lines)
    for name in large:
        row = (hf.get("none") or {}).get(name)
        lines.append(f"  - large page {name}: {row}")
    summarize_alignment(
        "penalty 1.08 vs transformers with an output-only penalty",
        hf.get("penalty_vs_output_only"),
        lines,
    )
    summarize_alignment(
        "penalty 1.08 vs transformers official (prompt and output)",
        hf.get("penalty_vs_official"),
        lines,
    )
    base = ((load_step("sgl_hf5") or {}).get("pages16_none") or {}).get("pages") or {}
    for name in all_runs()[1:]:
        other = ((load_step(name) or {}).get("pages16_none") or {}).get("pages")
        if other and base:
            lines.append(
                f"- {title_of(name)} vs sglang as committed, no penalty: {compare_texts(other, base)}"
            )
    lines += ["", "## 4. Where repetition_penalty outputs part", ""]
    for key, value in (hf.get("probe") or {}).items():
        lines.append(
            f"- {key}: same text {value['same_text']}, prompt tokens {value['prompt_tokens']}"
        )
        if not value["same_text"]:
            lines.append(
                f"  - transformers: {json.dumps(value['transformers_text'], ensure_ascii=False)}"
            )
            lines.append(
                f"  - sglang: {json.dumps(value['sglang_text'], ensure_ascii=False)}"
            )
        if value.get("first_split"):
            lines.append(
                f"  - first split: {json.dumps(value['first_split'], ensure_ascii=False)}"
            )
    lines += ["", "## 5. Checks on sglang", ""]
    summarize_checks(lines)
    lines += ["", "## 6. pytest", ""]
    for key, value in (load_step("pytest") or {}).items():
        if isinstance(value, dict):
            lines.append(
                f"- {key}: exit {value['exit_code']}, {value['summary']} ({value['seconds']}s)"
            )
            lines += [f"  - {line[:300]}" for line in value["failures"][:8]]
    lines += ["", "## 7. Cookbook examples on `sglang serve`", ""]
    cookbook = load_step("cookbook") or {}
    if cookbook.get("engine"):
        lines.append(f"- command: `{cookbook['engine'].get('cmd')}`")
        lines.append(
            f"- GPU memory when ready: {cookbook['engine'].get('gpu_used_mib')} MiB"
        )
    for key, value in (cookbook.get("examples") or {}).items():
        lines += [f"- {key}: exit {value['exit_code']}", "", "```text"]
        lines += (value["stdout"].rstrip() or value["stderr"][-600:]).splitlines()
        lines += ["```", ""]
    lines += ["", "## 8. Servers that did not start, step errors", ""]
    for name, _ in STEPS:
        record = load_step(name) or {}
        engine = record.get("engine") or {}
        if record.get("step_error"):
            lines.append(f"- {name}: {record['step_error'][-700:]}")
        if record.get("error"):
            lines.append(f"- {name}: {record['error'][-700:]}")
        for key, value in record.items():
            if key.endswith("_error") and key != "step_error":
                lines.append(f"- {name}, {key}: {str(value)[-500:]}")
        if engine and not engine.get("ready"):
            lines.append(
                f"- {name}: server did not start: {engine.get('launch_error')}"
            )
            lines += [
                "      " + line[:300] for line in (engine.get("log_tail") or [])[-20:]
            ]
        if record.get("versions"):
            lines.append(
                f"- {name}: {record['versions']}, install {record.get('install_s')}s"
            )
    (RES / "SUMMARY2.md").write_text("\n".join(lines) + "\n")


def write_summary():
    """A bug here must not stop the remaining steps."""
    try:
        _write_summary()
    except Exception:
        say("summary failed:\n" + traceback.format_exc())


def pack():
    with tarfile.open(WORK / "results2.tgz", "w:gz") as tar:
        for path in (
            RES,
            LOGS,
            PREDS,
            BENCH / "pages.json",
            WORK / "env.txt",
            WORK / "run.out",
        ):
            if path.exists():
                tar.add(path, arcname=str(path.relative_to(WORK)))
        for path in SCORES.glob("*/*"):
            if path.name in ("config.yaml", "scorer.log"):
                tar.add(path, arcname=str(path.relative_to(WORK)))
        for path in SCORES.glob("*/result/*"):
            if path.name.endswith(
                (
                    "_metric_result.json",
                    "_run_summary.json",
                    "_per_page_edit.json",
                    "_per_table_TEDS.json",
                )
            ):
                tar.add(path, arcname=str(path.relative_to(WORK)))


def main():
    for path in (RES, LOGS, PREDS, SCORES):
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
        # The score step only collects: it runs every time.
        if name != "score" and s1.step_done(name) and not (FORCE and name in wanted):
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
    say(f"summary: {RES / 'SUMMARY2.md'}; archive: {WORK / 'results2.tgz'}")


if __name__ == "__main__":
    main()
