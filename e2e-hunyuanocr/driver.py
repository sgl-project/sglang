"""GPU session 1 for HunyuanOCR on sglang: reference runs, layout A/B, server checks.

Steps are independent and resumable: a finished step leaves results/<step>.json
and is skipped on a restart. FORCE=1 reruns the named steps.

    python driver.py all
    FORCE=1 python driver.py sgl_hf5 summary
"""

import base64
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import score_case, text_distance  # noqa: E402

WORK = Path(os.environ.get("WORK", "/root/hyocr"))
REPO = Path(os.environ.get("REPO", str(WORK / "sglang")))
RES = WORK / "results"
LOGS = WORK / "logs"
IMAGES = WORK / "images"
PORT = int(os.environ.get("PORT", "30000"))
URL = f"http://127.0.0.1:{PORT}"
PY = os.environ.get("PYTHON_BIN", sys.executable)
FORCE = os.environ.get("FORCE") == "1"
# SMOKE_GATE=1 skips the sglang steps when the smoke server did not come up.
SMOKE_GATE = os.environ.get("SMOKE_GATE") == "1"
FAKE_SERVER = os.environ.get("E2E_FAKE_SERVER", "")
HF_DEVICE = os.environ.get("HF_DEVICE", "cuda")
HF_DTYPE = os.environ.get("HF_DTYPE", "bfloat16")
HF_EXTRA = os.environ.get("HF_EXTRA_ARGS", "").split()
READY_TIMEOUT = int(os.environ.get("READY_TIMEOUT", "1500"))

MODEL_ID = "tencent/HunyuanOCR"
# Root of the downloaded snapshot: 1.5 at the top, the 1.0 release under v1.0/.
SNAPSHOT = Path(os.environ.get("HY_SNAPSHOT", str(WORK / "models/HunyuanOCR")))
# 1.0 weights behind the 1.5 config, tokenizer and processor files.
V10_HYBRID = WORK / "models/hy10-weights-15-config"
V10_CASES = "line,lines4,lines4_spot,para,two_col,table,grid_numbers,scattered,tall,cjk,multi2"

MODEL_FILE = REPO / "python/sglang/srt/models/hunyuan_vl.py"
HF5_LINE = "    return torch.arange(len(mrope_section)).repeat_interleave(doubled)\n"
ORIG_LINE = (
    "    return torch.arange(len(mrope_section))"
    ".repeat_interleave(torch.tensor(mrope_section)).repeat(2)\n"
)
PENALTY = 1.08


def now():
    return time.strftime("%H:%M:%S", time.gmtime())


def say(msg):
    line = f"[{now()} UTC] {msg}"
    print(line, flush=True)
    with open(RES / "progress.txt", "a") as f:
        f.write(line + "\n")


def run(cmd, timeout=None, env=None, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)


def step_done(name):
    return (RES / f"{name}.json").exists() and not FORCE


def smoke_ready():
    path = RES / "smoke.json"
    if not path.exists():
        return True
    return bool(json.loads(path.read_text()).get("server", {}).get("ready"))


def save_step(name, data):
    (RES / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))


def load_step(name):
    path = RES / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def manifest():
    return json.loads((IMAGES / "manifest.json").read_text())["cases"]


# ----------------------------------------------------------------------------
# GPU and server
# ----------------------------------------------------------------------------


def gpu_used_mib():
    if FAKE_SERVER:
        return 0
    out = run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=30
    ).stdout
    values = [int(line) for line in out.split() if line.strip().isdigit()]
    return values[0] if values else -1


def wait_gpu_idle(timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if gpu_used_mib() < 1536:
            return True
        time.sleep(3)
    return False


def port_free():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) != 0


def set_sglang_layout(layout):
    """Rewrite the one line of the model file that maps rotary dims to axes."""
    if FAKE_SERVER:
        return "fake"
    run(["git", "-C", str(REPO), "checkout", "--", str(MODEL_FILE.relative_to(REPO))])
    source = MODEL_FILE.read_text()
    if source.count(HF5_LINE) != 1:
        raise RuntimeError(f"layout line not found once in {MODEL_FILE}")
    if layout == "orig":
        MODEL_FILE.write_text(source.replace(HF5_LINE, ORIG_LINE))
    diff = run(["git", "-C", str(REPO), "diff", "--stat"]).stdout.strip()
    head = run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"]).stdout.strip()
    return f"{head} {'clean' if not diff else 'patched: ' + diff.splitlines()[-1].strip()}"


class Server:
    def __init__(self, name, model, args=()):
        self.name = name
        self.model = str(model)
        self.args = list(args)
        self.log_path = LOGS / f"{name}.log"
        self.proc = None
        self.record = {"name": name, "model": self.model, "args": self.args}

    def cmd(self):
        base = ["--model-path", self.model, "--host", "127.0.0.1", "--port", str(PORT)]
        base += ["--enable-cache-report", *self.args]
        if FAKE_SERVER:
            return [PY, FAKE_SERVER, *base]
        return [PY, "-m", "sglang.launch_server", *base]

    def start(self):
        if not port_free():
            raise RuntimeError(f"port {PORT} is busy before {self.name}")
        if not wait_gpu_idle():
            raise RuntimeError(f"the GPU still holds memory before {self.name}")
        self.record["cmd"] = " ".join(self.cmd())
        say(f"launch {self.name}: {self.record['cmd']}")
        log = open(self.log_path, "w")
        start = time.time()
        self.proc = subprocess.Popen(
            self.cmd(), stdout=log, stderr=subprocess.STDOUT, cwd=str(WORK), start_new_session=True
        )
        while time.time() - start < READY_TIMEOUT:
            if self.proc.poll() is not None:
                return self._failed(f"exited with {self.proc.returncode}")
            if "fired up and ready to roll" in self.log_text():
                try:
                    if requests.get(URL + "/health", timeout=10).status_code == 200:
                        break
                except requests.RequestException:
                    pass
            time.sleep(2)
        else:
            self.stop()
            return self._failed(f"not ready after {READY_TIMEOUT}s")
        self.record["ready"] = True
        self.record["startup_s"] = round(time.time() - start, 1)
        self.record["gpu_used_mib"] = gpu_used_mib()
        self.record["server_info"] = self.server_info()
        say(
            f"{self.name} ready in {self.record['startup_s']}s, "
            f"GPU {self.record['gpu_used_mib']} MiB, {self.record['server_info']}"
        )
        return True

    def _failed(self, why):
        self.record["ready"] = False
        self.record["launch_error"] = why
        self.record["log_tail"] = self.log_text().splitlines()[-60:]
        say(f"{self.name} did not start: {why}")
        return False

    def log_text(self):
        try:
            return self.log_path.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def server_info(self):
        keep = (
            "mem_fraction_static",
            "max_total_num_tokens",
            "context_length",
            "chunked_prefill_size",
            "attention_backend",
            "cuda_graph_max_bs",
            "max_running_requests",
            "version",
        )
        try:
            info = requests.get(URL + "/server_info", timeout=30).json()
        except Exception as e:
            return {"error": repr(e)}
        (LOGS / f"{self.name}.server_info.json").write_text(json.dumps(info, indent=1))
        out = {key: info[key] for key in keep if key in info}
        states = info.get("internal_states") or []
        if states and isinstance(states[0], dict):
            for key in ("max_total_num_tokens", "context_length"):
                if key in states[0]:
                    out.setdefault(key, states[0][key])
        return out

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is None:
            return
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
        while time.time() < deadline and not port_free():
            time.sleep(1)
        wait_gpu_idle()


# ----------------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------------


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def payload_of(case, penalty):
    # The official client: an empty system turn, the images, then the task prompt.
    content = [
        {"type": "image_url", "image_url": {"url": data_url(IMAGES / name)}}
        for name in case["images"]
    ]
    content.append({"type": "text", "text": case["prompt"]})
    return {
        "model": "default",
        "messages": [{"role": "system", "content": ""}, {"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": case["max_tokens"],
        "repetition_penalty": penalty,
        "skip_special_tokens": True,
    }


def chat(case, penalty=1.0, timeout=900):
    start = time.time()
    try:
        resp = requests.post(
            URL + "/v1/chat/completions", json=payload_of(case, penalty), timeout=timeout
        )
    except requests.RequestException as e:
        return {"status": None, "error": repr(e), "seconds": round(time.time() - start, 2)}
    record = {"status": resp.status_code, "seconds": round(time.time() - start, 2)}
    if resp.status_code != 200:
        record["error"] = resp.text[:800]
        return record
    body = resp.json()
    usage = body.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    record.update(
        text=body["choices"][0]["message"].get("content") or "",
        finish=body["choices"][0].get("finish_reason"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cached_tokens=details.get("cached_tokens"),
    )
    record["scores"] = score_case(case, record["text"])
    return record


def chat_stream(case, timeout=900):
    payload = payload_of(case, 1.0)
    payload["stream"] = True
    pieces, first = [], None
    start = time.time()
    with requests.post(
        URL + "/v1/chat/completions", json=payload, timeout=timeout, stream=True
    ) as resp:
        if resp.status_code != 200:
            return {"status": resp.status_code, "error": resp.text[:800]}
        for raw in resp.iter_lines():
            line = raw.decode("utf-8", errors="replace")
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            for choice in chunk.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    first = first or time.time() - start
                    pieces.append(piece)
    return {
        "status": 200,
        "text": "".join(pieces),
        "chunks": len(pieces),
        "ttft_s": round(first, 3) if first else None,
        "seconds": round(time.time() - start, 2),
    }


def run_cases(cases, penalty, label):
    out = {}
    for case in cases:
        record = chat(case, penalty)
        out[case["name"]] = record
        say(
            f"  {label:14s} {case['name']:15s} status={record.get('status')} "
            f"{record.get('completion_tokens')} tok {record.get('seconds')}s "
            f"{record.get('finish')} cer={(record.get('scores') or {}).get('cer')}"
        )
    return out


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------


def step_images():
    out = run([PY, str(HERE / "make_images.py"), str(IMAGES)], timeout=600)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-2000:])
    say(out.stdout.strip().splitlines()[-1])
    return {"cases": [case["name"] for case in manifest()]}


def hf_reference(tag, model, extra=()):
    out_path = RES / f"hf_{tag}.raw.json"
    cmd = [PY, str(HERE / "hf_ref.py"), "--model", str(model), "--images", str(IMAGES)]
    cmd += ["--out", str(out_path), "--tag", tag, "--device", HF_DEVICE, "--dtype", HF_DTYPE]
    cmd += [*extra, *HF_EXTRA]
    say("run " + " ".join(cmd))
    with open(LOGS / f"hf_{tag}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
    if not out_path.exists():
        return {"tag": tag, "errors": [{"where": "process", "trace": f"exit code {code}"}]}
    result = json.loads(out_path.read_text())
    result["exit_code"] = code
    return result


def step_hf_v15():
    return hf_reference("v15", SNAPSHOT)


def build_v10_hybrid():
    """1.0 weights with the 1.5 config and processor files, as symlinks."""
    v10 = SNAPSHOT / "v1.0"
    if not v10.is_dir():
        return f"{v10} is missing"
    V10_HYBRID.mkdir(parents=True, exist_ok=True)
    for path in SNAPSHOT.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors"):
            link = V10_HYBRID / path.name
            if not link.exists():
                link.symlink_to(path.resolve())
    for path in v10.iterdir():
        if path.name.endswith(".safetensors") or path.name == "model.safetensors.index.json":
            link = V10_HYBRID / path.name
            if not link.exists():
                link.symlink_to(path.resolve())
    return sorted(path.name for path in V10_HYBRID.iterdir())


def step_hf_v10():
    """Optional: which layout do the 1.0 weights expect."""
    files = build_v10_hybrid()
    if isinstance(files, str):
        return {"skipped": files}
    native = hf_reference(
        "v10_native", SNAPSHOT / "v1.0", ["--penalty-modes", "none", "--cases", "line,lines4"]
    )
    hybrid = hf_reference("v10", V10_HYBRID, ["--penalty-modes", "none", "--cases", V10_CASES])
    hybrid["hybrid_files"] = files
    hybrid["native_v10_dir"] = {
        "errors": [error["trace"][-600:] for error in native.get("errors", [])],
        "runs": {
            key: {name: rec["text"][:200] for name, rec in run_.items()}
            for key, run_ in native.get("runs", {}).items()
        },
    }
    return hybrid


def compare_runs(mine, reference):
    """Per case: is the sglang text equal to the reference text."""
    rows = {}
    for name, record in mine.items():
        ref = (reference or {}).get(name)
        if ref is None or record.get("status") != 200:
            rows[name] = None
            continue
        rows[name] = {
            "equal": record["text"] == ref["text"],
            "equal_stripped": record["text"].strip() == ref["text"].strip(),
            "distance": text_distance(record["text"], ref["text"]),
            "prompt_tokens_equal": record.get("prompt_tokens") == ref.get("prompt_tokens"),
            "prompt_tokens": [record.get("prompt_tokens"), ref.get("prompt_tokens")],
        }
    return rows


def functional_checks(cases, sequential):
    by_name = {case["name"]: case for case in cases}
    checks = {}

    # Same request again: the prefix cache must hit and give the same text.
    again = chat(by_name["para"])
    checks["cache_reuse"] = {
        "cached_tokens": again.get("cached_tokens"),
        "prompt_tokens": again.get("prompt_tokens"),
        "same_text": again.get("text") == sequential["para"].get("text"),
    }

    # A different image of the same size: a cache hit on the other image would leak.
    other = sequential.get("line_b") or {}
    checks["same_size_other_image"] = {
        "line": (sequential.get("line") or {}).get("text"),
        "line_b": other.get("text"),
        "line_b_cached_tokens": other.get("cached_tokens"),
        "ok": "67890" in (other.get("text") or "") and "12345" not in (other.get("text") or ""),
    }

    stream = chat_stream(by_name["lines4"])
    checks["stream"] = {
        "same_text": stream.get("text") == sequential["lines4"].get("text"),
        "chunks": stream.get("chunks"),
        "ttft_s": stream.get("ttft_s"),
        "status": stream.get("status"),
    }

    start = time.time()
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        together = list(pool.map(chat, cases))
    wall = time.time() - start
    rows = {}
    for case, record in zip(cases, together):
        base = sequential[case["name"]]
        rows[case["name"]] = {
            "status": record.get("status"),
            "same_text": record.get("text") == base.get("text"),
            "distance": text_distance(record.get("text"), base.get("text")),
            "cer": (record.get("scores") or {}).get("cer"),
        }
    tokens = sum(record.get("completion_tokens") or 0 for record in together)
    checks["concurrent"] = {
        "requests": len(cases),
        "wall_s": round(wall, 2),
        "completion_tokens": tokens,
        "tokens_per_s": round(tokens / max(wall, 1e-6), 1),
        "same_text": sum(bool(row["same_text"]) for row in rows.values()),
        "cases": rows,
    }
    return checks


def sglang_step(name, layout, model, hf_tag, case_filter=None, full=True):
    cases = manifest()
    if case_filter:
        cases = [case for case in cases if case["name"] in case_filter.split(",")]
    hf = load_step(f"hf_{hf_tag}") or {}
    hf_runs = hf.get("runs", {})
    record = {"layout": layout, "code": set_sglang_layout(layout)}
    server = Server(name, model)
    try:
        if not server.start():
            record["server"] = server.record
            return record
        none = run_cases(cases, 1.0, f"{layout}/none")
        record["none"] = none
        record["vs_hf_none"] = compare_runs(none, hf_runs.get(f"{layout}/none"))
        if full:
            penalized = run_cases(cases, PENALTY, f"{layout}/1.08")
            record["penalty"] = penalized
            record["vs_hf_output_only"] = compare_runs(
                penalized, hf_runs.get(f"{layout}/output_only")
            )
            record["vs_hf_official"] = compare_runs(penalized, hf_runs.get(f"{layout}/official"))
            record["checks"] = functional_checks(cases, none)
        record["alive_at_end"] = server.alive()
    except Exception:
        record["error"] = traceback.format_exc()
        say(record["error"])
    finally:
        server.stop()
        record["server"] = server.record
        if not server.record.get("ready") or record.get("error"):
            record["log_tail"] = server.log_text().splitlines()[-80:]
        set_sglang_layout("hf5")
    return record


def step_smoke():
    """Early signal: does the server start and read a line of text."""
    cases = [case for case in manifest() if case["name"] in ("line", "lines4", "multi2", "text_only")]
    record = {"code": set_sglang_layout("hf5")}
    server = Server("smoke", MODEL_ID if not FAKE_SERVER else SNAPSHOT)
    try:
        if server.start():
            record["none"] = run_cases(cases, 1.0, "smoke")
            for name, result in record["none"].items():
                say(f"  smoke {name}: {json.dumps((result.get('text') or result.get('error') or '')[:200], ensure_ascii=False)}")
    except Exception:
        record["error"] = traceback.format_exc()
        say(record["error"])
    finally:
        server.stop()
        record["server"] = server.record
        if not server.record.get("ready"):
            say("SMOKE FAILED. Last server log lines:")
            for line in server.log_text().splitlines()[-40:]:
                say("    " + line[:300])
    return record


def step_sgl_hf5():
    return sglang_step("sgl_hf5", "hf5", MODEL_ID if not FAKE_SERVER else SNAPSHOT, "v15")


def step_sgl_orig():
    return sglang_step(
        "sgl_orig", "orig", MODEL_ID if not FAKE_SERVER else SNAPSHOT, "v15", full=False
    )


def step_sgl_v10():
    """Optional: the 1.0 weights on sglang, under both layouts."""
    if not V10_HYBRID.is_dir():
        return {"skipped": "no 1.0 weights"}
    out = {}
    for layout in ("orig", "hf5"):
        out[layout] = sglang_step(
            f"sgl_v10_{layout}", layout, V10_HYBRID, "v10", case_filter=V10_CASES, full=False
        )
    return out


def step_pytest():
    out = {}
    env = dict(os.environ)
    env.pop("SGLANG_IS_IN_CI", None)
    for key, path, timeout in (
        ("unit", "test/registered/unit/models/test_hunyuan_vl.py", 600),
        ("server", "test/registered/vlm/test_hunyuan_ocr_server.py", 1500),
    ):
        if FAKE_SERVER and key == "server":
            continue
        wait_gpu_idle()
        start = time.time()
        try:
            proc = run(
                [PY, "-m", "pytest", path, "-q", "-x", "-p", "no:cacheprovider"],
                timeout=timeout,
                env=env,
                cwd=str(REPO),
            )
            text = proc.stdout + "\n" + proc.stderr
            code = proc.returncode
        except subprocess.TimeoutExpired as e:
            text, code = f"timeout after {timeout}s\n{e.stdout or ''}", -1
        (LOGS / f"pytest_{key}.log").write_text(text)
        lines = [line for line in text.splitlines() if line.strip()]
        summary = [line for line in lines if " passed" in line or " failed" in line]
        out[key] = {
            "exit_code": code,
            "seconds": round(time.time() - start, 1),
            "summary": summary[-1] if summary else (lines[-1] if lines else ""),
            "failures": [line for line in lines if line.startswith(("FAILED", "ERROR", "E "))][
                :25
            ],
        }
        say(f"pytest {key}: exit {code}, {out[key]['summary']}")
    return out


STEPS = [
    ("images", step_images),
    ("smoke", step_smoke),
    ("hf_v15", step_hf_v15),
    ("sgl_hf5", step_sgl_hf5),
    ("sgl_orig", step_sgl_orig),
    ("pytest", step_pytest),
    ("hf_v10", step_hf_v10),
    ("sgl_v10", step_sgl_v10),
]


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------


def _fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def summarize_ab(hf, lines):
    runs, nll = hf.get("runs", {}), hf.get("nll", {})
    if not runs:
        lines.append("No runs. Errors:")
        lines += ["    " + error["trace"][-500:] for error in hf.get("errors", [])]
        return
    lines.append(f"layout patch check: {hf.get('layout_patch')}")
    lines.append("")
    lines.append("| case | NLL(gt) hf5 | NLL(gt) orig | CER hf5 | CER orig | recall hf5 | recall orig | IoU hf5 | IoU orig |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    wins = {"hf5": 0, "orig": 0}
    columns = {key: [] for key in ("n5", "no", "c5", "co", "r5", "ro")}
    for name, a in runs.get("hf5/none", {}).items():
        b = runs.get("orig/none", {}).get(name)
        if b is None:
            continue
        n5 = ((nll.get("hf5", {}).get(name) or {}).get("gt") or {}).get("mean")
        no = ((nll.get("orig", {}).get(name) or {}).get("gt") or {}).get("mean")
        if n5 is not None and no is not None and n5 != no:
            wins["hf5" if n5 < no else "orig"] += 1
        spot_a = (a["scores"].get("spot") or {}).get("mean_iou")
        spot_b = (b["scores"].get("spot") or {}).get("mean_iou")
        is_spot = name.endswith("_spot")
        c5 = None if is_spot else a["scores"]["cer"]
        co = None if is_spot else b["scores"]["cer"]
        for key, value in zip(
            ("n5", "no", "c5", "co", "r5", "ro"),
            (n5, no, c5, co, a["scores"]["line_recall"], b["scores"]["line_recall"]),
        ):
            columns[key].append(value)
        lines.append(
            f"| {name} | {_fmt(n5)} | {_fmt(no)} | {_fmt(c5)} | {_fmt(co)} | "
            f"{_fmt(a['scores']['line_recall'])} | {_fmt(b['scores']['line_recall'])} | "
            f"{_fmt(spot_a)} | {_fmt(spot_b)} |"
        )
    lines.append(
        f"| mean | {_fmt(_mean(columns['n5']))} | {_fmt(_mean(columns['no']))} | "
        f"{_fmt(_mean(columns['c5']))} | {_fmt(_mean(columns['co']))} | "
        f"{_fmt(_mean(columns['r5']))} | {_fmt(_mean(columns['ro']))} | - | - |"
    )
    lines.append("")
    lines.append(f"Lower NLL(gt): hf5 on {wins['hf5']} cases, orig on {wins['orig']} cases.")
    for key, records in runs.items():
        finishes = {}
        for record in records.values():
            finishes[record["finish"]] = finishes.get(record["finish"], 0) + 1
        cers = [r["scores"]["cer"] for n, r in records.items() if not n.endswith("_spot")]
        tokens = sum(r["completion_tokens"] for r in records.values())
        seconds = sum(r["seconds"] for r in records.values())
        lines.append(
            f"- transformers {key}: mean CER {_fmt(_mean(cers))}, finish {finishes}, "
            f"{tokens} tokens in {seconds:.0f}s"
        )
    if hf.get("errors"):
        lines.append(f"{len(hf['errors'])} error(s): " + "; ".join(e["where"] for e in hf["errors"]))


def summarize_alignment(title, rows, lines):
    if not rows:
        return
    valid = {name: row for name, row in rows.items() if row}
    equal = sum(row["equal"] for row in valid.values())
    tokens_equal = sum(row["prompt_tokens_equal"] for row in valid.values())
    lines.append(
        f"- {title}: same text {equal}/{len(valid)}, same prompt token count "
        f"{tokens_equal}/{len(valid)}, mean text distance "
        f"{_fmt(_mean([row['distance'] for row in valid.values()]), 4)}"
    )
    differ = [f"{name} ({row['distance']})" for name, row in valid.items() if not row["equal"]]
    if differ:
        lines.append(f"  - differ: {', '.join(differ)}")
    bad = [f"{name} {row['prompt_tokens']}" for name, row in valid.items() if not row["prompt_tokens_equal"]]
    if bad:
        lines.append(f"  - prompt tokens [sglang, transformers]: {', '.join(bad)}")


def summarize_sglang(name, record, lines):
    if not record:
        lines.append("Not run.")
        return
    server = record.get("server", {})
    lines.append(f"code: {record.get('code')}; server: {server.get('cmd')}")
    if not server.get("ready"):
        lines.append(f"SERVER DID NOT START: {server.get('launch_error')}")
        lines += ["    " + line[:300] for line in (server.get("log_tail") or [])[-25:]]
        return
    lines.append(
        f"start-up {server.get('startup_s')}s, GPU {server.get('gpu_used_mib')} MiB, "
        f"{server.get('server_info')}"
    )
    if record.get("error"):
        lines.append("ERROR: " + record["error"][-800:])
    none = record.get("none", {})
    failed = [f"{n} ({r.get('status')}: {str(r.get('error'))[:200]})" for n, r in none.items() if r.get("status") != 200]
    if failed:
        lines.append(f"- failed requests: {'; '.join(failed)}")
    cers = [(r.get("scores") or {}).get("cer") for n, r in none.items() if not n.endswith("_spot")]
    lines.append(
        f"- sglang alone, no penalty: mean CER {_fmt(_mean(cers))}, mean line recall "
        f"{_fmt(_mean([(r.get('scores') or {}).get('line_recall') for r in none.values()]))}"
    )
    summarize_alignment("vs transformers, no penalty", record.get("vs_hf_none"), lines)
    summarize_alignment(
        "repetition_penalty 1.08 vs transformers with output-only penalty",
        record.get("vs_hf_output_only"),
        lines,
    )
    summarize_alignment(
        "repetition_penalty 1.08 vs transformers official (prompt and output)",
        record.get("vs_hf_official"),
        lines,
    )
    speeds = [
        r["completion_tokens"] / r["seconds"]
        for r in none.values()
        if r.get("status") == 200 and (r.get("completion_tokens") or 0) >= 100 and r["seconds"] > 0
    ]
    if speeds:
        lines.append(f"- one request at a time: {_fmt(_mean(speeds), 1)} output tokens/s on long answers")
    checks = record.get("checks")
    if checks:
        conc = checks["concurrent"]
        lines.append(
            f"- {conc['requests']} requests at once: {conc['tokens_per_s']} tokens/s, "
            f"same text as alone {conc['same_text']}/{conc['requests']}"
        )
        differ = [f"{n} ({row['distance']})" for n, row in conc["cases"].items() if not row["same_text"]]
        if differ:
            lines.append(f"  - differ: {', '.join(differ)}")
        lines.append(f"- same request again: {checks['cache_reuse']}")
        lines.append(f"- same size, other image: {checks['same_size_other_image']}")
        lines.append(f"- streaming: {checks['stream']}")
    lines.append(f"- server alive at the end: {record.get('alive_at_end')}")


def sample_outputs(lines):
    hf = load_step("hf_v15") or {}
    sgl = load_step("sgl_hf5") or {}
    orig = load_step("sgl_orig") or {}
    for name in ("lines4", "lines4_spot", "table", "scattered", "multi2", "cjk", "text_only"):
        lines.append(f"### {name}")
        for label, text in (
            ("transformers hf5", ((hf.get("runs", {}).get("hf5/none") or {}).get(name) or {}).get("text")),
            ("transformers orig", ((hf.get("runs", {}).get("orig/none") or {}).get(name) or {}).get("text")),
            ("sglang hf5", ((sgl.get("none") or {}).get(name) or {}).get("text")),
            ("sglang orig", ((orig.get("none") or {}).get(name) or {}).get("text")),
        ):
            shown = "(none)" if text is None else json.dumps(text[:420], ensure_ascii=False)
            lines.append(f"- {label}: {shown}")


def write_summary():
    """A bug here must not stop the remaining steps."""
    try:
        _write_summary()
    except Exception:
        say("summary failed:\n" + traceback.format_exc())


def _write_summary():
    lines = ["# HunyuanOCR on sglang, GPU session 1", ""]
    env = WORK / "env.txt"
    if env.exists():
        lines += ["```", env.read_text().strip(), "```", ""]
    lines.append("hf5 = layout of transformers 5.13+. orig = layout of the first release and of vLLM.")
    lines.append("")
    lines.append("## 1. Which layout do the 1.5 weights expect (transformers, no penalty)")
    summarize_ab(load_step("hf_v15") or {}, lines)
    lines += ["", "## 2. sglang as committed (hf5 layout), 1.5 weights"]
    summarize_sglang("sgl_hf5", load_step("sgl_hf5"), lines)
    lines += ["", "## 3. sglang with the orig layout, 1.5 weights"]
    summarize_sglang("sgl_orig", load_step("sgl_orig"), lines)
    lines += ["", "## 4. pytest"]
    for key, value in (load_step("pytest") or {}).items():
        if not isinstance(value, dict):
            continue
        lines.append(f"- {key}: exit {value['exit_code']}, {value['summary']} ({value['seconds']}s)")
        lines += [f"  - {line[:300]}" for line in value["failures"][:8]]
    lines += ["", "## 5. 1.0 weights with the 1.5 config (optional)"]
    v10 = load_step("hf_v10") or {}
    if v10.get("skipped"):
        lines.append(f"Skipped: {v10['skipped']}")
    else:
        summarize_ab(v10, lines)
        native = v10.get("native_v10_dir") or {}
        lines.append(
            f"transformers on the v1.0 folder as released: "
            f"{'loads' if native.get('runs') else 'does not load'}; "
            f"{json.dumps(native.get('runs') or native.get('errors'), ensure_ascii=False)[:600]}"
        )
    for layout, record in (load_step("sgl_v10") or {}).items():
        if isinstance(record, dict) and "server" in record:
            lines.append(f"### sglang, 1.0 weights, {layout} layout")
            summarize_sglang(f"sgl_v10_{layout}", record, lines)
    lines += ["", "## 6. Sample outputs (1.5 weights, no penalty)"]
    sample_outputs(lines)
    (RES / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def pack():
    with tarfile.open(WORK / "results.tgz", "w:gz") as tar:
        for path in (RES, LOGS, IMAGES / "manifest.json", WORK / "env.txt", WORK / "run.out"):
            if path.exists():
                tar.add(path, arcname=str(path.relative_to(WORK)))


def main():
    for path in (RES, LOGS):
        path.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["all"]
    names = [name for name, _ in STEPS]
    unknown = [name for name in wanted if name not in names + ["all", "summary"]]
    if unknown:
        raise SystemExit(f"unknown step(s) {unknown}; choose from {names + ['summary']}")
    for name, fn in STEPS:
        if "all" not in wanted and name not in wanted:
            continue
        if step_done(name) and not (FORCE and name in wanted):
            say(f"step {name}: already done, skipped")
            continue
        if SMOKE_GATE and name.startswith("sgl_") and not smoke_ready():
            say(f"step {name}: not run, the smoke server did not come up")
            continue
        say(f"step {name}: start")
        start = time.time()
        try:
            data = fn()
        except Exception:
            data = {"step_error": traceback.format_exc()}
            say(f"step {name} failed:\n{data['step_error']}")
        data["step_seconds"] = round(time.time() - start, 1)
        save_step(name, data)
        say(f"step {name}: done in {data['step_seconds']}s")
        write_summary()
    write_summary()
    pack()
    say(f"summary: {RES / 'SUMMARY.md'}; archive: {WORK / 'results.tgz'}")


if __name__ == "__main__":
    main()
