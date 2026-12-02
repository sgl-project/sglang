# SPDX-License-Identifier: Apache-2.0
"""Run Fast Sanity or Model Sanity inside an isolated candidate container."""

import argparse
import contextlib
import http.client
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from ppu_recipe import (
    GSM8K_GOLDEN_BAND_ABS,
    REPO_ROOT,
    _load_yaml,
    golden_path_for,
    resolve_launched_gpu_ids,
    resolve_recipe,
)

HOST = "http://127.0.0.1:9985"
MODEL = "recipe-model"
RESULTS = Path(os.environ.get("PPU_CI_ARTIFACT_DIR", "/artifacts")) / "results"
MODEL_SANITY_READY_TIMEOUTS = {
    # GLM's 141-shard cold load took 63 minutes on TP4 before CUDA graph capture and DeepGEMM warmup.
    "zai-org/GLM-5.3": 6600,
    # GLM Flash loaded 27 of 62 shards in 39 minutes.
    "zai-org/GLM-5.3-Flash": 6600,
    # MiniMax MXFP4/FP8 loaded 26 of 59 shards in 39 minutes.
    "MiniMaxAI/MiniMax-M3": 6600,
    # Both real-weight TP8 jobs were still loading MoE weights at 2400 seconds.
    "deepseek-ai/DeepSeek-V4-Pro": 6000,
    # DeepSeek V4 Flash 810E W8A8 DSPARK TP8 cold load + warmup hit 2396s against the 2400s default.
    "deepseek-ai/DeepSeek-V4-Flash": 6000,
    "moonshotai/Kimi-K2.6": 6000,
    # DeepSeek V4.1 Flash 810E W8A8 TP16 cold load + warmup headroom.
    "deepseek-ai/DeepSeek-V4.1-Flash": 5100,
    # The first Qwen TP4 run loaded 93 of 131 shards in 39 minutes.
    "Qwen/Qwen3.8-Flash-Next": 5100,
}


def phase(name):
    (RESULTS.parent / "worker-phase.txt").write_text(name + "\n")


def request(path, data=None, timeout=15):
    headers = {"Content-Type": "application/json"} if data is not None else {}
    return urlopen(Request(HOST + path, data=data, headers=headers), timeout=timeout)


class StartupError(RuntimeError):
    pass


def _pod_stop_grace_seconds() -> float | None:
    raw = os.environ.get("PPU_CI_POD_STOP_GRACE_SECONDS", "").strip()
    if not raw or not re.fullmatch(r"[0-9]+", raw):
        return None
    return float(int(raw))


def _kill_process_group_members(pgid: int, *, grace_s: float = 1.0) -> None:
    """Terminate any surviving members of a process group after leader exit."""
    if grace_s > 0:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _stop_process_group(process: subprocess.Popen) -> tuple[bool, int | None]:
    """Terminate process group; return (signal_sent, returncode)."""
    grace = _pod_stop_grace_seconds()
    if grace is None:
        term_timeout, kill_timeout, reap_grace = 15.0, 5.0, 1.0
    elif grace >= 4.0:
        term_timeout = min(15.0, grace - 2.0)
        kill_timeout = min(5.0, max(0.5, grace - term_timeout))
        reap_grace = min(1.0, max(0.1, grace - term_timeout))
    else:
        term_timeout = grace * 0.7
        kill_timeout = max(0.2, grace * 0.25)
        reap_grace = max(0.0, grace * 0.2)
    if process.poll() is not None:
        orig_rc = process.returncode
        _kill_process_group_members(process.pid, grace_s=reap_grace)
        return (False, orig_rc)
    signal_sent = True
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        signal_sent = False
    timed_out = False
    try:
        rc = process.wait(timeout=term_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        rc = process.wait(timeout=kill_timeout)
    _kill_process_group_members(process.pid, grace_s=0.0 if timed_out else reap_grace)
    return (signal_sent, rc)


@contextlib.contextmanager
def server(config, label, timings, ready_timeout):
    is_main = threading.current_thread() is threading.main_thread()
    sig_state = {"defer": True, "received": None}

    def _on_signal(signum, _frame):
        if sig_state["defer"]:
            if sig_state["received"] is None:
                sig_state["received"] = signum
            return
        sig_state["defer"] = True
        if sig_state["received"] is None:
            sig_state["received"] = signum
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    if is_main:
        prev_term = signal.signal(signal.SIGTERM, _on_signal)
        prev_int = signal.signal(signal.SIGINT, _on_signal)
    else:
        prev_term = None
        prev_int = None
    try:
        with (RESULTS / f"sglang_serve_{label}.log").open("wb") as log:
            phase("server_startup")
            start = time.monotonic()
            process = subprocess.Popen(
                config["argv"],
                env={**os.environ, **config["server_env"]},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                sig_state["defer"] = False
                if sig_state["received"] is not None:
                    raise SystemExit(128 + sig_state["received"])
                while time.monotonic() - start < ready_timeout:
                    if process.poll() is not None:
                        phase("server_exit")
                        raise StartupError("server_exit")
                    try:
                        with request("/health", timeout=3) as health:
                            if health.status != 200:
                                continue
                        with request("/health_generate", timeout=10) as generated:
                            if generated.status == 200:
                                break
                    except (URLError, TimeoutError, http.client.HTTPException, OSError):
                        time.sleep(1)
                else:
                    phase("readiness_timeout")
                    raise StartupError("readiness_timeout")
                timings["cold_start_s"] = round(time.monotonic() - start, 3)
                yield
                sig_state["defer"] = True
            finally:
                try:
                    sig_state["defer"] = True
                except SystemExit as exc:
                    sig_state["defer"] = True
                    if (
                        sig_state["received"] is None
                        and isinstance(exc.code, int)
                        and exc.code > 128
                    ):
                        sig_state["received"] = exc.code - 128
                _stop_process_group(process)
    finally:
        if is_main:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
        if sig_state["received"] is not None:
            raise SystemExit(128 + sig_state["received"])


def probes(cfg, *, fast):
    phase("chat_probe")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": cfg["prompt"]}],
        "temperature": 0.0,
        "seed": cfg.get("seed", 42),
        "max_tokens": cfg["max_tokens"],
    }
    if fast:
        payload.update(
            (key, cfg[key]) for key in ("temperature", "top_p", "top_k") if key in cfg
        )
    else:
        payload["thinking"] = {"type": "disabled"}
    with request(
        "/v1/chat/completions", json.dumps(payload).encode(), timeout=90
    ) as response:
        answer = json.load(response)["choices"][0]
    (RESULTS / "chat-probe-response.json").write_text(json.dumps(answer) + "\n")
    message = answer["message"]
    content = message.get("content")
    text_fields = (content, message.get("reasoning_content")) if fast else (content,)
    if (
        not any(isinstance(field, str) and field.strip() for field in text_fields)
        or not answer["finish_reason"]
    ):
        raise ValueError("incomplete non-streaming response")
    if not fast and not re.search(
        r"(?<!\d)" + re.escape(cfg["expected_substring"]) + r"(?!\d)", content
    ):
        raise ValueError("deterministic sanity answer did not match")

    payload["stream"] = True
    token_seen = False
    finish_seen = False
    done_seen = False
    with request(
        "/v1/chat/completions", json.dumps(payload).encode(), timeout=90
    ) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected SSE")
        for raw_line in response:
            line = raw_line.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done_seen = True
                break
            choice = json.loads(data)["choices"][0]
            token_seen |= any(
                bool(choice["delta"].get(field))
                for field in ("content", "reasoning_content")
            )
            finish_seen |= bool(choice.get("finish_reason"))
    if not (token_seen and finish_seen and done_seen):
        raise ValueError("incomplete SSE response")


def metrics_zero(text, names):
    values = {name: [] for name in names}
    for line in text.splitlines():
        match = re.fullmatch(r"([\w:]+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?", line)
        if match and match[1] in values:
            values[match[1]].append(float(match[2]))
    return all(
        samples and all(value == 0 for value in samples) for samples in values.values()
    )


def wait_zero(*names):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        with request("/metrics") as response:
            if metrics_zero(response.read().decode(), names):
                return
        time.sleep(1)
    raise TimeoutError("required metrics did not reach zero")


def flush():
    phase("cache_flush")
    wait_zero("sglang:num_running_reqs", "sglang:num_queue_reqs")
    with request("/flush_cache?timeout=10", b"") as response:
        if response.status != 200:
            raise ValueError("cache flush rejected")
    wait_zero("sglang:num_used_tokens")


def read_eval_reviews(directory, expected, score, count):
    # EvalScope's reviewed rows are the gate, together with the aggregate report.
    (source,) = directory.glob("**/reviews/*/gsm8k_main.jsonl")
    rows = {}
    with source.open() as contents:
        for line in contents:
            if not line.strip():
                continue
            row = json.loads(line)
            marking = row["sample_score"]
            question = marking.get("sample_id", row.get("index"))
            if type(question) not in (str, int) or not str(question).strip():
                raise ValueError("unstable question ID")
            question = str(question)
            if question in rows:
                raise ValueError("duplicate question ID")
            result = marking["score"]
            value = result["value"]
            if isinstance(value, dict):
                value = value.get("accuracy", value.get("acc"))
            if (
                result["status"] != "success"
                or result.get("main_score_name") not in (None, "accuracy", "acc")
                or type(value) not in (int, float)
                or value not in (0, 1)
            ):
                raise ValueError("missing binary question score")
            rows[question] = bool(value)
    correct = sum(rows.values())
    if not (
        len(rows) == expected == count
        and math.isfinite(score)
        and 0 <= score <= 1
        and correct == round(score * count)
        and abs(correct / count - score) <= 1 / count
    ):
        raise ValueError("question-level results did not reconcile")
    return rows, correct


def evaluate(stage, config):
    from evalscope import TaskConfig, run_task

    phase("gsm8k_eval")
    dataset = _load_yaml(REPO_ROOT / "test/ppu/policy/datasets/gsm8k.yaml")
    golden_path, chip = golden_path_for(config)
    try:
        golden = json.loads((REPO_ROOT / golden_path).read_text())
    except FileNotFoundError as exc:
        if chip != "810e":
            raise ValueError(f"missing measured GSM8K golden: {golden_path}") from exc
        golden = None
    else:
        if not isinstance(golden, dict):
            raise ValueError(f"invalid GSM8K golden: {golden_path}")
    expected = dataset["num_expected"]
    dataset_id = f"{dataset['id']}@{dataset['version']}"
    dataset_options = {
        key: dataset[key] for key in ("subset_list", "few_shot_num", "few_shot_random")
    }
    if (
        dataset["scoring"] != "evalscope-default"
        or expected != 1319
        or stage["dataset"] != dataset_id
        or stage["limit"] is not None
    ):
        raise ValueError("GSM8K evaluation contract mismatch")
    if golden is not None and (
        golden["schema_version"] != 2
        or golden["benchmark"] != "gsm8k"
        or golden["chip"] != chip
        or golden["model"] != config["golden_model_key"]
        or golden["checkpoint"] != config["hf_model_id"]
        or golden["serving"]["ppu_count"] != config["ppu_count"]
        or golden["generation"] != stage["generation"]
        or golden["dataset"]
        != {**dataset_options, "num_expected": expected, "dataset_id": dataset_id}
        or golden["tolerance"] != {"mode": "band", "abs": GSM8K_GOLDEN_BAND_ABS}
    ):
        raise ValueError("golden evaluation contract mismatch")
    directory = RESULTS / "evalscope"
    report = run_task(
        task_cfg=TaskConfig(
            model=MODEL,
            api_url=HOST + "/v1",
            api_key="EMPTY",
            eval_type="openai_api",
            datasets=["gsm8k"],
            dataset_args={
                "gsm8k": {
                    **dataset_options,
                    "filters": dataset["filters"],
                    "dataset_id": os.environ.get("PPU_CI_GSM8K_PATH", "/assets/gsm8k"),
                }
            },
            generation_config=stage["generation"],
            eval_batch_size=stage["eval_batch_size"],
            seed=stage["seed"],
            limit=None,
            work_dir=str(directory),
        )
    )["gsm8k"]
    score = float(
        report.score
        if getattr(report, "score", None) is not None
        else report.metrics[0].score
    )
    count = (
        report.num
        if getattr(report, "num", None) is not None
        else report.metrics[0].num
    )
    rows, correct = read_eval_reviews(directory, expected, score, count)
    with (RESULTS / "gsm8k_per_question.jsonl").open("w") as stream:
        for question, answer in rows.items():
            stream.write(
                json.dumps({"question_id": question, "correct": answer}) + "\n"
            )
    result = {
        "gsm8k_score": score,
        "gsm8k_correct": correct,
        "gsm8k_count": count,
        "baseline_established": golden is not None,
    }
    if golden is not None:
        result.update(
            golden_score=golden["score"],
            accuracy_within_band=abs(score - golden["score"]) <= GSM8K_GOLDEN_BAND_ABS,
        )
    return result


def bench_module_name():
    if (REPO_ROOT / "python/sglang/benchmark/serving.py").is_file():
        return "sglang.benchmark.serving"
    return (
        "sglang.benchmark.serving"
        if importlib.util.find_spec("sglang") is not None
        and importlib.util.find_spec("sglang.benchmark.serving") is not None
        else "sglang.bench_serving"
    )


def bench(stage, config, concurrency, requests, label):
    phase("micro_e2e")
    output = RESULTS / f"bench-{label}-{concurrency}.jsonl"
    spec = stage["input"]
    args = [
        "python3",
        "-I",
        "-B",
        "-m",
        bench_module_name(),
        "--backend",
        "sglang",
        "--host",
        "127.0.0.1",
        "--port",
        "9985",
        "--model",
        config["resolved_model"],
        "--served-model-name",
        MODEL,
        "--tokenizer",
        config["resolved_tokenizer"],
        "--dataset-name",
        "random-ids",
        "--random-input-len",
        str(spec["input_length"]),
        "--random-output-len",
        str(spec["output_length"]),
        "--random-range-ratio",
        str(spec["range_ratio"]),
        "--num-prompts",
        str(requests),
        "--max-concurrency",
        str(concurrency),
        "--warmup-requests",
        "0",
        "--seed",
        "42",
        "--ready-check-timeout-sec",
        "0",
        "--output-file",
        str(output),
    ]
    with (RESULTS / f"bench-{label}-{concurrency}.log").open("wb") as log:
        subprocess.run(
            args, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True
        )
    (row,) = output.read_text().splitlines()
    parsed = json.loads(row)
    if parsed["completed"] != requests or parsed["max_concurrency"] != concurrency:
        raise ValueError("native benchmark did not complete every request")


def run_evaluation(stage, config):
    eval_site = os.environ.get("PPU_CI_EVAL_SITE")
    if not eval_site:
        return evaluate(stage, config)
    args = [
        stage,
        {
            key: config[key]
            for key in ("golden_model_key", "hf_model_id", "ppu_count", "hardware")
        },
    ]
    launcher = (
        "import runpy, sys; sys.path[:0] = sys.argv[1:3]; del sys.argv[1:3]; "
        "runpy.run_module('recipe_runner', run_name='__main__')"
    )
    phase("gsm8k_eval")
    with (RESULTS / "evalscope.log").open("wb") as log:
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                launcher,
                eval_site,
                str(Path(__file__).resolve().parent),
                "--eval-worker",
            ],
            input=json.dumps(args).encode(),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return json.loads((RESULTS / "gsm8k-result.json").read_text())


def cached_model_path(repo_id, revision):
    from huggingface_hub import snapshot_download

    cache = Path(os.environ["HF_HUB_CACHE"])
    if revision is None:
        from huggingface_hub.file_download import repo_folder_name
        from huggingface_hub.utils import validate_repo_id

        validate_repo_id(repo_id)
        repo_dir = cache / repo_folder_name(repo_id=repo_id, repo_type="model")
        revision = (repo_dir / "refs/main").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected a pinned model snapshot")
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache,
            local_files_only=True,
        )
    )
    if snapshot.name != revision:
        raise ValueError("expected a pinned model snapshot")
    config_path = snapshot / "config.json"
    if not config_path.is_file():
        raise ValueError("offline model snapshot lacks config metadata")
    if not (snapshot / "tokenizer.json").is_file():
        config = json.loads(config_path.read_text())
        kimi_tokenizer_files = (
            "tokenizer_config.json",
            "tiktoken.model",
            "tokenization_kimi.py",
            "tool_declaration_ts.py",
        )
        if config.get("model_type") != "kimi_k25" or any(
            not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0
            for name in kimi_tokenizer_files
        ):
            raise ValueError("offline model snapshot lacks tokenizer metadata")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any(
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or not (snapshot / name).is_file()
        or (snapshot / name).stat().st_size == 0
        for name in shards
    ):
        raise ValueError("offline model snapshot has missing shards")
    return str(snapshot.resolve(strict=True)), revision


def run(policy_path, tier, queue_s):
    policy = _load_yaml(policy_path)
    recipe = REPO_ROOT / policy["recipe"]
    assets = RESULTS.parent / "assets.json"
    effective = resolve_recipe(recipe, policy_path=policy_path, tier=tier)
    expected_width = int(os.environ.get("RECIPE_PPU_COUNT", "8"))
    eff_topo = effective["topology"]
    if eff_topo["kind"] != "single_node" or eff_topo["nodes"] != 1:
        raise ValueError(
            f"unsupported single-node worker topology for policy {policy_path.stem}"
        )
    eff_launched = resolve_launched_gpu_ids(effective, context=policy_path.stem)
    allowed_widths = (
        {1, 4, 8, 16} if effective["hardware"] == "zhenwu_810e" else {2, 4, 8}
    )
    expected_board = (
        "OAM-810E" if effective["hardware"] == "zhenwu_810e" else "ZW-M890P"
    )
    if os.environ.get("PPU_CI_BOARD", "ZW-M890P") != expected_board:
        raise ValueError("incorrect recipe board for policy hardware")
    if (
        eff_topo["devices_per_node"] != expected_width
        or int(effective["ppu_count"]) != expected_width
        or expected_width not in allowed_widths
        or eff_launched != list(range(expected_width))
    ):
        raise ValueError("incorrect recipe identity or device width")
    revision = os.environ.get("PPU_CI_HF_MODEL_REVISION")
    revision_repo = os.environ.get("PPU_CI_HF_MODEL_REVISION_REPO")
    if (
        revision is not None
        and revision_repo is not None
        and effective["hf_model_id"] != revision_repo
    ):
        revision = None
    uses_cache_ref = revision is None and "PPU_CI_HF_CACHE_ROOT" in os.environ
    if revision is None and not uses_cache_ref:
        recipe_doc = _load_yaml(recipe)
        default_hf_id = recipe_doc.get("ppu", {}).get("hf_model_id") or recipe_doc.get(
            "model", {}
        ).get("model_id")
        if (
            effective["variant"] != "default"
            or effective["hf_model_id"] != default_hf_id
        ):
            raise ValueError(
                "container model mount only supports the default recipe checkpoint"
            )
        model_path = os.environ["PPU_RECIPE_CONTAINER_MODEL"]
    else:
        phase("model_cache_check")
        model_path, snapshot_revision = cached_model_path(
            effective["hf_model_id"], revision
        )
    assets.write_text(json.dumps({effective["assets"]["model"]: model_path}))

    resolve = dict(
        policy_path=policy_path,
        tier=tier,
        assets_map_path=assets,
        served_model_name=MODEL,
    )
    if uses_cache_ref:
        resolve["cache_revision"] = snapshot_revision
    config = resolve_recipe(recipe, **resolve)
    expected_width = int(os.environ.get("RECIPE_PPU_COUNT", "8"))
    if (
        config["ppu_count"] != expected_width
        or resolve_launched_gpu_ids(config, context=policy_path.stem)
        != list(range(expected_width))
        or policy["model_id"] != config["model_id"]
        or config["hf_model_id"] != effective["hf_model_id"]
        or config["resolved_model"] != model_path
        or config["resolved_tokenizer"] != model_path
    ):
        raise ValueError("incorrect recipe identity or device width")
    result = {
        "queue_s": queue_s,
        "config_digest": config["config_digest"],
        "parser_checked": True,
    }
    if tier == "fast_sanity":
        sanity = policy["tiers"][tier]
        cold_total = 0
        start = time.monotonic()
        has_layer_override = config["layer_override"] is not None
        full_ready_timeout = 1000
        if policy["model_id"] in {"zai-org/GLM-5.3", "Qwen/Qwen3.8-Flash-Next"}:
            # Cold graph capture and the first kernel compilation need extra time.
            full_ready_timeout = 1350
        try:
            with server(
                config,
                "fast_2l" if has_layer_override else "fast_full",
                result,
                420 if has_layer_override else full_ready_timeout,
            ):
                probes(sanity["probe"], fast=True)
        except StartupError as error:
            if not sanity.get("fallback_full_layers") or not has_layer_override:
                raise
            cold_total = time.monotonic() - start
            result["fallback_reason"] = str(error)
            config = resolve_recipe(recipe, **resolve, layer_override=None)
            with server(config, "fast_full", result, full_ready_timeout):
                probes(sanity["probe"], fast=True)
        result.update(
            config_digest=config["config_digest"],
            layer_override=config["layer_override"],
            cold_start_s=round(cold_total + result["cold_start_s"], 3),
            sse_verified=True,
        )
    else:
        stages = {stage["kind"]: stage for stage in policy["tiers"][tier]["stages"]}
        ready_timeout = MODEL_SANITY_READY_TIMEOUTS.get(policy["model_id"], 2400)
        with server(config, "model_sanity", result, ready_timeout):
            probes(stages["sanity"]["probe"], fast=False)
            result["sse_verified"] = True
            start = time.monotonic()
            result.update(run_evaluation(stages["evalscope"], config))
            result["eval_s"] = round(time.monotonic() - start, 3)
            stage = stages["bench"]
            if (
                stage["concurrencies"] != [1, 16]
                or stage["request_count_by_concurrency"] != {1: 8, 16: 32}
                or stage["cache_mode"] != "sanity_throughput_guard"
                or stage["engine"] != "sglang_bench"
            ):
                raise ValueError("incorrect micro-performance scope")
            start = time.monotonic()
            for concurrency in (1, 16):
                flush()
                result["kv_gauge_zero_verified"] = True
                bench(
                    stage,
                    config,
                    concurrency,
                    stage["warmup_count_by_concurrency"][concurrency],
                    "warmup",
                )
                flush()
                bench(
                    stage,
                    config,
                    concurrency,
                    stage["request_count_by_concurrency"][concurrency],
                    "measure",
                )
                result[f"c{concurrency}_passed"] = True
            result["bench_s"] = round(time.monotonic() - start, 3)
            result["cache_mode"] = stage["cache_mode"]
    result["outcome"] = "pass" if result.get("accuracy_within_band", True) else "fail"
    return result


def main():
    if sys.argv[1:] == ["--eval-worker"]:
        result = evaluate(*json.load(sys.stdin))
        (RESULTS / "gsm8k-result.json").write_text(json.dumps(result) + "\n")
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument("tier", choices=("fast_sanity", "model_sanity"))
    parser.add_argument("--queue-s", type=float, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result = run(args.policy, args.tier, args.queue_s)
    (RESULTS / "summary.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    return int(result["outcome"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
