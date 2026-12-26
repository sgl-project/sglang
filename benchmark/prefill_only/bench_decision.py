"""SGLang Decision Benchmark Script

Benchmarks the /v1/systemone and /v1/decisions multi-question scoring APIs
over HTTP with either synthetic inputs or custom JSON request files.

Features:
- HTTP-only closed-loop implementation with connection reuse and pre-encoded
  request bytes
- Supports both /v1/systemone and /v1/decisions endpoints, synthetic states
  calibrated to --state-tokens, and custom --request-file payloads
- Enforces all-or-nothing request completion: missing answers, mismatched
  question IDs or types, unexpected candidates, invalid probabilities,
  non-200 responses (including redirects), and timeouts count as 0 completed
  questions and 1 failed request. Total duration includes failed requests.
- Reports requests/s, questions/s, input tokens/s, and request latency
  percentiles as JSON on stdout, with progress on stderr. Payload generation
  and warmup are excluded from measured timing.

Usage:
- Start an SGLang server serving a decision checkpoint:
    sglang serve --model-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \\
      --served-model-name decision-test --host 127.0.0.1 --port 30000
- Synthetic 56-question packed benchmark:
    python benchmark/prefill_only/bench_decision.py \\
      --model decision-test \\
      --tokenizer nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \\
      --endpoint /v1/systemone \\
      --attention-layout state_sees_no_questions \\
      --state-tokens 4096 --questions 56 --options 4 \\
      --concurrency 4 --num-requests 200 --warmup-requests 16
- Custom JSON payload benchmark:
    python benchmark/prefill_only/bench_decision.py \\
      --endpoint /v1/systemone --request-file request.json \\
      --concurrency 1 --num-requests 200 --warmup-requests 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
import msgspec
import numpy as np

_COLORS = ("red", "green", "blue", "yellow")


class QuestionExpectation(msgspec.Struct, frozen=True):
    kind: str
    candidates: frozenset[str]


class WorkerRequest(msgspec.Struct, frozen=True):
    endpoint: str
    usage_key: str
    mass_key: str
    raw_bytes: bytes
    questions: dict[str, QuestionExpectation]

    @property
    def num_questions(self) -> int:
        return len(self.questions)


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _is_probability(value: object) -> bool:
    return type(value) in (int, float) and 0.0 <= value <= 1.0 + 1e-6


def extract_question_expectations(
    payload: dict[str, Any], endpoint: str
) -> dict[str, QuestionExpectation]:
    raw_questions = payload.get("questions")
    expectations: dict[str, QuestionExpectation] = {}

    if endpoint == "/v1/systemone":
        if not isinstance(raw_questions, dict) or not raw_questions:
            raise ValueError("/v1/systemone requires a non-empty 'questions' object")
        for qid, question in raw_questions.items():
            if not isinstance(qid, str) or not isinstance(question, dict):
                raise TypeError(f"Invalid /v1/systemone question entry: {qid!r}")
            qtype = question.get("type")
            if qtype == "choice":
                criteria = question.get("criteria")
                if not isinstance(criteria, dict) or not criteria:
                    raise ValueError(
                        f"Question {qid!r} requires a non-empty criteria dict"
                    )
                candidates = frozenset(str(name) for name in criteria)
            elif qtype == "score":
                criteria = question.get("criteria")
                if not isinstance(criteria, list) or not criteria:
                    raise ValueError(
                        f"Question {qid!r} requires a non-empty criteria list"
                    )
                candidates = frozenset(str(i) for i in range(len(criteria)))
            elif qtype == "noul":
                candidates = frozenset({"yes", "no"})
            else:
                raise ValueError(f"Unsupported /v1/systemone question type: {qtype!r}")
            expectations[qid] = QuestionExpectation(kind=qtype, candidates=candidates)
        return expectations

    if endpoint == "/v1/decisions":
        if not isinstance(raw_questions, list) or not raw_questions:
            raise ValueError("/v1/decisions requires a non-empty 'questions' list")
        for item in raw_questions:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise TypeError(f"Invalid /v1/decisions question entry: {item!r}")
            qid = item["id"]
            if qid in expectations:
                raise ValueError(
                    f"Duplicate question id {qid!r} in /v1/decisions payload"
                )
            qtype = item.get("type")
            if qtype == "choice":
                options = item.get("options")
                if not isinstance(options, list) or not options:
                    raise ValueError(
                        f"Question {qid!r} requires a non-empty options list"
                    )
                candidates = frozenset(str(opt["name"]) for opt in options)
            elif qtype == "score":
                levels = item.get("levels")
                if not isinstance(levels, list) or not levels:
                    raise ValueError(
                        f"Question {qid!r} requires a non-empty levels list"
                    )
                candidates = frozenset(str(i) for i in range(len(levels)))
            elif qtype == "yes_no":
                candidates = frozenset({"yes", "no"})
            else:
                raise ValueError(f"Unsupported /v1/decisions question type: {qtype!r}")
            expectations[qid] = QuestionExpectation(kind=qtype, candidates=candidates)
        return expectations

    raise ValueError(f"Unsupported endpoint: {endpoint!r}")


def _make_worker_request(
    payload: dict[str, Any], endpoint: str, raw_bytes: bytes | None = None
) -> WorkerRequest:
    questions = extract_question_expectations(payload, endpoint)
    encoded = (
        raw_bytes
        if raw_bytes is not None
        else json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    usage_key = "input_tokens" if endpoint == "/v1/systemone" else "prompt_tokens"
    mass_key = "x_label_mass" if endpoint == "/v1/systemone" else "label_mass"
    return WorkerRequest(
        endpoint=endpoint,
        usage_key=usage_key,
        mass_key=mass_key,
        raw_bytes=encoded,
        questions=questions,
    )


def _build_synthetic_state(tokenizer: Any, target_tokens: int, worker_id: int) -> str:
    sentences: list[str] = [f"Worker {worker_id} inventory."]
    idx = 100
    while True:
        color = _COLORS[(idx + worker_id) % len(_COLORS)]
        sentences.append(f"Box {idx} is {color}.")
        idx += 1
        if idx % 32 == 0:
            ids = tokenizer.encode(" ".join(sentences), add_special_tokens=False)
            if len(ids) >= target_tokens + 16:
                break

    text = tokenizer.decode(ids[:target_tokens], skip_special_tokens=True)
    for _ in range(16):
        cur_ids = tokenizer.encode(text, add_special_tokens=False)
        diff = target_tokens - len(cur_ids)
        if diff == 0:
            return text
        if diff > 0:
            text = text + (" item" * diff)
        else:
            text = tokenizer.decode(cur_ids[:target_tokens], skip_special_tokens=True)
            if len(tokenizer.encode(text, add_special_tokens=False)) == target_tokens:
                return text
            words = text.split(" ")
            if len(words) > 1:
                text = " ".join(words[:-1])

    actual = len(tokenizer.encode(text, add_special_tokens=False))
    if actual != target_tokens:
        raise ValueError(
            f"Could not construct exact {target_tokens}-token synthetic state "
            f"(got {actual} tokens)"
        )
    return text


def _build_synthetic_questions(
    endpoint: str, num_questions: int, question_type: str, num_options: int
) -> dict[str, Any] | list[dict[str, Any]]:
    option_names = [f"option_{i}" for i in range(num_options)]
    if endpoint == "/v1/systemone":
        s1_kind = "noul" if question_type in ("yes_no", "noul") else question_type
        questions_dict: dict[str, Any] = {}
        for q_idx in range(num_questions):
            prompt = f"Evaluate item {100 + q_idx}?"
            if s1_kind == "choice":
                questions_dict[str(q_idx)] = {
                    "type": "choice",
                    "instructions": prompt,
                    "criteria": {name: name for name in option_names},
                }
            elif s1_kind == "score":
                questions_dict[str(q_idx)] = {
                    "type": "score",
                    "instructions": prompt,
                    "criteria": [f"level {i}" for i in range(num_options)],
                }
            else:
                questions_dict[str(q_idx)] = {
                    "type": "noul",
                    "instructions": prompt,
                }
        return questions_dict

    dec_kind = "yes_no" if question_type in ("yes_no", "noul") else question_type
    questions_list: list[dict[str, Any]] = []
    for q_idx in range(num_questions):
        prompt = f"Evaluate item {100 + q_idx}?"
        if dec_kind == "choice":
            questions_list.append(
                {
                    "id": str(q_idx),
                    "type": "choice",
                    "question": prompt,
                    "options": [
                        {"name": name, "description": name} for name in option_names
                    ],
                }
            )
        elif dec_kind == "score":
            questions_list.append(
                {
                    "id": str(q_idx),
                    "type": "score",
                    "question": prompt,
                    "levels": [f"level {i}" for i in range(num_options)],
                }
            )
        else:
            questions_list.append(
                {
                    "id": str(q_idx),
                    "type": "yes_no",
                    "question": prompt,
                }
            )
    return questions_list


def build_worker_requests(args: argparse.Namespace) -> tuple[list[WorkerRequest], str]:
    if args.request_file:
        files: list[Path] = args.request_file
        if len(files) not in (1, args.concurrency):
            raise ValueError(
                f"Pass either 1 --request-file or exactly --concurrency ({args.concurrency}) "
                f"files; got {len(files)}"
            )
        loaded: list[WorkerRequest] = []
        default_model = "default" if args.endpoint == "/v1/decisions" else None
        models: set[str] = set()
        for path in files:
            raw_bytes = path.read_bytes()
            payload = json.loads(raw_bytes)
            if not isinstance(payload, dict):
                raise TypeError(f"Request file {path} must contain a JSON object")
            if args.endpoint == "/v1/systemone" and "state" not in payload:
                raise ValueError(f"{path} is missing 'state' for /v1/systemone")
            if args.endpoint == "/v1/decisions" and "input" not in payload:
                raise ValueError(f"{path} is missing 'input' for /v1/decisions")
            if args.model is not None and payload.get("model") != args.model:
                payload["model"] = args.model
                raw_bytes = None
            model = payload.get("model", default_model)
            if not isinstance(model, str) or not model:
                raise ValueError(f"{path} requires a valid 'model' or --model")
            models.add(model)
            loaded.append(_make_worker_request(payload, args.endpoint, raw_bytes))
        if len(models) != 1:
            raise ValueError(
                "Request files must use the same model. Pass --model to override all files."
            )
        if len(loaded) == 1 and args.concurrency > 1:
            loaded = loaded * args.concurrency
        return loaded, models.pop()

    from sglang.srt.hf_transformers import get_tokenizer

    tokenizer_source = args.tokenizer or args.model
    tokenizer = get_tokenizer(tokenizer_source)
    questions = _build_synthetic_questions(
        args.endpoint, args.questions, args.question_type, args.options
    )
    requests: list[WorkerRequest] = []
    for worker_id in range(args.concurrency):
        state_text = _build_synthetic_state(tokenizer, args.state_tokens, worker_id)
        if args.endpoint == "/v1/systemone":
            payload: dict[str, Any] = {
                "model": args.model,
                "state": state_text,
                "questions": questions,
            }
        else:
            payload = {
                "model": args.model,
                "input": state_text,
                "questions": questions,
            }
        if args.attention_layout != "server-default":
            payload["read_kwargs"] = {
                "decision_attention_layout": args.attention_layout
            }
        requests.append(_make_worker_request(payload, args.endpoint))
    return requests, args.model


def validate_response(data: object, req: WorkerRequest) -> int:
    """Validate a complete decision response; return server-reported input tokens."""
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object response, got {type(data).__name__}")
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("Response missing 'answers' object")

    expected_ids = set(req.questions)
    actual_ids = set(answers)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        unexpected = sorted(actual_ids - expected_ids)[:5]
        raise ValueError(
            f"Answer IDs mismatch (expected {len(expected_ids)}, got {len(actual_ids)}; "
            f"missing={missing}, unexpected={unexpected})"
        )

    for qid, qspec in req.questions.items():
        ans = answers[qid]
        if not isinstance(ans, dict):
            raise TypeError(f"Answer for question {qid!r} is not an object")
        if ans.get("type") != qspec.kind:
            raise ValueError(
                f"Question {qid!r} expected type {qspec.kind!r}, got {ans.get('type')!r}"
            )
        # System One heads that score only the candidates omit x_label_mass.
        if req.endpoint == "/v1/decisions" or req.mass_key in ans:
            mass = ans.get(req.mass_key)
            if not _is_finite_number(mass):
                raise ValueError(
                    f"Question {qid!r} has invalid {req.mass_key}: {mass!r}"
                )
        if qspec.kind == "noul":
            noul = ans.get("noul")
            if not _is_probability(noul):
                raise ValueError(f"Question {qid!r} has invalid noul score: {noul!r}")
            continue

        probs = ans.get("probabilities")
        if not isinstance(probs, dict) or set(probs) != qspec.candidates:
            got = sorted(probs) if isinstance(probs, dict) else type(probs).__name__
            raise ValueError(
                f"Question {qid!r} candidates mismatch: expected "
                f"{sorted(qspec.candidates)}, got {got}"
            )
        for cand, prob in probs.items():
            if not _is_probability(prob):
                raise ValueError(
                    f"Question {qid!r} candidate {cand!r} has invalid probability: {prob!r}"
                )
        if qspec.kind == "choice":
            choice = ans.get("choice")
            if not isinstance(choice, str) or choice not in qspec.candidates:
                raise ValueError(f"Question {qid!r} has invalid choice: {choice!r}")
        elif qspec.kind == "score" and not _is_finite_number(ans.get("score")):
            raise ValueError(
                f"Question {qid!r} has invalid score: {ans.get('score')!r}"
            )

    usage = data.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("Response missing 'usage' object")
    tokens = usage.get(req.usage_key)
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"Invalid usage.{req.usage_key}: {tokens!r}")
    return tokens


async def run_requests(
    *,
    session: aiohttp.ClientSession,
    url: str,
    worker_requests: list[WorkerRequest],
    count: int,
    concurrency: int,
) -> tuple[list[float], int, int, list[str], float]:
    indices = iter(range(count))
    latencies: list[float] = []
    completed_questions = 0
    completed_tokens = 0
    errors: list[str] = []
    headers = {"Content-Type": "application/json"}

    async def worker(worker_id: int) -> None:
        nonlocal completed_questions, completed_tokens
        req = worker_requests[worker_id % len(worker_requests)]
        for index in indices:
            start = time.perf_counter()
            try:
                async with session.post(
                    url, data=req.raw_bytes, headers=headers, allow_redirects=False
                ) as response:
                    body = await response.read()
                    elapsed = time.perf_counter() - start
                    if response.status != 200:
                        snippet = body.decode("utf-8", errors="replace")[:500]
                        raise ValueError(f"HTTP {response.status}: {snippet}")
                    tokens = validate_response(json.loads(body), req)
                latencies.append(elapsed)
                completed_questions += req.num_questions
                completed_tokens += tokens
            except (
                aiohttp.ClientError,
                TimeoutError,
                UnicodeDecodeError,
                TypeError,
                ValueError,
            ) as exc:
                error = f"Request {index}: {type(exc).__name__}: {exc}"
                print(error, file=sys.stderr, flush=True)
                errors.append(error)

    start = time.perf_counter()
    active_workers = min(count, concurrency)
    await asyncio.gather(*(worker(w) for w in range(active_workers)))
    return (
        latencies,
        completed_questions,
        completed_tokens,
        errors,
        time.perf_counter() - start,
    )


async def benchmark(args: argparse.Namespace) -> bool:
    worker_requests, model_name = build_worker_requests(args)
    url = args.base_url.rstrip("/") + args.endpoint
    questions_per_req = [r.num_questions for r in worker_requests]
    q_desc = (
        str(questions_per_req[0])
        if len(set(questions_per_req)) == 1
        else f"{min(questions_per_req)}..{max(questions_per_req)}"
    )
    print(
        f"URL: {url}\n"
        f"Questions/request: {q_desc}, concurrency: {args.concurrency}, "
        f"warmup: {args.warmup_requests}, measured: {args.num_requests}",
        file=sys.stderr,
        flush=True,
    )

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=connector, trust_env=False
    ) as session:
        if args.warmup_requests > 0:
            _, _, _, warmup_errors, _ = await run_requests(
                session=session,
                url=url,
                worker_requests=worker_requests,
                count=args.warmup_requests,
                concurrency=args.concurrency,
            )
            if warmup_errors:
                raise RuntimeError("Warmup failed; benchmark was not run")
            print(
                "Warmup complete; starting measured requests.",
                file=sys.stderr,
                flush=True,
            )

        (
            latencies,
            completed_questions,
            completed_tokens,
            errors,
            duration,
        ) = await run_requests(
            session=session,
            url=url,
            worker_requests=worker_requests,
            count=args.num_requests,
            concurrency=args.concurrency,
        )

    completed = len(latencies)
    result = {
        "model": model_name,
        "base_url": args.base_url,
        "endpoint": args.endpoint,
        "attention_layout": (
            None
            if args.request_file
            else (
                None
                if args.attention_layout == "server-default"
                else args.attention_layout
            )
        ),
        "state_tokens": None if args.request_file else args.state_tokens,
        "questions_per_request": (
            questions_per_req[0]
            if len(set(questions_per_req)) == 1
            else questions_per_req
        ),
        "concurrency": args.concurrency,
        "warmup_requests": args.warmup_requests,
        "num_requests": args.num_requests,
        "completed": completed,
        "failed": len(errors),
        "completed_questions": completed_questions,
        "duration_s": duration,
        "requests_per_s": completed / duration if duration > 0 else 0.0,
        "questions_per_s": completed_questions / duration if duration > 0 else 0.0,
        "input_tokens_per_s": completed_tokens / duration if duration > 0 else 0.0,
        "latency_ms": (
            {
                "mean": float(np.mean(latencies) * 1000),
                **{
                    f"p{p}": float(np.percentile(latencies, p) * 1000)
                    for p in (50, 90, 95, 99)
                },
            }
            if latencies
            else None
        ),
        "errors": errors,
    }
    output = json.dumps(result, indent=2)
    print(output)
    if args.output_file:
        args.output_file.write_text(output + "\n", encoding="utf-8")
    return not errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        help="Required for synthetic inputs. Overrides the model in all request files.",
    )
    parser.add_argument(
        "--tokenizer",
        help="Tokenizer path/repo for synthetic --state-tokens sizing (defaults to --model)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument(
        "--endpoint",
        choices=("/v1/systemone", "/v1/decisions"),
        default="/v1/systemone",
    )
    parser.add_argument(
        "--request-file",
        type=Path,
        action="append",
        help="Pass one JSON payload or one per worker. All must use the same model. "
        "For /v1/decisions, omitted model names default to 'default'.",
    )
    parser.add_argument(
        "--attention-layout",
        choices=(
            "server-default",
            "state_sees_no_questions",
            "state_sees_own_question",
        ),
        default="server-default",
        help="read_kwargs.decision_attention_layout for synthetic payloads",
    )
    parser.add_argument("--state-tokens", type=int, default=4096)
    parser.add_argument("--questions", type=int, default=56)
    parser.add_argument(
        "--question-type",
        choices=("choice", "score", "yes_no", "noul"),
        default="choice",
    )
    parser.add_argument("--options", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--warmup-requests", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-file", type=Path)

    args = parser.parse_args(argv)
    if not args.request_file and not args.model:
        parser.error("--model is required unless --request-file is provided")

    for name in (
        "state_tokens",
        "questions",
        "options",
        "concurrency",
        "num_requests",
        "timeout",
    ):
        value = vars(args)[name]
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be non-negative")
    if not args.request_file:
        if args.question_type in ("choice", "score") and args.options < 2:
            parser.error("--options must be at least 2 for choice and score questions")
        if args.question_type == "choice" and args.options > 26:
            parser.error("--options must be at most 26 for choice questions")
        if args.question_type == "score" and args.options > 10:
            parser.error("--options must be at most 10 for score questions")
    return args


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(benchmark(parse_args())) else 1)
