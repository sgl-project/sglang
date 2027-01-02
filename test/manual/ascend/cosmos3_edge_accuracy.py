r"""Capture and compare a fixed Cosmos3-Edge Reasoner image/text sequence.

From the SGLang repository root, with the same source on both machines:

    MODEL=nvidia/Cosmos3-Edge
    REV=6afc1256321c3a8e623d89be3bc5117a1e90f96b
    sglang serve --model-type llm --model-path "$MODEL" --revision "$REV" \
        --device cuda --tp-size 4 --dtype bfloat16 --context-length 8192 \
        --disable-decode-cuda-graph --disable-prefill-cuda-graph --port 30000

On A3 use the same flags with --device npu --attention-backend ascend.
In a second shell on each machine (substitute npu/npu.json on A3):

    python3 test/manual/ascend/cosmos3_edge_accuracy.py record \
        --base-url http://127.0.0.1:30000 --device cuda --output gpu.json

Copy both JSON files to one machine, then run:

    python3 test/manual/ascend/cosmos3_edge_accuracy.py compare gpu.json npu.json

The score counts exact answers to four short, closed questions. The paired
images come from examples/frontend_language/quick_start/local_example_llava_next.py.
This is a regression corpus. Store the JSON with the server environment and
hardware inventory. A GPU capture supplies the measured reference. Compare
checks identical requests, prompt tokens, semantic scores and termination.
Output-token differences are reported. Add --exact-tokens to gate on them.
For a manually staged model directory, independently verify the weights against
the pinned snapshot before passing its local path and --revision to the server.
"""

import argparse
import base64
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

MODEL = "nvidia/Cosmos3-Edge"
REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"
REPO = Path(__file__).resolve().parents[3]
IMAGES = Path("examples/frontend_language/quick_start/images")
IMAGE_SHA256 = {
    "cat.jpeg": "b68a0600690df72c756d7b43db28e29d256ac7a069dbbfd2ada08dca2a18dcc0",
    "dog.jpeg": "f0f7ba82969c1481566e56e581f1fa44a33832c5e575a5016067cc1e02500031",
}
# image_token_id from the pinned Cosmos3-Edge config. The processor expands
# it to one placeholder per projected image feature before scheduler padding.
IMAGE_TOKEN_ID = 19
QUESTION = "Which animal is wearing sunglasses? Answer with one word: cat or dog."
CASES = (
    ("cat", "cat.jpeg", QUESTION, "cat"),
    ("dog", "dog.jpeg", QUESTION, "dog"),
    ("text_only", None, "What is 8 + 9? Answer with the number only.", "17"),
    ("cat_again", "cat.jpeg", QUESTION, "cat"),
)
DECODING = {
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0,
    "top_p": 1,
    "top_k": 1,
    "max_tokens": 16,
    "stop": None,
    "ignore_eos": False,
    "stream": False,
    "return_token_ids": True,
}


def make_messages(image, prompt):
    if image is None:
        return [{"role": "user", "content": prompt}]
    data = (REPO / IMAGES / image).read_bytes()
    if hashlib.sha256(data).hexdigest() != IMAGE_SHA256[image]:
        raise ValueError(f"Unexpected fixture bytes: {IMAGES / image}")
    image_url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def assess(choice, image, expected):
    text = (choice.get("message", {}).get("content") or "").strip()
    prompt_ids = choice.get("prompt_token_ids") or []
    image_tokens = prompt_ids.count(IMAGE_TOKEN_ID)
    checks = {
        "answer": text.casefold().rstrip(".! ") == expected,
        "normal_stop": choice.get("finish_reason") == "stop",
        "has_input_and_output_ids": bool(
            prompt_ids and choice.get("response_token_ids")
        ),
        "image_placeholders": image_tokens > 1 if image else image_tokens == 0,
    }
    return {"text": text, "image_tokens": image_tokens, "checks": checks}


def record(base_url, device):
    base_url = base_url.rstrip("/")
    with requests.Session() as session:

        def get(path):
            response = session.get(base_url + path, timeout=30)
            response.raise_for_status()
            return response.json()

        model = get("/model_info")
        server = get("/server_info")
        if "Cosmos3EdgeForConditionalGeneration" not in (
            model.get("architectures") or []
        ):
            raise ValueError(
                f"Unexpected model architecture: {model.get('architectures')}"
            )
        if model.get("has_image_understanding") is not True:
            raise ValueError("The server does not advertise image understanding")
        if server.get("device") != device:
            raise ValueError(
                f"Requested {device}, server reports {server.get('device')}"
            )
        if any(info.get("load_format") == "dummy" for info in (model, server)):
            raise ValueError("Accuracy evaluation requires real checkpoint weights")
        # A local HF snapshot may be served without a --revision argument.
        model_path = model["model_path"]
        if server.get("revision") != REVISION and Path(model_path).parts[-2:] != (
            "snapshots",
            REVISION,
        ):
            raise ValueError(
                f"Expected revision {REVISION}, got {server.get('revision')} for {model_path}"
            )
        capture = {
            "schema": 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": MODEL,
            "revision": REVISION,
            "model_info": model,
            "server_info": {
                key: server.get(key)
                for key in (
                    "version",
                    "device",
                    "revision",
                    "dtype",
                    "quantization",
                    "kv_cache_dtype",
                    "tp_size",
                    "context_length",
                    "attention_backend",
                    "mm_attention_backend",
                    "chat_template",
                    "mm_process_config",
                )
            },
            "decoding": DECODING,
            "cases": [],
        }
        for name, image, prompt, expected in CASES:
            messages = make_messages(image, prompt)
            case = {
                "name": name,
                "prompt": prompt,
                "expected": expected,
                "image": str(IMAGES / image) if image else None,
                "image_sha256": IMAGE_SHA256.get(image),
                "response": None,
            }
            capture["cases"].append(case)
            try:
                response = session.post(
                    base_url + "/v1/chat/completions",
                    json={
                        "model": model["served_model_name"],
                        "messages": messages,
                        **DECODING,
                    },
                    timeout=180,
                )
                # Keep a bad response with its case so a later success cannot hide it.
                case["status"] = response.status_code
                if not response.ok:
                    case["error"] = response.text[:4000]
                    continue
                case["response"] = response.json()
                choice = case["response"]["choices"][0]
                case.update(assess(choice, image, expected))
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                case["error"] = str(exc)
    first, repeat = capture["cases"][0], capture["cases"][-1]
    if "error" not in first and "error" not in repeat:
        initial, final = (case["response"]["choices"][0] for case in (first, repeat))
        for key in ("prompt_token_ids", "response_token_ids"):
            repeat["checks"][f"repeat_{key}"] = initial.get(key) == final.get(key)
    return capture


def summarize(capture):
    rows = []
    for case in capture["cases"]:
        failures = [name for name, ok in case.get("checks", {}).items() if not ok]
        if "error" in case:
            failures.append(case["error"])
        rows.append(
            {
                "case": case["name"],
                "expected": case["expected"],
                "text": case.get("text"),
                "image_tokens": case.get("image_tokens"),
                "failures": failures,
            }
        )
    score = sum(
        case.get("checks", {}).get("answer", False) for case in capture["cases"]
    )
    return {
        "correct": score,
        "total": len(rows),
        "cases": rows,
        "passed": all(not row["failures"] for row in rows),
    }


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def compare(gpu, npu, exact_tokens):
    for capture, device in ((gpu, "cuda"), (npu, "npu")):
        if (
            capture["schema"],
            capture["model"],
            capture["revision"],
            capture["server_info"]["device"],
        ) != (1, MODEL, REVISION, device):
            raise ValueError(f"Expected a {device} capture of {MODEL} at {REVISION}")
        signature = [
            (case["name"], case["image_sha256"], case["prompt"], case["expected"])
            for case in capture["cases"]
        ]
        expected = [
            (name, IMAGE_SHA256.get(image), prompt, label)
            for name, image, prompt, label in CASES
        ]
        if signature != expected or capture["decoding"] != DECODING:
            raise ValueError(f"Corpus or decoding settings differ in {device} capture")
    for key in (
        "dtype",
        "quantization",
        "kv_cache_dtype",
        "tp_size",
        "context_length",
        "chat_template",
        "mm_process_config",
    ):
        if gpu["server_info"][key] != npu["server_info"][key]:
            raise ValueError(f"Serving setting differs: {key}")
    summaries = {key: summarize(report) for key, report in (("gpu", gpu), ("npu", npu))}
    passed = all(summary["passed"] for summary in summaries.values())
    rows = []
    for a, b in zip(gpu["cases"], npu["cases"]):
        row = {"case": a["name"], "gpu_text": a.get("text"), "npu_text": b.get("text")}
        rows.append(row)
        if any(
            not case.get("checks", {}).get("has_input_and_output_ids")
            for case in (a, b)
        ):
            row["error"] = "Cannot compare missing input/output token IDs"
            passed = False
            continue
        ref, actual = (case["response"]["choices"][0] for case in (a, b))
        prompt_diff = first_difference(
            ref["prompt_token_ids"], actual["prompt_token_ids"]
        )
        output_diff = first_difference(
            ref["response_token_ids"], actual["response_token_ids"]
        )
        same_stop = all(
            ref.get(key) == actual.get(key) for key in ("finish_reason", "matched_stop")
        )
        row.update(
            first_input_token_difference=prompt_diff,
            first_output_token_difference=output_diff,
            same_stop=same_stop,
        )
        passed &= (
            prompt_diff is None
            and same_stop
            and (not exact_tokens or output_diff is None)
        )
    return {
        **summaries,
        "differences": rows,
        "exact_tokens_required": exact_tokens,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("record", help="Run the corpus on one SGLang server")
    collect.add_argument("--base-url", required=True, help="Server root, without /v1")
    collect.add_argument("--device", choices=("cuda", "npu"), required=True)
    collect.add_argument("--output", type=Path, required=True)
    diff = commands.add_parser("compare", help="Compare two recorded JSON files")
    diff.add_argument("gpu", type=Path)
    diff.add_argument("npu", type=Path)
    diff.add_argument("--exact-tokens", action="store_true")
    args = parser.parse_args()
    if args.command == "record":
        capture = record(args.base_url, args.device)
        args.output.write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")
        result = summarize(capture)
    else:
        result = compare(
            *(
                json.loads(path.read_text(encoding="utf-8"))
                for path in (args.gpu, args.npu)
            ),
            args.exact_tokens,
        )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
