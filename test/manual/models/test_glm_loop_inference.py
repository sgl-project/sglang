"""Check a running GLM LoopLM checkpoint across serving configurations.

Run once with --output baseline.json, then pass --reference baseline.json
when testing another TP/EP/attention-DP topology, MTP, a prefill/decode router
or an encoder-disaggregated language server (--images). Checkpoint files are
only read; the caller chooses where to save the verification results.

Past index_topk the default DSA Top-K kernel is not run-to-run reproducible,
and neither is DeepEP, so token differences are recorded rather than failed
(an exact tie between maximal logprobs separately); --strict-token-parity
makes them fail. Both sides of an exact comparison need
--dsa-topk-backend flashinfer with SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1
and no DeepEP.
"""

import argparse
import base64
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from sglang.srt.hf_transformers import get_tokenizer


def session():
    client = requests.Session()
    client.trust_env = False
    return client


def compare_greedy(expected, actual, case):
    left, right = expected["output_ids"], actual["output_ids"]
    for position, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token == right_token:
            continue
        for side, response in (("reference", expected), ("actual", actual)):
            candidates = response["meta_info"]["output_top_logprobs"][position]
            maximum = max(item[0] for item in candidates)
            tied = [item[1] for item in candidates if item[0] == maximum]
            if left_token in tied and right_token in tied:
                return dict(
                    kind="max_tie",
                    case=case,
                    position=position,
                    side=side,
                    tied_tokens=tied,
                    logprob=maximum,
                )
        return dict(
            kind="different_top1",
            case=case,
            position=position,
            reference_token=left_token,
            actual_token=right_token,
            reference_top5=expected["meta_info"]["output_top_logprobs"][position],
            actual_top5=actual["meta_info"]["output_top_logprobs"][position],
        )
    assert left == right, (case, left, right)
    return None


def passkey_payloads(tokenizer):
    """Retrieval prompts past index_topk, where the Top-K is a real selection.

    Every gsm8k-sized prompt fits inside the 2048-token Top-K, so the sparse
    attention is effectively dense there; only a long prompt makes the cycle-0
    selection, and the later-cycle prefix bank built from it, matter.
    """
    noise = tokenizer.encode(
        "The grass is green. The sky is blue. The sun is yellow. " * 600,
        add_special_tokens=False,
    )
    payloads, keys = [], []
    for length, key in ((3000, "71432"), (6000, "58219")):
        needle = tokenizer.encode(
            f" The pass key is {key}. Remember it. {key} is the pass key. ",
            add_special_tokens=False,
        )
        question = tokenizer.encode(
            "\nWhat is the pass key? The pass key is", add_special_tokens=False
        )
        budget = length - len(needle) - len(question)
        ids = noise[: budget // 2] + needle + noise[budget // 2 : budget] + question
        payloads.append(
            dict(
                input_ids=ids,
                sampling_params=dict(temperature=0, max_new_tokens=8),
                return_logprob=True,
                top_logprobs_num=5,
            )
        )
        keys.append((key,))
    return payloads, keys


def image_payloads():
    """Synthetic images whose completion-style answers are unambiguous."""

    def data_uri(image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def shape(kind, color, background):
        image = Image.new("RGB", (448, 336), background)
        box = (112, 84, 336, 252)
        draw = ImageDraw.Draw(image)
        (draw.ellipse if kind == "ellipse" else draw.rectangle)(box, fill=color)
        return image

    cases = (
        (
            Image.new("RGB", (336, 336), (220, 20, 20)),
            "What is the main color in this image?",
            ("red",),
        ),
        (
            shape("ellipse", (20, 40, 220), (255, 255, 255)),
            "What shape is drawn in this image?",
            ("oval", "ellipse", "circle"),
        ),
        (
            shape("box", (20, 180, 40), (0, 0, 0)),
            "What color is the shape in this image?",
            ("green",),
        ),
    )
    payloads = [
        dict(
            text=f"<|begin_of_image|><|image|><|end_of_image|>Question: {question}\nAnswer:",
            image_data=[data_uri(image)],
            sampling_params=dict(temperature=0, max_new_tokens=12),
            return_logprob=True,
            top_logprobs_num=5,
        )
        for image, question, _ in cases
    ]
    return payloads, [answers for _, _, answers in cases]


def run(args):
    base_url = args.base_url.rstrip("/")
    tokenizer = get_tokenizer(args.model_path)
    sampling = dict(temperature=0, max_new_tokens=24)
    prompts = [
        "The capital of France is",
        "Question: 1 + 1 = ?\nAnswer: 2\nQuestion: 7 + 8 = ?\nAnswer:",
        "中国的首都是",
        "def add(a, b):\n    return",
    ]
    payloads = [
        dict(
            text=text,
            sampling_params=sampling,
            return_logprob=True,
            top_logprobs_num=5,
        )
        for text in prompts
    ]
    suffix = tokenizer.encode("\nThe capital of France is", add_special_tokens=False)
    prefix = tokenizer.encode(
        "This is a record of apples and oranges. " * 500, add_special_tokens=False
    )
    for length in (127, 128, 129, 2200, 2800):
        payloads.append(
            dict(
                input_ids=prefix[: length - len(suffix)] + suffix,
                sampling_params=dict(temperature=0, max_new_tokens=16),
                return_logprob=True,
                top_logprobs_num=5,
            )
        )
    cache_index = len(payloads) - 1
    # The capital prompt's greedy continuation is a near tie between answering
    # and restating the question to answer in English, which rounding alone
    # (the DP rank, context parallelism) decides; both answers are Beijing.
    expected = {
        index: answers
        for index, answers in enumerate(
            (("Paris",), ("15",), ("北京", "Beijing"), ("a + b",))
        )
    }
    extra_payloads, extra_answers = passkey_payloads(tokenizer)
    if args.images:
        image_requests, image_answers = image_payloads()
        extra_payloads += image_requests
        extra_answers += image_answers
    for payload, answers in zip(extra_payloads, extra_answers):
        expected[len(payloads)] = answers
        payloads.append(payload)

    def check_answers(results):
        for index, answers in expected.items():
            text = results[index]["response"]["text"].lower()
            assert any(answer.lower() in text for answer in answers), (index, text)

    def generate(payload):
        start = time.monotonic()
        with session() as client:
            response = client.post(base_url + "/generate", json=payload, timeout=240)
            response.raise_for_status()
            result = response.json()
        return dict(response=result, seconds=time.monotonic() - start)

    with session() as client:
        ready = client.get(base_url + "/health", timeout=10)
        ready.raise_for_status()

        def flush(deadline_s=600.0):
            # Under --enable-hierarchical-cache a rank still writing a finished
            # request's KV to the host or storage tier answers 400.
            start = time.monotonic()
            while True:
                response = client.post(base_url + "/flush_cache", timeout=30)
                if response.ok:
                    return
                if response.status_code != 400 or time.monotonic() - start > deadline_s:
                    response.raise_for_status()
                time.sleep(2.0)

        results = dict(serial=[], concurrent=[])
        for index, payload in enumerate(payloads):
            flush()
            result = generate(payload)
            results["serial"].append(result)
            response = result["response"]
            assert response["output_ids"], (index, response)
            print(
                f"serial {index}: prompt={response['meta_info']['prompt_tokens']} "
                f"text={response['text']!r}",
                flush=True,
            )
        check_answers(results["serial"])

        flush()
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            results["concurrent"] = list(executor.map(generate, payloads))
        check_answers(results["concurrent"])
        cache_payload = dict(payloads[cache_index])
        rank = results["concurrent"][cache_index]["response"]["meta_info"]["dp_rank"]
        if rank is not None:
            cache_payload["routed_dp_rank"] = rank
        results["cache_hit"] = generate(cache_payload)
        cached = results["cache_hit"]["response"]
        assert cached["meta_info"]["cached_tokens"] > 0, cached
        # A prefill/decode router does not necessarily proxy this endpoint.
        info = client.get(base_url + "/server_info", timeout=30)
        results["server_info"] = info.json() if info.ok else None

    results["greedy_differences"] = []
    Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    for index, (serial, concurrent) in enumerate(
        zip(results["serial"], results["concurrent"])
    ):
        tie = compare_greedy(
            serial["response"], concurrent["response"], f"batch-{index}"
        )
        if tie is not None:
            results["greedy_differences"].append(tie)
    tie = compare_greedy(
        results["serial"][cache_index]["response"], cached, "cache-hit"
    )
    if tie is not None:
        results["greedy_differences"].append(tie)
    if args.reference:
        reference = json.loads(Path(args.reference).read_text())
        assert len(reference["serial"]) == len(results["serial"])
        for index, (expected, actual) in enumerate(
            zip(reference["serial"], results["serial"])
        ):
            tie = compare_greedy(
                expected["response"], actual["response"], f"reference-{index}"
            )
            if tie is not None:
                results["greedy_differences"].append(tie)
        print("Reference token differences saved to the report.")
    Path(args.output).write_text(json.dumps(results, ensure_ascii=False, indent=2))
    if args.strict_token_parity:
        assert all(
            item["kind"] == "max_tie" for item in results["greedy_differences"]
        ), results["greedy_differences"]
    print(
        f"Passed {len(payloads)} serial/concurrent functional checks; "
        f"cache hit={cached['meta_info']['cached_tokens']} tokens; "
        f"greedy differences={results['greedy_differences']}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference")
    parser.add_argument("--strict-token-parity", action="store_true")
    parser.add_argument(
        "--images",
        action="store_true",
        help="add synthetic image prompts (unified or encoder-disaggregated serving)",
    )
    run(parser.parse_args())
