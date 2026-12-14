"""Compare first-token candidates without counting autoregressive divergence repeatedly."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PROMPTS = [
    "The capital of France is",
    "1+1=",
    "中国的首都是",
    "The quick brown fox jumps over the lazy dog. " * 16 + "The capital of France is",
    "1+1=2",
    "中国的首都是北京",
    "The capital of Japan is",
    "3 * 7 =",
    "The color of a ripe banana is",
    "The capital of Germany is",
    "The chemical symbol for water is",
    "1, 2, 3, 4, 5,",
    "地球的天然卫星是",
    "20 + 30 =",
    "To be, or not to",
    "The largest planet in our solar system is",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    def run(text):
        response = requests.post(
            args.url + "/generate",
            json={
                "text": text,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "top_logprobs_num": 5,
            },
            timeout=110,
        )
        response.raise_for_status()
        data = response.json()
        return {
            "prompt": text,
            "id": data["output_ids"][0],
            "text": data["text"],
            "top5": data["meta_info"]["output_top_logprobs"][0],
        }

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(run, PROMPTS))
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    if args.reference:
        ref = json.loads(args.reference.read_text())
        assert [r["prompt"] for r in ref] == PROMPTS
        matched = sum(a["id"] == b["id"] for a, b in zip(results, ref))
        print(f"top1 agreement {matched}/{len(ref)}")
        for a, b in zip(results, ref):
            if a["id"] != b["id"]:
                print(
                    a["prompt"][-36:], "new", a["top5"][:2], "reference", b["top5"][:2]
                )


if __name__ == "__main__":
    main()
