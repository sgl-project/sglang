"""Run identical greedy requests against one endpoint or a real P/D pair."""

import argparse
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PROMPTS = (
    "The capital of France is",
    "1+1=",
    "中国的首都是",
    "The quick brown fox jumps over the lazy dog. " * 16 + "The capital of France is",
)


def generate(url, data):
    resp = requests.post(url + "/generate", json=data, timeout=180)
    resp.raise_for_status()
    return resp.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:32616")
    parser.add_argument("--prefill")
    parser.add_argument("--bootstrap-host", default="127.0.0.1")
    parser.add_argument("--bootstrap-port", type=int, default=32625)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    def run(prompt):
        payload = {
            "text": prompt,
            # This compares fixed-length token sequences. Some checkpoints
            # emit EOS after a short factual answer such as " Paris.".
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
        }
        if args.prefill:
            payload.update(
                bootstrap_host=args.bootstrap_host,
                bootstrap_port=args.bootstrap_port,
                bootstrap_room=secrets.randbits(63),
            )
            with ThreadPoolExecutor(2) as pool:
                prefill = pool.submit(generate, args.prefill, payload)
                response = generate(args.url, payload)
                first = prefill.result()
                assert first["meta_info"]["completion_tokens"] == 1, first
                if first.get("output_ids"):
                    assert first["output_ids"][0] == response["output_ids"][0]
        else:
            response = generate(args.url, payload)
        meta = response["meta_info"]
        assert meta["completion_tokens"] == len(response["output_ids"]) == 8, response
        result = {
            "prompt_tokens": meta["prompt_tokens"],
            "text": response["text"],
            "ids": response["output_ids"],
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result

    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(run, PROMPTS))
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    if args.reference:
        expected = json.loads(args.reference.read_text())
        assert len(expected) == len(results)
        matches = sum(
            a == b
            for x, y in zip(results, expected)
            for a, b in zip(x["ids"], y["ids"])
        )
        print(f"greedy token agreement: {matches}/{8 * len(results)}")
        assert [r["ids"] for r in results] == [r["ids"] for r in expected]


if __name__ == "__main__":
    main()
