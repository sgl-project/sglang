"""Rebuild a greedy decode batch with Engine.generate and check its next tokens."""

import argparse
import json
import tempfile
from pathlib import Path


def records(path):
    with open(path, "rb") as f:
        for line in f:
            # A killed scheduler can leave a partial last line.
            if line.endswith(b"\n"):
                yield json.loads(line)


def load_step(path, step):
    requests = {}
    for row in records(path):
        if "rid" in row:
            requests[row["rid"]] = row
            continue
        if row["step"] == step:
            if row["mode"] != "DECODE" or None in row["tokens"]:
                raise ValueError(
                    "Select a decode step with a committed token in every row"
                )
            histories = []
            for rid, length in zip(row["rids"], row["seq_lens"], strict=True):
                req = requests.get(rid)
                if req is None or len(req["input_ids"]) != length:
                    raise ValueError(f"Incomplete token history for {rid}")
                params = req["sampling_params"]
                if (
                    req["return_logprob"]
                    or params["top_k"] != 1
                    or params["frequency_penalty"]
                    or params["presence_penalty"]
                    or params["repetition_penalty"] != 1
                    or params["min_new_tokens"]
                    or params["logit_bias"]
                    or params["json_schema"]
                    or params["regex"]
                    or params["ebnf"]
                    or params["structural_tag"]
                ):
                    raise ValueError(
                        "Replay requires plain greedy sampling without logprobs"
                    )
                histories.append(req["input_ids"])
            return row, histories
        for rid, token in zip(row["rids"], row["tokens"], strict=True):
            if token is not None and rid in requests:
                requests[rid]["input_ids"].append(token)
    raise ValueError(f"No completed step {step}")


def replay(path, step, model):
    from sglang import Engine

    target, histories = load_step(path, step)
    bucket = target["graph_size"]
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "replay.jsonl"
        with Engine(
            model_path=model,
            engine_step_trace=str(trace),
            chunked_prefill_size=-1,
            # Leave room for page rounding so the whole batch can be admitted.
            max_prefill_tokens=max(16384, 2 * sum(target["seq_lens"])),
            cuda_graph_bs_decode=[bucket] if bucket else None,
            disable_decode_cuda_graph=bucket is None,
        ) as engine:
            outputs = engine.generate(
                input_ids=[ids[:-1] for ids in histories],
                rid=target["rids"],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 2,
                    "ignore_eos": True,
                },
            )
            # Wait for the scheduler to finish recording the final batch.
            engine.flush_cache()
        actual = next((r for r in records(trace) if r.get("mode") == "DECODE"), None)
        if actual is None:
            raise ValueError("Engine did not run a decode step")
        for name in ("rids", "seq_lens", "graph_size"):
            if target[name] != actual[name]:
                raise ValueError(
                    f"Replay {name} changed: {target[name]} -> {actual[name]}"
                )
        for out, ids in zip(outputs, histories, strict=True):
            if len(out["output_ids"]) != 2:
                raise ValueError("Expected two output tokens per request")
            if out["output_ids"][0] != ids[-1]:
                raise ValueError("Recomputed prefill changed the input token to decode")
        tokens = [out["output_ids"][1] for out in outputs]
        if actual["tokens"] != tokens or tokens != target["tokens"]:
            raise ValueError(
                f"Decode tokens differ: expected {target['tokens']}, traced {actual['tokens']}, returned {tokens}"
            )
        print(f"PASS step={step} batch={len(histories)} graph_size={bucket}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    replay(args.trace, args.step, args.model_path)
