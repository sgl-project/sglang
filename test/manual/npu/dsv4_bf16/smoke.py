"""Smoke-test a running DeepSeek-V4-Flash server via its native HTTP API.

Start the server with --disable-radix-cache and --chunked-prefill-size 2048.
Run once with --write-reference ref.json against a known-good BF16 server,
then with --reference ref.json against Ascend. Use the same chunk size on
both runs so the deterministic token prompts match.
"""

import argparse
import base64
import hashlib
import json
import math
import random
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

OUTPUT_TOKENS = 8


def request_json(args, endpoint, body=None):
    request = Request(
        args.base_url.rstrip("/") + endpoint,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=args.timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read(1024).decode(errors="replace")
        raise ValueError(f"{endpoint} HTTP {exc.code} {detail}") from exc


def check_output(label, prompt, result):
    if not isinstance(result, dict) or "error" in result:
        raise ValueError(f"{label} failed to generate {str(result)[:512]}")
    meta = result["meta_info"]
    tokens = result["output_ids"]
    rows = meta["output_token_logprobs"]
    if meta["prompt_tokens"] != len(prompt):
        raise ValueError(
            f"{label} expected {len(prompt)} prompt tokens, got {meta['prompt_tokens']}"
        )
    counts = (meta["completion_tokens"], len(tokens), len(rows))
    if counts != (OUTPUT_TOKENS,) * 3:
        raise ValueError(
            f"{label} expected {OUTPUT_TOKENS} completions, IDs and logprobs, got {counts}"
        )
    logprobs = []
    for i, (token, row) in enumerate(zip(tokens, rows, strict=True)):
        if type(token) is not int or token < 0 or row[1] != token:
            raise ValueError(
                f"{label} invalid output or mismatched token at position {i}"
            )
        if type(row[0]) not in (float, int) or not math.isfinite(row[0]):
            raise ValueError(f"{label} invalid logprob at position {i} ({row[0]!r})")
        logprobs.append(row[0])
    return {
        "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        "output_ids": tokens,
        "logprobs": logprobs,
    }


def check_replay(args):
    """Check one short rollout so the response stays small even with C4 top-k."""
    cfg = json.loads(args.replay_config.read_text())
    prompt = random.Random(951).choices(range(1024, 50000), k=129)
    result = request_json(
        args,
        "/generate",
        {
            "input_ids": prompt,
            "sampling_params": {
                "max_new_tokens": OUTPUT_TOKENS,
                "temperature": 0,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": -1,
            "return_indexer_topk": True,
            "return_routed_experts": True,
        },
    )
    record = check_output("replay", prompt, result)
    record.update(check_routing(cfg, prompt, result))
    print("PASS replay metadata")
    return record


def check_routing(cfg, prompt, result):
    import numpy as np

    rows = len(prompt) + OUTPUT_TOKENS - 1

    def decode(key, layers, width):
        raw = base64.b64decode(result["meta_info"][key], validate=True)
        return np.frombuffer(raw, dtype=np.int32).reshape(rows, layers, width)

    ids = decode("indexer_topk", cfg["compress_ratios"].count(4), cfg["index_topk"])
    visible = (np.arange(rows) + 1)[:, None] // 4
    if (ids < -1).any() or (ids >= visible[:, :, None]).any():
        raise ValueError("Noncausal or invalid C4 index")
    ordered = np.sort(np.where(ids == -1, rows, ids), axis=-1)
    valid = ordered < rows
    if not (valid.sum(axis=-1) == np.minimum(visible, cfg["index_topk"])).all():
        raise ValueError("Missing C4 group")
    if ((np.diff(ordered, axis=-1) == 0) & valid[:, :, 1:]).any():
        raise ValueError("Duplicate C4 group")
    experts = decode(
        "routed_experts", cfg["num_hidden_layers"], cfg["num_experts_per_tok"]
    )
    # Mainline HashTopK uses a fixed token lookup and does not capture rows.
    routes = experts[:, cfg.get("num_hash_layers", 0) :]
    if (
        not routes.size
        or (routes < 0).any()
        or (routes >= cfg["n_routed_experts"]).any()
    ):
        raise ValueError("Invalid routed expert ID")
    if (np.diff(np.sort(routes, axis=-1), axis=-1) == 0).any():
        raise ValueError("Duplicate routed expert ID")
    # Compare ordered IDs as well as logits. Keep the reference file small.
    return {
        "indexer_topk_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "routed_experts_sha256": hashlib.sha256(routes.tobytes()).hexdigest(),
    }


def graph_requests(args):
    """Exercise a padded DP8 prefill and C4 selection beyond the first 512 groups."""
    cfg = json.loads(args.replay_config.read_text())
    rng = random.Random(952)
    records = {}
    for label, lengths in (("dp8", range(121, 129)), ("long", [2051])):
        prompts = [rng.choices(range(1024, 50000), k=n) for n in lengths]
        print(f"Requesting {label} with routing metadata", flush=True)
        results = request_json(
            args,
            "/generate",
            {
                "input_ids": prompts if len(prompts) > 1 else prompts[0],
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": OUTPUT_TOKENS,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "logprob_start_len": -1,
                "return_indexer_topk": True,
                "return_routed_experts": True,
            },
        )
        if len(prompts) == 1:
            results = [results]
        for i, (prompt, result) in enumerate(zip(prompts, results, strict=True)):
            key = f"{label}[{i}]"
            records[key] = check_output(key, prompt, result)
            records[key].update(check_routing(cfg, prompt, result))
    return records


def check_graph_log(log, offset, mode):
    # Inspect only new scheduler lines emitted while these requests ran.
    # A successful capture alone does not establish that a batch used it.
    expect = {
        "eager": set(),
        "decode": {"Decode"},
        "prefill": {"Prefill"},
        "both": {"Decode", "Prefill"},
    }[mode]
    seen = set()
    hits = set()
    with log.open("rb") as stream:
        stream.seek(offset)
        for _ in range(10):
            for line in stream:
                if b"npu graph:" not in line:
                    continue
                for phase in ("Decode", "Prefill"):
                    if f"{phase} batch".encode() in line:
                        seen.add(phase)
                        if b"npu graph: True" in line:
                            hits.add(phase)
            if len(seen) == 2 and expect <= hits:
                break
            time.sleep(0.2)
    if len(seen) != 2 or hits != expect:
        raise ValueError(
            f"Graph coverage mismatch for {mode}, logged phases={sorted(seen)}, graph hits={sorted(hits)}"
        )
    print(f"PASS scheduler graph hits {sorted(hits)}")


def run(args):
    chunk = args.chunked_prefill_size
    if chunk is None:
        chunk = request_json(args, "/server_info").get("chunked_prefill_size")
    if type(chunk) is not int or chunk <= 0:
        raise ValueError(
            "Enable chunked prefill on the server and provide its positive chunk size"
        )

    # Cross a 128-token page, the 512-entry C4 indexer and a prefill chunk.
    # Distinct prompts prevent prefix hits between cases, including the batch.
    cases = {
        "below_page": [127],
        "page": [128],
        "above_page": [129],
        "chunked": [max(2061, chunk + 129)],
        "batch": [129, 127, 2061],
    }
    random_ids = random.Random(950)
    records = {}
    for name, lengths in cases.items():
        prompts = [random_ids.choices(range(1024, 50000), k=n) for n in lengths]
        single = len(prompts) == 1
        print(f"Requesting {name} with prompt lengths {lengths}", flush=True)
        response = request_json(
            args,
            "/generate",
            {
                "input_ids": prompts[0] if single else prompts,
                "sampling_params": {
                    "max_new_tokens": OUTPUT_TOKENS,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "logprob_start_len": -1,
                "stream": False,
            },
        )
        results = [response] if single else response
        if not isinstance(results, list) or len(results) != len(prompts):
            raise ValueError(f"{name} expected {len(prompts)} responses")
        for i, (prompt, result) in enumerate(zip(prompts, results, strict=True)):
            label = f"{name}[{i}]"
            records[label] = check_output(label, prompt, result)
            if (
                name == "chunked"
                and len(prompt) - result["meta_info"].get("cached_tokens", 0) <= chunk
            ):
                raise ValueError(
                    "A prefix cache hit prevented chunking. Retry with --disable-radix-cache"
                )
    return records


def compare(records, reference, atol):
    if records.keys() != reference.keys():
        raise ValueError("Reference and actual case names differ")
    for label, actual in records.items():
        expected = reference[label]
        if actual["prompt_sha256"] != expected["prompt_sha256"]:
            raise ValueError(f"{label} prompt mismatch. Check --chunked-prefill-size")
        if actual["output_ids"] != expected["output_ids"]:
            raise ValueError(
                f"{label} expected IDs {expected['output_ids']}, got {actual['output_ids']}"
            )
        for key in ("indexer_topk_sha256", "routed_experts_sha256"):
            if actual.get(key) != expected.get(key):
                raise ValueError(f"{label} {key} differs from reference")
        pairs = zip(actual["logprobs"], expected["logprobs"], strict=True)
        for i, (got, want) in enumerate(pairs):
            if not math.isclose(got, want, rel_tol=0, abs_tol=atol):
                raise ValueError(
                    f"{label} logprob {i} expected {want}, got {got} (atol={atol})"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument(
        "--replay-config",
        type=Path,
        help="Check replay metadata using the checkpoint config.json (REPLAY=1)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300, help="Seconds per HTTP request"
    )
    parser.add_argument(
        "--chunked-prefill-size",
        type=int,
        help="Match the server's chunk size. By default read /server_info.",
    )
    parser.add_argument("--graph-mode", choices=("eager", "decode", "prefill", "both"))
    parser.add_argument(
        "--server-log", type=Path, help="Local log of the isolated A5 server"
    )
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--write-reference", type=Path)
    refs.add_argument("--reference", type=Path)
    parser.add_argument(
        "--atol",
        type=float,
        default=0.05,
        help="Absolute logprob tolerance (default 0.05)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and non-negative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.graph_mode:
        if not args.server_log or not args.replay_config:
            parser.error("--graph-mode needs --server-log and --replay-config")
        offset = args.server_log.stat().st_size
        # Send the balanced batch before any other traffic shifts round robin.
        records = graph_requests(args)
        check_graph_log(args.server_log, offset, args.graph_mode)
    else:
        records = {}
    records.update(run(args))
    if args.replay_config:
        replay = check_replay(args)
        if args.graph_mode:
            records["replay"] = replay
    if args.reference:
        compare(records, json.loads(args.reference.read_text()), args.atol)
    if args.write_reference:
        args.write_reference.write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )
    print(f"PASS {len(records)} prompts, {OUTPUT_TOKENS} tokens each")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise SystemExit(f"FAIL {exc}") from exc
