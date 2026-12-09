"""Profile-guided ``--speculative-token-map`` from logged traffic, counted offline.

The server already records what it generates; nothing runs in the serving path:

- request dumps: ``/configure_logging`` with ``dump_requests_folder`` writes the
  finished requests' outputs into pickle files, and can be turned off again;
- JSON request logs: ``--log-requests --log-requests-level 3
  --log-requests-format json`` writes one ``request.finished`` line per request.

This tool counts the generated token ids in them and writes a record: the
counts plus the tokenizer's special tokens and fingerprint. Passing the record
to ``--speculative-token-map`` builds the table at load time: every special
token, then the most frequent ids, ``--speculative-token-map-size`` in all::

    python -m sglang.srt.speculative.token_frequency --model-path <model> \\
        --request-dumps <dump folder or .pkl files> --request-logs <log files> \\
        --output record.pt [--records old.pt] [--prior corpus.pt --prior-weight 0.5]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import pickle
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

_RECORD_KEY = "token_frequency"


@dataclass
class CountStats:
    requests: int = 0
    tokens: int = 0
    skipped_partial: int = 0
    skipped_no_ids: int = 0


def output_token_ids(out: dict) -> Optional[List[List[int]]]:
    """The generated ids of one finished request's output dict: every returned
    beam for beam search, else ``output_ids``. None when the dict lacks them or
    holds only part of the output (incremental streaming, truncated logs)."""
    meta = out.get("meta_info") or {}
    beams = out.get("beam_results") or meta.get("beam_results")
    seqs = [b.get("output_ids") for b in beams] if beams else [out.get("output_ids")]
    if any(not isinstance(s, list) for s in seqs):
        return None
    if any(not all(isinstance(t, int) for t in s) for s in seqs):
        return None  # Request logs below level 3 elide long lists with "...".
    expected = meta.get("completion_tokens")
    if isinstance(expected, int) and sum(len(s) for s in seqs) < expected:
        return None
    return seqs


def iter_request_dump_outputs(paths: Sequence[str]) -> Iterator[dict]:
    for path in _expand(paths, "*.pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        for req in data.get("requests", []):
            yield req[1]


def iter_request_log_outputs(paths: Sequence[str]) -> Iterator[dict]:
    for path in _expand(paths, "*"):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                start = line.find("{")
                if start < 0 or '"request.finished"' not in line:
                    continue
                try:
                    entry = json.loads(line[start:])
                except json.JSONDecodeError:
                    continue
                if entry.get("event") == "request.finished" and isinstance(
                    entry.get("out"), dict
                ):
                    yield entry["out"]


def _expand(paths: Sequence[str], pattern: str) -> List[str]:
    files: List[str] = []
    for p in paths:
        files += (
            sorted(glob.glob(os.path.join(p, pattern))) if os.path.isdir(p) else [p]
        )
    return [f for f in files if os.path.isfile(f)]


def count_outputs(outputs: Iterable[dict], vocab_size: int) -> tuple:
    counts = torch.zeros(vocab_size, dtype=torch.int64)
    stats = CountStats()
    for out in outputs:
        seqs = output_token_ids(out)
        if seqs is None:
            if out.get("output_ids") is None and not out.get("beam_results"):
                stats.skipped_no_ids += 1
            else:
                stats.skipped_partial += 1
            continue
        stats.requests += 1
        for s in seqs:
            ids = torch.tensor(s, dtype=torch.int64)
            ids = ids[(ids >= 0) & (ids < vocab_size)]
            counts += torch.bincount(ids, minlength=vocab_size)
            stats.tokens += ids.numel()
    return counts, stats


def make_record(
    counts: torch.Tensor, special_ids: Iterable[int], tokenizer_id: str = ""
) -> dict:
    return {
        _RECORD_KEY: 1,
        "counts": counts.to(torch.int64),
        "special_ids": torch.tensor(
            sorted({int(i) for i in special_ids}), dtype=torch.int64
        ),
        "tokenizer": tokenizer_id,
    }


def is_token_frequency_record(obj) -> bool:
    return isinstance(obj, dict) and _RECORD_KEY in obj


def load_record(path: str) -> dict:
    obj = torch.load(path, weights_only=True)
    if not is_token_frequency_record(obj):
        raise ValueError(f"{path} is not a token frequency record")
    counts = obj["counts"]
    if counts.dim() != 1 or counts.is_floating_point():
        raise ValueError(f"{path}: expected a 1-D integer count tensor")
    return obj


def check_compatible(records: Sequence[dict]) -> None:
    """Token ids mean different things under different tokenizers."""
    kinds = {(r["counts"].numel(), r.get("tokenizer", "")) for r in records}
    if len(kinds) > 1:
        raise ValueError(
            "Token frequency records come from different tokenizers "
            f"(vocabulary size, tokenizer fingerprint): {sorted(kinds)}"
        )


def merge_records(records: Sequence[dict]) -> dict:
    check_compatible(records)
    counts = torch.zeros_like(records[0]["counts"], dtype=torch.int64)
    special: set[int] = set()
    for r in records:
        counts += r["counts"]
        special.update(r["special_ids"].tolist())
    return make_record(counts, special, records[0].get("tokenizer", ""))


def blend_prior(record: dict, prior: dict, weight: float) -> dict:
    """``share + weight * prior_share``: tokens the logged traffic never produced
    but a corpus says are common can still enter the table."""
    check_compatible([record, prior])
    counts = record["counts"].double()
    counts = counts / max(float(counts.sum()), 1.0)
    p = prior["counts"].double()
    counts += weight * p / max(float(p.sum()), 1.0)
    # Integer counts keep the record format; 1e9 keeps the shares' precision.
    return make_record(
        torch.round(counts * 1e9).to(torch.int64),
        record["special_ids"].tolist() + prior["special_ids"].tolist(),
        record.get("tokenizer", ""),
    )


def token_map_from_record(
    record: dict, size: int, vocab_size: Optional[int] = None
) -> torch.Tensor:
    """``size`` ids, at most the record's vocabulary; ``vocab_size`` is the target's."""
    record_vocab = record["counts"].numel()
    if vocab_size is not None and record_vocab != vocab_size:
        raise ValueError(
            f"The token frequency record covers {record_vocab} token ids but the "
            f"target vocabulary has {vocab_size}; it was recorded on another tokenizer."
        )
    if size > record_vocab:
        logger.info(
            "Token map size %d exceeds the vocabulary; using all %d ids.",
            size,
            record_vocab,
        )
        size = record_vocab
    return build_token_map(record["counts"], size, record["special_ids"].tolist())


def build_token_map(
    counts: torch.Tensor,
    size: int,
    special_ids: Iterable[int] = (),
) -> torch.Tensor:
    """Sorted int64 ids: every special id, then ids by recorded frequency.

    Ties go to the lower id. Slots left after every seen id fall back to the
    lowest unused ids (BPE ranks, roughly most common first).
    """
    vocab = counts.numel()
    if not 0 < size <= vocab:
        raise ValueError(f"map size {size} must be in (0, {vocab}]")
    special = sorted({int(i) for i in special_ids if 0 <= int(i) < vocab})
    if len(special) > size:
        raise ValueError(f"{len(special)} special ids do not fit in a map of {size}")

    chosen = torch.zeros(vocab, dtype=torch.bool)
    chosen[special] = True
    remaining = size - len(special)
    # Stable sort: equal counts keep id order, so ties go to lower ids.
    order = torch.sort(-counts.to(torch.float64), stable=True).indices
    seen = order[(counts[order] > 0) & ~chosen[order]]
    take = seen[:remaining]
    chosen[take] = True
    remaining -= take.numel()
    if remaining > 0:
        chosen[torch.nonzero(~chosen).flatten()[:remaining]] = True
    return torch.nonzero(chosen).flatten().to(torch.int64)


def map_coverage(counts: torch.Tensor, token_map: torch.Tensor) -> float:
    total = int(counts.sum())
    return float(counts[token_map].sum()) / total if total else 0.0


def tokenizer_special_ids(tokenizer) -> List[int]:
    if tokenizer is None:
        return []
    ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    ids |= set((getattr(tokenizer, "added_tokens_decoder", None) or {}).keys())
    # TiktokenTokenizer keeps its special-token table in the wrapped encoding.
    encoding = getattr(tokenizer, "tokenizer", None)
    ids |= set((getattr(encoding, "_special_tokens", None) or {}).values())
    for name in ("eos_token_id", "bos_token_id"):
        if isinstance(getattr(tokenizer, name, None), int):
            ids.add(getattr(tokenizer, name))
    ids |= set(getattr(tokenizer, "additional_stop_token_ids", None) or ())
    return sorted(int(i) for i in ids)


def tokenizer_fingerprint(tokenizer) -> str:
    """Identifies the id-to-token assignment, so records from other tokenizers are rejected."""
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        items = sorted(get_vocab().items(), key=lambda kv: kv[1])
    else:
        encoding = getattr(tokenizer, "tokenizer", None)
        items = [
            getattr(encoding, "name", type(tokenizer).__name__),
            getattr(tokenizer, "vocab_size", None),
            sorted((getattr(encoding, "_special_tokens", None) or {}).items()),
        ]
    data = json.dumps(items, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def model_vocab_size(model_path: str) -> int:
    """The target's ``vocab_size``, the size ``--speculative-token-map`` is checked against."""
    from sglang.srt.hf_transformers.config import get_config

    config = get_config(model_path, trust_remote_code=True)
    for cfg in (config, getattr(config, "text_config", None)):
        if isinstance(getattr(cfg, "vocab_size", None), int):
            return cfg.vocab_size
    raise ValueError(f"Cannot read vocab_size from {model_path}; pass --vocab-size")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Count logged generated tokens into a --speculative-token-map record."
    )
    parser.add_argument(
        "--model-path", required=True, help="Its tokenizer and vocabulary"
    )
    parser.add_argument(
        "--request-dumps", nargs="*", default=[], help="Folders or .pkl files"
    )
    parser.add_argument(
        "--request-logs", nargs="*", default=[], help="JSON request log files"
    )
    parser.add_argument("--records", nargs="*", default=[], help="Records to merge in")
    parser.add_argument(
        "--prior", help="Record to blend in, e.g. counted over a corpus"
    )
    parser.add_argument("--prior-weight", type=float, default=0.5)
    parser.add_argument("--vocab-size", type=int, help="Defaults to the model config's")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if not (args.request_dumps or args.request_logs or args.records):
        parser.error("give --request-dumps, --request-logs or --records")

    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(args.model_path, trust_remote_code=True)
    special_ids = tokenizer_special_ids(tokenizer)
    if not special_ids:
        raise ValueError(
            f"Cannot read the special tokens of {type(tokenizer).__name__}; "
            "a table built without them could drop stop tokens."
        )
    vocab_size = args.vocab_size or model_vocab_size(args.model_path)

    def outputs():
        yield from iter_request_dump_outputs(args.request_dumps)
        yield from iter_request_log_outputs(args.request_logs)

    counts, stats = count_outputs(outputs(), vocab_size)
    records = [make_record(counts, special_ids, tokenizer_fingerprint(tokenizer))]
    records += [load_record(p) for p in args.records]
    record = merge_records(records)
    if args.prior:
        record = blend_prior(record, load_record(args.prior), args.prior_weight)
    torch.save(record, args.output)
    print(
        f"{args.output}: {stats.requests} requests, {stats.tokens} tokens, "
        f"{int((record['counts'] > 0).sum())} distinct ids, "
        f"{len(record['special_ids'])} special; skipped {stats.skipped_partial} "
        f"partial and {stats.skipped_no_ids} without output ids"
    )
    if stats.skipped_partial:
        print(
            "Partial outputs come from --incremental-streaming-output or request "
            "logs below --log-requests-level 3."
        )


if __name__ == "__main__":
    main()
