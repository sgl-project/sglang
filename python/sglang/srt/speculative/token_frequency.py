"""Profile-guided ``--speculative-token-map`` generation.

The tokenizer manager counts the token ids the server emits while recording is
on, so the count never touches the GPU step. A dump writes the raw counts (to
merge across servers) and a ready map: the most frequent ids plus every special
and added token, sorted, in the format ``--speculative-token-map`` loads.

Offline merge / rebuild::

    python -m sglang.srt.speculative.token_frequency \\
        --counts a.counts.pt b.counts.pt --size 65536 \\
        --model-path <model> --output hot_64k.pt [--prior corpus.counts.pt]
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

COUNTS_SUFFIX = ".counts.pt"


class TokenFrequencyRecorder:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.counts = np.zeros(vocab_size, dtype=np.int64)
        self.recording = False

    def start(self) -> None:
        self.counts.fill(0)
        self.recording = True

    def stop(self) -> None:
        self.recording = False

    def add(self, token_ids: Sequence[int]) -> None:
        if not self.recording or len(token_ids) == 0:
            return
        ids = np.asarray(token_ids, dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < self.vocab_size)]
        np.add.at(self.counts, ids, 1)

    def dump(self, output_path: str, size: int, special_ids: Iterable[int]) -> dict:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        counts = torch.from_numpy(self.counts.copy())
        save_counts(counts_path(output_path), counts)
        token_map = build_token_map(counts, size, special_ids)
        torch.save(token_map, output_path)
        info = dict(
            output_path=output_path,
            counts_path=counts_path(output_path),
            map_size=int(token_map.numel()),
            recorded_tokens=int(counts.sum()),
            distinct_tokens=int((counts > 0).sum()),
            coverage=map_coverage(counts, token_map),
        )
        logger.info("Dumped token frequency record: %s", info)
        return info


def counts_path(output_path: str) -> str:
    root = output_path[:-3] if output_path.endswith(".pt") else output_path
    return root + COUNTS_SUFFIX


def save_counts(path: str, counts: torch.Tensor) -> None:
    torch.save({"counts": counts.to(torch.int64), "vocab_size": counts.numel()}, path)


def load_counts(path: str) -> torch.Tensor:
    obj = torch.load(path, weights_only=True)
    counts = obj["counts"] if isinstance(obj, dict) else obj
    if counts.dim() != 1 or counts.is_floating_point():
        raise ValueError(f"{path}: expected a 1-D integer count tensor")
    return counts.to(torch.int64)


def merge_counts(all_counts: Sequence[torch.Tensor]) -> torch.Tensor:
    size = max(c.numel() for c in all_counts)
    total = torch.zeros(size, dtype=torch.int64)
    for c in all_counts:
        total[: c.numel()] += c
    return total


def build_token_map(
    counts: torch.Tensor,
    size: int,
    special_ids: Iterable[int] = (),
    prior: Optional[torch.Tensor] = None,
    prior_weight: float = 0.0,
) -> torch.Tensor:
    """Sorted int64 ids: every special id, then ids by recorded frequency.

    ``prior`` (counts over the same vocabulary, e.g. from a corpus) is mixed in
    as ``share + prior_weight * prior_share`` so tokens the recording window
    never saw but a corpus says are common can still enter the map. Slots left
    after every seen id fall back to the lowest unused ids (BPE ranks, roughly
    most common first).
    """
    vocab = counts.numel()
    if not 0 < size <= vocab:
        raise ValueError(f"map size {size} must be in (0, {vocab}]")
    special = sorted({int(i) for i in special_ids if 0 <= int(i) < vocab})
    if len(special) > size:
        raise ValueError(f"{len(special)} special ids do not fit in a map of {size}")

    score = counts.double() / max(int(counts.sum()), 1)
    if prior is not None and prior_weight > 0:
        p = torch.zeros(vocab, dtype=torch.float64)
        n = min(vocab, prior.numel())
        p[:n] = prior[:n].double()
        score += prior_weight * p / max(float(p.sum()), 1.0)

    chosen = torch.zeros(vocab, dtype=torch.bool)
    chosen[special] = True
    remaining = size - len(special)
    # Stable sort: equal scores keep id order, so ties go to lower ids.
    order = torch.sort(-score, stable=True).indices
    seen = order[(score[order] > 0) & ~chosen[order]]
    take = seen[:remaining]
    chosen[take] = True
    remaining -= take.numel()
    if remaining > 0:
        chosen[torch.nonzero(~chosen).flatten()[:remaining]] = True
    return torch.nonzero(chosen).flatten().to(torch.int64)


def map_coverage(counts: torch.Tensor, token_map: torch.Tensor) -> float:
    total = int(counts.sum())
    return float(counts[token_map].sum()) / total if total else 0.0


def tokenizer_special_ids(tokenizer) -> list[int]:
    if tokenizer is None:
        return []
    ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    ids |= set((getattr(tokenizer, "added_tokens_decoder", None) or {}).keys())
    return sorted(int(i) for i in ids)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--counts", nargs="+", required=True)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", help="Tokenizer whose special tokens are kept")
    parser.add_argument("--prior", help="Counts file to blend in (e.g. a corpus)")
    parser.add_argument("--prior-weight", type=float, default=0.0)
    args = parser.parse_args(argv)

    counts = merge_counts([load_counts(p) for p in args.counts])
    special: list[int] = []
    if args.model_path:
        from sglang.srt.hf_transformers.tokenizer import get_tokenizer

        special = tokenizer_special_ids(
            get_tokenizer(args.model_path, trust_remote_code=True)
        )
    prior = load_counts(args.prior) if args.prior else None
    token_map = build_token_map(counts, args.size, special, prior, args.prior_weight)
    torch.save(token_map, args.output)
    print(
        f"{args.output}: {token_map.numel()} ids ({len(special)} special), "
        f"covers {100 * map_coverage(counts, token_map):.2f}% of "
        f"{int(counts.sum())} recorded tokens"
    )


if __name__ == "__main__":
    main()
