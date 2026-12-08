"""Profile-guided ``--speculative-token-map``.

Mirrors the expert distribution recorder used by EPLB. The tokenizer manager
counts the token ids the server emits, off the GPU step path. Recording starts
at launch with ``--enable-token-frequency-recorder`` or with
``/start_token_frequency_record``; ``/dump_token_frequency_record`` writes the
record into ``SGLANG_TOKEN_FREQUENCY_RECORDER_DIR``. Passing that record file
to ``--speculative-token-map`` builds the map at load time: every special and
added token, then the most frequent ids, ``--speculative-token-map-size`` in all.

Merge records from several servers, or blend in a corpus record, offline::

    python -m sglang.srt.speculative.token_frequency \\
        --records a.pt b.pt --output merged.pt [--prior corpus.pt --prior-weight 0.5]
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_RECORD_KEY = "token_frequency"


class TokenFrequencyRecorder:
    def __init__(self, vocab_size: int, special_ids: Iterable[int] = ()):
        self.vocab_size = vocab_size
        self.special_ids = sorted(
            {int(i) for i in special_ids if 0 <= int(i) < vocab_size}
        )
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

    def record(self) -> dict:
        return make_record(torch.from_numpy(self.counts.copy()), self.special_ids)

    def dump(self) -> dict:
        save_dir = Path(envs.SGLANG_TOKEN_FREQUENCY_RECORDER_DIR.get())
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / f"token_frequency_record_{time.time()}.pt"
        record = self.record()
        torch.save(record, str(path))
        counts = record["counts"]
        info = dict(
            path=str(path),
            recorded_tokens=int(counts.sum()),
            distinct_tokens=int((counts > 0).sum()),
        )
        logger.info("Write token frequency record: %s", info)
        return info


def maybe_create_recorder(
    enabled: bool, vocab_size: int, tokenizer
) -> Optional[TokenFrequencyRecorder]:
    if not enabled:
        return None
    recorder = TokenFrequencyRecorder(vocab_size, tokenizer_special_ids(tokenizer))
    recorder.start()
    return recorder


def make_record(counts: torch.Tensor, special_ids: Iterable[int]) -> dict:
    return {
        _RECORD_KEY: 1,
        "counts": counts.to(torch.int64),
        "special_ids": torch.tensor(
            sorted({int(i) for i in special_ids}), dtype=torch.int64
        ),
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


def merge_records(records: Sequence[dict]) -> dict:
    size = max(r["counts"].numel() for r in records)
    counts = torch.zeros(size, dtype=torch.int64)
    special: set[int] = set()
    for r in records:
        counts[: r["counts"].numel()] += r["counts"]
        special.update(r["special_ids"].tolist())
    return make_record(counts, special)


def token_map_from_record(record: dict, size: int) -> torch.Tensor:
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

    score = counts

    chosen = torch.zeros(vocab, dtype=torch.bool)
    chosen[special] = True
    remaining = size - len(special)
    # Stable sort: equal scores keep id order, so ties go to lower ids.
    order = torch.sort(-score.to(torch.float64), stable=True).indices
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
    parser = argparse.ArgumentParser(description="Merge token frequency records.")
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--prior", help="Record to blend in, e.g. counted over a corpus"
    )
    parser.add_argument("--prior-weight", type=float, default=0.5)
    args = parser.parse_args(argv)

    record = merge_records([load_record(p) for p in args.records])
    if args.prior:
        prior = load_record(args.prior)
        counts = record["counts"].double()
        counts = counts / max(float(counts.sum()), 1.0)
        p = torch.zeros_like(counts)
        n = min(p.numel(), prior["counts"].numel())
        p[:n] = prior["counts"][:n].double()
        counts += args.prior_weight * p / max(float(p.sum()), 1.0)
        # Integer counts keep the record format; 1e9 keeps the shares' precision.
        record = make_record(
            torch.round(counts * 1e9).to(torch.int64),
            record["special_ids"].tolist() + prior["special_ids"].tolist(),
        )
    torch.save(record, args.output)
    c = record["counts"]
    print(
        f"{args.output}: {int((c > 0).sum())} distinct ids, {len(record['special_ids'])} special"
    )


if __name__ == "__main__":
    main()
