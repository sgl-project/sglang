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
import hashlib
import json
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
    def __init__(
        self, vocab_size: int, special_ids: Iterable[int] = (), tokenizer_id: str = ""
    ):
        self.vocab_size = vocab_size
        self.special_ids = sorted(
            {int(i) for i in special_ids if 0 <= int(i) < vocab_size}
        )
        self.tokenizer_id = tokenizer_id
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

    def add_output(self, req_obj, delta_ids, beam_output) -> None:
        """Count one output row. A beam group's rows carry length placeholders, so
        it is counted once, from the sequences it returns when it finishes."""
        if beam_output is not None:
            for seq in beam_output.sequences:
                self.add(seq.tokens)
        elif delta_ids and not _is_beam_request(req_obj):
            self.add(delta_ids)

    def record(self) -> dict:
        return make_record(
            torch.from_numpy(self.counts.copy()), self.special_ids, self.tokenizer_id
        )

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


def _is_beam_request(req_obj) -> bool:
    params = getattr(req_obj, "sampling_params", None)
    return isinstance(params, dict) and (params.get("beam_width") or 1) > 1


def create_recorder(
    vocab_size: int, tokenizer, tokenizer_worker_num: int
) -> TokenFrequencyRecorder:
    """Raises ValueError when the record would be partial or miss special tokens."""
    if tokenizer_worker_num > 1:
        raise ValueError(
            "Token frequency recording needs a single tokenizer worker: with "
            f"--tokenizer-worker-num {tokenizer_worker_num} each worker would "
            "record only its own requests."
        )
    if tokenizer is None:
        raise ValueError(
            "Token frequency recording needs the tokenizer to keep special tokens "
            "in the map; it is unavailable with --skip-tokenizer-init."
        )
    special_ids = tokenizer_special_ids(tokenizer)
    if not special_ids:
        raise ValueError(
            f"Cannot read the special tokens of {type(tokenizer).__name__}; "
            "a map built without them could drop stop tokens."
        )
    return TokenFrequencyRecorder(
        vocab_size, special_ids, tokenizer_fingerprint(tokenizer)
    )


def maybe_create_recorder(
    enabled: bool, vocab_size: int, tokenizer, tokenizer_worker_num: int
) -> Optional[TokenFrequencyRecorder]:
    if not enabled:
        return None
    recorder = create_recorder(vocab_size, tokenizer, tokenizer_worker_num)
    recorder.start()
    return recorder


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


def check_compatible(records: Sequence[dict]) -> None:
    """Token ids mean different things under different tokenizers."""
    kinds = {(r["counts"].numel(), r.get("tokenizer", "")) for r in records}
    if len(kinds) > 1:
        raise ValueError(
            "Token frequency records come from different tokenizers "
            f"(vocabulary size, tokenizer fingerprint): {sorted(kinds)}"
        )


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
    check_compatible(records)
    counts = torch.zeros_like(records[0]["counts"], dtype=torch.int64)
    special: set[int] = set()
    for r in records:
        counts += r["counts"]
        special.update(r["special_ids"].tolist())
    return make_record(counts, special, records[0].get("tokenizer", ""))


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
        check_compatible([record, prior])
        counts = record["counts"].double()
        counts = counts / max(float(counts.sum()), 1.0)
        p = torch.zeros_like(counts)
        p[:] = prior["counts"].double()
        counts += args.prior_weight * p / max(float(p.sum()), 1.0)
        # Integer counts keep the record format; 1e9 keeps the shares' precision.
        record = make_record(
            torch.round(counts * 1e9).to(torch.int64),
            record["special_ids"].tolist() + prior["special_ids"].tolist(),
            record.get("tokenizer", ""),
        )
    torch.save(record, args.output)
    c = record["counts"]
    print(
        f"{args.output}: {int((c > 0).sum())} distinct ids, {len(record['special_ids'])} special"
    )


if __name__ == "__main__":
    main()
