"""Profile-guided ``--speculative-token-map``.

Two runs. The profiling run adds ``--speculative-token-map-record`` (and
optionally ``--speculative-token-map-record-path``): once the server is up it
turns on the existing request dumps, and at graceful shutdown it counts the
dumped requests' generated token ids into a record. The serving run passes that
record to ``--speculative-token-map`` (and optionally
``--speculative-token-map-size``); the table is built at load time: every
special token, then the most frequent ids. Nothing runs per request beyond
the existing request-dump path.

The same record can also be counted offline from request dumps or JSON request
logs, and records from several servers merged::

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
import time
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence

import torch

from sglang.srt.constants import is_health_check_request

logger = logging.getLogger(__name__)

_RECORD_KEY = "token_frequency"


@dataclass
class CountStats:
    requests: int = 0
    tokens: int = 0
    skipped_partial: int = 0
    skipped_no_ids: int = 0
    skipped_aborted: int = 0
    skipped_warmup: int = 0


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


def _params_dict(params) -> dict:
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except json.JSONDecodeError:
            return {}
    return params if isinstance(params, dict) else {}


def request_beam_width(req_obj, server_defaults: Optional[dict] = None) -> int:
    """The request's own beam_width, else the server's preferred_sampling_params one."""
    params = (
        req_obj.get("sampling_params")
        if isinstance(req_obj, dict)
        else getattr(req_obj, "sampling_params", None)
    )
    params = _params_dict(params)
    if "beam_width" in params:
        return params["beam_width"] or 1
    return (server_defaults or {}).get("beam_width") or 1


def _is_aborted(out: dict) -> bool:
    reason = (out.get("meta_info") or {}).get("finish_reason")
    return isinstance(reason, dict) and reason.get("type") == "abort"


def iter_request_dump_outputs(paths: Sequence[str]) -> Iterator[tuple]:
    """``(request, output dict, server preferred_sampling_params)`` per request."""
    for path in _expand(paths, "*.pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        defaults = _params_dict(
            (data.get("server_args") or {}).get("preferred_sampling_params")
        )
        for req in data.get("requests", []):
            yield req[0], req[1], defaults


# The server's own warm-up request finishes between these two lines of its log.
_LAUNCH_MARK = "server_args="
_READY_MARK = "The server is fired up and ready to roll"


def _strip_log_prefix(line: str) -> str:
    """The message after the logger's ``[time]`` (and optional ``TP0``-style) tags."""
    line = line.lstrip()
    while line.startswith("["):
        end = line.find("]")
        if end < 0:
            break
        line = line[end + 1 :].lstrip()
    return line


def iter_request_log_outputs(
    paths: Sequence[str], stats: Optional[CountStats] = None
) -> Iterator[tuple]:
    """``(request, output dict, None)``: logs carry no server settings. Requests
    finished between a launch's ``server_args=`` line and its ready line are the
    server's warm-up and are skipped (counted in ``stats.skipped_warmup``)."""
    for path in _expand(paths, "*"):
        warming_up = False
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"request.finished"' not in line:
                    # The server's own lines, not request JSON quoting the text.
                    message = _strip_log_prefix(line)
                    if message.startswith(_LAUNCH_MARK):
                        warming_up = True
                    elif _READY_MARK in message and '"event"' not in message:
                        # Also "INFO:  The server is fired up..." from a worker.
                        warming_up = False
                    continue
                try:
                    entry = json.loads(line[line.find("{") :])
                except json.JSONDecodeError:
                    continue
                if entry.get("event") != "request.finished" or not isinstance(
                    entry.get("out"), dict
                ):
                    continue
                if warming_up:
                    if stats is not None:
                        stats.skipped_warmup += 1
                    continue
                yield entry.get("obj"), entry["out"], None


def _expand(paths: Sequence[str], pattern: str) -> List[str]:
    files: List[str] = []
    for p in paths:
        files += (
            sorted(glob.glob(os.path.join(p, pattern))) if os.path.isdir(p) else [p]
        )
    return [f for f in files if os.path.isfile(f)]


def _rid(req_obj):
    return (
        req_obj.get("rid")
        if isinstance(req_obj, dict)
        else getattr(req_obj, "rid", None)
    )


def count_outputs(
    items: Iterable[tuple],
    vocab_size: int,
    default_params: Optional[dict] = None,
    stats: Optional[CountStats] = None,
) -> tuple:
    """``items`` are ``(request, output dict, server defaults)``. ``default_params``
    stands in for the server's preferred_sampling_params when a source lacks them."""
    counts = torch.zeros(vocab_size, dtype=torch.int64)
    stats = stats if stats is not None else CountStats()
    flat: List[int] = []
    for req_obj, out, defaults in items:
        if is_health_check_request(_rid(req_obj)):
            stats.skipped_warmup += 1
            continue
        beam = request_beam_width(req_obj, defaults or default_params) > 1
        has_beams = bool(
            out.get("beam_results") or (out.get("meta_info") or {}).get("beam_results")
        )
        # An aborted request, or a beam group that returned no sequences, holds
        # partial or placeholder ids (a beam leader's rows are length placeholders).
        if _is_aborted(out) or (beam and not has_beams):
            stats.skipped_aborted += 1
            continue
        seqs = output_token_ids(out)
        if seqs is None:
            if out.get("output_ids") is None and not has_beams:
                stats.skipped_no_ids += 1
            else:
                stats.skipped_partial += 1
            continue
        stats.requests += 1
        for seq in seqs:
            flat.extend(seq)
        if len(flat) >= _COUNT_CHUNK:
            _add_ids(counts, flat, stats)
            flat = []
    _add_ids(counts, flat, stats)
    return counts, stats


# Token ids held before they are folded into the histogram (about 32 MB).
_COUNT_CHUNK = 1 << 22


def _add_ids(counts: torch.Tensor, flat: List[int], stats: CountStats) -> None:
    if not flat:
        return
    ids = torch.tensor(flat, dtype=torch.int64)
    ids = ids[(ids >= 0) & (ids < counts.numel())]
    counts += torch.bincount(ids, minlength=counts.numel())
    stats.tokens += ids.numel()


DEFAULT_RECORD_PATH = "speculative_token_map_record.pt"


def record_dump_folder(record_path: Optional[str]) -> str:
    """Parent of the --speculative-token-map-record runs' dump folders."""
    return os.path.abspath(record_path or DEFAULT_RECORD_PATH) + ".dumps"


def record_run_dump_folder(record_path: Optional[str]) -> str:
    """This profiling run's own dump folder, so a reused record path never counts
    an earlier run's dumps."""
    run = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    return os.path.join(record_dump_folder(record_path), run)


def _load_dump(path: str, retries: int = 10) -> Optional[dict]:
    # The last dump may still be being written by its background thread.
    for _ in range(retries):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            time.sleep(1)
    logger.warning("Skipping unreadable request dump %s", path)
    return None


def write_record_from_dumps(
    record_path: Optional[str],
    dump_folder: str,
    pending: Sequence[tuple],
    vocab_size: int,
    tokenizer,
    preferred_sampling_params: Optional[dict] = None,
) -> Optional[str]:
    """End of a --speculative-token-map-record run: count the dumps in its own
    ``dump_folder`` plus the ``(request, output dict)`` pairs not yet dumped, and
    write the record."""
    path = os.path.abspath(record_path or DEFAULT_RECORD_PATH)
    special_ids = tokenizer_special_ids(tokenizer)
    if not special_ids:
        logger.error(
            "No token map record written: cannot read the special tokens of %s.",
            type(tokenizer).__name__,
        )
        return None
    defaults = _params_dict(preferred_sampling_params)

    def items():
        for dump in sorted(glob.glob(os.path.join(dump_folder, "*.pkl"))):
            data = _load_dump(dump)
            for req in (data or {}).get("requests", []):
                yield req[0], req[1], defaults
        for req_obj, out in pending:
            yield req_obj, out, defaults

    counts, stats = count_outputs(items(), vocab_size)
    record = make_record(counts, special_ids, tokenizer_fingerprint(tokenizer))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(record, path + ".tmp")
    os.replace(path + ".tmp", path)
    logger.info(
        "Token map record %s: %d requests, %d tokens, %d distinct ids; skipped %d "
        "aborted or beam placeholders, %d partial. Serve with "
        "--speculative-token-map %s.",
        path,
        stats.requests,
        stats.tokens,
        int((counts > 0).sum()),
        stats.skipped_aborted,
        stats.skipped_partial,
        path,
    )
    return path


def resolve_token_map_path(path: str) -> str:
    """A local ``--speculative-token-map`` file, downloading ``<repo>/<file>``
    from the Hugging Face Hub (or ModelScope) when it is not a local path."""
    if os.path.exists(path):
        return path
    from sglang.srt.environ import envs

    repo_id, file_name = os.path.dirname(path), os.path.basename(path)
    cache_dir = None
    if envs.SGLANG_USE_MODELSCOPE.get():
        from modelscope.utils.file_utils import get_model_cache_root

        cached_repo_path = os.path.join(get_model_cache_root(), repo_id)
        if os.path.exists(cached_repo_path):
            cache_dir = cached_repo_path
    if cache_dir is None:
        if envs.SGLANG_USE_MODELSCOPE.get():
            from modelscope.hub.snapshot_download import (
                snapshot_download as download_func,
            )
        else:
            from huggingface_hub import snapshot_download as download_func
        cache_dir = download_func(repo_id, ignore_patterns=["*.bin", "*.safetensors"])
    return os.path.join(cache_dir, file_name)


def effective_token_map(path: Optional[str], size: int) -> Optional[str]:
    """``path``, or None when it is a record (local or on a model hub) whose
    vocabulary ``size`` covers: ``load_token_map`` then drafts without a map."""
    if path is None:
        return None
    try:
        obj = torch.load(
            resolve_token_map_path(path), weights_only=True, map_location="cpu"
        )
    except Exception:
        return path
    if is_token_frequency_record(obj) and size >= obj["counts"].numel():
        return None
    return path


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
    """Hash of the id-to-token assignment alone (no names or paths), so the same
    tokenizer matches wherever it is mounted and a different one never does."""
    encoding = getattr(tokenizer, "tokenizer", None)
    ranks = getattr(encoding, "_mergeable_ranks", None)
    if isinstance(ranks, dict):
        # TiktokenTokenizer: regular tokens are byte strings ranked by id.
        items = [
            sorted((rank, token.hex()) for token, rank in ranks.items()),
            sorted((getattr(encoding, "_special_tokens", None) or {}).items()),
        ]
    else:
        get_vocab = getattr(tokenizer, "get_vocab", None)
        if not callable(get_vocab):
            raise ValueError(
                f"Cannot read the vocabulary of {type(tokenizer).__name__} to fingerprint it."
            )
        items = sorted((i, t) for t, i in get_vocab().items())
    data = json.dumps(items, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def check_record_tokenizer(record: dict, tokenizer) -> None:
    """Reject a record counted under a different tokenizer than the target's."""
    expected = record.get("tokenizer", "")
    actual = tokenizer_fingerprint(tokenizer)
    if expected != actual:
        raise ValueError(
            f"The token frequency record was counted with tokenizer {expected or '<none>'} "
            f"but the target tokenizer is {actual}; its ids would select the wrong rows."
        )


def load_server_tokenizer():
    """The target tokenizer, as the server resolves it."""
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer
    from sglang.srt.runtime_context import get_model, get_serving

    serving, model = get_serving(), get_model()
    return get_tokenizer(
        serving.tokenizer_path or model.model_path,
        tokenizer_mode=serving.tokenizer_mode,
        trust_remote_code=model.trust_remote_code,
        tokenizer_revision=model.revision,
    )


def model_vocab_size(model_path: str, trust_remote_code: bool = False) -> int:
    """The target's ``vocab_size``, the size ``--speculative-token-map`` is checked against."""
    from sglang.srt.hf_transformers.config import get_config

    config = get_config(model_path, trust_remote_code=trust_remote_code)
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
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow the model repository's own Python code for its tokenizer and config",
    )
    parser.add_argument(
        "--preferred-sampling-params",
        type=json.loads,
        help="The server's --preferred-sampling-params, for request logs (dumps carry them)",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if not (args.request_dumps or args.request_logs or args.records):
        parser.error("give --request-dumps, --request-logs or --records")

    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(args.model_path, trust_remote_code=args.trust_remote_code)
    special_ids = tokenizer_special_ids(tokenizer)
    if not special_ids:
        raise ValueError(
            f"Cannot read the special tokens of {type(tokenizer).__name__}; "
            "a table built without them could drop stop tokens."
        )
    vocab_size = args.vocab_size or model_vocab_size(
        args.model_path, args.trust_remote_code
    )

    stats = CountStats()

    def outputs():
        yield from iter_request_dump_outputs(args.request_dumps)
        yield from iter_request_log_outputs(args.request_logs, stats)

    counts, stats = count_outputs(
        outputs(), vocab_size, args.preferred_sampling_params, stats
    )
    records = [make_record(counts, special_ids, tokenizer_fingerprint(tokenizer))]
    records += [load_record(p) for p in args.records]
    record = merge_records(records)
    if args.prior:
        record = blend_prior(record, load_record(args.prior), args.prior_weight)
    torch.save(record, args.output)
    print(
        f"{args.output}: {stats.requests} requests, {stats.tokens} tokens, "
        f"{int((record['counts'] > 0).sum())} distinct ids, "
        f"{len(record['special_ids'])} special; skipped {stats.skipped_warmup} "
        f"warm-up or health-check, {stats.skipped_aborted} "
        f"aborted, {stats.skipped_partial} partial and {stats.skipped_no_ids} "
        "without output ids"
    )
    if stats.skipped_partial:
        print(
            "Partial outputs come from --incremental-streaming-output or request "
            "logs below --log-requests-level 3."
        )


if __name__ == "__main__":
    main()
