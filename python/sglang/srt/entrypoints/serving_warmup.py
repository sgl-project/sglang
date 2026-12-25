"""Startup serving warmup (SGLANG_SERVING_WARMUP=1): run the serving shapes once
before the first client request, so no one-time cost lands on a served request.

What it runs, through the TokenizerManager like any request (default sampling of
the model's generation config, ignore_eos, fixed max_new_tokens):

1. A prefix-extend: a prompt of PREFIX_LEN tokens (1 output token), then the same
   prompt plus EXTEND_LEN tokens, which extends the cached prefix and decodes at
   B=1 on a context longer than the sparse-attention top-k. This takes the first
   extend-with-cached-prefix, the first sampled verify (and its JIT kernels) and
   the first long-context decode.
2. For each batch size B = 2 .. MAX_BS: B requests of SHORT_LEN tokens sent at
   once (B * SHORT_LEN fits one prefill chunk), so they decode together at B for
   several steps. Per-batch-size step graphs that the engine captures at first
   use (the nvidia-mega speculative step graph) are then captured here.
3. A radix-cache flush, so no warmup KV stays resident.

Nothing persists beyond the process: it is a plain warmup, not a cache. The
prompts are fixed pseudo-random token ids, length-blind and unrelated to any
workload. Numerics are untouched (same kernels, same paths as serving).

Hooked into TokenizerManager.freeze_gc (the call that both launch_server and
Dynamo's worker make after their own warmup and before serving), and registered
as the --warmups entry "serving_shapes" for launch_server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from typing import TYPE_CHECKING, Dict, List

from sglang.srt.managers.io_struct import GenerateReqInput

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

_DONE_ATTR = "_serving_warmup_done"
# The speculative step graph captures batch sizes up to 8 (nvidia-mega _MAX_BS).
_DEFAULT_MAX_BS_CAP = 8


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def enabled() -> bool:
    return os.environ.get("SGLANG_SERVING_WARMUP", "").strip() not in ("", "0", "false")


def _ids(rng: random.Random, n: int, vocab: int) -> List[int]:
    lo, hi = 1000, max(1001, min(vocab, 150000) - 1000)
    return [rng.randrange(lo, hi) for _ in range(n)]


async def _one(tm: TokenizerManager, rid: str, ids: List[int], sp: Dict) -> int:
    obj = GenerateReqInput(input_ids=ids, sampling_params=dict(sp), rid=rid, stream=False)
    out = None
    async for out in tm.generate_request(obj, None):
        pass
    meta = (out or {}).get("meta_info", {}) if isinstance(out, dict) else {}
    return int(meta.get("completion_tokens") or 0)


async def run_serving_warmup(tm: TokenizerManager) -> None:
    if getattr(tm, _DONE_ATTR, False):
        return
    setattr(tm, _DONE_ATTR, True)
    t_start = time.perf_counter()
    server_args = tm.server_args
    max_running = server_args.max_running_requests or _DEFAULT_MAX_BS_CAP
    graph_bs = getattr(server_args, "cuda_graph_max_bs_decode", None) or max_running
    max_bs = _env_int(
        "SGLANG_SERVING_WARMUP_MAX_BS", min(max_running, graph_bs, _DEFAULT_MAX_BS_CAP)
    )
    new_tokens = _env_int("SGLANG_SERVING_WARMUP_NEW_TOKENS", 96)
    prefix_len = _env_int("SGLANG_SERVING_WARMUP_PREFIX_LEN", 6144)
    extend_len = _env_int("SGLANG_SERVING_WARMUP_EXTEND_LEN", 1024)
    chunk = server_args.chunked_prefill_size or 8192
    if chunk <= 0:
        chunk = 8192
    sp = {}
    try:
        sp.update(tm.model_config.get_default_sampling_params() or {})
    except Exception:  # noqa: BLE001 - a model without a generation config
        pass
    override = os.environ.get("SGLANG_SERVING_WARMUP_SAMPLING", "").strip()
    if override:
        sp.update(json.loads(override))
    sp.update({"max_new_tokens": new_tokens, "ignore_eos": True})
    vocab = getattr(tm.model_config, "vocab_size", 32000) or 32000
    rng = random.Random(0x5E4F1A)
    logger.info(
        "Serving warmup: prefix-extend %d+%d tokens, batch sizes 1..%d, %d new tokens, sampling %s",
        prefix_len, extend_len, max_bs, new_tokens, sp,
    )

    # 1. Prefix-extend at B=1 on a long context.
    t0 = time.perf_counter()
    prefix = _ids(rng, prefix_len, vocab)
    await _one(tm, "serving-warmup-prefix", prefix, {**sp, "max_new_tokens": 1})
    t1 = time.perf_counter()
    n = await _one(tm, "serving-warmup-extend", prefix + _ids(rng, extend_len, vocab), sp)
    t2 = time.perf_counter()
    logger.info(
        "Serving warmup: prefix %.2f s, extend + %d decoded tokens %.2f s",
        t1 - t0, n, t2 - t1,
    )

    # 2. Every decode batch size up to max_bs, all rows in one prefill chunk.
    for bs in range(2, max_bs + 1):
        short_len = max(64, min(1024, chunk // bs - 64))
        tb = time.perf_counter()
        await asyncio.gather(
            *[
                _one(tm, f"serving-warmup-b{bs}-{i}", _ids(rng, short_len, vocab), sp)
                for i in range(bs)
            ]
        )
        logger.info(
            "Serving warmup: batch size %d (%d x %d tokens) %.2f s",
            bs, bs, short_len, time.perf_counter() - tb,
        )

    # 3. Leave no warmup KV resident. The scheduler releases the last finished
    # rows a step after their outputs arrive, and refuses a flush until then.
    flushed = False
    for _ in range(100):
        try:
            result = await tm.flush_cache()
            flushed = bool(getattr(result, "success", False))
        except Exception as error:  # noqa: BLE001
            flushed = f"failed: {error}"
            break
        if flushed:
            break
        await asyncio.sleep(0.05)
    logger.info(
        "Serving warmup done in %.1f s (cache flush: %s)",
        time.perf_counter() - t_start, flushed,
    )
