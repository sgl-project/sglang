"""Startup serving warmup (SGLANG_ENABLE_SERVING_WARMUP=1): run the serving shapes once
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

Before 1, a prefill shape ladder (SGLANG_SERVING_WARMUP_PREFILL, default on): one
prefill per token-count bucket the prefill kernels specialize on (powers of two,
every split-K bucket of the mHC pre-norm, the chunk size and a multi-chunk prompt),
cold and as an extend of a cached prefix below and above the DSA top-k, each with
one output token, then batches of 2-4 prompts at once. It builds every lazily compiled prefill kernel (DeepGEMM / TileLang
mHC pre-norm per split-K, FlashInfer FP4 GEMM tiles per M, Triton specializations)
before serving.

On a PD prefill worker (which serves no decode), only the ladder runs, its requests
carrying SGLang's fake bootstrap host; it runs inside the worker's own startup warmup
request (Dynamo's warmup_prefill_engine), hooked in TokenizerManager.generate_request.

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
    return os.environ.get("SGLANG_ENABLE_SERVING_WARMUP", "").strip() not in ("", "0", "false")


def _ids(rng: random.Random, n: int, vocab: int) -> List[int]:
    lo, hi = 1000, max(1001, min(vocab, 150000) - 1000)
    return [rng.randrange(lo, hi) for _ in range(n)]


def _disagg_mode(tm: TokenizerManager) -> str:
    return str(getattr(tm.server_args, "disaggregation_mode", None) or "null")


def should_run_on_request(tm: TokenizerManager, obj) -> bool:
    """A PD prefill worker's own warmup request (fake bootstrap host): run the
    ladder before it, so it lands in startup."""
    if not enabled() or getattr(tm, _DONE_ATTR, False):
        return False
    if _disagg_mode(tm) != "prefill" or not isinstance(obj, GenerateReqInput):
        return False
    rid = obj.rid if isinstance(obj.rid, str) else None
    if rid is not None and rid.startswith("serving-warmup"):
        return False
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

    host = obj.bootstrap_host
    hosts = host if isinstance(host, list) else [host]
    return any(h == FAKE_BOOTSTRAP_HOST for h in hosts)


async def _one(tm: TokenizerManager, rid: str, ids: List[int], sp: Dict) -> int:
    obj = GenerateReqInput(input_ids=ids, sampling_params=dict(sp), rid=rid, stream=False)
    if _disagg_mode(tm) != "null":
        from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

        obj.bootstrap_host = FAKE_BOOTSTRAP_HOST
        obj.bootstrap_port = getattr(tm.server_args, "disaggregation_bootstrap_port", None)
        obj.bootstrap_room = random.getrandbits(62)
    out = None
    async for out in tm.generate_request(obj, None):
        pass
    meta = (out or {}).get("meta_info", {}) if isinstance(out, dict) else {}
    return int(meta.get("completion_tokens") or 0)


def _split_k_reps(max_tokens: int) -> List[int]:
    """One token count per split-K bucket of the mHC pre-norm (see mhc_pre)."""
    try:
        from sglang.kernels.ops.layernorm.mhc import _compute_num_split_for_mhc_pre
    except Exception:  # noqa: BLE001 - no mHC kernels on this platform
        return []
    reps = {}
    for n in range(64, max_tokens + 1, 64):
        reps[_compute_num_split_for_mhc_pre(n, 16384)] = n
    return sorted(reps.values())


async def _prefill_ladder(tm, rng, vocab, sp, chunk: int) -> int:
    """Cold prefills and prefix extends over every prefill shape bucket."""
    max_tokens = chunk
    sizes = {1, 3, 8, 16, 17, 33, 100}
    p = 32
    while p <= max_tokens:
        sizes.add(p)
        sizes.add(max(1, p - 1))
        p *= 2
    sizes.update(_split_k_reps(max_tokens))
    sizes.add(max_tokens)
    sizes = sorted(s for s in sizes if 1 <= s <= max_tokens)
    one = {**sp, "max_new_tokens": 1}
    count = 0
    t0 = time.perf_counter()
    # Cold prompts of every size (plus one that spans 2.5 chunks: chunk
    # continuations with a growing prefix).
    for n in sizes + [chunk * 2 + chunk // 2]:
        await _one(tm, f"serving-warmup-cold-{n}", _ids(rng, n, vocab), one)
        count += 1
    t1 = time.perf_counter()
    # Extends of a cached prefix below and above the DSA top-k (2048).
    for plen, ext in ((1024, [s for s in sizes if s <= 2048]), (8192, sizes)):
        prefix = _ids(rng, plen, vocab)
        await _one(tm, f"serving-warmup-pfx-{plen}", prefix, one)
        count += 1
        for n in ext:
            await _one(
                tm, f"serving-warmup-ext-{plen}-{n}", prefix + _ids(rng, n, vocab), one
            )
            count += 1
    # Multi-request prefill batches (2..4 sequences at once, cold and extend):
    # kernels specialized on the batch's sequence count.
    for k in (2, 3, 4):
        await asyncio.gather(
            *[
                _one(tm, f"serving-warmup-multi{k}-{j}", _ids(rng, 64 + 96 * j, vocab), one)
                for j in range(k)
            ]
        )
        await asyncio.gather(
            *[
                _one(
                    tm,
                    f"serving-warmup-multi{k}-ext-{j}",
                    prefix + _ids(rng, 32 + 160 * j, vocab),
                    one,
                )
                for j in range(k)
            ]
        )
        count += 2 * k
    logger.info(
        "Serving warmup: prefill ladder %d requests (%d sizes up to %d), cold %.1f s, "
        "extend %.1f s",
        count, len(sizes), max_tokens, t1 - t0, time.perf_counter() - t1,
    )
    return count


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
    mode = _disagg_mode(tm)
    logger.info(
        "Serving warmup (%s): prefix-extend %d+%d tokens, batch sizes 1..%d, %d new tokens, sampling %s",
        mode, prefix_len, extend_len, max_bs, new_tokens, sp,
    )

    # 0. Prefill shape ladder (every worker that prefills).
    if mode != "decode" and os.environ.get(
        "SGLANG_SERVING_WARMUP_PREFILL", "1"
    ).strip() not in ("0", "false"):
        await _prefill_ladder(tm, rng, vocab, sp, chunk)
    if mode == "prefill":
        await _flush(tm, t_start)
        return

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

    await _flush(tm, t_start)


async def _flush(tm: TokenizerManager, t_start: float) -> None:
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
