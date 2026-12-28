"""Serving-shape startup warmup: run the shapes serving will see once before the
first client request, so no one-time cost (lazy JIT builds, first-use graph
captures) lands on a served request.

Enabled by SGLANG_ENABLE_SERVING_WARMUP or ``--warmups serving_shapes``. Every
request goes through the TokenizerManager like a client request (the model's
default sampling, ignore_eos, fixed output length):

1. Prefill ladder (workers that prefill): one prefill per token-count bucket the
   prefill kernels specialize on (powers of two, the mHC pre-norm split-K
   buckets, the chunk size, a multi-chunk prompt), cold and as an extend of a
   cached prefix below and above the DSA top-k, then batches of 2-4 prompts.
2. Prefix-extend at B=1 (workers that decode): a long prompt, then the same
   prompt plus more tokens, which extends a cached prefix and decodes on a
   context longer than the sparse-attention top-k.
3. Every decode batch size B = 2..max_bs: B short prompts at once, decoded
   together for several steps (per-batch-size graphs captured at first use).
4. A radix-cache flush, so no warmup KV stays resident.

The prompts are fixed pseudo-random token ids, unrelated to any workload.
Nothing persists beyond the process.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import TYPE_CHECKING, Dict, List

from sglang.srt.disaggregation.mode import (
    FAKE_BOOTSTRAP_HOST,
    DisaggregationMode,
    current_disaggregation_mode,
)
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import get_disagg, get_exec, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

# nvidia-mega's speculative step graph captures batch sizes up to 8.
_DEFAULT_MAX_BS = 8
_DECODE_NEW_TOKENS = 96
_PREFIX_LEN = 6144
_EXTEND_LEN = 1024
_DEFAULT_CHUNK = 8192
# Sparse-attention top-k of the DSA models; extends are warmed on both sides.
_DSA_TOPK = 2048
# hc_mult * hidden_size of GLM-5.3-Flash, the width the split-K buckets are taken at.
_MHC_HC_HIDDEN_SIZE = 16384
_FLUSH_RETRIES = 100
_FLUSH_RETRY_S = 0.05

_done = False


def should_run_before_request(obj) -> bool:
    """True for a PD prefill worker's own startup warmup request (fake bootstrap
    host), so the ladder runs inside startup."""
    if _done or not isinstance(obj, GenerateReqInput):
        return False
    if current_disaggregation_mode() != DisaggregationMode.PREFILL:
        return False
    if not envs.SGLANG_ENABLE_SERVING_WARMUP.get():
        return False
    hosts = obj.bootstrap_host
    hosts = hosts if isinstance(hosts, list) else [hosts]
    return FAKE_BOOTSTRAP_HOST in hosts


async def serving_shapes_warmup(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
) -> None:
    """``--warmups serving_shapes`` entry."""
    await run_serving_warmup(tokenizer_manager)


async def run_serving_warmup(tokenizer_manager: TokenizerManager) -> None:
    global _done
    if _done:
        return
    _done = True
    t_start = time.perf_counter()
    mode = current_disaggregation_mode()
    chunk = get_schedule().chunked_prefill_size
    chunk = chunk if chunk and chunk > 0 else _DEFAULT_CHUNK
    sampling = {
        **tokenizer_manager.model_config.get_default_sampling_params(),
        "max_new_tokens": _DECODE_NEW_TOKENS,
        "ignore_eos": True,
    }
    rng = random.Random(0x5E4F1A)
    vocab = tokenizer_manager.model_config.vocab_size

    def ids(n: int) -> List[int]:
        return _random_ids(rng=rng, n=n, vocab=vocab)

    async def one(rid: str, input_ids: List[int], sp: Dict) -> int:
        return await _generate(
            tokenizer_manager=tokenizer_manager,
            mode=mode,
            rid=rid,
            input_ids=input_ids,
            sampling_params=sp,
        )

    max_bs = _max_decode_bs()
    logger.info(
        "Serving warmup (%s): prefix-extend %d+%d tokens, batch sizes 1..%d, "
        "%d new tokens, sampling %s",
        mode.value,
        _PREFIX_LEN,
        _EXTEND_LEN,
        max_bs,
        _DECODE_NEW_TOKENS,
        sampling,
    )
    if mode != DisaggregationMode.DECODE:
        await _prefill_ladder(one=one, ids=ids, sampling=sampling, chunk=chunk)
    if mode != DisaggregationMode.PREFILL:
        await _decode_shapes(
            one=one, ids=ids, sampling=sampling, chunk=chunk, max_bs=max_bs
        )
    flushed = await _flush(tokenizer_manager)
    logger.info(
        "Serving warmup done in %.1f s (cache flush: %s)",
        time.perf_counter() - t_start,
        flushed,
    )


def _max_decode_bs() -> int:
    override = envs.SGLANG_SERVING_WARMUP_MAX_BS.get()
    if override is not None:
        return override
    max_running = get_schedule().max_running_requests or _DEFAULT_MAX_BS
    graph_bs = get_exec().graph.cuda_graph_max_bs_decode or max_running
    return min(max_running, graph_bs, _DEFAULT_MAX_BS)


def _random_ids(*, rng: random.Random, n: int, vocab: int) -> List[int]:
    # Away from the special tokens at both ends of the vocabulary.
    lo, hi = 1000, max(1001, min(vocab, 150000) - 1000)
    return [rng.randrange(lo, hi) for _ in range(n)]


async def _generate(
    *,
    tokenizer_manager: TokenizerManager,
    mode: DisaggregationMode,
    rid: str,
    input_ids: List[int],
    sampling_params: Dict,
) -> int:
    obj = GenerateReqInput(
        input_ids=input_ids,
        sampling_params=dict(sampling_params),
        rid=rid,
        stream=False,
    )
    if mode != DisaggregationMode.NULL:
        obj.bootstrap_host = FAKE_BOOTSTRAP_HOST
        obj.bootstrap_port = get_disagg().disaggregation_bootstrap_port
        obj.bootstrap_room = random.getrandbits(62)
    out = None
    async for out in tokenizer_manager.generate_request(obj, None):
        pass
    return int(out["meta_info"].get("completion_tokens") or 0) if out else 0


def _mhc_split_k_reps(max_tokens: int) -> List[int]:
    """One token count per split-K bucket of the mHC pre-norm."""
    try:
        from sglang.kernels.ops.layernorm.mhc import _compute_num_split_for_mhc_pre
    except ImportError:
        return []
    reps = {}
    for n in range(64, max_tokens + 1, 64):
        reps[_compute_num_split_for_mhc_pre(n, _MHC_HC_HIDDEN_SIZE)] = n
    return sorted(reps.values())


def _prefill_sizes(chunk: int) -> List[int]:
    sizes = {1, 3, 8, 16, 17, 33, 100, chunk}
    p = 32
    while p <= chunk:
        sizes.update((p, p - 1))
        p *= 2
    sizes.update(_mhc_split_k_reps(chunk))
    return sorted(s for s in sizes if 1 <= s <= chunk)


async def _prefill_ladder(*, one, ids, sampling: Dict, chunk: int) -> None:
    sizes = _prefill_sizes(chunk)
    sp = {**sampling, "max_new_tokens": 1}
    count = 0
    t0 = time.perf_counter()
    # Cold prompts of every size, plus one of 2.5 chunks (chunked continuations).
    for n in sizes + [chunk * 2 + chunk // 2]:
        await one(f"serving-warmup-cold-{n}", ids(n), sp)
        count += 1
    t1 = time.perf_counter()
    for plen, ext in ((1024, [s for s in sizes if s <= _DSA_TOPK]), (8192, sizes)):
        prefix = ids(plen)
        await one(f"serving-warmup-pfx-{plen}", prefix, sp)
        count += 1
        for n in ext:
            await one(f"serving-warmup-ext-{plen}-{n}", prefix + ids(n), sp)
            count += 1
    # Kernels specialized on the number of sequences in a prefill batch.
    for k in (2, 3, 4):
        await asyncio.gather(
            *[
                one(f"serving-warmup-multi{k}-{j}", ids(64 + 96 * j), sp)
                for j in range(k)
            ]
        )
        await asyncio.gather(
            *[
                one(f"serving-warmup-multi{k}-ext-{j}", prefix + ids(32 + 160 * j), sp)
                for j in range(k)
            ]
        )
        count += 2 * k
    logger.info(
        "Serving warmup: prefill ladder %d requests (%d sizes up to %d), "
        "cold %.1f s, extend %.1f s",
        count,
        len(sizes),
        chunk,
        t1 - t0,
        time.perf_counter() - t1,
    )


async def _decode_shapes(*, one, ids, sampling: Dict, chunk: int, max_bs: int) -> None:
    t0 = time.perf_counter()
    prefix = ids(_PREFIX_LEN)
    await one("serving-warmup-prefix", prefix, {**sampling, "max_new_tokens": 1})
    t1 = time.perf_counter()
    n = await one("serving-warmup-extend", prefix + ids(_EXTEND_LEN), sampling)
    logger.info(
        "Serving warmup: prefix %.2f s, extend + %d decoded tokens %.2f s",
        t1 - t0,
        n,
        time.perf_counter() - t1,
    )
    for bs in range(2, max_bs + 1):
        # All rows of a batch fit one prefill chunk, so they decode together.
        short_len = max(64, min(1024, chunk // bs - 64))
        tb = time.perf_counter()
        await asyncio.gather(
            *[
                one(f"serving-warmup-b{bs}-{i}", ids(short_len), sampling)
                for i in range(bs)
            ]
        )
        logger.info(
            "Serving warmup: batch size %d (%d x %d tokens) %.2f s",
            bs,
            bs,
            short_len,
            time.perf_counter() - tb,
        )


async def _flush(tokenizer_manager: TokenizerManager):
    # The scheduler releases the last finished rows a step after their outputs
    # arrive, and refuses a flush until then.
    for _ in range(_FLUSH_RETRIES):
        try:
            result = await tokenizer_manager.flush_cache()
        except Exception as error:  # noqa: BLE001
            return f"failed: {error}"
        if result.success:
            return True
        await asyncio.sleep(_FLUSH_RETRY_S)
    return False
