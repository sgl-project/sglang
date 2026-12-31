"""One target sample per EAGLE chain verify row from top-p(softmax(logits / T)).

A single cluster kernel (``speculative/verify_topp_chain.cuh``) replaces the
softmax, top-p renorm and tree-sampling kernels of the sampled verify; its
reductions have a fixed order and its coins come from Philox keyed by the
TP-synchronized seed and a device step counter, so every rank draws the same
tokens from the same gathered logits, eagerly and under CUDA-graph replay.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs
from sglang.srt.presets.glm53_flash import C1, log_dispatch_once

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# kCluster of the kernel; tokens per row = CLUSTER * threads * items.
CLUSTER = 8
# H77: SGLANG_OPT_SPEC_CHAIN_TOPP_THREADS=512 (items 38 at GLM's 154880 vocab) measured 14.1 vs 20.0 us
# at 6 rows on GB300 (kb-h77 tb3); same law, a different (CTA, thread, item) order, so
# not bitwise equal to 1024. Read once; every TP rank has the same env.
THREADS = int(os.environ.get("SGLANG_OPT_SPEC_CHAIN_TOPP_THREADS", "1024"))
assert THREADS in (256, 384, 512, 768, 1024), THREADS
MAX_ITEMS = 32
# The served bound (at 1024 threads), independent of the H77 thread override.
MAX_VOCAB = CLUSTER * 1024 * MAX_ITEMS
MAX_ROWS = 65535
# StateSlot of the kernel: step, arrive, rows with > 1 round, rows at the round cap.
STATE_SLOTS = 4

# Per device: the persistent coin-stream state. Never replaced: captured graphs hold it.
_STATES: Dict[int, torch.Tensor] = {}


@cache_once
def _module(
    threads: int, items: int, argmax: bool, use_pdl: bool, fast: bool = False
) -> Module:
    args = make_cpp_args(threads, items, argmax, use_pdl, fast)
    return load_jit(
        "verify_topp_chain",
        *args,
        cuda_files=["speculative/verify_topp_chain.cuh"],
        cuda_wrappers=[("run", f"verify_topp_chain_sample<{args}>")],
    )


def items_for(vocab: int, threads: int = THREADS) -> int:
    return -(-vocab // (CLUSTER * threads))


def state_for(device: torch.device) -> Optional[torch.Tensor]:
    """The device's persistent state, created on first use outside graph capture."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    state = _STATES.get(index)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        state = torch.zeros((STATE_SLOTS,), dtype=torch.int64, device=device)
        _STATES[index] = state
    return state


def verify_topp_chain_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    num_draft: int,
    seed: int,
    *,
    want_argmax: bool,
    state: torch.Tensor,
    threads: int = THREADS,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Sample every verify row of ``logits`` [bs * num_draft, vocab] fp32.

    temperatures [bs, 1] fp32; top_ps [bs] fp32 or None (top_p = 1).
    Returns tokens [rows] int32 and, with want_argmax, the raw-logit argmax [rows].
    """
    rows, vocab = logits.shape
    items = items_for(vocab, threads)
    fast = (
        envs.SGLANG_OPT_SPEC_CHAIN_TOPP_WARP.get()
        and rows == num_draft
        and threads == 1024
        and items <= 19
        and current_arch().is_sm(10, 3)
    )
    module = _module(threads, items, want_argmax, is_arch_support_pdl(), fast)
    tokens = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    argmax = (
        torch.empty((rows,), dtype=torch.int32, device=logits.device)
        if want_argmax
        else None
    )
    module.run(
        logits,
        temperatures,
        top_ps if top_ps is not None else temperatures,
        tokens,
        argmax if argmax is not None else tokens,
        state,
        num_draft,
        int(top_ps is not None),
        seed,
    )
    return tokens, argmax


@cache_once
def _finish_module(items: int, argmax: bool, use_pdl: bool) -> Module:
    args = make_cpp_args(1024, items, argmax, use_pdl)
    return load_jit(
        "verify_topp_chain_finish",
        *args,
        cuda_files=["speculative/verify_topp_chain.cuh"],
        cuda_wrappers=[("run", f"verify_topp_chain_finish<{args}>")],
    )


def verify_topp_chain_finish(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    seed: int,
    *,
    state: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    simulated_acc_len: Optional[torch.Tensor],
    seq_lens: torch.Tensor,
    track_interval: int,
):
    """Fuse sampling, acceptance and commit preparation across short chains.

    The first seven outputs match EaglePostVerifyGraphs._body. Also return
    the actual per-row draws and raw argmax for differential tests.
    """
    n, vocab = logits.shape
    if C1:
        bs, width = 1, n
    else:
        bs, width = candidates.shape
        assert 1 <= bs <= 16 and bs * width == n and 2 <= width <= 8
    raw = simulated_acc_len is not None
    module = _finish_module(items_for(vocab, 1024), raw, is_arch_support_pdl())
    tokens = torch.empty(n, dtype=torch.int32, device=logits.device)
    argmax = torch.empty_like(tokens) if raw else None
    o = torch.empty(2 * n + 3 * bs, dtype=torch.int32, device=logits.device)
    z = torch.empty(n + 4 * bs, dtype=torch.int64, device=logits.device)
    module.run(
        logits,
        temperatures,
        top_ps if top_ps is not None else temperatures,
        tokens,
        argmax if raw else tokens,
        state,
        candidates,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        simulated_acc_len if raw else seq_lens,
        seq_lens,
        o,
        z,
        track_interval,
        int(top_ps is not None),
        seed,
    )
    log_dispatch_once("verify_topp_chain_finish", __file__, batch=bs, width=width, raw=raw)
    predict, indices, length, bonus, correct = o.split([n, n, bs, bs, bs])
    ids, last, track, select, new_seq = z.split([n, bs, bs, bs, bs])
    return (
        predict,
        length,
        indices.view(bs, width),
        new_seq,
        bonus,
        (correct, select, ids),
        (last, track if track_interval else None),
        tokens,
        argmax,
    )
