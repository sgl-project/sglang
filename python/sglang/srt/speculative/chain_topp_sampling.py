"""Sampled EAGLE chain verify from one target sample per verify row
(SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING).

For a top-k 1 chain with both acceptance thresholds at 1, the target-only walk
(accept draft x with probability p'(x), else draw from p' without x) has the same
joint law as drawing y ~ p' on every verify row and accepting while y equals the
next draft token. The rows' samples come from one deterministic cluster kernel
(sampling/verify_topp_chain) and the acceptance from the fused chain kernel the
greedy path uses. The kernel's coin key folds in the random seed, the DP and
attention-DP ranks and the worker address: it is equal on every rank of an
attention-TP group, so no broadcast is needed, and differs across DP groups and
workers, so their draws are independent.
"""

# Adapted from NVIDIA-internal GB300 GLM-5.3 SGLang work.

from __future__ import annotations

import hashlib
import logging
import struct
from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Arbitrary; separates these Philox draws from torch's streams under the same seed.
_KEY_SALT = 0x5EED_70B0_C4A1_7380
_U64_MASK = (1 << 64) - 1


class _Stream:
    key: Optional[int] = None
    logged: set = set()


def worker_tag(*, dist_init_addr: Optional[str], nccl_port: Optional[int]) -> str:
    """A worker's identity from raw launch arguments that every rank of it shares:
    the nodes of a multi-node worker share dist_init_addr but not nccl_port."""
    if dist_init_addr is not None:
        return f"addr:{dist_init_addr}"
    if nccl_port is not None:
        return f"port:{nccl_port}"
    return ""


def stream_key(
    *, seed: int, dp_rank: Optional[int], attn_dp_rank: int, worker_tag: str
) -> int:
    """The kernel's 63-bit coin key; blake2b, so equal on every process (unlike hash())."""
    from sglang.kernels.ops.sampling.verify_topp_chain import KEY_MASK

    fields = struct.pack(
        "<QQqq",
        _KEY_SALT,
        seed & _U64_MASK,
        -1 if dp_rank is None else dp_rank,
        attn_dp_rank,
    )
    digest = hashlib.blake2b(fields + worker_tag.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & KEY_MASK


def _key() -> int:
    if _Stream.key is None:
        from sglang.srt.runtime_context import get_parallel, get_server_args

        parallel = get_parallel()
        server_args = get_server_args()
        # TpModelWorker broadcasts world rank 0's seed and seeds every device with it.
        _Stream.key = stream_key(
            seed=torch.cuda.initial_seed(),
            dp_rank=parallel.dp_rank,
            attn_dp_rank=parallel.attn_dp_rank,
            worker_tag=worker_tag(
                dist_init_addr=server_args.dist_init_addr,
                nccl_port=server_args.nccl_port,
            ),
        )
    return _Stream.key


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _Stream.logged:
        _Stream.logged.add(key)
        logger.info(msg, *args)


def chain_topp_applies(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    need_top_k: bool,
    need_min_p: bool,
    has_seed: bool,
    chain: bool,
    threshold_single: float,
    threshold_acc: float,
    simulate_token_mode_ok: bool,
) -> bool:
    """Whether a sampled (not greedy) full-logits verify takes this path; the same on
    every rank of an attention-TP group."""
    if not envs.SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING.get():
        return False
    from sglang.kernels.ops.sampling.verify_topp_chain import MAX_ROWS, MAX_VOCAB

    ok = (
        chain
        and simulate_token_mode_ok
        and not need_top_k
        and not need_min_p
        and not has_seed
        and threshold_single == 1.0
        and threshold_acc == 1.0
        and logits.is_cuda
        and logits.dim() == 2
        and logits.dtype == torch.float32
        and logits.stride(-1) == 1
        and 0 < logits.shape[-1] <= MAX_VOCAB
        and 0 < logits.shape[0] <= MAX_ROWS
        and temperatures.dim() == 2
        and temperatures.dtype == torch.float32
    )
    if not ok:
        _log_once(
            "skip",
            "Chain top-p verify sampling: a batch took the reference path "
            "(chain=%s top_k=%s min_p=%s seed=%s thresholds=%s/%s logits=%s %s).",
            chain,
            need_top_k,
            need_min_p,
            has_seed,
            threshold_single,
            threshold_acc,
            tuple(logits.shape),
            logits.dtype,
        )
    return ok


def chain_topp_sample(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    num_draft: int,
    want_argmax: bool,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """(tokens [rows], argmax [rows] or None) int32, or None when the persistent
    state does not exist yet under graph capture (the caller then takes the
    reference path; every rank decides alike)."""
    from sglang.kernels.ops.sampling.verify_topp_chain import (
        state_for,
        verify_topp_chain_sample,
    )

    state = state_for(logits.device)
    if state is None:
        return None
    _log_once(
        "on",
        "Chain top-p verify sampling: on (%d verify rows, top_p %s); samples are "
        "drawn alike on every attention-TP rank, not broadcast.",
        logits.shape[0],
        "per request" if top_ps is not None else "1",
    )
    tokens, argmax = verify_topp_chain_sample(
        logits,
        temperatures,
        top_ps,
        num_draft,
        _key(),
        want_argmax=want_argmax,
        state=state,
    )
    return tokens, argmax


def chain_topp_record(device: torch.device) -> Optional[dict]:
    """The device state's counters (host sync): kernel calls, rows that needed more
    than one round, rows that hit the round cap and took the argmax; None before the
    first call."""
    from sglang.kernels.ops.sampling.verify_topp_chain import (
        MAX_ROUNDS,
        existing_state,
    )

    state = existing_state(device)
    if state is None:
        return None
    step, _, multi, capped = (int(x) for x in state.tolist())
    return {
        "kernel_calls": step,
        "multi_round_rows": multi,
        "capped_rows": capped,
        "round_cap": MAX_ROUNDS,
    }
