"""Sampled EAGLE chain verify from one target sample per row
(SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING).

For a topk-1 chain with both acceptance thresholds at 1, the target-only walk
has the same joint law as drawing y ~ p' on every verify row and accepting
while y equals the next draft token. Row samples come from FlashInfer's
deterministic 8-CTA cluster kernel (``cluster_top_p_sampling_from_logits``) and
chain acceptance runs in the existing fused chain kernel, so no rank-0
broadcast is needed.
"""

from __future__ import annotations

import functools
import logging
from typing import Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

try:
    from flashinfer.sampling import cluster_top_p_sampling_from_logits
except ImportError:
    cluster_top_p_sampling_from_logits = None

logger = logging.getLogger(__name__)

_MAX_VOCAB = 8 * 1024 * 32
_MAX_ROWS = 65535
_STATE_SLOTS = 4

# Salt keeping Philox draws separate from torch's streams under the same seed.
_KEY_SALT = 0x5EED_70B0_C4A1_7380
_INT63_MASK = (1 << 63) - 1

# Per-device persistent step-counter state (never replaced: captured graphs hold it).
_STATES: Dict[int, torch.Tensor] = {}


class _Stream:
    seed: Optional[int] = None
    logged: set = set()


def _seed() -> int:
    if _Stream.seed is None:
        _Stream.seed = (torch.cuda.initial_seed() ^ _KEY_SALT) & _INT63_MASK
    return _Stream.seed


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _Stream.logged:
        _Stream.logged.add(key)
        logger.info(msg, *args)


@functools.cache
def _is_sm90_or_newer(device_index: int) -> bool:
    major, _ = torch.cuda.get_device_capability(device_index)
    return major >= 9


def _state_for(device: torch.device) -> Optional[torch.Tensor]:
    """Per-device persistent state, created on first use outside graph capture."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    state = _STATES.get(index)
    if state is not None:
        return state
    if torch.cuda.is_current_stream_capturing():
        return None
    state = torch.zeros((_STATE_SLOTS,), dtype=torch.int64, device=device)
    _STATES[index] = state
    return state


def chain_topp_applies(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    need_top_k: bool,
    need_min_p: bool,
    has_seed: bool,
    has_grammar: bool,
    chain: bool,
    threshold_single: float,
    threshold_acc: float,
    simulate_token_mode_ok: bool,
) -> bool:
    """Whether a sampled gathered-logits verify takes this path (same on every rank)."""
    if not envs.SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING.get():
        return False
    if cluster_top_p_sampling_from_logits is None:
        _log_once(
            "missing_flashinfer",
            "Chain top-p verify sampling requested, but installed flashinfer "
            "does not provide cluster_top_p_sampling_from_logits; falling back "
            "to the reference path.",
        )
        return False

    ok = (
        chain
        and simulate_token_mode_ok
        and not need_top_k
        and not need_min_p
        and not has_seed
        and not has_grammar
        and threshold_single == 1.0
        and threshold_acc == 1.0
        and logits.is_cuda
        and logits.dim() == 2
        and logits.dtype == torch.float32
        and logits.stride(-1) == 1
        and 0 < logits.shape[-1] <= _MAX_VOCAB
        and 0 < logits.shape[0] <= _MAX_ROWS
        and temperatures.dim() == 2
        and temperatures.shape[1] == 1
        and temperatures.dtype == torch.float32
        and temperatures.shape[0] > 0
        and logits.shape[0] % temperatures.shape[0] == 0
        and _is_sm90_or_newer(
            logits.device.index
            if logits.device.index is not None
            else torch.cuda.current_device()
        )
    )
    if not ok:
        _log_once(
            "skip",
            "Chain top-p verify sampling: a batch took the reference path "
            "(chain=%s top_k=%s min_p=%s seed=%s grammar=%s thresholds=%s/%s "
            "logits=%s %s).",
            chain,
            need_top_k,
            need_min_p,
            has_seed,
            has_grammar,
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
    """Return ``(tokens, argmax)`` int32, or ``None`` if unavailable or uninitialized in graph capture."""
    if cluster_top_p_sampling_from_logits is None:
        return None
    state = _state_for(logits.device)
    if state is None:
        return None
    _log_once(
        "on",
        "Chain top-p verify sampling: on (%d verify rows, top_p %s); samples are "
        "drawn alike on every TP rank, not broadcast.",
        logits.shape[0],
        "per request" if top_ps is not None else "1",
    )
    out = cluster_top_p_sampling_from_logits(
        logits,
        temperatures,
        top_ps,
        group_size=num_draft,
        seed=_seed(),
        state=state,
        return_argmax=want_argmax,
    )
    return out if want_argmax else (out, None)
