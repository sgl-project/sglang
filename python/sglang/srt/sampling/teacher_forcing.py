"""Decode-time teacher forcing and per-step logprob token IDs for accuracy verification.

Gated behind ``--enable-teacher-forced-decode`` so production serving cannot
activate teacher forcing from request payloads alone.

Requests may pass via ``sampling_params.custom_params``:
  - ``"teacher_force_token_ids"``: ``list[int]`` — replaces the sampled next
    token ID at decode step ``t`` in ``Sampler.forward`` before output logprob
    collection, TP token sync, and penalty/watermark commits.
  - ``"per_step_token_ids_logprob"``: ``list[list[int]]`` — supplies the exact
    per-step token IDs to score in a single decode pass (e.g., top-N reference
    support for coarsened KL evaluation).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import torch

from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch

TEACHER_FORCE_TOKEN_IDS_KEY: str = "teacher_force_token_ids"
PER_STEP_TOKEN_IDS_LOGPROB_KEY: str = "per_step_token_ids_logprob"


def _validate_token_id_list(
    raw: Any, name: str, vocab_size: Optional[int]
) -> Tuple[Optional[List[int]], Optional[str]]:
    if not isinstance(raw, list) or len(raw) == 0:
        return None, f"{name} must be a non-empty list of token IDs"
    if not all(type(v) is int for v in raw):
        return None, f"{name} must contain only int token IDs"
    if any(v < 0 or (vocab_size is not None and v >= vocab_size) for v in raw):
        return None, f"{name} contains token ID out of vocab range [0, {vocab_size})"
    return list(raw), None


def _is_enabled() -> bool:
    # Intake validation and batch preparation both gate on this one read.
    return get_exec().features.enable_teacher_forced_decode


def validate_teacher_forcing_params(
    req: Req,
    vocab_size: Optional[int] = None,
    spec_enabled: bool = False,
) -> Optional[str]:
    """Validate and attach teacher-forcing fields on ``req`` at scheduler intake.

    Returns an error string if the request should be aborted with HTTP 400, or
    ``None`` when valid (or when no teacher-forcing keys are present).
    """
    custom_params = req.sampling_params.custom_params
    if not isinstance(custom_params, dict):
        return None
    has_tf = TEACHER_FORCE_TOKEN_IDS_KEY in custom_params
    has_lp = PER_STEP_TOKEN_IDS_LOGPROB_KEY in custom_params
    if not has_tf and not has_lp:
        return None
    if not _is_enabled():
        return (
            "teacher_force_token_ids / per_step_token_ids_logprob require "
            "--enable-teacher-forced-decode"
        )
    if spec_enabled:
        return (
            "teacher_force_token_ids / per_step_token_ids_logprob are not "
            "supported with speculative decoding"
        )

    tf_seq: Optional[List[int]] = None
    if has_tf:
        tf_seq, err = _validate_token_id_list(
            custom_params[TEACHER_FORCE_TOKEN_IDS_KEY],
            name=TEACHER_FORCE_TOKEN_IDS_KEY,
            vocab_size=vocab_size,
        )
        if err is not None:
            return err

    lp_seq: Optional[List[List[int]]] = None
    if has_lp:
        if not req.return_logprob:
            return "per_step_token_ids_logprob requires return_logprob=True"
        if req.logprob.token_ids_logprob_rows is not None:
            return (
                "per_step_token_ids_logprob cannot be combined with "
                "token_ids_logprob_rows"
            )
        if 0 <= req.logprob_start_len < len(req.origin_input_ids):
            return (
                "per_step_token_ids_logprob cannot be combined with prompt "
                "input logprobs (omit logprob_start_len)"
            )
        raw_lp = custom_params[PER_STEP_TOKEN_IDS_LOGPROB_KEY]
        if not isinstance(raw_lp, list) or len(raw_lp) == 0:
            return (
                f"{PER_STEP_TOKEN_IDS_LOGPROB_KEY} must be a non-empty list "
                "of token ID lists"
            )
        lp_seq = []
        for step_idx, row_raw in enumerate(raw_lp):
            row_ids, err = _validate_token_id_list(
                row_raw,
                name=f"{PER_STEP_TOKEN_IDS_LOGPROB_KEY}[{step_idx}]",
                vocab_size=vocab_size,
            )
            if err is not None:
                return err
            assert row_ids is not None
            lp_seq.append(row_ids)

    req.teacher_force_token_ids = tf_seq
    req.per_step_token_ids_logprob = lp_seq
    req.teacher_forcing_step = 0
    return None


def prepare_teacher_forcing_batch(
    batch: ScheduleBatch,
) -> Optional[List[Optional[int]]]:
    """Advance per-request step counters, update ``batch.token_ids_logprobs``,
    and return per-row forced next token IDs for ``batch`` (or ``None`` if no
    request in ``batch`` has an active forced token, or the feature is off).
    """
    if not _is_enabled():
        return None
    fwd_mode = batch.forward_mode
    is_extend = fwd_mode.is_extend()
    is_mixed = fwd_mode.is_mixed()
    # Mirror forward_batch_info.py: under overlap scheduler, decode rows in
    # MIXED or DP-attention convert_decode_to_extend batches have extend_end =
    # len(full_untruncated_fill_ids) + 1 so req.extend_is_final is False even
    # though they emit a token; exempt batch.decoding_reqs.
    decoding_req_ids = (
        {id(req) for req in (getattr(batch, "decoding_reqs", None) or ())}
        if is_extend
        else set()
    )
    token_ids_logprobs = batch.token_ids_logprobs
    forced_ids: Optional[List[Optional[int]]] = None

    for row, req in enumerate(batch.reqs):
        tf_seq = req.teacher_force_token_ids
        lp_seq = req.per_step_token_ids_logprob
        if tf_seq is None and lp_seq is None:
            continue
        is_decoding_row = id(req) in decoding_req_ids
        if is_extend and not is_decoding_row and not req.extend_is_final:
            # Intermediate chunked-prefill step does not emit a decode token.
            continue
        if is_extend and not is_mixed and not is_decoding_row and req.output_ids:
            # Pure-extend retraction re-prefill: resync to completed output length.
            step = len(req.output_ids)
        else:
            step = req.teacher_forcing_step
        req.teacher_forcing_step = step + 1

        if tf_seq is not None and step < len(tf_seq):
            if forced_ids is None:
                forced_ids = [None] * len(batch.reqs)
            forced_ids[row] = tf_seq[step]

        if (
            lp_seq is not None
            and token_ids_logprobs is not None
            and row < len(token_ids_logprobs)
        ):
            if step < len(lp_seq):
                token_ids_logprobs[row] = lp_seq[step]
            else:
                token_ids_logprobs[row] = req.logprob.token_ids_logprob

    return forced_ids


def apply_teacher_forcing(
    next_token_ids: torch.Tensor,
    forced_token_ids: Optional[List[Optional[int]]],
) -> torch.Tensor:
    """Return ``next_token_ids`` with teacher-forced rows overwritten."""
    if not forced_token_ids:
        return next_token_ids
    num_rows = next_token_ids.shape[0]
    indices: List[int] = []
    values: List[int] = []
    for row, forced_tid in enumerate(forced_token_ids):
        if row >= num_rows:
            break
        if forced_tid is not None:
            indices.append(row)
            values.append(forced_tid)
    if not indices:
        return next_token_ids
    overridden = next_token_ids.clone()
    idx_tensor = torch.tensor(indices, device=next_token_ids.device, dtype=torch.long)
    val_tensor = torch.tensor(
        values, device=next_token_ids.device, dtype=next_token_ids.dtype
    )
    overridden.index_copy_(0, idx_tensor, val_tensor)
    return overridden
