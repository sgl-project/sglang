# SPDX-License-Identifier: Apache-2.0
"""The NextN draft step boundary in one kernel (``sglang.kernels.ops.speculative.draft_hop``).

SGLANG_OPT_NEXTN_DRAFT_HOP=1 (default off): on an EAGLE topk=1 draft-decode chain with the top-1 sink
(SGLANG_SPEC_DRAFT_TOPK1_SINK) and the argmax exchange, draft step i (every step but the chain's last) stops after its
LM-head GEMV: the logits processor parks the bf16 vocab shard and the step's DraftTopk1Sink here and marks the sink
filled. Step i+1's NextN forward then runs the hop kernel first: top-1 exchange + finalize + sink writes, embedding
gather, eh_norm, row-parallel eh_proj (this rank's K slice) and its one-shot all-reduce, giving the eh_proj output in
place of the stock partials / all-reduce / finalize / embed+eh_norm / replicated eh_proj chain.
SGLANG_OPT_NEXTN_DRAFT_HOP_FRONT (default on under the hop): the first draft decode step runs the same kernel in
front-only mode (token ids given); SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND (default off) also runs it for the draft extend.
Numerics: token, sink writes and the eh_proj input are bit-identical; eh_proj's fp32 dot products are summed in another
order (rank partials) and rounded once to bf16: accumulation order only.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_OPT_NEXTN_DRAFT_HOP.get()
FRONT = ENABLED and envs.SGLANG_OPT_NEXTN_DRAFT_HOP_FRONT.get()
# The draft extend's front-only hop (rows = draft tokens per request).
EXTEND = FRONT and envs.SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND.get()
# Release the next launch early in draft decode, so the NextN draft attention front stages its weights under the hop.
EARLY_TRIGGER = (
    ENABLED
    and envs.SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT.get()
    and envs.SGLANG_OPT_NEXTN_DRAFT_HOP_EARLY_TRIGGER.get()
)
MAX_ROWS = 12

_STATE = {}
_PENDING = [None]
_LOGGED = set()


def _log_once(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("NextN draft hop: " + msg, *args)


def _kernels():
    from sglang.kernels.ops.speculative import draft_hop

    return draft_hop


def _push_plane(group):
    """The CA-v2 push plane of ``group``, or None."""
    from sglang.kernels.ops.speculative.draft_hop import PushPlane

    try:
        ca = getattr(group, "ca_comm", None)
        lease = (
            getattr(ca, "_lease", None)
            if ca is not None and not getattr(ca, "disabled", True)
            else None
        )
        if lease is None or not 2 <= group.world_size <= 16:
            return None
        slots = lease.data.push_slots
        return PushPlane(
            [t.data_ptr() for t in slots],
            lease.control.epoch,
            slots[0].shape[-1],
            lease.rank,
            lease.world_size,
        )
    except Exception as e:  # noqa: BLE001
        _log_once("plane", "no push plane (%s); off", e)
        return None


def state_for(model) -> Optional[object]:
    """The HopState of a DeepseekModelNextN, built on first use outside graph capture; None when not applicable."""
    key = id(model)
    if key in _STATE:
        return _STATE[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    st = None
    try:
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().tp_group
        eh = getattr(model, "eh_proj", None)
        w = getattr(eh, "weight", None)
        emb = model.embed_tokens
        if (
            group.world_size in (4, 8)
            and w is not None
            and w.dtype == torch.bfloat16
            and tuple(w.shape) == (4096, 8192)
            and getattr(eh, "bias", None) is None
            and getattr(emb, "tp_size", None) == 1
            and emb.weight.dtype == torch.bfloat16
            and getattr(model, "rot_weight", None) is None
        ):
            plane = _push_plane(group)
            if plane is not None:
                st = _kernels().HopState(
                    w.data,
                    plane,
                    group.rank_in_group,
                    group.world_size,
                    early_trigger=EARLY_TRIGGER,
                )
                st.vocab = int(model.vocab_size)
                _log_once(
                    "on",
                    "in use (TP%d, K slice %d, slot %d B, front=%s)",
                    group.world_size,
                    st.ks,
                    plane.slot_bytes,
                    FRONT,
                )
        if st is None:
            _log_once(
                "off",
                "not applicable (tp %s, eh %s, embed tp %s); off",
                group.world_size,
                None if w is None else (w.dtype, tuple(w.shape)),
                getattr(emb, "tp_size", None),
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("NextN draft hop: setup failed (%s); off", e)
        st = None
    _STATE[key] = st
    return st


def _model_state():
    # the one NextN model whose state exists (a draft worker holds one)
    for st in _STATE.values():
        if st is not None:
            return st
    return None


def _fits(st, rows: int, lw: int) -> bool:
    k = _kernels()
    S = (lw + k.BLK - 1) // k.BLK
    return rows * S <= k.GRID and st.world * S * rows <= 1024


DEFERRED = (
    object()
)  # the logits processor's marker: this step's top-1 went to the next step's hop


def try_park(logits: torch.Tensor) -> bool:
    """In the logits processor's draft-argmax path, after the LM-head GEMV: park the bf16 shard and this step's sink
    for the next step's hop (every draft-decode step but the chain's last); True when parked (sink marked filled)."""
    if not ENABLED:
        return False
    from sglang.srt.runtime_context import get_forward, get_spec

    sink = get_forward().draft_topk1_sink
    if sink is None or sink.filled:
        return False
    rows = int(logits.shape[0])
    st = _model_state()
    if (
        st is None
        or sink.column >= int(get_spec().speculative_num_steps) - 1
        or not 0 < rows <= MAX_ROWS
        or _PENDING[0] is not None
        or logits.dtype != torch.bfloat16
        or logits.dim() != 2
        or logits.stride(1) != 1
        or sink.positions.shape[0] != rows
        or not _fits(st, rows, int(logits.shape[1]))
    ):
        return False
    _PENDING[0] = (logits, sink, rows)
    sink.filled = True
    _log_once(
        "defer", "draft step top-1 deferred into the next step's hop (rows %d)", rows
    )
    return True


def _flush(pending) -> None:
    """Stock finalize of a parked step (the next forward did not take it)."""
    from sglang.kernels.ops.speculative.topk1 import (
        draft_topk1_postprocess_from_partials,
        draft_topk1_shard_partials,
        draft_topk1_shard_partials_width,
    )
    from sglang.srt.runtime_context import get_parallel

    logits, sink, rows = pending
    group = get_parallel().tp_group
    lw = logits.shape[1]
    part = torch.empty(
        (
            rows,
            draft_topk1_shard_partials_width(local_width=lw, tp_size=group.world_size),
        ),
        dtype=torch.float32,
        device=logits.device,
    )
    st = _model_state()
    draft_topk1_shard_partials(
        logits,
        tp_rank=group.rank_in_group,
        tp_size=group.world_size,
        vocab_size=st.vocab,
        out=part,
    )
    red = group.all_reduce(part)
    tp_, ti_ = draft_topk1_postprocess_from_partials(
        red, sink.positions, sink.draft_tokens, sink.column
    )
    sink.topk_p.copy_(tp_)
    sink.topk_index.copy_(ti_)


def flush_pending() -> None:
    p = _PENDING[0]
    if p is not None:
        _PENDING[0] = None
        _log_once("flush", "a parked step was flushed through the stock finalize")
        _flush(p)


def take(
    model, input_ids: Optional[torch.Tensor], forward_batch
) -> Optional[torch.Tensor]:
    """At the top of the NextN forward: the eh_proj output from the hop kernel, or None (the stock front)."""
    if not ENABLED:
        return None
    pending = _PENDING[0]
    _PENDING[0] = None
    mode = forward_batch.forward_mode
    spec_info = forward_batch.spec_info
    prev = getattr(spec_info, "hidden_states", None) if spec_info is not None else None
    st = state_for(model)
    ok = (
        st is not None
        and prev is not None
        and prev.dtype == torch.bfloat16
        and prev.dim() == 2
        and prev.stride(1) == 1
        and forward_batch.mm_input_embeds is None
        and input_ids is not None
    )
    rows = int(prev.shape[0]) if prev is not None else 0
    if pending is not None:
        if not (ok and mode.is_decode() and rows == pending[2]):
            _flush(pending)
            return None
        logits, sink, _ = pending
        out = _kernels().draft_hop(
            st,
            emb=model.embed_tokens.weight,
            prev_hidden=prev,
            enorm_w=model.enorm.weight,
            hnorm_w=model.hnorm.weight,
            eps=model.enorm.variance_epsilon,
            logits=logits,
            vocab_size=int(model.vocab_size),
            topk_p=sink.topk_p,
            topk_index=sink.topk_index,
            positions=sink.positions,
            draft_tokens=sink.draft_tokens,
            draft_token_column=sink.column,
            early_trigger=EARLY_TRIGGER,
        )
        return out
    if not FRONT or not ok or not 0 < rows <= MAX_ROWS:
        return None
    if not (mode.is_decode() or (EXTEND and mode.is_draft_extend_v2())):
        return None
    if input_ids.dim() != 1 or input_ids.shape[0] != rows:
        return None
    ids = (
        input_ids
        if input_ids.dtype == torch.long and input_ids.is_contiguous()
        else input_ids.long().contiguous()
    )
    _log_once("front%s" % mode, "front-only hop in use (%s, rows %d)", mode, rows)
    return _kernels().draft_hop(
        st,
        emb=model.embed_tokens.weight,
        prev_hidden=prev,
        enorm_w=model.enorm.weight,
        hnorm_w=model.hnorm.weight,
        eps=model.enorm.variance_epsilon,
        ids=ids,
        early_trigger=EARLY_TRIGGER and mode.is_decode(),
    )
