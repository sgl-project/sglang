# SPDX-License-Identifier: Apache-2.0
"""H98: the NextN draft step boundary in one kernel (sglang/kernels/ops/speculative/draft_hop.py).

SGLANG_OPT_NEXTN_DRAFT_HOP=1 (default off): on an EAGLE topk=1 draft-decode chain with the top-1 sink
(SGLANG_SPEC_DRAFT_TOPK1_SINK) and the argmax exchange, draft step i (every step but the chain's last) stops after its
LM-head GEMV: the logits processor parks the bf16 vocab shard and the step's DraftTopk1Sink here and marks the sink
filled. Step i+1's NextN forward then runs the hop kernel first: top-1 exchange + finalize + sink writes, embedding
gather, eh_norm, row-parallel eh_proj (this rank's K slice) and its one-shot all-reduce, giving the eh_proj output in
place of the served partials / all-reduce / finalize / embed+eh_norm / replicated eh_proj chain.
SGLANG_OPT_NEXTN_DRAFT_HOP_FRONT=1 (default 1 under HOP): the first draft decode step and the draft extend (SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND, default 1) run the same kernel
in front-only mode (token ids given).
Numerics: token, sink writes and the eh_proj input are bit-identical; eh_proj's fp32 dot products are summed in another
order (rank partials) and rounded once to bf16: accumulation order only.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.presets.glm53_flash import C1, TP8_C1, TP16_C1

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_NEXTN_DRAFT_HOP", "0") == "1"
FRONT = ENABLED and os.environ.get("SGLANG_OPT_NEXTN_DRAFT_HOP_FRONT", "1") == "1"
# the draft extend's front-only hop (rows = draft tokens per request); SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND=0 keeps it served
EXTEND = FRONT and os.environ.get("SGLANG_OPT_NEXTN_DRAFT_HOP_EXTEND", "1") == "1"
MAX_ROWS = 12

_STATE = {}
_PENDING = [None]
_LOGGED = set()


def _log_once(key, msg, *args):
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("H98 hop: " + msg, *args)


def _kernels():
    from sglang.kernels.ops.speculative import draft_hop

    return draft_hop


def _push_plane(group):
    """The CA-v2 push plane of ``group`` (as H82's topk1_fused), or None."""
    from sglang.kernels.ops.speculative.draft_hop import PushPlane

    try:
        ca = getattr(group, "ca_comm", None)
        lease = getattr(ca, "_lease", None) if ca is not None and not getattr(ca, "disabled", True) else None
        if lease is None or not 2 <= group.world_size <= 16:
            return None
        slots = lease.data.push_slots
        return PushPlane([t.data_ptr() for t in slots], lease.control.epoch, slots[0].shape[-1], lease.rank,
                         lease.world_size)
    except Exception as e:  # noqa: BLE001
        _log_once("plane", "no push plane (%s); off", e)
        return None


def _is_tp4_eh_shard(eh, group) -> bool:
    """Only accept the contiguous K partition installed by Mega for this rank."""
    w = getattr(eh, "weight", None)
    if group.world_size != 4 or w is None or tuple(w.shape) != (4096, 2048):
        return False
    rank = group.rank_in_group
    return (
        0 <= rank < 4
        and getattr(eh, "world_size", None) == 4
        and getattr(eh, "rank", None) == rank
        and getattr(eh, "width", None) == 2048
        and getattr(eh, "col_start", None) == rank * 2048
        and getattr(eh, "col_end", None) == (rank + 1) * 2048
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
    )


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
        tp4_shard = _is_tp4_eh_shard(eh, group)
        tp16 = TP16_C1 and group.world_size == 16 and os.getenv("SGLANG_OPT_NEXTN_EH_TABLE16") == "1"
        if (
            (group.world_size in (4, 8) or (tp16 and int(model.vocab_size) == 154880))
            and w is not None
            and w.dtype == torch.bfloat16
            and (tp4_shard or tuple(w.shape) == (4096, 8192))
            and getattr(eh, "bias", None) is None
            and getattr(emb, "tp_size", None) == 1
            and emb.weight.dtype == torch.bfloat16
            and getattr(model, "rot_weight", None) is None
        ):
            plane = _push_plane(group)
            if plane is not None:
                if tp16:
                    from sglang.kernels.ops.speculative.h98_table16 import HopState16

                    k = _kernels()
                    st = HopState16(
                        k.SOURCE, w.detach(), emb.weight, model.enorm.weight,
                        model.enorm.variance_epsilon, int(model.vocab_size),
                        group.rank_in_group, k._H143_HOP_TRIG, plane,
                    )
                    _log_once("table16", "using TP16 projected embedding table for one-row draft decode")
                else:
                    st = _kernels().HopState(
                        w.detach(), plane, group.rank_in_group, group.world_size, tp4_shard=tp4_shard
                    )
                    st.vocab = int(model.vocab_size)
                if TP8_C1 and group.world_size == 8 and os.getenv("SGLANG_OPT_NEXTN_EH_TABLE8") == "1":
                    st.prepare_table8(
                        w.detach(), emb.weight, model.enorm.weight,
                        model.enorm.variance_epsilon, st.vocab,
                    )
                    _log_once("table8", "using TP8 projected embedding table for one-row draft decode")
                if C1 and tp4_shard and os.getenv("SGLANG_OPT_NEXTN_EH_TABLE") == "1":
                    st.prepare_table(
                        eh.h98_full_weight, emb.weight, model.enorm.weight,
                        model.enorm.variance_epsilon, st.vocab,
                    )
                    del eh.h98_full_weight
                    _log_once("table", "using TP4 projected embedding table for one-row draft decode")
                _log_once(
                    "on", "in use (TP%d, K slice %d, slot %d B, front=%s, tp4_shard=%s)",
                    group.world_size, st.ks, plane.slot_bytes, FRONT, tp4_shard,
                )
        if st is None:
            _log_once("off", "not applicable (tp %s, eh %s, embed tp %s); off", group.world_size,
                      None if w is None else (w.dtype, tuple(w.shape)), getattr(emb, "tp_size", None))
    except Exception as e:  # noqa: BLE001
        # A rank-local fallback during table setup would enter a different
        # collective than its peers. Fail before capturing any graph.
        if (
            (C1 and os.getenv("SGLANG_OPT_NEXTN_EH_TABLE") == "1")
            or (TP8_C1 and os.getenv("SGLANG_OPT_NEXTN_EH_TABLE8") == "1")
            or (TP16_C1 and os.getenv("SGLANG_OPT_NEXTN_EH_TABLE16") == "1")
        ):
            raise
        logger.warning("H98 hop: setup failed (%s); off", e)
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


DEFERRED = object()  # the logits processor's marker: this step's top-1 went to the next step's hop


def try_park(logits: torch.Tensor) -> bool:
    """In the logits processor's draft-argmax path, after the LM-head GEMV: park the bf16 shard and this step's sink
    for the next step's hop (every draft-decode step but the chain's last); True when parked (sink marked filled)."""
    if not ENABLED:
        return False
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_forward, get_spec

    # The next step must see this sink's writes in place. EagerRunner.load_batch
    # otherwise stages the old position before take() advances it. With async
    # assertions the worker reads topk_index even before launching the next step.
    if envs.SGLANG_ENABLE_ASYNC_ASSERT.get() or not (
        envs.SGLANG_EAGER_INPUT_NO_COPY.get()
        or (
            envs.SGLANG_SPEC_DRAFT_INPUT_NO_COPY.get()
            and torch.cuda.is_current_stream_capturing()
        )
    ):
        return False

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
        or (st.world == 16 and (
            rows != 1 or logits.shape[1] != 9680 or logits.data_ptr() % 16
        ))
        or not _fits(st, rows, int(logits.shape[1]))
    ):
        return False
    _PENDING[0] = (logits, sink, rows)
    sink.filled = True
    _log_once("defer", "draft step top-1 deferred into the next step's hop (rows %d)", rows)
    return True


def _flush(pending) -> None:
    """Served finalize of a parked step (the next forward did not take it)."""
    from sglang.kernels.ops.speculative.topk1 import (
        draft_topk1_shard_partials,
        draft_topk1_shard_partials_width,
        draft_topk1_postprocess_from_partials,
    )
    from sglang.srt.runtime_context import get_parallel

    logits, sink, rows = pending
    group = get_parallel().tp_group
    lw = logits.shape[1]
    part = torch.empty((rows, draft_topk1_shard_partials_width(local_width=lw, tp_size=group.world_size)),
                       dtype=torch.float32, device=logits.device)
    st = _model_state()
    draft_topk1_shard_partials(logits, tp_rank=group.rank_in_group, tp_size=group.world_size,
                               vocab_size=st.vocab, out=part)
    red = group.all_reduce(part)
    tp_, ti_ = draft_topk1_postprocess_from_partials(red, sink.positions, sink.draft_tokens, sink.column)
    sink.topk_p.copy_(tp_)
    sink.topk_index.copy_(ti_)


def flush_pending() -> None:
    p = _PENDING[0]
    if p is not None:
        _PENDING[0] = None
        _log_once("flush", "a parked step was flushed through the served finalize")
        _flush(p)


def take(model, input_ids: Optional[torch.Tensor], forward_batch) -> Optional[torch.Tensor]:
    """At the top of the NextN forward: the eh_proj output from the hop kernel, or None (the served front)."""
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
            st, emb=model.embed_tokens.weight, prev_hidden=prev, enorm_w=model.enorm.weight,
            hnorm_w=model.hnorm.weight, eps=model.enorm.variance_epsilon, logits=logits,
            vocab_size=int(model.vocab_size), topk_p=sink.topk_p, topk_index=sink.topk_index,
            positions=sink.positions, draft_tokens=sink.draft_tokens, draft_token_column=sink.column,
            h143_trig=True)
        return out
    if not FRONT or not ok or not 0 < rows <= MAX_ROWS:
        return None
    if st.world == 16 and (rows != 1 or not mode.is_decode()):
        return None
    if not (mode.is_decode() or (EXTEND and mode.is_draft_extend_v2())):
        return None
    if input_ids.dim() != 1 or input_ids.shape[0] != rows:
        return None
    ids = input_ids if input_ids.dtype == torch.long and input_ids.is_contiguous() else input_ids.long().contiguous()
    _log_once("front%s" % mode, "front-only hop in use (%s, rows %d)", mode, rows)
    return _kernels().draft_hop(
        st, emb=model.embed_tokens.weight, prev_hidden=prev, enorm_w=model.enorm.weight,
        hnorm_w=model.hnorm.weight, eps=model.enorm.variance_epsilon, ids=ids, h143_trig=mode.is_decode())
