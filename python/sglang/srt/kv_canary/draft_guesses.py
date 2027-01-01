"""The rows a multi-layer EAGLE draft step writes from its own guesses.

Draft step k writes row p from the token at p + k + 1. Where that token is not
known yet, the row is written from the draft's guess. A row past the committed
length is written again by the next forward, but the last k committed rows of
each window are not (outside the boundary-KV fix's widened windows): their
guesses stay for good. Their labels record the token as unknown, so the token
check skips them, and only them; every other row's token is compared with the
request's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kv_canary.consts import UNKNOWN_TOKEN
from sglang.srt.kv_canary.plan_input import live_extend_token_count
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def label_tokens(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    forward_batch: ForwardBatch,
    token_offset: int,
    num_draft_tokens: int,
) -> torch.Tensor:
    """The token each new row's label records, for a draft step whose row p
    reads the token at p + ``token_offset``: the row's input token where that
    token is known once the forward is done, else UNKNOWN_TOKEN. Known are:
    - after a prefill extend, the request's tokens, and the target's sample if
      the extend reaches their end (a non-final chunk samples nothing real);
    - after a draft extend that follows a verify, the tokens before its
      window and the accepted ones, bonus included;
    - after any other forward, none of its new rows' tokens: a draft decode
      writes past the committed length, and its rows are written again."""
    num_rows = int(input_ids.shape[0])
    mode = forward_batch.forward_mode
    if mode.is_draft_extend_v2():
        spec_info = forward_batch.spec_info
        accepted = spec_info.num_accept_tokens if spec_info is not None else None
        if accepted is None or int(accepted.shape[0]) == 0:
            return torch.full_like(input_ids, UNKNOWN_TOKEN)
        # The physical window can include extra front tokens. Attention TP
        # alignment pads the tail of the entire batch, never the window.
        per_req = spec_info.num_tokens_per_req
        if per_req <= 0 or per_req < num_draft_tokens:
            raise ValueError(f"kv-canary: invalid num_tokens_per_req={per_req}")
        live_reqs = getattr(forward_batch, "_original_batch_size", None)
        if live_reqs is None:
            live_reqs = len(accepted)
        if not 0 <= live_reqs <= len(accepted) <= len(forward_batch.seq_lens):
            raise ValueError(f"kv-canary: invalid _original_batch_size={live_reqs}")
        live_rows = live_reqs * per_req
        if live_rows > num_rows:
            raise ValueError("kv-canary: draft token count exceeds input rows")
        # seq_lens counts the verify window's num_draft_tokens rows (even when
        # a widened window adds num_front_tokens rows below the boundary).
        # Mask non-positive accepted entries on device so CUDA-graph padded
        # lanes (num_accept_tokens == -1) stay UNKNOWN_TOKEN with no host sync.
        accepted_live = accepted[:live_reqs].to(torch.int64)
        known = (
            forward_batch.seq_lens[:live_reqs].to(torch.int64)
            - num_draft_tokens
            + accepted_live
            + 1
        )
        known_live = known.repeat_interleave(per_req)
        unknown_mask = (positions[:live_rows] + token_offset >= known_live) | (
            accepted_live <= 0
        ).repeat_interleave(per_req)
    elif mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
        snapshot = forward_batch.req_all_ids_lens
        # A captured forward cannot read the host snapshot.
        if snapshot is None or torch.cuda.is_current_stream_capturing():
            return torch.full_like(input_ids, UNKNOWN_TOKEN)
        n_reqs = int(snapshot.shape[0])
        # Use attention's pre-padding host count. Summing device lengths here
        # would synchronize every eager forward.
        live_rows = live_extend_token_count(forward_batch)
        if live_rows > num_rows:
            raise ValueError("kv-canary: live extend count exceeds input rows")
        if not n_reqs and live_rows:
            raise ValueError("kv-canary: live tokens with zero live requests")
        if not live_rows:
            return torch.full_like(input_ids, UNKNOWN_TOKEN)
        lens = forward_batch.extend_seq_lens[:n_reqs].to(torch.int64)
        if len(lens) != n_reqs or len(forward_batch.extend_prefix_lens) < n_reqs:
            raise ValueError("kv-canary: extend metadata shorter than live history")
        host_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if host_lens is not None and (
            len(host_lens) < n_reqs or sum(host_lens[:n_reqs]) != live_rows
        ):
            raise ValueError("kv-canary: inconsistent live extend token counts")
        prefix = forward_batch.extend_prefix_lens[:n_reqs].to(torch.int64)
        end = prefix + lens
        snapshot = snapshot.to(device=input_ids.device, dtype=torch.int64)
        known = snapshot + (end >= snapshot).to(torch.int64)
        known_live = torch.repeat_interleave(known, lens, output_size=live_rows)
        unknown_mask = positions[:live_rows] + token_offset >= known_live
    else:
        return torch.full_like(input_ids, UNKNOWN_TOKEN)
    live_labels = input_ids[:live_rows].masked_fill(unknown_mask, UNKNOWN_TOKEN)
    if live_rows == num_rows:
        return live_labels
    out = torch.full_like(input_ids, UNKNOWN_TOKEN)
    out[:live_rows] = live_labels
    return out
