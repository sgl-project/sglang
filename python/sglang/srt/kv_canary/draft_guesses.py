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
    if num_rows == 0:
        return input_ids
    mode = forward_batch.forward_mode
    if mode.is_draft_extend_v2():
        accepted = forward_batch.spec_info.num_accept_tokens
        if accepted is None:
            return torch.full_like(input_ids, UNKNOWN_TOKEN)
        # seq_lens counts the window's num_draft_tokens rows (draft extend).
        known = (
            forward_batch.seq_lens.to(torch.int64)
            - num_draft_tokens
            + accepted.to(torch.int64)
            + 1
        )
        known_per_row = known.repeat_interleave(num_rows // int(known.shape[0]))
    elif mode.is_extend():
        snapshot = forward_batch.req_all_ids_lens
        # A captured forward cannot read the host snapshot.
        if snapshot is None or torch.cuda.is_current_stream_capturing():
            return torch.full_like(input_ids, UNKNOWN_TOKEN)
        lens = forward_batch.extend_seq_lens.to(torch.int64)
        end = forward_batch.extend_prefix_lens.to(torch.int64) + lens
        snapshot = snapshot.to(device=input_ids.device, dtype=torch.int64)
        known = snapshot + (end >= snapshot).to(torch.int64)
        known_per_row = torch.repeat_interleave(known, lens, output_size=num_rows)
    else:
        return torch.full_like(input_ids, UNKNOWN_TOKEN)
    return input_ids.masked_fill(
        positions + token_offset >= known_per_row, UNKNOWN_TOKEN
    )
