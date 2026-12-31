from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.runtime_context import get_schedule
from sglang.srt.speculative.dspark_components.dspark_draft import make_next_draft_input

if TYPE_CHECKING:
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.speculative.spec_info import SpecInput


def build_dspark_disagg_draft_input(
    batch: ScheduleBatch,
    last_tokens_tensor: torch.Tensor,
    future_map: FutureMap,
) -> SpecInput:
    spec_info = make_next_draft_input(
        bonus_tokens=last_tokens_tensor,
        new_seq_lens=batch.seq_lens,
    )
    if get_schedule().launches_before_result:
        future_map.publish(batch.req_pool_indices, batch.seq_lens)
    future_map.stash(
        batch.req_pool_indices,
        RelayPayload.from_draft_input(spec_info),
        indices_cpu=batch.req_pool_indices_cpu,
    )
    return spec_info
