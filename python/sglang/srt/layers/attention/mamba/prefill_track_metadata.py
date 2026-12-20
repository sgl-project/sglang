"""Host-side row selection for prefill state snapshots.

Slot IDs deliberately stay on the device: unified pools translate virtual IDs
before these row indices gather physical source and destination slots.
"""

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.ops.mamba.sconv_tracking import exact_track_seqlen
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.prefill_checkpoint import (
        PrefillCheckpoint,
        PrefillCheckpoints,
    )


class PrefillSnapshots(msgspec.Struct, frozen=True):
    """State boundaries available from one model's prefill kernel."""

    chunk_size: int

    @classmethod
    def for_model(cls, model_config) -> "PrefillSnapshots":
        return cls(getattr(model_config.hf_text_config, "mamba_chunk_size", 64))

    def last_complete(self, prefix: int, end: int) -> int:
        return prefix + (end - prefix) // self.chunk_size * self.chunk_size

    def encode_track_seqlen(self, row: "PrefillCheckpoint", req: "Req") -> int:
        """Encode a cache depth for both host and device row selection."""
        if row.depth is None:
            return -1
        if row.origin == "streaming":
            return exact_track_seqlen(row.depth)
        if row.origin == "extend" and row.depth == self.last_complete(
            req.prefix_len, req.extend_end
        ):
            # An aligned end selects the final state. A partial last chunk
            # selects the snapshot immediately before it.
            return req.extend_end
        # An aligned interior selector would pick the final state. Point
        # into the next chunk to recover the intermediate snapshot instead.
        return row.depth + 1


class PrefillTrackMetadata(msgspec.Struct, frozen=True):
    mask_cpu: list[bool]
    seqlens_cpu: list[int]
    mask: torch.Tensor
    seqlens: torch.Tensor


def build_prefill_track_metadata(
    checkpoints: "PrefillCheckpoints", reqs: list["Req"], device: torch.device
) -> PrefillTrackMetadata:
    mask = [row.depth is not None for row in checkpoints.rows]
    lengths = [
        checkpoints.snapshots.encode_track_seqlen(row, req)
        for row, req in zip(checkpoints.rows, reqs, strict=True)
    ]
    return PrefillTrackMetadata(
        mask,
        lengths,
        async_h2d(mask, dtype=torch.bool, device=device),
        async_h2d(lengths, dtype=torch.int64, device=device),
    )


@dataclass
class PrefillTrackPlan:
    tracked_rows: list[int]
    final_rows: list[int]
    unaligned_rows: list[int]
    h_rows: list[int]
    h_src: list[int]
    recompute_rows: list[int]
    recompute_end_locs: list[int]
    chunk_indices: list[int]


def build_prefill_track_plan(
    mask: list[bool],
    track_lens: list[int],
    extend_lens: list[int],
    prefix_lens: list[int],
    chunk_size: int,
    *,
    mamba2: bool,
) -> PrefillTrackPlan:
    """Use the backend's actual chunk size, including Mamba2's flat grid."""
    assert len(mask) == len(track_lens) == len(extend_lens) == len(prefix_lens)
    starts = list(accumulate(extend_lens, initial=0))
    h_offsets = list(
        accumulate(((n + chunk_size - 1) // chunk_size for n in extend_lens), initial=0)
    )
    plan = PrefillTrackPlan([], [], [], [], [], [], [], [-1] * len(mask))
    for row, track in enumerate(mask):
        if not track:
            continue
        plan.tracked_rows.append(row)
        length = track_lens[row] - prefix_lens[row]
        if length % chunk_size == 0:
            plan.final_rows.append(row)
            continue
        chunk = length // chunk_size
        plan.unaligned_rows.append(row)
        plan.chunk_indices[row] = chunk
        end = starts[row] + chunk * chunk_size
        if mamba2 and end % chunk_size:
            plan.recompute_rows.append(row)
            plan.recompute_end_locs.append(end)
        else:
            plan.h_rows.append(row)
            plan.h_src.append(end // chunk_size if mamba2 else h_offsets[row] + chunk)
    return plan
