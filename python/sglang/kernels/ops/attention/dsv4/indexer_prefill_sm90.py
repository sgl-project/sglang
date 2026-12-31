"""DeepSeek-V4.1 prefill index layers on SM90 (``deepseek_v4/indexer_prefill_sm90.cuh``).

sm_90a only; 32 index heads of dim 128, top-512, candidate blocks 2048 x 8, 64-slot
FP4 index-K pages of 68-byte slots; ratio 2 for FULL, 1 for SOURCE / CONSUME. Every
request's new rows are consecutive and end at its newest token. A request of more
than ``MAX_ROWS`` new rows runs as segments; a call runs in batches (``split``).

The source keeps its widened keys (132 bytes per position) and candidate lists in the
scratch for its consumers. Results differ from the generic top-k paths: FULL's fp16
scan re-scores the entries around the cut in fp32 under a statistical bound, so entries
within a band of the fp32 rounding step around the cut may go either way.
"""

from __future__ import annotations

import enum
import functools
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

INDEX_TOPK, INDEX_HEADS, INDEX_HEAD_DIM = 512, 32, 128
CANDIDATE_BLOCKS, CANDIDATE_BLOCK_SIZE = 2048, 8
INDEX_K_PAGE_SIZE, INDEX_K_SLOT_BYTES = 64, 68
MAX_ROWS, MAX_REQUESTS = 4096, 16  # of a batch
MAX_CONTEXT = 1 << 20  # the longest context the kernels are tested on
# Source: rows x blocks of a batch, 512 MiB of fp32 block maxima.
MAX_BLOCK_SCORES = 1 << 27
BATCH_TILES = 1 << 15  # 64-key tiles of a batch
_PLAN_BYTES = 4096  # holds sizeof(Plan) of the .cuh
_NS = "sglang::dsv41_indexer_prefill_sm90"


class Mode(enum.Enum):
    """Kernel modes of the .cuh, by name."""

    FULL = "full"  # full top-k of a ratio-2 layer
    SOURCE = "source"  # top-k and candidate blocks of the candidate source
    CONSUME = "consume"  # top-k among the source's candidate blocks


@cache_once
def _module() -> Module:
    return load_jit(
        "dsv41_indexer_prefill_sm90",
        cuda_files=["deepseek_v4/indexer_prefill_sm90.cuh"],
        cuda_wrappers=[
            ("plan", f"{_NS}::plan"),
            *((m.value, f"{_NS}::run<{_NS}::{m.name}>") for m in Mode),
        ],
        cuda_arch_policy="specific",
    )


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def prepare() -> None:
    _module()


class Batch(msgspec.Struct, frozen=True):
    """Consecutive requests of a call."""

    plan: torch.Tensor  # [_PLAN_BYTES] uint8 CPU, the plan of the .cuh
    row: int  # first row of the batch in the call
    rows: int
    late: int  # byte offset in the scratch of what the source keeps for its consumers


class Plan(msgspec.Struct, frozen=True):
    batches: List[Batch]
    rows: int
    sms: int
    scratch: int  # bytes of the call's scratch; a source and its consumers share one


def segments(
    rows: Sequence[int], contexts: Sequence[int]
) -> List[Tuple[int, int, int]]:
    """(request, rows, context) of each segment; a context ends at the segment's newest row."""
    out = []
    for i, (r, n) in enumerate(zip(rows, contexts)):
        parts, end = max(1, -(-r // MAX_ROWS)), n - r
        for j in range(parts):
            k = r // parts + (j < r % parts)
            end += k
            out.append((i, k, end))
    return out


def split(rows: Sequence[int], contexts: Sequence[int]) -> List[List[int]]:
    """Requests of each batch; requests without new rows take no part."""
    out, tiles, total = [], 0, 0
    for i, (r, n) in enumerate(zip(rows, contexts)):
        if r == 0:
            continue
        t = -(-n // INDEX_K_PAGE_SIZE)
        if (
            not out
            or tiles + t > BATCH_TILES
            or total + r > MAX_ROWS
            or len(out[-1]) == MAX_REQUESTS
        ):
            out.append([])
            tiles = total = 0
        out[-1].append(i)
        tiles += t
        total += r
    return out


def plan(
    *,
    rows: Sequence[int],
    contexts: Sequence[int],
    ratio: int,
    late: bool,
    device: torch.device,
) -> Optional[Plan]:
    """``rows``: new rows of each request, ``contexts``: its tokens with the cached
    ones; ``late``: a SOURCE call and its consumers. None: the block maxima of a source
    batch (many rows of long contexts, as for prompt logprobs) pass MAX_BLOCK_SCORES."""
    module, sms = _module(), _sm_count(device.index)
    starts = [0]
    for c in contexts:
        starts.append(starts[-1] + c // ratio)
    # A segment starts its slots where its request does.
    segs = segments(rows, contexts)
    starts = [starts[i] for i, _, _ in segs]
    rows = [r for _, r, _ in segs]
    contexts = [c for _, _, c in segs]
    todo, row = [], 0
    for ids in split(rows, [c // ratio for c in contexts]):
        buf = torch.empty(_PLAN_BYTES, dtype=torch.uint8)
        args = torch.tensor(
            [[x[i] for i in ids] for x in (rows, contexts, starts)], dtype=torch.int32
        )
        sizes = torch.empty(3, dtype=torch.int64)
        rc = module.plan(sms, args[0], args[1], args[2], ratio, late, buf, sizes)
        if rc != 0:
            raise RuntimeError(
                f"rows {args[0].tolist()} of contexts {args[1].tolist()} "
                f"cannot be planned ({rc})"
            )
        tmp, keep, block_scores = sizes.tolist()
        if late and block_scores > MAX_BLOCK_SCORES:
            return None
        n = sum(rows[i] for i in ids)
        todo.append((buf, row, n, tmp, keep))
        row += n
    at = max(t[3] for t in todo)
    batches = []
    for buf, start, n, _, keep in todo:
        batches.append(Batch(plan=buf, row=start, rows=n, late=at))
        at += keep
    return Plan(batches=batches, rows=row, sms=sms, scratch=at)


def run(
    mode: Mode,
    p: Plan,
    *,
    scratch: torch.Tensor,
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    k_slots: torch.Tensor,
    out_raw: torch.Tensor,
    out_slot: Optional[torch.Tensor],
) -> None:
    """q_fp4 int8 [R, 32, 64], q_sf int32 [R, 32], weights fp32 [R, 32], positions int64 [R],
    table uint8 [pages, 64 * 68], k_slots int64 (all requests), out_* int32 [R, 512].
    A consumer gets the plan and the scratch of its source, untouched in between."""
    fn = _module()[mode.value]
    # One batch: the consumers reuse the keys the source widened.
    widen = mode != Mode.CONSUME or len(p.batches) > 1
    per_row = (q_fp4, q_sf, weights, positions, out_raw, out_slot)
    for b in p.batches:
        # Slicing costs host time; most calls are one batch.
        q, sf, w, pos, raw, slot = (
            per_row
            if len(p.batches) == 1
            else (None if t is None else t[b.row : b.row + b.rows] for t in per_row)
        )
        fn(widen, p.sms, b.plan, q, sf, w, pos, table, k_slots, scratch,
           scratch[b.late :], raw, slot)  # fmt: skip
