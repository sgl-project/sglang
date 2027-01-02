# SPDX-License-Identifier: Apache-2.0
"""Precomputed work list for the MSA-v1 Q8KV4 decode attention.

The Q8KV4 decode kernel runs one work item per (query row, KV head), 16 KV
tiles (TopK pages) each, one CTA per SM. With ``C`` SMs and ``N`` items the
package's planner picks one of two launches:

* ``N % C`` items left over after the whole waves, and they fit half the SMs:
  the persistent kernel on a host-built work list (``C`` CTAs, each walks its
  own list), with every leftover item cut across several CTAs and merged in
  the kernel (stream-K).
* otherwise: the direct grid, one logical CTA per item, handed out at run time
  by cluster launch control. Inside a decode layer that launch runs a fixed few
  microseconds longer than the same items take on the persistent kernel.

This module gives the second case the first one's launch: the same whole items
as a work list, dealt round-robin to the ``C`` CTAs. Nothing is cut, so nothing
is merged and the output is the direct grid's, byte for byte. Batches under one
wave of items keep the direct grid.

The list is installed on the package's plan object after ``plan()`` by a small
extension compiled against the package's own plan header (the package keeps
the plan opaque to Python). ``SGLANG_OPT_USE_MSA_DECODE_WORK_LIST`` turns it
on; any failure keeps the package's plan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

TILES_PER_ITEM = 16  # TopK pages of 128 tokens, one kernel tile each
# A merge slot of the kernel: 16 heads x 128 BF16 of partial output, then 16
# FP32 LSEs. A list of whole items claims slots it never writes.
SLOT_BYTES = 16 * 128 * 2 + 16 * 4
# The kernel reads a work list only on its split path: more than one split.
MIN_SPLITS = 2

_install_logged = False


@dataclass(frozen=True)
class WorkList:
    """Work list of the persistent kernel, in the package's plan format."""

    work_range: List[int]  # per CTA: (end << 32) | begin into the work arrays
    work_info: List[int]  # per work: (query << 32) | (head << 16) | request
    kv_begin: List[int]  # per work, kernel tiles
    kv_end: List[int]
    split_idx: List[int]  # per work: its segment's merge slot
    split_count: List[int]  # per work: segments of its item (1 = stored directly)
    num_items: int


def package_launch(num_items: int, num_ctas: int) -> str:
    """What the package's planner launches for ``num_items`` on ``num_ctas``
    CTAs: ``"direct"`` (one logical CTA per item) or ``"stream_k"`` (persistent
    kernel, leftover items cut across CTAs)."""
    leftover = num_items % num_ctas
    if leftover == 0 or num_ctas // leftover < 2:
        return "direct"
    return "stream_k"


def build_work_list(
    batch_size: int, query_length: int, num_kv_heads: int, num_ctas: int
) -> WorkList:
    """Every item whole, dealt round-robin to the CTAs."""
    if min(batch_size, query_length, num_kv_heads, num_ctas) <= 0:
        raise ValueError("work list dimensions must be positive")
    items_per_request = query_length * num_kv_heads
    num_items = batch_size * items_per_request
    work_range: List[int] = []
    work_info: List[int] = []
    for cta in range(num_ctas):
        begin = len(work_info)
        for item in range(cta, num_items, num_ctas):
            request, rest = divmod(item, items_per_request)
            query, head = divmod(rest, num_kv_heads)
            work_info.append((query << 32) | (head << 16) | request)
        work_range.append((len(work_info) << 32) | begin)
    return WorkList(
        work_range=work_range,
        work_info=work_info,
        kv_begin=[0] * num_items,
        kv_end=[TILES_PER_ITEM] * num_items,
        split_idx=[0] * num_items,
        split_count=[1] * num_items,
        num_items=num_items,
    )


def select_work_list(
    batch_size: int, query_length: int, num_kv_heads: int, num_ctas: int
) -> Optional[WorkList]:
    """The work list to install, or None to keep the package's plan: where it
    already runs the persistent kernel (its stream-K plans are faster than
    whole items), and under one wave of items, where the direct grid starts
    only the CTAs it needs."""
    num_items = batch_size * query_length * num_kv_heads
    if num_items < num_ctas or package_launch(num_items, num_ctas) != "direct":
        return None
    return build_work_list(batch_size, query_length, num_kv_heads, num_ctas)


@cache
def _plan_extension():
    """The extension that reads and replaces the work list of a package plan."""
    import tvm_ffi
    from inference.msa_v1.attention.decode import q8kv4

    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    include_dirs = (
        Path(q8kv4.__file__).parent / "csrc" / "api",
        Path(tvm_ffi.__file__).parent / "include",
    )
    return load_extension_with_recovery(
        name="sglang_msa_v1_work_list_plan",
        sources=[str(Path(__file__).with_name("msa_work_list_plan.cpp"))],
        extra_cflags=["-std=c++20", "-O2", *(f"-I{d}" for d in include_dirs)],
    )


def plan_work_list(backend_plan) -> dict:
    """The work list a package plan currently holds (host copies), for tests."""
    return _plan_extension().work_list(backend_plan)


def install(backend_plan, work_list: WorkList, *, device, gqa_group_size: int) -> None:
    """Replace the work list of a package plan with ``work_list``."""
    import torch

    slot_elements = gqa_group_size * (128 * 2 + 4) // 2
    if slot_elements * 2 != SLOT_BYTES:
        raise ValueError(
            "the kernel's work-list path is built for 16 heads per KV head"
        )

    def gpu(values, dtype):
        return torch.tensor(values, dtype=dtype, device=device)

    # The package's planner may still be writing the buffers this replaces.
    torch.cuda.synchronize(device)
    _plan_extension().install(
        backend_plan,
        gpu(work_list.work_range, torch.int64),
        gpu(work_list.work_info, torch.int64),
        gpu(work_list.kv_begin, torch.int32),
        gpu(work_list.kv_end, torch.int32),
        gpu(work_list.split_idx, torch.int32),
        gpu(work_list.split_count, torch.int32),
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.empty(MIN_SPLITS * slot_elements, dtype=torch.bfloat16, device=device),
        MIN_SPLITS,
        work_list.num_items,
    )


def maybe_install(
    wrapper,
    *,
    batch_size: int,
    query_length: int,
    num_kv_heads: int,
    gqa_group_size: int,
    device,
) -> bool:
    """Install the work list on a planned package wrapper where the package
    would launch the direct grid. Returns whether the plan was replaced."""
    import torch

    if gqa_group_size != 16:
        return False
    num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    work_list = select_work_list(batch_size, query_length, num_kv_heads, num_ctas)
    if work_list is None:
        return False
    install(
        wrapper._plan_state.backend_plan,
        work_list,
        device=device,
        gqa_group_size=gqa_group_size,
    )
    global _install_logged
    if not _install_logged:
        _install_logged = True
        logger.info(
            "MSA-v1 decode attention runs its direct-grid plans on a precomputed "
            "work list (first: %d requests, %d items on %d CTAs)",
            batch_size,
            work_list.num_items,
            num_ctas,
        )
    return True
