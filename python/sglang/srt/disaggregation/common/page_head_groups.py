"""Whole-page KV transfer into a decode with fewer attention-TP ranks than its prefill.

Prefill rank g of the G = prefill / decode attention-TP ranks writes each of its pages
into the g-th 1/G of the decode page, so a landed page is [group, token, share]. The
decode reorders it into its own [token, group, share] layout before the request is
scheduled.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.kernels.ops.kvcache.pd_page_head_groups import reorder_page_head_groups
from sglang.srt.disaggregation.base.conn import StateType


def page_group_plan(
    src_pages: np.ndarray,
    dst_pages: np.ndarray,
    src_item_len: int,
    groups: int,
    group: int,
) -> np.ndarray:
    """[local offset, remote offset, size] rows: each source page whole, into the
    group-th 1/groups of its destination page."""
    n = min(len(src_pages), len(dst_pages))
    plan = np.empty((n, 3), dtype=np.uint64)
    plan[:, 0] = np.asarray(src_pages[:n], dtype=np.int64) * src_item_len
    plan[:, 1] = (
        np.asarray(dst_pages[:n], dtype=np.int64) * (src_item_len * groups)
        + group * src_item_len
    )
    plan[:, 2] = src_item_len
    return plan


def _units(
    ptrs: Sequence[int], item_lens: Sequence[int], pages: Optional[np.ndarray], out
) -> None:
    if pages is None or len(pages) == 0:
        return
    pages = np.asarray(pages, dtype=np.int64).ravel()
    for ptr, item_len in zip(ptrs, item_lens):
        if ptr and item_len:
            out.setdefault(int(item_len), []).append((int(ptr), pages))


def landed_units(
    kv_args, kv_pages: np.ndarray, state_pages: Optional[List[Optional[np.ndarray]]]
) -> Dict[int, List[Tuple[int, np.ndarray]]]:
    """{page bytes: [(buffer pointer, pages)]} of the KV and window-state entries."""
    units: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    _units(kv_args.kv_data_ptrs, kv_args.kv_item_lens, kv_pages, units)
    for i, state_type in enumerate(kv_args.state_types or []):
        if state_type != StateType.SWA or not state_pages or i >= len(state_pages):
            continue
        _units(
            kv_args.state_data_ptrs[i],
            kv_args.state_item_lens[i],
            state_pages[i],
            units,
        )
    return units


def reorder_landed_pages(
    kv_args,
    groups: int,
    kv_pages: np.ndarray,
    state_pages: Optional[List[Optional[np.ndarray]]],
    device: torch.device,
) -> None:
    """Reorder the pages a whole-page transfer landed into the decode's head layout."""
    page_size = kv_args.page_size
    for item_len, entries in landed_units(kv_args, kv_pages, state_pages).items():
        reorder_page_head_groups(entries, item_len, page_size, groups, device)
