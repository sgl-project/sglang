from __future__ import annotations

import logging
import random
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.kv_canary.consts import UNBOUND_ROW
from sglang.kernels.ops.kv_canary.verify import RealKvSource
from sglang.srt.kv_canary.perturb.config import PerturbConfig, TargetGroupKind
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import BatchTokenIDOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class WarmupGate:
    """Per-hook warmup window check + once-per-lifetime disable/enable log emission.

    Shared across the four perturb-point hooks so warmup state is decided in one place
    rather than duplicated per hook.
    """

    def __init__(
        self,
        *,
        config: PerturbConfig,
        outer_step_counter_getter: Callable[[], int],
    ) -> None:
        self._config = config
        self._outer_step_counter_getter = outer_step_counter_getter
        self._warmup_disable_logged: bool = False
        self._warmup_enable_logged: bool = False

    def is_in_warmup(self) -> bool:
        step = self._outer_step_counter_getter()
        warmup_steps = self._config.warmup_steps

        if step < warmup_steps:
            self._log_warmup_disabled_once(warmup_steps)
            return True

        self._log_warmup_enabled_once(step)
        return False

    def _log_warmup_disabled_once(self, warmup_steps: int) -> None:
        if self._warmup_disable_logged:
            return

        logger.info(
            "kv_canary perturb: disabled during warmup window (first %d forward steps)",
            warmup_steps,
        )
        self._warmup_disable_logged = True

    def _log_warmup_enabled_once(self, step: int) -> None:
        if self._warmup_enable_logged:
            return

        logger.info("kv_canary perturb: enabled after warmup window at step=%d", step)
        self._warmup_enable_logged = True


def should_run_perturbation(
    *,
    perturb_name: str,
    probability: float,
    warmup_gate: WarmupGate,
    maybe_inaccurate_forward_batch: Optional[ForwardBatch],
    require_forward_batch: bool = True,
) -> bool:
    if probability <= 0.0:
        return False
    if warmup_gate.is_in_warmup():
        return False
    if require_forward_batch and maybe_inaccurate_forward_batch is None:
        logger.info(
            "kv_canary perturb %s: skipped because maybe_inaccurate_forward_batch is unavailable",
            perturb_name,
        )
        return False
    return torch.rand((), device="cpu").item() < probability


def pick_target_group(
    *,
    bands: tuple[CanaryBand, ...],
    target_kind: TargetGroupKind,
) -> Optional[CanaryBand]:
    """Filter bands by target_kind restricted to groups with non-empty real_kv_sources.

    Returns None if no group matches.
    """
    eligible = [group for group in bands if group.real_kv_sources]
    if not eligible:
        return None
    if target_kind == TargetGroupKind.FULL:
        want = PoolKind.FULL
    elif target_kind == TargetGroupKind.SWA:
        want = PoolKind.SWA
    else:
        raise ValueError(f"Unsupported target_group_kind: {target_kind!r}")
    filtered = [group for group in eligible if group.kind == want]
    if not filtered:
        return None
    pick = random.randrange(len(filtered))
    return filtered[pick]


def flip_random_source_byte_and_log(
    *,
    perturb_name: str,
    group: CanaryBand,
    slot_idx: int,
) -> None:
    """Pick a fingerprint source from the band, flip byte 0 of slot_idx's tile
    in it, and log the result. Logs and returns silently when the group has no
    real_kv_sources or the slot cannot be mapped into the chosen source."""
    if not group.real_kv_sources:
        logger.info(
            "kv_canary perturb %s: skipped because group=%s has no real_kv_sources",
            perturb_name,
            group.kind.name,
        )
        return
    source_pick = random.randrange(len(group.real_kv_sources))
    source = group.real_kv_sources[source_pick]
    flip_result = flip_first_byte_in_source(
        group=group, source=source, slot_idx=slot_idx
    )
    if flip_result is None:
        logger.info(
            "kv_canary perturb %s: skipped because slot=%d could not be mapped "
            "into group=%s source_idx=%d",
            perturb_name,
            slot_idx,
            group.kind.name,
            source_pick,
        )
        return
    row, col, original_byte, new_byte = flip_result
    logger.info(
        "kv_canary perturb %s: group=%s source_idx=%d slot=%d row=%d col=%d "
        "original_byte=0x%02X new_byte=0x%02X",
        perturb_name,
        group.kind.name,
        source_pick,
        slot_idx,
        row,
        col,
        original_byte,
        new_byte,
    )


def flip_first_byte_in_source(
    *,
    group: CanaryBand,
    source: RealKvSource,
    slot_idx: int,
    slot_is_physical: bool = False,
) -> Optional[tuple[int, int, int, int]]:
    """Flip a low bit in byte 0 of slot_idx's tile in source.tensor (column
    `(physical_slot % page_size) * token_stride_bytes`, not row offset 0).

    Unless ``slot_is_physical``, slot_idx is a request-table id, resolved to the group's
    label row as the plan kernels resolve it before computing (row, col). Returns (row, col,
    original_byte, new_byte) for logging, or None if the slot is out-of-range / source is degenerate.
    """
    if source.token_stride_bytes <= 0 or source.read_bytes_per_segment <= 0:
        return None

    physical_slot = slot_idx
    if not slot_is_physical and group.swa_index_lut is not None:
        physical_slot = int(
            group.resolve_rows(
                torch.tensor([slot_idx], dtype=torch.int64, device=group.labels.device)
            ).item()
        )
        if physical_slot == UNBOUND_ROW:
            return None

    flat = source.tensor.view(torch.uint8)
    page_size = max(1, source.page_size)
    row = physical_slot // page_size
    col = (physical_slot % page_size) * source.token_stride_bytes
    if row < 0 or row >= int(flat.shape[0]):
        return None
    if col < 0 or col >= int(flat.shape[1]):
        return None

    original_byte = int(flat[row, col].item())
    # Keep finite KV values finite. Flipping the low mantissa bit of E4M3
    # at either signed maximum (0x7e, 0xfe) would produce NaN.
    mask = 2 if (original_byte & 0x7F) == 0x7E else 1
    new_byte = original_byte ^ mask
    flat[row, col] = new_byte
    return row, col, original_byte, new_byte


def advance_delivered_counts(
    counts: dict[str, int], recv_obj: BatchTokenIDOutput
) -> None:
    for index, rid in enumerate(recv_obj.rids):
        if recv_obj.finished_reasons[index] is not None:
            counts.pop(rid, None)
        elif recv_obj.output_ids_flat is not None:
            counts[rid] = (
                counts.get(rid, 0)
                + recv_obj.output_ids_offsets[index + 1]
                - recv_obj.output_ids_offsets[index]
            )
