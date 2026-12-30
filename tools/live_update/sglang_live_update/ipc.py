"""Typed control messages registered in the development processes only."""

from typing import Any

from sglang.srt.managers.io_struct import BaseReq, hook_custom_types


class LiveUpdateWorkerReqInput(BaseReq, kw_only=True):
    tx_id: str = ""
    step: str = "quiesce"
    stash_epoch: str = ""
    min_free_bytes: int = 0
    prefill_chunk: int | None = None
    old_files: dict[str, str | None] = {}
    files: dict[str, str | None] = {}
    plan_payload: dict[str, Any] | None = None
    kernel_builds_payload: list[dict[str, Any]] = []


class LiveUpdateWorkerReqOutput(BaseReq, kw_only=True):
    # Named RankStepReply payloads all-gathered across TP ranks onto TP rank 0.
    replies: list[dict[str, Any]] = []


hook_custom_types(LiveUpdateWorkerReqInput, LiveUpdateWorkerReqOutput)
