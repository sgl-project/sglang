# SPDX-License-Identifier: Apache-2.0
"""Build the GLM-5.3-Flash TP4 draft exchange before graph capture."""

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)


def build_tp4_draft_top1(config, group, splits: int):
    if not (
        get_exec().kernel.enable_nvidia_megakernel
        and envs.SGLANG_SPEC_DRAFT_TOPK1_SINK.get()
        and group.world_size == 4
        and config.vocab_size == 154880
        and getattr(config, "hidden_size", None) == 4096
        and torch.cuda.get_device_capability() == (10, 3)
    ):
        if group.rank_in_group == 0:
            logger.info(
                "TP4 draft top-1 unavailable for this setup, keeping stock exchange"
            )
        return None
    from sgl_nvidia_mega.glm5_next.sm103.draft.tp4_top1 import DraftTop1

    # Every rank takes the same branch. A failed peer mapping must abort
    # startup before any rank can capture a different collective.
    op = DraftTop1(group.device_group, splits=splits)
    if op.rank != group.rank_in_group:
        raise RuntimeError("Draft shard order does not match the TP process group")
    return op
