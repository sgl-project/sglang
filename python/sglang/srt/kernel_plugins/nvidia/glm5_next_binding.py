# SPDX-License-Identifier: Apache-2.0
"""Build the GLM-5.3-Flash TP4 and TP16 draft exchange before graph capture."""

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.presets.glm53_flash import TP4_C1, TP16_C1, log_dispatch_once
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


def bind_tp4_draft_head(model, target, group, cache_mib, warps):
    """Prepare the GLM TP4 or TP16 draft only, after the final embedding share."""
    from sglang.srt.layers.logits_processor import (
        _is_plain_vocab_parallel_head,
        should_apply_lm_head_quant_method,
    )

    lp = getattr(model, "logits_processor", None)
    head = getattr(model, "lm_head", None)
    weight = getattr(head, "weight", None)
    tp = group.world_size
    # At TP16 retain the existing H98 and standard shard-partial reductions.
    # The TP4-only selector is never constructed on the sixteen-rank path.
    can_pack = (
        TP16_C1
        and tp == 16
        and cache_mib == 0
        and warps in (1, 2, 3, 4, 5, 6, 8, 10)
        and getattr(getattr(lp, "config", None), "vocab_size", None) == 154880
        and get_exec().kernel.enable_nvidia_megakernel
    ) or (tp == 4 and getattr(lp, "_tp4_draft_top1", None) is not None)
    eligible = (
        can_pack
        and lp is not None
        and lp.can_exchange_argmax
        and not lp.can_exchange_argmax_dp
        and getattr(lp.config, "model_type", "") == "glm5_next_text"
        and weight is not None
        and _is_plain_vocab_parallel_head(head, tp_size=tp)
        and getattr(model, "hot_token_id", None) is None
        and weight is getattr(getattr(target, "lm_head", None), "weight", None)
        and not should_apply_lm_head_quant_method(
            head, getattr(head, "quant_method", None)
        )
        and not (hasattr(head, "set_lora") and hasattr(head, "apply_lora"))
        and getattr(head, "bias", None) is None
        and weight.shape == (154880 // tp, 4096)
        and weight.dtype == torch.bfloat16
        and weight.is_cuda
        and weight.is_contiguous()
        and not weight.requires_grad
        and not lp.use_fp32_lm_head
        and not lp.use_fp32_lm_head_output
        and lp.rl_on_policy_target is None
        and torch.cuda.get_device_capability(weight.device) == (10, 3)
    )
    packed = None
    if eligible and warps:
        if tp == 16:
            from sgl_nvidia_mega.glm5_next.sm103.draft.packed_head16 import Packed16 as Packed
        else:
            from sgl_nvidia_mega.glm5_next.sm103.draft.packed_head import Packed

        try:
            packed = Packed(weight, warps=warps)
        except ValueError as exc:
            # A shard containing an outlier requires full-width storage.
            logger.info("GLM TP%d packer declined shard (%s)", tp, exc)
            eligible = False

    # No partial deployment when just one rank fails the bit-range check.
    vote = torch.tensor(int(eligible), dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if not vote.item():
        if group.rank_in_group == 0:
            logger.info("GLM TP%d draft keeping normal LM head", tp)
        return
    if cache_mib:
        from sglang.srt.kernel_plugins.nvidia.head_l2 import DraftPolicy

        lp._tp4_draft_policy = DraftPolicy(
            weight.device.index,
            cache_mib,
            release_last=(
                TP4_C1 and packed is not None and envs.SGLANG_OPT_TP4_DRAFT_L2_RELEASE.get()
            ),
        )
    if packed is not None:
        lp._tp4_draft_packed = packed
        lp._tp4_draft_weight_ptr = weight.data_ptr()
        log_dispatch_once("draft_packed_bound", __file__, tp=tp, warps=warps)
        for owner in (model, target):
            if not getattr(owner, "_derived_weight_cache_error", None):
                owner._derived_weight_cache_error = (
                    f"The static TP{tp} draft projection caches the LM head. "
                    f"Disable SGLANG_OPT_TP{tp}_DRAFT_PACK_WARPS for online updates."
                )
    if group.rank_in_group == 0:
        logger.info(
            "GLM TP%d draft prepared. Packing warps %d, L2 budget %d MiB.",
            tp,
            warps,
            cache_mib,
        )
