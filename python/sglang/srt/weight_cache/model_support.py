# SPDX-License-Identifier: Apache-2.0
"""Qualified snapshot configurations, keyed by the resolved model class."""

from __future__ import annotations

from collections.abc import Callable

import msgspec

from .schema import LoadSpec
from .walk import dense_handlers, moe_handlers


class SnapshotProfile(msgspec.Struct, frozen=True, kw_only=True):
    """Pair a verified VMM layout with the helpers its validator can traverse."""

    check_vmm_layout: Callable[[LoadSpec], str | None]
    extra_handlers: Callable[[], dict[type, Callable]]
    vmm_dtypes: tuple[str, ...] = ("torch.bfloat16", "torch.float16")
    quant_methods: tuple[str, ...] = ("",)


def _check_dense_tp(spec: LoadSpec) -> str | None:
    if spec.ep_size != 1:
        return "Dense snapshots require TP only"
    return None


def _check_static_moe(spec: LoadSpec) -> str | None:
    if (
        spec.moe_a2a_backend != "none"
        or spec.moe_dp_size != 1
        or spec.attn_dp_size != 1
    ):
        return "MoE snapshots require the standard TP/EP dispatcher"
    if spec.moe_runner_backend in ("auto", "triton"):
        return None
    if spec.moe_runner_backend != "flashinfer_trtllm":
        return "Unsupported MoE snapshot runner"
    # The fused router consumes one logit per physical expert and cannot
    # remap logical IDs to a different placement.
    if (
        spec.dtype != "torch.bfloat16"
        or spec.ep_num_redundant_experts
        or spec.init_expert_location not in (None, "trivial")
    ):
        return "FlashInfer TRT-LLM MoE snapshots require BF16 and trivial placement"
    return None


DENSE_TP = SnapshotProfile(
    check_vmm_layout=_check_dense_tp, extra_handlers=dense_handlers
)
STATIC_MOE = SnapshotProfile(
    check_vmm_layout=_check_static_moe, extra_handlers=moe_handlers
)

# Opt in exact implementations only after checkpoint and snapshot parity tests.
SNAPSHOT_MODELS = {
    "sglang.srt.models.qwen3.Qwen3ForCausalLM": DENSE_TP,
    "sglang.srt.models.qwen3_moe.Qwen3MoeForCausalLM": STATIC_MOE,
}
