# SPDX-License-Identifier: Apache-2.0
"""AscendOps MoE modes for target and speculative draft workers."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, fields, replace
from functools import cached_property
from typing import Any, Optional

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_flags, get_platform, get_spec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AscendOpsConfig:
    """Configuration for the ``ascend_ops`` MoE A2A backend.

    Selects the prefill and decode execution paths:
    - ``prefill``: ``allgather`` (TP AllGather -> local compute -> TP ReduceScatter)
      or ``alltoallv`` (TP AllToAllv -> compute -> TP AllToAllv).
    - ``decode``: ``low_latency`` (EP MC2 dispatch_v2 -> gmm -> activation ->
      gmm -> combine_v2).
    - Either phase can select ``fused_op`` (MegaMoE dispatch, FFN and combine).
    - ``fused_op_provider``: ``cann`` by default, or ``deepgemm`` on Ascend 950.
    - ``ll_dispatch_alg`` / ``ll_combine_alg``: the ``comm_alg`` handed to the
      MC2 dispatch/combine ops of the ``low_latency`` path. The defaults are the
      ones recommended by the operator owners (full-mesh dispatch, default
      combine).
    """

    PREFILL_CHOICES = ("allgather", "alltoallv", "fused_op")
    DECODE_CHOICES = ("low_latency", "fused_op")

    prefill: str = "alltoallv"
    decode: str = "low_latency"
    ll_dispatch_alg: str = "fullmesh_v1"
    ll_combine_alg: str = ""
    fused_op_provider: str = "cann"

    def __post_init__(self) -> None:
        if self.prefill not in self.PREFILL_CHOICES:
            raise ValueError(
                f"invalid moe-ascend-ops-config prefill mode {self.prefill!r}; "
                f"expected one of {self.PREFILL_CHOICES}"
            )
        if self.decode not in self.DECODE_CHOICES:
            raise ValueError(
                f"invalid moe-ascend-ops-config decode mode {self.decode!r}; "
                f"expected one of {self.DECODE_CHOICES}"
            )
        if self.fused_op_provider not in ("cann", "deepgemm"):
            raise ValueError(
                f"invalid AscendOps fused_op provider {self.fused_op_provider!r}"
            )
        if self.fused_op_provider == "deepgemm" and self.prefill != "fused_op":
            raise ValueError(
                "AscendOps DeepGEMM requires prefill=fused_op for its packed expert weights"
            )

    @property
    def uses_fused_op(self) -> bool:
        return "fused_op" in (self.prefill, self.decode)

    @cached_property
    def uses_deepgemm_shared_expert(self) -> bool:
        # With decode=low_latency, only Prefill uses DeepGEMM. When Decode
        # also uses MegaMoE, shared fusion is opt-in for the target model.
        # Weight packing and EP registration must agree on this choice.
        return self.fused_op_provider == "deepgemm" and (
            self.decode == "low_latency"
            or envs.SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT.get()
        )

    @classmethod
    def from_json_str(
        cls, s: Optional[str], *, base: Optional[AscendOpsConfig] = None
    ) -> AscendOpsConfig:
        """Parse ``--moe-ascend-ops-config`` JSON into a validated config.

        ``None`` or an empty string inherits the base configuration. Unknown keys or an
        invalid mode raise ``ValueError``.
        """
        if s is None or not s.strip():
            return cls() if base is None else base
        try:
            data = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"moe-ascend-ops-config is not valid JSON: {s!r}") from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"moe-ascend-ops-config must be a JSON object, got {type(data).__name__}"
            )
        unknown = data.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown AscendOps keys {sorted(unknown)}")
        return cls(**data) if base is None else replace(base, **data)


def _effective_modes(
    target_json: Optional[str], draft_json: Optional[str], *, prefill_only: bool
) -> tuple[AscendOpsConfig, AscendOpsConfig]:
    try:
        target = AscendOpsConfig.from_json_str(target_json)
    except ValueError as exc:
        raise ValueError(f"Invalid --moe-ascend-ops-config: {exc}") from exc
    try:
        draft = AscendOpsConfig.from_json_str(draft_json, base=target)
    except ValueError as exc:
        raise ValueError(f"Invalid --speculative-moe-ascend-ops-config: {exc}") from exc
    if prefill_only:
        # An inactive Decode mode must not drive buffer sizing or weight preparation.
        target = replace(target, decode="low_latency")
        draft = replace(draft, decode="low_latency")
    return target, draft


def _is_fixed_dspark_prefill(disagg: Any, algorithm: Optional[str]) -> bool:
    # DSpark's fixed PD Prefill path skips target and draft Decode capture.
    return (
        algorithm == "DSPARK"
        and disagg.disaggregation_mode == "prefill"
        and not disagg.enable_pd_role_switch
    )


def initialize_ascend_ops_config(
    target_json: Optional[str], draft_json: Optional[str]
) -> None:
    target, draft = _effective_modes(
        target_json,
        draft_json,
        prefill_only=_is_fixed_dspark_prefill(
            get_disagg(), get_spec().speculative_algorithm
        ),
    )
    moe = get_flags().moe
    moe.moe_ascend_ops_config = target
    moe.speculative_ascend_ops_config = draft


def get_moe_ascend_ops_config(*, is_draft: Optional[bool] = None) -> AscendOpsConfig:
    """Return the validated ``ascend_ops`` configuration for the active scope."""
    moe = get_flags().moe
    if is_draft is None:
        is_draft = moe.in_speculative_scope or moe.speculative_context
    if is_draft and moe.speculative_ascend_ops_config is not None:
        return moe.speculative_ascend_ops_config
    if moe.moe_ascend_ops_config is None:
        moe.moe_ascend_ops_config = AscendOpsConfig()
    return moe.moe_ascend_ops_config


def _validate_dspark_mega_moe_geometry(
    view: Any, target_modes: AscendOpsConfig, draft_modes: AscendOpsConfig
) -> None:
    """Bundled DeepSeek V4 MoE stages share the target's EP group."""
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
        deepseek_v4_draft_stage_config,
    )

    if view.speculative_draft_model_path is not None and (
        view.speculative_draft_model_path != view.model_path
        or (view.speculative_draft_model_revision or "main")
        != (view.revision or "main")
    ):
        return

    model = model_config_of(view)
    hf_config = model.hf_config
    if hf_config.architectures[0] != "DeepseekV4ForCausalLM":
        return
    if not checkpoint_bundles_dspark_draft(hf_config):
        return
    target = model.hf_text_config
    draft = deepseek_v4_draft_stage_config(target)
    target_geometry = (target.n_routed_experts, target.num_experts_per_tok)
    draft_geometry = (draft.n_routed_experts, draft.num_experts_per_tok)
    if target_geometry == draft_geometry:
        return
    overrides = json.loads(
        (view.speculative_moe_ascend_ops_config or "").strip() or "{}"
    )
    if draft_modes.prefill == "fused_op":
        overrides["prefill"] = "alltoallv"
    if draft_modes.decode == "fused_op":
        overrides["decode"] = "low_latency"
    raise ValueError(
        "AscendOps MegaMoE uses one symmetric buffer per EP group. "
        f"Target experts/top-k={target_geometry} ({target_modes.prefill}/{target_modes.decode}) "
        f"and draft experts/top-k={draft_geometry} ({draft_modes.prefill}/{draft_modes.decode}) "
        "cannot share it. To keep target MegaMoE, select non-fused draft phases, e.g. "
        f"--speculative-moe-ascend-ops-config '{json.dumps(overrides)}'"
    )


def _validate_deepgemm_prefill(view: Any, *, decode: bool = False) -> None:
    if not decode and (
        view.disaggregation_mode != "prefill" or view.enable_pd_role_switch
    ):
        raise ValueError("AscendOps DeepGEMM requires a fixed PD Prefill worker")
    if not decode and view.speculative_algorithm is not None:
        raise ValueError("AscendOps DeepGEMM Prefill requires speculative decoding off")
    prefill_graph_disabled = (
        view.disable_prefill_cuda_graph or view.cuda_graph_backend_prefill == "disabled"
    )
    if (
        not prefill_graph_disabled
        or view.enable_single_batch_overlap
        or view.enable_two_batch_overlap
    ):
        raise ValueError(
            "AscendOps DeepGEMM requires eager Prefill without single- or two-batch overlap"
        )
    if (
        view.enable_eplb
        or view.ep_dispatch_algorithm != "static"
        or view.enable_deterministic_inference
        or view.enable_memory_saver
        or view.weight_cache_mode != "off"
    ):
        raise ValueError(
            "AscendOps DeepGEMM Prefill requires static expert placement, "
            "with EPLB, deterministic inference, memory saver and weight cache disabled"
        )
    if decode:
        if view.enable_pd_role_switch or (
            view.pp_size != 1
            or view.attn_cp_size != 1
            or view.tp_size != view.attn_dp_size
            or view.tp_size != view.ep_size
            or view.tp_size not in (8, 32)
        ):
            raise ValueError(
                "DeepGEMM Decode requires fixed roles, PP1/CP1 and TP=DP=EP=8 or 32"
            )
    elif (view.nnodes, view.pp_size, view.attn_cp_size) != (1, 1, 1) or (
        view.tp_size,
        view.attn_dp_size,
        view.ep_size,
    ) != (8, 8, 8):
        raise ValueError("AscendOps DeepGEMM Prefill requires single-node TP8/DP8/EP8")

    from sglang.srt.arg_groups.model_override_base import model_config_of

    model = model_config_of(view)
    architectures = model.hf_config.architectures
    if not architectures or "DeepseekV4ForCausalLM" not in architectures:
        raise ValueError("AscendOps DeepGEMM Prefill requires a DeepSeek V4 model")
    if not model.is_fp4_experts or envs.SGLANG_DSV4_FP4_DEQUANT.get():
        raise ValueError(
            "AscendOps DeepGEMM Prefill requires packed MXFP4 routed experts. "
            "Use an MXFP4 checkpoint and leave SGLANG_DSV4_FP4_DEQUANT disabled."
        )


def resolve_ascend_ops_speculative_draft(view: Any) -> dict:
    """Validate AscendOps modes after speculative checkpoint resolution."""
    uses_ascend_ops = view.moe_a2a_backend == "ascend_ops"
    has_draft = view.speculative_algorithm not in (None, "NGRAM")
    draft_json = view.speculative_moe_ascend_ops_config
    if draft_json is not None and not (uses_ascend_ops and has_draft):
        raise ValueError(
            "--speculative-moe-ascend-ops-config requires a speculative draft "
            "using the ascend_ops backend."
        )
    if not uses_ascend_ops:
        if view.speculative_moe_a2a_backend == "ascend_ops":
            raise ValueError(
                "A draft using ascend_ops requires the same target backend."
            )
        if view.moe_ascend_ops_config is not None:
            raise ValueError("--moe-ascend-ops-config requires the ascend_ops backend.")
        return {}
    if not get_platform().is_npu:
        raise ValueError("The ascend_ops MoE backend is only supported on NPU.")

    target, draft = _effective_modes(
        view.moe_ascend_ops_config,
        draft_json,
        prefill_only=_is_fixed_dspark_prefill(view, view.speculative_algorithm),
    )
    if target.fused_op_provider == "deepgemm":
        _validate_deepgemm_prefill(view, decode=target.decode == "fused_op")
    deepgemm_draft = has_draft and draft.fused_op_provider == "deepgemm"
    if deepgemm_draft and not (
        view.speculative_algorithm == "DSPARK"
        and target.fused_op_provider == "deepgemm"
        and target.decode == draft.decode == "fused_op"
        and draft_json is not None
    ):
        raise ValueError(
            "DeepGEMM draft requires DSpark with target and draft DeepGEMM "
            "decode=fused_op and an explicit --speculative-moe-ascend-ops-config"
        )
    if (
        view.speculative_algorithm == "DSPARK"
        and target.uses_fused_op
        and draft.uses_fused_op
        and not deepgemm_draft
    ):
        _validate_dspark_mega_moe_geometry(view, target, draft)
    logger.info(
        "Effective AscendOps MoE modes: target=%s, draft=%s, target_shared_expert=%s",
        target,
        draft if has_draft else None,
        target.uses_deepgemm_shared_expert,
    )
    return {"speculative_moe_a2a_backend": "ascend_ops"}
