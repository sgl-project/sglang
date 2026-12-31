from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    is_attention_backend_not_set,
    resolving_view,
)
from sglang.srt.runtime_context import attn_dp_enabled_of


@_register_for("IQuestQ1ForCausalLM", "IQuestQ1MTP")
def _iquest_q1_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    requested = (
        cfg.attention_backend,
        cfg.prefill_attention_backend,
        cfg.decode_attention_backend,
    )
    npu = cfg.device == "npu"
    allowed = (None, "ascend") if npu else (None, "fa3")
    default_backend = "ascend" if npu else "fa3"
    if npu:
        from sglang.srt.model_executor.cuda_graph_config import Backend

        if cfg.speculative_algorithm is not None:
            raise ValueError(
                "IQuestQ1 Ascend LSE does not support speculative decoding yet."
            )
        # Explicit graph backend settings outrank the disable flags, so judge
        # the resolved per-phase backends. Resolved before model overrides.
        graph = cfg.cuda_graph_config
        if (
            graph.decode.backend != Backend.DISABLED
            or graph.prefill.backend != Backend.DISABLED
        ):
            raise ValueError(
                "IQuestQ1 Ascend LSE requires disabled CUDA graphs on both phases: "
                "pass --disable-decode-cuda-graph and --disable-prefill-cuda-graph, "
                "or --cuda-graph-backend-decode=disabled "
                "--cuda-graph-backend-prefill=disabled."
            )
    if any(backend not in allowed for backend in requested):
        raise ValueError(
            "IQuestQ1 applies its attention sink from the softmax LSE and "
            "requires Ascend on NPU or FA3 on CUDA for both prefill and decode."
        )
    if cfg.speculative_algorithm is not None:
        if cfg.speculative_algorithm.upper() not in ("EAGLE", "NEXTN"):
            raise ValueError("IQuest Q1 MTP requires serial EAGLE or NEXTN drafting.")
        if cfg.speculative_draft_attention_backend not in (None, "fa3"):
            raise ValueError("IQuestQ1 requires FA3 attention for the MTP draft.")
    if cfg.attn_cp_size > 1 or cfg.dcp_size > 1 or cfg.enable_prefill_cp:
        raise ValueError("IQuestQ1 does not support context parallelism.")
    if cfg.speculative_eagle_topk is not None and cfg.speculative_eagle_topk > 1:
        raise ValueError(
            "IQuestQ1 speculative decoding requires --speculative-eagle-topk 1."
        )
    if cfg.enable_multi_layer_eagle:
        raise ValueError("IQuest Q1 MTP drafting does not support multi-layer EAGLE.")
    if attn_dp_enabled_of(cfg):
        raise ValueError("IQuest Q1 does not support DP attention.")
    if cfg.pp_size > 1:
        raise ValueError("IQuest Q1 does not support pipeline parallelism.")
    overrides = {}
    if is_attention_backend_not_set(cfg):
        overrides["attention_backend"] = default_backend
        return overrides
    if cfg.attention_backend is None and cfg.prefill_attention_backend is None:
        overrides["prefill_attention_backend"] = default_backend
    if cfg.attention_backend is None and cfg.decode_attention_backend is None:
        overrides["decode_attention_backend"] = default_backend
    return overrides
