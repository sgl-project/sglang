"""Config-time override declarations for Step5."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_platform


def _validate_features(cfg: Any, *, page_size: int) -> None:
    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("Step5 supports --kv-cache-dtype auto or bfloat16")
    if cfg.speculative_algorithm is not None:
        raise ValueError("Step5 does not support speculative decoding yet")
    if cfg.enable_hierarchical_cache:
        raise ValueError("Step5 does not support --enable-hierarchical-cache yet")
    if cfg.disaggregation_mode != "null":
        raise ValueError("Step5 does not support PD disaggregation yet")
    if cfg.pp_size > 1:
        raise ValueError("Step5 does not support pipeline parallelism yet")
    if cfg.attn_dp_size > 1:
        raise ValueError("Step5 does not support attention data parallelism yet")
    if cfg.moe_a2a_backend != "none":
        raise ValueError("Step5 supports only --moe-a2a-backend none")
    if cfg.enable_eplb:
        raise ValueError("Step5 does not support --enable-eplb yet")
    if cfg.moe_dense_tp_size not in (None, cfg.tp_size):
        raise ValueError("Step5 requires --moe-dense-tp-size to match --tp-size")
    if cfg.cuda_graph_config.prefill.backend == Backend.FULL:
        raise ValueError("Step5 does not support --cuda-graph-backend-prefill full yet")
    if cfg.page_size not in (None, page_size):
        raise ValueError(f"Step5 requires --page-size {page_size}")
    if cfg.boundary_reduction not in ("auto", "ar"):
        raise ValueError("Step5 supports only --boundary-reduction ar")
    requested = (
        cfg.attention_backend,
        cfg.prefill_attention_backend,
        cfg.decode_attention_backend,
    )
    if any(backend not in (None, "triton") for backend in requested):
        raise ValueError("Step5 supports only the triton attention backend")


def _moe_runner_backend(cfg: Any) -> str:
    if cfg.moe_runner_backend == "auto":
        return "flashinfer_trtllm_routed" if get_platform().is_sm100 else "triton"
    if cfg.moe_runner_backend not in ("triton", "flashinfer_trtllm_routed"):
        raise ValueError(
            "Step5 supports --moe-runner-backend triton or flashinfer_trtllm_routed"
        )
    return cfg.moe_runner_backend


@_register_for("Step5ForCausalLM", "Step5ForConditionalGeneration")
def _step5_overrides(server_args: Any, hf_config: Any) -> dict:
    from sglang.kernels.ops.attention.step5_dsa_indexer import STEP5_PAGE_SIZE

    cfg = resolving_view(server_args)
    _validate_features(cfg, page_size=STEP5_PAGE_SIZE)
    if (
        "Step5ForConditionalGeneration" in hf_config.architectures
        and not cfg.language_model_only
    ):
        raise ValueError("Step5 serves text only for now; pass --language-model-only")
    return {
        "attention_backend": "triton",
        "page_size": STEP5_PAGE_SIZE,
        "boundary_reduction": "ar",
        "moe_runner_backend": _moe_runner_backend(cfg),
    }
