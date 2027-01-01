"""Config-time override declarations for Step5."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_platform


def _validate_features(cfg: Any, *, page_size: int) -> None:
    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16", "fp8_e4m3"):
        raise ValueError("Step5 supports --kv-cache-dtype auto, bfloat16, or fp8_e4m3")
    if cfg.kv_cache_dtype == "fp8_e4m3":
        if getattr(cfg, "quantization_param_path", None) is not None:
            raise ValueError(
                "Step5 FP8 KV cache does not support --quantization-param-path yet"
            )
        draft_kv = getattr(cfg, "speculative_draft_kv_cache_dtype", None)
        if draft_kv not in (None, "fp8_e4m3"):
            raise ValueError(
                "Step5 FP8 KV cache requires matching --speculative-draft-kv-cache-dtype"
            )
    algorithm = cfg.speculative_algorithm
    if algorithm is not None and algorithm.upper() not in ("EAGLE", "NEXTN"):
        raise ValueError("Step5 supports only EAGLE (MTP) speculative decoding")
    if cfg.enable_hierarchical_cache:
        raise ValueError("Step5 does not support --enable-hierarchical-cache yet")
    if cfg.disaggregation_mode != "null":
        raise ValueError("Step5 does not support PD disaggregation yet")
    if cfg.pp_size > 1:
        raise ValueError("Step5 does not support pipeline parallelism yet")
    if cfg.attn_dp_size > 1:
        raise ValueError("Step5 does not support attention data parallelism yet")
    if cfg.moe_a2a_backend != "none" and not (
        get_platform().is_sail and cfg.moe_a2a_backend == "megamoe"
    ):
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
    overrides = {
        "attention_backend": "triton",
        "page_size": STEP5_PAGE_SIZE,
        "boundary_reduction": "ar",
    }
    if get_platform().is_sail and cfg.moe_a2a_backend == "megamoe":
        from sglang.srt.hardware_backend.sail.moe.step5_config import (
            step5_mega_moe_overrides,
        )

        overrides.update(step5_mega_moe_overrides(cfg))
    else:
        overrides["moe_runner_backend"] = _moe_runner_backend(cfg)
    if cfg.speculative_algorithm is not None:
        _validate_mtp(
            cfg, num_mtp_layers=hf_config.get_text_config().num_nextn_predict_layers
        )
        overrides["enable_multi_layer_eagle"] = True
    return overrides


def _validate_mtp(cfg: Any, *, num_mtp_layers: int) -> None:
    if num_mtp_layers < 1:
        raise ValueError("Step5 MTP requires checkpoint MTP layers")
    if (
        cfg.speculative_eagle_topk is None
        or cfg.speculative_num_steps is None
        or cfg.speculative_num_draft_tokens is None
    ):
        raise ValueError(
            "Step5 MTP requires --speculative-eagle-topk 1, "
            f"--speculative-num-steps (1 to {num_mtp_layers}), and "
            "--speculative-num-draft-tokens equal to --speculative-num-steps + 1"
        )
    if cfg.speculative_eagle_topk != 1:
        raise ValueError("Step5 MTP supports only --speculative-eagle-topk 1")
    if not (1 <= cfg.speculative_num_steps <= num_mtp_layers):
        raise ValueError(
            f"Step5 MTP supports --speculative-num-steps 1 to {num_mtp_layers}"
        )
    if cfg.speculative_num_draft_tokens != cfg.speculative_num_steps + 1:
        raise ValueError(
            "Step5 MTP requires --speculative-num-draft-tokens equal to "
            "--speculative-num-steps + 1"
        )
