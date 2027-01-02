"""SAIL Step5 runs the local MXFP4 bank on TP-replicated token rows."""

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform


def step5_mega_moe_overrides(cfg) -> dict:
    if cfg.moe_runner_backend not in ("auto", "deep_gemm"):
        raise ValueError("Step5 MegaMoE requires --moe-runner-backend deep_gemm")
    # Every rank routes the same rows. Random logits or rank-dependent
    # replica selection would count an expert zero or multiple times.
    if cfg.ep_num_redundant_experts or cfg.ep_dispatch_algorithm == "fake":
        raise ValueError(
            "Step5 MegaMoE does not support redundant experts or fake routing"
        )
    return {"moe_runner_backend": "deep_gemm", "disable_attn_tp_gather": True}


def step5_token_capacity() -> int:
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if cap <= 0:
        raise ValueError(
            "Step5 MegaMoE requires a positive "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK"
        )
    return cap


def validate_step5_mega_moe(model_config) -> None:
    from sglang.srt.hardware_backend.sail.quantization.mxfp4 import mega_moe_precision

    if get_platform().device_sm < 89 or model_config.quantization != "mxfp4":
        raise ValueError("Step5 MegaMoE requires MXFP4 experts on SAIL SM89+")
    if mega_moe_precision() != "mxf4xmxf4":
        raise ValueError("Step5 MXFP4 post-SiLU MegaMoE requires W4A4")
    # Replicated batches can exceed the workspace. Each rank chunks them locally.
    step5_token_capacity()
