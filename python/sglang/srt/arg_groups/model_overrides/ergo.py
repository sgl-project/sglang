import importlib.util
import logging
from pathlib import Path
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.environ import envs
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_device_capability

logger = logging.getLogger(__name__)

register_dspark_dp_a2a_backends("ErgoForCausalLM", ("none", "deepep_v2"))

# Ergo has one KV head per attention-TP rank, so FlashInfer gives each request
# only max(1, sm_count // (rows * kv_heads)) KV-split CTAs in the trtllm-gen
# target-verify and DSpark draft (ENCODER_ONLY) verify calls, and the longest
# request's KV ends up on one CTA. These floors only ever raise the split count;
# FlashInfer's own choice stays where it is higher. An explicitly set env var
# (0 disables) wins. Floors by compute capability, (SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS,
# ..._FULL_ATTN_KV_SPLITS_MIN_BS, SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS):
#   (10, 7) Vera Rubin, 212 SMs: 16 / 1 / 16 (VR AgentX, c46-c64 +3 to +10% x).
# Other GPUs keep FlashInfer's own choice.
ERGO_TRTLLM_MHA_KV_SPLIT_FLOORS = {
    (10, 7): (16, 1, 16),
}


def _device_capability():
    try:
        return tuple(get_device_capability())
    except Exception:
        return None


def _apply_ergo_env_defaults() -> None:
    floors = ERGO_TRTLLM_MHA_KV_SPLIT_FLOORS.get(_device_capability())
    if floors is None:
        return
    fields = (
        envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS,
        envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_MIN_BS,
        envs.SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS,
    )
    applied = []
    for field, value in zip(fields, floors):
        if not field.is_set():
            field.set(value)
            applied.append(f"{field.name}={value}")
    if applied:
        logger.info(f"ErgoForCausalLM environment defaults: {' '.join(applied)}")


@_register_for("ErgoForCausalLM")
def _ergo_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg, overrides = resolving_view(server_args), {}
    _apply_ergo_env_defaults()
    for k in ("reasoning_parser", "tool_call_parser"):
        if getattr(cfg, k) is None:
            overrides[k] = "ergo"
    dk = cfg.default_chat_template_kwargs or {}
    if "thinking" not in dk:
        overrides["default_chat_template_kwargs"] = {"thinking": True, **dk}
    if cfg.grammar_backend is None:
        overrides["grammar_backend"] = "xgrammar"
    if (
        server_args.enable_strict_thinking is None
        and not cfg.skip_tokenizer_init
        and cfg.grammar_backend in (None, "xgrammar")
    ):
        tkw = {"tokenizer_mode": cfg.tokenizer_mode, "revision": cfg.revision}
        tkw |= {"trust_remote_code": cfg.trust_remote_code}
        tkw |= {"tokenizer_backend": cfg.tokenizer_backend}
        tok = get_tokenizer(cfg.tokenizer_path or cfg.model_path, **tkw)
        has_cp = getattr(tok, "control_protocol", None) is not None
        overrides["enable_strict_thinking"] = has_cp
    ckpt_quant = get_quantization_config(hf_config)
    quant = cfg.quantization or ckpt_quant
    # An implicit "none" with EP becomes DeepEP v2 below; an explicit one is
    # all-reduce EP.
    allreduce_ep = cfg.ep_size > 1 and cfg.moe_a2a_backend == "none"
    allreduce_ep = allreduce_ep and cfg._moe_a2a_backend_explicitly_set
    if cfg.moe_runner_backend == "auto":
        # A static MXFP4 checkpoint's experts under all-reduce EP on Rubin
        # (SM107) run FlashInfer Prims-TS (MXFP4 x MXFP8); else DeepGEMM.
        prims_ts = quant == "mxfp4" and ckpt_quant == "mxfp4" and allreduce_ep
        prims_ts = prims_ts and get_platform().device_sm == 107
        prims_ts = prims_ts and _has_flashinfer_prims_ts_moe()
        overrides["moe_runner_backend"] = (
            "flashinfer_prims_ts" if prims_ts else "deep_gemm"
        )
    if quant == "mxfp4" and not get_platform().is_sm100:
        raise ValueError("Ergo with --quantization mxfp4 requires a Blackwell GPU.")
    if cfg.moe_a2a_backend == "megamoe":
        # DeepGEMM MegaMoE (layers/moe/ergo_mega_moe.py): the patched DeepGEMM's
        # FP8 x FP4 kernel with ReLU2 and per-expert norm gains.
        if not get_platform().is_sm100:
            msg = "Ergo with --moe-a2a-backend megamoe requires a Blackwell GPU."
            raise ValueError(msg)
        if quant != "mxfp4":
            msg = "Ergo with --moe-a2a-backend megamoe requires mxfp4 experts"
            raise ValueError(f"{msg}; got {quant!r}.")
    if cfg.ep_size > 1:
        # An explicit --moe-a2a-backend none keeps all-reduce EP: every rank holds
        # all tokens and one attention-TP all-reduce sums the ranks' partials.
        if cfg.moe_a2a_backend == "none":
            if not cfg._moe_a2a_backend_explicitly_set:
                overrides["moe_a2a_backend"] = "deepep_v2"
        elif cfg.moe_a2a_backend not in ("deepep_v2", "megamoe"):
            msg = "Ergo EP>1 requires deepep_v2 (default), megamoe or none"
            msg += " (all-reduce EP)"
            raise ValueError(f"{msg}; got {cfg.moe_a2a_backend!r}.")
        if cfg.moe_runner_backend == "flashinfer_prims_ts" and not allreduce_ep:
            msg = "Ergo with --moe-runner-backend flashinfer_prims_ts and EP>1"
            raise ValueError(f"{msg} requires --moe-a2a-backend none.")
        # flashinfer_mxfp4 (trtllm-gen) returns its routes through the standard
        # dispatcher only.
        if cfg.moe_runner_backend == "flashinfer_mxfp4" and not allreduce_ep:
            msg = "Ergo with --moe-runner-backend flashinfer_mxfp4 and EP>1"
            raise ValueError(f"{msg} requires --moe-a2a-backend none.")
    if not cfg._speculative_draft_quantization_explicitly_set:
        overrides["speculative_draft_model_quantization"] = None
    # Draft context-projection values exceed FP8 E4M3 range; keep draft KV in BF16.
    alg = (cfg.speculative_algorithm or "").upper()
    if alg == "DSPARK" and cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    return overrides


def _has_flashinfer_prims_ts_moe() -> bool:
    """FlashInfer ships the Prims-TS FP4 block-scale MoE (MXFP4 experts) and its
    CUDA driver bindings are installed. Checked without importing either: this
    runs before the GPU workers start."""
    try:
        flashinfer = importlib.util.find_spec("flashinfer")
        cuda_bindings = importlib.util.find_spec("cuda.bindings")
    except (ImportError, ValueError):
        return False
    if flashinfer is None or flashinfer.origin is None or cuda_bindings is None:
        return False
    package = Path(flashinfer.origin).parent
    return (package / "fused_moe" / "backends" / "prims_ts" / "fp4_op.py").is_file()
