"""Checks for a native, unquantized DeepSeek-V4 checkpoint on Ascend 950."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout,
    uses_full_bf16,
)


def _validate_rollout() -> None:
    """Check the worker's resolved settings before it builds the layers."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_memory,
        get_model,
        get_parallel,
        get_spec,
    )

    moe = get_exec().moe
    parallel = get_parallel()
    if get_model().kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("Use --kv-cache-dtype bfloat16 with DeepSeek-V4 BF16")
    if moe.moe_a2a_backend not in (None, "none", "ascend_ops"):
        raise ValueError("Use BF16 dispatch via --moe-a2a-backend none or ascend_ops")
    if moe.moe_a2a_backend == "ascend_ops":
        from sglang.srt.layers.moe.utils import AscendOpsConfig

        if AscendOpsConfig.from_json_str(moe.moe_ascend_ops_config).uses_fused_op:
            raise ValueError("The A5 fused_op transport requires quantized experts")
    if (
        get_exec().kernel.enable_deepseek_v4_fp4_indexer
        or envs.SGLANG_DSV4_FP4_DEQUANT.get()
        or (
            envs.SGLANG_DSV4_FP4_EXPERTS.is_set() and envs.SGLANG_DSV4_FP4_EXPERTS.get()
        )
    ):
        raise ValueError("Disable FP4 experts, dequantization and indexer for BF16")
    if (
        envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
        or envs.SGLANG_DSV4_COMPRESS_STATE_DTYPE.get().lower()
        not in ("float32", "fp32")
    ):
        raise ValueError("The NPU compressor requires FP32 state buffers")
    if (
        get_spec().speculative_algorithm
        or get_disagg().disaggregation_mode != "null"
        or get_memory().enable_hierarchical_cache
    ):
        raise ValueError(
            "Use a standalone BF16 rollout without speculation, PD or HiCache"
        )
    if (
        parallel.enable_dsa_cache_layer_split
        or parallel.enable_prefill_cp
        or parallel.attn_cp_size > 1
        or parallel.dcp_size > 1
    ):
        raise ValueError(
            "DeepSeek-V4 BF16 requires local attention page tables without CP or layer splitting"
        )
    # These are process-wide kernel switches. Only the launcher's child
    # process may set them, never change them while constructing an Engine.
    required = (
        (envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT, True),
        (envs.SGLANG_OPT_USE_FUSED_HASH_TOPK, False),
        (envs.SGLANG_OPT_FUSE_WQA_WKV, False),
        (envs.SGLANG_OPT_FP8_WO_A_GEMM, False),
        (envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO, "torch"),
        (envs.SGLANG_OPT_USE_TILELANG_MHC_PRE, False),
        (envs.SGLANG_OPT_USE_TILELANG_MHC_POST, False),
        (envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM, False),
    )
    conflicts = [f"{key.name}={value}" for key, value in required if key.get() != value]
    if conflicts:
        raise ValueError(
            "Set these variables before starting the BF16 rollout process: "
            + ", ".join(conflicts)
        )


def _has_bf16_weights(model_config) -> bool:
    """Check both attention and a routed expert, without loading tensor data."""
    from safetensors import safe_open

    from sglang.srt.utils import find_local_repo_dir

    root = Path(model_config.model_path)
    if not root.is_dir():
        cached = find_local_repo_dir(model_config.model_path, model_config.revision)
        if not cached:
            return False
        root = Path(cached)

    # A BF16 attention projection alone cannot distinguish a mixed FP4/FP8
    # checkpoint. Accept native DeepSeek and HF names, including split shards.
    attention_keys = (".attn.wkv.weight", ".self_attn.wkv.weight")
    expert_keys = (".experts.0.w1.weight", ".experts.0.gate_proj.weight")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        # Ignore unrelated exports in the same directory and open only the
        # two shards containing the probes (often the same shard).
        paths: set[Path] = set()
        for suffixes in (attention_keys, expert_keys):
            name = next(
                (
                    k
                    for k in weight_map
                    if k.endswith(suffixes) and not k.startswith("mtp.")
                ),
                None,
            )
            if name is None:
                return False
            paths.add(root / weight_map[name])
    else:
        paths = set(root.glob("*.safetensors"))

    attention = expert = False
    for path in sorted(paths):
        if not path.is_file():
            return False
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith("mtp."):
                    continue
                if name.endswith(attention_keys):
                    attention = True
                elif name.endswith(expert_keys):
                    expert = True
                else:
                    continue
                if f.get_slice(name).get_dtype() != "BF16":
                    return False
                if attention and expert:
                    return True
    return False


def maybe_configure_bf16(model_config) -> None:
    """Register the adapter only for a worker serving a native V4 BF16 target."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    hf = model_config.hf_config
    if (
        hf.model_type != "deepseek_v4"
        or hf.architectures[0] != "DeepseekV4ForCausalLM"
        or model_config.is_draft_model
        or model_config.quantization is not None
        or model_config.hf_quant_config
        or model_config.dtype != torch.bfloat16
        or str(getattr(hf, "expert_dtype", "")).lower() in ("fp4", "mxfp4", "fp8")
        or any(r not in (0, 4, 128) for r in hf.compress_ratios)
        or not is_npu_arch35()
        or not (uses_full_bf16(hf) or _has_bf16_weights(model_config))
    ):
        return

    from sglang.srt.hardware_backend.npu.dsv4.models.bf16 import (
        DeepseekV4ForCausalLM as AscendBF16Model,
    )
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from sglang.srt.models.registry import ModelRegistry

    current, _ = ModelRegistry.resolve_model_cls(hf.architectures)
    if current is DeepseekV4ForCausalLM:
        ModelRegistry.register(
            "sglang.srt.hardware_backend.npu.dsv4.models", overwrite=True, strict=True
        )
    elif current is not AscendBF16Model:
        # An external model package owns this architecture.
        return

    model_config.is_fp4_experts = False
    hf._npu_v4_layout = NPUDSV4KVLayout.V4_FULL_BF16


def init_npu_weight_filter(model, config):
    """Check the selected device and resolved runtime before building layers."""
    if not uses_full_bf16(config):
        return None

    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_parallel

    NPUDSV4KVLayout.for_v4(is_npu_arch35(), config)
    _validate_rollout()
    tp = get_parallel().attn_tp_size
    if config.num_attention_heads % tp or config.o_groups % tp:
        raise ValueError(
            "Attention TP must divide both the head and output group counts"
        )
    graph = get_exec().graph.cuda_graph_config
    if graph.decode.backend not in (Backend.DISABLED, Backend.FULL):
        raise ValueError("DeepSeek-V4 NPU BF16 supports full or disabled decode graphs")
    if graph.prefill.backend not in (Backend.DISABLED, Backend.BREAKABLE):
        raise ValueError(
            "DeepSeek-V4 NPU BF16 supports breakable or disabled prefill graphs"
        )
    if (
        graph.prefill.backend is Backend.BREAKABLE
        and get_exec().features.enable_return_routed_experts
        and get_parallel().attn_dp_enabled
        and get_exec().moe.moe_a2a_backend in (None, "none")
    ):
        # The shared expert capturer slices gathered DP rows by decode BS.
        raise ValueError(
            "Use eager prefill with --enable-return-routed-experts and DP attention "
            "when --moe-a2a-backend is none. Decode graphs are supported."
        )
    model._direct_weight_update_error = (
        "DeepSeek-V4 NPU BF16 requires the default load_format for dtype checks "
        "and attention sink refresh. Omit load_format='direct'."
    )
    return checked_bf16_weights


def checked_bf16_weights(
    weights: Iterable[tuple[str, torch.Tensor]], *, is_nextn: bool
) -> Iterator[tuple[str, torch.Tensor]]:
    """Validate actual tensors before any implicit copy or conversion.

    Retain FP32 auxiliary parameters (mHC, norm, sink, gate, APE) and
    the integer hash map. A target-only load can ignore a separate draft.
    """
    for name, tensor in weights:
        if not is_nextn and name.startswith("mtp."):
            continue
        if name.endswith(
            (
                ".scale",
                ".scales",
                ".weight_scale_inv",
                ".weight_scale",
                ".input_scale",
                ".input_scale_inv",
                ".weight_offset",
                ".weight_packed",
                ".qweight",
                ".qzeros",
                ".zero_point",
            )
        ) or (
            tensor.dtype not in (torch.int32, torch.int64)
            if name.endswith(".tid2eid")
            else tensor.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                f"Unexpected tensor in DeepSeek-V4 BF16 checkpoint: {name} ({tensor.dtype})"
            )
        if (
            name.endswith(".weight")
            and tensor.ndim >= 2
            and not name.endswith(".gate.weight")
            and tensor.dtype != torch.bfloat16
        ):
            raise ValueError(f"Expected BF16 matrix for {name}, got {tensor.dtype}")
        yield name, tensor
