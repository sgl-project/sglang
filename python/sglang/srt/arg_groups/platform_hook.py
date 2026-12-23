# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the per-platform backend defaults."""

from __future__ import annotations

import logging
import os
from typing import Any

import msgspec

from sglang.kernels.arch import current_arch
from sglang.srt.arg_groups.arg_utils import record_fields
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    record_foreign_defaults,
    register_post_process,
    run_post_process_pass,
)
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.common import parse_connector_type
from sglang.srt.utils.device import is_host_cpu_arm64

logger = logging.getLogger(__name__)


def handle_hardware_runtime_validation(server_args: Any):
    # `server_args` is accepted, not read: every resolution-hook step takes
    # it, uniformly, so `run_hook` never has to special-case an arity. The
    # check below is intentionally independent of `server_args.device`:
    # setting SGLANG_USE_MLX opts into the MLX backend and must fail
    # immediately if the environment cannot honor that request. With the
    # flag unset, use_mlx() remains lazy and does not import MLX.
    use_mlx()

    if not envs.SGLANG_OPT_USE_TOPK_V2.get() and get_platform().is_cuda:
        logger.warning(
            "SGLANG_OPT_USE_TOPK_V2=0 is ignored on CUDA because top-k v1 "
            "has been removed. Using top-k v2. You can unset this variable."
        )
        envs.SGLANG_OPT_USE_TOPK_V2.set(True)


def handle_npu_backends(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.device == "npu":
        from sglang.srt.hardware_backend.npu.utils import set_default_server_args

        set_default_server_args(server_args)


def handle_mlu_backends(server_args: Any):
    """Resolve backend-independent MLU runtime defaults."""
    cfg = resolving_view(server_args)
    if cfg.device != "mlu":
        return
    graph_config = cfg.cuda_graph_config
    if (
        graph_config.decode.backend != Backend.DISABLED
        and envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH.get()
    ):
        raise ValueError(
            "SGLANG_ENABLE_METADATA_GLUE_GRAPH is not supported for MLU decode. "
            "Unset it or set it to 0."
        )
    if graph_config.decode.backend not in (Backend.FULL, Backend.DISABLED):
        raise ValueError(
            "MLU decode graph backend must be full or disabled; "
            f"got {graph_config.decode.backend!r}."
        )
    if graph_config.prefill.backend not in (
        Backend.DISABLED,
        Backend.BREAKABLE,
    ):
        raise ValueError(
            "MLU prefill graph requires the breakable backend; "
            f"got {graph_config.prefill.backend!r}."
        )
    graph_enabled = any(
        phase.backend != Backend.DISABLED
        for phase in (graph_config.prefill, graph_config.decode)
    )
    if (
        graph_config.prefill.backend == Backend.BREAKABLE
        and envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE.get()
    ):
        raise ValueError(
            "MLU breakable prefill graphs do not support graph pool pre-carve. "
            "Unset SGLANG_ENABLE_GRAPH_POOL_PRECARVE or set it to 0."
        )
    if graph_enabled and envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.get():
        raise ValueError("MLU graph deduplication is not supported.")
    # Embedding probes also run inside breakable prefill graph segments.
    if graph_enabled and envs.SGLANG_ENABLE_ASYNC_ASSERT.get():
        logger.warning(
            "SGLANG_ENABLE_ASYNC_ASSERT=1 uses torch._assert_async, which falls "
            "back to CPU on MLU. Disabling decode and prefill graphs and "
            "running eagerly."
        )
        for phase in Phase.ALL:
            graph_config = with_phase(graph_config, phase, backend=Backend.DISABLED)
        declare_resolution(
            server_args, "handle_mlu_backends", cuda_graph_config=graph_config
        )
    if cfg.quantization is not None:
        raise NotImplementedError(
            "MLU inference currently requires unquantized weights."
        )
    if cfg.speculative_algorithm is not None:
        raise NotImplementedError("MLU speculative decoding is not supported yet.")
    if cfg.sampling_backend not in (None, "pytorch"):
        raise ValueError("MLU inference requires the pytorch sampling backend.")
    if cfg.sampling_backend is None:
        declare_resolution(
            server_args, "handle_mlu_backends", sampling_backend="pytorch"
        )
    if cfg.page_size is None:
        declare_resolution(server_args, "handle_mlu_backends", page_size=16)
    # MLU does not support CustomAllReduce.
    declare_resolution(
        server_args, "handle_mlu_backends", disable_custom_all_reduce=True
    )


def handle_mlu_attention_backend_compatibility(server_args: Any):
    """Validate MLU cache layouts after model and attention defaults resolve."""
    cfg = resolving_view(server_args)
    if cfg.device != "mlu":
        return
    for field in (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
    ):
        if getattr(cfg, field) not in (None, "mlu", "triton"):
            raise ValueError(f"MLU inference requires {field}='mlu' or 'triton'.")
    prefill_backend, decode_backend = attention_backends_of(cfg)
    if prefill_backend != decode_backend:
        raise ValueError(
            "MLU prefill and decode share a KV cache memory pool. "
            "Use the same attention backend to ensure compatible layouts."
        )
    use_hnd = prefill_backend == "mlu"
    if (
        envs.SGLANG_USE_HND_KVCACHE.is_set()
        and envs.SGLANG_USE_HND_KVCACHE.get() != use_hnd
    ):
        # MLA uses token-linear storage independently of the MHA layout.
        if not use_mla_backend(server_args):
            raise ValueError(
                f"MLU MHA attention backend {prefill_backend!r} "
                f"requires SGLANG_USE_HND_KVCACHE={int(use_hnd)}."
            )


def handle_mps_backends(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.device == "mps":
        if not use_mlx():
            declare_resolution(
                server_args,
                "_handle_mps_backends",
                disable_overlap_schedule=True,
            )


def handle_amd_specifics(server_args: Any):
    if get_platform().is_hip:
        declare_resolution(
            server_args, "_handle_amd_specifics", triton_attention_num_kv_splits=16
        )
        # Above this the HIP runtime registers a pageable H2D source with the
        # GPU rather than staging it, and the MMU notifier on that registration
        # evicts our KFD queues once per tensor while weights load. In KB.
        os.environ.setdefault("GPU_PINNED_MIN_XFER_SIZE", str(4 * 1024 * 1024))
        # gfx1250 lacks the fp4-activation WMMA scale instruction, so aiter's
        # fused_moe has to run MXFP4 experts as a8w4 there; aiter reads this.
        hip = current_arch().hip
        if hip is not None and hip.gcn_arch == "gfx1250":
            os.environ.setdefault("AITER_FORCE_A8W4", "1")


def handle_nccl_pre_warm(server_args: Any):
    # pre_warm_nccl is only used with CUDA or HIP hardware or NPU hardware
    cfg = resolving_view(server_args)
    if cfg.pre_warm_nccl and not (
        get_platform().is_cuda or get_platform().is_hip or get_platform().is_npu
    ):
        logger.warning(
            "pre_warm_nccl is only applicable for CUDA or HIP hardware or NPU hardware. "
            "Ignoring pre_warm_nccl setting on current hardware."
        )
        declare_resolution(server_args, "_handle_nccl_pre_warm", pre_warm_nccl=False)


def handle_platform_defaults(server_args: Any):
    """An out-of-tree platform's defaults, declared like every rule beside it.

    `Platform.apply_server_args_defaults` is a plugin interface: the platform is
    handed a configuration and assigns the fields it wants defaulted. In-tree
    platforms do not implement it -- the base is a no-op and nothing overrides
    it -- so this captures nothing here and exists for the platforms that live
    outside this tree.

    Ordering: it must precede `handle_gpu_memory_settings`, whose symm-mem
    prealloc default keys off `enable_symm_mem`.
    """
    # `current_platform` is the plugin object; `get_platform()` is the facts
    # view over it and carries neither the name nor the hook.
    from sglang.srt.platforms import current_platform

    record_foreign_defaults(
        server_args,
        f"platform:{current_platform.device_name}",
        current_platform.apply_server_args_defaults,
    )


def handle_platform_model_defaults(server_args: Any):
    """The platform's values for the served model, which replace the model's own.

    Runs right after `handle_model_specific_adjustments`. The values are
    hardware requirements, so one that replaces an explicit input is kept and
    logged rather than rejected.
    """
    model_config = _platform_model_config(server_args)
    if model_config is None:
        return
    from sglang.srt.platforms import current_platform

    before = resolved_view(server_args)
    written = record_foreign_defaults(
        server_args,
        f"platform-model:{current_platform.device_name}",
        lambda config: current_platform.apply_model_server_args_defaults(
            config, model_config
        ),
    )
    for name, value in written.items():
        given = server_args._raw_input[name]
        resolved = getattr(before, name)
        # Matching either is agreement: the resolved value may be a normalized
        # alias of the input, and the input may be one a model override replaced.
        if value in (given, resolved) or not _is_explicit_input(server_args, name):
            continue
        logger.warning(
            "Platform %r requires %s=%r for %s; replacing the explicitly set %r%s.",
            current_platform.device_name,
            name,
            value,
            model_config.hf_config.architectures[0],
            given,
            "" if resolved == given else f" (resolved so far to {resolved!r})",
        )


def validate_platform_model_server_args(server_args: Any):
    """The platform's checks on the final values; it can raise but not write."""
    model_config = _platform_model_config(server_args)
    if model_config is None:
        return
    from sglang.srt.platforms import current_platform

    current_platform.validate_model_server_args(
        resolved_view(server_args), model_config
    )


def handle_symm_mem_device_support(server_args: Any):
    cfg = resolving_view(server_args)
    # The symm-mem allocator compiles a CUDA plugin and links -lnccl, so off
    # CUDA/HIP (e.g. Ascend NPU) it fails deep in a build step rather than here.
    if cfg.enable_symm_mem and not (get_platform().is_cuda or get_platform().is_hip):
        logger.warning(
            "--enable-symm-mem is not supported on non CUDA/HIP devices "
            "(NCCL symmetric memory is unavailable). Disabling symmetric memory."
        )
        declare_resolution(
            server_args, "_handle_symm_mem_device_support", enable_symm_mem=False
        )


def handle_xpu_backends(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.device == "xpu":
        if cfg.sampling_backend is None:
            declare_resolution(
                server_args,
                "_handle_xpu_backends",
                sampling_backend="intel_xpu",
            )
        # Enable the fused qknorm + rope by default as the fused q/k-norm + RoPE kernel is a pure win here.
        if cfg.enable_fused_qk_norm_rope is None:
            declare_resolution(
                server_args,
                "_handle_xpu_backends",
                enable_fused_qk_norm_rope=True,
            )
        # Decode graph is opt-in on XPU: unless the user explicitly set
        # --cuda-graph-backend-decode (or --cuda-graph-config), keep it
        # disabled so the default startup doesn't require graph capture.
        if (Phase.DECODE, "backend") not in server_args._cuda_graph_config_locked:
            declare_resolution(
                server_args,
                "_handle_xpu_backends",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
            )
        elif cfg.cuda_graph_config.decode.backend not in (
            Backend.DISABLED,
            Backend.FULL,
            Backend.BREAKABLE,
        ):
            logger.warning(
                "XPU platform only supports decode backends 'full' and 'breakable'; "
                "disabling unsupported decode backend '%s'.",
                cfg.cuda_graph_config.decode.backend,
            )
            declare_resolution(
                server_args,
                "_handle_xpu_backends",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
            )

        # Prefill graph is also opt-in on XPU unless explicitly configured.
        if (Phase.PREFILL, "backend") not in server_args._cuda_graph_config_locked:
            declare_resolution(
                server_args,
                "_handle_xpu_backends",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
        elif cfg.cuda_graph_config.prefill.backend not in (
            Backend.DISABLED,
            Backend.FULL,
            Backend.BREAKABLE,
        ):
            logger.warning(
                "XPU platform only supports prefill backends 'full' and 'breakable'; "
                "disabling unsupported prefill backend '%s'.",
                cfg.cuda_graph_config.prefill.backend,
            )
            declare_resolution(
                server_args,
                "_handle_xpu_backends",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )


def _disable_sail_unsupported_mhc_paths() -> None:
    """Pin the MHC pre-norm engines SAIL does not implement off.

    The DeepGEMM TF32 pre-norm GEMM and the FlashInfer MHC pre-norm are
    NVIDIA kernels; SAIL serves the pre-norm from its own MHC ops. The model
    reads both switches directly, so they are forced here instead of being
    re-checked at every dispatch site. Only an explicit opt-in is worth a
    warning -- the DeepGEMM one defaults to on, and that default is not a
    choice anybody made.
    """
    for name, var in (
        ("SGLANG_OPT_DEEPGEMM_HC_PRENORM", envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM),
        ("SGLANG_OPT_USE_FLASHINFER_MHC", envs.SGLANG_OPT_USE_FLASHINFER_MHC),
    ):
        if var.get():
            if var.is_set():
                logger.warning("%s is not supported on SAIL; disabling it.", name)
            var.set(False)


def handle_sail_backends(server_args: Any):
    if not get_platform().is_sail:
        return
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.hardware_backend.sail.kernels.kda import configure_pla

    configure_pla()
    _disable_sail_unsupported_mhc_paths()

    if not envs.SGLANG_SAIL_DEEPGEMM_DENSE.is_set():
        envs.SGLANG_SAIL_DEEPGEMM_DENSE.set(True)
    if not envs.SGLANG_SAIL_DEEPGEMM_MOE.is_set():
        envs.SGLANG_SAIL_DEEPGEMM_MOE.set(True)

    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend == "megamoe":
        raise ValueError(
            "SAIL does not support MegaMoE; please use --moe-a2a-backend none."
        )
    valu_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
    mma_enabled = envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
    # The flags are not published yet, so hand the guard the values being
    # resolved. Its hardware half stays with the quant method: probing the device
    # or the DeepGEMM build here would fail before the model is even built.
    from sglang.srt.hardware_backend.sail.quantization.mxfp4 import validate_w4a16_modes

    validate_w4a16_modes(
        valu_enabled,
        mma_enabled,
        runner_backend=cfg.moe_runner_backend,
        a2a_backend=cfg.moe_a2a_backend,
        check_hardware=False,
    )
    # A captured prefill graph pins MLA to the absorbed path, which hands the
    # backend a non-None q_v; the SAIL FA3 interface rejects that argument, so
    # MLA prefill must stay eager on SAIL. DSA models keep their own policy.
    # Decode has no eager escape hatch and is routed off fa3 afterwards, in
    # handle_sail_attention_backend_compatibility.
    if use_mla_backend(server_args) and not is_deepseek_dsa(
        model_config_of(server_args).hf_config
    ):
        declare_resolution(
            server_args,
            "_handle_sail_backends",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )


@register_post_process
def _sail_fa3_qv_fallbacks(view: Any) -> dict:
    """Keep MLA off the SAIL FA3 paths that hand the kernel a q_v.

    The vendor FA3 build only accepts q_v on Hopper. Absorbed MLA decode always
    passes qv=q_nope and, unlike prefill, has no eager route to dodge it, so
    decode can never be fa3; prefill keeps fa3 only while it stays eager and
    non-chunked.
    """
    if not get_platform().is_sail:
        return {}
    from sglang.srt.configs.model_config import is_deepseek_dsa

    overrides = {}
    prefill_backend, decode_backend = attention_backends_of(view)

    # Decode: absorbed MLA decode always passes q_v. DSA models keep their own
    # backend policy (see handle_sail_backends).
    if (
        decode_backend == "fa3"
        and use_mla_backend(view)
        and not is_deepseek_dsa(model_config_of(view).hf_config)
    ):
        logger.warning(
            "On SAIL, fa3 cannot serve MLA decode: absorbed MLA decode passes "
            "q_v, which the SAIL FA3 kernel only supports for Hopper. Falling "
            "back to --decode-attention-backend flashmla; fa3 stays the prefill "
            "backend."
        )
        overrides["decode_attention_backend"] = "flashmla"
        decode_backend = "flashmla"

    # Prefill: a captured prefill graph or a disabled chunked prefix cache pins
    # MLA to the absorbed path, so fa3 prefill survives only while it stays
    # eager.
    if (prefill_backend, decode_backend) != ("fa3", "flashmla"):
        return overrides

    mtp_wo_decode_sam = (
        view.speculative_algorithm is not None
        and view.speculative_attention_mode != "decode"
    )
    prefill_cg_enabled = (
        view.cuda_graph_config is not None
        and view.cuda_graph_config.prefill.backend != Backend.DISABLED
    )
    chunked_prefix_disabled = view.disable_chunked_prefix_cache
    if not (mtp_wo_decode_sam or prefill_cg_enabled or chunked_prefix_disabled):
        return overrides

    reasons = []
    if mtp_wo_decode_sam:
        reasons.append("MTP enabled without --speculative-attention-mode decode")
    if prefill_cg_enabled:
        reasons.append("prefill-phase CUDA graph is not disabled")
    if chunked_prefix_disabled:
        reasons.append("--disable-chunked-prefix-cache is set")
    logger.warning(
        "Unsafe SAIL attention backend combo fa3 prefill + flashmla decode: %s. "
        "Falling back to a unified flashmla backend to avoid 'q_v not support'. "
        "To keep fa3 prefill, use --speculative-attention-mode decode, disable "
        "the prefill CUDA graph, and do not set --disable-chunked-prefix-cache.",
        "; ".join(reasons),
    )
    overrides["prefill_attention_backend"] = "flashmla"
    return overrides


@register_post_process
def _sail_flashmla_fp8_kv_cache_fallback(view: Any) -> dict:
    if not get_platform().is_sail or view.kv_cache_dtype not in (
        "fp8_e4m3",
        "fp8_e5m2",
    ):
        return {}

    prefill_backend, decode_backend = attention_backends_of(view)
    incompatible = []
    if "flashmla" in (prefill_backend, decode_backend):
        incompatible.append("flashmla")
    if view.speculative_draft_attention_backend == "flashmla":
        incompatible.append("draft flashmla")
    if view.dsa_prefill_backend == "flashmla_sparse":
        incompatible.append("flashmla_sparse")
    if not incompatible:
        return {}

    logger.warning(
        "On SAIL, %s does not support --kv-cache-dtype %s. "
        "Falling back to --kv-cache-dtype auto.",
        " and ".join(incompatible),
        view.kv_cache_dtype,
    )
    return {"kv_cache_dtype": "auto"}


def handle_sail_attention_backend_compatibility(server_args: Any):
    if not get_platform().is_sail:
        return

    run_post_process_pass(server_args, _sail_fa3_qv_fallbacks)
    run_post_process_pass(server_args, _sail_flashmla_fp8_kv_cache_fallback)
    cfg = resolved_view(server_args)
    if "fa3" in (
        cfg.attention_backend,
        *attention_backends_of(cfg),
        cfg.speculative_draft_attention_backend,
    ):
        envs.SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD.set(0)


def handle_cpu_backends(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.device == "cpu":
        if cfg.attention_backend is None:
            declare_resolution(
                server_args,
                "_handle_cpu_backends",
                attention_backend=(
                    "torch_native" if is_host_cpu_arm64() else "intel_amx"
                ),
            )
        declare_resolution(
            server_args,
            "_handle_cpu_backends",
            sampling_backend="pytorch",
        )


def handle_hpu_backends(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.device == "hpu":
        declare_resolution(
            server_args,
            "_handle_hpu_backends",
            attention_backend="torch_native",
        )
        declare_resolution(
            server_args,
            "_handle_hpu_backends",
            sampling_backend="pytorch",
        )


def _platform_model_config(server_args: Any):
    # An instance connector has no HF config to build a model config from.
    model_path = resolving_view(server_args).model_path
    if parse_connector_type(model_path) == ConnectorType.INSTANCE:
        return None
    return model_config_of(server_args)


def _is_explicit_input(server_args: Any, name: str) -> bool:
    # An input equal to the field default reads as unset.
    field = next(f for f in record_fields(type(server_args)) if f.name == name)
    if field.default_factory is msgspec.NODEFAULT:
        default = field.default
    else:
        default = field.default_factory()
    return server_args._raw_input[name] != default
