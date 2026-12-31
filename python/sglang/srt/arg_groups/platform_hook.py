# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the per-platform backend defaults."""

from __future__ import annotations

import logging
import os
from typing import Any

from sglang.kernels.arch import current_arch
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
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import get_platform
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
    if cfg.elastic_ep_backend is not None:
        raise NotImplementedError("MLU elastic EP is not supported yet.")
    if cfg.enable_hierarchical_cache:
        raise NotImplementedError(
            "MLU does not support HiCache (--enable-hierarchical-cache) yet."
        )
    if cfg.disaggregation_mode == "decode":
        if (
            cfg.disaggregation_decode_enable_offload_kvcache
            or cfg.disaggregation_decode_retraction_backup == "host_pool"
        ):
            raise NotImplementedError(
                "MLU does not support decode KV offload or host-pool retraction yet."
            )
        if cfg.disaggregation_decode_retraction_backup is None:
            # Otherwise the cache builder can select a HiCache host pool for MHA.
            declare_resolution(
                server_args,
                "handle_mlu_backends",
                disaggregation_decode_retraction_backup="cpu_tensor",
            )
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if is_deepseek_dsa(model_config_of(server_args).hf_config):
        import torch

        if cfg.speculative_algorithm is not None:
            raise NotImplementedError(
                "MLU DSA does not support speculative decoding yet."
            )

        if model_config_of(server_args).dtype != torch.bfloat16:
            raise NotImplementedError("MLU DSA requires BF16 model dtype.")
        if getattr(model_config_of(server_args), "has_attention_sinks", False):
            raise NotImplementedError("MLU DSA does not support attention sinks.")
        for option, default in (
            ("dsa_prefill_backend", None),
            ("dsa_decode_backend", None),
            ("dsa_paged_mqa_logits_backend", "auto"),
            ("dsa_topk_backend", "sgl-kernel"),
        ):
            if getattr(cfg, option) != default:
                expected = "unset" if default is None else repr(default)
                raise ValueError(
                    f"MLU DSA uses TMO kernels; --{option.replace('_', '-')} "
                    f"must be {expected}."
                )
        if cfg.attention_backend is None:
            declare_resolution(
                server_args, "handle_mlu_backends", attention_backend="mlu"
            )
        if cfg.page_size is None:
            declare_resolution(server_args, "handle_mlu_backends", page_size=64)
        for option in ("enable_mixed_chunk", "enable_hisparse"):
            if getattr(cfg, option, False):
                raise NotImplementedError(f"MLU DSA does not support {option} yet.")
        if cfg.disaggregation_mode != "null":
            raise NotImplementedError(
                "MLU DSA disaggregated serving is not supported yet."
            )
        from sglang.srt.configs.dots3 import Dots3Config
        from sglang.srt.configs.model_config import get_dsa_config

        dsa_config = get_dsa_config(model_config_of(server_args).hf_config)
        if isinstance(dsa_config, Dots3Config):
            raise NotImplementedError("MLU does not support Dots3 with DSA and SWA.")
    handle_mlu_speculative_defaults(server_args)
    handle_mlu_graph_defaults(server_args)
    if cfg.quantization is not None:
        raise NotImplementedError(
            "MLU inference currently requires unquantized weights."
        )
    if cfg.sampling_backend is None:
        declare_resolution(
            server_args, "handle_mlu_backends", sampling_backend="pytorch"
        )
    if cfg.sampling_backend != "pytorch":
        raise ValueError("MLU inference requires the pytorch sampling backend.")
    if cfg.page_size is None:
        declare_resolution(server_args, "handle_mlu_backends", page_size=16)
    # MLU does not support CustomAllReduce.
    declare_resolution(
        server_args, "handle_mlu_backends", disable_custom_all_reduce=True
    )


def handle_mlu_graph_defaults(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    if cfg.speculative_algorithm is None:
        _apply_mlu_graph_compatibility(server_args)
        return

    # Speculative prefill stays eager. Triton also requires eager decode.
    use_triton = attention_backends_of(cfg) == ("triton", "triton")
    graph_config = cfg.cuda_graph_config
    for phase in Phase.ALL if use_triton else (Phase.PREFILL,):
        graph_config = with_phase(graph_config, phase, backend=Backend.DISABLED)
    if graph_config != cfg.cuda_graph_config:
        declare_resolution(
            server_args, "handle_mlu_graph_defaults", cuda_graph_config=graph_config
        )
    if use_triton and not cfg.disable_cuda_graph:
        declare_resolution(
            server_args, "handle_mlu_graph_defaults", disable_cuda_graph=True
        )


def handle_mlu_graph_backend_compatibility(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    if cfg.device != "mlu" or cfg.speculative_algorithm is None:
        return

    # Model defaults can select Triton. Apply its eager policy before
    # checking options that only matter when graphs are enabled.
    handle_mlu_graph_defaults(server_args)
    _apply_mlu_graph_compatibility(server_args)


def _apply_mlu_graph_compatibility(server_args: Any) -> None:
    cfg = resolving_view(server_args)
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
            server_args,
            "_apply_mlu_graph_compatibility",
            cuda_graph_config=graph_config,
        )


def handle_mlu_speculative_defaults(server_args: Any) -> None:
    if resolving_view(server_args).speculative_algorithm is None:
        return

    from sglang.srt.hardware_backend.mlu.speculative.config import (
        set_speculative_defaults,
    )

    set_speculative_defaults(server_args)


def handle_mlu_attention_backend_compatibility(server_args: Any):
    """Validate MLU attention compatibility after model and backend defaults resolve."""
    cfg = resolving_view(server_args)
    if cfg.device != "mlu":
        return
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if cfg.enable_prefill_cp:
        if is_deepseek_dsa(model_config_of(server_args).hf_text_config):
            raise NotImplementedError(
                "MLU DSA does not support prefill context parallelism yet "
                "(--enable-prefill-cp)."
            )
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
    if cfg.kv_cache_dtype == "int8":
        if prefill_backend != "mlu":
            raise ValueError(
                "--kv-cache-dtype int8 requires the mlu attention backend on MLUs."
            )
        if cfg.disaggregation_mode != "null":
            raise NotImplementedError(
                "MLU INT8 KV cache does not support PD disaggregation yet."
            )
    model = model_config_of(server_args)
    if is_deepseek_dsa(model.hf_config) and prefill_backend != "mlu":
        raise NotImplementedError("MLU DSA requires the mlu attention backend.")
    use_hnd = prefill_backend == "mlu"
    if (
        use_hnd
        and cfg.disaggregation_mode != "null"
        and not use_mla_backend(server_args)
    ):
        raise NotImplementedError(
            "MLU HND KV cache does not support PD disaggregation yet."
        )
    if (
        envs.SGLANG_USE_HND_KVCACHE.is_set()
        and envs.SGLANG_USE_HND_KVCACHE.get() != use_hnd
    ):
        # The HND setting only applies to MHA/GQA.
        if not use_mla_backend(server_args):
            raise ValueError(
                f"MLU MHA attention backend {prefill_backend!r} "
                f"requires SGLANG_USE_HND_KVCACHE={int(use_hnd)}."
            )
    if prefill_backend == "mlu":
        import torch

        from sglang.srt.configs.model_config import _get_and_verify_dtype

        dtype = _get_and_verify_dtype(model.hf_text_config, cfg.dtype)
        if dtype == torch.float32:
            raise ValueError("MLU attention does not support float32.")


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
        # Decode uses the global default ('full') on XPU; reject unsupported backends.
        if cfg.cuda_graph_config.decode.backend not in (
            Backend.DISABLED,
            Backend.FULL,
        ):
            raise ValueError(
                "XPU decode graph only supports 'full', got "
                f"'{cfg.cuda_graph_config.decode.backend}'"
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


def handle_xpu_attention_backend_compatibility(server_args: Any):
    cfg = resolved_view(server_args)
    if cfg.device != "xpu":
        return

    graph_config = cfg.cuda_graph_config
    if not (
        graph_config is not None
        and graph_config.decode.backend != Backend.DISABLED
        and (Phase.DECODE, "backend")
        not in getattr(server_args, "_cuda_graph_config_locked", ())
        and "intel_xpu" in attention_backends_of(cfg)
    ):
        return

    model_config = model_config_of(server_args)
    disable_reason = None
    if cfg.dcp_size > 1:
        disable_reason = "DCP"
    elif getattr(model_config, "is_encoder_decoder", False):
        disable_reason = "encoder-decoder attention"
    elif not use_mla_backend(server_args) and cfg.page_size == 1:
        disable_reason = "MHA page_size=1"

    if disable_reason:
        logger.info(
            "Disabling XPU decode graph for %s because this configuration "
            "requires the Eager attention path.",
            disable_reason,
        )
        declare_resolution(
            server_args,
            "handle_xpu_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                graph_config, Phase.DECODE, backend=Backend.DISABLED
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
    for var in (
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM,
        envs.SGLANG_OPT_USE_FLASHINFER_MHC,
    ):
        if var.get():
            if var.is_set():
                logger.warning("%s is not supported on SAIL; disabling it.", var.name)
            var.set(False)


def handle_sail_backends(server_args: Any):
    if not get_platform().is_sail:
        return
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.hardware_backend.sail.kernels.kda import configure_pla

    configure_pla()
    _disable_sail_unsupported_mhc_paths()

    envs.SGLANG_SAIL_DEEPGEMM_DENSE.set_if_unset(True)
    envs.SGLANG_SAIL_DEEPGEMM_MOE.set_if_unset(True)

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
        if cfg.linear_attn_backend == "triton" and not is_host_cpu_arm64():
            declare_resolution(
                server_args,
                "_handle_cpu_backends",
                linear_attn_backend="intel_amx",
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
