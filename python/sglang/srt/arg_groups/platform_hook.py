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


def handle_ppu_backends(server_args: Any):
    # PPU INT8 MoE / linear layers run on the acext backend. Initialize the
    # acext CUDA path (defaulting it on) and validate the acext version, then
    # size its token limit from the resolved chunked-prefill size.
    if not get_platform().is_sail:
        return
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.sail.acext_utils import (
        check_acext_version_compatibility,
        set_acext_token_limit,
    )

    cfg = resolving_view(server_args)
    if not envs.SGLANG_SAIL_USE_ACEXT_CUDA.is_set():
        envs.SGLANG_SAIL_USE_ACEXT_CUDA.set(True)
    if envs.SGLANG_SAIL_USE_ACEXT_CUDA.get():
        check_acext_version_compatibility()
    # deep gemm init
    if not envs.SGLANG_SAIL_DEEPGEMM_DENSE.is_set():
        envs.SGLANG_SAIL_DEEPGEMM_DENSE.set(True)
    if not envs.SGLANG_SAIL_DEEPGEMM_MOE.is_set():
        envs.SGLANG_SAIL_DEEPGEMM_MOE.set(True)
    # DSA FlashMLA decode compute stays non-FP8 on PPU by default.
    if not envs.SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8.is_set():
        envs.SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8.set(False)
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if is_deepseek_dsa(model_config_of(server_args).hf_config):
        if cfg.dsa_decode_backend is None:
            declare_resolution(
                server_args,
                "_handle_ppu_backends",
                dsa_decode_backend="flashmla_kv",
            )
            logger.info(
                "PPU fa3 does not support q_v; defaulting the DSA decode "
                "backend to flashmla_kv."
            )
        elif cfg.dsa_decode_backend == "fa3":
            raise ValueError(
                "--dsa-decode-backend fa3 is not supported on PPU: the fa3 "
                'vendor library rejects q_v ("q_v is only supported for '
                'Hopper GPUs") and the DSA fa3 decode path requires it. Use '
                "--dsa-decode-backend flashmla_kv instead (the PPU default)."
            )
    # Read the alias before testing whether the canonical variable is set.
    envs.SGLANG_SAIL_PLA_CUDA.get()
    if not envs.SGLANG_SAIL_PLA_CUDA.is_set():
        envs.SGLANG_SAIL_PLA_CUDA.set(True)
    # Disable DeepSeek-V4 topk_v2 on PPU by default.
    if not envs.SGLANG_OPT_USE_TOPK_V2.is_set():
        envs.SGLANG_OPT_USE_TOPK_V2.set(False)
    # K3's Blackwell-specific fused paths cannot run on PPU. Keep the
    # flags false so an explicit environment setting cannot re-enable them.
    # SGLANG_K3_FUSED_FRONT stays at its default (True): the PPU W4A16
    # MMA/fused-MoE path relies on the fused MoE front.
    for field in (
        envs.SGLANG_K3_AR_FUSION,
        envs.SGLANG_K3_SP_COLLECTIVE,
        envs.SGLANG_K3_SP_ATTN_RES,
    ):
        field.set(False)
    # Disable shared experts fusion for mxfp4 and mixed_precision_w4: those
    # models use a different quant method for routed experts and shared
    # experts, so the fused shared-expert path cannot run.
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.configs.quant_utils import get_quantization_config

    quant_method = get_quantization_config(model_config_of(server_args).hf_config)
    if quant_method in ("mxfp4", "mixed_precision_w4"):
        declare_resolution(
            server_args,
            "_handle_ppu_backends",
            disable_shared_experts_fusion=True,
        )
        logger.info(
            f"{quant_method} model uses different quant method for routed experts and shared experts. --disable-shared-experts-fusion is automatically set."
        )
    # Disable custom allreduce by default on PPU (use pccl allreduce for perf).
    if not cfg.disable_custom_all_reduce:
        declare_resolution(
            server_args,
            "_handle_ppu_backends",
            disable_custom_all_reduce=True,
        )
        logger.info(
            "Disable custom allreduce and use pccl allreduce on ppu for better perf."
        )
    if cfg.chunked_prefill_size is not None:
        set_acext_token_limit(
            acext_num_tokens=int(cfg.chunked_prefill_size * 0.5),
        )


def handle_hardware_runtime_validation(server_args: Any):
    # `server_args` is accepted, not read: every resolution-hook step takes
    # it, uniformly, so `run_hook` never has to special-case an arity. The
    # check below is intentionally independent of `server_args.device`:
    # setting SGLANG_USE_MLX opts into the MLX backend and must fail
    # immediately if the environment cannot honor that request. With the
    # flag unset, use_mlx() remains lazy and does not import MLX.
    use_mlx()


def handle_npu_backends(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.device == "npu":
        from sglang.srt.hardware_backend.npu.utils import set_default_server_args

        set_default_server_args(server_args)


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


def handle_sail_backends(server_args: Any):
    if not get_platform().is_sail:
        return
    from sglang.srt.configs.model_config import is_deepseek_dsa

    cfg = resolving_view(server_args)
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
    if (
        get_platform().device_sm == 89
        and view.kv_cache_dtype == "fp8_e4m3"
        and attention_backends_of(view) == ("dsa", "dsa")
        and view.dsa_prefill_backend == view.dsa_decode_backend == "flashmla_sparse_q8"
    ):
        return {}

    prefill_backend, decode_backend = attention_backends_of(view)
    # Sparse FlashMLA prefill + FlashMLA KV decode: the sparse kernel only
    # consumes bf16, and the framework dequantizes the fp8 prefix KV
    # (dequantize_k_cache_paged_dsa) in front of it while the pool itself is
    # still written as fp8 (quantize on write). The capacity win survives
    # and the decode phase uses the fp8-capable KV kernel, so this
    # combination is supported and must not be forced back to
    # compute-dtype KV.
    # Four restrictions keep the exemption to what is actually validated:
    #  * Both phases really run DSA. The sub-backend flags below only pick
    #    kernels inside the DSA backend; with a non-DSA phase (e.g.
    #    --attention-backend triton --prefill-attention-backend dsa) the
    #    decode would run a kernel that asserts the fp8 DSA store is off
    #    (MLATokenToKVPool.set_kv_buffer), so it must still fall back.
    #  * device_sm == 89. Above SM89 the k-pool tail route can hand the
    #    sparse prefill to another kernel (_resolve_kpool_tail_backend maps
    #    sm_10x to trtllm and sm_9x to fa3), which is a different,
    #    unvalidated path for an fp8-stored pool.
    #  * --enable-mixed-chunk off. A mixed batch is not an EXTEND batch, so
    #    get_topk_transform_method() keeps it on PAGED top-k and the fp8
    #    prefix dequant -- which only lives in the RAGGED branch -- never
    #    runs; the bf16-only sparse kernel would be handed the fp8 pool.
    #  * --enable-hisparse off. The HiSparse backend whitelist is keyed on
    #    the KV dtype (flashmla_sparse is only allowed for compute-dtype
    #    KV), and that validation runs after this pass, so keeping fp8 here
    #    would turn a working HiSparse deployment into a startup error.
    # The Q8KV8 sparse prefill backend casts q and KV to fp8 per call and
    # reads a bf16 or fp8_e4m3 pool by design (see
    # _validate_flashmla_sparse_q8_backend), so it shares the sparse path
    # above and must stay exempt too: otherwise an explicit
    # --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend flashmla_sparse_q8
    # is still downgraded to auto whenever the decode backend is a
    # flashmla one, which is how the 0.5.21 line runs fp8 KV + q8.
    # PD-multiplexing prefills run SPLIT_PREFILL batches, which bypass the
    # RAGGED dequant path this exemption was validated on (same shape as
    # mixed-chunk), so it stays out. The packed-fp8 quantize/dequant
    # kernels also only support a 64-wide rope layout, so configurations
    # with any other qk_rope_head_dim (e.g. 128) keep the bf16 fallback
    # instead of crashing on the first KV write.
    if (
        view.kv_cache_dtype == "fp8_e4m3"
        and get_platform().device_sm == 89
        and (prefill_backend, decode_backend) == ("dsa", "dsa")
        and not getattr(view, "enable_mixed_chunk", False)
        and not getattr(view, "enable_hisparse", False)
        and not getattr(view, "enable_pdmux", False)
        and getattr(model_config_of(view).hf_config, "qk_rope_head_dim", None) == 64
        and view.dsa_prefill_backend in ("flashmla_sparse", "flashmla_sparse_q8")
        and view.dsa_decode_backend == "flashmla_kv"
        # The draft-flashmla incompatibility below stays in force: SailFlashMLA
        # rejects fp8 KV, so an exempt target pair must not keep fp8 when the
        # EAGLE/NextN draft runs flashmla on the inherited pool.
        and getattr(view, "speculative_draft_attention_backend", None) != "flashmla"
    ):
        return {}
    incompatible = []
    if "flashmla" in (prefill_backend, decode_backend):
        incompatible.append("flashmla")
    if view.speculative_draft_attention_backend == "flashmla":
        incompatible.append("draft flashmla")
    dsa_flashmla = ("flashmla_sparse", "flashmla_kv", "flashmla_auto")
    if "dsa" in (prefill_backend, decode_backend) and (
        view.dsa_prefill_backend in dsa_flashmla
        or view.dsa_decode_backend in dsa_flashmla
    ):
        # Only the validated sparse pair reads stored E4M3 directly. Other
        # combinations retain compute-dtype KV until their prefix paths adapt.
        supported = (
            get_platform().device_sm >= 89
            and view.kv_cache_dtype == "fp8_e4m3"
            and view.dsa_prefill_backend == view.dsa_decode_backend == "flashmla_kv"
        )
        if not supported:
            incompatible.append("DSA FlashMLA backend combination")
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
