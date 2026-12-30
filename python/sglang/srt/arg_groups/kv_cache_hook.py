# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for KV-cache dtype and pool compatibility."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    ep_offset_joiner_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.configs.hybrid_arch import mambaish_config, tracks_exact_state_depth
from sglang.srt.configs.inkling2 import INKLING2_ARCHS
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv_cache_dtype import (
    _INDEXER_KV_CACHE_DTYPE_TO_QUANT_MODE,
    KV_CACHE_DTYPE_SKIP_SLIDING_WINDOW,
    QUANT_MODE_MXFP4,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
    mxfp8_kv_via_bf16,
)
from sglang.srt.mem_cache.platform_kv_cache_dtype import (
    registered_kv_cache_storage_dtype,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.device import (
    get_device_sm,
    local_worker_gpu_id,
    local_worker_rank_ranges,
)

logger = logging.getLogger(__name__)

_NVFP4_PREFILL_BACKEND = {
    "fp8_e4m3": "flashinfer",
    "nvfp4": "trtllm_mha",
}
_NVFP4_PREFILL_DEQUANT_DTYPE = {
    backend: dtype for dtype, backend in _NVFP4_PREFILL_BACKEND.items()
}


def handle_nvfp4_prefill_kv_dequant_dtype(server_args: Any) -> None:
    """Resolve the public prefill dequantization dtype to attention backends."""

    cfg = resolving_view(server_args)
    requested_dtype = cfg.prefill_kv_cache_dequant_dtype
    if cfg.kv_cache_dtype != "nvfp4":
        if requested_dtype != "auto":
            raise ValueError(
                "--prefill-kv-cache-dequant-dtype applies only with "
                "--kv-cache-dtype=nvfp4."
            )
        return

    # NVFP4 decode runs only on trtllm_mha, which is not batch-invariant. This
    # runs after the deterministic backend check, so reject the combination here
    # rather than silently switching decode to trtllm_mha.
    if cfg.enable_deterministic_inference:
        raise ValueError(
            "--kv-cache-dtype=nvfp4 does not support deterministic inference "
            "(--enable-deterministic-inference or --rl-on-policy-target): NVFP4 "
            "decode requires trtllm_mha, which is not batch-invariant. Use "
            "--kv-cache-dtype fp8_e4m3 or auto."
        )

    if requested_dtype == "auto":
        explicit_backend = cfg.prefill_attention_backend or cfg.attention_backend
        if explicit_backend in _NVFP4_PREFILL_DEQUANT_DTYPE:
            requested_dtype = _NVFP4_PREFILL_DEQUANT_DTYPE[explicit_backend]
        else:
            if explicit_backend is not None:
                raise ValueError(
                    "NVFP4 prefill supports an FP8 E4M3 workspace or native "
                    f"NVFP4, but backend {explicit_backend!r} provides neither."
                )
            requested_dtype = "nvfp4" if get_platform().is_sm100 else "fp8_e4m3"

    if requested_dtype == "nvfp4" and not get_platform().is_sm100:
        raise ValueError(
            "Native NVFP4 prefill currently requires SM100; use "
            "--prefill-kv-cache-dequant-dtype=fp8_e4m3 on this platform."
        )

    target_prefill_backend = _NVFP4_PREFILL_BACKEND[requested_dtype]
    explicit_prefill_backend = cfg.prefill_attention_backend
    if (
        explicit_prefill_backend is not None
        and explicit_prefill_backend != target_prefill_backend
    ):
        raise ValueError(
            f"--prefill-kv-cache-dequant-dtype={requested_dtype} requires prefill "
            f"backend {target_prefill_backend!r}, but "
            f"--prefill-attention-backend={explicit_prefill_backend!r} was set. "
            "Remove the backend option and select the KV dtype only."
        )

    explicit_decode_backend = cfg.decode_attention_backend
    if explicit_decode_backend not in (None, "trtllm_mha"):
        raise ValueError(
            "NVFP4 decode requires --decode-attention-backend=trtllm_mha; got "
            f"{explicit_decode_backend!r}. Remove the backend option; NVFP4 "
            "selects the supported decode implementation automatically."
        )

    updates = {
        "prefill_attention_backend": target_prefill_backend,
        "decode_attention_backend": "trtllm_mha",
    }
    if cfg.prefill_kv_cache_dequant_dtype == "auto":
        updates["prefill_kv_cache_dequant_dtype"] = requested_dtype
    declare_resolution(server_args, "_handle_nvfp4_prefill_kv_dequant_dtype", **updates)
    logger.info(
        "NVFP4 prefill dequant dtype: %s; prefill input: %s; decode input: nvfp4.",
        requested_dtype,
        requested_dtype,
    )


def handle_manifold_kv_cache_compatibility(server_args: Any) -> None:
    """Resolve ManifoldKV dtypes (`manifold_2b2b`, `manifold_s4d_2b2b`,
    `manifold_4b_s4d2b`, `manifold_4b4b`, `manifold_5b5b_fp16`) to the `manifold`
    attention backend and 64-token pages (or 16-token Causal Anchor-Pages when
    requested)."""
    from sglang.srt.layers.attention.manifold.format import (
        ANCHOR_PAGE_SIZE,
        is_anchor_page_16_enabled,
    )

    cfg = resolving_view(server_args)
    kv_cache_dtype = cfg.kv_cache_dtype
    if not (isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("manifold_")):
        return
    if use_mla_backend(server_args):
        raise ValueError(
            f"--kv-cache-dtype={kv_cache_dtype} does not support MLA models."
        )
    if cfg.enable_unified_memory:
        raise ValueError(
            f"--kv-cache-dtype={kv_cache_dtype} does not currently support "
            "--enable-unified-memory."
        )
    for flag_name, val in (
        ("--attention-backend", cfg.attention_backend),
        ("--prefill-attention-backend", cfg.prefill_attention_backend),
        ("--decode-attention-backend", cfg.decode_attention_backend),
    ):
        if val not in (None, "manifold"):
            raise ValueError(
                f"--kv-cache-dtype={kv_cache_dtype} requires the 'manifold' "
                f"attention backend, but {flag_name}={val!r} was set."
            )
    updates: dict[str, Any] = {
        "attention_backend": "manifold",
        "prefill_attention_backend": "manifold",
        "decode_attention_backend": "manifold",
    }
    anchor16 = is_anchor_page_16_enabled() or cfg.page_size == ANCHOR_PAGE_SIZE
    if anchor16:
        if cfg.page_size is None or cfg.page_size != ANCHOR_PAGE_SIZE:
            if cfg.page_size is not None and cfg.page_size != 1:
                logger.warning(
                    "ManifoldKV Causal Anchor-Page mode uses page_size=%d; "
                    "overriding page_size=%d to %d.",
                    ANCHOR_PAGE_SIZE,
                    cfg.page_size,
                    ANCHOR_PAGE_SIZE,
                )
            updates["page_size"] = ANCHOR_PAGE_SIZE
    elif cfg.page_size is None or cfg.page_size < 64 or cfg.page_size % 64 != 0:
        if cfg.page_size is not None and cfg.page_size != 1:
            logger.warning(
                "ManifoldKV requires page_size to be a multiple of 64 (or 16 for "
                "Causal Anchor-Pages); overriding page_size=%d to 64.",
                cfg.page_size,
            )
        updates["page_size"] = 64
    declare_resolution(
        server_args, "_handle_manifold_kv_cache_compatibility", **updates
    )


def handle_mxfp8_kv_cache_compatibility(server_args: Any) -> None:
    """MXFP8 KV cache runs on SM100+ (Blackwell) and, for Inkling 2, on SM90
    through a BF16 copy of the cache for prefill."""
    cfg = resolving_view(server_args)
    if cfg.kv_cache_dtype != "mxfp8":
        return
    platform = get_platform()
    if not (platform.is_blackwell or platform.is_sm90):
        raise ValueError(
            "--kv-cache-dtype mxfp8 requires an SM90 (Hopper) or SM100+ "
            "(Blackwell) GPU."
        )
    # On SM90 only Inkling 2's relative-bias decode kernel reads MXFP8 pages.
    if platform.is_sm90:
        architectures = model_config_of(server_args).hf_config.architectures or ()
        if not any(arch in INKLING2_ARCHS for arch in architectures):
            raise ValueError(
                "--kv-cache-dtype mxfp8 on SM90 (Hopper) supports only Inkling 2 "
                "models."
            )
    # The SM90 / SM120 kernels read the per-layer pools' interleaved scales; the
    # unified pool stores them token-major.
    if mxfp8_kv_via_bf16(platform=platform) and cfg.enable_unified_memory:
        raise ValueError(
            f"--kv-cache-dtype mxfp8 on SM{platform.device_sm} does not support "
            "--enable-unified-memory."
        )


def handle_platform_kv_cache_dtype_compatibility(server_args: Any) -> None:
    """A platform-registered KV cache dtype has no in-tree implementation."""
    cfg = resolving_view(server_args)
    kv_cache_dtype = cfg.kv_cache_dtype
    if registered_kv_cache_storage_dtype(kv_cache_dtype) is None:
        return
    platform = (
        f"{type(current_platform).__name__} (device {current_platform.device_name!r})"
    )
    if not (
        current_platform.is_out_of_tree()
        and current_platform.supports_kv_cache_dtype(kv_cache_dtype)
    ):
        raise ValueError(
            f"--kv-cache-dtype {kv_cache_dtype} is not supported by {platform}: "
            "it is registered by a platform plugin, has no in-tree implementation, "
            "and this platform does not declare support for it. Choose another "
            "--kv-cache-dtype, or use the platform that provides it."
        )
    # Core's KV transfer slices pages per head and its host pools copy the
    # in-tree per-head layout; neither preserves a platform's packed pages.
    unsupported = [
        flag
        for flag, enabled in (
            ("--disaggregation-mode", cfg.disaggregation_mode != "null"),
            ("--enable-hierarchical-cache", cfg.enable_hierarchical_cache),
            ("--enable-lmcache", cfg.enable_lmcache),
        )
        if enabled
    ]
    if unsupported:
        raise ValueError(
            f"--kv-cache-dtype {kv_cache_dtype} on {platform} does not support "
            f"{', '.join(unsupported)}: PD transfer and the host KV pools assume "
            "the in-tree per-head KV layout. Disable them or choose another "
            "--kv-cache-dtype."
        )


def handle_int8_kv_cache_compatibility(server_args: Any) -> None:
    """On Ascend, ``--kv-cache-dtype int8`` stores the DSA MLA KV as the packed record
    (INT8 latent | BF16 rope | per-tile scales) that arch35 stores in FP8.
    Readers without a packed path are rejected when the pool is built, for
    either dtype. This check handles the constraints specific to INT8.

    On Cambricon MLUs, MHA and GQA use separate FP32 scales for K and V per
    token and local KV head. MLA uses one FP32 scale per token for the
    combined latent and RoPE row. The MLU attention backend and KV pool
    validate the cache layout.
    """
    cfg = resolving_view(server_args)
    if cfg.kv_cache_dtype != "int8":
        return
    platform = get_platform()
    if platform.is_mlu and cfg.device == "mlu":
        return
    if not platform.is_npu:
        raise ValueError(
            "--kv-cache-dtype int8 requires an Ascend NPU or Cambricon MLU."
        )

    import torch
    from sglang.srt.configs.model_config import is_deepseek_dsa

    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config
    if not is_deepseek_dsa(hf_config):
        raise ValueError(
            "--kv-cache-dtype int8 stores the packed DSA MLA record, which only "
            "DSA sparse attention reads back; "
            f"{hf_config.architectures[0]} is not a DSA model. Use "
            "--kv-cache-dtype bf16 or auto."
        )
    rope_dim = model_config.qk_rope_head_dim
    if rope_dim not in (0, 64):
        raise ValueError(
            "--kv-cache-dtype int8 needs a DSA model with qk_rope_head_dim "
            f"0 or 64; this model has qk_rope_head_dim={rope_dim}. "
            "Use --kv-cache-dtype bf16 or auto."
        )
    if model_config.dtype != torch.bfloat16:
        raise ValueError(
            "--kv-cache-dtype int8 needs a bfloat16 model dtype: the packed "
            "record stores its RoPE in BF16 and is read with a BF16 query; got "
            f"{model_config.dtype}. Use --dtype bfloat16, or --kv-cache-dtype "
            "bf16 or auto."
        )
    if rope_dim == 0 and envs.SGLANG_NPU_USE_MLAPO.get():
        raise ValueError(
            "RoPE0 with --kv-cache-dtype int8 requires the regular KV writer. "
            "Unset SGLANG_NPU_USE_MLAPO to use the compact INT8 record."
        )


def handle_kv4_compatibility(server_args: Any) -> None:
    """Check FP4 KV cache compatibility with the attention backend"""

    cfg = resolving_view(server_args)

    if cfg.kv_cache_dtype == "mxfp4":
        if not get_platform().is_npu:
            raise ValueError("--kv-cache-dtype mxfp4 requires an Ascend NPU.")

        from sglang.srt.configs.model_config import is_deepseek_dsa

        model_config = model_config_of(server_args)
        if (
            not is_deepseek_dsa(model_config.hf_config)
            or mambaish_config(model_config) is not None
        ):
            raise ValueError("--kv-cache-dtype mxfp4 requires a non-hybrid DSA model.")
        if cfg.dcp_size > 1:
            raise ValueError(
                "--kv-cache-dtype mxfp4 is not supported with --dcp-size > 1."
            )

    if "fp4_e4m3_block16" in (
        cfg.kv_cache_dtype,
        cfg.speculative_draft_kv_cache_dtype,
    ):
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

        if not is_qwen_qsa(model_config_of(server_args).hf_config):
            raise ValueError(
                "--kv-cache-dtype=fp4_e4m3_block16 is only read by the compressed "
                "QSA backend (Qwen4-Exp)."
            )
        return

    if cfg.kv_cache_dtype not in ("nvfp4", "fp4_mx_block16"):
        return

    uses_mla = use_mla_backend(server_args)
    prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
    attention_backend = resolved_view(server_args).attention_backend

    if get_platform().is_cuda:
        if cfg.kv_cache_dtype == "nvfp4" and not (
            get_platform().is_sm100 or get_platform().is_sm120
        ):
            raise RuntimeError(
                "--kv-cache-dtype=nvfp4 requires Blackwell SM100 or SM120. "
                "Use --kv-cache-dtype=fp4_mx_block16 for the block-size-16 FP4 recipe."
            )
        if cfg.enable_unified_memory:
            raise ValueError(
                "FP4 KV cache does not yet support --enable-unified-memory: "
                "the unified MHA pool does not allocate FP4 block scales or "
                "the prefill dequant workspace."
            )

        # SM100 trtllm_mha owns physical, kernel-native NVFP4 scales. The
        # transfer and host-tier pools do not preserve that layout yet. Keep
        # these combinations fail-fast while allowing target verification to
        # reuse the same monolithic cache and GenMHA kernels.
        uses_sm100_trtllm_nvfp4 = (
            cfg.kv_cache_dtype == "nvfp4"
            and get_platform().is_sm100
            and "trtllm_mha" in (prefill_backend, decode_backend)
        )
        uses_mixed_nvfp4 = (
            cfg.kv_cache_dtype == "nvfp4"
            and prefill_backend == "flashinfer"
            and decode_backend == "trtllm_mha"
        )
        uses_sm100_mixed_nvfp4 = uses_sm100_trtllm_nvfp4 and uses_mixed_nvfp4
        speculative_algorithm = (
            cfg.speculative_algorithm.upper()
            if cfg.speculative_algorithm is not None
            else None
        )
        supported_native_spec_algorithms = {
            "EAGLE",
            "EAGLE3",
            "NEXTN",
            "NGRAM",
        }
        if uses_sm100_trtllm_nvfp4 and speculative_algorithm in (
            "DFLASH",
            "DSPARK",
        ):
            # These workers commit only a prefix of a dense candidate block
            # through set_kv_buffer_prefix_valid(). That specialized writer
            # does not produce GenMHA's physical K/V scale layout yet.
            raise ValueError(
                "SM100 native NVFP4 speculative decoding does not yet support "
                f"{speculative_algorithm}; use EAGLE/NEXTN or NGRAM."
            )
        if (
            uses_sm100_trtllm_nvfp4
            and speculative_algorithm is not None
            and speculative_algorithm not in supported_native_spec_algorithms
        ):
            # Do not silently treat STANDALONE, FROZEN_KV_MTP, or a custom
            # plugin algorithm as EAGLE. Their draft/cache-commit contracts may
            # differ, and none currently has native-layout coverage here.
            raise ValueError(
                "SM100 native NVFP4 speculative decoding supports EAGLE, "
                "EAGLE3, NEXTN, and breadth-1 NGRAM; got "
                f"{speculative_algorithm}."
            )
        if (
            uses_sm100_trtllm_nvfp4
            and speculative_algorithm == "NGRAM"
            and cfg.speculative_ngram_max_bfs_breadth != 1
        ):
            # TRT-LLM MHA's target-verify metadata supports a linear chain
            # only. NGRAM defaults to a breadth-10 tree, so reject that default
            # explicitly rather than reaching the later generic paged-backend
            # assertion with a misleading compatibility message.
            raise ValueError(
                "SM100 native NVFP4 NGRAM speculative decoding requires "
                "--speculative-ngram-max-bfs-breadth=1 because trtllm_mha "
                "supports linear target verification only; got "
                f"{cfg.speculative_ngram_max_bfs_breadth}."
            )
        uses_draft_model = speculative_algorithm not in (None, "NGRAM")
        if uses_sm100_trtllm_nvfp4 and uses_draft_model:
            # A draft worker owns another physical KV pool. It cannot inherit a
            # target-only hybrid pair: draft-extend would then select the
            # prefill child even though the draft pool and its block scales use
            # the native GenMHA layout. Give every draft phase one layout and
            # one backend, including prefill-graph capture and multi-step
            # decode. This also covers explicit hybrid target configurations,
            # for which the model-default hook intentionally does not choose a
            # draft backend.
            draft_backend = cfg.speculative_draft_attention_backend
            if draft_backend is None:
                logger.warning(
                    "SM100 native NVFP4 speculative decoding uses trtllm_mha "
                    "for the draft worker."
                )
                declare_resolution(
                    server_args,
                    "_handle_kv4_compatibility",
                    speculative_draft_attention_backend="trtllm_mha",
                )
            elif draft_backend != "trtllm_mha":
                raise ValueError(
                    "SM100 native NVFP4 speculative decoding requires "
                    "--speculative-draft-attention-backend=trtllm_mha so the "
                    "draft worker consumes its physical NVFP4 KV layout; got "
                    f"{draft_backend!r}."
                )
        if (
            uses_sm100_mixed_nvfp4
            and cfg.speculative_algorithm is not None
            and cfg.speculative_attention_mode == "prefill"
        ):
            # FlashInfer prefill reads a transient FP8 dequant workspace. Its
            # host-built page layout cannot be refreshed inside a target-verify
            # CUDA graph, whereas the decode child consumes the physical NVFP4
            # cache directly for both eager and graph execution.
            logger.warning(
                "SM100 mixed NVFP4 speculative decoding routes target verify "
                "to trtllm_mha; overriding --speculative-attention-mode=prefill "
                "to decode."
            )
            declare_resolution(
                server_args,
                "_handle_kv4_compatibility",
                speculative_attention_mode="decode",
            )
        if uses_sm100_trtllm_nvfp4 and cfg.disaggregation_mode != "null":
            raise ValueError(
                "SM100 native NVFP4 with trtllm_mha does not yet support PD "
                "disaggregation because its physical block-scale layout is not "
                "implemented by the KV transfer path."
            )
        if uses_sm100_trtllm_nvfp4 and (
            cfg.enable_hierarchical_cache or cfg.enable_lmcache
        ):
            raise ValueError(
                "SM100 native NVFP4 with trtllm_mha does not yet support "
                "hierarchical KV cache or LMCache because their host pools do "
                "not preserve the physical block-scale layout."
            )

        if prefill_backend != decode_backend and prefill_backend != "fa4":
            # NVFP4 with FP8 prefill is a supported mixed-storage recipe.
            if not uses_mixed_nvfp4:
                logger.warning(
                    f"Attention: Using KV4 with PREFILL = {prefill_backend} "
                    f"and DECODE = {decode_backend}. "
                    "Compatibility issues are unlikely, but may occur in rare "
                    "edge cases."
                )
        else:
            if prefill_backend == "fa4":
                if uses_mla:  # FA4 + MLA
                    KV4_FA4_MLA_BACKEND_CHOICES = [
                        "flashinfer",
                        "trtllm_mla",
                    ]
                    assert decode_backend in KV4_FA4_MLA_BACKEND_CHOICES, (
                        f"KV4 FA4 MLA expects decode_attention_backend to be one of "
                        f"{KV4_FA4_MLA_BACKEND_CHOICES}, but got {decode_backend}"
                    )
                else:  # FA4 + MHA
                    KV4_FA4_MHA_BACKEND_CHOICES = [
                        "triton",
                        "torch_native",
                        "flex_attention",
                    ]
                    assert decode_backend in KV4_FA4_MHA_BACKEND_CHOICES, (
                        f"KV4 FA4 MHA expects decode_attention_backend to be one of "
                        f"{KV4_FA4_MHA_BACKEND_CHOICES}, but got {decode_backend}"
                    )
            else:
                if uses_mla:  # !FA4 + MLA
                    KV4_ATTENTION_MLA_BACKEND_CHOICES = [
                        "flashinfer",
                        "trtllm_mla",
                    ]
                    assert attention_backend in KV4_ATTENTION_MLA_BACKEND_CHOICES, (
                        f"KV4 MLA expects attention_backend to be one of "
                        f"{KV4_ATTENTION_MLA_BACKEND_CHOICES}, but got {attention_backend}"
                    )
                else:  # !FA4 + MHA
                    KV4_ATTENTION_MHA_BACKEND_CHOICES = [
                        "triton",
                        "torch_native",
                        "flex_attention",
                        "trtllm_mha",
                    ]
                    assert attention_backend in KV4_ATTENTION_MHA_BACKEND_CHOICES, (
                        f"KV4 MHA expects attention_backend to be one of "
                        f"{KV4_ATTENTION_MHA_BACKEND_CHOICES}, but got {attention_backend}"
                    )
    else:
        raise RuntimeError("KV4 is not tested on non-CUDA platforms.")


def handle_indexer_kv_cache_compatibility(server_args: Any) -> None:
    """Check the DSA lightning-indexer quantization recipes (INT8 / v2).

    Both the INT8 recipe (v1 npu_quant_lightning_indexer) and the
    quant_lightning_indexer (v2) recipes are CANN ops, so an explicitly
    requested indexer recipe only makes sense on Ascend NPU and on a model
    that actually has a DSA lightning indexer. The recipe itself is resolved
    against the resolved KV cache dtype later, at pool-build time.
    """
    cfg = resolving_view(server_args)

    if cfg.indexer_kv_cache_dtype is None:
        return

    if not get_platform().is_npu:
        raise RuntimeError(
            "--indexer-kv-cache-dtype is only supported on Ascend NPU "
            "(the quantized lightning indexer is a CANN op)."
        )

    # The v2 quant_lightning_indexer recipes exist only in the arch35 CANN
    # ops-transformer bundle; refuse them on other NPUs, where the pool
    # would build v2 buffers no kernel can read.
    if _INDEXER_KV_CACHE_DTYPE_TO_QUANT_MODE.get(cfg.indexer_kv_cache_dtype) in (
        QUANT_MODE_TOKEN_FP8,
        QUANT_MODE_MXFP8,
        QUANT_MODE_MXFP4,
    ):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not is_npu_arch35():
            raise ValueError(
                f"--indexer-kv-cache-dtype={cfg.indexer_kv_cache_dtype} "
                "(quant_lightning_indexer v2) requires an Ascend arch35 NPU "
                "(950/A5); the CANN ops-transformer kernels are unavailable "
                "on this device."
            )

    if getattr(model_config_of(server_args), "index_head_dim", None) is None:
        raise ValueError(
            "--indexer-kv-cache-dtype requires a DSA model with a lightning "
            "indexer; this model has none."
        )


def handle_prefill_only_disable_kv_cache(server_args: Any) -> None:
    """Validate --prefill-only-disable-kv-cache backend constraint.

    Must run after _handle_attention_backend_compatibility() (which fills
    the default attention_backend if unset) and _handle_multi_item_scoring()
    (which may further mutate it). The assertion below guards against
    accidental call-site reordering: if the resolved attention_backend is
    still None, backends haven't settled yet and the resolved (prefill,
    decode) pair would be a stale (None, None).
    """

    cfg = resolving_view(server_args)

    if not cfg.prefill_only_disable_kv_cache:
        return

    assert resolved_view(server_args).attention_backend is not None, (
        "_handle_prefill_only_disable_kv_cache must run after "
        "_handle_attention_backend_compatibility() so the prefill backend is resolved."
    )

    prefill_backend, _ = attention_backends_of(resolved_view(server_args))
    if prefill_backend not in ("fa3", "fa4"):
        raise ValueError(
            "--prefill-only-disable-kv-cache currently requires the FA prefill backend "
            f"(fa3/fa4), but got prefill backend {prefill_backend!r}. Other prefill-only "
            "workloads and backends may be supported in a future change."
        )


# Attention backends that read the KV dtype per layer, as
# --kv-cache-dtype-skip-layers needs. A backend that reads one dtype for all
# layers would treat the unquantized sliding-window rows as FP8.
KV_CACHE_DTYPE_SKIP_LAYERS_BACKENDS: frozenset = frozenset({"trtllm_mha"})


def _swa_shares_full_kv_geometry(model_config: Any) -> bool:
    """Whether sliding-window layers store K/V rows shaped like the full
    layers'. The hybrid pool allocates both sub-pools with the full geometry."""
    return (
        model_config.get_swa_num_kv_heads(1) == model_config.get_num_kv_heads(1)
        and model_config.swa_head_dim == model_config.head_dim
        and model_config.swa_v_head_dim == model_config.v_head_dim
    )


def _validate_kv_cache_dtype_skip_layers(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    skip_layers = cfg.kv_cache_dtype_skip_layers
    if not skip_layers:
        return
    flag = "--kv-cache-dtype-skip-layers"

    layer_ids = set()
    for entry in skip_layers:
        if entry == KV_CACHE_DTYPE_SKIP_SLIDING_WINDOW:
            continue
        if str(entry).isdecimal():
            layer_ids.add(int(entry))
        else:
            raise ValueError(
                f"{flag} accepts '{KV_CACHE_DTYPE_SKIP_SLIDING_WINDOW}' or "
                f"0-based layer indices, got {entry!r}."
            )

    if cfg.kv_cache_dtype != "fp8_e4m3":
        # trtllm_mha, the only backend that supports the flag, quantizes Q and
        # applies the k/v descales for E4M3 only.
        raise ValueError(
            f"{flag} requires --kv-cache-dtype fp8_e4m3, got {cfg.kv_cache_dtype!r}."
        )
    if cfg.disable_hybrid_swa_memory:
        raise ValueError(
            f"{flag} needs the sliding-window KV pool and does not support "
            "--disable-hybrid-swa-memory."
        )
    if cfg.enable_unified_memory:
        raise ValueError(f"{flag} does not support --enable-unified-memory.")
    if cfg.enable_hierarchical_cache:
        raise ValueError(f"{flag} does not support --enable-hierarchical-cache.")
    if cfg.disaggregation_mode != "null":
        raise ValueError(
            f"{flag} does not support PD disaggregation: prefill and decode "
            "servers agree on a single KV cache dtype."
        )

    model_config = model_config_of(server_args)
    swa_layer_ids = set(model_config.swa_attention_layer_ids or ())
    if (
        not model_config.is_hybrid_swa
        or not swa_layer_ids
        or use_mla_backend(server_args)
        or mambaish_config(model_config) is not None
        or model_config.is_hybrid_swa_compress
        or not _swa_shares_full_kv_geometry(model_config)
    ):
        raise ValueError(
            f"{flag} supports only hybrid sliding-window models with "
            "multi-head attention, whose sliding-window layers share the "
            "full-attention layers' head geometry."
        )
    if layer_ids and layer_ids != swa_layer_ids:
        raise ValueError(
            f"{flag} layer indices must be exactly the model's sliding-window "
            f"layers {sorted(swa_layer_ids)}, got {sorted(layer_ids)}. Pass "
            f"'{KV_CACHE_DTYPE_SKIP_SLIDING_WINDOW}' to select them."
        )

    backends = set(attention_backends_of(resolved_view(server_args)))
    unsupported = sorted(
        str(backend) for backend in backends - KV_CACHE_DTYPE_SKIP_LAYERS_BACKENDS
    )
    if unsupported:
        raise ValueError(
            f"{flag} is not supported by attention backend(s) "
            f"{', '.join(unsupported)}; supported: "
            f"{sorted(KV_CACHE_DTYPE_SKIP_LAYERS_BACKENDS)}."
        )
    # trtllm_mha picks its kernels from the platform probe and runs XQA /
    # FMHA-v2 off SM100, which this flag has not been validated on. The GPUs
    # the workers are placed on must be SM100 as well.
    if not get_platform().is_sm100 or any(
        sm // 10 != 10 for sm in _local_worker_gpu_sms(cfg)
    ):
        raise ValueError(f"{flag} with trtllm_mha requires Blackwell SM100.")


def _local_worker_gpu_sms(cfg: Any) -> list[int]:
    """Compute capability (SM) of each local GPU the launcher places a worker
    on: every local PP stage and TP rank, per DP replica (attention DP is one
    TP group). Ray places its workers itself, so there is nothing to probe here."""
    if cfg.use_ray:
        return []
    pp_rank_range, tp_rank_range, pp_per_node, tp_per_node = local_worker_rank_ranges(
        nnodes=cfg.nnodes,
        node_rank=cfg.node_rank,
        pp_size=cfg.pp_size,
        tp_size=cfg.tp_size,
    )
    if ep_offset_joiner_of(cfg):
        # Offset joiners enumerate their full local TP span.
        tp_rank_range, tp_per_node = range(cfg.tp_size), cfg.tp_size
    num_dp_groups = 1 if attn_dp_enabled_of(cfg) else cfg.dp_size
    dp_stride = cfg.tp_size * cfg.pp_size * cfg.gpu_id_step
    gpu_ids = {
        local_worker_gpu_id(
            cfg.base_gpu_id,
            cfg.gpu_id_step,
            tp_per_node,
            tp_rank,
            pp_rank,
            pp_per_node,
            dp_gpu_offset=dp_rank * dp_stride,
        )
        for dp_rank in range(num_dp_groups)
        for pp_rank in pp_rank_range
        for tp_rank in tp_rank_range
    }
    return [get_device_sm(gpu_id) for gpu_id in sorted(gpu_ids)]


def handle_cache_compatibility(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    _validate_kv_cache_dtype_skip_layers(server_args)
    if (
        cfg.disaggregation_decode_retraction_backup == "host_pool"
        and cfg.disaggregation_mode != "decode"
    ):
        raise ValueError(
            "--disaggregation-decode-retraction-backup=host_pool is only "
            "supported on a PD decode server."
        )
    if cfg.disaggregation_decode_retraction_backup == "host_pool" and cfg.dcp_size > 1:
        raise ValueError(
            "--disaggregation-decode-retraction-backup=host_pool does not "
            "support --dcp-size > 1."
        )
    if (
        cfg.disaggregation_decode_retraction_backup == "host_pool"
        and cfg.enable_priority_scheduling
        and not cfg.disable_priority_preemption
    ):
        raise ValueError(
            "--disaggregation-decode-retraction-backup=host_pool requires "
            "--disable-priority-preemption when priority scheduling is enabled."
        )
    if cfg.radix_eviction_policy == "tlru":
        tlru_config = cfg.radix_eviction_policy_config or {}
        threshold = tlru_config.get("threshold", 0)
        next_prompt_estimate = tlru_config.get("next_prompt_estimate", 0)
        if threshold < 0 or next_prompt_estimate < 0:
            raise ValueError(
                "--radix-eviction-policy tlru requires non-negative 'threshold' and "
                "'next_prompt_estimate' in --radix-eviction-policy-config, got "
                f"{threshold} and {next_prompt_estimate}."
            )
        if threshold <= next_prompt_estimate:
            raise ValueError(
                "--radix-eviction-policy tlru needs 'threshold' greater than "
                f"'next_prompt_estimate' in --radix-eviction-policy-config, got "
                f"{threshold} <= {next_prompt_estimate}; otherwise no tokens are "
                "ever TEL-safe and T-LRU is exactly LRU."
            )

    if cfg.radix_eviction_policy == "state_cost":
        from sglang.srt.mem_cache.evict_policy import StateCostStrategy

        # Building the strategy checks its cost coefficients.
        StateCostStrategy(**(cfg.radix_eviction_policy_config or {}))

    if cfg.enable_hierarchical_cache and cfg.disable_radix_cache:
        raise ValueError(
            "The arguments enable-hierarchical-cache and disable-radix-cache are mutually exclusive "
            "and cannot be used at the same time. Please use only one of them."
        )

    if cfg.enable_prefill_weight_versions:
        if cfg.enable_unified_memory:
            raise ValueError(
                "--enable-prefill-weight-versions is not supported with "
                "--enable-unified-memory"
            )
        if cfg.enable_encoder_swa_bounded_replay:
            raise ValueError(
                "--enable-prefill-weight-versions is not supported with "
                "--enable-encoder-swa-bounded-replay"
            )
        if cfg.enable_lmcache or cfg.enable_unified_cache_external_linker:
            raise ValueError(
                "--enable-prefill-weight-versions is not supported with "
                "--enable-lmcache or --enable-unified-cache-external-linker"
            )
        if envs.SGLANG_RUST_SERVER.get():
            raise ValueError(
                "--enable-prefill-weight-versions is not supported with SGLANG_RUST_SERVER"
            )
        if cfg.dllm_algorithm is not None:
            raise ValueError(
                "--enable-prefill-weight-versions is not supported with "
                "--dllm-algorithm"
            )
        if cfg.speculative_algorithm not in {None, "EAGLE", "EAGLE3", "DFLASH"}:
            raise ValueError(
                "--enable-prefill-weight-versions supports speculative algorithms "
                f"EAGLE, EAGLE3, and DFLASH, got {cfg.speculative_algorithm!r}"
            )
        if cfg.enable_hierarchical_cache:
            raise ValueError(
                "The argument enable-prefill-weight-versions cannot be combined with "
                "enable-hierarchical-cache: KV restored from the host or storage tiers carries "
                "no weight version, so the reported prompt versions would be wrong."
            )
        if cfg.disaggregation_mode != "null":
            raise ValueError(
                "The argument enable-prefill-weight-versions is not supported in disaggregation "
                f"mode {cfg.disaggregation_mode!r}: prefill workers do not report prompt weight "
                "versions yet."
            )

    if cfg.disaggregation_decode_enable_offload_kvcache:
        if cfg.disaggregation_mode != "decode":
            raise ValueError(
                "The argument disaggregation-decode-enable-offload-kvcache is only supported for decode side."
            )
        if cfg.hicache_storage_backend is None:
            raise ValueError(
                "The argument disaggregation-decode-enable-offload-kvcache is only supported when hicache-storage-backend is provided."
            )
        if cfg.disaggregation_decode_retraction_backup == "host_pool":
            raise ValueError(
                "The arguments disaggregation-decode-enable-offload-kvcache and "
                "disaggregation-decode-retraction-backup=host_pool are mutually exclusive: "
                "both build a decode host pool."
            )

    if cfg._swa_full_tokens_ratio_explicitly_set is None:
        declare_resolution(
            server_args,
            "_handle_cache_compatibility",
            _swa_full_tokens_ratio_explicitly_set=cfg.swa_full_tokens_ratio is not None,
        )
    if cfg._max_running_requests_explicitly_set is None:
        # The record, not the view: a model's default (DeepSeek-V4's) is declared earlier.
        declare_resolution(
            server_args,
            "_handle_cache_compatibility",
            _max_running_requests_explicitly_set=server_args.max_running_requests
            is not None,
        )

    # Validate the effective ratio: model branches may declare a reset
    # (e.g. Step3p forces 1.0 under hierarchical cache) that supersedes
    # the user input before it ever takes effect.
    # `resolution_result`, not a view: a view answers `None` while nobody has
    # claimed the field, and the value to range-check is the effective one.
    if not (0 < resolution_result(server_args, "swa_full_tokens_ratio") <= 1.0):
        raise ValueError("--swa-full-tokens-ratio should be in range (0, 1.0].")
    prefix_tails = resolved_view(server_args).swa_prefix_tails
    if prefix_tails is not None and prefix_tails < 0:
        raise ValueError("--swa-prefix-tails should be a non-negative integer.")

    if cfg.enable_lmcache:
        if cfg.enable_hierarchical_cache:
            raise ValueError(
                "--enable-lmcache and --enable-hierarchical-cache are "
                "mutually exclusive"
            )
        if cfg.enable_unified_cache_external_linker:
            raise ValueError(
                "--enable-lmcache and --enable-unified-cache-external-linker "
                "are mutually exclusive"
            )
        if cfg.disable_radix_cache:
            raise ValueError("--enable-lmcache requires radix cache to be enabled")
        if get_platform().is_mlu and cfg.kv_cache_dtype == "int8":
            raise ValueError("--enable-lmcache does not support int8 kv cache on MLU.")

        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        if SpeculativeAlgorithm.from_string(cfg.speculative_algorithm).is_speculative():
            raise NotImplementedError(
                "LMCacheUnifiedRadixCache does not yet support speculative decoding"
            )
        if attn_dp_enabled_of(cfg):
            raise NotImplementedError(
                "LMCacheUnifiedRadixCache does not yet support DP attention"
            )
        if cfg.dcp_size > 1:
            raise NotImplementedError(
                "--enable-lmcache with --dcp-size > 1 is not supported: "
                "LMCache has no DCP-aware index translation"
            )
        if cfg.enable_streaming_session:
            raise NotImplementedError(
                "LMCacheUnifiedRadixCache does not yet support streaming sessions"
            )
        if cfg.hicache_host_memory_mode == "buffer_only":
            raise ValueError(
                "--hicache-host-memory-mode=buffer_only is a HiCache-only mode"
            )
        if cfg.disaggregation_mode != "null":
            raise NotImplementedError(
                "LMCacheUnifiedRadixCache currently supports colocated "
                "prefill/decode scheduling only"
            )


def handle_unified_memory_pool(server_args: Any) -> None:

    cfg = resolving_view(server_args)
    if not cfg.enable_unified_memory:
        return
    if cfg.disaggregation_mode != "null":
        # Constraints of the whole-envelope transfer; see the unified MHA and
        # MLA pool get_contiguous_buf_infos implementations.
        supported_backends = server_args._unified_memory_pd_transfer_backends()
        assert cfg.disaggregation_transfer_backend in supported_backends, (
            "--enable-unified-memory with PD disaggregation supports only these "
            f"transfer backends: {', '.join(sorted(supported_backends))}; got "
            f"{cfg.disaggregation_transfer_backend!r}."
        )
        if cfg.disaggregation_transfer_backend == "nixl":
            assert (
                get_platform().is_cuda
                and envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.get() == "UCX"
            ), "NIXL unified-memory PD currently requires CUDA and UCX"
        assert cfg.pp_size == 1, (
            "--enable-unified-memory with PD disaggregation does not support "
            "pipeline parallelism (whole-envelope transfer has no per-layer "
            "entries to subset)."
        )
        assert cfg.speculative_algorithm is None or (
            cfg.disaggregation_transfer_backend == "mooncake"
            and get_platform().is_cuda
            and cfg.speculative_algorithm == "DFLASH"
            and cfg.speculative_draft_attention_backend in ("trtllm_mha", "fa4")
        ), (
            "--enable-unified-memory with PD disaggregation supports speculative "
            "decoding only for DFLASH on CUDA with the Mooncake transfer backend "
            "and --speculative-draft-attention-backend trtllm_mha or fa4; every "
            "draft layer must also share the target's sliding-window sub-pools, "
            "which KV pool planning checks."
        )
        # This flag also selects decode's non-blocking metadata readback, which
        # records a receive as in flight before its destination is published.
        assert not envs.SGLANG_DISAGG_STAGING_BUFFER.get(), (
            "--enable-unified-memory with PD disaggregation does not support "
            "SGLANG_DISAGG_STAGING_BUFFER: heterogeneous-TP staging is not "
            "supported with unified memory; unset SGLANG_DISAGG_STAGING_BUFFER."
        )
        assert not cfg.enable_hisparse, (
            "--enable-unified-memory with PD disaggregation is not compatible "
            "with --enable-hisparse: the decode-side HiSparse prealloc path "
            "ships host/C4 rows straight from the allocator, bypassing the "
            "virtual->physical translation the unified pool needs."
        )
        if cfg.disaggregation_decode_enable_offload_kvcache:
            assert cfg.hicache_storage_backend == "file", (
                "--enable-unified-memory with decode KV offload currently "
                "supports --hicache-storage-backend=file only."
            )
            model_config = model_config_of(server_args)
            assert not use_mla_backend(server_args), (
                "--enable-unified-memory decode KV offload does not support "
                "MLA models yet."
            )
            assert mambaish_config(model_config) is None, (
                "--enable-unified-memory decode KV offload does not support "
                "hybrid-Mamba models."
            )
            assert not model_config.is_hybrid_swa, (
                "--enable-unified-memory decode KV offload does not support "
                "hybrid-SWA H2D/D2H transfers yet."
            )
        if cfg.disaggregation_decode_retraction_backup == "host_pool":
            model_config = model_config_of(server_args)
            assert mambaish_config(model_config) is None, (
                "--enable-unified-memory host-pool decode retraction does not "
                "support hybrid-Mamba models."
            )
    assert cfg.speculative_algorithm in (
        None,
        "DSPARK",
        "EAGLE",
        "EAGLE3",
        "DFLASH",
    ), (
        "--enable-unified-memory only supports --speculative-algorithm "
        "DSPARK, DFLASH, EAGLE and EAGLE3; other speculative algorithms are "
        "not yet audited for the unified pool's virtual-to-physical loc "
        "translation. Got "
        f"--speculative-algorithm={cfg.speculative_algorithm!r}."
    )
    assert cfg.speculative_eagle_topk in (None, 1), (
        "--enable-unified-memory supports a linear draft chain only "
        "(--speculative-eagle-topk in {None, 1}); tree verify relocates "
        "accepted tokens one at a time inside the target pool, which the "
        "unified pool's page-granular move_kv_cache cannot express. Got "
        f"--speculative-eagle-topk={cfg.speculative_eagle_topk!r}."
    )
    if cfg.speculative_algorithm in ("EAGLE", "EAGLE3"):
        from sglang.srt.mem_cache.kv.decl import declares_lifetime_beside_full

        # A unified target: its plan has a sub-pool beside the full one.
        assert declares_lifetime_beside_full(model_config_of(server_args)), (
            "--enable-unified-memory + EAGLE/EAGLE3 requires a unified "
            "target (hybrid-SWA or a mamba hybrid): the draft's KV lives "
            "fused inside the target's sub-pool entries."
        )
    assert not cfg.enable_two_batch_overlap, (
        "--enable-unified-memory does not support --enable-two-batch-overlap: "
        "the iteration's read tables are indexed by the whole batch's rows, and "
        "a TBO child's readers do not offset into them."
    )
    assert not cfg.enable_lmcache, (
        "--enable-unified-memory is not yet compatible with --enable-lmcache: "
        "the LMCache offload path indexes the device buffers with the ids it "
        "is handed, and under the unified pool those are VIRTUAL."
    )
    assert not cfg.enable_unified_cache_external_linker, (
        "--enable-unified-memory does not support "
        "--enable-unified-cache-external-linker: direct L3 transfers do not "
        "preserve unified page-envelope indices and compaction lifetimes. "
        "Use --enable-hierarchical-cache for supported L2/L3 transfers."
    )
    assert not (
        cfg.speculative_algorithm in ("EAGLE", "EAGLE3")
        and cfg.disaggregation_decode_retraction_backup == "host_pool"
    ), (
        "--enable-unified-memory + EAGLE/EAGLE3 does not support "
        "--disaggregation-decode-retraction-backup=host_pool: the backup builds "
        "the draft's host pool off the draft's own device pool, which a fused "
        "EAGLE draft does not have."
    )
    assert not (
        cfg.speculative_algorithm in ("EAGLE", "EAGLE3")
        and cfg.enable_hierarchical_cache
    ), (
        "--enable-unified-memory + EAGLE/EAGLE3 does not support "
        "--enable-hierarchical-cache: HiCache keeps the draft on a private "
        "pool, and would pack an MTP head's KV into the target's "
        "page-envelope host pool, which refuses per-layer draft loads."
    )
    assert not (
        cfg.pp_size > 1
        and cfg.enable_hierarchical_cache
        and cfg.hicache_host_memory_mode == "buffer_only"
    ), (
        "--enable-unified-memory with --pp-size > 1 does not support "
        "--hicache-host-memory-mode buffer_only: each pipeline stage drains its "
        "own backup completions, so the stages' eviction credit, and with it "
        "their capacity decisions, can differ."
    )
    assert not (
        cfg.pp_size > 1
        and (cfg.enable_streaming_session or cfg.enable_session_radix_cache)
    ), (
        "--enable-unified-memory with --pp-size > 1 does not support "
        "--enable-streaming-session or --enable-session-radix-cache: each "
        "pipeline stage closes timed-out sessions on its own clock, so the "
        "memory the stages hold, and with it their capacity decisions, can differ."
    )
    if cfg.dcp_size > 1:
        _validate_unified_memory_dcp(server_args)
    # Prefill cuda-graph capture IS wired for the unified pool: the captured
    # batch reads `out_cache_loc` out of the registry slot, which
    # `populate_from_forward_batch` refills from the already-rebound (kernel-
    # facing) loc before every replay, and the read tables are refilled
    # out-of-graph from the live v2p.
    #
    # The FULL backend is the one exception, and not for a unified reason: its
    # metadata path (`_init_full_cg_prefill_metadata`) exists only on the
    # fa3/fa4 family and backends registered with `full_prefill_cuda_graph=True`.
    # fa3/fa4 count only on models without linear-attention layers: no in-tree
    # linear-attention backend can run its extend inside a full prefill graph
    # (#48593), and the capture runs it alongside fa3/fa4.
    # Any other backend lands in the decode-shaped
    # `_apply_cuda_graph_metadata`, which has no EXTEND branch at all. Inkling
    # declares FULL as a MODEL default, indistinguishable here from a flag the
    # user typed, so warn and fall back rather than refuse to boot.
    _cg_cfg = cfg.cuda_graph_config
    if _cg_cfg is not None and _cg_cfg.prefill.backend == Backend.FULL:
        from sglang.srt.layers.attention.attention_registry import (
            FULL_PREFILL_CUDA_GRAPH_BACKENDS,
        )

        # Only EXTEND is captured, which HybridAttnBackend routes to prefill.
        prefill_attention_backend, _ = attention_backends_of(resolved_view(server_args))
        keeps_full = prefill_attention_backend in FULL_PREFILL_CUDA_GRAPH_BACKENDS
        if not keeps_full and prefill_attention_backend in ("fa3", "fa4"):
            model_config = model_config_of(server_args)
            # Inkling keeps only short convs in the Mamba pool and runs full
            # attention in every layer. Checking it first also skips its cache
            # params, which need the `exec` namespace not yet published here.
            keeps_full = (
                tracks_exact_state_depth(model_config)
                or mambaish_config(model_config) is None
            )
        if not keeps_full:
            declare_resolution(
                server_args,
                "handle_unified_memory_pool",
                cuda_graph_config=with_phase(
                    _cg_cfg, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
            logger.warning(
                "--enable-unified-memory: disabling the FULL prefill "
                "cuda-graph backend. It builds its block table in "
                "_init_full_cg_prefill_metadata, which only fa3/fa4 (on models "
                "without linear-attention layers) and backends registered with "
                "full_prefill_cuda_graph=True implement; the resolved prefill "
                "attention backend is %s. Decode capture and the other prefill "
                "backends are unaffected.",
                prefill_attention_backend,
            )


def _validate_unified_memory_dcp(server_args: Any) -> None:
    """Gate --enable-unified-memory + --dcp-size > 1 to the audited path.

    Under DCP the unified allocator hands out a WIDENED virtual id space
    (dcp_size logical ids per stored row) and every read index reaches
    `translate_kv_loc*` already collapsed by a DCP index kernel. Only the
    pieces below have been converted to that two-stage contract.
    """
    assert use_mla_backend(server_args), (
        "--enable-unified-memory with decode context parallelism "
        "(--dcp-size > 1) supports MLA models only (e.g. kimi-linear): the "
        "MHA unified pool has no DCP-aware masked write path."
    )
    assert not model_config_of(server_args).is_hybrid_swa, (
        "--enable-unified-memory with decode context parallelism "
        "(--dcp-size > 1) does not support hybrid sliding-window models: "
        "the unified allocator does not widen a sliding-window chain's virtual "
        "id space, and the full->swa mapping is not DCP-sharded."
    )
    cfg = resolving_view(server_args)
    assert cfg.disaggregation_mode == "null", (
        "--enable-unified-memory with decode context parallelism "
        "(--dcp-size > 1) does not support PD disaggregation: the transfer "
        "ships whole page envelopes, which under DCP hold only this rank's "
        "shard of each widened page. Rejected here rather than at the first KV "
        "transfer, where translate_kv_indices_for_transfer would abort a "
        "server that had already booted."
    )
    # The trtllm_mla family builds its DCP block table through the pool's v2p
    # gather (create_mla_kv_page_table_for_dcp), so it speaks the same
    # two-stage contract as flashinfer.
    dcp_allowed = {"flashinfer", "trtllm_mla", "cutedsl_mla"}
    backends = set(attention_backends_of(resolved_view(server_args)))
    backends.discard(None)
    assert backends <= dcp_allowed, (
        "--enable-unified-memory with decode context parallelism "
        f"(--dcp-size > 1) requires {sorted(dcp_allowed)} for the "
        f"full-attention layers; got {sorted(backends)}. The other paged MLA "
        "backends build their block table from raw (widened) req_to_token "
        "page ids and do not translate them through the unified pool's "
        "virtual->physical page table."
    )
    # flashinfer's speculative verify gathers its read ids without the DCP
    # collapse (`translate_dcp_read_ids`); the MLA verify family builds its DCP
    # block table itself.
    assert not (
        cfg.speculative_algorithm in ("DSPARK", "DFLASH") and "flashinfer" in backends
    ), (
        "--enable-unified-memory with decode context parallelism "
        f"(--dcp-size > 1) and {cfg.speculative_algorithm} does not support "
        "flashinfer: its speculative verify reads DCP-widened ids. Use "
        "trtllm_mla or cutedsl_mla."
    )


# Unified-memory backends that carry v_head_dim through to the kernel, so a
# V row narrower than K (MiMoV2: 192 / 128) reads correctly. FlashInfer's
# paged_kv_t compiles ONE head_dim for both; trtllm_mha refuses unequal dims.
ASYMMETRIC_KV_BACKENDS = frozenset({"triton", "fa3", "fa4"})


def draft_rows_refusal(
    *, has_asymmetric_kv: bool, uses_mla: bool, backends: Iterable[Optional[str]]
) -> Optional[str]:
    """Why a draft runner's attention backends cannot read its K/V rows on the
    page-major layout, or None. The rows have the draft model's geometry, fused
    into the target's entries or not; with asymmetric rows every backend the
    draft runs on must carry v_head_dim (`ASYMMETRIC_KV_BACKENDS`). MLA rows are
    one latent per layer and exempt, as the target's are."""
    if uses_mla or not has_asymmetric_kv:
        return None
    unreadable = sorted(set(backends) - {None} - ASYMMETRIC_KV_BACKENDS)
    if not unreadable:
        return None
    return (
        "--enable-page-major-kv-layout: the draft model's K/V rows are "
        f"asymmetric, and the draft attention backends {unreadable} do not "
        f"carry v_head_dim through to the kernel "
        f"({sorted(ASYMMETRIC_KV_BACKENDS)} do). Pass one of them as "
        "--speculative-draft-attention-backend."
    )


def _validate_unified_sparse_attention(cfg, model_config) -> bool:
    """Whether the model attends sparsely (DSA); refuses what the unified pool
    does not serve for it yet."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if not is_deepseek_dsa(model_config.hf_config):
        return False
    # The unified pages hold FP8 latent rows with block scales, which the
    # flashmla_kv kernels read; the trtllm kernels read raw rows.
    backends = {cfg.dsa_prefill_backend, cfg.dsa_decode_backend}
    if backends != {"flashmla_kv"}:
        raise ValueError(
            "--enable-unified-memory serves sparse attention with the flashmla_kv "
            f"DSA backends only; got prefill {cfg.dsa_prefill_backend!r} and "
            f"decode {cfg.dsa_decode_backend!r}."
        )
    unsupported = [
        flag
        for flag, on in (
            ("speculative decoding", cfg.speculative_algorithm is not None),
            ("--dcp-size > 1", cfg.dcp_size > 1),
            ("PD disaggregation", cfg.disaggregation_mode != "null"),
            ("--enable-hierarchical-cache", cfg.enable_hierarchical_cache),
            ("--enable-return-indexer-topk", cfg.enable_return_indexer_topk),
        )
        if on
    ]
    if unsupported:
        raise ValueError(
            "--enable-unified-memory does not serve sparse attention with "
            f"{', '.join(unsupported)} yet; drop it or --enable-unified-memory."
        )
    return True


def handle_page_major_kv_layout(server_args: Any):
    # --enable-unified-memory implies --enable-page-major-kv-layout, so the
    # unified pool goes through this one gate (declared before the guard).

    cfg = resolving_view(server_args)
    if cfg.enable_unified_memory:
        # Unified memory relies on the scheduler's write-after-read barrier, a device
        # stream wait; on MPS (MLX included) the scheduler has no device streams.
        if cfg.device == "mps":
            raise ValueError(
                "--enable-unified-memory is not supported on MPS: it orders the "
                "scheduler's writes after the running forward's reads with "
                "device stream waits, and the scheduler has no device streams "
                "on MPS or MLX."
            )
        declare_resolution(
            server_args,
            "_handle_page_major_kv_layout",
            enable_page_major_kv_layout=True,
        )
    if not cfg.enable_page_major_kv_layout:
        return
    assert cfg.enable_unified_memory, (
        "--enable-page-major-kv-layout without --enable-unified-memory is "
        "temporarily unsupported: the strided MHA K/V views were removed "
        "and the static-pool page-major layout awaits its per-layer-view "
        "reimplementation. Run with --enable-unified-memory, or drop "
        "--enable-page-major-kv-layout."
    )
    model_config = model_config_of(server_args)
    # Allow-list. Every backend below reads through the `RunnerIds`, so what
    # gates one is only whether its kernels address the per-layer views by
    # their strides (the slot stride is the whole entry, not one row):
    #   * MLA models: the full paged MLA family, incl. flashmla (ps=64
    #     snap).
    #   * MHA/SWA models: fa3 / fa4 / flashinfer / trtllm_mha alongside
    #     Triton. fa4 is the fa3 class.
    #   * MHA/SWA models with asymmetric K/V rows: only the backends that
    #     carry v_head_dim through to the kernel (ASYMMETRIC_KV_BACKENDS).
    # Names are the RESOLVED ids from attention_backends_of.
    if use_mla_backend(server_args):
        allowed_full = {
            "triton",
            "fa3",
            "trtllm_mla",
            "flashinfer",
            "cutedsl_mla",
            "flashmla",
        }
        if _validate_unified_sparse_attention(cfg, model_config):
            allowed_full.add("dsa")
    elif model_config.has_asymmetric_kv:
        allowed_full = set(ASYMMETRIC_KV_BACKENDS)
    else:
        allowed_full = {
            "triton",
            "fa3",
            "fa4",
            "flashinfer",
            "trtllm_mha",
        }
    from sglang.srt.layers.attention.attention_registry import (
        PAGE_MAJOR_KV_LAYOUT_BACKENDS,
    )

    # Backends registered outside SGLang that declare they read these views.
    allowed_full |= PAGE_MAJOR_KV_LAYOUT_BACKENDS
    backends = set(attention_backends_of(resolved_view(server_args)))
    backends.discard(None)
    assert backends <= allowed_full, (
        "--enable-page-major-kv-layout: the resolved attention backends "
        f"{sorted(backends)} are not in the allowed set "
        f"{sorted(allowed_full)} for this configuration. Pass a compatible "
        "--attention-backend."
    )
    # A draft's rows have its own model's geometry, which can differ from the
    # target's (an external draft), so its backends are judged where the draft
    # runner is configured (`draft_rows_refusal`), not here.
    # The Mamba/KDA state is stored in envelope-strided views; only
    # stride-audited kernels may read it (Stage 4 audit, per slot):
    # - decode: triton; flashinfer (KDA's recurrent_kda uses 32-bit slot
    #   offsets, so KDAAttnBackend rejects a pool past 2**31 elements); helion (specializes KDA state strides 0-3
    #   and rejects a non-unit innermost stride); cutedsl (KDA fused sigmoid-
    #   gating update is stride-safe) on KDA-hybrid models only.
    # - prefill: triton; flashinfer (GDN gathers/scatters contiguous state);
    #   flashkda (the wrapper gathers/scatters a contiguous per-slot copy);
    #   helion; cutedsl (kernel_h compiles h0/ht with dynamic
    #   int64 strides), with the same KDA-only caveat.
    # - mamba (mamba2/short-conv state): triton only.
    # use_mla_backend() distinguishes the KDA-hybrid family (K3/KimiLinear
    # are MLA-hybrid) from GDN models (GQA-hybrid) for the KDA-only caveat.
    decode_allowed = {"triton", "flashinfer"}
    prefill_allowed = {"triton", "flashkda", "flashinfer"}
    if use_mla_backend(server_args):
        decode_allowed.update({"cutedsl", "helion"})
        prefill_allowed.update({"cutedsl", "helion"})
    resolved_linear_decode = cfg.linear_attn_decode_backend or cfg.linear_attn_backend
    resolved_linear_prefill = cfg.linear_attn_prefill_backend or cfg.linear_attn_backend
    assert resolved_linear_decode in decode_allowed | {None}, (
        "--enable-page-major-kv-layout: linear-attention DECODE backend must "
        f"be one of {sorted(decode_allowed)} for the strided conv/SSM state; "
        f"got {resolved_linear_decode!r}."
    )
    assert resolved_linear_prefill in prefill_allowed | {None}, (
        "--enable-page-major-kv-layout: linear-attention PREFILL backend must "
        f"be one of {sorted(prefill_allowed)} for the strided conv/SSM state; "
        f"got {resolved_linear_prefill!r}."
    )
    assert cfg.mamba_backend in (None, "triton"), (
        "--enable-page-major-kv-layout requires the Triton Mamba kernels for "
        f"the strided conv/SSM state; got {cfg.mamba_backend!r}. Pass "
        "--mamba-backend triton."
    )


def validate_prefill_only_disable_kv_cache_args(server_args: Any):
    """Validate --prefill-only-disable-kv-cache flag/precondition constraints.

    Backend resolution is checked separately by
    _handle_prefill_only_disable_kv_cache after backends settle.
    """
    cfg = resolving_view(server_args)
    if not cfg.prefill_only_disable_kv_cache:
        return

    # This flag is intentionally scoped to embedding mode for now. Other
    # prefill-only paths (for example scoring and MIS) can benefit from
    # the same idea later, but some of them still stage K/V through the
    # paged cache today.
    if not cfg.is_embedding:
        raise ValueError(
            "--prefill-only-disable-kv-cache currently requires --is-embedding. "
            "Other prefill-only workloads may be supported in a future change once "
            "their attention paths stop reading or writing the paged KV cache."
        )
    if cfg.kv_cache_dtype in ("nvfp4", "fp4_mx_block16", "fp4_e4m3_block16"):
        raise ValueError(
            "--prefill-only-disable-kv-cache does not currently support "
            f"--kv-cache-dtype={cfg.kv_cache_dtype} because "
            "the FP4 pool uses a separate allocation path."
        )
    if cfg.kv_cache_dtype == "mxfp8":
        raise ValueError(
            "--prefill-only-disable-kv-cache does not currently support "
            "--kv-cache-dtype=mxfp8 because the MXFP8 pool stores separate "
            "scale-factor buffers."
        )
    if isinstance(cfg.kv_cache_dtype, str) and cfg.kv_cache_dtype.startswith(
        "manifold_"
    ):
        raise ValueError(
            "--prefill-only-disable-kv-cache does not currently support "
            f"--kv-cache-dtype={cfg.kv_cache_dtype}."
        )
    if registered_kv_cache_storage_dtype(cfg.kv_cache_dtype) is not None:
        raise ValueError(
            "--prefill-only-disable-kv-cache does not currently support "
            f"--kv-cache-dtype={cfg.kv_cache_dtype} because a platform-registered "
            "KV cache dtype needs the platform's KV pool, which the no-op pool "
            "cannot replace."
        )

    # Structural preconditions for the FA backend's fa_skip_kv_cache path,
    # which is the only embedding path that doesn't read or write the pool:
    # - chunked_prefill_size == -1 keeps a request in a single forward,
    #   so K/V never has to be reused across prefill chunks.
    # - disable_radix_cache stops the prefix cache from indexing pool
    #   slots that no longer hold real data.
    if cfg.chunked_prefill_size != -1:
        raise ValueError(
            "--prefill-only-disable-kv-cache requires --chunked-prefill-size=-1 so the FA "
            "backend takes the fa_skip_kv_cache path; otherwise the pool would be touched "
            "between prefill chunks."
        )
    if not cfg.disable_radix_cache:
        raise ValueError(
            "--prefill-only-disable-kv-cache requires --disable-radix-cache because the "
            "radix cache indexes KV pool slots that no longer hold real data."
        )

    # Context-parallel prefill writes K/V to the pool via set_kv_buffer.
    # NoOpMHATokenToKVPool intentionally raises on writes, so the engine would
    # boot fine but fail on the first request.
    if resolved_view(server_args).attn_cp_size > 1:
        raise ValueError(
            "--prefill-only-disable-kv-cache is incompatible with --attn-cp-size > 1: "
            "the context-parallel attention path writes K/V to the pool via set_kv_buffer, "
            "which the no-op pool intentionally rejects."
        )
    if cfg.enable_prefill_cp:
        raise ValueError(
            "--prefill-only-disable-kv-cache is incompatible with "
            "--enable-prefill-cp: the prefill-CP path stages K/V through "
            "the paged cache, which the no-op pool does not support."
        )

    # HiSparse selects a different pool class (HiSparseDSATokenToKVPool /
    # HiSparseTokenToKVPoolAllocator) that is not the no-op pool.
    if cfg.enable_hisparse:
        raise ValueError(
            "--prefill-only-disable-kv-cache is incompatible with --enable-hisparse: "
            "HiSparse uses a dedicated pool family that is not the no-op MHA pool."
        )
