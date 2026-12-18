# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the attention backends."""

from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import (
    _attention_backend_default,
    _attention_backend_fa3_fp8_fallback,
    _attention_backend_platform_fallbacks,
    _cutedsl_prefill_backend_fill,
    _deterministic_allreduce_fusion_disable,
    _deterministic_attention_backend,
    _deterministic_rocm_rccl_check,
    _deterministic_sampling_backend,
    _fa4_page_constraint,
    _intel_xpu_page_constraint,
    _mla_backend_page_constraints,
    _mla_kv_cache_dtype_checks,
    attention_backends_of,
    declare_resolution,
    mamba_extra_buffer_of,
    max_speculative_num_draft_tokens,
    model_config_of,
    resolved_view,
    resolving_view,
    run_post_process_pass,
    use_mla_backend,
)
from sglang.srt.configs.model_config import uses_kda_attention
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.utils import (
    gdn_ucache_track_rings_supported,
    pp_spec_stable_rows_enabled,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.common import (
    parse_connector_type,
)

logger = logging.getLogger(__name__)


# Largest GQA group DISPATCH_DECODE instantiates in sgl-kernel-xpu flash_attention.cpp.
XPU_DECODE_MAX_Q_GROUP_SIZE = 16


def _check_xpu_dcp(server_args: Any, model_config: Any) -> None:
    from sglang.srt.configs.model_config import is_qwen3_5

    view = resolved_view(server_args)
    tp_size, dcp_size = view.tp_size, view.dcp_size
    if set(attention_backends_of(view)) != {"intel_xpu"}:
        raise ValueError(
            "--dcp-size > 1 on Intel XPU needs --attention-backend intel_xpu."
        )
    if use_mla_backend(server_args):
        raise ValueError("--dcp-size > 1 is not supported for MLA models on Intel XPU.")
    # Other ranks' rows are written at -1, which only store_cache_xpu skips; unequal
    # K/V widths fall back to an indexed write that would hit the last slot.
    if model_config.v_head_dim != model_config.head_dim:
        raise ValueError("--dcp-size > 1 on Intel XPU needs equal K and V head dims.")
    if tp_size % dcp_size != 0:
        raise ValueError(f"--dcp-size {dcp_size} must divide --tp-size {tp_size}.")
    # Every rank of a DCP group must hold the same KV heads: qwen3_5 shards qkv that
    # way, other models only when kv_heads <= tp / dcp. Otherwise KV silently corrupts.
    kv_head_layout_supported = is_qwen3_5(model_config.hf_config) or (
        model_config.get_num_kv_heads(tp_size, dcp_size)
        == model_config.get_num_kv_heads(tp_size)
    )
    if not kv_head_layout_supported:
        raise ValueError(
            f"--dcp-size {dcp_size} at --tp-size {tp_size} needs each rank to hold "
            f"its DCP group's KV heads, which "
            f"{model_config.hf_config.architectures[0]} does not. Use a smaller "
            "--dcp-size."
        )

    attn_tp_size = (
        tp_size
        // (view.dp_size if view.enable_dp_attention else 1)
        // view.attn_cp_size
    )
    q_heads = max(1, model_config.get_max_num_attention_heads() // attn_tp_size)
    kv_heads = max(1, model_config.get_num_kv_heads(attn_tp_size, dcp_size))
    q_group = q_heads * dcp_size // kv_heads
    if q_group > XPU_DECODE_MAX_Q_GROUP_SIZE:
        raise ValueError(
            f"--dcp-size {dcp_size} gives the intel_xpu decode kernel a GQA group of "
            f"{q_group}, above the {XPU_DECODE_MAX_Q_GROUP_SIZE} it is built for. Use "
            "a smaller --dcp-size or a larger --tp-size."
        )

    if view.speculative_algorithm is not None:
        raise ValueError(
            "--dcp-size > 1 with speculative decoding is not supported on Intel XPU."
        )
    if model_config.attention_chunk_size is not None:
        raise ValueError(
            "--dcp-size > 1 is not supported on Intel XPU for models with chunked "
            "local attention."
        )
    if model_config.is_encoder_decoder:
        raise ValueError(
            "--dcp-size > 1 is not supported on Intel XPU for encoder-decoder models."
        )


def handle_attention_backend_compatibility(server_args: Any):

    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)

    # The attention_backend write clusters of this handler moved to the
    # resolution pipeline (arg_groups/overrides.py), each invoked below at
    # its legacy slot; the interleaved non-attention adjustments stay.

    # Split-backend override + default fill.
    run_post_process_pass(server_args, _attention_backend_default)

    # Torch native and flex attention backends
    attention_backend = resolved_view(server_args).attention_backend
    if attention_backend == "torch_native":
        logger.warning(
            "Cuda graph is disabled because of using torch native attention backend"
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )

    if attention_backend == "flex_attention":
        logger.warning(
            "Cuda graph is disabled because of using torch Flex Attention backend"
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )
        assert cfg.speculative_algorithm is None, (
            "Speculative decoding is currently not supported with Flex Attention backend"
        )

    # Whisper's encoder token padding conflicts with prefix caching.
    # Only disable for Whisper; other encoder-decoder models (e.g., mllama) use radix cache.
    if (
        model_config.is_encoder_decoder
        and not cfg.disable_radix_cache
        and "WhisperForConditionalGeneration"
        in (model_config.hf_config.architectures or [])
    ):
        logger.info("Radix cache is disabled for Whisper")
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            disable_radix_cache=True,
        )

    # Major NVIDIA platforms backends: the page-size snaps of this family
    # moved to the resolution pipeline (arg_groups/overrides.py:
    # _mla_backend_page_constraints); the raises and the cutedsl prefill
    # fallback stay below.
    run_post_process_pass(server_args, _mla_backend_page_constraints)

    # The TRT-LLM MLA kv-dtype validations moved to the
    # resolution pipeline (arg_groups/overrides.py:
    # _mla_kv_cache_dtype_checks), invoked here at their legacy slot.

    run_post_process_pass(server_args, _mla_kv_cache_dtype_checks)

    # The CuteDSL MLA validation + prefill fill moved to the resolution
    # pipeline (arg_groups/overrides.py: _cutedsl_prefill_backend_fill),
    # invoked here at its legacy slot.

    run_post_process_pass(server_args, _cutedsl_prefill_backend_fill)

    prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
    if "trtllm_mha" in (prefill_backend, decode_backend):
        if prefill_backend == "trtllm_mha" and not (
            get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
        ):
            raise ValueError(
                "TRTLLM MHA backend for prefill requires Hopper (SM90), Blackwell (SM100), or SM120 GPUs. "
                "Please use a different prefill backend."
            )
        if (
            prefill_backend == "trtllm_mha"
            and get_platform().is_sm120
            and (
                cfg.kv_cache_dtype == "fp8_e4m3"
                or (
                    envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get() or 0.0
                )
                > 0
            )
        ):
            raise ValueError(
                "TRTLLM FMHAv2 prefill on SM120 does not support "
                "fp8_e4m3 KV cache or skip-softmax."
            )
        if decode_backend == "trtllm_mha" and not (
            get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
        ):
            raise ValueError(
                "TRTLLM MHA backend for decode is only supported on Hopper (SM90), Blackwell (SM100) and (SM120) GPUs. Please use a different decode backend."
            )
        if (
            prefill_backend == "trtllm_mha"
            and not get_platform().is_sm100
            and cfg.attn_cp_size > 1
        ):
            raise ValueError(
                "Prefill context parallelism with the TRTLLM MHA prefill backend "
                "requires SM100 (trtllm-gen context kernel): the SM90/SM120 "
                "fmha_v2 prefill path does not implement CP shard masking."
            )

    run_post_process_pass(server_args, _attention_backend_fa3_fp8_fallback)

    run_post_process_pass(server_args, _fa4_page_constraint)

    # AMD platforms backends
    if resolved_view(server_args).attention_backend == "aiter":
        if model_config.context_len > 8192:
            # Check whether the operator supplied a memory fraction using
            # the raw input snapshot; resolution may have filled the value in.
            explicit_mem_fraction = (
                getattr(server_args, "_raw_input", None) or {}
            ).get("mem_fraction_static") is not None
            if (
                explicit_mem_fraction
                and envs.SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION.get()
            ):
                logger.warning(
                    "attention_backend=aiter with context_len=%d (>8192) normally "
                    "scales mem_fraction_static by 0.85 to reserve non-static "
                    "workspace, but SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION is set, "
                    "so mem_fraction_static=%.3f is used as-is. Ensure enough memory "
                    "is left for attention workspace and CUDA graphs.",
                    model_config.context_len,
                    cfg.mem_fraction_static,
                )
            else:
                declare_resolution(
                    server_args,
                    "_handle_attention_backend_compatibility",
                    mem_fraction_static=cfg.mem_fraction_static * 0.85,
                )

    # Other platforms backends
    run_post_process_pass(server_args, _attention_backend_platform_fallbacks)

    # XPU platforms backends
    if cfg.dcp_size > 1 and get_platform().is_xpu:
        _check_xpu_dcp(server_args, model_config)

    run_post_process_pass(server_args, _intel_xpu_page_constraint)


def handle_linear_attn_backend(server_args: Any):
    cfg = resolving_view(server_args)
    import torch

    # SM100+: default to FlashInfer GDN decode (and MTP verify, via pool API)
    # when the user hasn't explicitly chosen a decode backend and
    # mamba-ssm-dtype is bf16 (required by FlashInfer GDN on SM100+).
    # Fixed in FlashInfer v0.6.7: flashinfer-ai/flashinfer#2810
    if (
        cfg.linear_attn_decode_backend is None
        and cfg.linear_attn_backend != "helion"
        and get_platform().is_sm100
        and cfg.mamba_ssm_dtype == "bfloat16"
        # Stage 4: flashinfer's recurrent_kda compiles the state slot stride
        # as a free int64, so it reads the page-major/unified envelope-strided
        # state correctly — the unified-memory skip is no longer needed (the
        # page-major gate now allows flashinfer for linear-attn decode).
    ):
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_decode_backend="flashinfer",
        )
        logger.info(
            "SM100+ detected with mamba-ssm-dtype=bfloat16, "
            "defaulting --linear-attn-decode-backend to flashinfer."
        )

    if cfg.enable_gdn_replayssm_ucache:
        _check_gdn_replayssm_ucache(server_args)
        _pin_gdn_ucache_state_dtype_env(cfg, flag="--enable-gdn-replayssm-ucache")
    ucache_pd_prefill = _is_gdn_ucache_pd_prefill(cfg)

    # SM100+ FlashInfer GDN decode requires bf16 state; SM90 uses float32.
    decode = cfg.linear_attn_decode_backend or cfg.linear_attn_backend

    # FlashKDA is a prefill-only KDA kernel (no decode kernel) but shares the
    # backend choice list, so guard it from being selected for decode: error
    # on an explicit --linear-attn-decode-backend flashkda, and fall back to
    # triton decode when it was only inherited from base=flashkda (prefill
    # keeps FlashKDA).
    if decode == "flashkda":
        if cfg.linear_attn_decode_backend == "flashkda":
            raise ValueError(
                "--linear-attn-decode-backend flashkda is not supported: "
                "FlashKDA is prefill-only. Use "
                "--linear-attn-prefill-backend flashkda (decode stays on triton)."
            )
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_decode_backend="triton",
        )
        decode = "triton"
        logger.info(
            "FlashKDA is prefill-only; using triton for KDA decode "
            "(FlashKDA stays on prefill)."
        )

    # The u-cache verify replaces the FlashInfer bf16-state decode/verify kernels
    # (plain decode never runs under it), while FlashInfer prefill takes fp16 state.
    if (
        decode == "flashinfer"
        and cfg.mamba_ssm_dtype != "bfloat16"
        and not cfg.enable_gdn_replayssm_ucache
        and not ucache_pd_prefill
        and get_platform().is_cuda
        and torch.cuda.get_device_capability()[0] >= 10
    ):
        raise ValueError(
            "--linear-attn-decode-backend flashinfer on SM100+ requires "
            "--mamba-ssm-dtype bfloat16, "
            f"got {cfg.mamba_ssm_dtype!r}"
        )

    verify = cfg.linear_attn_verify_backend
    if verify is None and decode == "flashinfer":
        verify = "flashinfer"
    if (
        pp_spec_stable_rows_enabled()
        and verify == "flashinfer"
        and uses_kda_attention(model_config_of(server_args).hf_config)
    ):
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_verify_backend="triton",
        )
        verify = "triton"
        logger.warning(
            "SGLANG_ENABLE_PP_SPEC with KDA does not support the FlashInfer "
            "target-verify row layout; falling back "
            "--linear-attn-verify-backend to triton. FlashInfer decode is "
            "unchanged."
        )
    if (
        verify == "flashinfer"
        and cfg.mamba_ssm_dtype != "bfloat16"
        and not cfg.enable_gdn_replayssm_ucache
        and not ucache_pd_prefill
        and get_platform().is_cuda
        and torch.cuda.get_device_capability()[0] >= 10
    ):
        raise ValueError(
            "--linear-attn-verify-backend flashinfer on SM100+ requires "
            "--mamba-ssm-dtype bfloat16, "
            f"got {cfg.mamba_ssm_dtype!r}"
        )

    # SM100+ FlashInfer GDN prefill requires CUDA 13+ (CuTe DSL kernel)
    # for correctness and best performance.
    prefill = cfg.linear_attn_prefill_backend or cfg.linear_attn_backend
    cuda_version = torch.version.cuda
    cuda_major = int(cuda_version.split(".")[0]) if cuda_version is not None else 0
    if (
        prefill == "flashinfer"
        and get_platform().is_cuda
        and torch.cuda.get_device_capability()[0] >= 10
        and cuda_major < 13
    ):
        raise ValueError(
            "--linear-attn-prefill-backend flashinfer on SM100+ requires CUDA 13+, "
            f"got CUDA {cuda_version or 'unknown'}"
        )

    # ReplaySSM buffered decode guards. Runs on Triton, or Helion for KDA.
    # cuda-graph is supported (slice 1b: CUDA-graph-safe static
    # write-cursor buffers). The RADIX prefix cache is now supported (slice
    # 2b: the decode kernel force-flushes the ring into temporal[slot] on
    # the radix track boundary `seq_lens % mamba_track_interval == 0`, and
    # the COW copy-into-slot path resets the ring cursor) -- so the
    # --disable-radix-cache requirement is dropped.
    #
    # Slice 2b only wires the no_buffer mamba scheduler strategy (the
    # default). The extra_buffer strategy donates the track snapshot via
    # `donate_mamba_ping_pong_slot` with a separate ping-pong slot swap that
    # does NOT route through MambaPool.copy_from, so the ReplaySSM ring
    # cursor of the donated/kept slot would not be reset there. Handling
    # that donation path is a follow-up; for now require no_buffer.
    if cfg.enable_linear_replayssm:
        if decode not in {"triton", "helion"}:
            raise ValueError(
                "--enable-linear-replayssm requires Triton, or Helion for "
                "KDA, as the linear-attn decode backend; got "
                f"--linear-attn-decode-backend={decode!r}."
            )

        if mamba_extra_buffer_of(resolved_view(server_args)):
            raise ValueError(
                "--enable-linear-replayssm requires --mamba-radix-cache-strategy "
                "no_buffer (the default); the extra_buffer ping-pong "
                "donation path is not yet supported (follow-up). Got "
                f"--mamba-radix-cache-strategy={cfg.mamba_radix_cache_strategy!r}."
            )
        if cfg.disaggregation_mode != "null":
            # The disaggregated decode pool (HybridMambaDecodeReqToTokenPool)
            # is not wired for the ReplaySSM ring, so the flag would silently
            # no-op there; disagg also runs a different cache/coordination
            # flow that is not yet validated for ReplaySSM (follow-up).
            raise ValueError(
                "--enable-linear-replayssm is not supported under PD "
                "disaggregation yet (follow-up). Got "
                f"--disaggregation-mode={cfg.disaggregation_mode!r}."
            )
        if cfg.linear_replayssm_cache_len < 1:
            raise ValueError(
                "--linear-replayssm-cache-len must be >= 1, got "
                f"{cfg.linear_replayssm_cache_len}."
            )

    # ReplaySSM spec-verify (Part B of #28511): linear-chain target verify via
    # compact cached replay. Verify stores normalized keys, update vectors,
    # and fp32 log-decays; accepted BF16 windows are materialized with
    # compensated hi/lo accumulation. The intra-window interaction
    # uses a strictly-lower causal mask, so it is valid ONLY for a linear
    # draft chain (speculative_eagle_topk in {None, 1}, i.e. NEXTN / MTP);
    # EAGLE tree verify (topk > 1) must fall back to the recurrent verify.
    # GDN sizes the window to the draft maximum; KDA (kda_backend) keeps a
    # --linear-replayssm-cache-len window and folds via its own fused
    # verify ring-write + commit_kda_replayssm_after_verify.
    if cfg.enable_linear_replayssm_spec:
        if cfg.speculative_eagle_topk not in (None, 1):
            raise ValueError(
                "--enable-linear-replayssm-spec requires a linear draft chain "
                "(--speculative-eagle-topk in {None, 1}); the chunked verify "
                "kernel uses a strictly-lower causal mask and is invalid for "
                "EAGLE tree verify. Got "
                f"--speculative-eagle-topk={cfg.speculative_eagle_topk!r}."
            )
        if decode not in ("triton", "flashinfer"):
            raise ValueError(
                "--enable-linear-replayssm-spec requires the triton or "
                "flashinfer linear-attn decode backend, got "
                f"--linear-attn-decode-backend={decode!r}."
            )
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        ragged_mode = read_ragged_verify_mode()
        if ragged_mode is not RaggedVerifyMode.STATIC:
            # Ragged ring-writes need the KDA fold-every-commit family
            # (DSPARK/DFLASH) + the triton verify kernel (nv_cutedsl falls
            # back to it for ragged layouts). The GDN ring-write kernels do
            # not take the ragged layout and the flashinfer verify kernel
            # never writes the ring -> a stale ring would be folded; keep
            # refusing those combinations.
            _algo = (cfg.speculative_algorithm or "").upper()
            verify = cfg.linear_attn_verify_backend
            if _algo not in ("DSPARK", "DFLASH") or verify not in (
                "triton",
                "nv_cutedsl",
            ):
                raise ValueError(
                    "--enable-linear-replayssm-spec with "
                    f"SGLANG_RAGGED_VERIFY_MODE={ragged_mode.value} requires the "
                    "KDA fold-every-commit family (DSPARK/DFLASH) and a "
                    "ring-writing verify kernel (--linear-attn-verify-backend "
                    "triton or nv_cutedsl); got "
                    f"algorithm={cfg.speculative_algorithm!r}, "
                    f"verify={verify!r}. Use SGLANG_RAGGED_VERIFY_MODE=static."
                )
        if cfg.disaggregation_mode == "prefill":
            raise ValueError(
                "--enable-linear-replayssm-spec is not supported on a PD "
                "prefill server: the ring is spec-verify-only scratch and "
                "the prefill server never runs spec verify."
            )
        if cfg.enable_linear_replayssm:
            raise ValueError(
                "--enable-linear-replayssm-spec and --enable-linear-replayssm are "
                "mutually exclusive: they share the ring storage but drive it "
                "with incompatible cursor protocols (per-decode-forward vs "
                "per-verify-commit advance)."
            )
        if cfg.mamba_ssm_dtype is None:
            logger.info(
                "--enable-linear-replayssm-spec: setting --mamba-ssm-dtype "
                "float32 (cached replay uses compensated checkpoint "
                "projection and materialization)."
            )
            declare_resolution(
                server_args,
                "_handle_linear_attn_backend",
                mamba_ssm_dtype="float32",
            )
        elif cfg.mamba_ssm_dtype != "float32":
            logger.warning(
                "--enable-linear-replayssm-spec with --mamba-ssm-dtype=%s: the "
                "compact checkpoint is materialized after each accepted "
                "verify window; validate long-sequence accuracy and throughput.",
                cfg.mamba_ssm_dtype,
            )


# Branch-only Qwen3.8 GDN knobs that would route a target verify through their own
# conv or in-projection path; read raw at their call sites, so mirrored here.
_Q38_GDN_VERIFY_KNOBS = ("Q38_GDN_FRONT", "Q38_GDN_INPROJ_CONV", "Q38_GDN_PDL")
# Admitted under SGLANG_ENABLE_GDN_UCACHE_FRONT: the front (projection views and the verify
# conv) feeds the u-cache verify the same q / k / v / b / a values; Q38_GDN_PDL only picks the
# ReplaySSM verify kernel, which the u-cache verify never calls.
_Q38_GDN_UCACHE_FRONT_KNOBS = ("Q38_GDN_FRONT", "Q38_GDN_PDL")


def _check_gdn_replayssm_ucache(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    flag = "--enable-gdn-replayssm-ucache"
    _check_gdn_replayssm_ucache_model(server_args, flag=flag)
    _check_gdn_replayssm_ucache_spec(cfg, flag=flag)
    _check_gdn_replayssm_ucache_cache(cfg, flag=flag)
    _check_gdn_replayssm_ucache_megakernel(cfg, flag=flag)
    if cfg.mamba_ssm_dtype is None:
        logger.info(f"{flag}: setting --mamba-ssm-dtype float16 (UMMA fp16 state).")
        declare_resolution(
            server_args, "_handle_linear_attn_backend", mamba_ssm_dtype="float16"
        )
    elif cfg.mamba_ssm_dtype not in _GDN_UCACHE_STATE_DTYPES:
        raise ValueError(
            f"{flag} requires --mamba-ssm-dtype float16 or bfloat16 (the UMMA kernels "
            f"keep a 16-bit state pool); got {cfg.mamba_ssm_dtype!r}."
        )


# --mamba-ssm-dtype values the u-cache verify takes -> FlashInfer's GDN_UCACHE_STATE_DTYPE.
_GDN_UCACHE_STATE_DTYPES = {"float16": "fp16", "bfloat16": "bf16"}


def _pin_gdn_ucache_state_dtype_env(cfg: Any, *, flag: str) -> None:
    """Sets GDN_UCACHE_STATE_DTYPE to the state pool's dtype (fp16 / bf16), refusing
    another value, when decode-time radix inserts load FlashInfer's
    gdn_prefix_materialize."""
    # PM fixes its state dtype when flashinfer.gdn_kernels is first imported;
    # scheduler processes inherit this. The UMMA verify kernels take their dtypes
    # from the tensors, so the other configs leave the variable alone. After
    # _check_gdn_replayssm_ucache_cache, decode inserts imply an extra_buffer
    # strategy, which is when the backend builds the track materializer.
    if (
        cfg.disable_radix_cache
        or cfg.radix_cache_skip_decode_insert
        or not gdn_ucache_track_rings_supported()
    ):
        return
    # None resolves to float16 (_check_gdn_replayssm_ucache)
    want = _GDN_UCACHE_STATE_DTYPES.get(cfg.mamba_ssm_dtype, "fp16")
    value = os.environ.setdefault("GDN_UCACHE_STATE_DTYPE", want)
    if value.strip().lower() != want:
        raise ValueError(
            f"{flag} needs GDN_UCACHE_STATE_DTYPE={want} (the {cfg.mamba_ssm_dtype} "
            f"state pool for gdn_prefix_materialize); got {value!r}."
        )


def _check_gdn_replayssm_ucache_model(server_args: Any, *, flag: str) -> None:
    import torch

    from sglang.srt.configs.hybrid_arch import hybrid_gdn_config

    model_config = model_config_of(server_args)
    if hybrid_gdn_config(model_config) is None or uses_kda_attention(
        model_config.hf_config
    ):
        raise ValueError(f"{flag} requires a GDN hybrid linear-attention model.")
    if not get_platform().is_cuda or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        raise ValueError(f"{flag} requires an SM100, SM103 or SM107 CUDA GPU.")


def _check_gdn_replayssm_ucache_spec(cfg: Any, *, flag: str) -> None:
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    if cfg.speculative_algorithm is None:
        raise ValueError(f"{flag} requires speculative decoding (it is a verify path).")
    if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
        raise ValueError(f"{flag} requires SGLANG_RAGGED_VERIFY_MODE=static.")
    if pp_spec_stable_rows_enabled():
        raise ValueError(f"{flag} does not support SGLANG_ENABLE_PP_SPEC.")
    if cfg.enable_linear_replayssm or cfg.enable_linear_replayssm_spec:
        raise ValueError(
            f"{flag} is mutually exclusive with --enable-linear-replayssm and "
            "--enable-linear-replayssm-spec."
        )


def _check_gdn_replayssm_ucache_cache(cfg: Any, *, flag: str) -> None:
    # The tree must hold states with an empty window: prefill writes them, and
    # each verify commit materializes decode-time track states into the extra
    # buffer; every target extend restarts its slot's window.
    # TODO(ameynaik-hub): no_buffer decode inserts need the live slot's window
    # folded before its finish donation.
    if not cfg.disable_radix_cache:
        decode_inserts = not cfg.radix_cache_skip_decode_insert
        if decode_inserts and cfg.mamba_radix_cache_strategy not in (
            "extra_buffer",
            "extra_buffer_lazy",
        ):
            raise ValueError(
                f"{flag} with the radix cache needs --mamba-radix-cache-strategy "
                "extra_buffer or extra_buffer_lazy, or --radix-cache-skip-decode-insert; "
                f"got {cfg.mamba_radix_cache_strategy!r}: a no_buffer finish would "
                "donate a checkpoint that lags its unfolded window."
            )
        if cfg.disaggregation_mode != "null":
            raise ValueError(
                f"{flag} supports the radix cache in aggregated serving only; "
                f"got --disaggregation-mode={cfg.disaggregation_mode!r}."
            )
        if cfg.enable_session_radix_cache:
            raise ValueError(
                f"{flag} does not support --enable-session-radix-cache."
            )
    if cfg.enable_int8_mamba_checkpoint:
        raise ValueError(
            f"{flag} does not support --enable-int8-mamba-checkpoint: the "
            "u-cache keeps an fp16 checkpoint pool."
        )
    if cfg.enable_mixed_chunk:
        raise ValueError(
            f"{flag} does not support --enable-mixed-chunk: decode rows of a mixed "
            "batch would read the checkpoint without its unfolded window."
        )
    # A PD decode role holds its slots' rings and cursors from pre-allocation on (the
    # prefill's state lands in a slot whose window is empty); a PD prefill runs no verify.
    pd_decode = (
        cfg.disaggregation_mode == "decode" and envs.SGLANG_ENABLE_GDN_UCACHE_PD.get()
    )
    if cfg.disaggregation_mode != "null" and not pd_decode:
        raise ValueError(
            f"{flag} does not support PD disaggregation except on a decode role "
            "with SGLANG_ENABLE_GDN_UCACHE_PD=1; got "
            f"--disaggregation-mode={cfg.disaggregation_mode!r}."
        )
    # TODO(ameynaik-hub): support sessions by folding the window into the
    # checkpoint before an extend on a held slot; resetting hist_len alone is wrong.
    if cfg.enable_streaming_session:
        raise ValueError(
            f"{flag} does not support --enable-streaming-session: a session turn "
            "reuses its mamba slot, and the next prefill would read the checkpoint "
            "without its unfolded window."
        )
    # Page-major layout requires unified memory, so this covers both flags.
    if cfg.enable_unified_memory or cfg.enable_page_major_kv_layout:
        raise ValueError(
            f"{flag} does not support --enable-unified-memory or "
            "--enable-page-major-kv-layout: the arena state pool (StateView) "
            "allocates no u-cache rings."
        )


def _check_gdn_replayssm_ucache_megakernel(cfg: Any, *, flag: str) -> None:
    if cfg.enable_nvidia_megakernel:
        raise ValueError(
            f"{flag} cannot run with --enable-nvidia-megakernel: its verify step "
            "reads the GDN pool without the u-cache rings."
        )
    # A late-joined cursor commit from a slot's previous owner can land after
    # the forward-stream extend reset (reset_gdn_ucache_cursors). The guarded
    # SGLANG_ENABLE_POST_VERIFY_LATE_JOIN joins before every prefill and orders
    # slot hand-out after the pending commit, so it stays allowed.
    if envs.SGLANG_PLB_COMMIT_LATE_JOIN.get():
        raise ValueError(f"{flag} cannot run with SGLANG_PLB_COMMIT_LATE_JOIN.")
    if envs.SGLANG_Q38C_MK_GDN.get():
        raise ValueError(f"{flag} cannot run with SGLANG_Q38C_MK_GDN.")
    for name in _Q38_GDN_VERIFY_KNOBS:
        if os.environ.get(name, "0") != "1":
            continue
        if (
            name in _Q38_GDN_UCACHE_FRONT_KNOBS
            and envs.SGLANG_ENABLE_GDN_UCACHE_FRONT.get()
        ):
            logger.info("SGLANG_ENABLE_GDN_UCACHE_FRONT: %s=1 with %s.", name, flag)
            continue
        raise ValueError(f"{flag} cannot run with {name}=1.")


def _is_gdn_ucache_pd_prefill(cfg: Any) -> bool:
    """A PD prefill feeding u-cache decoders: it ships the 16-bit GDN state they keep, and
    runs no decode or verify kernel, so the bf16-state FlashInfer checks do not apply."""
    if (
        not envs.SGLANG_ENABLE_GDN_UCACHE_PD.get()
        or cfg.disaggregation_mode != "prefill"
    ):
        return False
    # The transfer copies state bytes as is, so the prefill keeps its decoders' state
    # dtype (the PD handshake checks they match, see gdn_ucache_pd_dtype_tag).
    if cfg.mamba_ssm_dtype not in _GDN_UCACHE_STATE_DTYPES:
        raise ValueError(
            "SGLANG_ENABLE_GDN_UCACHE_PD=1 on a PD prefill requires --mamba-ssm-dtype "
            "float16 or bfloat16, the GDN state of its u-cache decoders; got "
            f"{cfg.mamba_ssm_dtype!r}."
        )
    logger.info(
        "SGLANG_ENABLE_GDN_UCACHE_PD: PD prefill keeps a %s GDN state for "
        "u-cache decoders.",
        cfg.mamba_ssm_dtype,
    )
    return True


def handle_gdn_replayssm_ucache_spec_shape(server_args: Any) -> None:
    """Validate the resolved draft shape for --enable-gdn-replayssm-ucache.

    Runs after the speculative hook: NGRAM forces topk > 1, and EAGLE-family
    resolution may rewrite the draft-token count.
    """
    cfg = resolving_view(server_args)
    if not cfg.enable_gdn_replayssm_ucache:
        return
    flag = "--enable-gdn-replayssm-ucache"
    if cfg.speculative_algorithm not in ("EAGLE", "EAGLE3"):
        raise ValueError(
            f"{flag} requires a linear EAGLE / EAGLE3 / NEXTN draft chain; got "
            f"--speculative-algorithm {cfg.speculative_algorithm!r}."
        )
    if cfg.speculative_eagle_topk != 1:
        raise ValueError(
            f"{flag} requires a linear draft chain (--speculative-eagle-topk 1); "
            f"got {cfg.speculative_eagle_topk!r}."
        )
    num_draft_tokens = cfg.speculative_num_draft_tokens
    if num_draft_tokens is None or not 1 <= num_draft_tokens <= 8:
        raise ValueError(
            f"{flag} supports 1 to 8 draft tokens per verify; got "
            f"--speculative-num-draft-tokens={num_draft_tokens}."
        )
    # Adaptive tiers verify up to max candidate step + 1 tokens; the pool sizes
    # the window fold threshold from this width, and the kernel takes T <= 8.
    max_num_draft_tokens = max_speculative_num_draft_tokens(server_args)
    if max_num_draft_tokens > 8:
        raise ValueError(
            f"{flag} supports 1 to 8 draft tokens per verify; the "
            f"--speculative-adaptive candidate steps reach {max_num_draft_tokens} "
            "(largest candidate step + 1)."
        )


def handle_multi_item_scoring(server_args: Any):
    """Setup and validate multi-item scoring constraints.

    Auto-disables settings incompatible with MIS mechanics (CUDA graph,
    radix cache, chunked prefill). Asserts on attention backend since
    changing it silently could surprise users who intentionally picked
    a non-flashinfer backend.
    """

    cfg = resolving_view(server_args)
    if not cfg.enable_mis:
        return

    if cfg.cuda_graph_config.decode.backend != Backend.DISABLED:
        logger.warning("CUDA graph is disabled because --enable-mis is set.")
    declare_resolution(
        server_args,
        "_handle_multi_item_scoring",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
        ),
    )
    declare_resolution(
        server_args,
        "_handle_multi_item_scoring",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        ),
    )

    if not cfg.disable_radix_cache:
        logger.warning("Radix cache is disabled because --enable-mis is set.")
        declare_resolution(
            server_args,
            "_handle_multi_item_scoring",
            disable_radix_cache=True,
        )

    if cfg.chunked_prefill_size != -1:
        logger.warning("Chunked prefill is disabled because --enable-mis is set.")
        declare_resolution(
            server_args,
            "_handle_multi_item_scoring",
            chunked_prefill_size=-1,
        )

    prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
    assert prefill_backend == "flashinfer" and decode_backend == "flashinfer", (
        "Multi-item scoring requires flashinfer attention backend for custom attention mask support. "
        f"Please set --attention-backend flashinfer when using --enable-mis. "
        f"Current backends: prefill={prefill_backend}, decode={decode_backend}"
    )


def handle_deterministic_inference(server_args: Any):
    from sglang.srt.server_args import (
        RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND,
    )

    cfg = resolving_view(server_args)
    if cfg.rl_on_policy_target is not None:
        logger.warning("Enable deterministic inference because of rl_on_policy_target.")
        declare_resolution(
            server_args,
            "_handle_deterministic_inference",
            enable_deterministic_inference=True,
        )

        # For VLM
        envs.SGLANG_VLM_CACHE_SIZE_MB.set(0)
        # TODO remove this environment variable as a whole
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.set(True)

    if cfg.enable_deterministic_inference:
        if cfg.enable_aiter_allreduce_fusion:
            logger.warning(
                "Disable --enable-aiter-allreduce-fusion because deterministic inference is enabled."
            )
            declare_resolution(
                server_args,
                "_handle_deterministic_inference",
                enable_aiter_allreduce_fusion=False,
            )

        # Moved to the resolution pipeline (arg_groups/overrides.py:
        # _deterministic_allreduce_fusion_disable), invoked here at its
        # legacy slot.

        run_post_process_pass(server_args, _deterministic_allreduce_fusion_disable)

        # The forced-pytorch sampling write and the attention backend
        # fill/validation moved to the resolution pipeline
        # (arg_groups/overrides.py), invoked at their legacy slots.

        run_post_process_pass(server_args, _deterministic_sampling_backend)
        is_deepseek_model = False
        if parse_connector_type(cfg.model_path) != ConnectorType.INSTANCE:
            try:
                hf_config = model_config_of(server_args).hf_config
                model_arch = hf_config.architectures[0]
                is_deepseek_model = model_arch in [
                    "DeepseekV2ForCausalLM",
                    "DeepseekV3ForCausalLM",
                    "DeepseekV32ForCausalLM",
                    "MistralLarge3ForCausalLM",
                    "PixtralForConditionalGeneration",
                    "GlmMoeDsaForCausalLM",
                    "Glm4MoeLiteForCausalLM",
                    "Glm5NextForConditionalGeneration",
                ]
            except Exception:
                pass

        # Check attention backend
        run_post_process_pass(server_args, _deterministic_attention_backend)

        attention_backend = resolved_view(server_args).attention_backend
        if is_deepseek_model:
            if attention_backend not in RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND:
                raise ValueError(
                    f"Currently only {RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND} attention backends are supported for deterministic inference with absorbed-MLA models. But you're using {attention_backend}."
                )
            if attention_backend == "fa4" and not get_platform().is_sm100_or_sm110:
                raise ValueError(
                    "Deterministic inference with absorbed-MLA models on the fa4 "
                    "attention backend requires SM100/SM110: it runs "
                    "absorbed MLA, whose qv argument flash_attn.cute only "
                    "implements on those archs."
                )

        if attention_backend not in RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND:
            # Currently, only certain backends support radix cache. Support for other backends is in progress
            declare_resolution(
                server_args,
                "_handle_deterministic_inference",
                disable_radix_cache=True,
            )
            logger.warning(
                f"Currently radix cache is not compatible with {attention_backend} attention backend for deterministic inference. It will be supported in the future."
            )

        # Check TP size
        if cfg.tp_size > 1:
            if get_platform().is_hip:
                # AMD: use 1-stage all-reduce kernel which is inherently deterministic
                # (each GPU reads all data from all GPUs, reduces locally in fixed order)
                run_post_process_pass(server_args, _deterministic_rocm_rccl_check)
                logger.info("AMD/ROCm: Using 1-stage all-reduce kernel (deterministic)")
            else:
                # CUDA: use NCCL tree algorithm
                os.environ["NCCL_ALGO"] = "allreduce:tree"
                # Not declared: set_default_server_args() writes this field
                # too, through its `args` parameter, so a declaration here
                # would be a second source for one field.
                declare_resolution(
                    server_args,
                    "_handle_deterministic_inference",
                    disable_custom_all_reduce=True,
                )
                # should_torch_symm_mem_allreduce() takes the
                # symmetric-memory path only below a byte threshold, so
                # which reduce runs would follow the token count.
                declare_resolution(
                    server_args,
                    "_handle_deterministic_inference",
                    enable_torch_symm_mem=False,
                )
                # Each channel carries a differently shaped tree and the
                # channel count is picked from the message size, so a
                # token's reduction order would follow the token count.
                nchannels = str(envs.SGLANG_DETERMINISTIC_NCCL_NCHANNELS.get())
                os.environ["NCCL_MIN_NCHANNELS"] = nchannels
                os.environ["NCCL_MAX_NCHANNELS"] = nchannels
                logger.warning(
                    "NCCL_ALGO is set to 'allreduce:tree', the NCCL channel count is pinned, and custom and symmetric-memory all reduce are disabled for deterministic inference when TP size > 1."
                )
