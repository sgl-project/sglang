# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the GPU memory budget."""

from __future__ import annotations

import copy
import logging
import math
from typing import Any, Optional, Sequence

from sglang.srt.arg_groups.arg_utils import with_fallback
from sglang.srt.arg_groups.auto_kv_sizing import (
    auto_kv_sizing_candidate,
    decide_auto_kv_sizing,
    record_auto_kv_sizing,
)
from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import (
    caller_supplied,
    declare_resolution,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.device import get_device_memory_capacity

logger = logging.getLogger(__name__)

_DEFAULT_PP_PREFILL_CUDA_GRAPH_MAX_TOKENS = 8192

# DeepEP a2a can hang capturing a breakable prefill bucket that is not a
# multiple of this (see cuda_graph_hook.apply_deepep_adjustments, which rounds
# the generic schedule up to it).
_DEEPEP_PREFILL_BUCKET_MULTIPLE = 8


def finalize_prefill_token_budget(server_args: Any) -> None:
    """Raise ``max_prefill_tokens`` to the resolved chunk size when it is smaller.

    Compares with the raw input rather than an earlier resolution, so a caller
    that later changes the chunk size can run it again to refit the budget.
    """
    cfg = resolving_view(server_args)
    requested = with_fallback(
        type(server_args), "max_prefill_tokens", server_args.max_prefill_tokens
    )
    if server_args.max_prefill_tokens is None:
        # Keep model defaults, without reusing this pass's earlier chunk expansion.
        for source, values in reversed(
            vars(server_args).get("_resolved_overrides") or ()
        ):
            if (
                source != "finalize_prefill_token_budget"
                and "max_prefill_tokens" in values
            ):
                requested = values["max_prefill_tokens"]
                break
    chunk = cfg.chunked_prefill_size
    target = requested if chunk is None or chunk <= 0 else max(chunk, requested)
    if target == cfg.max_prefill_tokens:
        return
    declare_resolution(
        server_args, "finalize_prefill_token_budget", max_prefill_tokens=target
    )
    if target > requested:
        logger.info(
            "Raising max_prefill_tokens from %d to the chunked prefill size %d.",
            requested,
            target,
        )


def handle_offload_compatibility(server_args: Any) -> None:
    """Flag-only check; re-run after the model overrides fill in the PLE default."""
    cfg = resolving_view(server_args)
    if cfg.ple_offload_embedding and (
        cfg.cpu_offload_gb > 0 or cfg.offload_group_size > 0
    ):
        raise ValueError(
            "--ple-offload-embedding cannot be combined with "
            "--cpu-offload-gb or --offload-group-size: generic layer offload "
            "would stage the pinned PLE embedding back to the device."
        )

    if cfg.ple_offload_backend == "file" and cfg.ple_offload_embedding is False:
        raise ValueError(
            "--ple-offload-backend file requires --ple-offload-embedding: "
            "the file-backed table is the offloaded table."
        )


def dllm_prefill_graph_alignment(
    server_args: Any, *, dllm_config: Any = None
) -> Optional[int]:
    """Bucket granularity for opt-in multi-block pure dLLM prefill graphs.

    Returns ``block_size`` (or ``lcm(block_size, 8)`` under DeepEP) when
    multi-block pure dLLM prefill uses Breakable CUDA graphs, and ``None``
    otherwise so default single-block launches keep the baseline schedule.
    """
    cfg = resolving_view(server_args)
    if cfg.dllm_algorithm is None:
        return None
    if cfg.cuda_graph_config.prefill.backend != Backend.BREAKABLE:
        return None

    from sglang.srt.dllm.config import DllmConfig, uses_multi_block_prefill

    if dllm_config is None:
        dllm_config = DllmConfig.from_server_args(server_args)
    if not uses_multi_block_prefill(dllm_config):
        return None
    if resolved_view(server_args).moe_a2a_backend == "deepep":
        return math.lcm(dllm_config.block_size, _DEEPEP_PREFILL_BUCKET_MULTIPLE)
    return dllm_config.block_size


def _bound_dllm_prefill_buckets(
    *,
    alignment: int,
    prefill_block_size: int,
    max_tokens: int,
    max_buckets: int,
    generic_buckets: Sequence[int],
) -> list[int]:
    if max_tokens < alignment:
        return []
    if max_tokens // alignment <= max_buckets:
        return list(range(alignment, max_tokens + 1, alignment))

    # Keep full-chunk totals and alignment-snapped generic buckets within the
    # baseline capture count so graph memory stays bounded on small blocks.
    chunk_step = math.lcm(alignment, prefill_block_size)
    anchors: set[int] = {alignment, max_tokens}
    if max_tokens // chunk_step <= max_buckets:
        anchors.update(range(chunk_step, max_tokens + 1, chunk_step))
    snapped = {
        size // alignment * alignment
        for size in generic_buckets
        if alignment <= size <= max_tokens
    }
    merged = sorted(anchors | snapped)
    if len(merged) <= max_buckets:
        return merged

    ordered_anchors = sorted(anchors)
    if len(ordered_anchors) >= max_buckets:
        if max_buckets == 1:
            return [max_tokens]
        last = len(ordered_anchors) - 1
        indices = {round(i * last / (max_buckets - 1)) for i in range(max_buckets)}
        return [ordered_anchors[i] for i in sorted(indices)]

    extras = [value for value in merged if value not in anchors]
    remaining = max_buckets - len(ordered_anchors)
    if remaining == 1:
        picked = [extras[len(extras) // 2]]
    else:
        last = len(extras) - 1
        indices = {round(i * last / (remaining - 1)) for i in range(remaining)}
        picked = [extras[i] for i in sorted(indices)]
    return sorted(ordered_anchors + picked)


def generate_dllm_prefill_cuda_graph_batch_sizes(
    server_args: Any, max_bs: int
) -> Optional[list[int]]:
    """Generate aligned aggregate-token buckets for multi-block dLLM prefill.

    Bidirectional block attention requires exact bucket matches in
    ``PrefillCudaGraphRunner``. Returns ``None`` for default single-block runs
    and caps multi-block capture counts to the baseline prefill bucket budget.
    """
    cfg = resolving_view(server_args)
    if cfg.dllm_algorithm is None:
        return None
    if cfg.cuda_graph_config.prefill.backend != Backend.BREAKABLE:
        return None

    from sglang.srt.arg_groups.cuda_graph_hook import (
        generate_prefill_cuda_graph_batch_sizes,
    )
    from sglang.srt.dllm.config import DllmConfig

    dllm_config = DllmConfig.from_server_args(server_args)
    alignment = dllm_prefill_graph_alignment(server_args, dllm_config=dllm_config)
    if alignment is None:
        return None

    max_tokens = dllm_config.prefill_block_size * dllm_config.max_running_requests
    if cfg.max_prefill_tokens is not None:
        max_tokens = min(max_tokens, cfg.max_prefill_tokens)
    max_tokens = min(max_tokens, max_bs)
    max_tokens = max_tokens // alignment * alignment
    generic_buckets = generate_prefill_cuda_graph_batch_sizes(max_bs)
    max_buckets = max(1, len(generic_buckets))
    exact_count = max_tokens // alignment if max_tokens > 0 else 0
    capture_bs = _bound_dllm_prefill_buckets(
        alignment=alignment,
        prefill_block_size=dllm_config.prefill_block_size,
        max_tokens=max_tokens,
        max_buckets=max_buckets,
        generic_buckets=generic_buckets,
    )
    if not capture_bs:
        logger.warning(
            "No dLLM prefill CUDA graph bucket fits alignment=%d within "
            "the prefill budget. Pure dLLM prefill will run eager.",
            alignment,
        )
    elif len(capture_bs) < exact_count:
        logger.info(
            "Bounded dLLM prefill CUDA graph buckets to %d of %d aligned "
            "totals: alignment=%d, max_tokens=%d. Totals between buckets "
            "run eager.",
            len(capture_bs),
            exact_count,
            alignment,
            max_tokens,
        )
    elif alignment != dllm_config.block_size:
        logger.info(
            "Configured %d dLLM prefill CUDA graph buckets: alignment=%d, "
            "coarsened from the %d-token block for DeepEP, max_tokens=%d. "
            "Prefill totals that miss a bucket run eager.",
            len(capture_bs),
            alignment,
            dllm_config.block_size,
            max_tokens,
        )
    else:
        logger.info(
            "Configured %d exact dLLM prefill CUDA graph buckets: "
            "alignment=%d, max_tokens=%d",
            len(capture_bs),
            alignment,
            max_tokens,
        )
    return capture_bs


def generate_effective_prefill_cuda_graph_batch_sizes(
    server_args: Any, max_bs: int
) -> list[int]:
    """Use dLLM prefill buckets when multi-block prefill is active, else generic."""
    from sglang.srt.arg_groups.cuda_graph_hook import (
        generate_prefill_cuda_graph_batch_sizes,
    )

    dllm_capture_bs = generate_dllm_prefill_cuda_graph_batch_sizes(server_args, max_bs)
    if dllm_capture_bs is not None:
        return dllm_capture_bs
    capture_bs = generate_prefill_cuda_graph_batch_sizes(max_bs)
    cfg = resolving_view(server_args)
    if (
        cfg.dllm_algorithm is not None
        and cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE
        and resolved_view(server_args).moe_a2a_backend == "deepep"
    ):
        return sorted({((b + 7) // 8) * 8 for b in capture_bs})
    return capture_bs


def handle_gpu_memory_settings(server_args: Any):
    """
    Configure GPU memory-dependent settings including
    chunked_prefill_size, cuda_graph_config[decode].max_bs, and mem_fraction_static.

    Here are our heuristics:
    - Set chunked_prefill_size and cuda_graph_config[decode].max_bs based on the GPU memory capacity.
      This is because GPUs with more memory are generally more powerful, we need to use a larger
      chunked_prefill_size and a larger decode max_bs to fully utilize the GPU.
    - Then set mem_fraction_static based on chunked_prefill_size and decode max_bs.

      GPU memory capacity = model weights + KV cache pool + activations + cuda graph buffers

      The argument mem_fraction_static is defined as (model weights + KV cache pool) / GPU memory capacity,
      or equivalently, mem_fraction_static = (GPU memory capacity - activations - cuda graph buffers) / GPU memory capacity.

      In order to compute mem_fraction_static, we need to estimate the size of activations and cuda graph buffers.
      The activation memory is proportional to the chunked_prefill_size.
      The cuda graph memory is proportional to the decode max_bs.
      We use reserved_mem = chunked_prefill_size * 1.5 + max_bs * 2 to estimate the size of activations and cuda graph buffers in GB,
      and set mem_fraction_static = (GPU memory capacity - reserved_mem) / GPU memory capacity.

      Model-specific estimates can replace the generic activation reserve.

      The coefficient 1.5 is a heuristic value, in the future, we can do better estimation by looking at the model types, hidden sizes or even do a dummy run.
    """
    from sglang.srt.arg_groups.cuda_graph_hook import (
        generate_cpu_graph_batch_sizes,
        generate_decode_cuda_graph_batch_sizes,
    )

    cfg = resolving_view(server_args)
    gpu_mem = get_device_memory_capacity(cfg.device)
    # A copy, so an earlier declaration keeps the value it recorded.
    cuda_graph_config = copy.deepcopy(cfg.cuda_graph_config)
    decode_cuda_graph_config = cuda_graph_config.decode
    prefill_cuda_graph_config = cuda_graph_config.prefill
    decode_max_bs_is_default = decode_cuda_graph_config.max_bs is None

    # ------------------------------------------------------------------
    # GPU-dependent capacity defaults
    # ------------------------------------------------------------------

    if gpu_mem is None:
        chunk_size, max_bs = 4096, 160
    elif gpu_mem < 20 * 1024:
        chunk_size, max_bs = 2048, 8
    elif gpu_mem < 60 * 1024:
        # A10, RTX 4090/5090, A100 40GB and L40S. Capturing up to 128
        # avoids eager decode for ~0.14 GB on 4090 (#33483, #46132).
        chunk_size, max_bs = 4096, 160
        if decode_max_bs_is_default and cfg.tp_size < 4:
            max_bs = 128
    elif gpu_mem < 160 * 1024:
        # A100 80GB, H100, H20 and H200.
        chunk_size, max_bs = 8192, 512
        if decode_max_bs_is_default and cfg.tp_size < 4:
            max_bs = 256
    else:
        # B200, MI300.
        chunk_size, max_bs = 16384, 512

    if cfg.chunked_prefill_size is None:
        declare_resolution(
            server_args, "_handle_gpu_memory_settings", chunked_prefill_size=chunk_size
        )
    if decode_max_bs_is_default:
        decode_cuda_graph_config.max_bs = max_bs

    # Cover every batch one DP rank can run, so the default never runs eager.
    if decode_max_bs_is_default and cfg.max_running_requests is not None:
        decode_cuda_graph_config.max_bs = max(
            1, cfg.max_running_requests // cfg.attn_dp_size
        )

    from sglang.srt.arg_groups.model_overrides.qwen3_vl import (
        expand_multimodal_decode_graph_to_running_limit,
    )

    expand_multimodal_decode_graph_to_running_limit(
        server_args, decode_cuda_graph_config, gpu_mem
    )

    # ------------------------------------------------------------------
    # CUDA graph batch-size materialization
    # ------------------------------------------------------------------
    if cfg.device != "cpu":
        if decode_cuda_graph_config.bs is None:
            decode_cuda_graph_config.bs = generate_decode_cuda_graph_batch_sizes(
                server_args, decode_cuda_graph_config.max_bs
            )
        else:
            decode_cuda_graph_config.max_bs = max(decode_cuda_graph_config.bs)
    else:
        # CPU graphs use torch.compile. An explicit list takes precedence
        # over decode.max_bs, then the torch_compile_max_bs default.
        if decode_cuda_graph_config.bs is not None:
            max_bs = max(decode_cuda_graph_config.bs)
        elif (Phase.DECODE, "max_bs") in getattr(
            server_args, "_cuda_graph_config_locked", set()
        ):
            max_bs = decode_cuda_graph_config.max_bs
        else:
            max_bs = cfg.torch_compile_max_bs

        declare_resolution(
            server_args, "_handle_gpu_memory_settings", torch_compile_max_bs=max_bs
        )
        decode_cuda_graph_config.max_bs = max_bs
        if decode_cuda_graph_config.bs is None:
            decode_cuda_graph_config.bs = generate_cpu_graph_batch_sizes(server_args)

        assert cfg.torch_compile_max_bs > 0, (
            "cuda_graph_config[decode].bs should contain positive batch sizes"
        )
        decode_cuda_graph_config.max_bs = cfg.torch_compile_max_bs

    if prefill_cuda_graph_config.max_bs is None:
        if (
            not use_mla_backend(server_args)
            or auto_kv_sizing_candidate(server_args).active
        ):
            prefill_cuda_graph_config.max_bs = cfg.chunked_prefill_size
        else:
            prefill_cuda_graph_config.max_bs = min(8192, cfg.chunked_prefill_size)

        # For opt-in PP breakable graphs, capture small aggregate-token
        # buckets by default and leave larger forwards on the eager path.
        # Explicit max_bs or bs settings retain their existing semantics.
        if (
            cfg.pp_size > 1
            and prefill_cuda_graph_config.backend == Backend.BREAKABLE
            and (Phase.PREFILL, "bs") not in server_args._cuda_graph_config_locked
            and prefill_cuda_graph_config.max_bs
            > _DEFAULT_PP_PREFILL_CUDA_GRAPH_MAX_TOKENS
        ):
            prefill_cuda_graph_config.max_bs = _DEFAULT_PP_PREFILL_CUDA_GRAPH_MAX_TOKENS

        # If max_total_tokens is set, cap prefill max_bs to not exceed max_total_tokens.
        if cfg.max_total_tokens is not None:
            prefill_cuda_graph_config.max_bs = min(
                prefill_cuda_graph_config.max_bs, cfg.max_total_tokens
            )

        # For Llama2 series models, max_bs is limited to 4096.
        # TODO(yuwei): remove this after the issue is fixed
        if "llama-2" in cfg.model_path.lower():
            prefill_cuda_graph_config.max_bs = min(
                prefill_cuda_graph_config.max_bs, 4096
            )

    if prefill_cuda_graph_config.bs is None:
        prefill_cuda_graph_config.bs = (
            generate_effective_prefill_cuda_graph_batch_sizes(
                server_args, prefill_cuda_graph_config.max_bs
            )
        )

    if cuda_graph_config != cfg.cuda_graph_config:
        declare_resolution(
            server_args,
            "_handle_gpu_memory_settings",
            cuda_graph_config=cuda_graph_config,
        )

    # ------------------------------------------------------------------
    # Symmetric-memory preallocation
    # ------------------------------------------------------------------

    if cfg.enable_symm_mem and envs.SGLANG_SYMM_MEM_PREALLOC_GB_SIZE.set_if_unset(4):
        logger.warning(
            "Symmetric memory is enabled, setting symmetric memory prealloc size to 4GB as default."
            "Use environment variable SGLANG_SYMM_MEM_PREALLOC_GB_SIZE to change the prealloc size."
        )


def handle_mem_fraction_static(server_args: Any):
    """Runs after every hook that changes the decision's inputs (model attention
    defaults, backend fallbacks, CUDA graph backends and buckets, prefill CP),
    so the fraction and the runtime KV pool rely on the same decision.
    """
    cfg = resolving_view(server_args)
    gpu_mem = get_device_memory_capacity(cfg.device)
    decode_cuda_graph_config = cfg.cuda_graph_config.decode
    decision = decide_auto_kv_sizing(server_args)
    record_auto_kv_sizing(server_args, decision)
    use_post_capture_kv_sizing = decision.active

    # A model hook's default fraction is tuned for the eager-reserve path.
    if cfg.mem_fraction_static is None or use_post_capture_kv_sizing:
        model_config = model_config_of(server_args)
        from sglang.srt.arg_groups.model_overrides.nemotron_decision import (
            apply_nemotron_decision_prefill_defaults,
            nemotron_decision_activation_reserve_mb,
        )

        apply_nemotron_decision_prefill_defaults(
            server_args, model_config, gpu_mem=gpu_mem
        )
        is_vlm = (
            model_config.is_multimodal
            and not cfg.language_only
            and not cfg.language_model_only
            and cfg.disaggregation_mode != "decode"
        )

        if use_post_capture_kv_sizing:
            # Post-capture sizing measures free memory after graph capture, so
            # skip the graph/activation reserve; keep only the floor + parallel slack.
            reserved_mem = 1536
            reserved_mem += cfg.tp_size * cfg.pp_size / 8 * 1024
        else:
            # Tokens the activation working set scales with (per serving mode).
            if cfg.disaggregation_mode == "decode":
                running_requests = (
                    cfg.max_running_requests or decode_cuda_graph_config.max_bs or 1
                )
                draft_tokens = cfg.speculative_num_draft_tokens or 1
                activation_tokens = max(running_requests * draft_tokens, 2048)
            elif cfg.chunked_prefill_size > 0:
                # Attention schedules per-rank chunks, but the FFN sees the
                # combined batch across attention DP ranks.
                activation_tokens = max(
                    cfg.chunked_prefill_size * cfg.attn_dp_size, 2048
                )
            else:
                activation_tokens = max(cfg.max_prefill_tokens, 2048)
            # Constant meta data (e.g., from attention backend) + activation slack.
            reserved_mem = 512
            decision_reserve = nemotron_decision_activation_reserve_mb(
                model_config, activation_tokens, gpu_mem
            )
            reserved_mem += (
                activation_tokens * 1.5
                if decision_reserve is None
                else decision_reserve
            )
            # Some adjustments for large parallel size
            reserved_mem += cfg.tp_size * cfg.pp_size / 8 * 1024
            reserved_mem += reserve_for_graph_mb(server_args)
            if gpu_mem is not None and gpu_mem > 60 * 1024:
                reserved_mem = max(reserved_mem, 10 * 1024)
            # Reserve headroom for DeepEP all-to-all buffers on top of the floor.
            reserved_mem += reserve_for_deepep_a2a_mb(server_args)
            # XPU: oneDNN allocates scratch space for matmul when
            # M is not a power-of-2-aligned value (e.g. M=2100).  Reserve extra
            # headroom so non-aligned prefill lengths don't hit OOM.
            if get_platform().is_xpu:
                reserved_mem += 2 * 1024

        mem_fraction_static = (
            round((gpu_mem - reserved_mem) / gpu_mem, 3)
            if gpu_mem is not None
            else 0.95
        )

        # Multimodal models need more memory for the image processing.
        if is_vlm:
            # A fixed reserve needs a capacity; otherwise keep the relative cut.
            hy4_vl = gpu_mem is not None and _is_hy4_vl(
                model_config.hf_config.architectures
            )
            mem_fraction_static = adjust_mem_fraction_for_vlm(
                mem_fraction_static,
                model_config,
                fixed_encoder_headroom=use_post_capture_kv_sizing or hy4_vl,
                gpu_mem=gpu_mem,
            )
            # The KV sizer leaves the request table to non-static memory, where it would
            # eat the encoder reserve. Speculative modes declare a bounded row cap later.
            if hy4_vl and cfg.speculative_algorithm is None:
                mem_fraction_static -= (
                    _req_to_token_table_mb(cfg, model_config.context_len) / gpu_mem
                )

        declare_resolution(
            server_args,
            "handle_mem_fraction_static",
            mem_fraction_static=mem_fraction_static,
        )

    # aiter with a long context keeps attention workspace outside the static pool.
    model_config = model_config_of(server_args)
    if (
        resolved_view(server_args).attention_backend == "aiter"
        and model_config.context_len > 8192
    ):
        if (
            caller_supplied(server_args, "mem_fraction_static")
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
                "handle_mem_fraction_static",
                mem_fraction_static=cfg.mem_fraction_static * 0.85,
            )


def reserve_for_graph_mb(server_args: Any) -> float:

    cfg = resolving_view(server_args)
    decode_cuda_graph_config = cfg.cuda_graph_config.decode
    prefill_cuda_graph_config = cfg.cuda_graph_config.prefill

    reserved_mem = 0.0
    if (
        cfg.disaggregation_mode != "prefill"
        and decode_cuda_graph_config.backend != Backend.DISABLED
    ):
        reserved_mem += decode_cuda_graph_config.max_bs * 2

    if (
        attn_dp_enabled_of(resolved_view(server_args))
        and cfg.disaggregation_mode != "prefill"
    ):
        # DP attention needs more padding for some operations, and much more for large
        # cuda graph max bs (torch allocator / implementation inefficiencies).
        reserved_mem += decode_cuda_graph_config.max_bs * cfg.attn_dp_size * 3
        if decode_cuda_graph_config.max_bs > 300:
            reserved_mem += decode_cuda_graph_config.max_bs * cfg.attn_dp_size * 1.5

    if (
        cfg.disaggregation_mode != "decode"
        and prefill_cuda_graph_config.backend != Backend.DISABLED
    ):
        if not use_mla_backend(server_args):
            # Only non-torch memory is counted; torch memory is reused by cuda graph capture.
            reserved_mem += len(prefill_cuda_graph_config.bs) * 8
        else:
            # MLA backend overhead is much higher than expected with fa3.
            reserved_mem += 1.5 * 1024

        if (
            prefill_cuda_graph_config.backend == Backend.BREAKABLE
            and resolved_view(server_args).moe_a2a_backend == "deepep"
        ):
            # Prefill-BCG DeepEP delta (bridge pool + NVL first-touch
            # during capture); decode-side DeepEP is a baseline cost.
            reserved_mem += 1 * 1024

    return reserved_mem


def reserve_for_deepep_a2a_mb(server_args: Any) -> float:
    # DeepEP all-to-all buffers captured in the decode graph are real extra
    # allocations, reserved on top of the floor.

    cfg = resolving_view(server_args)
    decode_cuda_graph_config = cfg.cuda_graph_config.decode
    if (
        cfg.disaggregation_mode != "prefill"
        and decode_cuda_graph_config.backend != Backend.DISABLED
        and resolved_view(server_args).moe_a2a_backend == "deepep"
    ):
        return 2 * 1024
    return 0.0


def _is_hy4_vl(architectures: Optional[Sequence[str]]) -> bool:
    return bool(architectures) and architectures[0] == "HYV4VLForConditionalGeneration"


def _req_to_token_table_mb(cfg: Any, context_len: int) -> float:
    """ReqToTokenPool's int32 table: one row per request plus a padding row."""
    from sglang.srt.mem_cache.kv_cache_configurator import (
        MIN_DEFAULT_MAX_RUNNING_REQUESTS,
    )

    if cfg.max_running_requests is None:
        rows = MIN_DEFAULT_MAX_RUNNING_REQUESTS
    else:
        rows = max(1, cfg.max_running_requests // cfg.attn_dp_size)
    return (rows + 1) * context_len * 4 / (1 << 20)


_VLM_FIXED_RESERVE_MB = 8 * 1024


def adjust_mem_fraction_for_vlm(
    mem_fraction_static: float,
    model_config,
    fixed_encoder_headroom: bool,
    gpu_mem,
) -> float:
    fixed_reserve = (
        mem_fraction_static - _VLM_FIXED_RESERVE_MB / gpu_mem
        if gpu_mem is not None
        else mem_fraction_static
    )
    if fixed_encoder_headroom:
        # Post-capture sizing measures the rest. A relative cut can leave
        # Hy4-VL too little static memory for its weights.
        return fixed_reserve

    vision_config = getattr(model_config.hf_config, "vision_config", None)
    if vision_config is None:
        # DeepSeek-V4.1 flattens its vision tower into top-level fields.
        if getattr(model_config.hf_config, "vision_n_layers", 0) > 0:
            return fixed_reserve
        return mem_fraction_static

    # roughly reduce the mem_fraction_static base on params of Vit
    # a base mem_fraction_static factor for regular Vit
    base_mem_fraction_reduction_ratio = 0.95

    vit_num_layers = getattr(vision_config, "num_hidden_layers", 24)
    vit_hidden_size = getattr(vision_config, "hidden_size", 1024)

    # baseline ViT params (ViT-L/14)
    baseline_vit_layers = 24
    baseline_vit_hidden_size = 1024

    # weight params count
    current_complexity_score = vit_num_layers * (vit_hidden_size**2)
    baseline_complexity_score = baseline_vit_layers * (baseline_vit_hidden_size**2)
    complexity_ratio = (
        current_complexity_score / baseline_complexity_score
        if baseline_complexity_score > 0
        else 1.0
    )

    # every time the complexity grows 100%, adjust final factor for 10%
    sensitivity_scale = 0.1
    dynamic_adjustment_factor = 1.0 - sensitivity_scale * (complexity_ratio - 1.0)
    dynamic_adjustment_factor = max(0.8, min(1.05, dynamic_adjustment_factor))

    final_overall_factor = base_mem_fraction_reduction_ratio * dynamic_adjustment_factor
    return mem_fraction_static * final_overall_factor
