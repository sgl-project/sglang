"""Gate for FlashInfer's batch-invariant attention under deterministic inference.

The batch-invariant wrappers give a token the same attention output bits
whatever the batch, the cached prefix, the prefill chunking, prefill or decode,
and CUDA graph or eager, so the flashinfer backend keeps the radix cache and
unaligned prefill chunks in deterministic mode. Everything the wrappers do not
cover is excluded here, at startup; nothing falls back per request.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_flashinfer_available

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

SUPPORTED_HEAD_DIMS = (64, 128, 256)
# FlashInfer's batch-invariant attention takes power-of-two page sizes up to this.
MAX_KV_PAGE_SIZE = 128

# Decode and paged prefill replan the wrappers of a captured CUDA graph.
_CUDA_GRAPH_WRAPPERS = (
    "BatchDecodeWithPagedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
)

_OPT_OUT_HINT = (
    "Unset SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION to use the fixed-split "
    "FA2 deterministic path."
)


@lru_cache(maxsize=1)
def flashinfer_unsupported_reason() -> Optional[str]:
    """Why the installed FlashInfer cannot run batch-invariant attention the way
    this backend drives it, or None if it can."""
    if not is_flashinfer_available():
        return "FlashInfer is not available"
    import flashinfer

    try:
        import flashinfer.batch_invariant as capabilities
    except ImportError:
        capabilities = None
    cuda_graph_wrappers = getattr(capabilities, "ATTENTION_CUDA_GRAPH_WRAPPERS", ())
    # FlashInfer builds that publish the custom-mask list also have the kernels
    # for one-token KV pages, the layout of the default --page-size.
    has_one_token_page_kernels = hasattr(
        capabilities, "ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS"
    )
    if (
        not all(name in cuda_graph_wrappers for name in _CUDA_GRAPH_WRAPPERS)
        or not has_one_token_page_kernels
    ):
        return (
            f"FlashInfer {flashinfer.__version__} has no batch-invariant attention "
            "with CUDA graph support"
        )
    return None


def _static_unsupported_reason(cfg: Any, model_config: ModelConfig) -> Optional[str]:
    """What the launch configuration alone rules out. ``cfg`` is server-args
    shaped; the same answer is needed before and after the model is built."""
    reason = flashinfer_unsupported_reason()
    if reason is not None:
        return reason
    if not get_platform().is_sm100:
        return "the GPU is not compute capability 10.x"
    prefill_backend = cfg.prefill_attention_backend or cfg.attention_backend
    decode_backend = cfg.decode_attention_backend or cfg.attention_backend
    if prefill_backend != "flashinfer" or decode_backend != "flashinfer":
        return (
            "prefill and decode must both use the flashinfer attention backend "
            f"(got {prefill_backend} / {decode_backend})"
        )
    if model_config.dtype != torch.bfloat16:
        return f"the model dtype is {model_config.dtype}, not bfloat16"
    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        return f"the KV cache dtype is {cfg.kv_cache_dtype}, not bf16"
    if (
        model_config.head_dim not in SUPPORTED_HEAD_DIMS
        or model_config.v_head_dim != model_config.head_dim
    ):
        return (
            f"head dims {model_config.head_dim} / {model_config.v_head_dim} are "
            f"outside {SUPPORTED_HEAD_DIMS}"
        )
    if not model_config.is_generation:
        return "the model is not a causal generation model"
    if model_config.is_encoder_decoder:
        return "cross-attention is not supported"
    if model_config.is_hybrid_swa or model_config.attention_chunk_size is not None:
        return "sliding-window attention is not supported"
    if cfg.speculative_algorithm is not None:
        return "speculative decoding is not supported"
    if cfg.enable_mis:
        return "multi-item scoring is not supported"
    if cfg.dllm_algorithm is not None:
        return "diffusion LLMs are not supported"
    if cfg.enable_prefill_cp or cfg.attn_cp_size > 1 or cfg.dcp_size > 1:
        return "context parallelism is not supported"
    return None


def use_flashinfer_batch_invariant_attention(
    cfg: Any, model_config: ModelConfig, *, warn: bool = False
) -> bool:
    """Whether deterministic inference runs FlashInfer's batch-invariant
    attention instead of the fixed-split FA2 configuration."""
    if not cfg.enable_deterministic_inference:
        return False
    if not envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.get():
        return False
    reason = _static_unsupported_reason(cfg, model_config)
    if reason is not None:
        if warn:
            logger.warning(
                "SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION is set but FlashInfer "
                f"batch-invariant attention is not used: {reason}. Deterministic "
                "inference keeps the fixed-split FA2 path."
            )
        return False
    return True


def check_radix_cache_for_fixed_split_attention(
    cfg: Any, *, radix_cache_enabled: bool
) -> None:
    """Fail startup when argument resolution kept the radix cache for the
    batch-invariant wrappers and the final configuration no longer allows them:
    fixed-split FA2 is not invariant to the cached prefix."""
    if (
        radix_cache_enabled
        and cfg.attention_backend == "flashinfer"
        and envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.get()
    ):
        raise ValueError(
            "The final server arguments rule out FlashInfer batch-invariant "
            f"attention, but the radix cache was kept for it. {_OPT_OUT_HINT}"
        )


def check_model_for_batch_invariant_attention(model_runner: ModelRunner) -> None:
    """Fail startup when the built model has attention the wrappers do not
    cover. The radix cache and the chunk alignment were already resolved for
    them, so the fixed-split path is no longer a valid fallback here."""
    from sglang.srt.layers.radix_attention import AttentionType, RadixAttention

    reason = None
    if model_runner.sliding_window_size is not None:
        reason = "the model uses sliding-window attention"
    for name, module in model_runner.model.named_modules():
        if reason is not None:
            break
        if not isinstance(module, RadixAttention):
            continue
        if module.logit_cap > 0:
            reason = f"{name} uses a logits soft cap"
        elif module.sliding_window_size != -1:
            reason = f"{name} uses sliding-window attention"
        elif module.is_cross_attention:
            reason = f"{name} is cross-attention"
        elif module.attn_type != AttentionType.DECODER:
            reason = f"{name} is not causal ({module.attn_type.value})"
        elif (
            module.head_dim not in SUPPORTED_HEAD_DIMS
            or module.v_head_dim != module.head_dim
        ):
            reason = f"{name} has head dims {module.head_dim} / {module.v_head_dim}"
    if reason is not None:
        raise ValueError(
            f"FlashInfer batch-invariant attention does not support this model: "
            f"{reason}. {_OPT_OUT_HINT}"
        )


def kv_page_size_for_batch_invariant_attention(model_runner: ModelRunner) -> int:
    """Page size FlashInfer plans with under the gate.

    With --page-size P > 1 the paged allocator gives a request whole pages that
    it fills in order, and the radix cache shares whole pages only, so position
    t of a request sits at offset t % P of its page t // P. FlashInfer then
    reads the pool as pages of P keys, which its kernels load faster than one
    index per token. Any pool without that layout keeps one index per token.
    """
    from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    page_size = model_runner.page_size
    if page_size == 1:
        return 1
    allocator = model_runner.token_to_kv_pool_allocator
    pool = model_runner.token_to_kv_pool
    reason = None
    if page_size > MAX_KV_PAGE_SIZE or page_size & (page_size - 1):
        reason = (
            f"FlashInfer takes power-of-two page sizes up to {MAX_KV_PAGE_SIZE}, "
            f"not {page_size}"
        )
    elif (
        not isinstance(allocator, PagedTokenToKVPoolAllocator)
        or allocator.page_size != page_size
    ):
        reason = (
            f"{type(allocator).__name__} does not hand out pages of {page_size} slots"
        )
    elif type(pool) is not MHATokenToKVPool or pool.use_hnd:
        reason = f"{type(pool).__name__} is not a token-major bf16 KV pool"
    elif model_runner.runner_ids.reads_are_translated:
        reason = "req_to_token holds virtual KV ids"
    if reason is not None:
        logger.warning(
            "FlashInfer batch-invariant attention reads one KV index per token "
            f"instead of pages of {page_size}: {reason}."
        )
        return 1
    logger.info(
        f"FlashInfer batch-invariant attention reads KV pages of {page_size} tokens."
    )
    return page_size


def pack_kv_pages(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: Optional[torch.Tensor],
    page_size: int,
    kv_indptr: torch.Tensor,
    kv_indices: Optional[torch.Tensor] = None,
):
    """Page table of a batch for FlashInfer: the page of every page_size-th
    position of each request. Fills kv_indptr (and kv_indices when given) and
    returns (kv_indptr, kv_indices, host kv_indptr, host last-page lengths), so
    a plan needs no device readback.
    """
    bs = seq_lens.numel()
    if seq_lens_cpu is None:
        seq_lens_cpu = seq_lens.cpu()
    seq_lens_cpu = seq_lens_cpu[:bs].to(torch.int64)
    kv_indptr_cpu = torch.zeros(bs + 1, dtype=torch.int32)
    kv_indptr_cpu[1:] = torch.cumsum((seq_lens_cpu + page_size - 1) // page_size, 0)
    # A request without keys has no page; its entry is not read.
    last_page_len_cpu = ((seq_lens_cpu - 1) % page_size + 1).to(torch.int32)
    num_pages_sum = int(kv_indptr_cpu[-1])

    device = seq_lens.device
    num_pages = (seq_lens.to(torch.int64) + page_size - 1) // page_size
    page_ends = torch.cumsum(num_pages, 0)
    kv_indptr = kv_indptr[: bs + 1]
    kv_indptr[1:] = page_ends
    owner = torch.repeat_interleave(
        torch.arange(bs, device=device), num_pages, output_size=num_pages_sum
    )
    page_in_req = (
        torch.arange(num_pages_sum, device=device) - (page_ends - num_pages)[owner]
    )
    pages = (
        req_to_token[
            req_pool_indices[:bs].to(torch.int64)[owner], page_in_req * page_size
        ]
        // page_size
    )
    if kv_indices is None:
        kv_indices = pages.to(torch.int32)
    else:
        kv_indices[:num_pages_sum] = pages
    return kv_indptr, kv_indices, kv_indptr_cpu, last_page_len_cpu
