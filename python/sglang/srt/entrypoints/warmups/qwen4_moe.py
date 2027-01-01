# SPDX-License-Identifier: Apache-2.0
"""Config-driven startup warmup for Qwen4 MoE and QSA Triton specializations."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

# Minimal cover for H200 triton_3_6_0 E=256 N=512 fp8_w8a8 block=[128,128];
# used only when no tuned Triton MoE config table matches the active GPU/shard.
_FALLBACK_LENGTHS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    6,
    11,
    12,
    33,
    49,
    50,
    97,
    98,
    385,
    386,
    513,
    514,
    769,
    770,
)
# Cover _qsa_graph_row_metadata_kernel (bs, num_padding) Triton specializations:
# non-div16 bs with pad>=2 (5->8), div16 bs with pad>=2 (14->16) and pad==1 (15->16).
_QSA_RAGGED_BATCHES: tuple[tuple[tuple[int, ...], int], ...] = (
    ((304, 321, 217), 2),
    ((257, 302, 331, 277), 2),
    ((32,) * 5, 2),
    ((263,) * 8, 2),
    ((32,) * 14, 2),
    ((32,) * 15, 2),
    ((257,) * 16, 2),
)


def _aligned_em(
    num_tokens: int, top_k: int, num_experts: int, block_size_m: int
) -> int:
    # Mirrors moe_align_block_size sorted_token_ids length.
    num_valid = num_tokens * top_k
    if num_valid < num_experts + 1:
        padded = num_valid * block_size_m
    else:
        padded = num_valid + (num_experts + 1) * (block_size_m - 1)
    return (padded + 3) // 4 * 4


def _closest_config(
    configs: Mapping[int, Mapping[str, Any]], m: int
) -> Mapping[str, Any]:
    return configs[min(configs, key=lambda key: abs(key - m))]


def minimal_moe_warmup_lengths(
    up_configs: Mapping[int, Mapping[str, Any]],
    down_configs: Mapping[int, Mapping[str, Any]] | None,
    *,
    num_experts: int,
    top_k: int,
    max_tokens: int = 8192,
    pdl_threshold: int | None = 512,
    tma_supported: bool = True,
) -> list[int]:
    """Return a minimal set of token counts covering all MoE Triton specializations."""
    if not up_configs or num_experts <= 0 or top_k <= 0 or max_tokens <= 0:
        return []
    effective_down = down_configs if down_configs else up_configs

    m_to_keys: dict[int, set[tuple[Any, ...]]] = {}
    all_keys: set[tuple[Any, ...]] = set()

    for m in range(1, max_tokens + 1):
        uc = _closest_config(up_configs, m)
        dc = _closest_config(effective_down, m)
        bm = int(uc["BLOCK_SIZE_M"])
        num_valid = m * top_k
        em_div16 = (_aligned_em(m, top_k, num_experts, bm) % 16) == 0
        nv_div16 = (num_valid % 16) == 0
        up_tma = bool(tma_supported and uc.get("USE_TMA", False))
        down_tma = bool(tma_supported and dc.get("USE_TMA", False))
        # Down TMA pads A.shape[0] per active expert block, crossing PDL 512 at small M.
        down_rows = (
            num_valid + min(num_valid, num_experts + 1) * (bm - 1)
            if down_tma
            else num_valid
        )
        keys = {
            (
                "up",
                bm,
                int(uc["BLOCK_SIZE_N"]),
                int(uc["BLOCK_SIZE_K"]),
                int(uc["GROUP_SIZE_M"]),
                uc.get("num_warps"),
                uc.get("num_stages"),
                up_tma,
                pdl_threshold is not None and m <= pdl_threshold,
                em_div16,
                nv_div16,
            ),
            (
                "down",
                bm,
                int(dc["BLOCK_SIZE_N"]),
                int(dc["BLOCK_SIZE_K"]),
                int(dc["GROUP_SIZE_M"]),
                dc.get("num_warps"),
                dc.get("num_stages"),
                down_tma,
                pdl_threshold is not None and down_rows <= pdl_threshold,
                em_div16,
                nv_div16,
            ),
        }
        m_to_keys[m] = keys
        all_keys.update(keys)

    signature_to_min_m: dict[frozenset[tuple[Any, ...]], int] = {}
    for m, keys in m_to_keys.items():
        signature_to_min_m.setdefault(frozenset(keys), m)
    candidates = sorted(signature_to_min_m.values())

    uncovered = set(all_keys)
    chosen: list[int] = []
    while uncovered:
        best_m = min(candidates, key=lambda m: (-len(m_to_keys[m] & uncovered), m))
        chosen.append(best_m)
        uncovered -= m_to_keys[best_m]
    return sorted(chosen)


def _resolve_token_caps(
    *, context_len: int | None, chunked_prefill_size: int | None
) -> tuple[int, int]:
    # Reserve room for warmup completion tokens (up to 2).
    prompt_max = max(1, min((context_len or 8192) - 2, 8192))
    chunk_cap = (
        chunked_prefill_size
        if chunked_prefill_size and chunked_prefill_size > 0
        else 8192
    )
    return max(1, min(chunk_cap, prompt_max)), prompt_max


def _resolve_moe_lengths(
    model_config: Any, server_args: Any, *, max_tokens: int
) -> list[int]:
    from sglang.kernels.arch import is_arch_support_pdl
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        _moe_support_tma,
    )
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
        get_config_dtype_str,
        get_moe_configs,
    )

    fallback = [n for n in _FALLBACK_LENGTHS if n <= max_tokens] or [max_tokens]
    text_cfg = model_config.hf_text_config
    num_experts = getattr(text_cfg, "num_experts", None)
    top_k = getattr(text_cfg, "num_experts_per_tok", None)
    inter_size = getattr(text_cfg, "moe_intermediate_size", None)
    if not (num_experts and top_k and inter_size):
        return fallback

    moe_tp_size = max(1, server_args.tp_size // server_args.ep_size)
    n_shard = max(1, inter_size // moe_tp_size)

    quant_cfg = getattr(model_config.hf_config, "quantization_config", None) or getattr(
        text_cfg, "quantization_config", None
    )
    quant_method = (
        quant_cfg.get("quant_method")
        if isinstance(quant_cfg, Mapping)
        else getattr(quant_cfg, "quant_method", None)
    ) or model_config.quantization
    block_shape = (
        quant_cfg.get("weight_block_size")
        if isinstance(quant_cfg, Mapping)
        else getattr(quant_cfg, "weight_block_size", None)
    )
    block_n = int(block_shape[0]) if block_shape and len(block_shape) == 2 else 0
    block_k = int(block_shape[1]) if block_shape and len(block_shape) == 2 else 0

    dtype_str = get_config_dtype_str(
        model_config.dtype, use_fp8_w8a8=(quant_method == "fp8")
    )
    up_configs = get_moe_configs(
        num_experts, n_shard, dtype_str, block_n, block_k, down_moe=False
    )
    if not up_configs:
        logger.info(
            "No tuned MoE configs for E=%d N=%d dtype=%s; using fallback shapes",
            num_experts,
            n_shard,
            dtype_str,
        )
        return fallback
    down_configs = get_moe_configs(
        num_experts, n_shard, dtype_str, block_n, block_k, down_moe=True
    )
    lengths = minimal_moe_warmup_lengths(
        up_configs,
        down_configs,
        num_experts=int(num_experts),
        top_k=int(top_k),
        max_tokens=max_tokens,
        pdl_threshold=512 if is_arch_support_pdl() else None,
        tma_supported=bool(_moe_support_tma()),
    )
    return lengths or fallback


def _batches(
    lengths: Sequence[int],
    *,
    max_tokens: int | None = None,
    include_qsa_ragged: bool = True,
) -> list[tuple[tuple[int, ...], int]]:
    batches: list[tuple[tuple[int, ...], int]] = [
        ((int(n),), 1) for n in lengths if max_tokens is None or int(n) <= max_tokens
    ]
    if include_qsa_ragged:
        batches.extend(
            (batch_lengths, output)
            for batch_lengths, output in _QSA_RAGGED_BATCHES
            if max_tokens is None or max(batch_lengths) <= max_tokens
        )
    return batches


async def qwen4_moe_warmup(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
) -> None:
    """Warm up Qwen4 MoE and QSA Triton specializations at startup; opt in with --warmups."""
    from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
    from sglang.srt.managers.io_struct import GenerateReqInput

    if disaggregation_mode != "null":
        raise ValueError("qwen4_moe requires a colocated prefill/decode server")

    model_config = tokenizer_manager.model_config
    server_args = tokenizer_manager.server_args
    moe_max, prompt_max = _resolve_token_caps(
        context_len=model_config.context_len,
        chunked_prefill_size=server_args.chunked_prefill_size,
    )
    lengths = _resolve_moe_lengths(model_config, server_args, max_tokens=moe_max)
    include_qsa_ragged = is_qwen_qsa(model_config.hf_config)
    token_hi = min(30000, max(2, model_config.vocab_size))
    token_lo = min(1000, max(1, token_hi // 10))
    prefix_span = max(1, token_hi - token_lo)
    rng = random.Random(90211)

    logger.info(
        "Running qwen4_moe warmup across %d MoE shape representatives "
        "(qsa_ragged=%s): %s",
        len(lengths),
        include_qsa_ragged,
        lengths,
    )

    async def generate(length: int, output: int, prefix_idx: int) -> None:
        first_token = token_lo + (prefix_idx % prefix_span)
        req = GenerateReqInput(
            input_ids=[first_token]
            + [rng.randrange(token_lo, token_hi) for _ in range(length - 1)],
            sampling_params={
                "temperature": 0.0,
                "ignore_eos": True,
                "max_new_tokens": output,
            },
        )
        result = None
        async for item in tokenizer_manager.generate_request(req, None):
            result = item
        if result is None:
            raise RuntimeError(f"Empty Qwen4 warmup response at {length} tokens")
        meta = result["meta_info"]
        if (
            meta["prompt_tokens"] != length
            or meta["completion_tokens"] != output
            or meta.get("cached_tokens", 0)
        ):
            raise RuntimeError(f"Unexpected Qwen4 warmup shape at {length} tokens")

    # Unique first tokens keep prefix caching from collapsing warmup shapes.
    prefix_idx = 0
    for batch_lengths, output in _batches(
        lengths, max_tokens=prompt_max, include_qsa_ragged=include_qsa_ragged
    ):
        await asyncio.gather(
            *(generate(n, output, prefix_idx + i) for i, n in enumerate(batch_lengths))
        )
        prefix_idx += len(batch_lengths)
    if not (await tokenizer_manager.flush_cache(timeout_s=10)).success:
        raise RuntimeError("Failed to clear Qwen4 warmup KV")
