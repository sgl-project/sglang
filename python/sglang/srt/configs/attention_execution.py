from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


def attention_dcp_size(
    *,
    backend: str,
    model_config: ModelConfig,
    dcp_size: int,
    is_draft_worker: bool,
    is_dspark: bool,
    is_hip: bool,
) -> int:
    """Execution width, shared by attention construction and KV planning."""
    if backend == "triton":
        return 1 if is_hip and is_draft_worker and is_dspark else dcp_size

    from sglang.srt.configs.model_config import AttentionArch, mla_attention_dcp_size

    if model_config.attention_arch == AttentionArch.MLA:
        return mla_attention_dcp_size(
            model_config.hf_config, dcp_size=dcp_size, is_nextn=is_draft_worker
        )
    return 1


_MLA_DECODE_MIN_BLOCK_KV = 32


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _mla_decode_kv_splits_cap(
    base_max_kv_splits: int, sm_count: int, max_kv_len: int
) -> int:
    if sm_count <= 0:
        return base_max_kv_splits
    sm_cap = _next_power_of_2(sm_count)
    ctx_cap = _next_power_of_2(
        (max_kv_len + _MLA_DECODE_MIN_BLOCK_KV - 1) // _MLA_DECODE_MIN_BLOCK_KV
    )
    return max(base_max_kv_splits, min(sm_cap, ctx_cap))


def resolve_triton_max_kv_splits(
    *,
    base_max_kv_splits: int,
    max_kv_len: int,
    split_tile_size: int | None,
    use_mla: bool,
    sm_count: int,
    is_xpu: bool = False,
    is_gfx942: bool = False,
) -> int:
    """Effective ``max_kv_splits`` shared by ``TritonAttnBackend`` and VRAM sizing."""
    if split_tile_size is not None and split_tile_size > 0:
        return (max_kv_len + int(split_tile_size) - 1) // int(split_tile_size)
    splits = max(1, int(base_max_kv_splits))
    if use_mla and not is_xpu:
        splits = _mla_decode_kv_splits_cap(splits, sm_count, max_kv_len)
        if is_gfx942:
            # gfx942's 304 CUs round up to 512 splits, doubling the persistent
            # fp32 attn_logits buffer to ~4 GiB on Kimi-K2.6 and faulting in
            # ROCm graph replay; pin to 256 to match validated gfx950 behavior.
            splits = min(splits, 256)
    return splits
