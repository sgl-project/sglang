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
    # Non-triton, non-MLA backends do not implement DCP decode. Fail fast
    # instead of silently returning 1 while the KV pool is widened by the
    # deployment width, which causes silent data corruption (#57280).
    if dcp_size > 1:
        raise ValueError(
            f"--dcp-size {dcp_size} is not supported with the '{backend}' "
            f"attention backend (model: {model_config.hf_config.model_type}). "
            f"Only the triton backend and MLA attention arch support DCP decode. "
            f"Use --dcp-size 1 or switch to a supported backend."
        )
    return 1
