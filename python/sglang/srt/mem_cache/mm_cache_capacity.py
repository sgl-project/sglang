"""Capacity reporting for the multimodal embedding cache.

The budget is configured in bytes, but whether an image is cached depends on how
many visual tokens it contributes, so the report states the budget in tokens.
The width of a token is measured from the cached tensor once one exists; before
the first request it is estimated from the vision tower, which keeps the startup
line available to a user who has not sent an image yet.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024


@dataclass(kw_only=True)
class EmbeddingCapacityView:
    """How the embedding cache budget maps onto visual tokens."""

    budget_bytes: int
    bytes_per_token: Optional[int]
    policy: str = "static"
    elastic_ceiling_bytes: int = 0
    free_reserve_bytes: int = 512 * _MIB
    host_budget_bytes: int = 0

    @property
    def tokens_that_fit(self) -> Optional[int]:
        if not self.bytes_per_token:
            return None
        return self.budget_bytes // self.bytes_per_token

    def format_lines(self, model_name: str = "") -> List[str]:
        """Log lines describing the budget, its token capacity and its policy."""
        budget_mib = self.budget_bytes / _MIB
        prefix = f"{model_name}: " if model_name else ""
        if self.bytes_per_token is None:
            return [
                f"{prefix}multimodal embedding cache budget is {budget_mib:.0f} MiB "
                f"(per-visual-token width unknown before the first request)"
            ]
        tokens = self.tokens_that_fit
        lines = [
            f"{prefix}multimodal embedding cache budget is {budget_mib:.0f} MiB "
            f"= {tokens} visual tokens at {self.bytes_per_token} bytes/token"
        ]
        if self.policy == "elastic":
            ceiling_mib = self.elastic_ceiling_bytes / _MIB
            lines[0] += (
                f" (elastic policy: grows on demand up to {ceiling_mib:.0f} MiB, "
                f"free-VRAM reserve {self.free_reserve_bytes / _MIB:.0f} MiB)"
            )
        else:
            lines.append(
                f"{prefix}images larger than {tokens} visual tokens are not cached "
                f"in device memory and are re-encoded for every prefill chunk; raise "
                f"SGLANG_VLM_CACHE_SIZE_MB to admit them, or set "
                f"SGLANG_VLM_CACHE_POLICY=elastic to grow on demand "
                f"(the cache budget is reserved out of the KV cache)"
            )
        if self.host_budget_bytes > 0:
            lines.append(
                f"{prefix}host-RAM spill tier is {self.host_budget_bytes / _MIB:.0f} MiB "
                f"(SGLANG_VLM_CACHE_HOST_MB): device-refused entries are cached in "
                f"host RAM and copied over PCIe on each use instead of re-encoded"
            )
        return lines


def estimate_bytes_per_token_from_model(model) -> Optional[int]:
    """Estimate the cached width of one visual token from a loaded model.

    Looks for the vision tower's ``out_hidden_size``, which already accounts
    for the deepstack expansion in the models that use it (Qwen3-VL sets it to
    ``merger_out_dim * (1 + len(deepstack_visual_indexes))``). Returns None when
    the model does not expose it, in which case the runtime measurement takes
    over.
    """
    for holder in (model, getattr(model, "visual", None)):
        if holder is None:
            continue
        width = getattr(holder, "out_hidden_size", None)
        if isinstance(width, int) and width > 0:
            dtype = getattr(holder, "dtype", None)
            item_size = getattr(dtype, "itemsize", None)
            if isinstance(item_size, int) and item_size > 0:
                return width * item_size
    return None


def log_embedding_cache_capacity(
    *,
    budget_bytes: int,
    model=None,
    model_name: str = "",
    kv_pool_tokens: Optional[int] = None,
    policy: str = "static",
    elastic_ceiling_bytes: int = 0,
    free_reserve_bytes: int = 512 * _MIB,
    host_budget_bytes: int = 0,
) -> None:
    """Print the embedding cache capacity in visual tokens at startup.

    ``kv_pool_tokens`` states what the budget already costs the KV cache, which
    is the side of the trade-off a small device notices.
    """
    if budget_bytes <= 0:
        return

    bytes_per_token = (
        estimate_bytes_per_token_from_model(model) if model is not None else None
    )
    view = EmbeddingCapacityView(
        budget_bytes=budget_bytes,
        bytes_per_token=bytes_per_token,
        policy=policy,
        elastic_ceiling_bytes=elastic_ceiling_bytes,
        free_reserve_bytes=free_reserve_bytes,
        host_budget_bytes=host_budget_bytes,
    )
    for line in view.format_lines(model_name):
        logger.info(line)

    if kv_pool_tokens is not None:
        logger.info(
            "The embedding cache budget is reserved out of the KV cache; "
            "the KV cache currently holds %d tokens.",
            kv_pool_tokens,
        )
