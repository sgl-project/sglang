# SPDX-License-Identifier: Apache-2.0
"""Resolve the MiniMax operator set before any rank changes checkpoint layout."""

from functools import cache

# Stable operation names. Mono owns dispatch, all kernel choices and row layouts.
_REQUIRED = (
    "concat_gather",
    "concat_linear",
    "draft_block",
    "draft_commit",
    "draft_qkv",
    "draft_verify",
    "draft_walk",
    "lm_head",
    "mxfp4_moe",
    "mxfp8_linear",
    "prefill_exchange",
    "qkv_insert",
    "residual",
    "sparse_attention",
    "top_p",
    "verify_index",
    "vocab_exchange",
    "vocab_gather",
)
_PREFIX = "minimax_m31."


def unavailable() -> str | None:
    """Resolve every factory while the model can still select its stock backend."""
    from . import operators

    for name in _REQUIRED:
        factory = operators._resolve(_PREFIX + name)
        if isinstance(factory, str):
            return f"{name}: {factory}"
    return None


def prepare(name, /, *args, **kwargs):
    """A backend chosen for packed weights cannot retry in the original layout."""
    from . import operators

    op = operators.prepare(_PREFIX + name, *args, **kwargs)
    if isinstance(op, str):
        raise ValueError(f"Cannot prepare MiniMax {name}: {op}")
    return op


def optional(name, /, *args, **kwargs):
    """Optional fusions can decline before writing to the caller's buffers."""
    from . import operators

    op = operators.prepare(_PREFIX + name, *args, **kwargs)
    return None if isinstance(op, str) else op


@cache
def draft_prefix():
    """The ordinary FP8 reader can consume the same prefix if this op declines."""
    op = optional("draft_verify")
    if op is not None:
        op.warm_up()
    return op
