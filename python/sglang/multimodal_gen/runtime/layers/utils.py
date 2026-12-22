# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/utils.py
"""Utility methods for model layers."""

from typing import Any, Callable, List, Optional

from torch.library import Library

import sglang.multimodal_gen.runtime.platforms as platforms
from sglang.srt.utils import custom_op


def get_group_size(group) -> int:
    if hasattr(group, "world_size"):
        return group.world_size  # GroupCoordinator
    elif hasattr(group, "size") and callable(getattr(group, "size", None)):
        return group.size()  # ProcessGroup
    else:
        raise ValueError(f"Unsupported group type: {type(group)}")


def get_group_rank(group) -> int:
    if hasattr(group, "rank_in_group"):
        return group.rank_in_group  # GroupCoordinator
    elif hasattr(group, "rank") and callable(getattr(group, "rank", None)):
        return group.rank()  # ProcessGroup
    else:
        raise ValueError(f"Unsupported group type: {type(group)}")


def _dispatch_key() -> str:
    return platforms.current_platform.get_torch_library_dispatch_key()


def direct_register_custom_op(
    op_name: str,
    op_func: Callable,
    mutates_args: List[str],
    fake_impl: Optional[Callable] = None,
    target_lib: Optional[Library] = None,
) -> None:
    custom_op.direct_register_custom_op(
        op_name,
        op_func,
        mutates_args,
        fake_impl,
        target_lib,
        dispatch_key=_dispatch_key(),
    )


def register_custom_op(fn: Optional[Callable] = None, **kwargs) -> Any:
    """Share SRT's eager and compiled paths, but use the diffusion platform's key."""
    return custom_op.register_custom_op(fn, get_dispatch_key=_dispatch_key, **kwargs)
