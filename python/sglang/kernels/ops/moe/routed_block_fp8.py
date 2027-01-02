# SPDX-License-Identifier: Apache-2.0
"""SM90 routed experts with 128x128 block-scaled FP8 weights and BF16 inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Validated SM90 (H, I, K) allowlist. The JIT kernel itself accepts any shape
# with H % 1024 == 0, H >= 2 * I, I in {128, 256, 512}, and 8 <= K <= 10.
_SHAPES = {
    (2048, 256, 8),
    (2048, 256, 10),
    (2048, 512, 8),
    (2048, 512, 10),
    (3072, 256, 8),
    (3072, 512, 8),
    (4096, 128, 10),
    (4096, 256, 10),
    (6144, 256, 8),
    (7168, 256, 9),
}


@cache_once
def _jit_routed_block_fp8(
    hidden: int, inter: int, topk: int
) -> tuple[Module, int, int]:
    if not current_arch().is_sm(9, 0) or (hidden, inter, topk) not in _SHAPES:
        raise ValueError("Unsupported routed block FP8 MoE configuration")
    args = make_cpp_args(hidden, inter, topk, is_arch_support_pdl())
    cls = f"RoutedBlockFp8<{args}>"
    module = load_jit(
        "routed_block_fp8",
        *args,
        cuda_files=["moe/routed_block_fp8.cuh"],
        cuda_wrappers=[
            ("run", f"{cls}::run"),
            ("workspace_bytes", f"{cls}::workspace_bytes"),
        ],
    )
    return module, module.workspace_bytes(False), module.workspace_bytes(True)


def can_use_routed_block_fp8(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Check the native gate/up layout without reading any routing values."""
    if not (
        hidden_states.is_cuda
        and not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(hidden_states.device) == (9, 0)
        and hidden_states.ndim == 2
        and w2.ndim == 3
        and topk_ids.ndim == 2
        and w13_scale is not None
        and w2_scale is not None
    ):
        return False
    t, h = hidden_states.shape
    e, _, i = w2.shape
    k = topk_ids.shape[1]
    if not (0 < t <= 16 and 0 < e <= 512 and (h, i, k) in _SHAPES):
        return False

    def matches(tensor, shape, dtype, alignment):
        return (
            tensor.device == hidden_states.device
            and tensor.dtype == dtype
            and tensor.shape == shape
            and tensor.is_contiguous()
            and not tensor.is_neg()
            and tensor.data_ptr() % alignment == 0
        )

    return (
        matches(hidden_states, (t, h), torch.bfloat16, 16)
        and matches(w13, (e, 2 * i, h), torch.float8_e4m3fn, 16)
        and matches(w2, (e, h, i), torch.float8_e4m3fn, 16)
        and matches(w13_scale, (e, 2 * i // 128, h // 128), torch.float32, 4)
        and matches(w2_scale, (e, h // 128, i // 128), torch.float32, 4)
        and matches(topk_weights, (t, k), torch.float32, 4)
        and matches(topk_ids, (t, k), torch.int32, 4)
    )


def routed_block_fp8(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    inplace: bool = False,
    routed_scaling_factor: float | None = None,
) -> torch.Tensor:
    """Sum selected [gate, up] SwiGLU experts, skipping non-local IDs.

    Direct GEMV keeps activations in BF16. Grouped projections quantize
    activations to E4M3 per 128 columns and reuse each expert for up to
    eight slots. Both paths accept contiguous inputs in the runner layout.
    """
    tokens, hidden = hidden_states.shape
    inter, topk = w2.shape[2], topk_ids.shape[1]
    # Direct GEMV wins for a single token. At two tokens the crossover
    # is between 512 and 768 KiB per FP8 expert projection. Use only shapes
    # to decide so that changing routes never requires recapturing a graph.
    direct_limit = 2 if hidden * inter <= 512 * 1024 else 1
    grouped = tokens > direct_limit
    with torch.cuda.device(hidden_states.device):
        module, direct_bytes, group_bytes = _jit_routed_block_fp8(hidden, inter, topk)
        workspace = torch.empty(
            tokens * (group_bytes if grouped else direct_bytes),
            dtype=torch.uint8,
            device=hidden_states.device,
        )
        out = hidden_states if inplace else torch.empty_like(hidden_states)
        module.run(
            hidden_states,
            w13,
            w2,
            w13_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            workspace,
            out,
            1.0 if routed_scaling_factor is None else routed_scaling_factor,
            grouped,
        )
    return out
