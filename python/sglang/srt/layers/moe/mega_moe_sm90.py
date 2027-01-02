# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SM90 MegaMoE with FP8 activations and FP8 or MXFP4 experts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.utils import get_device_sm

_device_sm = get_device_sm()

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer


def is_sm90_fp8_mega_moe_available(experts) -> bool:
    if _device_sm != 90:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    return (
        hasattr(deep_gemm, "fp8_mega_moe")
        and hasattr(deep_gemm, "mega_moe_pre_dispatch_sm90")
        and getattr(experts, "_mega_moe_sm90_fp8_weights", False)
    )


def run_sm90_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf: SymmBuffer,
    num_tokens: int,
    *,
    hidden_size: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    import deep_gemm

    mxfp4 = experts._mega_moe_sm90_mxfp4
    deep_gemm.mega_moe_pre_dispatch_sm90(
        hidden_states,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=128,
        routed_scaling_factor=routed_scaling_factor,
    )

    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    kernel = deep_gemm.fp8_mxfp4_mega_moe if mxfp4 else deep_gemm.fp8_mega_moe
    kernel(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        recipe=(1, 1, 32) if mxfp4 else (128, 128, 128),
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
    )
    y = y[:num_tokens]

    return y


def _interleave_l1_weight_only(weight: torch.Tensor, gran: int = 8) -> torch.Tensor:
    num_groups, n, *rest = weight.shape
    half = n // 2
    gate = weight[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = weight[:, half:].reshape(num_groups, half // gran, gran, *rest)
    return torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)


def _pack_sm90_fp8_gate_up(weight: torch.Tensor) -> torch.Tensor:
    # Only the post-load owner may overwrite the unpermuted weight.
    experts, rows, hidden = weight.shape
    chunk = 8
    if (
        not weight.is_cuda
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight.storage_offset() != 0
        or experts <= chunk
        or rows % 16
        or hidden % 512
        or rows * hidden < 2 * 1024**2
    ):
        return _interleave_l1_weight_only(weight)

    # Move eight FP8 bytes per word without converting or rounding them.
    blocks = weight.view(torch.int64).view(experts, 2, rows // 16, hidden)
    scratch = blocks.new_empty((chunk, rows // 16, 2, hidden))
    for part in blocks.split(chunk):
        buf = scratch[: part.size(0)]
        buf.copy_(part.transpose(1, 2))
        part.copy_(buf.view_as(part))
    return weight


def build_sm90_mega_moe_experts_weights(experts) -> None:
    if getattr(experts, "_mega_moe_weights_built", False):
        return

    w13 = experts.w13_weight.data
    w13_sf_fp32 = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf_fp32 = experts.w2_weight_scale_inv.data

    assert w13.dtype == torch.float8_e4m3fn
    assert w2.dtype == torch.float8_e4m3fn

    num_groups, n1, k1 = w13.shape
    _, n2, k2 = w2.shape
    scale_group_mn, scale_group_k = 128, 128

    assert k1 % scale_group_k == 0 and k2 % scale_group_k == 0, (
        f"invalid SM90 mega-moe K/group_size: k1={k1}, k2={k2}, group_k={scale_group_k}"
    )
    expected_n_groups_1 = (n1 + scale_group_mn - 1) // scale_group_mn
    expected_n_groups_2 = (n2 + scale_group_mn - 1) // scale_group_mn
    expected_k_groups_1 = k1 // scale_group_k
    expected_k_groups_2 = k2 // scale_group_k
    assert w13_sf_fp32.shape[1] == expected_n_groups_1, (
        f"w13 scale N groups mismatch: got {w13_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_1} (n1={n1}, group_mn={scale_group_mn})"
    )
    assert w2_sf_fp32.shape[1] == expected_n_groups_2, (
        f"w2 scale N groups mismatch: got {w2_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_2} (n2={n2}, group_mn={scale_group_mn})"
    )
    assert w13_sf_fp32.shape[2] == expected_k_groups_1, (
        f"w13 scale K groups mismatch: got {w13_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_1} (k1={k1}, group_k={scale_group_k})"
    )
    assert w2_sf_fp32.shape[2] == expected_k_groups_2, (
        f"w2 scale K groups mismatch: got {w2_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_2} (k2={k2}, group_k={scale_group_k})"
    )

    experts.w13_weight.data = _pack_sm90_fp8_gate_up(w13)
    experts.mega_l1_weights = (
        experts.w13_weight.data,
        experts.w13_weight_scale_inv.data,
    )
    experts.mega_l2_weights = (
        experts.w2_weight.data,
        experts.w2_weight_scale_inv.data,
    )

    experts._mega_moe_sm90_fp8_weights = True
    experts._mega_moe_weights_built = True


def build_sm90_mxfp4_mega_moe_experts_weights(experts) -> None:
    try:
        from deep_gemm import transform_weights_for_fp8_mxfp4_mega_moe_sm90
    except ImportError as exc:
        raise RuntimeError(
            "SM90 MXFP4 MegaMoE requires an sgl-deep-gemm build with "
            "fp8_mxfp4_mega_moe (sgl-project/DeepGEMM#176)."
        ) from exc

    l1, l2 = transform_weights_for_fp8_mxfp4_mega_moe_sm90(
        (experts.w13_weight.data, experts.w13_weight_scale_inv.data),
        (experts.w2_weight.data, experts.w2_weight_scale_inv.data),
        layout="tiled",
    )
    # EPLB must move each expert's secondary scale with its packed weights.
    experts.w13_weight.data, experts.w13_weight_scale_inv.data, scale1 = l1
    experts.w2_weight.data, experts.w2_weight_scale_inv.data, scale2 = l2
    experts.mega_w13_weight_scale_2 = torch.nn.Parameter(scale1, requires_grad=False)
    experts.mega_w2_weight_scale_2 = torch.nn.Parameter(scale2, requires_grad=False)
    experts.mega_l1_weights = l1
    experts.mega_l2_weights = l2
    experts._mega_moe_sm90_mxfp4 = True
    experts._mega_moe_weights_built = True
