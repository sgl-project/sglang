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


def qwen35_workspace_rows(config, parallel, fused_shared: int) -> int:
    from sglang.srt.environ import envs

    if (
        _device_sm != 90
        or getattr(config, "model_type", None) != "qwen3_5_moe_text"
        or fused_shared
        or parallel.moe_ep_size != parallel.tp_size
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.moe_dp_size != 1
        or parallel.pp_size != 1
    ):
        return 0
    rows = envs.SGLANG_QWEN35_SM90_MOE_WORKSPACE_ROWS.get()
    budget = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if not 0 <= rows <= budget:
        raise ValueError(f"SM90 workspace rows must be in [0, {budget}], got {rows}")
    return rows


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
    common_rows: Optional[int] = None,
) -> torch.Tensor:
    extent = num_tokens if common_rows is None else common_rows
    y = hidden_states.new_empty((max(extent, 1), hidden_size), dtype=torch.bfloat16)
    if common_rows is None or (
        extent == num_tokens and extent <= buf.num_max_tokens_per_rank
    ):
        _run_sm90_tile(
            experts,
            hidden_states,
            topk_ids,
            topk_weights,
            buf,
            num_tokens,
            y,
            activation_clamp,
            routed_scaling_factor,
        )
        return y[:num_tokens]

    # The allocation can be rounded up by DeepGEMM. Use the actual capacity
    # on every peer, including peers with no valid rows in the final tile.
    capacity = buf.num_max_tokens_per_rank
    for start in range(0, extent, capacity):
        stop = min(start + capacity, extent)
        width = stop - start
        valid = max(0, min(num_tokens, stop) - start)
        x = hidden_states[start : start + valid]
        ids = topk_ids[start : start + valid]
        weights = topk_weights[start : start + valid]
        if valid < width:
            pad = (0, 0, 0, width - valid)
            x = torch.nn.functional.pad(x, pad)
            ids = torch.nn.functional.pad(ids, pad, value=-1)
            weights = torch.nn.functional.pad(weights, pad)
        _run_sm90_tile(
            experts,
            x,
            ids,
            weights,
            buf,
            width,
            y[start:stop],
            activation_clamp,
            routed_scaling_factor,
        )
    return y[:num_tokens]


def _run_sm90_tile(
    experts,
    hidden_states,
    topk_ids,
    topk_weights,
    buf,
    num_tokens,
    y,
    activation_clamp,
    routed_scaling_factor,
):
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


def _interleave_l1_weight_only(weight: torch.Tensor, gran: int = 8) -> torch.Tensor:
    num_groups, n, *rest = weight.shape
    half = n // 2
    gate = weight[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = weight[:, half:].reshape(num_groups, half // gran, gran, *rest)
    return torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)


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

    w13_interleaved = _interleave_l1_weight_only(w13)
    experts.w13_weight.data = w13_interleaved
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
