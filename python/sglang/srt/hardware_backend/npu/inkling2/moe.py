"""Ascend NPU MoE routing, dequantization, and grouped GEMM execution for Inkling-2."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.inkling2.ops import fused_capped_swiglu
from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
    _dequant_e4m3fn_to_float32,
)
from sglang.srt.runtime_context import get_parallel

_FP32_EXACT_INT_LIMIT = 1 << 24
_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _use_online_w8a8() -> bool:
    return os.environ.get("SGLANG_NPU_INKLING2_MOE_W8A8", "0") == "1"


def _maybe_fractal_nz(tensor: torch.Tensor) -> torch.Tensor:
    """Convert contiguous `[E, K, N]` weight to Ascend FRACTAL_NZ when enabled."""
    if tensor.device.type != "npu":
        return tensor
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, npu_format_cast

    return npu_format_cast(tensor.contiguous(), NPUACLFormat.ACL_FORMAT_FRACTAL_NZ)


def dequant_nvfp4_expert_to_bf16(
    packed: torch.Tensor,
    scale: torch.Tensor,
    outer_scale: torch.Tensor,
    *,
    lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode one Inkling-2 NVFP4 expert `[N, K//2]` uint8 + `[N, K//16]` e4m3fn -> `[N, K]` BF16."""
    n, half_k = packed.shape
    packed_u8 = packed.view(torch.uint8)
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    if lut is None:
        lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed.device)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(n, half_k * 2)
    s_f32 = _dequant_e4m3fn_to_float32(scale)
    s_expanded = s_f32.repeat_interleave(16, dim=-1)
    return (vals * s_expanded * outer_scale.float()).to(torch.bfloat16)


def dequant_mxfp8_expert_to_bf16(
    weight: torch.Tensor,
    scale_e8m0: torch.Tensor,
) -> torch.Tensor:
    """Decode one Inkling-2 MXFP8 expert `[N, K]` e4m3fn + `[N, K//32]` E8M0 uint8 -> `[N, K]` BF16."""
    w_f32 = _dequant_e4m3fn_to_float32(weight)
    e = scale_e8m0.view(torch.uint8).to(torch.float32)
    s_f32 = torch.where(e == 255.0, float("nan"), torch.pow(2.0, e - 127.0))
    return (w_f32 * s_f32.repeat_interleave(32, dim=-1)).to(torch.bfloat16)


def _quantize_per_channel_int8(
    weight_nk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 quantization on `[N, K]` -> `([K, N] int8, [N] bf16)`."""
    wf = weight_nk.float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    scale = (amax / 127.0).to(torch.bfloat16)
    q_nk = torch.clamp(torch.round(wf / scale.float()[:, None]), -127.0, 127.0).to(
        torch.int8
    )
    return q_nk.transpose(0, 1).contiguous(), scale


@dataclass
class NPUInkling2ExpertsState:
    """Prepared Ascend NPU expert weights in `[E, K, N]` grouped-matmul layout."""

    w13_kn: torch.Tensor
    w2_kn: torch.Tensor
    w13_scale: torch.Tensor | None  # [E, 2*I] bf16 for W8A8, else None
    w2_scale: torch.Tensor | None  # [E, H] bf16 for W8A8, else None
    online_w8a8: bool


def _materialize_projection(
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    amax: torch.Tensor | None,
    denom: torch.Tensor | None,
    *,
    is_nvfp4: bool,
    is_mxfp8: bool,
    online_w8a8: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert `[E, N, K_packed]` expert weights one expert at a time into `[E, K, N]`."""
    num_local = weight.shape[0]
    out_n = weight.shape[1]
    in_k = weight.shape[2] * 2 if is_nvfp4 else weight.shape[2]
    device = weight.device

    if online_w8a8:
        w_kn = torch.empty((num_local, in_k, out_n), dtype=torch.int8, device=device)
        w_scale = torch.empty((num_local, out_n), dtype=torch.bfloat16, device=device)
    else:
        w_kn = torch.empty(
            (num_local, in_k, out_n), dtype=torch.bfloat16, device=device
        )
        w_scale = None

    outer = (amax.float() / denom.float()) if is_nvfp4 else None
    lut = (
        torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
        if is_nvfp4
        else None
    )
    for i in range(num_local):
        if is_nvfp4:
            assert scale is not None and outer is not None
            dense = dequant_nvfp4_expert_to_bf16(weight[i], scale[i], outer[i], lut=lut)
        elif is_mxfp8:
            assert scale is not None
            dense = dequant_mxfp8_expert_to_bf16(weight[i], scale[i])
        else:
            dense = weight[i].to(torch.bfloat16)

        if online_w8a8:
            q_kn, s_n = _quantize_per_channel_int8(dense)
            w_kn[i].copy_(q_kn)
            assert w_scale is not None
            w_scale[i].copy_(s_n)
        else:
            w_kn[i].copy_(dense.transpose(0, 1))

    return _maybe_fractal_nz(w_kn), w_scale


def prepare_experts(experts, staged: dict[str, torch.Tensor] | None = None) -> None:
    """Prepare Inkling-2 experts for Ascend NPU grouped matmul (supports in-place reload)."""
    online_w8a8 = _use_online_w8a8()
    src = staged if staged is not None else {}

    def _get(name: str):
        if name in src:
            return src[name]
        return getattr(experts, name, None)

    w13_w = _get("w13_weight")
    w2_w = _get("w2_weight")
    if w13_w is None or w2_w is None or w13_w.numel() == 0 or w2_w.numel() == 0:
        return

    w13_nvfp4 = "w13" in experts._nvfp4_scale_shapes
    w2_nvfp4 = "w2" in experts._nvfp4_scale_shapes
    w13_mxfp8 = (not w13_nvfp4) and w13_w.dtype == torch.float8_e4m3fn
    w2_mxfp8 = (not w2_nvfp4) and w2_w.dtype == torch.float8_e4m3fn

    w13_kn, w13_s = _materialize_projection(
        w13_w,
        _get("w13_scale"),
        _get("w13_amax"),
        _get("w13_outer_scale_denominator"),
        is_nvfp4=w13_nvfp4,
        is_mxfp8=w13_mxfp8,
        online_w8a8=online_w8a8,
    )
    w2_kn, w2_s = _materialize_projection(
        w2_w,
        _get("w2_scale"),
        _get("w2_amax"),
        _get("w2_outer_scale_denominator"),
        is_nvfp4=w2_nvfp4,
        is_mxfp8=w2_mxfp8,
        online_w8a8=online_w8a8,
    )

    state = getattr(experts, "_npu_moe", None)
    if (
        state is not None
        and state.online_w8a8 == online_w8a8
        and state.w13_kn.shape == w13_kn.shape
        and state.w2_kn.shape == w2_kn.shape
    ):
        state.w13_kn.copy_(w13_kn)
        state.w2_kn.copy_(w2_kn)
        if state.w13_scale is not None and w13_s is not None:
            state.w13_scale.copy_(w13_s)
        if state.w2_scale is not None and w2_s is not None:
            state.w2_scale.copy_(w2_s)
    else:
        experts._npu_moe = NPUInkling2ExpertsState(
            w13_kn=w13_kn,
            w2_kn=w2_kn,
            w13_scale=w13_s,
            w2_scale=w2_s,
            online_w8a8=online_w8a8,
        )

    # Free packed checkpoint storage after materializing dense/INT8 grouped weights.
    if staged is None:
        for proj in ("w13", "w2"):
            for suffix in ("_weight", "_scale"):
                param = getattr(experts, proj + suffix, None)
                if isinstance(param, torch.nn.Parameter) and param.numel() > 0:
                    param.data = param.data.new_empty((param.shape[0], 0, 0))


def gate_forward(gate, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascend NPU FP32 Inkling-2 MoE router with exact logsigmoid top-k renormalization."""
    logits = torch.mm(x.float(), gate.weight.float().t())
    selection = torch.sigmoid(logits)
    if gate.bias is not None:
        selection = selection + gate.bias.float()
    selection = torch.where(torch.isnan(selection), float("-inf"), selection)
    ids = selection.argsort(dim=-1, descending=True, stable=True)[:, : gate.topk]
    top_logits = logits.gather(-1, ids)
    weights = F.logsigmoid(top_logits).softmax(dim=-1) * gate.route_scale
    return weights, ids.to(torch.int32)


def _grouped_matmul_bf16(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    counts: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, w_kn.shape[2]), dtype=out_dtype)
    if x.device.type == "npu":
        return torch.ops.npu.npu_grouped_matmul(
            x=[x],
            weight=[w_kn],
            bias=None,
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts.to(torch.int64),
            output_dtype=out_dtype,
        )[0]
    # Exact CPU fallback for unit tests.
    out = x.new_zeros((x.shape[0], w_kn.shape[2]), dtype=out_dtype)
    offset = 0
    for e_idx, cnt in enumerate(counts.tolist()):
        if cnt > 0:
            out[offset : offset + cnt] = torch.mm(
                x[offset : offset + cnt].float(), w_kn[e_idx].float()
            ).to(out_dtype)
            offset += cnt
    return out


def _grouped_matmul_w8a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_kn: torch.Tensor,
    w_scale: torch.Tensor,
    counts: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if x_q.shape[0] == 0:
        return x_q.new_empty((0, w_kn.shape[2]), dtype=out_dtype)
    if x_q.device.type == "npu":
        return torch.ops.npu.npu_grouped_matmul(
            x=[x_q],
            weight=[w_kn],
            scale=[w_scale],
            per_token_scale=[x_scale.to(torch.float32)],
            bias=None,
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts.to(torch.int64),
            output_dtype=out_dtype,
        )[0]
    # Exact CPU fallback for unit tests.
    out = x_q.new_zeros((x_q.shape[0], w_kn.shape[2]), dtype=out_dtype)
    offset = 0
    for e_idx, cnt in enumerate(counts.tolist()):
        if cnt > 0:
            acc = torch.mm(x_q[offset : offset + cnt].float(), w_kn[e_idx].float())
            acc = (
                acc
                * x_scale[offset : offset + cnt, None].float()
                * w_scale[e_idx][None, :].float()
            )
            out[offset : offset + cnt] = acc.to(out_dtype)
            offset += cnt
    return out


def _dynamic_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.device.type == "npu":
        import torch_npu

        q, scale = torch_npu.npu_dynamic_quant(x)
        return q, scale
    xf = x.float()
    scale = xf.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    q = torch.clamp(torch.round(xf / scale[:, None]), -127.0, 127.0).to(torch.int8)
    return q, scale


def experts_forward(
    experts,
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    combine: bool = True,
) -> torch.Tensor:
    """Ascend NPU Inkling-2 MoE experts forward (supports EP=1 and EP>1)."""
    del combine
    if x.shape[0] == 0:
        return x
    state: NPUInkling2ExpertsState | None = getattr(experts, "_npu_moe", None)
    if state is None:
        prepare_experts(experts)
        state = getattr(experts, "_npu_moe", None)
    if state is None:
        raise RuntimeError("Inkling2 NPU MoE weights are not initialized")

    tokens, top_k = ids.shape
    num_local = state.w13_kn.shape[0]
    start = experts.ep_rank * num_local
    flat_ids = ids.reshape(-1).to(torch.int64)
    flat_w = weights.reshape(-1).to(torch.float32)

    if experts.ep_size == 1:
        # Zero-D2H-sync AiCore routing: float32 argsort avoids AiCpu int64 fallback.
        if num_local < _FP32_EXACT_INT_LIMIT:
            order = flat_ids.to(torch.float32).argsort()
        else:
            order = flat_ids.argsort()
        token_rows = order // top_k
        x_sorted = x.index_select(0, token_rows)
        gamma_sorted = flat_w.index_select(0, order)
        counts = flat_ids.new_zeros((num_local,), dtype=torch.int64)
        counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int64))
        local_sorted = None
    else:
        # Graph-safe, zero-D2H-sync EP routing: map non-local experts to dummy
        # tail bucket `num_local` so local rows stay contiguous in [0 : sum(counts)]
        # with static tensor shapes (no `.nonzero()` host sync).
        local_mask = (flat_ids >= start) & (flat_ids < start + num_local)
        bucket_ids = torch.where(local_mask, flat_ids - start, num_local)
        if num_local + 1 < _FP32_EXACT_INT_LIMIT:
            order = bucket_ids.to(torch.float32).argsort()
        else:
            order = bucket_ids.argsort()
        local_sorted = local_mask.index_select(0, order)
        token_rows = order // top_k
        x_sorted = x.index_select(0, token_rows)
        gamma_sorted = torch.where(local_mask, flat_w, 0.0).index_select(0, order)
        counts_ext = flat_ids.new_zeros((num_local + 1,), dtype=torch.int64)
        counts_ext.scatter_add_(
            0, bucket_ids, torch.ones_like(bucket_ids, dtype=torch.int64)
        )
        counts = counts_ext[:num_local]

    if state.online_w8a8:
        assert state.w13_scale is not None and state.w2_scale is not None
        x_q, x_s = _dynamic_quant_int8(x_sorted)
        gmm1_out = _grouped_matmul_w8a8(
            x_q, x_s, state.w13_kn, state.w13_scale, counts, torch.bfloat16
        )
        act_q, act_s = fused_capped_swiglu(
            gmm1_out,
            gamma_sorted,
            experts.gate_cap,
            experts.up_cap,
            need_quant=True,
        )
        assert act_s is not None
        down = _grouped_matmul_w8a8(
            act_q, act_s, state.w2_kn, state.w2_scale, counts, torch.bfloat16
        )
    else:
        gmm1_out = _grouped_matmul_bf16(x_sorted, state.w13_kn, counts, torch.bfloat16)
        act, _ = fused_capped_swiglu(
            gmm1_out,
            gamma_sorted,
            experts.gate_cap,
            experts.up_cap,
            need_quant=False,
        )
        down = _grouped_matmul_bf16(act, state.w2_kn, counts, torch.bfloat16)

    if local_sorted is not None:
        down = torch.where(local_sorted[:, None], down, 0)
    partial_flat = torch.empty_like(down)
    partial_flat.index_copy_(0, order, down)
    out = partial_flat.view(tokens, top_k, -1).float().sum(dim=1)
    if experts.ep_size > 1:
        out = get_parallel().moe_ep_group.all_reduce(out)
    return out.to(x.dtype)


def moe_forward(moe, x: torch.Tensor, combine: bool = True) -> torch.Tensor:
    """Ascend NPU Inkling2MoE.forward entry point."""
    weights, ids = moe.gate(x)
    out = experts_forward(moe.experts, x, weights, ids, combine=combine)
    if get_parallel().moe_tp_size > 1:
        out = get_parallel().moe_tp_group.all_reduce(out)
    return out
