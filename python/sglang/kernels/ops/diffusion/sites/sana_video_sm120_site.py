# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 CuTe-DSL GEMMs, split-FP32 TensorCore LinearAttention,
cuDNN varlen cross-attention, and cross-block LayerNorm+Modulate+Residual
kernels for SANA-Video 3D DiT.

Strictly gated on NVIDIA Blackwell SM120 (cap == (12, 0)) and mounted under
QualityGatedFusion at the "lossless" tier so quality == "exact" remains
100% SHA256 byte-identical to the eager reference path.
"""

from __future__ import annotations

import functools
import weakref
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SM120 = (12, 0)
_HEAD_DIM = 112
_KV_PREP_SPLITS = 376
_CUDNN_WORKSPACE_BYTES = 16 * 1024 * 1024

_TEMP_WEIGHT_CACHE: weakref.WeakKeyDictionary[
    nn.Module, tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]
] = weakref.WeakKeyDictionary()
_CUDNN_WORKSPACES: dict[int, torch.Tensor] = {}


def is_sana_video_sm120_supported() -> bool:
    return current_arch().is_sm(*_SM120)


def _site_reject_reason(_site: nn.Module) -> str | None:
    if not is_sana_video_sm120_supported():
        return "requires NVIDIA Blackwell SM120"
    return None


class _SanaVideoSM120Fusion(QualityGatedFusion):
    def unmount(self, root: nn.Module) -> None:
        _TEMP_WEIGHT_CACHE.clear()
        super().unmount(root)


SANA_VIDEO_SM120 = _SanaVideoSM120Fusion(
    name="SANA-Video SM120 CuTe-DSL + TensorCore LinearAttn + cuDNN CrossAttn",
    marker_attr="_sgl_sana_video_sm120_site",
    enabled_attr="_sgl_sana_video_sm120_enabled",
    reject_reason=_site_reject_reason,
)


@cache_once
def sana_video_sm120_ops() -> Module:
    return load_jit(
        "sana_video_sm120_ops",
        cuda_files=["diffusion/sana_video_sm120_ops.cuh"],
        cuda_wrappers=[
            (
                "sana_video_kv_prep",
                "sglang::sana_video_sm120_ops::sana_video_kv_prep",
            ),
            (
                "sana_video_q_scores_norm_out_d112",
                "sglang::sana_video_sm120_ops::sana_video_q_scores_norm_out_d112",
            ),
            (
                "sana_video_rmsnorm_bf16",
                "sglang::sana_video_sm120_ops::sana_video_rmsnorm_bf16",
            ),
            (
                "sana_video_rga_bf16",
                "sglang::sana_video_sm120_ops::sana_video_rga_bf16",
            ),
            (
                "sana_video_ln_modulate_bf16",
                "sglang::sana_video_sm120_ops::sana_video_ln_modulate_bf16",
            ),
            (
                "sana_video_add_ln_modulate_bf16",
                "sglang::sana_video_sm120_ops::sana_video_add_ln_modulate_bf16",
            ),
            (
                "sana_video_rga_ln_modulate_bf16",
                "sglang::sana_video_sm120_ops::sana_video_rga_ln_modulate_bf16",
            ),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


@functools.lru_cache(maxsize=1)
def _load_quack_funcs():
    try:
        from quack.gemm_interface import gemm, gemm_act, gemm_add

        return gemm, gemm_act, gemm_add
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _load_flashinfer_cudnn():
    try:
        from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache

        return cudnn_batch_prefill_with_kv_cache
    except Exception:
        return None


def _get_cudnn_workspace(device: torch.device) -> torch.Tensor | None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _CUDNN_WORKSPACES.get(idx)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ws = torch.empty(_CUDNN_WORKSPACE_BYTES, device=device, dtype=torch.uint8)
        _CUDNN_WORKSPACES[idx] = ws
    return ws


def _is_plain_bf16_linear(mod: nn.Module, *, expect_bias: bool | None = None) -> bool:
    # Strictly reject LoRA wrappers, quantized layers, and TP > 1 shards.
    cls_name = type(mod).__name__
    if type(mod) is nn.Linear:
        w = mod.weight
        b = mod.bias
    elif cls_name == "MergedColumnParallelLinear":
        if getattr(mod, "tp_size", 1) != 1 or getattr(mod, "skip_bias_add", False):
            return False
        qm = getattr(mod, "quant_method", None)
        if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
            return False
        w = mod.weight
        b = getattr(mod, "bias", None)
    else:
        return False

    if not (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype is torch.bfloat16
        and w.ndim == 2
        and w.is_contiguous()
    ):
        return False
    if expect_bias is True and b is None:
        return False
    if expect_bias is False and b is not None:
        return False
    if b is not None and not (
        isinstance(b, torch.Tensor)
        and b.is_cuda
        and b.dtype is torch.bfloat16
        and b.ndim == 1
        and b.is_contiguous()
    ):
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return True


def _is_plain_bf16_conv2d(
    mod: nn.Module,
    *,
    kernel_size: tuple[int, int],
    padding: tuple[int, int],
    groups: int,
    expect_bias: bool,
) -> bool:
    if type(mod) is not nn.Conv2d:
        return False
    if (
        mod.kernel_size != kernel_size
        or mod.stride != (1, 1)
        or mod.padding != padding
        or mod.dilation != (1, 1)
        or mod.groups != groups
        or mod.padding_mode != "zeros"
    ):
        return False
    w = mod.weight
    if not (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype is torch.bfloat16
        and w.is_contiguous()
    ):
        return False
    b = mod.bias
    if expect_bias:
        if not (
            isinstance(b, torch.Tensor)
            and b.is_cuda
            and b.dtype is torch.bfloat16
            and b.is_contiguous()
        ):
            return False
    elif b is not None:
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return True


def _is_plain_rmsnorm(mod: nn.Module, dim: int) -> bool:
    if type(mod).__name__ != "RMSNorm":
        return False
    if getattr(mod, "cast_x_before_out_mul", False):
        return False
    if getattr(mod, "variance_size_override", None) is not None:
        return False
    w = getattr(mod, "weight", None)
    if not (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype is torch.bfloat16
        and w.shape == (dim,)
        and w.is_contiguous()
    ):
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return True


def _is_plain_layernorm_no_affine(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.LayerNorm
        and not mod.elementwise_affine
        and not getattr(mod, "_forward_hooks", None)
        and not getattr(mod, "_forward_pre_hooks", None)
    )


def _get_conv_temp_weights(
    conv_temp: nn.Conv2d,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = conv_temp.weight
    key_ptr = w.data_ptr()
    key_ver = w._version
    cached = _TEMP_WEIGHT_CACHE.get(conv_temp)
    if cached is not None and cached[0] == key_ptr and cached[1] == key_ver:
        return cached[2], cached[3], cached[4]
    # conv_temp.weight has shape [C, C, 3, 1].
    wt = w.detach().squeeze(-1)
    w0_t = wt[:, :, 0].t().contiguous()
    w1_t = wt[:, :, 1].t().contiguous()
    w2_t = wt[:, :, 2].t().contiguous()
    if not torch.cuda.is_current_stream_capturing():
        _TEMP_WEIGHT_CACHE[conv_temp] = (key_ptr, key_ver, w0_t, w1_t, w2_t)
    return w0_t, w1_t, w2_t


def _can_use_sana_video_sm120(
    model: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    embedded_timestep: torch.Tensor,
) -> bool:
    if not (
        SANA_VIDEO_SM120.is_enabled(model)
        and is_sana_video_sm120_supported()
        and not model.training
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        return False

    if not (
        hidden_states.is_cuda
        and hidden_states.dtype is torch.bfloat16
        and hidden_states.ndim == 3
        and hidden_states.shape[1] > 0
        and encoder_hidden_states.is_cuda
        and encoder_hidden_states.dtype is torch.bfloat16
        and encoder_hidden_states.ndim == 3
        and encoder_hidden_states.shape[1] > 0
        and timestep.is_cuda
        and timestep.dtype is torch.bfloat16
        and timestep.ndim == 3
        and timestep.shape[1] == 1
        and embedded_timestep.is_cuda
        and embedded_timestep.dtype is torch.bfloat16
        and embedded_timestep.ndim == 3
        and embedded_timestep.shape[1] == 1
    ):
        return False

    dim = hidden_states.shape[-1]
    if dim <= 0 or dim > 4096 or (dim % 8) != 0 or (dim % _HEAD_DIM) != 0:
        return False

    model_sst = getattr(model, "scale_shift_table", None)
    if not (
        isinstance(model_sst, torch.Tensor)
        and model_sst.is_cuda
        and model_sst.dtype is torch.bfloat16
        and model_sst.shape == (2, dim)
    ):
        return False

    if _load_quack_funcs() is None:
        return False

    blocks = getattr(model, "transformer_blocks", None)
    if not blocks or len(blocks) == 0:
        return False

    norm_out = getattr(model, "norm_out", None)
    if norm_out is None or not _is_plain_layernorm_no_affine(
        getattr(norm_out, "norm", None)
    ):
        return False

    for block in blocks:
        if getattr(block, "_forward_hooks", None) or getattr(
            block, "_forward_pre_hooks", None
        ):
            return False
        if not (
            _is_plain_layernorm_no_affine(block.norm1)
            and _is_plain_layernorm_no_affine(block.norm2)
        ):
            return False
        blk_sst = getattr(block, "scale_shift_table", None)
        if not (
            isinstance(blk_sst, torch.Tensor)
            and blk_sst.is_cuda
            and blk_sst.dtype is torch.bfloat16
            and blk_sst.shape == (6, dim)
        ):
            return False
        attn1 = block.attn1
        if (
            attn1.head_dim != _HEAD_DIM
            or attn1.inner_dim != dim
            or not _is_plain_bf16_linear(attn1.to_qkv)
            or not _is_plain_rmsnorm(attn1.norm_q, dim)
            or not _is_plain_rmsnorm(attn1.norm_k, dim)
            or not _is_plain_bf16_linear(attn1.to_out[0])
            or type(attn1.to_out[1]) is not nn.Identity
        ):
            return False
        attn2 = block.attn2
        if (
            attn2.inner_dim != dim
            or not _is_plain_bf16_linear(attn2.to_q)
            or not _is_plain_bf16_linear(attn2.to_kv)
            or not _is_plain_rmsnorm(attn2.norm_q, dim)
            or not _is_plain_rmsnorm(attn2.norm_k, dim)
            or not _is_plain_bf16_linear(attn2.to_out[0])
            or type(attn2.to_out[1]) is not nn.Identity
        ):
            return False
        ff = block.ff
        c_exp = ff.conv_inverted.out_channels
        if (
            c_exp % 16 != 0
            or ff.conv_inverted.in_channels != dim
            or not _is_plain_bf16_conv2d(
                ff.conv_inverted,
                kernel_size=(1, 1),
                padding=(0, 0),
                groups=1,
                expect_bias=True,
            )
            or not _is_plain_bf16_conv2d(
                ff.conv_depth,
                kernel_size=(3, 3),
                padding=(1, 1),
                groups=c_exp,
                expect_bias=True,
            )
            or not _is_plain_bf16_conv2d(
                ff.conv_point,
                kernel_size=(1, 1),
                padding=(0, 0),
                groups=1,
                expect_bias=False,
            )
            or ff.conv_point.in_channels != c_exp // 2
            or ff.conv_point.out_channels != dim
            or not _is_plain_bf16_conv2d(
                ff.conv_temp,
                kernel_size=(3, 1),
                padding=(1, 0),
                groups=1,
                expect_bias=False,
            )
            or ff.conv_temp.in_channels != dim
            or ff.conv_temp.out_channels != dim
        ):
            return False

    return True


def _quack_linear(
    quack_gemm: Any, x_2d: torch.Tensor, linear: nn.Module
) -> torch.Tensor:
    w_t = linear.weight.t()
    b = getattr(linear, "bias", None)
    if b is not None:
        return quack_gemm(x_2d, w_t, bias=b)
    return quack_gemm(x_2d, w_t)


def _run_linear_attention(
    ops: Module,
    quack_gemm: Any,
    attn1: nn.Module,
    norm_hs: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
) -> torch.Tensor:
    batch_size, seq_len, dim = norm_hs.shape
    num_heads = attn1.num_heads
    head_dim = attn1.head_dim

    qkv = _quack_linear(
        quack_gemm, norm_hs.reshape(batch_size * seq_len, dim), attn1.to_qkv
    )
    qkv = qkv.view(batch_size, seq_len, 3 * dim)

    n_splits = min(_KV_PREP_SPLITS, seq_len)
    q_rstd = torch.empty(
        (batch_size, seq_len), device=norm_hs.device, dtype=torch.float32
    )
    k_rot = torch.empty(
        (batch_size * num_heads, seq_len, head_dim),
        device=norm_hs.device,
        dtype=torch.bfloat16,
    )
    v_out = torch.empty_like(k_rot)
    k_sum_part = torch.empty(
        (batch_size, n_splits, dim), device=norm_hs.device, dtype=torch.float32
    )
    k_sum = torch.empty(
        (batch_size * num_heads, head_dim), device=norm_hs.device, dtype=torch.float32
    )

    ops.sana_video_kv_prep(
        q_rstd,
        k_rot,
        v_out,
        k_sum_part,
        k_sum,
        qkv,
        attn1.norm_k.weight,
        cos_half,
        sin_half,
        float(attn1.norm_q.variance_epsilon),
        float(attn1.norm_k.variance_epsilon),
    )
    scores = torch.bmm(v_out.transpose(1, 2), k_rot, out_dtype=torch.float32)
    del k_rot, v_out, k_sum_part

    attn_out = torch.empty_like(norm_hs)
    ops.sana_video_q_scores_norm_out_d112(
        attn_out,
        qkv,
        attn1.norm_q.weight,
        q_rstd,
        cos_half,
        sin_half,
        scores,
        k_sum,
    )
    del qkv, q_rstd, scores, k_sum
    proj = _quack_linear(
        quack_gemm, attn_out.reshape(batch_size * seq_len, dim), attn1.to_out[0]
    )
    return proj.view(batch_size, seq_len, dim)


def _prepare_cross_attn_cudnn(
    encoder_attention_mask: torch.Tensor | None,
    batch_size: int,
    query_length: int,
    key_length: int,
    device: torch.device,
) -> tuple[Any, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    cudnn_fn = _load_flashinfer_cudnn()
    if cudnn_fn is None or batch_size != 1:
        return None, None, None, None
    ws = _get_cudnn_workspace(device)
    if ws is None:
        return None, None, None, None

    if encoder_attention_mask is None:
        seq_q = torch.full((1,), query_length, device=device, dtype=torch.int32)
        seq_kv = torch.full((1,), key_length, device=device, dtype=torch.int32)
        return cudnn_fn, ws, seq_q, seq_kv

    if encoder_attention_mask.ndim != 2 or encoder_attention_mask.shape != (
        1,
        key_length,
    ):
        return None, None, None, None

    mask_bool = encoder_attention_mask.to(device=device, dtype=torch.bool)
    if not torch.cuda.is_current_stream_capturing():
        valid_len = int(mask_bool.sum().item())
        if valid_len <= 0 or not bool(mask_bool[0, :valid_len].all().item()):
            return None, None, None, None
    seq_q = torch.full((1,), query_length, device=device, dtype=torch.int32)
    seq_kv = mask_bool.sum(dim=-1, dtype=torch.int32).clamp(min=1)
    return cudnn_fn, ws, seq_q, seq_kv


def _run_cross_attention(
    ops: Module,
    quack_gemm: Any,
    attn2: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor | None,
    cudnn_state: tuple[
        Any, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
    ],
) -> torch.Tensor:
    batch_size, query_length, dim = hidden_states.shape
    key_length = encoder_hidden_states.shape[1]
    num_heads = attn2.num_heads
    head_dim = attn2.head_dim

    q_proj = _quack_linear(
        quack_gemm, hidden_states.reshape(batch_size * query_length, dim), attn2.to_q
    )
    q_norm = torch.empty_like(q_proj)
    ops.sana_video_rmsnorm_bf16(
        q_norm, q_proj, attn2.norm_q.weight, float(attn2.norm_q.variance_epsilon)
    )

    kv, _ = attn2.to_kv(encoder_hidden_states)
    k, v = kv.split(dim, dim=-1)
    k_cont = k.contiguous()
    k_norm = torch.empty_like(k_cont)
    ops.sana_video_rmsnorm_bf16(
        k_norm.view(batch_size * key_length, dim),
        k_cont.view(batch_size * key_length, dim),
        attn2.norm_k.weight,
        float(attn2.norm_k.variance_epsilon),
    )

    cudnn_fn, ws, seq_q, seq_kv = cudnn_state
    if cudnn_fn is not None and head_dim <= 256:
        q_3d = q_norm.view(query_length, num_heads, head_dim)
        k_3d = k_norm.view(key_length, num_heads, head_dim)
        v_3d = v.contiguous().view(key_length, num_heads, head_dim)
        out = cudnn_fn(
            q_3d,
            k_3d,
            v_3d,
            scale=head_dim**-0.5,
            workspace_buffer=ws,
            max_token_per_sequence=query_length,
            max_sequence_kv=key_length,
            actual_seq_lens_q=seq_q,
            actual_seq_lens_kv=seq_kv,
            causal=False,
            return_lse=False,
        )
        attn_out = (out[0] if isinstance(out, tuple) else out).reshape(
            batch_size * query_length, dim
        )
    else:
        qh = q_norm.view(batch_size, query_length, num_heads, head_dim).transpose(1, 2)
        kh = k_norm.view(batch_size, key_length, num_heads, head_dim).transpose(1, 2)
        vh = v.view(batch_size, key_length, num_heads, head_dim).transpose(1, 2)
        attn_mask = None
        if encoder_attention_mask is not None:
            attn_mask = encoder_attention_mask.to(torch.bool)[:, None, None, :]
        attn_out = (
            F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
            .transpose(1, 2)
            .reshape(batch_size * query_length, dim)
        )

    return _quack_linear(quack_gemm, attn_out, attn2.to_out[0]).view(
        batch_size, query_length, dim
    )


def _run_glumbtemp_ff(
    quack_act: Any,
    quack_add: Any,
    ff: nn.Module,
    norm_hs: torch.Tensor,
    batch_size: int,
    frames: int,
    height: int,
    width: int,
) -> torch.Tensor:
    from sglang.kernels.ops.diffusion import fused_depthwise_conv3x3_bias_glu

    dim = norm_hs.shape[-1]
    hw = height * width
    total_tokens = batch_size * frames * hw
    c_exp = ff.conv_inverted.out_channels

    w_inv_2d = ff.conv_inverted.weight.view(c_exp, dim)
    h1_2d = quack_act(
        norm_hs.reshape(total_tokens, dim),
        w_inv_2d.t(),
        bias=ff.conv_inverted.bias,
        activation="silu",
        store_preact=False,
    )[1]

    # Zero-copy channels_last 4D view into the SM120 Triton depthwise+GLU kernel.
    h1_cl = h1_2d.view(batch_size * frames, height, width, c_exp).permute(0, 3, 1, 2)
    h2_cl = fused_depthwise_conv3x3_bias_glu(
        h1_cl, ff.conv_depth.weight, ff.conv_depth.bias
    )
    del h1_cl, h1_2d
    h3_cl = ff.conv_point(h2_cl)
    del h2_cl
    # Zero-copy contiguous [B, T, H*W, C] view for 3-slice temporal Conv2d + residual.
    x_nhwc = h3_cl.permute(0, 2, 3, 1)
    if not x_nhwc.is_contiguous():
        x_nhwc = x_nhwc.contiguous()
    x_thwc = x_nhwc.view(batch_size, frames, hw, dim)

    w0_t, w1_t, w2_t = _get_conv_temp_weights(ff.conv_temp)
    if batch_size == 1:
        x2 = x_thwc.reshape(frames * hw, dim)
        out = quack_add(x2, w1_t, x2)
        if frames > 1:
            out_t = out.view(frames, hw, dim)
            o1 = out_t[1:].view((frames - 1) * hw, dim)
            quack_add(x_thwc[0, :-1].reshape((frames - 1) * hw, dim), w0_t, o1, out=o1)
            o2 = out_t[:-1].view((frames - 1) * hw, dim)
            quack_add(x_thwc[0, 1:].reshape((frames - 1) * hw, dim), w2_t, o2, out=o2)
        return out.view(1, frames * hw, dim)

    out_b = torch.empty(
        (batch_size, frames, hw, dim), device=norm_hs.device, dtype=torch.bfloat16
    )
    for bi in range(batch_size):
        xb = x_thwc[bi]
        x2 = xb.reshape(frames * hw, dim)
        ob = out_b[bi].view(frames * hw, dim)
        quack_add(x2, w1_t, x2, out=ob)
        if frames > 1:
            ob_t = ob.view(frames, hw, dim)
            o1 = ob_t[1:].view((frames - 1) * hw, dim)
            quack_add(xb[:-1].reshape((frames - 1) * hw, dim), w0_t, o1, out=o1)
            o2 = ob_t[:-1].view((frames - 1) * hw, dim)
            quack_add(xb[1:].reshape((frames - 1) * hw, dim), w2_t, o2, out=o2)
    return out_b.view(batch_size, frames * hw, dim)


def _unbind_block_adaln(
    block: nn.Module, timestep_6: torch.Tensor
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    # timestep_6: [B, 6, D], block.scale_shift_table: [6, D]
    params = (block.scale_shift_table[None] + timestep_6).unbind(dim=1)
    return (
        params[0].contiguous(),
        params[1].contiguous(),
        params[2].contiguous(),
        params[3].contiguous(),
        params[4].contiguous(),
        params[5].contiguous(),
    )


def try_sana_video_sm120_blocks_and_norm_out(
    model: nn.Module,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor | None,
    timestep: torch.Tensor,
    embedded_timestep: torch.Tensor,
    post_patch_frames: int,
    post_patch_height: int,
    post_patch_width: int,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    first_block_cfg_prefix: list[torch.Tensor] | None,
) -> torch.Tensor | None:
    """Run all SANA-Video transformer blocks + final norm_out on SM120, or return None."""
    if not _can_use_sana_video_sm120(
        model, hidden_states, encoder_hidden_states, timestep, embedded_timestep
    ):
        return None

    quack_funcs = _load_quack_funcs()
    if quack_funcs is None:
        return None
    quack_gemm, quack_act, quack_add = quack_funcs
    ops = sana_video_sm120_ops()

    hidden_states = hidden_states.contiguous()
    encoder_hidden_states = encoder_hidden_states.contiguous()
    batch_size, seq_len, dim = hidden_states.shape
    if post_patch_frames * post_patch_height * post_patch_width != seq_len:
        return None
    key_length = encoder_hidden_states.shape[1]

    freqs_cos, freqs_sin = rotary_emb
    cos_half = (
        freqs_cos[0, :, 0, 0::2]
        .to(device=hidden_states.device, dtype=torch.float32)
        .contiguous()
    )
    sin_half = (
        freqs_sin[0, :, 0, 1::2]
        .to(device=hidden_states.device, dtype=torch.float32)
        .contiguous()
    )

    cudnn_state = _prepare_cross_attn_cudnn(
        encoder_attention_mask, batch_size, seq_len, key_length, hidden_states.device
    )

    timestep_6 = timestep.reshape(batch_size, 6, dim)
    blocks = model.transformer_blocks
    num_layers = len(blocks)

    norm_hs = torch.empty_like(hidden_states)
    buf_a = torch.empty_like(hidden_states)
    buf_b = torch.empty_like(hidden_states)

    # Block 0 entry (preserving exact first_block_cfg_prefix semantics without aliasing).
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        _unbind_block_adaln(blocks[0], timestep_6)
    )
    if first_block_cfg_prefix:
        cur = first_block_cfg_prefix.pop().contiguous()
        # First add_ln_modulate writes into buf_a; cur is never mutated in-place.
        alt = buf_a
        next_alt = buf_b
    else:
        ops.sana_video_ln_modulate_bf16(
            norm_hs,
            hidden_states,
            scale_msa,
            shift_msa,
            float(blocks[0].norm1.eps),
        )
        attn1_out = _run_linear_attention(
            ops,
            quack_gemm,
            blocks[0].attn1,
            norm_hs,
            cos_half,
            sin_half,
        )
        if first_block_cfg_prefix is not None:
            # Save an owned tensor in first_block_cfg_prefix that will never be overwritten.
            saved_hs = torch.empty_like(hidden_states)
            ops.sana_video_rga_bf16(saved_hs, hidden_states, attn1_out, gate_msa)
            first_block_cfg_prefix.append(saved_hs)
            cur = saved_hs
            alt = buf_a
            next_alt = buf_b
        else:
            ops.sana_video_rga_bf16(buf_a, hidden_states, attn1_out, gate_msa)
            cur = buf_a
            alt = buf_b
            next_alt = None

    for idx in range(num_layers):
        block = blocks[idx]
        attn2_out = _run_cross_attention(
            ops,
            quack_gemm,
            block.attn2,
            cur,
            encoder_hidden_states,
            encoder_attention_mask,
            cudnn_state,
        )
        ops.sana_video_add_ln_modulate_bf16(
            alt,
            norm_hs,
            cur,
            attn2_out,
            scale_mlp,
            shift_mlp,
            float(block.norm2.eps),
        )
        del attn2_out
        if next_alt is not None:
            cur = alt
            alt = next_alt
            next_alt = None
        else:
            cur, alt = alt, cur

        ff_out = _run_glumbtemp_ff(
            quack_act,
            quack_add,
            block.ff,
            norm_hs,
            batch_size,
            post_patch_frames,
            post_patch_height,
            post_patch_width,
        )

        if idx + 1 < num_layers:
            next_block = blocks[idx + 1]
            (
                next_shift_msa,
                next_scale_msa,
                next_gate_msa,
                next_shift_mlp,
                next_scale_mlp,
                next_gate_mlp,
            ) = _unbind_block_adaln(next_block, timestep_6)

            ops.sana_video_rga_ln_modulate_bf16(
                alt,
                norm_hs,
                cur,
                ff_out,
                gate_mlp,
                next_scale_msa,
                next_shift_msa,
                float(next_block.norm1.eps),
            )
            del ff_out
            cur, alt = alt, cur

            attn1_out = _run_linear_attention(
                ops,
                quack_gemm,
                next_block.attn1,
                norm_hs,
                cos_half,
                sin_half,
            )
            ops.sana_video_rga_bf16(alt, cur, attn1_out, next_gate_msa)
            del attn1_out
            cur, alt = alt, cur

            shift_msa, scale_msa, gate_msa = (
                next_shift_msa,
                next_scale_msa,
                next_gate_msa,
            )
            shift_mlp, scale_mlp, gate_mlp = (
                next_shift_mlp,
                next_scale_mlp,
                next_gate_mlp,
            )
        else:
            shift_out, scale_out = (
                model.scale_shift_table[None] + embedded_timestep
            ).unbind(dim=1)
            ops.sana_video_rga_ln_modulate_bf16(
                alt,
                norm_hs,
                cur,
                ff_out,
                gate_mlp,
                scale_out.contiguous(),
                shift_out.contiguous(),
                float(model.norm_out.norm.eps),
            )

    return norm_hs
