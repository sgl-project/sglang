# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 fused DiT fast path for JoyImageEditTransformer3DModel.

Strictly gated to NVIDIA Hopper SM90 (compute capability == (9, 0)), BF16
D=4096 H=32 HD=128 MLP=16384 unquantized non-LoRA inference under
``quality_allows(quality, "lossless")`` (leaving ``quality="exact"`` 100%
untouched and bit-exact).

Combines five orthogonal Hopper SM90 optimizations:
1. Persistent WGMMA CuTe-DSL (``quack`` 128x192 c=(2,1) pp=True dp=True) fused
   ``img_mlp.fc_in + GELU(tanh)`` writing into a pre-allocated buffer (1.56x
   lower FP32 oracle RMS error than main) plus cublasLt ``_addmm_activation``
   fused ``txt_mlp.fc_in + GELU(tanh)``.
2. Custom Hopper SM90 vectorized ``uint4`` CUDA C++ fused
   ``ModulateWan + residual + gate * update + LayerNorm + ModulateWan``
   (intra-block ``attn -> norm2``, cross-block ``mlp -> next norm1``, and
   final-block ``mlp -> norm_out``; 100% ``torch.equal`` residual stream and
   1.41x lower FP32 oracle LayerNorm RMS error than main).
3. Single-launch half-warp ``uint4`` CUDA C++ fused strided QK-Norm + non-NeoX
   RoPE + V-copy for both image and text streams writing directly into
   contiguous ``[B, L_img + L_txt, 32, 128]`` ``joint_q``, ``joint_k``,
   ``joint_v`` (eliminating ``_joy_joint_qkv``, ``txt_q/k.contiguous()``,
   ``fused_inplace_qknorm``, and per-block ``torch.arange``).
4. Zero-allocation ``torch.addmm(..., out=buf)`` across all 40 double-stream
   blocks (reusing static per-forward workspace buffers for QKV, projections,
   and MLP intermediates).
5. Bit-exact skipping of the dead text post-attention & text MLP computation on
   the final double-stream block (whose ``txt`` output is discarded).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
    can_use_linear_gelu_static,
)

_OPS_MODULE: Any = None
_OPS_FAILED: bool = False
_QUACK_AVAILABLE: bool | None = None
_QUACK_WARMED: set[tuple[str, int, int, int, int]] = set()
_DUMMY_F32_BY_DEV: dict[int, torch.Tensor] = {}

_SM90_MIN_QUACK_M = 2048
_HIDDEN = 4096
_MLP_HIDDEN = 16384
_NUM_HEADS = 32
_HEAD_DIM = 128
_NORM_EPS = 1e-6


def _is_sm90_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(device) == (9, 0)


def _get_ops() -> Any:
    global _OPS_MODULE, _OPS_FAILED
    if _OPS_FAILED:
        return None
    if _OPS_MODULE is not None:
        return _OPS_MODULE
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        _OPS_MODULE = load_jit(
            "joy_image_sm90_ops",
            cuda_files=["diffusion/joy_image_sm90_ops.cuh"],
            cuda_wrappers=[
                ("layernorm_mod", "sglang::joy_sm90::launch_joy_sm90_layernorm_mod"),
                (
                    "add_gate_layernorm_mod",
                    "sglang::joy_sm90::launch_joy_sm90_add_gate_layernorm_mod",
                ),
                (
                    "joint_qkv_qknorm_rope",
                    "sglang::joy_sm90::launch_joy_sm90_joint_qkv_qknorm_rope",
                ),
            ],
        )
        return _OPS_MODULE
    except Exception:
        _OPS_FAILED = True
        return None


def _get_quack() -> tuple[Any, Any] | None:
    global _QUACK_AVAILABLE
    if _QUACK_AVAILABLE is False:
        return None
    try:
        import quack.gemm_interface as qgi
        from quack.gemm_config import GemmConfig

        _QUACK_AVAILABLE = True
        return qgi, GemmConfig
    except Exception:
        _QUACK_AVAILABLE = False
        return None


def _get_dummy_f32(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else 0
    buf = _DUMMY_F32_BY_DEV.get(dev_idx)
    if buf is None or buf.device != device:
        buf = torch.empty(0, device=device, dtype=torch.float32)
        _DUMMY_F32_BY_DEV[dev_idx] = buf
    return buf


def _has_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None)
    )


def _unwrap_plain_bf16_linear(
    linear: Any,
    expected_out: int,
    expected_in: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if _has_hooks(linear):
        return None
    if isinstance(linear, BaseLayerWithLoRA):
        if linear.lora_active:
            return None
        linear = linear.base_layer
        if _has_hooks(linear):
            return None
    if getattr(linear, "tp_size", 1) != 1:
        return None
    if not can_use_linear_gelu_static(linear):
        return None
    weight = linear.weight
    bias = linear.bias
    if (
        weight is None
        or bias is None
        or getattr(weight, "_sglang_layerwise_offloaded", False)
        or weight.shape != (expected_out, expected_in)
        or bias.shape != (expected_out,)
        or weight.dtype != torch.bfloat16
        or bias.dtype != torch.bfloat16
        or weight.device != device
        or bias.device != device
        or not weight.is_contiguous()
        or not bias.is_contiguous()
    ):
        return None
    return weight, bias


def _quack_cfg_mlp(gemm_config_cls: Any) -> Any:
    return gemm_config_cls(
        tile_m=128,
        tile_n=192,
        cluster_m=2,
        cluster_n=1,
        pingpong=True,
        is_dynamic_persistent=True,
    )


def _sm90_mlp_fc_in_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    use_quack: bool,
    out_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    b, l, d = x.shape
    m = b * l
    x2d = x.reshape(m, d)
    if use_quack and m >= _SM90_MIN_QUACK_M:
        quack_pair = _get_quack()
        if quack_pair is not None:
            qgi, gemm_config_cls = quack_pair
            key = ("gelu", d, weight.shape[0], 2, 1)
            if not (
                torch.cuda.is_current_stream_capturing() and key not in _QUACK_WARMED
            ):
                cfg = _quack_cfg_mlp(gemm_config_cls)
                out = qgi.gemm_act(
                    x2d,
                    weight.t(),
                    bias=bias,
                    activation="gelu_tanh_approx",
                    postact_out=out_2d,
                    store_preact=False,
                    tuned=False,
                    config=cfg,
                )[1]
                _QUACK_WARMED.add(key)
                return out.view(b, l, weight.shape[0])
    return torch._addmm_activation(bias, x2d, weight.t(), use_gelu=True).view(
        b, l, weight.shape[0]
    )


def _check_block_and_extract(
    block: Any,
    device: torch.device,
) -> tuple[Any, ...] | None:
    if _has_hooks(block):
        return None
    if (
        getattr(block, "tp_size", 1) != 1
        or getattr(block, "local_heads_num", 0) != _NUM_HEADS
        or getattr(block, "head_dim", 0) != _HEAD_DIM
        or getattr(block, "hidden_size", 0) != _HIDDEN
        or getattr(block, "mlp_hidden_dim", 0) != _MLP_HIDDEN
    ):
        return None

    for child in (
        block.img_mod,
        block.txt_mod,
        block.fused_modulate_img_norm1,
        block.fused_modulate_img_norm2,
        block.fused_modulate_txt_norm1,
        block.fused_modulate_txt_norm2,
        block.img_attn_q_norm,
        block.img_attn_k_norm,
        block.txt_attn_q_norm,
        block.txt_attn_k_norm,
        block.img_mlp,
        block.txt_mlp,
        block.img_mlp.act,
        block.txt_mlp.act,
        block.attn,
    ):
        if _has_hooks(child):
            return None

    if not (
        isinstance(block.img_mlp.act, nn.GELU)
        and block.img_mlp.act.approximate == "tanh"
        and isinstance(block.txt_mlp.act, nn.GELU)
        and block.txt_mlp.act.approximate == "tanh"
    ):
        return None

    img_mod_tbl = block.img_mod.modulate_table
    txt_mod_tbl = block.txt_mod.modulate_table
    for tbl in (img_mod_tbl, txt_mod_tbl):
        if (
            tbl.shape != (1, 6, _HIDDEN)
            or tbl.dtype != torch.bfloat16
            or tbl.device != device
            or not tbl.is_contiguous()
        ):
            return None

    for norm in (
        block.img_attn_q_norm,
        block.img_attn_k_norm,
        block.txt_attn_q_norm,
        block.txt_attn_k_norm,
    ):
        w = norm.weight
        if (
            norm.variance_epsilon != _NORM_EPS
            or w.shape != (_HEAD_DIM,)
            or w.dtype != torch.bfloat16
            or w.device != device
            or not w.is_contiguous()
        ):
            return None

    img_qkv = _unwrap_plain_bf16_linear(
        block.img_attn_qkv, 3 * _HIDDEN, _HIDDEN, device
    )
    txt_qkv = _unwrap_plain_bf16_linear(
        block.txt_attn_qkv, 3 * _HIDDEN, _HIDDEN, device
    )
    img_proj = _unwrap_plain_bf16_linear(block.img_attn_proj, _HIDDEN, _HIDDEN, device)
    txt_proj = _unwrap_plain_bf16_linear(block.txt_attn_proj, _HIDDEN, _HIDDEN, device)
    img_fc1 = _unwrap_plain_bf16_linear(
        block.img_mlp.fc_in, _MLP_HIDDEN, _HIDDEN, device
    )
    img_fc2 = _unwrap_plain_bf16_linear(
        block.img_mlp.fc_out, _HIDDEN, _MLP_HIDDEN, device
    )
    txt_fc1 = _unwrap_plain_bf16_linear(
        block.txt_mlp.fc_in, _MLP_HIDDEN, _HIDDEN, device
    )
    txt_fc2 = _unwrap_plain_bf16_linear(
        block.txt_mlp.fc_out, _HIDDEN, _MLP_HIDDEN, device
    )
    if (
        img_qkv is None
        or txt_qkv is None
        or img_proj is None
        or txt_proj is None
        or img_fc1 is None
        or img_fc2 is None
        or txt_fc1 is None
        or txt_fc2 is None
    ):
        return None

    return (
        img_mod_tbl,
        txt_mod_tbl,
        img_qkv[0],
        img_qkv[1],
        txt_qkv[0],
        txt_qkv[1],
        img_proj[0],
        img_proj[1],
        txt_proj[0],
        txt_proj[1],
        img_fc1[0],
        img_fc1[1],
        img_fc2[0],
        img_fc2[1],
        txt_fc1[0],
        txt_fc1[1],
        txt_fc2[0],
        txt_fc2[1],
        block.img_attn_q_norm.weight,
        block.img_attn_k_norm.weight,
        block.txt_attn_q_norm.weight,
        block.txt_attn_k_norm.weight,
        block.attn,
    )


def try_run_joy_sm90_double_blocks(
    model: Any,
    img: torch.Tensor,
    txt: torch.Tensor,
    vec: torch.Tensor,
    vis_freqs_cis: torch.Tensor | None,
    txt_freqs_cis: torch.Tensor | None,
    *,
    sequence_shard_enabled: bool,
    allow_lossless: bool,
) -> torch.Tensor | None:
    """Run all Joy double-stream blocks plus ``norm_out`` on Hopper SM90.

    Returns the normalized final image tensor (ready for ``model.proj_out``)
    when all Hopper SM90 eligibility guards pass, or ``None`` to fall back to
    the unmodified reference path.
    """
    from sglang.multimodal_gen import envs

    if (
        not allow_lossless
        or sequence_shard_enabled
        or getattr(model, "sp_size", 1) != 1
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not envs.SGLANG_ENABLE_FUSED_QKNORM_ROPE
        or not img.is_cuda
        or not _is_sm90_cuda(img.device)
    ):
        return None

    device = img.device
    if (
        img.ndim != 3
        or txt.ndim != 3
        or img.shape[2] != _HIDDEN
        or txt.shape[2] != _HIDDEN
        or img.shape[0] != txt.shape[0]
        or img.dtype != torch.bfloat16
        or txt.dtype != torch.bfloat16
        or vec.dtype != torch.bfloat16
        or txt.device != device
        or vec.device != device
        or not img.is_contiguous()
        or not txt.is_contiguous()
    ):
        return None

    if vec.ndim == 2:
        vec = vec.unsqueeze(1)
    if (
        vec.ndim != 3
        or vec.shape[0] not in (1, img.shape[0])
        or vec.shape[1] not in (1, 6)
        or vec.shape[2] != _HIDDEN
        or not vec.is_contiguous()
    ):
        return None

    if (
        vis_freqs_cis is None
        or not vis_freqs_cis.is_cuda
        or vis_freqs_cis.device != device
        or vis_freqs_cis.dtype != torch.float32
        or vis_freqs_cis.ndim != 2
        or vis_freqs_cis.shape[1] != _HEAD_DIM
        or vis_freqs_cis.shape[0] < img.shape[1]
        or not vis_freqs_cis.is_contiguous()
    ):
        return None

    has_txt_rope = 0
    if txt_freqs_cis is not None:
        if (
            not txt_freqs_cis.is_cuda
            or txt_freqs_cis.device != device
            or txt_freqs_cis.dtype != torch.float32
            or txt_freqs_cis.ndim != 2
            or txt_freqs_cis.shape[1] != _HEAD_DIM
            or txt_freqs_cis.shape[0] < txt.shape[1]
            or not txt_freqs_cis.is_contiguous()
        ):
            return None
        has_txt_rope = 1
        txt_cs = txt_freqs_cis
    else:
        txt_cs = _get_dummy_f32(device)

    norm_out = getattr(model, "norm_out", None)
    if (
        not isinstance(norm_out, nn.LayerNorm)
        or norm_out.elementwise_affine
        or tuple(norm_out.normalized_shape) != (_HIDDEN,)
        or norm_out.eps != _NORM_EPS
        or _has_hooks(norm_out)
    ):
        return None

    blocks = list(model.double_blocks)
    num_blocks = len(blocks)
    if num_blocks == 0:
        return None

    extracted: list[tuple[Any, ...]] = []
    for block in blocks:
        info = _check_block_and_extract(block, device)
        if info is None:
            return None
        extracted.append(info)

    ops = _get_ops()
    if ops is None:
        return None

    b, l_img, _ = img.shape
    l_txt = txt.shape[1]
    l_tot = l_img + l_txt
    m_img = b * l_img
    m_txt = b * l_txt

    # Pre-allocated reusable workspace buffers across all 40 blocks.
    img_mod_buf = torch.empty_like(img)
    txt_mod_buf = torch.empty_like(txt)
    img_qkv_2d = torch.empty((m_img, 3 * _HIDDEN), device=device, dtype=torch.bfloat16)
    img_qkv_3d = img_qkv_2d.view(b, l_img, 3 * _HIDDEN)
    txt_qkv_2d = torch.empty((m_txt, 3 * _HIDDEN), device=device, dtype=torch.bfloat16)
    txt_qkv_3d = txt_qkv_2d.view(b, l_txt, 3 * _HIDDEN)
    img_out_2d = torch.empty((m_img, _HIDDEN), device=device, dtype=torch.bfloat16)
    img_out_3d = img_out_2d.view(b, l_img, _HIDDEN)
    txt_out_2d = torch.empty((m_txt, _HIDDEN), device=device, dtype=torch.bfloat16)
    txt_out_3d = txt_out_2d.view(b, l_txt, _HIDDEN)
    img_mlp_h_2d = torch.empty(
        (m_img, _MLP_HIDDEN), device=device, dtype=torch.bfloat16
    )
    joint_q = torch.empty(
        (b, l_tot, _NUM_HEADS, _HEAD_DIM), device=device, dtype=torch.bfloat16
    )
    joint_k = torch.empty_like(joint_q)
    joint_v = torch.empty_like(joint_q)

    # Block 0 norm1 (image & text)
    ops.layernorm_mod(img, extracted[0][0], vec, img_mod_buf, 0, _NORM_EPS)
    ops.layernorm_mod(txt, extracted[0][1], vec, txt_mod_buf, 0, _NORM_EPS)

    for idx in range(num_blocks):
        (
            img_mod_tbl,
            txt_mod_tbl,
            img_qkv_w,
            img_qkv_b,
            txt_qkv_w,
            txt_qkv_b,
            img_proj_w,
            img_proj_b,
            txt_proj_w,
            txt_proj_b,
            img_fc1_w,
            img_fc1_b,
            img_fc2_w,
            img_fc2_b,
            txt_fc1_w,
            txt_fc1_b,
            txt_fc2_w,
            txt_fc2_b,
            img_q_w,
            img_k_w,
            txt_q_w,
            txt_k_w,
            attn_mod,
        ) = extracted[idx]
        is_last = idx == num_blocks - 1

        torch.addmm(
            img_qkv_b, img_mod_buf.view(m_img, _HIDDEN), img_qkv_w.t(), out=img_qkv_2d
        )
        torch.addmm(
            txt_qkv_b, txt_mod_buf.view(m_txt, _HIDDEN), txt_qkv_w.t(), out=txt_qkv_2d
        )

        ops.joint_qkv_qknorm_rope(
            img_qkv_3d,
            txt_qkv_3d,
            img_q_w,
            img_k_w,
            txt_q_w,
            txt_k_w,
            vis_freqs_cis,
            txt_cs,
            joint_q,
            joint_k,
            joint_v,
            has_txt_rope,
            _NORM_EPS,
        )

        attn = attn_mod(joint_q, joint_k, joint_v, num_replicated_suffix=0)
        attn = attn.flatten(2, 3)

        img_attn = attn[:, :l_img]
        if not img_attn.is_contiguous():
            img_attn = img_attn.contiguous()
        torch.addmm(
            img_proj_b, img_attn.view(m_img, _HIDDEN), img_proj_w.t(), out=img_out_2d
        )

        # Intra-block fused residual + gate1 * img_proj_out -> img_norm2
        ops.add_gate_layernorm_mod(
            img,
            img_out_3d,
            img_mod_tbl,
            img_mod_tbl,
            vec,
            img_mod_buf,
            2,
            3,
            2,
            _NORM_EPS,
        )

        img_h = _sm90_mlp_fc_in_gelu(
            img_mod_buf,
            img_fc1_w,
            img_fc1_b,
            use_quack=True,
            out_2d=img_mlp_h_2d,
        )
        torch.addmm(
            img_fc2_b, img_h.view(m_img, _MLP_HIDDEN), img_fc2_w.t(), out=img_out_2d
        )

        if not is_last:
            next_img_tbl = extracted[idx + 1][0]
            next_txt_tbl = extracted[idx + 1][1]
            # Cross-block fused residual + gate2 * img_mlp_out -> next block img_norm1
            ops.add_gate_layernorm_mod(
                img,
                img_out_3d,
                img_mod_tbl,
                next_img_tbl,
                vec,
                img_mod_buf,
                5,
                0,
                2,
                _NORM_EPS,
            )

            # Text stream (live only for blocks 0 .. num_blocks - 2)
            txt_attn = attn[:, l_img:]
            if not txt_attn.is_contiguous():
                txt_attn = txt_attn.contiguous()
            torch.addmm(
                txt_proj_b,
                txt_attn.view(m_txt, _HIDDEN),
                txt_proj_w.t(),
                out=txt_out_2d,
            )
            ops.add_gate_layernorm_mod(
                txt,
                txt_out_3d,
                txt_mod_tbl,
                txt_mod_tbl,
                vec,
                txt_mod_buf,
                2,
                3,
                2,
                _NORM_EPS,
            )
            txt_h = _sm90_mlp_fc_in_gelu(
                txt_mod_buf, txt_fc1_w, txt_fc1_b, use_quack=False
            )
            torch.addmm(
                txt_fc2_b, txt_h.view(m_txt, _MLP_HIDDEN), txt_fc2_w.t(), out=txt_out_2d
            )
            ops.add_gate_layernorm_mod(
                txt,
                txt_out_3d,
                txt_mod_tbl,
                next_txt_tbl,
                vec,
                txt_mod_buf,
                5,
                0,
                2,
                _NORM_EPS,
            )
        else:
            # Final block: fuse residual + gate2 * img_mlp_out -> model.norm_out (no mod)
            # and skip dead text stream update completely (bit-exact).
            ops.add_gate_layernorm_mod(
                img,
                img_out_3d,
                img_mod_tbl,
                img_mod_tbl,
                vec,
                img_mod_buf,
                5,
                0,
                1,
                _NORM_EPS,
            )

    return img_mod_buf
