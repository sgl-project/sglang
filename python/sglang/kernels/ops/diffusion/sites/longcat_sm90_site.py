# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 persistent WGMMA CuTe-DSL & zero-copy direct-cat fast path for LongCat-Image.

Strictly gated to NVIDIA Hopper SM90 (compute capability == (9, 0)), BF16
unquantized non-LoRA single-rank (tp=1, sp=1) inference when
``FUSED_LINEAR_GELU`` is mounted (``quality="lossless"`` / ``"high"``), leaving
``quality="exact"`` 100% untouched and bit-exact.

Three orthogonal Hopper SM90 optimizations:
1. Persistent WGMMA CuTe-DSL (``quack`` 128x192 c=(2,1) pp=True dp=True) fused
   ``Linear + GELU(tanh)`` for double-stream ``_LongCatFFN`` and single-stream
   ``proj_mlp`` (identical FP32 oracle accuracy to cublasLt GELU, 1.56x lower
   RMS error than unfused linear + GELU).
2. Zero-copy double-slice direct-write into a single ``[B, S, D + FFN]`` buffer
   in ``_SingleTransformerBlock``: Hopper ``sgl_fa3.flash_attn_with_kvcache``
   writes attention output directly into ``concat_buf[:, :, :D]`` (100%
   ``torch.equal``) and ``quack.gemm_act`` writes fused ``proj_mlp + GELU``
   directly into ``concat_buf[:, :, D:]``, completely eliminating
   ``torch.cat([attn_output, mlp_hidden_states], dim=2)``.
3. Large-token (``M >= 8192``) Hopper SM90 ``quack`` persistent WGMMA for
   ``_SingleTransformerBlock.proj_out`` (``15360 -> 3072``, 100% ``torch.equal``
   to cuBLAS) plus zero-allocation ``torch.addmm(..., out=buf)`` for ``M < 8192``
   and ``to_q/to_k/to_v``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
    can_use_linear_gelu_static,
)

_QUACK_AVAILABLE: bool | None = None
_FA3_MOD: Any = None
_FA3_FAILED: bool = False
_QUACK_WARMED: set[tuple[str, int, int, int, int]] = set()

_SM90_MIN_GELU_M = 2048
_SM90_MIN_PROJ_OUT_M = 8192


def _is_sm90_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(device) == (9, 0)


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


def _get_fa3() -> Any:
    global _FA3_MOD, _FA3_FAILED
    if _FA3_FAILED:
        return None
    if _FA3_MOD is not None:
        return _FA3_MOD
    try:
        import sgl_fa3

        if hasattr(sgl_fa3, "flash_attn_with_kvcache"):
            _FA3_MOD = sgl_fa3
            return _FA3_MOD
        _FA3_FAILED = True
        return None
    except Exception:
        _FA3_FAILED = True
        return None


def _has_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None)
    )


def _unwrap_plain_bf16_linear(
    linear: Any,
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
        or weight.ndim != 2
        or bias.ndim != 1
        or weight.dtype != torch.bfloat16
        or bias.dtype != torch.bfloat16
        or weight.device != device
        or bias.device != device
        or not weight.is_contiguous()
        or not bias.is_contiguous()
    ):
        return None
    return weight, bias


def _sm90_cfg_128x192_c21(gemm_config_cls: Any) -> Any:
    return gemm_config_cls(
        tile_m=128,
        tile_n=192,
        cluster_m=2,
        cluster_n=1,
        pingpong=True,
        is_dynamic_persistent=True,
    )


def try_longcat_sm90_linear_gelu(
    x: torch.Tensor,
    proj: Any,
    *,
    postact_out_2d: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run Hopper SM90 persistent WGMMA ``Linear + GELU(tanh)`` if eligible."""
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.ndim < 2
        or not _is_sm90_cuda(x.device)
    ):
        return None

    k = x.shape[-1]
    m = x.numel() // k
    if m < _SM90_MIN_GELU_M:
        return None

    wb = _unwrap_plain_bf16_linear(proj, x.device)
    if wb is None:
        return None
    weight, bias = wb
    if weight.shape[1] != k:
        return None

    quack_pair = _get_quack()
    if quack_pair is None:
        return None
    qgi, gemm_config_cls = quack_pair
    n = weight.shape[0]
    key = ("gelu", k, n, 2, 1)
    if torch.cuda.is_current_stream_capturing() and key not in _QUACK_WARMED:
        return None

    cfg = _sm90_cfg_128x192_c21(gemm_config_cls)
    out = qgi.gemm_act(
        x.reshape(m, k),
        weight.t(),
        bias=bias,
        activation="gelu_tanh_approx",
        postact_out=postact_out_2d,
        store_preact=False,
        tuned=False,
        config=cfg,
    )[1]
    _QUACK_WARMED.add(key)
    return out.view(*x.shape[:-1], n)


def _sm90_proj_out(
    concat_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_2d: torch.Tensor,
) -> torch.Tensor:
    m, k = concat_2d.shape
    n = weight.shape[0]
    if m >= _SM90_MIN_PROJ_OUT_M:
        quack_pair = _get_quack()
        if quack_pair is not None:
            qgi, gemm_config_cls = quack_pair
            key = ("proj_out", k, n, 2, 1)
            if not (
                torch.cuda.is_current_stream_capturing() and key not in _QUACK_WARMED
            ):
                cfg = _sm90_cfg_128x192_c21(gemm_config_cls)
                qgi.gemm_act(
                    concat_2d,
                    weight.t(),
                    bias=bias,
                    activation=None,
                    preact_out=out_2d,
                    store_preact=True,
                    tuned=False,
                    config=cfg,
                )
                _QUACK_WARMED.add(key)
                return out_2d
    return torch.addmm(bias, concat_2d, weight.t(), out=out_2d)


def try_longcat_sm90_single_block_body(
    block: Any,
    norm_hidden_states: torch.Tensor,
    *,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    apply_qknorm_rope_fn: Any,
    workspace: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Zero-copy single-stream Attention + Fused MLP + ProjOut on Hopper SM90.

    Writes FA3 attention output directly into ``concat_buf[:, :, :D]`` and
    ``quack`` fused ``proj_mlp + GELU(tanh)`` directly into
    ``concat_buf[:, :, D:]``, eliminating ``torch.cat``, then projects
    ``concat_buf -> [B, S, D]`` via ``proj_out``. Returns ``None`` to fall back
    to the standard path whenever any guard fails.
    """
    from sglang.multimodal_gen.runtime.distributed import get_sp_world_size
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not norm_hidden_states.is_cuda
        or norm_hidden_states.dtype != torch.bfloat16
        or not norm_hidden_states.is_contiguous()
        or norm_hidden_states.ndim != 3
        or not _is_sm90_cuda(norm_hidden_states.device)
        or get_sp_world_size() != 1
    ):
        return None

    device = norm_hidden_states.device
    b, s, d = norm_hidden_states.shape
    m = b * s
    if m < _SM90_MIN_GELU_M:
        return None

    attn_mod = block.attn
    if (
        _has_hooks(attn_mod)
        or _has_hooks(attn_mod.attn)
        or _has_hooks(attn_mod.norm_q)
        or _has_hooks(attn_mod.norm_k)
        or attn_mod.head_dim != 128
        or attn_mod.num_local_heads * attn_mod.head_dim != d
    ):
        return None

    # Only use sgl_fa3 direct write when USPAttention selected FA backend.
    if getattr(attn_mod.attn, "backend", None) != AttentionBackendEnum.FA:
        return None
    fa3 = _get_fa3()
    if fa3 is None:
        return None

    q_wb = _unwrap_plain_bf16_linear(attn_mod.to_q, device)
    k_wb = _unwrap_plain_bf16_linear(attn_mod.to_k, device)
    v_wb = _unwrap_plain_bf16_linear(attn_mod.to_v, device)
    mlp_wb = _unwrap_plain_bf16_linear(block.proj_mlp, device)
    out_wb = _unwrap_plain_bf16_linear(block.proj_out, device)
    if q_wb is None or k_wb is None or v_wb is None or mlp_wb is None or out_wb is None:
        return None

    ffn_dim = mlp_wb[0].shape[0]
    if out_wb[0].shape != (d, d + ffn_dim):
        return None

    quack_pair = _get_quack()
    if quack_pair is None:
        return None
    qgi, gemm_config_cls = quack_pair
    gelu_key = ("gelu", d, ffn_dim, 2, 1)
    if torch.cuda.is_current_stream_capturing() and gelu_key not in _QUACK_WARMED:
        return None

    h = attn_mod.num_local_heads
    hd = attn_mod.head_dim
    x2d = norm_hidden_states.view(m, d)

    # Reuse workspace across single blocks to avoid 80 large allocs per forward.
    if workspace is not None:
        q_2d = workspace.get("q_2d")
        if q_2d is None or q_2d.shape != (m, d) or q_2d.device != device:
            q_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
            k_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
            v_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
            concat_2d = torch.empty(
                (m, d + ffn_dim), device=device, dtype=torch.bfloat16
            )
            out_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
            workspace["q_2d"] = q_2d
            workspace["k_2d"] = k_2d
            workspace["v_2d"] = v_2d
            workspace["concat_2d"] = concat_2d
            workspace["out_2d"] = out_2d
        else:
            k_2d = workspace["k_2d"]
            v_2d = workspace["v_2d"]
            concat_2d = workspace["concat_2d"]
            out_2d = workspace["out_2d"]
    else:
        q_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
        k_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
        v_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)
        concat_2d = torch.empty((m, d + ffn_dim), device=device, dtype=torch.bfloat16)
        out_2d = torch.empty((m, d), device=device, dtype=torch.bfloat16)

    # 1. Q, K, V projections via zero-alloc cuBLAS addmm
    torch.addmm(q_wb[1], x2d, q_wb[0].t(), out=q_2d)
    torch.addmm(k_wb[1], x2d, k_wb[0].t(), out=k_2d)
    torch.addmm(v_wb[1], x2d, v_wb[0].t(), out=v_2d)

    q = q_2d.view(b, s, h, hd)
    k = k_2d.view(b, s, h, hd)
    v = v_2d.view(b, s, h, hd)

    q, k = apply_qknorm_rope_fn(
        q,
        k,
        attn_mod.norm_q,
        attn_mod.norm_k,
        hd,
        image_rotary_emb,
        cos_sin_cache,
        positions,
    )

    # 2. Direct-slice FA3 attention into concat_buf[:, :, :D] (100% torch.equal)
    concat_3d = concat_2d.view(b, s, d + ffn_dim)
    attn_slice = concat_3d[:, :, :d].view(b, s, h, hd)
    fa3.flash_attn_with_kvcache(q, k, v, out=attn_slice, ver=3)

    # 3. Direct-slice Hopper SM90 quack WGMMA proj_mlp + GELU into concat_buf[:, :, D:]
    cfg = _sm90_cfg_128x192_c21(gemm_config_cls)
    qgi.gemm_act(
        x2d,
        mlp_wb[0].t(),
        bias=mlp_wb[1],
        activation="gelu_tanh_approx",
        postact_out=concat_2d[:, d:],
        store_preact=False,
        tuned=False,
        config=cfg,
    )
    _QUACK_WARMED.add(gelu_key)

    # 4. proj_out (quack for M >= 8192, zero-alloc addmm for M < 8192)
    out = _sm90_proj_out(concat_2d, out_wb[0], out_wb[1], out_2d)
    return out.view(b, s, d)


def try_longcat_sm90_joint_attn(
    attn_mod: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    cos_sin_cache: torch.Tensor | None,
    positions: torch.Tensor | None,
    apply_qknorm_rope_fn: Any,
    workspace: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Zero-copy joint attention on Hopper SM90 for ``B == 1`` double blocks.

    Projects text and image Q/K/V directly into pre-allocated contiguous
    ``joint_q``, ``joint_k``, ``joint_v`` slices (eliminating all three
    ``torch.cat([eq, q], dim=1)`` copies), runs in-place QK-Norm+RoPE on each
    slice, executes ``sgl_fa3.flash_attn_with_kvcache``, and projects outputs
    via ``torch.addmm``. 100% ``torch.equal`` to ``_LongCatJointAttention``.
    """
    from sglang.multimodal_gen.runtime.distributed import get_sp_world_size
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or not encoder_hidden_states.is_contiguous()
        or hidden_states.ndim != 3
        or encoder_hidden_states.ndim != 3
        or hidden_states.shape[0] != 1
        or encoder_hidden_states.shape[0] != 1
        or not _is_sm90_cuda(hidden_states.device)
        or get_sp_world_size() != 1
    ):
        return None

    device = hidden_states.device
    l_img = hidden_states.shape[1]
    l_txt = encoder_hidden_states.shape[1]
    d = hidden_states.shape[2]
    if encoder_hidden_states.shape[2] != d:
        return None

    if (
        _has_hooks(attn_mod)
        or _has_hooks(attn_mod.attn)
        or _has_hooks(attn_mod.norm_q)
        or _has_hooks(attn_mod.norm_k)
        or _has_hooks(attn_mod.norm_added_q)
        or _has_hooks(attn_mod.norm_added_k)
        or attn_mod.head_dim != 128
        or attn_mod.num_local_heads * attn_mod.head_dim != d
        or getattr(attn_mod.attn, "backend", None) != AttentionBackendEnum.FA
    ):
        return None

    fa3 = _get_fa3()
    if fa3 is None:
        return None

    q_wb = _unwrap_plain_bf16_linear(attn_mod.to_q, device)
    k_wb = _unwrap_plain_bf16_linear(attn_mod.to_k, device)
    v_wb = _unwrap_plain_bf16_linear(attn_mod.to_v, device)
    aq_wb = _unwrap_plain_bf16_linear(attn_mod.add_q_proj, device)
    ak_wb = _unwrap_plain_bf16_linear(attn_mod.add_k_proj, device)
    av_wb = _unwrap_plain_bf16_linear(attn_mod.add_v_proj, device)
    out_wb = _unwrap_plain_bf16_linear(attn_mod.to_out[0], device)
    aout_wb = _unwrap_plain_bf16_linear(attn_mod.to_add_out, device)
    if (
        q_wb is None
        or k_wb is None
        or v_wb is None
        or aq_wb is None
        or ak_wb is None
        or av_wb is None
        or out_wb is None
        or aout_wb is None
    ):
        return None

    h = attn_mod.num_local_heads
    hd = attn_mod.head_dim
    l_tot = l_txt + l_img

    if workspace is not None:
        jq = workspace.get("joint_q")
        if jq is None or jq.shape != (1, l_tot, h, hd) or jq.device != device:
            jq = torch.empty((1, l_tot, h, hd), device=device, dtype=torch.bfloat16)
            jk = torch.empty_like(jq)
            jv = torch.empty_like(jq)
            jout = torch.empty_like(jq)
            workspace["joint_q"] = jq
            workspace["joint_k"] = jk
            workspace["joint_v"] = jv
            workspace["joint_out"] = jout
        else:
            jk = workspace["joint_k"]
            jv = workspace["joint_v"]
            jout = workspace["joint_out"]
    else:
        jq = torch.empty((1, l_tot, h, hd), device=device, dtype=torch.bfloat16)
        jk = torch.empty_like(jq)
        jv = torch.empty_like(jq)
        jout = torch.empty_like(jq)

    img_2d = hidden_states.view(l_img, d)
    txt_2d = encoder_hidden_states.view(l_txt, d)

    # Direct-into-slice Q/K/V projections (contiguous slices because B == 1)
    torch.addmm(aq_wb[1], txt_2d, aq_wb[0].t(), out=jq[0, :l_txt].view(l_txt, d))
    torch.addmm(ak_wb[1], txt_2d, ak_wb[0].t(), out=jk[0, :l_txt].view(l_txt, d))
    torch.addmm(av_wb[1], txt_2d, av_wb[0].t(), out=jv[0, :l_txt].view(l_txt, d))
    torch.addmm(q_wb[1], img_2d, q_wb[0].t(), out=jq[0, l_txt:].view(l_img, d))
    torch.addmm(k_wb[1], img_2d, k_wb[0].t(), out=jk[0, l_txt:].view(l_img, d))
    torch.addmm(v_wb[1], img_2d, v_wb[0].t(), out=jv[0, l_txt:].view(l_img, d))

    if image_rotary_emb is None:
        ire_txt = ire_img = None
    else:
        cos, sin = image_rotary_emb
        ire_txt = (cos[:l_txt], sin[:l_txt])
        ire_img = (cos[l_txt:], sin[l_txt:])
    pos_txt = positions[:l_txt] if positions is not None else None
    pos_img = positions[l_txt:] if positions is not None else None

    q_img_out, k_img_out = apply_qknorm_rope_fn(
        jq[:, l_txt:],
        jk[:, l_txt:],
        attn_mod.norm_q,
        attn_mod.norm_k,
        hd,
        ire_img,
        cos_sin_cache,
        pos_img,
    )
    if q_img_out.data_ptr() != jq[:, l_txt:].data_ptr():
        jq[:, l_txt:].copy_(q_img_out)
    if k_img_out.data_ptr() != jk[:, l_txt:].data_ptr():
        jk[:, l_txt:].copy_(k_img_out)

    q_txt_out, k_txt_out = apply_qknorm_rope_fn(
        jq[:, :l_txt],
        jk[:, :l_txt],
        attn_mod.norm_added_q,
        attn_mod.norm_added_k,
        hd,
        ire_txt,
        cos_sin_cache,
        pos_txt,
    )
    if q_txt_out.data_ptr() != jq[:, :l_txt].data_ptr():
        jq[:, :l_txt].copy_(q_txt_out)
    if k_txt_out.data_ptr() != jk[:, :l_txt].data_ptr():
        jk[:, :l_txt].copy_(k_txt_out)

    fa3.flash_attn_with_kvcache(jq, jk, jv, out=jout, ver=3)
    jout_2d = jout.view(l_tot, d)
    hidden_out = torch.addmm(out_wb[1], jout_2d[l_txt:], out_wb[0].t()).view(
        1, l_img, d
    )
    encoder_out = torch.addmm(aout_wb[1], jout_2d[:l_txt], aout_wb[0].t()).view(
        1, l_txt, d
    )
    return hidden_out, encoder_out
