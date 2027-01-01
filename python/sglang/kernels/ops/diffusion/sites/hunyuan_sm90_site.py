# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) fused CUDA + CuTe-DSL WGMMA fast paths for HunyuanVideo BF16 DiT.

Strictly gated on NVIDIA Hopper (compute capability ``(9, 0)``), BF16 weights,
single-rank SP/TP, FlashAttention backend, no quantization/LoRA/forward hooks,
and quality-gated fusion enabled (leaving ``quality="exact"`` bit-exact).

Components:
1. ``try_hunyuan_sm90_mlp_gelu``: Hopper persistent WGMMA ``quack.gemm_act``
   (128x192, cluster=(2,1), pingpong=True) for ``HunyuanMLP.fc_in + GELU(tanh)``.
2. ``try_run_hunyuan_sm90_double_blocks``: 20-block double-stream orchestrator
   fusing cross-block residual+LayerNorm+Modulate (``hunyuan_sm90_ops.cuh``),
   single-launch QK-Norm+interleaved-RoPE+pack, zero-alloc FA3 ``out=``, and
   ``quack`` WGMMA ``img_mlp`` with zero per-block allocations.
3. ``try_run_hunyuan_sm90_single_blocks``: 40-block single-stream orchestrator
   using zero-copy weight slicing of ``linear1`` (``[:9216]`` QKV via ``quack``
   bit-exact WGMMA + ``[9216:]`` MLP+GELU via ``quack`` strided ``postact_out``
   directly into ``concat_buf[:, :, 3072:]``), single-launch QK-Norm+RoPE,
   strided FA3 ``out=concat_buf[:, :, :3072]`` (eliminating ``torch.cat`` and
   intermediate ``[M, 21504]`` allocation), zero-alloc ``linear2`` ``addmm``,
   and cross-block ``add_gate_layernorm_mod``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.jit.utils import load_jit
from sglang.multimodal_gen.runtime.distributed import (
    get_sp_world_size,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

_SM90_HIDDEN = 3072
_SM90_NUM_HEADS = 24
_SM90_HEAD_DIM = 128
_SM90_MLP_HIDDEN = 12288
_SM90_MIN_MLP_M = 2048

_QUACK_MOD: tuple[Any, Any] | None | bool = False
_FA3_MOD: Any = False
_JIT_MOD: Any = False
_WARMED_KEYS: set[tuple[Any, ...]] = set()


def _is_sm90_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(device) == (9, 0)


def _get_quack() -> tuple[Any, Any] | None:
    global _QUACK_MOD
    if _QUACK_MOD is not False:
        return _QUACK_MOD  # type: ignore[return-value]
    try:
        import quack.gemm_interface as qgi
        from quack.gemm_config import GemmConfig

        _QUACK_MOD = (qgi, GemmConfig)
    except Exception:
        _QUACK_MOD = None
    return _QUACK_MOD  # type: ignore[return-value]


def _get_fa3() -> Any:
    global _FA3_MOD
    if _FA3_MOD is not False:
        return _FA3_MOD
    try:
        import sgl_fa3

        _FA3_MOD = sgl_fa3 if hasattr(sgl_fa3, "flash_attn_with_kvcache") else None
    except Exception:
        _FA3_MOD = None
    return _FA3_MOD


def _get_jit_ops() -> Any:
    global _JIT_MOD
    if _JIT_MOD is not False:
        return _JIT_MOD
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        _JIT_MOD = load_jit(
            "hunyuan_sm90_ops",
            cuda_files=["diffusion/hunyuan_sm90_ops.cuh"],
            cuda_wrappers=[
                (
                    "layernorm_mod",
                    "sglang::hunyuan_sm90::launch_hunyuan_sm90_layernorm_mod",
                ),
                (
                    "add_gate_layernorm_mod",
                    "sglang::hunyuan_sm90::launch_hunyuan_sm90_add_gate_layernorm_mod",
                ),
                (
                    "qkv_qknorm_rope_single",
                    "sglang::hunyuan_sm90::launch_hunyuan_sm90_qkv_qknorm_rope_single",
                ),
                (
                    "qkv_qknorm_rope_double",
                    "sglang::hunyuan_sm90::launch_hunyuan_sm90_qkv_qknorm_rope_double",
                ),
            ],
        )
    except Exception:
        _JIT_MOD = None
    return _JIT_MOD


def _has_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None)
    )


def _unwrap_plain_bf16_linear(
    mod: Any,
    in_features: int | None = None,
    out_features: int | None = None,
    require_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if mod is None or _has_hooks(mod):
        return None
    if getattr(mod, "quant_config", None) is not None:
        return None
    if getattr(mod, "lora_A", None) or getattr(mod, "base_layer", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None
    w = getattr(mod, "weight", None)
    b = getattr(mod, "bias", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype != torch.bfloat16
        or not w.is_contiguous()
    ):
        return None
    if require_bias:
        if (
            not isinstance(b, torch.Tensor)
            or b.ndim != 1
            or b.dtype != torch.bfloat16
            or not b.is_contiguous()
            or b.shape[0] != w.shape[0]
        ):
            return None
    if in_features is not None and w.shape[1] != in_features:
        return None
    if out_features is not None and w.shape[0] != out_features:
        return None
    return w, b  # type: ignore[return-value]


def _sm90_cfg_128x192_c21(gemm_config_cls: Any) -> Any:
    return gemm_config_cls(
        tile_m=128,
        tile_n=192,
        cluster_m=2,
        cluster_n=1,
        pingpong=True,
        device_capacity=1,
    )


def _is_fa_backend(attn_mod: Any) -> bool:
    backend = getattr(attn_mod, "backend", None)
    if backend is None:
        inner = getattr(attn_mod, "attn", None)
        backend = getattr(inner, "backend", None) if inner is not None else None
    return backend == AttentionBackendEnum.FA


def _check_rmsnorm_bf16(norm: Any, dim: int) -> tuple[torch.Tensor, float] | None:
    if norm is None or _has_hooks(norm):
        return None
    w = getattr(norm, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.shape != (dim,)
        or w.dtype != torch.bfloat16
        or not w.is_contiguous()
    ):
        return None
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    return w, eps


def try_hunyuan_sm90_mlp_gelu(
    x: torch.Tensor,
    fc_in: nn.Module,
    *,
    postact_out_2d: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused Hopper SM90 persistent WGMMA Linear + GELU(tanh)."""
    if (
        torch.compiler.is_compiling()
        or x.dtype != torch.bfloat16
        or not _is_sm90_cuda(x.device)
        or not x.is_contiguous()
    ):
        return None
    wb = _unwrap_plain_bf16_linear(fc_in)
    if wb is None:
        return None
    weight, bias = wb
    n, k = weight.shape
    x_2d = x.reshape(-1, k)
    m = x_2d.shape[0]
    if m < _SM90_MIN_MLP_M or (k % 16) != 0 or (n % 16) != 0:
        return None
    quack_pair = _get_quack()
    if quack_pair is None:
        return None
    qgi, gemm_config_cls = quack_pair
    key = ("gelu", k, n, postact_out_2d is not None)
    if torch.cuda.is_current_stream_capturing() and key not in _WARMED_KEYS:
        return None
    cfg = _sm90_cfg_128x192_c21(gemm_config_cls)
    _, out_2d = qgi.gemm_act(
        x_2d,
        weight.t(),
        bias=bias,
        activation="gelu_tanh_approx",
        postact_out=postact_out_2d,
        store_preact=False,
        tuned=False,
        config=cfg,
    )
    _WARMED_KEYS.add(key)
    return out_2d.view(*x.shape[:-1], n)


def _validate_freqs_cis(
    freqs_cis: tuple[torch.Tensor, torch.Tensor] | None,
    l_img: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if freqs_cis is None or len(freqs_cis) != 2:
        return None
    cos, sin = freqs_cis
    if (
        not isinstance(cos, torch.Tensor)
        or not isinstance(sin, torch.Tensor)
        or cos.device != device
        or sin.device != device
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
        or cos.shape != (l_img, _SM90_HEAD_DIM // 2)
        or sin.shape != (l_img, _SM90_HEAD_DIM // 2)
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
    ):
        return None
    return cos, sin


def _extract_double_block_params(block: Any) -> dict[str, Any] | None:
    if _has_hooks(block):
        return None
    if (
        getattr(block, "num_attention_heads", None) != _SM90_NUM_HEADS
        or getattr(block, "local_num_attention_heads", None) != _SM90_NUM_HEADS
    ):
        return None
    if not _is_fa_backend(block.attn) or _has_hooks(block.attn):
        return None
    if _has_hooks(block.img_mod) or _has_hooks(block.txt_mod):
        return None
    if _has_hooks(block.img_attn_norm) or _has_hooks(block.img_attn_residual_mlp_norm):
        return None
    if _has_hooks(block.img_mlp) or _has_hooks(block.img_mlp_residual):
        return None
    if _has_hooks(block.txt_attn_norm) or _has_hooks(block.txt_attn_qkv):
        return None
    if (
        getattr(block.img_mod, "act", None) is None
        or type(block.img_mod.act).__name__.lower() != "silu"
    ):
        return None
    if (
        getattr(block.txt_mod, "act", None) is None
        or type(block.txt_mod.act).__name__.lower() != "silu"
    ):
        return None

    img_mod_wb = _unwrap_plain_bf16_linear(
        block.img_mod.linear, _SM90_HIDDEN, 6 * _SM90_HIDDEN
    )
    txt_mod_wb = _unwrap_plain_bf16_linear(
        block.txt_mod.linear, _SM90_HIDDEN, 6 * _SM90_HIDDEN
    )
    img_qkv_wb = _unwrap_plain_bf16_linear(
        block.img_attn_qkv, _SM90_HIDDEN, 3 * _SM90_HIDDEN
    )
    img_proj_wb = _unwrap_plain_bf16_linear(
        block.img_attn_proj, _SM90_HIDDEN, _SM90_HIDDEN
    )
    img_fc_in_wb = _unwrap_plain_bf16_linear(
        block.img_mlp.fc_in, _SM90_HIDDEN, _SM90_MLP_HIDDEN
    )
    img_fc_out_wb = _unwrap_plain_bf16_linear(
        block.img_mlp.fc_out, _SM90_MLP_HIDDEN, _SM90_HIDDEN
    )
    txt_qkv_wb = _unwrap_plain_bf16_linear(
        block.txt_attn_qkv, _SM90_HIDDEN, 3 * _SM90_HIDDEN
    )
    img_qw = _check_rmsnorm_bf16(block.img_attn_q_norm, _SM90_HEAD_DIM)
    img_kw = _check_rmsnorm_bf16(block.img_attn_k_norm, _SM90_HEAD_DIM)
    txt_qw = _check_rmsnorm_bf16(block.txt_attn_q_norm, _SM90_HEAD_DIM)
    txt_kw = _check_rmsnorm_bf16(block.txt_attn_k_norm, _SM90_HEAD_DIM)
    if (
        img_mod_wb is None
        or txt_mod_wb is None
        or img_qkv_wb is None
        or img_proj_wb is None
        or img_fc_in_wb is None
        or img_fc_out_wb is None
        or txt_qkv_wb is None
        or img_qw is None
        or img_kw is None
        or txt_qw is None
        or txt_kw is None
    ):
        return None
    if img_qw[1] != img_kw[1] or img_qw[1] != txt_qw[1] or img_qw[1] != txt_kw[1]:
        return None
    ln_eps = float(getattr(block.img_attn_norm, "eps", 1e-6))
    return {
        "block": block,
        "img_mod_wb": img_mod_wb,
        "txt_mod_wb": txt_mod_wb,
        "img_qkv_wb": img_qkv_wb,
        "img_proj_wb": img_proj_wb,
        "img_fc_in_wb": img_fc_in_wb,
        "img_fc_out_wb": img_fc_out_wb,
        "txt_qkv_wb": txt_qkv_wb,
        "img_q_w": img_qw[0],
        "img_k_w": img_kw[0],
        "txt_q_w": txt_qw[0],
        "txt_k_w": txt_kw[0],
        "qk_eps": img_qw[1],
        "ln_eps": ln_eps,
    }


def try_run_hunyuan_sm90_double_blocks(
    blocks: nn.ModuleList,
    img: torch.Tensor,
    txt: torch.Tensor,
    vec: torch.Tensor,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
    *,
    txt_is_sharded: bool = False,
    seq_lens: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run all HunyuanVideo double-stream blocks with Hopper SM90 fused ops."""
    if (
        torch.compiler.is_compiling()
        or len(blocks) == 0
        or txt_is_sharded
        or seq_lens is not None
        or get_sp_world_size() != 1
        or get_tp_world_size() != 1
    ):
        return None
    if (
        img.ndim != 3
        or txt.ndim != 3
        or vec.ndim != 2
        or img.dtype != torch.bfloat16
        or txt.dtype != torch.bfloat16
        or vec.dtype != torch.bfloat16
        or not _is_sm90_cuda(img.device)
        or not img.is_contiguous()
        or not txt.is_contiguous()
    ):
        return None
    b, l_img, d = img.shape
    b_t, l_txt, d_t = txt.shape
    if (
        b < 1
        or b_t != b
        or d != _SM90_HIDDEN
        or d_t != _SM90_HIDDEN
        or l_img < _SM90_MIN_MLP_M
        or l_txt <= 0
        or vec.shape != (b, _SM90_HIDDEN)
    ):
        return None
    cs = _validate_freqs_cis(freqs_cis, l_img, img.device)
    if cs is None:
        return None
    cos, sin = cs

    ops = _get_jit_ops()
    fa3 = _get_fa3()
    quack_pair = _get_quack()
    if ops is None or fa3 is None or quack_pair is None:
        return None
    qgi, gemm_config_cls = quack_pair
    gelu_key = ("gelu", _SM90_HIDDEN, _SM90_MLP_HIDDEN, True)
    if torch.cuda.is_current_stream_capturing() and gelu_key not in _WARMED_KEYS:
        return None

    extracted: list[dict[str, Any]] = []
    for block in blocks:
        info = _extract_double_block_params(block)
        if info is None:
            return None
        extracted.append(info)

    cfg = _sm90_cfg_128x192_c21(gemm_config_cls)
    l_tot = l_img + l_txt
    m_img = b * l_img
    m_txt = b * l_txt
    device = img.device
    dtype = img.dtype

    # Allocate compact workspace once and reuse across all 20 double blocks.
    img_cur = img.clone()
    txt_cur = txt
    img_norm_buf = torch.empty((b, l_img, d), device=device, dtype=dtype)
    img_qkv_buf = torch.empty((b, l_img, 3 * d), device=device, dtype=dtype)
    txt_qkv_buf = torch.empty((b, l_txt, 3 * d), device=device, dtype=dtype)
    img_proj_buf = torch.empty((b, l_img, d), device=device, dtype=dtype)
    img_mlp_buf = torch.empty((m_img, _SM90_MLP_HIDDEN), device=device, dtype=dtype)
    joint_q = torch.empty(
        (b, l_tot, _SM90_NUM_HEADS, _SM90_HEAD_DIM), device=device, dtype=dtype
    )
    joint_k = torch.empty_like(joint_q)
    joint_v = torch.empty_like(joint_q)
    joint_attn_out = torch.empty_like(joint_q)

    img_norm_2d = img_norm_buf.view(m_img, d)
    img_qkv_2d = img_qkv_buf.view(m_img, 3 * d)
    txt_qkv_2d = txt_qkv_buf.view(m_txt, 3 * d)
    img_proj_2d = img_proj_buf.view(m_img, d)

    silu_vec = F.silu(vec)
    n_blocks = len(extracted)

    # Pre-modulate and normalize input for double block 0.
    w_im0, b_im0 = extracted[0]["img_mod_wb"]
    img_mod_cur = torch.addmm(b_im0, silu_vec, w_im0.t())
    (
        img_attn_shift,
        img_attn_scale,
        img_attn_gate,
        img_mlp_shift,
        img_mlp_scale,
        img_mlp_gate,
    ) = img_mod_cur.chunk(6, dim=-1)
    ops.layernorm_mod(
        img_cur,
        img_attn_shift.contiguous(),
        img_attn_scale.contiguous(),
        img_norm_buf,
        extracted[0]["ln_eps"],
    )

    for i, info in enumerate(extracted):
        blk = info["block"]
        w_tm, b_tm = info["txt_mod_wb"]
        txt_mod = torch.addmm(b_tm, silu_vec, w_tm.t())
        (
            txt_attn_shift,
            txt_attn_scale,
            txt_attn_gate,
            txt_mlp_shift,
            txt_mlp_scale,
            txt_mlp_gate,
        ) = txt_mod.chunk(6, dim=-1)

        # Image & text QKV projections into reused buffers.
        w_iqkv, b_iqkv = info["img_qkv_wb"]
        torch.addmm(b_iqkv, img_norm_2d, w_iqkv.t(), out=img_qkv_2d)

        txt_norm = blk.txt_attn_norm(txt_cur, txt_attn_shift, txt_attn_scale)
        w_tqkv, b_tqkv = info["txt_qkv_wb"]
        torch.addmm(b_tqkv, txt_norm.reshape(m_txt, d), w_tqkv.t(), out=txt_qkv_2d)

        # Single-launch QK-Norm + image non-NeoX RoPE + V-copy -> joint_q/k/v.
        ops.qkv_qknorm_rope_double(
            img_qkv_buf,
            txt_qkv_buf,
            info["img_q_w"],
            info["img_k_w"],
            info["txt_q_w"],
            info["txt_k_w"],
            cos,
            sin,
            joint_q,
            joint_k,
            joint_v,
            info["qk_eps"],
        )

        # Hopper FA3 directly into reused joint_attn_out.
        fa3.flash_attn_with_kvcache(
            joint_q,
            joint_k,
            joint_v,
            out=joint_attn_out,
            ver=3,
        )

        # Image attention output projection -> fused residual + MLP LayerNorm.
        w_iproj, b_iproj = info["img_proj_wb"]
        torch.addmm(
            b_iproj,
            joint_attn_out[:, :l_img].reshape(m_img, d),
            w_iproj.t(),
            out=img_proj_2d,
        )
        ops.add_gate_layernorm_mod(
            img_cur,
            img_proj_buf,
            img_attn_gate.contiguous(),
            img_mlp_shift.contiguous(),
            img_mlp_scale.contiguous(),
            img_norm_buf,
            1,
            info["ln_eps"],
        )

        # Image MLP: Hopper persistent WGMMA fc_in+GELU(tanh) -> zero-alloc fc_out.
        w_in, b_in = info["img_fc_in_wb"]
        qgi.gemm_act(
            img_norm_2d,
            w_in.t(),
            bias=b_in,
            activation="gelu_tanh_approx",
            postact_out=img_mlp_buf,
            store_preact=False,
            tuned=False,
            config=cfg,
        )
        _WARMED_KEYS.add(gelu_key)
        w_out, b_out = info["img_fc_out_wb"]
        torch.addmm(b_out, img_mlp_buf, w_out.t(), out=img_proj_2d)

        # Cross-block fusion: image MLP residual + next block attention LayerNorm.
        if i + 1 < n_blocks:
            next_info = extracted[i + 1]
            w_im_next, b_im_next = next_info["img_mod_wb"]
            img_mod_next = torch.addmm(b_im_next, silu_vec, w_im_next.t())
            (
                next_attn_shift,
                next_attn_scale,
                next_attn_gate,
                next_mlp_shift,
                next_mlp_scale,
                next_mlp_gate,
            ) = img_mod_next.chunk(6, dim=-1)
            ops.add_gate_layernorm_mod(
                img_cur,
                img_proj_buf,
                img_mlp_gate.contiguous(),
                next_attn_shift.contiguous(),
                next_attn_scale.contiguous(),
                img_norm_buf,
                1,
                next_info["ln_eps"],
            )
            img_attn_shift = next_attn_shift
            img_attn_scale = next_attn_scale
            img_attn_gate = next_attn_gate
            img_mlp_shift = next_mlp_shift
            img_mlp_scale = next_mlp_scale
            img_mlp_gate = next_mlp_gate
        else:
            ops.add_gate_layernorm_mod(
                img_cur,
                img_proj_buf,
                img_mlp_gate.contiguous(),
                img_mlp_gate.contiguous(),
                img_mlp_gate.contiguous(),
                img_norm_buf,
                0,
                info["ln_eps"],
            )

        # Text stream out (small L_txt).
        txt_cur = blk._stream_out(
            txt_cur,
            joint_attn_out[:, l_img:],
            txt_attn_gate,
            txt_mlp_shift,
            txt_mlp_scale,
            txt_mlp_gate,
            blk.txt_attn_proj,
            blk.txt_attn_residual_mlp_norm,
            blk.txt_mlp,
            blk.txt_mlp_residual,
        )

    return img_cur, txt_cur


def _extract_single_block_params(block: Any) -> dict[str, Any] | None:
    if _has_hooks(block):
        return None
    if (
        getattr(block, "hidden_size", None) != _SM90_HIDDEN
        or getattr(block, "num_attention_heads", None) != _SM90_NUM_HEADS
        or getattr(block, "local_num_attention_heads", None) != _SM90_NUM_HEADS
        or getattr(block, "local_mlp_hidden_dim", None) != _SM90_MLP_HIDDEN
    ):
        return None
    if not _is_fa_backend(block.attn) or _has_hooks(block.attn):
        return None
    if (
        _has_hooks(block.modulation)
        or _has_hooks(block.input_norm_scale_shift)
        or _has_hooks(block.output_residual)
        or _has_hooks(block.mlp_act)
    ):
        return None
    if (
        getattr(block.modulation, "act", None) is None
        or type(block.modulation.act).__name__.lower() != "silu"
    ):
        return None

    mod_wb = _unwrap_plain_bf16_linear(
        block.modulation.linear, _SM90_HIDDEN, 3 * _SM90_HIDDEN
    )
    l1_wb = _unwrap_plain_bf16_linear(
        block.linear1, _SM90_HIDDEN, 3 * _SM90_HIDDEN + _SM90_MLP_HIDDEN
    )
    l2_wb = _unwrap_plain_bf16_linear(
        block.linear2, _SM90_HIDDEN + _SM90_MLP_HIDDEN, _SM90_HIDDEN
    )
    qw = _check_rmsnorm_bf16(block.q_norm, _SM90_HEAD_DIM)
    kw = _check_rmsnorm_bf16(block.k_norm, _SM90_HEAD_DIM)
    if (
        mod_wb is None
        or l1_wb is None
        or l2_wb is None
        or qw is None
        or kw is None
        or qw[1] != kw[1]
    ):
        return None
    w1, b1 = l1_wb
    qkv_dim = 3 * _SM90_HIDDEN
    ln_eps = float(getattr(block.input_norm_scale_shift, "eps", 1e-6))
    return {
        "mod_wb": mod_wb,
        # Zero-copy weight slices of linear1 -> 0 MiB extra weight VRAM!
        "w_qkv": w1[:qkv_dim],
        "b_qkv": b1[:qkv_dim],
        "w_mlp": w1[qkv_dim:],
        "b_mlp": b1[qkv_dim:],
        "l2_wb": l2_wb,
        "q_w": qw[0],
        "k_w": kw[0],
        "qk_eps": qw[1],
        "ln_eps": ln_eps,
    }


def try_run_hunyuan_sm90_single_blocks(
    blocks: nn.ModuleList,
    x: torch.Tensor,
    vec: torch.Tensor,
    txt_len: int,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
    *,
    txt_is_sharded: bool = False,
    seq_lens: list[int] | None = None,
) -> torch.Tensor | None:
    """Run all HunyuanVideo single-stream blocks with zero-copy split WGMMA + direct-cat."""
    if (
        torch.compiler.is_compiling()
        or len(blocks) == 0
        or txt_is_sharded
        or seq_lens is not None
        or get_sp_world_size() != 1
        or get_tp_world_size() != 1
    ):
        return None
    if (
        x.ndim != 3
        or vec.ndim != 2
        or x.dtype != torch.bfloat16
        or vec.dtype != torch.bfloat16
        or not _is_sm90_cuda(x.device)
        or not x.is_contiguous()
    ):
        return None
    b, l_tot, d = x.shape
    l_img = l_tot - txt_len
    if (
        b < 1
        or d != _SM90_HIDDEN
        or txt_len <= 0
        or l_img < _SM90_MIN_MLP_M
        or vec.shape != (b, _SM90_HIDDEN)
    ):
        return None
    cs = _validate_freqs_cis(freqs_cis, l_img, x.device)
    if cs is None:
        return None
    cos, sin = cs

    ops = _get_jit_ops()
    fa3 = _get_fa3()
    quack_pair = _get_quack()
    if ops is None or fa3 is None or quack_pair is None:
        return None
    qgi, gemm_config_cls = quack_pair
    qkv_key = ("linear", _SM90_HIDDEN, 3 * _SM90_HIDDEN)
    gelu_key = ("gelu", _SM90_HIDDEN, _SM90_MLP_HIDDEN, True)
    if torch.cuda.is_current_stream_capturing() and (
        qkv_key not in _WARMED_KEYS or gelu_key not in _WARMED_KEYS
    ):
        return None

    extracted: list[dict[str, Any]] = []
    for block in blocks:
        info = _extract_single_block_params(block)
        if info is None:
            return None
        extracted.append(info)

    cfg = _sm90_cfg_128x192_c21(gemm_config_cls)
    m_tot = b * l_tot
    device = x.device
    dtype = x.dtype

    # Allocate compact workspace once across all 40 single-stream blocks.
    x_cur = x.clone()
    x_mod = torch.empty((b, l_tot, d), device=device, dtype=dtype)
    qkv_buf = torch.empty((b, l_tot, 3 * d), device=device, dtype=dtype)
    joint_q = torch.empty(
        (b, l_tot, _SM90_NUM_HEADS, _SM90_HEAD_DIM), device=device, dtype=dtype
    )
    joint_k = torch.empty_like(joint_q)
    joint_v = torch.empty_like(joint_q)
    # Single concat buffer: [:, :, :3072] written directly by FA3,
    # [:, :, 3072:] written directly by quack Linear+GELU -> ZERO torch.cat!
    concat_buf = torch.empty(
        (b, l_tot, d + _SM90_MLP_HIDDEN), device=device, dtype=dtype
    )
    proj_buf = torch.empty((b, l_tot, d), device=device, dtype=dtype)

    x_mod_2d = x_mod.view(m_tot, d)
    qkv_2d = qkv_buf.view(m_tot, 3 * d)
    attn_out_view = concat_buf[:, :, :d].view(b, l_tot, _SM90_NUM_HEADS, _SM90_HEAD_DIM)
    concat_2d = concat_buf.view(m_tot, d + _SM90_MLP_HIDDEN)
    mlp_out_2d = concat_2d[:, d:]
    proj_2d = proj_buf.view(m_tot, d)

    silu_vec = F.silu(vec)
    n_blocks = len(extracted)

    # Pre-modulate and normalize input for single block 0.
    w_m0, b_m0 = extracted[0]["mod_wb"]
    mod_cur = torch.addmm(b_m0, silu_vec, w_m0.t())
    shift_cur, scale_cur, gate_cur = mod_cur.chunk(3, dim=-1)
    ops.layernorm_mod(
        x_cur,
        shift_cur.contiguous(),
        scale_cur.contiguous(),
        x_mod,
        extracted[0]["ln_eps"],
    )

    for i, info in enumerate(extracted):
        # 1. QKV GEMM (zero-copy linear1[:9216], bit-exact quack WGMMA).
        qgi.gemm_act(
            x_mod_2d,
            info["w_qkv"].t(),
            bias=info["b_qkv"],
            activation=None,
            preact_out=qkv_2d,
            store_preact=True,
            tuned=False,
            config=cfg,
        )
        _WARMED_KEYS.add(qkv_key)

        # 2. Single-launch QK-Norm + image non-NeoX RoPE + V-copy.
        ops.qkv_qknorm_rope_single(
            qkv_buf,
            info["q_w"],
            info["k_w"],
            cos,
            sin,
            joint_q,
            joint_k,
            joint_v,
            l_img,
            info["qk_eps"],
        )

        # 3. Hopper FA3 strided direct write into concat_buf[:, :, :3072].
        fa3.flash_attn_with_kvcache(
            joint_q,
            joint_k,
            joint_v,
            out=attn_out_view,
            ver=3,
        )

        # 4. Hopper WGMMA Linear+GELU(tanh) strided direct write into concat_buf[:, :, 3072:].
        qgi.gemm_act(
            x_mod_2d,
            info["w_mlp"].t(),
            bias=info["b_mlp"],
            activation="gelu_tanh_approx",
            postact_out=mlp_out_2d,
            store_preact=False,
            tuned=False,
            config=cfg,
        )
        _WARMED_KEYS.add(gelu_key)

        # 5. linear2 zero-alloc cuBLAS addmm.
        w2, b2 = info["l2_wb"]
        torch.addmm(b2, concat_2d, w2.t(), out=proj_2d)

        # 6. Cross-block gated residual + next block LayerNorm+Modulate.
        if i + 1 < n_blocks:
            next_info = extracted[i + 1]
            w_m_next, b_m_next = next_info["mod_wb"]
            mod_next = torch.addmm(b_m_next, silu_vec, w_m_next.t())
            shift_next, scale_next, gate_next = mod_next.chunk(3, dim=-1)
            ops.add_gate_layernorm_mod(
                x_cur,
                proj_buf,
                gate_cur.contiguous(),
                shift_next.contiguous(),
                scale_next.contiguous(),
                x_mod,
                1,
                next_info["ln_eps"],
            )
            gate_cur = gate_next
        else:
            ops.add_gate_layernorm_mod(
                x_cur,
                proj_buf,
                gate_cur.contiguous(),
                gate_cur.contiguous(),
                gate_cur.contiguous(),
                x_mod,
                0,
                info["ln_eps"],
            )

    return x_cur
