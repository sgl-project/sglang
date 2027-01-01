# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) fused CUDA + CuTe-DSL WGMMA fast paths for Flux1 BF16 DiT.

Strictly gated on NVIDIA Hopper (compute capability (9, 0)), BF16 weights,
single-rank SP/TP, FlashAttention backend, no quantization/LoRA/forward hooks,
and quality-gated fusion enabled (leaving quality="exact" bit-exact).

Components (all zero extra weight VRAM):
1. flux1_sm90_ops.cuh: 2x uint4 Hopper cross-block LayerNorm+Modulate
   (layernorm_mod_d3072, add_gate_layernorm_mod_d3072,
   add_gate_inplace_d3072) and single-launch half-warp uint4 in-place
   QK-Norm + RoPE (qknorm_rope_double_inplace, qknorm_rope_single_inplace).
2. 19-block double-stream orchestrator: zero-copy Q/K/V addmm straight into
   joint [txt, img] FA3 buffers (eliminating 57 torch.cat copies),
   single-launch QK-Norm+RoPE, direct sgl_fa3 out=, Hopper persistent
   WGMMA quack.gemm_act (128x192) for image MLP, and cross-block fused
   residual + LayerNorm + Modulate.
3. 38-block single-stream orchestrator: zero-copy double-slice direct-cat
   writing sgl_fa3 directly into concat_buf[:, :, :3072] and quack
   persistent WGMMA proj_mlp+GELU(tanh) directly into
   concat_buf[:, :, 3072:] (eliminating all 38 torch.cat and 37
   join_seqs/split_seqs copies), zero-alloc proj_out addmm,
   and cross-block fused residual + LayerNorm + Modulate.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.multimodal_gen.runtime.distributed import (
    get_sp_world_size,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

FLUX1_SM90_FUSED = QualityGatedFusion(
    name="flux1-sm90-fused",
    marker_attr="_flux1_sm90_fused_site",
    enabled_attr="_flux1_sm90_fused_enabled",
)

_SM90_HIDDEN = 3072
_SM90_NUM_HEADS = 24
_SM90_HEAD_DIM = 128
_SM90_MLP_HIDDEN = 12288
_SM90_MIN_QUACK_M = 2048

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

        _FA3_MOD = sgl_fa3 if hasattr(sgl_fa3, "flash_attn_varlen_func") else None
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
            "flux1_sm90_ops",
            cuda_files=["diffusion/flux1_sm90_ops.cuh"],
            cuda_wrappers=[
                (
                    "layernorm_mod_d3072",
                    "sglang::flux1_sm90::launch_layernorm_mod_d3072",
                ),
                (
                    "add_gate_layernorm_mod_d3072",
                    "sglang::flux1_sm90::launch_add_gate_layernorm_mod_d3072",
                ),
                (
                    "add_gate_inplace_d3072",
                    "sglang::flux1_sm90::launch_add_gate_inplace_d3072",
                ),
                (
                    "qknorm_rope_double_inplace",
                    "sglang::flux1_sm90::launch_qknorm_rope_double_inplace",
                ),
                (
                    "qknorm_rope_single_inplace",
                    "sglang::flux1_sm90::launch_qknorm_rope_single_inplace",
                ),
            ],
        )
    except Exception:
        _JIT_MOD = None
    return _JIT_MOD


def _has_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
    )


def _is_plain_bf16_linear(
    mod: Any,
    in_features: int,
    out_features: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if mod is None or _has_hooks(mod):
        return None
    if getattr(mod, "quant_config", None) is not None:
        return None
    quant_method = getattr(mod, "quant_method", None)
    if quant_method is not None:
        from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

        if not isinstance(quant_method, UnquantizedLinearMethod):
            return None
    if getattr(mod, "skip_bias_add", False):
        return None
    if hasattr(mod, "lora_A") or hasattr(mod, "lora_B") or hasattr(mod, "base_layer"):
        return None
    w = getattr(mod, "weight", None)
    b = getattr(mod, "bias", None)
    if (
        not isinstance(w, torch.Tensor)
        or not isinstance(b, torch.Tensor)
        or w.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or w.device != device
        or b.device != device
        or not w.is_contiguous()
        or not b.is_contiguous()
        or w.shape != (out_features, in_features)
        or b.shape != (out_features,)
    ):
        return None
    return w, b


def _is_plain_bf16_rmsnorm(
    mod: Any,
    dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, float] | None:
    if mod is None or _has_hooks(mod):
        return None
    if getattr(mod, "variance_size_override", None) is not None:
        return None
    w = getattr(mod, "weight", None)
    eps = getattr(mod, "variance_epsilon", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.dtype != torch.bfloat16
        or w.device != device
        or not w.is_contiguous()
        or w.shape != (dim,)
        or eps is None
    ):
        return None
    return w, float(eps)


def _is_plain_layernorm(mod: Any, dim: int) -> float | None:
    if mod is None or _has_hooks(mod):
        return None
    if (
        not isinstance(mod, nn.LayerNorm)
        or mod.elementwise_affine
        or tuple(mod.normalized_shape) != (dim,)
    ):
        return None
    return float(mod.eps)


def _is_fa_backend(usp_attn: Any) -> bool:
    if usp_attn is None or _has_hooks(usp_attn):
        return False
    if getattr(usp_attn, "get_rotation_buffer", None) is not None:
        return False
    if getattr(usp_attn, "quant_config", None) is not None:
        return False
    scale = getattr(usp_attn, "softmax_scale", None)
    if scale is not None and abs(float(scale) - (_SM90_HEAD_DIM**-0.5)) > 1e-6:
        return False
    if getattr(usp_attn, "causal", False):
        return False
    if getattr(usp_attn, "dropout_rate", 0) != 0:
        return False
    return getattr(usp_attn, "backend", None) == AttentionBackendEnum.FA


def _quack_gelu_config(GemmConfig: Any, m: int) -> Any:
    cluster_m, cluster_n = (2, 1) if m <= 8192 else (1, 2)
    return GemmConfig(
        tile_m=128,
        tile_n=192,
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        pingpong=True,
        device_capacity=9,
    )


def _extract_double_block(block: Any, device: torch.device) -> dict[str, Any] | None:
    if type(block).__name__ != "FluxTransformerBlock" or _has_hooks(block):
        return None
    if getattr(block, "use_nunchaku_structure", False):
        return None
    if getattr(block, "tp_size", 1) != 1:
        return None

    norm1 = getattr(block, "norm1", None)
    norm1_ctx = getattr(block, "norm1_context", None)
    if norm1 is None or norm1_ctx is None or _has_hooks(norm1) or _has_hooks(norm1_ctx):
        return None
    im_wb = _is_plain_bf16_linear(
        getattr(norm1, "linear", None), _SM90_HIDDEN, 6 * _SM90_HIDDEN, device
    )
    tm_wb = _is_plain_bf16_linear(
        getattr(norm1_ctx, "linear", None), _SM90_HIDDEN, 6 * _SM90_HIDDEN, device
    )
    ln1_eps = _is_plain_layernorm(getattr(norm1, "norm", None), _SM90_HIDDEN)
    ln1c_eps = _is_plain_layernorm(getattr(norm1_ctx, "norm", None), _SM90_HIDDEN)
    ln2_eps = _is_plain_layernorm(getattr(block, "norm2", None), _SM90_HIDDEN)
    ln2c_eps = _is_plain_layernorm(getattr(block, "norm2_context", None), _SM90_HIDDEN)
    if (
        im_wb is None
        or tm_wb is None
        or ln1_eps is None
        or ln1c_eps is None
        or ln2_eps is None
        or ln2c_eps is None
    ):
        return None

    attn = getattr(block, "attn", None)
    if attn is None or _has_hooks(attn):
        return None
    if (
        getattr(attn, "heads", None) != _SM90_NUM_HEADS
        or getattr(attn, "head_dim", None) != _SM90_HEAD_DIM
        or getattr(attn, "use_fused_qkv", True)
        or getattr(attn, "use_fused_added_qkv", True)
        or getattr(attn, "use_offline_qk_rotation", False)
        or getattr(attn, "pre_only", True)
        or getattr(attn, "added_kv_proj_dim", None) != _SM90_HIDDEN
    ):
        return None
    if not _is_fa_backend(getattr(attn, "attn", None)):
        return None

    iq_wb = _is_plain_bf16_linear(
        getattr(attn, "to_q", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    ik_wb = _is_plain_bf16_linear(
        getattr(attn, "to_k", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    iv_wb = _is_plain_bf16_linear(
        getattr(attn, "to_v", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    tq_wb = _is_plain_bf16_linear(
        getattr(attn, "add_q_proj", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    tk_wb = _is_plain_bf16_linear(
        getattr(attn, "add_k_proj", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    tv_wb = _is_plain_bf16_linear(
        getattr(attn, "add_v_proj", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    to_out = getattr(attn, "to_out", None)
    if not isinstance(to_out, nn.ModuleList) or len(to_out) == 0 or len(to_out) > 2:
        return None
    if len(to_out) == 2:
        drop = to_out[1]
        if not isinstance(drop, nn.Dropout) or drop.p != 0.0 or _has_hooks(drop):
            return None
    iout_wb = _is_plain_bf16_linear(to_out[0], _SM90_HIDDEN, _SM90_HIDDEN, device)
    tout_wb = _is_plain_bf16_linear(
        getattr(attn, "to_add_out", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )

    niq = _is_plain_bf16_rmsnorm(getattr(attn, "norm_q", None), _SM90_HEAD_DIM, device)
    nik = _is_plain_bf16_rmsnorm(getattr(attn, "norm_k", None), _SM90_HEAD_DIM, device)
    ntq = _is_plain_bf16_rmsnorm(
        getattr(attn, "norm_added_q", None), _SM90_HEAD_DIM, device
    )
    ntk = _is_plain_bf16_rmsnorm(
        getattr(attn, "norm_added_k", None), _SM90_HEAD_DIM, device
    )
    if (
        iq_wb is None
        or ik_wb is None
        or iv_wb is None
        or tq_wb is None
        or tk_wb is None
        or tv_wb is None
        or iout_wb is None
        or tout_wb is None
        or niq is None
        or nik is None
        or ntq is None
        or ntk is None
    ):
        return None
    if not (niq[1] == nik[1] == ntq[1] == ntk[1]):
        return None

    ff = getattr(block, "ff", None)
    ffc = getattr(block, "ff_context", None)
    if (
        ff is None
        or ffc is None
        or _has_hooks(ff)
        or _has_hooks(ffc)
        or not isinstance(getattr(ff, "net", None), nn.ModuleList)
        or not isinstance(getattr(ffc, "net", None), nn.ModuleList)
        or len(ff.net) != 3
        or len(ffc.net) != 3
    ):
        return None
    if (
        _has_hooks(ff.net[0])
        or _has_hooks(ffc.net[0])
        or not isinstance(ff.net[1], nn.Dropout)
        or ff.net[1].p != 0.0
        or _has_hooks(ff.net[1])
        or not isinstance(ffc.net[1], nn.Dropout)
        or ffc.net[1].p != 0.0
        or _has_hooks(ffc.net[1])
    ):
        return None
    if (
        type(ff.net[0]).__name__ != "FluxFusedGELUProj"
        or type(ffc.net[0]).__name__ != "FluxFusedGELUProj"
    ):
        return None
    iff1_wb = _is_plain_bf16_linear(
        getattr(ff.net[0], "proj", None), _SM90_HIDDEN, _SM90_MLP_HIDDEN, device
    )
    iff2_wb = _is_plain_bf16_linear(ff.net[2], _SM90_MLP_HIDDEN, _SM90_HIDDEN, device)
    tff1_wb = _is_plain_bf16_linear(
        getattr(ffc.net[0], "proj", None), _SM90_HIDDEN, _SM90_MLP_HIDDEN, device
    )
    tff2_wb = _is_plain_bf16_linear(ffc.net[2], _SM90_MLP_HIDDEN, _SM90_HIDDEN, device)
    if iff1_wb is None or iff2_wb is None or tff1_wb is None or tff2_wb is None:
        return None

    return {
        "im_wb": im_wb,
        "tm_wb": tm_wb,
        "ln1_eps": ln1_eps,
        "ln1c_eps": ln1c_eps,
        "ln2_eps": ln2_eps,
        "ln2c_eps": ln2c_eps,
        "iq_wb": iq_wb,
        "ik_wb": ik_wb,
        "iv_wb": iv_wb,
        "tq_wb": tq_wb,
        "tk_wb": tk_wb,
        "tv_wb": tv_wb,
        "iout_wb": iout_wb,
        "tout_wb": tout_wb,
        "w_niq": niq[0],
        "w_nik": nik[0],
        "w_ntq": ntq[0],
        "w_ntk": ntk[0],
        "qk_eps": niq[1],
        "iff1_wb": iff1_wb,
        "iff2_wb": iff2_wb,
        "tff1_wb": tff1_wb,
        "tff2_wb": tff2_wb,
    }


def _extract_single_block(block: Any, device: torch.device) -> dict[str, Any] | None:
    if type(block).__name__ != "FluxSingleTransformerBlock" or _has_hooks(block):
        return None
    if getattr(block, "use_nunchaku_structure", False):
        return None
    if (
        getattr(block, "tp_size", 1) != 1
        or getattr(block, "mlp_hidden_dim", None) != _SM90_MLP_HIDDEN
    ):
        return None

    norm = getattr(block, "norm", None)
    if norm is None or _has_hooks(norm):
        return None
    mod_wb = _is_plain_bf16_linear(
        getattr(norm, "linear", None), _SM90_HIDDEN, 3 * _SM90_HIDDEN, device
    )
    ln_eps = _is_plain_layernorm(getattr(norm, "norm", None), _SM90_HIDDEN)
    if mod_wb is None or ln_eps is None:
        return None

    attn = getattr(block, "attn", None)
    if attn is None or _has_hooks(attn):
        return None
    if (
        getattr(attn, "heads", None) != _SM90_NUM_HEADS
        or getattr(attn, "head_dim", None) != _SM90_HEAD_DIM
        or getattr(attn, "use_fused_qkv", True)
        or getattr(attn, "use_offline_qk_rotation", False)
        or not getattr(attn, "pre_only", False)
        or getattr(attn, "added_kv_proj_dim", None) is not None
    ):
        return None
    if not _is_fa_backend(getattr(attn, "attn", None)):
        return None

    q_wb = _is_plain_bf16_linear(
        getattr(attn, "to_q", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    k_wb = _is_plain_bf16_linear(
        getattr(attn, "to_k", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    v_wb = _is_plain_bf16_linear(
        getattr(attn, "to_v", None), _SM90_HIDDEN, _SM90_HIDDEN, device
    )
    nq = _is_plain_bf16_rmsnorm(getattr(attn, "norm_q", None), _SM90_HEAD_DIM, device)
    nk = _is_plain_bf16_rmsnorm(getattr(attn, "norm_k", None), _SM90_HEAD_DIM, device)
    mlp_wb = _is_plain_bf16_linear(
        getattr(block, "proj_mlp", None), _SM90_HIDDEN, _SM90_MLP_HIDDEN, device
    )
    out_wb = _is_plain_bf16_linear(
        getattr(block, "proj_out", None),
        _SM90_HIDDEN + _SM90_MLP_HIDDEN,
        _SM90_HIDDEN,
        device,
    )
    if (
        q_wb is None
        or k_wb is None
        or v_wb is None
        or nq is None
        or nk is None
        or mlp_wb is None
        or out_wb is None
        or nq[1] != nk[1]
    ):
        return None

    return {
        "mod_wb": mod_wb,
        "ln_eps": ln_eps,
        "q_wb": q_wb,
        "k_wb": k_wb,
        "v_wb": v_wb,
        "w_nq": nq[0],
        "w_nk": nk[0],
        "qk_eps": nq[1],
        "mlp_wb": mlp_wb,
        "out_wb": out_wb,
    }


def try_run_flux1_sm90_blocks(
    transformer: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    freqs_cis: Any,
    singles_freqs_cis: Any,
    joint_attention_kwargs: dict[str, Any] | None,
    controlnet_block_samples: Any,
    controlnet_single_block_samples: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run all double + single Flux1 DiT blocks on the Hopper SM90 fast path.

    Returns (encoder_hidden_states, hidden_states) or None if any
    guard is not met (falling back cleanly to the reference loops).
    """
    if not FLUX1_SM90_FUSED.is_enabled(transformer):
        return None
    if (
        controlnet_block_samples is not None
        or controlnet_single_block_samples is not None
        or (joint_attention_kwargs is not None and len(joint_attention_kwargs) > 0)
    ):
        return None
    if get_sp_world_size() != 1 or get_tp_world_size() != 1:
        return None

    device = hidden_states.device
    if not _is_sm90_cuda(device):
        return None
    if (
        hidden_states.ndim != 3
        or encoder_hidden_states.ndim != 3
        or temb.ndim != 2
        or hidden_states.shape[0] != 1
        or encoder_hidden_states.shape[0] != 1
        or temb.shape[0] != 1
        or hidden_states.shape[2] != _SM90_HIDDEN
        or encoder_hidden_states.shape[2] != _SM90_HIDDEN
        or temb.shape[1] != _SM90_HIDDEN
        or hidden_states.dtype != torch.bfloat16
        or encoder_hidden_states.dtype != torch.bfloat16
        or temb.dtype != torch.bfloat16
        or encoder_hidden_states.device != device
        or temb.device != device
    ):
        return None

    s_txt = encoder_hidden_states.shape[1]
    s_img = hidden_states.shape[1]
    s_tot = s_txt + s_img
    if s_txt <= 0 or s_img <= 0:
        return None
    if (
        singles_freqs_cis is not freqs_cis
        or not isinstance(freqs_cis, torch.Tensor)
        or freqs_cis.dtype != torch.float32
        or freqs_cis.ndim != 2
        or freqs_cis.shape[0] < s_tot
        or freqs_cis.shape[1] != _SM90_HEAD_DIM
        or freqs_cis.device != device
    ):
        return None

    double_blocks = transformer.transformer_blocks
    single_blocks = transformer.single_transformer_blocks
    n_double = len(double_blocks)
    n_single = len(single_blocks)
    if n_double == 0 or n_single == 0:
        return None

    ops = _get_jit_ops()
    fa3 = _get_fa3()
    quack = _get_quack()
    if ops is None or fa3 is None or quack is None:
        return None
    qgi, GemmConfig = quack

    use_quack_img = s_img >= _SM90_MIN_QUACK_M
    use_quack_single = s_tot >= _SM90_MIN_QUACK_M
    use_quack_qkv_img = s_img > 8192
    use_quack_qkv_single = s_tot > 8192
    cfg_img = _quack_gelu_config(GemmConfig, s_img) if use_quack_img else None
    cfg_single = _quack_gelu_config(GemmConfig, s_tot) if use_quack_single else None
    cfg_qkv = (
        GemmConfig(
            tile_m=128,
            tile_n=192,
            cluster_m=2,
            cluster_n=1,
            pingpong=True,
            device_capacity=9,
        )
        if (use_quack_qkv_img or use_quack_qkv_single)
        else None
    )
    key_img = ("img", cfg_img.cluster_m, cfg_img.cluster_n) if use_quack_img else None
    key_single = (
        ("single", cfg_single.cluster_m, cfg_single.cluster_n)
        if use_quack_single
        else None
    )
    key_qkv = ("qkv", 128, 192, 2, 1) if cfg_qkv is not None else None
    if torch.cuda.is_current_stream_capturing():
        if (
            (key_img is not None and key_img not in _WARMED_KEYS)
            or (key_single is not None and key_single not in _WARMED_KEYS)
            or (key_qkv is not None and key_qkv not in _WARMED_KEYS)
        ):
            return None

    extracted_double: list[dict[str, Any]] = []
    for blk in double_blocks:
        info = _extract_double_block(blk, device)
        if info is None:
            return None
        extracted_double.append(info)

    extracted_single: list[dict[str, Any]] = []
    for blk in single_blocks:
        info = _extract_single_block(blk, device)
        if info is None:
            return None
        extracted_single.append(info)

    d = _SM90_HIDDEN
    h = _SM90_NUM_HEADS
    hd = _SM90_HEAD_DIM
    mlp_dim = _SM90_MLP_HIDDEN

    cos_sin = freqs_cis[:s_tot].contiguous()
    temb_silu = F.silu(temb.contiguous())

    # Preallocate all reused scratch buffers once per forward.
    img_cur = hidden_states.reshape(s_img, d).contiguous().clone()
    txt_cur = encoder_hidden_states.reshape(s_txt, d).contiguous().clone()
    img_norm = torch.empty_like(img_cur)
    txt_norm = torch.empty_like(txt_cur)
    img_proj = torch.empty_like(img_cur)
    txt_proj = torch.empty_like(txt_cur)

    joint_q = torch.empty((1, s_tot, h, hd), dtype=torch.bfloat16, device=device)
    joint_k = torch.empty((1, s_tot, h, hd), dtype=torch.bfloat16, device=device)
    joint_v = torch.empty((1, s_tot, h, hd), dtype=torch.bfloat16, device=device)
    joint_attn_out = torch.empty((1, s_tot, h, hd), dtype=torch.bfloat16, device=device)
    joint_q_2d = joint_q.view(s_tot, d)
    joint_k_2d = joint_k.view(s_tot, d)
    joint_v_2d = joint_v.view(s_tot, d)
    joint_attn_2d = joint_attn_out.view(s_tot, d)

    # Single-stream concat buffer is also aliased (contiguous slice) as img_mlp_buf
    # during double blocks to avoid an extra [s_img, 12288] allocation.
    single_concat = torch.empty(
        (1, s_tot, d + mlp_dim), dtype=torch.bfloat16, device=device
    )
    single_concat_2d = single_concat.view(s_tot, d + mlp_dim)
    img_mlp_buf = single_concat.view(-1)[: s_img * mlp_dim].view(s_img, mlp_dim)

    img_mod_bufs = (
        torch.empty((1, 6 * d), dtype=torch.bfloat16, device=device),
        torch.empty((1, 6 * d), dtype=torch.bfloat16, device=device),
    )
    txt_mod_bufs = (
        torch.empty((1, 6 * d), dtype=torch.bfloat16, device=device),
        torch.empty((1, 6 * d), dtype=torch.bfloat16, device=device),
    )
    single_mod_bufs = (
        torch.empty((1, 3 * d), dtype=torch.bfloat16, device=device),
        torch.empty((1, 3 * d), dtype=torch.bfloat16, device=device),
    )

    # ------------------------------------------------------------------
    # 19 Double-Stream Blocks
    # ------------------------------------------------------------------
    info0 = extracted_double[0]
    w_im, b_im = info0["im_wb"]
    w_tm, b_tm = info0["tm_wb"]
    img_mod = torch.addmm(b_im, temb_silu, w_im.t(), out=img_mod_bufs[0])
    txt_mod = torch.addmm(b_tm, temb_silu, w_tm.t(), out=txt_mod_bufs[0])
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = img_mod.chunk(
        6, dim=1
    )
    (
        c_shift_msa,
        c_scale_msa,
        c_gate_msa,
        c_shift_mlp,
        c_scale_mlp,
        c_gate_mlp,
    ) = txt_mod.chunk(6, dim=1)
    ops.layernorm_mod_d3072(img_cur, shift_msa, scale_msa, img_norm, info0["ln1_eps"])
    ops.layernorm_mod_d3072(
        txt_cur, c_shift_msa, c_scale_msa, txt_norm, info0["ln1c_eps"]
    )

    for i in range(n_double):
        info = extracted_double[i]

        # Zero-copy Q/K/V directly into [txt, img] FA3 buffers.
        w_tq, b_tq = info["tq_wb"]
        w_iq, b_iq = info["iq_wb"]
        w_tk, b_tk = info["tk_wb"]
        w_ik, b_ik = info["ik_wb"]
        w_tv, b_tv = info["tv_wb"]
        w_iv, b_iv = info["iv_wb"]
        torch.addmm(b_tq, txt_norm, w_tq.t(), out=joint_q_2d[:s_txt])
        torch.addmm(b_tk, txt_norm, w_tk.t(), out=joint_k_2d[:s_txt])
        torch.addmm(b_tv, txt_norm, w_tv.t(), out=joint_v_2d[:s_txt])
        if use_quack_qkv_img:
            qgi.gemm_act(
                img_norm,
                w_iq.t(),
                bias=b_iq,
                activation=None,
                postact_out=joint_q_2d[s_txt:],
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
            qgi.gemm_act(
                img_norm,
                w_ik.t(),
                bias=b_ik,
                activation=None,
                postact_out=joint_k_2d[s_txt:],
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
            qgi.gemm_act(
                img_norm,
                w_iv.t(),
                bias=b_iv,
                activation=None,
                postact_out=joint_v_2d[s_txt:],
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
            _WARMED_KEYS.add(key_qkv)
        else:
            torch.addmm(b_iq, img_norm, w_iq.t(), out=joint_q_2d[s_txt:])
            torch.addmm(b_ik, img_norm, w_ik.t(), out=joint_k_2d[s_txt:])
            torch.addmm(b_iv, img_norm, w_iv.t(), out=joint_v_2d[s_txt:])

        # Single-launch in-place QK-Norm + RoPE (txt & img weights dispatched by tok < s_txt).
        ops.qknorm_rope_double_inplace(
            joint_q_2d,
            joint_k_2d,
            info["w_ntq"],
            info["w_ntk"],
            info["w_niq"],
            info["w_nik"],
            cos_sin,
            s_txt,
            info["qk_eps"],
        )

        # Direct Hopper FA3 into reused joint_attn_out.
        fa3.flash_attn_varlen_func(
            joint_q,
            joint_k,
            joint_v,
            None,
            None,
            max_seqlen_q=s_tot,
            max_seqlen_k=s_tot,
            out=joint_attn_out,
            ver=3,
        )

        # Image stream: to_out -> fused residual + LN2 + mod -> MLP.
        w_iout, b_iout = info["iout_wb"]
        if use_quack_qkv_img:
            qgi.gemm_act(
                joint_attn_2d[s_txt:],
                w_iout.t(),
                bias=b_iout,
                activation=None,
                postact_out=img_proj,
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
        else:
            torch.addmm(b_iout, joint_attn_2d[s_txt:], w_iout.t(), out=img_proj)
        ops.add_gate_layernorm_mod_d3072(
            img_cur,
            img_proj,
            gate_msa,
            shift_mlp,
            scale_mlp,
            img_norm,
            info["ln2_eps"],
        )
        w_iff1, b_iff1 = info["iff1_wb"]
        w_iff2, b_iff2 = info["iff2_wb"]
        if use_quack_img:
            qgi.gemm_act(
                img_norm,
                w_iff1.t(),
                bias=b_iff1,
                activation="gelu_tanh_approx",
                postact_out=img_mlp_buf,
                store_preact=False,
                tuned=False,
                config=cfg_img,
            )
            _WARMED_KEYS.add(key_img)
            torch.addmm(b_iff2, img_mlp_buf, w_iff2.t(), out=img_proj)
        else:
            img_mlp_tmp = torch._addmm_activation(
                b_iff1, img_norm, w_iff1.t(), use_gelu=True
            )
            torch.addmm(b_iff2, img_mlp_tmp, w_iff2.t(), out=img_proj)

        # Text stream: to_add_out -> fused residual + LN2 + mod -> MLP.
        w_tout, b_tout = info["tout_wb"]
        torch.addmm(b_tout, joint_attn_2d[:s_txt], w_tout.t(), out=txt_proj)
        ops.add_gate_layernorm_mod_d3072(
            txt_cur,
            txt_proj,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            txt_norm,
            info["ln2c_eps"],
        )
        w_tff1, b_tff1 = info["tff1_wb"]
        w_tff2, b_tff2 = info["tff2_wb"]
        txt_mlp_tmp = torch._addmm_activation(
            b_tff1, txt_norm, w_tff1.t(), use_gelu=True
        )
        torch.addmm(b_tff2, txt_mlp_tmp, w_tff2.t(), out=txt_proj)

        # Cross-block fusion: MLP residual + next block attention LayerNorm.
        if i + 1 < n_double:
            next_info = extracted_double[i + 1]
            w_im_n, b_im_n = next_info["im_wb"]
            w_tm_n, b_tm_n = next_info["tm_wb"]
            img_mod = torch.addmm(
                b_im_n, temb_silu, w_im_n.t(), out=img_mod_bufs[(i + 1) & 1]
            )
            txt_mod = torch.addmm(
                b_tm_n, temb_silu, w_tm_n.t(), out=txt_mod_bufs[(i + 1) & 1]
            )
            (
                next_shift_msa,
                next_scale_msa,
                next_gate_msa,
                next_shift_mlp,
                next_scale_mlp,
                next_gate_mlp,
            ) = img_mod.chunk(6, dim=1)
            (
                next_c_shift_msa,
                next_c_scale_msa,
                next_c_gate_msa,
                next_c_shift_mlp,
                next_c_scale_mlp,
                next_c_gate_mlp,
            ) = txt_mod.chunk(6, dim=1)
            ops.add_gate_layernorm_mod_d3072(
                img_cur,
                img_proj,
                gate_mlp,
                next_shift_msa,
                next_scale_msa,
                img_norm,
                next_info["ln1_eps"],
            )
            ops.add_gate_layernorm_mod_d3072(
                txt_cur,
                txt_proj,
                c_gate_mlp,
                next_c_shift_msa,
                next_c_scale_msa,
                txt_norm,
                next_info["ln1c_eps"],
            )
            gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                next_gate_msa,
                next_shift_mlp,
                next_scale_mlp,
                next_gate_mlp,
            )
            c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
                next_c_gate_msa,
                next_c_shift_mlp,
                next_c_scale_mlp,
                next_c_gate_mlp,
            )
        else:
            ops.add_gate_inplace_d3072(img_cur, img_proj, gate_mlp)
            ops.add_gate_inplace_d3072(txt_cur, txt_proj, c_gate_mlp)

    # ------------------------------------------------------------------
    # 38 Single-Stream Blocks (zero join/split_seqs, zero-copy direct-cat)
    # ------------------------------------------------------------------
    single_cur = torch.cat([txt_cur, img_cur], dim=0)
    single_norm = joint_attn_2d
    single_proj = joint_v_2d
    single_attn_view = single_concat[:, :, :d].view(1, s_tot, h, hd)
    single_mlp_view = single_concat_2d[:, d:]

    sinfo0 = extracted_single[0]
    w_sm, b_sm = sinfo0["mod_wb"]
    smod = torch.addmm(b_sm, temb_silu, w_sm.t(), out=single_mod_bufs[0])
    s_shift, s_scale, s_gate = smod.chunk(3, dim=1)
    ops.layernorm_mod_d3072(single_cur, s_shift, s_scale, single_norm, sinfo0["ln_eps"])

    for i in range(n_single):
        sinfo = extracted_single[i]
        w_sq, b_sq = sinfo["q_wb"]
        w_sk, b_sk = sinfo["k_wb"]
        w_sv, b_sv = sinfo["v_wb"]
        if use_quack_qkv_single:
            qgi.gemm_act(
                single_norm,
                w_sq.t(),
                bias=b_sq,
                activation=None,
                postact_out=joint_q_2d,
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
            qgi.gemm_act(
                single_norm,
                w_sk.t(),
                bias=b_sk,
                activation=None,
                postact_out=joint_k_2d,
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
            qgi.gemm_act(
                single_norm,
                w_sv.t(),
                bias=b_sv,
                activation=None,
                postact_out=joint_v_2d,
                store_preact=False,
                tuned=False,
                config=cfg_qkv,
            )
            _WARMED_KEYS.add(key_qkv)
        else:
            torch.addmm(b_sq, single_norm, w_sq.t(), out=joint_q_2d)
            torch.addmm(b_sk, single_norm, w_sk.t(), out=joint_k_2d)
            torch.addmm(b_sv, single_norm, w_sv.t(), out=joint_v_2d)

        ops.qknorm_rope_single_inplace(
            joint_q_2d,
            joint_k_2d,
            sinfo["w_nq"],
            sinfo["w_nk"],
            cos_sin,
            sinfo["qk_eps"],
        )

        # Double-slice direct-cat: FA3 writes [:, :, :3072] and MLP writes [:, 3072:].
        fa3.flash_attn_varlen_func(
            joint_q,
            joint_k,
            joint_v,
            None,
            None,
            max_seqlen_q=s_tot,
            max_seqlen_k=s_tot,
            out=single_attn_view,
            ver=3,
        )
        w_smlp, b_smlp = sinfo["mlp_wb"]
        if use_quack_single:
            qgi.gemm_act(
                single_norm,
                w_smlp.t(),
                bias=b_smlp,
                activation="gelu_tanh_approx",
                postact_out=single_mlp_view,
                store_preact=False,
                tuned=False,
                config=cfg_single,
            )
            _WARMED_KEYS.add(key_single)
        else:
            single_mlp_view.copy_(
                torch._addmm_activation(b_smlp, single_norm, w_smlp.t(), use_gelu=True)
            )

        w_sout, b_sout = sinfo["out_wb"]
        torch.addmm(b_sout, single_concat_2d, w_sout.t(), out=single_proj)

        if i + 1 < n_single:
            next_sinfo = extracted_single[i + 1]
            w_sm_n, b_sm_n = next_sinfo["mod_wb"]
            smod = torch.addmm(
                b_sm_n, temb_silu, w_sm_n.t(), out=single_mod_bufs[(i + 1) & 1]
            )
            next_s_shift, next_s_scale, next_s_gate = smod.chunk(3, dim=1)
            ops.add_gate_layernorm_mod_d3072(
                single_cur,
                single_proj,
                s_gate,
                next_s_shift,
                next_s_scale,
                single_norm,
                next_sinfo["ln_eps"],
            )
            s_gate = next_s_gate
        else:
            ops.add_gate_inplace_d3072(single_cur, single_proj, s_gate)

    return single_cur[:s_txt].unsqueeze(0), single_cur[s_txt:].unsqueeze(0)
