# SPDX-License-Identifier: Apache-2.0
"""SM120 (Blackwell RTX PRO 6000) single-segment cuDNN FE tail-masked attention
for QwenImageTransformer2DModel under Breakable CUDA Graph (BCG) text bucketing.

Under BCG text bucketing, single-request Qwen-Image right-pads text tokens
(``[valid_txt | pad_txt]``) with a prefix-contiguous ``encoder_hidden_states_mask``.
The default masked path runs separate QK-norm/RoPE, breaks the CUDA graph at
every attention block (61 segments), packs valid tokens via
``_fused_pack_segmented_qkv_kernel``, runs varlen SDPA, and scatters outputs back.

On NVIDIA Blackwell SM120 (``capability == (12, 0)``) when ``cudnn`` frontend is
available and ``request_allows_lossless()`` holds (so ``quality="exact"`` stays
100% bit-exact untouched), this helper:
1. Reuses a single per-resolution scratch buffer quartet ``(Q, K, V, O)`` across
   all 60 layers and all text buckets ``{64..1024}`` (eliminating graph-pool
   fragmentation across buckets).
2. Projects ``img`` Q/K/V directly into ``[0 : S_img]`` via ``out=`` GEMMs and
   copies ``txt`` Q/K/V into ``[S_img : S_img + S_txt]`` (zero ``V`` copy),
   running QK-RMSNorm + RoPE in place on the contiguous ``Q`` and ``K`` views.
3. Executes a zero-workspace, CUDA-graph-compatible ``cudnn.pygraph``
   padding-mask BSHD SDPA plan using a GPU-computed ``seq_len = S_img + valid_txt``
   scalar tensor (zero CPU-GPU sync, zero pack/scatter kernels, 61 -> 1 segments).
4. Splits ``[img | txt]`` zero-copy and NaN-safely zeros padded tail text rows
   via ``torch.where`` before output projection.
"""

from __future__ import annotations

import math
from functools import cache
from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.layernorm import (
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

_SUPPORTED_BACKENDS = frozenset(
    {
        AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        AttentionBackendEnum.TORCH_CUDNN_SDPA,
        AttentionBackendEnum.TORCH_SDPA,
    }
)

_CUDNN_HANDLES: dict[int, Any] = {}
# Key: (device_index, num_heads, total_seq_len, head_dim)
_CUDNN_PLANS: dict[tuple[int, int, int, int], tuple[Any, ...]] = {}
# Key: (device_index, num_heads, head_dim, cap_seq_len) -> (q, k, v, o)
# Kept alive for the process lifetime so captured CUDA graphs never dangle.
_SCRATCH_BUFFERS: dict[
    tuple[int, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


@cache
def is_sm120_cudnn_1seg_supported(device_index: int) -> bool:
    if not torch.cuda.is_available() or torch.version.hip:
        return False
    if torch.cuda.get_device_capability(device_index) != (12, 0):
        return False
    try:
        import cudnn
    except ImportError:
        return False
    return hasattr(cudnn, "pygraph") and hasattr(cudnn, "create_handle")


def _skip_softmax_active() -> bool:
    try:
        ctx = get_forward_context()
    except Exception:
        return False
    fb = getattr(ctx, "forward_batch", None)
    sp = getattr(fb, "sampling_params", None) if fb is not None else None
    return getattr(sp, "skip_softmax_params", None) is not None


def _get_or_alloc_scratch(
    device_index: int,
    num_heads: int,
    head_dim: int,
    seq_len_img: int,
    total_seq: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    # Share one scratch quartet across all text buckets <= 1024 for a given
    # image resolution so capturing 5 text buckets creates 0 extra pool blocks.
    cap_seq = max(total_seq, seq_len_img + 1024)
    key = (device_index, num_heads, head_dim, cap_seq)
    bufs = _SCRATCH_BUFFERS.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        return None
    dev = torch.device("cuda", device_index)
    shape = (1, cap_seq, num_heads, head_dim)
    bufs = (
        torch.empty(shape, device=dev, dtype=torch.bfloat16),
        torch.empty(shape, device=dev, dtype=torch.bfloat16),
        torch.empty(shape, device=dev, dtype=torch.bfloat16),
        torch.empty(shape, device=dev, dtype=torch.bfloat16),
    )
    _SCRATCH_BUFFERS[key] = bufs
    return bufs


def _get_or_build_plan(
    device_index: int, num_heads: int, total_seq: int, head_dim: int
) -> tuple[Any, ...] | None:
    key = (device_index, num_heads, total_seq, head_dim)
    plan = _CUDNN_PLANS.get(key)
    if plan is not None:
        return plan
    if torch.cuda.is_current_stream_capturing():
        return None
    import cudnn

    with torch.cuda.device(device_index):
        handle = _CUDNN_HANDLES.get(device_index)
        if handle is None:
            handle = cudnn.create_handle()
            _CUDNN_HANDLES[device_index] = handle

        graph = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        # BSHD contiguous tensor viewed as BHSD with strides (S*H*D, D, H*D, 1).
        bshd_dim = [1, num_heads, total_seq, head_dim]
        bshd_stride = [
            total_seq * num_heads * head_dim,
            head_dim,
            num_heads * head_dim,
            1,
        ]
        q_t = graph.tensor(
            name="Q",
            dim=bshd_dim,
            stride=bshd_stride,
            data_type=cudnn.data_type.BFLOAT16,
        )
        k_t = graph.tensor(
            name="K",
            dim=bshd_dim,
            stride=bshd_stride,
            data_type=cudnn.data_type.BFLOAT16,
        )
        v_t = graph.tensor(
            name="V",
            dim=bshd_dim,
            stride=bshd_stride,
            data_type=cudnn.data_type.BFLOAT16,
        )
        sq_t = graph.tensor(
            name="seq_len_q",
            dim=[1, 1, 1, 1],
            stride=[1, 1, 1, 1],
            data_type=cudnn.data_type.INT32,
        )
        skv_t = graph.tensor(
            name="seq_len_kv",
            dim=[1, 1, 1, 1],
            stride=[1, 1, 1, 1],
            data_type=cudnn.data_type.INT32,
        )
        o_t, _ = graph.sdpa(
            name="sdpa",
            q=q_t,
            k=k_t,
            v=v_t,
            is_inference=True,
            attn_scale=1.0 / math.sqrt(head_dim),
            use_padding_mask=True,
            seq_len_q=sq_t,
            seq_len_kv=skv_t,
        )
        o_t.set_output(True).set_dim(bshd_dim).set_stride(bshd_stride)

        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        graph.check_support()
        graph.build_plans()
        ws = torch.empty(
            graph.get_workspace_size(),
            device=torch.device("cuda", device_index),
            dtype=torch.uint8,
        )
        plan = (handle, graph, q_t, k_t, v_t, sq_t, skv_t, o_t, ws)
        _CUDNN_PLANS[key] = plan
        return plan


def maybe_prepare_sm120_cudnn_seq_len(
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None,
    freqs_cis: tuple[torch.Tensor, torch.Tensor] | None,
    attention_kwargs: dict[str, Any],
    sp_world_size: int,
) -> torch.Tensor | None:
    if (
        encoder_hidden_states_mask is None
        or freqs_cis is None
        or not (
            isinstance(freqs_cis, tuple)
            and len(freqs_cis) == 2
            and isinstance(freqs_cis[0], torch.Tensor)
            and freqs_cis[0].dim() == 2
        )
        or attention_kwargs.get("_prefix_text_mask") is not True
        or attention_kwargs.get("attn_mask") is not None
        or attention_kwargs.get("attention_mask") is not None
        or sp_world_size > 1
        or torch.compiler.is_compiling()
        or not request_allows_lossless()
        or hidden_states.device.type != "cuda"
        or hidden_states.dtype is not torch.bfloat16
        or hidden_states.ndim != 3
        or hidden_states.shape[0] != 1
        or encoder_hidden_states_mask.ndim != 2
        or encoder_hidden_states_mask.shape[0] != 1
        or _skip_softmax_active()
        or not is_sm120_cudnn_1seg_supported(hidden_states.device.index)
    ):
        return None
    if torch.is_grad_enabled() and hidden_states.requires_grad:
        return None
    image_seq_len = hidden_states.shape[1]
    return (encoder_hidden_states_mask.sum(dtype=torch.int32) + image_seq_len).reshape(
        1, 1, 1, 1
    )


def _is_direct_bf16_qkv_proj(layer: Any) -> bool:
    if type(layer) is not ColumnParallelLinear:
        return False
    if not isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod):
        return False
    if getattr(layer, "gather_output", False):
        return False
    w = getattr(layer, "weight", None)
    b = getattr(layer, "bias", None)
    return (
        isinstance(w, torch.Tensor)
        and w.dtype is torch.bfloat16
        and (b is None or b.dtype is torch.bfloat16)
    )


def try_sm120_cudnn_tail_masked_qkv_attn(
    *,
    cross_attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    freqs_complex: tuple[torch.Tensor, torch.Tensor] | None,
    encoder_hidden_states_mask: torch.Tensor | None,
    sm120_seq_len: torch.Tensor | None,
    sp_text_sharded: bool,
    sp_txt_pad: int,
    project_into_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Zero-copy [img|txt] QKV projection + in-place QK-norm/RoPE + SM120 cuDNN
    FE padding-mask SDPA inside a single CUDA graph segment.

    Returns ``(img_attn_output, txt_attn_output)`` each of shape ``(1, S, H*D)``
    with padded tail text rows zeroed, or ``None`` to fall back cleanly.
    """
    if (
        sm120_seq_len is None
        or encoder_hidden_states_mask is None
        or sp_text_sharded
        or sp_txt_pad != 0
        or image_rotary_emb is None
        or not (
            isinstance(image_rotary_emb[0], torch.Tensor)
            and image_rotary_emb[0].dim() == 2
        )
        or not cross_attn.qk_norm
        or cross_attn.head_dim != 128
        or torch.compiler.is_compiling()
        or not request_allows_lossless()
        or cross_attn.attn.backend not in _SUPPORTED_BACKENDS
        or getattr(cross_attn.attn, "_forward_hooks", None)
        or getattr(cross_attn.attn, "_forward_pre_hooks", None)
        or hidden_states.device.type != "cuda"
        or hidden_states.dtype is not torch.bfloat16
        or encoder_hidden_states.dtype is not torch.bfloat16
        or hidden_states.shape[0] != 1
        or encoder_hidden_states.shape[0] != 1
        or not hidden_states.is_contiguous()
        or not encoder_hidden_states.is_contiguous()
    ):
        return None

    if (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") is not torch.bfloat16
    ):
        return None

    if torch.is_grad_enabled() and (
        hidden_states.requires_grad or encoder_hidden_states.requires_grad
    ):
        return None

    device_index = hidden_states.device.index
    num_heads = cross_attn.local_num_heads
    head_dim = cross_attn.head_dim
    seq_len_img = hidden_states.shape[1]
    seq_len_txt = encoder_hidden_states.shape[1]
    total_seq = seq_len_img + seq_len_txt

    # Ensure plan + scratch exist (refuses cold build/alloc inside stream capture).
    plan = _get_or_build_plan(device_index, num_heads, total_seq, head_dim)
    if plan is None:
        return None
    scratch = _get_or_alloc_scratch(
        device_index, num_heads, head_dim, seq_len_img, total_seq
    )
    if scratch is None:
        return None

    sc_q, sc_k, sc_v, sc_o = scratch
    joint_q = sc_q[:, :total_seq]
    joint_k = sc_k[:, :total_seq]
    joint_v = sc_v[:, :total_seq]
    joint_o = sc_o[:, :total_seq]

    inner_dim = num_heads * head_dim
    img_q_flat = joint_q[:, :seq_len_img].view(1, seq_len_img, inner_dim)
    img_k_flat = joint_k[:, :seq_len_img].view(1, seq_len_img, inner_dim)
    img_v_flat = joint_v[:, :seq_len_img].view(1, seq_len_img, inner_dim)

    # 1. Project image Q/K/V directly into [0 : seq_len_img] (zero V copy!).
    if (
        not cross_attn.use_fused_qkv
        and not cross_attn.separate_convrot_qkv_proj
        and _is_direct_bf16_qkv_proj(cross_attn.to_q)
        and _is_direct_bf16_qkv_proj(cross_attn.to_k)
        and _is_direct_bf16_qkv_proj(cross_attn.to_v)
    ):
        project_into_fn(x=hidden_states, layer=cross_attn.to_q, out=img_q_flat)
        project_into_fn(x=hidden_states, layer=cross_attn.to_k, out=img_k_flat)
        project_into_fn(x=hidden_states, layer=cross_attn.to_v, out=img_v_flat)
    elif not cross_attn.use_fused_qkv:
        # LoRA or quantized separate projections: compute via module and copy.
        iq, _ = cross_attn.to_q(hidden_states)
        ik, _ = cross_attn.to_k(hidden_states)
        iv, _ = cross_attn.to_v(hidden_states)
        img_q_flat.copy_(iq)
        img_k_flat.copy_(ik)
        img_v_flat.copy_(iv)
    else:
        qkv, _ = cross_attn.to_qkv(hidden_states)
        iq, ik, iv = qkv.chunk(3, dim=-1)
        img_q_flat.copy_(iq)
        img_k_flat.copy_(ik)
        img_v_flat.copy_(iv)

    # 2. Project text Q/K/V into [seq_len_img : total_seq].
    tq, tk, tv = cross_attn._get_added_qkv_projections(encoder_hidden_states)
    joint_q[:, seq_len_img:].view(1, seq_len_txt, inner_dim).copy_(tq)
    joint_k[:, seq_len_img:].view(1, seq_len_txt, inner_dim).copy_(tk)
    joint_v[:, seq_len_img:].view(1, seq_len_txt, inner_dim).copy_(tv)

    # 3. In-place QK-RMSNorm + RoPE on contiguous [img] and [txt] views.
    img_cache, txt_cache = image_rotary_emb
    img_complex, txt_complex = (
        freqs_complex if freqs_complex is not None else (None, None)
    )
    img_q_view = joint_q[:, :seq_len_img]
    img_k_view = joint_k[:, :seq_len_img]
    txt_q_view = joint_q[:, seq_len_img:]
    txt_k_view = joint_k[:, seq_len_img:]

    img_q_out, img_k_out = apply_qk_norm_with_optional_rope(
        q=img_q_view,
        k=img_k_view,
        q_norm=cross_attn.norm_q,
        k_norm=cross_attn.norm_k,
        head_dim=head_dim,
        cos_sin_cache=img_cache,
        freqs_complex=img_complex,
        is_neox=False,
        allow_inplace=True,
    )
    if img_q_out.data_ptr() != img_q_view.data_ptr():
        img_q_view.copy_(img_q_out)
    if img_k_out.data_ptr() != img_k_view.data_ptr():
        img_k_view.copy_(img_k_out)

    txt_q_out, txt_k_out = apply_qk_norm_with_optional_rope(
        q=txt_q_view,
        k=txt_k_view,
        q_norm=cross_attn.norm_added_q,
        k_norm=cross_attn.norm_added_k,
        head_dim=head_dim,
        cos_sin_cache=txt_cache,
        freqs_complex=txt_complex,
        is_neox=False,
        allow_inplace=True,
    )
    if txt_q_out.data_ptr() != txt_q_view.data_ptr():
        txt_q_view.copy_(txt_q_out)
    if txt_k_out.data_ptr() != txt_k_view.data_ptr():
        txt_k_view.copy_(txt_k_out)

    # 4. Zero-workspace, CUDA-graph-compatible cuDNN FE padding-mask BSHD SDPA.
    handle, graph, q_t, k_t, v_t, sq_t, skv_t, o_t, ws = plan
    import cudnn

    stream = torch.cuda.current_stream(joint_q.device)
    cudnn.set_stream(handle=handle, stream=stream.cuda_stream)
    graph.execute(
        {
            q_t: joint_q,
            k_t: joint_k,
            v_t: joint_v,
            sq_t: sm120_seq_len,
            skv_t: sm120_seq_len,
            o_t: joint_o,
        },
        ws,
        handle=handle,
    )

    joint_flat = joint_o.flatten(2, 3)
    img_attn_output = joint_flat[:, :seq_len_img, :]
    txt_attn_output = joint_flat[:, seq_len_img:, :]
    # NaN-safe zeroing of padded tail text rows before to_add_out.
    txt_attn_output = torch.where(
        encoder_hidden_states_mask.unsqueeze(-1),
        txt_attn_output,
        0,
    )
    return img_attn_output, txt_attn_output
