"""Model-side DeepSeek-V4.1 Ascend 950 fused operators.

The fused QKV-LoRA and WV+O projections run only on A5 (arch35) and are
prepared once after weight loading; every other path keeps the generic
``MQALayer`` implementation. Per-layer prepared weights live on the layer's
``_dsv41_npu_state`` so the shared model file only carries thin NPU hooks.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Optional

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.models.deepseek_v4_replay_tail import in_replay_tail_graph

logger = logging.getLogger(__name__)

# Bounded-replay tail blocks run prefill over decode-sized row blocks.
_V41F_TAIL_MAX_TOKENS = 512

_V41F_COS_SIN_TABLES: dict[
    tuple[tuple[tuple[str, object], ...], str], torch.Tensor
] = {}


def _shared_cos_sin_table(rope_kwargs: dict, device: torch.device) -> torch.Tensor:
    """Interleaved ``[max_pos, rope_dim]`` fp32 table shared across layers.

    ``_setup_qkv_lora`` runs per layer, and ``precompute_cos_sin_table``
    has no cache of its own -- each layer paid a fresh full-length fp32 copy
    (~256 MB x 40 layers ~= 10 GB). The table is a pure function of the rope
    kwargs, so one entry per (kwargs, device) serves every layer with the same
    RoPE configuration; layers with a distinct compress ratio get their own.
    """
    key = (tuple(sorted(rope_kwargs.items())), str(device))
    table = _V41F_COS_SIN_TABLES.get(key)
    if table is None:
        from sglang.kernels.ops.attention.dsv4.rope import precompute_cos_sin_table

        table = precompute_cos_sin_table(**rope_kwargs).to(device)
        _V41F_COS_SIN_TABLES[key] = table
    return table


def _sf_to_fp32(sf: torch.Tensor) -> torch.Tensor:
    # The checkpoint stores UE8M0 bytes; the loader may hand us fp32
    # (exact powers of two), e8m0 or raw uint8. Normalize to fp32 so
    # DeepGEMM can cast it back to ue8m0 inside the layout transform.
    if sf.dtype == torch.float32:
        return sf
    if sf.dtype == torch.float8_e8m0fnu:
        sf = sf.view(torch.uint8)
    if sf.dtype == torch.uint8:
        return (sf.to(torch.int32) << 23).view(torch.float32)
    return sf.to(torch.float32)


class Dsv41ModelState:
    __slots__ = (
        "use_wv_o_proj",
        "wv",
        "o",
        "use_qkv_lora",
        "qkv_w",
        "qb_w",
        "cos_sin",
        "index_q_dim",
        "use_fused_flashmla_decode",
        "fused_flashmla_n_wv_group",
        "fused_flashmla_enable_q_norm",
        "fused_flashmla_rms_norm_eps",
        "fused_flashmla_call",
        "fused_flashmla_positions",
    )

    def __init__(self) -> None:
        self.use_wv_o_proj = False
        self.wv = None
        self.o = None
        self.use_qkv_lora = False
        self.qkv_w = None
        self.qb_w = None
        self.cos_sin = None
        self.index_q_dim = 0
        self.use_fused_flashmla_decode = False
        self.fused_flashmla_n_wv_group = 8
        self.fused_flashmla_enable_q_norm = False
        self.fused_flashmla_rms_norm_eps = 0.0
        self.fused_flashmla_call = False
        self.fused_flashmla_positions = None


class _V41fQKVIndexCache:
    """Int32 inputs shared by V4.1 QKV and FlashMLA within one forward."""

    __slots__ = ("positions", "positions_i32", "slots", "slots_i32")

    def __init__(self) -> None:
        self.positions: Optional[torch.Tensor] = None
        self.slots: Optional[torch.Tensor] = None
        self.positions_i32: torch.Tensor
        self.slots_i32: torch.Tensor

    def prepare(
        self, positions: torch.Tensor, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A metadata change can replace one input without replacing the other.
        if self.positions is not positions:
            self.positions_i32 = positions.to(torch.int32)
            self.positions = positions
        if self.slots is not slots:
            self.slots_i32 = slots.to(torch.int32)
            self.slots = slots
        return self.positions_i32, self.slots_i32


@contextmanager
def forward_scope(forward_batch):
    """Capture the per-forward QKV index cache for decode and verify."""
    reuse = forward_batch.forward_mode.is_decode() or (
        forward_batch.forward_mode.is_target_verify()
    )
    if reuse:
        # A new forward captures conversions from live graph input buffers.
        forward_batch._v41f_qkv_index_cache = _V41fQKVIndexCache()
    try:
        yield
    finally:
        if reuse:
            del forward_batch._v41f_qkv_index_cache


def setup_layer(layer) -> None:
    """Prepare the V4.1 fused projections for one ``MQALayer``."""
    state = Dsv41ModelState()
    layer._dsv41_npu_state = state
    if not is_npu_arch35():
        return
    _setup_wv_o_proj(layer, state)
    _setup_qkv_lora(layer, state)
    _setup_fused_flashmla_decode(layer, state)


def _has_fused_flashmla_decode_kernel() -> bool:
    try:
        from flash_mla import fused_norm_rope_attn_rope_cast

        return hasattr(fused_norm_rope_attn_rope_cast, "decode")
    except Exception:
        return False


def _setup_fused_flashmla_decode(layer, state: Dsv41ModelState) -> None:
    """Enable fused Q-norm + Q-RoPE + decode attention + O-RoPE + FP8 cast on A5."""
    from sglang.srt.environ import envs

    layer.attn_mqa._dsv41_npu_state = state
    state.use_fused_flashmla_decode = False
    if not layer.is_dsv41:
        return
    if not envs.SGLANG_NPU_DSV41_FUSED_FLASHMLA_DECODE.get():
        return
    if not (state.use_wv_o_proj or layer.use_npu_arch35_mxfp8_wo_a):
        return
    if layer.attn_tp_size != 1 or layer.n_local_heads not in (64, 128):
        return
    if layer.head_dim != 512 or layer.qk_rope_head_dim != 64:
        return
    if layer.n_local_groups <= 0 or layer.n_local_heads % layer.n_local_groups != 0:
        return
    if not _has_fused_flashmla_decode_kernel():
        return
    if state.cos_sin is None:
        state.cos_sin = Dsv4NpuRoPE.for_freqs(
            layer.freqs_cis, layer.rotary_emb
        ).ensure_half_split()
    state.use_fused_flashmla_decode = True
    state.fused_flashmla_n_wv_group = layer.n_local_groups
    state.fused_flashmla_enable_q_norm = bool(layer.q_head_norm)
    state.fused_flashmla_rms_norm_eps = float(layer.eps)
    if layer.layer_id == 0:
        logger.info(
            "fused_flashmla_decode enabled: layer=%s heads=%s groups=%s q_norm=%s wv_o_fused=%s mxfp8_wo_a=%s",
            layer.layer_id,
            layer.n_local_heads,
            layer.n_local_groups,
            layer.q_head_norm,
            state.use_wv_o_proj,
            layer.use_npu_arch35_mxfp8_wo_a,
        )


def should_use_fused_flashmla_decode(
    layer,
    forward_batch,
    attn_backend,
    *,
    defer_all_reduce: bool = False,
) -> bool:
    state = getattr(layer, "_dsv41_npu_state", None)
    if state is None or not state.use_fused_flashmla_decode:
        return False
    if not getattr(attn_backend, "use_dsv41_flashmla", False):
        return False
    if is_cp_active(forward_batch):
        return False
    mode = forward_batch.forward_mode
    is_decode_or_verify = mode.is_decode() or (
        mode.is_target_verify()
        and forward_batch.spec_algorithm is not None
        and forward_batch.spec_algorithm.is_dspark()
    )
    if not is_decode_or_verify:
        return False
    if state.use_wv_o_proj and not defer_all_reduce:
        return True
    return bool(layer.use_npu_arch35_mxfp8_wo_a)


def bind_fused_flashmla_decode(
    layer,
    positions: torch.Tensor,
    forward_batch,
    attn_backend,
    *,
    defer_all_reduce: bool = False,
) -> bool:
    """Bind per-forward fused decode decision and positions on the layer state."""
    state = getattr(layer, "_dsv41_npu_state", None)
    if state is None:
        return False
    active = should_use_fused_flashmla_decode(
        layer, forward_batch, attn_backend, defer_all_reduce=defer_all_reduce
    )
    state.fused_flashmla_call = active
    state.fused_flashmla_positions = positions if active else None
    return active


def is_fused_flashmla_decode_active(layer) -> bool:
    state = getattr(layer, "_dsv41_npu_state", None)
    return state is not None and state.fused_flashmla_call


def active_fused_flashmla_decode_state(attn_layer) -> Optional[Dsv41ModelState]:
    state = getattr(attn_layer, "_dsv41_npu_state", None)
    if state is not None and state.fused_flashmla_call:
        return state
    return None


def _setup_wv_o_proj(layer, state: Dsv41ModelState) -> None:
    """Prepare the DeepGEMM fused WV+O projection for NPU decode.

    ``experimental.v41f_wv_o_proj`` fuses the wo_a MXFP8 batched GEMM, the
    intermediate activation quant and the wo_b GEMM into one kernel. It is
    only valid for the fixed V4.1-Flash geometry on a full 32-core Ascend
    950 with unsharded attention (attn_tp == 1); every other configuration
    keeps the two-step path.
    """
    if not layer.is_dsv41 or not layer.use_npu_arch35_mxfp8_wo_a:
        return
    if layer.attn_tp_size != 1 or layer.n_local_groups != 8:
        return
    if (
        layer.n_heads,
        layer.qk_nope_head_dim + layer.qk_rope_head_dim,
        layer.o_lora_rank,
        layer.hidden_size,
    ) != (64, 512, 1024, 5120):
        return
    if layer.wo_b.bias is not None:
        return
    try:
        import deep_gemm
    except Exception:
        return
    exp = getattr(deep_gemm, "experimental", None)
    if exp is None or not hasattr(exp, "v41f_wv_o_proj"):
        return
    if deep_gemm.get_num_sms() != 32:
        return
    wv = layer.wo_a.weight
    o_w = layer.wo_b.weight
    wv_sf = getattr(layer.wo_a, "weight_scale_inv", None)
    o_sf = getattr(layer.wo_b, "weight_scale_inv", None)
    if (
        wv.dtype != torch.float8_e4m3fn
        or o_w.dtype != torch.float8_e4m3fn
        or wv_sf is None
        or o_sf is None
    ):
        return
    # The fused kernel consumes 32x32 MXFP8 scales; (128,128) checkpoints
    # keep the two-step path.
    if wv_sf.numel() * 1024 != wv.numel() or o_sf.numel() * 1024 != o_w.numel():
        return

    # Raw (pre-quant-postprocess) checkpoint layout:
    #   wo_a.weight [G*R, D]  -> kernel wants [G, R, D] contiguous
    #   wo_a.scale  [G*R/32, D/32] -> [G, R, D/64] int16 MN-major
    #   wo_b.weight [hidden, G*R] -> kernel wants [hidden, G*R] contiguous
    #   wo_b.scale  [hidden/32, G*R/32] -> [hidden, G*R/64] int16 MN-major
    wv_input_dim = wv.shape[-1]
    wv_data = (
        wv.view(layer.n_local_groups, layer.o_lora_rank, wv_input_dim)
        .detach()
        .contiguous()
    )
    o_data = (
        (o_w if o_w.shape[0] == layer.hidden_size else o_w.transpose(0, 1))
        .detach()
        .contiguous()
    )

    wv_sf_f32 = (
        _sf_to_fp32(wv_sf.detach())
        .contiguous()
        .reshape(layer.n_local_groups, layer.o_lora_rank // 32, wv_input_dim // 32)
    )
    wv_scale = deep_gemm.transform_sf_into_required_layout(
        wv_sf_f32,
        layer.o_lora_rank,
        wv_input_dim,
        recipe=(1, 32, 32),
        num_groups=layer.n_local_groups,
        is_sfa=False,
    )

    o_sf_f32 = _sf_to_fp32(o_sf.detach()).contiguous()
    if o_sf_f32.shape[0] != o_data.shape[0] // 32:
        o_sf_f32 = o_sf_f32.transpose(0, 1).contiguous()
    o_scale = deep_gemm.transform_sf_into_required_layout(
        o_sf_f32.reshape(o_data.shape[0] // 32, o_data.shape[1] // 32),
        o_data.shape[0],
        o_data.shape[1],
        recipe=(1, 32, 32),
        is_sfa=False,
    )

    state.wv = (wv_data, wv_scale)
    state.o = (o_data, o_scale)
    state.use_wv_o_proj = True


def _setup_qkv_lora(layer, state: Dsv41ModelState) -> None:
    """Prepare the DeepGEMM fused QKV-LoRA decode projection for NPU.

    ``experimental.v41f_qkv_lora`` fuses x->qkv_a, q_a norm, kv norm+RoPE+
    cache write, and the q_b (plus folded indexer q_b) GEMM.  It needs the
    528-byte ue8m0 window row, the fixed V4.1-Flash geometry and a full
    32-core Ascend 950. Layers that own an indexer fold ``indexer.wq_b``
    into the q_b GEMM so the same fused kernel emits ``index_q_b`` (the
    trailing 4096 columns); the indexer then skips its own q_lora
    projection. The q RoPE runs after the kernel.
    """
    if not layer.is_dsv41:
        return
    if layer.attn_tp_size != 1 or layer.n_local_heads != 64:
        return
    if layer.qk_rope_head_dim != 64 or layer.head_dim != 512:
        return
    if layer.q_lora_rank != 1280:
        return
    try:
        import deep_gemm
    except Exception:
        return
    exp = getattr(deep_gemm, "experimental", None)
    if exp is None or not hasattr(exp, "v41f_qkv_lora"):
        return
    if deep_gemm.get_num_sms() != 32:
        return

    if layer.fuse_wqa_wkv:
        qkv_w = layer.wqkv_a.weight
        qkv_sf = getattr(layer.wqkv_a, "weight_scale_inv", None)
    else:
        wq_a_sf = getattr(layer.wq_a, "weight_scale_inv", None)
        wkv_sf = getattr(layer.wkv, "weight_scale_inv", None)
        if wq_a_sf is None or wkv_sf is None:
            return
        qkv_w = torch.cat((layer.wq_a.weight, layer.wkv.weight), dim=0)
        qkv_sf = torch.cat((wq_a_sf, wkv_sf), dim=0)
    qb_w = layer.wq_b.weight
    qb_sf = getattr(layer.wq_b, "weight_scale_inv", None)
    if qkv_sf is None or qb_sf is None:
        return
    if qkv_w.dtype != torch.float8_e4m3fn or qb_w.dtype != torch.float8_e4m3fn:
        return
    n_qkv, k_qkv = qkv_w.shape
    n_qb, k_qb = qb_w.shape
    if (n_qkv, k_qkv) != (1792, 5120) or (n_qb, k_qb) != (32768, 1280):
        return
    # Fold the indexer's Q projection into the q_b GEMM: the fused kernel
    # then emits q_b (32768) and index_q_b (index_n_heads*index_head_dim)
    # in one shot, so ratio-1/2 indexer layers need no separate q_lora GEMM.
    index_q_dim = 0
    if layer.indexer is not None:
        indexer_wq_b = getattr(layer.indexer, "wq_b", None)
        if indexer_wq_b is None:
            return
        index_w = indexer_wq_b.weight
        index_sf = getattr(indexer_wq_b, "weight_scale_inv", None)
        if index_sf is None or index_w.dtype != torch.float8_e4m3fn:
            return
        n_index, k_index = index_w.shape
        if k_index != k_qb or n_index != (
            layer.indexer.n_heads * layer.indexer.index_head_dim
        ):
            return
        qb_w = torch.cat((qb_w, index_w), dim=0)
        qb_sf = torch.cat((qb_sf, index_sf), dim=0)
        index_q_dim = n_index
        n_qb = n_qb + n_index
    try:
        qkv_scale = deep_gemm.transform_sf_into_required_layout(
            _sf_to_fp32(qkv_sf.detach()).contiguous(),
            n_qkv,
            k_qkv,
            recipe=(1, 32, 32),
            is_sfa=False,
        )
        qb_scale = deep_gemm.transform_sf_into_required_layout(
            _sf_to_fp32(qb_sf.detach()).contiguous(),
            n_qb,
            k_qb,
            recipe=(1, 32, 32),
            is_sfa=False,
        )
    except Exception as err:
        logger.warning("v41f_qkv_lora weight prep failed: %s", err)
        return
    state.qkv_w = (qkv_w.detach().contiguous(), qkv_scale)
    state.qb_w = (qb_w.detach().contiguous(), qb_scale)
    state.index_q_dim = index_q_dim
    state.cos_sin = _shared_cos_sin_table(layer.rope_kwargs, qkv_w.device)
    state.use_qkv_lora = True
    logger.info(
        "v41f_qkv_lora enabled: layer=%s fused_qkv=%s index_q_dim=%s",
        layer.layer_id,
        layer.fuse_wqa_wkv,
        index_q_dim,
    )


def _forward_prepare_v41f_qkv_lora(
    layer,
    state: Dsv41ModelState,
    x: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    attn_backend,
    q_out: Optional[torch.Tensor],
) -> torch.Tensor:
    import deep_gemm
    from sgl_kernel_npu.operators import norm as npu_norm_ops
    from sgl_kernel_npu.operators import quant as npu_quant_ops

    x_fp8, x_scale = npu_quant_ops.dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    x_sf = x_scale.contiguous().view(torch.int16).squeeze(-1)
    # The kernel wants the activation SF MN-major (stride(0) == 1).
    x_sf = x_sf.permute(1, 0).contiguous().permute(1, 0)
    pool = get_token_to_kv_pool()
    cache = pool.get_swa_buffer(layer.layer_id).view(torch.uint8)
    slots = attn_backend.get_swa_out_cache_loc(forward_batch)
    indices = getattr(forward_batch, "_v41f_qkv_index_cache", None)
    if indices is None:
        positions_i32, slots_i32 = positions.to(torch.int32), slots.to(torch.int32)
    else:
        positions_i32, slots_i32 = indices.prepare(positions, slots)
    q_dim = layer.n_local_heads * layer.head_dim
    qb_out_dim = q_dim + state.index_q_dim
    q = torch.empty((x.shape[0], qb_out_dim), dtype=torch.bfloat16, device=x.device)
    deep_gemm.experimental.v41f_qkv_lora(
        (x_fp8, x_sf),
        state.qkv_w,
        state.qb_w,
        layer.q_norm.weight,
        layer.kv_norm.weight,
        positions_i32,
        state.cos_sin,
        slots_i32,
        q,
        cache,
        layer.q_norm.variance_epsilon,
    )
    index_q_b = None
    if state.index_q_dim:
        q_b, index_q_b = q.split([q_dim, state.index_q_dim], dim=-1)
        q = q_b.contiguous()
        index_q_b = index_q_b.contiguous()
    q = q.view(-1, layer.n_local_heads, layer.head_dim)
    # The kernel stops at the raw q_b GEMM output. V4.1 has no per-head
    # RMSNorm (q_head_norm False). The q RoPE stays here; the indexer accepts
    # the raw projection or the preprojected index Q folded into q_b.
    if not state.fused_flashmla_call:
        if layer.q_head_norm:
            q = npu_norm_ops.rms_norm(q, layer.q_rms_norm_ones, layer.eps)[0]
        cos4_q, sin4_q = layer._get_npu_rope_position_cache(
            forward_batch, positions, q.dtype, inverse=False
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q, None, cos4_q, sin4_q, qk_nope_dim=layer.qk_nope_head_dim
        )
    if q_out is not None:
        q_out.copy_(q)
    if layer.compress_ratio in (1, 2) and (
        layer.compressor is not None or layer.indexer is not None
    ):
        # Ratio 1/2 sources: compressor from x, indexer from index_q_b.
        attn_backend.forward_low_ratio_sources(
            layer=layer,
            x=x,
            q_lora=None,
            positions=positions,
            forward_batch=forward_batch,
            index_q_b=index_q_b,
        )
    elif layer.compressor is not None:
        attn_backend.forward_core_compressor(
            x, forward_batch, layer.layer_id, layer.compressor
        )
    return q


def try_prepare_qkv_lora_multi_stream(
    layer,
    x_linear,
    positions: torch.Tensor,
    forward_batch,
    attn_backend,
    q_out: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    state = getattr(layer, "_dsv41_npu_state", None)
    if (
        state is None
        or not state.use_qkv_lora
        or not getattr(attn_backend, "use_dsv41_flashmla", False)
        or not isinstance(x_linear, torch.Tensor)
        or x_linear.shape[0] == 0
    ):
        return None
    # One fused, ordered call: do not fork the side streams here. A capture
    # that returns right after a bare ``wait_stream`` leaves those sub streams
    # with a wait as their last task, and ``aclrtStreamEndCapture`` rejects the
    # graph ("the last task on the sub stream is not an event record").
    return _forward_prepare_v41f_qkv_lora(
        layer, state, x_linear, positions, forward_batch, attn_backend, q_out
    )


def try_prepare_qkv_lora(
    layer,
    x: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    attn_backend,
    q_out: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    state = getattr(layer, "_dsv41_npu_state", None)
    if (
        state is None
        or not state.use_qkv_lora
        or not getattr(attn_backend, "use_dsv41_flashmla", False)
        or not (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        or x.shape[0] == 0
        or is_cp_active(forward_batch)
    ):
        return None
    return _forward_prepare_v41f_qkv_lora(
        layer, state, x, positions, forward_batch, attn_backend, q_out
    )


def _can_use_v41f_wv_o_proj(
    state: Dsv41ModelState,
    o,
    forward_batch,
    inv_rope,
    wo_a_quant_freqs,
    defer_all_reduce,
) -> bool:
    if (
        not state.use_wv_o_proj
        or defer_all_reduce
        or inv_rope is not None
        or wo_a_quant_freqs is not None
        or not (
            forward_batch.forward_mode.is_decode()
            or (
                forward_batch.forward_mode.is_target_verify()
                and forward_batch.spec_algorithm is not None
                and forward_batch.spec_algorithm.is_dspark()
            )
            # The bounded-replay tail runs prefill over decode-sized row
            # blocks, so the fused kernel applies unchanged; the gate is the
            # row count, not the forward mode, which stays EXTEND there.
            or (
                (
                    in_replay_tail_graph()
                    or getattr(
                        get_attn_backend().forward_metadata,
                        "dsv41_win_floor",
                        None,
                    )
                    is not None
                )
                and forward_batch.forward_mode.is_extend_without_speculative()
                and (o[0].shape[0] if isinstance(o, tuple) else o.shape[0]) <= _V41F_TAIL_MAX_TOKENS
            )
        )
    ):
        return False
    if isinstance(o, tuple):
        if len(o) != 2 or o[0].shape[0] == 0:
            return False
    elif (
        not isinstance(o, torch.Tensor) or o.shape[0] == 0 or o.dtype != torch.bfloat16
    ):
        return False
    import deep_gemm

    return deep_gemm.get_num_sms() == 32


def _project_wv_o_fused(
    layer,
    state: Dsv41ModelState,
    o,
    positions: torch.Tensor,
    forward_batch,
):
    if isinstance(o, tuple):
        # The fused FlashMLA decode already applied the inverse RoPE and
        # emitted the per-32 FP8 pair in the Ascend DeepGEMM layout.
        x_fp8, x_sf = o
    else:
        # Fused path consumes the post-attention output exactly like the NPU
        # wo_a branch: inverse RoPE in place, then view to [T, G, D].
        cos4, sin4 = layer._get_npu_rope_position_cache(
            forward_batch, positions, o.dtype, inverse=True
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            o,
            None,
            cos4,
            sin4,
            qk_nope_dim=layer.qk_nope_head_dim,
        )
        o = o.view(o.shape[0], layer.n_local_groups, -1)
        from sgl_kernel_npu.operators import quant as npu_quant_ops

        x_fp8, x_scale = npu_quant_ops.dynamic_mx_quant(o, dst_type=torch.float8_e4m3fn)
        # [T, G, D/64, 2] u8 -> int16 [T, G, D/64], then MN-major.
        x_sf = x_scale.contiguous().view(torch.int16).squeeze(-1)
        x_sf = x_sf.permute(1, 2, 0).contiguous().permute(2, 0, 1)
    y = torch.empty(
        (x_fp8.shape[0], layer.hidden_size),
        dtype=torch.bfloat16,
        device=x_fp8.device,
    )
    import deep_gemm

    deep_gemm.experimental.v41f_wv_o_proj((x_fp8, x_sf), state.wv, state.o, y)
    return y


def _project_wo_a_mxfp8_prequant(layer, o: tuple[torch.Tensor, torch.Tensor]):
    from sgl_kernel_npu.operators import matmul as npu_matmul_ops

    o_fp8, o_sf = o
    o_scale = (
        o_sf.contiguous()
        .view(torch.uint8)
        .view(o_fp8.shape[0], layer.n_local_groups, -1, 2)
        .view(torch.float8_e8m0fnu)
    )
    return npu_matmul_ops.transpose_quant_batchmatmul(
        o_fp8,
        layer.wo_a.weight,
        dtype=torch.bfloat16,
        bias=None,
        group_sizes=(0, 0, 32),
        x1_scale=o_scale,
        x2_scale=layer.wo_a.weight_scale_inv.view(torch.float8_e8m0fnu),
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
    )


def try_project_wv_o(
    layer,
    o,
    *,
    positions: torch.Tensor,
    forward_batch,
    inv_rope,
    wo_a_quant_freqs,
    defer_all_reduce,
):
    state = getattr(layer, "_dsv41_npu_state", None)
    if state is None:
        return None
    if _can_use_v41f_wv_o_proj(
        state, o, forward_batch, inv_rope, wo_a_quant_freqs, defer_all_reduce
    ):
        return _project_wv_o_fused(layer, state, o, positions, forward_batch)
    if isinstance(o, tuple) and layer.use_npu_arch35_mxfp8_wo_a:
        # Fused FlashMLA decode already applied inverse O-RoPE and per-32 FP8
        # quantization; feed (out_fp8, out_sf) directly into wo_a + wo_b.
        wo_a_out = _project_wo_a_mxfp8_prequant(layer, o)
        return layer._project_wo_b(wo_a_out, defer_all_reduce)
    return None


def packed_rope_table(layer):
    state = getattr(layer, "_dsv41_npu_state", None)
    return None if state is None else state.cos_sin
