import os
from dataclasses import fields
from typing import TYPE_CHECKING, Optional, Tuple

import sgl_kernel_npu.operators.quant as npu_quant_ops
import torch
from sgl_kernel_npu.operators.matmul import batch_matmul_transpose
from sgl_kernel_npu.operators.mem_cache import kv_rmsnorm_rope_cache
from sgl_kernel_npu.operators.norm import fused_split_qk_norm
from sgl_kernel_npu.operators.rope import interleave_rope

try:
    from sgl_kernel_npu.operators.rope import fused_rope_qk_mqa
except ImportError:
    fused_rope_qk_mqa = None

import sglang.srt.layers.dcp.comm as dcp_comm
import sglang.srt.layers.dcp.layout as dcp_layout
import sglang.srt.model_executor.forward_context as forward_context
import sglang.srt.runtime_context as runtime_context
from sglang.srt.configs.model_config import get_dsa_index_topk
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.dcp import (
    forward_mla_attention_npu,
    get_mla_dcp_backend,
)
from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
    NPUFusedMLAPreprocess,
    is_fia_nz,
    is_mla_preprocess_enabled,
)
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    NPUDecodeContextParallelMetadata,
    dcp_extend_crop_free,
    dcp_extend_gather_buffer,
    dcp_extend_gathers_kv,
    dcp_issue_gather_chunks,
)
from sglang.srt.hardware_backend.npu.qb_wkc_stream import (
    TokenShardedDsaQuery,
    get_qb_wkc_prefetcher,
    qb_wkc_stream_enabled,
)
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import scattered_to_tp_attn_full
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    dsa_token_shard_gather_tokens,
    dsa_token_shard_redistribute_heads,
    dsa_token_shard_restore_tokens,
    dsa_token_shard_slice,
    get_dsa_token_shard_plan,
)
from sglang.srt.layers.attention.dsa.utils import (
    dsa_use_prefill_cp,
)
from sglang.srt.layers.dcp.layout import DcpPackedReadPlan, remap_topk_to_packed
from sglang.srt.layers.dcp.planner import prepare_decode_context_parallel_metadata
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
    from sglang.srt.utils import BumpAllocator

_use_ag_after_qlora = envs.SGLANG_USE_AG_AFTER_QLORA.get()


def _dsa_dcp_extend_gathers_kv(forward_batch: "ForwardBatch") -> bool:
    """This forward gathers the prefix KV rather than the query.

    ``build_dcp_extend_gather_plan`` decides once per forward; this only reads
    its answer.
    """
    dcp_metadata = forward_batch.attn_dcp_metadata
    return (
        isinstance(dcp_metadata, NPUDecodeContextParallelMetadata)
        and dcp_metadata.extend_gather_plan is not None
        # Per model, not per batch: never the draft model's layers.
        and not get_mla_dcp_backend(forward_context.get_attn_backend()).is_draft_worker
    )


def init_hif8_nextn_kv(attn, config, quant_config):
    # A BF16 draft block may still have independently calibrated FA scales.
    if attn.quant_config is None:
        init_modelslim_mla_kv(
            attn,
            f"model.layers.{config.num_hidden_layers}.self_attn",
            kv_config=quant_config,
        )


def init_modelslim_mla_kv(m: "DeepseekV2AttentionMLA", prefix: str, *, kv_config=None):
    quant_config = m.quant_config if kv_config is None else kv_config
    if quant_config is None or quant_config.get_name() != "modelslim":
        return
    if m.use_dsa and getattr(quant_config, "requested_kv_cache_dtype", None) != "hif8":
        return
    scheme = quant_config.init_kv_cache(
        m.attn_mqa,
        prefix,
        kv_lora_rank=m.kv_lora_rank,
        qk_rope_head_dim=m.qk_rope_head_dim,
    )
    if scheme is not None:
        m.attn_mha.scheme = scheme
        if m.use_dsa and m.attn_mqa_for_dsa_token_shard is not None:
            # Token-sharded prefill uses the same layer scales as decode.
            m.attn_mqa_for_dsa_token_shard.scheme = scheme


# region MHA
def forward_mha_prepare_npu(
    m: "DeepseekV2AttentionMLA",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    zero_allocator: "BumpAllocator",
    input_on_attn_tp_slices: bool,
):
    kv_quant_scheme = getattr(m.attn_mqa, "scheme", None)
    if m.q_lora_rank is not None:
        q, latent_cache = (
            get_attn_tp_context()
            .fetch_qkv_latent()
            .split(
                [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim],
                dim=-1,
            )
        )

        # DSA Indexer: cache quantized keys, auto-skip topk for sequences <= dsa_index_topk

        if m.use_dsa:
            q_lora = m.q_a_layernorm(q)
            q = m.q_b_proj(q_lora)[0].view(-1, m.num_local_heads, m.qk_head_dim)
            _ = m.indexer(
                x=hidden_states,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=m.layer_id,
                return_indices=False,
            )

        else:
            q = m.q_a_layernorm(q)
            if _use_ag_after_qlora and input_on_attn_tp_slices:
                q = scattered_to_tp_attn_full(q, forward_batch)
                latent_cache = scattered_to_tp_attn_full(latent_cache, forward_batch)
            q = m.q_b_proj(q)[0].view(-1, m.num_local_heads, m.qk_head_dim)

    else:
        q = m.q_proj(hidden_states)[0].view(-1, m.num_local_heads, m.qk_head_dim)
        latent_cache = m.kv_a_proj_with_mqa(hidden_states)[0]

    _, q_pe = q.split([m.qk_nope_head_dim, m.qk_rope_head_dim], dim=-1)
    kv_a, _ = latent_cache.split([m.kv_lora_rank, m.qk_rope_head_dim], dim=-1)
    latent_cache = latent_cache.unsqueeze(1)

    if m.use_deepseek_yarn_rope:
        B, S = q.shape[0], 1
        cos, sin = m.rotary_emb.get_cos_sin_cache(
            positions, hidden_states.dtype, offsets=None
        )
        q_pe = interleave_rope(
            q_pe.reshape(B, -1, S, m.qk_rope_head_dim),
            cos,
            sin,
        )
        q_pe = q_pe.reshape(B, -1, m.qk_rope_head_dim)

        ckv_cache, k_rope_cache = get_token_to_kv_pool().get_kv_buffer(m.layer_id)
        _, _, k_pe, kv_a = kv_rmsnorm_rope_cache(
            latent_cache.view(-1, 1, 1, m.kv_lora_rank + m.qk_rope_head_dim),  # bnsd
            m.kv_a_layernorm.weight,
            cos,
            sin,
            forward_batch.out_cache_loc.to(torch.int64),
            k_rope_cache,
            ckv_cache,
            k_rope_scale=None,
            c_kv_scale=(
                kv_quant_scheme.k_inv_scale.view(1)
                if kv_quant_scheme is not None
                else None
            ),
            k_rope_offset=None,
            c_kv_offset=None,
            epsilon=m.kv_a_layernorm.variance_epsilon,
            cache_mode="PA_NZ" if is_fia_nz() else "PA_BNSD",
            is_output_kv=True,
        )  # adapter NZ

        k_pe = k_pe.reshape(B, -1, m.qk_rope_head_dim)
    else:
        kv_a = m.kv_a_layernorm(kv_a)
        k_pe = latent_cache[:, :, m.kv_lora_rank :]
        if m.rotary_emb is not None:
            q_pe, k_pe = m.rotary_emb(positions, q_pe, k_pe)
        # this is for model kimi-vl-a3B-instruct
        get_token_to_kv_pool().set_kv_buffer(
            m.attn_mqa if kv_quant_scheme is not None else m,
            forward_batch.out_cache_loc,
            kv_a.unsqueeze(1),
            k_pe,
        )

    q[..., m.qk_nope_head_dim :] = q_pe

    kv = m.kv_b_proj(kv_a)[0]
    kv = kv.view(-1, m.num_local_heads, m.qk_nope_head_dim + m.v_head_dim)
    k_nope = kv[..., : m.qk_nope_head_dim]
    v = kv[..., m.qk_nope_head_dim :]

    k = m._concat_and_cast_mha_k(k_nope, k_pe, forward_batch)
    return q, k, v, forward_batch


def forward_mha_core_npu(
    m: "DeepseekV2AttentionMLA",
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forward_batch: "ForwardBatch",
    # Gated attention (Ling-V3 / BailingMoeV3): the subclass appends its gate
    # to inner_state, so every *_core dispatched from forward_core takes it as
    # a trailing arg. None everywhere else.
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    attn_output = m.attn_mha(q, k, v, forward_batch, save_kv_cache=False)
    attn_output = attn_output.reshape(-1, m.num_local_heads * m.v_head_dim)
    if gate is not None:
        attn_output = m._apply_gated(attn_output, gate)
    output, _ = m.o_proj(attn_output)
    return output


# endregion


# region MLA
def _dcp_q_mode(m, forward_batch):
    backend = get_mla_dcp_backend(forward_context.get_attn_backend())
    partial = backend.uses_dcp_partial_attention(forward_batch)
    replicate = (
        partial
        and m.w_kc_qrep is not None
        and m.is_dcp_q_replicate_phase(forward_batch)
    )
    return partial, replicate


def _project_q(m, x, replicate):
    if replicate:
        return m.q_b_proj_replicated_forward(x)
    proj = m.q_b_proj if m.q_lora_rank is not None else m.q_proj
    return proj(x)[0].view(-1, m.num_local_heads, m.qk_head_dim)


def forward_mla_prepare_npu(
    m: "DeepseekV2AttentionMLA",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    zero_allocator: "BumpAllocator",
    input_on_attn_tp_slices: bool,
):
    kv_quant_scheme = getattr(m.attn_mqa, "scheme", None)
    q_descale = None
    partial, replicate = _dcp_q_mode(m, forward_batch)
    if is_mla_preprocess_enabled():
        if not hasattr(m, "mla_preprocess"):
            m.mla_preprocess = NPUFusedMLAPreprocess(
                m.fused_qkv_a_proj_with_mqa,
                m.q_a_layernorm,
                m.kv_a_layernorm,
                m.q_b_proj,
                m.w_kc,
                m.rotary_emb,
                m.layer_id,
                m.num_local_heads,
                m.qk_nope_head_dim,
                m.qk_rope_head_dim,
                m.v_head_dim,
                kv_quant_scheme=kv_quant_scheme,
            )
        outputs, q_descale = m.mla_preprocess.forward(
            positions,
            hidden_states,
            forward_batch,
            zero_allocator,
            return_q_descale=True,
        )
        q_pe, k_pe, q_nope_out, k_nope = outputs[:4]
        topk_indices = None
    else:
        q_lora = None
        if m.q_lora_rank is not None:
            qkv_latent = get_attn_tp_context().fetch_qkv_latent()
            if _use_ag_after_qlora and input_on_attn_tp_slices:
                q, latent_cache = qkv_latent.split(
                    [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim],
                    dim=-1,
                )
                k_nope = latent_cache[..., : m.kv_lora_rank]

                q = m.q_a_layernorm(q)
                q = scattered_to_tp_attn_full(q, forward_batch)
                latent_cache = scattered_to_tp_attn_full(latent_cache, forward_batch)

                k_nope = m.kv_a_layernorm(k_nope).unsqueeze(1)
                k_pe = latent_cache[..., m.kv_lora_rank :].unsqueeze(1)
            else:
                if (
                    qkv_latent.shape[0] < 65536
                    and not dsa_use_prefill_cp(forward_batch)
                    and not getattr(m, "_disable_npu_fused_split_qk_norm", False)
                ):
                    q, k_nope, k_pe = fused_split_qk_norm(
                        qkv_latent,
                        m.q_a_layernorm,
                        m.kv_a_layernorm,
                        m.q_lora_rank,
                        m.kv_lora_rank,
                        m.qk_rope_head_dim,
                        eps=m.q_a_layernorm.variance_epsilon,
                    )
                else:
                    # The fused split+RMSNorm kernel is not numerically equivalent
                    # on Ascend. Keep the unfused path for models that opt out.
                    q, latent_cache = qkv_latent.split(
                        [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim],
                        dim=-1,
                    )
                    k_nope = latent_cache[..., : m.kv_lora_rank]

                    q = m.q_a_layernorm(q)

                    k_nope = m.kv_a_layernorm(k_nope).unsqueeze(1)
                    k_pe = latent_cache[..., m.kv_lora_rank :].unsqueeze(1)

            # q_lora needed by indexer
            if m.use_dsa:
                q_lora = q

            q = _project_q(m, q, replicate)
        else:
            q = _project_q(m, hidden_states, replicate)
            latent_cache = m.kv_a_proj_with_mqa(hidden_states)[0]
            k_nope = latent_cache[..., : m.kv_lora_rank]
            k_nope = m.kv_a_layernorm(k_nope).unsqueeze(1)
            k_pe = latent_cache[..., m.kv_lora_rank :].unsqueeze(1)

        q_nope, q_pe = q.split([m.qk_nope_head_dim, m.qk_rope_head_dim], dim=-1)

        w_kc = m.w_kc_qrep if replicate else m.w_kc
        q_nope_out = torch.bmm(q_nope.transpose(0, 1), w_kc)

        q_nope_out = q_nope_out.transpose(0, 1)

        if m.rotary_emb is not None:
            q_pe, k_pe = m.rotary_emb(positions, q_pe, k_pe)

        if dsa_use_prefill_cp(forward_batch):
            # support allgather+rerrange
            k_nope, k_pe = m.rebuild_cp_kv_cache(
                latent_cache, forward_batch, k_nope, k_pe
            )
        topk_indices = None
        if q_lora is not None:
            topk_indices = m.indexer(
                x=hidden_states,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=m.layer_id,
            )

        if kv_quant_scheme is not None:
            q_nope_out, q_descale = kv_quant_scheme.quantize_query(q_nope_out)
            q_pe = (q_pe.float() / (q_descale * kv_quant_scheme.k_scale)).to(
                torch.bfloat16
            )

    if partial and not replicate:
        q_nope_out, q_pe = dcp_comm.all_gather_q_for_mla_decode(q_nope_out, q_pe)

    return (
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        q_descale,
    )


def forward_mla_core_npu(
    m: "DeepseekV2AttentionMLA",
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    q_nope_out: torch.Tensor,
    k_nope: torch.Tensor,
    forward_batch: "ForwardBatch",
    zero_allocator: "BumpAllocator",
    positions: torch.Tensor,
    topk_indices: torch.Tensor,
    q_descale: Optional[torch.Tensor],
    # Gated attention (Ling-V3 / BailingMoeV3): the subclass appends its gate
    # to inner_state, so every *_core dispatched from forward_core takes it as
    # a trailing arg. None everywhere else.
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    attn_kwargs = dict(topk_indices=topk_indices) if topk_indices is not None else {}
    if getattr(m.attn_mqa, "scheme", None) is not None:
        attn_kwargs["q_descale"] = q_descale
    backend = get_mla_dcp_backend(forward_context.get_attn_backend())
    attn_output = forward_mla_attention_npu(
        m,
        backend,
        forward_batch,
        q_nope_out,
        k_nope,
        q_pe,
        k_pe,
        **attn_kwargs,
    )

    attn_bmm_output = batch_matmul_transpose(attn_output.contiguous(), m.w_vc)

    attn_bmm_output = attn_bmm_output.reshape(-1, m.num_local_heads * m.v_head_dim)
    if gate is not None:
        attn_bmm_output = m._apply_gated(attn_bmm_output, gate)
    output, _ = m.o_proj(attn_bmm_output)

    return output


# endregion


# region DSA
def _apply_interleaved_rope_with_half_output(rotary_emb, positions, q_pe, k_pe):
    """Apply RoPE to interleaved Q/K and return half-layout outputs."""
    rotary_emb.get_cos_sin_with_position(positions)
    cos = rotary_emb.position_cos.to(device=q_pe.device, dtype=q_pe.dtype).view(
        -1, 1, 1, q_pe.shape[-1]
    )
    sin = rotary_emb.position_sin.to(device=q_pe.device, dtype=q_pe.dtype).view(
        -1, 1, 1, q_pe.shape[-1]
    )
    q_pe = interleave_rope(q_pe.unsqueeze(2), cos, sin).squeeze(2)
    k_pe = interleave_rope(k_pe.unsqueeze(2), cos, sin).squeeze(2)
    return q_pe, k_pe


def _apply_local_qk_rope(rotary_emb, cos_sin, q_pe, k_pe):
    """Rotate q_pe/k_pe with one fused QK RoPE call on explicit cos_sin rows.

    ``cos_sin`` is the preselected per-row table (this rank's local slice, or
    the full batch padded to ``num_tokens_pad``), so a token-sharded query is
    rotated with its own rows instead of the persistent ``sin_cos_cache``,
    which always spans the whole batch. ``positions`` arrive unpadded on this
    stack while the activations are padded, so callers pad the table first.
    """
    if fused_rope_qk_mqa is not None and q_pe.shape[0] < 65535:
        return fused_rope_qk_mqa(
            q_pe, k_pe, cos_sin, rotary_emb.rotary_dim, rotary_emb.is_neox_style
        )
    cos, sin = cos_sin.chunk(2, dim=-1)
    q_rot = rotary_emb._apply_rotary_emb_wrapped(
        q_pe[..., : rotary_emb.rotary_dim], cos, sin, rotary_emb.is_neox_style
    )
    k_rot = rotary_emb._apply_rotary_emb_wrapped(
        k_pe[..., : rotary_emb.rotary_dim], cos, sin, rotary_emb.is_neox_style
    )
    q_pe = torch.cat([q_rot, q_pe[..., rotary_emb.rotary_dim :]], dim=-1)
    k_pe = torch.cat([k_rot, k_pe[..., rotary_emb.rotary_dim :]], dim=-1)
    return q_pe, k_pe


def forward_dsa_prepare_npu(
    m: "DeepseekV2AttentionMLA",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    zero_allocator: "BumpAllocator",
    input_on_attn_tp_slices: bool,
    prev_topk_indices: torch.Tensor = None,
):
    dynamic_scale = None
    # Resolved here so the core can read the cached plan back.
    shard_plan = get_dsa_token_shard_plan(forward_batch)
    # Prime the first packed prefix before QKV and indexer work is issued.
    if _dsa_dcp_extend_gathers_kv(forward_batch):
        metadata = forward_batch.attn_dcp_metadata
        if isinstance(metadata.extend_gather_plan, DcpPackedReadPlan):
            _dcp_gather_prefetcher_get().prime(m, metadata, metadata.extend_gather_plan)
    mla_preprocess_used = (
        is_mla_preprocess_enabled()
        and getattr(m.attn_mqa, "scheme", None) is None
        and not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
        and not get_mla_dcp_backend(
            forward_context.get_attn_backend()
        ).kv_cache_is_mxfp4
    )
    partial, replicate = _dcp_q_mode(m, forward_batch)
    if mla_preprocess_used:
        (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            q_lora,
            forward_batch,
            zero_allocator,
            positions,
            dynamic_scale,
        ) = npu_mla_preprocess(
            m, hidden_states, positions, forward_batch, zero_allocator
        )
    else:
        stream_qb_wkc = qb_wkc_stream_enabled(m, shard_plan, forward_batch)
        # The boundary recorded at layer entry whether it skipped its ATTN_TP
        # hidden-states gather (DeepseekV2DecoderLayer.forward), after checking
        # every condition this predicate used to re-derive from widths. Trust
        # it: with positions arriving unpadded, the width checks can disagree
        # with each other and slice the local rows a second time.
        pre_sharded_by_tokens = (
            stream_qb_wkc
            and shard_plan is not None
            and getattr(forward_batch, "npu_dsa_token_sharded_input", False)
        )
        w_qb = s_qb = w_kc = None
        if stream_qb_wkc:
            prefetcher = get_qb_wkc_prefetcher()
            prefetcher.prime(m, forward_batch)
            w_qb, s_qb, w_kc = prefetcher.take(m)

        def _project_q_b(q_in: torch.Tensor) -> torch.Tensor:
            if stream_qb_wkc:
                if s_qb is not None:
                    # MXFP8: quantize the local query rows and run the full-head
                    # quantized matmul on the gathered native-layout weight.
                    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                        _npu_w8a8_mxfp8_quant_matmul,
                    )

                    qx, input_scale = npu_quant_ops.dynamic_mx_quant(
                        q_in.reshape(-1, q_in.shape[-1]),
                        dst_type=torch.float8_e4m3fn,
                    )
                    out = _npu_w8a8_mxfp8_quant_matmul(
                        qx, w_qb, s_qb, input_scale, torch.bfloat16
                    )
                    return out.view(-1, m.num_heads, m.qk_head_dim)
                return torch.nn.functional.linear(q_in, w_qb).view(
                    -1, m.num_heads, m.qk_head_dim
                )
            # Preserve the DCP q-replicate path when not streaming.
            return _project_q(m, q_in, replicate)

        def _q_b_input(q_lora: torch.Tensor) -> torch.Tensor:
            if stream_qb_wkc:
                if pre_sharded_by_tokens:
                    return q_lora
                return dsa_token_shard_slice(q_lora, shard_plan)
            return q_lora

        fused_qkv_a_proj_out = m.fused_qkv_a_proj_with_mqa(hidden_states)[0]
        # NoPE layers (skip_rope=True, rotary_emb=None; Kimi K2/K3, GLM-5.3
        # Flash) take the unfused split path, like the MLA prepare does.
        if m.rotary_emb is None or m.rotary_emb.is_neox_style:
            q, latent_cache = fused_qkv_a_proj_out.split(
                [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim], dim=-1
            )
            # overlap qk norm
            q = m.q_a_layernorm(q)
            if _use_ag_after_qlora and input_on_attn_tp_slices:
                q = scattered_to_tp_attn_full(q, forward_batch)
                latent_cache = scattered_to_tp_attn_full(latent_cache, forward_batch)
            q_lora = q.clone()  # required for topk_indices

            q_event = None
            if m.alt_stream is not None:
                m.alt_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(m.alt_stream):
                    q = _project_q_b(_q_b_input(q_lora))
                    q_event = m.alt_stream.record_event()
            else:
                q = _project_q_b(_q_b_input(q_lora))

            k_nope, k_pe = latent_cache.unsqueeze(1).split(
                [m.kv_lora_rank, m.qk_rope_head_dim], dim=-1
            )
            k_nope = m.kv_a_layernorm(k_nope)
            if q_event is not None:
                forward_stream = torch.npu.current_stream()
                forward_stream.wait_event(q_event)
                # The split and projection below read the auxiliary-stream query.
                q.record_stream(forward_stream)
        else:
            if (
                fused_qkv_a_proj_out.shape[0] < 65535
                and not dsa_use_prefill_cp(forward_batch)
                and not getattr(m, "_disable_npu_fused_split_qk_norm", False)
            ):
                q_lora, k_nope, k_pe = fused_split_qk_norm(
                    fused_qkv_a_proj_out,
                    m.q_a_layernorm,
                    m.kv_a_layernorm,
                    m.q_lora_rank,
                    m.kv_lora_rank,
                    m.qk_rope_head_dim,
                    eps=m.q_a_layernorm.variance_epsilon,
                )
            else:
                # Keep the numerically validated unfused path for models that
                # explicitly opt out of the fused split and RMSNorm kernel.
                q, latent_cache = fused_qkv_a_proj_out.split(
                    [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim], dim=-1
                )
                # overlap qk norm
                q = m.q_a_layernorm(q)

                q_lora = q.clone()  # required for topk_indices
                k_nope, k_pe = latent_cache.unsqueeze(1).split(
                    [m.kv_lora_rank, m.qk_rope_head_dim], dim=-1
                )
                k_nope = m.kv_a_layernorm(k_nope)
            q = _project_q_b(_q_b_input(q_lora))

        q_nope, q_pe = q.split([m.qk_nope_head_dim, m.qk_rope_head_dim], dim=-1)
        if stream_qb_wkc:
            q_nope_out = TokenShardedDsaQuery(
                batch_matmul_transpose(q_nope.contiguous(), w_kc, impl="torch_npu")
            )
            prefetcher.release(m)
        else:
            w_kc = m.w_kc_qrep if replicate else m.w_kc
            q_nope_out = batch_matmul_transpose(q_nope, w_kc, impl="torch_npu")

        # NoPE layers (skip_rope=True, rotary_emb=None) skip rope entirely,
        # mirroring the None guard in forward_mla_prepare_npu.
        rope_sharded = (
            pre_sharded_by_tokens or stream_qb_wkc
        ) and m.rotary_emb is not None
        if rope_sharded:
            # positions arrive unpadded on this stack while the activations are
            # padded to num_tokens_pad. Build this batch's rope table at the full
            # padded width (pad rows are masked downstream) and this rank's local
            # slice, so a token-sharded query is rotated with its own rows rather
            # than the persistent whole-batch sin_cos_cache.
            if positions.shape[0] < shard_plan.num_tokens_pad:
                positions_full = torch.cat(
                    [
                        positions,
                        positions.new_zeros(
                            shard_plan.num_tokens_pad - positions.shape[0]
                        ),
                    ]
                )
            else:
                positions_full = positions
            cos_sin_full = m.rotary_emb.cos_sin_cache.index_select(0, positions_full)
            cos_sin_local = cos_sin_full[
                shard_plan.local_start : shard_plan.local_end_with_pad
            ]
        if (
            is_mla_preprocess_enabled()
            and m.rotary_emb is not None
            and not m.rotary_emb.is_neox_style
        ):
            # Match the half-layout RoPE outputs used by MLA preprocessing.
            if pre_sharded_by_tokens:
                q_pe, k_pe = _apply_interleaved_rope_with_half_output(
                    m.rotary_emb,
                    dsa_token_shard_slice(positions, shard_plan),
                    q_pe,
                    k_pe,
                )
            elif stream_qb_wkc:
                # q_pe is this rank's rows; k_pe is full width. Rotate each
                # with its own rows.
                q_pe = _apply_interleaved_rope_with_half_output(
                    m.rotary_emb,
                    dsa_token_shard_slice(positions, shard_plan),
                    q_pe,
                    q_pe,
                )[0]
                _, k_pe = _apply_interleaved_rope_with_half_output(
                    m.rotary_emb, positions_full, k_pe, k_pe
                )
            else:
                q_pe, k_pe = _apply_interleaved_rope_with_half_output(
                    m.rotary_emb, positions, q_pe, k_pe
                )
        else:
            if m.rotary_emb is not None:
                if m.layer_id == get_token_to_kv_pool().start_layer:
                    # This table is shared process-wide (get_rope cache) and
                    # read via hasattr by base.forward_npu, which then ignores
                    # the positions argument. Write it at the padded width so
                    # token-sharded / padded consumers see matching rows.
                    m.rotary_emb.sin_cos_cache = (
                        m.rotary_emb.cos_sin_cache.index_select(
                            0, positions_full if rope_sharded else positions
                        )
                    )
                if pre_sharded_by_tokens:
                    # q_pe and k_pe are both this rank's rows.
                    q_pe, k_pe = _apply_local_qk_rope(
                        m.rotary_emb, cos_sin_local, q_pe, k_pe
                    )
                elif stream_qb_wkc:
                    # q_pe is this rank's rows; k_pe is full width.
                    q_pe = _apply_local_qk_rope(
                        m.rotary_emb, cos_sin_local, q_pe, q_pe
                    )[0]
                    _, k_pe = _apply_local_qk_rope(
                        m.rotary_emb, cos_sin_full, k_pe, k_pe
                    )
                else:
                    q_pe, k_pe = m.rotary_emb(positions, q_pe, k_pe)

        if pre_sharded_by_tokens:
            # k was computed on this rank's rows; gather it to full width now
            # that rope is applied (only the narrow KV latent crosses the wire).
            kv = dsa_token_shard_gather_tokens(
                torch.cat((k_nope, k_pe), dim=-1).squeeze(1), shard_plan
            )
            k_nope, k_pe = kv.split((m.kv_lora_rank, m.qk_rope_head_dim), dim=-1)
            k_nope = k_nope.unsqueeze(1)
            k_pe = k_pe.unsqueeze(1)

        if dsa_use_prefill_cp(forward_batch):
            # support allgather+rerrange
            k_nope, k_pe = m.rebuild_cp_kv_cache(
                latent_cache, forward_batch, k_nope, k_pe
            )

    if not m.skip_topk or (m.is_nextn and prev_topk_indices is None):
        topk_indices = m.indexer(
            hidden_states,
            q_lora,
            positions,
            forward_batch,
            m.layer_id,
            input_on_attn_tp_slices,
            dynamic_scale,
        )
        # DSA layers that skip the indexer reuse ``prev_topk_indices``. Remap
        # only when a fresh global top-k is produced so shared-index layers do
        # not repeat the same DCP partitioning work.
        if partial:
            parallel = runtime_context.get_parallel()
            topk_indices = dcp_layout.remap_dcp_sparse_indices(
                topk_indices,
                parallel.attn_dcp_size,
                parallel.attn_dcp_rank,
            )
    else:
        topk_indices = prev_topk_indices

    if partial and not replicate:
        q_nope_out, q_pe = dcp_comm.all_gather_q_for_mla_decode(q_nope_out, q_pe)

    topk_indices = maybe_capture_indexer_topk(m.layer_id, topk_indices)

    return (
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        topk_indices,
        forward_batch,
        zero_allocator,
        positions,
        mla_preprocess_used,
    )


def prepare_dcp_extend_metadata_npu(
    m, kv_cache_dtype, seq_lens_sum, extend_prefix_lens_cpu, **planner_kwargs
) -> Optional[NPUDecodeContextParallelMetadata]:
    """DCP metadata for a DSA extend that gathers the prefix KV, else None.

    NPU decode and short-tail extends gather the query and read rank-local
    metadata off the attention backend instead.
    """
    backend = get_mla_dcp_backend(forward_context.get_attn_backend())
    # Draft KV is replicated and never uses this target KV gather plan.
    if backend.is_draft_worker:
        return None

    # The gathered-KV operator path is bf16/fp16 only; any other KV dtype keeps
    # the query gather rather than raising there.
    if not getattr(m, "use_dsa", False) or kv_cache_dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        return None
    pool = getattr(backend, "token_to_kv_pool", None)
    # The gathered operator reads separate latent and RoPE buffers.
    if getattr(pool, "dsa_kv_cache_store_fp8", False) or not m.config.qk_rope_head_dim:
        return None
    parallel = runtime_context.get_parallel()
    prefix_sum = sum(int(p) for p in extend_prefix_lens_cpu)
    if not dcp_extend_gathers_kv(
        [prefix_sum],
        [seq_lens_sum - prefix_sum],
        m.config.num_attention_heads * parallel.attn_dcp_size // parallel.attn_tp_size,
        m.config.kv_lora_rank,
        m.config.qk_rope_head_dim,
        kv_cache_dtype.itemsize,
    ):
        return None
    metadata = prepare_decode_context_parallel_metadata(
        kv_cache_dtype=kv_cache_dtype,
        seq_lens_sum=seq_lens_sum,
        extend_prefix_lens_cpu=extend_prefix_lens_cpu,
        **planner_kwargs,
        # Target KV is token-interleaved. The gather reuses its own buffers
        # rather than a context-sized dcp_kv_buffer per forward.
        allocate_kv_buffer=False,
    )
    if metadata is None:
        return None
    # The gather plan needs extend_seq_lens_cpu, so the backend fills it in.
    return NPUDecodeContextParallelMetadata(
        **{f.name: getattr(metadata, f.name) for f in fields(metadata)},
        extend_crop_free=dcp_extend_crop_free(
            extend_prefix_lens_cpu,
            get_dsa_index_topk(m.config),
        ),
    )


def _pad_dcp_extend_send(shards: torch.Tensor, plan) -> torch.Tensor:
    """Lay this rank's per-request shards out at their padded send offsets."""
    # Zeroed: no rank reads the pad rows, but they still cross the collective.
    send = shards.new_zeros((plan.send_rows, *shards.shape[1:]))
    src = dst = 0
    for local_len, padded_len in zip(plan.local_lens, plan.padded_lens):
        send[dst : dst + local_len] = shards[src : src + local_len]
        src += local_len
        dst += padded_len
    return send


class _DcpGatherPrefetcher:
    """Gather packed prefixes on a side stream into two layer-parity slots."""

    def __init__(self) -> None:
        self.stream = torch.npu.Stream(priority=0)
        # HCCL's default wait enqueues a dependency on the current NPU stream.
        # With blocking wait enabled, prefetch would stall the host before it
        # can enqueue the layer's compute. Gather on demand in that mode.
        # Match ProcessGroupHCCL's getCvarBool aliases and variable precedence.
        blocking_wait = os.getenv("TORCH_HCCL_BLOCKING_WAIT")
        if blocking_wait is None:
            blocking_wait = os.getenv("HCCL_BLOCKING_WAIT", "0")
        blocking_wait_enabled = blocking_wait.lower() in ("1", "true", "t", "yes", "y")
        self.prefetch = not (blocking_wait_enabled or is_tbo_enabled())

    def _gather_prefix(self, m, metadata, plan, layer_id):
        slot = layer_id % 2
        pool = get_token_to_kv_pool()
        compute_stream = torch.npu.current_stream()
        # The previous reader of this slot and the prefix's pool writes must
        # finish before the side stream reuses the storage.
        self.stream.wait_stream(compute_stream)
        with torch.npu.stream(self.stream):
            read_kwargs = (
                {}
                if layer_id == m.attn_mqa.layer_id
                else {"layer_id_override": layer_id}
            )
            send_nope, send_rope = pool.get_mla_kv_buffer(
                m.attn_mqa, metadata.dcp_local_prefix_kv_indices, **read_kwargs
            )
            parallel = get_parallel()
            send_nope = _pad_dcp_packed_send(send_nope, plan, parallel.dcp_rank)
            send_rope = _pad_dcp_packed_send(send_rope, plan, parallel.dcp_rank)
            out_nope = dcp_extend_gather_buffer(
                f"packed_latent_{slot}", send_nope, plan.rows
            )
            out_rope = dcp_extend_gather_buffer(
                f"packed_rope_{slot}", send_rope, plan.rows
            )
            dcp_issue_gather_chunks(parallel.dcp_group, out_nope, send_nope, plan)
            dcp_issue_gather_chunks(parallel.dcp_group, out_rope, send_rope, plan)
            ready = self.stream.record_event()
        return layer_id, out_nope, out_rope, ready

    def prime(self, m, metadata, plan) -> None:
        if self.prefetch and not metadata.packed_started:
            metadata.packed_pending = self._gather_prefix(m, metadata, plan, m.layer_id)
            metadata.packed_started = True

    def take(self, m, metadata, plan, k_nope, k_pe):
        pending = metadata.packed_pending
        if pending is None or pending[0] != m.layer_id:
            pending = self._gather_prefix(m, metadata, plan, m.layer_id)
        metadata.packed_started = True
        metadata.packed_pending = None
        _, out_nope, out_rope, ready = pending
        compute_stream = torch.npu.current_stream()
        compute_stream.wait_event(ready)
        # Slot allocations belong to the side stream. A later resize may drop
        # the buffer's cached reference while attention still holds its data.
        out_nope.record_stream(compute_stream)
        out_rope.record_stream(compute_stream)
        _write_packed_extend_tail(out_nope, out_rope, k_nope, k_pe, plan)

        if self.prefetch:
            pool = get_token_to_kv_pool()
            k_buffer = getattr(pool, "k_buffer", None)
            next_layer = m.layer_id + 1
            # Only prefetch through direct pools with a complete local layer
            # range. Routed or layer-split pools read on demand.
            if (
                k_buffer is not None
                and len(k_buffer) == pool.layer_num
                and next_layer < pool.start_layer + pool.layer_num
            ):
                metadata.packed_pending = self._gather_prefix(
                    m, metadata, plan, next_layer
                )
        return out_nope, out_rope


_dcp_gather_prefetcher: Optional[_DcpGatherPrefetcher] = None


def _dcp_gather_prefetcher_get() -> _DcpGatherPrefetcher:
    global _dcp_gather_prefetcher
    if _dcp_gather_prefetcher is None:
        _dcp_gather_prefetcher = _DcpGatherPrefetcher()
    return _dcp_gather_prefetcher


def _write_packed_extend_tail(
    out_nope: torch.Tensor,
    out_rope: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    plan: "DcpPackedReadPlan",
) -> None:
    """This chunk's own KV, after the gathered prefix. Not gathered: identical
    on every rank.

    ``k_nope`` can be WIDER than the request's token count (the batch is padded
    to a multiple of attn_tp_size), so take only the first plan.extend_len rows.
    The operator is given true query lengths, so it never reads a padded query
    row, and a real query's top-k only names positions below prefix+extend.
    """
    n = plan.extend_len
    assert k_nope.shape[0] >= n, (
        f"DCP packed read: this chunk's KV has {k_nope.shape[0]} rows but the "
        f"plan expects at least {n}. The plan comes from extend_seq_lens_cpu; "
        "if the batch is now NARROWER than that, the two no longer describe "
        "the same forward."
    )
    out_nope[plan.gathered_rows :] = k_nope[:n]
    out_rope[plan.gathered_rows :] = k_pe[:n]


def _pad_dcp_packed_send(
    shards: torch.Tensor, plan: "DcpPackedReadPlan", dcp_rank: int
) -> torch.Tensor:
    """Pad this rank's page-interleaved prefix to the collective's send size."""
    local_len = plan.local_lens[dcp_rank]
    assert shards.shape[0] == local_len, (
        f"DCP packed read: rank {dcp_rank} holds {shards.shape[0]} prefix rows "
        f"but the plan computes {local_len} from prefix_len={plan.prefix_len} "
        f"over {plan.dcp_size} ranks"
    )
    if local_len == plan.send_rows:
        return shards.contiguous()
    send = shards.new_zeros((plan.send_rows, *shards.shape[1:]))
    send[:local_len] = shards[:local_len]
    return send


def _dcp_gather_extend_kv_npu(
    m: "DeepseekV2AttentionMLA",
    metadata: NPUDecodeContextParallelMetadata,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Materialise each request's FULL prefix+extend KV, for one layer.

    The result is one contiguous run per request, which the operator needs under
    the non-paged layout -- so not ``all_gather_kv_cache_for_mla_extend``, which
    groups all prefixes then all extends. Only the prefix crosses the wire: this
    chunk's own KV is already on every rank.

    Output and scratch are reused buffers: a moving context-sized allocation
    makes ranks free and refill out of step and stalls the collectives for
    minutes. The keys travel separately because the operator takes them apart.
    """
    parallel = runtime_context.get_parallel()
    plan = metadata.extend_gather_plan
    total_rows = plan.pieces[-1].out_end if plan.pieces else 0
    out_nope = dcp_extend_gather_buffer("latent", k_nope, total_rows)
    out_rope = dcp_extend_gather_buffer("rope", k_pe, total_rows)
    scratches = [
        (
            dcp_extend_gather_buffer("latent_scratch", k_nope, plan.scratch_rows),
            k_nope,
        ),
        (
            dcp_extend_gather_buffer("rope_scratch", k_pe, plan.scratch_rows),
            k_pe,
        ),
    ]

    # Prefix rows only, so it reads nothing this forward wrote.
    sends = [None, None]
    if plan.send_rows:
        sends = list(
            get_token_to_kv_pool().get_mla_kv_buffer(
                m.attn_mqa, metadata.dcp_local_prefix_kv_indices
            )
        )
        if plan.local_lens != plan.padded_lens:
            # Served prefixes are cycle-aligned and need no padding; this is
            # the general case.
            sends = [_pad_dcp_extend_send(send, plan) for send in sends]

    # Every rank runs (or skips) the same collectives in the same order. Gather
    # and index_select stay INTERLEAVED per piece: pieces share one scratch, so
    # hoisting the gathers would let piece n+1 overwrite piece n unread.
    for piece in plan.pieces:
        gathered = (piece.send_end - piece.send_start) * parallel.dcp_size
        rows = gathered + piece.extend_end - piece.extend_start
        for out, (buf, own), send in zip((out_nope, out_rope), scratches, sends):
            if gathered:
                parallel.dcp_group.all_gather_into_tensor(
                    buf[:gathered], send[piece.send_start : piece.send_end]
                )
            scratch = buf[:rows]
            scratch[gathered:] = own[piece.extend_start : piece.extend_end]
            torch.index_select(
                scratch, 0, piece.index, out=out[piece.out_start : piece.out_end]
            )
    return out_nope, out_rope


def forward_dsa_core_npu(
    m: "DeepseekV2AttentionMLA",
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    q_nope_out: torch.Tensor,
    k_nope: torch.Tensor,
    topk_indices: torch.Tensor,
    forward_batch: "ForwardBatch",
    zero_allocator: "BumpAllocator",
    positions: torch.Tensor,
    mla_preprocess_used: bool,
    # Gated attention (Ling-V3 / BailingMoeV3): the subclass appends its gate
    # to inner_state, so every *_core dispatched from forward_core takes it as
    # a trailing arg. None everywhere else.
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # The backend's sparse operator reads this in place of the paged pool.
    dcp_gathers_kv = _dsa_dcp_extend_gathers_kv(forward_batch)
    dcp_metadata = forward_batch.attn_dcp_metadata
    attn_topk_indices = topk_indices
    if dcp_gathers_kv:
        gather_plan = dcp_metadata.extend_gather_plan
        if isinstance(gather_plan, DcpPackedReadPlan):
            assert topk_indices is not None
            cached = dcp_metadata.packed_topk
            if cached is None or cached[0] is not topk_indices:
                cached = topk_indices, remap_topk_to_packed(topk_indices, gather_plan)
                dcp_metadata.packed_topk = cached
            attn_topk_indices = cached[1]
            dcp_metadata.extend_kv = _dcp_gather_prefetcher_get().take(
                m, dcp_metadata, gather_plan, k_nope, k_pe
            )
        else:
            dcp_metadata.extend_kv = _dcp_gather_extend_kv_npu(
                m, dcp_metadata, k_nope, k_pe
            )
    backend = get_mla_dcp_backend(forward_context.get_attn_backend())
    # Under DCP, set only for an extend that gathers the KV: the plan refuses
    # the query gather, so a forward never takes both paths.
    dsa_token_shard_plan = get_dsa_token_shard_plan(forward_batch)
    pre_sharded = isinstance(q_nope_out, TokenShardedDsaQuery)
    if pre_sharded and dsa_token_shard_plan is None:
        raise RuntimeError("NPU DSA sharded query lost its token plan")
    if pre_sharded and k_nope.shape[0] != forward_batch.out_cache_loc.shape[0]:
        # The streaming path feeds activations padded to num_tokens_pad while
        # out_cache_loc covers real tokens only; the KV save scatters per loc
        # (the backend re-reads the pool for compute), so drop the pad tail.
        k_nope = k_nope[: forward_batch.out_cache_loc.shape[0]]
        k_pe = k_pe[: forward_batch.out_cache_loc.shape[0]]
    if dsa_token_shard_plan is None:
        attn_output = forward_mla_attention_npu(
            m,
            backend,
            forward_batch,
            q_nope_out.contiguous(),
            k_nope.contiguous(),
            q_pe.contiguous(),
            k_pe.contiguous(),
            save_kv_cache=not mla_preprocess_used,
            topk_indices=attn_topk_indices,
        )
    else:
        if topk_indices is None or m.attn_mqa_for_dsa_token_shard is None:
            raise RuntimeError(
                "DSA token-shard planned this forward but the layer is not set up for "
                f"it: attn_mqa_for_dsa_token_shard={m.attn_mqa_for_dsa_token_shard is not None}, "
                f"topk_indices={topk_indices is not None}"
            )
        if pre_sharded:
            # q_nope_out is already [rows, all_heads, kv_lora_rank]; restore_tokens
            # and the top-k width check need the pre-shard full batch width.
            dsa_token_shard_rows = dsa_token_shard_plan.num_tokens_pad
            q_nope_out = q_nope_out.query
        else:
            dsa_token_shard_rows = q_nope_out.shape[0]
            q_nope_out = dsa_token_shard_redistribute_heads(
                q_nope_out, dsa_token_shard_plan
            )
            q_pe = dsa_token_shard_redistribute_heads(q_pe, dsa_token_shard_plan)
        # A separate name is load-bearing: topk_indices is returned for the
        # next layer, and rebinding it would hand that a slice of a slice.
        topk_is_local = getattr(forward_batch, "npu_indexer_topk_is_local", None)
        if topk_is_local is None:
            # No indexer ran on this stage: a PP stage starting on a skip-top-k
            # layer reuses the previous stage's top-k on a fresh batch, and the
            # flag was set on that batch, not this one. Classify by width --
            # this rank's rows or the full batch -- because slicing a local
            # tensor again gives every rank the wrong rows with no shape error.
            if topk_indices.shape[0] == dsa_token_shard_plan.rows:
                topk_is_local = True
            elif topk_indices.shape[0] == dsa_token_shard_rows:
                topk_is_local = False
            else:
                raise RuntimeError(
                    f"DSA top-k carries {topk_indices.shape[0]} rows, neither "
                    f"this rank's {dsa_token_shard_plan.rows} nor the batch's "
                    f"{dsa_token_shard_rows}; refusing to guess its layout"
                )
            forward_batch.npu_indexer_topk_is_local = topk_is_local
        if topk_is_local:
            # Checked, not assumed: a full-width tensor here gives every rank
            # but 0 the wrong rows with no shape error.
            if topk_indices.shape[0] != dsa_token_shard_plan.rows:
                raise RuntimeError(
                    "top-k is marked local to this rank but carries "
                    f"{topk_indices.shape[0]} rows, not the plan's "
                    f"{dsa_token_shard_plan.rows}"
                )
        else:
            attn_topk_indices = dsa_token_shard_slice(
                attn_topk_indices, dsa_token_shard_plan
            )
        attn_output = m.attn_mqa_for_dsa_token_shard(
            q_nope_out.contiguous(),
            k_nope.contiguous(),
            k_nope.contiguous(),
            forward_batch,
            save_kv_cache=not mla_preprocess_used,
            q_rope=q_pe.contiguous(),
            k_rope=k_pe.contiguous(),
            topk_indices=attn_topk_indices,
        )
        attn_output = dsa_token_shard_restore_tokens(
            attn_output.reshape(dsa_token_shard_plan.rows, -1, m.kv_lora_rank),
            dsa_token_shard_plan,
            dsa_token_shard_rows,
        )
        attn_output = attn_output.view(-1, m.num_local_heads, m.kv_lora_rank)

    if dcp_gathers_kv:
        # So no later layer or forward reads a stale gather.
        dcp_metadata.extend_kv = None

    # DCP may already have projected the partials to the narrower V dimension.
    if attn_output.shape[-1] == m.kv_lora_rank:
        attn_output = batch_matmul_transpose(attn_output, m.w_vc, impl="torch_npu")
    attn_bmm_output = attn_output.reshape(-1, m.num_local_heads * m.v_head_dim)

    if gate is not None:
        attn_bmm_output = m._apply_gated(attn_bmm_output, gate)
    output, _ = m.o_proj(attn_bmm_output)
    if not m.next_skip_topk:
        return output, None
    else:
        return output, topk_indices


def npu_mla_preprocess(
    m: "DeepseekV2AttentionMLA",
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: "ForwardBatch",
    zero_allocator: "BumpAllocator",
):
    dynamic_scale = None
    if not hasattr(m, "mla_preprocess"):
        # Prefill bypasses this helper. Padded IDLE attention only reads the
        # row count, so it can reuse the decode head layout even on first use.
        replicate = m.w_kc_qrep is not None
        # Unquantized replicas store only the weight and reuse local layer metadata.
        q_b_proj = m.q_b_proj_qrep if m.q_b_proj_qrep is not None else m.q_b_proj
        m.mla_preprocess = NPUFusedMLAPreprocess(
            m.fused_qkv_a_proj_with_mqa,
            m.q_a_layernorm,
            m.kv_a_layernorm,
            q_b_proj,
            m.w_kc_qrep if replicate else m.w_kc,
            m.rotary_emb,
            m.layer_id,
            m.num_local_heads * m.dcp_size if replicate else m.num_local_heads,
            m.qk_nope_head_dim,
            m.qk_rope_head_dim,
            m.v_head_dim,
            m.quant_config,
            q_b_proj_qrep_weight=m.q_b_proj_qrep_weight,
        )
        if replicate and m.mla_preprocess.uses_mlaprolog():
            # MLAProlog now owns the ND replica until it packs the weight.
            m.q_b_proj_qrep_weight = None
        if (
            get_disagg().disaggregation_mode == "decode"
            and m.mla_preprocess.uses_mlaprolog()
            and m.mla_preprocess.weight_quant_mode != 2
            and m.w_kc is not None
        ):
            m.w_kc.untyped_storage().resize_(0)
    # MLAProlog returns q_lora; BF16 indexers need it recomputed below.
    if m.mla_preprocess.uses_mlaprolog():
        (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            q_lora,
            forward_batch,
            positions,
            dynamic_scale,
        ) = m.mla_preprocess.forward(
            positions, hidden_states, forward_batch, zero_allocator
        )
        if m.mla_preprocess.weight_quant_mode == 2 and m.indexer is not None:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                NPUW8A8Int8DynamicLinearMethod,
            )

            if not isinstance(
                getattr(m.indexer.wq_b.scheme, "kernel", None),
                NPUW8A8Int8DynamicLinearMethod,
            ):
                # BF16 indexers need q_lora before INT8 quantization.
                q = m.fused_qkv_a_proj_with_mqa(hidden_states)[0][..., : m.q_lora_rank]
                q_lora = m.q_a_layernorm(q)
                dynamic_scale = None
    else:
        if m.alt_stream is not None:
            mla_event = torch.npu.Event()
            mla_event.record()
            with torch.npu.stream(m.alt_stream):
                # alt stream waits for the completion of the event on the main stream to ensure data dependency is complete
                torch.npu.current_stream().wait_event(mla_event)
                (
                    q_pe,
                    k_pe,
                    q_nope_out,
                    k_nope,
                    forward_batch,
                    zero_allocator,
                    positions,
                ) = m.mla_preprocess.forward(
                    positions, hidden_states, forward_batch, zero_allocator
                )

            fused_qkv_a_proj_out = m.fused_qkv_a_proj_with_mqa(hidden_states)[0]
            q, _ = fused_qkv_a_proj_out.split(
                [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim], dim=-1
            )
            q_lora = m.q_a_layernorm(q)
            torch.npu.current_stream().wait_stream(m.alt_stream)
        else:
            (
                q_pe,
                k_pe,
                q_nope_out,
                k_nope,
                forward_batch,
                zero_allocator,
                positions,
            ) = m.mla_preprocess.forward(
                positions, hidden_states, forward_batch, zero_allocator
            )
            fused_qkv_a_proj_out = m.fused_qkv_a_proj_with_mqa(hidden_states)[0]
            q, _ = fused_qkv_a_proj_out.split(
                [m.q_lora_rank, m.kv_lora_rank + m.qk_rope_head_dim], dim=-1
            )
            q_lora = m.q_a_layernorm(q)

    return (
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        q_lora,
        forward_batch,
        zero_allocator,
        positions,
        dynamic_scale,
    )


# endregion
