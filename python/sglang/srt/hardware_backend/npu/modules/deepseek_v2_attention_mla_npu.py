import hashlib
import logging
import os
import weakref
from dataclasses import fields
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch
from sgl_kernel_npu.operators.matmul import batch_matmul_transpose
from sgl_kernel_npu.operators.mem_cache import kv_rmsnorm_rope_cache
from sgl_kernel_npu.operators.norm import fused_split_qk_norm
from sgl_kernel_npu.operators.rope import interleave_rope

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
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import scattered_to_tp_attn_full
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk
from sglang.srt.utils import print_info_once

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


def init_modelslim_mla_kv(m: "DeepseekV2AttentionMLA", prefix: str):
    quant_config = m.quant_config
    if quant_config is None or quant_config.get_name() != "modelslim" or m.use_dsa:
        return
    scheme = quant_config.init_kv_cache(
        m.attn_mqa,
        prefix,
        kv_lora_rank=m.kv_lora_rank,
        qk_rope_head_dim=m.qk_rope_head_dim,
    )
    if scheme is not None:
        m.attn_mha.scheme = scheme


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
class _NarrowDsaQuery(NamedTuple):
    latent: torch.Tensor
    original_rows: int


class RankLocalDsaOutput(NamedTuple):
    """Attention output kept on this rank's token rows with full hidden size.

    The FFN boundary consumes it with ``moe_input_attn_tp_sliced`` set, so the
    MegaMoE dispatcher receives each rank's local rows without the reverse
    token redistribution.
    """

    hidden_states: torch.Tensor


def a3_local_output_weight(m):
    """The BF16 ND o_proj weight when it can back a rank-local O projection."""
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    weight = getattr(m.o_proj, "weight", None)
    if (
        weight is None
        or weight.device.type != "npu"
        or not isinstance(m.o_proj.quant_method, UnquantizedLinearMethod)
        or m.o_proj.bias is not None
        or weight.dtype != torch.bfloat16
        or m.w_vc is None
        or m.w_vc.dtype != torch.bfloat16
        or weight.shape != (m.o_proj.output_size, m.num_local_heads * m.v_head_dim)
        or m.w_vc.shape != (m.num_local_heads, m.kv_lora_rank, m.v_head_dim)
        or torch.ops.npu.get_npu_format(weight) != NPUACLFormat.ACL_FORMAT_ND
    ):
        return None

    return weight


_A3_RANK_LOCAL_AGREED = None
_RANK_LOCAL_DEVICE = "npu"
logger = logging.getLogger(__name__)


def a3_rank_local_agreed() -> bool:
    """Whether every attention-TP rank agreed on the rank-local layer set.

    False until ``agree_a3_rank_local_eligibility`` passed at load time, so
    the path cannot run on a rank whose peers classify the layers differently.
    """
    return _A3_RANK_LOCAL_AGREED is True


def a3_rank_local_layer_facts(decoder) -> tuple:
    """The inputs to one layer's rank-local decision, compared across ranks."""
    attention = decoder.self_attn
    return (
        bool(decoder._a3_rank_local_layer_supported()),
        getattr(attention, "_dsa_projection_mode", None),
        a3_local_output_weight(attention) is not None,
        getattr(attention, "attn_mqa_for_dsa_token_shard", None) is not None,
        getattr(attention, "w_kc_full", None) is not None,
        getattr(attention, "w_vc_full", None) is not None,
        getattr(decoder.ffn_boundary, "fusions", None) is None,
    )


def a3_rank_local_signature(facts) -> int:
    """A stable digest of the layer facts that fits a signed 64-bit collective."""
    return int.from_bytes(hashlib.sha256(repr(facts).encode()).digest()[:7], "big")


def agree_a3_rank_local_eligibility(model) -> bool:
    """Enable the rank-local path only if all attention-TP ranks agree.

    A rank that keeps its rows local skips the attention-TP boundary, while a
    rank that falls back reduces there. Issued together, the two sequences
    hang the group. The per-layer decision reads device-side weight state, so
    each rank digests its own layer facts and the group compares them once at
    load time. Every rank sees the same gathered digests, so on disagreement
    the path is disabled on all of them and nowhere else.
    """
    global _A3_RANK_LOCAL_AGREED
    layers = getattr(model, "layers", None)
    parallel = get_parallel()
    if layers is None or parallel.pp_size != 1:
        _A3_RANK_LOCAL_AGREED = False
        return False
    group = parallel.attn_tp_group
    signature = a3_rank_local_signature(
        [a3_rank_local_layer_facts(decoder) for decoder in layers]
    )
    mine = torch.tensor([signature], dtype=torch.int64, device=_RANK_LOCAL_DEVICE)
    gathered = torch.empty(
        (group.world_size,), dtype=torch.int64, device=_RANK_LOCAL_DEVICE
    )
    group.all_gather_into_tensor(gathered, mine)
    digests = gathered.tolist()
    _A3_RANK_LOCAL_AGREED = len(set(digests)) == 1
    if not _A3_RANK_LOCAL_AGREED:
        positions = {}
        for position, digest in enumerate(digests):
            positions.setdefault(digest, []).append(position)
        logger.error(
            "A3 rank-local DSA is disabled: attention-TP ranks disagree on the "
            "eligible layer set (digest -> positions %s). Every rank keeps the "
            "ordinary attention-TP boundary.",
            positions,
        )
    return _A3_RANK_LOCAL_AGREED


def _a3_alloc_o(weight, group):
    """Replicate the TP-sharded O projection into full-head row-major order."""
    shard = weight.t().contiguous()
    full = weight.new_empty((shard.shape[0] * group.world_size, shard.shape[1]))
    return full, shard


def prepare_a3_resident_o(model, layers: int) -> None:
    """Replicate the first eligible sparse O projections before pool sizing."""
    if layers < 0:
        raise ValueError("A3 resident O layer count must be nonnegative")
    parallel = get_parallel()
    if (
        parallel.attn_tp_size <= 1
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.attn_tp_size != parallel.moe_ep_size
        or parallel.attn_tp_size != parallel.dcp_size
        or parallel.moe_tp_size != 1
        or not parallel.dcp_enabled
        or parallel.moe_ep_group.ranks != parallel.attn_tp_group.ranks
        or not a3_rank_local_agreed()
    ):
        return
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    if not get_moe_a2a_backend().is_ascend_ops():
        return
    group = parallel.attn_tp_group
    for decoder in model.layers:
        if not getattr(decoder, "is_layer_sparse", False):
            continue
        if not decoder._a3_rank_local_layer_supported():
            continue
        attention = decoder.self_attn
        # Only a layer that can take the narrow query exchange ever reaches the
        # local O projection; resident weights for any other layer would only
        # spend HBM and use up the layer budget.
        if (
            getattr(attention, "attn_mqa_for_dsa_token_shard", None) is None
            or getattr(attention, "w_vc_full", None) is None
        ):
            continue
        if attention._dsa_projection_mode == "mc2":
            continue
        weight = a3_local_output_weight(attention)
        if weight is None:
            continue
        if layers:
            full, shard = _a3_alloc_o(weight, group)
            group.all_gather_into_tensor(full, shard)
            attention._a3_resident_o = full
            layers -= 1
        else:
            attention._a3_o_send = weight.detach().t().contiguous()
        attention.o_proj._derived_weight_cache_error = (
            "Restart with A3 rank-local O disabled before updating weights."
        )


class MXFP8OutputWeight(NamedTuple):
    weight: torch.Tensor
    scale: torch.Tensor


def _a5_local_output_weight(m):
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, npu_format_cast
    from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
        MXFP8_BLOCK_SIZE,
        ModelSlimMXFP8Scheme,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    projection = m.o_proj
    weight = getattr(projection, "weight", None)
    if (
        weight is None
        or weight.device.type != "npu"
        or projection.bias is not None
        or m.w_vc is None
        or m.w_vc.dtype != torch.bfloat16
        or m.w_vc.shape != (m.num_local_heads, m.kv_lora_rank, m.v_head_dim)
    ):
        return None

    width = m.num_local_heads * m.v_head_dim
    weight_format = torch.ops.npu.get_npu_format(weight)
    if (
        isinstance(projection.quant_method, UnquantizedLinearMethod)
        and weight.dtype == torch.bfloat16
        and weight.shape == (projection.output_size, width)
    ):
        if weight_format == NPUACLFormat.ACL_FORMAT_FRACTAL_NZ:
            weight = npu_format_cast(weight, NPUACLFormat.ACL_FORMAT_ND)
        if torch.ops.npu.get_npu_format(weight) == NPUACLFormat.ACL_FORMAT_ND:
            return weight
        return None

    pair_width = 2 * MXFP8_BLOCK_SIZE
    scale = getattr(projection, "weight_scale_inv", None)
    if (
        isinstance(getattr(projection, "scheme", None), ModelSlimMXFP8Scheme)
        and not getattr(projection, "mxfp8_tp_padding", None)
        and weight_format == NPUACLFormat.ACL_FORMAT_ND
        and weight.dtype == torch.float8_e4m3fn
        and weight.shape == (width, projection.output_size)
        and width % pair_width == 0
        and scale is not None
        and scale.device == weight.device
        and scale.dtype == torch.uint8
        and scale.shape == (width // pair_width, projection.output_size, 2)
    ):
        return MXFP8OutputWeight(weight, scale)
    return None


def _gather_a5_output_weight(weight, group, into=None, scratch=None):
    """Only the serial prefetch stream shares scratch across output slots."""
    if isinstance(weight, MXFP8OutputWeight):
        world = group.world_size
        package = into.get("package") if into is not None else None
        if not (
            isinstance(package, MXFP8OutputWeight)
            and package.weight.shape
            == (world * weight.weight.shape[0], weight.weight.shape[1])
            and package.weight.dtype == weight.weight.dtype
            and package.weight.device == weight.weight.device
            and package.scale.shape
            == (world * weight.scale.shape[0], *weight.scale.shape[1:])
        ):
            package = MXFP8OutputWeight(
                weight.weight.new_empty(
                    (weight.weight.shape[1], world * weight.weight.shape[0])
                ).t(),
                weight.scale.new_empty(
                    (weight.scale.shape[1], world * weight.scale.shape[0], 2)
                ).transpose(0, 1),
            )
        if scratch is not None:
            # Pack the two byte payloads into one collective without changing
            # the transposed GEMM layout or interleaving scales between ranks.
            payload = weight.weight.t().contiguous().view(torch.uint8).flatten()
            scales = weight.scale.transpose(0, 1).contiguous().flatten()
            size = payload.numel() + scales.numel()
            send = scratch.get("send")
            if send is None or send.numel() != size or send.device != payload.device:
                send = scratch["send"] = payload.new_empty(size)
                scratch["recv"] = payload.new_empty((world, size))
            torch.cat((payload, scales), out=send)
            recv = scratch["recv"]
            group.all_gather_into_tensor(recv.flatten(), send)
            parts = recv.split((payload.numel(), scales.numel()), dim=1)

        for i, (shard, full_slot) in enumerate(zip(weight, package, strict=True)):
            shape = shard.transpose(0, 1).shape
            if scratch is None:
                send = shard.transpose(0, 1).contiguous().view(torch.uint8)
                temp = send.new_empty((world * shape[0], *shape[1:]))
                group.all_gather_into_tensor(temp, send)
            else:
                temp = parts[i]
            destination = full_slot.view(torch.uint8).unflatten(0, (world, shape[1]))
            destination.copy_(temp.view(world, *shape).transpose(1, 2))
        if into is not None:
            into["package"] = package
        return package

    full = into.get("package") if into is not None else None
    expected_full = (group.world_size * weight.shape[1], weight.shape[0])
    if not (
        isinstance(full, torch.Tensor)
        and full.shape == expected_full
        and full.dtype == weight.dtype
        and full.device == weight.device
    ):
        full = weight.new_empty(expected_full)
    send = weight.t().contiguous()
    group.all_gather_into_tensor(full, send)
    if into is not None:
        into["package"] = full
    return full


class _A5OStream:
    """Reuse projection buffers and prefetch the next layer on a side stream."""

    _DEPTHS = (0, 2, 3)

    def __init__(self, depth: int) -> None:
        if depth not in self._DEPTHS:
            raise ValueError(
                "DSA projection buffers must be 0 (gather per "
                f"forward), 2 (double) or 3 (triple) buffering, got {depth}"
            )
        self.depth = depth
        self.stream = None  # Side stream, created on first NPU use.
        self.slots = [{} for _ in range(depth)]
        self.scratch = {}
        self.events = [None] * depth
        self.lookahead = None
        self.pending = None  # (layer_id, slot_index, event) of a prefetch.
        self.stats = {
            "eligible_layers": 0,
            "resident_layers": 0,
            "resident_uses": 0,
            "prefetch_hits": 0,
            "prefetch_misses": 0,
            "all_gathers": 0,
        }

    def _side_stream(self, device):
        if device.type != "npu":
            return None
        if self.stream is None:
            self.stream = torch.npu.Stream(priority=0)
        return self.stream

    def _fill(self, slot_index, weight, group, *, prefetch=False):
        packed = prefetch and isinstance(weight, MXFP8OutputWeight)
        self.stats["all_gathers"] += (
            2 if isinstance(weight, MXFP8OutputWeight) and not packed else 1
        )
        return _gather_a5_output_weight(
            weight,
            group,
            into=self.slots[slot_index],
            scratch=self.scratch if packed else None,
        )

    def _discard_pending(self):
        last = self.lookahead or self.pending
        if last is not None and last[2] is not None:
            torch.npu.current_stream().wait_event(last[2])
        self.pending = self.lookahead = None

    def take(self, m, weight, group):
        """The resident weight, or this layer's slot filled by prefetch or gather."""
        resident = getattr(m, "_a5_resident_o", None)
        if resident is not None:
            self.stats["resident_uses"] += 1
            self._discard_pending()
            return resident
        if self.depth == 0:
            package = _gather_a5_output_weight(weight, group)
            self.stats["all_gathers"] += (
                2 if isinstance(weight, MXFP8OutputWeight) else 1
            )
            self.stats["prefetch_misses"] += 1
        else:
            pending = self.pending
            if pending is not None and pending[0] == m.layer_id:
                _, slot_index, event = pending
                self.pending, self.lookahead = self.lookahead, None
                if event is not None:
                    torch.npu.current_stream().wait_event(event)
                package = self.slots[slot_index]["package"]
                self.stats["prefetch_hits"] += 1
            else:
                self._discard_pending()
                slot = getattr(m, "_a5_o_slot", m.layer_id % self.depth)
                package = self._fill(slot, weight, group)
                self.stats["prefetch_misses"] += 1
        return package

    def _enqueue(self, m):
        weight = m._a5_local_o_proj
        tensor = weight.weight if isinstance(weight, MXFP8OutputWeight) else weight
        stream = self._side_stream(tensor.device)
        if stream is None:
            return None
        slot = m._a5_o_slot
        # The previous projection using this slot must finish before reuse.
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            self._fill(slot, weight, get_parallel().attn_tp_group, prefetch=True)
            if self.events[slot] is None:
                self.events[slot] = torch.npu.Event()
            self.events[slot].record(stream)
        return m.layer_id, slot, self.events[slot]

    def prime(self, m):
        if not self.depth or hasattr(m, "_a5_resident_o"):
            return
        if self.pending is not None:
            if self.pending[0] == m.layer_id:
                return
            self._discard_pending()
        self.pending = self._enqueue(m)

    def after(self, m):
        """Keep up to depth - 1 upcoming projections in distinct slots."""
        for _ in range(self.depth - 1):
            peer_ref = m._a5_o_stream_peer
            m = peer_ref() if peer_ref is not None else None
            if m is None or getattr(m, "_a5_resident_o", None) is not None:
                return
            if self.pending is None:
                self.pending = self._enqueue(m)
                if self.pending is None:
                    return
            elif self.pending[0] != m.layer_id:
                self.lookahead = self._enqueue(m)


def defer_a5_local_output_weights(model, resident_layers: int, buffers: int) -> None:
    from sglang.srt.layers.moe.utils import (
        get_moe_a2a_backend,
        get_moe_ascend_ops_config,
    )

    if resident_layers < 0:
        raise ValueError("A5 resident O layer count must be nonnegative")
    parallel = get_parallel()
    group = parallel.attn_tp_group
    if (
        parallel.attn_tp_size <= 1
        or parallel.pp_size != 1
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or not parallel.dcp_enabled
        or parallel.attn_tp_size != parallel.dcp_size
        or parallel.attn_tp_size != parallel.moe_ep_size
        or parallel.moe_tp_size != 1
        or parallel.moe_ep_group.ranks != group.ranks
        or not get_moe_a2a_backend().is_ascend_ops()
        or get_moe_ascend_ops_config().prefill != "fused_op"
    ):
        return

    # MoE backend selection is scoped to loading. MXFP8 scales are paired later.
    model._pending_a5_local_o = (resident_layers, buffers)


def _a5_mxfp8_mc2_available() -> bool:
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        get_quant_mm_reduce_scatter,
    )

    return (
        "950DT" in torch.npu.get_device_name()
        and get_quant_mm_reduce_scatter() is not None
        and hasattr(torch, "float8_e8m0fnu")
    )


def prepare_a5_local_output_weights(model, resident_layers: int, buffers: int) -> None:
    group = get_parallel().attn_tp_group
    weights = []
    facts = []
    for decoder in model.layers:
        attention = decoder.self_attn
        weight = None
        if (
            decoder._a3_rank_local_layer_supported()
            and getattr(attention, "attn_mqa_for_dsa_token_shard", None) is not None
            and getattr(attention, "w_kc_full", None) is not None
            and getattr(attention, "w_vc_full", None) is not None
            and decoder.ffn_boundary.fusions is None
        ):
            weight = _a5_local_output_weight(attention)
        if isinstance(weight, MXFP8OutputWeight):
            mc2 = (
                getattr(attention, "_dsa_projection_mode", None) == "mc2"
                and _a5_mxfp8_mc2_available()
            )
            fact = (
                "mc2" if mc2 else "mxfp8",
                tuple(weight.weight.shape),
                tuple(weight.scale.shape),
            )
        elif weight is not None:
            fact = ("bf16", tuple(weight.shape))
        else:
            fact = None
        weights.append(weight)
        facts.append(fact)

    if any(peer != facts for peer in group.all_gather_object(facts)):
        logger.warning("A5 rank-local DSA disabled because attention-TP layouts differ")
        return

    eligible = []
    resident_count = 0
    for decoder, weight, fact in zip(model.layers, weights, facts, strict=True):
        if weight is None:
            continue
        attention = decoder.self_attn
        # Avoid registering a second name for the BF16 parameter.
        attention._a5_local_o_proj = (
            weight.detach() if isinstance(weight, torch.Tensor) else weight
        )
        # MC2 consumes the original TP shard and must stay out of the prefetch chain.
        if fact[0] == "mc2":
            continue
        attention._dsa_projection_mode = "local"
        eligible.append(attention)
        if resident_layers:
            attention._a5_resident_o = _gather_a5_output_weight(weight, group)
            resident_layers -= 1
            resident_count += 1
        elif isinstance(weight, torch.Tensor):
            # Cache the contiguous BF16 send layout once for streamed layers.
            attention._a5_local_o_proj = weight.detach().t().contiguous().t()
        attention.o_proj._derived_weight_cache_error = (
            "Restart with A5 rank-local O disabled before updating weights."
        )
    if eligible:
        streamed = _A5OStream(buffers)
        for index, attention in enumerate(eligible):
            attention._a5_o_stream = streamed
            if buffers:
                # Layer IDs can have gaps when only some layers are eligible.
                attention._a5_o_slot = index % buffers
        for attention, peer in zip(eligible, eligible[1:]):
            # A direct assignment registers the next attention as a child module.
            attention._a5_o_stream_peer = weakref.ref(peer)
        eligible[-1]._a5_o_stream_peer = None
        streamed.stats["eligible_layers"] = len(eligible)
        streamed.stats["resident_layers"] = resident_count
        logger.info(
            "A5 rank-local O: %d eligible, %d resident, streamed buffer depth %d",
            len(eligible),
            resident_count,
            streamed.depth,
        )


def _project_local_dsa_rows(m, values, plan):
    """Project full-head V rows with MC2 or a replicated O weight.

    ``values`` is this rank's ``plan.rows`` rows with every attention-TP
    rank's heads, as produced by the narrow V projection. Rows past the real
    token tail are zeroed: the sparse operator only writes real queries and
    the untouched memory can be NaN.
    """
    a5_weight = getattr(m, "_a5_local_o_proj", None)
    weight = a3_local_output_weight(m) if a5_weight is None else a5_weight
    if weight is None or values.dtype != torch.bfloat16:
        return None

    group = get_parallel().attn_tp_group
    if getattr(m, "_dsa_projection_mode", None) == "mc2":
        # MC2 reduces rows in TP order. Restore the padded batch, including
        # zeroes beyond the last real token, before applying the local shard.
        restored = dsa_token_shard_restore_tokens(values, plan, plan.num_tokens_pad)
        if a5_weight is not None:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                npu_mxfp8_mm_reduce_scatter,
            )
            from sglang.srt.layers.layernorm_sp import _npu_hccl_comm_name

            output = npu_mxfp8_mm_reduce_scatter(
                restored.flatten(1),
                weight.weight,
                weight.scale,
                _npu_hccl_comm_name(),
                group.world_size,
            )
            print_info_once("NPU DSA: MXFP8 MC2 dispatched")
        else:
            from sglang.srt.layers.layernorm_sp import row_parallel_gbar_matmul

            output = row_parallel_gbar_matmul(m.o_proj, restored.flatten(1), None)
        return RankLocalDsaOutput(output)

    values = values.reshape(plan.rows, -1)
    # Checked, not assumed: a width other than every rank's head blocks means
    # the narrow exchange or a replicated weight disagrees with the plan, and
    # the projection would be silently wrong on every rank. The check follows
    # the weight gather so every rank issues the same collective first.
    width = m.num_local_heads * group.world_size * m.v_head_dim
    if a5_weight is None:
        o_weight = getattr(m, "_a3_resident_o", None)
        if o_weight is None:
            shard = getattr(m, "_a3_o_send", None)
            if shard is None:
                o_weight, shard = _a3_alloc_o(weight, group)
            else:
                o_weight = shard.new_empty((width, shard.shape[1]))
            group.all_gather_into_tensor(o_weight, shard)
    else:
        o_weight = m._a5_o_stream.take(m, weight, group)
        m._a5_o_stream.after(m)

    quantized_o = a5_weight is not None and isinstance(o_weight, MXFP8OutputWeight)
    o_shape = o_weight.weight.shape if quantized_o else o_weight.shape
    if values.shape[1] != width or o_shape != (width, m.o_proj.output_size):
        raise RuntimeError(
            "Rank-local O projection got values "
            f"{tuple(values.shape)} and weight {tuple(o_shape)} for "
            f"{plan.rows} rows; expected width {width} ({m.num_local_heads} "
            f"local heads x {group.world_size} ranks x {m.v_head_dim}) and "
            f"output width {m.o_proj.output_size}"
        )
    valid_rows = max(0, plan.local_end - plan.local_start)
    if valid_rows < plan.rows:
        values = values.clone()
        values[valid_rows:].zero_()
    if quantized_o:
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_w8a8_mxfp8_linear,
        )

        output = npu_w8a8_mxfp8_linear(values, o_weight.weight, [], o_weight.scale)
    else:
        output = values @ o_weight
    print_info_once("NPU DSA: projecting O on rank-local rows for MegaMoE")
    return RankLocalDsaOutput(output)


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
        and not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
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
                    q = _project_q(m, q_lora, replicate)
                    q_event = m.alt_stream.record_event()
            else:
                q = _project_q(m, q_lora, replicate)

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
            q = _project_q(m, q_lora, replicate)

        q_nope, q_pe = q.split([m.qk_nope_head_dim, m.qk_rope_head_dim], dim=-1)

        narrow = (
            shard_plan is not None
            and forward_batch.forward_mode is ForwardMode.EXTEND
            and not is_in_prefill_graph_scope()
            and q.dtype == torch.bfloat16
            and getattr(m, "w_kc_full", None) is not None
            and getattr(m, "w_vc_full", None) is not None
        )
        if not narrow:
            w_kc = m.w_kc_qrep if replicate else m.w_kc
            q_nope_out = batch_matmul_transpose(q_nope, w_kc, impl="torch_npu")

        # NoPE layers (skip_rope=True, rotary_emb=None) skip rope entirely,
        # mirroring the None guard in forward_mla_prepare_npu.
        if (
            is_mla_preprocess_enabled()
            and m.rotary_emb is not None
            and not m.rotary_emb.is_neox_style
        ):
            # Match the half-layout RoPE outputs used by MLA preprocessing.
            q_pe, k_pe = _apply_interleaved_rope_with_half_output(
                m.rotary_emb, positions, q_pe, k_pe
            )
        else:
            if m.rotary_emb is not None:
                if m.layer_id == get_token_to_kv_pool().start_layer:
                    m.rotary_emb.sin_cos_cache = (
                        m.rotary_emb.cos_sin_cache.index_select(0, positions)
                    )
                q_pe, k_pe = m.rotary_emb(positions, q_pe, k_pe)

        if narrow:
            # Exchange narrow Q before the absorbed K projection expands it.
            original_rows = q_nope.shape[0]
            local_query = dsa_token_shard_redistribute_heads(
                torch.cat((q_nope, q_pe), dim=-1), shard_plan
            )
            q_nope, q_pe = local_query.split(
                [m.qk_nope_head_dim, m.qk_rope_head_dim], dim=-1
            )
            q_nope_out = _NarrowDsaQuery(
                batch_matmul_transpose(
                    q_nope.contiguous(), m.w_kc_full, impl="torch_npu"
                ),
                original_rows,
            )
            print_info_once("NPU DSA: using narrow query exchange and token-local V")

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
    q_nope_out: torch.Tensor | _NarrowDsaQuery,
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
    narrow = isinstance(q_nope_out, _NarrowDsaQuery)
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
        if narrow:
            q_nope_out, dsa_token_shard_rows = q_nope_out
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
        local_projection = (
            narrow
            and gate is None
            and runtime_context.get_forward().npu_a3_local_projection
        )
        if local_projection and hasattr(m, "_a5_o_stream"):
            m._a5_o_stream.prime(m)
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
        attn_output = attn_output.reshape(dsa_token_shard_plan.rows, -1, m.kv_lora_rank)
        if narrow:
            # Replicated V keeps all heads on local token rows through O.
            attn_output = batch_matmul_transpose(
                attn_output.contiguous(), m.w_vc_full, impl="torch_npu"
            )
            if local_projection:
                rank_local = _project_local_dsa_rows(
                    m, attn_output, dsa_token_shard_plan
                )
                if rank_local is not None:
                    if dcp_gathers_kv:
                        # So no later layer or forward reads a stale gather.
                        dcp_metadata.extend_kv = None
                    return rank_local, topk_indices if m.next_skip_topk else None
        attn_output = dsa_token_shard_restore_tokens(
            attn_output,
            dsa_token_shard_plan,
            dsa_token_shard_rows,
        )

    if dcp_gathers_kv:
        # So no later layer or forward reads a stale gather.
        dcp_metadata.extend_kv = None

    # DCP may already have projected the partials to the narrower V dimension.
    if not narrow and attn_output.shape[-1] == m.kv_lora_rank:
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
