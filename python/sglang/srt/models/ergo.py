# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import functools
import logging
import re
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_qk_rmsnorm_from_qkv,
    fused_qk_rmsnorm_rope_kv_from_qkv,
    fused_rmsnorm,
)
from sglang.kernels.ops.moe import ep_moe_kernels as _ep
from sglang.kernels.ops.moe.ergo import pack_shared_routed
from sglang.kernels.ops.moe.ergo_router_gemv import (
    router_gemv,
    router_gemv_covered,
    router_gemv_token_bucket,
)
from sglang.kernels.ops.moe.prims_ts_routes import expert_rmsnorm_permuted_routes
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import linear as _lin
from sglang.srt.layers import vocab_parallel_embedding as _vpe
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication import ergo_seq_parallel as _sp
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ergo_mega_moe import (
    ErgoMegaMoeSideRoute,
    check_ergo_mega_moe_parallelism,
    forward_ergo_mega_moe,
    forward_ergo_mega_moe_rows,
    get_ergo_mega_moe_buffer,
)
from sglang.srt.layers.moe.ergo_persistent_experts import (
    ErgoPersistentExpertsWeights,
    ergo_persistent_experts_supported,
    forward_ergo_persistent_experts,
    forward_ergo_persistent_experts_partial,
    forward_ergo_persistent_experts_raw,
    init_ergo_persistent_experts_runtime,
    persistent_experts_raw_tail,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher import base as _td
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, Mxfp4OnlineMoEMethod
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    precompile_splitk_tactics,
    register_bf16_splitk_tactics,
    register_bf16_wide_splitk_tactics,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# SGLANG_OPT_ERGO_ROUTER_GEMV (+ _FLAT): decode-size router logits with the JIT GEMV.
_ROUTER_GEMV = (
    envs.SGLANG_OPT_ERGO_ROUTER_GEMV.get()
    and envs.SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT.get()
)
if envs.SGLANG_OPT_ERGO_ROUTER_GEMV.get() and not _ROUTER_GEMV:
    logger.warning(
        "SGLANG_OPT_ERGO_ROUTER_GEMV needs SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT=1 (the "
        "clustered build is not in this tree); keeping the bf16 router GEMM"
    )
_ROUTER_GEMV_SLICES_PER_CTA = envs.SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_SLICES_PER_CTA.get()
_ROUTER_GEMV_STAGE_W = envs.SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_STAGE_W.get()
# SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM: the persistent experts layers' router beside the shared expert.
_ROUTER_SIDE_STREAM = envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM.get()
# SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP (+ _TOPK): all-reduce EP router beside the shared expert.
_ROUTER_SIDE_STREAM_EP = envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP.get()
_ROUTER_SIDE_STREAM_EP_TOPK = (
    _ROUTER_SIDE_STREAM_EP and envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP_TOPK.get()
)
_ROUTER_STREAMS: dict = {}
# SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE: the indexed route finalize reads the dispatcher's
# expert ids as they are and may write into the all-reduce EP buffer.
_FUSED_MOE_FINALIZE = envs.SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE.get()
_FUSED_MOE_FINALIZE_PDL = (
    _FUSED_MOE_FINALIZE and envs.SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE_PDL.get()
)
_FUSED_MOE_FINALIZE_COL_SPLITS = (
    envs.SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE_COL_SPLITS.get()
    if _FUSED_MOE_FINALIZE
    else 0
)
# The MoE output norm and the post-FFN norm-blend-norm in one launch on each
# rank's rows of a sequence-parallel extend (bit-identical).
_PREFILL_FUSE_FFN_OUT_NORMS = envs.SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS.get()
# The same outside sequence-parallel extends (decode, verify, other extends).
_FUSE_FFN_OUT_NORMS = envs.SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS.get()
# Each layer's TP all-reduces fused with the boundary norms after them, in decode and
# target verify of at most _AR_NORM_MAX_TOKENS rows (SGLANG_OPT_ERGO_AR_NORM_FUSION).
# The push kernels sum the ranks' bf16 partials in fp32, in rank order.
_AR_NORM_FUSION = envs.SGLANG_OPT_ERGO_AR_NORM_FUSION.get()
_AR_NORM_MAX_TOKENS = max(
    1, min(128, envs.SGLANG_OPT_ERGO_AR_NORM_FUSION_MAX_TOKENS.get())
)
# The attention boundary's 2-shot push from these many rows up (0 = never).
_AR_NORM_TWO_SHOT_ATTN = envs.SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_MIN_ROWS_ATTN.get()
# The boundaries' PDL trigger right after their (first) push: 1-shot and 2-shot
# launches (SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH / ..._TWO_SHOT_TRIGGER_AFTER_PUSH).
_AR_NORM_TRIGGER = envs.SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH.get()
_AR_NORM_TWO_SHOT_TRIGGER = (
    envs.SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_TRIGGER_AFTER_PUSH.get()
)
# The persistent experts kernel's rows without its exchange: this rank's routed
# partial goes into the AR_NORM_FUSION push MoE boundary with the shared one
# (SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY).
_PE_PUSH_BOUNDARY = envs.SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY.get()
# With it: the routed partial's weighted sum in the push MoE boundary's prologue
# (SGLANG_OPT_ERGO_PE_RAW_TAIL).
_PE_RAW_TAIL = _PE_PUSH_BOUNDARY and envs.SGLANG_OPT_ERGO_PE_RAW_TAIL.get()
# MegaMoE layers: the shared expert's all-reduce split around MegaMoE, a push-only
# kernel beside it and the reduce + MoE boundary norms after it, in decode and target
# verify of at most _SHARED_AR_SPLIT_MAX_ROWS rows
# (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE). The push runs _PUSH_CTAS CTAs of
# _PUSH_THREADS threads after a _PUSH_DELAY_US start delay; the consumer releases PDL
# right after its wait.
_SHARED_AR_SPLIT = envs.SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE.get()
_SHARED_AR_SPLIT_MAX_ROWS = 160
_SHARED_AR_SPLIT_PUSH_CTAS = 2
_SHARED_AR_SPLIT_PUSH_THREADS = 1024
_SHARED_AR_SPLIT_PUSH_DELAY_US = 20
_SHARED_AR_SPLIT_STREAMS: dict = {}


def _parse_ar_norm_cluster_from_rows() -> tuple[int, int]:
    """(min rows, cluster) of SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS, or
    (0, 0) when off."""
    spec = envs.SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS.get().strip()
    if not spec:
        return 0, 0
    knob = "SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS"
    try:
        rows, cluster = (int(v) for v in spec.split(":"))
    except ValueError:
        raise ValueError(f"{knob} takes 'min_rows:cluster', got {spec!r}") from None
    if rows < 1 or cluster not in (1, 2, 4, 8):
        msg = f"{knob}: min_rows >= 1 and cluster 1, 2, 4 or 8, got {spec!r}"
        raise ValueError(msg)
    return rows, cluster


# VR at 56 concurrent requests (L0, 8 ranks, 2-shot): cluster 8 is fastest at 24-80 rows, but at 96
# rows its 768 CTAs run 2 waves (15.1 us a boundary) while cluster 2 runs 12.4 us.
_AR_NORM_CLUSTER_ATTN_FROM_ROWS = _parse_ar_norm_cluster_from_rows()


def _ar_norm_cluster(hidden_size: int, num_tokens: int = 0) -> int:
    """CTAs per row of a fused boundary (the MoE row is 2 * hidden wide: twice the
    threads per CTA). The attention boundary passes `num_tokens`: from
    SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS's rows up it takes that cluster."""
    from_rows, _ = _AR_NORM_CLUSTER_ATTN_FROM_ROWS
    return _ar_norm_cluster_for(hidden_size, 0 < from_rows <= num_tokens)


@functools.cache
def _ar_norm_cluster_for(hidden_size: int, wide: bool) -> int:
    from sglang.srt.layers.communication.ar_fusion import get_cluster_size

    cluster = get_cluster_size(hidden_size)
    if wide:
        requested, vecs = _AR_NORM_CLUSTER_ATTN_FROM_ROWS[1], hidden_size // 8
        per_cta = vecs // requested
        if vecs % requested == 0 and per_cta % 32 == 0 and per_cta <= 1024:
            return requested
        logger.warning(
            "SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS=%d does not split hidden "
            "%d; using %d",
            requested,
            hidden_size,
            cluster,
        )
    return cluster


def _request_ar_norm_workspace(hidden_size: int):
    """The fused TP boundaries' lease on the TP group's symmetric workspace (the
    custom all-reduce's push slot), or None when they cannot run. Also the
    split-phase shared all-reduce's (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE)."""
    if not (_AR_NORM_FUSION or _SHARED_AR_SPLIT) or not torch.cuda.is_available():
        return None
    p = get_parallel()
    if (
        p.tp_size not in (2, 4, 8)
        or is_dp_attention_enabled()
        or p.attn_tp_size != p.tp_size
        or not current_arch().is_sm_at_least(9)
    ):
        return None
    try:
        cluster = _ar_norm_cluster(hidden_size)
    except ValueError:
        return None
    if 2 * (hidden_size // 8 // cluster) > 1024:
        return None
    from sglang.srt.distributed.device_communicators import symm_workspace as sw

    req = sw.WorkspaceRequest(
        owner="ergo_all_reduce_norm", push_slot_bytes=sw.V2_PUSH_SLOT
    )
    lease = sw.request_group_workspace(p.tp_group, req)
    if lease is None:
        logger.warning(
            "SGLANG_OPT_ERGO_AR_NORM_FUSION: the TP group cannot host a symmetric "
            "workspace; keeping the unfused all-reduce and norms"
        )
        return None
    if not _AR_NORM_FUSION:
        return lease
    logger.info(
        "Ergo all-reduce + norm fusion on (SGLANG_OPT_ERGO_AR_NORM_FUSION): tp=%d, "
        "cluster=%d, multicast=%s, trigger_after_push=%s, slot=%d B, max_tokens=%d, "
        "two_shot_min_rows attn=%d, two_shot_trigger_after_push=%s, "
        "attn cluster from rows=%s",
        lease.world_size,
        cluster,
        lease.has_multicast,
        _AR_NORM_TRIGGER,
        lease.request.push_slot_bytes,
        _AR_NORM_MAX_TOKENS,
        _AR_NORM_TWO_SHOT_ATTN,
        _AR_NORM_TWO_SHOT_TRIGGER,
        "%d:%d" % _AR_NORM_CLUSTER_ATTN_FROM_ROWS
        if _AR_NORM_CLUSTER_ATTN_FROM_ROWS[0]
        else "off",
    )
    return lease


def _draft_fc_rows_mode() -> int:
    """SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS, checked: 0 (off) or 1 (the DSpark
    draft's context fc on each rank's rows, one NCCL gather)."""
    mode = envs.SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS.get()
    if mode not in (0, 1):
        raise ValueError(f"SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS={mode}: 0 or 1")
    return mode


def _projects_draft_hidden(projector, forward_mode, capture_hidden_mode) -> bool:
    """Whether a forward returns the DSpark draft's projected context rows in place
    of the packed aux captures (SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS). The model
    and `should_project_dspark_target_hidden` both decide with this."""
    return (
        projector is not None
        and forward_mode == ForwardMode.EXTEND
        and capture_hidden_mode is not None
        and capture_hidden_mode.is_full()
    )


def _shared_split_stream(device: torch.device) -> torch.cuda.Stream:
    """The side stream of the split-phase push (one per device, created lazily)."""
    stream = _SHARED_AR_SPLIT_STREAMS.get(device)
    if stream is None:
        stream = _SHARED_AR_SPLIT_STREAMS[device] = torch.cuda.Stream(device=device)
    return stream


def _mega_moe_free_sms() -> int:
    """SMs MegaMoE's whole-grid launch leaves free on sm_100+: at least the physical
    count minus its even CTA count (SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS); 0
    below sm_100, where nothing is reserved."""
    if not current_arch().is_sm_at_least(10):
        return 0
    dev = torch.cuda.current_device()
    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    reserved = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 0)
    mega = max(2, num_sms - reserved)
    return num_sms - (mega - mega % 2)


def _log_shared_split(lease, hidden_size: int) -> bool:
    """Startup line of SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE (or why it cannot run);
    whether the split path may run."""
    knob = "SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE"
    if lease is None:
        logger.warning(
            "%s: no push workspace on the TP group; keeping the shared expert's "
            "all-reduce",
            knob,
        )
        return False
    free = _mega_moe_free_sms()
    if free < _SHARED_AR_SPLIT_PUSH_CTAS:
        # The push is ready (shared down end) before MegaMoE (routing join): on SMs
        # MegaMoE's grid needs, its last clusters would wait for the whole push.
        logger.warning(
            "%s needs %d SM(s) MegaMoE leaves free, it leaves %d "
            "(SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS=%d); keeping the shared "
            "expert's all-reduce",
            knob,
            _SHARED_AR_SPLIT_PUSH_CTAS,
            free,
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(),
        )
        return False
    slot = lease.request.push_slot_bytes
    logger.info(
        "Ergo split-phase shared all-reduce on (%s): rows 1-%d, push %d CTA(s) x %d "
        "threads after %d us, %s, consumer cluster %d, trigger_early=True, slot=%d B",
        knob,
        min(_SHARED_AR_SPLIT_MAX_ROWS, slot // (2 * hidden_size)),
        _SHARED_AR_SPLIT_PUSH_CTAS,
        _SHARED_AR_SPLIT_PUSH_THREADS,
        _SHARED_AR_SPLIT_PUSH_DELAY_US,
        "multicast" if lease.has_multicast else "unicast",
        _ar_norm_cluster(hidden_size),
        slot,
    )
    return True


class ErgoModel(nn.Module):
    def __init__(self, c: ErgoConfig, qcfg=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        dp, pfx = is_dp_attention_enabled(), add_prefix("tok_embeddings", prefix)
        kw = {"params_dtype": torch.float32, "use_attn_tp_group": dp, "prefix": pfx}
        self.tok_embeddings = _vpe.VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, **kw
        )
        self.layers = nn.ModuleList(
            ErgoBlock(c, i, qcfg, add_prefix(f"layers.{i}", prefix))
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.aux_capture_layer_ids: tuple[int, ...] = ()
        # Sequence-parallel extends (ergo_seq_parallel.py), decided once per server.
        self.seq_parallel = _sp.seq_parallel_requested()
        if self.seq_parallel:
            # A collective: every rank makes the multimem buffers here, before
            # the KV cache is sized and CUDA graphs are captured.
            _sp.get_multimem_plane(c.hidden_size)
        if _sp.head_parallel_requested():
            # SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN: its peer buffers, likewise.
            w = self.layers[0].attention
            n, k = w.wqkv.weight.shape[0], w.wo.weight.shape[1]
            _sp.init_head_parallel_peer(n, k, w.wqkv.weight.dtype)
        # SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER=2: set after loading.
        self.peer_embedding = None
        # SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS: the DSpark draft's context
        # projection (set by the DSpark worker through ErgoForCausalLM).
        self.draft_projector = None
        # Set after loading (SGLANG_OPT_ERGO_AR_NORM_FUSION / _SHARED_AR_SPLIT_PHASE).
        self.ar_norm_lease = None
        self.shared_split_ok = False

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        n = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        sp = self._seq_shard(forward_batch, n)
        res = self._embed(input_ids, input_embeds, forward_batch, sp)
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        # SGLANG_OPT_ERGO_AR_NORM_FUSION: the push communicator and the attention
        # boundary's algorithm, once per forward (not in sequence-parallel extends)
        ar_comm = self._ar_norm_comm(forward_batch, n) if sp is None else None
        ar = {"ar_comm": ar_comm, "ar_two_shot": 0 < _AR_NORM_TWO_SHOT_ATTN <= n}
        # SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE: the split shared all-reduce's
        # communicator, once per forward
        ar["ar_split"] = (
            self._shared_split_comm(forward_batch, n) if sp is None else None
        )
        aux = []
        for lid, layer in enumerate(self.layers):
            res, hidden = layer(
                res, hidden, next_norms[lid], positions, forward_batch, sp, **ar
            )
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        project = bool(aux) and _projects_draft_hidden(
            self.draft_projector,
            forward_batch.forward_mode,
            forward_batch.capture_hidden_mode,
        )
        if sp is not None:
            if project:
                return sp.gather_projected_outputs(hidden, aux, self.draft_projector)
            # Every token's outputs: the LM head and the draft read all of them.
            return sp.gather_outputs(hidden, aux)
        if project:
            # A replicated extend projects every row here, as the draft would.
            return hidden, self.draft_projector(pack_aux_hidden_states(aux))
        return hidden, aux or None

    def _ar_norm_comm(self, fb, num_tokens: int):
        """The push communicator of the fused TP boundaries for this batch, or None
        (SGLANG_OPT_ERGO_AR_NORM_FUSION). The same on every rank."""
        lease = self.ar_norm_lease
        if not _AR_NORM_FUSION or lease is None:
            return None
        if not 1 <= num_tokens <= _AR_NORM_MAX_TOKENS:
            return None
        if not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
            return None
        # The MoE boundary stages shared and routed rows: 2 * hidden bf16 a token.
        if num_tokens * 4 * self.config.hidden_size > lease.request.push_slot_bytes:
            return None
        return lease.get_communicator()

    def _shared_split_comm(self, fb, num_tokens: int):
        """The push communicator of the split-phase shared all-reduce for this batch,
        or None (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): decode / target verify of
        1.._SHARED_AR_SPLIT_MAX_ROWS rows whose H rows fit the push slot. The same
        on every rank."""
        lease = self.ar_norm_lease
        if not _SHARED_AR_SPLIT or lease is None or not self.shared_split_ok:
            return None
        if not 1 <= num_tokens <= _SHARED_AR_SPLIT_MAX_ROWS:
            return None
        if not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
            return None
        if num_tokens * 2 * self.config.hidden_size > lease.request.push_slot_bytes:
            return None
        return lease.get_communicator()

    def _seq_shard(self, forward_batch, num_tokens: int) -> _sp.SeqShard | None:
        """This pass's rows under a sequence-parallel extend, else None."""
        if not self.seq_parallel:
            return None
        return _sp.prefill_seq_shard(forward_batch, num_tokens, self.config.hidden_size)

    def _embed(self, input_ids, input_embeds, forward_batch, sp) -> torch.Tensor:
        """The fp32 residual stream's first rows: this rank's rows under `sp`,
        else every token."""
        pe = self.peer_embedding
        if (
            pe is not None
            and input_embeds is None
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Each row read from the owning rank's vocab shard: no all-reduce.
            if sp is not None:
                return pe.rows(input_ids, sp.first_row, sp.num_real_rows, sp.rows)
            return pe.rows(input_ids, 0, n := input_ids.shape[0], n)
        x = self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        return x.float() if sp is None else sp.shard(x.float())

    def setup_peer_embedding(self) -> None:
        """SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER=2: move the vocab shards into a
        symmetric allocation of the TP group (a collective; every rank calls it
        after loading)."""
        from sglang.srt.layers.communication.ergo_peer_embedding import PeerEmbedding

        if is_dp_attention_enabled():
            return
        coordinator = get_parallel().tp_group
        reason = PeerEmbedding.supported(self.tok_embeddings, coordinator)
        if reason is not None:
            # Same answer on every rank: the shards are even or not everywhere.
            logger.warning(
                "SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER=2: %s; the extend embedding "
                "keeps the all-reduce.",
                reason,
            )
            return
        self.peer_embedding = PeerEmbedding(self.tok_embeddings, coordinator)
        if coordinator.rank_in_group == 0:
            logger.info(
                "Ergo extend embedding reads rows from the owning rank's vocab shard "
                "(SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER=2): %d x %d fp32 per rank "
                "symmetric",
                self.peer_embedding.rows_per_shard,
                self.peer_embedding.hidden,
            )


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.model = config, ErgoModel(config, quant_config, prefix)
        dp_lm, pfx = get_parallel().enable_dp_lm_head, add_prefix("output", prefix)
        o_kw = {"prefix": pfx, "use_attn_tp_group": dp_lm}
        self.output = _vpe.ParallelLMHead(config.vocab_size, config.hidden_size, **o_kw)
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False
        self.vr_gemm_table = _register_vr_gemm_table()
        self.vr_qkv_wide_table = _register_vr_qkv_wide_table()

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        h, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        lp = self.logits_processor
        return lp(input_ids, h, self.output, forward_batch, aux_hidden_states=aux)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected, loaded, local_ex = _checkpoint_weight_names(self), set(), {}
        p = get_parallel()
        for ckpt_name, weight in weights:
            m = re.fullmatch(r"(.+)\[(\d+):\d+\]", ckpt_name)
            name, first_id = (m.group(1), int(m.group(2))) if m else (ckpt_name, 0)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(f"Unexpected Ergo weight: {ckpt_name} (r={p.tp_rank})")
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            is_ex = isinstance(mod, ErgoMoEFeedForward)
            if is_ex and leaf in _expert_stack_params(mod):
                seen = local_ex.setdefault(name, set())
                nw = weight.shape[0] if weight.ndim else 0
                lo = max(first_id, mod.first_local_expert_id)
                hi = min(first_id + nw, mod.end_local_expert_id)
                dup = () if self._weights_loaded else seen.intersection(range(lo, hi))
                if dup:
                    raise ValueError(
                        f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    )
                if mod.persistent_experts is not None:
                    mod.persistent_experts.load_slab(
                        leaf_name=leaf, experts=weight, first_expert_id=first_id
                    )
                seen.update(_load_experts(mod, leaf, weight, first_id))
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, cov in local_ex.items():
                mod_e = self.get_submodule(name.rpartition(".")[0]).experts
                if len(cov) != (n_loc := mod_e.num_local_experts):
                    msg = f"Ergo {name}: {len(cov)}/{n_loc} (ep={p.moe_ep_rank})"
                    raise ValueError(msg)
                loaded.add(name)
            if missing := sorted(expected - loaded):
                raise ValueError(
                    f"Missing Ergo weights (r={p.tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()

    def precompile_kernels_after_loading(self) -> None:
        if _embed_gather_mode() == 2 and self.model.peer_embedding is None:
            self.model.setup_peer_embedding()
        m, hidden = self.model, self.config.hidden_size
        if (_AR_NORM_FUSION or _SHARED_AR_SPLIT) and m.ar_norm_lease is None:
            m.ar_norm_lease = _request_ar_norm_workspace(hidden)
        if _SHARED_AR_SPLIT:
            m.shared_split_ok = _log_shared_split(m.ar_norm_lease, hidden)
        _precompile_dense_gemm_kernels(self)

    def post_load_weights(self) -> None:
        for layer in self.model.layers:
            layer.attention.fill_head_parallel_weights()
        pe_layers = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoMoEFeedForward):
                if module.persistent_experts is not None:
                    pe_layers.append(module)
        for module in pe_layers:
            module.persistent_experts.finalize(
                output_norm_scale=module.expert_output_norm.scale.data
            )
        if pe_layers:
            p = get_parallel()
            init_ergo_persistent_experts_runtime(
                group=p.attn_tp_group, ep_rank=p.moe_ep_rank
            )
        self._weights_loaded = True

    get_input_embeddings = lambda self: self.model.tok_embeddings
    lm_head = property(lambda self: self.output)
    capture_aux_hidden_states = property(lambda s: bool(s.model.aux_capture_layer_ids))
    get_embed_and_head = lambda s: (s.model.tok_embeddings.weight, s.output.weight)
    get_attention_sliding_window_size = lambda s: s.config.local_attention_window - 1

    def set_dspark_target_hidden_projector(
        self, projector, *, num_context_features: int
    ) -> bool:
        """SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS: run the DSpark draft's context
        projection inside the extend forward, on each rank's rows, and return its
        result in place of the packed aux captures."""
        mode = _draft_fc_rows_mode()
        if not mode:
            return False
        if is_dp_attention_enabled() or num_context_features != len(
            self.model.aux_capture_layer_ids
        ):
            logger.warning(
                "SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS is set but not used: DP "
                "attention %s, %d draft context features vs %d captured layers",
                is_dp_attention_enabled(),
                num_context_features,
                len(self.model.aux_capture_layer_ids),
            )
            return False
        self.model.draft_projector = projector
        if get_parallel().tp_rank == 0:
            logger.info(
                "Ergo DSpark prefill context fc on each rank's rows + one NCCL gather "
                "(SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS=%d)",
                mode,
            )
        return True

    def should_project_dspark_target_hidden(
        self, *, forward_mode, capture_hidden_mode
    ) -> bool:
        return _projects_draft_hidden(
            self.model.draft_projector, forward_mode, capture_hidden_mode
        )

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        h, eps = c.hidden_size, c.rms_norm_eps
        self.attention_norm, self.ffn_norm = ErgoRMSNorm(h, eps), ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(c, lid, add_prefix("attention", prefix))
        self.post_attention_norm = ErgoRMSNorm(h, eps)
        self.post_attention_residual = ErgoResidual(h)
        pfx = add_prefix("feed_forward", prefix)
        if not c.num_experts or lid < c.num_dense_blocks:
            self.feed_forward = ErgoDenseFeedForward(c, not c.num_experts, pfx)
        else:
            self.feed_forward = ErgoMoEFeedForward(c, lid, qcfg, pfx)
        self.post_ffn_norm = ErgoRMSNorm(h, eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(
        self,
        res,
        x,
        next_norm,
        pos,
        fb,
        sp=None,
        ar_comm=None,
        ar_two_shot=False,
        ar_split=None,
    ):
        """With `sp` (a sequence-parallel extend), res, x and both outputs hold
        this rank's rows only. With `ar_comm` (SGLANG_OPT_ERGO_AR_NORM_FUSION;
        never with `sp`), the TP all-reduces run fused with the boundary norms
        after them; `ar_two_shot` picks the attention boundary's 2-shot push. With
        `ar_split` (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE; never with `sp`), a
        MegaMoE layer's shared all-reduce is split around MegaMoE and fused with
        the MoE boundary norms."""
        an, ar = self.post_attention_norm, self.post_attention_residual
        fn, fr = self.post_ffn_norm, self.post_ffn_residual
        moe = isinstance(self.feed_forward, ErgoMoEFeedForward)
        if ar_comm is not None:
            partial = self.attention(x, pos, fb, skip_all_reduce=True)
            bd = (an, ar, self.ffn_norm)
            res, ffn_in = _ar_norm_boundary(ar_comm, partial, res, *bd, ar_two_shot)
            parts = self.feed_forward.forward_partials(ffn_in, fb) if moe else None
            if parts is not None:
                return self._ar_norm_moe_boundary(ar_comm, *parts, res, next_norm)
        else:
            attn = self.attention(x, pos, fb, sp)
            res, ffn_in = _blend(attn, res, an, ar, self.ffn_norm)
        if ar_split is not None and moe:
            routed = self.feed_forward.forward_mega_moe_split(ffn_in, fb, ar_split)
            if routed is not None:
                # The shared partial was pushed beside MegaMoE: reduce it here.
                return self._split_megamoe_boundary(ar_split, routed, res, next_norm)
        if sp is not None and moe and _PREFILL_FUSE_FFN_OUT_NORMS:
            return self._seq_parallel_moe_blend(ffn_in, res, next_norm, sp)
        if sp is None and moe and _FUSE_FFN_OUT_NORMS and ffn_in.shape[0]:
            sh, routed = self.feed_forward.forward_parts(ffn_in, fb)
            return self._moe_blend(sh, routed, ffn_in.dtype, res, next_norm)
        return _blend(self.feed_forward(ffn_in, fb, sp), res, fn, fr, next_norm)

    def _seq_parallel_moe_blend(self, ffn_in, res, next_norm, sp):
        """SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS: on this rank's rows of a
        sequence-parallel extend, the MoE output norm and the post-FFN
        norm-blend-norm in one launch (bit-identical to the two)."""
        sh, routed = self.feed_forward.seq_parallel_parts(ffn_in, sp)
        return self._moe_blend(sh, routed, ffn_in.dtype, res, next_norm)

    def _moe_blend(self, sh, routed, dtype, res, next_norm):
        """The MoE output from its parts (the shared expert's output before its
        norm and the routed sum) blended into `res`, as one launch where the
        parts allow (SGLANG_OPT_ERGO_[PREFILL_]FUSE_FFN_OUT_NORMS)."""
        ff, fn, fr = self.feed_forward, self.post_ffn_norm, self.post_ffn_residual
        if sh.dtype == routed.dtype == dtype and sh.shape == res.shape:
            return ergo_moe_out_norm_residual_norm(
                sh,
                routed,
                res,
                shared_norm_weight=ff.shared_expert_output_norm.scale,
                branch_norm_weight=fn.weight,
                branch_coefficient=fr.branch_coefficient,
                residual_coefficient=fr.residual_coefficient,
                next_norm_weight=next_norm.weight,
                eps=fn.eps,
            )
        out = ff.moe_output(sh, routed, dtype)
        return _blend(out, res, fn, fr, next_norm)

    def _ar_norm_moe_boundary(self, comm, shared, routed, res, next_norm):
        """`ergo_moe_out_norm_residual_norm` of the all-reduced shared and routed
        partials as one push kernel (no pack kernel), 1-shot. `routed`: this rank's
        partial, or (SGLANG_OPT_ERGO_PE_RAW_TAIL) a dict of the persistent experts'
        raw outputs, which the push kernel's prologue sums into the same partial."""
        from sglang.kernels.ops.communication.fused_all_reduce import push

        fn, fr, ff = self.post_ffn_norm, self.post_ffn_residual, self.feed_forward
        raw = isinstance(routed, dict)
        op = (
            push.ergo_pe_raw_moe_out_all_reduce_norm_residual_norm
            if raw
            else push.ergo_moe_out_all_reduce_norm_residual_norm
        )
        return op(
            comm,
            shared.contiguous(),
            routed if raw else routed.contiguous(),
            res.contiguous(),
            shared_norm_weight=ff.shared_expert_output_norm.scale,
            branch_norm_weight=fn.weight,
            branch_coefficient=fr.branch_coefficient,
            residual_coefficient=fr.residual_coefficient,
            next_norm_weight=next_norm.weight,
            eps=fn.eps,
            cluster_size=_ar_norm_cluster(shared.shape[1]),
            trigger_after_push=_AR_NORM_TRIGGER,
        )

    def _split_megamoe_boundary(self, comm, routed, res, next_norm):
        """The consumer half of the split-phase shared all-reduce
        (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): `allreduce(shared)` from the partials
        `forward_mega_moe_split` pushed, then `ergo_moe_out_norm_residual_norm(.,
        routed, ...)` in the same kernel. `routed`: MegaMoE's rows."""
        from sglang.kernels.ops.communication.fused_all_reduce import push

        fn, fr, ff = self.post_ffn_norm, self.post_ffn_residual, self.feed_forward
        return push.ergo_megamoe_out_split_norm_residual_norm(
            comm,
            routed.contiguous(),
            res.contiguous(),
            shared_norm_weight=ff.shared_expert_output_norm.scale,
            branch_norm_weight=fn.weight,
            branch_coefficient=fr.branch_coefficient,
            residual_coefficient=fr.residual_coefficient,
            next_norm_weight=next_norm.weight,
            eps=fn.eps,
            cluster_size=_ar_norm_cluster(routed.shape[1]),
            trigger_early=True,
        )


# SGLANG_ERGO_FUSE_QK_NORM: the q and k head norms read the strided QKV output in
# one launch (bit-identical to the contiguous copies + per-head norm launches).
_FUSE_QK_NORM = envs.SGLANG_ERGO_FUSE_QK_NORM.get()
# SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV: decode and target verify on a backend with a
# fused K/V store target (trtllm_mha): the q/k norm also applies RoPE
# (sliding-window layers) and stores K/V into the layer's cache (FP8, or a BF16
# window sub-pool); the attention call then skips its own store. Bit-identical.
_FUSE_QK_NORM_ROPE_KV = envs.SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV.get()
# SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV=5: EXTEND passes on trtllm_mha, the same norm +
# RoPE + K/V store as one token-major launch (fused_qk_rope_kv_rows, ROWS tokens a
# program); FP8 or BF16 K/V per the layer's pool. Bit-identical.
_PREFILL_QK_ROPE_KV = envs.SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV.get()
if _PREFILL_QK_ROPE_KV not in (0, 5):
    raise ValueError(
        f"SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV={_PREFILL_QK_ROPE_KV}: expected 0 or 5"
    )
_PREFILL_QK_ROPE_KV_ROWS = max(1, envs.SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV_ROWS.get())
# SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_MIN_ROWS: decode / target verify from this many
# token rows up, the SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV launch as that token-major
# kernel (_ROWS tokens a program; one KV head per rank) instead of one program per
# head row. Bit-identical.
_VERIFY_QK_ROPE_KV_MIN_ROWS = max(
    0, envs.SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_MIN_ROWS.get()
)
_VERIFY_QK_ROPE_KV_ROWS = max(1, envs.SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_ROWS.get())


class ErgoAttention(nn.Module):
    def __init__(self, c: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        h, hd, eps = c.hidden_size, c.head_dim, c.rms_norm_eps
        nh, nkv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, hd
        is_local = (layer_id + 1) % c.global_attention_every_n_layers != 0
        kw = {"bias": False, "parallel_group": "attn_tp"}
        wp, op = add_prefix("wqkv", prefix), add_prefix("wo", prefix)
        self.wqkv = _lin.QKVParallelLinear(h, hd, nh, nkv, prefix=wp, **kw)
        wo_kw = {"prefix": op, "use_dp_attention_reduce": True, **kw}
        self.wo = _lin.RowParallelLinear(nh * hd, h, **wo_kw)
        self.q_norm, self.k_norm = ErgoRMSNorm(hd, eps), ErgoRMSNorm(hd, eps)
        r_kw = {"rotary_dim": hd, "max_position": c.max_position_embeddings}
        r_kw |= {"base": c.rope_theta, "is_neox_style": False}
        self.rotary_emb = get_rope(hd, **r_kw) if is_local else None
        gs, win = c.global_attention_scale, c.local_attention_window - 1
        g_scale = gs if not is_local and gs is not None else 1.0
        q = self.wqkv
        a_kw = {"num_kv_heads": q.num_kv_heads, "layer_id": layer_id}
        a_kw |= {"sliding_window_size": win if is_local else -1}
        a_kw["prefix"] = add_prefix("attn", prefix)
        self.attn = RadixAttention(q.num_heads, hd, hd**-0.5 * g_scale, **a_kw)
        # SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN: every rank's wqkv rows (rank-major)
        # and wo columns, filled from the TP shards after loading; else None.
        hp, world = _sp.head_parallel_requested(), get_parallel().attn_tp_size
        (n, hid), (o, k) = self.wqkv.weight.shape, self.wo.weight.shape
        for name, shape in (
            ("prefill_wqkv_full", (world * n, hid)),
            ("prefill_wo_full", (o, world * k)),
        ):
            buf = torch.empty(shape, dtype=self.wqkv.weight.dtype) if hp else None
            self.register_buffer(name, buf, persistent=False)

    def fill_head_parallel_weights(self) -> None:
        """Gather the whole projections from the TP shards (a collective over
        the attention TP group; every rank calls it for every layer)."""
        if self.prefill_wqkv_full is None:
            return
        lins = (self.wqkv, self.wo)
        if not all(
            isinstance(m.quant_method, UnquantizedLinearMethod) and m.bias is None
            for m in lins
        ):
            raise ValueError(
                "SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN needs unquantized, "
                "bias-free wqkv and wo"
            )
        _sp.gather_head_parallel_weights(
            self.wqkv.weight.data,
            self.wo.weight.data,
            self.prefill_wqkv_full,
            self.prefill_wo_full,
            get_parallel().attn_tp_group.device_group,
        )

    def forward(
        self, hidden_states, positions, forward_batch, sp=None, skip_all_reduce=False
    ):
        """With `skip_all_reduce` (SGLANG_OPT_ERGO_AR_NORM_FUSION; not with `sp`),
        this rank's partial of `wo`, for a caller that all-reduces it."""
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        if sp is None and _QKV_GEMM_EPILOGUE and _FUSE_QK_NORM_ROPE_KV:
            q = self._qkv_norm_rope_store_kv(hidden_states, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self.wo(out, skip_all_reduce=skip_all_reduce)[0]
        qkv = self._project_qkv(hidden_states, sp)
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        if (
            _PREFILL_QK_ROPE_KV
            and forward_batch.forward_mode == ForwardMode.EXTEND
            # A breakable prefill graph runs attention (and its K/V store of the
            # real rows) eagerly between captured segments; the fused store would
            # run in the captured segment over the bucket's padded rows, so graph
            # passes keep the stock chain.
            and not is_in_breakable_cuda_graph()
        ):
            q = self._prefill_norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self._project_out(out, sp, skip_all_reduce)
        if _FUSE_QK_NORM_ROPE_KV:
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self._project_out(out, sp, skip_all_reduce)
        if _FUSE_QK_NORM:
            qn, kn = self.q_norm, self.k_norm
            q, k = fused_qk_rmsnorm_from_qkv(
                qkv,
                qn.weight,
                kn.weight,
                qn.eps,
                q_size=qs,
                k_size=kvs,
                head_dim=self.head_dim,
            )
            v = qkv[:, qs + kvs :]
        else:
            q, k, v = qkv.split([qs, kvs, kvs], dim=-1)
            q, k = self._norm_heads(q, self.q_norm), self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        out = self.attn(q, k, v, forward_batch)
        return self._project_out(out, sp, skip_all_reduce)

    def _project_qkv(self, hidden_states, sp) -> torch.Tensor:
        """wqkv of every token of the pass. Under a sequence-parallel extend
        `hidden_states` is this rank's rows: the heads in between see every
        token, so the rows are gathered first (or, head-parallel, projected
        through the whole wqkv and the head blocks exchanged)."""
        hp = sp is not None and sp.head_parallel is not None
        if hp and self.prefill_wqkv_full is not None:
            # This rank's rows through the whole wqkv, then the heads exchanged.
            w = self.prefill_wqkv_full
            return _sp.head_parallel_qkv(hidden_states, w, sp.head_parallel)[
                : sp.num_tokens
            ]
        if sp is not None:
            hidden_states = sp.gather(hidden_states)[: sp.num_tokens]
        return self.wqkv(hidden_states)[0]

    def _project_out(self, attn_out, sp, skip_all_reduce=False) -> torch.Tensor:
        """wo summed over TP; under a sequence-parallel extend, this rank's
        rows of that sum (reduce-scattered instead of all-reduced). With
        `skip_all_reduce` (never with `sp`), this rank's partial."""
        hp = sp is not None and sp.head_parallel is not None
        if hp and self.prefill_wo_full is not None:
            # Every head of this rank's rows exchanged, then the whole wo.
            w, n = self.prefill_wo_full, sp.padded_tokens
            return _sp.head_parallel_out(attn_out, n, w, sp.head_parallel)
        if sp is not None:
            return sp.row_parallel(self.wo, attn_out)
        return self.wo(attn_out, skip_all_reduce=skip_all_reduce)[0]

    def _fused_kv_write_target(self, forward_batch, extend: bool = False):
        """The backend's fused K/V store target for this layer, or None when it has
        none for this pass or the layer's RoPE is not the fused kernels' (GPT-J
        pairs, full-width rotation, fp32 table). `extend`: for an EXTEND pass
        (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV)."""
        rope = self.rotary_emb
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and not rope._force_native
        ):
            return None
        target_fn = getattr(get_attn_backend(), "fused_kv_write_target", None)
        if target_fn is None:
            return None
        if extend:
            try:
                return target_fn(self.attn, forward_batch, extend=True)
            except TypeError:
                # A backend whose fused store target has no extend form.
                return None
        return target_fn(self.attn, forward_batch)

    def _norm_rope_store_kv(self, qkv, positions, forward_batch):
        """BF16 Q normed and rotated, with K/V already in the layer's cache (FP8 or
        BF16); None when the backend would not take its fused store."""
        target = self._fused_kv_write_target(forward_batch)
        if target is None or qkv.dtype != torch.bfloat16:
            return None
        rope, qn = self.rotary_emb, self.q_norm
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        if (
            _VERIFY_QK_ROPE_KV_MIN_ROWS
            and qkv.shape[0] >= _VERIFY_QK_ROPE_KV_MIN_ROWS
            and self.head_dim == 128
            and kvs == self.head_dim
            and (qs // self.head_dim) & (qs // self.head_dim - 1) == 0
            and target.k_cache.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        ):
            from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
                fused_qk_rope_kv_rows,
            )

            return fused_qk_rope_kv_rows(
                qkv,
                qn.weight,
                self.k_norm.weight,
                qn.eps,
                q_size=qs,
                k_size=kvs,
                head_dim=self.head_dim,
                k_cache=target.k_cache,
                v_cache=target.v_cache,
                cache_loc=target.cache_loc,
                k_scale=target.k_scale,
                v_scale=target.v_scale,
                positions=positions if rope is not None else None,
                cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
                rows=_VERIFY_QK_ROPE_KV_ROWS,
            )
        return fused_qk_rmsnorm_rope_kv_from_qkv(
            qkv,
            qn.weight,
            self.k_norm.weight,
            qn.eps,
            q_size=self.wqkv.q_proj_shard_size,
            k_size=self.wqkv.kv_proj_shard_size,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
        )

    def _prefill_norm_rope_store_kv(self, qkv, positions, forward_batch):
        """`_norm_rope_store_kv` for an EXTEND pass, as one token-major launch
        (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV): bf16 Q with K/V already in the cache,
        or None when the backend would not take its fused store path."""
        target = self._fused_kv_write_target(forward_batch, extend=True)
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        if (
            target is None
            or qkv.dtype != torch.bfloat16
            or self.head_dim != 128
            or kvs != self.head_dim
            or (qs // self.head_dim) & (qs // self.head_dim - 1)
            or target.cache_loc.shape != (qkv.shape[0],)
            or target.k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        ):
            return None
        rope = self.rotary_emb
        if rope is not None and not (
            positions.shape == (qkv.shape[0],) and positions.stride(0) == 1
        ):
            return None
        from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
            fused_qk_rope_kv_rows,
        )

        return fused_qk_rope_kv_rows(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=qs,
            k_size=kvs,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc.contiguous(),
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            rows=_PREFILL_QK_ROPE_KV_ROWS,
        )

    def _qkv_norm_rope_store_kv(self, hidden_states, positions, forward_batch):
        """`_norm_rope_store_kv(wqkv(hidden_states), ...)` as one warp split-K GEMM
        with the norm, RoPE and K/V store in its epilogue
        (SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE, same bytes); None where it does not
        apply (then the caller takes the unfused path)."""
        weight, m = self.wqkv.weight, hidden_states.shape[0]
        tactic = _qkv_epilogue_tactic(m, *weight.shape)
        if tactic is None or not (
            self.head_dim == 128
            and hidden_states.dim() == 2
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and weight.is_contiguous()
            and hidden_states.data_ptr() % 32 == 0
            and weight.data_ptr() % 32 == 0
            and getattr(self.wqkv, "bias", None) is None
            and isinstance(self.wqkv.quant_method, UnquantizedLinearMethod)
            and positions.dim() == 1
            and positions.dtype == torch.int64
            and positions.is_contiguous()
        ):
            return None
        target = self._fused_kv_write_target(forward_batch)
        if target is None:
            return None
        # The layer's pool dtype: FP8 E4M3 (scaled) or BF16 (the BF16 SWA window
        # sub-pool, SGLANG_OPT_SWA_KV_CACHE_DTYPE).
        kc, vc, loc = target.k_cache, target.v_cache, target.cache_loc
        if (
            kc.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
            or vc.dtype != kc.dtype
            or loc.dtype != torch.int64
            or not loc.is_contiguous()
            or loc.shape[0] != m
            or kc.stride(1) != 1
            or vc.stride(1) != 1
        ):
            return None
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
        )
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk_qkv import (
            qkv_epilogue_compile_key,
            qkv_epilogue_compiled,
            run_qkv_norm_rope_kv,
        )

        tactic, rope, qn = WarpSplitKTactic(*tactic), self.rotary_emb, self.q_norm
        n_q, n_kv = self.wqkv.num_heads, self.wqkv.num_kv_heads
        capturing = get_is_capture_mode() or torch.cuda.is_current_stream_capturing()
        if capturing and not qkv_epilogue_compiled(
            qkv_epilogue_compile_key(
                hidden_states.device.index,
                *weight.shape,
                tactic,
                num_q_heads=n_q,
                num_kv_heads=n_kv,
                eps=qn.eps,
                apply_rope=rope is not None,
                norm_weight_dtype=qn.weight.dtype,
                loc_dtype=loc.dtype,
                pos_dtype=positions.dtype,
                early_trigger=_QKV_GEMM_EARLY_TRIGGER,
                store_fp8_kv=kc.dtype == torch.float8_e4m3fn,
            )
        ):
            # Not precompiled: no JIT compile under graph capture. Never expected
            # (_precompile_qkv_epilogue covers every pool dtype the layer can get).
            sliding = self.attn.sliding_window_size >= 0
            _warn_qkv_epilogue_not_precompiled(sliding, kc.dtype, m)
            return None
        return run_qkv_norm_rope_kv(
            hidden_states,
            weight.T,
            hidden_states.new_empty((m, weight.shape[0])),
            tactic,
            q_weight=qn.weight,
            k_weight=self.k_norm.weight,
            eps=qn.eps,
            num_q_heads=n_q,
            num_kv_heads=n_kv,
            k_cache=kc,
            v_cache=vc,
            cache_loc=loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            early_trigger=_QKV_GEMM_EARLY_TRIGGER,
        )

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(rows, norm.weight, norm.eps).view(heads.shape)


class ErgoDenseFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, gated: bool, prefix: str) -> None:
        super().__init__()
        h = c.hidden_size
        d = c.intermediate_size if gated else c.first_dense_intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp"}
        if gated:
            p_ug = add_prefix("up_gate", prefix)
            self.up_gate = _lin.MergedColumnParallelLinear(h, [d, d], prefix=p_ug, **kw)
        else:
            p_up = add_prefix("up", prefix)
            self.up = _lin.ColumnParallelLinear(h, d, prefix=p_up, **kw)
        dn = {"prefix": add_prefix("down", prefix), "use_dp_attention_reduce": True}
        self.down, self._gated = _lin.RowParallelLinear(d, h, **dn, **kw), gated

    def forward(self, hidden_states, forward_batch, sp=None) -> torch.Tensor:
        # Sequence-parallel extend: every token in, this rank's rows out.
        if sp is not None:
            hidden_states = sp.gather(hidden_states)
        if self._gated:
            up, gate = self.up_gate(hidden_states)[0].chunk(2, dim=-1)
            act = up * F.silu(gate)
        else:
            act = relu2(self.up(hidden_states)[0], fast_math=False)
        return self.down(act)[0] if sp is None else sp.row_parallel(self.down, act)


class ErgoMoEFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        # --moe-a2a-backend none with EP: all-reduce EP over the attention TP group.
        self.allreduce_ep = p.moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        if self.allreduce_ep and self.attn_tp_size != p.moe_ep_size:
            msg = "Ergo all-reduce EP (--moe-a2a-backend none) needs attention TP"
            raise ValueError(f"{msg} over the whole EP group (no attention DP).")
        # --moe-a2a-backend megamoe: DeepGEMM MegaMoE runs dispatch, the experts,
        # their norms and the combine in one kernel (layers/moe/ergo_mega_moe.py).
        self.use_mega_moe = get_moe_a2a_backend().is_megamoe()
        if self.use_mega_moe:
            check_ergo_mega_moe_parallelism()
        n_loc = ne // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        # flashinfer_mxfp4 keeps the dispatcher's global expert ids (its kernel
        # takes the local offset); the route finalizer indexes local experts.
        self.global_topk_ids = (
            get_moe_runner_backend().is_flashinfer_mxfp4() and p.moe_ep_size > 1
        )
        self.gate_kernel = nn.Parameter(torch.empty(ne, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(ne, dtype=torch.float32))
        tk = {"top_k": c.num_experts_per_tok, "layer_id": lid, "renormalize": True}
        tk |= {"scoring_func": "sigmoid", "correction_bias": self.router_bias}
        tk |= {"routed_scaling_factor": c.moe_routed_scaling_factor}
        tk |= {"apply_routed_scaling_factor_on_output": True}
        self.topk_router = TopK(**tk, output_format=TopKOutputFormat.STANDARD)
        is_mxfp8 = isinstance(qcfg, Fp8Config) and qcfg.use_mxfp8
        dg = get_moe_runner_backend().is_deep_gemm()
        q_on_load = is_mxfp8 and not qcfg.is_checkpoint_fp8_serialized and dg
        self.quantize_experts_on_load = q_on_load
        ex_qcfg = copy.copy(qcfg) if q_on_load else qcfg
        if q_on_load:
            ex_qcfg.is_checkpoint_fp8_serialized = True
        pf = lambda n: add_prefix(n, prefix)
        ex = {"num_experts": ne, "top_k": c.num_experts_per_tok, "hidden_size": h}
        ex |= {"intermediate_size": c.moe_intermediate_size, "layer_id": lid}
        ex |= {"quant_config": ex_qcfg, "prefix": pf("experts")}
        ex |= {"activation": "relu2", "is_gated": False, "inplace": False}
        self.experts = FusedMoE(**ex, no_combine=True, no_combine_rows=True)
        self.expert_output_norm = ErgoNormScale((ne, h))
        self.routed_scaling_factor = c.moe_routed_scaling_factor
        # Decode / verify steps of <= 8 rows on the persistent experts kernel
        # (SGLANG_OPT_ERGO_PERSISTENT_EXPERTS); its own window of expert copies.
        self.persistent_experts = None
        qm = self.experts.quant_method
        if (
            self.allreduce_ep
            and isinstance(qm, Mxfp4MoEMethod)
            and not isinstance(qm, Mxfp4OnlineMoEMethod)
            and ergo_persistent_experts_supported(
                hidden_size=h,
                intermediate_size=c.moe_intermediate_size,
                num_experts=ne,
                top_k=c.num_experts_per_tok,
                ep_size=p.moe_ep_size,
            )
        ):
            self.persistent_experts = ErgoPersistentExpertsWeights(
                rank=p.moe_ep_rank,
                windows=envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get(),
            )
        sh_tp = p.enable_shared_experts_attn_tp and self.attn_tp_size > 1
        self.shard_shared_expert = sh_tp
        si = c.shared_intermediate_size
        s_kw = {"bias": False, "parallel_group": "attn_tp" if sh_tp else "replicated"}
        self.shared_up_proj = _lin.ColumnParallelLinear(
            h, si, prefix=pf("shared_up_proj"), **s_kw
        )
        d_kw = {"prefix": pf("shared_down_proj"), "use_dp_attention_reduce": sh_tp}
        self.shared_down_proj = _lin.RowParallelLinear(si, h, **d_kw, **s_kw)
        self.shared_expert_output_norm = ErgoNormScale((h,))
        # SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT: the whole TP-sharded shared
        # expert too, [out, in], for this rank's rows of a sequence-parallel extend
        # (filled by the loader); None otherwise. Decode keeps the sharded copy.
        rep = sh_tp and envs.SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT.get()
        rep = rep and _sp.seq_parallel_requested()
        dt = self.shared_up_proj.weight.dtype
        for name, shape in (
            ("prefill_shared_up", (si, h)),
            ("prefill_shared_down", (h, si)),
        ):
            buf = torch.empty(shape, dtype=dt) if rep else None
            self.register_buffer(name, buf, persistent=False)

    def forward(self, x: torch.Tensor, fb, sp=None) -> torch.Tensor:
        if sp is not None:
            return self._seq_parallel_forward(x, sp)
        return self.moe_output(*self.forward_parts(x, fb), x.dtype)

    def forward_parts(self, x: torch.Tensor, fb):
        """The reduced shared-expert output before its norm and the reduced
        routed sum, [T, H] each (`forward` is `moe_output` of them)."""
        if self.use_mega_moe:
            return self._mega_moe_forward(x, fb)
        if self.allreduce_ep:
            return self._allreduce_ep_forward(x, fb)
        sh, _ = self.shared_down_proj(_up_relu2(self.shared_up_proj, x))
        if self.attn_tp_size == 1:
            routed = self._run_routed_experts(x)
        else:
            q, rem = divmod(n := x.shape[0], self.attn_tp_size)
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            shard = x.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            r_sl, grp = self._run_routed_experts(shard), get_parallel().attn_tp_group
            if n == 0 or rem == 0:
                routed = r_sl if n == 0 else grp.all_gather(r_sl, dim=0)
            else:
                sz, h = q + 1, r_sl.shape[-1]
                pad = r_sl if r_sl.shape[0] == sz else r_sl.new_zeros((sz, h))
                if pad is not r_sl:
                    pad[: r_sl.shape[0]] = r_sl
                g = grp.all_gather(pad, dim=0).view(self.attn_tp_size, sz, h)
                head, tail = g[:rem].reshape(-1, h), g[rem:, :q].reshape(-1, h)
                routed = head if q == 0 else torch.cat((head, tail), 0)
        return sh, routed

    def _allreduce_ep_forward(self, x: torch.Tensor, fb):
        # Every rank holds all tokens: its local experts run on all of them and
        # one all-reduce sums the ranks' partials. In decode and verify, the
        # TP-sharded shared expert's partial rides the same all-reduce, packed
        # apart from the routed rows because its RMSNorm follows the reduction.
        mode = fb.forward_mode
        pack = self.shard_shared_expert and (
            mode.is_decode_or_idle() or mode.is_target_verify()
        )
        n = x.shape[0]
        if self._use_persistent_experts(x, fb):
            return self._persistent_experts_forward(x, pack)
        side = None
        if pack and n and _ROUTER_SIDE_STREAM_EP and x.is_cuda:
            tk = self.topk_router if _ROUTER_SIDE_STREAM_EP_TOPK else None
            side = _SideRouterLogits(x, self.gate_kernel, topk=tk)
        sh = _up_relu2(self.shared_up_proj, x)
        grp = get_parallel().attn_tp_group
        qm = self.shared_down_proj.quant_method
        if pack and n and _FUSED_MOE_FINALIZE and hasattr(qm, "apply_into"):
            # SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE: the shared down projection and
            # the routed finalize write the buffer's halves themselves (no pack);
            # only quant methods that write into caller-owned storage can.
            with use_symmetric_memory(grp):
                buf = x.new_empty((2 * n, x.shape[-1]))
            self.shared_down_proj(sh, skip_all_reduce=True, output_tensor=buf[:n])
            self._run_routed_experts(x, out=buf[n:], side=side)
        else:
            sh, _ = self.shared_down_proj(sh, skip_all_reduce=pack)
            routed = self._run_routed_experts(x, side=side)
            if pack:
                with use_symmetric_memory(grp):
                    buf = sh.new_empty((2 * n, sh.shape[-1]))
                pack_shared_routed(buf, sh, routed, 0)
        if pack:
            buf = grp.all_reduce(buf) if n else buf
            sh, routed = buf[:n], buf[n:]
        elif n:
            routed = grp.all_reduce(routed)
        return sh, routed

    def forward_partials(self, x: torch.Tensor, fb):
        """This rank's unreduced shared-expert and routed-expert partials, [T, H] bf16
        each, for a caller that all-reduces them together fused with the boundary
        norms (SGLANG_OPT_ERGO_AR_NORM_FUSION); None, with nothing run, where
        `_allreduce_ep_forward` would not pack both into one all-reduce, and for
        the persistent experts kernel's rows (it all-reduces them itself) unless
        SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY."""
        mode = fb.forward_mode
        persistent = self._use_persistent_experts(x, fb)
        if not (
            self.allreduce_ep
            and self.shard_shared_expert
            and x.shape[0] > 0
            and x.dtype == torch.bfloat16
            and (mode.is_decode_or_idle() or mode.is_target_verify())
            and (_PE_PUSH_BOUNDARY or not persistent)
        ):
            return None
        if persistent:
            return self._persistent_experts_partials(x)
        side = None
        if _ROUTER_SIDE_STREAM_EP and x.is_cuda:
            tk = self.topk_router if _ROUTER_SIDE_STREAM_EP_TOPK else None
            side = _SideRouterLogits(x, self.gate_kernel, topk=tk)
        sh = _up_relu2(self.shared_up_proj, x)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=True)
        # The pack kernel casts the routed rows to the shared rows' dtype too.
        return sh, self._run_routed_experts(x, side=side).to(sh.dtype)

    def forward_mega_moe_split(self, x: torch.Tensor, fb, comm):
        """The producer half of the split-phase shared all-reduce
        (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): the shared expert without its
        all-reduce, this rank's partial pushed by `ergo_shared_partial_push` on a side
        stream forked right after the down projection (on the TPC MegaMoE leaves
        free), then MegaMoE on the current stream (its routing front on its own side
        stream with SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM), then the push stream
        joined back, so the caller's consumer runs after this rank's push. Returns
        MegaMoE's routed rows, [T, H] bf16 (a view of its symmetric buffer, valid
        until the next MegaMoE launch); None, with nothing run, outside MegaMoE decode
        / target verify with a TP-sharded bf16 shared expert, or with NCCL symmetric
        memory on (`record_stream` does not track its pool).

        Hazards: the push reads the plane's phase after this layer's attention
        all-reduce (stream order through the fork) and before its consumer commits
        (the join), with no plane kernel in between. A peer pushes into this rank's
        slots for the next round only after the next attention all-reduce, which needs
        this rank's consumer to have restored the empty markers. The push polls
        nothing, so MegaMoE's grid barrier never waits for it."""
        mode = fb.forward_mode
        if not (
            self.use_mega_moe
            and self.shard_shared_expert
            and x.shape[0] > 0
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and (mode.is_decode_or_idle() or mode.is_target_verify())
        ):
            return None
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_enabled,
        )

        if is_symmetric_memory_enabled():
            return None
        from sglang.kernels.ops.communication.fused_all_reduce import push

        side_route = None
        if envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get():
            # The routing front runs beside the shared expert (None: it stays in
            # forward_ergo_mega_moe).
            side_route = ErgoMegaMoeSideRoute.start(self, x)
        sh = _up_relu2(self.shared_up_proj, x)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=True)
        if sh.dtype != torch.bfloat16 or sh.shape != x.shape:
            raise RuntimeError(
                "SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE: the shared expert's partial "
                f"must be bf16 {tuple(x.shape)}, got {sh.dtype} {tuple(sh.shape)}"
            )
        sh = sh.contiguous()
        main = torch.cuda.current_stream(x.device)
        side = _shared_split_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            push.ergo_shared_partial_push(
                comm,
                sh,
                num_ctas=_SHARED_AR_SPLIT_PUSH_CTAS,
                num_threads=_SHARED_AR_SPLIT_PUSH_THREADS,
                delay_ns=_SHARED_AR_SPLIT_PUSH_DELAY_US * 1000,
            )
        # Only the push reads the partial: keep its memory until it has.
        sh.record_stream(side)
        if side_route is not None:
            routed = side_route.launch(self)
        else:
            routed = forward_ergo_mega_moe(self, x)
        main.wait_stream(side)
        return routed

    def _use_persistent_experts(self, x: torch.Tensor, fb) -> bool:
        if self.persistent_experts is None or not 1 <= x.shape[0] <= 8:
            return False
        mode = fb.forward_mode
        return mode.is_decode() or mode.is_target_verify()

    def _persistent_experts_forward(self, x: torch.Tensor, pack: bool):
        # The kernel routes, runs the window experts, normalizes and sums the
        # routes, and all-reduces them with the shared partial (pack) itself.
        side = None
        if _ROUTER_SIDE_STREAM and x.is_cuda:
            side = _SideRouterLogits(x, self.gate_kernel)
        sh = _up_relu2(self.shared_up_proj, x)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=pack)
        routed, sh_sum = forward_ergo_persistent_experts(
            weights=self.persistent_experts,
            hidden_states=x,
            router_logits=self.compute_router_logits(x) if side is None else side.get(),
            router_bias=self.router_bias,
            shared_partial=sh if pack else None,
            routed_scaling_factor=self.routed_scaling_factor,
            eps=self.rms_norm_eps,
        )
        return sh_sum if pack else sh, routed

    def _persistent_experts_partials(self, x: torch.Tensor):
        # SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY: the kernel without its exchange; this
        # rank's shared and routed partials for the caller's push MoE boundary.
        # With SGLANG_OPT_ERGO_PE_RAW_TAIL the routed "partial" is a dict of the
        # experts' raw outputs, summed in the push boundary's prologue.
        side = None
        if _ROUTER_SIDE_STREAM and x.is_cuda:
            side = _SideRouterLogits(x, self.gate_kernel)
        sh = _up_relu2(self.shared_up_proj, x)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=True)
        raw = _PE_RAW_TAIL and persistent_experts_raw_tail()
        fwd = (
            forward_ergo_persistent_experts_raw
            if raw
            else forward_ergo_persistent_experts_partial
        )
        routed = fwd(
            weights=self.persistent_experts,
            hidden_states=x,
            router_logits=self.compute_router_logits(x) if side is None else side.get(),
            router_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            eps=self.rms_norm_eps,
        )
        return sh, routed

    def _mega_moe_forward(self, x: torch.Tensor, fb):
        # MegaMoE returns every rank's routed rows already gathered, so the
        # shared expert reduces on its own.
        mode = fb.forward_mode
        side = None
        if envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get() and (
            mode.is_decode_or_idle() or mode.is_target_verify()
        ):
            # The routing front runs beside the shared expert.
            side = ErgoMegaMoeSideRoute.start(self, x)
        sh, _ = self.shared_down_proj(_up_relu2(self.shared_up_proj, x))
        routed = forward_ergo_mega_moe(self, x) if side is None else side.launch(self)
        return sh, routed

    def compute_router_logits(self, x: torch.Tensor) -> torch.Tensor:
        return _router_logits(x, self.gate_kernel)

    def router_gemv_plan(self, x: torch.Tensor) -> tuple[int, int, bool] | None:
        """compute_router_logits' JIT GEMV build for ``x`` (max_tokens,
        slices_per_cta, stage_weights), or None when it takes the GEMM."""
        return _router_gemv_plan(x, self.gate_kernel)

    def mega_moe_buffer(self):
        """The MegaMoE symmetric buffer; `allocate_mega_moe_buffers` creates it
        before the KV cache is sized."""
        return get_ergo_mega_moe_buffer(self)

    def _seq_parallel_forward(self, x: torch.Tensor, sp) -> torch.Tensor:
        """`forward` of this rank's rows of a sequence-parallel extend pass."""
        return self.moe_output(*self.seq_parallel_parts(x, sp), x.dtype)

    def moe_output(self, sh: torch.Tensor, routed: torch.Tensor, dtype):
        """The layer's output from `forward_parts` / `seq_parallel_parts`: the
        shared expert's norm (in place) plus the routed sum, rounded to `dtype`."""
        sh_sc = self.shared_expert_output_norm.scale
        sh_n = _rms_norm_rows_(sh, sh_sc, self.rms_norm_eps)
        return (routed.float() + sh_n.float()).to(dtype)

    def seq_parallel_parts(self, x: torch.Tensor, sp):
        """The shared expert's output before its norm and the routed experts'
        sum on this rank's rows of a sequence-parallel extend, both [rows, h]."""
        # The TP-sharded shared expert and all-reduce EP's experts see every token.
        replicated = self.prefill_shared_up is not None
        sharded = self.shard_shared_expert and not replicated
        all_rows = sp.gather(x) if sharded or self.allreduce_ep else None
        if replicated:
            # The whole shared expert on this rank's rows: nothing to gather or
            # reduce.
            up, down = self.prefill_shared_up, self.prefill_shared_down
            sh = F.linear(relu2(F.linear(x, up), fast_math=False), down)
        elif sharded:
            # Sharded along the intermediate dim: its partial sums are
            # reduce-scattered onto the rows.
            sh, _ = self.shared_up_proj(all_rows)
            sh = sp.row_parallel(self.shared_down_proj, relu2(sh, fast_math=False))
        else:
            sh, _ = self.shared_up_proj(x)
            sh, _ = self.shared_down_proj(relu2(sh, fast_math=False))
        return sh, self._seq_parallel_routed(x, all_rows, sp)

    def _seq_parallel_routed(self, x, all_rows, sp) -> torch.Tensor:
        """The routed experts' sum on this rank's rows, [rows, h] (padding rows
        zero). `x`: this rank's rows; `all_rows`: every rank's (all-reduce EP)."""
        if self.use_mega_moe:
            # SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL: this rank's rows in, this rank's
            # rows out (the slice the replicated path routes), with no broadcast
            # of the result.
            return forward_ergo_mega_moe_rows(self, x, sp.num_real_rows)
        if self.allreduce_ep:
            # Every rank runs its own experts on every token; the partial sums
            # are reduce-scattered onto the rows instead of all-reduced.
            rows = all_rows[: sp.num_tokens]
            # The routed finalize writes straight into the symmetric reduce-scatter
            # buffer where it can (SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE); otherwise
            # _run_routed_experts copies its result there.
            return sp.reduce_scatter_computed(
                lambda out: self._run_routed_experts(rows, out=out), rows.dtype
            )
        # An all-to-all backend routes this rank's rows, the slice the replicated
        # path routes, and keeps the result: nothing to gather.
        return sp.pad_rows(self._run_routed_experts(x[: sp.num_real_rows]))

    def _run_routed_experts(self, x: torch.Tensor, out=None, side=None) -> torch.Tensor:
        # out: [num_tokens, hidden] storage for the result, when given. side: the
        # side-stream router (_SideRouterLogits), joined here.
        if side is not None:
            logits, topk_out = side.join()
        else:
            logits, topk_out = self.compute_router_logits(x), None
        if topk_out is None:
            topk_out = self.topk_router(x, logits)
        disp = self.experts.dispatcher
        d_out = disp.dispatch(hidden_states=x, topk_output=topk_out)
        routes = self.experts.run_moe_core(dispatch_output=d_out)
        fin = self._finalize_routes(d_out, routes, out=out)
        routed = disp.combine(combine_input=fin)
        if out is not None and routed.data_ptr() != out.data_ptr():
            return out.copy_(routed)
        return routed

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """The routes' expert ids on this rank as int32, -1 for another rank's."""
        if not self.global_topk_ids:
            return topk_ids.to(torch.int32)
        local = topk_ids.to(torch.int32) - self.first_local_expert_id
        num_local = self.end_local_expert_id - self.first_local_expert_id
        return torch.where((local >= 0) & (local < num_local), local, -1)

    def _finalize_routes(
        self, d_out: _td.DispatchOutput, routes: _td.CombineInput, out=None
    ):
        # Into `out` where the layout allows (the caller copies otherwise).
        lo, hi = self.first_local_expert_id, self.end_local_expert_id
        sc, hs = self.expert_output_norm.scale[lo:hi], routes.hidden_states
        eps = self.rms_norm_eps
        if isinstance(routes, _td.PermutedRoutes):
            # flashinfer_prims_ts (all-reduce EP): rows in the runner's
            # expert-grouped order, indexed per route of the token rows.
            r = routes
            rows = (r.route_rows, r.route_experts, r.route_weights)
            kw = {"top_k": r.top_k, "num_out_rows": r.num_out_rows}
            out = expert_rmsnorm_permuted_routes(hs, *rows, sc, eps, **kw)
            return StandardCombineInput(out)
        is_std = isinstance(routes, StandardCombineInput)
        if is_std and routes.route_index is not None and _FUSED_MOE_FINALIZE:
            # Global ids with this rank's offset (flashinfer_mxfp4) or local ids
            # with 0; only the token's local routes are read.
            tk, off = d_out.topk_output, lo if self.global_topk_ids else 0
            ids, w = tk.topk_ids, tk.topk_weights.float()
            out = _ep.expert_rmsnorm_weighted_sum_indexed_global(
                hs,
                routes.route_index,
                ids,
                off,
                w,
                sc,
                eps,
                out=out,
                use_pdl=_FUSED_MOE_FINALIZE_PDL,
                col_splits=_FUSED_MOE_FINALIZE_COL_SPLITS,
            )
            return StandardCombineInput(out)
        if is_std and routes.route_index is not None:
            # Expert-sorted rows + each route's row: only local routes are read.
            tk = d_out.topk_output
            ids, w = self._local_expert_ids(tk.topk_ids), tk.topk_weights.float()
            out = _ep.expert_rmsnorm_weighted_sum_indexed(
                hs, routes.route_index, ids, w, sc, eps
            )
            return StandardCombineInput(out)
        if is_std or routes.routewise_layout == _td.RoutewiseLayout.TOKEN_TOPK:
            ids = d_out.topk_output.topk_ids if is_std else d_out.topk_ids
            w = d_out.topk_output.topk_weights if is_std else routes.topk_weights
            out = _ep.expert_rmsnorm_weighted_sum(
                hs, ids.to(torch.int32), w.float(), sc, eps
            )
            cls = StandardCombineInput if is_std else DeepEPv2CombineInput
            return cls(out) if is_std else cls(out, routes.topk_weights)
        assert isinstance(routes, DeepEPv2CombineInput)
        tp = min(32, max(8, -(-d_out.expected_m // 32)))
        rw, ends = routes.topk_weights.float(), d_out.psum_num_recv_tokens_per_expert
        kw = {"alignment": d_out.expert_alignment, "token_programs": tp}
        _ep.expert_rmsnorm_masked_inplace(hs, ends, sc, eps, **kw, route_weights=rw)
        return DeepEPv2CombineInput(hs, None)


class ErgoRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size, dtype=torch.float32)), eps

    forward = lambda s, x: F.rms_norm(x.float(), s.weight.shape, s.weight, s.eps)


class ErgoNormScale(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, h: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(h, dtype=torch.float32))
        for buf in ("branch_coefficient", "residual_coefficient"):
            self.register_buffer(buf, torch.empty(h, dtype=torch.float32), False)

    forward = lambda s, b, r: s.branch_coefficient * b + s.residual_coefficient * r

    def refresh_coefficients(self) -> None:
        s = self.scale.data
        sig = torch.sigmoid(s)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sig)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        hi = sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))
        rc = torch.where(s < 1.0, torch.sqrt(1.0 - sig * sig), hi)
        self.residual_coefficient.copy_(rc)


def _embed_gather_mode() -> int:
    """SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER, checked: 0 (the embedding's
    all-reduce) or 2 (extend rows read from the owning rank's shard)."""
    mode = envs.SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER.get()
    if mode not in (0, 2):
        raise ValueError(f"SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER={mode}: 0 or 2")
    return mode


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _blend(br, res, bn: ErgoRMSNorm, blend: ErgoResidual, nn_: ErgoRMSNorm):
    if br.shape[0] == 0:
        res = blend(bn(br), res)
        return res, nn_(res).to(br.dtype)
    bc, rc = blend.branch_coefficient, blend.residual_coefficient
    return ergo_norm_residual_norm(br, res, bn.weight, bc, rc, nn_.weight, eps=bn.eps)


def _ar_norm_boundary(comm, partial, res, bn, blend, nn_, two_shot: bool):
    """`_blend(allreduce(partial), res, bn, blend, nn_)` as one push kernel (2-shot
    with `two_shot`; SGLANG_OPT_ERGO_AR_NORM_FUSION)."""
    from sglang.kernels.ops.communication.fused_all_reduce import push

    return push.all_reduce_ergo_norm_residual_norm(
        comm,
        partial.contiguous(),
        res.contiguous(),
        branch_norm_weight=bn.weight,
        branch_coefficient=blend.branch_coefficient,
        residual_coefficient=blend.residual_coefficient,
        next_norm_weight=nn_.weight,
        eps=bn.eps,
        cluster_size=_ar_norm_cluster(partial.shape[1], partial.shape[0]),
        trigger_after_push=_AR_NORM_TWO_SHOT_TRIGGER if two_shot else _AR_NORM_TRIGGER,
        two_shot=two_shot,
    )


class _SideRouterLogits:
    """Router logits launched on a side stream forked from the current one; `get`
    joins the side stream into the current one and returns them. The input the side
    stream reads (the caller's tensor, or the current stream's contiguous copy of it)
    is held until `get` and recorded on the side stream, so its memory is not reused
    before the side stream's read; the logits (and top-k outputs), allocated on the
    side stream, are recorded on the current one, which reads and frees them after
    the join. Router launches of successive layers never overlap: each fork follows
    the previous layer's join."""

    def __init__(self, x: torch.Tensor, gate_kernel: torch.Tensor, topk=None):
        main = torch.cuda.current_stream(x.device)
        side = _ROUTER_STREAMS.get(x.device)
        if side is None:
            side = _ROUTER_STREAMS[x.device] = torch.cuda.Stream(device=x.device)
        # A non-contiguous input is copied here on the current stream; only the side
        # stream reads the copy, so keep it until the join and record it there.
        x = x.contiguous()
        side.wait_stream(main)
        topk_output = None
        with torch.cuda.stream(side):
            logits = _router_logits(x, gate_kernel)
            if topk is not None:
                # SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP_TOPK: the routes too.
                topk_output = topk(x, logits)
        x.record_stream(side)
        logits.record_stream(main)
        for t in topk_output or ():
            if isinstance(t, torch.Tensor):
                t.record_stream(main)
        self._input, self._logits, self._topk_output = x, logits, topk_output
        self._main, self._side = main, side

    def get(self) -> torch.Tensor:
        self._main.wait_stream(self._side)
        self._input = None
        return self._logits

    def join(self):
        """Join; the logits and the side stream's top-k output (None without one)."""
        return self.get(), self._topk_output


def _router_gemv_plan(
    x: torch.Tensor, gate_kernel: torch.Tensor
) -> tuple[int, int, bool] | None:
    """(max_tokens, slices_per_cta, stage_weights) of the JIT router GEMV when
    _router_logits takes it for ``x``, else None."""
    if (
        _ROUTER_GEMV
        and x.is_cuda
        and x.dtype == gate_kernel.dtype == torch.bfloat16
        and router_gemv_covered(*x.shape, gate_kernel.shape[0])
    ):
        return (
            router_gemv_token_bucket(x.shape[0]),
            _ROUTER_GEMV_SLICES_PER_CTA,
            _ROUTER_GEMV_STAGE_W,
        )
    return None


def _router_logits(x: torch.Tensor, gate_kernel: torch.Tensor) -> torch.Tensor:
    # fp32 logits of the bf16 rows and the bf16 gate: bf16 x bf16 products are exact
    # in fp32, so both paths match the trainer's fp32 routing (and an fp32 GEMM) up to
    # the order of the fp32 sums. Decode-size batches take the JIT GEMV
    # (SGLANG_OPT_ERGO_ROUTER_GEMV), the rest a bf16 GEMM with fp32 output.
    plan = _router_gemv_plan(x, gate_kernel)
    if plan is not None:
        max_tokens, slices_per_cta, stage_weights = plan
        return router_gemv(
            x.contiguous(),
            gate_kernel,
            max_tokens=max_tokens,
            slices_per_cta=slices_per_cta,
            stage_weights=stage_weights,
        )
    return linear_bf16_fp32(x, gate_kernel)


def _rms_norm_rows_(rows: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rows if rows.shape[0] == 0 else fused_rmsnorm(rows, w, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    sfx = _SHARED_EXPERT_WEIGHT_SUFFIXES
    names = {
        n.removesuffix(".weight") if n.endswith(sfx) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex, qm = mod.experts, mod.experts.quant_method
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    online = mod.quantize_experts_on_load or isinstance(qm, Mxfp4OnlineMoEMethod)
    if not online and ex.w13_weight.element_size() == 1:
        if isinstance(qm, Fp8MoEMethod):
            s1, s2 = ex.w13_weight_scale_inv, ex.w2_weight_scale_inv
        elif isinstance(qm, Mxfp4MoEMethod):
            s1, s2 = ex.w13_weight_scale, ex.w2_weight_scale
        else:
            raise ValueError(f"Unsupported Ergo expert quant: {type(qm).__name__}")
        params |= {"up_proj_scale": s1, "down_proj_scale": s2}
    return params


def _load_checkpoint_weight(mod: nn.Module, leaf: str, weight: torch.Tensor) -> None:
    if isinstance(mod, _lin.QKVParallelLinear):
        hs = mod.head_size
        qs, kvs = mod.total_num_heads * hs, mod.total_num_kv_heads * hs
        for sid, shard in zip(("q", "k", "v"), weight.split([qs, kvs, kvs], dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, _lin.MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod,
        (
            _lin.ColumnParallelLinear,
            _lin.RowParallelLinear,
            _vpe.VocabParallelEmbedding,
        ),
    ):
        mod.weight_loader(mod.weight, weight)
    elif leaf in ("shared_up_proj", "shared_down_proj"):
        lin = getattr(mod, leaf)
        lin.weight_loader(lin.weight, weight.t())
        up = leaf == "shared_up_proj"
        whole = mod.prefill_shared_up if up else mod.prefill_shared_down
        if whole is not None:
            whole.copy_(weight.t())
    elif leaf == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo {leaf}: {tuple(weight.shape)} != {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _load_experts(mod, leaf_name: str, experts: torch.Tensor, first_id: int):
    ex = mod.experts
    qm, param = ex.quant_method, _expert_stack_params(mod)[leaf_name]
    is_mxfp4_online = isinstance(qm, Mxfp4OnlineMoEMethod)
    bad_f = not (experts.is_floating_point() and param.dtype == torch.uint8)
    if is_mxfp4_online and bad_f:
        msg = f"Ergo online MXFP4 {leaf_name}: {experts.dtype}->{param.dtype}"
        raise ValueError(msg)
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if experts.dtype != param.dtype:
            msg = f"Ergo expert {leaf_name}: {experts.dtype} != {param.dtype}"
            raise ValueError(msg)
    lo0 = mod.first_local_expert_id
    lo, hi = max(first_id, lo0), min(first_id + len(experts), mod.end_local_expert_id)
    if lo >= hi:
        return range(0)
    loc_sl, loc = slice(lo - lo0, hi - lo0), experts[lo - first_id : hi - first_id]
    # Packed weights and UE8M0 scales already store the input dim last.
    if mod.quantize_experts_on_load or is_mxfp4_online or param.element_size() != 1:
        loc = loc.transpose(1, 2)
    up = leaf_name == "up_proj"
    if is_mxfp4_online:
        qm.load_online_slab(ex, "w13_weight" if up else "w2_weight", loc_sl, loc)
    elif not mod.quantize_experts_on_load:
        param.data[loc_sl].copy_(loc)
    else:
        scale = ex.w13_weight_scale_inv if up else ex.w2_weight_scale_inv
        loc = loc.to(param.device, ex.params_dtype).contiguous()
        qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
        param.data[loc_sl].copy_(qw.view(loc.shape))
        scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(lo, hi)


# SGLANG_OPT_ERGO_VR_GEMM_TABLE: Ergo-1 TP8 dense BF16 GEMMs on VR (sm_107), measured
# with cold weights under CUDA-graph replay.
# Exact (m, n, k) -> FlashInfer cluster split-K (mma_m, mma_n, split_k, stages); decode
# rows are 5 x batch (DSpark block 4), and the DSpark draft's qkv shares wqkv's shape.
_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t  # shared-expert up: 6.2 -> 2.6-3.5 us (TGV)
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (20, 25, 30)]
    },
    # VR c1 (DSpark block 7, m = 8 x batch): the shared-expert up keeps the split_k of
    # its built-in row (the bits depend on split_k only; split 4 was (64, 16, 4, 10))
    # with faster tiles: 0.25 us a layer at m = 8 (63-layer chain with the router GEMV
    # on the side stream).
    **{(m, 1024, 8192): (64, 8, 4, 14) for m in (4, 8)},
    **{(m, 1024, 8192): (64, 8, 4, 11) for m in (12, 15, 16)},
    **{
        (m, 1280, 8192): t  # wqkv: 4.8-5.1 -> 3.0-3.8 us (cuBLAS)
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t  # dense block up: 7.8-9.6 -> 6.3-7.8 us
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
# Exact (m, n, k) -> FlashInfer warp split-K (output_tile, token_tile, k_tile, stages,
# loaders).
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),  # dense block down: 7.5 -> 6.3 us (TGV)
    (10, 8192, 4096): (16, 16, 128, 6, 1),
    # wqkv at VR c1: the built-in rows' k_tile 256 (the bits depend on k_tile only) with
    # 16 stages; 0.5 us a layer at m = 8 (64-layer QKV + q/k-norm + o_proj chain).
    (8, 1280, 8192): (16, 8, 256, 16, 2),
    (16, 1280, 8192): (16, 8, 256, 16, 2),
}


def _vr_gemm_table_on() -> bool:
    return envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.get() and current_arch().is_sm(10, 7)


def _register_vr_gemm_table() -> bool:
    if not _vr_gemm_table_on():
        return False
    register_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


# SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE: the attention QKV projection with the q/k norm,
# RoPE and K/V store of SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV in its epilogue
# (dense_bf16_gemm_warp_splitk_qkv; same Q and cache bytes). Per (n, k) of this
# rank's QKV weight, (first m, last m, warp split-K tactic). VR (sm_107), with
# SGLANG_OPT_ERGO_VR_GEMM_TABLE: the m whose plain wqkv GEMM is warp split-K with
# k_tile 256 there (the bits depend on k_tile only); the others take cuBLAS or
# cluster split-K. L0 against that table's plain GEMM + Triton kernel, 64 layers:
# at m = 8 no change when an o_proj GEMM follows with PDL, -0.9 us a layer when a
# non-PDL consumer of Q and the cache (as attention) follows; at m = 16 -0.5 / -1.0 us.
_QKV_GEMM_EPILOGUE = envs.SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE.get()
# SGLANG_OPT_ERGO_QKV_GEMM_EARLY_TRIGGER: that kernel releases its PDL dependent when
# its main loop ends instead of at exit; the dependent (attention) still waits for
# the QKV grid before reading Q / K / V (same bits).
_QKV_GEMM_EARLY_TRIGGER = envs.SGLANG_OPT_ERGO_QKV_GEMM_EARLY_TRIGGER.get()
# TP8: 8 q heads + 1 k + 1 v head of 128, hidden 8192.
_QKV_EPILOGUE_TACTICS_SM107 = {
    (1280, 8192): ((8, 8, (16, 8, 256, 16, 2)), (16, 16, (16, 8, 256, 16, 2))),
}
# SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4: also the TP4 / TEP4 per-rank wqkv (16 q +
# 2 k + 2 v heads of 128, hidden 8192: n 2560) at m <= 8 (batch-1 verify, block
# <= 7); the TP8 row's 16-wide tactic is best for n 2560 too. VR L0 (same 64-layer
# chain, m = 8): cuBLAS + Triton 8.94-9.03 us a layer, plain warp split-K + Triton
# 6.89, fused 5.56; Q and K/V bitwise equal to the plain warp split-K + Triton chain
# of the same tactic.
_QKV_GEMM_EPILOGUE_TP4 = envs.SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4.get()
_QKV_EPILOGUE_TACTICS_SM107_TP4 = {
    (2560, 8192): ((1, 8, (16, 8, 256, 16, 2)),),
}


def _qkv_epilogue_table() -> dict:
    if not (_QKV_GEMM_EPILOGUE and _FUSE_QK_NORM_ROPE_KV and _vr_gemm_table_on()):
        return {}
    if _QKV_GEMM_EPILOGUE_TP4:
        return {**_QKV_EPILOGUE_TACTICS_SM107, **_QKV_EPILOGUE_TACTICS_SM107_TP4}
    return _QKV_EPILOGUE_TACTICS_SM107


def _qkv_epilogue_tactic(m: int, n: int, k: int):
    for first, last, tactic in _qkv_epilogue_table().get((n, k), ()):
        if first <= m <= last:
            return tactic
    return None


def _layer_kv_cache_dtypes(sliding: bool) -> tuple:
    """The KV cache dtypes a target layer's pool can have, for kernels compiled
    ahead of graph capture (the pools do not exist yet): the global pool's
    (--kv-cache-dtype) and, for sliding-window layers, the window sub-pool's
    (SGLANG_OPT_SWA_KV_CACHE_DTYPE). Only FP8 E4M3 and BF16 have fused K/V stores;
    "auto" may resolve to either, so both are listed."""
    from sglang.srt.mem_cache.kv_cache_dtype import resolve_swa_kv_cache_dtype
    from sglang.srt.runtime_context import (
        attention_backends,
        get_memory,
        get_model,
        process_model_config,
    )

    fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16
    raw = (get_model().kv_cache_dtype or "auto").strip().lower()
    if raw in ("fp8_e4m3", "mxfp8"):
        dtypes = (fp8,)
    elif raw in ("bf16", "bfloat16"):
        dtypes = (bf16,)
    else:
        dtypes = (fp8, bf16)
    if sliding:
        kw = {"is_hybrid_swa": bool(process_model_config().is_hybrid_swa)}
        kw |= {"unified_memory": bool(get_memory().enable_unified_memory)}
        kw |= {"attention_backends": attention_backends(), "bf16_default": True}
        label = raw if raw in ("fp8_e4m3", "mxfp8") else None

        def window_dtype(d):
            # As the target pool resolves it; a setting the pool refuses (it
            # raises there) keeps the global dtype here.
            try:
                swa, _ = resolve_swa_kv_cache_dtype(d, kv_cache_dtype_str=label, **kw)
            except ValueError:
                return d
            return swa or d

        dtypes = tuple(dict.fromkeys(window_dtype(d) for d in dtypes))
    return tuple(d for d in dtypes if d in (fp8, bf16))


_qkv_epilogue_missing_logged: set = set()


def _warn_qkv_epilogue_not_precompiled(sliding: bool, kv_dtype, m: int) -> None:
    key = (sliding, kv_dtype)
    if key in _qkv_epilogue_missing_logged:
        return
    _qkv_epilogue_missing_logged.add(key)
    msg = (
        "Ergo QKV GEMM epilogue (SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE) not precompiled "
        f"for {'sliding' if sliding else 'global'} layers with a {kv_dtype} KV cache "
        f"(m={m}): this graph captures the unfused QKV GEMM + fused q/k-norm/RoPE/KV "
        "kernel instead"
    )
    # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT (trtllm_mha's no-fallback guard of the
    # BF16 SWA KV gates): a capture-time miss is an error there.
    if envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT.get():
        raise RuntimeError(f"SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT: {msg}")
    logger.warning(msg)


def _precompile_qkv_epilogue(model: nn.Module) -> int:
    """Compile the QKV-epilogue kernels the decode / verify graphs use (sliding
    and global layers, every KV dtype their pool can have, int64 positions and
    cache locations, BF16 Q) before CUDA graph capture; returns how many."""
    table = _qkv_epilogue_table()
    if not table:
        return 0
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
        WarpSplitKTactic,
    )
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk_qkv import (
        HEAD_DIM,
        precompile_qkv_epilogue,
        qkv_epilogue_compile_key,
    )

    keys, device = set(), torch.cuda.current_device()
    for mod in model.modules():
        if not isinstance(mod, ErgoAttention) or mod.head_dim != HEAD_DIM:
            continue
        n, k = mod.wqkv.weight.shape
        sliding = mod.attn.sliding_window_size >= 0
        for kv_dtype in _layer_kv_cache_dtypes(sliding):
            for _, _, tactic in table.get((n, k), ()):
                keys.add(
                    qkv_epilogue_compile_key(
                        device,
                        n,
                        k,
                        WarpSplitKTactic(*tactic),
                        num_q_heads=mod.wqkv.num_heads,
                        num_kv_heads=mod.wqkv.num_kv_heads,
                        eps=mod.q_norm.eps,
                        apply_rope=mod.rotary_emb is not None,
                        norm_weight_dtype=mod.q_norm.weight.dtype,
                        loc_dtype=torch.int64,
                        pos_dtype=torch.int64,
                        store_fp8_kv=kv_dtype == torch.float8_e4m3fn,
                        early_trigger=_QKV_GEMM_EARLY_TRIGGER,
                    )
                )
    for key in keys:
        precompile_qkv_epilogue(key)
    return len(keys)


# SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK: wqkv (8 q + 1 k + 1 v heads of 128 at TP8,
# hidden 8192; the DSpark draft's qkv has the same shape) at 33..64 rows (DSpark
# block 7: 5-8 requests), where cuBLAS runs nvjet split-K 8 plus a splitKreduce
# launch (VR, real weights, 8 requests: +4.35 us GEMM + 1.76 us reduce a layer).
# The cluster split-K reduces its K slices over DSMEM in the kernel (no reduce
# launch) and streams its weight tiles before the PDL wait. VR L0 (one GPU, cold
# weights, 64-call CUDA graph): at 40-64 rows (64, 32, 4, 8) runs 4.73-4.77 us
# chained after a GEMM against cuBLAS 5.53-5.64 (the gain needs the PDL lead the
# server's predecessor gives). From 65 rows cuBLAS wins (best cluster tactic
# (64, 32, 2, 9) 6.09-7.43 us), so _MAX_M stays 64 by default; rows 65..128
# (opt-in via _MAX_M) take (64, 32, 2, 9).
_VR_QKV_WIDE_SHAPE = (1280, 8192)
_VR_QKV_WIDE_TACTIC_LE64 = (64, 32, 4, 8)
_VR_QKV_WIDE_TACTIC_LE128 = (64, 32, 2, 9)


def _vr_qkv_wide_table() -> dict:
    max_m = min(128, max(32, envs.SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK_MAX_M.get()))
    n, k = _VR_QKV_WIDE_SHAPE
    return {
        (m, n, k): _VR_QKV_WIDE_TACTIC_LE64 if m <= 64 else _VR_QKV_WIDE_TACTIC_LE128
        for m in range(33, max_m + 1)
    }


def _register_vr_qkv_wide_table() -> dict:
    """The wqkv rows above 32 registered on VR (sm_107), or {} when off."""
    if not (
        envs.SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK.get() and current_arch().is_sm(10, 7)
    ):
        return {}
    table = _vr_qkv_wide_table()
    register_bf16_wide_splitk_tactics(table)
    return table


# SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE: relu2(shared_up_proj(x)) as one GEMM with the
# squared ReLU in its epilogue, for decode / verify rows. VR (sm_107), with
# SGLANG_OPT_ERGO_VR_GEMM_TABLE: at these m the plain shared-expert up GEMM is
# FlashInfer's cluster split-K (that table's or the built-in rows), and the epilogue
# kernel is the same cluster split-K (dense_bf16_gemm_sm100_splitk_epilogue, relu2
# mode) with the row's split_k; the bits depend on split_k only, so they equal the
# GEMM + activation path. Per (n, k) of this rank's up weight (TP8 shared expert),
# (first m, last m, (mma_m, mma_n, split_k, stages)). The kernel lets the down GEMM
# launch at its exit. L0, 63 layers of shared up(+relu2) -> down: -0.60 to -0.89 us a
# layer at m = 8, -0.5 to -2.8 us at the other m.
_UP_RELU2_EPILOGUE = envs.SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE.get()
_UP_RELU2_TACTICS_SM107 = {
    (1024, 8192): (
        (4, 4, (64, 8, 4, 12)),
        (5, 5, (64, 8, 8, 10)),
        (8, 8, (64, 8, 4, 12)),
        (10, 10, (64, 16, 4, 10)),
        (12, 12, (64, 8, 4, 10)),
        (15, 15, (64, 16, 4, 10)),
        (16, 16, (64, 8, 4, 10)),
    ),
}


def _up_relu2_table() -> dict:
    return _UP_RELU2_TACTICS_SM107 if _UP_RELU2_EPILOGUE and _vr_gemm_table_on() else {}


def _up_relu2_tactic(m: int, n: int, k: int):
    for first, last, tactic in _up_relu2_table().get((n, k), ()):
        if first <= m <= last:
            return tactic
    return None


def _up_relu2(up_proj: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``relu2(up_proj(x))``, with the activation in the GEMM's epilogue where
    SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE covers the shape (same bits)."""
    w = up_proj.weight
    tactic = (
        _up_relu2_tactic(x.shape[0], *w.shape)
        if _UP_RELU2_EPILOGUE
        and x.dim() == 2
        and x.is_cuda
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 32 == 0
        and w.data_ptr() % 32 == 0
        and getattr(up_proj, "bias", None) is None
        and not getattr(up_proj, "gather_output", False)
        and isinstance(up_proj.quant_method, UnquantizedLinearMethod)
        else None
    )
    if tactic is None:
        return relu2(up_proj(x)[0], fast_math=False)
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
        run_splitk_dense_relu2,
    )

    out = x.new_empty((x.shape[0], w.shape[0]))
    return run_splitk_dense_relu2(x, w.T, out, True, SplitKTactic(*tactic))


def _precompile_up_relu2(model: nn.Module) -> int:
    """Compile the relu2-epilogue tactics of the shared-expert up weights before
    CUDA graph capture (one compile per tactic serves every m, by running it once
    on zeros in the server's layouts); returns how many."""
    table = _up_relu2_table()
    if not table:
        return 0
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
        run_splitk_dense_relu2,
    )

    shapes = {
        tuple(mod.shared_up_proj.weight.shape)
        for mod in model.modules()
        if isinstance(mod, ErgoMoEFeedForward)
    }
    count, dev = 0, torch.cuda.current_device()
    for n, k in shapes:
        for m, _, tactic in table.get((n, k), ()):
            x = torch.zeros(m, k, dtype=torch.bfloat16, device=dev)
            w = torch.zeros(n, k, dtype=torch.bfloat16, device=dev)
            out = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
            run_splitk_dense_relu2(x, w.T, out, True, SplitKTactic(*tactic))
            count += 1
    torch.cuda.synchronize(dev)
    return count


def _precompile_dense_gemm_kernels(model: ErgoForCausalLM) -> None:
    """JIT-compile the dense BF16 GEMM / epilogue kernels the decode and verify
    graphs use, before CUDA graph capture."""
    num_up_relu2 = _precompile_up_relu2(model)
    if num_up_relu2:
        logger.info(
            "Ergo up-projection relu2 epilogue on "
            "(SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE): %d tactics precompiled",
            num_up_relu2,
        )
    num_qkv_epilogue = _precompile_qkv_epilogue(model)
    if num_qkv_epilogue:
        logger.info(
            "Ergo QKV GEMM with the q/k norm, RoPE and KV store in its epilogue "
            "(SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE): %d kernels precompiled",
            num_qkv_epilogue,
        )
    if model.vr_gemm_table and precompile_splitk_tactics(
        keys={**_VR_SPLITK_CLUSTER, **_VR_SPLITK_WARP}
    ):
        logger.info(
            "Ergo VR200 BF16 GEMM table on (SGLANG_OPT_ERGO_VR_GEMM_TABLE): "
            "%d split-K tactics precompiled",
            len(_VR_SPLITK_CLUSTER) + len(_VR_SPLITK_WARP),
        )
    if model.vr_qkv_wide_table:
        if precompile_splitk_tactics(keys=model.vr_qkv_wide_table):
            logger.info(
                "Ergo VR200 wqkv cluster split-K above 32 rows on "
                "(SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK): rows 33-%d, tactics %s",
                max(m for m, _, _ in model.vr_qkv_wide_table),
                sorted(set(model.vr_qkv_wide_table.values())),
            )
        else:
            # The split-K routes exist only with the cutedsl BF16 GEMM backend;
            # without it the rows are never dispatched and wqkv stays on cuBLAS.
            logger.warning(
                "SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK is set but the BF16 split-K "
                "GEMM path is off (--bf16-gemm-backend is not cutedsl): no effect"
            )


EntryClass = ErgoForCausalLM
