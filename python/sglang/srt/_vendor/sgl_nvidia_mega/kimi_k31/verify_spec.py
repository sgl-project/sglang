# SPDX-License-Identifier: Apache-2.0
"""K31 TARGET_VERIFY build and fixed tensor-entry dispatch."""

from __future__ import annotations

import logging

import torch

from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.k3.providers import _cuda_memory, build_resources
from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.k3.spec import _deadline_ns

from .dflash.protocol import RUNTIME
from .verify_binding import KdaVerifyWeights
from .verify_contract import SERVED_BLOCKS, supported_query_width, verify_keys
from .verify_executor import K31VerifyExecutor
from .verify_indexer import IndexKeyWeights, PreparedVerifyIndexKey

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}

logger = logging.getLogger(__name__)


def config_disable_reasons(cfg, hf_config):
    reasons = []
    if str(cfg.speculative_algorithm).upper() != "DFLASH":
        reasons.append("K31 verify requires DFLASH")
    q = int(cfg.speculative_num_draft_tokens or 0)
    if not supported_query_width(q):
        reasons.append("K31 verify requires Q5, Q6, Q8 or Q16")
    if not cfg.enable_linear_replayssm_spec:
        reasons.append("K31 verify requires KDA ReplaySSM spec rings")
    if cfg.enable_linear_replayssm:
        reasons.append("K31 verify does not use delayed replay decode")
    if int(cfg.context_length or 0) < 8:
        reasons.append("K31 verify needs space for a complete query block")
    if cfg.cuda_graph_config is None or cfg.cuda_graph_config.decode.backend != "full":
        reasons.append("K31 verify requires full CUDA graphs")
    if (
        cfg.prefill_attention_backend or cfg.attention_backend,
        cfg.decode_attention_backend or cfg.attention_backend,
    ) != ("dsa", "dsa"):
        reasons.append("K31 verify requires DSA prefill/decode")
    dcp = int(getattr(cfg, "dcp_size", 1) or 1)
    cp = int(getattr(cfg, "attn_cp_size", 1) or 1)
    prefill_cp = bool(getattr(cfg, "enable_prefill_cp", False))
    if dcp > 1 or cp > 1 or prefill_cp:
        # Sparse verify's context-parallel path: index-K / latent KV token-strided over the
        # whole TP group, Q5/Q6/Q8 rows (dsa/verify.py PreparedSparseVerifyMla).
        if not (
            dcp == int(cfg.tp_size)
            and dcp in DCP_SIZES
            and q in SERVED_BLOCKS
            and cp == 1
            and not prefill_cp
        ):
            reasons.append("K31 verify supports DCP8/TP8 or DCP16/TP16 at Q5, Q6 or Q8")
    reasons += _disaggregation_reasons(cfg)
    return reasons


# DCP16 is the served scope; DCP8 runs the same dcp_size-parameterized path (96 heads as 8x12).
DCP_SIZES = (8, 16)


def _disaggregation_reasons(cfg):
    mode = cfg.disaggregation_mode
    if mode == "null":
        return []
    if mode != "decode":
        # A PD prefill pool has no speculative state and serves no TARGET_VERIFY step.
        return ["K31 verify serves only the PD decode role"]
    reasons = []
    if cfg.disaggregation_transfer_backend != "mooncake":
        reasons.append(
            "K31 verify under PD decode is limited to the mooncake transfer backend"
        )
    if cfg.disaggregation_decode_host_receive_threshold < 1:
        reasons.append("K31 verify under PD decode does not support host receive")
    return reasons


def _row_view_of(tensor, packed, row, shape):
    """Whether ``tensor`` is the ``shape`` row block of ``packed`` starting at ``row``."""
    return (
        tuple(tensor.shape) == shape
        and tensor.dtype == packed.dtype
        and tensor.stride() == packed.stride()
        and tensor.data_ptr()
        == packed.data_ptr() + row * packed.stride(0) * packed.element_size()
    )


def _projection_layout(weights):
    """(MLA projection rows, (index-key row, head-gate row) or None) of the host's packed MLA projections: the
    [qkv-a | gate] packing, or (verify_binding.FOLD_INDEX_PROJECTION) the folded [qkv-a | gate | wk | weights_proj |
    pad] one, whose wk rows must be the indexer's own Parameter storage."""
    from sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.k3.projection_storage import mla_pitch, rank_heads

    from .verify_binding import folded_index_layout

    mla = [r for r in weights.layers if r.attention_kind == 0]
    rows = {int(r.attention[0].shape[0]) for r in mla}
    if len(rows) != 1:
        raise ValueError(f"K31 verify MLA projections disagree in rows: {sorted(rows)}")
    rows = rows.pop()
    from sglang.srt.runtime_context import get_parallel

    base = mla_pitch(rank_heads(int(get_parallel().tp_size)))
    if rows == base:
        return rows, None
    key, gate, folded = folded_index_layout(base)
    if rows != folded:
        raise ValueError(
            f"K31 verify MLA projection has {rows} rows: [qkv-a | gate] is {base}, folded {folded}"
        )
    for record in mla:
        a = record.attention
        if not _row_view_of(a[7], a[0], key, (128, 7168)):
            raise ValueError(
                f"layer {record.layer_id}: the folded projection's index-key rows are not the indexer's wk"
            )
    return rows, (key, gate)


class _WidthProjection:
    """An MLA layer's folded projection for ``front`` widths, and over the packed weight's first ``rows`` rows
    ([qkv-a | gate], same tactic as the unfolded build) for the other widths, into the same projected rows."""

    def __init__(self, folded, unfolded, rows, front):
        self.folded, self.unfolded, self.rows, self.front = folded, unfolded, rows, front

    def run(self, x, out):
        if x.shape[0] in self.front:
            return self.folded.run(x, out)
        self.unfolded.run(x, out[:, : self.rows])
        return out

    def __getattr__(self, name):
        return getattr(self.folded, name)


def _split_projections(resources, rows, front):
    """Give each folded MLA projection an unfolded companion for the widths outside ``front``."""
    import sys

    for attention in resources.attention.values():
        if attention.kind != "mla":
            continue
        folded = attention.projection
        module = sys.modules[type(folded).__module__]
        wide = [b for b in folded.kernels if b not in front]
        if not wide:
            continue
        weight = folded.weight[:rows]
        unfolded = module.PreparedProjection(
            weight,
            {
                b: module.projection_tactic("mla", b, weight.device, rows=rows)
                for b in wide
            },
        ).prepare()
        attention.projection = _WidthProjection(folded, unfolded, rows, front)


class BuiltK31Verify:
    tensor_binding_kind = 31
    draft_sampler = None
    draft_loop = draft_extend = begin_draft_round = graph_variants = None
    # no speculative runtime hooks factory: SGLang keeps its own strategies
    speculative_runtime_hooks = None

    @property
    def dflash_runtime(self) -> str:
        """The DFlash runtime (SGLang's SupportsDFlashRuntime), by "module:attribute":
        SGLang's DFlash worker imports it at its start and builds it with this target. It
        runs every round, each phase on the megakernel where it serves (this verify
        always; the draft chain's head and aux where a draft is built on it) and SGLang's
        own phase elsewhere. With K31MK_DFLASH_RUNTIME=0, SGLang's DFlash round runs
        beside this target. It calls prepare_sampled_accept, sampled_accept_fits,
        sampled_accept, prepare_rank0_broadcast, rank0_broadcast, kda_commit_serves and
        kda_commit below."""
        if not RUNTIME:
            return ""
        return "sglang.srt._vendor.sgl_nvidia_mega.kimi_k31.dflash.runtime:K31DFlashRuntime"

    def __init__(self, weights, deadline_s):
        from .verify_weights import WeightModel

        self.query_width = int(weights.query_width)
        if not supported_query_width(self.query_width):
            raise ValueError("K31 verify requires Q5, Q6, Q8 or Q16")
        self.keys = verify_keys(self.query_width, weights.request_batches)
        self.request_batches = tuple(b for b, _, _ in self.keys)
        self.widths = tuple(r for _, _, r in self.keys)
        logger.info(
            "NVIDIA megakernel: Q%d enabled; Breq=%s, rows=%s",
            self.query_width,
            self.request_batches,
            self.widths,
        )
        model = WeightModel(weights)
        mla_rows, self.folded_index = _projection_layout(weights)
        self.resources = build_resources(
            model,
            context_length=min(2048, weights.context_length),
            memory_before=_cuda_memory(),
            deadline_ns=_deadline_ns(deadline_s),
            query_widths=(self.query_width,),
            packed_projection_weights=tuple(model.packed),
            batches=self.widths,
            mla_pitch=mla_rows,
        )
        # Widths the folded index front serves; the others project [qkv-a | gate] only (bitwise the unfolded path).
        self.front_widths = frozenset()
        if self.folded_index is not None:
            from .verify_binding import FRONT_MAX_ROWS

            self.front_widths = frozenset(w for w in self.widths if w <= FRONT_MAX_ROWS)
            _split_projections(self.resources, self.folded_index[0], self.front_widths)
        self.indexers = {}
        for layer in self.resources.layers:
            if not hasattr(layer.self_attn, "q_b_proj"):
                continue
            indexer = layer.self_attn.indexer
            if not indexer.skip_rope or indexer.apply_hadamard:
                raise ValueError("K31 verify index-K requires NoPE without Hadamard")
            self.indexers[int(layer.layer_idx)] = PreparedVerifyIndexKey(
                IndexKeyWeights(
                    indexer.wk.weight,
                    indexer.k_norm.weight,
                    indexer.k_norm.bias,
                    float(indexer.k_norm.variance_epsilon),
                )
            )
        self.executor = K31VerifyExecutor(
            self.resources,
            self.indexers,
            (),
            query_width=self.query_width,
            request_batches=self.request_batches,
        )
        self.pool_view = None
        self._active_logged = set()
        self._kda_commit_logged = False
        # Use-time round counts of the DFLASH sampled accept and rank-0 broadcast, logged at 1, 10, 100, ...
        # rounds per process.
        self._rounds = {"sampled accept": [0, 1], "rank-0 broadcast": [0, 1]}
        # The rank-0 broadcast of SGLang's sampled accept: built by prepare_rank0_broadcast.
        self._bcast = None
        # The DFLASH T > 0 sampled accept on the vocab shards: built by prepare_sampled_accept, which the
        # DFlash runtime calls on every rank once it knows the target's head.
        self._sampled, self._sampled_logged = None, False
        self._sampled_deadline_ns = _deadline_ns(deadline_s)

    def summary(self):
        return f"TARGET_VERIFY Breq={self.request_batches} Q={self.query_width}; TP8|TP16/DCP1/EP1; short all-selected DSA; host commit"

    def supports(self, b, q, r):
        return (b, q, r) in self.keys

    def configure_aux(self, capture_layers):
        old = self.executor
        self.executor = K31VerifyExecutor(
            self.resources,
            self.indexers,
            capture_layers,
            query_width=self.query_width,
            request_batches=self.request_batches,
        )
        self.executor.kda_cores = old.kda_cores
        self.executor.kda_pools = old.kda_pools

    def prepare(self, pools):
        if pools.abi_version != 1 or pools.page_size != 64:
            raise ValueError("unsupported K31 verify pool ABI/page size")
        self.pool_view = pools
        for layer in pools.layers:
            attention = self.resources.attention[layer.layer_id]
            if layer.mla:
                cache, index_cache = layer.mla
                if cache.dtype != torch.uint8 or cache.shape[-2:] != (64, 576):
                    raise ValueError("K31 verify requires raw FP8 E4M3 MLA pages")
                attention.cache = cache
                attention.core.prepare_cache(cache)
                self.indexers[layer.layer_id].bind(index_cache, 64, rows=self.widths)
            else:
                self.executor.kda_pools[layer.layer_id] = layer.kda[0]
        self.resources.binding_fingerprint = "k31-verify-abi1"
        self._prepare_front_kda()
        self._log_records()

    def _log_records(self):
        """The ReplaySSM record dtype the KDA verify writes, as SGLang's pool declares
        it (rank-uniform: every rank allocates the same pool); once, on TP rank 0."""
        from sglang.srt.runtime_context import get_parallel

        pools = next(iter(self.executor.kda_pools.values()), None)
        if pools is None or int(get_parallel().tp_rank) != 0:
            return
        logger.info(
            "NVIDIA megakernel: KDA verify ReplaySSM records %s (raw k/v, as SGLang's "
            "pool declares them; g/beta %s; KDA commit folds them as stored)",
            str(pools.rawv.dtype).removeprefix("torch."),
            str(pools.log_g.dtype).removeprefix("torch."),
        )

    def _prepare_front_kda(self):
        # front owns this module. Missing implementation must fail loudly before
        # an overall verify graph is advertised as active.
        try:
            from .verify_kda import PreparedKdaVerify
        except ImportError:
            return
        # The executor's projected KDA rows: kda_pitch of this rank's heads.
        pitch = self.resources.scratch["kda.projected"].shape[1]
        for layer in self.resources.layers:
            layer_id = int(layer.layer_idx)
            if layer_id not in self.executor.kda_pools:
                continue
            old = self.resources.attention[layer_id].core
            conv, bias, fb, a_log, dt, norm = old.weights
            weights = KdaVerifyWeights(
                conv,
                bias,
                fb,
                a_log,
                dt,
                norm,
                int(old.has_bias),
                float(layer.self_attn.attn.lower_bound),
                128**-0.5,
                float(layer.self_attn.o_norm.eps),
            )
            core = PreparedKdaVerify(
                weights,
                tuple((b, q, pitch, 0) for b, q, _ in self.keys),
                old.device.index,
            )
            core.prepare_caches(self.executor.kda_pools[layer_id])
            self.executor.kda_cores[layer_id] = core

    def run_verify(self, embeddings, view):
        if len(self.executor.kda_cores) != 69:
            raise RuntimeError("K31 verify: front KDA provider is not integrated")
        result = self.executor.run(embeddings, view)
        key = (view.batch_requests, view.query_width)
        if key not in self._active_logged:
            logger.info(
                "NVIDIA megakernel: active mode=TARGET_VERIFY Breq=%d Q=%d",
                *key,
            )
            self._active_logged.add(key)
        return result

    def _count_round(self, path):
        count = self._rounds[path]
        count[0] += 1
        if count[0] == count[1]:
            logger.info("NVIDIA megakernel: %s rounds = %d", path, count[0])
            count[1] *= 10

    def prepare_sampled_accept(
        self, *, vocab_size, softcap, shard_width, seed, topk=16
    ):
        """Build draft.sampled.SampledAccept (its multicast boxes and kernels) for a target head of
        ``vocab_size`` over TP shards of ``shard_width`` columns and the selector's ``topk`` (16 / 32),
        at block 5 for Q5, otherwise legacy block 8 (Q8 / Q16). True when built; False (building nothing) at TP 1,
        at a block its kernels are not built for (Q6), or for a selector K or shard width they do not serve.
        Collective: every rank, in the same order."""
        from sglang.srt.runtime_context import get_parallel

        from .sm103.draft.sampled import BLOCKS, SLICE, TOPKS, SampledAccept

        parallel = get_parallel()
        if int(parallel.tp_size) < 2:
            return False
        block = 5 if self.query_width == 5 else 8
        if self.query_width != 16 and self.query_width not in BLOCKS:
            # Rank-uniform (the server's draft tokens): its kernels hold blocks BLOCKS only.
            logger.info(
                "NVIDIA megakernel: sampled accept off (block %d; it serves blocks %s)",
                self.query_width,
                BLOCKS,
            )
            return False
        # Rank-uniform: the selector and the head shard are the same on every rank.
        if int(topk) not in TOPKS or int(shard_width) % SLICE:
            logger.info(
                "NVIDIA megakernel: sampled accept off (selector K %d, shard width %d; it serves K %s and "
                "widths divisible by %d)",
                int(topk),
                int(shard_width),
                TOPKS,
                SLICE,
            )
            return False
        self._sampled = SampledAccept(
            parallel.tp_group.device_group,
            torch.device("cuda", torch.cuda.current_device()),
            int(parallel.tp_rank),
            int(parallel.tp_size),
            width=int(shard_width),
            vocab=int(vocab_size),
            softcap=softcap,
            seed=int(seed),
            deadline_ns=self._sampled_deadline_ns,
            block=block,
            topk=int(topk),
        )
        return True

    def sampled_accept_fits(self, requests, logits=None):
        return self._sampled is not None and self._sampled.fits(int(requests), logits)

    def sampled_accept(
        self, *, logits, temperatures, candidates, candidate_ids, q_rows
    ):
        """(accept_len int32 [B], bonus int64 [B], target_predict int64 [B, block]) of the chain sampled
        accept from this rank's raw verify shard (draft.sampled.SampledAccept.run); rank 0's decision
        on every rank. Collective: every rank, in the same order, after prepare_sampled_accept."""
        out = self._sampled.run(logits, temperatures, candidates, candidate_ids, q_rows)
        if not self._sampled_logged:
            # launch= names the host path (draft.sampled launch_mode): "driver/raw" expected; "cute (...)" is the
            # correct but ~4x slower CuTe-call fallback, which serving would otherwise hide.
            logger.info(
                "NVIDIA megakernel: sampled accept active (shard stats + one multicast record "
                "all-gather + rank-0 decision hop; the vocab all-gather, dense q, SoftmaxTemp and "
                "the dflash-selector NCCL broadcasts skipped) launch=%s",
                self._sampled.launch_mode,
            )
            self._sampled_logged = True
        self._count_round("sampled accept")
        return out

    def prepare_rank0_broadcast(self):
        """Build draft.sampled.Rank0Bcast (its multicast box and kernel) for the DFLASH runtime's
        broadcast of SGLang's sampled accept. True when built; False (building nothing) at TP 1,
        where no rank waits on another. Collective: every rank, in the same order."""
        from sglang.srt.runtime_context import get_parallel

        from .sm103.draft.sampled import Rank0Bcast

        parallel = get_parallel()
        if int(parallel.tp_size) < 2:
            return False
        self._bcast = Rank0Bcast(
            parallel.tp_group.device_group,
            torch.device("cuda", torch.cuda.current_device()),
            int(parallel.tp_rank),
            deadline_ns=self._sampled_deadline_ns,
        )
        return True

    def rank0_broadcast(self, accept_len, bonus):
        """Rank 0's accept (accept_len int32 [B], bonus int64 [B]) on every rank, in place, in one
        multicast hop: SGLANG_SPEC_TP_SYNC's dflash-selector NCCL broadcasts without NCCL. Collective:
        every rank, in the same order, after prepare_rank0_broadcast."""
        self._bcast.run(accept_len, bonus)
        if self._bcast.calls == 1:
            logger.info(
                "NVIDIA megakernel: rank-0 sampled-accept broadcast active (one multicast hop; "
                "the dflash-selector NCCL broadcasts skipped)"
            )
        self._count_round("rank-0 broadcast")

    def kda_commit_serves(self, spec_state):
        """Whether kda_commit's kernel folds the target's speculative KDA state (its ring,
        record dtype and verify steps; draft.commit.kda_commit_serves)."""
        from .sm103.draft.commit import kda_commit_serves

        return kda_commit_serves(
            spec_state.replayssm_rawk,
            spec_state.replayssm_rawv,
            spec_state.intermediate_conv_window[0],
        )

    def kda_commit(self, **kwargs):
        """Stage 3b: the post-verify KDA commit in one launch (draft.commit.kda_commit, keyword
        arguments as there); True (it launched), as the DFlash runtime's KdaCommit expects."""
        from .sm103.draft.commit import kda_commit

        kda_commit(**kwargs)
        if not self._kda_commit_logged:
            logger.info("NVIDIA megakernel: KDA commit (stage 3b) active")
            self._kda_commit_logged = True
        return True

    # Legacy protocol methods are deliberately inert: the host tensor-entry
    # adapter owns planning, logits and all model-specific runtime extraction.
    def plan(self, *args, **kwargs):
        raise RuntimeError("K31 verify requires the SGLang tensor-entry patch")

    def forward(self, *args, **kwargs):
        raise RuntimeError("K31 verify requires the SGLang tensor-entry patch")


def build_from_tensors(weights, deadline_s):
    return BuiltK31Verify(weights, deadline_s)
