# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 exchange of vocabulary shards for request-local verification."""

from __future__ import annotations

import logging
from functools import partial

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    draw_shared_uniform_samples,
)
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    should_apply_lm_head_quant_method,
)
from sglang.srt.models.dspark import VanillaMarkov
from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    CYCLIC_MIN_BATCH,
    GAMMA,
    MAX_BATCH,
    STRIDE,
    VOCAB,
    WIDTH,
    WORLD,
    RequestLayout,
    supports_batch_sharded_verify,
)
from sglang.srt.speculative.dspark_components.batch_sharded_verify_graph import (
    LocalVerifyGraphs,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.utils.invariants import resolve_level

logger = logging.getLogger(__name__)


def _supports_target(model) -> bool:
    from sglang.srt.layers.quantization.minimax_m3_nvfp4_hip import (
        AiterTunedLmHeadMethod,
    )

    proc = model.logits_processor
    head = model.lm_head
    method = getattr(head, "quant_method", None)
    return (
        type(proc) is LogitsProcessor
        and head.weight.shape == (WIDTH, 6144)
        and head.weight.dtype == torch.bfloat16
        and getattr(head, "_minimax_gfx950_weight", None) is not None
        and not hasattr(head, "apply_lora")
        and (
            not should_apply_lm_head_quant_method(head, method)
            or type(method) is AiterTunedLmHeadMethod
        )
        and proc.vocab_size == proc.valid_vocab_limit == VOCAB
        and proc.logit_scale in (None, 1.0)
        and proc.final_logit_softcapping is None
        and proc.rl_on_policy_target is None
        and not proc.use_fp32_lm_head
        and not proc.use_fp32_lm_head_output
        and proc.do_tensor_parallel_all_gather
        and not proc.use_attn_tp_group
        and not proc.do_tensor_parallel_all_gather_dp_attn
        and not proc.defer_verify_gather
        and not proc.sharded_verify
        and not proc.use_tp_lm_head_all_to_all
        and proc._lm_head_vp_group is None
        and not proc.return_full_logits
        and proc.verify_lm_head is None
        and proc.beam_trie_output_head is None
    )


def maybe_create_owner(worker, parallel):
    """Bind both graph runners to the same worker-local exchange before capture."""
    from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled

    if not (
        tp4_enabled()
        and parallel.pp_size == 1
        and not parallel.attn_dp_enabled
        and not worker._is_pd_prefill
        and worker._sharded_accept
        and worker._decode_graph_allowed
        and worker.gamma == GAMMA
        and worker.verify_num_draft_tokens == STRIDE
        and worker._verify_planner.mode_value == "static"
        and worker._verify_executor._block_verification
        and worker._verify_executor.verify_epilogue is None
        and not worker._simulate_acc_greedy
        and resolve_level() == InvariantCheckLevel.OFF
        and not envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        and _supports_target(worker.model_runner.model)
    ):
        return None
    shard = worker.draft_model.markov_head.vocab_shard
    if not (
        shard is not None
        and shard.width == WIDTH
        and isinstance(shard.gather, NcclVocabGather)
        and shard.gather.group.world_size == WORLD
        and shard.gather.group.rank_in_group == parallel.tp_rank
    ):
        return None
    target = worker.model_runner.model
    owner = Tp4OwnerLogits(shard.gather.group, target.lm_head.weight.device)
    target.logits_processor._m31_owner = owner
    target._m31_owner = owner
    worker.draft_model._m31_owner = owner
    return owner


class Tp4OwnerLogits:
    """Each rank gathers just its requests, verifies them, then shares the decisions."""

    def __init__(self, group, device):
        from sglang.kernels.plugin_kernels.amd.ops import require_op

        self.device = device
        self.group = group
        self.rank = group.rank_in_group
        self.layouts = {
            (bs, cyclic): RequestLayout.build(
                bs, self.rank, cyclic=cyclic, device=device
            )
            for bs in range(1, MAX_BATCH + 1)
            for cyclic in ((False, True) if bs < CYCLIC_MIN_BATCH else (True,))
        }
        max_rows = MAX_BATCH * STRIDE
        self.target = require_op(
            "comm.minimax_m31.bf16.all_to_all_n50016_ranks4"
        ).RowAllToAll(self.rank, group.cpu_group, device, max_rows=max_rows)
        group.on_destroy(self.target.close)
        self.target.warmup()
        self.project = require_op(
            "gemm.minimax_m31.bf16.n50016_k6144"
        ).bf16_gemm_n50016_k6144
        gemm = require_op("gemm.minimax_m31.bf16.n50016_k6144.host")
        gemm.warmup_bf16_gemm_n50016_k6144(device, shuffled=True, mode="publish")
        # The GEMM selects a rotating IPC slot with a device counter. This view
        # identifies a publication without synchronizing to read the counter.
        self.published = (
            self.target.pool[: self.target.slot_bytes]
            .view(torch.bfloat16)
            .view(max_rows, WIDTH)
        )
        self.decisions = require_op(
            "comm.minimax_m31.i64.all_gather_sampler_c8_ranks4"
        ).SamplerAllGather(self.rank, group.cpu_group, device)
        group.on_destroy(self.decisions.close)
        self.decisions.warmup()
        self.zeros = torch.zeros(MAX_BATCH + 1, dtype=torch.int32, device=device)
        self.tokens = torch.empty((MAX_BATCH, STRIDE), dtype=torch.int64, device=device)
        self.lengths = torch.empty(MAX_BATCH, dtype=torch.int32, device=device)
        self.rejected = torch.empty_like(self.lengths)
        self.graphs = None
        self.walk = None
        self.begin_step()

    def begin_step(self):
        self.target_batch = 0
        self.draft_batch = 0

    def note_replay(self, bs: int, *, draft: bool):
        if draft:
            if self.walk is not None and CYCLIC_MIN_BATCH <= bs <= MAX_BATCH:
                self.draft_batch = bs
        else:
            self.target_batch = bs

    def init_draft(self, sampler):
        self.target.reset_after_capture()
        self.decisions.reset_after_capture()
        self.graphs = LocalVerifyGraphs(self.device)
        if sampler is not None and _DraftWalk.supported(sampler):
            # Reserve even when every captured draft uses the cyclic exchange.
            # Fallback restores the rank's contiguous vocabulary shard here.
            sampler._step_logits(self.graphs.target)
            self.walk = _DraftWalk(self.group, self.graphs.draft, sampler)
            sampler._m31_owner = self

    def finish_capture(self):
        if self.walk is not None:
            self.walk.reset_after_capture()
        self.graphs.capture()
        logger.info(
            "Captured %d MiniMax TP4 verification graphs", len(self.graphs.graphs)
        )

    def publish(self, hidden, lm_head):
        bs, tail = divmod(hidden.shape[0], STRIDE)
        if not (
            1 <= bs <= MAX_BATCH
            and tail == 0
            and hidden.shape == (bs * STRIDE, 6144)
            and hidden.dtype == torch.bfloat16
            and hidden.device == self.device
            and hidden.is_contiguous()
        ):
            return None
        layout = self.layouts[bs, bs >= CYCLIC_MIN_BATCH]
        self.project(
            hidden,
            lm_head._minimax_gfx950_weight,
            shuffled=True,
            row_indices=layout.target.indices,
            publish=self.target.slot(),
        )
        self.target_batch = bs
        return self.published[: hidden.shape[0]]

    def _restore_target(self, bs, layout):
        """On fallback, read the slot number and undo its rank-major ordering."""
        offset = ((int(self.target.counter.item()) - 1) & 1) * self.target.slot_bytes
        raw = (
            self.target.pool[offset : offset + self.target.slot_bytes]
            .view(torch.bfloat16)
            .view(-1, WIDTH)
        )
        return raw.index_select(0, layout.restore[: bs * STRIDE])

    def _restore_draft(self, bs, dst):
        """Return cyclic full rows to the stock per-rank vocabulary layout."""
        layout = self.layouts[bs, True]
        send = dst.new_zeros((WORLD, layout.capacity, GAMMA, WIDTH))
        rows = self.graphs.draft[: layout.size].view(layout.size, GAMMA, WORLD, WIDTH)
        send[:, : layout.size].copy_(rows.permute(2, 0, 1, 3))
        recv = torch.empty_like(send)
        self.group.all_to_all_single(recv, send)
        dst.copy_(recv.transpose(0, 1).reshape(-1, GAMMA, WIDTH)[:bs])

    def prepare(self, output, *, batch, ids, draft, info, eligible):
        """Restore both standard tensors before any unsupported sampler sees them."""
        bs = ids.shape[0]
        desc = output.next_token_logits_layout
        logits = output.next_token_logits
        published = (
            logits is not None and logits.data_ptr() == self.published.data_ptr()
        )
        cyclic = self.target_batch >= CYCLIC_MIN_BATCH
        if (
            eligible
            and self.graphs is not None
            and published
            and bs <= self.target_batch <= MAX_BATCH
            and (not self.draft_batch or (cyclic and self.draft_batch >= bs))
            and desc is not None
            and desc.kind == "vocab"
            and desc.group == "tp"
            and desc.vocab is not None
            and desc.vocab.vocab_size == VOCAB
            and desc.vocab.valid == WIDTH
            and desc.vocab.start == self.rank * WIDTH
            and desc.softcap is None
            and desc.valid_vocab_size in (None, VOCAB)
            and logits.shape == (bs * STRIDE, WIDTH)
            and not batch.return_logprob
            and info is batch.sampling_info
            and supports_batch_sharded_verify(info)
            and self._supported_inputs(bs, ids, draft, info)
        ):
            return self.layouts[bs, cyclic]

        if published:
            layout = self.layouts[self.target_batch, cyclic]
            # Resolve from the publication itself, even if no layout metadata
            # survived a custom graph backend or output processor.
            shard = self._restore_target(bs, layout)
            output.replace_next_token_logits(
                gather_full_logits(shard, VOCAB, self.group)
            )
        if self.draft_batch and not info.facts.all_greedy:
            self._restore_draft(bs, draft.corrected_logits)
        return None

    def _supported_inputs(self, bs, ids, draft, info):
        return (
            ids.shape == (bs, STRIDE)
            and ids.dtype == torch.int64
            and ids.device == self.device
            and not draft.greedy_draft
            and draft.vocab_shard is not None
            and draft.corrected_logits is not None
            and draft.corrected_logits.shape == (bs, GAMMA, WIDTH)
            and draft.corrected_logits.dtype == torch.bfloat16
            and draft.corrected_logits.device == self.device
            and info.temperatures is not None
            and info.temperatures.shape == (bs, 1)
            and info.top_ps is not None
            and info.top_ps.shape == (bs,)
            and draft.temperatures.shape in ((bs,), (bs, 1))
            and all(
                t.device == self.device and t.dtype == torch.float32
                for t in (draft.temperatures, info.temperatures, info.top_ps)
            )
        )

    def accept(self, layout, ids, draft, info):
        bs = ids.shape[0]
        # A padded cyclic publication contains padding on every rank. Pull the
        # entire captured rank slice into the capacity-sized input, then replay
        # and consume only the real prefix. Contiguous sends are already ordered.
        published_bs = (
            self.target_batch if self.target_batch >= CYCLIC_MIN_BATCH else bs
        )
        published = self.layouts[published_bs, published_bs >= CYCLIC_MIN_BATCH]
        self.target.pull(
            published_bs * STRIDE,
            published.target.counts,
            self.graphs.target[: published.size * STRIDE],
        )
        n = layout.size
        if not self.draft_batch:
            source = draft.corrected_logits.reshape(bs * GAMMA, WIDTH)
            if self.target_batch >= CYCLIC_MIN_BATCH:
                source = source.index_select(0, layout.draft.indices)
            self.target(
                source.contiguous(),
                layout.draft.counts,
                self.graphs.draft[:n].flatten(0, 1),
            )
        accept, final = draw_shared_uniform_samples(self.group, bs, GAMMA, self.device)
        owned = layout.local
        lengths, bonus = self.graphs.replay(
            bs,
            ids[owned],
            info.temperatures[owned],
            draft.temperatures[owned],
            info.top_ps[owned],
            accept[owned],
            final[owned],
        )
        return lengths, bonus, self.graphs.target[: n * STRIDE]

    def finalize(
        self,
        layout,
        executor,
        *,
        ids,
        draft,
        info,
        prefix_lens,
        draft_tokens,
        simulate_bonus_sampling_info,
    ):
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            build_block_accept,
        )

        lengths, bonus, target = self.accept(layout, ids, draft, info)
        lengths, bonus, trim = self.gather(layout, lengths, bonus)
        return build_block_accept(
            correct_len=lengths,
            bonus=bonus,
            cap_trim_lens=trim,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            gamma=GAMMA,
            verify_num_draft_tokens=STRIDE,
            tp_sync=executor._tp_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
            simulated_num_correct_drafts=executor._simulated_num_correct_drafts,
            target_logits=target,
            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            simulated_bonus_seed=executor._simulated_bonus_seed,
            select_target_rows=partial(layout.gather_target_rows, self.group),
        )

    def gather(self, layout, lengths, bonus):
        bs, n = layout.decisions.numel(), layout.size
        self.decisions(
            bonus.view(n, 1),
            lengths.to(torch.int32).contiguous(),
            self.zeros[:n],
            None,
            self.zeros[: n + 1],
            layout.decisions,
            layout.capacity,
            self.tokens[:bs],
            self.lengths[:bs],
            self.rejected[:bs],
            None,
        )
        # Results can outlive the next exchange. A one-token slice is already
        # contiguous, so contiguous() alone would return an alias at batch 1.
        return (
            self.lengths[:bs].clone(),
            self.tokens[:bs, 0].clone(memory_format=torch.contiguous_format),
            torch.zeros_like(self.lengths[:bs]),
        )


class _DraftWalk:
    """Keep the seven-step Markov walk local to each rank's requests."""

    @staticmethod
    def supported(sampler):
        from sglang.srt.runtime_context import get_spec

        head = sampler.markov_head
        return (
            type(head) is VanillaMarkov
            and not sampler.greedy_draft
            and sampler.sharded_accept
            and head.step_logits_activation is None
            and head.step_softcap is None
            and head.step_vocab_limit is None
            and head.bias_quant_dtype is None
            and head.vocab_shard.width == WIDTH
            and all(
                w.shape == (VOCAB, 256)
                and w.dtype == torch.bfloat16
                and w.is_contiguous()
                for w in (head.markov_w1.weight, head.markov_w2.weight)
            )
            and getattr(sampler.model.lm_head, "_minimax_gfx950_weight", None)
            is not None
            and get_spec().speculative_dspark_lm_head_dtype in (None, "mxfp8")
            and getattr(sampler.model, "logits_mup_width_multiplier", None) is None
            and sampler.confidence_out is None
            and sampler.acceptance_estimator is None
            and not sampler._tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT)
        )

    def __init__(self, group, cache, sampler):
        from sglang.kernels.plugin_kernels.amd.ops import require_op

        rank, device = group.rank_in_group, cache.device
        self.cache = cache
        self.exchange = require_op(
            "comm.minimax_m31.bf16.all_to_all_n50016_ranks4"
        ).RowAllToAll(rank, group.cpu_group, device, max_rows=MAX_BATCH * GAMMA)
        group.on_destroy(self.exchange.close)
        self.gather = require_op(
            "comm.minimax_m31.i64.all_gather_c7_ranks4"
        ).I64C7AllGather(rank, group.cpu_group, device)
        group.on_destroy(self.gather.close)
        self.exchange.warmup()
        self.gather.warmup()
        self.packed = require_op("gemm.minimax_m31.bf16.n200064_k256.host")
        self.packed.warmup_bf16_gemm_packed_rows(device)
        partials = require_op(
            "sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_host"
        )
        partials.warmup_gumbel_partials_bias(device)
        self.partials = partials.gumbel_partials_bias
        combine = require_op(
            "sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256_host"
        )
        combine.warmup_gumbel_combine_markov_embed(device)
        self.combine = combine.gumbel_combine_markov_embed_packed
        head = sampler.model.lm_head
        self.mx_weight = None
        q = getattr(head, "_minimax_gfx950_mxfp8_q", None)
        scales = getattr(head, "_minimax_gfx950_mxfp8_s", None)
        if q is not None and scales is not None:
            self.mx_weight = (q, scales)
            projection = require_op("gemm.minimax_m31.mxfp8.n50016_k6144")
            projection.warmup_mxfp8_gemm_n50016_k6144(device, publish=True)
            projection.warmup_mxfp8_gemm_n50016_k6144(device, publish=False)
            self.project = projection.mxfp8_gemm_n50016_k6144
        self.w1 = sampler.markov_head.markov_w1.weight
        self.w2 = sampler.markov_head.markov_w2.weight
        self.w2_shard = self.w2[rank * WIDTH : (rank + 1) * WIDTH].contiguous()
        walker = require_op("sampling.minimax_m31.bf16.markov_w2_gumbel_argmax")
        self.small = walker.MarkovTP4Walker(rank, group.cpu_group, device)
        group.on_destroy(self.small.close)
        self.small.warmup(self.w1, self.w2_shard, gamma=GAMMA)

        capacity = MAX_BATCH // WORLD
        blocks = partials.NB
        self.base = torch.empty_like(cache)
        self.bias = cache.new_empty((capacity, VOCAB))
        self.maxima = torch.empty(
            (capacity, blocks), dtype=torch.float32, device=device
        )
        self.indices = torch.empty((capacity, blocks), dtype=torch.int64, device=device)
        self.tokens = torch.empty((capacity, GAMMA), dtype=torch.int64, device=device)
        self.last = torch.empty(capacity, dtype=torch.int64, device=device)
        self.latent = cache.new_empty((self.packed.padded_rows(capacity), 256))
        self.slots = torch.arange(capacity, dtype=torch.int32, device=device)
        self.rows = torch.arange(capacity, dtype=torch.int64, device=device)

        # Use global request positions, independent of graph padding and rank.
        key = int(sampler._noise.key)
        seeds = [
            (key ^ ((i + 1) * 0x9E3779B97F4A7C15)) & 0x7FFFFFFFFFFFFFFF
            for i in range(rank, MAX_BATCH, WORLD)
        ]
        self.seeds = torch.tensor(seeds, dtype=torch.int64, device=device)

    def reset_after_capture(self):
        self.exchange.reset_after_capture()
        self.gather.reset_after_capture()
        self.small.reset_after_capture()

    def propose(self, sampler, hidden, anchor) -> bool:
        bs = anchor.shape[0]
        noise = sampler._noise
        out = sampler.out[: bs * GAMMA].view(bs, GAMMA)
        ids = sampler.verify_ids[:bs] if sampler.verify_ids is not None else None
        temps = sampler.params.step_temperatures[:bs]
        if self.small.supports(bs, GAMMA, WIDTH, 256):
            logits, _ = sampler._base_logits(hidden)
            self.small.walk(
                w1=self.w1,
                w2_shard=self.w2_shard,
                base_logits=logits.view(bs, GAMMA, WIDTH),
                anchor=anchor,
                out=out,
                corrected_out=sampler.step_logits[:bs],
                temperatures=temps,
                key=noise.key,
                offset=noise.offset,
                verify_ids=ids,
            )
            return True
        if not CYCLIC_MIN_BATCH <= bs <= MAX_BATCH:
            return False
        owner = sampler._m31_owner
        layout = owner.layouts[bs, True]
        self._project_rows(owner, sampler.model.lm_head, hidden, layout)
        self._walk(layout, anchor, temps, noise)
        noise.offset.add_(1)
        self.gather(self.tokens[: layout.size], layout.decisions, layout.capacity, out)
        if ids is not None:
            torch.cat([anchor[:, None], out], dim=1, out=ids)
        return True

    def _project_rows(self, owner, lm_head, hidden, layout):
        rows = layout.draft.indices
        if self.mx_weight is not None:
            self.project(
                hidden, self.mx_weight, row_indices=rows, publish=self.exchange.slot()
            )
        else:
            owner.project(
                hidden,
                lm_head._minimax_gfx950_weight,
                shuffled=True,
                row_indices=rows,
                publish=self.exchange.slot(),
            )
        self.exchange.pull(
            rows.numel(), layout.draft.counts, self.base[: layout.size].flatten(0, 1)
        )

    def _walk(self, layout, anchor, temps, noise):
        n = layout.size
        prev = anchor[layout.local].long().contiguous()
        temperatures = temps[layout.local].contiguous()
        positions = noise.offset.expand(n).contiguous()
        packed = self.latent[: self.packed.padded_rows(n)]
        self.packed.pack_bf16_rows(self.w1, prev, packed)
        for step in range(GAMMA):
            self.packed.bf16_gemm_packed_rows(packed, self.w2, n, self.bias[:n])
            self.partials(
                self.base[:n, step],
                self.slots[:n],
                temperatures,
                self.seeds[:n],
                positions,
                self.cache[:n],
                step,
                self.bias[:n],
                self.rows[:n],
                self.maxima[:n],
                self.indices[:n],
                pos_offset=0,
            )
            self.combine(
                self.maxima[:n],
                self.indices[:n],
                self.rows[:n],
                self.w1,
                self.tokens[:n],
                step,
                self.last[:n],
                packed,
            )
