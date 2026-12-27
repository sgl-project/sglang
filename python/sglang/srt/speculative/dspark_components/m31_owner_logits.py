# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 exchange of vocabulary shards for request-local verification."""

from __future__ import annotations

import logging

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
        and getattr(head, "_m31_head", None) is not None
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
    device = target.lm_head.weight.device
    rows = worker._simulated_num_correct_drafts
    sampler = None
    if rows is not None:
        from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono

        sampler = mono.optional("sample_rows", device)
        if sampler is None:
            return None
    owner = Tp4OwnerLogits(shard.gather.group, device, rows, sampler)
    target.logits_processor._m31_owner = owner
    target._m31_owner = owner
    worker.draft_model._m31_owner = owner
    return owner


class Tp4OwnerLogits:
    """Each rank gathers just its requests, verifies them, then shares the decisions."""

    def __init__(self, group, device, rows, sampler):
        from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono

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
        self.target = mono.prepare("vocab_exchange", group.cpu_group, device, max_rows)
        group.on_destroy(self.target.close)
        self.target.warm_up()
        self.zeros = torch.zeros(MAX_BATCH + 1, dtype=torch.int32, device=device)
        self.tokens = torch.empty((MAX_BATCH, STRIDE), dtype=torch.int64, device=device)
        self.lengths = torch.empty(MAX_BATCH, dtype=torch.int32, device=device)
        self.rejected = torch.empty_like(self.lengths)
        self.bonus_rows = rows
        self.bonus_sampler = sampler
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
        self.graphs = LocalVerifyGraphs(
            self.device, self.bonus_rows, self.bonus_sampler
        )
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
        marker = self.target.publish(lm_head._m31_head, hidden, layout.target.indices)
        self.target_batch = bs
        return marker

    def _restore_target(self, bs, layout):
        return self.target.restore(layout.restore[: bs * STRIDE])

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
            logits is not None and logits.data_ptr() == self.target.published.data_ptr()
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
        return self.graphs.replay(
            bs,
            ids[owned],
            info.temperatures[owned],
            draft.temperatures[owned],
            info.top_ps[owned],
            accept[owned],
            final[owned],
        )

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
    ):
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            build_block_accept,
        )

        if self.bonus_sampler is not None and layout.size:
            # The shared step seed must give disjoint draws on each owner.
            seed = executor._simulated_bonus_seed
            self.graphs.seed.fill_((seed * 1_000_003 + self.rank * 97 + 1) & 0x7FFFFFFF)
        lengths, bonus = self.accept(layout, ids, draft, info)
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
            # Each graph produces both the length and its bonus. The owner
            # exchange has already shared those decisions with every rank.
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
        )

    def gather(self, layout, lengths, bonus):
        bs, n = layout.decisions.numel(), layout.size
        self.target.decisions(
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
        # A draft with its own TP group needs the standard logits context.
        layout = sampler._base_logits_layout
        return (
            (layout is None or not layout.local_dp)
            and type(head) is VanillaMarkov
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
            and getattr(sampler.model.lm_head, "_m31_head", None) is not None
            and get_spec().speculative_dspark_lm_head_dtype in (None, "mxfp8")
            and getattr(sampler.model, "logits_mup_width_multiplier", None) is None
            and sampler.confidence_out is None
            and sampler.acceptance_estimator is None
            and not sampler._tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT)
        )

    def __init__(self, group, cache, sampler):
        from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono

        head = sampler.markov_head
        self.op = mono.prepare(
            "draft_walk",
            group.cpu_group,
            cache,
            sampler._noise.key,
            head.markov_w1.weight,
            head.markov_w2.weight,
        )
        group.on_destroy(self.op.close)
        self.op.warm_up()

    def reset_after_capture(self):
        self.op.reset_after_capture()

    def propose(self, sampler, hidden, anchor) -> bool:
        bs = anchor.shape[0]
        noise = sampler._noise
        out = sampler.out[: bs * GAMMA].view(bs, GAMMA)
        ids = sampler.verify_ids[:bs] if sampler.verify_ids is not None else None
        layout = (
            sampler._m31_owner.layouts.get((bs, True))
            if bs >= CYCLIC_MIN_BATCH
            else None
        )
        return self.op(
            hidden,
            anchor,
            sampler.params.step_temperatures[:bs],
            noise.key,
            noise.offset,
            out,
            ids,
            layout=layout,
            head=sampler.model.lm_head._m31_head,
            base_logits=sampler.model.compute_base_logits,
            corrected=sampler.step_logits,
        )
