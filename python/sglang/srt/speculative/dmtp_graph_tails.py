"""Operator tails recorded in the MTP and DF parent graphs, not child replays."""
import os
import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.speculative.dmtp_head_conditioner_graph import conditioned_embeddings
from sglang.srt.speculative.dmtp_selector_graph import (
    DMTPSelectorGraphs, _tensor_signature, native_proposal,
)
from sglang.srt.speculative.dspark_components.dspark_draft import resolve_greedy_mask


class DMTPGraphSamplingTail:
    def __init__(self, controller, *, t1, scored_start=1):
        self.controller = controller
        self.worker = controller.worker
        self.model = self.worker.draft_model
        self.model.lm_head = controller.head
        self.t1, self.scored_start = t1, scored_start
        self.tail_slots = int(getattr(controller, "tail_slots", 6))
        self.top_k = getattr(self.model.candidate_selector, 'top_k', 16)
        self.maximum = self.worker.server_args.max_running_requests
        self.fast_pipeline = True
        weight = controller.head.weight
        self.temperatures = torch.ones(self.maximum, device=weight.device)
        self.greedy_mask = torch.ones(self.maximum, dtype=torch.bool, device=weight.device)
        self.coins = torch.zeros(self.maximum, 1 if t1 else self.tail_slots, device=weight.device)
        self.block_ids = torch.full((self.maximum, 8), int(self.worker._mask_token_id),
                                    dtype=torch.int64, device=weight.device)
        if getattr(self.worker, "_consecutive_mask", False):
            self.block_ids[:, 1:].add_(torch.arange(7, dtype=torch.int64, device=weight.device))
        self.outputs = {}
        self.captured_outputs = None
        self.embedding = self.worker.target_worker.model_runner.model.get_input_embeddings()
        self.conditioner = self.model.mtp_prefix_conditioner
        self.condition = self.conditioner.forward
        self.initial_signature = self.signature()
        self._watched = self._collect_watched_tensors()
        self._init_training = (self.model.training, self.controller.head.training)

    def _collect_watched_tensors(self):
        tensors = [self.controller.head.weight]
        if self.model.candidate_selector is not None:
            tensors.extend(self.model.candidate_selector.parameters())
        tensors.extend(self.embedding.parameters())
        tensors.extend(self.conditioner.parameters())
        if self.worker._full_embed_gpu is not None:
            tensors.append(self.worker._full_embed_gpu)
        return tuple((t, t.data_ptr(), t._version) for t in tensors)

    def fast_signature_ok(self):
        if not self.fast_pipeline:
            return self.signature() == self.initial_signature
        if (self.worker.draft_model is not self.model
                or self.worker.target_worker.model_runner.model.lm_head is not self.controller.head
                or self.model.mtp_prefix_conditioner is not self.conditioner
                or self.worker.target_worker.model_runner.model.get_input_embeddings() is not self.embedding
                or (self.model.training, self.controller.head.training) != self._init_training):
            return False
        for t, ptr, ver in self._watched:
            if t.data_ptr() != ptr or t._version != ver:
                return False
        return True

    def signature(self):
        embedding = self.worker.target_worker.model_runner.model.get_input_embeddings()
        conditioner = self.worker.draft_model.mtp_prefix_conditioner
        return (DMTPSelectorGraphs.signature(self),
                id(self.worker.draft_model),
                tuple((id(m), m.training, tuple((n, _tensor_signature(p))
                      for n, p in m.named_parameters()))
                      for m in (embedding, conditioner)),
                getattr(conditioner, 'eps', None),
                _tensor_signature(self.worker._full_embed_gpu)
                    if self.worker._full_embed_gpu is not None else None,
                self.worker._noise_embed_scale,
                getattr(conditioner.forward, '__func__', conditioner.forward),
                getattr(embedding.forward, '__func__', embedding.forward),
                tuple(getattr(embedding, key, None) for key in
                      ('enable_tp', 'tp_size', 'use_attn_tp_group', 'output_dtype')))

    def stage(self, anchors, sampling_info, indices=None):
        if not self.fast_signature_ok():
            raise RuntimeError('DMTP graph-tail weights/layout changed; restart required')
        bs = anchors.numel()
        if not 1 <= bs <= self.maximum or sampling_info is None:
            raise ValueError('DMTP graph-tail sampling batch is invalid')
        if indices is None:
            temps_src = sampling_info.temperatures.reshape(-1)
            if temps_src.numel() != bs:
                raise ValueError('DMTP graph-tail request/sampling alignment mismatch')
            torch.clamp(temps_src.to(torch.float32), min=1e-5, out=self.temperatures[:bs])
            mask = resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=anchors.device)
            self.greedy_mask[:bs].copy_(mask)
        else:
            temperatures = sampling_info.temperatures.reshape(-1).float().clamp_min(1e-5)
            mask = resolve_greedy_mask(bs=temperatures.numel(), sampling_info=sampling_info,
                                       device=anchors.device)
            temperatures = temperatures.index_select(0, indices)
            mask = mask.index_select(0, indices)
            if temperatures.numel() != bs:
                raise ValueError('DMTP graph-tail request/sampling alignment mismatch')
            self.temperatures[:bs].copy_(temperatures)
            self.greedy_mask[:bs].copy_(mask)
        if not self.fast_pipeline:
            self.block_ids[:bs].fill_(int(self.worker._mask_token_id))
            if getattr(self.worker, "_consecutive_mask", False):
                self.block_ids[:bs, 1:].add_(torch.arange(7, dtype=torch.int64, device=self.block_ids.device))
        if self.t1 or not self.fast_pipeline:
            self.block_ids[:bs, 0].copy_(anchors)
        if not (self.fast_pipeline and anchors.is_cuda):
            coins = torch.rand_like(self.coins[:bs])
            get_tp_group().broadcast(coins, src=0)
            self.coins[:bs].copy_(coins)

    def stage_sampling_params(self, *, bs, sampling_info):
        # DF anchors come from the live block ids inside the parent graph.
        if self.fast_pipeline and not self.t1:
            if not self.fast_signature_ok():
                raise RuntimeError('DMTP graph-tail weights/layout changed; restart required')
            if not 1 <= bs <= self.maximum or sampling_info is None:
                raise ValueError('DMTP graph-tail sampling batch is invalid')
            temps_src = sampling_info.temperatures.reshape(-1)
            if temps_src.numel() != bs:
                raise ValueError('DMTP graph-tail request/sampling alignment mismatch')
            torch.clamp(temps_src.to(torch.float32), min=1e-5, out=self.temperatures[:bs])
            self.greedy_mask[:bs].copy_(
                resolve_greedy_mask(bs=bs, sampling_info=sampling_info, device=self.temperatures.device))
            return
        self.stage(self.block_ids[:bs, 0].clone(), sampling_info)

    def forward(self, hidden, input_ids=None, *, draw_coins=True):
        if self.t1:
            bs = hidden.shape[0]
            scored, anchors = hidden[:, None], self.block_ids[:bs, 0]
        else:
            bs = hidden.shape[0] // 8
            scored = hidden.view(bs, 8, -1)[:, self.scored_start:self.scored_start + self.tail_slots]
            anchors = input_ids.view(bs, 8)[:, 1]
        if draw_coins and self.fast_pipeline and hidden.is_cuda:
            # In-graph Philox draw, matching upstream _SelectorDraftSampler.
            self.coins[:bs].uniform_()
        tokens, ids, q = native_proposal(
            self.model, scored, anchors, self.temperatures[:bs], self.greedy_mask[:bs],
            self.coins[:bs], t1=self.t1, top_k=self.top_k)
        if self.t1:
            self.block_ids[:bs, 1].copy_(tokens[:, 0])
            embeds = conditioned_embeddings(self.worker, self.embedding, self.condition,
                                             self.block_ids[:bs], hidden)
            result = (tokens, ids, q, embeds)
        else:
            result = (tokens, ids, q)
        self.outputs[bs] = result
        return result

    __call__ = forward

    def read(self, bs, *, clone=True):
        outputs = self.outputs if self.captured_outputs is None else self.captured_outputs
        if not clone:
            return outputs[bs]
        return tuple(value.clone() for value in outputs[bs])

    def freeze_outputs(self):
        self.captured_outputs = dict(self.outputs)

    def check(self, actual, expected):
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        q = actual[2]
        torch._assert_async((torch.isfinite(q).all() & (q >= 0).all()
                            & ((q.sum(-1) - 1).abs() < 1e-5).all()),
                           'Invalid DMTP graph-tail sparse q')
