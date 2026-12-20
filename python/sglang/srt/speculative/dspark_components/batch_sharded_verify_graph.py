# SPDX-License-Identifier: Apache-2.0
"""Mega-Stack V1 rank-local verification graphs for gamma in (3, 7) and BS=16..128."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

import torch
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    accept_sampling_triton,
    softmax_temp_split_count,
    softmax_temp_triton,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts

logger = logging.getLogger(__name__)
_N_LADDER = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32)


def _n_bucket(bs: int) -> int:
    n = (bs + 3) // 4
    for b in _N_LADDER:
        if n <= b:
            return b
    return n


class LocalVerifyGraphs:
    """Rank-local verification graphs bucketed on (split_key, n_bucket), sharing one graph pool."""

    vocab = 200064

    def __init__(self, device, check_probs, *, gamma: int = 3, min_bs: int = 4, max_bs: int = 128):
        dev = torch.device(device)
        self.device = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
        self.check_probs = check_probs
        self.gamma = gamma
        self.stride = gamma + 1
        self.min_bs = min_bs
        self.max_bs = max_bs
        self.pool = None
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._logged = False

        m = _n_bucket(self.max_bs)
        self.ids = torch.zeros((m, self.stride), device=device, dtype=torch.int64)
        from sglang.srt.speculative.dspark_components import m31_owner_logits as _m31_ol
        _owned_cache = _m31_ol.get_owned_draft_cache()
        if (
            _owned_cache is not None
            and _owned_cache.shape == (m, self.gamma, self.vocab)
            and _owned_cache.device == self.device
            and _owned_cache.dtype == torch.bfloat16
        ):
            self.draft = _owned_cache.view(m * self.gamma, self.vocab)
            logger.info("M31_V15 LocalVerifyGraphs zero-copy aliased draft buffer (%s)", tuple(self.draft.shape))
        else:
            self.draft = torch.zeros((m * self.gamma, self.vocab), device=device, dtype=torch.bfloat16)
        self._target_bf16 = (
            os.getenv("M31_V19_TARGET_BF16", "1") != "0"
            and os.getenv("M31_V19_FUSED_TOP_P_SOFTMAX", "1") != "0"
            and os.getenv("M31_V12_REUSE_PROBS", "1") != "0"
        )
        self.target = torch.zeros(
            (m * self.stride, self.vocab),
            device=device,
            dtype=torch.bfloat16 if self._target_bf16 else torch.float32,
        )
        self.temps = torch.ones(m, device=device, dtype=torch.float32)
        self.draft_temps = torch.ones(m, device=device, dtype=torch.float32)
        self.top_ps = torch.full((m,), 0.95, device=device, dtype=torch.float32)
        self.accept = torch.full((m, self.gamma), 0.5, device=device, dtype=torch.float32)
        self.final = torch.full_like(self.temps, 0.5)
        self.lens = torch.zeros(m, device=device, dtype=torch.int32)
        self.bonus = torch.zeros(m, device=device, dtype=torch.int64)
        self._expose_probs = os.getenv("M31_V12_REUSE_PROBS", "1") != "0"
        self._zero_copy_tp = os.getenv("M31_V18_ZERO_COPY_TP", "1") != "0"
        self._tp_views: dict[tuple[int, int], torch.Tensor] = {}
        self.target_probs = (
            None
            if self._zero_copy_tp
            else (
                torch.zeros((m, self.stride, self.vocab), device=device, dtype=torch.float32)
                if self._expose_probs else None
            )
        )

    def split_key(self, bs: int) -> int:
        return softmax_temp_split_count(self.gamma * bs)

    def bucket_key(self, bs: int) -> tuple[int, int]:
        return (self.split_key(bs), _n_bucket(bs))

    def bucket_bounds(self) -> dict[tuple[int, int], int]:
        bounds: dict[tuple[int, int], int] = {}
        for bs in range(self.min_bs, self.max_bs + 1):
            bounds[self.bucket_key(bs)] = bs
        return bounds

    def _local(self, bs: int, nb: int):
        probs = softmax_temp_triton(
            logits=self.draft[: nb * self.gamma],
            temperatures=self.draft_temps[:nb],
            rows_per_request=self.gamma,
            reduction_rows=bs * self.gamma,
        ).view(nb, self.gamma, -1)
        info = SamplingBatchInfo(
            vocab_size=self.vocab,
            temperatures=self.temps[:nb, None],
            top_ps=self.top_ps[:nb],
            facts=SamplingFacts(need_top_p=True),
        )
        prepared_tp = None
        if self._expose_probs:
            from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
            prepared_tp = build_speculative_verify_target_probs(
                next_token_logits=self.target[: nb * self.stride],
                sampling_info=info,
                draft_token_num=self.stride,
                bs=nb,
                max_top_k=None,
                uniform_top_k_value=None,
            )
            if (not self._zero_copy_tp) and self.target_probs is not None:
                self.target_probs[:nb].copy_(prepared_tp)
        lengths, bonus, _ = accept_sampling_triton(
            candidates=self.ids[:nb],
            target_logits=self.target[: nb * self.stride],
            draft_probs=self.check_probs(probs),
            sampling_info=info,
            draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
            gamma=self.gamma,
            verify_num_draft_tokens=self.stride,
            block_verification=True,
            uniform_samples=self.accept[:nb],
            uniform_samples_final=self.final[:nb],
            prepared_target_probs=prepared_tp,
        )
        self.lens[:nb].copy_(lengths)
        self.bonus[:nb].copy_(bonus)
        return prepared_tp

    def capture(self):
        bounds = self.bucket_bounds()
        self.pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        # Capture largest nb first so pool grows once
        for key, bs in sorted(bounds.items(), key=lambda kv: (-kv[0][1], -kv[1])):
            _, nb = key
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._local(bs, nb)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                tp_out = self._local(bs, nb)
            current.wait_stream(stream)
            self.graphs[key] = graph
            if self._zero_copy_tp and tp_out is not None:
                self._tp_views[key] = tp_out

    def can_run(self, *, candidates, target_logits, draft_block, sampling_info, gamma, target_shard=False):
        bs = candidates.shape[0]
        return (
            self.min_bs <= bs <= self.max_bs
            and gamma == self.gamma
            and self.bucket_key(bs) in self.graphs
            and candidates.shape == (bs, self.stride)
            and candidates.dtype == torch.int64
            and candidates.device == self.device
            and draft_block.corrected_logits.device == self.device
            and target_logits.shape == (bs * self.stride, 50016 if target_shard else self.vocab)
            and target_logits.dtype == (torch.bfloat16 if (target_shard or self._target_bf16) else torch.float32)
            and target_logits.device == self.device
            and sampling_info.temperatures is not None
            and sampling_info.top_ps is not None
            and draft_block.temperatures is not None
            and sampling_info.temperatures.device == self.device
            and sampling_info.top_ps.device == self.device
            and draft_block.temperatures.device == self.device
            and sampling_info.temperatures.shape == (bs, 1)
            and sampling_info.top_ps.shape == (bs,)
            and draft_block.temperatures.shape in ((bs,), (bs, 1))
            and sampling_info.temperatures.dtype == torch.float32
            and sampling_info.top_ps.dtype == torch.float32
            and draft_block.temperatures.dtype == torch.float32
            and not torch.cuda.is_current_stream_capturing()
        )

    def replay(
        self,
        *,
        bs,
        candidates,
        target_logits,
        draft_logits,
        draft_temperatures,
        temperatures,
        top_ps,
        accept,
        final,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._logged:
            logger.info("Replaying Mega-Stack V1 TP4 local verification graph at BS %s gamma=%s", bs, self.gamma)
            self._logged = True
        n = candidates.shape[0]
        if draft_logits.data_ptr() != self.draft.data_ptr():
            self.draft[: n * self.gamma].copy_(draft_logits)
        if target_logits.data_ptr() != self.target.data_ptr():
            self.target[: n * self.stride].copy_(target_logits)
        self.ids[:n].copy_(candidates)
        torch._foreach_copy_(
            [
                self.temps[:n],
                self.draft_temps[:n],
                self.top_ps[:n],
                self.accept[:n],
                self.final[:n],
            ],
            [
                temperatures.reshape(-1),
                draft_temperatures.reshape(-1),
                top_ps,
                accept,
                final,
            ],
        )
        key = self.bucket_key(bs)
        if self._zero_copy_tp:
            self.target_probs = self._tp_views.get(key)
        self.graphs[key].replay()
        return self.lens[:n], self.bonus[:n]
