# SPDX-License-Identifier: Apache-2.0
"""Rank-local top-p block verification after the TP4 vocabulary exchange."""

from __future__ import annotations

import torch

from sglang.kernels.ops.sampling.softmax_triton import temperature_softmax
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    accept_sampling_from_probs,
    gather_two_level_bonus_triton,
    softmax_temp_split_count,
    softmax_temp_triton,
)
from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    GAMMA,
    MAX_BATCH,
    STRIDE,
    VOCAB,
    WORLD,
)

_LOCAL_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32)


def verify_graph_key(bs: int) -> tuple[int, int]:
    """Share a graph only when its padded size and draft reduction order agree."""
    bucket = next(n for n in _LOCAL_BATCHES if n * WORLD >= bs)
    return bucket, softmax_temp_split_count(bs * GAMMA)


class LocalVerifyGraphs:
    """The exchange and Markov walk write directly into the captured inputs."""

    def __init__(self, device):
        from sglang.kernels.plugin_kernels.amd.ops import require_op

        self.top_p = require_op("sampling.minimax_m31.f32.top_p_mask_v200064")
        self.top_p.warmup_top_p_mask(device)
        self.top_p.warmup_fused_temp_top_p_softmax(device)
        self.device = device
        capacity = MAX_BATCH // WORLD
        self.ids = torch.zeros((capacity, STRIDE), device=device, dtype=torch.int64)
        self.draft = torch.zeros(
            (capacity, GAMMA, VOCAB), device=device, dtype=torch.bfloat16
        )
        self.target = torch.zeros(
            (capacity * STRIDE, VOCAB), device=device, dtype=torch.bfloat16
        )
        self.temps = torch.ones(capacity, device=device, dtype=torch.float32)
        self.draft_temps = torch.ones_like(self.temps)
        self.top_ps = torch.full_like(self.temps, 0.95)
        self.accept = torch.full(
            (capacity, GAMMA), 0.5, device=device, dtype=torch.float32
        )
        self.final = torch.full_like(self.temps, 0.5)
        self.lens = torch.zeros(capacity, device=device, dtype=torch.int32)
        self.bonus = torch.zeros(capacity, device=device, dtype=torch.int64)
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}

    def _target_probs(self, n: int):
        logits = self.target[: n * STRIDE]
        temps, top_ps = self.temps[:n], self.top_ps[:n]
        if logits.shape[0] <= 128:
            probs = self.top_p.fused_temp_top_p_softmax(logits, temps, top_ps, STRIDE)
        else:
            scaled = logits.float() / temps.repeat_interleave(STRIDE)[:, None]
            thresholds = top_ps.repeat_interleave(STRIDE)
            # Each tile stays in the split top-p kernel's shared-memory range.
            for tile in range(0, logits.shape[0], 64):
                self.top_p.top_p_mask(
                    scaled[tile : tile + 64], thresholds[tile : tile + 64]
                )
            unit = scaled.new_ones((scaled.shape[0], 1))
            probs = temperature_softmax(scaled, unit, batch_invariant=True)
        return probs.view(n, STRIDE, VOCAB)

    def _verify(self, bs: int, n: int):
        draft_probs = softmax_temp_triton(
            logits=self.draft[:n].flatten(0, 1),
            temperatures=self.draft_temps[:n],
            rows_per_request=GAMMA,
            reduction_rows=bs * GAMMA,
        )
        lengths, _, indices, predictions = accept_sampling_from_probs(
            candidates=self.ids[:n],
            target_probs=self._target_probs(n),
            draft_probs=draft_probs.view(n, GAMMA, VOCAB),
            gamma=GAMMA,
            verify_num_draft_tokens=STRIDE,
            block_verification=True,
            uniform_samples=self.accept[:n],
            uniform_samples_final=self.final[:n],
        )
        self.lens[:n].copy_(lengths)
        self.bonus[:n].copy_(
            gather_two_level_bonus_triton(
                accept_index=indices, predicts=predictions, correct_len=lengths
            )
        )

    def capture(self):
        bounds = {verify_graph_key(bs): bs for bs in range(1, MAX_BATCH + 1)}
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        # All graphs share the same input, output and scratch buffers and run
        # sequentially. Capture larger buckets first so the pool grows once.
        for key, bs in sorted(bounds.items(), reverse=True):
            n, _ = key
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._verify(bs, n)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                self._verify(bs, n)
            current.wait_stream(stream)
            self.graphs[key] = graph

    def replay(self, bs, ids, temps, draft_temps, top_ps, accept, final):
        n = ids.shape[0]
        if n:
            self.ids[:n].copy_(ids)
            torch._foreach_copy_(
                [
                    self.temps[:n],
                    self.draft_temps[:n],
                    self.top_ps[:n],
                    self.accept[:n],
                    self.final[:n],
                ],
                [temps.reshape(-1), draft_temps.reshape(-1), top_ps, accept, final],
            )
            self.graphs[verify_graph_key(bs)].replay()
        return self.lens[:n], self.bonus[:n]
