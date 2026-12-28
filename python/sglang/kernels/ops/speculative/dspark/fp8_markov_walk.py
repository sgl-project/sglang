# SPDX-License-Identifier: Apache-2.0
"""L2-resident SM89+ FP8 DSpark Markov walk for rank-256 vanilla Markov heads."""

from typing import Optional

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.speculative.dspark.markov_walk import (
    _SEED_MASK,
    MARKOV_RANK,
    MAX_BS,
    MAX_STEPS,
    MarkovWalker,
    MarkovWalkState,
)

_FP8_MAX = 448.0


@cache_once
def _jit_fp8_walk_module():
    if not current_arch().is_sm_at_least(8, 9):
        raise RuntimeError("dspark_fp8_markov_walk requires CUDA SM89 or newer.")
    return load_jit(
        "dspark_fp8_markov_walk",
        cuda_files=["speculative/dspark_fp8_markov_walk.cuh"],
        cuda_wrappers=[("walk", "dspark_fp8_markov_walk::walk")],
    )


def _quantize_fp8_rows(
    w: torch.Tensor, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    w, vocab = w.detach().to(dev), w.shape[0]
    rows = -(-vocab // 64) * 64
    q_out = torch.empty((rows, MARKOV_RANK), dtype=torch.float8_e4m3fn, device=dev)
    s_out = torch.empty((rows,), dtype=torch.float32, device=dev)
    for a in range(0, vocab, 16384):
        wf = w[a : min(a + 16384, vocab)].float()
        sc = (wf.abs().amax(dim=1, keepdim=True) / _FP8_MAX).clamp_min(1e-12)
        n = wf.shape[0]
        q_out[a : a + n].copy_(
            (wf / sc).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        )
        s_out[a : a + n].copy_(sc.view(-1))
    if rows > vocab:
        q_out[vocab:].zero_()
        s_out[vocab:].fill_(1e-12)
    return q_out, s_out


class Fp8MarkovWalkWeights(msgspec.Struct, frozen=True):
    vocab: int
    w1_fp8: torch.Tensor
    w1_scale: torch.Tensor
    w2_fp8: torch.Tensor
    w2_scale: torch.Tensor

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.w1_fp8, self.w1_scale, self.w2_fp8, self.w2_scale)


def fp8_markov_walk(
    weights: Fp8MarkovWalkWeights,
    state: MarkovWalkState,
    base_logits: torch.Tensor,
    anchor: torch.Tensor,
    temps: torch.Tensor,
    tokens_out: torch.Tensor,
    corrected_out: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> None:
    if base_logits.ndim != 3 or base_logits.shape[-1] != weights.vocab:
        raise ValueError(f"expected 3D base_logits[..., {weights.vocab}]")
    args = (base_logits, anchor, tokens_out, corrected_out, state.buffer, temps)
    _jit_fp8_walk_module().walk(
        *weights.tensors, *args, seed & _SEED_MASK, weights.vocab
    )


class Fp8MarkovWalker(MarkovWalker):
    def _load_modules_and_weights(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        if not 1 <= self.gamma <= MAX_STEPS:
            raise ValueError(f"gamma must be in [1, {MAX_STEPS}], got {self.gamma}")
        if self.vocab < 8 or self.vocab % 8 != 0:
            raise ValueError(f"vocab must be a multiple of 8, got {self.vocab}")
        with torch.inference_mode(False):
            q1, s1 = _quantize_fp8_rows(w1, self.device)
            q2, s2 = _quantize_fp8_rows(w2, self.device)
            self.weights = Fp8MarkovWalkWeights(self.vocab, q1, s1, q2, s2)
            self.state = MarkovWalkState.zeros(
                steps=-(-self.gamma // 16) * 16, device=self.device
            )
            self.anchor_buf = torch.zeros(MAX_BS, dtype=torch.int64, device=self.device)
            self._greedy_temps = torch.zeros(
                MAX_BS, dtype=torch.float32, device=self.device
            )
        _jit_fp8_walk_module()

    def walk(
        self,
        base_logits: torch.Tensor,
        anchor: torch.Tensor,
        temps: Optional[torch.Tensor],
        tokens_out: torch.Tensor,
        corrected_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, steps, vocab = base_logits.shape
        if not self._warm and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Fp8MarkovWalker.warmup() must run before graph capture")
        if anchor.shape != (bs,):
            raise ValueError(f"anchor must be [{bs}], got {tuple(anchor.shape)}")
        self.anchor_buf[:bs].copy_(anchor)
        t_arg = self._greedy_temps[:bs] if temps is None else temps
        corr = None if corrected_out is None else corrected_out.view(bs, steps, vocab)
        fp8_markov_walk(
            self.weights,
            self.state,
            base_logits,
            self.anchor_buf[:bs],
            t_arg,
            tokens_out,
            corr,
            self.seed,
        )
        return tokens_out.view(bs, steps)

    def memory_bytes(self) -> int:
        bufs = (
            *self.weights.tensors,
            self.anchor_buf,
            self._greedy_temps,
            self.state.buffer,
        )
        return sum(t.nbytes for t in bufs)
