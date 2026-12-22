# SPDX-License-Identifier: Apache-2.0
"""Host wrapper and TP4 IPC walker for fused Markov W2 + Philox Gumbel-max (BS <= 12)."""

from __future__ import annotations

import functools
from typing import Optional

import torch

from sgl_amd_mono.ops.comm.minimax_m31.i64.all_gather_sampler_c8_ranks4.host import (
    SamplerAllGather,
    _run,
)

from .kernel import (
    GRID_WGS,
    MAX_BS,
    compile_markov_tp4_ipc_reduce,
    compile_markov_w2_gumbel_argmax,
)
from .reference import R, V_SHARD, V_TOTAL


@functools.cache
def _step_exe(store_logits: bool, sample: bool):
    return compile_markov_w2_gumbel_argmax(store_logits, sample)


@functools.cache
def _reduce_exe(has_verify_ids: bool):
    return compile_markov_tp4_ipc_reduce(has_verify_ids)


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def markov_w2_gumbel_step(
    prev_tok: torch.Tensor,
    w1: torch.Tensor,
    w2_shard: torch.Tensor,
    base_step: torch.Tensor,
    wg_val: torch.Tensor,
    wg_idx: torch.Tensor,
    *,
    corr_step: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    offset: Optional[torch.Tensor] = None,
    key: int = 0,
    step: int = 0,
    vocab_start: int = 0,
    tok_stride: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-rank fused W2 GEMM + base add + optional Philox Gumbel -> wg_val[256,16], wg_idx[256,16]."""
    bs = int(base_step.shape[0])
    assert 1 <= bs <= MAX_BS, f"bs={bs} out of [1, {MAX_BS}]"
    assert w1.shape == (V_TOTAL, R) and w1.dtype == torch.bfloat16 and w1.is_contiguous()
    assert w2_shard.shape == (V_SHARD, R) and w2_shard.dtype == torch.bfloat16 and w2_shard.is_contiguous()
    assert base_step.shape == (bs, V_SHARD) and base_step.dtype == torch.bfloat16 and base_step.stride(1) == 1
    store_logits = corr_step is not None
    sample = temperatures is not None and offset is not None
    if store_logits:
        assert corr_step.shape == (bs, V_SHARD) and corr_step.dtype == torch.bfloat16 and corr_step.stride(1) == 1
    t_stride = int(prev_tok.stride(0)) if tok_stride is None else int(tok_stride)
    b_stride = int(base_step.stride(0))
    c_stride = int(corr_step.stride(0)) if store_logits else V_SHARD
    k0 = _i32(key & 0xFFFFFFFF)
    k1 = _i32((key >> 32) & 0xFFFFFFFF)
    stream = torch.cuda.current_stream(base_step.device)
    _run(
        _step_exe(store_logits, sample),
        prev_tok.data_ptr(),
        w1.data_ptr(),
        w2_shard.data_ptr(),
        base_step.data_ptr(),
        corr_step.data_ptr() if store_logits else base_step.data_ptr(),
        temperatures.data_ptr() if sample else wg_val.data_ptr(),
        offset.data_ptr() if sample else wg_idx.data_ptr(),
        wg_val.data_ptr(),
        wg_idx.data_ptr(),
        bs,
        t_stride,
        b_stride,
        c_stride,
        int(vocab_start),
        int(step),
        k0,
        k1,
        stream,
    )
    return wg_val, wg_idx


class MarkovTP4Walker(SamplerAllGather):
    """Fused TP4 Markov draft walker for BS <= 12 (CUDA-graph safe, zero RCCL, zero bias HBM R/W)."""

    def __init__(self, rank: int, group, device: torch.device):
        super().__init__(rank, group, device)
        self.wg_val = torch.empty((MAX_BS, GRID_WGS), dtype=torch.float32, device=device)
        self.wg_idx = torch.empty((MAX_BS, GRID_WGS), dtype=torch.int32, device=device)
        self.vocab_start = rank * V_SHARD

    def supports(self, bs: int, gamma: int, v_shard: int, hidden: int) -> bool:
        return (
            not self.closed
            and 1 <= bs <= 12
            and gamma >= 1
            and v_shard == V_SHARD
            and hidden == R
        )

    def walk(
        self,
        *,
        w1: torch.Tensor,
        w2_shard: torch.Tensor,
        base_logits: torch.Tensor,       # [B, gamma, 50016] bf16 contiguous
        anchor: torch.Tensor,            # [B] int64 contiguous
        out: torch.Tensor,               # [B, gamma] int64 contiguous
        corrected_out: Optional[torch.Tensor] = None,  # [B, gamma, 50016] bf16 contiguous
        temperatures: Optional[torch.Tensor] = None,   # [B] fp32 contiguous
        key: int = 0,
        offset: Optional[torch.Tensor] = None,         # [1] int64
        verify_ids: Optional[torch.Tensor] = None,     # [B, gamma+1] int64 contiguous
    ) -> torch.Tensor:
        bs, gamma, v_shard = base_logits.shape
        assert self.supports(bs, gamma, v_shard, w2_shard.shape[1])
        assert anchor.shape == (bs,) and anchor.dtype == torch.int64
        anc_stride = int(anchor.stride(0))
        assert out.shape == (bs, gamma) and out.dtype == torch.int64 and out.is_contiguous()
        has_vid = verify_ids is not None
        if has_vid:
            assert verify_ids.shape == (bs, gamma + 1) and verify_ids.dtype == torch.int64 and verify_ids.is_contiguous()
        sample = temperatures is not None and offset is not None
        stream = torch.cuda.current_stream(self.device)
        red_exe = _reduce_exe(has_vid)
        off_ptr = offset.data_ptr() if offset is not None else self.wg_idx.data_ptr()
        vid_ptr = verify_ids.data_ptr() if has_vid else out.data_ptr()

        for step in range(gamma):
            if step == 0:
                prev_tok = anchor
                tok_stride = anc_stride
            else:
                prev_tok = out[:, step - 1]
                tok_stride = gamma
            corr_step = corrected_out[:, step, :] if corrected_out is not None else None
            markov_w2_gumbel_step(
                prev_tok,
                w1,
                w2_shard,
                base_logits[:, step, :],
                self.wg_val,
                self.wg_idx,
                corr_step=corr_step,
                temperatures=temperatures if sample else None,
                offset=offset if sample else None,
                key=key,
                step=step,
                vocab_start=self.vocab_start,
                tok_stride=tok_stride,
            )
            inc_off = 1 if (sample and step == gamma - 1) else 0
            _run(
                red_exe,
                self.wg_val.data_ptr(),
                self.wg_idx.data_ptr(),
                out.data_ptr(),
                vid_ptr,
                anchor.data_ptr(),
                off_ptr,
                *self.ptrs,
                *self.flags,
                self.counter,
                bs,
                gamma,
                step,
                self.rank,
                inc_off,
                anc_stride,
                stream,
            )
        return out

    def warmup(self, w1: torch.Tensor, w2_shard: torch.Tensor, gamma: int = 7) -> None:
        dev = self.device
        base = torch.zeros((1, gamma, V_SHARD), dtype=torch.bfloat16, device=dev)
        corr = torch.empty_like(base)
        anc = torch.zeros((1,), dtype=torch.int64, device=dev)
        out = torch.empty((1, gamma), dtype=torch.int64, device=dev)
        vid = torch.empty((1, gamma + 1), dtype=torch.int64, device=dev)
        temps = torch.ones((1,), dtype=torch.float32, device=dev)
        off = torch.zeros((1,), dtype=torch.int64, device=dev)
        for store, samp, hv in (
            (True, True, True),
            (True, True, False),
            (False, False, True),
            (False, False, False),
        ):
            self.walk(
                w1=w1,
                w2_shard=w2_shard,
                base_logits=base,
                anchor=anc,
                out=out,
                corrected_out=corr if store else None,
                temperatures=temps if samp else None,
                key=0,
                offset=off if samp else None,
                verify_ids=vid if hv else None,
            )
        torch.cuda.synchronize(dev)
