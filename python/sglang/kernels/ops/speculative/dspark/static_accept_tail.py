"""DSpark static greedy verify: the accept and its bookkeeping in one launch
(SGLANG_DSPARK_FUSED_ACCEPT_TAIL), one program per request row.

Per row, from the target's argmax ids: the leading draft matches and the bonus
(AcceptGreedy; ``bonus_parts`` replaces the bonus with the in-graph simulated
bonus's per-split maxima reduced here),
the simulated correct length override (build_block_accept), accept / new seq lens and
a zero cap trim (FinalizeAcceptLens), the output tokens (BuildOutTokens), and the
gated commit lengths the static epilogue's draft-KV commit reads. Every output equals
the separate ops' bit for bit. With a simulated length and ``bonus_parts`` the argmax
ids are not read.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_select_partials,
)


@triton.jit
def _static_accept_tail_kernel(
    candidates_ptr,
    target_ptr,
    seq_lens_ptr,
    verify_lens_ptr,
    gate_ptr,
    sim_ptr,
    part_val_ptr,
    part_idx_ptr,
    correct_out_ptr,
    bonus_out_ptr,
    cap_trim_out_ptr,
    commit_out_ptr,
    new_seq_out_ptr,
    out_tokens_ptr,
    gated_out_ptr,
    cand_stride,
    out_tokens_stride,
    vocab,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NSPLIT: tl.constexpr,
    HAS_SIM: tl.constexpr,
    HAS_PARTS: tl.constexpr,
    NEED_TARGET: tl.constexpr,
    HAS_GATED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_T)
    in_t = offs < T
    gamma = T - 1
    in_draft = offs < gamma
    drafts = tl.load(
        candidates_ptr + row * cand_stride + 1 + offs, mask=in_draft, other=-1
    )
    if NEED_TARGET:
        targets = tl.load(target_ptr + row * T + offs, mask=in_draft, other=-2)
        eq = (drafts == targets) & in_draft
        num_correct = tl.min(tl.where(eq, BLOCK_T, offs), 0)
    if HAS_SIM:
        correct = tl.load(sim_ptr).to(tl.int32)
    else:
        correct = num_correct.to(tl.int32)
    if HAS_PARTS:
        # _simulated_bonus_row_select_kernel's reduction.
        s = tl.arange(0, NSPLIT)
        val = tl.load(part_val_ptr + row * NSPLIT + s)
        idx = tl.load(part_idx_ptr + row * NSPLIT + s)
        top = tl.max(val, axis=0)
        bonus = tl.min(tl.where(val == top, idx, vocab), axis=0).to(tl.int64)
    else:
        bonus = tl.load(target_ptr + row * T + correct).to(tl.int64)
    commit = correct + 1
    new_seq = tl.load(seq_lens_ptr + row) + commit
    tl.store(correct_out_ptr + row, correct)
    tl.store(bonus_out_ptr + row, bonus)
    tl.store(cap_trim_out_ptr + row, 0)
    tl.store(commit_out_ptr + row, commit)
    tl.store(new_seq_out_ptr + row, new_seq)
    token = tl.where(
        offs == correct, bonus, tl.where(offs < correct, drafts.to(tl.int64), 0)
    )
    tl.store(out_tokens_ptr + row * out_tokens_stride + offs, token, mask=in_t)
    if HAS_GATED:
        verify_len = tl.load(verify_lens_ptr + row)
        gate = tl.load(gate_ptr)
        gated = tl.minimum(commit, verify_len.to(tl.int32)) * gate
        tl.store(gated_out_ptr + row, gated)


def static_accept_tail(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    seq_lens: torch.Tensor,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    num_correct_drafts_out: torch.Tensor,
    bonus_out: torch.Tensor,
    cap_trim_lens_out: torch.Tensor,
    accept_lens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    bonus_parts: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
    gated_commit_lens_out: Optional[torch.Tensor] = None,
) -> None:
    """``candidates`` [bs, T] (anchor + drafts), ``target_predict`` [bs * T] argmax ids,
    ``bonus_parts`` (part_val [bs, NSPLIT], part_idx, vocab); outputs go to rows [:bs]."""
    fn = (
        _static_accept_tail_triton
        if inputs_on_cuda(candidates)
        else static_accept_tail_torch
    )
    fn(
        candidates=candidates,
        target_predict=target_predict,
        seq_lens=seq_lens,
        verify_lens=verify_lens,
        gate=gate,
        num_correct_drafts_out=num_correct_drafts_out,
        bonus_out=bonus_out,
        cap_trim_lens_out=cap_trim_lens_out,
        accept_lens_out=accept_lens_out,
        new_seq_lens_out=new_seq_lens_out,
        out_tokens_out=out_tokens_out,
        simulated_num_correct_drafts=simulated_num_correct_drafts,
        bonus_parts=bonus_parts,
        gated_commit_lens_out=gated_commit_lens_out,
    )


def _static_accept_tail_triton(**kw) -> None:
    candidates = kw["candidates"]
    bs, T = candidates.shape
    assert candidates.stride(1) == 1 and kw["out_tokens_out"].stride(1) == 1
    dummy = kw["seq_lens"]
    sim, parts, gated = (
        kw["simulated_num_correct_drafts"],
        kw["bonus_parts"],
        kw["gated_commit_lens_out"],
    )
    _static_accept_tail_kernel[(bs,)](
        candidates,
        kw["target_predict"],
        kw["seq_lens"],
        kw["verify_lens"],
        kw["gate"],
        sim if sim is not None else dummy,
        parts[0] if parts is not None else dummy,
        parts[1] if parts is not None else dummy,
        kw["num_correct_drafts_out"],
        kw["bonus_out"],
        kw["cap_trim_lens_out"],
        kw["accept_lens_out"],
        kw["new_seq_lens_out"],
        kw["out_tokens_out"],
        gated if gated is not None else dummy,
        candidates.stride(0),
        kw["out_tokens_out"].stride(0),
        parts[2] if parts is not None else 0,
        T=T,
        BLOCK_T=triton.next_power_of_2(T),
        NSPLIT=parts[0].shape[1] if parts is not None else 1,
        HAS_SIM=sim is not None,
        HAS_PARTS=parts is not None,
        # The argmax ids only decide a length or bonus nothing else supplies.
        NEED_TARGET=sim is None or parts is None,
        HAS_GATED=gated is not None,
        num_warps=4,
    )


def static_accept_tail_torch(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    seq_lens: torch.Tensor,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    num_correct_drafts_out: torch.Tensor,
    bonus_out: torch.Tensor,
    cap_trim_lens_out: torch.Tensor,
    accept_lens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    bonus_parts: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
    gated_commit_lens_out: Optional[torch.Tensor] = None,
) -> None:
    """Reference: the same outputs from per-row torch ops (CPU or GPU)."""
    bs, T = candidates.shape
    gamma = T - 1
    target = target_predict.view(bs, T)
    matches = (candidates[:, 1:] == target[:, :gamma]).to(torch.int32)
    num_correct = matches.cumprod(dim=1).sum(dim=1).to(torch.int32)
    rows = torch.arange(bs, device=candidates.device)
    if simulated_num_correct_drafts is not None:
        correct = simulated_num_correct_drafts.repeat(bs).to(torch.int32)
    else:
        correct = num_correct
    if bonus_parts is not None:
        part_val, part_idx, vocab = bonus_parts
        bonus = simulated_bonus_select_partials(
            part_val=part_val[:bs], part_idx=part_idx[:bs], vocab=vocab
        )
    else:
        bonus = target[rows, correct.long()].to(torch.int64)
    accept = correct + 1
    new_seq = seq_lens[:bs] + accept.to(seq_lens.dtype)
    num_correct_drafts_out[:bs].copy_(correct)
    bonus_out[:bs].copy_(bonus)
    cap_trim_lens_out[:bs].zero_()
    accept_lens_out[:bs].copy_(accept)
    new_seq_lens_out[:bs].copy_(new_seq)
    tokens = torch.zeros((bs, T), dtype=torch.int64, device=candidates.device)
    keep = torch.arange(gamma, device=candidates.device)[None, :] < correct[:, None]
    tokens[:, :gamma] = torch.where(keep, candidates[:, 1:].to(torch.int64), 0)
    tokens.scatter_(1, correct.long()[:, None], bonus[:, None])
    out_tokens_out[:bs].copy_(tokens)
    if gated_commit_lens_out is not None:
        gated = torch.minimum(accept, verify_lens[:bs].to(torch.int32)) * gate
        gated_commit_lens_out[:bs].copy_(gated)
