"""Drivers for the C4 and C128 compression tests, each with its own input layout and fp64 reference."""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch
import triton

from sglang.srt.utils import get_device
from sglang.test.kernels.deepseek_v4.common import (
    make_legacy_context,
    make_paged_context,
    make_state_pool,
    run_compress_decode,
    run_compress_prefill,
    to_seq_extend,
)


class CompressChecks(NamedTuple):
    ratio: int
    head_dim: int
    make_inputs: Callable
    reference: Callable
    atol: float
    rtol: float

    def _context(self, mode: str, bs: int):
        make_context = make_legacy_context if mode == "legacy" else make_paged_context
        return make_context(bs=bs, compress_ratio=self.ratio, head_dim=self.head_dim)

    def prefill(self, mode: str, seq_extend: list[tuple[int, int]], seed: int):
        ctx = self._context(mode, bs=len(seq_extend))
        seq_lens, extend_lens, num_q = to_seq_extend(seq_extend)
        kv, ape = self.make_inputs(num_q, ctx.head_dim, seed=seed)
        pool = make_state_pool(ctx.num_pages, self.ratio, ctx.head_dim)
        out = run_compress_prefill(
            ctx, pool, kv.to(get_device()), ape.to(get_device()), seq_lens, extend_lens
        )
        return kv, ape, out

    def _prefix(self, mode: str, prefix_len: int, seq_len: int, seed: int):
        ctx = self._context(mode, bs=1)
        kv, ape = self.make_inputs(seq_len, ctx.head_dim, seed=seed)
        pool = make_state_pool(ctx.num_pages, self.ratio, ctx.head_dim)
        if prefix_len > 0:
            seq_lens, extend_lens, _ = to_seq_extend([(prefix_len, prefix_len)])
            run_compress_prefill(
                ctx,
                pool,
                kv[:prefix_len].to(get_device()),
                ape.to(get_device()),
                seq_lens,
                extend_lens,
            )
        return ctx, pool, kv, ape

    def decode(self, mode: str, prefix_len: int):
        seq_len = prefix_len + self.ratio
        ctx, pool, kv, ape = self._prefix(
            mode, prefix_len, seq_len, seed=seq_len + prefix_len
        )
        final_out = None
        for pos in range(prefix_len, seq_len):
            seq_lens = torch.tensor([pos + 1], dtype=torch.int64, device=get_device())
            out = run_compress_decode(
                ctx,
                pool,
                kv[pos : pos + 1].to(get_device()),
                ape.to(get_device()),
                seq_lens,
            )
            if (pos + 1) % self.ratio == 0:
                final_out = out
        gt = self.reference(kv, ape, P=seq_len - 1, head_dim=ctx.head_dim)
        return final_out, gt

    def check_extend(self, mode: str, prefix_len: int, extend_len: int) -> None:
        seq_len = prefix_len + extend_len
        ctx, pool, kv, ape = self._prefix(mode, prefix_len, seq_len, seed=prefix_len)
        seq_lens, extend_lens, _ = to_seq_extend([(seq_len, extend_len)])
        out = run_compress_prefill(
            ctx,
            pool,
            kv[prefix_len:].to(get_device()),
            ape.to(get_device()),
            seq_lens,
            extend_lens,
        )

        # Compact prefill emits one row per compression event in position order.
        first_event = (prefix_len // self.ratio + 1) * self.ratio - 1
        for plan_id, P in enumerate(range(first_event, seq_len, self.ratio)):
            gt = self.reference(kv, ape, P=P, head_dim=ctx.head_dim)
            triton.testing.assert_close(
                out[plan_id].cpu(),
                gt,
                atol=self.atol,
                rtol=self.rtol,
                err_msg=f"{plan_id=}, {P=}",
            )

    def check_multibatch(self, mode: str, seq_extend: list[tuple[int, int]]) -> None:
        kv, ape, out = self.prefill(mode, seq_extend, seed=99)
        base = plan_id = 0
        for _, ext in seq_extend:
            for pos in range(self.ratio - 1, ext, self.ratio):
                gt = self.reference(
                    kv[base : base + ext], ape, P=pos, head_dim=self.head_dim
                )
                triton.testing.assert_close(
                    out[plan_id].cpu(), gt, atol=self.atol, rtol=self.rtol
                )
                plan_id += 1
            base += ext
