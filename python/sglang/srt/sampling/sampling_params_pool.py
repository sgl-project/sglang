"""Each request's sampling state, one table entry per request slot, addressed by
its `req_pool_idx`: its sampler params (temperature, top_p, top_k, min_p), its
penalty index, its seed, where its logit_bias entries are, and the watermark
algorithm's per-request values.

- `write` fills a request's entry at each admission; a launch reads its rows with
  one `gather`, so a step with no admission copies none of them to the device.
- Writes and gathers are enqueued on the scheduler's stream in host order: a
  launch's gather runs before a later admission rewrites a reused slot.
- A captured graph reads the table by its batch's slots at replay, on the
  forward stream (see `SamplingParamsTable`), so a replay stages none of them.
  Under overlap a later admission may rewrite a slot before an earlier replay
  reads it; only a finished, retracted, or aborted row's slot is reused, so the
  row it changes is discarded, and the target sampler reads the launch's gather.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Sequence

import numpy as np
import torch

from sglang.srt.runtime_context import get_exec, get_spec, published_quantization
from sglang.srt.sampling.logit_bias import LogitBiasStore
from sglang.srt.sampling.penalties import PenaltyRows, PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.watermarking.runtime import (
    build_watermark_rows,
    num_watermark_fields,
    watermark_pool_values,
)
from sglang.srt.utils.device import async_h2d_tensor
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

_FLAG_TOP_P = 1 << 0
_FLAG_MIN_P = 1 << 1
# Set only for non-greedy rows with an explicit sampling_seed.
_FLAG_SEED = 1 << 2
_FLAG_PENALTY = 1 << 3
_FLAG_WATERMARK = 1 << 4
_FLAG_LOGIT_BIAS = 1 << 5


class SamplingParamsTable:
    """Each request slot's sampling state on the device, one column per slot,
    addressed by its `req_pool_idx`: a graph reads its columns by slot index, and
    `SamplingParamsPool` writes them at admission."""

    # One row per field, floats as fp32 bits and int64 values as (low, high)
    # int32 halves: one int32 gather reads them all, top_k exact. The logit_bias
    # offset and count locate the request's run in `LogitBiasStore`.
    (
        TEMPERATURE,
        TOP_P,
        TOP_K,
        MIN_P,
        PENALTY_INDEX,
        SEED_LO,
        SEED_HI,
        LOGIT_BIAS_OFFSET,
        LOGIT_BIAS_COUNT,
    ) = range(9)
    # The first of the watermark algorithm's fields, which end the table.
    WATERMARK = LOGIT_BIAS_COUNT + 1

    def __init__(self, num_rows: int, device):
        self.num_watermark_fields = num_watermark_fields()
        self.values = torch.zeros(
            (self.WATERMARK + self.num_watermark_fields, num_rows),
            dtype=torch.int32,
            device=device,
        )
        floats = self.values.view(torch.float32)
        floats[self.TEMPERATURE] = 1.0
        floats[self.TOP_P] = 1.0
        self.values[self.TOP_K] = TOP_K_ALL
        self.values[self.PENALTY_INDEX] = -1
        # Slot 0 is the padding slot: a graph's padded rows read it and no request
        # is written to it; top_k 1 makes those discarded rows draft by argmax.
        self.values[self.TOP_K, 0] = 1

    def temperatures(self, slots: torch.Tensor) -> torch.Tensor:
        """[n] fp32, capturable."""
        return self.values[self.TEMPERATURE].view(torch.float32)[slots]

    def top_ks(self, slots: torch.Tensor) -> torch.Tensor:
        """[n] int32, capturable."""
        return self.values[self.TOP_K][slots]

    def seeds(self, slots: torch.Tensor) -> torch.Tensor:
        """[n] int64, capturable."""
        return _join_seed_halves(
            self.values[self.SEED_LO][slots], self.values[self.SEED_HI][slots]
        )


class SamplingParamsPool:
    def __init__(self, num_rows: int, vocab_size: int, device):
        self.vocab_size = vocab_size
        self.table = SamplingParamsTable(num_rows, device)
        # Launch-fixed: deterministic inference or int_exact seeds every row.
        self.seeds_every_row = _deterministic()
        self.logit_bias_store = LogitBiasStore(num_rows, device)
        # The pool the table's penalty indices point into.
        self.penalty_state_pool = PenaltyStatePool(vocab_size, device)
        self.top_ks_host = np.full(num_rows, TOP_K_ALL, dtype=np.int32)
        self.flags_host = np.zeros(num_rows, dtype=np.uint8)
        self.penalty_indices_host = np.full(num_rows, -1, dtype=np.int32)

    def watermark_candidates(self, reqs: Sequence[Req]) -> List[Req]:
        flags = self.flags_host
        return [req for req in reqs if flags[req.kv.req_pool_idx] & _FLAG_WATERMARK]

    def admit(self, reqs: Sequence[Req]) -> None:
        self.penalty_state_pool.alloc(reqs)
        self.penalty_state_pool.reset_history(reqs)
        self.write(reqs)

    def release(self, req: Req) -> None:
        """Free the penalty index `admit` gave an ended request."""
        self.penalty_state_pool.free(req)

    def write(self, reqs: Sequence[Req]) -> None:
        """Fill each request's entry; runs after its penalty index is allocated."""
        if not reqs:
            return
        slots_np = np.fromiter(
            (r.kv.req_pool_idx for r in reqs), dtype=np.int32, count=len(reqs)
        )
        params = [r.sampling_params for r in reqs]
        # SamplingParams already caps top_k at TOP_K_ALL; cap again so one
        # request can never overflow the int32 table and crash the scheduler.
        top_ks = [min(p.top_k, TOP_K_ALL) for p in params]
        penalty_indices = [
            -1 if r.penalty_index is None else r.penalty_index for r in reqs
        ]
        flags = [
            (_FLAG_TOP_P if p.top_p != 1.0 else 0)
            | (_FLAG_MIN_P if p.min_p > 0.0 else 0)
            | (_FLAG_SEED if p.sampling_seed is not None and k > 1 else 0)
            | (_FLAG_PENALTY if r.penalty_index is not None else 0)
            | (_FLAG_LOGIT_BIAS if r.logit_bias_entries is not None else 0)
            for r, p, k in zip(reqs, params, top_ks)
        ]

        wm_values = None
        if self.table.num_watermark_fields:
            candidates, wm_values = zip(*(watermark_pool_values(r) for r in reqs))
            for i, cand in enumerate(candidates):
                if cand:
                    flags[i] |= _FLAG_WATERMARK

        self.top_ks_host[slots_np] = top_ks
        self.flags_host[slots_np] = flags
        self.penalty_indices_host[slots_np] = penalty_indices

        store = self.logit_bias_store
        moved = store.write(slots_np, [r.logit_bias_entries for r in reqs])
        if moved.size:
            # A compaction moved these slots' runs: rewrite their offsets.
            host_moved = np.stack([moved, store.offsets_host[moved]])
            moved_values = async_h2d_tensor(
                torch.from_numpy(host_moved.astype(np.int32)),
                self.table.values.device,
            )
            self.table.values[self.table.LOGIT_BIAS_OFFSET].index_copy_(
                0, moved_values[0].long(), moved_values[1]
            )

        # The table's fields, then the slots in a last row: one copy writes them.
        host_values = np.empty(
            (self.table.values.shape[0] + 1, len(reqs)), dtype=np.int32
        )
        host_values[-1] = slots_np
        host_floats = host_values.view(np.float32)
        host_floats[self.table.TEMPERATURE] = [p.temperature for p in params]
        host_floats[self.table.TOP_P] = [p.top_p for p in params]
        host_values[self.table.TOP_K] = top_ks
        host_floats[self.table.MIN_P] = [p.min_p for p in params]
        host_values[self.table.PENALTY_INDEX] = penalty_indices
        seeds = np.array([_seed(r, self.seeds_every_row) for r in reqs], dtype=np.int64)
        host_values[self.table.SEED_LO : self.table.SEED_HI + 1] = (
            seeds.view(np.int32).reshape(-1, 2).T
        )
        host_values[self.table.LOGIT_BIAS_OFFSET] = store.offsets_host[slots_np]
        host_values[self.table.LOGIT_BIAS_COUNT] = store.counts_host[slots_np]
        if wm_values is not None:
            host_values[self.table.WATERMARK : -1] = np.array(
                wm_values, dtype=np.int32
            ).T
        values = async_h2d_tensor(
            torch.from_numpy(host_values), self.table.values.device
        )
        self.table.values.index_copy_(1, values[-1].long(), values[:-1])

    def gather(
        self,
        reqs: Sequence[Req],
        req_pool_indices: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
        *,
        num_prefill_rows: int = 0,
    ) -> SamplingBatchInfo:
        slots = req_pool_indices_cpu.numpy()
        device = self.table.values.device
        if slots.size == 0:
            return SamplingBatchInfo.empty(vocab_size=self.vocab_size, device=device)
        top_ks = self.top_ks_host[slots]
        lo, hi = int(top_ks.min()), int(top_ks.max())
        flags_slice = self.flags_host[slots]
        batch_flags = int(np.bitwise_or.reduce(flags_slice))
        # Each row of the [rows, bs] result is a contiguous [bs] tensor.
        values = self.table.values.index_select(1, req_pool_indices)
        floats = values.view(torch.float32)
        seeds = None
        if self.seeds_every_row:
            seeds = _join_seed_halves(
                values[self.table.SEED_LO], values[self.table.SEED_HI]
            )
        elif batch_flags & _FLAG_SEED:
            if get_spec().speculative_algorithm is not None:
                print_warning_once(
                    "sampling_seed is ignored with speculative decoding unless "
                    "--enable-deterministic-inference is set."
                )
            else:
                seeds = _join_seed_halves(
                    values[self.table.SEED_LO], values[self.table.SEED_HI]
                )
        penalties = (
            PenaltyRows.build(
                self.penalty_state_pool,
                values[self.table.PENALTY_INDEX],
                self.penalty_indices_host[slots],
            )
            if batch_flags & _FLAG_PENALTY
            else None
        )
        watermark = (
            build_watermark_rows(
                values[self.table.WATERMARK :],
                (flags_slice & _FLAG_WATERMARK) != 0,
            )
            if batch_flags & _FLAG_WATERMARK
            else None
        )
        logit_bias = (
            self.logit_bias_store.gather(
                slots,
                values[self.table.LOGIT_BIAS_OFFSET],
                values[self.table.LOGIT_BIAS_COUNT],
            )
            if batch_flags & _FLAG_LOGIT_BIAS
            else None
        )
        return SamplingBatchInfo.for_launch(
            reqs,
            vocab_size=self.vocab_size,
            device=device,
            num_prefill_rows=num_prefill_rows,
            temperatures=floats[self.table.TEMPERATURE].view(-1, 1),
            top_ps=floats[self.table.TOP_P],
            top_ks=values[self.table.TOP_K],
            min_ps=floats[self.table.MIN_P],
            facts=SamplingFacts.from_top_ks(
                lo,
                hi,
                need_top_p=bool(batch_flags & _FLAG_TOP_P),
                need_min_p=bool(batch_flags & _FLAG_MIN_P),
            ),
            sampling_seeds=seeds,
            penalties=penalties,
            watermark=watermark,
            logit_bias=logit_bias,
        )


def _join_seed_halves(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return torch.stack((lo, hi), dim=1).view(torch.int64).view(-1)


def _deterministic() -> bool:
    # int_exact always seeds a request (its sampler draws from (seed, position)).
    return (
        get_exec().deterministic.enable_deterministic_inference
        or published_quantization() == "int_exact"
    )


def _seed(req: Req, deterministic: bool) -> int:
    seed = req.sampling_params.sampling_seed
    if seed is None:
        # A deterministic run defaults to 42; otherwise the row stays random. A
        # request built outside the receiver has no filler seed.
        seed = 42 if deterministic else (req.filler_seed or 0)
    return seed
