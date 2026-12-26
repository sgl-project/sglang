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

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence

import numpy as np
import torch

from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.sampling.logit_bias import LogitBiasRows, LogitBiasStore
from sglang.srt.sampling.penalties import PenaltyRows, PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.watermarking.runtime import (
    build_watermark_rows,
    num_watermark_fields,
    watermark_pool_values,
)
from sglang.srt.utils.device import async_h2d_tensor, is_cuda, is_hip
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.watermarking.interface import WatermarkRows


class SamplingRows(NamedTuple):
    """The state read from a batch's rows of `SamplingParamsPool`, in batch
    order; field names match `SamplingBatchInfo`'s. A running batch's decode
    launches share one gather (`DecodeRows`), so its tensors are never edited in
    place; only `penalties` is per launch."""

    temperatures: torch.Tensor  # [bs, 1] fp32
    top_ps: torch.Tensor  # [bs] fp32
    top_ks: torch.Tensor  # [bs] int32
    min_ps: torch.Tensor  # [bs] fp32
    facts: SamplingFacts
    # [bs] int64 seeds, or None to sample unseeded; deterministic mode seeds every row.
    sampling_seeds: Optional[torch.Tensor]
    # The penalized rows, None when no row is penalized.
    penalties: Optional[PenaltyRows]
    # The watermark policy, None unless some row is a candidate.
    watermark: Optional[WatermarkRows]
    # The rows' logit_bias entries, None unless some row has a logit_bias.
    logit_bias: Optional[LogitBiasRows]
    # Mixed seeded/unseeded row indices (host-derived, non-deterministic top-k/p only).
    seeded_row_indices: Optional[torch.Tensor] = None
    unseeded_row_indices: Optional[torch.Tensor] = None
    unseeded_row_indices_i64: Optional[torch.Tensor] = None

    @classmethod
    def empty(cls, device) -> SamplingRows:
        return cls(
            temperatures=torch.empty((0, 1), dtype=torch.float32, device=device),
            top_ps=torch.empty(0, dtype=torch.float32, device=device),
            top_ks=torch.empty(0, dtype=torch.int32, device=device),
            min_ps=torch.empty(0, dtype=torch.float32, device=device),
            facts=SamplingFacts(
                all_greedy=True,
                any_greedy=False,
                need_top_p=False,
                need_top_k=False,
                need_min_p=False,
                npu_top_k_top_p_eligible=True,
                max_top_k=None,
            ),
            # A deterministic idle batch still seeds, with no rows.
            sampling_seeds=(
                torch.empty(0, dtype=torch.int64, device=device)
                if _deterministic()
                else None
            ),
            penalties=None,
            watermark=None,
            logit_bias=None,
        )

    def for_another_launch(self) -> SamplingRows:
        """The same rows for another launch of the same requests in the same
        slots; only `penalties` holds per-launch state."""
        if self.penalties is None:
            return self
        return self._replace(penalties=self.penalties.for_another_launch())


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
        self.table = SamplingParamsTable(num_rows, device)
        self.logit_bias_store = LogitBiasStore(num_rows, device)
        # The pool the table's penalty indices point into.
        self.penalty_state_pool = PenaltyStatePool(vocab_size, device)
        self.top_ks_host = np.full(num_rows, TOP_K_ALL, dtype=np.int64)
        self.uses_top_p_host = np.zeros(num_rows, dtype=bool)
        self.uses_min_p_host = np.zeros(num_rows, dtype=bool)
        self.has_seed_host = np.zeros(num_rows, dtype=bool)
        self.penalty_indices_host = np.full(num_rows, -1, dtype=np.int64)
        self.watermark_candidates_host = np.zeros(num_rows, dtype=bool)

    def admit(self, reqs: Sequence[Req]) -> None:
        self.penalty_state_pool.alloc(reqs)
        self.penalty_state_pool.reset_history(reqs)
        self.write(reqs)

    def release(self, req: Req) -> None:
        """Free the penalty index `admit` gave an ended request."""
        self.penalty_state_pool.free(req)

    def write(self, reqs: Sequence[Req]) -> None:
        """Fill each request's entry; runs after its penalty index is allocated."""
        slots = [r.kv.req_pool_idx for r in reqs]
        params = [r.sampling_params for r in reqs]
        # SamplingParams already caps top_k at TOP_K_ALL; cap again so one
        # request can never overflow the int32 table and crash the scheduler.
        top_ks = [min(p.top_k, TOP_K_ALL) for p in params]
        penalty_indices = [
            -1 if r.penalty_index is None else r.penalty_index for r in reqs
        ]
        self.top_ks_host[slots] = top_ks
        self.uses_top_p_host[slots] = [p.top_p != 1.0 for p in params]
        self.uses_min_p_host[slots] = [p.min_p > 0 for p in params]
        self.has_seed_host[slots] = [p.sampling_seed is not None for p in params]
        self.penalty_indices_host[slots] = penalty_indices
        store = self.logit_bias_store
        moved = store.write(slots, [r.logit_bias_entries for r in reqs])
        if moved.size:
            # A compaction moved these slots' runs: rewrite their offsets.
            host_moved = np.stack([moved, store.offsets_host[moved]])
            moved_values = async_h2d_tensor(
                torch.from_numpy(host_moved.astype(np.int32)), self.table.values.device
            )
            self.table.values[self.table.LOGIT_BIAS_OFFSET].index_copy_(
                0, moved_values[0].long(), moved_values[1]
            )

        # The table's fields, then the slots in a last row: one copy writes them.
        host_values = np.empty(
            (self.table.values.shape[0] + 1, len(reqs)), dtype=np.int32
        )
        host_values[-1] = slots
        host_floats = host_values.view(np.float32)
        host_floats[self.table.TEMPERATURE] = [p.temperature for p in params]
        host_floats[self.table.TOP_P] = [p.top_p for p in params]
        host_values[self.table.TOP_K] = top_ks
        host_floats[self.table.MIN_P] = [p.min_p for p in params]
        host_values[self.table.PENALTY_INDEX] = penalty_indices
        deterministic = _deterministic()
        seeds = np.array([_seed(r, deterministic) for r in reqs], dtype=np.int64)
        host_values[self.table.SEED_LO : self.table.SEED_HI + 1] = (
            seeds.view(np.int32).reshape(-1, 2).T
        )
        host_values[self.table.LOGIT_BIAS_OFFSET] = store.offsets_host[slots]
        host_values[self.table.LOGIT_BIAS_COUNT] = store.counts_host[slots]
        if self.table.num_watermark_fields:
            candidates, values = zip(*(watermark_pool_values(r) for r in reqs))
            self.watermark_candidates_host[slots] = candidates
            host_values[self.table.WATERMARK : -1] = np.array(values, dtype=np.int32).T
        values = async_h2d_tensor(
            torch.from_numpy(host_values), self.table.values.device
        )
        self.table.values.index_copy_(1, values[-1].long(), values[:-1])

    def gather(
        self, req_pool_indices: torch.Tensor, req_pool_indices_cpu: torch.Tensor
    ) -> SamplingRows:
        slots = req_pool_indices_cpu.numpy()
        if slots.size == 0:
            return SamplingRows.empty(self.table.values.device)
        top_ks = self.top_ks_host[slots]
        lo, hi = int(top_ks.min()), int(top_ks.max())
        # Each row of the [rows, bs] result is a contiguous [bs] tensor.
        values = self.table.values.index_select(1, req_pool_indices)
        floats = values.view(torch.float32)
        seeds = None
        seeded_row_indices = None
        unseeded_row_indices = None
        unseeded_row_indices_i64 = None
        facts = SamplingFacts.from_top_ks(
            lo,
            hi,
            need_top_p=bool(self.uses_top_p_host[slots].any()),
            need_min_p=bool(self.uses_min_p_host[slots].any()),
        )
        deterministic = _deterministic()
        seeded_mask = (
            None if deterministic else _seeded_mask(self.has_seed_host[slots], top_ks)
        )
        if deterministic or seeded_mask is not None:
            seeds = _join_seed_halves(
                values[self.table.SEED_LO], values[self.table.SEED_HI]
            )
            if (
                seeded_mask is not None
                and not facts.any_greedy
                and not facts.need_min_p
                and (facts.need_top_k or facts.need_top_p)
                and _can_pack_mixed_seeded(self.table.values.device)
            ):
                n_s = int(seeded_mask.sum())
                # Split only when seeded rows are a minority (<= half the batch):
                # copying nearly-full probs (e.g. S=127/128) inflates peak VRAM
                # while saving almost no PyTorch full-sort latency.
                if 0 < n_s and n_s * 2 <= slots.size:
                    s_np = np.flatnonzero(seeded_mask).astype(np.int32)
                    u_np = np.flatnonzero(~seeded_mask).astype(np.int32)
                    packed = async_h2d_tensor(
                        torch.from_numpy(np.concatenate((s_np, u_np))),
                        self.table.values.device,
                    )
                    packed_i64 = packed.long()
                    seeded_row_indices = packed_i64[:n_s]
                    unseeded_row_indices = packed[n_s:]
                    unseeded_row_indices_i64 = packed_i64[n_s:]
        return SamplingRows(
            temperatures=floats[self.table.TEMPERATURE].view(-1, 1),
            top_ps=floats[self.table.TOP_P],
            top_ks=values[self.table.TOP_K],
            min_ps=floats[self.table.MIN_P],
            facts=facts,
            sampling_seeds=seeds,
            penalties=PenaltyRows.build(
                self.penalty_state_pool,
                values[self.table.PENALTY_INDEX],
                self.penalty_indices_host[slots],
            ),
            watermark=build_watermark_rows(
                values[self.table.WATERMARK :], self.watermark_candidates_host[slots]
            ),
            logit_bias=self.logit_bias_store.gather(
                slots,
                values[self.table.LOGIT_BIAS_OFFSET],
                values[self.table.LOGIT_BIAS_COUNT],
            ),
            seeded_row_indices=seeded_row_indices,
            unseeded_row_indices=unseeded_row_indices,
            unseeded_row_indices_i64=unseeded_row_indices_i64,
        )


def _join_seed_halves(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return torch.stack((lo, hi), dim=1).view(torch.int64).view(-1)


def _deterministic() -> bool:
    return get_exec().deterministic.enable_deterministic_inference


def _seed(req: Req, deterministic: bool) -> int:
    seed = req.sampling_params.sampling_seed
    if seed is None:
        # A deterministic run defaults to 42; otherwise the row stays random. A
        # request built outside the receiver has no filler seed.
        seed = 42 if deterministic else (req.filler_seed or 0)
    return seed


def _can_pack_mixed_seeded(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and is_cuda()
        and not is_hip()
        and get_exec().kernel.sampling_backend == "flashinfer"
        and get_parallel().tp_size == 1
    )


def _seeded_mask(has_seed: np.ndarray, top_ks: np.ndarray) -> Optional[np.ndarray]:
    """Boolean mask of rows that sample with their request's own seed, or None
    when no row does (deterministic mode handles seeding separately).

    Returns None under speculative decoding, whose draft graphs have seed
    buffers only in deterministic mode. A greedy row never draws, so its seed
    does not count.
    """
    mask = has_seed & (top_ks > 1)
    if not mask.any():
        return None
    if get_spec().speculative_algorithm is not None:
        print_warning_once(
            "sampling_seed is ignored with speculative decoding unless "
            "--enable-deterministic-inference is set."
        )
        return None
    return mask
