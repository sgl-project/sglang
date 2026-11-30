"""Token-sharded DSA sparse-MLA prefill on CUDA (DCP with sharded index-K).

Today, in a DCP prefill extend (Kimi-K3.1), every attention-TP rank gathers the
step's FP8 MLA latent and index-K, scores one contiguous block of the query
rows in the indexer, all-gathers the full top-k back to every rank, and then
runs the sparse MLA for EVERY row with its own 1/tp of the heads. The latent is
shared by all heads, so the group streams each row's selected KV tp times.

With ``SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL=1`` a qualifying extend instead:

1. keeps each rank's indexer rows local (no top-k all-gather);
2. all-to-alls the absorbed FP8 query from [T rows, h heads] to
   [this rank's rows, tp * h heads];
3. runs Prims-TS once over those rows with every head;
4. all-to-alls the BF16 output back to [T rows, h heads].

q_b / absorb, W_UV, o_proj, the KV / index-K gathers and the indexer kernels
are unchanged. The plan is built once per batch in the backend's
``init_forward_metadata`` from CPU metadata only, so every rank of the group
takes the same branch; the indexer and attention both read it from the
attention metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Row weights for the token split. The indexer (logits + top-k) costs ~one unit
# per key it scores; the 96-head Prims-TS row costs ~_MLA_ROW_KEYS + its kept
# keys (min(kv, topk)) in its own units, which are ~_MLA_KEY_WEIGHT indexer
# units (GB300: 96-head Prims-TS ~7e-11 s / row-key + ~1.2e-7 s / row; indexer
# ~6e-12 s / row-key at 200k context).
_MLA_ROW_KEYS = 1700
_MLA_KEY_WEIGHT = 12
# Prims-TS packed plans are kept per power-of-two capacity; token-shard rows use
# packed plans from this capacity up, so a handful of plans cover every batch.
MIN_PACKED_CAPACITY = 1024
# One rank never takes more rows than this (larger capacities would plan
# workspaces 8x the head-sharded ones). A balanced split that would exceed it
# is re-split under the cap (capped_token_shard_bounds); only a batch of more
# than tp x MAX_ROWS_PER_RANK rows falls back.
MAX_ROWS_PER_RANK = 8192

ACTIVE_TAG = "DSA token-shard prefill active"
INACTIVE_TAG = "DSA token-shard prefill inactive"


def token_shard_requested() -> bool:
    return envs.SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL.get()


def _row_cum_weights(
    seq_lens: Sequence[int], extend_lens: Sequence[int], topk: int
) -> torch.Tensor:
    """Inclusive prefix sums of the per-row split weights over the extend rows:
    the indexer's per-row key count plus the 96-head sparse MLA's per-row cost."""
    seq = torch.as_tensor(list(seq_lens), dtype=torch.int64)
    ext = torch.as_tensor(list(extend_lens), dtype=torch.int64)
    total = int(ext.sum())
    row_req_start = torch.repeat_interleave(torch.cumsum(ext, 0) - ext, ext)
    row_pos = torch.arange(total, dtype=torch.int64) - row_req_start
    # keys row i attends: its cached prefix + its causal position + itself
    row_kv = torch.repeat_interleave(seq - ext, ext) + row_pos + 1
    weight = row_kv + _MLA_KEY_WEIGHT * (_MLA_ROW_KEYS + row_kv.clamp(max=topk))
    return torch.cumsum(weight, 0)


def token_shard_bounds(
    seq_lens: Sequence[int],
    extend_lens: Sequence[int],
    tp: int,
    topk: int,
) -> List[int]:
    """Contiguous row bounds 0 = b_0 < ... < b_tp = T over the extend rows,
    balanced by the indexer's per-row key count plus the 96-head sparse MLA's
    per-row cost. Host-only math; identical on every rank. Requires T >= tp."""
    cum = _row_cum_weights(seq_lens, extend_lens, topk)
    total = int(cum.numel())
    assert total >= tp, (total, tp)
    targets = cum[-1] * torch.arange(1, tp, dtype=torch.int64) // tp
    cuts = torch.searchsorted(cum, targets, right=True).tolist()
    bounds = [0]
    for r, cut in enumerate(cuts, start=1):
        bounds.append(min(max(cut, bounds[-1] + 1), total - (tp - r)))
    bounds.append(total)
    return bounds


# Separate row splits for the indexer and the 96-head MLA phases,
# which run between sync points (index-K gather -> indexer -> KV gather /
# query all-to-all -> MLA -> output all-to-all): a mixed batch otherwise waits
# for the rank with the most indexer keys and then for the one with the most
# MLA rows. Indexer cost ~ keys scored per row (+ a small per-row term);
# 96-head MLA cost ~ _MLA_ROW_KEYS + kept keys per row.
_IDX_ROW_KEYS = 1024
# Top-k row move (8 KB a row) in indexer key units: ~8 KB / 600 GB/s vs ~6e-12 s
# per indexer key.
_TOPK_MOVE_ROW_KEYS = 2200
# Take the split only when it is predicted to beat the shared split by this much.
_SPLIT_MIN_GAIN = 0.01


def _row_kv(seq_lens: Sequence[int], extend_lens: Sequence[int]) -> torch.Tensor:
    seq = torch.as_tensor(list(seq_lens), dtype=torch.int64)
    ext = torch.as_tensor(list(extend_lens), dtype=torch.int64)
    total = int(ext.sum())
    row_req_start = torch.repeat_interleave(torch.cumsum(ext, 0) - ext, ext)
    row_pos = torch.arange(total, dtype=torch.int64) - row_req_start
    return torch.repeat_interleave(seq - ext, ext) + row_pos + 1


def _balanced_bounds(weight: torch.Tensor, tp: int) -> List[int]:
    total = weight.shape[0]
    assert total >= tp, (total, tp)
    cum = torch.cumsum(weight, 0)
    targets = cum[-1] * torch.arange(1, tp, dtype=torch.int64) // tp
    cuts = torch.searchsorted(cum, targets, right=True).tolist()
    bounds = [0]
    for r, cut in enumerate(cuts, start=1):
        bounds.append(min(max(cut, bounds[-1] + 1), total - (tp - r)))
    bounds.append(total)
    return bounds


def indexer_row_weight(row_kv: torch.Tensor) -> torch.Tensor:
    return row_kv + _IDX_ROW_KEYS


def mla_row_weight(row_kv: torch.Tensor, topk: int) -> torch.Tensor:
    return _MLA_ROW_KEYS + row_kv.clamp(max=topk)


def phase_costs(
    bounds: Sequence[int], weight: torch.Tensor
) -> List[int]:
    cum = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(weight, 0)])
    return [int(cum[b] - cum[a]) for a, b in zip(bounds[:-1], bounds[1:])]


def split_plan_bounds(
    seq_lens: Sequence[int],
    extend_lens: Sequence[int],
    tp: int,
    topk: int,
) -> Tuple[List[int], List[int], dict]:
    """(indexer bounds, MLA bounds, info). The indexer split balances key
    counts, the MLA split the 96-head row cost; both fall back to the shared
    (combined-weight) split when the predicted gain of splitting, net of the
    top-k row move, is under _SPLIT_MIN_GAIN. Host-only; identical on every
    rank."""
    row_kv = _row_kv(seq_lens, extend_lens)
    w_idx = indexer_row_weight(row_kv)
    w_mla = mla_row_weight(row_kv, topk)
    shared = token_shard_bounds(seq_lens, extend_lens, tp, topk)
    b_idx = _balanced_bounds(w_idx, tp)
    b_mla = _balanced_bounds(w_mla, tp)

    def predicted(bi, bm):
        moved = 0
        if bi != bm:
            for r in range(tp):
                lo = max(bi[r], bm[r])
                hi = min(bi[r + 1], bm[r + 1])
                moved = max(moved, (bi[r + 1] - bi[r]) - max(0, hi - lo))
        return (
            max(phase_costs(bi, w_idx))
            + _MLA_KEY_WEIGHT * max(phase_costs(bm, w_mla))
            + _TOPK_MOVE_ROW_KEYS * moved
        )

    t_shared = predicted(shared, shared)
    t_split = predicted(b_idx, b_mla)
    use_split = t_split < (1.0 - _SPLIT_MIN_GAIN) * t_shared
    info = {"predicted_shared": t_shared, "predicted_split": t_split, "split": use_split}
    if use_split:
        return b_idx, b_mla, info
    return shared, shared, info


def capped_token_shard_bounds(
    seq_lens: Sequence[int],
    extend_lens: Sequence[int],
    tp: int,
    topk: int,
    max_rows: int,
) -> Optional[List[int]]:
    """Row bounds like token_shard_bounds, but no rank takes more than
    ``max_rows`` rows; None when the rows cannot fit (T > tp * max_rows).

    The cost-balanced split gives a rank far more rows than the mean when cheap
    rows (a fresh prompt's early causal rows) share a batch with expensive ones
    (turns on a long cached prefix); with a 32k chunk such a batch easily puts
    > MAX_ROWS_PER_RANK rows on one rank. Rather than dropping the batch to the
    head-sharded route, split greedily: rank r takes an equal share of the
    weight the earlier ranks left, within [1, max_rows] rows and leaving the
    later ranks a feasible remainder. A balanced split that already respects
    the cap is returned unchanged. Host-only math; identical on every rank."""
    bounds = token_shard_bounds(seq_lens, extend_lens, tp, topk)
    total = bounds[-1]
    if max(hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])) <= max_rows:
        return bounds
    if total > tp * max_rows:
        return None
    cum = _row_cum_weights(seq_lens, extend_lens, topk)
    weight_total = int(cum[-1])
    out = [0]
    for r in range(1, tp):
        lo = out[-1]
        done = int(cum[lo - 1]) if lo > 0 else 0
        target = done + (weight_total - done) // (tp - r + 1)
        cut = int(
            torch.searchsorted(
                cum, torch.tensor([target], dtype=torch.int64), right=True
            )[0]
        )
        cut = max(cut, lo + 1, total - (tp - r) * max_rows)
        cut = min(cut, lo + max_rows, total - (tp - r))
        out.append(cut)
    out.append(total)
    return out


@dataclass
class TokenShardPlan:
    """One extend batch's token split over the attention-TP group."""

    group: Any  # attention-TP GroupCoordinator
    tp: int
    rank: int
    num_rows: int
    # MLA (attention) row split; the indexer split is ``idx_bounds`` when it
    # differs (stage 2), else the same.
    bounds: List[int]
    idx_bounds: Optional[List[int]] = None
    # Symmetric-memory exchanges / gathers for this batch.
    stage2: bool = False
    # The full top-k tensor the indexer returned and this rank's rows of it,
    # computed but never all-gathered. Layers that reuse a top-k reuse both.
    pending_topk: Optional[torch.Tensor] = field(default=None, repr=False)
    pending_local: Optional[torch.Tensor] = field(default=None, repr=False)
    pending_layer: Optional[int] = None

    @property
    def row_lo(self) -> int:
        return self.bounds[self.rank]

    @property
    def row_hi(self) -> int:
        return self.bounds[self.rank + 1]

    @property
    def local_rows(self) -> int:
        return self.row_hi - self.row_lo

    @property
    def rows_per_rank(self) -> List[int]:
        return [hi - lo for lo, hi in zip(self.bounds[:-1], self.bounds[1:])]

    @property
    def split(self) -> bool:
        return self.idx_bounds is not None and self.idx_bounds != self.bounds

    @property
    def indexer_bounds(self) -> List[int]:
        return self.idx_bounds if self.idx_bounds is not None else self.bounds

    @property
    def idx_row_lo(self) -> int:
        return self.indexer_bounds[self.rank]

    @property
    def idx_row_hi(self) -> int:
        return self.indexer_bounds[self.rank + 1]

    @property
    def idx_local_rows(self) -> int:
        return self.idx_row_hi - self.idx_row_lo

    @property
    def idx_rows_per_rank(self) -> List[int]:
        b = self.indexer_bounds
        return [hi - lo for lo, hi in zip(b[:-1], b[1:])]

    def stash(
        self, topk_full: torch.Tensor, local: torch.Tensor, layer_id: int = -1
    ) -> None:
        """``local``: this rank's indexer-split rows of the top-k."""
        assert local.shape[0] == self.idx_local_rows, (local.shape, self.idx_local_rows)
        self.pending_topk = topk_full
        self.pending_local = local
        self.pending_layer = layer_id

    def take(self, topk_indices: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """This rank's top-k rows if ``topk_indices`` is the indexer output whose
        all-gather was skipped, else None (the full top-k is present)."""
        if topk_indices is None or self.pending_topk is None:
            return None
        if topk_indices is not self.pending_topk and (
            topk_indices.data_ptr() != self.pending_topk.data_ptr()
            or topk_indices.shape != self.pending_topk.shape
        ):
            return None
        return self.pending_local

    def check_not_lost(self, layer_id: int) -> None:
        """Raise if this layer's indexer kept its top-k local but attention was
        handed a different tensor: the full top-k was never gathered, so the
        head-sharded route would attend over unfilled rows."""
        if self.pending_topk is not None and self.pending_layer == layer_id:
            raise RuntimeError(
                f"DSA token-shard: layer {layer_id}'s local top-k hand-off was "
                "lost between the indexer and attention"
            )

    def restore_full_topk(self, topk_full: torch.Tensor, local: torch.Tensor) -> None:
        """Fallback: the all-gather the indexer skipped (rank order == row order)."""
        self.group.all_gatherv(
            local, sizes=self.idx_rows_per_rank, output=topk_full[: self.num_rows]
        )
        self.pending_topk = None
        self.pending_local = None
        self.pending_layer = None


_stats = {"batches": 0, "layers": 0, "fallback_layers": 0, "capped_batches": 0}
CAPPED_TAG = "DSA token-shard bounds capped"
# log the first capped splits, then every _CAPPED_LOG_EVERY-th one with the count
_CAPPED_LOG_FIRST = 16
_CAPPED_LOG_EVERY = 64
_logged_layers: set = set()
_logged_reasons: set = set()
_SUMMARY_EVERY = 2000


def note_inactive(reason: str) -> None:
    if reason not in _logged_reasons:
        _logged_reasons.add(reason)
        logger.info("%s: %s", INACTIVE_TAG, reason)


def note_layer(layer_id: int, plan: TokenShardPlan, heads: int, capacity: int) -> None:
    _stats["layers"] += 1
    if layer_id not in _logged_layers:
        _logged_layers.add(layer_id)
        logger.info(
            "%s: layer=%d tp_rank=%d/%d rows=[%d,%d) T=%d heads=%d plan_capacity=%d "
            "rows_per_rank=%s (no top-k all-gather)%s",
            ACTIVE_TAG,
            layer_id,
            plan.rank,
            plan.tp,
            plan.row_lo,
            plan.row_hi,
            plan.num_rows,
            heads,
            capacity,
            plan.rows_per_rank,
            (
                f" stage2=1 split={int(plan.split)} idx_rows_per_rank="
                f"{plan.idx_rows_per_rank}"
                if plan.stage2
                else ""
            ),
        )


PREPLAN_TAG = "DSA token-shard pre-planned"


def preplan_capacities() -> List[int]:
    """Every packed Prims-TS capacity a token-shard rank can use:
    MIN_PACKED_CAPACITY doubling up to MAX_ROWS_PER_RANK."""
    out, cap = [], MIN_PACKED_CAPACITY
    while cap <= MAX_ROWS_PER_RANK:
        out.append(cap)
        cap *= 2
    return out


def preplan_requested() -> bool:
    return envs.SGLANG_OPT_DSA_TOKEN_SHARD_PREPLAN.get()


def note_preplan(
    tp_rank: int, new: Sequence[int], heads: int, width: int, seconds: float
) -> None:
    logger.info(
        "%s: tp_rank=%d capacities=%s new=%s heads=%d width=%d in %.1f s",
        PREPLAN_TAG,
        tp_rank,
        preplan_capacities(),
        list(new),
        heads,
        width,
        seconds,
    )


def note_layer_fallback(layer_id: int, reason: str) -> None:
    _stats["fallback_layers"] += 1
    note_inactive(f"layer {layer_id} fell back: {reason}")


def note_batch(plan: TokenShardPlan) -> None:
    _stats["batches"] += 1
    if _stats["batches"] % _SUMMARY_EVERY == 0:
        logger.info(
            "DSA token-shard prefill stats: batches=%d layers=%d "
            "fallback_layers=%d capped_batches=%d",
            _stats["batches"],
            _stats["layers"],
            _stats["fallback_layers"],
            _stats["capped_batches"],
        )


def note_capped(num_rows: int, balanced_max: int, rows: Sequence[int]) -> None:
    _stats["capped_batches"] += 1
    n = _stats["capped_batches"]
    if n <= _CAPPED_LOG_FIRST or n % _CAPPED_LOG_EVERY == 0:
        logger.info(
            "%s: n=%d T=%d balanced_max_rows=%d -> rows_per_rank=%s (cap %d)",
            CAPPED_TAG,
            n,
            num_rows,
            balanced_max,
            list(rows),
            MAX_ROWS_PER_RANK,
        )


def build_token_shard_plan(
    *,
    seq_lens_cpu: Sequence[int],
    extend_lens_cpu: Sequence[int],
    num_rows: int,
    topk: int,
) -> Optional[TokenShardPlan]:
    """The plan for one eligible extend batch, or None (logged once per reason).
    The caller has already checked the backend-side prerequisites."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.attn_tp_group
    tp = group.world_size
    if tp <= 1:
        note_inactive("attention TP size is 1")
        return None
    comm = group.get_available_pynccl_comm()
    if comm is None:
        note_inactive("the attention-TP group has no PyNccl communicator")
        return None
    min_rows = max(tp, envs.SGLANG_OPT_DSA_TOKEN_SHARD_MIN_ROWS.get())
    if num_rows < min_rows:
        return None
    if (
        len(extend_lens_cpu) != len(seq_lens_cpu)
        or sum(extend_lens_cpu) != num_rows
        or min(extend_lens_cpu) < 0
    ):
        note_inactive("extend lengths do not cover the query rows")
        return None
    stage2 = stage2_enabled()
    idx_bounds = None
    if stage2 and envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_SPLIT.get():
        idx_bounds, bounds, split_info = split_plan_bounds(
            seq_lens_cpu, extend_lens_cpu, tp, topk
        )
        _note_split(split_info)
    else:
        bounds = token_shard_bounds(seq_lens_cpu, extend_lens_cpu, tp, topk)
    rows = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
    if max(rows) > MAX_ROWS_PER_RANK:
        # Only the MLA (Prims-TS) rows are capacity-capped. Under stage 2 the
        # indexer keeps its own split (no row cap) and, when it now differs,
        # move_topk_to_mla_rows hands its top-k rows to the capped MLA owners.
        capped = capped_token_shard_bounds(
            seq_lens_cpu, extend_lens_cpu, tp, topk, MAX_ROWS_PER_RANK
        )
        if capped is None:
            note_inactive(
                f"{num_rows} rows exceed {tp} ranks x {MAX_ROWS_PER_RANK} rows"
            )
            return None
        bounds = capped
        note_capped(
            num_rows, max(rows), [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        )
    plan = TokenShardPlan(
        group=group,
        tp=tp,
        rank=group.rank_in_group,
        num_rows=num_rows,
        bounds=bounds,
        idx_bounds=idx_bounds,
        stage2=stage2,
    )
    note_batch(plan)
    return plan


def _all_to_all_rows(
    group: Any,
    out: torch.Tensor,
    inp: torch.Tensor,
    send_rows: Sequence[int],
    recv_rows: Sequence[int],
) -> None:
    """Uneven all-to-all over the leading dim of two contiguous 2-D byte tensors:
    rows [sum(send_rows[:p]), +send_rows[p]) of ``inp`` go to peer p, and peer
    p's rows land at [sum(recv_rows[:p]), +recv_rows[p]) of ``out``."""
    comm = group.get_available_pynccl_comm()
    with comm.change_state(enable=True):
        comm.group_start()
        s_off = r_off = 0
        for peer in range(group.world_size):
            sc, rc = send_rows[peer], recv_rows[peer]
            if sc:
                comm.send(inp[s_off : s_off + sc], peer)
            if rc:
                comm.recv(out[r_off : r_off + rc], peer)
            s_off += sc
            r_off += rc
        comm.group_end()


def _bytes2d(t: torch.Tensor) -> torch.Tensor:
    assert t.is_contiguous()
    return t.view(t.shape[0], -1).view(torch.uint8)


_stage2_state = {"checked": False, "ok": False}
_split_stats = {"batches": 0, "split": 0}


def stage2_enabled() -> bool:
    """SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2 on a CUDA SM100 attention-TP group of 2-8
    ranks (power of two) whose symmetric memory the Triton exchanges can
    use; decided once per process from rank-uniform facts."""
    if not envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2.get():
        return False
    if _stage2_state["checked"]:
        return _stage2_state["ok"]
    _stage2_state["checked"] = True
    from sglang.srt.layers.attention.dsa import dsa_token_shard_symm as symm
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.attn_tp_group
    tp = group.world_size
    reason = None
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        reason = "needs SM100"
    elif tp not in (2, 4, 8):
        reason = f"attention TP {tp} not in (2, 4, 8)"
    elif (
        getattr(parallel, "attn_dcp_size", None) != tp
        or getattr(parallel, "attn_dcp_rank", None) != group.rank_in_group
    ):
        # the gathers address DCP shards by attention-TP rank
        reason = "DCP ranks are not the attention-TP ranks"
    else:
        # find_spec binds no local name (a function-level `import torch.x` would
        # make `torch` local to this function and break the checks above)
        import importlib.util

        if importlib.util.find_spec("torch.distributed._symmetric_memory") is None:
            reason = "no torch symmetric memory"
    # every rank takes stage 2 or none does
    flag = torch.tensor([0 if reason is not None else 1], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if reason is None and int(flag.item()) == 0:
        reason = "another attention-TP rank cannot run it"
    if reason is not None:
        symm.note_inactive(reason)
        return False
    _stage2_state["ok"] = True
    logger.info(
        "%s: enabled (tp=%d, split=%d, gather=%d, a2a=%d)",
        symm.ACTIVE_TAG,
        tp,
        int(envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_SPLIT.get()),
        int(envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_GATHER.get()),
        int(envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_A2A.get()),
    )
    return True


def _note_split(info: dict) -> None:
    _split_stats["batches"] += 1
    _split_stats["split"] += int(info["split"])
    if _split_stats["batches"] % _SUMMARY_EVERY == 0:
        logger.info(
            "DSA token-shard stage2 split stats: batches=%d split=%d",
            _split_stats["batches"],
            _split_stats["split"],
        )


def heads_to_tokens(plan: TokenShardPlan, q: torch.Tensor, layer_id=None) -> torch.Tensor:
    """[T, h, D] (this rank's heads, every row) -> [local rows, tp*h, D]
    (every head, this rank's rows). Head s*h + j is rank s's head j, i.e. the
    global head order of a ColumnParallelLinear."""
    num_rows, h, d = q.shape
    assert num_rows == plan.num_rows, (num_rows, plan.num_rows)
    q = q.contiguous()
    if plan.stage2 and envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_A2A.get():
        from sglang.srt.layers.attention.dsa import dsa_token_shard_symm as symm

        out = symm.heads_to_tokens(plan.group, plan.bounds, q, layer_id)
        if out is not None:
            return out
    rows = plan.local_rows
    recv = torch.empty((plan.tp * rows, h, d), dtype=q.dtype, device=q.device)
    _all_to_all_rows(
        plan.group, _bytes2d(recv), _bytes2d(q), plan.rows_per_rank, [rows] * plan.tp
    )
    return recv.view(plan.tp, rows, h, d).transpose(0, 1).reshape(rows, plan.tp * h, d)


def tokens_to_heads(plan: TokenShardPlan, out: torch.Tensor, layer_id=None) -> torch.Tensor:
    """Inverse of ``heads_to_tokens`` for the attention output:
    [local rows, tp*h, Dv] -> [T, h, Dv]."""
    rows, heads, dv = out.shape
    assert rows == plan.local_rows and heads % plan.tp == 0, (out.shape, plan)
    if plan.stage2 and envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_A2A.get():
        from sglang.srt.layers.attention.dsa import dsa_token_shard_symm as symm

        res = symm.tokens_to_heads(plan.group, plan.bounds, out.contiguous(), layer_id)
        if res is not None:
            return res
    h = heads // plan.tp
    send = out.view(rows, plan.tp, h, dv).transpose(0, 1).contiguous()
    recv = torch.empty((plan.num_rows, h, dv), dtype=out.dtype, device=out.device)
    _all_to_all_rows(
        plan.group,
        _bytes2d(recv),
        _bytes2d(send.view(plan.tp * rows, h, dv)),
        [rows] * plan.tp,
        plan.rows_per_rank,
    )
    return recv


def move_topk_to_mla_rows(
    plan: TokenShardPlan, local_topk: torch.Tensor, q_row_bytes: int, layer_id=None
) -> torch.Tensor:
    """This rank's indexer-split top-k rows -> its MLA-split rows (stage 2 with
    differing splits); the symmetric move, else an all-gather and a slice."""
    if not plan.split:
        return local_topk
    from sglang.srt.layers.attention.dsa import dsa_token_shard_symm as symm

    local_topk = local_topk.contiguous()
    if envs.SGLANG_OPT_DSA_TOKEN_SHARD_STAGE2_A2A.get():
        q_region = max(plan.rows_per_rank) * plan.tp * q_row_bytes
        moved = symm.move_topk(
            plan.group,
            plan.indexer_bounds,
            plan.bounds,
            local_topk,
            q_region,
            layer_id,
        )
        if moved is not None:
            return moved
    full = local_topk.new_empty((plan.num_rows, local_topk.shape[1]))
    plan.group.all_gatherv(local_topk, sizes=plan.idx_rows_per_rank, output=full)
    return full[plan.row_lo : plan.row_hi]
