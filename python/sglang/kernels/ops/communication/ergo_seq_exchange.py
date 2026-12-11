"""Sequence-parallel reduce-scatter and all-gather of [T, hidden] bf16 token
rows over the copy (SDMA) engines, with issue and wait split so another
micro-batch's work runs while the bytes move.

Rows are split in rank order: rank r owns rows [r * q, (r + 1) * q), q = T / 4
(T padded to a multiple of 4 by the caller, as _SeqShard does).

- reduce-scatter: every rank pushes each peer's q-row block of its partial into
  that peer's receive slot; `wait` sums the four blocks of this rank's rows in rank
  order in fp32 and rounds once to bf16 (the stock collective rounds per step), in
  one kernel on the waiting stream, or returns the blocks for a consumer that sums
  them that way in its own kernel.
- all-gather: the producer writes this rank's q rows into its own block of the
  next gather slot (`gather_rows`), every rank pushes that block into each peer's
  slot at the same place, and `wait` returns the slot as the full [T, H].

Each exchange has one flag word on every rank: each peer's arrival sets that peer's
byte, this rank's own departure (its copies have left the source) its own byte, and
`wait` waits for the whole word once.

Each kind keeps a ring of NUM_SLOTS slots and its own epoch; every rank issues
the same exchanges in the same order, so the n-th exchange of a kind has the same
slot and flag on all ranks. A slot is rewritten NUM_SLOTS exchanges later, by which
point its reader has consumed it: with two micro-batches a rank issues epoch e + 2
of a kind only after its stream consumed epoch e, and a peer writes epoch e + 4 into
this rank's slot only after consuming e + 2, which waited for this rank's copy of
e + 2. `wait` also waits for this rank's own copies to leave their source, so the
source may be reused once it returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.communication._copy_engines import FLAG_VALUES, PeerCopyEngines

WORLD_SIZE = 4
NUM_SLOTS = 4
_ELEM = 2  # bf16
_RS, _AG = 0, 1


_SUM_BLOCK = 4096


@triton.jit
def _rank_order_sum_kernel(b0, b1, b2, b3, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    acc = tl.load(b0 + offs, mask=mask).to(tl.float32)
    acc += tl.load(b1 + offs, mask=mask).to(tl.float32)
    acc += tl.load(b2 + offs, mask=mask).to(tl.float32)
    acc += tl.load(b3 + offs, mask=mask).to(tl.float32)
    tl.store(out + offs, acc.to(tl.bfloat16), mask=mask)


def _rank_order_sum(blocks) -> torch.Tensor:
    """(blocks[0] + .. + blocks[3]) in fp32, in that order, rounded once to bf16."""
    out = torch.empty_like(blocks[0])
    n = out.numel()
    _rank_order_sum_kernel[(triton.cdiv(n, _SUM_BLOCK),)](
        *blocks, out, n, BLOCK=_SUM_BLOCK, num_warps=8
    )
    return out


@dataclass
class Pending:
    kind: int
    slot: int
    flag: int
    rows: int  # q, this rank's rows
    source: torch.Tensor  # kept alive until the copies left it


class ErgoSeqExchange:
    """Built by every rank of the TP4 group, outside graph capture. `max_tokens` is
    the largest T (a multiple of 4) one exchange carries, of rows of `hidden` bf16."""

    def __init__(self, group, max_tokens: int, hidden: int) -> None:
        if group.world_size != WORLD_SIZE:
            raise ValueError(f"the sequence exchange runs on TP{WORLD_SIZE}")
        if max_tokens % WORLD_SIZE:
            raise ValueError("max_tokens must be a multiple of 4")
        self.max_tokens = max_tokens
        self.hidden = hidden
        q_max = max_tokens // WORLD_SIZE
        self._block_bytes = q_max * hidden * _ELEM
        self._rs_slot_bytes = (WORLD_SIZE - 1) * self._block_bytes
        self._ag_slot_bytes = max_tokens * hidden * _ELEM
        self._ag_offset = NUM_SLOTS * self._rs_slot_bytes
        total = self._ag_offset + NUM_SLOTS * self._ag_slot_bytes
        self.engines = e = PeerCopyEngines(group, total)
        self.rank = e.rank
        self._epoch = [0, 0]

    # One flag word per [kind][slot]; byte src is rank src's arrival (this rank's own: its departure).
    @staticmethod
    def _word(kind: int, slot: int) -> int:
        return kind * NUM_SLOTS + slot

    def _next(self, kind: int):
        self._epoch[kind] += 1
        n = self._epoch[kind]
        return n % NUM_SLOTS, 1 + (n - 1) % FLAG_VALUES

    def _check_rows(self, rows: torch.Tensor, tokens: int) -> int:
        if tokens % WORLD_SIZE or tokens > self.max_tokens:
            raise ValueError(
                f"{tokens} rows: need a multiple of 4 up to {self.max_tokens}"
            )
        if rows.dtype != torch.bfloat16 or rows.shape[-1] != self.hidden:
            raise ValueError(
                f"need bf16 rows of {self.hidden}, got {rows.dtype} {tuple(rows.shape)}"
            )
        return tokens // WORLD_SIZE

    def _post_flags(self, kind: int, slot: int, flag: int, sent) -> None:
        """Each peer's arrival flag after its copy, this rank's departure after all of them."""
        e, w = self.engines, self._word(kind, slot)
        for p, done in sent:
            e.post_flag(p, w, self.rank, flag, [done])
        e.post_flag(self.rank, w, self.rank, flag, [done for _, done in sent])

    def _rs_block_offset(self, slot: int, src: int, receiver: int) -> int:
        k = (
            src if src < receiver else src - 1
        )  # receiver's slots in rank order, skipping itself
        return slot * self._rs_slot_bytes + k * self._block_bytes

    def issue_reduce_scatter(self, partial: torch.Tensor) -> Pending:
        """Start summing `partial` [T, H] bf16 over the group onto each rank's rows."""
        partial = partial.contiguous()
        q = self._check_rows(partial, partial.shape[0])
        slot, flag = self._next(_RS)
        e = self.engines
        ready = e.ready()
        nbytes = q * self.hidden * _ELEM
        sent = []
        for p in e.peers():
            src = partial[p * q : (p + 1) * q].data_ptr()
            sent.append(
                (
                    p,
                    e.copy(
                        p,
                        self._rs_block_offset(slot, self.rank, p),
                        src,
                        nbytes,
                        [ready],
                    ),
                )
            )
        self._post_flags(_RS, slot, flag, sent)
        return Pending(_RS, slot, flag, q, partial)

    def wait_reduce_scatter_blocks(self, pending: Pending) -> list[torch.Tensor]:
        """The four [q, H] bf16 blocks of this rank's rows of the sum, in rank
        order; their reader is enqueued before this rank issues NUM_SLOTS // 2 more
        reduce-scatters (a peer may then refill the slot)."""
        e, q, slot, h = self.engines, pending.rows, pending.slot, self.hidden
        e.wait_flags(self._word(_RS, slot), pending.flag)
        r = self.rank
        return [
            pending.source[r * q : (r + 1) * q]
            if s == r
            else e.view(self._rs_block_offset(slot, s, r), (q, h), torch.bfloat16)
            for s in range(WORLD_SIZE)
        ]

    def wait_reduce_scatter(self, pending: Pending) -> torch.Tensor:
        """This rank's [q, H] bf16 rows of the sum."""
        return _rank_order_sum(self.wait_reduce_scatter_blocks(pending))

    def build_sum(self, rows: int) -> None:
        """Compiles the wait's sum for `rows` rows (no exchange runs)."""
        block = torch.zeros((rows, self.hidden), dtype=torch.bfloat16, device="cuda")
        _rank_order_sum([block] * WORLD_SIZE)

    def _ag_block_offset(self, slot: int, q: int) -> int:
        """This rank's q rows in a gather slot, on every rank."""
        return (
            self._ag_offset
            + slot * self._ag_slot_bytes
            + self.rank * q * self.hidden * _ELEM
        )

    def gather_rows(self, q: int) -> torch.Tensor:
        """This rank's [q, H] bf16 block of the next all-gather's slot, for the
        producer of the rows to write before `issue_all_gather`. The slot's previous
        gather was consumed: this rank's stream consumed it before issuing the
        gather NUM_SLOTS / 2 back."""
        slot = (self._epoch[_AG] + 1) % NUM_SLOTS
        return self.engines.view(
            self._ag_block_offset(slot, q), (q, self.hidden), torch.bfloat16
        )

    def issue_all_gather(self, rows: torch.Tensor) -> Pending:
        """Start gathering every rank's `rows` [q, H] bf16 into [4q, H] in rank
        order; `rows` is `gather_rows(q)`."""
        q = rows.shape[0]
        self._check_rows(rows, WORLD_SIZE * q)
        slot, flag = self._next(_AG)
        e = self.engines
        dst = self._ag_block_offset(slot, q)
        assert rows.data_ptr() == e.base + dst, "rows must be gather_rows(q)"
        ready = e.ready()
        nbytes = q * self.hidden * _ELEM
        sent = [
            (p, e.copy(p, dst, rows.data_ptr(), nbytes, [ready])) for p in e.peers()
        ]
        self._post_flags(_AG, slot, flag, sent)
        return Pending(_AG, slot, flag, q, rows)

    def wait_all_gather(self, pending: Pending) -> torch.Tensor:
        """The gathered [4q, H] bf16; its reader is enqueued before this rank
        issues NUM_SLOTS // 2 more gathers (a peer may then refill the slot)."""
        e, q, slot = self.engines, pending.rows, pending.slot
        e.wait_flags(self._word(_AG, slot), pending.flag)
        return e.view(
            self._ag_offset + slot * self._ag_slot_bytes,
            (WORLD_SIZE * q, self.hidden),
            torch.bfloat16,
        )
