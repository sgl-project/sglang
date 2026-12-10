"""Page-table helpers shared by the Ascend attention backends.

Both the base Ascend backend (``block_tables``) and the DSA backend
(``real_page_table``) build the same object out of ``req_to_token``: entry
``(row, c)`` is the slot of the token at position ``c * page_size`` divided by
``page_size``. Keeping one implementation here means the two call sites cannot
drift apart in shape, rounding, or dtype.

Every helper returns exactly what the arithmetic it replaces returns. The
fast path only avoids work:

* the page-leading token is sampled inside the index, so no
  ``[batch, num_tokens]`` intermediate is materialised;
* a power-of-two page size shifts instead of dividing (slot ids are
  non-negative, so ``x >> k == x // 2**k`` exactly);
* a power-of-two kpool ratio masks instead of taking a remainder;
* columns already written are skipped while nothing that could move an
  existing token's slot happened -- see `write_page_table`.
"""

from __future__ import annotations

import dataclasses

import torch
from sglang.srt.environ import envs


def is_pow2(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def page_table_fastpath() -> bool:
    """Whether the Ascend page-table rewrite uses the cheaper formulation."""
    return envs.SGLANG_NPU_PAGE_TABLE_FASTPATH.get()


def page_ids_from_token_table(
    token_table: torch.Tensor,
    rows: torch.Tensor,
    num_tokens: int,
    page_size: int,
    start_col: int = 0,
) -> torch.Tensor:
    """Page ids ``[len(rows), cols - start_col]`` for `rows`, from `start_col`.

    Equivalent to ``token_table[rows, :num_tokens][:, ::page_size] //
    page_size`` narrowed to columns ``[start_col:]``, but the sampling happens
    inside the index. A caller that wants at least one column passes
    ``max(1, num_tokens)`` itself, so an empty table stays empty here.
    """
    ids = token_table[rows, start_col * page_size : int(num_tokens) : page_size]
    if is_pow2(page_size):
        return ids >> (page_size.bit_length() - 1)
    return ids // page_size


def div_pow2(value: torch.Tensor, divisor: int) -> torch.Tensor:
    """``value // divisor`` for a power-of-two `divisor` and non-negative ints."""
    return value >> (divisor.bit_length() - 1)


def mod_pow2(value: torch.Tensor, divisor: int) -> torch.Tensor:
    """``value % divisor`` for a power-of-two `divisor` and non-negative ints."""
    return value & (divisor - 1)


def query_lens_all_ones(mode, num_padding: int, actual_forward_mode=None) -> bool:
    """Whether ``_query_lens_device`` gives every row exactly one query token.

    Padding and idle steps zero a suffix, which turns the query-lens cumsum into
    a plateau; verify, draft-extend, and extend use a per-row length other than
    one. Only the remaining plain decode has the constant ``[1..batch]`` ramp.
    """
    if mode.is_target_verify() or mode.is_draft_extend_v2() or mode.is_extend():
        return False
    if num_padding:
        return False
    return not (actual_forward_mode or mode).is_idle()


def host_rows(candidate) -> torch.Tensor | None:
    """`candidate` when it is a CPU tensor of row ids, else None.

    A device tensor would need a sync to compare against, so it counts as
    unknown and the caller rewrites the table.
    """
    if candidate is None:
        return None
    device = getattr(candidate, "device", None)
    if device is None or device.type != "cpu":
        return None
    return candidate


@dataclasses.dataclass
class PageTableCursor:
    """What a bucket's page table already holds, and under which epoch.

    `rows` is the batch's request rows in write order, so a reordered batch is
    not mistaken for the previous one. `epoch` is the pool's slot-write counter.
    """

    columns: int = 0
    epoch: int | None = None
    rows: tuple[int, ...] | None = None


def page_table_is_incremental(
    *,
    fastpath: bool,
    speculative_chain: bool,
    mode,
    num_padding: int,
    actual_forward_mode,
    rows_host: torch.Tensor | None,
    cursor: PageTableCursor,
    epoch: int | None,
    columns: int,
    batch: int,
    reuse_from: int | None,
) -> bool:
    """Whether the columns before ``reuse_from`` still describe `rows`.

    Every input is a host value or a host-shaped flag: a device comparison would
    sync the stream, which costs more than the columns it would save. Anything
    unknown or unexpected answers False, which rewrites the whole table.
    """
    if not fastpath or reuse_from is None:
        return False
    if num_padding:
        return False
    if (actual_forward_mode or mode).is_idle():
        return False
    # `is_extend()` also reports Target Verify, so test that mode first.
    if mode.is_target_verify():
        # A verify writes the draft run, so it may only reuse columns when that
        # run is the contiguous one the window rule covers.
        if not speculative_chain:
            return False
    elif not mode.is_decode():
        return False
    if rows_host is None or epoch is None:
        return False
    if cursor.rows is None or cursor.epoch is None:
        return False
    if int(rows_host.numel()) < batch:
        return False
    if tuple(rows_host[:batch].tolist()) != cursor.rows:
        return False
    if epoch != cursor.epoch:
        return False
    return 0 <= cursor.columns <= columns


def reuse_from_column(
    *,
    speculative_chain: bool,
    seq_lens_cpu: torch.Tensor | None,
    batch: int,
    page_size: int,
    written: int,
) -> int | None:
    """First page column this step must rewrite, or None when unknown.

    Without speculative decoding a step only appends new columns, so every
    column already written still holds and the answer is `written`. A chain
    draft rewrites the run it placed at [seq_len, seq_len + num_draft_tokens),
    which can touch any column from the smallest row's seq_len on; using the
    batch minimum keeps the other rows' columns out of the window.
    """
    if not speculative_chain:
        return written
    rows = host_rows(seq_lens_cpu)
    if rows is None or int(rows.numel()) < batch:
        return None
    return min(written, int(rows[:batch].min()) // page_size)


def write_page_table(
    dst: torch.Tensor,
    token_table: torch.Tensor,
    rows: torch.Tensor,
    num_tokens: int,
    columns: int,
    page_size: int,
    cursor: PageTableCursor,
    epoch: int | None,
    incremental: bool,
    rows_key: tuple[int, ...] | None = None,
    clear_tail: bool = False,
    reuse_from: int | None = None,
) -> None:
    """Write this step's page ids for `rows` into ``dst`` in place.

    `columns` is the width the caller wants (it already sizes the destination
    slice), and `num_tokens` only feeds the sampling. A full write fills
    ``dst[:batch, :columns]`` -- and clears the tail when `clear_tail` -- while
    an incremental one rewrites only ``[cursor.columns:columns]`` because the
    caller proved the earlier columns still hold (see
    `page_table_is_incremental`). Both leave `dst` holding the same page ids.
    """
    batch = int(rows.numel())
    start = 0
    if incremental:
        start = cursor.columns if reuse_from is None else reuse_from
    if start < columns:
        dst[:batch, start:columns].copy_(
            page_ids_from_token_table(token_table, rows, num_tokens, page_size, start)
        )
    if clear_tail and start == 0 and columns < dst.shape[1]:
        dst[:batch, columns:].fill_(0)
    cursor.columns = columns
    cursor.epoch = epoch
    # None means the caller could not describe the rows on the host, so the next
    # step cannot prove they are the same rows and rewrites everything.
    cursor.rows = rows_key
