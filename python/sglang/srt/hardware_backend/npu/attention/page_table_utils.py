"""Page-table helpers shared by the Ascend attention backends.

Both the base Ascend backend (``block_tables``) and the DSA backend
(``real_page_table``) build the same object out of ``req_to_token``: entry
``(row, c)`` is the slot of the token at position ``c * page_size`` divided by
``page_size``. Keeping one implementation here means the two call sites cannot
drift apart in shape, rounding, or dtype.

Every helper returns exactly what the arithmetic they replace returns, so the
callers stay bit-identical. They only avoid work:

* the page-leading token is sampled inside the index, so no
  ``[batch, num_tokens]`` intermediate is materialised;
* a power-of-two page size shifts instead of dividing (slot ids are
  non-negative, so ``x >> k == x // 2**k`` exactly);
* a power-of-two kpool ratio masks instead of taking a remainder.
"""

from __future__ import annotations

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
) -> torch.Tensor:
    """Page ids ``[len(rows), ceil(num_tokens / page_size)]`` for `rows`.

    Equivalent to ``token_table[rows, :num_tokens][:, ::page_size] //
    page_size``, but the sampling happens inside the index. A caller that wants
    at least one column passes ``max(1, num_tokens)`` itself, so an empty table
    stays empty here.
    """
    ids = token_table[rows, 0 : int(num_tokens) : page_size]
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
