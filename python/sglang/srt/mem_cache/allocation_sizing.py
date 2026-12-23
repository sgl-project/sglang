from __future__ import annotations

from collections.abc import Callable

from sglang.srt.runtime_context import (
    get_parallel,
    get_schedule,
    get_spec,
    max_speculative_num_draft_tokens,
)

IGNORE_EOS_RESERVE_TOKENS = 1


def full_context_kv_tokens(
    context_len: int, page_size: int, decode_ahead: int, decode_headroom: float
) -> int:
    """Fixed-pool capacity to admit and finish one full-context request."""
    # PrefillAdder rounds the prompt up, then charges one more page. With
    # ignore_eos, PrefillBudget requires the projected decode plus its reserve
    # to fit *strictly* below capacity. A one-token prompt maximizes both
    # rounding loss and the decode charge for headroom >= 1.
    decode = (context_len - 1 + IGNORE_EOS_RESERVE_TOKENS) * max(1.0, decode_headroom)
    admission = 2 * page_size + int(decode) + 1
    # The fixed-cost pool rounds the larger requirement up to a page.
    return max(admission, context_len + decode_ahead)


def fit_mamba_requests(
    max_requests: int,
    *,
    available_bytes: int,
    context_tokens: int,
    state_bytes_per_request: int,
    fixed_state_bytes: int,
    kv_bytes_for_tokens: Callable[[int], int | None],
    draft_bytes_for_requests: Callable[[int], int] | None = None,
) -> int:
    """Fit a requested concurrency while reserving one full-context KV request."""
    low, high = 0, max_requests
    while low < high:
        candidate = (low + high + 1) // 2
        # The scheduler also caps concurrent requests at half the KV capacity.
        kv_bytes = kv_bytes_for_tokens(max(context_tokens, 2 * candidate))
        if kv_bytes is None:
            return 0
        if draft_bytes_for_requests is not None:
            kv_bytes += draft_bytes_for_requests(candidate)
        state_bytes = fixed_state_bytes + candidate * state_bytes_per_request
        if state_bytes + kv_bytes <= available_bytes:
            low = candidate
        else:
            high = candidate - 1
    return low


def get_mamba_tracking_slots(
    *, extra_buffer: bool, overlap: bool, lazy: bool = False
) -> int:
    """Tracking slots allocated initially; lazy mode defers the second slot."""
    if not extra_buffer:
        return 0
    if lazy:
        # A lazy boundary needs a second logical position even though it
        # takes only one physical slot at admission. Only overlap provides it.
        if not overlap:
            raise ValueError(
                "extra_buffer_lazy requires overlap scheduling. "
                "Use extra_buffer without overlap."
            )
        return 1
    return 2 if overlap else 1


def get_alloc_page_size() -> int:
    # Mirrors _build_token_to_kv_pool_allocator's DCP branch; the platform
    # allocators that skip it page smaller, so this is an upper bound for them.
    return get_schedule().page_size * get_parallel().attn_dcp_size


# "ahead" is a count of tokens past kv_committed_len; *_lens and row_width are
# positions in the req_to_token row.
def get_decode_ahead() -> int:
    """Tokens a decode allocation runs ahead of kv_committed_len, before page
    rounding: one for a non-speculative step, twice one step's write for a
    speculative one (a double buffer for the overlap-mode commit lag).

    Reads the bags because adaptive speculative decoding changes the step count
    after publish.
    """
    spec = get_spec()
    if spec.speculative_algorithm is None:
        return 1
    spec_steps = spec.speculative_num_steps or 1
    spec_topk = spec.speculative_eagle_topk or 1
    spec_tokens = max_speculative_num_draft_tokens()
    page_size = get_alloc_page_size()

    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    spec_algo = SpeculativeAlgorithm.from_string(spec.speculative_algorithm)
    if spec_algo.is_uno():
        if spec_tokens is None:
            raise RuntimeError("UNO requires speculative_num_draft_tokens")
        # UNO retains an additional clean-root position beside Q/F draft slots.
        write_len = spec_tokens + 1
    elif page_size == 1 or spec_topk == 1 or not spec_algo.has_draft_kv():
        # A decode step writes max(topk * num_steps, num_draft_tokens).
        write_len = max(spec_steps * spec_topk, spec_tokens)
    else:
        # spec v2 tree (page>1, topk>1): worst-case page-aligned footprint per
        # topk branch is ceil((page_size-1 + num_steps) / page) pages, each branch
        # duplicated -- reserve for all topk branches.
        num_new_pages_per_topk = (
            (page_size - 1) + spec_steps + page_size - 1
        ) // page_size
        write_len = max(num_new_pages_per_topk * page_size * spec_topk, spec_tokens)
    return 2 * write_len


def decode_alloc_targets(reqs, *, page_size: int):
    """Per-request decode alloc targets, rounded up to a whole page (an
    unaligned tail leaks at page_size > 1). Returns (allocated_lens,
    target_lens, num_new_tokens); a non-speculative step allocates only one
    slot, so its demand is the page-aligned allocated..target gap, not
    num_new_tokens."""
    ahead = get_decode_ahead()
    allocated_lens = [0] * len(reqs)
    target_lens = [0] * len(reqs)
    num_new_tokens = 0
    for i, r in enumerate(reqs):
        allocated = r.kv.kv_allocated_len
        target = max(
            allocated,
            (r.kv.kv_committed_len + ahead + page_size - 1) // page_size * page_size,
        )
        allocated_lens[i] = allocated
        target_lens[i] = target
        num_new_tokens += target - allocated
    return allocated_lens, target_lens, num_new_tokens


def get_max_decode_ahead(page_size: int) -> int:
    """Upper bound of target - kv_committed_len in decode_alloc_targets."""
    return get_decode_ahead() + page_size - 1


def spec_decode_headroom_pages() -> int:
    """Pages a DFlash-family decode step takes past its page-aligned need when
    the pool has room (SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES, at most 8)."""
    from sglang.srt.environ import envs

    return min(max(envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.get(), 0), 8)


def get_spec_decode_headroom(page_size: int) -> int:
    """Rows a request can hold past `get_max_decode_ahead(page_size)`: the
    headroom pages of the speculative algorithms that take them."""
    spec = get_spec()
    if spec.speculative_algorithm is None or page_size == 1:
        return 0
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algorithm = SpeculativeAlgorithm.from_string(spec.speculative_algorithm)
    if not algorithm.is_dflash_family():
        return 0
    return spec_decode_headroom_pages() * page_size


def get_req_to_token_row_width(context_len: int) -> int:
    """Row width for a model context: admission keeps the committed length
    within context_len, and the columns past it cover the furthest
    decode_alloc_targets reaches. Reads the same bag leaves as the pools beside
    the row, so the two agree after a post-publish override.
    """
    return context_len + get_max_decode_ahead(get_alloc_page_size())
