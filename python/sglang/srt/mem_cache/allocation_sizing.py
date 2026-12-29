from __future__ import annotations

from sglang.srt.runtime_context import (
    get_parallel,
    get_schedule,
    get_spec,
    max_speculative_num_draft_tokens,
)

# "ahead" is a count of tokens past kv_committed_len; *_lens and row_width are
# positions in the req_to_token row.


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


def decode_ahead_for_config(
    *,
    alloc_page_size: int,
    speculative_algorithm: str | None,
    speculative_num_steps: int | None = None,
    speculative_eagle_topk: int | None = None,
    max_draft_tokens: int | None = None,
    enable_bispec: bool = False,
    bispec_base_draft_tokens: int | None = None,
    bispec_max_chain_tokens: int = 36,
    bispec_enable_hedge: bool = True,
) -> int:
    """Pure decode-ahead calculation shared by runtime pools and pre-publish sizing."""
    if speculative_algorithm is None:
        return 1
    spec_steps = speculative_num_steps or 1
    spec_topk = speculative_eagle_topk or 1

    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    spec_algo = SpeculativeAlgorithm.from_string(speculative_algorithm)
    if spec_algo.is_uno():
        if max_draft_tokens is None:
            raise RuntimeError("UNO requires speculative_num_draft_tokens")
        # UNO retains an additional clean-root position beside Q/F draft slots.
        write_len = max_draft_tokens + 1
    elif alloc_page_size == 1 or spec_topk == 1 or not spec_algo.has_draft_kv():
        # A decode step writes max(topk * num_steps, num_draft_tokens).
        write_len = max(spec_steps * spec_topk, max_draft_tokens)
    else:
        # spec v2 tree (page>1, topk>1): worst-case page-aligned footprint per
        # topk branch is ceil((page_size-1 + num_steps) / page) pages, each branch
        # duplicated -- reserve for all topk branches.
        num_new_pages_per_topk = (
            (alloc_page_size - 1) + spec_steps + alloc_page_size - 1
        ) // alloc_page_size
        write_len = max(
            num_new_pages_per_topk * alloc_page_size * spec_topk, max_draft_tokens
        )
    if enable_bispec:
        from sglang.srt.speculative.bispec_config import (
            bispec_max_verify_width_from_values,
        )

        raw_draft_tokens = int(
            bispec_base_draft_tokens
            if bispec_base_draft_tokens is not None
            else (max_draft_tokens or 1)
        )
        if alloc_page_size == 1 or spec_topk == 1 or not spec_algo.has_draft_kv():
            draft_write_len = max(spec_steps * spec_topk, raw_draft_tokens)
        else:
            num_new_pages_per_topk = (
                (alloc_page_size - 1) + spec_steps + alloc_page_size - 1
            ) // alloc_page_size
            draft_write_len = max(
                num_new_pages_per_topk * alloc_page_size * spec_topk, raw_draft_tokens
            )
        max_audit_width = max(
            int(max_draft_tokens or 1),
            bispec_max_verify_width_from_values(
                base_draft_tokens=raw_draft_tokens,
                max_chain_tokens=int(bispec_max_chain_tokens),
                enable_hedge=bool(bispec_enable_hedge),
            ),
        )
        # Reserve room for tentative filter-chain KV plus one lookahead draft step,
        # or a full coalesced audit window, double-buffered.
        bispec_step_write = max(
            draft_write_len,
            int(bispec_max_chain_tokens) + draft_write_len,
            max_audit_width,
        )
        return 2 * bispec_step_write
    return 2 * write_len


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
    return decode_ahead_for_config(
        alloc_page_size=get_alloc_page_size(),
        speculative_algorithm=spec.speculative_algorithm,
        speculative_num_steps=spec.speculative_num_steps,
        speculative_eagle_topk=spec.speculative_eagle_topk,
        max_draft_tokens=max_speculative_num_draft_tokens(),
        enable_bispec=bool(spec.enable_bispec),
        bispec_base_draft_tokens=spec.speculative_num_draft_tokens,
        bispec_max_chain_tokens=int(spec.speculative_bispec_max_chain_tokens),
        bispec_enable_hedge=bool(spec.speculative_bispec_enable_hedge),
    )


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


def req_to_token_row_width(
    context_len: int,
    *,
    page_size: int,
    attn_dcp_size: int = 1,
    speculative_algorithm: str | None = None,
    speculative_num_steps: int | None = None,
    speculative_eagle_topk: int | None = None,
    max_draft_tokens: int | None = None,
    enable_bispec: bool = False,
    bispec_base_draft_tokens: int | None = None,
    bispec_max_chain_tokens: int = 36,
    bispec_enable_hedge: bool = True,
) -> int:
    """Pre-publish counterpart of :func:`get_req_to_token_row_width`."""
    alloc_page_size = page_size * attn_dcp_size
    ahead = decode_ahead_for_config(
        alloc_page_size=alloc_page_size,
        speculative_algorithm=speculative_algorithm,
        speculative_num_steps=speculative_num_steps,
        speculative_eagle_topk=speculative_eagle_topk,
        max_draft_tokens=max_draft_tokens,
        enable_bispec=enable_bispec,
        bispec_base_draft_tokens=bispec_base_draft_tokens,
        bispec_max_chain_tokens=bispec_max_chain_tokens,
        bispec_enable_hedge=bispec_enable_hedge,
    )
    return context_len + ahead + alloc_page_size - 1


def get_req_to_token_row_width(context_len: int) -> int:
    """Row width for a model context: admission keeps the committed length
    within context_len, and the columns past it cover the furthest
    decode_alloc_targets reaches. Reads the same bag leaves as the pools beside
    the row, so the two agree after a post-publish override.
    """
    return context_len + get_max_decode_ahead(get_alloc_page_size())
