"""Commit simulated speculative verify results to the native decode batch."""

from sglang_simulator.hook import BaseHook


class C_SpeculativeTokenizerManagerHook(BaseHook):
    HOOK_CLASS_NAME = "TokenizerManager"
    HOOK_MODULE_NAME = "sglang.srt.managers.tokenizer_manager"
    REQUIRED = False  # The scheduler runs in a separate process.

    @classmethod
    def hook(cls, target):
        original = target.__init__

        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            width = getattr(self.server_args, "_simulator_verify_width", None)
            if width is not None:
                from sglang.srt.runtime_context import get_context

                # This process formats the standard spec columns sent by the scheduler.
                get_context().override(
                    "simulator speculative decoding frontend",
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=width - 1,
                    speculative_num_draft_tokens=width,
                )

        target.__init__ = init


def commit_correct_drafts(batch, distribution):
    import torch

    from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
    from sglang.srt.mem_cache.capacity import tokens_fit
    from sglang.srt.mem_cache.common import evict_from_tree_cache
    from sglang.srt.runtime_context import mamba_track_grid

    allocator = batch.token_to_kv_pool_allocator
    page = allocator.page_size
    num_reqs = len(batch.reqs)
    lengths = batch.seq_lens_cpu[:num_reqs].tolist()

    def pages_needed(length, count):
        tail_room = (-length) % page
        return (max(0, count - tail_room) + page - 1) // page

    needed_pages = 0
    grid = (
        mamba_track_grid(batch.tree_cache.page_size)
        if batch.mamba_track_mask_cpu is not None
        else None
    )
    num_correct_drafts_per_req = []
    for req, length in zip(batch.reqs, lengths, strict=True):
        # The native decode preparation already reserved the bonus token.
        # The KV length includes tokens from any result still in the overlap queue.
        remaining = (
            len(req.origin_input_ids) + req.sampling_params.max_new_tokens - 1 - length
        )
        limit = min(remaining, distribution.max_correct_drafts)
        if grid:
            # Let native decode place each recurrent-state checkpoint.
            offset = length % grid
            overlap = batch.mamba_track_mask_next_cpu is not None
            # Overlap precomputes the next row's mask and assumes one KV slot
            # of lookahead while retiring the previous checkpoint.
            room_to_boundary = grid - offset - 1 - int(overlap)
            limit = min(limit, room_to_boundary) if offset > int(overlap) else 0
        if req.grammar is not None or req.return_logprob or req.beam_group is not None:
            limit = 0
        count = distribution.sample(max(0, limit), req)
        needed_pages += pages_needed(length, count)
        num_correct_drafts_per_req.append(count)

    needed_tokens = needed_pages * page
    if needed_pages and not tokens_fit(allocator, needed_tokens):
        evict_from_tree_cache(batch.tree_cache, needed_tokens)
        reserved_pages = 0
        for i, (length, count) in enumerate(
            zip(lengths, num_correct_drafts_per_req, strict=True)
        ):
            tail_room = (-length) % page
            pages = pages_needed(length, count)
            while pages and not tokens_fit(allocator, (reserved_pages + pages) * page):
                pages -= 1
            num_correct_drafts_per_req[i] = min(count, tail_room + pages * page)
            reserved_pages += pages

    num_correct_drafts = sum(num_correct_drafts_per_req)
    if not num_correct_drafts:
        return num_correct_drafts_per_req
    # The physical tensors include beam member rows after the logical requests.
    # Those rows keep their native one-token allocations.
    extra = torch.tensor(
        num_correct_drafts_per_req + [0] * (len(batch.seq_lens_cpu) - num_reqs),
        dtype=batch.seq_lens_cpu.dtype,
    )
    ends_cpu = batch.seq_lens_cpu + extra
    extra_device = extra.to(batch.device)
    ends = batch.seq_lens + extra_device
    alloc_for_spec_decode(
        batch.tree_cache,
        batch.req_to_token_pool,
        reqs=batch.reqs,
        req_pool_indices=batch.req_pool_indices[:num_reqs],
        cur_kv_lens=batch.seq_lens[:num_reqs],
        cur_kv_lens_cpu=batch.seq_lens_cpu[:num_reqs],
        nxt_kv_lens=ends[:num_reqs],
        nxt_kv_lens_cpu=ends_cpu[:num_reqs],
        num_needed_tokens=num_correct_drafts,
        batch=batch,
    )
    batch.req_to_token_pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=batch.req_pool_indices_cpu[:num_reqs],
        target_seq_lens_cpu=ends_cpu[:num_reqs],
    )
    for req, count in zip(batch.reqs, num_correct_drafts_per_req, strict=True):
        req.kv.commit_decode(count)
    batch.seq_lens, batch.seq_lens_cpu = ends, ends_cpu
    batch.orig_seq_lens = batch.orig_seq_lens + extra_device
    batch.seq_lens_sum = None
    return num_correct_drafts_per_req
