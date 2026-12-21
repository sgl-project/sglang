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


SIM_PP_DRAFTS_KEY = "__sglang_sim_correct_drafts__"


def reserve_correct_drafts(batch, distribution, upstream_counts, attn_tp_group):
    """Reserve candidate KV slots. Only the first stage's replica leader draws."""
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

    tracking = batch.decode_tracking
    grid = None
    lookahead = 0
    if tracking is not None and tracking.boundaries is not None:
        grid = mamba_track_grid(batch.tree_cache.page_size)
        lookahead = int(tracking.boundaries.next_mask is not None)
    limits = []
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
            # Overlap precomputes the next row's mask and assumes one KV slot
            # of lookahead while retiring the previous checkpoint.
            room_to_boundary = grid - offset - 1 - lookahead
            limit = min(limit, room_to_boundary) if offset > lookahead else 0
        if req.grammar is not None or req.return_logprob or req.beam_group is not None:
            limit = 0
        limits.append(max(0, limit))

    if upstream_counts is None:
        counts = None
        if attn_tp_group.rank_in_group == 0:
            counts = [
                distribution.sample(limit, req)
                for req, limit in zip(batch.reqs, limits, strict=True)
            ]
        if attn_tp_group.world_size > 1:
            counts = attn_tp_group.broadcast_object(counts)
    else:
        counts = [upstream_counts[req.rid] for req in batch.reqs]
    counts = [min(count, limit) for count, limit in zip(counts, limits, strict=True)]
    needed_pages = sum(pages_needed(n, c) for n, c in zip(lengths, counts, strict=True))

    needed_tokens = needed_pages * page
    if needed_pages and not tokens_fit(allocator, needed_tokens):
        evict_from_tree_cache(batch.tree_cache, needed_tokens)
        reserved_pages = 0
        for i, (length, count) in enumerate(zip(lengths, counts, strict=True)):
            tail_room = (-length) % page
            pages = pages_needed(length, count)
            while pages and not tokens_fit(allocator, (reserved_pages + pages) * page):
                pages -= 1
            counts[i] = min(count, tail_room + pages * page)
            reserved_pages += pages

    if attn_tp_group.world_size > 1:
        # All TP peers in this attention replica must reserve the same prefix.
        import torch.distributed as dist

        shared = torch.tensor(counts, dtype=torch.int64)
        dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=attn_tp_group.cpu_group)
        counts = shared.tolist()

    num_correct_drafts = sum(counts)
    if not num_correct_drafts:
        return counts
    extra = torch.tensor(counts, dtype=batch.seq_lens_cpu.dtype)
    alloc_for_spec_decode(
        batch.tree_cache,
        batch.req_to_token_pool,
        reqs=batch.reqs,
        req_pool_indices=batch.req_pool_indices[:num_reqs],
        cur_kv_lens=batch.seq_lens[:num_reqs],
        cur_kv_lens_cpu=batch.seq_lens_cpu[:num_reqs],
        nxt_kv_lens=batch.seq_lens[:num_reqs] + extra.to(batch.device),
        nxt_kv_lens_cpu=batch.seq_lens_cpu[:num_reqs] + extra,
        num_needed_tokens=num_correct_drafts,
        batch=batch,
    )
    return counts


def commit_correct_drafts(batch, reserved, accepted):
    """Commit the counts accepted by every stage and release excess whole pages."""
    import torch

    page = batch.token_to_kv_pool_allocator.page_size
    if reserved != accepted:
        for req, length, held, keep in zip(
            batch.reqs,
            batch.seq_lens_cpu.tolist()[: len(reserved)],
            reserved,
            accepted,
            strict=True,
        ):
            if not 0 <= keep <= held:
                raise ValueError(
                    f"Invalid relayed draft count {keep} for {req.rid} ({held} reserved)"
                )
            if keep == held:
                continue
            end = length + keep
            free_start = (end + page - 1) // page * page
            if free_start < length + held:
                batch.tree_cache.free_kv_row(req.kv, [(free_start, length + held)])
            req.kv.truncate(end)

    if not any(accepted):
        return
    # Physical beam member rows follow the logical requests.
    num_reqs = len(batch.reqs)
    extra = torch.tensor(
        accepted + [0] * (len(batch.seq_lens_cpu) - num_reqs),
        dtype=batch.seq_lens_cpu.dtype,
    )
    ends_cpu = batch.seq_lens_cpu + extra
    extra_device = extra.to(batch.device)
    batch.req_to_token_pool.alloc_aux_to_lengths(
        req_pool_indices_cpu=batch.req_pool_indices_cpu[:num_reqs],
        target_seq_lens_cpu=ends_cpu[:num_reqs],
    )
    for req, count in zip(batch.reqs, accepted, strict=True):
        req.kv.commit_decode(count)
    batch.seq_lens = batch.seq_lens + extra_device
    batch.seq_lens_cpu = ends_cpu
    batch.orig_seq_lens = batch.orig_seq_lens + extra_device
    batch.seq_lens_sum = None


def apply_verify_result(scheduler, batch, result, reserved, accepted):
    commit_correct_drafts(batch, reserved, accepted)
    result.num_correct_drafts_per_req_cpu = accepted
    result.num_correct_drafts = sum(accepted)
    if result.num_correct_drafts:
        rows = scheduler.batch_result_processor.resolve_output_ids(result, batch)
        for row, count in zip(rows, accepted, strict=True):
            if count:
                row.extend([row[-1]] * count)
