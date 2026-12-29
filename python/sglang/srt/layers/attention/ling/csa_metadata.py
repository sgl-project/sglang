"""Share request layout and compression indices across all CSA layers."""

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.dsa.utils import compute_dsa_seqlens


class LingCSAWritePlan(msgspec.Struct):
    # Members index the flattened carried blocks followed by this chunk.
    completed_members: torch.Tensor
    completed_requests: torch.Tensor
    completed_offsets: torch.Tensor
    pending_members: torch.Tensor
    pending_member_mask: torch.Tensor


def _extend_write_plan(batch_size, prefixes, lengths, active, ratio, device):
    counts = [
        (p % ratio + n) // ratio if live else 0
        for p, n, live in zip(prefixes, lengths, active)
    ]
    prefix, length, count = torch.tensor(
        [prefixes, lengths, counts], device=device, dtype=torch.long
    )
    requests = torch.arange(batch_size, device=device)
    completed = requests.repeat_interleave(count, output_size=sum(counts))
    first = count.cumsum(0) - count
    offset = (torch.arange(sum(counts), device=device) - first[completed]) * ratio
    carried = prefix % ratio
    start = batch_size * ratio + length.cumsum(0) - length - carried
    columns = torch.arange(ratio, device=device)

    def members(rows, offsets):
        local = offsets[:, None] + columns
        base = torch.where(
            local < carried[rows, None], rows[:, None] * ratio, start[rows, None]
        )
        return base + local

    tail = (carried + length) % ratio
    mask = (columns < tail[:, None]) & torch.tensor(
        active, device=device, dtype=torch.bool
    )[:, None]
    return LingCSAWritePlan(
        members(completed, offset),
        completed,
        (prefix - carried)[completed] + offset,
        members(requests, count * ratio).masked_fill_(~mask, 0),
        mask,
    )


class LingCSAIndexerMetadata:
    def __init__(self, batch, config, table, generations, query_rows, window=0):
        self.config = config
        self.request_slots = slots = batch.req_pool_indices
        self.request_generations = generations[slots]
        self.verify_window = window
        device, size = slots.device, len(slots)
        mode = batch.forward_mode
        self.is_decode = mode.is_decode_or_idle()
        actual = getattr(batch, "actual_forward_mode", None) or mode
        live = 0 if actual.is_idle() else size - getattr(batch, "num_padding", 0)
        requests = torch.arange(size, device=device, dtype=torch.int32)
        self.active_request_mask = (requests < live) & (slots > 0)
        lengths = batch.seq_lens.int()
        # Graph replay can change request identities and prefix lengths.
        self.max_seq_len = table.size(1)
        if self.is_decode:
            self.prefix_lens = (lengths - 1).clamp_min(0)
            rows, visible = requests, lengths
        elif mode.is_target_verify():
            if window < 2 or query_rows != size * window:
                raise ValueError("Ling CSA requires a uniform DSpark window")
            self.prefix_lens = lengths
            rows = requests.repeat_interleave(window)
            steps = torch.arange(1, window + 1, device=device, dtype=torch.int32)
            visible = (lengths[:, None] + steps).flatten()
        elif mode.is_extend_without_speculative():
            # Synthetic warmups may omit the scheduler's CPU slot mirror.
            host = batch.req_pool_indices_cpu
            ids = (slots if host is None else host).tolist()
            enabled = [i < live and slot > 0 for i, slot in enumerate(ids)]
            prefixes, sizes = batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu
            self.chunks = tuple(zip(prefixes, sizes, enabled, strict=True))
            self.max_seq_len = max((p + n for p, n, _ in self.chunks), default=0)
            self.write_plan = _extend_write_plan(
                size, prefixes, sizes, enabled, config.compress_ratio, device
            )
            self.prefix_lens = batch.extend_prefix_lens.int()
            self.extend_lens = extend = batch.extend_seq_lens.int()
            count = sum(sizes)
            rows = requests.repeat_interleave(extend, output_size=count)
            starts = extend.cumsum(0, dtype=torch.int32) - extend
            tokens = torch.arange(1, count + 1, device=device, dtype=torch.int32)
            visible = tokens + (self.prefix_lens - starts)[rows]
        else:
            raise ValueError("Unsupported Ling CSA forward mode")

        visible = torch.where(self.active_request_mask[rows], visible, 0)
        padding = query_rows - len(rows)
        if padding < 0:
            raise ValueError("Too few Ling CSA query rows")
        self.query_request_indices = F.pad(rows, (0, padding)) if padding else rows
        self.visible_lengths = F.pad(visible, (0, padding)) if padding else visible
        starts = torch.arange(0, self.max_seq_len, 64, device=device)
        pages = table[slots[:, None], starts] // 64
        pages = torch.where(starts < lengths[:, None] + window, pages, 0)
        self.real_page_table = pages.repeat_interleave(window, 0) if window else pages

    @property
    def valid_counts(self):
        c = self.config
        return compute_dsa_seqlens(
            self.visible_lengths, c.token_budget, c.compress_ratio
        )


def metadata_for_batch(batch, backend, layer_id, rows):
    cache = backend.pending_cache
    if layer_id == cache.first_layer:
        table = backend.req_to_token_pool.req_to_token
        window = backend.verify_window if batch.forward_mode.is_target_verify() else 0
        batch.ling_csa_metadata = LingCSAIndexerMetadata(
            batch, cache.config, table, cache.generations, rows, window
        )
    return batch.ling_csa_metadata
