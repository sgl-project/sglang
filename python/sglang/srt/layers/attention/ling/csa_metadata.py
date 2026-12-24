"""Batch layout for Ling CSA, independent of rotary coordinates and token DSA."""

from dataclasses import dataclass, fields
from typing import Any

import torch


def csa_valid_count(lengths: torch.Tensor, compress_ratio: int, block_budget: int):
    """Selected complete blocks plus the entire incomplete tail (not a window)."""
    lengths = lengths.clamp_min(0)
    return (lengths // compress_ratio).clamp_max(
        block_budget
    ) * compress_ratio + lengths % compress_ratio


@dataclass(frozen=True)
class LingCSAWritePlan:
    # Members index concat(pending.raw_key[request_slots].flatten(0,1), raw_key).
    completed_members: torch.Tensor
    completed_requests: torch.Tensor
    completed_offsets: torch.Tensor
    completed_anchor_rows: torch.Tensor  # -1 means the request's carried anchor
    pending_members: torch.Tensor
    pending_member_mask: torch.Tensor
    pending_anchor_rows: torch.Tensor


def _extend_write_plan(batch_size, prefixes, lengths, active, ratio, device):
    base, row = batch_size * ratio, 0
    j = torch.arange(ratio, dtype=torch.int64, device=device)
    members_parts, requests_parts, offsets_parts, anchors_parts = [], [], [], []
    tail_members, tail_masks, tail_anchors = [], [], []
    for batch, (prefix, length, enabled) in enumerate(zip(prefixes, lengths, active)):
        carried = prefix % ratio

        def source(member):
            return (
                batch * ratio + member
                if member < carried
                else base + row + member - carried
            )

        complete = (carried + length) // ratio if enabled else 0
        if complete > 0:
            first = torch.arange(complete, dtype=torch.int64, device=device) * ratio
            m = first.unsqueeze(1) + j.unsqueeze(0)
            members_parts.append(
                torch.where(m < carried, batch * ratio + m, base + row + m - carried)
            )
            requests_parts.append(
                torch.full((complete,), batch, dtype=torch.int64, device=device)
            )
            offsets_parts.append(first + (prefix - carried))
            anchors_parts.append(
                torch.where(first < carried, -1, first + (row - carried))
            )

        tail_len = (carried + length) % ratio if enabled else 0
        tail_first = complete * ratio
        tail_members.append(
            [
                source(tail_first + idx) if idx < tail_len else batch * ratio
                for idx in range(ratio)
            ]
        )
        tail_masks.append([idx < tail_len and enabled for idx in range(ratio)])
        tail_anchors.append(
            row + tail_first - carried if tail_len and tail_first >= carried else -1
        )
        row += length

    if members_parts:
        completed_members = torch.cat(members_parts, dim=0)
        completed_requests = torch.cat(requests_parts, dim=0)
        completed_offsets = torch.cat(offsets_parts, dim=0)
        completed_anchors = torch.cat(anchors_parts, dim=0)
    else:
        completed_members = torch.empty((0, ratio), dtype=torch.int64, device=device)
        completed_requests = torch.empty((0,), dtype=torch.int64, device=device)
        completed_offsets = torch.empty((0,), dtype=torch.int64, device=device)
        completed_anchors = torch.empty((0,), dtype=torch.int64, device=device)

    return LingCSAWritePlan(
        completed_members,
        completed_requests,
        completed_offsets,
        completed_anchors,
        torch.tensor(tail_members, dtype=torch.int64, device=device).reshape(-1, ratio),
        torch.tensor(tail_masks, dtype=torch.bool, device=device).reshape(-1, ratio),
        torch.tensor(tail_anchors, dtype=torch.int64, device=device),
    )


@dataclass
class LingCSAIndexerMetadata:
    config: Any
    request_slots: torch.Tensor
    request_generations: torch.Tensor
    query_request_indices: torch.Tensor
    logical_offsets: torch.Tensor
    visible_lengths: torch.Tensor
    active_request_mask: torch.Tensor
    token_to_kv: torch.Tensor
    real_page_table: torch.Tensor
    prefix_lens: torch.Tensor
    extend_lens: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    max_seq_len: int
    is_decode: bool
    request_slots_cpu: tuple
    active_request_mask_cpu: tuple
    prefix_lens_cpu: tuple
    extend_lens_cpu: tuple
    write_plan: LingCSAWritePlan | None = None
    row_split: Any = None
    is_target_verify: bool = False
    verify_window: int = 0

    @property
    def row_request_indices(self):
        return self.query_request_indices

    @property
    def block_page_table(self):
        return self.real_page_table

    @property
    def valid_counts(self):
        return csa_valid_count(
            self.visible_lengths, self.config.compress_ratio, self.config.block_budget
        )

    def copy_(self, other):
        """Refresh graph metadata without changing any captured tensor address."""
        for field in fields(self):
            old, new = getattr(self, field.name), getattr(other, field.name)
            if isinstance(old, torch.Tensor):
                if (
                    old.shape != new.shape
                    or old.dtype != new.dtype
                    or old.device != new.device
                ):
                    raise ValueError(
                        f"Ling CSA graph metadata layout changed: {field.name}"
                    )
                # Slots/generations already alias the runner's replay-updated
                # static inputs. Only copy privately owned derived metadata.
                if old.data_ptr() != new.data_ptr() or old.stride() != new.stride():
                    old.copy_(new)
            else:
                setattr(self, field.name, new)
        return self


def build_ling_csa_metadata(
    forward_batch,
    attn_metadata,
    config,
    *,
    generations=None,
    query_rows=None,
    verify_window=0,
):
    """Consume batch identity on device; only extend planning uses CPU mirrors."""
    slots = forward_batch.req_pool_indices
    device = slots.device
    batch_size = slots.numel()
    compressed = config.compress_ratio > 1
    if generations is None:
        generations = getattr(forward_batch, "req_pool_generations", None)
    if compressed and (
        not isinstance(generations, torch.Tensor)
        or generations.shape != slots.shape
        or generations.dtype != torch.int64
        or generations.device != device
    ):
        raise RuntimeError("Ling CSA requires batch-aligned device generations")
    actual_bs = batch_size - getattr(forward_batch, "num_padding", 0)
    active = torch.arange(batch_size, device=device) < actual_bs
    if compressed:
        active = active & (slots > 0)
    actual_mode = getattr(
        forward_batch, "actual_forward_mode", forward_batch.forward_mode
    )
    if actual_mode is not None and actual_mode.is_idle():
        active = torch.zeros_like(active)
    idle = actual_mode is not None and actual_mode.is_idle()
    lengths = forward_batch.seq_lens.to(torch.int32)
    is_decode = forward_batch.forward_mode.is_decode_or_idle()
    if is_decode:
        slots_cpu = active_cpu = ()
        extend_lens = torch.ones_like(lengths)
        prefixes = (lengths - 1).clamp_min(0)
        starts = torch.arange(batch_size, device=device, dtype=torch.int32)
        rows = starts.long()
        offsets = prefixes
        prefixes_cpu = ()  # Decode must not branch on CPU lengths.
        extend_cpu = (1,) * batch_size
    elif forward_batch.forward_mode.is_target_verify() and verify_window > 1:
        # Each request has a fixed draft window after its committed prefix.
        # Verify stages provisional blocks on device and updates the pending
        # tail only after acceptance.
        slots_cpu = active_cpu = ()
        extend_lens = torch.full_like(lengths, verify_window)
        prefixes = lengths
        starts = (
            torch.arange(batch_size, device=device, dtype=torch.int32) * verify_window
        )
        rows = torch.repeat_interleave(
            torch.arange(batch_size, device=device), verify_window
        )
        window_pos = (
            torch.arange(batch_size * verify_window, device=device, dtype=torch.int32)
            - starts[rows]
        )
        offsets = prefixes[rows] + window_pos
        # The decode CUDA graph has no host-side copies of the extend lengths.
        prefixes_cpu = extend_cpu = ()
    else:
        if not forward_batch.forward_mode.is_extend_without_speculative():
            raise ValueError("Ling CSA supports ordinary extend/decode only")
        cpu_slots = getattr(forward_batch, "req_pool_indices_cpu", None)
        if compressed and (
            not isinstance(cpu_slots, torch.Tensor)
            or cpu_slots.device.type != "cpu"
            or cpu_slots.dtype != torch.int64
            or cpu_slots.shape != slots.shape
        ):
            raise RuntimeError("Ling CSA extend requires the batch CPU slot mirror")
        slots_cpu = tuple(cpu_slots.tolist()) if cpu_slots is not None else ()
        active_cpu = tuple(
            i < actual_bs and (not compressed or slots_cpu[i] > 0) and not idle
            for i in range(batch_size)
        )
        extend_cpu = tuple(forward_batch.extend_seq_lens_cpu)
        prefixes_cpu = tuple(forward_batch.extend_prefix_lens_cpu)
        extend_lens = forward_batch.extend_seq_lens.to(torch.int32)
        prefixes = forward_batch.extend_prefix_lens.to(torch.int32)
        starts = torch.cumsum(extend_lens, 0, dtype=torch.int32) - extend_lens
        rows = torch.repeat_interleave(
            torch.arange(batch_size, device=device),
            extend_lens.long(),
            output_size=sum(extend_cpu),
        )
        offsets = (
            torch.arange(sum(extend_cpu), device=device, dtype=torch.int32)
            - starts[rows]
            + prefixes[rows]
        )
    visible = torch.where(active[rows], offsets + 1, 0).to(torch.int32)
    offsets = torch.where(active[rows], offsets, -1).to(torch.int32)
    # TP/DP prefill can add query padding after the real request chunks. These
    # rows score no blocks and never appear in the compression write plan.
    if query_rows is None:
        attn_lengths = getattr(attn_metadata, "dsa_cache_seqlens_int32", None)
        query_rows = attn_lengths.numel() if attn_lengths is not None else rows.numel()
    padding_rows = query_rows - rows.numel()
    if padding_rows < 0:
        raise ValueError(
            "Ling CSA attention metadata has fewer rows than the request layout"
        )
    if padding_rows:
        rows = torch.cat((rows, rows.new_zeros(padding_rows)))
        visible = torch.cat((visible, visible.new_zeros(padding_rows)))
        offsets = torch.cat((offsets, offsets.new_full((padding_rows,), -1)))
    out_cache_loc = forward_batch.out_cache_loc
    locations = torch.zeros(rows.numel(), dtype=out_cache_loc.dtype, device=device)
    locations[: out_cache_loc.numel()].copy_(out_cache_loc)
    is_verify = (not is_decode) and forward_batch.forward_mode.is_target_verify()
    return LingCSAIndexerMetadata(
        config=config,
        request_slots=slots,
        request_generations=generations,
        query_request_indices=rows,
        logical_offsets=offsets,
        visible_lengths=visible,
        active_request_mask=active,
        token_to_kv=locations,
        real_page_table=attn_metadata.real_page_table,
        prefix_lens=prefixes,
        extend_lens=extend_lens,
        query_start_loc=starts,
        seq_lens=lengths,
        max_seq_len=attn_metadata.max_seq_len_k,
        is_decode=is_decode,
        request_slots_cpu=tuple(slots_cpu),
        active_request_mask_cpu=active_cpu,
        prefix_lens_cpu=prefixes_cpu,
        extend_lens_cpu=extend_cpu,
        write_plan=(
            None
            if is_decode or is_verify or not compressed
            else _extend_write_plan(
                batch_size,
                prefixes_cpu,
                extend_cpu,
                active_cpu,
                config.compress_ratio,
                device,
            )
        ),
        is_target_verify=is_verify,
        verify_window=verify_window if is_verify else 0,
    )


def transform_ling_csa_indices(
    indices, metadata, page_table, *, ragged_offsets=None, page_size=1
):
    """Convert request-local token indices exactly once, at the MLA boundary.

    Width is unrestricted (e.g. K=2048,r=4 -> 2176). This tensor implementation
    is device-only and capture-safe, and uses int64 addressing for long contexts.
    It leaves every invalid column and graph padding row at -1.
    """
    if indices.ndim != 2 or indices.shape[1] != metadata.config.index_width:
        raise ValueError("Ling CSA selector returned an invalid index width")
    count = metadata.visible_lengths.numel()
    if indices.shape[0] < count:
        raise ValueError("Ling CSA selector returned too few query rows")
    table_by_query_row = (
        ragged_offsets is None
        and getattr(metadata, "is_target_verify", False)
        and page_table.shape[0] == count
    )
    if indices.is_cuda:
        from sglang.srt.environ import envs

        if envs.SGLANG_ENABLE_LING_CSA_FUSED_ID_MAP.get():
            from sglang.kernels.ops.attention.ling.csa_id_map import try_map_indices

            result = try_map_indices(
                indices,
                metadata.visible_lengths,
                metadata.query_request_indices,
                page_table,
                ragged_offsets,
                page_size=page_size,
                table_by_query_row=table_by_query_row,
            )
            if result is not None:
                return result
    local = indices[:count].long()
    valid = (local >= 0) & (local < metadata.visible_lengths[:, None])
    if ragged_offsets is not None:
        offsets = ragged_offsets[:count]
        # The ragged offsets cover the real tokens only; the TP/DP query padding
        # rows after them have no visible tokens and map to -1 below.
        if offsets.shape[0] < count:
            offsets = torch.cat((offsets, offsets.new_zeros(count - offsets.shape[0])))
        mapped = local + offsets[:, None]
    else:
        safe = (local // page_size).clamp(0, max(page_table.shape[1] - 1, 0))
        rows_idx = (
            torch.arange(count, device=local.device, dtype=torch.long)
            if table_by_query_row
            else metadata.query_request_indices[:count].long()
        )
        mapped = page_table[rows_idx[:, None], safe]
        if page_size > 1:
            mapped = mapped.long() * page_size + local.remainder(page_size)
    result = torch.full_like(indices, -1, dtype=torch.int32)
    result[:count] = torch.where(valid, mapped, -1).to(torch.int32)
    return result


def metadata_for_batch(batch, cache, req_to_token, layer_id, rows):
    """Build once per model forward. Capture only device ops for decode."""
    from types import SimpleNamespace

    if layer_id != cache.first_layer:
        return batch.ling_csa_metadata

    slots = batch.req_pool_indices.long()
    is_verify = batch.forward_mode.is_target_verify()
    window = cache.verify_window if is_verify else 0
    if is_verify and (window <= 1 or rows != slots.numel() * window):
        raise ValueError("Ling CSA requires a uniform DSpark verification window")
    if batch.forward_mode.is_decode_or_idle() or is_verify:
        # Replay can change both request identities and sequence lengths.
        max_len = req_to_token.shape[1]
    else:
        max_len = max(
            (
                p + n
                for p, n in zip(batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu)
            ),
            default=0,
        )
    page_size = cache.compressed_page_size * cache.compress_ratio
    starts = torch.arange(0, max_len, page_size, device=slots.device)
    pages = req_to_token[slots[:, None], starts] // page_size
    # During target verification seq_lens is the committed prefix. Include
    # pages crossed by the draft and use the per-row causal bounds below.
    pages = torch.where(starts < batch.seq_lens[:, None] + window, pages, 0)
    if is_verify:
        pages = pages.repeat_interleave(window, dim=0)
    layout = SimpleNamespace(
        max_seq_len_k=max_len,
        real_page_table=pages.contiguous(),
    )
    if (
        not batch.forward_mode.is_decode_or_idle()
        and not is_verify
        and getattr(batch, "req_pool_indices_cpu", None) is None
    ):
        # Synthetic runner warmups omit the scheduler's host-side slot mirror.
        # Ordinary extend supplies it, and decode never synchronizes to the host.
        batch.req_pool_indices_cpu = slots.cpu()
    batch.ling_csa_metadata = build_ling_csa_metadata(
        batch,
        layout,
        cache.config,
        generations=cache.generations[slots],
        query_rows=rows,
        verify_window=window,
    )
    if not batch.ling_csa_metadata.is_decode and not is_verify:
        from sglang.srt.layers.attention.ling.csa_row_split import (
            plan_ling_csa_row_split,
        )

        batch.ling_csa_metadata.row_split = plan_ling_csa_row_split(
            batch.ling_csa_metadata
        )
    return batch.ling_csa_metadata
