"""Portable CUDA math for sidecar-owned dense histories.

The three kernels preserve the engine probe kernels' operation order. They are
copied here so the standalone package does not import SGLang's engine package.
Only sidecar-local contiguous rows are indexed; no engine KV slots are used.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class PackedRows:
    starts: torch.Tensor
    sequences: torch.Tensor
    prefixes: torch.Tensor
    indices: torch.Tensor
    positions: torch.Tensor

    @classmethod
    def build(cls, lengths, retained, positions, device):
        sizes = torch.tensor(lengths, device=device)
        starts = sizes.cumsum(0) - sizes
        sequences = torch.repeat_interleave(
            torch.arange(len(lengths), device=device), sizes, output_size=sum(lengths)
        )
        prefix_sizes = torch.tensor(retained, device=device)
        offsets = prefix_sizes.cumsum(0) - prefix_sizes
        indices = offsets[:, None] + torch.arange(max(retained), device=device)[None]
        return cls(
            starts[sequences],
            sequences,
            prefix_sizes[sequences],
            indices,
            torch.tensor(positions, device=device)[sequences]
            + torch.arange(sum(lengths), device=device)
            - starts[sequences],
        )


@triton.jit
def _compose_memory(a, b, next_a, next_b):
    return a * next_a, b * next_a + next_b


@triton.jit(do_not_specialize=["rows"])
def _scan_memory(
    decay,
    write,
    initial,
    starts,
    valid,
    output,
    rows,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    columns = tl.program_id(0).to(tl.int64) * COLUMNS + tl.arange(0, COLUMNS)
    offsets = tl.arange(0, BLOCK)
    carry = tl.full((COLUMNS,), 0, tl.float64)
    for start in range(tl.cdiv(rows, BLOCK)):
        row = start * BLOCK + offsets
        live = (row < rows) & tl.load(valid + row, row < rows, other=False)
        mask = live[:, None] & (columns[None, :] < width)
        index = row[:, None].to(tl.int64) * width + columns[None, :]
        a = tl.load(decay + index, mask, other=1)
        b = tl.load(write + index, mask, other=0)
        reset = live & (tl.load(starts + row, row < rows, other=-1) == row)
        seed = tl.load(initial + index, mask & reset[:, None], other=0)
        b = tl.where(reset[:, None], b + a * seed, b)
        a = tl.where(reset[:, None], 0, a)
        a, b = tl.associative_scan((a, b), axis=0, combine_fn=_compose_memory)
        memory = a * carry[None, :] + b
        tl.store(
            output + index,
            tl.where(live[:, None], memory, 0),
            (row[:, None] < rows) & (columns[None, :] < width),
        )
        carry = tl.sum(tl.where(offsets[:, None] == BLOCK - 1, memory, 0), axis=0)


@triton.jit(do_not_specialize=["context_length"])
def _local_attention(
    query,
    keys,
    values,
    cached_keys,
    cached_values,
    token_indices,
    sequences,
    prefixes,
    starts,
    valid,
    output,
    lse,
    query_stride: tl.constexpr,
    key_stride: tl.constexpr,
    value_stride: tl.constexpr,
    context_length,
    heads: tl.constexpr,
    width: tl.constexpr,
    window: tl.constexpr,
    BLOCK: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1).to(tl.int64)
    row_offset = row.to(tl.int64)
    channels = tl.arange(0, CHANNELS)
    output_offset = (row_offset * heads + head) * width + channels
    if tl.load(valid + row):
        # Request-pool rows and physical token slots can address >2**31 elements.
        sequence = tl.load(sequences + row).to(tl.int64)
        prefix = tl.load(prefixes + row)
        start = tl.load(starts + row)
        position = prefix + row - start
        q = tl.load(
            query + row_offset * query_stride + head * width + channels,
            channels < width,
            other=0,
        ).to(tl.float32)
        maximum = tl.full((), -float("inf"), tl.float32)
        denominator = tl.full((), 0, tl.float32)
        numerator = tl.full((CHANNELS,), 0, tl.float32)
        # Skip positions before the sequence; each tile reads KV without staging it.
        left = tl.maximum(position + 1 - window, 0)
        for offset in range(left, position + 1, BLOCK):
            past = offset + tl.arange(0, BLOCK)
            visible = past <= position
            cached = visible & (past < prefix)
            slot = tl.load(
                token_indices + sequence * context_length + past,
                cached,
                other=0,
            ).to(tl.int64)
            local = (start + past - prefix).to(tl.int64)
            cached_offset = (slot[:, None] * heads + head) * width + channels[None, :]
            channel_mask = channels[None, :] < width
            k = tl.load(
                cached_keys + cached_offset,
                cached[:, None] & channel_mask,
                other=0,
            ) + tl.load(
                keys + local[:, None] * key_stride + head * width + channels[None, :],
                (visible & ~cached)[:, None] & channel_mask,
                other=0,
            )
            v = tl.load(
                cached_values + cached_offset,
                cached[:, None] & channel_mask,
                other=0,
            ) + tl.load(
                values
                + local[:, None] * value_stride
                + head * width
                + channels[None, :],
                (visible & ~cached)[:, None] & channel_mask,
                other=0,
            )
            logits = tl.sum(k.to(tl.float32) * q[None, :], axis=1) * (width**-0.5)
            logits = tl.where(visible, logits, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(logits, axis=0))
            correction = tl.exp(maximum - next_maximum)
            probability = tl.exp(logits - next_maximum)
            numerator = numerator * correction + tl.sum(
                probability[:, None] * v.to(tl.float32), axis=0
            )
            denominator = denominator * correction + tl.sum(probability, axis=0)
            maximum = next_maximum
        tl.store(output + output_offset, numerator / denominator, channels < width)
        tl.store(lse + row_offset * heads + head, maximum + tl.log(denominator))
    else:
        tl.store(output + output_offset, 0, channels < width)
        tl.store(lse + row_offset * heads + head, 0)


@triton.jit(do_not_specialize=["table_stride"])
def _causal_mean(
    values,
    token_indices,
    sequences,
    prefixes,
    starts,
    destinations,
    valid,
    output,
    table_stride,
    value_stride: tl.constexpr,
    output_stride: tl.constexpr,
    window: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, column = tl.program_id(0), tl.program_id(1)
    destination = output + row.to(tl.int64) * output_stride + column
    if tl.load(valid + row):
        sequence = tl.load(sequences + row).to(tl.int64)
        prefix = tl.load(prefixes + row)
        start = tl.load(starts + row)
        position = prefix + row - start
        count = tl.minimum(position + 1, window)
        total = tl.full((BLOCK,), 0, tl.float32)
        for offset in range(0, count, BLOCK):
            past = position + 1 - count + offset + tl.arange(0, BLOCK)
            visible = past <= position
            slot = tl.load(
                token_indices + sequence * table_stride + past,
                visible & (past < prefix),
                other=0,
            ).to(tl.int64)
            current_slot = tl.load(
                destinations + start + past - prefix,
                visible & (past >= prefix),
                other=0,
            ).to(tl.int64)
            slot = tl.where(past < prefix, slot, current_slot)
            total += tl.load(values + slot * value_stride + column, visible, other=0)
        tl.store(destination, tl.sum(total, axis=0) / count)
    else:
        tl.store(destination, 0)


def scan(decay, write, initial, starts=None):
    rows, width = decay.shape
    output = torch.empty((rows, width), device=decay.device, dtype=torch.float32)
    if rows:
        seeds = (
            initial
            if initial.ndim == 2
            else initial[None].expand(rows, -1).contiguous()
        )
        if starts is None:
            starts = torch.zeros(rows, device=decay.device, dtype=torch.int64)
        valid = torch.ones(rows, device=decay.device, dtype=torch.bool)
        _scan_memory[(triton.cdiv(width, 8),)](
            decay, write, seeds, starts, valid, output, rows, width, 64, 8
        )
    return output


def local_attention(query, keys, values, history, window, layout=None):
    rows, heads, width = query.shape
    output = torch.empty_like(query)
    lse = torch.empty((rows, heads), device=query.device, dtype=torch.float32)
    if rows:
        retained = history.keys.shape[0]
        indices = torch.arange(retained, device=query.device, dtype=torch.int64)[None]
        zeros = torch.zeros(rows, device=query.device, dtype=torch.int64)
        prefixes = torch.full_like(zeros, retained)
        sequences, starts = zeros, zeros
        if layout is not None:
            indices, sequences, prefixes, starts = (
                layout.indices,
                layout.sequences,
                layout.prefixes,
                layout.starts,
            )
        valid = torch.ones(rows, device=query.device, dtype=torch.bool)
        _local_attention[(rows, heads)](
            query,
            keys,
            values,
            history.keys.contiguous(),
            history.values.contiguous(),
            indices,
            sequences,
            prefixes,
            starts,
            valid,
            output,
            lse,
            query.stride(0),
            keys.stride(0),
            values.stride(0),
            indices.shape[1],
            heads,
            width,
            window,
            64,
            triton.next_power_of_2(width),
        )
    return output, lse


def pool(raw_scores, history, window, layout=None):
    rows, columns = raw_scores.shape
    output = torch.empty_like(raw_scores)
    if rows:
        retained = history.shape[0]
        values = torch.cat((history, raw_scores))
        indices = torch.arange(retained, device=values.device, dtype=torch.int64)[None]
        zeros = torch.zeros(rows, device=values.device, dtype=torch.int64)
        prefixes = torch.full_like(zeros, retained)
        sequences, starts = zeros, zeros
        if layout is not None:
            indices, sequences, prefixes, starts = (
                layout.indices,
                layout.sequences,
                layout.prefixes,
                layout.starts,
            )
        destinations = torch.arange(
            retained, retained + rows, device=values.device, dtype=torch.int64
        )
        valid = torch.ones(rows, device=values.device, dtype=torch.bool)
        _causal_mean[(rows, columns)](
            values,
            indices,
            sequences,
            prefixes,
            starts,
            destinations,
            valid,
            output,
            indices.shape[1],
            columns,
            columns,
            window,
            min(128, triton.next_power_of_2(window)),
        )
    return output
