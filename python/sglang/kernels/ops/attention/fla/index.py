# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/index.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import numpy as np
import torch
import triton

from sglang.kernels.ops.attention.fla.utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    if torch.compiler.is_compiling():
        cu_seqlens = cu_seqlens.to(torch.int64)
    return cu_seqlens[1:] - cu_seqlens[:-1]


def prepare_chunk_tables_from_lens(
    seq_lens: list[int], *, chunk_size: int, cu_seqlens: torch.Tensor, pin_memory: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sequence-major (sequence, chunk) pairs and offsets in one host copy."""
    lengths = np.asarray(seq_lens, dtype=np.int64)
    counts = (lengths + chunk_size - 1) // chunk_size
    num_chunks = int(counts.sum())
    split = 2 * num_chunks
    host = torch.empty(
        split + len(seq_lens) + 1,
        dtype=cu_seqlens.dtype,
        device="cpu",
        pin_memory=pin_memory,
    )
    data = host.numpy()
    pairs = data[:split].reshape(-1, 2)
    offsets = data[split:]
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    pairs[:, 0] = np.repeat(np.arange(len(seq_lens)), counts)
    pairs[:, 1] = np.arange(num_chunks) - offsets[pairs[:, 0]]
    packed = host.to(cu_seqlens.device, non_blocking=True)
    return packed[:split].view(-1, 2), packed[split:]


@tensor_cache
def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    max_num_chunks: int | None = None,
) -> torch.LongTensor:
    if max_num_chunks is None and not torch.compiler.is_compiling():
        # Faster than the tensor-op table below for batches of a few sequences.
        chunk_counts = triton.cdiv(prepare_lens(cu_seqlens), chunk_size).tolist()
        if not chunk_counts:
            # An empty batch has no chunks, and torch.cat would reject the empty list.
            return cu_seqlens.new_empty((0, 2))
        indices = torch.cat([torch.arange(n) for n in chunk_counts])
        # Number chunks by sequence, so zero-length sequences keep their ids.
        seq_ids = torch.repeat_interleave(
            torch.arange(len(chunk_counts)),
            torch.tensor(chunk_counts, dtype=torch.long),
            output_size=indices.numel(),
        )
        return torch.stack([seq_ids, indices], 1).to(cu_seqlens)

    chunks_per_sequence = triton.cdiv(prepare_lens(cu_seqlens), chunk_size)
    index_dtype = torch.int64 if torch.compiler.is_compiling() else cu_seqlens.dtype
    chunk_offsets = torch.nn.functional.pad(
        chunks_per_sequence.cumsum(0, dtype=index_dtype), (1, 0)
    )
    if max_num_chunks is not None and torch.compiler.is_compiling():
        chunk_slots = torch.arange(
            max_num_chunks,
            dtype=index_dtype,
            device=cu_seqlens.device,
        )
        sequence_indices = (chunk_slots[:, None] >= chunk_offsets[None, 1:]).sum(dim=1)
        sequence_indices = sequence_indices.clamp(max=chunks_per_sequence.shape[0] - 1)
        chunk_indices = chunk_slots - chunk_offsets[sequence_indices]
        return torch.stack((sequence_indices, chunk_indices), dim=1).to(
            cu_seqlens.dtype
        )

    if max_num_chunks is not None:
        num_chunks = int(chunks_per_sequence.sum())
        torch._check_is_size(num_chunks)
        torch._check(num_chunks <= max_num_chunks)
        padding = max_num_chunks - num_chunks
        repeat_counts = chunks_per_sequence
        repeat_counts = torch.cat(
            (
                repeat_counts[:-1],
                repeat_counts[-1:] + padding,
            )
        )
        output_size = max_num_chunks
    else:
        num_chunks = int(chunks_per_sequence.sum())
        torch._check_is_size(num_chunks)
        repeat_counts = chunks_per_sequence
        output_size = num_chunks
    sequence_indices = torch.repeat_interleave(
        torch.arange(
            chunks_per_sequence.shape[0],
            dtype=cu_seqlens.dtype,
            device=cu_seqlens.device,
        ),
        repeat_counts,
        output_size=output_size,
    )
    chunk_indices = (
        torch.arange(output_size, dtype=cu_seqlens.dtype, device=cu_seqlens.device)
        - chunk_offsets[sequence_indices]
    )
    return torch.stack(
        (sequence_indices, chunk_indices),
        dim=1,
    ).to(cu_seqlens.dtype)


@tensor_cache
def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor, chunk_size: int
) -> torch.LongTensor:
    return torch.cat(
        [cu_seqlens.new_zeros(1), triton.cdiv(prepare_lens(cu_seqlens), chunk_size)]
    ).cumsum(-1)
