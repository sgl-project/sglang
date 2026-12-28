# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Beam scoring, catalog selection and request-owned selection snapshots."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _beam_lse_shift_exp(
    logits,
    maxima,
    output,
    row_stride,
    columns: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * block + tl.arange(0, block)
    x = tl.load(logits + row * row_stride + cols, cols < columns, 0.0)
    maximum = tl.load(maxima + row)
    value = libdevice.exp(x.to(tl.float32) - maximum)
    tl.store(output + row * columns + cols, value, cols < columns)


def beam_logsumexp(logits: torch.Tensor) -> torch.Tensor:
    """Row logsumexp on CUDA [rows, vocab], retaining PyTorch's FP32 reduction order."""
    rows, columns = logits.shape
    if not logits.numel() or logits.stride(1) != 1:
        return torch.logsumexp(logits.float(), dim=-1, keepdim=True)
    maxima = torch.amax(logits, dim=-1, keepdim=True)
    maxima.masked_fill_(maxima.abs() == float("inf"), 0)
    terms = torch.empty((rows, columns), dtype=torch.float32, device=logits.device)
    _beam_lse_shift_exp[(rows, triton.cdiv(columns, 1024))](
        logits,
        maxima,
        terms,
        logits.stride(0),
        columns,
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    output = terms.sum(dim=-1, keepdim=True)
    return output.log_().add_(maxima)


@triton.jit
def _gather_catalog_logits(
    logits,
    nodes,
    offsets,
    tokens,
    packed,
    row_stride,
    token_stride,
    columns: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    node = tl.load(nodes + row)
    start = tl.load(offsets + node)
    count = (tl.load(offsets + node + 1) - start).to(tl.int32)
    for col in range(0, count, block):
        i = col + tl.arange(0, block)
        token = tl.load(tokens + start + i, i < count, 0)
        x = tl.load(logits + row * row_stride + token * token_stride, i < count, 0.0)
        tl.store(packed + row * columns + i, x.to(tl.float32), i < count)


@triton.jit
def _catalog_terms_and_tokens(
    packed,
    nodes,
    offsets,
    tokens,
    scores,
    indices,
    terms,
    selected,
    columns: tl.constexpr,
    vocab: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    node = tl.load(nodes + row)
    start = tl.load(offsets + node)
    count = (tl.load(offsets + node + 1) - start).to(tl.int32)
    maximum = tl.load(scores + row * width)
    # Retain the original vocabulary positions for PyTorch's FP32 reduction.
    for col in range(0, count, block):
        i = col + tl.arange(0, block)
        token = tl.load(tokens + start + i, i < count, 0)
        x = tl.load(packed + row * columns + i, i < count, 0.0)
        tl.store(terms + row * vocab + token, libdevice.exp(x - maximum), i < count)
    for col in range(0, width, block):
        i = col + tl.arange(0, block)
        index = tl.load(indices + row * width + i, i < width, 0)
        # Padding has score -inf and no corresponding catalog edge.
        token = tl.load(tokens + start + index, (i < width) & (index < count), 0)
        tl.store(selected + row * width + i, token, i < width)


def catalog_topk_logprobs(pieces, nodes, offsets, tokens, max_children, width):
    """Rank legal children of CUDA beam rows from separate leader and tail logits."""
    rows = nodes.numel()
    columns = max(width, max_children)
    vocab = pieces[0].shape[1]
    packed = torch.full(
        (rows, columns), -torch.inf, dtype=torch.float32, device=nodes.device
    )
    start = 0
    for logits in pieces:
        n = logits.shape[0]
        if n:
            _gather_catalog_logits[(n,)](
                logits,
                nodes[start:],
                offsets,
                tokens,
                packed[start:],
                logits.stride(0),
                logits.stride(1),
                columns,
                128,
                num_warps=2,
            )
            start += n

    scores, indices = torch.topk(packed, width, dim=-1)
    terms = torch.zeros((rows, vocab), dtype=torch.float32, device=nodes.device)
    selected = torch.empty_like(indices)
    _catalog_terms_and_tokens[(rows,)](
        packed,
        nodes,
        offsets,
        tokens,
        scores,
        indices,
        terms,
        selected,
        columns,
        vocab,
        width,
        128,
        num_warps=2,
        enable_fp_fusion=False,
    )
    log_norm = terms.sum(dim=-1, keepdim=True).log_().add_(scores[:, :1])
    return scores - log_norm, selected


@triton.jit
def _snapshot_selection_kernel(
    tokens,
    parents,
    scores,
    prefix,
    owned_ids,
    owned_scores,
    owned_prefix,
    width: tl.constexpr,
    prefix_width: tl.constexpr,
    block: tl.constexpr,
):
    rows = tl.program_id(0) * block + tl.arange(0, block)
    valid = rows < width
    tl.store(owned_ids + rows, tl.load(tokens + rows, valid, 0), valid)
    tl.store(owned_ids + width + rows, tl.load(parents + rows, valid, 0), valid)
    tl.store(owned_scores + rows, tl.load(scores + rows, valid, 0), valid)
    for column in tl.static_range(prefix_width):
        offset = rows * prefix_width + column
        tl.store(owned_prefix + offset, tl.load(prefix + offset, valid, 0), valid)


def snapshot_selection(tokens, parents, scores, prefix=None):
    width = tokens.numel()
    ids = torch.empty((2, width), dtype=tokens.dtype, device=tokens.device)
    owned_scores = torch.empty_like(scores)
    owned_prefix = None if prefix is None else torch.empty_like(prefix)
    _snapshot_selection_kernel[(triton.cdiv(width, 256),)](
        tokens,
        parents,
        scores,
        prefix if prefix is not None else ids,
        ids,
        owned_scores,
        owned_prefix if owned_prefix is not None else ids,
        width=width,
        prefix_width=0 if prefix is None else prefix.shape[1],
        block=256,
    )
    return ids, owned_scores, owned_prefix
