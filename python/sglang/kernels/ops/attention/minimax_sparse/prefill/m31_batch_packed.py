# SPDX-License-Identifier: Apache-2.0
"""Adapt SGLang's page metadata and the sequence-parallel handoff to packed prefill."""

from contextvars import ContextVar

import torch

from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

_PACK_OUT: ContextVar[torch.Tensor | None] = ContextVar("m31_pack_out", default=None)


def set_pack_out(buf: torch.Tensor):
    """Supply the destination of this call's sequence-parallel handoff."""
    _PACK_OUT.set(buf)


def clear_pack_out():
    _PACK_OUT.set(None)


class PrefillWorkspace:
    """Each microbatch reuses its page layout across its sparse layers."""

    def __init__(self):
        self.meta = None
        self.table = None


def _slab(k: Nvfp4Cache, v: Nvfp4Cache):
    """Only the contiguous MSA-v1 slab has the offsets used by the packer. A page
    holds K data, K scales, V data and V scales, each for all KV heads in turn."""
    first = k.payload
    n, heads = first.shape[:2]
    if n < 1 or first.data_ptr() % 16:
        return None
    expected = (
        (k.payload, 0, 64),
        (k.scales, 8192 * heads, 8),
        (v.payload, 9216 * heads, 64),
        (v.scales, 17408 * heads, 8),
    )
    for t, offset, dim in expected:
        if (
            t.dtype != torch.uint8
            or t.device != first.device
            or t.shape != (n, heads, 128, dim)
            or t.stride(0) != 18432 * heads
            or (heads > 1 and t.stride(1) != 128 * dim)
            or t.stride(2) != dim
            or t.stride(3) != 1
            or t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
            or t.data_ptr() != first.data_ptr() + offset
        ):
            return None
    return first.as_strided((n, 18432 * heads), (18432 * heads, 1))


def try_prefill(q, k, v, top, slots, which, seq, workspace: PrefillWorkspace, scale):
    from sglang.kernels.plugin_kernels.amd.ops import find_op

    ids, positions, start, req, pos, span = workspace.meta
    source = _slab(k, v)
    heads = k.payload.shape[1]
    if source is None or not (
        slots.dtype in (torch.int32, torch.int64)
        and slots.ndim == 2
        and slots.stride(1) == 1
        and seq.numel() >= 1
        and which.numel() == seq.numel()
        and all(
            t.is_contiguous()
            and t.dtype in (torch.int32, torch.int64)
            and t.device == q.device
            for t in (seq, which, req, pos)
        )
        and 0 < span <= 65536
        and span % 2 == 0
        and top.shape == (heads, q.size(0), 16)
        and top.dtype == torch.int32
        and top.stride(2) == 1
        and top.stride(1) == 16
        and q.device == slots.device == top.device == source.device
    ):
        return None

    pack, _ = find_op("attention.minimax_m31.nvfp4.pack_nvfp4_prefill")
    select, _ = find_op(
        "attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16"
    )
    if pack is None or select is None:
        return None
    if heads > 1:
        supports = getattr(select, "supports_nvfp4_sparse_prefill", None)
        if supports is None or not supports(q.shape[1], heads, 128, 16, 128):
            return None

    # The Gluon layout has two 64-token tiles per NVFP4 page.
    packed = torch.empty(
        (span // 2, 2 * heads, 128, 72), dtype=torch.uint8, device=q.device
    )
    pack(source, slots, which, seq, req, pos, out=packed)
    if workspace.table is None:
        pages = torch.arange(span // 2, dtype=torch.int32, device=start.device)
        workspace.table = start[:, None] // 2 + pages[None, :]

    dst = _PACK_OUT.get()
    if (
        dst is not None
        and heads == 1
        and dst.dtype == torch.uint8
        and dst.shape == (q.size(0), 2112)
        and dst.is_contiguous()
        and dst.device == q.device
    ):
        clear_pack_out()
    else:
        dst = None
    out = torch.empty_like(q) if dst is None else q
    select.nvfp4_sparse_prefill(
        q,
        packed,
        top,
        workspace.table,
        ids,
        positions,
        heads,
        scale,
        out,
        pack_out=dst,
        compute_dtype="fp16",
        lazy_rescale=True,
    )
    return out if dst is None else dst
