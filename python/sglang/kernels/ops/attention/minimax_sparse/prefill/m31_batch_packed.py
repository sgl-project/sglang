# SPDX-License-Identifier: Apache-2.0
"""Adapt TP4 page metadata and the sequence-parallel handoff to packed prefill."""

from contextvars import ContextVar

import torch

_PACK_OUT: ContextVar[torch.Tensor | None] = ContextVar("m31_pack_out", default=None)


def set_pack_out(buf: torch.Tensor):
    """Supply the destination of this call's sequence-parallel handoff."""
    _PACK_OUT.set(buf)


def clear_pack_out():
    _PACK_OUT.set(None)


class PrefillWorkspace:
    """Each microbatch reuses its page layout across its sparse layers."""

    def __init__(self, attention):
        self.attention = attention
        self.meta = None
        self.table = None


def try_prefill(q, k, v, top, slots, which, seq, workspace: PrefillWorkspace, scale):
    dst = _PACK_OUT.get()
    out = workspace.attention(
        q, k, v, top, slots, which, seq, workspace, scale, dst=dst
    )
    if dst is not None and out is dst:
        clear_pack_out()
    return out
