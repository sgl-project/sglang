# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/all_to_all/gfx950.py at f1fbbeaaf, on the unmerged facebookexperimental/triton#5744 branch (MIT); see kernels/README.md.
"""Intra-node all-to-all over xGMI peer pointers on gfx950: rank ``r`` pulls block ``r`` of every peer's input into
its output block ``p`` (``_pull``). Input and output blocks may each sit at any 16-byte multiple of each other, so a
caller can send a row range of a larger symmetric tensor and receive straight into a row range of another."""

from __future__ import annotations

import torch

from sglang.kernels.ops.communication.tlx_pull import pull


def all_to_all(x, workspace, out):
    if out is None:
        out = torch.empty_like(x)
    words = x[0].numel() * x.element_size() // 4
    if words:
        out_words = out.flatten(1).view(torch.int32)
        src = (workspace.offset(x) + workspace.rank * x.stride(0) * x.element_size()) // 4
        pull(workspace, out_words, words, src, out_words.stride(0))
    return out
