# SPDX-License-Identifier: Apache-2.0
"""SM103 BF16 NextN MoE. Emit deferred rows for the TP4 fused all-reduce."""

from __future__ import annotations

import os

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _verify_layout() -> None:
    """Check the installed FlashInfer packing on CPU before relying on its row order."""
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    with torch.device("cpu"):
        gu = torch.empty((1024, 8192), dtype=torch.uint8)
        down = torch.empty((4096, 1024), dtype=torch.uint8)
        p13 = _maybe_get_cached_w3_w1_permute_indices(
            {}, gu, 128, is_gated_act_gemm=True
        )
        p2 = get_w2_permute_indices_with_cache({}, down, 128)
        row = torch.arange(4096)
        dst = (row & ~31) + (row & 3) * 8 + ((row & 31) >> 2)
        interleaved = (row[:1024] >> 1) + (row[:1024] & 1) * 512
        if not (
            torch.equal(p13[dst[:1024]], interleaved) and torch.equal(p2[dst], row)
        ):
            raise RuntimeError("Unsupported FlashInfer BF16 MoE weight permutation")


@cache_once
def prepare_nextn_bf16():
    _verify_layout()
    flags = ["--use_fast_math"]
    if os.environ.get("SGLANG_OPT_NEXTN_TP4_M1_SCHEDULE") == "1":
        flags.append("-DSGL_NEXTN_TP4_M1_SCHEDULE")
    return load_jit(
        "nextn_bf16_deferred",
        cuda_files=["moe/nextn_bf16.cuh"],
        cuda_wrappers=[
            ("route", "NextNBf16Kernel::route"),
            ("run", "NextNBf16Kernel::run"),
        ],
        extra_cuda_cflags=flags,
        cuda_arch_policy="specific",
    )


class NextNBf16MoE:
    """Use TRT-LLM's packed expert weights and unmodified shared linear weights.

    The router projection runs in SGLang. Dot products accumulate in FP32 in
    warp order, so BF16 outputs can differ from Tensor Core reductions.
    """

    def __init__(self, w13, w2, shared_w13, shared_w2, bias, scale):
        self.module = prepare_nextn_bf16()
        self.weights = w13, w2, shared_w13, shared_w2
        self.bias = bias
        self.scale = float(scale)

    def route(self, logits):
        m = logits.shape[0]
        ids = logits.new_empty((2 * m, 8), dtype=torch.int32)
        weights = logits.new_empty((m, 8))
        self.module.route(logits, self.bias, self.scale, ids, weights)
        return ids[:m], weights

    def __call__(self, x, logits):
        m = x.shape[0]
        ids = logits.new_empty((2 * m, 8), dtype=torch.int32)
        weights = logits.new_empty((m, 8))
        act = x.new_empty((9 * m, 512))
        out = x.new_empty((9 * m, 4096))
        self.module.run(
            x,
            logits,
            self.bias,
            self.scale,
            *self.weights,
            ids,
            weights,
            act,
            out,
        )
        return out[: 8 * m], weights, ids[m:].view(-1), out[8 * m :]
