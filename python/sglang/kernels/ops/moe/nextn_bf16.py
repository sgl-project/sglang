# SPDX-License-Identifier: Apache-2.0
"""SM103 BF16 NextN MoE. Emit deferred rows for fused all-reduce."""

from __future__ import annotations

import os

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.presets.glm53_flash import C1, TP8_C1, TP16_C1, log_dispatch_once


@cache_once
def _verify_layout(width: int) -> None:
    """Check the installed FlashInfer packing on CPU before relying on its row order."""
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    with torch.device("cpu"):
        gu = torch.empty((2 * width, 8192), dtype=torch.uint8)
        down = torch.empty((4096, 2 * width), dtype=torch.uint8)
        p13 = _maybe_get_cached_w3_w1_permute_indices(
            {}, gu, 128, is_gated_act_gemm=True
        )
        p2 = get_w2_permute_indices_with_cache({}, down, 128)
        row = torch.arange(4096)
        dst = (row & ~31) + (row & 3) * 8 + ((row & 31) >> 2)
        first = row[: 2 * width]
        interleaved = (first >> 1) + (first & 1) * width
        if not (
            torch.equal(p13[dst[: 2 * width]], interleaved) and torch.equal(p2[dst], row)
        ):
            raise RuntimeError("Unsupported FlashInfer BF16 MoE weight permutation")


@cache_once
def prepare_nextn_bf16(width=512):
    if width != 512 and not (TP8_C1 or TP16_C1):
        raise ValueError("Wide NextN shards require a TP8 or TP16 C1 profile")
    if width not in (512, 256, 128):
        raise ValueError("Expected a GLM-5.3-Flash TP4, TP8 or TP16 BF16 expert shard")
    _verify_layout(width)
    flags = ["--use_fast_math"]
    if width != 512 or os.environ.get("SGLANG_OPT_NEXTN_TP4_M1_SCHEDULE") == "1":
        flags.append("-DSGL_NEXTN_TP4_M1_SCHEDULE")
    if width != 512:
        flags.append(f"-DSGL_NEXTN_BF16_INTERMEDIATE={width}")
    return load_jit(
        "nextn_bf16_deferred" if width == 512 else f"nextn_bf16_deferred_i{width}",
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
        self.width = shared_w2.shape[1] if TP8_C1 or TP16_C1 else 512
        self.module = prepare_nextn_bf16(self.width)
        self.weights = w13, w2, shared_w13, shared_w2
        self.bias = bias
        self.scale = float(scale)

    def route(self, logits):
        m = 1 if C1 else logits.shape[0]
        ids = logits.new_empty((2 * m, 8), dtype=torch.int32)
        weights = logits.new_empty((m, 8))
        self.module.route(logits, self.bias, self.scale, ids, weights)
        return ids[:m], weights

    def __call__(self, x, logits):
        m = 1 if C1 else x.shape[0]
        ids = logits.new_empty((2 * m, 8), dtype=torch.int32)
        weights = logits.new_empty((m, 8))
        act = x.new_empty((9 * m, self.width))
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
        if C1:
            log_dispatch_once("nextn_bf16", __file__, width=self.width, rows=m)
            return out[:8], weights, ids[1], out[8:]
        return out[: 8 * m], weights, ids[m:].view(-1), out[8 * m :]
