"""Opt-in block-FP8 projection for a bf16 lm_head.

At decode the lm_head is often the largest single weight read of a step
(248320 x 2048 = 1.017 GB in bf16, and with speculative decoding it is read once
per draft step plus once per verify step). On memory-bound GPUs that read already
runs at ~90% of the bandwidth roof, so re-tiling cannot pay; halving the bytes can.

The weight is quantized block-wise [128, 128] (same block as an FP8 checkpoint),
activations per token group of the same K block, and the logits stay float32 so
the sampler sees the same dtype as the bf16 path.

Opt-in (``--quantize-lm-head-fp8`` or ``SGLANG_QUANTIZE_LM_HEAD_FP8=1``): it
changes the logits, so the checkpoint's own dtype stays the default.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

BLOCK_N = 128
BLOCK_K = 128
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_FP8_MIN = torch.finfo(torch.float8_e4m3fn).min


def per_block_cast(
    w: torch.Tensor,
    block_n: int = BLOCK_N,
    block_k: int = BLOCK_K,
    row_chunk: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric block-wise FP8 cast of a 2-D weight, in the layout the kernel wants.

    Rows are cast a chunk at a time: a float32 copy of a 248k x 2048 head is 2 GB,
    which the caching allocator would keep reserved for the rest of the process.
    """
    n, k = w.shape
    scale = torch.empty(
        n // block_n, k // block_k, dtype=torch.float32, device=w.device
    )
    q = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=w.device)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        wb = w[r0:r1].view(-1, block_n, k // block_k, block_k).float()
        amax = wb.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
        s = amax / _FP8_MAX
        scale[r0 // block_n : r1 // block_n] = s.view(-1, k // block_k)
        q[r0:r1] = (
            (wb / s).clamp(_FP8_MIN, _FP8_MAX).view(r1 - r0, k).to(torch.float8_e4m3fn)
        )
        del wb
    return q, scale


def per_token_group_cast(
    x: torch.Tensor, block_k: int = BLOCK_K
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token-group FP8 cast of the activations."""
    x = x.reshape(-1, x.shape[-1])
    m, k = x.shape
    xg = x.view(m, k // block_k, block_k).float()
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / _FP8_MAX
    q = (xg / scale).clamp(_FP8_MIN, _FP8_MAX)
    return q.view(m, k).to(torch.float8_e4m3fn), scale.view(m, k // block_k)


class LmHeadFp8Method:
    """Quantization method object the logits processor calls as ``apply(layer, x, bias)``."""

    def __init__(self, block_n: int = BLOCK_N, block_k: int = BLOCK_K) -> None:
        self.block_n = block_n
        self.block_k = block_k

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.gemm import fp8_kernel

        in_shape = x.shape
        x = x.reshape(-1, in_shape[-1]).contiguous()
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        xq, xs = per_token_group_cast(x, self.block_k)
        out = fp8_kernel.w8a8_block_fp8_matmul_triton(
            xq,
            layer.weight,
            xs,
            layer.weight_scale,
            [self.block_n, self.block_k],
            output_dtype=torch.float32,
        )
        if bias is not None:
            out = out + bias
        return out.view(*in_shape[:-1], out.shape[-1])


def lm_head_fp8_enabled() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec

    if envs.SGLANG_QUANTIZE_LM_HEAD_FP8.get():
        return True
    return bool(getattr(get_exec().features, "quantize_lm_head_fp8", False))


def maybe_quantize_lm_head_fp8(
    model: torch.nn.Module, is_draft_worker: bool = False
) -> int:
    """Quantize every bf16 ``ParallelLMHead`` of ``model`` in place.

    Draft workers are skipped: a draft head that shares the target module inherits
    the target's quantization, and a dedicated one keeps the dtype its checkpoint
    ships (the flag is documented for the target head).

    Modules that share one weight tensor share one FP8 copy. Returns the number of
    modules rewritten (0 when the flag is off or the shape/dtype is unsupported).
    """
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    if is_draft_worker or not lm_head_fp8_enabled():
        return 0

    cache = {}
    done = 0
    for _, module in model.named_modules():
        if not isinstance(module, ParallelLMHead):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.dtype == torch.float8_e4m3fn:
            continue
        if weight.dtype != torch.bfloat16 or weight.dim() != 2:
            logger.warning(
                "quantize-lm-head-fp8: skipping lm_head with dtype %s shape %s",
                weight.dtype,
                tuple(weight.shape),
            )
            continue
        n, k = weight.shape
        if n % BLOCK_N or k % BLOCK_K:
            logger.warning(
                "quantize-lm-head-fp8: skipping lm_head shape %s (needs multiples of %d)",
                (n, k),
                BLOCK_N,
            )
            continue
        key = weight.data_ptr()
        if key not in cache:
            cache[key] = per_block_cast(weight.data, BLOCK_N, BLOCK_K)
        q, scale = cache[key]
        module.weight = torch.nn.Parameter(q, requires_grad=False)
        module.weight_scale = scale
        module.quant_method = LmHeadFp8Method(BLOCK_N, BLOCK_K)
        done += 1

    if done:
        gc.collect()
        torch.cuda.empty_cache()
        logger.info(
            "quantize-lm-head-fp8: rewrote %d lm_head module(s) as block-FP8 [%d, %d]",
            done,
            BLOCK_N,
            BLOCK_K,
        )
    return done
