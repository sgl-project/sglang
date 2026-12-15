# SPDX-License-Identifier: Apache-2.0
"""Wan's XPU block fast paths, checked at the block level against the unfused path
they replace, and mounted only for quality tiers that allow them. Needs an Intel XPU."""

import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.attention import layer as attn_layer
from sglang.multimodal_gen.runtime.layers.attention.backends import sdpa as sdpa_backend
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import wanvideo
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=40, suite="extra-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="needs an XPU"
)


@contextmanager
def _wan_block_env():
    """Single-rank model parallel state and the attention patches a Wan block
    needs to be built and run outside a pipeline."""
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    with ExitStack() as stack:
        for name, value in (
            ("get_attn_backend", sdpa_backend.SDPABackend),
            ("get_compute_dtype", torch.bfloat16),
            ("_resolve_sp_attention_mode", ("ulysses", False)),
            ("_maybe_install_backend_autotune", None),
        ):
            stack.enter_context(patch.object(attn_layer, name, return_value=value))
        stack.enter_context(set_forward_context(0, None))
        yield


def _wan_block(dim=5120, heads=40):
    block = wanvideo.WanTransformerBlock(
        dim,
        1024,
        heads,
        qk_norm="rms_norm_across_heads",
        cross_attn_norm=True,
        eps=1e-6,
        supported_attention_backends=set(),
    ).to("xpu")
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, 0.02)
        # q/k norm weights near 1 keep the attention logits O(1), so a q/k mistake
        # shows in the block output instead of vanishing in a uniform softmax
        for norm in (block.norm_q, block.norm_k):
            norm.weight.normal_(1, 0.1)
    return block.to(torch.bfloat16)


def _wan_block_inputs(batch=1, seq=512, dim=5120):
    """x, (context, temb, freqs) as the block's positional args, and the rope
    cos/sin cache."""
    x = torch.randn(batch, seq, dim, device="xpu", dtype=torch.bfloat16)
    context = torch.randn(batch, 64, dim, device="xpu", dtype=torch.bfloat16)
    temb = torch.randn(batch, 6, dim, device="xpu")
    theta = torch.rand(seq, 64, device="xpu") * 50
    freqs = (theta.cos(), theta.sin())
    return x, (context, temb, freqs), torch.cat(freqs, dim=-1).contiguous()


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def _run_counting_fused(block, x, args, cache):
    with patch.object(
        wanvideo,
        "rmsnorm_interleaved_rope_qk",
        wraps=wanvideo.rmsnorm_interleaved_rope_qk,
    ) as fused_kernel:
        out = block(x, *args, rope_cos_sin_cache=cache)
    return out, fused_kernel.call_count


@torch.no_grad()
def test_fused_qk_norm_rope_is_lossless_only():
    """At quality="lossless" self-attention runs norm_q / norm_k + RoPE as one
    kernel, within bf16 rounding of the separate RMSNorms + RoPE (the fused sum of
    squares may flip single ulps); quality="exact" keeps the separate ops."""
    torch.manual_seed(0)
    with _wan_block_env():
        block = _wan_block()
        x, args, cache = _wan_block_inputs()
        toggle_quality_fusions([block], "lossless")
        fused, fused_calls = _run_counting_fused(block, x, args, cache)
        toggle_quality_fusions([block], "exact")
        separate, separate_calls = _run_counting_fused(block, x, args, cache)
    assert (fused_calls, separate_calls) == (1, 0)
    assert _rel_l2(fused, separate) < 1e-3


@torch.no_grad()
def test_fused_qk_norm_rope_env_switch_keeps_the_separate_ops(monkeypatch):
    """SGLANG_ENABLE_FUSED_QKNORM_ROPE=0 builds blocks on the separate q/k RMSNorms
    and RoPE, so the fused kernel can be ruled out when debugging."""
    monkeypatch.setenv("SGLANG_ENABLE_FUSED_QKNORM_ROPE", "0")
    torch.manual_seed(0)
    with _wan_block_env():
        block = _wan_block()
        toggle_quality_fusions([block], "lossless")
        _, fused_calls = _run_counting_fused(block, *_wan_block_inputs())
    assert fused_calls == 0


@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_chained_blocks_stay_close_to_blocks_one_by_one(batch):
    """At quality="lossless" each block hands its FFN residual to the next block's
    norm1 (the XPU fused residual-norm). Its LayerNorm of the unrounded sum is not
    bit-exact with blocks run one by one, but stays within bf16 rounding of them
    (relative L2 2.6e-3 over 3 blocks on Intel XPU). Batch 2 takes the native
    fallback, which computes in fp32; the chained blocks must still hand on bf16."""
    torch.manual_seed(1)
    with _wan_block_env():
        blocks = nn.ModuleList(_wan_block() for _ in range(3))
        toggle_quality_fusions([blocks], "exact")
        assert not any(block.chains_ffn_residual for block in blocks)
        toggle_quality_fusions([blocks], "lossless")
        assert all(block.chains_ffn_residual for block in blocks)
        x, args, cache = _wan_block_inputs(batch=batch)
        x = x * 4

        ref = x
        for block in blocks:
            ref = block(ref, *args, rope_cos_sin_cache=cache)

        hidden, residual = x, None
        for block in blocks[:-1]:
            hidden, residual = block(
                hidden,
                *args,
                rope_cos_sin_cache=cache,
                ffn_residual=residual,
                defer_ffn_residual=True,
            )
        out = blocks[-1](hidden, *args, rope_cos_sin_cache=cache, ffn_residual=residual)
    assert out.dtype == ref.dtype == torch.bfloat16
    assert _rel_l2(out, ref) < 1e-2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
