# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ERNIE-Image Hopper SM90 bit-exact fusions, GELU LUT, and GeGLU site."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.activation.activation import (
    _activation_rounding_table,
    gelu_and_mul_with_activation_rounding,
)
from sglang.kernels.ops.diffusion import (
    can_use_ernie_fused_geglu,
    can_use_ernie_gated_resnorm,
    ernie_fused_linear_geglu,
    ernie_gated_resnorm_raw,
    ernie_norm_modulate_raw,
    residual_gate_add,
    warmup_ernie_gated_resnorm,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.ernie_image import (
    ErnieImageSharedAdaLNBlock,
    _eager_norm_scale_shift,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] < 9,
    reason="Requires SM90+ CUDA GPU",
)


def _ensure_single_gpu_dist():
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


@pytest.mark.parametrize("hidden_dim", [2048, 4096])
@pytest.mark.parametrize("seq_len", [17, 128, 4128])
def test_ernie_gated_resnorm_bitexact(hidden_dim: int, seq_len: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    warmup_ernie_gated_resnorm(hidden_dim)

    norm = RMSNorm(hidden_dim, eps=1e-6).to(device=device, dtype=dtype)
    res = torch.randn((1, seq_len, hidden_dim), device=device, dtype=dtype)
    upd = torch.randn((1, seq_len, hidden_dim), device=device, dtype=dtype)
    gate = torch.randn((1, 1, hidden_dim), device=device, dtype=dtype)
    scale = torch.randn((1, 1, hidden_dim), device=device, dtype=dtype)
    shift = torch.randn((1, 1, hidden_dim), device=device, dtype=dtype)

    assert can_use_ernie_gated_resnorm(
        upd, norm.weight, scale, shift, residual=res, gate=gate
    )
    out, res_out = ernie_gated_resnorm_raw(
        res, upd, gate, norm.weight, scale, shift, norm.variance_epsilon
    )
    res_ref = residual_gate_add(res, upd, gate)
    out_ref = _eager_norm_scale_shift(norm, res_ref, scale, shift)
    assert torch.equal(res_out, res_ref)
    assert torch.equal(out, out_ref)

    out_n = ernie_norm_modulate_raw(
        res_ref, norm.weight, scale, shift, norm.variance_epsilon
    )
    assert torch.equal(out_n, out_ref)


def test_ernie_gated_resnorm_cuda_graph_and_guards():
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 4096
    warmup_ernie_gated_resnorm(dim)

    # Rejects unsupported dim (3072) and non-BF16 dtype.
    bad_x = torch.randn((1, 16, 3072), device=device, dtype=dtype)
    bad_w = torch.randn((3072,), device=device, dtype=dtype)
    bad_m = torch.randn((1, 1, 3072), device=device, dtype=dtype)
    assert not can_use_ernie_gated_resnorm(bad_x, bad_w, bad_m, bad_m)

    norm = RMSNorm(dim, eps=1e-6).to(device=device, dtype=dtype)
    res = torch.randn((1, 64, dim), device=device, dtype=dtype)
    upd = torch.randn((1, 64, dim), device=device, dtype=dtype)
    gate = torch.randn((1, 1, dim), device=device, dtype=dtype)
    scale = torch.randn((1, 1, dim), device=device, dtype=dtype)
    shift = torch.randn((1, 1, dim), device=device, dtype=dtype)

    out_ref, res_ref = ernie_gated_resnorm_raw(
        res, upd, gate, norm.weight, scale, shift, norm.variance_epsilon
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out, g_res = ernie_gated_resnorm_raw(
            res, upd, gate, norm.weight, scale, shift, norm.variance_epsilon
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_ref)
    assert torch.equal(g_res, res_ref)


def test_gelu_rounding_lut_exhaustive_bf16_bitexact():
    device = torch.device("cuda")
    all_bits = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.uint16)
    all_bf16 = all_bits.view(torch.bfloat16)
    up = torch.ones_like(all_bf16)
    inp = torch.cat([all_bf16, up], dim=-1).view(256, 512)

    tbl = _activation_rounding_table(inp, "gelu")
    assert tbl is not None
    out = gelu_and_mul_with_activation_rounding(inp)
    ref = (
        F.gelu(inp[:, :256].float(), approximate="none").to(torch.bfloat16)
        * inp[:, 256:]
    )
    non_nan = ~torch.isnan(ref)
    assert torch.equal(out[non_nan], ref[non_nan])


def test_ernie_fused_geglu_fp64_oracle_and_guards():
    cap = torch.cuda.get_device_capability()
    if cap != (9, 0):
        pytest.skip("SM90-only CuTe-DSL GeGLU site test")
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    k, n = 4096, 4096

    lin = nn.Linear(k, 2 * n, bias=False, device=device, dtype=dtype)
    nn.init.normal_(lin.weight, std=0.02)

    with torch.no_grad():
        # Below _MIN_M threshold (4096 < 8192) -> guard rejects cleanly.
        x_small = torch.randn((1, 4096, k), device=device, dtype=dtype)
        assert not can_use_ernie_fused_geglu(lin, x_small)

        # Above threshold (8192) -> guard accepts and beats two-pass FP64 error.
        x_big = torch.randn((1, 8192, k), device=device, dtype=dtype)
        assert can_use_ernie_fused_geglu(lin, x_big)
        y_fused = ernie_fused_linear_geglu(x_big, lin.weight)
        y_ref = gelu_and_mul_with_activation_rounding(lin(x_big))

        # Check FP64 oracle on a slice (first 256 rows) to keep test fast.
        xs = x_big[0, :256].double()
        gu64 = xs @ lin.weight.double().t()
        g64, u64 = gu64.chunk(2, dim=-1)
        y64 = F.gelu(g64, approximate="none") * u64
        rms_ref = (y_ref[0, :256].double() - y64).pow(2).mean().sqrt().item()
        rms_fused = (y_fused[0, :256].double() - y64).pow(2).mean().sqrt().item()
        assert rms_fused < rms_ref

        # Verify CUDA Graph capture & replay safety.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_graph = ernie_fused_linear_geglu(x_big, lin.weight)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_graph, y_fused)


def test_ernie_cross_block_deferred_residual_and_tail_slice_bitexact():
    _ensure_single_gpu_dist()
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim = 2048
    heads = 16
    head_dim = 128
    ffn = 4096
    img_len = 32
    txt_len = 16
    seq_len = img_len + txt_len

    blk0 = ErnieImageSharedAdaLNBlock(dim, heads, head_dim, ffn).to(
        device=device, dtype=dtype
    )
    blk1 = ErnieImageSharedAdaLNBlock(dim, heads, head_dim, ffn).to(
        device=device, dtype=dtype
    )
    for m in (blk0, blk1):
        for p in m.parameters():
            nn.init.normal_(p, std=0.02)
        m.eval()

    x = torch.randn((1, seq_len, dim), device=device, dtype=dtype)
    cos = torch.ones((seq_len, head_dim), device=device, dtype=dtype)
    sin = torch.zeros((seq_len, head_dim), device=device, dtype=dtype)
    rope_cache = torch.cat((cos, sin), dim=-1).contiguous()
    rope_pos = torch.arange(seq_len, device=device, dtype=torch.long)
    mods = [torch.randn((1, 1, dim), device=device, dtype=dtype) for _ in range(6)]

    with torch.no_grad(), set_forward_context(0, None):
        h0 = blk0(
            x,
            cos,
            sin,
            rope_cache,
            rope_pos,
            *mods,
            shared_rope_cos=cos,
            shared_rope_sin=sin,
        )
        ref_out = blk1(
            h0,
            cos,
            sin,
            rope_cache,
            rope_pos,
            *mods,
            shared_rope_cos=cos,
            shared_rope_sin=sin,
        )

        pending = blk0(
            x,
            cos,
            sin,
            rope_cache,
            rope_pos,
            *mods,
            shared_rope_cos=cos,
            shared_rope_sin=sin,
            defer_residual=True,
        )
        opt_out = blk1(
            x,
            cos,
            sin,
            rope_cache,
            rope_pos,
            *mods,
            shared_rope_cos=cos,
            shared_rope_sin=sin,
            pending_residual=pending,
            output_slice_len=img_len,
        )

    assert opt_out.shape == (1, img_len, dim)
    assert torch.equal(opt_out, ref_out[:, :img_len, :])
