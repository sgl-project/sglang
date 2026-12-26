# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM90 NVLink 3-stage pipelined TP partials and H3 cross-block norm fusion."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    MINIMAX_H3_NORM_MODULATE,
    indexed_gate_bf16_,
    indexed_gate_rmsnorm_scale_shift_,
)
from sglang.kernels.ops.diffusion.common.partial_sum import (
    PartialSum,
    PipelinedPartialSum,
    split_partials,
    wait_partials,
)
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    _nvlink_push_chunk_bounds,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3DiTBlock,
    _modulate_gate,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def test_nvlink_push_chunk_bounds():
    assert _nvlink_push_chunk_bounds(0) is None
    assert _nvlink_push_chunk_bounds(575) is None
    assert _nvlink_push_chunk_bounds(576) == ((0, 192), (192, 384), (384, 576))
    # Production H3 4-GPU TP2xU2 shape: exact 192-row aligned 3-way split
    assert _nvlink_push_chunk_bounds(18880) == (
        (0, 6336),
        (6336, 12672),
        (12672, 18880),
    )
    for rows in (576, 600, 1024, 3072, 9440, 18880, 18944, 37760):
        bounds = _nvlink_push_chunk_bounds(rows)
        assert bounds is not None and len(bounds) == 3
        assert bounds[0][0] == 0 and bounds[-1][1] == rows
        assert bounds[0][1] == bounds[1][0] and bounds[1][1] == bounds[2][0]
        assert bounds[0][1] % 192 == 0 and (bounds[1][1] - bounds[1][0]) % 192 == 0


def test_pipelined_partial_sum_contract():
    a = torch.ones(16, 8)
    b = torch.full((16, 8), 2.0)
    calls = []
    p = PipelinedPartialSum(
        a,
        b,
        split_row=10,
        wait_first=lambda: calls.append("first"),
        wait_rest=lambda: calls.append("rest"),
    )
    assert isinstance(p, PartialSum)
    m, t = p
    assert m is a and t is b
    # split_partials is pure inspection (does not wait)
    assert split_partials(p) == (a, b)
    assert calls == []
    # wait_partials / reduce synchronize before reading
    wait_partials(p)
    assert calls == ["rest"]
    out = p.reduce()
    assert calls == ["rest", "rest"]
    assert torch.equal(out, torch.full((16, 8), 3.0))


@requires_cuda
@pytest.mark.parametrize(
    ("rows", "dim", "split"), [(512, 5376, 320), (1024, 1024, 640)]
)
def test_pipelined_epilogue_kernels_bitexact(rows: int, dim: int, split: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn(rows, dim, dtype=torch.bfloat16, device=device)
    mine = torch.randn(rows, dim, dtype=torch.bfloat16, device=device) * 0.1
    theirs = torch.randn(rows, dim, dtype=torch.bfloat16, device=device) * 0.1
    gate = torch.randn(8, dim, dtype=torch.bfloat16, device=device) * 0.1
    weight = torch.randn(dim, dtype=torch.bfloat16, device=device)
    shift = torch.randn(8, dim, dtype=torch.bfloat16, device=device) * 0.1
    scale = torch.randn(8, dim, dtype=torch.bfloat16, device=device) * 0.1
    indices = torch.randint(0, 8, (rows,), dtype=torch.int32, device=device)

    # 1. indexed_gate_rmsnorm_scale_shift_ bit-exactness
    events = []
    p = PipelinedPartialSum(
        mine,
        theirs,
        split_row=split,
        wait_first=lambda: events.append("first"),
        wait_rest=lambda: events.append("rest"),
    )
    x_ref, x_pipe = x.clone(), x.clone()
    y_ref = indexed_gate_rmsnorm_scale_shift_(
        x_ref, gate, PartialSum(mine, theirs), weight, shift, scale, indices, 1e-6
    )
    y_pipe = indexed_gate_rmsnorm_scale_shift_(
        x_pipe, gate, p, weight, shift, scale, indices, 1e-6
    )
    assert events == ["first", "rest"]
    assert torch.equal(x_pipe, x_ref)
    assert torch.equal(y_pipe, y_ref)

    # 2. indexed_gate_bf16_ bit-exactness
    events.clear()
    p2 = PipelinedPartialSum(
        mine,
        theirs,
        split_row=split,
        wait_first=lambda: events.append("first"),
        wait_rest=lambda: events.append("rest"),
    )
    x_ref2, x_pipe2 = x.clone(), x.clone()
    indexed_gate_bf16_(x_ref2, gate, PartialSum(mine, theirs), indices)
    indexed_gate_bf16_(x_pipe2, gate, p2, indices)
    assert events == ["first", "rest"]
    assert torch.equal(x_pipe2, x_ref2)

    # 3. _modulate_gate FP32 gate fallback waits safely via reduce()
    events.clear()
    p3 = PipelinedPartialSum(
        mine,
        theirs,
        split_row=split,
        wait_first=lambda: events.append("first"),
        wait_rest=lambda: events.append("rest"),
    )
    out_ref3 = _modulate_gate(
        x.clone(), gate.float(), PartialSum(mine, theirs), indices, dtype=torch.bfloat16
    )
    out_pipe3 = _modulate_gate(
        x.clone(), gate.float(), p3, indices, dtype=torch.bfloat16
    )
    assert events == ["rest"]
    assert torch.equal(out_pipe3, out_ref3)


@requires_cuda
@torch.no_grad()
def test_minimax_h3_cross_block_mlp_gate_norm1_bitexact():
    torch.manual_seed(7)
    device = torch.device("cuda")
    arch = MiniMaxH3DiTArchConfig(
        num_layers=2,
        hidden_size=512,
        num_attention_heads=4,
        attention_head_dim=128,
        ffn_hidden_size=1024,
        time_embed_hidden_size=512,
        adaln_out_features=6 * 512 * 3,
    )
    blocks = torch.nn.ModuleList(
        [
            MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{i}", layer_index=i)
            for i in range(2)
        ]
    ).to(device=device, dtype=torch.bfloat16)
    for p in blocks.parameters():
        p.normal_(mean=0.0, std=0.02)

    tokens = 64
    x = torch.randn(tokens, 512, dtype=torch.bfloat16, device=device)
    adaln_in = torch.randn(2, arch.time_embed_dim, dtype=torch.bfloat16, device=device)
    indices = torch.randint(0, 4, (tokens,), dtype=torch.int32, device=device)
    cos_sin = torch.randn(tokens, 96, dtype=torch.float32, device=device)
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    common = dict(
        adaln_input=adaln_in,
        combined_indices=indices,
        rope_cache=(cos_sin, positions),
        cu_seqlens=cu,
        cu_seqlens_host=(0, tokens),
        max_seqlen=tokens,
    )

    # Under quality="exact" (unmounted), _can_accept_deferred_gate_norm1 is False.
    assert not blocks[1]._can_accept_deferred_gate_norm1()

    # Mounted (quality="lossless"): deferred cross-block matches sequential bit-for-bit.
    MINIMAX_H3_NORM_MODULATE.mount(blocks)
    try:
        assert blocks[1]._can_accept_deferred_gate_norm1()
        h_seq = blocks[0](x.clone(), **common)
        h_seq = blocks[1](h_seq, **common)

        res0, pending = blocks[0](x.clone(), defer_mlp_gate=True, **common)
        h_fused = blocks[1](res0, pending_mlp_gate=pending, **common)
        assert torch.equal(h_fused, h_seq)

        # Cache-DiT guard disables deferred acceptance
        blocks[1].preserve_input_for_cache_dit = True
        assert not blocks[1]._can_accept_deferred_gate_norm1()
        blocks[1].preserve_input_for_cache_dit = False
    finally:
        MINIMAX_H3_NORM_MODULATE.unmount(blocks)
