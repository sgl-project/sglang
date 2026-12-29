# SPDX-License-Identifier: Apache-2.0
"""Accuracy, determinism, and CUDA graph tests for the SM120 NVFP4 Marlin-layout MoE."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe.nvfp4_moe_lowm_sm120 import nvfp4_moe_lowm_sm120
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("SM120 required", allow_module_level=True)

E, H, I, TOPK = 32, 2048, 512, 8
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _raw(n_out, n_in, gen):
    packed = torch.randint(
        0, 256, (E, n_out, n_in // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    scale = (
        torch.rand(E, n_out, n_in // 16, device="cuda", generator=gen) * 0.6 + 0.2
    ).to(torch.float8_e4m3fn)
    gscale = torch.rand(E, device="cuda", generator=gen) * 0.02 + 0.01
    return packed, scale, gscale


def _dequant(packed, scale, gscale, e):
    lut = torch.tensor(E2M1, device="cuda")
    p = packed[e]
    vals = torch.stack([lut[(p & 15).long()], lut[(p >> 4).long()]], -1).flatten(-2)
    return vals * scale[e].float().repeat_interleave(16, -1) * gscale[e]


@pytest.fixture(scope="module")
def layer():
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )

    gen = torch.Generator(device="cuda").manual_seed(0)
    w13, s13, g13 = _raw(2 * I, H, gen)
    w2, s2, g2 = _raw(H, I, gen)
    raw = tuple(t.clone() for t in (w13, s13, g13, w2, s2, g2))
    lay = torch.nn.Module()
    for name, t in (
        ("w13_weight", w13),
        ("w2_weight", w2),
        ("w13_weight_scale", s13),
        ("w2_weight_scale", s2),
        ("w13_weight_scale_2", g13),
        ("w2_weight_scale_2", g2),
    ):
        setattr(lay, name, torch.nn.Parameter(t, requires_grad=False))
    lay.moe_runner_config = SimpleNamespace(is_gated=True)
    lay.intermediate_size_per_partition = I
    lay.params_dtype = torch.bfloat16
    lay.quant_config = SimpleNamespace(group_size=16)
    prepare_moe_nvfp4_layer_for_marlin(lay)
    marlin = (
        lay.w13_weight,
        lay.w13_weight_scale,
        lay.w13_weight_scale_2,
        lay.w2_weight,
        lay.w2_weight_scale,
        lay.w2_weight_scale_2,
    )
    return marlin, raw


def _routes(tokens, shared, gen):
    first = torch.randperm(E, device="cuda", generator=gen)[:TOPK]
    rows = [first]
    for _ in range(tokens - 1):
        rest = torch.randperm(E, device="cuda", generator=gen)
        rest = rest[~torch.isin(rest, first[:shared])][: TOPK - shared]
        rows.append(torch.cat([first[:shared], rest]))
    ids = torch.stack(rows).to(torch.int32)
    weights = torch.softmax(torch.randn(tokens, TOPK, device="cuda", generator=gen), -1)
    return ids, weights


# 4 tokens takes the 16-warp gate_up, 5..8 the 8-warp one; shared experts give
# an expert more than one routed row.
@pytest.mark.parametrize("tokens,shared", [(2, 0), (4, 3), (5, 0), (8, 4)])
@torch.inference_mode()
def test_nvfp4_moe_lowm_matches_dequantized_reference(layer, tokens, shared):
    (w13, s13, g13, w2, s2, g2), (rw13, rs13, rg13, rw2, rs2, rg2) = layer
    gen = torch.Generator(device="cuda").manual_seed(10 * tokens + shared)
    x = (torch.randn(tokens, H, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ids, weights = _routes(tokens, shared, gen)

    out = nvfp4_moe_lowm_sm120(x, ids, weights, w13, s13, g13, w2, s2, g2)
    ref = torch.zeros(tokens, H, device="cuda")
    for m in range(tokens):
        for k in range(TOPK):
            e = int(ids[m, k])
            h = _dequant(rw13, rs13, rg13, e) @ x[m].float()
            a = torch.nn.functional.silu(h[:I]) * h[I:]
            ref[m] += weights[m, k] * (_dequant(rw2, rs2, rg2, e) @ a)
    # Marlin's own error against this reference is 0.6-1.5% of the max magnitude.
    assert (out.float() - ref).abs().max() <= 0.02 * ref.abs().max()
    assert torch.equal(
        nvfp4_moe_lowm_sm120(x, ids, weights, w13, s13, g13, w2, s2, g2), out
    )


# Expert id -1 (a padded token or a dropped route) must add zero and read no weights.
@pytest.mark.parametrize("tokens", [4, 8])
@torch.inference_mode()
def test_nvfp4_moe_lowm_dropped_routes(layer, tokens):
    (w13, s13, g13, w2, s2, g2), (rw13, rs13, rg13, rw2, rs2, rg2) = layer
    gen = torch.Generator(device="cuda").manual_seed(500 + tokens)
    x = (torch.randn(tokens, H, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ids, weights = _routes(tokens, 2, gen)
    ids[0, 3] = -1
    ids[-1] = -1
    out = nvfp4_moe_lowm_sm120(x, ids, weights, w13, s13, g13, w2, s2, g2)
    ref = torch.zeros(tokens, H, device="cuda")
    for m in range(tokens):
        for k in range(TOPK):
            e = int(ids[m, k])
            if e < 0:
                continue
            h = _dequant(rw13, rs13, rg13, e) @ x[m].float()
            a = torch.nn.functional.silu(h[:I]) * h[I:]
            ref[m] += weights[m, k] * (_dequant(rw2, rs2, rg2, e) @ a)
    assert torch.equal(out[-1], torch.zeros_like(out[-1]))
    assert (out.float() - ref).abs().max() <= 0.02 * ref.abs().max()


@torch.inference_mode()
def test_nvfp4_moe_lowm_cuda_graph(layer):
    (w13, s13, g13, w2, s2, g2), _ = layer
    gen = torch.Generator(device="cuda").manual_seed(99)
    x = (torch.randn(8, H, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ids, weights = _routes(8, 2, gen)
    expected = nvfp4_moe_lowm_sm120(x, ids, weights, w13, s13, g13, w2, s2, g2)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = nvfp4_moe_lowm_sm120(x, ids, weights, w13, s13, g13, w2, s2, g2)
    g.replay()
    assert torch.equal(captured, expected)


@pytest.mark.parametrize("cuda_graph", [False, True])
@torch.inference_mode()
def test_nvfp4_moe_paged_host_experts(layer, monkeypatch, cuda_graph):
    """SM120 NVFP4 dispatch must add the routes of paged experts read from host memory,
    and leave those experts in their GPU slots for the next step."""
    from sglang.kernels.ops.moe.paged_experts import (
        paged_experts_decide,
        paged_experts_host_device_pointer,
    )
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
    from sglang.srt.layers.quantization import unquant

    # Make the batch eligible for SM120 low-M dispatch.
    tokens, slots = 2, 16
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", tokens)
    marlin, raw = layer
    names = ("w13", "s13", "g13", "w2", "s2", "g2")
    # Every expert in pinned host memory; the GPU slots start with experts 0..15.
    store = HostExpertStore(
        {n: (tuple(t.shape[1:]), t.dtype) for n, t in zip(names, marlin)}, E
    )
    for n, t in zip(names, marlin):
        store.host[n].copy_(t.cpu())
    gpu = {n: t[:slots].clone() for n, t in zip(names, marlin)}
    i32 = dict(dtype=torch.int32, device="cuda")
    residency = dict(
        step=torch.zeros(1, **i32),
        slot_expert=torch.arange(slots, **i32),
        expert_slot=torch.full((E,), -1, **i32),
        slot_lastuse=torch.zeros(slots, **i32),
        src=torch.zeros(slots, **i32),
        dst=torch.zeros(slots, **i32),
        count=torch.zeros(1, **i32),
    )
    residency["expert_slot"][:slots] = residency["slot_expert"]
    info = torch.empty(0, device="cuda")
    info.info = tuple(
        dict(
            host_weight_address=paged_experts_host_device_pointer(store.host[w]),
            host_scales_address=paged_experts_host_device_pointer(store.host[s]),
            host_global_scale_address=paged_experts_host_device_pointer(store.host[g]),
            expert_slot=residency["expert_slot"],
            missing_expert_count=residency["count"],
        )
        for w, s, g in (names[:3], names[3:])
    )
    gen = torch.Generator(device="cuda").manual_seed(44)
    x = (torch.randn(tokens, H, device="cuda", generator=gen) * 0.5).bfloat16()
    weights = torch.softmax(torch.randn(tokens, TOPK, device="cuda", generator=gen), -1)
    gating = torch.zeros(tokens, E, device="cuda")
    ids = torch.arange(tokens * TOPK, **i32).view(tokens, TOPK)
    run_ids, run_weights = torch.empty_like(ids), torch.empty_like(weights)

    def step():
        paged_experts_decide(
            topk=ids.view(-1),
            topk_weights=weights.view(-1),
            run_ids=run_ids.view(-1),
            run_w=run_weights.view(-1),
            host_ids=True,
            **residency,
        )
        return fused_marlin_moe(
            hidden_states=x,
            w1=gpu["w13"],
            w2=gpu["w2"],
            w1_scale=gpu["s13"],
            w2_scale=gpu["s2"],
            w1_global_scale=gpu["g13"],
            w2_global_scale=gpu["g2"],
            gating_output=gating,
            topk_weights=run_weights,
            topk_ids=run_ids,
            num_bits=4,
            paged_expert_info=info,
        )

    # Resident experts only: compiles outside the capture and pages nothing in.
    out = step()
    if cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
    # 7 resident experts and 8 on the host; both tokens route host expert 16.
    ids.copy_(
        torch.tensor([[0, 1, 2, 3, 16, 17, 18, 19], [4, 5, 6, 16, 20, 21, 22, 23]])
    )
    ref = torch.zeros(tokens, H, device="cuda")
    for m, experts in enumerate(ids.tolist()):
        for k, e in enumerate(experts):
            gate, up = (_dequant(*raw[:3], e) @ x[m].float()).chunk(2)
            y = _dequant(*raw[3:], e) @ (torch.nn.functional.silu(gate) * up)
            ref[m] += weights[m, k] * y
    errors = []
    # The second pass finds every expert in the slot the first one paged it into.
    for missing in (8, 0):
        if cuda_graph:
            graph.replay()
        else:
            out = step()
        assert residency["count"].item() == missing
        errors.append(float((out.float() - ref).abs().max() / ref.abs().max()))
    assert max(errors) <= 0.02, errors


def test_dispatch_is_qwen_one_request(monkeypatch):
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
        _use_nvfp4_moe_lowm_sm120,
    )
    from sglang.srt.layers.quantization import unquant

    def eligible(tokens):
        x = torch.zeros((tokens, H), dtype=torch.bfloat16, device="cuda")
        return _use_nvfp4_moe_lowm_sm120(x)

    # DFLASH with 8 draft tokens: one request verifies 8 tokens.
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 8)
    assert eligible(2) and eligible(8)
    assert not eligible(1) and not eligible(16)
    # NEXTN with 4 draft tokens: 8 tokens are two requests.
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 4)
    assert eligible(4) and not eligible(8)
    # Off for non-Qwen models.
    monkeypatch.setattr(unquant, "_sm120_qwen_request_rows", 0)
    assert not eligible(4)


@pytest.mark.parametrize("tokens", [4, 8])
@torch.inference_mode()
def test_nvfp4_moe_lowm_all_dropped_routes(layer, tokens):
    """When every route is -1 (r.slots == 0), output must be zero with no uninitialized SMEM reads."""
    (w13, s13, g13, w2, s2, g2), _ = layer
    gen = torch.Generator(device="cuda").manual_seed(700 + tokens)
    x = (torch.randn(tokens, H, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.full((tokens, TOPK), -1, dtype=torch.int32, device="cuda")
    weights = torch.full((tokens, TOPK), 1.0 / TOPK, dtype=torch.float32, device="cuda")
    out = nvfp4_moe_lowm_sm120(x, ids, weights, w13, s13, g13, w2, s2, g2)
    assert torch.equal(out, torch.zeros_like(out))


def test_fake_fused_marlin_moe_accepts_paged_expert_info():
    import inspect

    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
        _fake_fused_marlin_moe,
        fused_marlin_moe,
    )

    assert list(inspect.signature(_fake_fused_marlin_moe).parameters) == list(
        inspect.signature(fused_marlin_moe).parameters
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
