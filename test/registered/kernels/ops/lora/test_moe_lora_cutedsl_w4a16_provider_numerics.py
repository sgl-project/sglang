"""The W4A16 NVFP4 provider on FlashInfer's CuTe DSL grouped GEMM: nightly matrix
(all rungs, ReLU2, graph replay with new routings, and LoRA runner plans). The
PR-gate stage smoke lives in test_moe_lora_cutedsl_w4a16_smoke.py."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
from sglang.srt.lora.moe.base_gemm_provider.base import expected_rows_per_expert
from sglang.srt.lora.moe.base_gemm_provider.cutedsl_w4a16 import (
    _TILE_LADDER,
    tactic_for,
)
from sglang.srt.lora.moe.plan import resolve_plans
from sglang.srt.lora.moe.quant_info import MoeLoraNvFp4A16QuantInfo
from sglang.srt.lora.moe.runner import MoeLoraBatch
from sglang.srt.lora.utils import Phase
from sglang.srt.lora.workspace import LoraWorkspace
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.moe_lora import check_marlin_lora_replay, rel_l2
from sglang.test.quant_ref_utils import quantize_nvfp4_static_ref

# SM100 only (tcgen05 MMA with in-kernel NVFP4 decode); one GPU of the 4-gpu-b200 pool.
register_cuda_ci(est_time=60, stage="nightly", runner_config="4-gpu-b200")

_E = 4
_H = 512
_I = 256
_TOPK = 2
# One BF16 rounding of an FP32 accumulation: 2^-9 relative at most, 1.7e-3 measured.
_STAGE_TOL = 3e-3


def _skip_unless_sm100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the W4A16 CuTe DSL grouped GEMM needs SM100")


def _rand(gen, *shape, scale=0.05):
    return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).cuda()


def _quantize(w13, w2):
    """Packed NVFP4 weights with per-expert global scales, and their FP32 values."""
    fields, dequant = {}, []
    for name, w in (("w13", w13), ("w2", w2)):
        gs = (w.float().abs().amax(dim=(1, 2)) / (448.0 * 6.0)).clamp(min=1e-12)
        q, scale, w_eff = quantize_nvfp4_static_ref(w, gs)
        fields[name] = (q, scale, gs)
        dequant.append(w_eff)
    return fields, dequant


def _quant_info(fields, *, top_k=_TOPK, num_experts=None):
    (w13, w13_scale, w13_gs), (w2, w2_scale, w2_gs) = fields["w13"], fields["w2"]
    return MoeLoraNvFp4A16QuantInfo(
        w13_weight=w13,
        w13_scale=w13_scale,
        w2_weight=w2,
        w2_scale=w2_scale,
        elements_per_byte=2,
        num_local_experts=w2.shape[0],
        num_experts=w2.shape[0] if num_experts is None else num_experts,
        intermediate_size=w2.shape[2] * 2,
        hidden_size=w2.shape[1],
        w13_global_scale=w13_gs,
        w2_global_scale=w2_gs,
        top_k=top_k,
    )


def _provider(fields, **kwargs):
    with get_context().override_server_args():
        return select_provider_cls("route_major", "nvfp4", "cutedsl_w4a16")(
            _quant_info(fields, **kwargs)
        )


def _topk_ids(gen, tokens, experts=_E, top_k=_TOPK, holes=0):
    ids = torch.stack(
        [torch.randperm(experts, generator=gen)[:top_k] for _ in range(tokens)]
    ).to(torch.int32)
    if holes:
        ids.view(-1)[torch.randperm(ids.numel(), generator=gen)[:holes]] = -1
    return ids.cuda()


# One token count per ladder rung, by the rule the provider applies.
def _tokens_per_rung():
    cases, seen = [], set()
    for tokens in (1, 3, 24, 50, 120, 150, 400):
        row_tile = tactic_for(expected_rows_per_expert(tokens * _TOPK, _E))[0][1]
        if row_tile not in seen:
            seen.add(row_tile)
            cases.append(tokens)
    assert seen == {rung[1] for rung in _TILE_LADDER}
    return cases


@pytest.mark.parametrize("slices", [2, 1], ids=["gated", "relu2"])
def test_w4a16_gateup_and_down_match_reference(slices):
    _skip_unless_sm100()
    gen = torch.Generator(device="cpu").manual_seed(31)
    fields, (w13_eff, w2_eff) = _quantize(
        _rand(gen, _E, slices * _I, _H), _rand(gen, _E, _H, _I)
    )
    provider = _provider(fields)
    assert provider.gate_up_slices == slices

    for tokens in _tokens_per_rung():
        for holes in (0, 1 if tokens == 1 else 3):
            hidden = _rand(gen, tokens, _H, scale=0.5)
            topk_ids = _topk_ids(gen, tokens, holes=holes)
            state = provider.prepare(hidden, topk_ids, _TOPK)
            flat_ids = topk_ids.flatten()
            live = torch.nonzero(flat_ids >= 0, as_tuple=True)[0]
            rows = state.pair_to_row[live].long()
            assert torch.equal(state.pair_to_row < 0, flat_ids < 0)
            assert (
                rows.unique().numel() == live.numel() and int(rows.max()) < state.rows
            )
            experts, pair_tokens = flat_ids[live].long(), (live // _TOPK).long()
            padding = torch.ones(state.rows, dtype=torch.bool, device="cuda")
            padding[rows] = False
            row_tile = state.tactic[0][1]
            # FlashInfer 0.7.8 (flashinfer#10108) writes live-tile padding with
            # whole-tile TMA stores for N >= 64; N < 64 still uses predicated stores.
            untouched = (
                padding
                if row_tile < 64
                else torch.arange(state.rows, device="cuda")
                >= int(state.num_tiles.item()) * row_tile
            )
            assert untouched.any()

            gateup = torch.full(
                provider.gateup_out_shape(state), float("nan"), dtype=torch.bfloat16
            ).cuda()
            provider.gateup(state, gateup)
            ref = torch.einsum(
                "ph,pnh->pn", hidden[pair_tokens].float(), w13_eff[experts]
            )
            assert rel_l2(gateup[rows].float(), ref) < _STAGE_TOL, (tokens, holes)
            assert torch.isnan(gateup[untouched].float()).all()

            act = _rand(gen, *provider.act_out_shape(state), scale=0.3)
            act[padding] = float("nan")
            # Distinct finite sentinel so an erroneous write of act[padding] (NaN) fails.
            down = torch.full(
                provider.down_out_shape(state), 123.0, dtype=torch.bfloat16
            ).cuda()
            provider.down(state, act, down)
            ref = torch.einsum("pi,phi->ph", act[rows].float(), w2_eff[experts])
            assert rel_l2(down[rows].float(), ref) < _STAGE_TOL, (tokens, holes)
            assert (down[untouched] == 123.0).all()
            # A NaN in a padding row of the input stays out of every live row.
            assert torch.isfinite(down[rows].float()).all()

    empty = provider.prepare(hidden[:0], topk_ids[:0], _TOPK)
    assert provider.gateup_out_shape(empty) == (0, slices * _I)
    provider.gateup(empty, gateup[:0])
    provider.down(empty, act[:0], down[:0])


def test_w4a16_base_only_stages_follow_new_routing_under_graph_replay():
    """One captured graph serves another routing, other inputs and dropped pairs."""
    _skip_unless_sm100()
    gen = torch.Generator(device="cpu").manual_seed(37)
    fields, (w13_eff, w2_eff) = _quantize(
        _rand(gen, _E, 2 * _I, _H), _rand(gen, _E, _H, _I)
    )
    provider = _provider(fields)
    tokens = 40
    hidden = _rand(gen, tokens, _H, scale=0.5)
    topk_ids = _topk_ids(gen, tokens)
    weights = torch.tensor([0.65, 0.35], device="cuda").repeat(tokens, 1)
    output = torch.empty((tokens, _H), dtype=torch.bfloat16, device="cuda")
    workspace = LoraWorkspace()
    workspace.begin_forward(graph_mode=True)

    def _buf(name, shape):
        return workspace.tensor(name, shape, dtype=torch.bfloat16, device="cuda")

    def run():
        state = provider.prepare(hidden, topk_ids, _TOPK, workspace=workspace)
        gateup = _buf("base:gateup", provider.gateup_out_shape(state))
        provider.gateup(state, gateup)
        act = _buf("act:masked", provider.act_out_shape(state))
        provider.act_with_delta(state, gateup, None, topk_ids, act, None)
        down = provider.down_output(state, workspace)
        provider.down(state, act, down)
        provider.finalize(state, down, topk_ids, weights, 0.75, output)

    def reference():
        experts = topk_ids.flatten().long()
        routed = (experts >= 0).float()[:, None]
        experts = experts.clamp(min=0)
        inputs = hidden.float().repeat_interleave(_TOPK, dim=0)
        gate_up = torch.einsum("ph,pnh->pn", inputs, w13_eff[experts])
        act = torch.nn.functional.silu(gate_up[:, :_I]) * gate_up[:, _I:]
        pairs = torch.einsum("pi,phi->ph", act, w2_eff[experts]) * routed
        return (pairs.view(tokens, _TOPK, _H) * weights[..., None]).sum(1) * 0.75

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with get_context().override_server_args():
        with torch.cuda.stream(stream):
            for _ in range(2):
                run()
        torch.cuda.synchronize()
        assert rel_l2(output.float(), reference()) < 1e-2
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    for step in range(3):
        hidden.mul_(-0.5)
        # Another routing, then every pair on one expert, then dropped pairs.
        if step == 0:
            topk_ids.copy_(topk_ids.flip(1).roll(7, dims=0))
        elif step == 1:
            topk_ids[:, 0], topk_ids[:, 1] = 2, 0
        else:
            topk_ids[::3, 1] = -1
        graph.replay()
        torch.cuda.synchronize()
        assert rel_l2(output.float(), reference()) < 1e-2, step


def test_w4a16_multi_wave_stages_run_warmed_dynamic_scheduler():
    """A prefill-sized batch makes both stages multi-wave, where FlashInfer switches to
    its dynamic tile scheduler: the provider compiled those kernels at construction,
    and their rows match the reference eagerly and under graph replay."""
    _skip_unless_sm100()
    from unittest.mock import patch

    from flashinfer.cute_dsl.utils import get_max_active_clusters
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_w4a16

    # Down has K=1024 (4 K tiles) and H=3072 (24 M CTAs), so even at T=4/5 it is
    # multi-wave (24 * 8 = 192 clusters > max_active_clusters) and tests the T <= 4 guard.
    experts, hidden_size, inter, top_k, tokens = 8, 3072, 1024, 2, 512
    gen = torch.Generator(device="cpu").manual_seed(41)
    fields, (w13_eff, w2_eff) = _quantize(
        _rand(gen, experts, 2 * inter, hidden_size),
        _rand(gen, experts, hidden_size, inter),
    )
    # Under EP4 (32 global / 8 local), T=4 and T=5 both land on rung 1 (8-row tile,
    # up to 16 tokens), so _warm compiles rung-1 dynamic while T=4 stays static and
    # T=5 runs dynamic without extra JIT; capacity still uses local experts.
    provider = _provider(fields, top_k=top_k, num_experts=experts * 4)
    compiled = len(moe_w4a16._kernel_cache)
    # 32 pairs over 8 local experts need at most 11 tiles of 8 rows.
    assert provider.stage_rows(16, top_k) == (88,)
    hidden = _rand(gen, tokens, hidden_size, scale=0.5)
    topk_ids = _topk_ids(gen, tokens, experts=experts, top_k=top_k)

    for small_tokens, want_dynamic in ((4, False), (5, True)):
        small_state = provider.prepare(
            hidden[:small_tokens], topk_ids[:small_tokens], top_k
        )
        assert small_state.tactic[0][1] == 8
        small_act = _rand(gen, *provider.act_out_shape(small_state), scale=0.3)
        small_down = torch.empty(
            provider.down_out_shape(small_state), dtype=torch.bfloat16, device="cuda"
        )
        with patch.object(
            moe_w4a16,
            "_acquire_sched_counter",
            wraps=moe_w4a16._acquire_sched_counter,
        ) as acquire:
            provider.down(small_state, small_act, small_down)
        assert acquire.called is want_dynamic
        assert len(moe_w4a16._kernel_cache) == compiled

    state = provider.prepare(hidden, topk_ids, top_k)
    cluster = state.tactic[1]
    for weight in (provider._w13, provider._w2):
        assert moe_w4a16._uses_dynamic_scheduler(
            m=weight.shape[1],
            n=state.rows,
            k=weight.shape[2] * 2,
            num_tokens=tokens,
            tactic=state.tactic,
            max_active_clusters=get_max_active_clusters(cluster[0] * cluster[1]),
        ), "the batch must be multi-wave for this test to reach the dynamic scheduler"

    flat_ids = topk_ids.flatten()
    live = torch.nonzero(flat_ids >= 0, as_tuple=True)[0]
    rows = state.pair_to_row[live].long()
    pair_experts, pair_tokens = flat_ids[live].long(), (live // top_k).long()
    act = _rand(gen, *provider.act_out_shape(state), scale=0.3)
    gateup_ref = torch.empty((live.numel(), 2 * inter), device="cuda")
    down_ref = torch.empty((live.numel(), hidden_size), device="cuda")
    for e in range(experts):
        sel = pair_experts == e
        gateup_ref[sel] = hidden[pair_tokens[sel]].float() @ w13_eff[e].T
        down_ref[sel] = act[rows[sel]].float() @ w2_eff[e].T

    gateup = torch.empty(
        provider.gateup_out_shape(state), dtype=torch.bfloat16, device="cuda"
    )
    down = torch.empty(
        provider.down_out_shape(state), dtype=torch.bfloat16, device="cuda"
    )

    def run():
        provider.gateup(state, gateup)
        provider.down(state, act, down)

    # Twice eagerly: the second launch of each stage reuses its stream's scheduler
    # counter, which the first must have reset.
    for _ in range(2):
        gateup.fill_(float("nan"))
        down.fill_(float("nan"))
        run()
        assert rel_l2(gateup[rows].float(), gateup_ref) < _STAGE_TOL
        assert rel_l2(down[rows].float(), down_ref) < _STAGE_TOL
    assert len(moe_w4a16._kernel_cache) == compiled, "a multi-wave launch compiled"
    eager = gateup[rows].clone(), down[rows].clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for _ in range(3):
        gateup.fill_(float("nan"))
        down.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(gateup[rows], eager[0])
        assert torch.equal(down[rows], eager[1])


@pytest.mark.parametrize(
    "phase, shared, slices",
    [
        pytest.param(Phase.DECODE, False, 2, id="decode-per_expert-gated"),
        pytest.param(Phase.DECODE, True, 2, id="decode-shared_outer-gated"),
        pytest.param(Phase.PREFILL, False, 2, id="prefill-per_expert-gated"),
        pytest.param(Phase.PREFILL, True, 2, id="prefill-shared_outer-gated"),
        pytest.param(Phase.PREFILL, False, 1, id="prefill-per_expert-relu2"),
    ],
)
def test_w4a16_lora_plans_match_reference(
    monkeypatch: pytest.MonkeyPatch, phase: Phase, shared: bool, slices: int
) -> None:
    _skip_unless_sm100()
    gen = torch.Generator(device="cpu").manual_seed(43)
    tokens, slots, rank = (8, 2, 16) if phase is Phase.DECODE else (96, 2, 16)
    activation = ActivationFn.SILU if slices == 2 else ActivationFn.RELU2
    fields, (w13_eff, w2_eff) = _quantize(
        _rand(gen, _E, slices * _I, _H), _rand(gen, _E, _H, _I)
    )
    selected = resolve_plans(
        architecture="sm100",
        is_shared_outer=shared,
        physical_rank=rank,
        activation=activation,
        hidden_size=_H,
        num_local_experts=_E,
        quant_family="nvfp4",
        vendor="cutedsl_w4a16",
    )[phase]
    provider = _provider(fields)
    hidden = _rand(gen, tokens, _H, scale=0.2)
    topk_ids = _topk_ids(gen, tokens)
    topk_ids[3, 1] = -1  # an EP hole on an adapter token
    outer = 1 if shared else _E
    batch = MoeLoraBatch(
        gate_up_lora_a=_rand(gen, slots, outer, slices * rank, _H, scale=0.1),
        gate_up_lora_b=_rand(gen, slots, _E, slices * _I, rank, scale=0.1),
        down_lora_a=_rand(gen, slots, _E, rank, _I, scale=0.1),
        down_lora_b=_rand(gen, slots, outer, _H, rank, scale=0.1),
        token_lora_mapping=torch.tensor(
            [0, 1, -1, 0, 1, -1, 0, 1], dtype=torch.int32, device="cuda"
        ).repeat(tokens // 8),
        is_prefill=phase is Phase.PREFILL,
    )
    check_marlin_lora_replay(
        monkeypatch,
        selected,
        provider,
        hidden,
        topk_ids,
        batch,
        w13_eff,
        w2_eff,
        tol=3e-2,
        check_distinct_slots=True,
        check_base_only=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
