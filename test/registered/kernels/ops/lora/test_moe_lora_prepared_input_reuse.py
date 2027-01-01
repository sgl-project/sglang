"""Shared stage slab through BF16/FP8 CuTe GEMMs, eager and under graph replay."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.lora.workspace import (
    LoraWorkspace,
    MoeStageGroup,
    MoeStageSpec,
    plan_moe_stage_layout,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_E, _H, _I, _K = 4, 128, 128, 2


@pytest.fixture(
    scope="module",
    params=(
        ("bf16", "expert_major", False),
        ("bf16", "route_major", False),
        ("fp8", "expert_major", False),
        ("fp8", "expert_major", True),
        ("fp8", "route_major", False),
        ("fp8", "route_major", True),
    ),
    ids=(
        "bf16-masked",
        "bf16-contiguous",
        "fp8-masked-fused-quant",
        "fp8-masked-separate-quant",
        "fp8-contiguous",
        "fp8-contiguous-separate-quant",
    ),
)
def provider_case(request):
    family, row_mode, separate_quant = request.param
    for provider, w13, w2 in providers(family, row_mode, "cutedsl"):
        yield provider, w13, w2, family, separate_quant


def providers(family, row_mode, vendor):
    """One provider on the module's weights, with the weights it serves."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("CuTe provider requires SM90 or SM100")
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
    from sglang.srt.lora.moe.quant_info import MoeLoraBf16QuantInfo, MoeLoraFp8QuantInfo
    from sglang.srt.runtime_context import get_context

    generator = torch.Generator().manual_seed(1631)
    w13 = (torch.randn(_E, 2 * _I, _H, generator=generator) * 0.08).to(
        device="cuda", dtype=torch.bfloat16
    )
    w2 = (torch.randn(_E, _H, _I, generator=generator) * 0.08).to(
        device="cuda", dtype=torch.bfloat16
    )
    weights = dict(w13_weight=w13, w2_weight=w2)
    info_cls = MoeLoraBf16QuantInfo
    if family == "fp8":
        q13, s13, w13 = _block_quant(w13)
        q2, s2, w2 = _block_quant(w2)
        weights = dict(
            w13_weight=q13,
            w13_scale=s13,
            w2_weight=q2,
            w2_scale=s2,
            block_shape=(128, 128),
        )
        info_cls = MoeLoraFp8QuantInfo
    info = info_cls(
        **weights,
        num_experts=_E,
        num_local_experts=_E,
        intermediate_size=_I,
        hidden_size=_H,
    )
    with get_context().override_server_args():
        yield select_provider_cls(row_mode, family, vendor)(info), w13, w2


def _block_quant(weight):
    experts, rows, cols = weight.shape
    blocks = weight.float().view(experts, rows // 128, 128, cols // 128, 128)
    scales = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-6) / 448
    expanded = scales.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    quantized = (weight.float() / expanded).to(torch.float8_e4m3fn)
    return quantized, scales, quantized.float() * expanded


def _traffic(ids, pattern):
    ids[:, 0] = _E - 2
    ids[:, 1] = _E - 1
    if pattern == "padded":
        ids[::2, 0] = -1
        ids[1::3, 1] = 0
        ids[-max(1, ids.shape[0] // 4) :] = -1
    elif pattern == "empty":
        ids.fill_(-1)


def _reference(hidden, ids, weights, w13, w2):
    output = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in range(_E):
        coefficients = (weights * (ids == expert)).sum(dim=1)
        gateup = (hidden.float() @ w13[expert].float().T).to(torch.bfloat16).float()
        act = (F.silu(gateup[:, :_I]) * gateup[:, _I:]).to(torch.bfloat16)
        down = (act.float() @ w2[expert].float().T).to(torch.bfloat16).float()
        output.add_(down * coefficients[:, None])
    return output * 0.75


def _layout(provider, n):
    """The provider's stage buffers plus this test's gate/up, activation and down rows."""
    lead = provider.stage_rows(n, _K)

    def spec(group, name, shape):
        return MoeStageSpec(group=group, name=name, shape=shape, dtype=torch.bfloat16)

    return plan_moe_stage_layout(
        [
            *provider.stage_specs(lead, fused_act=False),
            spec(MoeStageGroup.GATE_UP, "test:gateup", (*lead, 2 * _I)),
            spec(MoeStageGroup.ACT, "test:act", (*lead, _I)),
            spec(MoeStageGroup.ACT, "test:pairs", (n, _K, _I)),
            spec(MoeStageGroup.DOWN, "base:down", (*lead, _H)),
        ]
    )


def _case(
    provider,
    workspace,
    n,
    is_prefill,
    *,
    graph_mode=True,
    separate_quant=False,
    reserve=0,
):
    hidden = torch.randn(n, _H, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.empty(n, _K, device="cuda", dtype=torch.int32)
    _traffic(ids, "skewed")
    weights = torch.tensor([0.65, 0.35], device="cuda").expand(n, _K).contiguous()
    layout = _layout(provider, n)

    def forward():
        state = provider.prepare(hidden, ids, _K, workspace)

        def buffer(name, shape):
            return workspace.stage(name, shape, dtype=torch.bfloat16, device="cuda")

        gateup = buffer("test:gateup", provider.gateup_out_shape(state))
        act = buffer("test:act", provider.act_out_shape(state))
        pairs = buffer("test:pairs", (n, _K, _I))
        provider.gateup(state, gateup)
        provider.act_with_delta(state, gateup, None, ids, act, pairs)
        if separate_quant:
            state.act_quant_ready = False
        down = provider.down_output(state, workspace)
        provider.down(state, act, down)
        output = torch.empty_like(hidden)
        provider.finalize(state, down, ids, weights, 0.75, output)
        return output

    def run():
        workspace.begin_forward(graph_mode=graph_mode, is_prefill_graph=is_prefill)
        with workspace.stage_layer(layout, "cuda", reserve=reserve):
            return forward()

    return run, hidden, ids, weights


def _check(output, hidden, ids, weights, w13, w2, family):
    expected = _reference(hidden, ids, weights, w13, w2)
    actual = output.float()
    assert bool(torch.isfinite(actual).all())
    error = (actual - expected).abs()
    relative_l2 = error.norm() / expected.norm().clamp(min=1e-12)
    assert relative_l2.item() < (0.08 if family == "fp8" else 0.02)
    assert bool((actual[(ids < 0).all(dim=1)] == 0).all())


def _capture(run, stream):
    # One capture stream per workspace, as in a graph runner: the workspace
    # keys scratch by stream, so buckets grow and retire storage only within one.
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = run()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, result


@pytest.mark.parametrize("n", (0, 257))
def test_eager_forward_is_right_and_keeps_no_stage_storage(provider_case, n):
    provider, w13, w2, family, separate_quant = provider_case
    workspace = LoraWorkspace()
    run, hidden, ids, weights = _case(
        provider, workspace, n, False, graph_mode=False, separate_quant=separate_quant
    )
    for pattern in ("skewed", "padded", "empty", "skewed"):
        hidden.mul_(-0.9).add_(0.01)
        _traffic(ids, pattern)
        output = run()
        _check(output, hidden, ids, weights, w13, w2, family)
    assert not workspace._slabs and not workspace._graph_storage
    assert not workspace._retired


def test_graph_replay_survives_stage_slab_reuse_and_growth(provider_case):
    """Replay both phases before and after growing the captured stage slab."""
    provider, w13, w2, family, separate_quant = provider_case
    workspace = LoraWorkspace()
    stream = torch.cuda.Stream()
    captured, slabs = [], []
    # The first three graphs share a slab. The last exceeds the reserve,
    # so the first three must still replay against their original storage.
    buckets = ((False, 9), (True, 129), (False, 7), (True, 4096))
    reserve = max(_layout(provider, n).nbytes for _, n in buckets[:-1])
    for is_prefill, n in buckets:
        run, hidden, ids, weights = _case(
            provider,
            workspace,
            n,
            is_prefill,
            separate_quant=separate_quant,
            reserve=reserve,
        )
        graph, output = _capture(run, stream)
        captured.append((graph, hidden, ids, weights, output))
        slabs.append(next(iter(workspace._slabs.values())).data_ptr())

    # Only the workspace keeps the outgrown slab alive.
    assert slabs[0] == slabs[1] == slabs[2] != slabs[3]
    for pattern in ("skewed", "padded", "empty", "skewed"):
        for graph, hidden, ids, weights, output in reversed(captured):
            hidden.mul_(-0.9).add_(0.01)
            _traffic(ids, pattern)
            # conftest.py poisons every stage slab before the replay.
            graph.replay()
            _check(output, hidden, ids, weights, w13, w2, family)


def test_concurrent_streams_keep_separate_stage_slabs(provider_case):
    """Two streams sharing one workspace inside one captured graph must get
    distinct stage slabs and replay cleanly from poisoned storage."""
    provider, w13, w2, family, separate_quant = provider_case
    workspace = LoraWorkspace()
    primary, alt = torch.cuda.Stream(), torch.cuda.Stream()
    while alt.cuda_stream == primary.cuda_stream:
        alt = torch.cuda.Stream()
    ready, done = torch.cuda.Event(), torch.cuda.Event()
    run1, hidden1, ids1, weights1 = _case(
        provider, workspace, 129, False, separate_quant=separate_quant
    )
    run2, hidden2, ids2, weights2 = _case(
        provider, workspace, 257, False, separate_quant=separate_quant
    )

    def step():
        ready.record(primary)
        alt.wait_event(ready)
        with torch.cuda.stream(alt):
            out2 = run2()
            done.record(alt)
        out1 = run1()
        primary.wait_event(done)
        return out1, out2

    graph, (out1, out2) = _capture(step, primary)
    assert {key[1] for key in workspace._slabs} == {
        primary.cuda_stream,
        alt.cuda_stream,
    }
    assert workspace._captured_slabs == set(workspace._slabs)
    assert not workspace._retired
    for pattern1, pattern2 in (
        ("skewed", "padded"),
        ("padded", "skewed"),
        ("empty", "skewed"),
        ("skewed", "empty"),
    ):
        hidden1.mul_(-0.9).add_(0.01)
        hidden2.mul_(-0.85).add_(-0.02)
        _traffic(ids1, pattern1)
        _traffic(ids2, pattern2)
        # conftest.py poisons every stage slab before the replay.
        graph.replay()
        _check(out1, hidden1, ids1, weights1, w13, w2, family)
        _check(out2, hidden2, ids2, weights2, w13, w2, family)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
