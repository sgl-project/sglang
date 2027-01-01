"""FP8 Marlin repack, provider numerics, and graph replay."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
from sglang.srt.lora.moe.plan import resolve_plans
from sglang.srt.lora.moe.runner import MoeLoraBatch
from sglang.srt.lora.utils import Phase, architecture_for_capability
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.moe_lora import (
    check_marlin_lora_replay,
    gather_pairs,
    rel_l2,
)
from sglang.test.quant_ref_utils import quantize_mx_ref

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=120, stage="nightly", runner_config="4-gpu-b200")

_E = 4
_H = 256
_I = 128
_TOPK = 2
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_MARLIN_TOL = 2e-2


def _skip_unless_supported():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("the Marlin FP8 MoE LoRA provider needs SM90+ here")


def _rand(g: torch.Generator, *shape: int, scale: float = 0.05) -> torch.Tensor:
    return (
        (torch.randn(*shape, generator=g, device="cpu") * scale)
        .to(torch.bfloat16)
        .to("cuda")
    )


def _route(g: torch.Generator, tokens: int, experts: int = _E, top_k: int = _TOPK):
    ids = [
        torch.randperm(experts, generator=g, device="cpu")[:top_k]
        for _ in range(tokens)
    ]
    return torch.stack(ids).to(device="cuda", dtype=torch.int32)


_BLOCK_SIZES = {"fp8": [128, 128], "fp8_channel": [1, 128]}


def _quantize(family: str, w: torch.Tensor):
    """Produce checkpoint weights and scales, and the FP32 reference."""
    e, n, k = w.shape
    w = w.float()
    if family == "fp8_channel":
        scale = w.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / _FP8_MAX
        q = (w / scale).to(torch.float8_e4m3fn)
        return q, scale, q.float() * scale
    assert family == "fp8"
    nb, kb = n // 128, k // 128
    blocks = w.view(e, nb, 128, kb, 128)
    scale = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-6) / _FP8_MAX
    q = (blocks / scale[:, :, None, :, None]).to(torch.float8_e4m3fn)
    deq = (q.float() * scale[:, :, None, :, None]).view(e, n, k)
    return q.view(e, n, k), scale, deq


def _bind(family, w13_q, w2_q, w13_scales, w2_scales):
    from sglang.srt.layers.quantization.marlin_utils_fp8 import (
        prepare_moe_fp8_layer_for_marlin,
    )
    from sglang.srt.lora.moe.quant_info import MoeLoraFp8MarlinQuantInfo

    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(w13_q, requires_grad=False),
        w2_weight=torch.nn.Parameter(w2_q, requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(w13_scales, requires_grad=False),
        w2_weight_scale=torch.nn.Parameter(w2_scales, requires_grad=False),
        moe_runner_config=SimpleNamespace(
            is_gated=True, activation="silu", apply_router_weight_on_input=False
        ),
        num_experts=w13_q.shape[0],
        num_local_experts=w13_q.shape[0],
        intermediate_size_per_partition=w2_q.shape[2],
        hidden_size=w2_q.shape[1],
    )
    prepare_moe_fp8_layer_for_marlin(
        layer, _BLOCK_SIZES[family], torch.bfloat16, scales="weight_scale"
    )
    return MoeLoraFp8MarlinQuantInfo.from_layer(layer)


def _load_mxfp8_layer(w13: torch.Tensor, w2: torch.Tensor):
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
    from sglang.srt.lora.moe.quant_info import MoeLoraFp8MarlinQuantInfo
    from sglang.srt.runtime_context import get_flags

    w13[0, 0] = 0

    q13, s13, ref13 = quantize_mx_ref(w13, 32, "e4m3")
    q2, s2, ref2 = quantize_mx_ref(w2, 32, "e4m3")
    # The online checkpoint format encodes zero groups with exponent byte 0.
    s13[0, 0] = 0

    def load(w13, w2, w13_scale, w2_scale, *, serialized):
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13, requires_grad=False),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w13_weight_scale_inv=torch.nn.Parameter(w13_scale, requires_grad=False),
            w2_weight_scale_inv=torch.nn.Parameter(w2_scale, requires_grad=False),
            num_experts=w2.shape[0],
            num_local_experts=w2.shape[0],
            hidden_size=w2.shape[1],
            intermediate_size_per_partition=w2.shape[2],
            moe_runner_config=SimpleNamespace(
                is_gated=True, activation="silu", apply_router_weight_on_input=False
            ),
        )
        method = Fp8MoEMethod(
            Fp8Config(is_checkpoint_fp8_serialized=serialized, use_mxfp8=True)
        )
        method.process_weights_after_loading(layer)
        return MoeLoraFp8MarlinQuantInfo.from_layer(layer)

    with get_flags().moe.override(runner_backend=MoeRunnerBackend.LORA_MARLIN):
        online = load(
            w13, w2, torch.zeros_like(s13), torch.zeros_like(s2), serialized=False
        )
        serialized = load(q13, q2, s13, s2, serialized=True)
    for name in ("w13_qweight", "w2_qweight", "w13_scales", "w2_scales"):
        assert torch.equal(getattr(online, name), getattr(serialized, name)), name
    assert online.group_size == 32
    return online, ref13, ref2


def _marlin_layer(family: str, w13: torch.Tensor, w2: torch.Tensor):
    if family == "mxfp8":
        return _load_mxfp8_layer(w13, w2)
    w13_q, w13_scales, w13_eff = _quantize(family, w13)
    w2_q, w2_scales, w2_eff = _quantize(family, w2)
    return _bind(family, w13_q, w2_q, w13_scales, w2_scales), w13_eff, w2_eff


def _run_gemms(provider, hidden, topk_ids, act_pairs):
    pair_idx = torch.arange(topk_ids.numel(), device=hidden.device)
    with get_context().override_server_args():
        state = provider.prepare(hidden, topk_ids, topk_ids.shape[1])
        gateup = hidden.new_zeros(provider.gateup_out_shape(state))
        provider.gateup(state, gateup)
        act = hidden.new_zeros(provider.act_out_shape(state))
        rows = state.pair_to_row[pair_idx].long()
        act.reshape(-1, act_pairs.shape[1])[rows] = act_pairs
        down = hidden.new_zeros(provider.down_out_shape(state))
        provider.down(state, act, down)
    return (
        state,
        gather_pairs(gateup, state.pair_to_row, pair_idx),
        gather_pairs(down, state.pair_to_row, pair_idx),
    )


def _check_gemms(gateup, down, hidden, topk_ids, act_pairs, w13_eff, w2_eff):
    experts = topk_ids.flatten().long()

    def reference(rows, weights):
        out = rows.new_empty((rows.shape[0], weights.shape[1]), dtype=torch.float32)
        for expert in torch.unique(experts).tolist():
            mask = experts == expert
            out[mask] = rows[mask].float() @ weights[expert].T
        return out

    inputs = hidden.repeat_interleave(topk_ids.shape[1], dim=0)
    assert rel_l2(gateup.float(), reference(inputs, w13_eff)) < _MARLIN_TOL
    assert rel_l2(down.float(), reference(act_pairs, w2_eff)) < _MARLIN_TOL


@pytest.mark.parametrize(
    "family, tokens, block_size_m, ep, only_on",
    (
        # 6.5 pairs per expert: the lower bound of the SM90 block-16 rule.
        ("fp8", 13, 16, 1, (9, 0)),
        # 32 pairs per expert: the shared rule's 48-row blocks on any GPU, with
        # 128-wide and 32-wide scale groups (the SM103 48-row rule's width).
        ("fp8", 64, 48, 1, None),
        ("mxfp8", 64, 48, 1, None),
        # EP4: 8 pairs per global expert -> 16-row blocks (local would pick 48).
        ("fp8", 64, 16, 4, None),
    ),
)
def test_fp8_marlin_block_sizes_replay(family, tokens, block_size_m, ep, only_on):
    _skip_unless_supported()
    if only_on is not None and torch.cuda.get_device_capability() != only_on:
        pytest.skip("the early block-16 rule is SM90-only")
    g = torch.Generator(device="cpu").manual_seed(17)
    hidden_size, intermediate = 2048, 512
    quant_info, w13_eff, w2_eff = _marlin_layer(
        family,
        _rand(g, _E, 2 * intermediate, hidden_size),
        _rand(g, _E, hidden_size, intermediate),
    )
    if ep > 1:
        quant_info = msgspec.structs.replace(quant_info, num_experts=ep * _E)
    assert quant_info.group_size == (32 if family == "mxfp8" else 128)
    provider = select_provider_cls("route_major", family, "marlin")(quant_info)
    hidden, topk_ids = _rand(g, tokens, hidden_size), _route(g, tokens)
    act_pairs = _rand(g, tokens * _TOPK, intermediate, scale=0.1)

    state, gateup, down = _run_gemms(provider, hidden, topk_ids, act_pairs)
    assert state.block_size_m == block_size_m
    _check_gemms(gateup, down, hidden, topk_ids, act_pairs, w13_eff, w2_eff)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            _run_gemms(provider, hidden, topk_ids, act_pairs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        state, gateup, down = _run_gemms(provider, hidden, topk_ids, act_pairs)
    assert state.block_size_m == block_size_m
    # Replay over new routing and inputs in the captured buffers.
    topk_ids.copy_(_route(g, tokens))
    hidden.copy_(_rand(g, tokens, hidden_size))
    act_pairs.copy_(_rand(g, tokens * _TOPK, intermediate, scale=0.1))
    graph.replay()
    torch.cuda.synchronize()
    _check_gemms(gateup, down, hidden, topk_ids, act_pairs, w13_eff, w2_eff)


@pytest.mark.parametrize(
    "family, is_shared_outer, phase",
    (
        ("fp8_channel", False, Phase.PREFILL),
        ("fp8", True, Phase.PREFILL),
        ("mxfp8", True, Phase.DECODE),
    ),
)
def test_fp8_marlin_plans_replay_mixed_adapter_ranks(
    monkeypatch: pytest.MonkeyPatch, family: str, is_shared_outer: bool, phase: Phase
) -> None:
    """Replay mixed base and LoRA traffic after changing routing and slots."""
    _skip_unless_supported()
    device = torch.device("cuda")
    architecture = architecture_for_capability(
        torch.cuda.get_device_capability(device)[0]
    )
    g = torch.Generator(device="cpu").manual_seed(31)
    tokens = 48 if phase is Phase.PREFILL else 6
    slots, rank = 2, 16
    quant_info, w13_eff, w2_eff = _marlin_layer(
        family, _rand(g, _E, 2 * _I, _H), _rand(g, _E, _H, _I)
    )
    selected = resolve_plans(
        architecture=architecture,
        is_shared_outer=is_shared_outer,
        physical_rank=rank,
        activation=ActivationFn.SILU,
        hidden_size=_H,
        num_local_experts=_E,
        quant_family=family,
        vendor="marlin",
    )[phase]
    if is_shared_outer and phase is Phase.DECODE:
        # sm100 selects the Marlin vendor row.
        expected = {"sm100": "decode.shared.marlin", "sm90": "decode.shared"}
        assert selected.name == expected.get(architecture, selected.name)
    provider = select_provider_cls(selected.base_gemm_rows, family, "marlin")(
        quant_info
    )
    hidden = _rand(g, tokens, _H, scale=0.2)
    topk_ids = _route(g, tokens)
    topk_ids[1, 1] = -1  # an EP hole on an adapter token
    outer_experts = 1 if is_shared_outer else _E
    gate_up_a = _rand(g, slots, outer_experts, 2 * rank, _H, scale=0.1)
    gate_up_b = _rand(g, slots, _E, 2 * _I, rank, scale=0.1)
    down_a = _rand(g, slots, _E, rank, _I, scale=0.1)
    down_b = _rand(g, slots, outer_experts, _H, rank, scale=0.1)
    # Slot 1 holds a rank-8 adapter: the upper half of every rank axis is padding.
    half = rank // 2
    gate_up_a[1, :, half:rank] = 0
    gate_up_a[1, :, rank + half :] = 0
    gate_up_b[1, :, :, half:] = 0
    down_a[1, :, half:] = 0
    down_b[1, :, :, half:] = 0
    mapping = torch.tensor([0, 1, -1] * (tokens // 3), dtype=torch.int32, device=device)

    batch = MoeLoraBatch(
        gate_up_lora_a=gate_up_a,
        gate_up_lora_b=gate_up_b,
        down_lora_a=down_a,
        down_lora_b=down_b,
        token_lora_mapping=mapping,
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
        tol=_MARLIN_TOL,
        check_distinct_slots=True,
        check_base_only=family in ("fp8", "mxfp8"),
    )


@pytest.mark.parametrize("is_shared_outer", (False, True), ids=("per_expert", "shared"))
def test_marlin_down_overlap_enqueue_order(
    monkeypatch: pytest.MonkeyPatch, is_shared_outer: bool
) -> None:
    _skip_unless_supported()
    from sglang.kernels.ops.moe import moe_wna16_marlin as marlin_ops
    from sglang.srt.lora.moe.plan import DownOverlap
    from sglang.srt.lora.moe.runner import MoeLoraRunner

    device = torch.device("cuda")
    major = torch.cuda.get_device_capability(device)[0]
    architecture = architecture_for_capability(major)
    g = torch.Generator(device="cpu").manual_seed(37)
    tokens, slots, rank = 6, 2, 16
    quant_info, w13_eff, w2_eff = _marlin_layer(
        "fp8", _rand(g, _E, 2 * _I, _H), _rand(g, _E, _H, _I)
    )
    selected = resolve_plans(
        architecture=architecture,
        is_shared_outer=is_shared_outer,
        physical_rank=rank,
        activation=ActivationFn.SILU,
        hidden_size=_H,
        num_local_experts=_E,
        quant_family="fp8",
        vendor="marlin",
    )[Phase.DECODE]
    overlap = DownOverlap.DOWN_A if is_shared_outer else DownOverlap.DOWN_A_B
    assert selected.plan.down_overlap is overlap
    provider = select_provider_cls(selected.base_gemm_rows, "fp8", "marlin")(quant_info)

    launches: dict[bool, list[str]] = {False: [], True: []}
    gemm = marlin_ops.moe_wna16_marlin_gemm
    run_a = MoeLoraRunner._run_a

    def recorded_gemm(*args, **kwargs):
        launches[torch.cuda.is_current_stream_capturing()].append(
            "down" if kwargs["size_k"] == _I else "gate_up"
        )
        return gemm(*args, **kwargs)

    def recorded_a(self, launch_config, spec, input, weight, routes, name, **kwargs):
        launches[torch.cuda.is_current_stream_capturing()].append(name)
        return run_a(self, launch_config, spec, input, weight, routes, name, **kwargs)

    monkeypatch.setattr(marlin_ops, "moe_wna16_marlin_gemm", recorded_gemm)
    monkeypatch.setattr(MoeLoraRunner, "_run_a", recorded_a)
    outer_experts = 1 if is_shared_outer else _E
    batch = MoeLoraBatch(
        gate_up_lora_a=_rand(g, slots, outer_experts, 2 * rank, _H, scale=0.1),
        gate_up_lora_b=_rand(g, slots, _E, 2 * _I, rank, scale=0.1),
        down_lora_a=_rand(g, slots, _E, rank, _I, scale=0.1),
        down_lora_b=_rand(g, slots, outer_experts, _H, rank, scale=0.1),
        token_lora_mapping=torch.tensor(
            [0, 1, -1] * (tokens // 3), dtype=torch.int32, device=device
        ),
        is_prefill=False,
    )
    check_marlin_lora_replay(
        monkeypatch,
        selected,
        provider,
        _rand(g, tokens, _H, scale=0.2),
        _route(g, tokens),
        batch,
        w13_eff,
        w2_eff,
        tol=_MARLIN_TOL,
    )
    down_order = ["down", "down_a"] if major >= 10 else ["down_a", "down"]
    expected = ["gate_up_a", "gate_up", *down_order]
    assert launches[False][:4] == expected
    assert launches[True] == expected


@pytest.mark.parametrize(
    "family, hidden_size, intermediate, group_size",
    (
        ("fp8_channel", 256, 128, 32),
        ("fp8_channel", 512, 256, 128),
        ("fp8", 256, 128, 32),
    ),
)
def test_fp8_marlin_scales_are_applied_before_accumulation(
    family: str, hidden_size: int, intermediate: int, group_size: int
) -> None:
    # The old post-accumulation scale underflows on these inputs.
    _skip_unless_supported()
    from sglang.srt.lora.moe.base_gemm_provider.marlin import (
        MarlinFp8PairProvider,
    )

    hi_cols = 1 if family == "fp8_channel" else 128

    def weight(n, k):
        codes = torch.ones((_E, n, k), device="cuda")
        scale_shape = (
            (_E, n, 1) if family == "fp8_channel" else (_E, n // 128, k // 128)
        )
        scales = torch.ones(scale_shape, device="cuda")
        if group_size == 32:
            codes[:, :hi_cols] = _FP8_MAX
            scales[:, 0] = 255.0
        return codes.to(torch.float8_e4m3fn), scales

    w13, s13 = weight(2 * intermediate, hidden_size)
    w2, s2 = weight(hidden_size, intermediate)
    quant_info = _bind(family, w13, w2, s13, s2)
    assert quant_info.group_size == group_size
    tokens = 4
    values = torch.full((tokens, 1), 2.0**-60, device="cuda", dtype=torch.bfloat16)
    if group_size == 32:
        # Also exercise the maximum scale at a normal-sized activation.
        values[0] = 2.0**-10
    pair_values = values.repeat_interleave(_TOPK, dim=0)
    hidden = values.expand(-1, hidden_size).contiguous()
    act_pairs = pair_values.expand(-1, intermediate).contiguous()
    topk_ids = _route(torch.Generator().manual_seed(0), tokens)
    for atomic in (True, False):
        provider = type(
            "Provider", (MarlinFp8PairProvider,), {"_use_atomic_add": atomic}
        )(quant_info)
        _, gateup, down = _run_gemms(provider, hidden, topk_ids, act_pairs)
        for got, k in ((gateup, hidden_size), (down, intermediate)):
            expected = pair_values.float() * k
            if group_size == 32:
                torch.testing.assert_close(
                    got[:, :hi_cols].float(),
                    (expected * _FP8_MAX * 255.0).expand(-1, hi_cols),
                    rtol=_MARLIN_TOL,
                    atol=0,
                )
                got = got[:, hi_cols:]
            assert torch.equal(got, expected.to(got.dtype).expand_as(got)), atomic


def _cancellation_gateup(atomic: bool) -> torch.Tensor:
    """Split-K partials 1 + 2^-9 and -1 + 2^-9 must sum to 2^-8.
    Storing a partial in BF16 leaves 2^-9; BF16 atomic adds leave 0."""
    from sglang.srt.lora.moe.base_gemm_provider.marlin import (
        MarlinFp8PairProvider,
    )

    hidden_size, tokens = 4096, 4
    w13 = torch.zeros(_E, 2 * _I, hidden_size, device="cuda")
    w13[..., 0], w13[..., 1], w13[..., -2], w13[..., -1] = 1.0, 2.0**-9, 2.0**-9, -1.0
    w2 = torch.zeros(_E, hidden_size, _I, device="cuda")

    def unit_scales(n, k):
        return torch.ones(_E, n // 128, k // 128, device="cuda")

    quant_info = _bind(
        "fp8",
        w13.to(torch.float8_e4m3fn),
        w2.to(torch.float8_e4m3fn),
        unit_scales(2 * _I, hidden_size),
        unit_scales(hidden_size, _I),
    )
    provider = type("Provider", (MarlinFp8PairProvider,), {"_use_atomic_add": atomic})(
        quant_info
    )
    hidden = torch.zeros(tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    hidden[:, [0, 1, -2, -1]] = 1.0
    topk_ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], device="cuda")
    pair_idx = torch.arange(topk_ids.numel(), device="cuda")
    with get_context().override_server_args():
        state = provider.prepare(hidden, topk_ids.int(), _TOPK)
        out = hidden.new_zeros(provider.gateup_out_shape(state))
        provider.gateup(state, out)
    return gather_pairs(out, state.pair_to_row, pair_idx)


def test_fp8_marlin_split_k_reduction_paths():
    _skip_unless_supported()
    from sglang.srt.lora.moe.base_gemm_provider.marlin import (
        MarlinFp8PairProvider,
    )

    g = torch.Generator(device="cpu").manual_seed(41)
    hidden_size, tokens = 4096, 4
    quant_info, w13_eff, _ = _marlin_layer(
        "fp8_channel", _rand(g, _E, 2 * _I, hidden_size), _rand(g, _E, hidden_size, _I)
    )
    hidden, topk_ids = _rand(g, tokens, hidden_size, scale=0.2), _route(g, tokens)
    pair_idx = torch.arange(topk_ids.numel(), device=hidden.device)
    ref = torch.einsum(
        "ph,pnh->pn",
        hidden[pair_idx // _TOPK].float(),
        w13_eff[topk_ids.flatten().long()],
    )

    def gateup(provider):
        with get_context().override_server_args():
            state = provider.prepare(hidden, topk_ids, _TOPK)
            out = hidden.new_zeros(provider.gateup_out_shape(state))
            provider.gateup(state, out)
        return gather_pairs(out, state.pair_to_row, pair_idx)

    for atomic in (True, False):
        provider = type(
            "Provider", (MarlinFp8PairProvider,), {"_use_atomic_add": atomic}
        )(quant_info)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = gateup(provider)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = gateup(provider)
        graph.replay()
        torch.cuda.synchronize()
        for out in (eager, captured):
            assert rel_l2(out.float(), ref) < _MARLIN_TOL, atomic
        if not atomic:
            assert torch.equal(eager, captured)
    # The FP32 reduction keeps the residual (production FP8 adds atomically).
    residual = _cancellation_gateup(atomic=False)
    assert torch.equal(residual, torch.full_like(residual, 2.0**-8))


def test_compressed_tensors_marlin_keeps_separate_gate_and_up_scales():
    _skip_unless_supported()
    from compressed_tensors.quantization import QuantizationArgs

    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8_moe import (
        CompressedTensorsW8A8Fp8MoE,
    )
    from sglang.srt.lora.moe.quant_info import MoeLoraFp8MarlinQuantInfo
    from sglang.srt.runtime_context import get_flags

    hidden_size, intermediate = 512, 448
    g = torch.Generator(device="cpu").manual_seed(3)
    codes13 = _rand(g, _E, 2 * intermediate, hidden_size, scale=8).to(
        torch.float8_e4m3fn
    )
    codes2 = _rand(g, _E, hidden_size, intermediate, scale=8).to(torch.float8_e4m3fn)
    gate_up_scale = torch.tensor(
        [[0.01, 0.03], [0.02, 0.01], [0.04, 0.01], [0.01, 0.07]], device="cuda"
    )
    down_scale = gate_up_scale[:, 0].contiguous()
    layer = torch.nn.Module()
    layer.moe_tp_size = 1
    layer.num_experts = _E
    layer.num_local_experts = _E
    layer.hidden_size = hidden_size
    layer.intermediate_size_per_partition = intermediate
    layer.params_dtype = torch.bfloat16
    layer.moe_runner_config = SimpleNamespace(
        is_gated=True, activation="silu", apply_router_weight_on_input=False
    )
    with get_flags().moe.override(runner_backend=MoeRunnerBackend.LORA_MARLIN):
        scheme = CompressedTensorsW8A8Fp8MoE(
            QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
            QuantizationArgs(
                num_bits=8, type="float", strategy="tensor", dynamic=False
            ),
        )
        scheme.create_weights(layer, _E, hidden_size, intermediate, torch.bfloat16)
        layer.cuda()
        layer.w13_weight.data.copy_(codes13)
        layer.w2_weight.data.copy_(codes2)
        layer.w13_weight_scale.data.copy_(gate_up_scale)
        layer.w2_weight_scale.data.copy_(down_scale)
        # W8A16 must ignore the checkpoint's static input scales.
        layer.w13_input_scale.data.fill_(1000)
        layer.w2_input_scale.data.fill_(1000)
        scheme.process_weights_after_loading(layer)

    info = MoeLoraFp8MarlinQuantInfo.from_layer(layer)
    assert info.group_size == 32
    row_scale = gate_up_scale.repeat_interleave(intermediate, dim=1)
    # The same scales spelled out per output row.
    expected = _bind(
        "fp8_channel",
        codes13,
        codes2,
        row_scale[:, :, None],
        down_scale[:, None, None].expand(-1, hidden_size, 1),
    )
    assert torch.equal(info.w13_qweight, expected.w13_qweight)
    assert torch.equal(
        info.w13_scales.view(torch.int16), expected.w13_scales.view(torch.int16)
    )
    ref13 = codes13.float() * row_scale.unsqueeze(-1)
    ref2 = codes2.float() * down_scale[:, None, None]
    # At 1,024 routed pairs the aligner uses its general kernel.
    tokens = 512
    hidden = _rand(g, tokens, hidden_size)
    topk_ids = _route(g, tokens)
    act_pairs = _rand(g, tokens * _TOPK, intermediate)
    provider = select_provider_cls("route_major", "fp8_tensor", "marlin")(info)
    with patch(
        f"{moe_align_block_size.__module__}.moe_align_block_size",
        wraps=moe_align_block_size,
    ) as align:
        _, gateup, down = _run_gemms(provider, hidden, topk_ids, act_pairs)
    align.assert_called_once()
    assert align.call_args.args[0].numel() == 1024
    _check_gemms(gateup, down, hidden, topk_ids, act_pairs, ref13, ref2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
