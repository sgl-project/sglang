"""MoE LoRA workspace allocation and capture-lifetime contracts."""

import weakref
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.lora.moe.activation import ActivationFn
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.lora.layers import FusedMoEWithLoRA
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.moe.base_gemm_provider.triton import (
    TritonBf16PairProvider,
    TritonFp8PairProvider,
)
from sglang.srt.lora.moe.plan import PlanSchedule, resolve_plans
from sglang.srt.lora.moe.quant_info import MoeLoraBf16QuantInfo, MoeLoraFp8QuantInfo
from sglang.srt.lora.moe.runner import MoeLoraRunner
from sglang.srt.lora.utils import Phase
from sglang.srt.lora.workspace import (
    LoraWorkspace,
    MoeStageGroup,
    MoeStageSpec,
    plan_moe_stage_layout,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="weekly", runner_config="cpu")


def _down_layout(n):
    down = MoeStageSpec(
        group=MoeStageGroup.DOWN, name="down", shape=(n,), dtype=torch.bfloat16
    )
    return plan_moe_stage_layout([down])


def test_stage_layout_fits_the_largest_pair_of_live_groups():
    specs = []
    sizes = []
    for group, lengths in zip(
        MoeStageGroup, ((1001, 2), (6, 7), (1025,), (4, 1521), (0,))
    ):
        sizes.append(0)
        for i, n in enumerate(lengths):
            dtype = (torch.bfloat16, torch.float32)[i]
            specs.append(
                MoeStageSpec(
                    group=group, name=f"{group.name}{i}", shape=(n,), dtype=dtype
                )
            )
            sizes[-1] += (n * dtype.itemsize + 511) // 512 * 512

    layout = plan_moe_stage_layout(specs[::-1])
    assert layout.nbytes == max(a + b for a, b in zip(sizes, sizes[1:]))
    for spec in specs:
        slot = layout.slots[spec.name]
        assert slot.nbytes == spec.shape[0] * spec.dtype.itemsize
        assert slot.offset % 512 == 0 and slot.offset + slot.nbytes <= layout.nbytes
    for a, b in combinations(specs, 2):
        if abs(a.group.value - b.group.value) <= 1:
            left, right = sorted(
                (layout.slots[a.name], layout.slots[b.name]), key=lambda s: s.offset
            )
            assert left.offset + left.nbytes <= right.offset


def test_captured_and_uncaptured_slab_lifetime(monkeypatch):
    workspace = LoraWorkspace()
    capturing = False
    monkeypatch.setattr(workspace, "_capturing", lambda _: capturing)

    def forward(n, *, graph_mode=True, reserve=0):
        workspace.begin_forward(graph_mode=graph_mode)
        with workspace.stage_layer(_down_layout(n), "cpu", reserve=reserve):
            return workspace.stage("down", (n,), dtype=torch.bfloat16, device="cpu")

    forward(64)
    first = weakref.ref(next(iter(workspace._slabs.values())).untyped_storage())
    allocate = torch.empty

    def grow(*args, **kwargs):
        assert first() is None
        return allocate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", grow)
        warmed = forward(1024)
    capturing = True
    assert forward(1024, reserve=16384).data_ptr() == warmed.data_ptr()
    with pytest.raises(RuntimeError, match="not warmed"):
        forward(2048)
    capturing = False
    assert forward(1024, reserve=16384).data_ptr() == warmed.data_ptr()
    assert forward(64, graph_mode=False).data_ptr() == warmed.data_ptr()
    assert forward(8192, graph_mode=False).data_ptr() != warmed.data_ptr()
    assert not workspace._retired
    captured_ptr = warmed.data_ptr()
    del warmed
    assert forward(4096).data_ptr() != captured_ptr
    assert [slab.data_ptr() for slab in workspace._retired] == [captured_ptr]


def test_stage_slab_grows_to_later_layer_reserve_before_capture(monkeypatch):
    """A later heterogeneous layer with a larger reserve must grow an uncaptured
    slab before the first capture bakes it in, avoiding retirement in decode."""
    workspace = LoraWorkspace()
    capturing = False
    monkeypatch.setattr(workspace, "_capturing", lambda _: capturing)

    # (prefill_n, decode_n) per layer: layer 1 fits layer 0 in prefill but needs
    # a larger slab in decode, so prefill warm-up must grow the slab to 4096.
    layers = ((1024, 64), (64, 4096))
    for phase, is_prefill in enumerate((True, False)):
        workspace.begin_forward(graph_mode=True, is_prefill_graph=is_prefill)
        for capturing in (False, True):
            for layer in layers:
                reserve = max(layer) if is_prefill else layer[1]
                with workspace.stage_layer(
                    _down_layout(layer[phase]),
                    "cpu",
                    reserve=_down_layout(reserve).nbytes,
                ):
                    pass

    (slab,) = workspace._slabs.values()
    assert not workspace._retired and slab.numel() == _down_layout(4096).nbytes


@pytest.mark.parametrize("second_stream,prefill_tokens", [(False, 1), (True, 128)])
def test_graphs_keep_one_slab_per_stream_across_split_k_buckets(
    monkeypatch, second_stream, prefill_tokens
):
    provider = TritonBf16PairProvider(
        MoeLoraBf16QuantInfo(
            w13_weight=torch.empty(
                256, 1024, 1024, dtype=torch.bfloat16, device="meta"
            ),
            w2_weight=torch.empty(256, 1024, 512, dtype=torch.bfloat16, device="meta"),
            num_local_experts=256,
            hidden_size=1024,
            intermediate_size=512,
        )
    )
    plans = resolve_plans(
        architecture="sm100",
        is_shared_outer=False,
        physical_rank=16,
        activation=ActivationFn.SILU,
        hidden_size=1024,
        num_local_experts=256,
        quant_family="bf16",
        vendor="triton",
    )
    runner = MoeLoraRunner(
        providers={
            v.base_gemm_rows: provider
            for schedule in plans.values()
            for v in schedule.variants
        },
        top_k=8,
        routed_scaling_factor=None,
    )
    runner.plans = plans
    runner.physical_rank = 16
    layer = FusedMoEWithLoRA.__new__(FusedMoEWithLoRA)
    torch.nn.Module.__init__(layer)
    layer._moe_lora_runner = runner
    layer._lora_runner_backend = MoeRunnerBackend.LORA_TRITON
    manager = LoRAManager.__new__(LoRAManager)
    manager.base_model = layer
    manager.max_device_loras = 4
    manager.lora_backend = Mock()
    manager.lora_backend.resize_cuda_graph_moe_buffers.return_value = False
    manager.attn_dp_enabled = False
    manager.dtype = torch.bfloat16

    workspace = runner.workspace
    device, stream, capturing = torch.device("cuda:0"), 1, False
    monkeypatch.setattr(workspace, "_caller", lambda _: stream)
    monkeypatch.setattr(workspace, "_capturing", lambda _: capturing)
    allocate = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda shape, *, dtype, device: allocate(shape, dtype=dtype)
    )

    def capture(n, phase):
        nonlocal capturing
        prefill = phase is Phase.PREFILL
        layout = runner._stage_layout(
            provider,
            plans[phase].for_tokens(n),
            n,
            max_loras=4,
            gate_up_bridge=32,
            down_bridge=16,
        )
        workspace.begin_forward(graph_mode=True, is_prefill_graph=prefill)
        for capturing in (False, True):
            with runner._stage_scope(layout, device, is_prefill=prefill):
                pass
        capturing = False
        return layout.nbytes

    # Prefill-only init (no decode graphs or decode backend disabled) must not
    # reserve for decode.
    manager.init_prefill_cuda_graph_batch_info(
        max_num_tokens=prefill_tokens,
        decode_max_num_tokens=None,
    )
    prefill_only_reserve = runner.required_slab_bytes(
        prefill_tokens, is_prefill=True, max_loras=4
    )
    assert runner._slab_reserve[True] == prefill_only_reserve
    with monkeypatch.context() as patch:
        patch.setattr(
            "sglang.srt.model_executor.cuda_graph_config.check_cuda_graph_backend",
            lambda phase, backend: True,
        )
        manager.init_prefill_cuda_graph_batch_info(
            max_num_tokens=prefill_tokens,
            decode_max_num_tokens=17,
        )
    assert runner._slab_reserve[True] == prefill_only_reserve

    # The 16-token SM100 decode plan needs more split-K scratch than the 17-token
    # plan; passing only max_tokens=17 must still reserve for the 16-token rule bound.
    manager.init_prefill_cuda_graph_batch_info(
        max_num_tokens=prefill_tokens,
        decode_max_num_tokens=17,
    )
    prefill = capture(prefill_tokens, Phase.PREFILL)
    # Decode reserve scales max_bs by tokens per request (e.g. spec verify).
    manager.init_decode_cuda_graph_batch_info(
        max_bs_in_cuda_graph=20, num_tokens_per_req=2
    )
    assert (
        runner._slab_reserve[False]
        == runner.required_slab_bytes(40, is_prefill=False, max_loras=4)
        > runner.required_slab_bytes(20, is_prefill=False, max_loras=4)
    )
    manager.init_decode_cuda_graph_batch_info(
        max_bs_in_cuda_graph=17, num_tokens_per_req=1
    )
    stream = 2 if second_stream else 1
    dec17 = capture(17, Phase.DECODE)
    dec16 = capture(16, Phase.DECODE)
    assert dec16 > dec17
    assert (prefill > dec16) == second_stream
    expected = {1: max(prefill, dec16)}
    if second_stream:
        expected[2] = dec16

    # On a fresh stream, switch to the fused plan above 32, a scenario-only bound.
    stream = 3
    small = replace(plans[Phase.DECODE].for_tokens(32), max_tokens=32)
    plans[Phase.DECODE] = PlanSchedule((small, plans[Phase.PREFILL].for_tokens(33)))
    manager.init_decode_cuda_graph_batch_info(
        max_bs_in_cuda_graph=33, num_tokens_per_req=1
    )
    dec33 = capture(33, Phase.DECODE)
    dec32 = capture(32, Phase.DECODE)
    assert dec32 > dec33
    expected[stream] = dec32
    assert {key[1]: slab.numel() for key, slab in workspace._slabs.items()} == expected
    assert not workspace._retired


def test_lora_manager_sets_one_graph_workspace_mode_for_dense_and_moe(monkeypatch):
    """LoRAManager decides graph-workspace mode once per batch for both dense and MoE:
    a graph-marked batch that runs eagerly stays eager, while decode and prefill
    captures use graph storage."""
    from sglang.srt.lora import lora_manager as lora_manager_mod
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner_utils import capture_mode

    workspace = LoraWorkspace()
    batch_info = SimpleNamespace(
        use_cuda_graph=True,
        use_graph_workspace=True,
        has_active_lora=False,
        is_prefill=False,
        token_slots=torch.zeros(4, dtype=torch.int32),
        num_tokens=4,
    )
    backend = SimpleNamespace(
        skip_inactive_lora_batches=False,
        lora_workspace=workspace,
        batch_info=batch_info,
        prefill_cuda_graph_max_bs=4,
        prefill_cuda_graph_max_tokens=16,
        get_batch_info=lambda _layout: batch_info,
        prepare_lora_batch=lambda *_a, **kw: (
            setattr(batch_info, "use_graph_workspace", True),
            workspace.begin_forward(
                graph_mode=True,
                is_prefill_graph=bool(kw.get("use_prefill_cuda_graph")),
            ),
        ),
    )
    manager = LoRAManager.__new__(LoRAManager)
    manager.lora_backend = backend
    manager.attn_dp_enabled = False
    manager.max_device_loras = 2
    manager.max_bs_in_decode_cuda_graph = 4
    manager.memory_pool = SimpleNamespace(
        uid_to_buffer_id={None: 0}, get_buffer_id=lambda _uid: 0
    )
    manager.loras = {}

    moe_seen = []
    runner = Mock()
    runner.run.side_effect = lambda _out, batch: moe_seen.append(batch.use_cuda_graph)
    runner.run_base_only.side_effect = lambda _out, *, is_prefill, use_cuda_graph: (
        moe_seen.append(use_cuda_graph)
    )
    layer = FusedMoEWithLoRA.__new__(FusedMoEWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.lora_backend = backend
    layer._moe_lora_runner = runner
    dummy = torch.empty(1)
    layer.gate_up_lora_a_weights = layer.gate_up_lora_b_weights = dummy
    layer.down_lora_a_weights = layer.down_lora_b_weights = dummy

    dp_flags = SimpleNamespace(capturing_prefill_graph=False)
    monkeypatch.setattr(
        lora_manager_mod, "get_flags", lambda: SimpleNamespace(dp=dp_flags)
    )

    def run_case(mode, *, is_capture, prefill_capture):
        monkeypatch.setattr(capture_mode, "is_capture_mode", is_capture)
        dp_flags.capturing_prefill_graph = prefill_capture
        fb = SimpleNamespace(
            forward_mode=mode,
            lora_ids=[None],
            batch_size=1,
            extend_num_tokens=4 if mode is ForwardMode.EXTEND else None,
        )
        moe_seen.clear()
        manager.prepare_lora_batch(fb)
        layer._run_moe_core_with_lora(object())
        layer._run_moe_core_base_only(object())
        return workspace._graph_mode, batch_info.use_graph_workspace, tuple(moe_seen)

    # A graph-marked batch that runs eagerly: dense and MoE both stay eager.
    assert run_case(ForwardMode.EXTEND, is_capture=False, prefill_capture=False) == (
        False,
        False,
        (False, False),
    )
    # Decode capture.
    assert run_case(ForwardMode.DECODE, is_capture=True, prefill_capture=False) == (
        True,
        True,
        (True, True),
    )
    # Full-prefill capture (prepared before run_once enters capture mode).
    assert run_case(ForwardMode.EXTEND, is_capture=False, prefill_capture=True) == (
        True,
        True,
        (True, True),
    )


def test_runner_stage_specs_group_live_buffers():
    """Pin the stage-group lifetime contracts behind the four aliasing classes:
    act:masked, act:pairs, quantized down input, and early vs late down_b:delta."""
    provider = TritonFp8PairProvider(
        MoeLoraFp8QuantInfo(
            w13_weight=torch.empty(
                256, 1024, 1024, dtype=torch.float8_e4m3fn, device="meta"
            ),
            w13_scale=torch.empty(256, 8, 8, dtype=torch.float32, device="meta"),
            w2_weight=torch.empty(
                256, 1024, 512, dtype=torch.float8_e4m3fn, device="meta"
            ),
            w2_scale=torch.empty(256, 8, 4, dtype=torch.float32, device="meta"),
            block_shape=(128, 128),
            num_local_experts=256,
            hidden_size=1024,
            intermediate_size=512,
        )
    )
    runner = MoeLoraRunner(
        providers={"route_major": provider}, top_k=8, routed_scaling_factor=None
    )

    def groups(is_shared_outer, phase, num_tokens):
        plans = resolve_plans(
            architecture="sm100",
            is_shared_outer=is_shared_outer,
            physical_rank=16,
            activation=ActivationFn.SILU,
            hidden_size=1024,
            num_local_experts=256,
            quant_family="fp8",
            vendor="triton",
        )
        specs = runner._stage_specs(
            provider,
            plans[phase].for_tokens(num_tokens),
            num_tokens,
            max_loras=4,
            gate_up_bridge=32,
            down_bridge=16,
        )
        return {spec.name: spec.group for spec in specs}

    # DOWN_A_B overlaps down_b with base:down; unfused act writes act:pairs and FP8 inputs.
    decode_groups = groups(False, Phase.DECODE, 16)
    expected_decode = {
        "base:gateup": MoeStageGroup.GATE_UP,
        "gate_up_b:delta": MoeStageGroup.GATE_UP,
        "act:masked": MoeStageGroup.ACT,
        "act:pairs": MoeStageGroup.ACT,
        "act:quant_rows": MoeStageGroup.ACT,
        "act:quant_scales": MoeStageGroup.ACT,
        "base:down": MoeStageGroup.DOWN,
        "down_b:delta": MoeStageGroup.DOWN,
    }
    assert expected_decode.items() <= decode_groups.items()

    # DOWN_A runs down_b after the join (TAIL); fused act drops act:pairs and FP8 staging.
    prefill_groups = groups(False, Phase.PREFILL, 128)
    assert prefill_groups["down_b:delta"] is MoeStageGroup.TAIL
    assert "act:pairs" not in prefill_groups and "act:quant_rows" not in prefill_groups

    shared_prefill = groups(True, Phase.PREFILL, 128)
    assert shared_prefill["finalize:shared_token_rank"] is MoeStageGroup.TAIL
    assert shared_prefill["finalize:shared_token_delta"] is MoeStageGroup.TAIL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
