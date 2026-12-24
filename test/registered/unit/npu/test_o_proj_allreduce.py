# SPDX-License-Identifier: Apache-2.0
"""GLM decode must select one TP collective per layer and physical graph bucket."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt import runtime_context
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import o_proj_allreduce as fusion
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def batch(size, mode=ForwardMode.DECODE, **overrides):
    fields = dict(
        batch_size=size,
        forward_mode=mode,
        global_num_token_non_padded_cpu=size,
        spec_info=None,
        attn_tp_sequence_sharded=False,
    )
    return SimpleNamespace(**{**fields, **overrides})


def projection(dynamic=False, rank=0):
    return SimpleNamespace(
        tp_group=SimpleNamespace(rank_in_group=rank),
        scheme=SimpleNamespace(is_dynamic=dynamic),
        weight=torch.zeros(64, 256, dtype=torch.int8),
        weight_scale=torch.arange(256, dtype=torch.bfloat16) / 1024,
        aclnn_input_scale_reciprocal=torch.full((64,), 8, dtype=torch.bfloat16),
        aclnn_input_offset=torch.full((64,), -2, dtype=torch.bfloat16),
        deq_scale=torch.arange(256, dtype=torch.float32) / 512,
        quant_bias=torch.arange(256, dtype=torch.int32),
    )


def test_local_shard_matches_projection_and_tp_group():
    tp = object()
    weight = SimpleNamespace(device=SimpleNamespace(type="npu", index=0))
    layer = SimpleNamespace(
        tp_group=tp,
        reduce_results=False,
        input_is_parallel=True,
        bias=None,
        params_dtype=torch.bfloat16,
        weight=weight,
    )
    for k, n in ((2048, 6144), (1024, 6144), (512, 4096)):
        layer.input_size_per_partition, layer.output_size = k, n
        weight.shape = (k, n)
        assert fusion._is_local_shard(layer, tp, 0)
        assert not fusion._is_local_shard(layer, tp, 1)
        assert not fusion._is_local_shard(layer, object(), 0)
        layer.reduce_results = True
        assert not fusion._is_local_shard(layer, tp, 0)
        layer.reduce_results = False
        for shape in ((n, k), (k // 2, n), (k, n // 2)):
            weight.shape = shape
            assert not fusion._is_local_shard(layer, tp, 0)


def test_quantization_applies_static_bias_once_per_tp_group():
    first = projection()
    root = fusion._Projection(first, torch.flatten, 8)
    peer = fusion._Projection(projection(rank=1), torch.flatten, 8)
    assert torch.equal(root.bias + peer.bias, first.quant_bias)
    assert not peer.bias.any()
    assert root.scale.tolist() == [8.0] and root.offset.tolist() == [-2.0]
    assert torch.equal(root.deq, first.deq_scale)

    dynamic = projection(dynamic=True)
    op = fusion._Projection(dynamic, torch.flatten, 8)
    assert op.deq.dtype == torch.float32
    assert torch.equal(op.deq, dynamic.weight_scale.float())
    assert not op.bias.any()


def test_eager_rejects_incompatible_decode_inputs(monkeypatch):
    op = fusion._Projection(projection(), torch.flatten, max_batch_size=4)
    op.fusion = fusion.OProjFusion(None, eager=True, operator=None)
    x = torch.empty(5, 64, dtype=torch.bfloat16)
    for size in (0, 1, 3, 4, 5):
        assert op.can_run(x[:size], batch(size)) == (1 <= size <= 4)
    for mode in (
        ForwardMode.IDLE,
        ForwardMode.TARGET_VERIFY,
        ForwardMode.MIXED,
        ForwardMode.EXTEND,
    ):
        assert not op.can_run(x[:1], batch(1, mode))
    assert not op.can_run(x[:1], batch(1, spec_info=object()))
    assert not op.can_run(x[:1], batch(1, attn_tp_sequence_sharded=True))
    assert not op.can_run(x[:1], batch(2))
    assert not op.can_run(x[:1].float(), batch(1))
    assert not op.can_run(x[:1, :32], batch(1))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not op.can_run(x[:1], batch(1))


def test_padded_rows_and_capture_stream_ownership(monkeypatch):
    stream = object()
    capturing = False
    npu = SimpleNamespace(
        current_stream=lambda: stream,
        is_current_stream_capturing=lambda: capturing,
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(fusion, "_in_capture_mode", lambda: True)
    resets = []
    ctx = SimpleNamespace(reset_stream=lambda: resets.append(stream))
    op = fusion._Projection(projection(), torch.flatten, max_batch_size=8)
    op.fusion = fusion.OProjFusion(ctx, eager=False, operator=None)
    for real, size in ((3, 4), (5, 8), (8, 8), (5, 16), (9, 16)):
        x = torch.empty(size, 64, dtype=torch.bfloat16)
        for count in (None, real):
            for capturing in (False, True):
                b = batch(size, global_num_token_non_padded_cpu=count)
                assert op.can_run(x, b) == (size <= 8)

    # Only a warmup on another stream may rebind the shared HCCL window.
    stream = object()
    x = torch.empty(4, 64, dtype=torch.bfloat16)
    capturing = True
    assert op.can_run(x, batch(4))
    assert not resets
    capturing = False
    assert op.can_run(x, batch(4))
    assert op.can_run(x, batch(4))
    assert resets == [stream]
    monkeypatch.setattr(fusion, "_in_capture_mode", lambda: False)
    assert not op.can_run(x, batch(4))


def test_reduced_output_updates_residual_without_another_sum():
    from sglang.srt.layers.layer_boundary import PLAIN_ADD, declare_attn
    from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

    residual = torch.full((2, 256), 3, dtype=torch.bfloat16)
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    layer = projection()
    layer.weight.fill_(1)
    op = fusion._Projection(layer, torch.flatten, max_batch_size=8)

    def project(x, packed, scale, offset, deq, bias, dynamic, ctx, *, impl):
        return x @ packed.view_as(layer.weight).to(x.dtype)

    op.fusion = fusion.OProjFusion(None, eager=True, operator=project)
    boundary = SimpleNamespace(declaration=declare_attn(update=PLAIN_ADD))
    stream = ResidualStream(residual)
    reduced = op(x)
    hidden = reduced.record(boundary, batch(2, residual_stream=stream))
    assert hidden is reduced.value
    assert stream.pending.owed is None
    assert stream.pending.update is PLAIN_ADD
    assert torch.equal(stream.snapshot(hidden), residual + x.shape[1])


def decode_config(backend, **overrides):
    return runtime_context.get_context().override_server_args(
        tp_size=2,
        attention_backend="ascend",
        cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(backend=backend)),
        **overrides,
    )


@pytest.mark.parametrize(
    "role, switch_roles, backend, expected",
    [
        ("null", False, Backend.DISABLED, Backend.DISABLED),
        ("null", False, Backend.FULL, Backend.FULL),
        ("decode", False, Backend.DISABLED, Backend.DISABLED),
        ("decode", False, Backend.FULL, Backend.FULL),
        ("prefill", False, Backend.DISABLED, None),
        ("prefill", True, Backend.DISABLED, None),
        ("decode", True, Backend.FULL, None),
    ],
)
def test_decode_backend_for_pd_roles(role, switch_roles, backend, expected):
    """Only workers with a stable decode mode may bind the shared HCCL window."""
    with decode_config(
        backend, disaggregation_mode=role, enable_pd_role_switch=switch_roles
    ):
        assert fusion._decode_backend() == expected


def test_disabled_or_inconsistent_modes_never_enter_setup():
    votes = []

    def gather(local):
        votes.append(local)
        return [local, peer]

    tp = SimpleNamespace(world_size=2, all_gather_object=gather)
    switch = envs.SGLANG_NPU_ENABLE_FUSED_O_PROJ_ALLREDUCE
    with (
        decode_config(Backend.FULL),
        runtime_context.get_parallel().override(attn_tp_group=tp),
    ):
        for enabled, peer in (
            ("0", Backend.FULL),
            ("1", None),
            ("1", Backend.DISABLED),
        ):
            with switch.override(enabled):
                assert fusion.maybe_bind(object()) is None
    assert votes == [None, Backend.FULL, Backend.FULL]


@pytest.fixture
def group():
    return SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        cpu_group=object(),
        device_group=object(),
        all_gather_object=lambda local: [local, local],
    )


def test_missing_kernel_still_votes_for_native_tp(monkeypatch, group):
    def unavailable():
        raise ImportError("wheel without o_proj_allreduce")

    monkeypatch.setattr(fusion, "_load_kernel", unavailable)
    local_plans = []

    def gather(plan):
        local_plans.append(plan)
        return [plan, [("a", 64, 256, False, 8)]]

    group.all_gather_object = gather
    assert fusion._bind_layers(None, group, eager=True) is None
    assert local_plans == [[]]


@pytest.fixture
def shards(monkeypatch):
    first, second = (SimpleNamespace(o_proj=projection()) for _ in range(2))
    monkeypatch.setattr(
        fusion, "_layers", lambda model, tp: [("a", first), ("b", second)]
    )
    return first, second


def test_rank_mismatch_prevents_partial_binding(monkeypatch, group, shards):
    backend = SimpleNamespace(
        max_batch_size=lambda weight, world: 8,
        create=lambda cpu, device: pytest.fail("incompatible ranks entered HCCL setup"),
    )
    monkeypatch.setattr(fusion, "_load_kernel", lambda: (backend, None, torch.flatten))
    first = ("a", 64, 256, False, 8)
    for peer in (
        [],
        [first],
        [first, ("b", 64, 512, False, 8)],
        [first, ("b", 64, 256, False, 4)],
        [first, ("b", 64, 256, True, 8)],
    ):
        group.all_gather_object = lambda local, peer=peer: [local, peer]
        assert fusion._bind_layers(None, group, eager=True) is None
        assert all("o_proj_allreduce" not in vars(attn) for attn in shards)


def test_packing_failure_discards_already_prepared_layers(monkeypatch, group, shards):
    def pack(weight):
        if weight is shards[1].o_proj.weight:
            raise RuntimeError("packing failed")
        return weight.flatten()

    backend = SimpleNamespace(
        max_batch_size=lambda weight, world: 8,
        create=lambda cpu, device: pytest.fail("partial plan entered HCCL setup"),
    )
    monkeypatch.setattr(fusion, "_load_kernel", lambda: (backend, None, pack))
    assert fusion._bind_layers(None, group, eager=True) is None
    assert all("o_proj_allreduce" not in vars(attn) for attn in shards)


def test_supported_layer_obeys_kernel_limit_and_releases_weights(
    monkeypatch, group, shards
):
    first, second = shards
    callbacks = []
    group.on_destroy = callbacks.append
    ctx = None
    backend = SimpleNamespace(
        max_batch_size=lambda weight, world: 0 if weight is first.o_proj.weight else 4,
        create=lambda cpu, device: ctx,
    )
    monkeypatch.setattr(fusion, "_load_kernel", lambda: (backend, None, torch.flatten))
    assert fusion._bind_layers(None, group, eager=True) is None
    assert not callbacks
    assert "o_proj_allreduce" not in vars(second)
    ctx = SimpleNamespace(close=lambda: None)
    session = fusion._bind_layers(None, group, eager=True)
    assert session.layers == [second]
    assert "o_proj_allreduce" not in vars(first)
    x = torch.empty(5, 64, dtype=torch.bfloat16)
    assert second.o_proj_allreduce.can_run(x[:4], batch(4))
    assert not second.o_proj_allreduce.can_run(x, batch(5))
    assert "online updates" in second.o_proj._derived_weight_cache_error
    callbacks[0]()
    assert not session.layers
    assert "o_proj_allreduce" not in vars(second)
    assert "_derived_weight_cache_error" not in vars(second.o_proj)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
