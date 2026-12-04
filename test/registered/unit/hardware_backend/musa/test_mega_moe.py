"""Exercise MUSA host orchestration with CPU tensors and mocked device APIs.

MATE kernels, device streams and distributed collectives are foreign boundaries;
these tests do not establish MP31 kernel correctness or multi-GPU visibility.
"""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.musa import mega_moe as mega
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class Group:
    def __init__(self, size=2):
        self._size = size

    def size(self):
        return self._size


def config(**changes):
    fields = dict(
        disaggregation_mode="prefill",
        ep_size=8,
        tp_size=8,
        disable_cuda_graph=True,
        disable_overlap_schedule=True,
        cuda_graph_config=None,
        cuda_graph_backend_prefill=None,
        cuda_graph_backend_decode=None,
        disable_prefill_cuda_graph=False,
        disable_decode_cuda_graph=False,
        enable_lora=False,
        lora_paths=None,
        enable_eplb=False,
        ep_num_redundant_experts=0,
        enable_waterfill=False,
        quantization="fp8",
        speculative_algorithm=None,
    )
    return SimpleNamespace(**(fields | changes))


def buffer(capacity=256, hidden=128, top_k=2, group=None):
    return SimpleNamespace(
        group=group or Group(),
        num_max_tokens_per_rank=capacity,
        x=torch.empty((capacity, hidden), dtype=torch.float8_e4m3fn),
        x_sf=torch.empty((capacity, hidden // 128)),
        topk_idx=torch.empty((capacity, top_k), dtype=torch.int64),
        topk_weights=torch.empty((capacity, top_k)),
    )


def experts():
    layer = torch.nn.Module()
    for name, shape, dtype in (
        ("w13_weight", (2, 256, 128), torch.float8_e4m3fn),
        ("w2_weight", (2, 128, 128), torch.float8_e4m3fn),
        ("w13_weight_scale_inv", (2, 2, 1), torch.float32),
        ("w2_weight_scale_inv", (2, 1, 1), torch.float32),
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False),
        )
    layer.num_experts = 4
    layer._musa_mega_moe_canonical = False
    layer._musa_mega_moe_source_key = None
    layer.w13_weight_scale_inv.format_ue8m0 = False
    layer.w2_weight_scale_inv.format_ue8m0 = False
    layer.moe_runner_config = SimpleNamespace(
        is_gated=True,
        activation="silu",
        apply_router_weight_on_input=False,
        num_fused_shared_experts=0,
        top_k=2,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
    )
    return layer


@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
def test_supported_startup(ep_size):
    mega.validate_config(config(ep_size=ep_size))


@pytest.mark.parametrize(
    "change,message",
    [
        ({"disaggregation_mode": "decode"}, "prefill"),
        ({"ep_size": 16}, "1 to 8"),
        ({"disable_cuda_graph": False}, "graph"),
        ({"disable_overlap_schedule": False}, "overlap"),
        ({"enable_eplb": True}, "static"),
        ({"ep_num_redundant_experts": 1}, "static"),
        ({"enable_waterfill": True}, "static"),
        ({"quantization": "mxfp8"}, "FP8"),
        ({"speculative_algorithm": "EAGLE"}, "speculation"),
        ({"enable_lora": True}, "LoRA"),
        ({"lora_paths": ["adapter"]}, "LoRA"),
        ({"cuda_graph_config": {"prefill": {"backend": "full"}}}, "graph"),
    ],
)
def test_unsupported_startup(change, message):
    with pytest.raises(ValueError, match=message):
        mega.validate_config(config(**change))


def test_explicit_disabled_graph_phases():
    mega.validate_config(
        config(
            disable_cuda_graph=False,
            cuda_graph_config={
                "prefill": {"backend": "disabled"},
                "decode": {"backend": "disabled"},
            },
        )
    )


def test_weight_aliases_share_conversion_after_rebinding(monkeypatch):
    first, second = experts(), experts()
    mega.stage_weights(first)
    mega.stage_weights(second)
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    ):
        getattr(second, name).data = getattr(first, name).data
    original = first.w13_weight.data_ptr()
    transform = Mock(side_effect=lambda l1, l2: ((l1[0].clone(), l1[1].clone()), l2))
    monkeypatch.setattr(
        mega, "_mate", lambda: SimpleNamespace(transform_weights_for_mega_moe=transform)
    )
    monkeypatch.setattr(mega, "get_buffer", Mock())
    model = torch.nn.ModuleList([first, second])
    mega.prepare_experts(model, group=Group(), capacity=256)
    assert transform.call_count == 1
    assert first.mega_l1_weights is second.mega_l1_weights
    assert first.w13_weight.data_ptr() == second.w13_weight.data_ptr() == original
    assert first.mega_l1_weights[0].data_ptr() != original
    assert mega.is_ready(first) and mega.is_ready(second)
    # Re-preparation must not reuse another load's conversion cache.
    mega.prepare_experts(model, group=Group(), capacity=256)
    assert transform.call_count == 2
    mega.stage_weights(first)
    with pytest.raises(RuntimeError, match="after loading"):
        mega.is_ready(first)


def test_rebound_weight_requires_preparation(monkeypatch):
    layer = experts()
    mega.stage_weights(layer)
    monkeypatch.setattr(
        mega,
        "_mate",
        lambda: SimpleNamespace(transform_weights_for_mega_moe=lambda a, b: (a, b)),
    )
    monkeypatch.setattr(mega, "get_buffer", Mock())
    mega.prepare_experts([layer], group=Group(), capacity=256)
    layer.w13_weight = torch.nn.Parameter(layer.w13_weight.clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="rebinding"):
        mega.is_ready(layer)


@pytest.mark.parametrize("bad", ["scale", "activation", "shared", "input_weighted"])
def test_rejects_unsupported_weights(bad):
    layer = experts()
    if bad == "scale":
        layer.w13_weight_scale_inv = torch.nn.Parameter(
            torch.ones((2, 4, 1)), requires_grad=False
        )
    elif bad == "activation":
        layer.moe_runner_config.activation = "gelu"
    elif bad == "shared":
        layer.moe_runner_config.num_fused_shared_experts = 1
    else:
        layer.moe_runner_config.apply_router_weight_on_input = True
    with pytest.raises(ValueError):
        mega.stage_weights(layer)


def test_pack_quantizes_per_128_and_masks_padding():
    buf = buffer(hidden=256)
    hidden = torch.cat(
        (torch.full((2, 128), 2.0), torch.full((2, 128), -8.0)), dim=1
    ).bfloat16()
    ids = torch.tensor([[0, 3], [2, 1]])
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    mega.pack_inputs(hidden, ids, weights, buf, 129, 2.5)
    dequantized = buf.x[:2].float() * buf.x_sf[:2].repeat_interleave(128, dim=1)
    torch.testing.assert_close(dequantized, hidden.float())
    assert (buf.x_sf[:2, 0] != buf.x_sf[:2, 1]).all()
    torch.testing.assert_close(buf.topk_weights[:2], weights * 2.5)
    torch.testing.assert_close(buf.topk_idx[:2], ids)
    assert (buf.topk_idx[2:129] == -1).all()
    assert (buf.topk_weights[2:129] == 0).all()
    mega.pack_inputs(hidden[:0], None, None, buf, 129, 2.5)
    assert (buf.topk_idx[:129] == -1).all()
    assert torch.isfinite(buf.x_sf[:129]).all()


@pytest.mark.parametrize(
    "local,peer,expected_widths",
    [
        (0, 0, []),
        (0, 257, [256, 129]),
        (1, 128, [129]),
        (128, 129, [129]),
        (129, 1, [129]),
        (257, 513, [256, 256, 129]),
        (513, 1, [256, 256, 129]),
    ],
)
def test_rank_uniform_prefill_stripes_and_empty_rank(
    monkeypatch, local, peer, expected_widths
):
    buf = buffer()
    events, widths, packed_weights = [], [], []
    layer = SimpleNamespace(mega_l1_weights=object(), mega_l2_weights=object())

    def all_reduce(status, **kwargs):
        events.append("agree")
        status[1] = -max(local, peer)

    def kernel(y, _l1, _l2, sym, **kwargs):
        assert kwargs["fast_math"] is False
        widths.append(y.shape[0])
        assert y.shape[0] > 128
        packed_weights.append(sym.topk_weights[: y.shape[0]].clone())
        events.append("mate")
        y.fill_(len(widths))

    monkeypatch.setattr(mega.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(mega.dist, "barrier", lambda **kw: events.append("barrier"))
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(
            current_stream=lambda _d: SimpleNamespace(
                synchronize=lambda: events.append("sync")
            )
        ),
        raising=False,
    )
    monkeypatch.setattr(mega, "_stream_context", nullcontext)
    monkeypatch.setattr(mega, "_mate", lambda: SimpleNamespace(fp8_fp8_mega_moe=kernel))
    hidden = torch.ones((local, 128), dtype=torch.bfloat16)
    ids = torch.zeros((local, 2), dtype=torch.int64) if local else None
    weights = torch.full((local, 2), 0.5) if local else None
    y = mega.run_routed_experts(
        layer,
        hidden,
        ids,
        weights,
        hidden_size=128,
        intermediate_size=128,
        top_k=2,
        num_tokens=local,
        routed_scaling_factor=3.0,
        buf=buf,
    )
    assert widths == expected_widths
    assert events == ["agree"] + [
        event
        for _ in widths
        for event in ("sync", "barrier", "mate", "sync", "barrier")
    ]
    assert tuple(y.shape) == (local, 128)
    for index, base in enumerate(range(0, local, 256)):
        assert (y[base : base + 256] == index + 1).all()
    for i, value in enumerate(packed_weights):
        active = max(0, min(local - i * 256, 256))
        assert (value[:active] == 1.5).all()
        assert (value[active:] == 0).all()


def test_peer_rejection_stops_before_kernel(monkeypatch):
    buf = buffer()
    monkeypatch.setattr(
        mega.dist, "all_reduce", lambda status, **kw: status.__setitem__(0, 0)
    )
    mate = Mock()
    monkeypatch.setattr(mega, "_mate", mate)
    with pytest.raises(ValueError, match="every EP rank"):
        mega.run_routed_experts(
            SimpleNamespace(),
            torch.ones((1, 128), dtype=torch.bfloat16),
            torch.zeros((1, 2), dtype=torch.int64),
            torch.ones((1, 2)),
            hidden_size=128,
            intermediate_size=128,
            top_k=2,
            num_tokens=1,
            buf=buf,
        )
    mate.assert_not_called()


def test_control_collective_stays_on_cpu(monkeypatch):
    buf = buffer()

    def all_reduce(status, **kwargs):
        assert status.device.type == "cpu"
        status[1] = -129

    monkeypatch.setattr(mega.dist, "all_reduce", all_reduce)
    with torch.device("meta"):
        assert mega._collective_rows(buf, True, 1) == 129


@pytest.fixture
def bounded_capacity():
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(256):
        yield


@pytest.mark.usefixtures("bounded_capacity")
def test_buffer_reuse_and_single_node_requirement(monkeypatch):
    group = Group()
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(get_device_capability=lambda _d: (3, 1)),
        raising=False,
    )
    monkeypatch.setattr(mega, "_BUFFERS", {})
    monkeypatch.setattr(
        mega.dist,
        "all_gather_object",
        lambda peers, info, **kw: peers.__setitem__(slice(None), [info] * len(peers)),
    )
    create = Mock(return_value=object())
    monkeypatch.setattr(
        mega, "_mate", lambda: SimpleNamespace(get_symm_buffer_for_mega_moe=create)
    )
    layer = experts()
    assert mega.get_buffer(
        layer,
        2,
        128,
        128,
        group=group,
        capacity=envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
    ) is mega.get_buffer(
        layer,
        2,
        128,
        128,
        group=group,
        capacity=envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
    )
    assert create.call_count == 1
    monkeypatch.setattr(
        mega.dist,
        "all_gather_object",
        lambda peers, info, **kw: peers.__setitem__(
            slice(None), [("first", info[1]), ("second", info[1])]
        ),
    )
    with pytest.raises(ValueError, match="single-node"):
        mega.get_buffer(layer, 1, 128, 128, group=group, capacity=256)
    assert create.call_count == 1
    monkeypatch.setattr(
        mega.dist,
        "all_gather_object",
        lambda peers, info, **kw: peers.__setitem__(
            slice(None), [info, (info[0], (512, *info[1][1:]))]
        ),
    )
    with pytest.raises(ValueError, match="rank-uniform"):
        mega.get_buffer(layer, 1, 128, 128, group=group, capacity=256)
    assert create.call_count == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
