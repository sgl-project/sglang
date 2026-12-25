"""aiter MegaMoEv2 forward(shared_in=): which calls hand it the shared expert."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang.srt.layers.moe.mega_moe_flydsl as mega
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN, INTER, EXPERTS, TOPK = 64, 32, 384, 6


class _SharedExpertInput:
    """aiter's weights.SharedExpertInput: keyword construction and dense()."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _TakesSharedIn:
    small_m_mtpr = 512
    large_m_available = False

    def __init__(self):
        self.calls = []

    def select_layer_state(self, slot):
        pass

    def forward(
        self, x, wts, ids, *, slice_output=True, max_tokens=None, shared_in=None
    ):
        self.calls.append(
            dict(slice_output=slice_output, max_tokens=max_tokens, shared_in=shared_in)
        )
        # The combine buffer holds more rows than the call when it is not sliced.
        return torch.ones(x.shape[0] + (0 if slice_output else 3), x.shape[1])


class _NoSharedIn(_TakesSharedIn):
    def forward(self, x, wts, ids, *, slice_output=True, max_tokens=None):
        return super().forward(x, wts, ids, slice_output=slice_output)


def _proj():
    return SimpleNamespace(
        weight=torch.zeros(1),
        weight_scale_mx_e8m0=torch.zeros(1),
        mxfp8_aiter_preshuffled=True,
        bias=None,
    )


def _hidden(rows, operand=True):
    hidden = torch.zeros(rows, HIDDEN)
    if operand:
        hidden._hip_mxfp8_operand = SimpleNamespace(
            q=torch.zeros(rows, HIDDEN), scale=torch.zeros(rows, HIDDEN // 32)
        )
    return hidden


def _moe(rows=4):
    topk = Mock(
        return_value=SimpleNamespace(
            topk_ids=torch.zeros(rows, TOPK, dtype=torch.int64),
            topk_weights=torch.ones(rows, TOPK),
        )
    )
    topk.routing_inputs.return_value = (None, None)
    moe = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=HIDDEN,
            num_experts_per_tok=TOPK,
            moe_intermediate_size=INTER,
            swiglu_limit=10.0,
            num_hidden_layers=43,
        ),
        num_fused_shared_experts=0,
        experts=SimpleNamespace(num_experts=EXPERTS),
        shared_experts=SimpleNamespace(gate_up_proj=_proj(), down_proj=_proj()),
        gate=Mock(
            side_effect=lambda h: torch.zeros(h.shape[0], EXPERTS),
            e_score_correction_bias_vl=None,
        ),
        topk=topk,
        is_hash=False,
        layer_id=0,
        is_nextn=False,
        routed_scaling_factor=1.5,
        routed_scaling_factor_fused_in_topk=True,
        alt_stream=None,
        dense_calls=[],
    )

    def forward_shared_experts(hidden_states):
        moe.dense_calls.append(hidden_states)
        return torch.full_like(hidden_states, 2.0)

    moe._forward_shared_experts = forward_shared_experts
    return moe


@pytest.fixture(autouse=True)
def aiter_weights(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.kernels.mega_moe.weights",
        SimpleNamespace(SharedExpertInput=_SharedExpertInput),
    )


@pytest.fixture
def serve(monkeypatch):
    """forward_mega_moe of a 4-row rank; ``counts`` are the DP ranks' rows."""

    def run(op, moe, counts, hidden=None):
        monkeypatch.setattr(mega, "_is_gfx1250", False)
        monkeypatch.setattr(mega, "is_dsa_enable_prefill_cp", lambda: False)
        monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: counts)
        monkeypatch.setattr(mega, "dp_gather_width", lambda: len(counts))
        monkeypatch.setattr(mega, "_select_mtpr", lambda forward_batch: 8192)
        monkeypatch.setattr(mega, "_get_or_build_mega_moe", lambda *a, **k: op)
        monkeypatch.setattr(mega, "_swap_layer_weights", lambda op, layer: None)
        monkeypatch.setattr(mega, "get_is_capture_mode", lambda: False)
        monkeypatch.setattr(
            mega,
            "forward_gate",
            lambda moe, hidden_states, allocator, *, fused_gate: (
                moe.gate(hidden_states),
                None,
            ),
        )
        return mega.forward_mega_moe(moe, _hidden(4) if hidden is None else hidden)

    return run


def test_shared_in_carries_the_layer_weights_and_the_norm_operand():
    moe, hidden = _moe(), _hidden(4)
    shared_in = mega._shared_expert_input(moe, _TakesSharedIn(), hidden)
    mlp, operand = moe.shared_experts, hidden._hip_mxfp8_operand
    assert shared_in.x_fp8 is operand.q and shared_in.x_scale is operand.scale
    assert shared_in.gate_up is mlp.gate_up_proj.weight
    assert shared_in.gate_up_scale is mlp.gate_up_proj.weight_scale_mx_e8m0
    assert shared_in.down is mlp.down_proj.weight
    assert shared_in.down_scale is mlp.down_proj.weight_scale_mx_e8m0
    # aiter's way back to the dense launches is the layer's own shared expert.
    assert torch.equal(shared_in.dense(), torch.full_like(hidden, 2.0))
    assert moe.dense_calls == [hidden]


def _row_major(moe):
    moe.shared_experts.down_proj.mxfp8_aiter_preshuffled = False


def _biased(moe):
    moe.shared_experts.gate_up_proj.bias = torch.zeros(1)


def _scaled_after_the_call(moe):
    moe.routed_scaling_factor_fused_in_topk = False


def _fused_into_the_routed_experts(moe):
    moe.num_fused_shared_experts = 1


def _no_shared_expert(moe):
    moe.shared_experts = None


@pytest.mark.parametrize(
    "unfit",
    [
        _row_major,
        _biased,
        _scaled_after_the_call,
        _fused_into_the_routed_experts,
        _no_shared_expert,
    ],
)
def test_a_layer_aiter_cannot_read_keeps_its_shared_expert_beside_the_call(unfit):
    moe = _moe()
    unfit(moe)
    assert mega._shared_expert_input(moe, _TakesSharedIn(), _hidden(4)) is None


def test_no_shared_in_without_rows_or_the_norm_operand_or_aiter_support():
    assert mega._shared_expert_input(_moe(), _TakesSharedIn(), _hidden(0)) is None
    without_operand = _hidden(4, operand=False)
    assert mega._shared_expert_input(_moe(), _TakesSharedIn(), without_operand) is None
    assert mega._shared_expert_input(_moe(), _NoSharedIn(), _hidden(4)) is None


def test_fused_route_hands_the_shared_expert_to_the_routed_call(serve):
    op, moe = _TakesSharedIn(), _moe()
    output = serve(op, moe, [300, 0])
    (call,) = op.calls
    assert isinstance(call["shared_in"], _SharedExpertInput)
    # The large-input route takes shared_in only into a sliced output.
    assert call["slice_output"] is True and call["max_tokens"] == 300
    # aiter returned routed + shared: nothing is run or added beside the call.
    assert moe.dense_calls == []
    assert torch.equal(output, torch.ones(4, HIDDEN))


@pytest.mark.parametrize(
    "op, counts",
    [
        # The staged route: aiter would only call back into the dense launches.
        (_TakesSharedIn(), [600, 0]),
        (_NoSharedIn(), [300, 0]),
    ],
)
def test_other_calls_add_the_shared_expert_beside_the_routed_call(serve, op, counts):
    moe = _moe()
    output = serve(op, moe, counts)
    (call,) = op.calls
    assert call["shared_in"] is None and call["slice_output"] is False
    assert len(moe.dense_calls) == 1
    assert torch.equal(output, torch.full((4, HIDDEN), 3.0))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
