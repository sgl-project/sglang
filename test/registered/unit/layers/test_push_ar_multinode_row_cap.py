"""Plain push-AR boundaries use the multi-node row cap only when the TP lease spans nodes."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as carf
from sglang.srt.layers.quantization import mxfp4_flashinfer_trtllm_moe as mxfp4_moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "lease_multinode,expected_cap",
    [
        (None, 28),
        (False, 28),
        (True, 64),
    ],
)
def test_plain_max_rows_follows_multinode_lease(
    monkeypatch, lease_multinode, expected_cap
):
    """Single-node TP keeps max_rows=28; multi-node TP raises it to multinode_max_rows=64."""
    lease = (
        None if lease_multinode is None else SimpleNamespace(multinode=lease_multinode)
    )
    monkeypatch.setattr(mxfp4_moe, "_fused_all_reduce_lease", lease)
    fusion = carf.CustomAllReduceFusion(
        hidden_size=6144,
        defers_finalize=True,
        max_rows=28,
        multinode_max_rows=64,
        max_finalize_rows=64,
    )
    assert fusion._plain_max_rows() == expected_cap


def test_plain_max_rows_without_multinode_override_stays_at_max_rows(monkeypatch):
    """Models that do not opt into multinode_max_rows keep max_rows even on multi-node TP."""
    monkeypatch.setattr(
        mxfp4_moe, "_fused_all_reduce_lease", SimpleNamespace(multinode=True)
    )
    fusion = carf.CustomAllReduceFusion(
        hidden_size=6144,
        defers_finalize=True,
        max_rows=28,
        max_finalize_rows=64,
    )
    assert fusion._plain_max_rows() == 28


@pytest.mark.parametrize(
    "is_sm100,device_sm,is_cuda,tp_size,attn_tp_size,attn_cp_size,pp_size,"
    "dp_attn,dense_dp,a2a_none,disable_car,disable_fi_ar,expected",
    [
        # Plain Blackwell TP8 (SM100/SM103): default-enabled without env vars.
        (True, 103, True, 8, 8, 1, 1, False, False, True, False, False, True),
        (True, 100, True, 8, 8, 1, 1, False, False, True, False, False, True),
        # Hopper SM90 stays off by default.
        (False, 90, True, 8, 8, 1, 1, False, False, True, False, False, False),
        # Non-CUDA (e.g. ROCm) stays off.
        (False, 90, False, 8, 8, 1, 1, False, False, True, False, False, False),
        # TP1, DP-attention, CP>1, PP>1, dense-FFN DP, MoE A2A stay off.
        (True, 103, True, 1, 1, 1, 1, False, False, True, False, False, False),
        (True, 103, True, 8, 1, 1, 1, True, False, True, False, False, False),
        (True, 103, True, 8, 8, 8, 1, False, False, True, False, False, False),
        (True, 103, True, 8, 8, 1, 2, False, False, True, False, False, False),
        (True, 103, True, 8, 8, 1, 1, False, True, True, False, False, False),
        (True, 103, True, 8, 8, 1, 1, False, False, False, False, False, False),
        # Explicit all-reduce disable flags turn it off.
        (True, 103, True, 8, 8, 1, 1, False, False, True, True, False, False),
        (True, 103, True, 8, 8, 1, 1, False, False, True, False, True, False),
    ],
)
def test_glm5_uses_push_ar_fusion_default_gates(
    monkeypatch,
    is_sm100,
    device_sm,
    is_cuda,
    tp_size,
    attn_tp_size,
    attn_cp_size,
    pp_size,
    dp_attn,
    dense_dp,
    a2a_none,
    disable_car,
    disable_fi_ar,
    expected,
):
    from sglang.srt.models import glm5_next
    from sglang.srt.runtime_context import get_parallel, override_platform

    monkeypatch.setattr(carf, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(carf, "is_dp_attention_enabled", lambda: dp_attn)
    monkeypatch.setattr(carf, "is_dense_ffn_fully_dp", lambda: dense_dp)
    monkeypatch.setattr(
        carf,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_none=lambda: a2a_none),
    )
    monkeypatch.setattr(
        glm5_next,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda n: n == "exec"),
    )
    monkeypatch.setattr(
        glm5_next,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(
                disable_custom_all_reduce=disable_car,
                enforce_disable_flashinfer_allreduce_fusion=disable_fi_ar,
            )
        ),
    )
    with (
        override_platform(is_sm100=is_sm100, device_sm=device_sm),
        get_parallel().override(
            tp_size=tp_size,
            attn_tp_size=attn_tp_size,
            attn_cp_size=attn_cp_size,
            pp_size=pp_size,
        ),
    ):
        assert glm5_next._uses_push_ar_fusion() is expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
