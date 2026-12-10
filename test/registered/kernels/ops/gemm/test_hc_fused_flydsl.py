import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires ROCm gfx950",
)


def _layers():
    if torch.cuda.get_device_properties().gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("Requires gfx950")
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    # Qwen4-Exp shapes: HS=2560, HC=4, R=320.
    cfg = HyperConnectionConfig(
        hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
    )
    torch.manual_seed(0)
    with envs.SGLANG_ROCM_OPT_QWEN4_FUSED_HC.override(False):
        ref = GatedResidual(cfg).cuda().bfloat16()
    with torch.no_grad():
        for p in ref.parameters():
            p.copy_(torch.randn_like(p) * 0.02)
    with envs.SGLANG_ROCM_OPT_QWEN4_FUSED_HC.override(True):
        fused = GatedResidual(cfg).cuda().bfloat16()
    fused.load_state_dict(ref.state_dict())
    assert fused._fused_hc_ok and not ref._fused_hc_ok
    return ref, fused


@pytest.mark.parametrize(
    "rows", [1, 24, 63, 64, 65, 79, 80, 81, 96, 111, 112, 113, 128]
)
def test_fused_hc_matches_unfused(rows):
    ref, fused = _layers()
    # Scale branch b by b + 1 so a kernel that mixes up per-branch norm scales fails.
    branch_scale = torch.arange(1, 5, device="cuda", dtype=torch.float32)[:, None]
    h = (torch.randn(rows, 4, 2560, device="cuda") * branch_scale).flatten(1).bfloat16()
    y = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        m_ref, res_ref = ref.mix(h)
        out_ref = ref.combine_and_normalize(y, res_ref, ref.hc_norm)[0]
        m, res = fused.mix(h)
        assert res[2] is not None
        out, sumsq = fused.combine_and_normalize(y, res, fused.hc_norm)
        # Mix again on the combined residual, reusing the combine's sums of squares.
        m2_ref, _ = ref.mix(out_ref)
        m2, _ = fused.mix(out, prepared_norm=sumsq)
    # Only the rounding points differ (normed input and (1 + w) are not rounded to
    # BF16 separately), so allow a few BF16 ulps.
    for a, b in ((m, m_ref), (out, out_ref), (m2, m2_ref)):
        torch.testing.assert_close(a, b, atol=0.02, rtol=0.02)


def test_fused_hc_falls_back_past_max_rows():
    ref, fused = _layers()
    h = torch.randn(129, 10240, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(129, 2560, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        m, res = fused.mix(h)
        assert res[2] is None
        out = fused.combine_and_normalize(y, res, fused.hc_norm)[0]
        m_ref, res_ref = ref.mix(h)
        out_ref = ref.combine(y, res_ref)
    assert torch.equal(m, m_ref) and torch.equal(out, out_ref)


def _hc_module():
    if torch.cuda.get_device_properties().gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("Requires gfx950")
    from sglang.kernels.ops.gemm import hc_fused_flydsl

    return hc_fused_flydsl


def test_load_ahead_selects_only_measured_rows_and_shapes():
    hc = _hc_module()
    for rows in range(1, 130):
        for has_sumsq in (False, True):
            expected = (rows == 64 and has_sumsq, rows in (80, 112))
            assert (
                hc._select_load_ahead(rows, 10240, 320, 4, torch.bfloat16, has_sumsq)
                == expected
            )
            for k, r, ni in ((8192, 320, 4), (10240, 256, 4), (10240, 320, 0)):
                assert hc._select_load_ahead(
                    rows, k, r, ni, torch.bfloat16, has_sumsq
                ) == (False, False)
            for dtype in (torch.float16, torch.float32):
                assert hc._select_load_ahead(rows, 10240, 320, 4, dtype, has_sumsq) == (
                    False,
                    False,
                )


def test_wrapper_and_prewarm_cover_exact_row_schedules():
    hc = _hc_module()
    # Exercise the real wrapper and prewarm on host tensors, intercepting only the
    # kernel launch. Check the complete constexpr tuple passed to the cache.
    weights = SimpleNamespace(
        r=320, rp=336, ni=4, eps=1e-6, down=None, up=None, w1=None
    )
    warmed = set()
    with (
        patch.object(hc, "_dispatch") as dispatch,
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        hc.prewarm_hc_fused(weights, 10240, "cpu")
        for call in dispatch.call_args_list:
            if call.args[0] is hc._launch:
                warmed.add(call.args[1])
        assert len(warmed) == 29
        for rows in (1, 63, 64, 65, 79, 80, 81, 96, 111, 112, 113, 128):
            h = torch.empty((rows, 10240), dtype=torch.bfloat16)
            for has_sumsq in (False, True):
                ss = torch.empty((rows, 20)) if has_sumsq else None
                hc.hc_fused_mix(h, weights, ss)
                key = dispatch.call_args.args[1]
                assert key[0] == hc._bucket_rows(rows)
                assert key[-2:] == (
                    rows == 64 and has_sumsq,
                    rows in (80, 112),
                )
                assert key in warmed
        with pytest.raises(ValueError, match="sumsq must be FP32"):
            hc.hc_fused_mix(h, weights, torch.empty((128, 19)))


@pytest.mark.parametrize("rows", [63, 64, 65, 79, 80, 81, 96, 111, 112, 113, 128])
@pytest.mark.parametrize("has_sumsq", [False, True])
def test_automatic_schedule_bitwise_and_graph_replay(rows, has_sumsq):
    hc = _hc_module()
    _, layer = _layers()
    branch_scale = torch.arange(1, 5, device="cuda")[:, None]
    h = (torch.randn(rows, 4, 2560, device="cuda") * branch_scale).flatten(1).bfloat16()
    y = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
    # This buffer is updated in place to check replay with fresh input values.
    ss = torch.empty((rows, 20), device="cuda") if has_sumsq else None

    def update_sumsq():
        if ss is not None:
            ss.copy_(h.float().reshape(rows, 20, 512).square().sum(-1))

    def run_site():
        mixed, residual = layer.mix(h, prepared_norm=ss)
        combined, next_ss = layer.combine_and_normalize(y, residual, layer.hc_norm)
        mixed_next, residual_next = layer.mix(combined, prepared_norm=next_ss)
        return mixed, residual[2], combined, next_ss, mixed_next, residual_next[2]

    def assert_bitwise(actual, expected):
        for a, b in zip(actual, expected):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    with torch.no_grad():
        update_sumsq()
        original = h.clone()
        with patch.object(hc, "_select_load_ahead", return_value=(False, False)):
            reference = run_site()
        eager = run_site()
        assert_bitwise(eager, reference)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run_site()
        # Filling outputs catches a graph that captured no kernel writes.
        for value in captured:
            value.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert_bitwise(captured, reference)
        assert torch.equal(h.view(torch.uint8), original.view(torch.uint8))
        h.copy_(torch.randn_like(h))
        y.copy_(torch.randn_like(y))
        update_sumsq()
        original = h.clone()
        with patch.object(hc, "_select_load_ahead", return_value=(False, False)):
            reference = run_site()
        graph.replay()
        torch.cuda.synchronize()
        assert_bitwise(captured, reference)
        assert torch.equal(h.view(torch.uint8), original.view(torch.uint8))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
