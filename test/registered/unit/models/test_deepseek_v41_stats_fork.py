from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="extra-b", runner_config="8-gpu-h200")


@pytest.mark.parametrize("rows", [1, 5, 6, 24, 48])
def test_verify_stats_read_after_projection(rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_v4_boundary import HcRead, HcReadCall

    torch.manual_seed(19)
    cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, False)
    hc = mhc.HcSubLayer(
        cfg,
        torch.randn(24, 20480, device="cuda") * 0.003,
        torch.rand(3, device="cuda"),
        torch.randn(24, device="cuda"),
        None,
    )
    side = torch.cuda.Stream()
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    layer = SimpleNamespace(
        boundary_pre_from_prev=True,
        hc_cfg=cfg,
        hc_stats_stream=side,
        attn_hc=hc,
        self_attn=SimpleNamespace(
            use_mega_attention=False,
            is_dsv41=True,
            accepts_mxfp8_swizzled_input=lambda: False,
        ),
    )
    call = HcReadCall(HcRead(layer, attention=True), batch, None)
    x = torch.randn(rows, 4, 5120, device="cuda", dtype=torch.bfloat16)
    expected = mhc.mix_stats(hc, x)
    state = mhc.HcState(x, input=mhc.HcNormed(x[:, 0]))
    try:
        with patch.object(mhc, "use_stats_stream", return_value=True):
            _, read = call.read(state, None)
        assert mhc._deferred_attn_fork is side
        mhc.run_deferred_attn_stats_fork()
        actual = mhc._compute_triplet(hc, x, read.stats_stream)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        mhc.run_deferred_attn_stats_fork()
