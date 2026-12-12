"""Verify load-time mHC prewarm covers Hopper small-row split-K specializations."""

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sglang.kernels.ops.layernorm.mhc as kernels
from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4 as model
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")


def test_hopper_small_rows_reuse_load_time_mix_stats_kernels(monkeypatch):
    if not torch.cuda.is_available() or not get_platform().is_sm90:
        pytest.skip("Hopper small-row dispatch is required")

    torch.manual_seed(0)
    cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, pre_from_prev=True, cp_prefill=False)
    fn = torch.randn(24, 4 * 5120, dtype=torch.float32, device="cuda") * 0.01
    scale = torch.ones(3, dtype=torch.float32, device="cuda")
    base = torch.zeros(24, dtype=torch.float32, device="cuda")
    hc = mhc.HcSubLayer(cfg, fn, scale, base, None)
    layer = SimpleNamespace(
        hc_mult=4,
        hidden_size=5120,
        hc_attn_fn=fn,
        hc_attn_scale=scale,
        hc_attn_base=base,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        input_layernorm=SimpleNamespace(
            weight=SimpleNamespace(data=None), variance_epsilon=1e-6
        ),
        hc_pre_from_prev_sublayer=True,
        attn_hc=hc,
    )
    instance = SimpleNamespace(
        _mhc_prewarmed_at_load=False, model=SimpleNamespace(layers=[layer])
    )
    split_k = (
        kernels._hc_mix_stats_partial_kernel,
        kernels._hc_mix_stats_reduce_kernel,
    )
    for kernel in split_k:
        monkeypatch.setattr(
            kernel, "device_caches", defaultdict(kernel.create_binder)
        )
    device = torch.cuda.current_device()
    tp_group = SimpleNamespace(barrier=lambda: None)

    with (
        envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True),
        patch.object(model, "DeepseekV4DecoderLayer", SimpleNamespace),
        patch.object(
            model, "get_parallel", return_value=SimpleNamespace(tp_group=tp_group)
        ),
        patch.object(kernels, "prewarm_mhc_pre"),
        patch.object(kernels, "mhc_post"),
    ):
        model.DeepseekV4ForCausalLM._prewarm_mhc_kernels(instance)

    warmed = [len(k.device_caches[device][0]) for k in split_k]
    assert all(warmed), "load-time prewarm did not reach split-K kernels"
    for rows in range(2, 32):
        x = torch.randn(rows, 4, 5120, dtype=torch.bfloat16, device="cuda")
        out = mhc.mix_stats(hc, x)
        assert all(torch.isfinite(t).all() for t in out)
        assert [len(k.device_caches[device][0]) for k in split_k] == warmed
    torch.cuda.synchronize()
