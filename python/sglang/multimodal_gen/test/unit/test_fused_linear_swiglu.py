# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM90/SM100/SM120 fused BF16 linear + SwiGLU fast path."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_SWIGLU,
    can_use_linear_swiglu,
    fused_linear_swiglu,
)
from sglang.kernels.ops.diffusion.sites import fused_linear_swiglu_site as site_mod
from sglang.kernels.ops.diffusion.sites.fused_linear_swiglu_site import (
    _WARMED_KEYS,
    can_use_linear_swiglu_static,
)
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.layers.linear import MergedColumnParallelLinear
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.flux_2 import Flux2FeedForward
from sglang.multimodal_gen.runtime.models.dits.hidream_o1_image import HiDreamO1MLP
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3MLP,
    _silu_mul,
)
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    FeedForward as ZImageFeedForward,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


def _cuda_capability() -> tuple[int, int] | None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    return torch.cuda.get_device_capability()


def _is_supported_swiglu_cuda() -> bool:
    cap = _cuda_capability()
    return cap is not None and (cap == (9, 0) or cap[0] in (10, 12))


requires_supported_swiglu_gpu = pytest.mark.skipif(
    not _is_supported_swiglu_cuda(),
    reason="SM90, SM100/SM103, or SM120 CUDA GPU required",
)


def test_linear_swiglu_arch_and_schedule_selection(monkeypatch):
    for cuda_arch, expected in [
        (None, None),
        (SimpleNamespace(major=8, minor=0), None),
        (SimpleNamespace(major=8, minor=9), None),
        (SimpleNamespace(major=9, minor=0), 9),
        (SimpleNamespace(major=9, minor=1), None),
        (SimpleNamespace(major=10, minor=0), 10),
        (SimpleNamespace(major=10, minor=3), 10),
        (SimpleNamespace(major=12, minor=0), 12),
        (SimpleNamespace(major=12, minor=1), 12),
        (SimpleNamespace(major=13, minor=0), None),
    ]:
        monkeypatch.setattr(
            site_mod, "current_arch", lambda a=cuda_arch: SimpleNamespace(cuda=a)
        )
        assert site_mod._supported_device_capacity() == expected

    # Verify all three SM90 empirical tile regimes.
    assert site_mod._select_sm90_schedule_key(620, 28672) == "sm90_128x192_pp_c1x1_s8"
    assert site_mod._select_sm90_schedule_key(1240, 14336) == "sm90_128x192_pp_c1x1_s8"
    assert site_mod._select_sm90_schedule_key(9440, 28672) == "sm90_128x192_pp_c2x1_s4"
    assert site_mod._select_sm90_schedule_key(9440, 14336) == "sm90_128x192_pp_c2x1_s8"
    assert site_mod._select_sm90_schedule_key(18880, 14336) == "sm90_128x192_pp_c2x1_s8"
    assert site_mod._select_sm90_schedule_key(18880, 28672) == "sm90_128x192_pp_c2x1_s4"
    assert site_mod._select_sm90_schedule_key(37760, 28672) == "sm90_128x192_pp_c2x1_s8"

    # Verify SM10x and SM12x schedule selection.
    assert site_mod._select_schedule_key(10, 1024, 28672) == "sm100_256x256_c2x1_s8"
    assert site_mod._select_schedule_key(12, 1024, 20480) == "sm120_128x128_pp_c1x1_s8"
    assert site_mod._select_schedule_key(12, 4096, 20480) == "sm120_128x192_c1x1_s8"


def test_linear_swiglu_static_guards():
    linear = MergedColumnParallelLinear(
        1024,
        [1024, 1024],
        bias=False,
        gather_output=False,
        params_dtype=torch.bfloat16,
    )
    wrapper = wrap_with_lora_layer(linear, lora_rank=4, lora_alpha=4)
    # Static check reads wrapped layer; may be False only if quack is absent.
    expected = can_use_linear_swiglu_static(linear)
    assert can_use_linear_swiglu_static(wrapper) == expected

    # Multi-rank gather_output is rejected.
    linear.gather_output, linear.tp_size = True, 2
    assert not can_use_linear_swiglu_static(wrapper)
    linear.gather_output, linear.tp_size = False, 1

    # Bias present is rejected.
    biased = MergedColumnParallelLinear(
        1024,
        [1024, 1024],
        bias=True,
        gather_output=False,
        params_dtype=torch.bfloat16,
    )
    assert not can_use_linear_swiglu_static(biased)

    # Non-BF16 weight is rejected.
    fp16 = MergedColumnParallelLinear(
        1024,
        [1024, 1024],
        bias=False,
        gather_output=False,
        params_dtype=torch.float16,
    )
    assert not can_use_linear_swiglu_static(fp16)


@requires_supported_swiglu_gpu
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (620, 5376, 14336),  # SM90 small-M audio regime (1x1 cluster)
        (1027, 5376, 14336),  # odd M, MiniMax-H3 width (SM120 128pp path)
        (4128, 3840, 10240),  # Z-Image 1024x1024 production shape (SM120 192 path)
        (4129, 3840, 1056),  # odd M >= 4096, non-192-multiple 2N=2112
        (4608, 3072, 9216),  # FLUX.2-klein 1024x1024 production shape
        (9440, 5376, 14336),  # MiniMax-H3 4-GPU Ulysses shard (SM90 c2x1_s4)
        (18880, 5376, 7168),  # MiniMax-H3 4-GPU TP2xU2 shard (SM90 c2x1_s8)
        (24576, 5376, 14336),  # Large-M 1-GPU regime (SM90 c2x1_s8)
    ],
)
@torch.no_grad()
def test_fused_linear_swiglu_fp64_oracle_lossless(m: int, k: int, n: int):
    torch.manual_seed(7)
    device = torch.device("cuda")
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    w = torch.randn(2 * n, k, dtype=torch.bfloat16, device=device) * (k**-0.5)

    out_fused = fused_linear_swiglu(x, w)
    out_ref = _silu_mul(F.linear(x, w), reuse_input=True)

    assert out_fused.shape == (m, n)
    assert out_fused.dtype == torch.bfloat16

    # Check fp64 oracle on leading + trailing rows (covers misaligned tail tiles).
    probe_idx = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(m - 64, m, device=device))
    )
    x64 = x.index_select(0, probe_idx).double()
    fc1_64 = x64 @ w.double().t()
    gate64, up64 = fc1_64.chunk(2, dim=-1)
    y64 = (gate64 * torch.sigmoid(gate64)) * up64

    fused_sub = out_fused.index_select(0, probe_idx).double()
    ref_sub = out_ref.index_select(0, probe_idx).double()
    err_fused = (fused_sub - y64).abs()
    err_ref = (ref_sub - y64).abs()
    rms_fused = err_fused.square().mean().sqrt().item()
    rms_ref = err_ref.square().mean().sqrt().item()
    max_fused = err_fused.max().item()
    max_ref = err_ref.max().item()
    mean_signed = (fused_sub - y64).mean().abs().item()

    assert rms_fused <= 1.2 * rms_ref
    assert max_fused <= 1.2 * max_ref
    assert mean_signed < max(0.05 * rms_fused, 1e-4)


@requires_supported_swiglu_gpu
@torch.no_grad()
def test_minimax_h3_mlp_mounts_unmounts_lora_and_cuda_graph():
    device = torch.device("cuda")
    cap = _cuda_capability()
    # Fill enough waves even for the narrow test projection on Hopper.
    rows = {9: 16384, 10: 512, 12: 1024}[cap[0]]
    arch = MiniMaxH3DiTArchConfig(
        hidden_size=1024,
        ffn_hidden_size=1024,
        num_attention_heads=8,
        attention_head_dim=128,
    )
    mlp = MiniMaxH3MLP(arch, quant_config=None, prefix="").to(
        device=device, dtype=torch.bfloat16
    )
    for p in mlp.parameters():
        p.normal_(mean=0.0, std=0.02)

    x = torch.randn(rows, 1024, dtype=torch.bfloat16, device=device)

    # Unmounted (quality="exact"): does not invoke fused_linear_swiglu.
    assert not FUSED_LINEAR_SWIGLU.is_enabled(mlp)
    with patch(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.fused_linear_swiglu",
        side_effect=AssertionError("must not fire when unmounted"),
    ):
        exact_out = mlp(x)

    # Small M and non-contiguous inputs use the unfused path.
    assert not can_use_linear_swiglu(mlp.fc1, x[:256])
    if cap[0] == 9:
        assert not can_use_linear_swiglu(mlp.fc1, x[:1027])
    assert not can_use_linear_swiglu(mlp.fc1, x.t().t()[::2])

    # Mounted (quality="lossless"): activates on forward() and fc2_input() and
    # replays cleanly inside a CUDA graph.
    assert FUSED_LINEAR_SWIGLU.mount(mlp)
    try:
        assert can_use_linear_swiglu(mlp.fc1, x)
        calls = 0
        orig = fused_linear_swiglu

        def spy(inp, weight):
            nonlocal calls
            calls += 1
            return orig(inp, weight)

        with patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3.fused_linear_swiglu",
            side_effect=spy,
        ):
            fused_out = mlp(x)
            act = mlp.fc2_input(x)
        assert calls == 2
        assert act.shape == (rows, 1024)
        torch.testing.assert_close(fused_out, exact_out, rtol=2e-2, atol=2e-2)

        # Forward hook on linear disables fusion safely.
        handle = mlp.fc1.register_forward_hook(lambda _m, _i, out: out)
        try:
            assert not can_use_linear_swiglu(mlp.fc1, x)
        finally:
            handle.remove()
        assert can_use_linear_swiglu(mlp.fc1, x)

        # CUDA graph capture + replay.
        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = mlp(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)

        # Active LoRA disables fast path; disabled / merged LoRA re-enables it.
        wrapper = wrap_with_lora_layer(mlp.fc1, lora_rank=4, lora_alpha=4)
        wrapper.set_lora_weights(
            torch.randn(4, 1024, device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn(2048, 4, device=device, dtype=torch.bfloat16) * 0.02,
            merge_weights=False,
        )
        assert not can_use_linear_swiglu(wrapper, x)
        wrapper.disable_lora = True
        assert can_use_linear_swiglu(wrapper, x)
        wrapper.disable_lora = False
        wrapper.merge_lora_weights()
        assert can_use_linear_swiglu(wrapper, x)
    finally:
        FUSED_LINEAR_SWIGLU.unmount(mlp)


@requires_supported_swiglu_gpu
@pytest.mark.parametrize("site_kind", ["zimage", "flux2", "hidream"])
@torch.no_grad()
def test_dit_swiglu_sites_mount_cuda_graph_and_custom_act_bypass(site_kind: str):
    device = torch.device("cuda")
    if site_kind == "zimage":
        mlp = ZImageFeedForward(dim=1024, hidden_dim=1024)
        patch_target = (
            "sglang.multimodal_gen.runtime.models.dits.zimage.fused_linear_swiglu"
        )
        act_attr = "act"
        linear_attr = "w13"
    elif site_kind == "flux2":
        mlp = Flux2FeedForward(dim=1024, inner_dim=1024, bias=False)
        patch_target = (
            "sglang.multimodal_gen.runtime.models.dits.flux_2.fused_linear_swiglu"
        )
        act_attr = "act_fn"
        linear_attr = "linear_in"
    else:
        mlp = HiDreamO1MLP(hidden_size=1024, intermediate_size=1024, hidden_act="silu")
        patch_target = "sglang.multimodal_gen.runtime.models.dits.hidream_o1_image.fused_linear_swiglu"
        act_attr = "act_fn"
        linear_attr = "gate_up_proj"

    mlp = mlp.to(device=device, dtype=torch.bfloat16)
    for p in mlp.parameters():
        p.normal_(mean=0.0, std=0.02)

    rows = 16384 if _cuda_capability()[0] == 9 else 1024
    x = torch.randn(1, rows, 1024, dtype=torch.bfloat16, device=device)

    # Unmounted (quality="exact"): does not invoke fused_linear_swiglu.
    assert not FUSED_LINEAR_SWIGLU.is_enabled(mlp)
    with patch(
        patch_target, side_effect=AssertionError("must not fire when unmounted")
    ):
        exact_out = mlp(x)

    assert FUSED_LINEAR_SWIGLU.mount(mlp)
    try:
        calls = 0
        orig = fused_linear_swiglu

        def spy(inp, weight):
            nonlocal calls
            calls += 1
            return orig(inp, weight)

        with patch(patch_target, side_effect=spy):
            fused_out = mlp(x)
        assert calls == 1
        torch.testing.assert_close(fused_out, exact_out, rtol=2e-2, atol=2e-2)

        # Activation hooks can replace the input or output even on a stock module.
        orig_act = getattr(mlp, act_attr)
        with orig_act.register_forward_pre_hook(
            lambda _m, args: torch.zeros_like(args[0])
        ):
            assert torch.count_nonzero(mlp(x)) == 0
        with orig_act.register_forward_hook(lambda _m, _i, out: torch.zeros_like(out)):
            assert torch.count_nonzero(mlp(x)) == 0

        # CUDA graph capture + replay matches eager fused output bit-for-bit.
        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = mlp(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)

        # Replacing activation module (e.g. MingSiluAndMul) bypasses SwiGLU fusion.
        class _CustomAct(nn.Module):
            def forward(self, t):
                a, b = t.chunk(2, dim=-1)
                return F.silu(a) * b

        setattr(mlp, act_attr, _CustomAct())
        try:
            with patch(
                patch_target,
                side_effect=AssertionError("must bypass for custom activation"),
            ):
                _ = mlp(x)
        finally:
            setattr(mlp, act_attr, orig_act)

        # Cold stream capture guard rejects un-warmed keys inside capture.
        saved = set(_WARMED_KEYS)
        _WARMED_KEYS.clear()
        try:
            linear = getattr(mlp, linear_attr)
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                assert not can_use_linear_swiglu(linear, x)
        finally:
            _WARMED_KEYS.update(saved)
    finally:
        FUSED_LINEAR_SWIGLU.unmount(mlp)
