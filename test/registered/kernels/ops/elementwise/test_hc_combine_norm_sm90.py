import pytest
import torch

from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from sglang.test.ci.ci_register import register_cuda_ci

# The fused kernel and its CUDA Graph replay require SM90.
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

requires_sm90 = pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="hc_combine_norm_sm90 requires SM90",
)


@requires_sm90
@pytest.mark.parametrize("num_tokens", [1, 4, 8])
def test_hc_combine_norm_sm90(num_tokens):
    from sglang.kernels.ops.elementwise.hc_combine import (
        hc_combine,
        hc_combine_norm_sm90,
    )

    torch.manual_seed(0)
    hc, hs, eps = 4, 2048, 1e-6
    opts = dict(device="cuda", dtype=torch.bfloat16)
    block = torch.randn(num_tokens, hs, **opts)
    residual = torch.randn(num_tokens, hc * hs, **opts)
    normed = torch.randn_like(residual)
    inject = torch.randn(hc, hc * hs, **opts) * 0.02
    weight = torch.randn(hc * hs, **opts) * 0.2
    inputs = (block, residual, normed, inject)

    def check(outputs):
        combined = hc_combine(*inputs, hc, hs)
        normalized = grouped_gemma_rmsnorm(combined, weight, hs, eps)
        for got, ref in zip(outputs, (combined, normalized), strict=True):
            assert got.dtype == ref.dtype
            torch.testing.assert_close(
                got.view(torch.int16), ref.view(torch.int16), rtol=0, atol=0
            )

    check(hc_combine_norm_sm90(*inputs, weight, eps))  # Warm JIT before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = hc_combine_norm_sm90(*inputs, weight, eps)

    normed.neg_()  # Same addresses, different gates.
    graph.replay()
    check(outputs)

    # Unit gates: 3/4 of each group is 1 + half a BF16 ulp, the rest is 1.
    # All round to 1 before RMSNorm; using the FP32 mix changes the latter lanes.
    inject.zero_()
    residual.fill_(1)
    block.fill_(2**-8)
    block[:, ::4] = 0
    weight.zero_()
    graph.replay()
    check(outputs)


@requires_sm90
@pytest.mark.parametrize("num_tokens", [8, 9])
@torch.inference_mode()
def test_h20_combine_and_normalize_layouts(monkeypatch, num_tokens):
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        GroupedGemmaRMSNorm,
        HyperConnectionConfig,
    )

    # Exercise the H20 dispatch policy on the SM90 CI runner, with real kernels.
    torch.manual_seed(0)
    cfg = HyperConnectionConfig(hidden_size=2048, hc_per_branch_norm=True)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA H20")
        layer = GatedResidual(cfg, use_mix=False).cuda()
    next_norm = GroupedGemmaRMSNorm(8192, eps=1e-5, group_size=2048).to(
        device="cuda", dtype=torch.bfloat16
    )
    opts = dict(device="cuda", dtype=torch.bfloat16)
    # DLPack rebases the storage at +2 bytes. Seven more BF16 elements
    # restore alignment despite a storage_offset that is not a multiple of 8.
    storage = torch.from_dlpack(torch.randn(num_tokens * 2048 + 8, **opts)[1:])
    block = storage[7:].view(num_tokens, 2048)
    assert block.storage_offset() == 7 and block.data_ptr() % 16 == 0
    residual = torch.randn(num_tokens, 8192, **opts)
    residuals = (residual, torch.randn_like(residual), None)
    combined, prepared = layer.combine_and_normalize(block, residuals, next_norm)
    expected = layer.combine(block, residuals)
    torch.testing.assert_close(
        combined.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
    )
    if num_tokens == 8:
        torch.testing.assert_close(
            prepared.view(torch.int16),
            next_norm(expected).view(torch.int16),
            rtol=0,
            atol=0,
        )
    else:
        assert prepared is None

    # Conversely, zero storage_offset does not guarantee an aligned pointer.
    misaligned = storage[: block.numel()].view_as(block)
    assert misaligned.storage_offset() == 0 and misaligned.data_ptr() % 16 != 0
    with pytest.raises(RuntimeError, match="data pointer is not aligned to 16 bytes"):
        layer.combine_and_normalize(misaligned, residuals, next_norm)
    strided = torch.empty(2048, num_tokens, **opts).T
    with pytest.raises(RuntimeError, match="Tensor is not contiguous"):
        layer.combine_and_normalize(strided, residuals, next_norm)


@pytest.mark.skipif(torch.version.cuda is None, reason="simulates NVIDIA dispatch")
@pytest.mark.parametrize(
    "case",
    [
        "eligible",
        "NVIDIA H100",
        "NVIDIA H200",
        "different-device",
        "batch-invariant",
        "9-rows",
        "strided",
        "3d",
    ],
)
def test_h20_combine_and_normalize_dispatch(monkeypatch, case):
    from unittest.mock import Mock

    from sglang.kernels.ops.elementwise import hc_combine as kernels
    from sglang.srt.layers import hyperconnection as hc

    name = case if case.startswith("NVIDIA") else "NVIDIA H20"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: name)
    monkeypatch.setattr(
        torch.Tensor, "get_device", lambda t: int(case == "different-device")
    )
    monkeypatch.setattr(
        hc, "is_batch_invariant_mode_enabled", lambda: case == "batch-invariant"
    )

    # Only device identity is simulated; shapes, strides and dtypes are real.
    with torch.device("meta"):
        cfg = hc.HyperConnectionConfig(hidden_size=2048, hc_per_branch_norm=True)
        layer = hc.GatedResidual(cfg, use_mix=False)
        next_norm = hc.GroupedGemmaRMSNorm(8192, eps=1e-5, group_size=2048).bfloat16()
        rows = (2, 4) if case == "3d" else (9 if case == "9-rows" else 8,)
        block = torch.empty(*rows, 2048, dtype=torch.bfloat16)
        residual = block.new_empty((*rows, 8192))
        normed = torch.empty_like(residual)
        if case == "strided":
            normed = block.new_empty((8192, 8)).T
        fused = Mock(
            return_value=(torch.empty_like(residual), torch.empty_like(residual))
        )

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t.is_meta))
    monkeypatch.setattr(kernels, "hc_combine_norm_sm90", fused)
    fallback = Mock(return_value=residual)
    monkeypatch.setattr(layer, "combine", fallback)
    residuals = (residual, normed, None)
    if case == "eligible":
        out, prepared = layer.combine_and_normalize(block, residuals, next_norm)
        fused.assert_called_once_with(
            block,
            residual,
            normed,
            layer.block_inject_weight.weight,
            next_norm.weight,
            next_norm.variance_epsilon,
        )
        assert out is fused.return_value[0] and prepared is fused.return_value[1]
        fused.reset_mock()
        # At the following boundary the prepared input is still valid, but with
        # no next norm the model must not prepare (or forward) another one.
        residuals, next_norm = (out, prepared, None), None

    out, prepared = layer.combine_and_normalize(block, residuals, next_norm)
    fallback.assert_called_once_with(block, residuals)
    assert out is fallback.return_value and prepared is None
    fused.assert_not_called()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
