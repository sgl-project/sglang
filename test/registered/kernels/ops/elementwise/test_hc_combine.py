import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_combine import (
    hc_combine,
    hc_combine_logits,
    hc_combine_logits_norm,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_IS_HIP = torch.version.hip is not None

HC_COUNT = 4
HIDDEN_SIZE = 2560


def _reference_hc_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Eager reference mirroring ``GatedResidual._combine_compute``;
    ``compute_dtype=torch.float64`` is the near-exact reference."""
    R = residual.to(compute_dtype).unflatten(-1, (hc, hs))
    gates = 2 * torch.sigmoid(
        F.linear(normed_residual.to(compute_dtype), inject_weight.to(compute_dtype))
        / hc
    )
    injection = block_output.to(compute_dtype).unsqueeze(-2) * gates.unsqueeze(-1)
    return (R + injection).flatten(-2)


def _make_inputs(
    num_tokens: int, dtype: torch.dtype, hc: int = HC_COUNT, hs: int = HIDDEN_SIZE
):
    torch.manual_seed(0)
    block_output = torch.randn(num_tokens, hs, dtype=dtype, device="cuda")
    residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    normed_residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    inject_weight = torch.randn(hc, hc * hs, dtype=dtype, device="cuda") * 0.02
    return block_output, residual, normed_residual, inject_weight


# Worst case over M in {1, 7, 128, 8192} against the fp64 reference on B300 (sm103):
# bf16 max rel err 7.8e-3 (1 ulp at a binade edge), fp16 below 1e-3 (1 ulp = 9.8e-4);
# the residual is fp32 reordering flipping the final rounding.
_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=1e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 8192])
def test_hc_combine_correctness(dtype, num_tokens):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype
    )

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hc_combine_out_param(dtype):
    block_output, residual, normed_residual, inject_weight = _make_inputs(64, dtype)
    out = torch.empty_like(residual)

    result = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        out=out,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, expected, **_TOLERANCES[dtype])


def test_hc_combine_3d_input():
    dtype = torch.bfloat16
    block_output, residual, normed_residual, inject_weight = _make_inputs(32, dtype)
    block_output = block_output.reshape(4, 8, HIDDEN_SIZE)
    residual = residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)
    normed_residual = normed_residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert out.shape == residual.shape
    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 128, 8243])
@pytest.mark.parametrize("strided_logits", [False, True])
def test_hc_combine_logits_and_norm_correctness(dtype, num_tokens, strided_logits):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        max(num_tokens, 1), dtype
    )
    norm_weight = torch.randn(HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda") * 0.1
    if num_tokens == 0:
        block_output = block_output[:0]
        residual = residual[:0]
        normed_residual = normed_residual[:0]
    gate_logits_contig = F.linear(normed_residual, inject_weight)
    if strided_logits:
        wide = torch.randn(num_tokens, 80, dtype=dtype, device="cuda")
        wide[:, 64 : 64 + HC_COUNT] = gate_logits_contig
        gate_logits = wide[:, 64 : 64 + HC_COUNT]
    else:
        gate_logits = gate_logits_contig

    out = hc_combine_logits(block_output, residual, gate_logits, HC_COUNT, HIDDEN_SIZE)
    combined, normalized = hc_combine_logits_norm(
        block_output,
        residual,
        gate_logits,
        norm_weight,
        1e-6,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    assert out.shape == residual.shape
    assert combined.shape == residual.shape
    assert normalized.shape == residual.shape
    if num_tokens == 0:
        return

    gates = 2.0 * torch.sigmoid(gate_logits_contig.float() / HC_COUNT)
    ref_combined = (
        (
            residual.float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
            + block_output.float().unsqueeze(-2) * gates.unsqueeze(-1)
        )
        .flatten(-2)
        .to(dtype)
    )
    # Match BF16/FP16 combined rounding before per-branch GemmaRMSNorm.
    c_f32 = ref_combined.float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
    inv_rms = torch.rsqrt(c_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref_norm = ((c_f32 * inv_rms).flatten(-2) * (1.0 + norm_weight.float())).to(dtype)

    torch.testing.assert_close(out, ref_combined, **_TOLERANCES[dtype])
    torch.testing.assert_close(combined, ref_combined, **_TOLERANCES[dtype])
    norm_tol = (
        {"atol": 2e-3, "rtol": 2e-3} if dtype == torch.float16 else _TOLERANCES[dtype]
    )
    torch.testing.assert_close(normalized, ref_norm, **norm_tol)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("lowrank", [16, 320])
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 48, 65, 257, 8243])
@pytest.mark.parametrize("padded_down", [False, True])
@pytest.mark.parametrize("fuse_silu", [False, True])
def test_hc_mix_up_gate_correctness(dtype, lowrank, num_tokens, padded_down, fuse_silu):
    from sglang.kernels.ops.elementwise.hc_mix import hc_mix_up_gate

    torch.manual_seed(7)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda")
    w_up = torch.randn(HC_COUNT * HIDDEN_SIZE, lowrank, dtype=dtype, device="cuda") * (
        0.1 / (lowrank / 16) ** 0.5
    )
    if padded_down:
        total = lowrank + HC_COUNT
        down_cols = total + ((-total) % 16)
    else:
        down_cols = lowrank
    down_proj = torch.randn(num_tokens, down_cols, dtype=dtype, device="cuda")

    out = hc_mix_up_gate(
        x, down_proj, w_up, HC_COUNT, HIDDEN_SIZE, lowrank, fuse_silu=fuse_silu
    )
    assert out.shape == (num_tokens, HIDDEN_SIZE)
    assert out.dtype == dtype
    if num_tokens == 0:
        return

    t = F.silu(down_proj[:, :lowrank].float() / HC_COUNT).to(dtype)
    gates = torch.sigmoid(
        F.linear(t.float(), w_up.float()).to(dtype).float()
    ).unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
    ref = (
        (gates * x.float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE)))
        .mean(dim=-2)
        .to(dtype)
    )
    torch.testing.assert_close(out, ref, **_TOLERANCES[dtype])
    if num_tokens == 48 and not padded_down:
        strided = torch.empty(
            num_tokens, HIDDEN_SIZE * 2, dtype=dtype, device="cuda"
        )[:, ::2]
        with pytest.raises(ValueError, match="contiguous"):
            hc_mix_up_gate(
                x,
                down_proj,
                w_up,
                HC_COUNT,
                HIDDEN_SIZE,
                lowrank,
                out=strided,
                fuse_silu=fuse_silu,
            )


def test_hc_combine_logits_non_split_shape():
    # hc_count=5, hidden_size=2048 fails HcCombineSplitKernel's static_assert
    # (256 % 160 != 0) and must compile via the standalone logits JIT module.
    torch.manual_seed(7)
    hc_count, hidden_size, rows = 5, 2048, 4
    block_output = torch.randn(rows, hidden_size, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(
        rows, hc_count * hidden_size, device="cuda", dtype=torch.bfloat16
    )
    gate_logits = torch.randn(rows, hc_count, device="cuda", dtype=torch.bfloat16)
    out = hc_combine_logits(block_output, residual, gate_logits, hc_count, hidden_size)
    a = 2.0 * torch.sigmoid(gate_logits.float() / hc_count)
    ref = (
        (
            residual.float().view(rows, hc_count, hidden_size)
            + a.unsqueeze(-1) * block_output.float().unsqueeze(1)
        )
        .view(rows, hc_count * hidden_size)
        .to(torch.bfloat16)
    )
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_gated_residual_inplace_weight_reload_updates_fused_prefill():
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=256,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        hc.input_mix_weight_down.weight.data.fill_(-0.01)
        hc.block_inject_weight.weight.data.fill_(1.0)
        hc.input_mix_weight_up.weight.data.fill_(0.1)

    x = torch.ones(260, 4 * 256, device="cuda", dtype=torch.bfloat16) * 0.01
    mixed_before, residuals_before = hc.mix(x)
    assert residuals_before[2] is not None and residuals_before[2].ndim == 2

    # Simulate default weight loader in-place copy_ hot reload.
    with torch.no_grad():
        hc.input_mix_weight_down.weight.data.copy_(
            torch.full_like(hc.input_mix_weight_down.weight.data, 0.01)
        )
        hc.block_inject_weight.weight.data.copy_(
            torch.full_like(hc.block_inject_weight.weight.data, 7.0)
        )

    fused = hc._get_fused_down_gate_weight()
    assert torch.all(
        fused[:16] == torch.tensor(0.01, dtype=torch.bfloat16, device="cuda")
    )
    assert torch.all(fused[16:20] == 7.0)
    mixed_after, residuals_after = hc.mix(x)
    assert not torch.equal(residuals_before[2], residuals_after[2])
    assert not torch.equal(mixed_before, mixed_after)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_gated_residual_decode_graph_survives_lazy_prefill_and_memory_reuse():
    """Regression test: lazy M>256 prefill must never rebind Parameter.data and
    free weight memory already captured by an earlier decode CUDA graph."""
    import gc

    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=256,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    torch.manual_seed(11)
    with torch.no_grad():
        hc.input_mix_weight_down.weight.data.normal_(0, 0.05)
        hc.block_inject_weight.weight.data.normal_(0, 0.05)
        hc.input_mix_weight_up.weight.data.normal_(0, 0.05)

    ptr_down_orig = hc.input_mix_weight_down.weight.data_ptr()
    ptr_gate_orig = hc.block_inject_weight.weight.data_ptr()

    # 1) Capture a decode-sized (M=16) CUDA graph BEFORE any M>256 prefill.
    x_dec = torch.randn(16, 4 * 256, device="cuda", dtype=torch.bfloat16) * 0.2
    y_dec = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        ref_mix, ref_res = hc.mix(x_dec)
        ref_comb = hc.combine(y_dec, ref_res)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(2):
            m, r = hc.mix(x_dec)
            hc.combine(y_dec, r)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        g_mix, g_res = hc.mix(x_dec)
        g_comb = hc.combine(y_dec, g_res)
    torch.cuda.synchronize()

    # 2) Run lazy M>256 prefill and poison allocator blocks if anything was freed.
    x_prefill = torch.randn(260, 4 * 256, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        hc.mix(x_prefill)
    assert hc.input_mix_weight_down.weight.data_ptr() == ptr_down_orig
    assert hc.block_inject_weight.weight.data_ptr() == ptr_gate_orig

    gc.collect()
    poison = [
        torch.full((32, 1024), float("nan"), device="cuda", dtype=torch.bfloat16)
        for _ in range(32)
    ]
    del poison

    # 3) Replaying the captured decode graph must still match the original reference.
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_mix, ref_mix, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(g_comb, ref_comb, atol=1e-2, rtol=1e-2)

    # 4) Pre-capture prepare_fused_weights() keeps pointers stable across hot reload.
    hc2 = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        hc2.input_mix_weight_down.weight.data.fill_(-0.02)
        hc2.block_inject_weight.weight.data.fill_(0.5)
        hc2.input_mix_weight_up.weight.data.fill_(0.05)
        hc2.prepare_fused_weights()
    p_down = hc2.input_mix_weight_down.weight.data_ptr()
    p_gate = hc2.block_inject_weight.weight.data_ptr()
    p_fused = hc2._fused_down_gate_weight.data_ptr()
    p_packed = hc2._packed_up_weight.data_ptr()
    with torch.no_grad():
        hc2.input_mix_weight_down.weight.data.copy_(
            torch.full_like(hc2.input_mix_weight_down.weight.data, 0.03)
        )
        hc2.block_inject_weight.weight.data.copy_(
            torch.full_like(hc2.block_inject_weight.weight.data, 2.0)
        )
        hc2.input_mix_weight_up.weight.data.copy_(
            torch.full_like(hc2.input_mix_weight_up.weight.data, 0.08)
        )
        hc2.prepare_fused_weights()
    assert hc2.input_mix_weight_down.weight.data_ptr() == p_down
    assert hc2.block_inject_weight.weight.data_ptr() == p_gate
    assert hc2._fused_down_gate_weight.data_ptr() == p_fused
    assert hc2._packed_up_weight.data_ptr() == p_packed
    fused = hc2._get_fused_down_gate_weight()
    assert fused.data_ptr() == p_fused
    assert torch.all(
        fused[:16] == torch.tensor(0.03, dtype=torch.bfloat16, device="cuda")
    )
    assert torch.all(fused[16:20] == 2.0)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_gated_residual_batch_invariant_across_256_threshold(monkeypatch):
    from sglang.srt.layers import hyperconnection as hc_mod
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    monkeypatch.setattr(hc_mod, "is_batch_invariant_mode_enabled", lambda: True)
    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=512,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    torch.manual_seed(0)
    x_257 = torch.randn(257, 4 * 512, device="cuda", dtype=torch.bfloat16) * 0.1
    y_257 = torch.ones(257, 512, device="cuda", dtype=torch.bfloat16)

    _, res_256 = hc.mix(x_257[:256])
    _, res_257 = hc.mix(x_257)
    assert res_256[2] is None and res_257[2] is None
    out_256 = hc.combine(y_257[:256], res_256)
    out_257 = hc.combine(y_257, res_257)
    assert torch.equal(out_256[0], out_257[0])


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_gated_residual_direct_weight_update_rejected_and_default_refresh_updates_packed_up():
    """Regression: load_format='direct' bypasses prepare_fused_weights(), so once
    packed up-weights are active it must be rejected via _direct_weight_update_error,
    while the default loader's prepare_fused_weights() refreshes packed weights in place."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _direct_weight_update_error,
    )

    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=512,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    assert _direct_weight_update_error(hc) is None

    with torch.no_grad():
        hc.input_mix_weight_up.weight.data.fill_(1.0)
        hc.prepare_fused_weights()
    err = _direct_weight_update_error(hc)
    assert err is not None and "direct" in err
    packed_ptr = hc._packed_up_weight.data_ptr()
    assert torch.all(hc._get_packed_up_weight() == 1.0)

    # Default load_weights calls prepare_fused_weights(), refreshing in place.
    with torch.no_grad():
        hc.input_mix_weight_up.weight.data.copy_(
            torch.full_like(hc.input_mix_weight_up.weight.data, 7.0)
        )
        hc.prepare_fused_weights()
    assert hc._packed_up_weight.data_ptr() == packed_ptr
    assert torch.all(hc._get_packed_up_weight() == 7.0)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_gated_residual_post_capture_prepare_fused_weights_preserves_graph_pointers():
    """Regression: if a loader (e.g. dummy) captures CUDA graphs before
    prepare_fused_weights() runs, the first post-capture live reload calling
    prepare_fused_weights() must NOT rebind w_down.data / w_gate.data (which
    would free storage referenced by captured graphs), and must refresh the
    separate fused and packed buffers in place."""
    import gc

    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=256,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    torch.manual_seed(7)
    with torch.no_grad():
        hc.input_mix_weight_down.weight.copy_(
            torch.randn_like(hc.input_mix_weight_down.weight) * 0.05
        )
        hc.input_mix_weight_up.weight.copy_(
            torch.randn_like(hc.input_mix_weight_up.weight) * 0.05
        )
        hc.block_inject_weight.weight.copy_(
            torch.randn_like(hc.block_inject_weight.weight) * 0.05
        )
    ptr_down_orig = hc.input_mix_weight_down.weight.data_ptr()
    ptr_gate_orig = hc.block_inject_weight.weight.data_ptr()

    # 1) Capture a decode graph BEFORE prepare_fused_weights() has ever run.
    x_dec = torch.randn(8, 4 * 256, device="cuda", dtype=torch.bfloat16) * 0.2
    y_dec = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        _, warm_res = hc.mix(x_dec)
        hc.combine(y_dec, warm_res)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        g_mix, g_res = hc.mix(x_dec)
        g_comb = hc.combine(y_dec, g_res)
    torch.cuda.synchronize()

    # 2) Simulate first live reload: overwrite weights in place and call prepare_fused_weights().
    new_down = torch.randn_like(hc.input_mix_weight_down.weight) * 0.05 + 0.02
    new_up = torch.randn_like(hc.input_mix_weight_up.weight) * 0.05 - 0.03
    new_gate = torch.randn_like(hc.block_inject_weight.weight) * 0.05 + 0.4
    with torch.no_grad():
        hc.input_mix_weight_down.weight.data.copy_(new_down)
        hc.input_mix_weight_up.weight.data.copy_(new_up)
        hc.block_inject_weight.weight.data.copy_(new_gate)
        hc.prepare_fused_weights()

    # Captured parameter pointers must remain intact (no rebind / UAF).
    assert hc.input_mix_weight_down.weight.data_ptr() == ptr_down_orig
    assert hc.block_inject_weight.weight.data_ptr() == ptr_gate_orig
    assert not hc._is_fused_down_gate_aliased(
        hc.input_mix_weight_down.weight, hc.block_inject_weight.weight
    )

    gc.collect()
    poison = [
        torch.full((32, 1024), float("nan"), device="cuda", dtype=torch.bfloat16)
        for _ in range(32)
    ]
    del poison

    # 3) Replaying the captured decode graph must stay valid and reflect updated weights.
    with torch.no_grad():
        xn_dec = hc.hc_norm(x_dec)
        ref_t = torch.nn.functional.silu(
            torch.nn.functional.linear(xn_dec, new_down) / 4.0
        )
        ref_g = torch.sigmoid(torch.nn.functional.linear(ref_t, new_up)).unflatten(
            -1, (4, 256)
        )
        ref_mix_dec = (ref_g * xn_dec.unflatten(-1, (4, 256))).mean(dim=-2)
        ref_inj_dec = (
            2.0 * torch.sigmoid(torch.nn.functional.linear(xn_dec, new_gate) / 4.0)
        ).unsqueeze(-1)
        ref_comb_dec = (
            x_dec.unflatten(-1, (4, 256)) + ref_inj_dec * y_dec.unsqueeze(-2)
        ).flatten(-2)

    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_mix, ref_mix_dec, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(g_comb, ref_comb_dec, atol=1e-2, rtol=1e-2)

    # 4) Prefill / medium-batch fused paths must also reflect updated weights.
    x_mid = torch.randn(64, 4 * 256, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        out_mid, _ = hc.mix(x_mid)
        xn_mid = hc.hc_norm(x_mid)
        ref_t_mid = torch.nn.functional.silu(
            torch.nn.functional.linear(xn_mid, new_down) / 4.0
        )
        ref_g_mid = torch.sigmoid(
            torch.nn.functional.linear(ref_t_mid, new_up)
        ).unflatten(-1, (4, 256))
        ref_mix_mid = (ref_g_mid * xn_mid.unflatten(-1, (4, 256))).mean(dim=-2)
    torch.testing.assert_close(out_mid, ref_mix_mid, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_qwen4_exp_and_mtp_post_load_weights_refresh_hc_packed_weights(monkeypatch):
    """Regression: both Qwen4ExpForConditionalGeneration and Qwen4ExpForCausalLMMTP
    must prepare HC weights on post_load_weights() (dummy/sharded loaders) and
    refresh packed HC weights in place after MTP load_weights() reloads."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=256,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )

    class _DummyTarget(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    # Target post_load_weights() aliases down+gate and packs up-weights pre-capture.
    target = _DummyTarget()
    Qwen4ExpForConditionalGeneration.post_load_weights(target)
    assert target.hc._is_fused_down_gate_aliased(
        target.hc.input_mix_weight_down.weight, target.hc.block_inject_weight.weight
    )
    assert target.hc._packed_up_weight is not None

    # MTP post_load_weights() and load_weights() refresh packed up-weights in place
    # so 48-512 token draft batches see reloaded weights immediately.
    class _DummyMTP(Qwen4ExpForCausalLMMTP):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    mtp = _DummyMTP()
    with torch.no_grad():
        mtp.hc.input_mix_weight_down.weight.data.fill_(0.05)
        mtp.hc.input_mix_weight_up.weight.data.fill_(1.0)
        mtp.hc.block_inject_weight.weight.data.fill_(0.2)
    mtp.post_load_weights()
    packed_ptr = mtp.hc._packed_up_weight.data_ptr()

    x = torch.randn(64, 4 * 256, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        out_before, _ = mtp.hc.mix(x)

    def _fake_parent_load(self, weights, is_mtp=False):
        with torch.no_grad():
            for name, tensor in weights:
                if name == "up":
                    self.hc.input_mix_weight_up.weight.data.copy_(tensor)
        return {"up"}

    monkeypatch.setattr(Qwen3_5ForCausalLMMTP, "load_weights", _fake_parent_load)
    new_up = torch.full_like(mtp.hc.input_mix_weight_up.weight.data, -2.0)
    loaded = mtp.load_weights([("up", new_up)])
    assert loaded == {"up"}
    assert mtp.hc._packed_up_weight.data_ptr() == packed_ptr
    assert torch.all(mtp.hc._get_packed_up_weight() == -2.0)

    with torch.no_grad():
        out_after, _ = mtp.hc.mix(x)
        xn = mtp.hc.hc_norm(x)
        ref_t = torch.nn.functional.silu(
            torch.nn.functional.linear(xn, mtp.hc.input_mix_weight_down.weight) / 4.0
        )
        ref_g = torch.sigmoid(torch.nn.functional.linear(ref_t, new_up)).unflatten(
            -1, (4, 256)
        )
        ref_after = (ref_g * xn.unflatten(-1, (4, 256))).mean(dim=-2)

    assert not torch.allclose(out_before, out_after, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_after, ref_after, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(_IS_HIP, reason="CUDA-only HyperConnection prefill fusion")
def test_gated_residual_prepare_fused_weights_skips_in_deterministic_mode(monkeypatch):
    """Regression: --enable-deterministic-inference is resolved in RuntimeContext
    before ModelRunner.maybe_enable_batch_invariant_mode() runs after load_model().
    prepare_fused_weights() must skip packing and down+gate aliasing when
    deterministic mode is configured, avoiding ~600 MiB of dead packed weights
    and preserving load_format='direct' compatibility, while deterministic decode
    and prefill read live weights instead of stale padded/packed caches."""
    from types import SimpleNamespace

    from sglang.srt.layers import hyperconnection as hc_mod
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _direct_weight_update_error,
    )

    # hidden_size=512 -> hc_count * hidden_size = 2048 so _jit_mix_ok is True on SM100.
    cfg = HyperConnectionConfig(
        hc_count=4,
        hidden_size=512,
        params_dtype=torch.bfloat16,
        hc_lowrank=16,
        hc_per_branch_norm=True,
    )

    # 1) Simulate ModelRunner.load_model() order: RuntimeContext reports
    # enable_deterministic_inference=True before is_batch_invariant_mode_enabled().
    monkeypatch.setattr(hc_mod, "is_batch_invariant_mode_enabled", lambda: False)
    monkeypatch.setattr(
        hc_mod,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=True)
        ),
    )

    hc = GatedResidual(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        hc.input_mix_weight_down.weight.data.fill_(0.05)
        hc.input_mix_weight_up.weight.data.fill_(1.0)
        hc.block_inject_weight.weight.data.fill_(0.2)
    ptr_down = hc.input_mix_weight_down.weight.data_ptr()
    ptr_gate = hc.block_inject_weight.weight.data_ptr()
    hc.prepare_fused_weights()

    assert hc._fused_down_gate_weight is None
    assert hc._packed_up_weight is None
    assert _direct_weight_update_error(hc) is None
    assert hc.input_mix_weight_down.weight.data_ptr() == ptr_down
    assert hc.block_inject_weight.weight.data_ptr() == ptr_gate

    # 2) Simulate ModelRunner.maybe_enable_batch_invariant_mode() before forward.
    monkeypatch.setattr(hc_mod, "is_batch_invariant_mode_enabled", lambda: True)

    # 1-row deterministic decode must use the live up-weight (not _mix_up_weight_padded)
    # so a subsequent direct up-weight update takes effect immediately.
    x_dec = torch.randn(1, 4 * 512, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        out_before, _ = hc.mix(x_dec)
    assert hc._mix_up_weight_padded is None

    with torch.no_grad():
        hc.input_mix_weight_up.weight.data.fill_(-2.0)
        out_after, _ = hc.mix(x_dec)
        xn_dec = hc.hc_norm(x_dec)
        ref_t = torch.nn.functional.silu(
            torch.nn.functional.linear(xn_dec, hc.input_mix_weight_down.weight) / 4.0
        )
        ref_g = torch.sigmoid(
            torch.nn.functional.linear(ref_t, hc.input_mix_weight_up.weight)
        ).unflatten(-1, (4, 512))
        ref_after = (ref_g * xn_dec.unflatten(-1, (4, 512))).mean(dim=-2)

    assert hc._mix_up_weight_padded is None
    assert not torch.allclose(out_before, out_after, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_after, ref_after, atol=1e-2, rtol=1e-2)

    # Medium-batch deterministic prefill skips fused/packed paths too.
    x = torch.randn(64, 4 * 512, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        _, res = hc.mix(x)
    assert res[2] is None
    assert hc._fused_down_gate_weight is None
    assert hc._packed_up_weight is None
    assert _direct_weight_update_error(hc) is None

    # 3) A 32-row batch falls between decode (<=24) and prefill (>=48) fused paths
    # and must skip the batch-invariant lookup altogether.
    calls = 0

    def _counting_batch_invariant() -> bool:
        nonlocal calls
        calls += 1
        return False

    monkeypatch.setattr(
        hc_mod, "is_batch_invariant_mode_enabled", _counting_batch_invariant
    )
    x_32 = torch.randn(32, 4 * 512, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad():
        hc.mix(x_32)
    assert calls == 0


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("strided", [False, True])
def test_hc_combine_logits_fp32_gate_logits(num_tokens, dtype, strided):
    """hc_combine_logits(_norm) accepts fp32 gate_logits (e.g. from hc_mix_sm100)."""
    from sglang.kernels.ops.elementwise.hc_combine import (
        hc_combine_logits,
        hc_combine_logits_norm,
    )

    hc_count, hidden_size = 4, 2560
    eps = 1e-6
    torch.manual_seed(17)
    y = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)
    r = torch.randn(num_tokens, hc_count * hidden_size, device="cuda", dtype=dtype)
    if strided:
        logits_full = torch.randn(
            num_tokens, hc_count + 8, device="cuda", dtype=torch.float32
        )
        logits = logits_full[:, :hc_count]
    else:
        logits = torch.randn(num_tokens, hc_count, device="cuda", dtype=torch.float32)
    norm_weight = torch.randn(hc_count * hidden_size, device="cuda", dtype=dtype) * 0.1

    out_c = hc_combine_logits(y, r, logits, hc_count, hidden_size)
    out_cn, out_n = hc_combine_logits_norm(
        y, r, logits, norm_weight, eps, hc_count, hidden_size
    )

    gates = 2.0 * torch.sigmoid(logits.float() / hc_count)
    ref_c = (
        r.float().unflatten(-1, (hc_count, hidden_size))
        + y.float().unsqueeze(-2) * gates.unsqueeze(-1)
    ).flatten(-2).to(dtype)
    ref_cf = ref_c.float().unflatten(-1, (hc_count, hidden_size))
    inv_rms = torch.rsqrt(ref_cf.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_n = (
        (ref_cf * inv_rms).flatten(-2) * (1.0 + norm_weight.float())
    ).to(dtype)

    torch.testing.assert_close(out_c, ref_c, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_cn, ref_c, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_n, ref_n, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
