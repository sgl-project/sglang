import sys
import types
from collections.abc import Iterator
from unittest import mock

import pytest
import torch
import torch._inductor.config
import torch.nn.functional as F

from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
from sglang.srt.compilation import torch_compile_decoration as tcd
from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    a_bytes = actual.contiguous().view(torch.uint8)
    e_bytes = expected.contiguous().view(torch.uint8)
    assert torch.equal(a_bytes, e_bytes), (
        f"Bitwise mismatch: max abs diff={(actual.float() - expected.float()).abs().max().item()}"
    )


@pytest.fixture(autouse=True)
def batch_invariant_mode() -> Iterator[None]:
    with ops.set_batch_invariant_mode(True):
        yield


def test_compiled_static_mm_and_linear_batch_invariance() -> None:
    """Regression test for #59009: static M=1 bias-free mm and biased F.linear
    under torch.compile(dynamic=False, fullgraph=True) with set_torch_compile_config()."""
    torch.manual_seed(42)
    a = torch.randn(129, 4096, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
    w_t = w.t()
    bias = torch.randn(64, dtype=torch.bfloat16, device="cuda")

    saved_cfg = torch._inductor.config.save_config()
    try:
        tcd.set_torch_compile_config()
        opts = tcd.get_batch_invariant_compile_options()

        # Bias-free static mm: with coordinate_descent_tuning=True, Inductor
        # rewrites static M=1 aten.mm into a pointwise mul+sum reduction.
        compiled_mm = torch.compile(
            lambda x: x @ w_t,
            dynamic=False,
            fullgraph=True,
            options=opts,
        )
        compiled_linear = torch.compile(
            lambda x: F.linear(x, w, bias),
            dynamic=False,
            fullgraph=True,
            options=opts,
        )

        calls = 0
        orig_matmul = ops.matmul_persistent

        def counting_matmul(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_matmul(*args, **kwargs)

        with mock.patch.object(ops, "matmul_persistent", side_effect=counting_matmul):
            ref_mm = compiled_mm(a[:1])
            out_mm_13 = compiled_mm(a[:13])
            out_mm_129 = compiled_mm(a[:129])

            ref_lin = compiled_linear(a[:1])
            out_lin_13 = compiled_linear(a[:13])
            out_lin_129 = compiled_linear(a[:129])

        assert calls >= 6
        _assert_bit_equal(out_mm_13[:1], ref_mm)
        _assert_bit_equal(out_mm_129[:1], ref_mm)
        _assert_bit_equal(out_lin_13[:1], ref_lin)
        _assert_bit_equal(out_lin_129[:1], ref_lin)
    finally:
        torch._inductor.config.load_config(saved_cfg)

    # aten::mm.dtype_out batch invariance + valid disjoint non-contiguous out strides.
    out_ref = torch.empty((1, 64), dtype=torch.float32, device="cuda")
    torch.ops.aten.mm.dtype_out(a[:1], w_t, torch.float32, out=out_ref)
    for rows in (13, 129):
        out = torch.empty((rows, 64), dtype=torch.float32, device="cuda")
        res = torch.ops.aten.mm.dtype_out(a[:rows], w_t, torch.float32, out=out)
        assert res is out
        _assert_bit_equal(out[:1], out_ref)

    disjoint_out = torch.empty_strided(
        (3, 2), (2, 3), dtype=torch.bfloat16, device="cuda"
    )
    a_3 = a[:3, :64].contiguous()
    b_2 = w[:2, :64].t().contiguous()
    res_disjoint = torch.mm(a_3, b_2, out=disjoint_out)
    assert res_disjoint is disjoint_out
    assert disjoint_out.stride() == (2, 3)
    _assert_bit_equal(disjoint_out, torch.mm(a_3, b_2))


def test_deepgemm_padded_activation_cancellation_and_fp16_range() -> None:
    """Padded BF16 activations (a[:1].is_contiguous() != a.is_contiguous()) must
    pick the same GEMM backend across M=1 and M=13, and FP16 addmm.out must not
    overflow intermediates before adding bias or applying alpha < 1."""
    # Exact dot product 257 with bias -256: FP32-accum+bias -> 1.0, BF16-cast+bias -> 0.0.
    raw = torch.zeros((13, 264), dtype=torch.bfloat16, device="cuda")
    raw[:, :256] = 1.0
    raw[:, 0] = 2.0
    a_padded = raw[:, :256]
    assert a_padded[:1].is_contiguous() and not a_padded.is_contiguous()
    b_ones = torch.ones((64, 256), dtype=torch.bfloat16, device="cuda").t()
    bias_neg = torch.full((64,), -256.0, dtype=torch.bfloat16, device="cuda")

    with mock.patch.object(ops, "_can_use_flashinfer_mm_bf16", return_value=False):
        ref_p = torch.empty((1, 64), dtype=torch.bfloat16, device="cuda")
        out_p = torch.empty((13, 64), dtype=torch.bfloat16, device="cuda")
        torch.addmm(bias_neg, a_padded[:1], b_ones, out=ref_p)
        torch.addmm(bias_neg, a_padded, b_ones, out=out_p)
        _assert_bit_equal(ref_p, torch.ones_like(ref_p))
        _assert_bit_equal(out_p[:1], ref_p)

    # FP16 unfused 2D bias: 256 * 256 - 32 = 65504 (max finite FP16, must not be inf).
    a_big = torch.full((4, 256), 16.0, dtype=torch.float16, device="cuda")
    b_big = torch.full((256, 4), 16.0, dtype=torch.float16, device="cuda")
    bias_2d = torch.full((4, 4), -32.0, dtype=torch.float16, device="cuda")
    out_65504 = torch.empty((4, 4), dtype=torch.float16, device="cuda")
    torch.addmm(bias_2d, a_big, b_big, out=out_65504)
    assert torch.isfinite(out_65504).all()
    _assert_bit_equal(out_65504, torch.full_like(out_65504, 65504.0))

    # FP16 alpha=0.5: 65536 * 0.5 = 32768 (must stay finite, beta=0 ignores NaN bias).
    bias_nan = torch.full((4, 4), float("nan"), dtype=torch.float16, device="cuda")
    out_32768 = torch.empty((4, 4), dtype=torch.float16, device="cuda")
    torch.addmm(bias_nan, a_big, b_big, beta=0.0, alpha=0.5, out=out_32768)
    assert torch.isfinite(out_32768).all()
    _assert_bit_equal(out_32768, torch.full_like(out_32768, 32768.0))

    # Mixed-dtype bias must be rejected rather than silently converted.
    with pytest.raises(RuntimeError, match="expected bias dtype"):
        torch.addmm(
            torch.zeros((4,), dtype=torch.float32, device="cuda"),
            a_big,
            b_big,
            out=torch.empty((4, 4), dtype=torch.float16, device="cuda"),
        )


def test_bmm_out_aliasing_empty_and_zero_sizes() -> None:
    torch.manual_seed(7)
    a = torch.randn((4, 16, 16), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((4, 16, 16), dtype=torch.bfloat16, device="cuda")

    ref = torch.empty((1, 16, 16), dtype=torch.bfloat16, device="cuda")
    torch.bmm(a[:1], b[:1], out=ref)

    out = torch.empty((4, 16, 16), dtype=torch.bfloat16, device="cuda")
    assert torch.bmm(a, b, out=out) is out
    _assert_bit_equal(out[:1], ref)

    # Aliasing via monkeypatched torch.bmm and aten.bmm.out (both a and b).
    a_alias = a.clone()
    assert torch.bmm(a_alias, b, out=a_alias) is a_alias
    _assert_bit_equal(a_alias, out)

    b_alias = b.clone()
    assert torch.ops.aten.bmm.out(a, b_alias, out=b_alias) is b_alias
    _assert_bit_equal(b_alias, out)

    # Empty-input aliasing: a=(2, 4, 0) aliased as out must compute zeros before resizing.
    a_k0 = torch.empty((2, 4, 0), dtype=torch.bfloat16, device="cuda")
    b_k0 = torch.empty((2, 0, 3), dtype=torch.bfloat16, device="cuda")
    assert torch.bmm(a_k0, b_k0, out=a_k0) is a_k0
    assert tuple(a_k0.shape) == (2, 4, 3)
    _assert_bit_equal(a_k0, torch.zeros((2, 4, 3), dtype=torch.bfloat16, device="cuda"))

    # Zero-sized M=0, K=0, B=0 tensors.
    assert tuple(
        torch.mm(
            torch.empty((0, 16), dtype=torch.bfloat16, device="cuda"),
            torch.empty((16, 8), dtype=torch.bfloat16, device="cuda"),
        ).shape
    ) == (0, 8)
    assert tuple(
        torch.bmm(
            torch.empty((0, 16, 16), dtype=torch.bfloat16, device="cuda"),
            torch.empty((0, 16, 16), dtype=torch.bfloat16, device="cuda"),
        ).shape
    ) == (0, 16, 16)


def test_out_dispatcher_validation_widened_bmm_and_config_isolation() -> None:
    """Validate .out dtype/shape/K=0 semantics, widened aten::bmm.dtype[_out]
    dispatch, strided 64-bit offset detection, and non-leaking Inductor config."""
    a0 = torch.empty((2, 0), dtype=torch.float32, device="cuda")
    b0 = torch.empty((0, 2), dtype=torch.float32, device="cuda")
    bias_f32 = torch.full((2,), 1.5, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError, match="dtype"):
        torch.addmm(
            bias_f32, a0, b0, out=torch.empty((2, 2), dtype=torch.int32, device="cuda")
        )
    with pytest.raises(RuntimeError, match="incompatible"):
        torch.addmm(
            bias_f32,
            torch.empty((0, 0), dtype=torch.float32, device="cuda"),
            torch.empty((1, 2), dtype=torch.float32, device="cuda"),
            out=torch.empty((0, 2), dtype=torch.float32, device="cuda"),
        )
    out_k0 = torch.empty((2, 2), dtype=torch.float32, device="cuda")
    torch.addmm(bias_f32, a0, b0, alpha=float("inf"), out=out_k0)
    _assert_bit_equal(
        out_k0, torch.full((2, 2), 1.5, dtype=torch.float32, device="cuda")
    )

    out_k0_b0 = torch.empty((2, 2), dtype=torch.float32, device="cuda")
    torch.addmm(
        torch.full((2,), float("nan"), dtype=torch.float32, device="cuda"),
        a0,
        b0,
        beta=0.0,
        alpha=float("inf"),
        out=out_k0_b0,
    )
    _assert_bit_equal(
        out_k0_b0, torch.zeros((2, 2), dtype=torch.float32, device="cuda")
    )

    # K=0 non-unit beta matches native CUDA scalar conversion on FP16/BF16.
    for dtype, beta in ((torch.float16, 0.1), (torch.bfloat16, 0.3)):
        a_e = torch.empty((2, 0), dtype=dtype, device="cuda")
        b_e = torch.empty((0, 2), dtype=dtype, device="cuda")
        bias_e = torch.full((2,), 3.0, dtype=dtype, device="cuda")
        out_e = torch.empty((2, 2), dtype=dtype, device="cuda")
        torch.addmm(bias_e, a_e, b_e, beta=beta, alpha=float("inf"), out=out_e)
        ref_e = torch.mul(
            bias_e.expand(2, 2),
            torch.scalar_tensor(beta, dtype=dtype, device="cuda"),
        )
        _assert_bit_equal(out_e, ref_e)

    # alpha=0 with nonfinite matrix inputs matches native CUDA addmm.out (NaN propagation).
    a_inf = torch.full((2, 4), float("inf"), dtype=torch.float16, device="cuda")
    b_one = torch.ones((4, 2), dtype=torch.float16, device="cuda")
    bias_two = torch.full((2,), 2.0, dtype=torch.float16, device="cuda")
    out_bi_a0 = torch.empty((2, 2), dtype=torch.float16, device="cuda")
    torch.addmm(bias_two, a_inf, b_one, beta=1.0, alpha=0.0, out=out_bi_a0)
    with ops.set_batch_invariant_mode(False):
        out_nat_a0 = torch.empty((2, 2), dtype=torch.float16, device="cuda")
        torch.addmm(bias_two, a_inf, b_one, beta=1.0, alpha=0.0, out=out_nat_a0)
    assert torch.equal(torch.isnan(out_bi_a0), torch.isnan(out_nat_a0))
    assert torch.isnan(out_bi_a0).all()

    # Non-out BMM rejects mismatched batch sizes with RuntimeError (even under -O)
    # and supports native keyword arguments (input=, mat2=).
    with pytest.raises(RuntimeError, match="incompatible"):
        torch.bmm(
            torch.empty((1, 2, 0), dtype=torch.float32, device="cuda"),
            torch.empty((2, 0, 2), dtype=torch.float32, device="cuda"),
        )

    with pytest.raises(RuntimeError, match="dtype"):
        torch.bmm(
            a0[None],
            b0[None],
            out=torch.empty((1, 2, 2), dtype=torch.int32, device="cuda"),
        )
    with pytest.raises(RuntimeError, match="dtype"):
        torch.ops.aten.mm.dtype_out(
            torch.empty((2, 0), dtype=torch.float16, device="cuda"),
            torch.empty((0, 2), dtype=torch.float16, device="cuda"),
            torch.float32,
            out=torch.empty((2, 2), dtype=torch.float16, device="cuda"),
        )

    # Widened BMM dispatch (positional out_dtype, keyword args, direct & compiled).
    torch.manual_seed(11)
    ba = torch.randn((4, 16, 32), dtype=torch.bfloat16, device="cuda")
    bb = torch.randn((4, 32, 16), dtype=torch.bfloat16, device="cuda")
    kw_out = torch.bmm(input=ba, mat2=bb)
    _assert_bit_equal(kw_out, torch.bmm(ba, bb))
    with pytest.raises(RuntimeError, match="out_dtype"):
        torch.bmm(ba, bb, out_dtype=torch.float16)

    # Logprob mismatch must fail test_deterministic even when generated text matches.
    from sglang.test import test_deterministic as td

    def _fake_send_prefix(args, batch_size, prompts, return_full_response):
        return {
            i: [
                {
                    "text": "identical",
                    "meta_info": {"output_token_logprobs": [[-0.1 * batch_size, 42]]},
                }
            ]
            for i in range(len(prompts))
        }

    with mock.patch.object(td, "send_prefix", side_effect=_fake_send_prefix):
        lp_args = td.BenchArgs(
            test_mode="prefix", n_start=10, n_trials=10, return_logprob=True
        )
        lp_counts = td.test_deterministic(lp_args)
    assert any(c > 1 for c in lp_counts)

    pos_out = torch.bmm(ba, bb, torch.float32)
    assert pos_out.dtype == torch.float32
    if "dtype" in torch.ops.aten.bmm.overloads():
        aten_out = torch.ops.aten.bmm.dtype(ba, bb, torch.float32)
        _assert_bit_equal(aten_out, pos_out)
    if "dtype_out" in torch.ops.aten.bmm.overloads():
        buf = torch.empty((4, 16, 16), dtype=torch.float32, device="cuda")
        assert torch.ops.aten.bmm.dtype_out(ba, bb, torch.float32, out=buf) is buf
        _assert_bit_equal(buf, pos_out)

    opts = tcd.get_batch_invariant_compile_options()
    if "dtype" in torch.ops.aten.bmm.overloads():
        compiled_aten_wbmm = torch.compile(
            lambda x, y: torch.ops.aten.bmm.dtype(x, y, torch.float32),
            dynamic=False,
            fullgraph=True,
            options=opts,
        )
        bmm_calls = 0
        orig_bmm_impl = ops._bmm_batch_invariant_impl

        def counting_bmm(*args, **kwargs):
            nonlocal bmm_calls
            bmm_calls += 1
            return orig_bmm_impl(*args, **kwargs)

        with mock.patch.object(
            ops, "_bmm_batch_invariant_impl", side_effect=counting_bmm
        ):
            wbmm_1 = compiled_aten_wbmm(ba[:1], bb[:1])
            wbmm_4 = compiled_aten_wbmm(ba, bb)
        assert bmm_calls >= 2
        _assert_bit_equal(wbmm_4[:1], wbmm_1)
        _assert_bit_equal(wbmm_4, pos_out)

    # Strided 64-bit offset detector covers both large outputs and sparse strides.
    sparse_view = torch.empty((1,), device="meta").as_strided((3, 1, 1), (2**30, 1, 1))
    assert ops._max_strided_offset(sparse_view) >= 2**31
    large_out = torch.empty((129, 4096, 4096), dtype=torch.bfloat16, device="meta")
    assert ops._max_strided_offset(large_out) >= 2**31

    # set_torch_compile_config() must not leak global deterministic Inductor flags.
    saved_cfg = torch._inductor.config.save_config()
    try:
        cfg = torch._inductor.config
        with mock.patch.object(tcd, "is_batch_invariant_compile", return_value=False):
            tcd.set_torch_compile_config()
            before = (
                cfg.deterministic,
                cfg.split_reductions,
                cfg.max_autotune_gemm_backends,
                cfg.coordinate_descent_tuning,
            )
        with mock.patch.object(tcd, "is_batch_invariant_compile", return_value=True):
            tcd.set_torch_compile_config()
            assert cfg.coordinate_descent_tuning is False
        with mock.patch.object(tcd, "is_batch_invariant_compile", return_value=False):
            tcd.set_torch_compile_config()
            after = (
                cfg.deterministic,
                cfg.split_reductions,
                cfg.max_autotune_gemm_backends,
                cfg.coordinate_descent_tuning,
            )
        assert after == before
    finally:
        torch._inductor.config.load_config(saved_cfg)


@pytest.mark.parametrize("fp32_residual", [False, True])
def test_compiled_rmsnorm_fullgraph_batch_invariance(fp32_residual: bool) -> None:
    torch.manual_seed(19)
    hidden = 1536  # Qwen2.5-1.5B hidden width
    norm = RMSNorm(hidden, fp32_residual=fp32_residual).cuda().to(torch.bfloat16)
    x = torch.randn((129, hidden), dtype=torch.bfloat16, device="cuda")
    res_dtype = torch.float32 if fp32_residual else torch.bfloat16
    res = torch.randn((129, hidden), dtype=res_dtype, device="cuda")

    fake_exec = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(rl_on_policy_target=None)
    )
    assert norm._torch_compile_forward(num_tokens=16) is None
    norm.enter_torch_compile(num_tokens=16)
    try:
        with mock.patch("sglang.srt.layers.layernorm.get_exec", new=lambda: fake_exec):
            opts = tcd.get_batch_invariant_compile_options()
            compiled_no_res = torch.compile(
                lambda inp: norm(inp),
                dynamic=False,
                fullgraph=True,
                options=opts,
            )
            compiled_with_res = torch.compile(
                lambda inp, r: norm(inp, r),
                dynamic=False,
                fullgraph=True,
                options=opts,
            )

            ref_y = compiled_no_res(x[:1])
            for rows in (13, 129):
                _assert_bit_equal(compiled_no_res(x[:rows])[:1], ref_y)

            ref_yr, ref_rr = compiled_with_res(x[:1].clone(), res[:1].clone())
            for rows in (13, 129):
                yr, rr = compiled_with_res(x[:rows].clone(), res[:rows].clone())
                _assert_bit_equal(yr[:1], ref_yr)
                _assert_bit_equal(rr[:1], ref_rr)
    finally:
        norm.leave_torch_compile()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
