import pytest
import torch

from sglang.kernels.ops.attention.qknorm_rope_store import (
    apply_qknorm_rope_inplace,
    apply_qknorm_rope_inplace_with_kvcache,
    apply_qknorm_rope_with_fp8_kvcache,
    can_use_fused_qknorm_rope_store,
)
from sglang.kernels.ops.attention.rope import (
    apply_rope_inplace,
    apply_rope_inplace_with_kvcache,
)
from sglang.kernels.ops.kvcache.fused_fp8_qkv_kv_cache import fused_fp8_qkv_kv_cache
from sglang.kernels.ops.layernorm.norm import _jit_qknorm_module
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(
    not is_cuda(), reason="Fused QKNorm + RoPE + KV-store JIT kernel requires CUDA"
)


def _run_ref_qknorm(
    q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, eps: float
):
    if q.shape[0] == 0:
        return
    _jit_qknorm_module(q.shape[-1], q.dtype).qknorm(q, k, qw, kw, eps)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("write_k_in_place", [True, False])
def test_qknorm_rope_store_matches_reference(
    head_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    write_k_in_place: bool,
):
    torch.manual_seed(1234)
    eps = 1e-6
    cos_sin = torch.randn(4096, head_dim, device="cuda", dtype=torch.float32)
    qw = torch.randn(head_dim, device="cuda", dtype=dtype)
    kw = torch.randn(head_dim, device="cuda", dtype=dtype)

    for num_tokens, nq, nk in [
        (0, 32, 4),
        (1, 32, 4),
        (3, 17, 5),
        (16, 40, 8),
        (513, 32, 4),
    ]:
        qkv_ref = torch.randn(
            num_tokens, (nq + 2 * nk) * head_dim, device="cuda", dtype=dtype
        )
        qkv_test = qkv_ref.clone()
        pos = torch.randint(0, 4096, (num_tokens,), device="cuda", dtype=torch.int64)
        loc = torch.randperm(4096, device="cuda")[:num_tokens].to(torch.int64)

        kc_ref = torch.zeros(4096, nk * head_dim, device="cuda", dtype=dtype)
        vc_ref = torch.zeros(4096, nk * head_dim, device="cuda", dtype=dtype)
        kc_test = torch.zeros_like(kc_ref)
        vc_test = torch.zeros_like(kc_ref)

        q_r, k_r, v_r = qkv_ref.split(
            [nq * head_dim, nk * head_dim, nk * head_dim], dim=-1
        )
        q_r3 = q_r.view(num_tokens, nq, head_dim)
        k_r3 = k_r.view(num_tokens, nk, head_dim)
        _run_ref_qknorm(q_r3, k_r3, qw, kw, eps)
        if num_tokens > 0:
            apply_rope_inplace_with_kvcache(
                q_r3,
                k_r3,
                v_r,
                kc_ref,
                vc_ref,
                cos_sin,
                pos,
                loc,
                is_neox=is_neox,
                rope_dim=head_dim,
            )

        q_t, k_t, v_t = qkv_test.split(
            [nq * head_dim, nk * head_dim, nk * head_dim], dim=-1
        )
        k_orig = k_t.clone()
        apply_qknorm_rope_inplace_with_kvcache(
            q_t.view(num_tokens, nq, head_dim),
            k_t.view(num_tokens, nk, head_dim),
            v_t,
            qw,
            kw,
            kc_test,
            vc_test,
            cos_sin,
            pos,
            loc,
            eps=eps,
            is_neox=is_neox,
            head_dim=head_dim,
            write_k_in_place=write_k_in_place,
        )

        assert torch.equal(vc_ref, vc_test)
        if head_dim != 64 or is_neox:
            assert torch.equal(q_r, q_t)
            assert torch.equal(kc_ref, kc_test)
            assert torch.equal(k_r if write_k_in_place else k_orig, k_t)
        else:
            atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            rtol = 1e-2 if dtype == torch.bfloat16 else 2e-3
            torch.testing.assert_close(q_t, q_r, rtol=rtol, atol=atol)
            torch.testing.assert_close(kc_test, kc_ref, rtol=rtol, atol=atol)
            if write_k_in_place:
                torch.testing.assert_close(k_t, k_r, rtol=rtol, atol=atol)
            else:
                assert torch.equal(k_orig, k_t)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_qknorm_rope_no_store_matches_reference(
    head_dim: int, is_neox: bool, dtype: torch.dtype
):
    torch.manual_seed(5678)
    eps = 1e-6
    cos_sin = torch.randn(2048, head_dim, device="cuda", dtype=torch.float32)
    qw = torch.randn(head_dim, device="cuda", dtype=dtype)
    kw = torch.randn(head_dim, device="cuda", dtype=dtype)

    for num_tokens, nq, nk in [(0, 16, 4), (1, 32, 4), (19, 32, 8), (257, 40, 8)]:
        qkv_ref = torch.randn(
            num_tokens, (nq + 2 * nk) * head_dim, device="cuda", dtype=dtype
        )
        qkv_test = qkv_ref.clone()
        pos = torch.randint(0, 2048, (num_tokens,), device="cuda", dtype=torch.int64)

        q_r, k_r, _ = qkv_ref.split(
            [nq * head_dim, nk * head_dim, nk * head_dim], dim=-1
        )
        q_r3 = q_r.view(num_tokens, nq, head_dim)
        k_r3 = k_r.view(num_tokens, nk, head_dim)
        _run_ref_qknorm(q_r3, k_r3, qw, kw, eps)
        if num_tokens > 0:
            apply_rope_inplace(
                q_r3, k_r3, cos_sin, pos, is_neox=is_neox, rope_dim=head_dim
            )

        q_t, k_t, _ = qkv_test.split(
            [nq * head_dim, nk * head_dim, nk * head_dim], dim=-1
        )
        apply_qknorm_rope_inplace(
            q_t.view(num_tokens, nq, head_dim),
            k_t.view(num_tokens, nk, head_dim),
            qw,
            kw,
            cos_sin,
            pos,
            eps=eps,
            is_neox=is_neox,
            head_dim=head_dim,
        )

        if head_dim != 64 or is_neox:
            assert torch.equal(q_r, q_t)
            assert torch.equal(k_r, k_t)
        else:
            atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            rtol = 1e-2 if dtype == torch.bfloat16 else 2e-3
            torch.testing.assert_close(q_t, q_r, rtol=rtol, atol=atol)
            torch.testing.assert_close(k_t, k_r, rtol=rtol, atol=atol)


def test_qknorm_rope_store_mixed_position_and_loc_dtypes():
    """positions=int32 and out_loc=int64 (and vice versa) work seamlessly."""
    torch.manual_seed(99)
    T, nq, nk, D = 32, 32, 4, 128
    qkv_ref = torch.randn(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
    qkv_test = qkv_ref.clone()
    cos_sin = torch.randn(1024, D, device="cuda", dtype=torch.float32)
    qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    pos_i32 = torch.randint(0, 1024, (T,), device="cuda", dtype=torch.int32)
    loc_i64 = torch.randperm(1024, device="cuda")[:T].to(torch.int64)

    kc_ref = torch.zeros(1024, nk * D, device="cuda", dtype=torch.bfloat16)
    vc_ref = torch.zeros_like(kc_ref)
    kc_test = torch.zeros_like(kc_ref)
    vc_test = torch.zeros_like(kc_ref)

    q_r, k_r, v_r = qkv_ref.split([nq * D, nk * D, nk * D], dim=-1)
    _run_ref_qknorm(q_r.view(T, nq, D), k_r.view(T, nk, D), qw, kw, 1e-6)
    apply_rope_inplace_with_kvcache(
        q_r.view(T, nq, D),
        k_r.view(T, nk, D),
        v_r,
        kc_ref,
        vc_ref,
        cos_sin,
        pos_i32.to(torch.int64),
        loc_i64,
        is_neox=True,
        rope_dim=D,
    )

    q_t, k_t, v_t = qkv_test.split([nq * D, nk * D, nk * D], dim=-1)
    apply_qknorm_rope_inplace_with_kvcache(
        q_t.view(T, nq, D),
        k_t.view(T, nk, D),
        v_t,
        qw,
        kw,
        kc_test,
        vc_test,
        cos_sin,
        pos_i32,
        loc_i64,
        eps=1e-6,
        is_neox=True,
        head_dim=D,
    )
    assert torch.equal(q_r, q_t)
    assert torch.equal(k_r, k_t)
    assert torch.equal(kc_ref, kc_test)
    assert torch.equal(vc_ref, vc_test)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("quantize_q", [True, False])
def test_qknorm_rope_store_fp8_matches_reference(
    head_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    quantize_q: bool,
):
    torch.manual_seed(2026)
    eps = 1e-6
    cos_sin = torch.randn(4096, head_dim, device="cuda", dtype=torch.float32)
    qw = torch.randn(head_dim, device="cuda", dtype=dtype)
    kw = torch.randn(head_dim, device="cuda", dtype=dtype)
    k_scale = torch.tensor([0.37], device="cuda", dtype=torch.float32)
    v_scale = torch.tensor([1.43], device="cuda", dtype=torch.float32)

    for num_tokens, nq, nk in [
        (0, 32, 4),
        (1, 32, 4),
        (3, 17, 5),
        (16, 40, 8),
        (513, 32, 4),
    ]:
        qkv_ref = torch.randn(
            num_tokens, (nq + 2 * nk) * head_dim, device="cuda", dtype=dtype
        )
        pos = torch.randint(0, 4096, (num_tokens,), device="cuda", dtype=torch.int64)
        loc = (torch.randperm(4095, device="cuda")[:num_tokens] + 1).to(torch.int64)
        if num_tokens >= 3:
            # Verify padded lane's KV (even with NaN) never corrupts reserved slot 0.
            loc[-1] = 0
            qkv_ref[-1, nq * head_dim :] = float("nan")
        qkv_test = qkv_ref.clone()

        kc_ref = torch.full(
            (4096, nk * head_dim), 1.5, device="cuda", dtype=torch.float8_e4m3fn
        )
        vc_ref = torch.full(
            (4096, nk * head_dim), -2.0, device="cuda", dtype=torch.float8_e4m3fn
        )
        kc_test = kc_ref.clone()
        vc_test = vc_ref.clone()
        slot0_k_orig = kc_test[0].view(torch.uint8).clone()
        slot0_v_orig = vc_test[0].view(torch.uint8).clone()

        q_r, k_r, v_r = qkv_ref.split(
            [nq * head_dim, nk * head_dim, nk * head_dim], dim=-1
        )
        q_r3 = q_r.view(num_tokens, nq, head_dim)
        k_r3 = k_r.view(num_tokens, nk, head_dim)
        _run_ref_qknorm(q_r3, k_r3, qw, kw, eps)
        if num_tokens > 0:
            apply_rope_inplace(
                q_r3, k_r3, cos_sin, pos, is_neox=is_neox, rope_dim=head_dim
            )
            q_r_fp8 = fused_fp8_qkv_kv_cache(
                q=q_r if quantize_q else None,
                k=k_r,
                v=v_r,
                k_cache=kc_ref,
                v_cache=vc_ref,
                cache_loc=loc,
                k_scale=k_scale,
                v_scale=v_scale,
                reserved_skip_index=0,
            )
            q_r_out = q_r_fp8 if quantize_q else q_r
        else:
            q_r_out = (
                torch.empty(0, nq * head_dim, device="cuda", dtype=torch.float8_e4m3fn)
                if quantize_q
                else q_r
            )

        q_t, k_t, v_t = qkv_test.split(
            [nq * head_dim, nk * head_dim, nk * head_dim], dim=-1
        )
        q_t_out = apply_qknorm_rope_with_fp8_kvcache(
            q_t.view(num_tokens, nq, head_dim),
            k_t.view(num_tokens, nk, head_dim),
            v_t,
            qw,
            kw,
            kc_test,
            vc_test,
            cos_sin,
            pos,
            loc,
            k_scale,
            v_scale,
            eps=eps,
            is_neox=is_neox,
            head_dim=head_dim,
            quantize_q=quantize_q,
            reserved_skip_index=0,
        )

        assert torch.equal(kc_test[0].view(torch.uint8), slot0_k_orig)
        assert torch.equal(vc_test[0].view(torch.uint8), slot0_v_orig)
        assert torch.equal(vc_ref.view(torch.uint8), vc_test.view(torch.uint8))
        assert q_t_out.dtype == (torch.float8_e4m3fn if quantize_q else dtype)

        if head_dim != 64 or is_neox:
            if quantize_q:
                assert torch.equal(q_r_out.view(torch.uint8), q_t_out.view(torch.uint8))
            else:
                assert torch.equal(q_r_out, q_t_out)
            assert torch.equal(kc_ref.view(torch.uint8), kc_test.view(torch.uint8))
        else:
            if quantize_q:
                torch.testing.assert_close(
                    q_t_out.float(), q_r_out.float(), rtol=0.15, atol=0.15
                )
            else:
                atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                rtol = 1e-2 if dtype == torch.bfloat16 else 2e-3
                torch.testing.assert_close(q_t_out, q_r_out, rtol=rtol, atol=atol)
            torch.testing.assert_close(
                kc_test.float(), kc_ref.float(), rtol=0.15, atol=0.15
            )


def test_init_guards_and_unregistered_submodules():
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding, get_rope

    rope = get_rope(128, rotary_dim=128, max_position=4096, base=1000000).cuda()
    qn = RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn = RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)

    assert can_use_fused_qknorm_rope_store(128, rope, qn, kn, torch.bfloat16)

    # Unsupported head_dim, partial rotary, mismatched eps, FP32 norm weights, and MRotary
    rope_96 = get_rope(96, rotary_dim=96, max_position=4096, base=1000000).cuda()
    qn_96 = RMSNorm(96, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn_96 = RMSNorm(96, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    assert not can_use_fused_qknorm_rope_store(
        96, rope_96, qn_96, kn_96, torch.bfloat16
    )

    rope_partial = get_rope(128, rotary_dim=64, max_position=4096, base=1000000).cuda()
    assert not can_use_fused_qknorm_rope_store(
        128, rope_partial, qn, kn, torch.bfloat16
    )

    kn_diff_eps = RMSNorm(128, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    assert not can_use_fused_qknorm_rope_store(
        128, rope, qn, kn_diff_eps, torch.bfloat16
    )

    qn_fp32 = RMSNorm(
        128, eps=1e-6, weight_dtype=torch.float32, cast_x_before_out_mul=True
    ).cuda()
    kn_fp32 = RMSNorm(
        128, eps=1e-6, weight_dtype=torch.float32, cast_x_before_out_mul=True
    ).cuda()
    assert not can_use_fused_qknorm_rope_store(
        128, rope, qn_fp32, kn_fp32, torch.bfloat16
    )

    mrope = MRotaryEmbedding(
        128, 128, 4096, 1000000, True, torch.float32, mrope_section=[16, 24, 24]
    ).cuda()
    assert not can_use_fused_qknorm_rope_store(128, mrope, qn, kn, torch.bfloat16)

    # set_qk_norm must not duplicate q_norm/k_norm in RadixAttention state_dict.
    attn = RadixAttention(
        32, 128, 128**-0.5, 4, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
    )
    assert attn.q_norm is qn and attn.k_norm is kn
    assert "q_norm.weight" not in attn.state_dict()
    assert "k_norm.weight" not in attn.state_dict()


@pytest.mark.parametrize("quantize_q", [True, False])
def test_qknorm_rope_store_fp8_torch_compile(quantize_q: bool):
    """apply_qknorm_rope_with_fp8_kvcache must trace and return a Tensor under torch.compile."""
    T, nq, nk, D = 8, 8, 2, 128

    def fn(q, k, v, qw, kw, kc, vc, cos_sin, pos, loc, ks, vs):
        return apply_qknorm_rope_with_fp8_kvcache(
            q,
            k,
            v,
            qw,
            kw,
            kc,
            vc,
            cos_sin,
            pos,
            loc,
            ks,
            vs,
            eps=1e-6,
            is_neox=True,
            head_dim=D,
            quantize_q=quantize_q,
        ).view(T, nq, D)

    qkv = torch.randn(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
    qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    kc = torch.zeros(64, nk * D, device="cuda", dtype=torch.float8_e4m3fn)
    vc = torch.zeros_like(kc)
    cos_sin = torch.randn(1024, D, device="cuda", dtype=torch.float32)
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    loc = torch.arange(1, T + 1, device="cuda", dtype=torch.int64)
    ks = torch.ones(1, device="cuda", dtype=torch.float32)
    vs = torch.ones(1, device="cuda", dtype=torch.float32)

    out = torch.compile(fn, fullgraph=True, backend="eager")(
        q.view(T, nq, D),
        k.view(T, nk, D),
        v,
        qw,
        kw,
        kc,
        vc,
        cos_sin,
        pos,
        loc,
        ks,
        vs,
    )
    assert out.shape == (T, nq, D)
    assert out.dtype == (torch.float8_e4m3fn if quantize_q else torch.bfloat16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
