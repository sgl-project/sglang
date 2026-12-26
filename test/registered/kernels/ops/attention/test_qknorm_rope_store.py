from types import SimpleNamespace
from unittest.mock import patch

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
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("write_k_in_place", [True, False])
def test_qknorm_rope_store_matches_reference(
    head_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    pos_dtype: torch.dtype,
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
        pos = torch.randint(0, 4096, (num_tokens,), device="cuda", dtype=pos_dtype)
        loc = torch.randperm(4096, device="cuda")[:num_tokens].to(pos_dtype)

        kc_ref = torch.zeros(4096, nk * head_dim, device="cuda", dtype=dtype)
        vc_ref = torch.zeros(4096, nk * head_dim, device="cuda", dtype=dtype)
        kc_test = torch.zeros_like(kc_ref)
        vc_test = torch.zeros_like(vc_ref)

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

        # V-cache copy is always bit-exact.
        assert torch.equal(vc_ref, vc_test)

        # Head dims 128/256 (all modes) and 64 NeoX are bit-for-bit identical;
        # head_dim=64 GPT-J (1 pack/lane) can differ by <=1 ULP from FMA contraction order.
        if head_dim != 64 or is_neox:
            assert torch.equal(q_r, q_t)
            assert torch.equal(kc_ref, kc_test)
            if write_k_in_place:
                assert torch.equal(k_r, k_t)
            else:
                assert torch.equal(k_orig, k_t)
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
    """positions=int32 and out_loc=int64 (or vice versa) should work seamlessly."""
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


def test_can_use_fused_qknorm_rope_store_guards():
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding, get_rope

    rope = get_rope(128, rotary_dim=128, max_position=4096, base=1000000).cuda()
    qn = RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn = RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)

    assert can_use_fused_qknorm_rope_store(128, rope, qn, kn, torch.bfloat16)

    # Unsupported head dim
    rope_96 = get_rope(96, rotary_dim=96, max_position=4096, base=1000000).cuda()
    qn_96 = RMSNorm(96, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn_96 = RMSNorm(96, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    assert not can_use_fused_qknorm_rope_store(
        96, rope_96, qn_96, kn_96, torch.bfloat16
    )

    # Partial rotary dim
    rope_partial = get_rope(128, rotary_dim=64, max_position=4096, base=1000000).cuda()
    assert not can_use_fused_qknorm_rope_store(
        128, rope_partial, qn, kn, torch.bfloat16
    )

    # Mismatched norm eps
    kn_diff_eps = RMSNorm(128, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    assert not can_use_fused_qknorm_rope_store(
        128, rope, qn, kn_diff_eps, torch.bfloat16
    )

    # RL on-policy FP32 norm weights / cast_x_before_out_mul must be rejected
    qn_fp32 = RMSNorm(
        128, eps=1e-6, weight_dtype=torch.float32, cast_x_before_out_mul=True
    ).cuda()
    kn_fp32 = RMSNorm(
        128, eps=1e-6, weight_dtype=torch.float32, cast_x_before_out_mul=True
    ).cuda()
    assert not can_use_fused_qknorm_rope_store(
        128, rope, qn_fp32, kn_fp32, torch.bfloat16
    )

    # MRotaryEmbedding must be rejected
    mrope = MRotaryEmbedding(
        128, 128, 4096, 1000000, True, torch.float32, mrope_section=[16, 24, 24]
    ).cuda()
    assert not can_use_fused_qknorm_rope_store(128, mrope, qn, kn, torch.bfloat16)


def test_radix_attention_qknorm_rope_store_does_not_register_submodules():
    """set_qk_norm must not duplicate q_norm/k_norm in RadixAttention state_dict."""
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import get_rope

    rope = get_rope(128, rotary_dim=128, max_position=4096, base=1000000).cuda()
    qn = RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn = RMSNorm(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    attn = RadixAttention(
        32, 128, 128**-0.5, 4, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
    )
    assert attn.q_norm is qn
    assert attn.k_norm is kn
    assert "q_norm.weight" not in attn.state_dict()
    assert "k_norm.weight" not in attn.state_dict()


@pytest.mark.parametrize("can_fuse_kv", [True, False])
@pytest.mark.parametrize("is_decode", [True, False])
def test_radix_attention_dispatches_fused_qknorm_rope_store(
    can_fuse_kv: bool, is_decode: bool
):
    """Verify RadixAttention routes BF16 KV to 3-in-1 store and non-BF16 KV to 2-in-1."""
    from sglang.kernels.ops.attention import qknorm_rope_store as qrs
    from sglang.kernels.ops.attention.rope import FusedSetKVBufferArg
    from sglang.srt.layers import radix_attention as ra_mod
    from sglang.srt.layers.attention import fused_set_kv_buffer as fskb
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.model_executor.forward_mode import ForwardMode

    T, nq, nk, D = 8, 8, 2, 128
    rope = get_rope(D, rotary_dim=D, max_position=1024, base=1000000).cuda()
    qn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    attn = RadixAttention(
        nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
    )

    qkv = torch.randn(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    loc = torch.arange(T, device="cuda", dtype=torch.int64)
    kc = torch.zeros(64, nk * D, device="cuda", dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)

    fb = SimpleNamespace(
        forward_mode=ForwardMode.DECODE if is_decode else ForwardMode.EXTEND,
        out_cache_loc=loc,
    )
    recorded_save_kv = []

    class DummyBackend:
        def forward(self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw):
            recorded_save_kv.append(save_kv_cache)
            return q_in.reshape(T, nq * D)

    with (
        patch.object(fskb, "enable_fused_set_kv_buffer", return_value=can_fuse_kv),
        patch.object(
            fskb,
            "create_fused_set_kv_buffer_arg",
            return_value=FusedSetKVBufferArg(v, kc, vc, loc),
        ),
        patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend()),
        patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
        patch.object(
            qrs,
            "apply_qknorm_rope_inplace_with_kvcache",
            wraps=qrs.apply_qknorm_rope_inplace_with_kvcache,
        ) as m_fused,
        patch.object(
            qrs,
            "apply_qknorm_rope_inplace",
            wraps=qrs.apply_qknorm_rope_inplace,
        ) as m_nostore,
    ):
        attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    if can_fuse_kv:
        m_fused.assert_called_once()
        m_nostore.assert_not_called()
        assert m_fused.call_args.kwargs["write_k_in_place"] is (not is_decode)
        assert recorded_save_kv == [False]
    else:
        m_fused.assert_not_called()
        m_nostore.assert_called_once()
        assert recorded_save_kv == [True]


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("quantize_q", [True, False])
def test_qknorm_rope_store_fp8_matches_reference(
    head_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    pos_dtype: torch.dtype,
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
        pos = torch.randint(0, 4096, (num_tokens,), device="cuda", dtype=pos_dtype)
        # Include reserved_skip_index=0 on the last token when num_tokens >= 3 to test padding skip.
        loc = (torch.randperm(4095, device="cuda")[:num_tokens] + 1).to(pos_dtype)
        if num_tokens >= 3:
            loc[-1] = 0
            # Verify padded lane's KV (even with NaN) never corrupts slot 0.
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

        # Reserved slot 0 must stay untouched and V-cache quantization is always bit-exact.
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


@pytest.mark.parametrize("is_decode", [True, False])
@pytest.mark.parametrize("quantize_q", [True, False])
def test_radix_attention_dispatches_fused_qknorm_rope_store_fp8(
    is_decode: bool, quantize_q: bool
):
    """Verify RadixAttention routes FP8 KV cache targets to 3-in-1 FP8 fusion."""
    from sglang.kernels.ops.attention import qknorm_rope_store as qrs
    from sglang.srt.layers import radix_attention as ra_mod
    from sglang.srt.layers.attention import fused_set_kv_buffer as fskb
    from sglang.srt.layers.attention.trtllm_mha_backend import FusedKVWriteTarget
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.model_executor.forward_mode import ForwardMode

    T, nq, nk, D = 8, 8, 2, 128
    rope = get_rope(D, rotary_dim=D, max_position=1024, base=1000000).cuda()
    qn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    attn = RadixAttention(
        nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
    )

    qkv = torch.randn(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    loc = torch.arange(1, T + 1, device="cuda", dtype=torch.int64)
    kc = torch.zeros(64, nk * D, device="cuda", dtype=torch.float8_e4m3fn)
    vc = torch.zeros_like(kc)
    ks = torch.ones(1, device="cuda", dtype=torch.float32)
    vs = torch.ones(1, device="cuda", dtype=torch.float32)

    fb = SimpleNamespace(
        forward_mode=ForwardMode.DECODE if is_decode else ForwardMode.EXTEND,
        out_cache_loc=loc,
    )
    recorded = []

    class DummyFP8Backend:
        def fused_kv_write_target(self, layer, forward_batch, *, allow_extend=False):
            assert allow_extend is True
            return FusedKVWriteTarget(
                k_cache=kc,
                v_cache=vc,
                cache_loc=loc,
                k_scale=ks,
                v_scale=vs,
                quantize_q=quantize_q,
            )

        def forward(self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw):
            recorded.append((save_kv_cache, q_in.dtype))
            return torch.zeros(T, nq * D, device=q_in.device, dtype=torch.bfloat16)

    class DummyHybridWrapper:
        def __init__(self, inner):
            self.inner = inner

        def resolve(self, forward_mode):
            return self.inner

        def forward(self, *args, **kwargs):
            return self.inner.forward(*args, **kwargs)

    backend = DummyHybridWrapper(DummyFP8Backend()) if is_decode else DummyFP8Backend()

    with (
        patch.object(fskb, "enable_fused_set_kv_buffer", return_value=False),
        patch.object(ra_mod, "get_attn_backend", return_value=backend),
        patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
        patch.object(
            qrs,
            "apply_qknorm_rope_with_fp8_kvcache",
            wraps=qrs.apply_qknorm_rope_with_fp8_kvcache,
        ) as m_fp8,
        patch.object(
            qrs,
            "apply_qknorm_rope_inplace",
            wraps=qrs.apply_qknorm_rope_inplace,
        ) as m_nostore,
    ):
        attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    m_fp8.assert_called_once()
    m_nostore.assert_not_called()
    assert m_fp8.call_args.kwargs["quantize_q"] is quantize_q
    expected_q_dtype = torch.float8_e4m3fn if quantize_q else torch.bfloat16
    assert recorded == [(False, expected_q_dtype)]


def test_radix_attention_fp8_skips_padded_extend():
    """Padded extend batches must fall back to 2-in-1 QKNorm+RoPE so backend narrows KV writes."""
    from sglang.kernels.ops.attention import qknorm_rope_store as qrs
    from sglang.srt.layers import radix_attention as ra_mod
    from sglang.srt.layers.attention import fused_set_kv_buffer as fskb
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.model_executor.forward_mode import ForwardMode

    T, nq, nk, D = 8, 8, 2, 128
    rope = get_rope(D, rotary_dim=D, max_position=1024, base=1000000).cuda()
    qn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    kn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    attn = RadixAttention(
        nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
    )

    qkv = torch.randn(T, (nq + 2 * nk) * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    loc = torch.arange(1, T + 1, device="cuda", dtype=torch.int64)
    fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, out_cache_loc=loc)

    class FailIfQueriedBackend:
        def fused_kv_write_target(self, *args, **kwargs):
            raise AssertionError(
                "fused_kv_write_target should not run on padded extend"
            )

    called_real_rows = []

    def fake_real_rows(
        layer, real_n, q_in, k_in, v_in, forward_batch, save_kv_cache, **kw
    ):
        called_real_rows.append((real_n, save_kv_cache, q_in.dtype))
        return torch.zeros(T, nq * D, device=q_in.device, dtype=torch.bfloat16)

    with (
        patch.object(fskb, "enable_fused_set_kv_buffer", return_value=False),
        patch.object(ra_mod, "get_attn_backend", return_value=FailIfQueriedBackend()),
        patch.object(ra_mod, "padded_extend_real_tokens", return_value=5),
        patch.object(ra_mod, "_attention_on_real_rows", side_effect=fake_real_rows),
        patch.object(
            qrs,
            "apply_qknorm_rope_with_fp8_kvcache",
            wraps=qrs.apply_qknorm_rope_with_fp8_kvcache,
        ) as m_fp8,
        patch.object(
            qrs,
            "apply_qknorm_rope_inplace",
            wraps=qrs.apply_qknorm_rope_inplace,
        ) as m_nostore,
    ):
        attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    m_fp8.assert_not_called()
    m_nostore.assert_called_once()
    assert called_real_rows == [(5, True, torch.bfloat16)]


@pytest.mark.parametrize(
    "q_dtype, kv_shape, use_hnd, kv_cache_layout, expect_fused",
    [
        (torch.bfloat16, (20, 4, 64, 128), True, "hnd", False),
        (torch.float16, (64, 4, 128), False, "nhd", False),
        (torch.bfloat16, (64, 4, 128), False, "nhd", True),
    ],
)
def test_radix_attention_bf16_layout_and_dtype_dispatch(
    q_dtype: torch.dtype,
    kv_shape: tuple[int, ...],
    use_hnd: bool,
    kv_cache_layout: str,
    expect_fused: bool,
):
    """4D HND and mixed FP16/BF16 must fall back to 2-in-1; 3D NHD BF16 uses 3-in-1."""
    from sglang.kernels.ops.attention import qknorm_rope_store as qrs
    from sglang.srt.layers import radix_attention as ra_mod
    from sglang.srt.layers.attention import fused_set_kv_buffer as fskb
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.model_executor.forward_mode import ForwardMode

    T, nq, nk, D = 8, 8, 4, 128
    rope = get_rope(D, rotary_dim=D, max_position=1024, base=1000000).cuda()
    qn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=q_dtype)
    kn = RMSNorm(D, eps=1e-6).to(device="cuda", dtype=q_dtype)
    attn = RadixAttention(
        nq, D, D**-0.5, nk, layer_id=0, rotary_emb=rope, q_norm=qn, k_norm=kn
    )

    qkv = torch.randn(T, (nq + 2 * nk) * D, device="cuda", dtype=q_dtype)
    q, k, v = qkv.split([nq * D, nk * D, nk * D], dim=-1)
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    loc = torch.arange(T, device="cuda", dtype=torch.int64)
    k_buf = torch.zeros(kv_shape, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.zeros_like(k_buf)

    layer_kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
    router = SimpleNamespace(
        sub_pool=lambda _name: None,
        read=lambda _layer_id: layer_kv,
    )
    pool = SimpleNamespace(
        dtype=torch.bfloat16,
        use_hnd=use_hnd,
        kv_cache_layout=kv_cache_layout,
        layer_router=router,
    )
    recorded_save_kv = []

    class DummyBackend:
        def __init__(self, kv_pool):
            self.token_to_kv_pool = kv_pool

        def forward(self, q_in, k_in, v_in, layer, forward_batch, save_kv_cache, **kw):
            recorded_save_kv.append(save_kv_cache)
            return q_in.reshape(T, nq * D)

    fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, out_cache_loc=loc)

    with (
        patch.object(
            fskb, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
        ),
        patch.object(fskb, "is_cp_active", return_value=False),
        patch.object(fskb, "get_token_to_kv_pool", return_value=pool),
        patch.object(fskb, "get_kv_layers", return_value=router),
        patch.object(ra_mod, "get_attn_backend", return_value=DummyBackend(pool)),
        patch.object(ra_mod, "padded_extend_real_tokens", return_value=None),
        patch.object(
            qrs,
            "apply_qknorm_rope_inplace_with_kvcache",
            wraps=qrs.apply_qknorm_rope_inplace_with_kvcache,
        ) as m_fused,
        patch.object(
            qrs,
            "apply_qknorm_rope_inplace",
            wraps=qrs.apply_qknorm_rope_inplace,
        ) as m_nostore,
    ):
        attn(q, k, v, fb, save_kv_cache=True, positions=pos)

    if expect_fused:
        m_fused.assert_called_once()
        m_nostore.assert_not_called()
        assert recorded_save_kv == [False]
    else:
        m_fused.assert_not_called()
        m_nostore.assert_called_once()
        assert recorded_save_kv == [True]


@pytest.mark.parametrize("quantize_q", [True, False])
def test_qknorm_rope_store_fp8_torch_compile(quantize_q: bool):
    """apply_qknorm_rope_with_fp8_kvcache must trace and return a Tensor under torch.compile."""
    T, nq, nk, D = 8, 8, 2, 128

    def fn(q, k, v, qw, kw, kc, vc, cos_sin, pos, loc, ks, vs):
        out = apply_qknorm_rope_with_fp8_kvcache(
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
        )
        return out.view(T, nq, D)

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

    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    out = compiled(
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


def test_qknorm_rope_store_rejects_misaligned_and_overlapping_inputs():
    """Direct C++ kernel wrappers must reject misaligned pointers and overlapping rows."""
    T, nq, nk, D = 4, 4, 2, 128
    qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    cos_sin = torch.randn(128, D, device="cuda", dtype=torch.float32)
    pos = torch.arange(T, device="cuda", dtype=torch.int64)

    q_raw = torch.randn(T * nq * D + 1, device="cuda", dtype=torch.bfloat16)
    q_unaligned = q_raw[1:].view(T, nq, D)
    k_ok = torch.randn(T, nk, D, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="alignment"):
        apply_qknorm_rope_inplace(
            q_unaligned, k_ok, qw, kw, cos_sin, pos, eps=1e-6, is_neox=True, head_dim=D
        )

    q_overlap = torch.randn(1, nq, D, device="cuda", dtype=torch.bfloat16).expand(
        T, -1, -1
    )
    with pytest.raises(RuntimeError, match="overlap"):
        apply_qknorm_rope_inplace(
            q_overlap,
            k_ok.clone(),
            qw,
            kw,
            cos_sin,
            pos,
            eps=1e-6,
            is_neox=True,
            head_dim=D,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
