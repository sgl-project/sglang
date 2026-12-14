# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo fused q/k-norm + RoPE + K/V store (BF16 Q; FP8 K/V for the global pool, BF16
K/V for the BF16 SWA window sub-pool, SGLANG_OPT_SWA_KV_CACHE_DTYPE): bitwise against
the unfused chain (fused_qk_rmsnorm_from_qkv -> apply_rope(is_neox=False) -> K/V
store), RoPE (sliding) and no-RoPE (global) layers.

* fused_qk_rmsnorm_from_qkv against the per-head fused_rmsnorm path
  (SGLANG_ERGO_FUSE_QK_NORM);
* Triton per-row kernel (SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV);
* token-major kernel fused_qk_rope_kv_rows (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV=5,
  rows 2; SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_ROWS, rows 1);
* CuTe QKV GEMM epilogue (SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE) against the plain warp
  split-K GEMM with the same tactic plus the unfused chain (sm_107 tactics only).

Ergo-1 TP8 per-rank shapes: 8 q heads + 1 k + 1 v head of 128, fp32 norm weights.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="needs CUDA",
)

HD, NQ, NKV, HIDDEN = 128, 8, 1, 8192
QS, KS = NQ * HD, NKV * HD
N_QKV = QS + 2 * KS
EPS = 1e-6
FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16
KV_DTYPES = [FP8, BF16]


def _bits(x):
    return x.view(torch.uint8) if x.element_size() == 1 else x.view(torch.int16)


def _ndiff(a, b):
    assert a.dtype == b.dtype
    return int((_bits(a) != _bits(b)).sum())


@pytest.fixture(scope="module")
def env():
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(1234)
    inv = 1.0 / (
        10000.0 ** (torch.arange(0, HD, 2, device=dev, dtype=torch.float32) / HD)
    )
    f = torch.outer(torch.arange(65536, device=dev, dtype=torch.float32), inv)
    return dict(
        dev=dev,
        g=g,
        cs=torch.cat([f.cos(), f.sin()], dim=-1).contiguous(),
        qw=(1.0 + 0.1 * torch.randn(HD, device=dev, generator=g)).float(),
        kw=(1.0 + 0.1 * torch.randn(HD, device=dev, generator=g)).float(),
        ks=torch.tensor([0.75], device=dev),
        vs=torch.tensor([0.5], device=dev),
    )


def _inputs(env, m, slots):
    g, dev = env["g"], env["dev"]
    qkv = (torch.randn(m, N_QKV, device=dev, generator=g) * 2.0).to(BF16)
    pos = torch.randint(0, 60000, (m,), device=dev, generator=g)
    loc = torch.randperm(slots, device=dev, generator=g)[:m].to(torch.int64)
    return qkv, pos, loc


def _caches(env, slots, kvdt):
    g, dev = env["g"], env["dev"]
    return tuple(
        torch.randn(slots, KS, device=dev, generator=g).to(BF16).to(kvdt)
        for _ in range(2)
    )


def _unfused(env, qkv, pos, loc, kc, vc, rope):
    from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace
    from sglang.kernels.ops.kvcache.fused_fp8_qkv_kv_cache import (
        fused_fp8_qkv_kv_cache,
    )
    from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_qk_rmsnorm_from_qkv

    m = qkv.shape[0]
    q, k = fused_qk_rmsnorm_from_qkv(
        qkv, env["qw"], env["kw"], EPS, q_size=QS, k_size=KS, head_dim=HD
    )
    v = qkv[:, QS + KS : QS + 2 * KS].contiguous()
    if rope:
        apply_rope_with_cos_sin_cache_inplace(
            q=q.view(m, NQ, HD),
            k=k.view(m, NKV, HD),
            cos_sin_cache=env["cs"],
            positions=pos,
            is_neox=False,
        )
    if kc.dtype == FP8:
        fused_fp8_qkv_kv_cache(None, k, v, kc, vc, loc, env["ks"], env["vs"])
    else:
        kc[loc] = k
        vc[loc] = v
    return q


def _per_row(env, qkv, pos, loc, kc, vc, rope):
    from sglang.kernels.ops.layernorm.fused_rmsnorm import (
        fused_qk_rmsnorm_rope_kv_from_qkv,
    )

    return fused_qk_rmsnorm_rope_kv_from_qkv(
        qkv,
        env["qw"],
        env["kw"],
        EPS,
        q_size=QS,
        k_size=KS,
        head_dim=HD,
        k_cache=kc,
        v_cache=vc,
        cache_loc=loc,
        k_scale=env["ks"],
        v_scale=env["vs"],
        positions=pos if rope else None,
        cos_sin_cache=env["cs"] if rope else None,
    )


def _assert_same(q1, q2, k1, v1, k2, v2, bk, bv, loc):
    untouched = torch.ones(k1.shape[0], dtype=torch.bool, device=k1.device)
    untouched[loc] = False
    assert q1.dtype == q2.dtype == BF16
    assert _ndiff(q1, q2) == 0
    assert _ndiff(k1[loc], k2[loc]) == 0
    assert _ndiff(v1[loc], v2[loc]) == 0
    assert _ndiff(k1[untouched], bk[untouched]) == 0
    assert _ndiff(v1[untouched], bv[untouched]) == 0


@pytest.mark.parametrize("m", [1, 8, 300])
def test_qk_norm_from_qkv(env, m):
    from sglang.kernels.ops.layernorm.fused_rmsnorm import (
        fused_qk_rmsnorm_from_qkv,
        fused_rmsnorm,
    )

    qkv, _, _ = _inputs(env, m, 4096)
    q, k = fused_qk_rmsnorm_from_qkv(
        qkv, env["qw"], env["kw"], EPS, q_size=QS, k_size=KS, head_dim=HD
    )
    q_ref = fused_rmsnorm(qkv[:, :QS].contiguous().view(-1, HD), env["qw"], EPS)
    k_ref = fused_rmsnorm(
        qkv[:, QS : QS + KS].contiguous().view(-1, HD), env["kw"], EPS
    )
    assert _ndiff(q, q_ref.view(m, QS)) == 0
    assert _ndiff(k, k_ref.view(m, KS)) == 0


@pytest.mark.parametrize("m", [1, 8, 16, 300])
@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("kvdt", KV_DTYPES)
def test_triton_per_row(env, m, rope, kvdt):
    slots = 4096
    qkv, pos, loc = _inputs(env, m, slots)
    bk, bv = _caches(env, slots, kvdt)
    k1, v1, k2, v2 = bk.clone(), bv.clone(), bk.clone(), bv.clone()
    q1 = _per_row(env, qkv, pos, loc, k1, v1, rope)
    q2 = _unfused(env, qkv, pos, loc, k2, v2, rope)
    _assert_same(q1, q2, k1, v1, k2, v2, bk, bv, loc)


@pytest.mark.parametrize("m", [1, 7, 144, 1000])
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("kvdt", KV_DTYPES)
def test_token_rows(env, m, rows, rope, kvdt):
    from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
        fused_qk_rope_kv_rows,
    )

    slots = 4096
    qkv, pos, loc = _inputs(env, m, slots)
    bk, bv = _caches(env, slots, kvdt)
    k1, v1, k2, v2 = bk.clone(), bv.clone(), bk.clone(), bv.clone()
    q1 = fused_qk_rope_kv_rows(
        qkv,
        env["qw"],
        env["kw"],
        EPS,
        q_size=QS,
        k_size=KS,
        head_dim=HD,
        k_cache=k1,
        v_cache=v1,
        cache_loc=loc,
        k_scale=env["ks"],
        v_scale=env["vs"],
        positions=pos if rope else None,
        cos_sin_cache=env["cs"] if rope else None,
        rows=rows,
    )
    q2 = _per_row(env, qkv, pos, loc, k2, v2, rope)
    _assert_same(q1, q2, k1, v1, k2, v2, bk, bv, loc)


def _epilogue_cases():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return [pytest.param(0, 0, None, marks=pytest.mark.skip(reason="sm_107 only"))]
    # ergo.py _QKV_EPILOGUE_TACTICS_SM107 (TP8) and _SM107_TP4 (n_q heads, m, tactic)
    return [
        (NQ, 8, (16, 8, 256, 16, 2)),
        (NQ, 16, (16, 8, 256, 16, 2)),
        (2 * NQ, 8, (16, 8, 256, 16, 2)),
    ]


@pytest.mark.parametrize("nq,m,tactic", _epilogue_cases())
@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("kvdt", KV_DTYPES)
@pytest.mark.parametrize("early_trigger", [False, True])
def test_qkv_gemm_epilogue(env, nq, m, tactic, rope, kvdt, early_trigger):
    from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk_qkv as qk
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
        WarpSplitKTactic,
        run_warp_splitk_dense,
    )
    from sglang.kernels.ops.layernorm.fused_rmsnorm import (
        fused_qk_rmsnorm_rope_kv_from_qkv,
    )

    g, dev = env["g"], env["dev"]
    nkv, slots = nq // NQ, 4096
    qs, ks = nq * HD, nkv * KS
    n = qs + 2 * ks
    tac = WarpSplitKTactic(*tactic)
    w = (torch.randn(n, HIDDEN, device=dev, generator=g) * 0.02).to(BF16)
    x = torch.randn(m, HIDDEN, device=dev, generator=g).to(BF16)
    pos = torch.randint(0, 60000, (m,), device=dev, generator=g)
    loc = torch.randperm(slots, device=dev, generator=g)[:m].to(torch.int64)
    plain = torch.empty(m, n, device=dev, dtype=BF16)
    run_warp_splitk_dense(x, w.T, plain, False, tac)
    bk, bv = (
        torch.randn(slots, ks, device=dev, generator=g).to(BF16).to(kvdt)
        for _ in range(2)
    )
    k1, v1, k2, v2 = bk.clone(), bv.clone(), bk.clone(), bv.clone()
    scratch = torch.empty(m, n, device=dev, dtype=BF16)
    common = dict(k_scale=env["ks"], v_scale=env["vs"], cache_loc=loc)
    common |= dict(positions=pos if rope else None)
    common |= dict(cos_sin_cache=env["cs"] if rope else None)
    q1 = qk.run_qkv_norm_rope_kv(
        x,
        w.T,
        scratch,
        tac,
        q_weight=env["qw"],
        k_weight=env["kw"],
        eps=EPS,
        num_q_heads=nq,
        num_kv_heads=nkv,
        k_cache=k1,
        v_cache=v1,
        early_trigger=early_trigger,
        **common,
    )
    assert _ndiff(scratch, plain) == 0
    q2 = fused_qk_rmsnorm_rope_kv_from_qkv(
        plain,
        env["qw"],
        env["kw"],
        EPS,
        q_size=qs,
        k_size=ks,
        head_dim=HD,
        k_cache=k2,
        v_cache=v2,
        **common,
    )
    _assert_same(q1, q2, k1, v1, k2, v2, bk, bv, loc)
