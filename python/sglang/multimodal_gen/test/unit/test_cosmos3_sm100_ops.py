# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Cosmos3 Blackwell SM100 fused ops and asymmetric FlashInfer varlen."""

from __future__ import annotations

import itertools
import types
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
    set_fa_ver,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
    FlashInferCuteDSLImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import cosmos3_sm100_ops as ops
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    _apply_qwen3_qk_norm_rope,
    _Sm120LinearMethod,
)

_IS_SM100 = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 10
    and torch.cuda.get_device_capability()[1] in (0, 3)
)


def _require_sm100():
    if not _IS_SM100:
        pytest.skip("Requires Blackwell SM100/SM103 CUDA device")


def _quality_ctx(quality: str):
    batch = types.SimpleNamespace(
        sampling_params=types.SimpleNamespace(quality=quality), extra={}
    )
    return set_forward_context(
        current_timestep=0, attn_metadata=None, forward_batch=batch, quality=quality
    )


_FAKE_TP_GROUP = types.SimpleNamespace(
    world_size=1,
    rank_in_group=0,
    all_reduce=lambda x: x,
    all_gather=lambda x, dim=-1: x,
)


def _make_gate_up_proj(
    hidden_size: int = 512,
    intermediate_size: int = 512,
    *,
    bias: bool = False,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> MergedColumnParallelLinear:
    with patch(
        "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
        return_value=_FAKE_TP_GROUP,
    ):
        layer = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=bias,
            gather_output=False,
        ).to(device=device, dtype=dtype)
    torch.nn.init.normal_(layer.weight, std=0.02)
    return layer


def _fp64_qknorm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    *,
    round_norm_before_rope: bool,
) -> torch.Tensor:
    b, s, h, d = x.shape
    half = d // 2
    xf = x.double()
    wf = weight.double()
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    xn = xf * inv_rms * wf
    if round_norm_before_rope:
        xn = xn.to(x.dtype).double()
    cs = cos_sin_cache[positions].double().view(b, s, 1, d)
    cos = cs[..., :half]
    sin = cs[..., half:]
    x1, x2 = xn[..., :half], xn[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


@torch.no_grad()
def test_quack_swiglu_eligibility_guards():
    _require_sm100()
    if ops._get_quack_swiglu_runtime() is None:
        pytest.skip("quack not installed")

    device = torch.device("cuda")
    proj = _make_gate_up_proj(hidden_size=512, intermediate_size=512, device=device)
    x = torch.randn(2, 256, 512, dtype=torch.bfloat16, device=device)

    with _quality_ctx("lossless"):
        assert ops.can_use_cosmos3_sm100_quack_swiglu(x, proj)

        # _Sm120LinearMethod subclass is also unquantized on SM100.
        proj_sm120 = _make_gate_up_proj(
            hidden_size=512, intermediate_size=512, device=device
        )
        proj_sm120.quant_method = _Sm120LinearMethod()
        assert ops.can_use_cosmos3_sm100_quack_swiglu(x, proj_sm120)

        # Small M (< 512) is skipped.
        x_small = torch.randn(1, 256, 512, dtype=torch.bfloat16, device=device)
        assert not ops.can_use_cosmos3_sm100_quack_swiglu(x_small, proj)

        # Non-BF16 is skipped.
        assert not ops.can_use_cosmos3_sm100_quack_swiglu(x.half(), proj)

        # Bias is skipped.
        proj_bias = _make_gate_up_proj(
            hidden_size=512, intermediate_size=512, bias=True, device=device
        )
        assert not ops.can_use_cosmos3_sm100_quack_swiglu(x, proj_bias)

        # Custom quantized subclass is skipped.
        class _FakeQuantMethod(UnquantizedLinearMethod):
            pass

        proj_q = _make_gate_up_proj(
            hidden_size=512, intermediate_size=512, device=device
        )
        proj_q.quant_method = _FakeQuantMethod()
        assert not ops.can_use_cosmos3_sm100_quack_swiglu(x, proj_q)

        # Non-SM100 device is skipped.
        with patch.object(ops, "is_sm100_device", return_value=False):
            assert not ops.can_use_cosmos3_sm100_quack_swiglu(x, proj)

        # Autograd enabled is skipped.
        with torch.enable_grad():
            assert not ops.can_use_cosmos3_sm100_quack_swiglu(x, proj)

    # quality="exact" must always bypass.
    with _quality_ctx("exact"):
        assert not ops.can_use_cosmos3_sm100_quack_swiglu(x, proj)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 256, 1024),
        (1, 4097, 1024),
        (2, 3360, 1024),
    ],
)
@torch.no_grad()
def test_quack_swiglu_matches_eager_and_beats_fp64_oracle(shape):
    _require_sm100()
    if ops._get_quack_swiglu_runtime() is None:
        pytest.skip("quack not installed")

    torch.manual_seed(42)
    device = torch.device("cuda")
    hidden_size = shape[-1]
    intermediate_size = 1024
    proj = _make_gate_up_proj(
        hidden_size=hidden_size, intermediate_size=intermediate_size, device=device
    )
    act_fn = SiluAndMul()
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)

    with _quality_ctx("lossless"):
        assert ops.can_use_cosmos3_sm100_quack_swiglu(x, proj)
        fused = ops.cosmos3_sm100_quack_swiglu(x, proj)

    gate_up, _ = proj(x)
    eager = act_fn(gate_up)

    # FP64 oracle
    x64 = x.double()
    w64 = proj.weight.double()
    gu64 = F.linear(x64, w64)
    g64, u64 = gu64.chunk(2, dim=-1)
    oracle = F.silu(g64) * u64

    rms_eager = (eager.double() - oracle).pow(2).mean().sqrt().item()
    rms_fused = (fused.double() - oracle).pow(2).mean().sqrt().item()
    assert fused.shape == eager.shape
    assert fused.dtype == torch.bfloat16
    assert rms_fused <= rms_eager + 1e-6
    assert (fused - eager).abs().max().item() <= 0.15


@torch.no_grad()
def test_quack_swiglu_cuda_graph_bit_exact():
    _require_sm100()
    if ops._get_quack_swiglu_runtime() is None:
        pytest.skip("quack not installed")

    torch.manual_seed(7)
    device = torch.device("cuda")
    proj = _make_gate_up_proj(hidden_size=512, intermediate_size=512, device=device)
    x = torch.randn(2, 512, 512, dtype=torch.bfloat16, device=device)

    with _quality_ctx("lossless"):
        # Warmup before capture
        eager_out = ops.cosmos3_sm100_quack_swiglu(x, proj)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = ops.cosmos3_sm100_quack_swiglu(x, proj)
        graph.replay()
        torch.cuda.synchronize()

    assert torch.equal(eager_out, graph_out)


@torch.no_grad()
def test_ragged_qknorm_rope_pack_eligibility_guards():
    _require_sm100()
    device = torch.device("cuda")
    b, s_gen, hq, hkv, d = 2, 64, 16, 4, 128
    qkv = torch.randn(b, s_gen, hq + 2 * hkv, d, dtype=torch.bfloat16, device=device)
    ku = torch.randn(1, 12, hkv, d, dtype=torch.bfloat16, device=device)
    vu = torch.randn(1, 12, hkv, d, dtype=torch.bfloat16, device=device)
    kc = torch.randn(1, 20, hkv, d, dtype=torch.bfloat16, device=device)
    vc = torch.randn(1, 20, hkv, d, dtype=torch.bfloat16, device=device)
    nq = RMSNorm(d, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    nk = RMSNorm(d, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    cs = torch.randn(b * s_gen, d, dtype=torch.float32, device=device)
    pos = torch.arange(b * s_gen, dtype=torch.int64, device=device)

    with _quality_ctx("lossless"):
        assert ops.can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
            qkv, ku, vu, kc, vc, nq, nk, hq, hkv, d, cs, pos
        )
        # Empty prefix falls back cleanly.
        ku_empty = torch.empty(1, 0, hkv, d, dtype=torch.bfloat16, device=device)
        vu_empty = torch.empty(1, 0, hkv, d, dtype=torch.bfloat16, device=device)
        assert not ops.can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
            qkv, ku_empty, vu_empty, kc, vc, nq, nk, hq, hkv, d, cs, pos
        )
        # Non-contiguous qkv falls back cleanly.
        assert not ops.can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
            qkv.transpose(0, 1), ku, vu, kc, vc, nq, nk, hq, hkv, d, cs, pos
        )
        with patch.object(ops, "is_sm100_device", return_value=False):
            assert not ops.can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
                qkv, ku, vu, kc, vc, nq, nk, hq, hkv, d, cs, pos
            )

    # quality="exact" must always bypass.
    with _quality_ctx("exact"):
        assert not ops.can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
            qkv, ku, vu, kc, vc, nq, nk, hq, hkv, d, cs, pos
        )


@pytest.mark.parametrize(
    (
        "branch_batch",
        "seq_u",
        "seq_c",
        "seq_gen",
        "round_norm_before_rope",
        "permute_pos",
    ),
    [
        (1, 16, 120, 257, False, False),
        (2, 33, 19, 128, False, True),
        (1, 64, 12, 32, True, False),
    ],
)
@torch.no_grad()
def test_ragged_qknorm_rope_pack_matches_baseline_and_fp64_oracle(
    branch_batch: int,
    seq_u: int,
    seq_c: int,
    seq_gen: int,
    round_norm_before_rope: bool,
    permute_pos: bool,
):
    _require_sm100()
    torch.manual_seed(123)
    device = torch.device("cuda")
    b = 2 * branch_batch
    hq, hkv, d = 32, 8, 128

    qkv = torch.randn(b, seq_gen, hq + 2 * hkv, d, dtype=torch.bfloat16, device=device)
    ku = torch.randn(branch_batch, seq_u, hkv, d, dtype=torch.bfloat16, device=device)
    vu = torch.randn(branch_batch, seq_u, hkv, d, dtype=torch.bfloat16, device=device)
    kc = torch.randn(branch_batch, seq_c, hkv, d, dtype=torch.bfloat16, device=device)
    vc = torch.randn(branch_batch, seq_c, hkv, d, dtype=torch.bfloat16, device=device)
    nq = RMSNorm(d, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    nk = RMSNorm(d, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    torch.nn.init.normal_(nq.weight, mean=1.0, std=0.1)
    torch.nn.init.normal_(nk.weight, mean=1.0, std=0.1)
    cs = torch.randn(b * seq_gen, d, dtype=torch.float32, device=device)
    pos = (
        torch.randperm(b * seq_gen, dtype=torch.int64, device=device)
        if permute_pos
        else torch.arange(b * seq_gen, dtype=torch.int64, device=device)
    )

    with _quality_ctx("lossless"):
        assert ops.can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
            qkv, ku, vu, kc, vc, nq, nk, hq, hkv, d, cs, pos
        )
        q_var, k_var, v_var, cu_q, cu_k = ops.cosmos3_sm100_ragged_qknorm_rope_pack(
            qkv,
            ku,
            vu,
            kc,
            vc,
            nq,
            nk,
            hq,
            hkv,
            d,
            cs,
            pos,
            round_norm_before_rope=round_norm_before_rope,
        )

    # Baseline path
    qkv_ref = qkv.clone()
    q_r, k_r = _apply_qwen3_qk_norm_rope(
        qkv_ref[:, :, :hq, :],
        qkv_ref[:, :, hq : hq + hkv, :],
        nq,
        nk,
        d,
        cs,
        pos,
        round_norm_before_rope=round_norm_before_rope,
    )
    v_r = qkv_ref[:, :, hq + hkv :, :]
    q_var_ref = q_r.reshape(b * seq_gen, hq, d)
    k_pieces, v_pieces, k_lens = [], [], []
    for i in range(branch_batch):
        k_pieces.extend((ku[i], k_r[i]))
        v_pieces.extend((vu[i], v_r[i]))
        k_lens.append(seq_u + seq_gen)
    for i in range(branch_batch):
        k_pieces.extend((kc[i], k_r[branch_batch + i]))
        v_pieces.extend((vc[i], v_r[branch_batch + i]))
        k_lens.append(seq_c + seq_gen)
    k_var_ref = torch.cat(k_pieces, dim=0)
    v_var_ref = torch.cat(v_pieces, dim=0)

    assert cu_q == tuple(i * seq_gen for i in range(b + 1))
    assert cu_k == tuple(itertools.accumulate(k_lens, initial=0))
    # V and prefix K must be bit-exact.
    assert torch.equal(v_var, v_var_ref)
    for seg_i in range(branch_batch):
        off = cu_k[seg_i]
        assert torch.equal(k_var[off : off + seq_u], ku[seg_i])
    for seg_i in range(branch_batch):
        off = cu_k[branch_batch + seg_i]
        assert torch.equal(k_var[off : off + seq_c], kc[seg_i])

    # FP64 oracle parity
    q64 = _fp64_qknorm_rope(
        qkv[:, :, :hq, :],
        nq.weight,
        cs,
        pos,
        1e-6,
        round_norm_before_rope=round_norm_before_rope,
    ).reshape(b * seq_gen, hq, d)
    k64_gen = _fp64_qknorm_rope(
        qkv[:, :, hq : hq + hkv, :],
        nk.weight,
        cs,
        pos,
        1e-6,
        round_norm_before_rope=round_norm_before_rope,
    )
    k64_pieces = []
    for i in range(branch_batch):
        k64_pieces.extend((ku[i].double(), k64_gen[i]))
    for i in range(branch_batch):
        k64_pieces.extend((kc[i].double(), k64_gen[branch_batch + i]))
    k64 = torch.cat(k64_pieces, dim=0)

    rms_q_fused = (q_var.double() - q64).pow(2).mean().sqrt().item()
    rms_q_ref = (q_var_ref.double() - q64).pow(2).mean().sqrt().item()
    rms_k_fused = (k_var.double() - k64).pow(2).mean().sqrt().item()
    rms_k_ref = (k_var_ref.double() - k64).pow(2).mean().sqrt().item()

    assert rms_q_fused <= rms_q_ref * 1.01 + 1e-6
    assert rms_k_fused <= rms_k_ref * 1.01 + 1e-6
    assert (q_var - q_var_ref).abs().max().item() <= 0.07
    assert (k_var - k_var_ref).abs().max().item() <= 0.07


def _dense_asymmetric_reference(
    q_var: torch.Tensor,
    k_var: torch.Tensor,
    v_var: torch.Tensor,
    q_bounds: tuple[int, ...],
    k_bounds: tuple[int, ...],
    scale: float,
) -> torch.Tensor:
    outs = []
    for (qs, qe), (ks, ke) in zip(
        zip(q_bounds[:-1], q_bounds[1:]), zip(k_bounds[:-1], k_bounds[1:])
    ):
        qi = q_var[qs:qe].unsqueeze(0).transpose(1, 2)
        ki = k_var[ks:ke].unsqueeze(0).transpose(1, 2)
        vi = v_var[ks:ke].unsqueeze(0).transpose(1, 2)
        oi = F.scaled_dot_product_attention(
            qi, ki, vi, scale=scale, enable_gqa=(qi.shape[1] != ki.shape[1])
        )
        outs.append(oi.transpose(1, 2).squeeze(0))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def test_flashinfer_cute_dsl_asymmetric_varlen_matches_dense_oracle():
    _require_sm100()
    torch.manual_seed(99)
    device = torch.device("cuda")
    hq, hkv, d = 32, 8, 128
    scale = d**-0.5
    sq0, sq1 = 1024, 1024
    sk0, sk1 = 1040, 1144

    q = torch.randn(sq0 + sq1, hq, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(sk0 + sk1, hkv, d, dtype=torch.bfloat16, device=device)
    v = torch.randn(sk0 + sk1, hkv, d, dtype=torch.bfloat16, device=device)
    q_bounds = (0, sq0, sq0 + sq1)
    k_bounds = (0, sk0, sk0 + sk1)
    cu_q = torch.tensor(q_bounds, dtype=torch.int32, device=device)
    cu_k = torch.tensor(k_bounds, dtype=torch.int32, device=device)

    impl = FlashInferCuteDSLImpl(
        num_heads=hq, head_size=d, causal=False, softmax_scale=scale, num_kv_heads=hkv
    )
    assert impl.supports_asymmetric_varlen

    out_host = impl.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=cu_q,
        max_seqlen=max(sq0, sq1),
        cu_seqlens_host=q_bounds,
        cu_seqlens_k=cu_k,
        max_seqlen_k=max(sk0, sk1),
        cu_seqlens_k_host=k_bounds,
    )
    out_dyn = impl.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=cu_q,
        max_seqlen=max(sq0, sq1),
        cu_seqlens_k=cu_k,
        max_seqlen_k=max(sk0, sk1),
    )
    ref = _dense_asymmetric_reference(q, k, v, q_bounds, k_bounds, scale)

    assert torch.equal(out_host, out_dyn)
    assert (out_host - ref).abs().max().item() < 5e-3

    # Short sequence (< 1024) must route cleanly to FA fallback on asymmetric varlen.
    q_s = torch.randn(128, hq, d, dtype=torch.bfloat16, device=device)
    k_s = torch.randn(160, hkv, d, dtype=torch.bfloat16, device=device)
    v_s = torch.randn(160, hkv, d, dtype=torch.bfloat16, device=device)
    qb_s = (0, 64, 128)
    kb_s = (0, 72, 160)
    cu_qs = torch.tensor(qb_s, dtype=torch.int32, device=device)
    cu_ks = torch.tensor(kb_s, dtype=torch.int32, device=device)
    out_s = impl.forward_varlen(
        q_s,
        k_s,
        v_s,
        cu_seqlens=cu_qs,
        max_seqlen=64,
        cu_seqlens_host=qb_s,
        cu_seqlens_k=cu_ks,
        max_seqlen_k=88,
        cu_seqlens_k_host=kb_s,
    )
    ref_s = _dense_asymmetric_reference(q_s, k_s, v_s, qb_s, kb_s, scale)
    assert (out_s - ref_s).abs().max().item() < 5e-3


@torch.no_grad()
def test_dynamic_cudnn_sdpa_asymmetric_varlen_routing_and_exact_bypass():
    _require_sm100()
    set_fa_ver(4)
    torch.manual_seed(101)
    device = torch.device("cuda")
    hq, hkv, d = 32, 8, 128
    scale = d**-0.5
    sq0, sq1 = 1024, 1024
    sk0, sk1 = 1040, 1144

    q = torch.randn(sq0 + sq1, hq, d, dtype=torch.bfloat16, device=device)
    k = torch.randn(sk0 + sk1, hkv, d, dtype=torch.bfloat16, device=device)
    v = torch.randn(sk0 + sk1, hkv, d, dtype=torch.bfloat16, device=device)
    q_bounds = (0, sq0, sq0 + sq1)
    k_bounds = (0, sk0, sk0 + sk1)
    cu_q = torch.tensor(q_bounds, dtype=torch.int32, device=device)
    cu_k = torch.tensor(k_bounds, dtype=torch.int32, device=device)

    impl = DynamicCudnnSDPAImpl(
        num_heads=hq, head_size=d, causal=False, softmax_scale=scale, num_kv_heads=hkv
    )
    assert impl.flashinfer_cute_dsl_impl is not None

    fi_calls = 0
    fa_calls = 0
    orig_fi = impl.flashinfer_cute_dsl_impl.forward_varlen
    orig_fa = impl.fa_impl.forward_varlen

    def spy_fi(*args, **kwargs):
        nonlocal fi_calls
        fi_calls += 1
        return orig_fi(*args, **kwargs)

    def spy_fa(*args, **kwargs):
        nonlocal fa_calls
        fa_calls += 1
        return orig_fa(*args, **kwargs)

    with (
        patch.object(
            impl.flashinfer_cute_dsl_impl, "forward_varlen", side_effect=spy_fi
        ),
        patch.object(impl.fa_impl, "forward_varlen", side_effect=spy_fa),
    ):
        with _quality_ctx("lossless"):
            out_lossless = impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_q,
                max_seqlen=1024,
                cu_seqlens_host=q_bounds,
                cu_seqlens_k=cu_k,
                max_seqlen_k=1144,
                cu_seqlens_k_host=k_bounds,
            )
        assert fi_calls == 1 and fa_calls == 0

        with _quality_ctx("exact"):
            out_exact = impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_q,
                max_seqlen=1024,
                cu_seqlens_host=q_bounds,
                cu_seqlens_k=cu_k,
                max_seqlen_k=1144,
                cu_seqlens_k_host=k_bounds,
            )
        assert fi_calls == 1 and fa_calls == 1

    out_fa_direct = orig_fa(
        q,
        k,
        v,
        cu_seqlens=cu_q,
        max_seqlen=1024,
        cu_seqlens_host=q_bounds,
        cu_seqlens_k=cu_k,
        max_seqlen_k=1144,
        cu_seqlens_k_host=k_bounds,
    )
    assert torch.equal(out_exact, out_fa_direct)
    assert (out_lossless - out_exact).abs().max().item() < 5e-3

    # RuntimeError on FlashInfer falls back to FA and records the failed plan key.
    with patch.object(
        impl.flashinfer_cute_dsl_impl,
        "forward_varlen",
        side_effect=RuntimeError("synthetic fi failure"),
    ):
        with _quality_ctx("lossless"):
            out_fb = impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_q,
                max_seqlen=1024,
                cu_seqlens_host=q_bounds,
                cu_seqlens_k=cu_k,
                max_seqlen_k=1144,
                cu_seqlens_k_host=k_bounds,
            )
    assert torch.equal(out_fb, out_fa_direct)
    assert len(impl._flashinfer_failed_plans) == 1
