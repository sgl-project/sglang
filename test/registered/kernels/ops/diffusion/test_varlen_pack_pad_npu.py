# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU bit-exact parity and guard tests for varlen pack/scatter kernels."""

from __future__ import annotations

import sys
import types
from unittest import mock

import pytest
import torch

import sglang.kernels.ops.diffusion.layout.varlen_pack_pad_npu_triton as npu_mod
from sglang.kernels.ops.diffusion import (
    build_inv_indices,
    can_use_fused_pack_segmented_qkv_npu,
    can_use_fused_scatter_to_padded_npu,
    fused_pack_segmented_qkv,
    fused_pack_segmented_qkv_npu,
    fused_scatter_to_padded,
    fused_scatter_to_padded_npu,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_pack_segmented(qp, kp, vp, qm, km, vm, indices):
    qf = torch.cat([qp, qm], dim=1)
    kf = torch.cat([kp, km], dim=1)
    vf = torch.cat([vp, vm], dim=1)
    idx = indices.to(torch.long)
    return (
        qf.reshape(-1, *qf.shape[-2:]).index_select(0, idx),
        kf.reshape(-1, *kf.shape[-2:]).index_select(0, idx),
        vf.reshape(-1, *vf.shape[-2:]).index_select(0, idx),
    )


def _eager_scatter(out_unpad, indices, bs, seq):
    idx = indices.to(torch.long)
    out = out_unpad.new_zeros((bs * seq, *out_unpad.shape[-2:]))
    out.index_copy_(0, idx, out_unpad)
    return out.view(bs, seq, *out_unpad.shape[-2:])


def test_registry_advertises_npu_for_segmented_pack_and_scatter():
    import sglang.kernels.ops.diffusion as diff_ops
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    seg_spec = registry.get_backend(
        "diffusion.varlen_pack_segmented_qkv", KernelBackend.TRITON
    )
    assert seg_spec is not None
    assert CapabilityRequirement.NPU in seg_spec.capabilities
    assert CapabilityRequirement.CUDA in seg_spec.capabilities

    scat_spec = registry.get_backend(
        "diffusion.varlen_scatter_to_padded", KernelBackend.TRITON
    )
    assert scat_spec is not None
    assert CapabilityRequirement.NPU in scat_spec.capabilities
    assert CapabilityRequirement.CUDA in scat_spec.capabilities

    pack_spec = registry.get_backend("diffusion.varlen_pack_qkv", KernelBackend.TRITON)
    assert pack_spec is not None
    assert CapabilityRequirement.NPU not in pack_spec.capabilities

    assert diff_ops.fused_pack_segmented_qkv_npu is fused_pack_segmented_qkv_npu
    assert (
        diff_ops.can_use_fused_pack_segmented_qkv_npu
        is can_use_fused_pack_segmented_qkv_npu
    )
    assert diff_ops.fused_scatter_to_padded_npu is fused_scatter_to_padded_npu
    assert (
        diff_ops.can_use_fused_scatter_to_padded_npu
        is can_use_fused_scatter_to_padded_npu
    )


def test_cpu_tensors_rejected():
    qp = torch.randn(1, 4, 4, 64, dtype=torch.bfloat16)
    qm = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    idx = torch.tensor([0, 2, 5, 11], dtype=torch.int32)
    inv = build_inv_indices(idx, 12)
    out_u = torch.randn(4, 4, 64, dtype=torch.bfloat16)

    assert not can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
    assert not can_use_fused_scatter_to_padded_npu(out_u, inv, 1, 12)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "B,P,S,H,D,strided,keep_ratio",
    [
        (1, 0, 17, 4, 64, False, 0.7),
        (1, 17, 0, 4, 64, False, 0.7),
        (1, 1, 17, 1, 64, False, 0.5),
        (1, 17, 65, 24, 128, False, 0.8),
        (2, 19, 33, 24, 128, True, 0.75),
        (4, 1, 1, 12, 128, True, 0.5),
        (1, 64, 512, 40, 128, False, 1.0),
        (2, 8, 16, 8, 64, False, 0.0),
    ],
)
def test_fused_pack_segmented_qkv_npu_bit_exact(
    dtype, idx_dtype, B, P, S, H, D, strided, keep_ratio
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    if strided:
        p_packed = torch.randn(B, P, 3, H, D, device=dev, dtype=dtype)
        m_packed = torch.randn(B, S, 3, H, D, device=dev, dtype=dtype)
        qp, kp, vp = p_packed[:, :, 0], p_packed[:, :, 1], p_packed[:, :, 2]
        qm, km, vm = m_packed[:, :, 0], m_packed[:, :, 1], m_packed[:, :, 2]
        assert not qp.is_contiguous() and not qm.is_contiguous()
    else:
        qp = torch.randn(B, P, H, D, device=dev, dtype=dtype)
        kp = torch.randn(B, P, H, D, device=dev, dtype=dtype)
        vp = torch.randn(B, P, H, D, device=dev, dtype=dtype)
        qm = torch.randn(B, S, H, D, device=dev, dtype=dtype)
        km = torch.randn(B, S, H, D, device=dev, dtype=dtype)
        vm = torch.randn(B, S, H, D, device=dev, dtype=dtype)

    total = B * (P + S)
    if keep_ratio == 0.0:
        indices = torch.empty(0, device=dev, dtype=idx_dtype)
    elif keep_ratio == 1.0:
        indices = torch.arange(total, device=dev, dtype=idx_dtype)
    else:
        mask = torch.rand(B, P + S, device=dev) < keep_ratio
        mask[0, 0] = True
        indices = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1).to(idx_dtype)

    ref = _eager_pack_segmented(qp, kp, vp, qm, km, vm, indices)
    out = fused_pack_segmented_qkv_npu(qp, kp, vp, qm, km, vm, indices)
    for got, exp in zip(out, ref):
        assert torch.equal(got, exp)

    # Public unified entry also dispatches cleanly on NPU.
    out_pub = fused_pack_segmented_qkv(qp, kp, vp, qm, km, vm, indices)
    for got, exp in zip(out_pub, ref):
        assert torch.equal(got, exp)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("inv_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "B,S,H,D,strided,keep_ratio",
    [
        (1, 0, 8, 64, False, 0.0),
        (1, 17, 1, 64, False, 0.5),
        (1, 65, 24, 128, False, 0.8),
        (2, 33, 32, 128, True, 0.7),
        (4, 19, 40, 128, False, 1.0),
        (2, 16, 8, 64, False, 0.0),
    ],
)
def test_fused_scatter_to_padded_npu_bit_exact(
    dtype, inv_dtype, B, S, H, D, strided, keep_ratio
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    total = B * S
    if total == 0 or keep_ratio == 0.0:
        indices = torch.empty(0, device=dev, dtype=torch.int32)
    elif keep_ratio == 1.0:
        indices = torch.arange(total, device=dev, dtype=torch.int32)
    else:
        mask = torch.rand(B, S, device=dev) < keep_ratio
        mask[0, 0] = True
        indices = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1).to(torch.int32)
    inv = build_inv_indices(indices, total).to(inv_dtype)
    n_valid = indices.shape[0]
    if strided and n_valid > 0:
        packed = torch.randn(n_valid, 2, H, D, device=dev, dtype=dtype)
        out_unpad = packed[:, 1]
        assert not out_unpad.is_contiguous()
    else:
        out_unpad = torch.randn(n_valid, H, D, device=dev, dtype=dtype)

    ref = _eager_scatter(out_unpad, indices, B, S)
    out = fused_scatter_to_padded_npu(out_unpad, inv, B, S)
    assert torch.equal(out, ref)

    # Public unified entry also dispatches cleanly on NPU (both A2 and 950).
    out_pub = fused_scatter_to_padded(out_unpad, inv, B, S)
    assert torch.equal(out_pub, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_layer_forward_npu_masked_fa_dispatch_and_parity():
    from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention

    dev = torch.device("npu:0")
    torch.manual_seed(42)

    class _IdentityAttnImpl:
        def forward(self, q, k, v, meta):
            return q + k * 0.5 + v * 0.25

        def forward_varlen(self, q, k, v, cu_seqlens, max_seqlen, attn_metadata):
            return q + k * 0.5 + v * 0.25

    attn = types.SimpleNamespace(attn_impl=_IdentityAttnImpl())

    for B, P, S, H, D in [(1, 16, 64, 8, 64), (2, 16, 64, 8, 64)]:
        qp = torch.randn(B, P, H, D, device=dev, dtype=torch.bfloat16)
        kp = torch.randn(B, P, H, D, device=dev, dtype=torch.bfloat16)
        vp = torch.randn(B, P, H, D, device=dev, dtype=torch.bfloat16)
        qm = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
        km = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
        vm = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)

        mask = torch.zeros(B, P + S, dtype=torch.bool, device=dev)
        mask[:, : P + S - 10] = True
        indices = mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1).to(torch.int32)
        inv = build_inv_indices(indices, B * (P + S))
        seqlens = mask.sum(dim=1, dtype=torch.int32)
        cu = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        cu[1:] = seqlens.cumsum(0)
        meta = {
            "indices": indices,
            "inv_indices": inv,
            "cu_seqlens": cu,
            "max_seqlen": int(seqlens.max().item()),
        }

        # Reference eager result
        q_u, k_u, v_u = _eager_pack_segmented(qp, kp, vp, qm, km, vm, indices)
        ref = _eager_scatter(q_u + k_u * 0.5 + v_u * 0.25, indices, B, P + S)

        # On A2 (non-950): both segmented pack AND scatter dispatch to Triton.
        with mock.patch.object(npu_mod, "_is_ascend_950", return_value=False):
            with (
                mock.patch.object(
                    npu_mod,
                    "_launch_pack_segmented_qkv_npu",
                    wraps=npu_mod._launch_pack_segmented_qkv_npu,
                ) as spy_pack,
                mock.patch.object(
                    npu_mod,
                    "_launch_scatter_to_padded_npu",
                    wraps=npu_mod._launch_scatter_to_padded_npu,
                ) as spy_scat,
            ):
                got = USPAttention._forward_npu_masked_fa(
                    attn,
                    qm,
                    km,
                    vm,
                    meta,
                    None,
                    q_prefix=qp,
                    k_prefix=kp,
                    v_prefix=vp,
                )
                assert spy_pack.call_count == 1
                assert spy_scat.call_count == 1
                assert torch.equal(got, ref)

        # On 950: segmented pack dispatches, scatter stays on native index_copy_.
        with mock.patch.object(npu_mod, "_is_ascend_950", return_value=True):
            with (
                mock.patch.object(
                    npu_mod,
                    "_launch_pack_segmented_qkv_npu",
                    wraps=npu_mod._launch_pack_segmented_qkv_npu,
                ) as spy_pack,
                mock.patch.object(
                    npu_mod,
                    "_launch_scatter_to_padded_npu",
                    wraps=npu_mod._launch_scatter_to_padded_npu,
                ) as spy_scat,
            ):
                got = USPAttention._forward_npu_masked_fa(
                    attn,
                    qm,
                    km,
                    vm,
                    meta,
                    None,
                    q_prefix=qp,
                    k_prefix=kp,
                    v_prefix=vp,
                )
                assert spy_pack.call_count == 1
                assert spy_scat.call_count == 0
                assert torch.equal(got, ref)

        # Non-segmented path (q_prefix=None) stays on index_select and still uses A2 scatter.
        q_cat = torch.cat([qp, qm], dim=1)
        k_cat = torch.cat([kp, km], dim=1)
        v_cat = torch.cat([vp, vm], dim=1)
        with mock.patch.object(npu_mod, "_is_ascend_950", return_value=False):
            with (
                mock.patch.object(
                    npu_mod,
                    "_launch_pack_segmented_qkv_npu",
                    wraps=npu_mod._launch_pack_segmented_qkv_npu,
                ) as spy_pack,
                mock.patch.object(
                    npu_mod,
                    "_launch_scatter_to_padded_npu",
                    wraps=npu_mod._launch_scatter_to_padded_npu,
                ) as spy_scat,
            ):
                got = USPAttention._forward_npu_masked_fa(
                    attn, q_cat, k_cat, v_cat, meta, None
                )
                assert spy_pack.call_count == 0
                assert spy_scat.call_count == 1
                assert torch.equal(got, ref)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_unified_ops_npu_eager_fallback_and_expand_views():
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    # Expanded zero-stride prefix/main views remain bit-exact on NPU kernel.
    qp_e = torch.randn(1, 1, 4, 64, device=dev, dtype=torch.bfloat16).expand(
        2, 8, 4, 64
    )
    qm_e = torch.randn(1, 1, 4, 64, device=dev, dtype=torch.bfloat16).expand(
        2, 16, 4, 64
    )
    idx = torch.tensor([0, 7, 8, 23, 24, 31, 47], device=dev, dtype=torch.int32)
    ref_e = _eager_pack_segmented(qp_e, qp_e, qp_e, qm_e, qm_e, qm_e, idx)
    got_e = fused_pack_segmented_qkv(qp_e, qp_e, qp_e, qm_e, qm_e, qm_e, idx)
    for g, r in zip(got_e, ref_e):
        assert torch.equal(g, r)

    # Unsupported NPU inputs (odd HD, FRACTAL_NZ, compiling, requires_grad) must fall back
    # to eager PyTorch — never to the CUDA Triton kernels.
    qp_odd = torch.randn(1, 4, 3, 8, device=dev, dtype=torch.bfloat16)
    qm_odd = torch.randn(1, 4, 3, 8, device=dev, dtype=torch.bfloat16)
    idx_odd = torch.tensor([0, 3, 5, 7], device=dev, dtype=torch.int32)
    inv_odd = build_inv_indices(idx_odd, 8)
    out_odd = torch.randn(4, 3, 8, device=dev, dtype=torch.bfloat16)
    for g, r in zip(
        fused_pack_segmented_qkv(
            qp_odd, qp_odd, qp_odd, qm_odd, qm_odd, qm_odd, idx_odd
        ),
        _eager_pack_segmented(qp_odd, qp_odd, qp_odd, qm_odd, qm_odd, qm_odd, idx_odd),
    ):
        assert torch.equal(g, r)
    assert torch.equal(
        fused_scatter_to_padded(out_odd, inv_odd, 1, 8),
        _eager_scatter(out_odd, idx_odd, 1, 8),
    )

    qp = torch.randn(1, 4, 4, 64, device=dev, dtype=torch.bfloat16)
    qm = torch.randn(1, 4, 4, 64, device=dev, dtype=torch.bfloat16)
    out_u = torch.randn(4, 4, 64, device=dev, dtype=torch.bfloat16)
    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        for g, r in zip(
            fused_pack_segmented_qkv(qp, qp, qp, qm, qm, qm, idx_odd),
            _eager_pack_segmented(qp, qp, qp, qm, qm, qm, idx_odd),
        ):
            assert torch.equal(g, r)
        assert torch.equal(
            fused_scatter_to_padded(out_u, inv_odd, 1, 8),
            _eager_scatter(out_u, idx_odd, 1, 8),
        )

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        for g, r in zip(
            fused_pack_segmented_qkv(qp, qp, qp, qm, qm, qm, idx_odd),
            _eager_pack_segmented(qp, qp, qp, qm, qm, qm, idx_odd),
        ):
            assert torch.equal(g, r)
        assert torch.equal(
            fused_scatter_to_padded(out_u, inv_odd, 1, 8),
            _eager_scatter(out_u, idx_odd, 1, 8),
        )

    with torch.enable_grad():
        qp_g = qp.clone().requires_grad_(True)
        qm_g = qm.clone().requires_grad_(True)
        qo, _, _ = fused_pack_segmented_qkv(qp_g, qp, qp, qm_g, qm, qm, idx_odd)
        sc = fused_scatter_to_padded(qo, inv_odd, 1, 8)
        sc.float().sum().backward()
        assert qp_g.grad is not None and qm_g.grad is not None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_a2_policy_autograd_compile_dispatch_format_gqa():
    dev = torch.device("npu:0")
    qp = torch.randn(2, 8, 4, 64, device=dev, dtype=torch.bfloat16)
    qm = torch.randn(2, 16, 4, 64, device=dev, dtype=torch.bfloat16)
    idx = torch.arange(20, device=dev, dtype=torch.int32)
    inv = build_inv_indices(idx, 48)
    out_u = torch.randn(20, 4, 64, device=dev, dtype=torch.bfloat16)

    with mock.patch.object(npu_mod, "_is_ascend_950", return_value=True):
        assert can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
        assert not can_use_fused_scatter_to_padded_npu(out_u, inv, 2, 24)

    with mock.patch.object(npu_mod, "_is_ascend_950", return_value=False):
        assert can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
        assert can_use_fused_scatter_to_padded_npu(out_u, inv, 2, 24)

        # Inference tensors inside enable_grad() still dispatch; requires_grad=True falls back.
        with torch.enable_grad():
            assert can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
            assert can_use_fused_scatter_to_padded_npu(out_u, inv, 2, 24)
            qp_g = qp.clone().requires_grad_(True)
            out_g = out_u.clone().requires_grad_(True)
            assert not can_use_fused_pack_segmented_qkv_npu(
                qp_g, qp, qp, qm, qm, qm, idx
            )
            assert not can_use_fused_scatter_to_padded_npu(out_g, inv, 2, 24)

        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert not can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
            assert not can_use_fused_scatter_to_padded_npu(out_u, inv, 2, 24)

        with mock.patch.object(
            npu_mod, "_get_current_dispatch_mode", return_value=object()
        ):
            assert not can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
            assert not can_use_fused_scatter_to_padded_npu(out_u, inv, 2, 24)

        with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
            assert not can_use_fused_pack_segmented_qkv_npu(qp, qp, qp, qm, qm, qm, idx)
            assert not can_use_fused_scatter_to_padded_npu(out_u, inv, 2, 24)

        # GQA shape mismatch cleanly rejected.
        kp_gqa = torch.randn(2, 8, 2, 64, device=dev, dtype=torch.bfloat16)
        km_gqa = torch.randn(2, 16, 2, 64, device=dev, dtype=torch.bfloat16)
        assert not can_use_fused_pack_segmented_qkv_npu(
            qp, kp_gqa, kp_gqa, qm, km_gqa, km_gqa, idx
        )

        # Odd HD (24 & -24 == 8 < 16) rejected cleanly.
        qp_odd = torch.randn(1, 4, 3, 8, device=dev, dtype=torch.bfloat16)
        qm_odd = torch.randn(1, 4, 3, 8, device=dev, dtype=torch.bfloat16)
        idx_odd = torch.arange(4, device=dev, dtype=torch.int32)
        inv_odd = build_inv_indices(idx_odd, 8)
        out_odd = torch.randn(4, 3, 8, device=dev, dtype=torch.bfloat16)
        assert not can_use_fused_pack_segmented_qkv_npu(
            qp_odd, qp_odd, qp_odd, qm_odd, qm_odd, qm_odd, idx_odd
        )
        assert not can_use_fused_scatter_to_padded_npu(out_odd, inv_odd, 1, 8)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
