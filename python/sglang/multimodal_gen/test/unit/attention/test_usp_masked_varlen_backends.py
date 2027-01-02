# SPDX-License-Identifier: Apache-2.0
"""Tests for routing masked varlen attention through cuDNN / FlashInfer backends.

Covers single-rank (dense + segmented prefix + ragged B>1), replicated-prefix
``_masked_local_attention``, Ulysses SP tail-pad / gathered mask, K/V-gather SP
asymmetric varlen, ``DynamicCudnnSDPAImpl.forward_varlen`` single-launch ragged
FlashInfer CuTe-DSL dispatch, and ``_cfg_mask_keeps_attention`` gating.
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention import layer as attention_layer
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    USPAttention,
    build_varlen_mask_meta,
    build_varlen_mask_meta_from_ranges,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

_LAYER = "sglang.multimodal_gen.runtime.layers.attention.layer"
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
requires_xpu = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="XPU required"
)


def _ref_masked_sdpa(q, k, v, mask, scale):
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask[:, None, None, :],
        scale=scale,
    ).transpose(1, 2)
    return out * mask[:, :, None, None]


class _RecordingImpl:
    supports_asymmetric_varlen = True

    def __init__(self, scale: float):
        self.scale = scale
        self.forward_calls: list[tuple[int, ...]] = []
        self.forward_into_calls: list[tuple[int, ...]] = []
        self.varlen_calls: list[dict] = []

    def forward(self, q, k, v, _ctx):
        self.forward_calls.append(tuple(q.shape))
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=self.scale,
        ).transpose(1, 2)

    def forward_into(self, q, k, v, out, _ctx):
        self.forward_into_calls.append(tuple(q.shape))
        out.copy_(self.forward(q, k, v, _ctx))
        return True

    def forward_varlen(
        self,
        q,
        k,
        v,
        *,
        cu_seqlens,
        max_seqlen,
        cu_seqlens_host=None,
        cu_seqlens_k=None,
        max_seqlen_k=None,
        cu_seqlens_k_host=None,
    ):
        self.varlen_calls.append(
            dict(
                q_shape=tuple(q.shape),
                k_shape=tuple(k.shape),
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
                asymmetric=cu_seqlens_k is not None,
            )
        )
        q_bounds = (
            tuple(cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(x) for x in cu_seqlens.tolist())
        )
        k_bounds = (
            q_bounds
            if cu_seqlens_k is None
            else (
                tuple(cu_seqlens_k_host)
                if cu_seqlens_k_host is not None
                else tuple(int(x) for x in cu_seqlens_k.tolist())
            )
        )
        out = torch.empty_like(q)
        for (qs, qe), (ks, ke) in zip(
            zip(q_bounds[:-1], q_bounds[1:]), zip(k_bounds[:-1], k_bounds[1:])
        ):
            if qs == qe:
                continue
            out[qs:qe] = self.forward(
                q[qs:qe].unsqueeze(0),
                k[ks:ke].unsqueeze(0),
                v[ks:ke].unsqueeze(0),
                None,
            )[0]
        return out


def _make_usp(
    backend: AttentionBackendEnum,
    *,
    head_dim: int = 32,
    causal: bool = False,
    sp_mode: str = "ulysses",
) -> tuple[USPAttention, _RecordingImpl]:
    obj = USPAttention.__new__(USPAttention)
    obj.causal = causal
    obj.backend = backend
    obj.softmax_scale = head_dim**-0.5
    impl = _RecordingImpl(obj.softmax_scale)
    obj.attn_impl = impl
    obj.allow_cudnn_sdp = False
    obj.skip_sequence_parallel = False
    obj.sp_attention_mode = sp_mode
    obj.sp_attention_mode_is_auto = False
    obj.enable_packed_qkv_input_a2a = False
    obj._pipeline_declined = set()
    return obj, impl


@requires_cuda
@pytest.mark.parametrize(
    "backend",
    [
        AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        AttentionBackendEnum.TORCH_CUDNN_SDPA,
        AttentionBackendEnum.FLASHINFER_CUTE_DSL,
    ],
)
@pytest.mark.parametrize("segmented", [False, True])
def test_single_rank_bs1_padded_routes_to_dense_attn_impl(backend, segmented):
    torch.manual_seed(0)
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D, txt_bucket, txt_valid, img_len = 4, 32, 8, 5, 12
    attn, impl = _make_usp(backend, head_dim=D)

    qt = torch.randn(1, txt_bucket, H, D, device=device, dtype=dtype)
    kt = torch.randn(1, txt_bucket, H, D, device=device, dtype=dtype)
    vt = torch.randn(1, txt_bucket, H, D, device=device, dtype=dtype)
    qi = torch.randn(1, img_len, H, D, device=device, dtype=dtype)
    ki = torch.randn(1, img_len, H, D, device=device, dtype=dtype)
    vi = torch.randn(1, img_len, H, D, device=device, dtype=dtype)

    q_full = torch.cat([qt, qi], dim=1)
    k_full = torch.cat([kt, ki], dim=1)
    v_full = torch.cat([vt, vi], dim=1)
    mask = torch.zeros(1, txt_bucket + img_len, dtype=torch.bool, device=device)
    mask[:, :txt_valid] = True
    mask[:, txt_bucket:] = True
    meta = build_varlen_mask_meta(mask)

    with (
        patch(
            f"{_LAYER}.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=1),
    ):
        if segmented:
            out = attn.forward(
                qi,
                ki,
                vi,
                attn_mask=mask,
                attn_mask_meta=meta,
                q_prefix=qt,
                k_prefix=kt,
                v_prefix=vt,
            )
        else:
            out = attn.forward(
                q_full, k_full, v_full, attn_mask=mask, attn_mask_meta=meta
            )

    assert impl.forward_calls == [(1, txt_valid + img_len, H, D)]
    assert impl.varlen_calls == []
    ref = _ref_masked_sdpa(q_full, k_full, v_full, mask, attn.softmax_scale)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, txt_valid:txt_bucket] == 0)


@requires_cuda
@pytest.mark.parametrize("segmented", [False, True])
def test_single_rank_bs2_ragged_routes_to_forward_varlen_and_caches_host_bounds(
    segmented,
):
    torch.manual_seed(1)
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D, txt_bucket, img_len = 4, 32, 8, 10
    attn, impl = _make_usp(AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, head_dim=D)

    qt = torch.randn(2, txt_bucket, H, D, device=device, dtype=dtype)
    kt = torch.randn(2, txt_bucket, H, D, device=device, dtype=dtype)
    vt = torch.randn(2, txt_bucket, H, D, device=device, dtype=dtype)
    qi = torch.randn(2, img_len, H, D, device=device, dtype=dtype)
    ki = torch.randn(2, img_len, H, D, device=device, dtype=dtype)
    vi = torch.randn(2, img_len, H, D, device=device, dtype=dtype)

    q_full = torch.cat([qt, qi], dim=1)
    k_full = torch.cat([kt, ki], dim=1)
    v_full = torch.cat([vt, vi], dim=1)
    mask = torch.zeros(2, txt_bucket + img_len, dtype=torch.bool, device=device)
    mask[0, :6] = True
    mask[1, :3] = True
    mask[:, txt_bucket:] = True
    meta = build_varlen_mask_meta(mask)
    assert "cu_seqlens_host" not in meta

    with (
        patch(
            f"{_LAYER}.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=1),
    ):
        if segmented:
            out = attn.forward(
                qi,
                ki,
                vi,
                attn_mask=mask,
                attn_mask_meta=meta,
                q_prefix=qt,
                k_prefix=kt,
                v_prefix=vt,
            )
        else:
            out = attn.forward(
                q_full, k_full, v_full, attn_mask=mask, attn_mask_meta=meta
            )

    expected_bounds = (0, 16, 29)
    assert len(impl.varlen_calls) == 1
    assert impl.varlen_calls[0]["cu_seqlens_host"] == expected_bounds
    assert meta["cu_seqlens_host"] == expected_bounds
    ref = _ref_masked_sdpa(q_full, k_full, v_full, mask, attn.softmax_scale)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out[0, 6:txt_bucket] == 0)
    assert torch.all(out[1, 3:txt_bucket] == 0)


@requires_xpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bs", [1, 2])
def test_xpu_fa_masked_varlen_matches_sdpa_with_the_real_kernel(bs, dtype):
    from sglang.multimodal_gen.runtime.layers.attention.backends.xpu_backend import (
        XPUAttentionImpl,
    )

    torch.manual_seed(3)
    device = torch.device("xpu")
    H, D, txt_bucket, img_len = 4, 128, 16, 64
    attn, _ = _make_usp(AttentionBackendEnum.FA, head_dim=D)
    attn.attn_impl = XPUAttentionImpl(
        num_heads=H, head_size=D, causal=False, softmax_scale=attn.softmax_scale
    )
    shape = (bs, txt_bucket + img_len, H, D)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)
    mask = torch.zeros(bs, txt_bucket + img_len, dtype=torch.bool, device=device)
    mask[0, :11] = True
    if bs == 2:
        mask[1, :4] = True
    mask[:, txt_bucket:] = True
    meta = build_varlen_mask_meta(mask)

    with (
        patch(
            f"{_LAYER}.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=1),
        patch(f"{_LAYER}.flash_attn_varlen_func", side_effect=AssertionError),
    ):
        out = attn.forward(q, k, v, attn_mask=mask, attn_mask_meta=meta)

    ref = _ref_masked_sdpa(q, k, v, mask, attn.softmax_scale)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out[~mask] == 0)


def test_build_varlen_mask_meta_from_ranges_populates_host_bounds():
    meta = build_varlen_mask_meta_from_ranges(
        [[(0, 3), (7, 12)], [(0, 5), (7, 12)]],
        max_seqlen=12,
        device=torch.device("cpu"),
    )
    assert meta["cu_seqlens_host"] == (0, 8, 18)
    assert tuple(meta["cu_seqlens"].tolist()) == (0, 8, 18)


@requires_cuda
def test_guards_disable_unpad_for_causal_rocm_no_meta_and_env_off():
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D = 2, 32
    q = torch.randn(1, 8, H, D, device=device, dtype=dtype)
    k = torch.randn(1, 8, H, D, device=device, dtype=dtype)
    v = torch.randn(1, 8, H, D, device=device, dtype=dtype)
    mask = torch.tensor([[True] * 5 + [False] * 3], device=device)
    meta = build_varlen_mask_meta(mask)

    # 1. causal=True must not route to attn_impl
    attn_causal, impl_causal = _make_usp(
        AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, head_dim=D, causal=True
    )
    assert not attn_causal._supports_cuda_varlen_unpad()
    with (
        patch(
            f"{_LAYER}.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=1),
    ):
        attn_causal.forward(q, k, v, attn_mask=mask, attn_mask_meta=meta)
    assert impl_causal.forward_calls == []

    # 2. ROCm (torch.version.hip != None) must not route to attn_impl
    attn, impl = _make_usp(AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, head_dim=D)
    with patch.object(torch.version, "hip", "6.3.0"):
        assert not attn._supports_cuda_varlen_unpad()

    # 3. SGLANG_VARLEN_FA=0 disables unpad
    with patch.object(attention_layer, "_VARLEN_FA_ENABLED", False):
        assert not attn._supports_cuda_varlen_unpad()

    # 4. Missing attn_mask_meta keeps SDPA fallback (preserves non-zero masked rows)
    with (
        patch(
            f"{_LAYER}.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=1),
    ):
        attn.forward(q, k, v, attn_mask=mask, attn_mask_meta=None)
    assert impl.forward_calls == []


@requires_cuda
def test_masked_local_attention_routes_replicated_prefix_to_attn_impl():
    torch.manual_seed(2)
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D = 4, 32
    attn, impl = _make_usp(AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, head_dim=D)

    q = torch.randn(1, 16, H, D, device=device, dtype=dtype)
    k = torch.randn(1, 16, H, D, device=device, dtype=dtype)
    v = torch.randn(1, 16, H, D, device=device, dtype=dtype)
    mask = torch.tensor([[True] * 3 + [False] * 3 + [True] * 10], device=device)
    meta = build_varlen_mask_meta(mask)

    out = attn._masked_local_attention(q, k, v, mask, attn_mask_meta=meta)
    assert impl.forward_calls == [(1, 13, H, D)]
    ref = _ref_masked_sdpa(q, k, v, mask, attn.softmax_scale)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, 3:6] == 0)


@requires_cuda
@pytest.mark.parametrize("pad_end", [16, 12])
def test_sp_tail_pad_routes_to_attn_impl(pad_end):
    torch.manual_seed(3)
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D, seq = 4, 32, 16
    pad_start = 10
    attn, impl = _make_usp(AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, head_dim=D)

    q = torch.randn(1, seq, H, D, device=device, dtype=dtype)
    k = torch.randn(1, seq, H, D, device=device, dtype=dtype)
    v = torch.randn(1, seq, H, D, device=device, dtype=dtype)
    meta = {
        "pad_start": pad_start,
        "pad_end": pad_end,
        "cu_seqlens_tail": torch.tensor(
            [0, pad_start, seq], dtype=torch.int32, device=device
        ),
        "max_seqlen_tail": pad_start,
    }

    with (
        patch(
            f"{_LAYER}.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=2),
        patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
        patch(f"{_LAYER}.get_ulysses_parallel_world_size", return_value=2),
        patch(f"{_LAYER}._usp_output_all_to_all", side_effect=lambda x, head_dim: x),
    ):
        out = attn.forward(q, k, v, attn_mask_meta=meta, qkv_pre_all_to_all=True)

    mask = torch.ones(1, seq, dtype=torch.bool, device=device)
    mask[:, pad_start:pad_end] = False
    ref = _ref_masked_sdpa(q, k, v, mask, attn.softmax_scale)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert torch.all(out[:, pad_start:pad_end] == 0)
    expected_len = seq - (pad_end - pad_start)
    assert impl.forward_calls == [(1, expected_len, H, D)]


@requires_cuda
def test_kv_gather_masked_routes_to_asymmetric_varlen_on_dynamic_cudnn():
    torch.manual_seed(4)
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D = 4, 32
    attn, impl = _make_usp(
        AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, head_dim=D, sp_mode="kv_gather"
    )
    q = torch.randn(2, 4, H, D, device=device, dtype=dtype)
    k = torch.randn(2, 4, H, D, device=device, dtype=dtype)
    v = torch.randn(2, 4, H, D, device=device, dtype=dtype)
    full_k = torch.randn(2, 8, H, D, device=device, dtype=dtype)
    full_v = torch.randn(2, 8, H, D, device=device, dtype=dtype)
    q_mask = torch.tensor(
        [[True, True, False, True], [True, True, True, False]], device=device
    )
    k_mask = torch.tensor(
        [
            [True, True, False, True, True, False, True, True],
            [True, True, True, False, True, True, False, False],
        ],
        device=device,
    )

    with (
        patch(f"{_LAYER}.get_ring_parallel_world_size", return_value=1),
        patch(
            f"{_LAYER}.sequence_model_parallel_all_gather",
            side_effect=[full_k, full_v, k_mask],
        ),
    ):
        out = attn._forward_with_kv_gather(q, k, v, None, q_mask, {}, 0, 0, 0)

    assert len(impl.varlen_calls) == 1
    assert impl.varlen_calls[0]["asymmetric"] is True
    ref = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2),
            full_k.transpose(1, 2),
            full_v.transpose(1, 2),
            attn_mask=k_mask[:, None, None, :],
            scale=attn.softmax_scale,
        ).transpose(1, 2)
        * q_mask[:, :, None, None]
    )
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "backend,device,dtype,hip,expected",
    [
        (AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, "cuda", torch.bfloat16, None, True),
        (AttentionBackendEnum.TORCH_CUDNN_SDPA, "cuda", torch.float16, None, True),
        (AttentionBackendEnum.FLASHINFER_CUTE_DSL, "cuda", torch.bfloat16, None, True),
        (
            AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
            "cuda",
            torch.bfloat16,
            "6.3.0",
            False,
        ),
        (AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, "cpu", torch.bfloat16, None, False),
        (AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, "xpu", torch.bfloat16, None, False),
        (AttentionBackendEnum.FA, "xpu", torch.bfloat16, None, True),
        (AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, "cuda", torch.float32, None, False),
        (AttentionBackendEnum.SPARGE_ATTN, "cuda", torch.bfloat16, None, False),
    ],
)
def test_cfg_mask_keeps_attention_for_varlen_impl_backends(
    backend, device, dtype, hip, expected
):
    model = torch.nn.Module()
    model.attn = USPAttention.__new__(USPAttention)
    torch.nn.Module.__init__(model.attn)
    model.attn.backend = backend
    batch = SimpleNamespace(sampling_params=SimpleNamespace(skip_softmax_params=None))
    server_args = SimpleNamespace(enable_attention_backend_autotune=False)
    stage = DenoisingStage.__new__(DenoisingStage)
    with (
        patch.object(attention_layer, "_VARLEN_FA_ENABLED", True),
        patch.object(torch.version, "hip", hip),
    ):
        assert (
            stage._cfg_mask_keeps_attention(
                model, batch, server_args, device=torch.device(device), dtype=dtype
            )
            is expected
        )


@requires_cuda
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (10, 0),
    reason="SM100 B200 real DynamicCudnnSDPAImpl numerical parity test",
)
def test_sm100_real_dynamic_cudnn_masked_varlen_parity():
    torch.manual_seed(7)
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D = 8, 128
    impl = DynamicCudnnSDPAImpl(
        num_heads=H, head_size=D, causal=False, softmax_scale=D**-0.5
    )
    attn = USPAttention.__new__(USPAttention)
    attn.causal = False
    attn.backend = AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
    attn.softmax_scale = D**-0.5
    attn.attn_impl = impl
    attn.allow_cudnn_sdp = False
    attn.skip_sequence_parallel = False
    attn.sp_attention_mode = "ulysses"
    attn.sp_attention_mode_is_auto = False

    for bs, txt_valids in [(1, [22]), (2, [22, 5])]:
        txt_bucket, img_len = 64, 1088
        qt = torch.randn(bs, txt_bucket, H, D, device=device, dtype=dtype)
        kt = torch.randn(bs, txt_bucket, H, D, device=device, dtype=dtype)
        vt = torch.randn(bs, txt_bucket, H, D, device=device, dtype=dtype)
        qi = torch.randn(bs, img_len, H, D, device=device, dtype=dtype)
        ki = torch.randn(bs, img_len, H, D, device=device, dtype=dtype)
        vi = torch.randn(bs, img_len, H, D, device=device, dtype=dtype)
        mask = torch.zeros(bs, txt_bucket + img_len, dtype=torch.bool, device=device)
        for b, nv in enumerate(txt_valids):
            mask[b, :nv] = True
            mask[b, txt_bucket:] = True
        meta = build_varlen_mask_meta(mask)
        with (
            set_forward_context(
                current_timestep=0, attn_metadata=None, quality="lossless"
            ),
            patch(f"{_LAYER}.get_sequence_parallel_world_size", return_value=1),
        ):
            out = attn.forward(
                qi,
                ki,
                vi,
                attn_mask=mask,
                attn_mask_meta=meta,
                q_prefix=qt,
                k_prefix=kt,
                v_prefix=vt,
            )
        q_full = torch.cat([qt, qi], dim=1)
        k_full = torch.cat([kt, ki], dim=1)
        v_full = torch.cat([vt, vi], dim=1)
        ref = _ref_masked_sdpa(q_full, k_full, v_full, mask, attn.softmax_scale)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
        for b, nv in enumerate(txt_valids):
            assert torch.all(out[b, nv:txt_bucket] == 0)


@requires_cuda
def test_dynamic_cudnn_varlen_flashinfer_fallback_handles_errors():
    device, dtype = torch.device("cuda"), torch.bfloat16
    H, D = 4, 128
    impl = DynamicCudnnSDPAImpl.__new__(DynamicCudnnSDPAImpl)
    impl.causal = False
    impl.head_size = D
    impl.packed_trailing_padding = False
    impl._is_sm100 = True
    impl._is_sm100_b200 = True
    impl._is_sm103 = False
    impl._is_sm120 = False
    impl._cudnn_failed = False
    impl._flashinfer_failed_plans = OrderedDict()
    impl.dropout = 0.0
    impl.allow_cudnn_sdp = False
    impl.global_num_heads = None
    impl._may_pad_split_queries = False
    impl._split_padding_plans = {}
    impl.softmax_scale = D**-0.5

    class _FailingFI:
        def __init__(self, exc, fallback_impl):
            self.exc = exc
            self.fallback_impl = fallback_impl
            self.varlen_calls = 0
            self.dense_calls = 0

        def forward_varlen(self, *args, **kwargs):
            self.varlen_calls += 1
            raise self.exc

        def forward_into(self, *args, **kwargs):
            return False

        def forward(self, q, k, v, ctx):
            self.dense_calls += 1
            return self.fallback_impl.forward(q, k, v, ctx)

    # Ragged unequal lengths [1100, 1150] trigger single-launch FI varlen.
    q = torch.randn(2250, H, D, device=device, dtype=dtype)
    k = torch.randn(2250, H, D, device=device, dtype=dtype)
    v = torch.randn(2250, H, D, device=device, dtype=dtype)
    cu = torch.tensor([0, 1100, 2250], dtype=torch.int32, device=device)
    bounds = (0, 1100, 2250)

    # 1. Transient OOM falls back to cuDNN without recording the plan as failed.
    cudnn_rec = _RecordingImpl(impl.softmax_scale)
    fi_oom = _FailingFI(RuntimeError("CUDA out of memory"), cudnn_rec)
    impl.flashinfer_cute_dsl_impl = fi_oom
    impl.cudnn_impl = cudnn_rec
    impl.fa_impl = cudnn_rec
    with set_forward_context(
        current_timestep=0, attn_metadata=None, quality="lossless"
    ):
        out = impl.forward_varlen(
            q, k, v, cu_seqlens=cu, max_seqlen=1150, cu_seqlens_host=bounds
        )
    assert out.shape == q.shape
    assert fi_oom.varlen_calls == 1
    assert fi_oom.dense_calls == 0
    assert len(cudnn_rec.varlen_calls) == 1
    assert len(impl._flashinfer_failed_plans) == 0

    # 2. Deterministic error records only the ragged plan key so subsequent
    #    calls skip ragged FI without disabling unrelated B=1 dense plans.
    fi_det = _FailingFI(RuntimeError("unsupported ragged plan"), cudnn_rec)
    impl.flashinfer_cute_dsl_impl = fi_det
    with set_forward_context(
        current_timestep=0, attn_metadata=None, quality="lossless"
    ):
        impl.forward_varlen(
            q, k, v, cu_seqlens=cu, max_seqlen=1150, cu_seqlens_host=bounds
        )
        impl.forward_varlen(
            q, k, v, cu_seqlens=cu, max_seqlen=1150, cu_seqlens_host=bounds
        )
    assert fi_det.varlen_calls == 1
    assert fi_det.dense_calls == 2
    assert len(impl._flashinfer_failed_plans) == 1
