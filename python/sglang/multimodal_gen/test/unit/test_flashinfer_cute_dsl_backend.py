# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for FlashInferCuteDSLBackend wiring, strided-V handling,
plan caching, packed-varlen padding, and B200 A/B accuracy metrics."""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
    FlashInferCuteDSLBackend,
    FlashInferCuteDSLImpl,
    _ensure_dense_nhd,
    _flatten_bshd_dense,
    clear_flashinfer_cute_dsl_cache,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    PIPELINED_ATTENTION_BACKENDS,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    _cached_get_attn_backend,
    get_attn_backend,
)
from sglang.multimodal_gen.runtime.platforms.cuda import CudaPlatformBase
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    DeviceCapability,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class _FakeCudaPlatform(CudaPlatformBase):
    device_capability = DeviceCapability(10, 0)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "NVIDIA B200"

    @classmethod
    def is_sm120(cls) -> bool:
        return cls.device_capability.major == 12

    @classmethod
    def is_blackwell(cls) -> bool:
        return cls.device_capability.major == 10

    @classmethod
    def is_hopper(cls) -> bool:
        return cls.device_capability.major == 9

    @classmethod
    def has_device_capability(
        cls, capability: tuple[int, int] | int, device_id: int = 0
    ) -> bool:
        return True

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        return cls.device_capability


class _FakeRaggedWrapper:
    """CPU reference double for flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper."""

    instances: list[_FakeRaggedWrapper] = []
    require_device_indptr: bool = False

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        backend: str = "auto",
    ) -> None:
        self.workspace = float_workspace_buffer
        self.kv_layout = kv_layout
        self.backend = backend
        self.plan_calls: list[dict] = []
        self.run_calls: list[dict] = []
        self._qo_indptr: list[int] = []
        self._kv_indptr: list[int] = []
        self._causal: bool = False
        self._sm_scale: float | None = None
        _FakeRaggedWrapper.instances.append(self)

    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        *,
        head_dim_vo: int | None = None,
        causal: bool = False,
        sm_scale: float | None = None,
        q_data_type: torch.dtype | None = None,
        kv_data_type: torch.dtype | None = None,
        o_data_type: torch.dtype | None = None,
        window_left: int = -1,
    ) -> None:
        if _FakeRaggedWrapper.require_device_indptr and qo_indptr.device.type == "cpu":
            raise RuntimeError("device indptr required")
        self._qo_indptr = [int(x) for x in qo_indptr.tolist()]
        self._kv_indptr = [int(x) for x in kv_indptr.tolist()]
        self._causal = causal
        self._sm_scale = sm_scale
        self.plan_calls.append(
            {
                "qo_indptr": list(self._qo_indptr),
                "kv_indptr": list(self._kv_indptr),
                "indptr_device": qo_indptr.device.type,
                "num_qo_heads": num_qo_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim_qk": head_dim_qk,
                "head_dim_vo": head_dim_vo,
                "causal": causal,
                "q_data_type": q_data_type,
                "kv_data_type": kv_data_type,
            }
        )

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        sm_scale: float | None = None,
        out: torch.Tensor | None = None,
        return_lse: bool = False,
    ):
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), (
            "FlashInfer cute-dsl requires contiguous NHD Q/K/V"
        )
        scale = sm_scale if sm_scale is not None else self._sm_scale
        total_q, hq, _ = q.shape
        dv = v.shape[-1]
        dst = out if out is not None else q.new_empty(total_q, hq, dv)
        lse = torch.zeros(total_q, hq, dtype=torch.float32, device=q.device)
        for qs, qe, ks, ke in zip(
            self._qo_indptr[:-1],
            self._qo_indptr[1:],
            self._kv_indptr[:-1],
            self._kv_indptr[1:],
        ):
            if qs == qe:
                continue
            q_seg = q[qs:qe].float().unsqueeze(0).transpose(1, 2)
            k_seg = k[ks:ke].float().unsqueeze(0).transpose(1, 2)
            v_seg = v[ks:ke].float().unsqueeze(0).transpose(1, 2)
            o_seg = torch.nn.functional.scaled_dot_product_attention(
                q_seg,
                k_seg,
                v_seg,
                is_causal=self._causal,
                scale=scale,
                enable_gqa=(q_seg.shape[1] != k_seg.shape[1]),
            )
            dst[qs:qe].copy_(o_seg.transpose(1, 2)[0].to(q.dtype))
        self.run_calls.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                "has_out": out is not None,
                "return_lse": return_lse,
            }
        )
        if return_lse:
            return dst, lse
        return dst


def _fake_flashinfer_modules() -> dict[str, ModuleType]:
    fi = ModuleType("flashinfer")
    prefill = ModuleType("flashinfer.prefill")
    prefill.BatchPrefillWithRaggedKVCacheWrapper = _FakeRaggedWrapper
    fi.prefill = prefill
    return {"flashinfer": fi, "flashinfer.prefill": prefill}


@pytest.fixture(autouse=True)
def _reset_state():
    clear_flashinfer_cute_dsl_cache()
    _cached_get_attn_backend.cache_clear()
    _FakeRaggedWrapper.instances.clear()
    _FakeRaggedWrapper.require_device_indptr = False
    yield
    clear_flashinfer_cute_dsl_cache()
    _cached_get_attn_backend.cache_clear()
    _FakeRaggedWrapper.instances.clear()
    _FakeRaggedWrapper.require_device_indptr = False


def test_backend_metadata_and_pipelined_registration():
    assert (
        FlashInferCuteDSLBackend.get_enum() is AttentionBackendEnum.FLASHINFER_CUTE_DSL
    )
    assert FlashInferCuteDSLBackend.supports_packed_varlen() is True
    assert FlashInferCuteDSLBackend.get_supported_head_sizes() == [64, 128, 192, 256]
    assert AttentionBackendEnum.FLASHINFER_CUTE_DSL in PIPELINED_ATTENTION_BACKENDS
    assert FlashInferCuteDSLImpl.head_group_invariant is True


def test_cuda_resolver_sm100_sm103_and_rejections():
    selector = "sglang.multimodal_gen.runtime.layers.attention.selector"
    server_args = ServerArgs.__new__(ServerArgs)
    server_args.attention_backend = None
    server_args._explicit_arg_names = set()
    be = AttentionBackendEnum.FLASHINFER_CUTE_DSL

    with (
        patch(f"{selector}.get_global_server_args", return_value=server_args),
        patch(f"{selector}.get_global_forced_attn_backend", return_value=None),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform",
            _FakeCudaPlatform,
        ),
        patch.dict(sys.modules, _fake_flashinfer_modules()),
    ):
        for cap in ((10, 0), (10, 3)):
            _cached_get_attn_backend.cache_clear()
            with patch.object(
                _FakeCudaPlatform, "device_capability", DeviceCapability(*cap)
            ):
                cls = get_attn_backend(
                    128, torch.bfloat16, selected_attention_backend=be
                )
                assert cls is FlashInferCuteDSLBackend

        # Unsupported architectures fail closed.
        for cap in ((8, 0), (9, 0), (12, 0)):
            _cached_get_attn_backend.cache_clear()
            with (
                patch.object(
                    _FakeCudaPlatform, "device_capability", DeviceCapability(*cap)
                ),
                pytest.raises(ValueError, match="Blackwell compute capability"),
            ):
                get_attn_backend(128, torch.bfloat16, selected_attention_backend=be)

        # Unsupported dtype & head_size fail closed so aux components (e.g. VAE) fall back.
        _cached_get_attn_backend.cache_clear()
        with (
            patch.object(
                _FakeCudaPlatform, "device_capability", DeviceCapability(10, 0)
            ),
            pytest.raises(ValueError, match="float16 or bfloat16"),
        ):
            get_attn_backend(128, torch.float32, selected_attention_backend=be)

        _cached_get_attn_backend.cache_clear()
        with (
            patch.object(
                _FakeCudaPlatform, "device_capability", DeviceCapability(10, 0)
            ),
            pytest.raises(ValueError, match="head size 512"),
        ):
            get_attn_backend(512, torch.bfloat16, selected_attention_backend=be)

    # Missing flashinfer raises cleanly.
    _cached_get_attn_backend.cache_clear()
    with (
        patch(f"{selector}.get_global_server_args", return_value=server_args),
        patch(f"{selector}.get_global_forced_attn_backend", return_value=None),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform",
            _FakeCudaPlatform,
        ),
        patch.object(_FakeCudaPlatform, "device_capability", DeviceCapability(10, 0)),
        patch.dict(sys.modules, {"flashinfer": None, "flashinfer.prefill": None}),
        pytest.raises(ValueError, match="flashinfer-python"),
    ):
        get_attn_backend(128, torch.bfloat16, selected_attention_backend=be)


def test_forward_dense_gqa_strided_v_and_plan_caching():
    torch.manual_seed(0)
    with patch.dict(sys.modules, _fake_flashinfer_modules()):
        impl = FlashInferCuteDSLImpl(
            num_heads=4,
            head_size=64,
            causal=False,
            softmax_scale=64**-0.5,
            num_kv_heads=2,
        )
        # B=2 GQA self-attention
        q = torch.randn(2, 16, 4, 64, dtype=torch.bfloat16)
        k = torch.randn(2, 12, 2, 64, dtype=torch.bfloat16)
        v = torch.randn(2, 12, 2, 64, dtype=torch.bfloat16)
        out1 = impl.forward(q, k, v, None)
        out2 = impl.forward(q, k, v, None)
        assert out1.shape == (2, 16, 4, 64)
        assert torch.equal(out1, out2)
        # Plan must run only once for repeated identical shape.
        assert len(_FakeRaggedWrapper.instances) == 1
        assert _FakeRaggedWrapper.instances[0].backend == "cute-dsl"
        assert len(_FakeRaggedWrapper.instances[0].plan_calls) == 1
        assert len(_FakeRaggedWrapper.instances[0].run_calls) == 2

        ref = (
            torch.nn.functional.scaled_dot_product_attention(
                q.float().transpose(1, 2),
                k.float().transpose(1, 2),
                v.float().transpose(1, 2),
                is_causal=False,
                scale=64**-0.5,
                enable_gqa=True,
            )
            .transpose(1, 2)
            .to(torch.bfloat16)
        )
        assert torch.equal(out1, ref)

        # Strided-V from fused QKV split (MiniMax-H3 single-GPU layout)
        inner = 4 * 64
        qkv = torch.randn(1, 16, 3 * inner, dtype=torch.bfloat16)
        q_raw, k_raw, v_raw = qkv.split(inner, dim=-1)
        q_s = q_raw.contiguous().view(1, 16, 4, 64)
        k_s = k_raw.contiguous().view(1, 16, 4, 64)
        v_s = v_raw.view(1, 16, 4, 64)
        assert not v_s.is_contiguous()
        impl_mha = FlashInferCuteDSLImpl(
            num_heads=4, head_size=64, causal=False, softmax_scale=64**-0.5
        )
        out_s, lse = impl_mha.forward(q_s, k_s, v_s, None, return_softmax_lse=True)
        assert out_s.shape == (1, 16, 4, 64)
        assert lse.shape == (1, 4, 16)
        ref_s = (
            torch.nn.functional.scaled_dot_product_attention(
                q_s.float().transpose(1, 2),
                k_s.float().transpose(1, 2),
                v_s.float().transpose(1, 2),
                is_causal=False,
                scale=64**-0.5,
            )
            .transpose(1, 2)
            .to(torch.bfloat16)
        )
        assert torch.equal(out_s, ref_s)


def test_forward_varlen_packed_and_trailing_padding():
    torch.manual_seed(1)
    with patch.dict(sys.modules, _fake_flashinfer_modules()):
        impl = FlashInferCuteDSLImpl(
            num_heads=4,
            head_size=64,
            causal=False,
            softmax_scale=64**-0.5,
            packed_trailing_padding=True,
        )
        used, total = 20, 28
        q = torch.randn(total, 4, 64, dtype=torch.bfloat16)
        k = torch.randn(total, 4, 64, dtype=torch.bfloat16)
        v = torch.randn(total, 4, 64, dtype=torch.bfloat16)
        cu = torch.tensor([0, used, total], dtype=torch.int32)

        out = impl.forward_varlen(
            q, k, v, cu_seqlens=cu, max_seqlen=used, cu_seqlens_host=(0, used, total)
        )
        assert out.shape == (total, 4, 64)
        # Trailing padding rows are strictly zeroed and skipped from attention.
        assert torch.all(out[used:] == 0)
        assert _FakeRaggedWrapper.instances[-1].plan_calls[0]["qo_indptr"] == [0, used]
        assert _FakeRaggedWrapper.instances[-1].run_calls[0]["has_out"] is True

        ref_live = (
            torch.nn.functional.scaled_dot_product_attention(
                q[:used].float().unsqueeze(0).transpose(1, 2),
                k[:used].float().unsqueeze(0).transpose(1, 2),
                v[:used].float().unsqueeze(0).transpose(1, 2),
                is_causal=False,
                scale=64**-0.5,
            )
            .transpose(1, 2)[0]
            .to(torch.bfloat16)
        )
        assert torch.equal(out[:used], ref_live)

        # Multi-segment packed varlen (without trailing padding shortcut)
        cu_multi = torch.tensor([0, 10, 28], dtype=torch.int32)
        out_multi = impl.forward_varlen(
            q, k, v, cu_seqlens=cu_multi, max_seqlen=18, cu_seqlens_host=(0, 10, 28)
        )
        for s, e in ((0, 10), (10, 28)):
            ref_seg = (
                torch.nn.functional.scaled_dot_product_attention(
                    q[s:e].float().unsqueeze(0).transpose(1, 2),
                    k[s:e].float().unsqueeze(0).transpose(1, 2),
                    v[s:e].float().unsqueeze(0).transpose(1, 2),
                    is_causal=False,
                    scale=64**-0.5,
                )
                .transpose(1, 2)[0]
                .to(torch.bfloat16)
            )
            assert torch.equal(out_multi[s:e], ref_seg)

        # Dynamic varlen path (cu_seqlens_host=None)
        out_dyn = impl.forward_varlen(q, k, v, cu_seqlens=cu_multi, max_seqlen=18)
        assert torch.equal(out_dyn, out_multi)


def test_ensure_dense_nhd_zero_copy_and_strided_fallback():
    base = torch.randn(10, 3 * 4 * 16, dtype=torch.bfloat16)
    q_c = base[:, : 4 * 16].contiguous().view(10, 4, 16)
    v_s = base[:, 2 * 4 * 16 :].view(10, 4, 16)
    assert _ensure_dense_nhd(q_c).data_ptr() == q_c.data_ptr()
    assert not v_s.is_contiguous()
    v_dense = _ensure_dense_nhd(v_s)
    assert v_dense.is_contiguous()
    assert torch.equal(v_dense, v_s)

    b4 = _flatten_bshd_dense(v_s.unsqueeze(0))
    assert b4.is_contiguous() and torch.equal(b4, v_s)


def test_triton_strided_copy_preserves_storage_offset_and_strides():
    """Verify 3D and 4D as_strided views passed to copy_head_groups preserve V's offset."""
    import sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl as mod

    calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def fake_copy_head_groups(src: torch.Tensor, dst: torch.Tensor) -> None:
        calls.append((tuple(src.shape), tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    fake_triton_mod = ModuleType(
        "sglang.kernels.ops.diffusion.layout.head_group_copy_triton"
    )
    fake_triton_mod.copy_head_groups = fake_copy_head_groups

    torch.manual_seed(7)
    inner = 4 * 16
    # 3D strided V from fused [T, 3*H*D]
    qkv_3d = torch.randn(10, 3 * inner, dtype=torch.bfloat16)
    v_3d = qkv_3d.split(inner, dim=-1)[2].view(10, 4, 16)
    assert v_3d.storage_offset() == 2 * inner

    # 4D B=2 strided V from fused [B, S, 3*H*D]
    qkv_4d = torch.randn(2, 10, 3 * inner, dtype=torch.bfloat16)
    v_4d = qkv_4d.split(inner, dim=-1)[2].view(2, 10, 4, 16)
    assert v_4d.storage_offset() == 2 * inner

    # Patch is_cuda on torch.Tensor temporarily to exercise the Triton dispatch on CPU.
    with (
        patch.dict(
            sys.modules,
            {
                "sglang.kernels.ops.diffusion.layout.head_group_copy_triton": fake_triton_mod
            },
        ),
        patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
    ):
        out_3d = mod._ensure_dense_nhd(v_3d, use_triton_strided_copy=True)
        out_4d = mod._flatten_bshd_dense(v_4d, use_triton_strided_copy=True)

    assert len(calls) == 2
    assert calls[0] == ((1, 1, 10, inner), (0, 0, 3 * inner, 1), 2 * inner)
    assert calls[1] == (
        (1, 2, 10, inner),
        (0, 10 * 3 * inner, 3 * inner, 1),
        2 * inner,
    )
    assert out_3d.is_contiguous() and torch.equal(out_3d, v_3d)
    assert out_4d.is_contiguous() and torch.equal(out_4d, v_4d.reshape(20, 4, 16))


def test_plan_lru_eviction_and_device_indptr_fallback():
    import sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl as mod

    with patch.dict(sys.modules, _fake_flashinfer_modules()):
        # Verify device-indptr fallback when CPU indptr raises on a non-CPU device.
        fake_dev = torch.device("cpu")
        impl = FlashInferCuteDSLImpl(
            num_heads=2, head_size=64, causal=False, softmax_scale=64**-0.5
        )
        # Exercise LRU eviction bound.
        for seq_len in range(4, 4 + mod._MAX_CACHED_PLANS + 5):
            q = torch.randn(1, seq_len, 2, 64, dtype=torch.bfloat16, device=fake_dev)
            k = torch.randn(1, seq_len, 2, 64, dtype=torch.bfloat16, device=fake_dev)
            v = torch.randn(1, seq_len, 2, 64, dtype=torch.bfloat16, device=fake_dev)
            impl.forward(q, k, v, None)
        cache = mod._WRAPPER_POOL._planned[(("cpu", 0), "cute-dsl")]
        assert len(cache) == mod._MAX_CACHED_PLANS


@pytest.mark.parametrize(
    ("sq", "skv", "heads", "kv_heads", "head_dim", "dtype", "causal", "expected"),
    [
        # H < 4 must fall back to cuDNN (measured H=2: 0.905x, H=3: 0.977x on B200)
        (37760, 37760, 2, 2, 128, torch.bfloat16, False, False),
        (37760, 37760, 3, 3, 128, torch.bfloat16, False, False),
        # Short KV cross-attention must fall back to cuDNN (Skv=512: 0.607x on B200)
        (37760, 512, 56, 56, 128, torch.bfloat16, False, False),
        (512, 37760, 56, 56, 128, torch.bfloat16, False, False),
        (512, 512, 56, 56, 128, torch.bfloat16, False, False),
        # H >= 4 and Sq, Skv >= 1024 with head_dim=128 hit flashinfer_cute_dsl
        (1024, 1024, 4, 4, 128, torch.bfloat16, False, True),
        (37760, 37760, 4, 4, 128, torch.bfloat16, False, True),
        (37760, 37760, 7, 7, 128, torch.bfloat16, False, True),
        (75600, 75600, 10, 10, 128, torch.bfloat16, False, True),
        (37760, 37760, 14, 14, 128, torch.bfloat16, False, True),
        (75600, 75600, 40, 40, 128, torch.bfloat16, False, True),
        (37760, 37760, 56, 56, 128, torch.bfloat16, False, True),
        (37760, 37760, 56, 56, 128, torch.float16, False, True),
        # GQA with divisible heads & H >= 4 hits; non-divisible / wrong head_dim / causal / fp32 fall back
        (37760, 37760, 8, 4, 128, torch.bfloat16, False, True),
        (37760, 37760, 7, 4, 128, torch.bfloat16, False, False),
        (37760, 37760, 14, 14, 64, torch.bfloat16, False, False),
        (37760, 37760, 14, 14, 128, torch.bfloat16, True, False),
        (37760, 37760, 14, 14, 128, torch.float32, False, False),
    ],
)
def test_prefers_flashinfer_cute_dsl_on_sm100_guardrails(
    sq, skv, heads, kv_heads, head_dim, dtype, causal, expected
):
    from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
        prefers_flashinfer_cute_dsl_on_sm100,
    )

    assert (
        prefers_flashinfer_cute_dsl_on_sm100(
            sq=sq,
            skv=skv,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            value_head_dim=head_dim,
            dtype=dtype,
            device_type="cuda",
            causal=causal,
        )
        is expected
    )


def test_flashinfer_cute_dsl_impl_falls_back_to_cudnn_on_small_h_and_short_kv():
    """Explicit --attention-backend flashinfer_cute_dsl still routes H < 4 and
    short KV cross-attention to CudnnSDPAImpl so no path regresses."""
    from types import SimpleNamespace

    impl = FlashInferCuteDSLImpl(
        num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    cudnn_calls: list[tuple[int, int, int]] = []
    fi_calls: list[tuple[int, int, int]] = []

    class _FakeCudnn:
        def forward(self, q, k, v, meta):
            cudnn_calls.append((q.shape[1], k.shape[1], q.shape[2]))
            return "cudnn"

        def forward_varlen(
            self, q, k, v, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
        ):
            cudnn_calls.append((max_seqlen, max_seqlen, q.shape[1]))
            return "cudnn_varlen"

    impl._cudnn_fallback = _FakeCudnn()

    def _fake_run_ragged(q, k, v, **kw):
        fi_calls.append((q.shape[0], k.shape[0], q.shape[1]))
        return torch.zeros_like(q)

    def _fake_cuda_tensor(shape):
        return SimpleNamespace(
            shape=shape,
            dtype=torch.bfloat16,
            device=SimpleNamespace(type="cuda"),
            ndim=len(shape),
        )

    # 1) H=2, H=3, and Skv=512 must delegate to cuDNN fallback without running FlashInfer
    for shape_q, shape_k in (
        ((1, 37760, 2, 128), (1, 37760, 2, 128)),
        ((1, 37760, 3, 128), (1, 37760, 3, 128)),
        ((1, 37760, 56, 128), (1, 512, 56, 128)),
    ):
        q, k, v = (
            _fake_cuda_tensor(shape_q),
            _fake_cuda_tensor(shape_k),
            _fake_cuda_tensor(shape_k),
        )
        assert impl.forward(q, k, v, None) == "cudnn"
    assert cudnn_calls == [(37760, 37760, 2), (37760, 37760, 3), (37760, 512, 56)]
    assert fi_calls == []

    # 2) forward_varlen with H=2 or H=3 must also fall back to cuDNN
    for h in (2, 3):
        q3 = _fake_cuda_tensor((37888, h, 128))
        out = impl.forward_varlen(
            q3,
            q3,
            q3,
            cu_seqlens=None,
            max_seqlen=37760,
            cu_seqlens_host=(0, 37760, 37888),
        )
        assert out == "cudnn_varlen"

    # 3) H >= 4 and Sq, Skv >= 1024 stay on FlashInfer cute-dsl
    for h in (4, 7, 14):
        assert not impl._should_fallback_to_cudnn(
            _fake_cuda_tensor((1, 37760, h, 128)),
            _fake_cuda_tensor((1, 37760, h, 128)),
            _fake_cuda_tensor((1, 37760, h, 128)),
            sq=37760,
            skv=37760,
            num_heads=h,
            num_kv_heads=h,
        )


def test_dynamic_cudnn_sdpa_hybrid_routing_sm100_quality_and_arch_isolation():
    """Verify DynamicCudnnSDPAImpl default SM100 (B200) hybrid dispatch:
    - H >= 4 & Sq, Skv >= 1024 -> FlashInfer cute-dsl under lossless/high
      (including MiniMax-H3's forward_batch.sampling_params.quality path)
    - H=2, H=3, Skv=512 -> cuDNN SDPA
    - exact mode & missing context -> cuDNN SDPA (never FlashInfer)
    - SGLANG_DIFFUSION_SM100_FLASHINFER_CUTE_DSL=0 -> cuDNN SDPA
    - B300 (10,3), Hopper (9,0), Ampere (8,0), SM120 (12,0) -> never FlashInfer."""
    from types import SimpleNamespace

    from sglang.multimodal_gen import envs
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
        DynamicCudnnSDPAImpl,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    def _make_dyn(cap: tuple[int, int]):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=cap),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.set_fa_ver"
            ),
            patch.dict(sys.modules, _fake_flashinfer_modules()),
        ):
            return DynamicCudnnSDPAImpl(
                num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5
            )

    def _qkv(sq: int, skv: int, heads: int, hd: int = 128):
        def _t(s: int):
            return SimpleNamespace(
                shape=(1, s, heads, hd),
                dtype=torch.bfloat16,
                device=SimpleNamespace(type="cuda"),
            )

        return _t(sq), _t(skv), _t(skv)

    b200 = _make_dyn((10, 0))
    assert b200._is_sm100_b200 is True
    assert b200.flashinfer_cute_dsl_impl is not None

    # Non-B200 architectures must NOT instantiate or route to FlashInfer cute-dsl
    for cap in ((10, 3), (9, 0), (8, 0), (12, 0)):
        other = _make_dyn(cap)
        assert other._is_sm100_b200 is False
        assert other.flashinfer_cute_dsl_impl is None
        with set_forward_context(0, None, quality="lossless"):
            assert other._use_flashinfer_cute_dsl(*_qkv(37760, 37760, 56)) is False

    # B200 lossless: H=4/7/10/14/40/56 & Sq,Skv>=1024 hit; H=2/3 & Skv=512 fall back
    with set_forward_context(0, None, quality="lossless"):
        for h in (4, 7, 10, 14, 40, 56):
            assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, h)) is True
            assert b200._use_flashinfer_cute_dsl(*_qkv(75600, 75600, h)) is True
        for h in (2, 3):
            assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, h)) is False
            assert b200._use_cudnn_sdpa(*_qkv(37760, 37760, h)) is True
        assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 512, 56)) is False
        assert b200._use_cudnn_sdpa(*_qkv(37760, 512, 56)) is True

    # MiniMax-H3 sets forward_batch without explicit quality= kwarg on set_forward_context
    h3_lossless = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    h3_exact = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    with set_forward_context(0, None, forward_batch=h3_lossless):
        assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, 14)) is True
        assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 512, 56)) is False
    with set_forward_context(0, None, forward_batch=h3_exact):
        assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, 14)) is False

    # Explicit exact quality and missing forward context must stay on cuDNN SDPA
    with set_forward_context(0, None, quality="exact"):
        assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, 56)) is False
    assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, 56)) is False

    # Master env switch off -> pure cuDNN SDPA for A/B comparison
    with (
        patch.object(envs, "SGLANG_DIFFUSION_SM100_FLASHINFER_CUTE_DSL", False),
        set_forward_context(0, None, quality="lossless"),
    ):
        assert b200._use_flashinfer_cute_dsl(*_qkv(37760, 37760, 56)) is False
        assert b200._use_cudnn_sdpa(*_qkv(37760, 37760, 56)) is True

    # Verify actual forward() dispatch routes long self-attn to FlashInfer and short KV / H=2 to cuDNN
    routed: list[str] = []
    b200.flashinfer_cute_dsl_impl.forward = lambda q, k, v, m: (
        routed.append(f"fi:{q.shape[1]}x{k.shape[1]}:H{q.shape[2]}") or "fi"
    )
    b200.cudnn_impl.forward = lambda q, k, v, m: (
        routed.append(f"cudnn:{q.shape[1]}x{k.shape[1]}:H{q.shape[2]}") or "cudnn"
    )
    with set_forward_context(0, None, quality="lossless"):
        assert b200.forward(*_qkv(37760, 37760, 14), None) == "fi"
        assert b200.forward(*_qkv(37760, 512, 56), None) == "cudnn"
        assert b200.forward(*_qkv(37760, 37760, 2), None) == "cudnn"
        assert b200.forward(*_qkv(37760, 37760, 3), None) == "cudnn"
    assert routed == [
        "fi:37760x37760:H14",
        "cudnn:37760x512:H56",
        "cudnn:37760x37760:H2",
        "cudnn:37760x37760:H3",
    ]
