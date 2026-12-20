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


def _make_b200_dynamic_impl(num_heads: int = 56, head_size: int = 128):
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
        DynamicCudnnSDPAImpl,
    )

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(10, 0)),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.set_fa_ver"
        ),
        patch.dict(sys.modules, _fake_flashinfer_modules()),
    ):
        return DynamicCudnnSDPAImpl(
            num_heads=num_heads,
            head_size=head_size,
            causal=False,
            softmax_scale=head_size**-0.5,
        )


def _fake_cuda_qkv(
    sq: int,
    skv: int,
    heads: int,
    *,
    batch: int = 1,
    kv_heads: int | None = None,
    hd: int = 128,
    dtype: torch.dtype = torch.bfloat16,
):
    from types import SimpleNamespace

    kv_heads = heads if kv_heads is None else kv_heads

    def _t(s: int, h: int):
        return SimpleNamespace(
            shape=(batch, s, h, hd),
            dtype=dtype,
            device=SimpleNamespace(type="cuda"),
            ndim=4,
        )

    return _t(sq, heads), _t(skv, kv_heads), _t(skv, kv_heads)


def test_ulysses_pipeline_56_heads_u4_consistent_routing_and_verification_isolation(
    monkeypatch,
):
    """56 heads / Ulysses 4 (14 heads/rank) with alternating exact and lossless:
    - Auto grouping keeps the existing 7x2 head-group split untouched while
      pipeline_head_group_routing pins grouped H=2 calls to FlashInfer under
      lossless so sequential (14h) and grouped (7x2h) run the same kernel.
    - Under exact, both sequential (14h) and grouped (7x2h) run cuDNN SDPA.
    - Verification keys include the effective route so exact and lossless never
      poison or skip each other's verification.
    """
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        ipc_a2a_multi,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
        pipeline_head_group_routing,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

    # 1) MiniMax-H3 pipelined attention with 56 heads / Ulysses 4 alternating exact & lossless.
    b200 = _make_b200_dynamic_impl(num_heads=56, head_size=128)
    routed: list[tuple[str, int]] = []

    def _fi_fwd(q, k, v, _meta):
        routed.append(("fi", q.shape[2]))
        return torch.ones((q.shape[0], q.shape[1], q.shape[2], q.shape[3]))

    def _cudnn_fwd(q, k, v, _meta):
        routed.append(("cudnn", q.shape[2]))
        return torch.zeros((q.shape[0], q.shape[1], q.shape[2], q.shape[3]))

    b200.flashinfer_cute_dsl_impl.forward = _fi_fwd
    b200.cudnn_impl.forward = _cudnn_fwd

    attention = SimpleNamespace(
        _attention_backend_enum=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        _attention_impl=b200,
    )

    class _FakeCuda3D:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = torch.bfloat16
            self.device = SimpleNamespace(type="cuda")
            self.ndim = 3

        def __getitem__(self, item):
            if isinstance(item, slice):
                stop = self.shape[0] if item.stop is None else item.stop
                start = 0 if item.start is None else item.start
                return _FakeCuda3D((stop - start, self.shape[1], self.shape[2]))
            raise TypeError(item)

        def unsqueeze(self, dim):
            assert dim == 0
            return SimpleNamespace(
                shape=(1, *self.shape),
                dtype=self.dtype,
                device=self.device,
                ndim=4,
            )

    monkeypatch.setattr(h3, "get_ulysses_ctx", lambda: (4, 0))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(
        h3.torch,
        "empty_like",
        lambda t: torch.empty(t.shape, dtype=t.dtype),
    )

    captured_calls: list[dict] = []

    def _fake_transport(q, k, v, attend, groups, **options):
        assert "min_group_heads" not in options
        # Existing auto-grouping chooses 7 groups of 2 heads on 56h/u4.
        chosen_groups = 7 if groups < 0 else groups
        group_heads = 56 // (4 * chosen_groups)
        captured_calls.append(
            {
                "groups_arg": groups,
                "chosen_groups": chosen_groups,
                "group_heads": group_heads,
                "signature": options["signature"],
            }
        )
        # Sequential call sees 14 heads; grouped call sees group_heads (= 2).
        q_seq, k_seq, v_seq = _fake_cuda_qkv(37760, 37760, 14)
        b200.forward(q_seq, k_seq, v_seq, None)
        q_grp = _FakeCuda3D((37888, group_heads, 128))
        return attend(q_grp, q_grp, q_grp)

    monkeypatch.setattr(ipc_a2a_multi, "ulysses_pipelined_attention", _fake_transport)

    q_shard = _FakeCuda3D((9472, 56, 128))
    cu = torch.tensor([0, 37760, 37888], dtype=torch.int32)
    h3_lossless = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    h3_exact = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))

    # Auto mode (-1): alternating lossless -> exact -> lossless across 7x2 groups.
    monkeypatch.setattr(h3.envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", -1)
    for batch_ctx in (h3_lossless, h3_exact, h3_lossless):
        with set_forward_context(0, None, forward_batch=batch_ctx):
            h3._minimax_h3_pipelined_attention(
                attention,
                q_shard,
                q_shard,
                q_shard,
                cu_seqlens=cu,
                cu_seqlens_host=(0, 37760, 37888),
                max_seqlen=37760,
                sequential=lambda: None,
            )

    assert [
        (c["chosen_groups"], c["group_heads"], c["signature"][-1])
        for c in captured_calls
    ] == [
        (7, 2, "flashinfer_cute_dsl"),
        (7, 2, "cudnn"),
        (7, 2, "flashinfer_cute_dsl"),
    ]
    assert routed == [
        ("fi", 14),
        ("fi", 2),
        ("cudnn", 14),
        ("cudnn", 2),
        ("fi", 14),
        ("fi", 2),
    ]

    # Verification key isolation inside IpcA2AMultiState: mismatching lossless
    # must not disable exact, and verifying exact must not skip lossless.
    plan_key_g7 = (
        "pipeline",
        ipc_a2a_multi._PipelinePlan(1, 9472, (56, 56, 56), 128, (0, 0, 0), True, 4, 7),
        torch.bfloat16,
    )
    lossless_check = (plan_key_g7, captured_calls[0]["signature"])
    exact_check = (plan_key_g7, captured_calls[1]["signature"])
    assert lossless_check != exact_check
    state = ipc_a2a_multi.IpcA2AMultiState()
    state.mismatched.add(lossless_check)
    assert exact_check not in state.mismatched
    state.verified.add(exact_check)
    assert lossless_check not in state.verified

    # 2) Explicit FlashInferCuteDSLImpl reports rank-consistent pipeline_routing_decision
    # and keeps H=2 head groups on FlashInfer when pinned to sequential H=14.
    explicit = FlashInferCuteDSLImpl(
        num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    assert (
        explicit.pipeline_routing_decision(
            batch=1,
            sq=37760,
            skv=37760,
            num_heads=14,
            num_kv_heads=14,
            head_dim=128,
            value_head_dim=128,
            dtype=torch.bfloat16,
            device=q_shard.device,
        )
        == "flashinfer_cute_dsl"
    )
    assert (
        explicit.pipeline_routing_decision(
            batch=1,
            sq=37760,
            skv=512,
            num_heads=14,
            num_kv_heads=14,
            head_dim=128,
            value_head_dim=128,
            dtype=torch.bfloat16,
            device=q_shard.device,
        )
        == "cudnn"
    )
    q2, k2, v2 = _fake_cuda_qkv(37760, 37760, 2)
    assert (
        explicit._should_fallback_to_cudnn(
            q2, k2, v2, sq=37760, skv=37760, num_heads=2, num_kv_heads=2
        )
        is True
    )
    with pipeline_head_group_routing(14, 14):
        assert (
            explicit._should_fallback_to_cudnn(
                q2, k2, v2, sq=37760, skv=37760, num_heads=2, num_kv_heads=2
            )
            is False
        )


def test_rank_local_fallback_state_never_alters_pipeline_routing_decision():
    """Rank-local _flashinfer_failed_plans and _cudnn_failed must never change
    pipeline_routing_decision so every Ulysses rank stays on the same
    collective sequence and verification signature."""
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    rank0 = _make_b200_dynamic_impl(num_heads=56, head_size=128)
    rank1 = _make_b200_dynamic_impl(num_heads=56, head_size=128)

    # Simulate rank 0 hitting both a deterministic FlashInfer failure and a cuDNN failure.
    rank0.flashinfer_cute_dsl_impl.forward = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("unsupported tile config")
    )
    rank0.cudnn_impl.forward = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("cuDNN workspace alloc failed")
    )
    rank0.fa_impl.forward = lambda *_a, **_kw: "fa"

    q_big = _fake_cuda_qkv(75600, 75600, 14)
    with set_forward_context(0, None, quality="lossless"):
        assert rank0.forward(*q_big, None) == "fa"
    assert len(rank0._flashinfer_failed_plans) == 1
    assert rank0._cudnn_failed is True
    assert len(rank1._flashinfer_failed_plans) == 0
    assert rank1._cudnn_failed is False

    # Local forward respects rank0's failed caches, but pipeline_routing_decision
    # remains identical across rank0 and rank1 under both lossless and exact!
    for quality, expected in (("lossless", "flashinfer_cute_dsl"), ("exact", "cudnn")):
        with set_forward_context(0, None, quality=quality):
            r0 = rank0.pipeline_routing_decision(
                batch=1,
                sq=75600,
                skv=75600,
                num_heads=14,
                num_kv_heads=14,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device=q_big[0].device,
            )
            r1 = rank1.pipeline_routing_decision(
                batch=1,
                sq=75600,
                skv=75600,
                num_heads=14,
                num_kv_heads=14,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device=q_big[0].device,
            )
            assert r0 == r1 == expected


def test_transient_fallback_during_first_sight_allows_verification_retry(monkeypatch):
    """A transient OOM fallback during first-sight verification must return the
    reference without permanently poisoning IPC_A2A_MULTI.mismatched, so the
    subsequent call verifies cleanly once memory recovers. Genuine mismatches
    (with no transient fallback) stay permanently disabled."""
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        ipc_a2a_multi,
    )
    from sglang.multimodal_gen.runtime.layers.attention.layer import (
        reconcile_transient_verification_mismatch,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

    b200 = _make_b200_dynamic_impl(num_heads=56, head_size=128)
    oom_exc_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    fi_calls = 0

    def _fi_oom_on_first_group(q, k, v, _meta):
        nonlocal fi_calls
        fi_calls += 1
        # Call 1 = sequential reference (14h, succeeds).
        # Call 2 = first grouped call (2h, transient OOM -> falls back to cuDNN).
        # Calls 3+ = subsequent retry (succeeds on both sequential and grouped).
        if fi_calls == 2:
            raise oom_exc_cls("CUDA out of memory. Tried to allocate 512 MiB")
        return torch.ones((q.shape[0], q.shape[1], q.shape[2], q.shape[3]))

    b200.flashinfer_cute_dsl_impl.forward = _fi_oom_on_first_group
    b200.cudnn_impl.forward = lambda q, k, v, _m: torch.zeros(
        (q.shape[0], q.shape[1], q.shape[2], q.shape[3])
    )

    attention = SimpleNamespace(
        _attention_backend_enum=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        _attention_impl=b200,
    )

    class _FakeCuda3D:
        def __init__(self, shape):
            self.shape = shape
            self.dtype = torch.bfloat16
            self.device = SimpleNamespace(type="cuda")
            self.ndim = 3

        def __getitem__(self, item):
            if isinstance(item, slice):
                stop = self.shape[0] if item.stop is None else item.stop
                start = 0 if item.start is None else item.start
                return _FakeCuda3D((stop - start, self.shape[1], self.shape[2]))
            raise TypeError(item)

        def unsqueeze(self, dim):
            assert dim == 0
            return SimpleNamespace(
                shape=(1, *self.shape),
                dtype=self.dtype,
                device=self.device,
                ndim=4,
            )

    state = ipc_a2a_multi.IpcA2AMultiState()
    monkeypatch.setattr(ipc_a2a_multi, "IPC_A2A_MULTI", state)
    monkeypatch.setattr(h3, "get_ulysses_ctx", lambda: (4, 0))
    monkeypatch.setattr(h3.envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", -1)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(
        h3.torch,
        "empty_like",
        lambda t: torch.empty(t.shape, dtype=t.dtype),
    )

    # Simulate _first_sight verification semantics on the shared state.
    def _fake_first_sight_transport(q, k, v, attend, groups, **options):
        key = ("pipeline", "plan-56h-u4-g7", q.dtype)
        check = (key, options["signature"])
        if check in state.mismatched:
            return None
        q_grp = _FakeCuda3D((1088, 2, 128))
        if check in state.verified:
            return attend(q_grp, q_grp, q_grp)
        ref = options["sequential"]()
        merged = attend(q_grp, q_grp, q_grp)
        if torch.equal(merged[:1024, :2], ref[:, :2]):
            state.verified.add(check)
            return merged
        state.mismatched.add(check)
        return ref

    monkeypatch.setattr(
        ipc_a2a_multi, "ulysses_pipelined_attention", _fake_first_sight_transport
    )

    q_shard = _FakeCuda3D((272, 56, 128))
    cu = torch.tensor([0, 1024, 1088], dtype=torch.int32)
    h3_lossless = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))

    def _seq():
        q_seq, k_seq, v_seq = _fake_cuda_qkv(1024, 1024, 14)
        return b200.forward(q_seq, k_seq, v_seq, None)[0]

    with set_forward_context(0, None, forward_batch=h3_lossless):
        # Attempt 1: grouped call hits transient OOM -> falls back to cuDNN ->
        # returns reference (all ones), does NOT permanently poison state.mismatched.
        out1 = h3._minimax_h3_pipelined_attention(
            attention,
            q_shard,
            q_shard,
            q_shard,
            cu_seqlens=cu,
            cu_seqlens_host=(0, 1024, 1088),
            max_seqlen=1024,
            sequential=_seq,
        )
        assert out1 is not None and torch.all(out1 == 1)
        assert len(state.mismatched) == 0
        assert len(state.verified) == 0

        # Attempt 2: memory recovered -> both sequential and grouped run FlashInfer
        # -> bytewise equal -> check moves into state.verified!
        out2 = h3._minimax_h3_pipelined_attention(
            attention,
            q_shard,
            q_shard,
            q_shard,
            cu_seqlens=cu,
            cu_seqlens_host=(0, 1024, 1088),
            max_seqlen=1024,
            sequential=_seq,
        )
        assert out2 is not None and torch.all(out2[:1024] == 1)
        assert len(state.mismatched) == 0
        assert len(state.verified) == 1

    # Verify rank-agreed reconciliation for multi-rank distributed MAX reduction,
    # genuine mismatch retention, and bounded retries.
    dist_state = ipc_a2a_multi.IpcA2AMultiState()
    dist_state.group = object()
    check_item = ("pipeline", "plan", ("sig", "flashinfer_cute_dsl"))
    dist_state.mismatched.add(check_item)

    reduced_values: list[int] = []

    def _fake_all_reduce_peer_fallback(tensor, op=None, group=None):
        reduced_values.append(int(tensor.item()))
        # Peer rank had a transient fallback even though this rank had 0.
        tensor.fill_(1)

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.cuda.is_available", return_value=False),
        patch(
            "torch.distributed.all_reduce",
            side_effect=_fake_all_reduce_peer_fallback,
        ),
    ):
        assert (
            reconcile_transient_verification_mismatch(
                dist_state, {check_item}, had_transient_fallback=False
            )
            is True
        )
        assert check_item not in dist_state.mismatched
        assert reduced_values == [0]

    # Genuine mismatch (no rank had transient fallback) stays permanently mismatched.
    dist_state.mismatched.add(check_item)
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.distributed.all_reduce", side_effect=lambda t, **_: None),
    ):
        assert (
            reconcile_transient_verification_mismatch(
                dist_state, {check_item}, had_transient_fallback=False
            )
            is False
        )
        assert check_item in dist_state.mismatched


def test_masked_and_varlen_usp_pipelines_ignore_flashinfer_routing(monkeypatch):
    """Masked and varlen SDPA USPAttention callbacks never run dense FlashInfer
    routing, so _pipelined_ulysses must not apply FlashInfer routing overrides
    or mutate their verification signatures, while dense layouts do."""
    from types import SimpleNamespace

    import sglang.multimodal_gen.runtime.layers.attention.layer as layer_mod
    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        ipc_a2a_multi,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
        effective_routing_heads,
    )
    from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    b200 = _make_b200_dynamic_impl(num_heads=24, head_size=128)
    usp = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        attn_impl=b200,
        causal=False,
        softmax_scale=128**-0.5,
        _pipeline_declined=set(),
    )
    # 24 heads / Ulysses 4 = 6 local heads (e.g. tail-padded FLUX 3).
    q4 = SimpleNamespace(
        shape=(1, 1024, 24, 128),
        dtype=torch.bfloat16,
        device=SimpleNamespace(type="cuda"),
        is_cuda=True,
        stride=lambda: (1024 * 24 * 128, 24 * 128, 128, 1),
    )

    observed: list[tuple[str, tuple, tuple[int, int]]] = []

    def _capture_transport(_q, _k, _v, attend, _groups, **options):
        assert "min_group_heads" not in options
        eff = attend(None, None, None)
        observed.append((options["signature"][3], options["signature"], eff))
        return "ok"

    monkeypatch.setattr(layer_mod.envs, "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", -1)
    monkeypatch.setattr(layer_mod, "get_ulysses_parallel_world_size", lambda: 4)
    monkeypatch.setattr(layer_mod, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(layer_mod, "get_request_skip_softmax_params", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        ipc_a2a_multi, "ulysses_pipelined_attention", _capture_transport
    )

    def _attend_probe(*_a):
        return effective_routing_heads(3, 3)

    with set_forward_context(0, None, quality="lossless"):
        # Masked layouts (uses_dense_impl=False default): untouched signature and no routing override.
        for layout in ("masked", "masked-tail", "replicated-prefix-masked"):
            assert (
                USPAttention._pipelined_ulysses(
                    usp, q4, q4, q4, _attend_probe, None, layout=layout
                )
                == "ok"
            )
        # Dense layout (uses_dense_impl=True): attaches route and pins routing heads to H_local=6.
        assert (
            USPAttention._pipelined_ulysses(
                usp,
                q4,
                q4,
                q4,
                _attend_probe,
                None,
                layout="dense",
                uses_dense_impl=True,
            )
            == "ok"
        )

    assert len(observed) == 4
    for layout, sig, eff in observed[:3]:
        assert len(sig) == 4, f"masked layout {layout} should keep 4-tuple signature"
        assert eff == (3, 3), f"masked layout {layout} must not override routing heads"
    assert observed[3][0] == "dense"
    assert len(observed[3][1]) == 5 and observed[3][1][-1] == "flashinfer_cute_dsl"
    assert observed[3][2] == (6, 6)


def test_dynamic_cudnn_per_plan_fallback_and_transient_oom_recovery(caplog):
    """Verify DynamicCudnnSDPAImpl scopes deterministic FlashInfer failures to the
    failing plan key (bounded cache) and never caches transient OOM errors."""
    import logging

    from sglang.multimodal_gen.runtime.layers.attention.backends import sdpa
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    b200 = _make_b200_dynamic_impl(num_heads=56, head_size=128)
    fi_attempts: list[int] = []
    cudnn_calls: list[int] = []

    def _fi_fail_large_only(q, k, v, _meta):
        sq = q.shape[1]
        fi_attempts.append(sq)
        if sq == 75600:
            raise RuntimeError("unsupported tile config for seq_len=75600")
        return f"fi:{sq}"

    b200.flashinfer_cute_dsl_impl.forward = _fi_fail_large_only
    b200.cudnn_impl.forward = lambda q, k, v, _m: (
        cudnn_calls.append(q.shape[1]) or f"cudnn:{q.shape[1]}"
    )

    q_big = _fake_cuda_qkv(75600, 75600, 14)
    q_med = _fake_cuda_qkv(37760, 37760, 14)

    with (
        caplog.at_level(logging.WARNING),
        set_forward_context(0, None, quality="lossless"),
    ):
        # 1) Failing large shape falls back to cuDNN and caches only that plan key.
        assert b200.forward(*q_big, None) == "cudnn:75600"
        # 2) Second call of the failing shape skips FlashInfer directly.
        assert b200.forward(*q_big, None) == "cudnn:75600"
        # 3) Unrelated medium shape still routes to FlashInfer!
        assert b200.forward(*q_med, None) == "fi:37760"
        # 4) Rank-consistent pipeline_routing_decision is NOT altered by local failure cache.
        assert (
            b200.pipeline_routing_decision(
                batch=1,
                sq=75600,
                skv=75600,
                num_heads=14,
                num_kv_heads=14,
                head_dim=128,
                value_head_dim=128,
                dtype=torch.bfloat16,
                device=q_big[0].device,
            )
            == "flashinfer_cute_dsl"
        )

    assert fi_attempts == [75600, 37760]
    assert cudnn_calls == [75600, 75600]
    assert any("Sq=75600, Skv=75600" in rec.getMessage() for rec in caplog.records)

    # 5) Transient OOM / allocation failures must NOT cache the plan key; next call recovers.
    oom_calls = 0
    oom_exc_cls = getattr(torch, "OutOfMemoryError", RuntimeError)

    def _fi_transient_oom(q, k, v, _meta):
        nonlocal oom_calls
        oom_calls += 1
        if oom_calls == 1:
            raise oom_exc_cls("CUDA out of memory. Tried to allocate 1.00 GiB")
        if oom_calls == 2:
            raise RuntimeError("cudaMalloc failed: cudaErrorMemoryAllocation")
        return f"fi-recovered:{q.shape[1]}"

    b200.flashinfer_cute_dsl_impl.forward = _fi_transient_oom
    q_oom = _fake_cuda_qkv(16384, 16384, 14)
    with set_forward_context(0, None, quality="lossless"):
        assert b200.forward(*q_oom, None) == "cudnn:16384"
        assert b200.forward(*q_oom, None) == "cudnn:16384"
        assert b200.forward(*q_oom, None) == "fi-recovered:16384"
    assert oom_calls == 3

    # 6) Deterministic failure cache is bounded to _MAX_FAILED_FLASHINFER_PLANS.
    b200.flashinfer_cute_dsl_impl.forward = lambda q, k, v, _m: (_ for _ in ()).throw(
        RuntimeError("unsupported shape")
    )
    with set_forward_context(0, None, quality="lossless"):
        for i in range(sdpa._MAX_FAILED_FLASHINFER_PLANS + 10):
            sq = 2048 + i
            assert b200.forward(*_fake_cuda_qkv(sq, sq, 14), None) == f"cudnn:{sq}"
    assert len(b200._flashinfer_failed_plans) == sdpa._MAX_FAILED_FLASHINFER_PLANS


def test_cuda_graph_capture_keeps_cudnn_while_bcg_replay_keeps_flashinfer(monkeypatch):
    """During breakable CUDA graph warmup/capture or raw CUDA stream capture,
    dense attention stays on cuDNN SDPA so later eager resolutions cannot evict
    or replan captured FlashInfer wrapper/indptr buffers. Eager BCG replay
    breaks (outside enable_breakable_cuda_graph) keep using FlashInfer.
    Also verifies hybrid DynamicCudnnSDPAImpl -> FlashInferCuteDSLImpl checks
    is_cuda_graph_capture_active() exactly once per forward (no duplicate check),
    while direct FlashInferCuteDSLImpl still checks it once."""
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
        replay_token_scope,
    )
    from sglang.multimodal_gen.runtime.layers.attention import layer as layer_mod
    from sglang.multimodal_gen.runtime.layers.attention.backends import (
        flashinfer_cute_dsl as fi_mod,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        enable_breakable_cuda_graph,
    )

    b200 = _make_b200_dynamic_impl(num_heads=48, head_size=128)
    assert b200.flashinfer_cute_dsl_impl.check_cuda_graph_capture is False
    routed: list[str] = []
    b200.flashinfer_cute_dsl_impl.forward = lambda q, k, v, _m: (
        routed.append("fi") or "fi"
    )
    b200.cudnn_impl.forward = lambda q, k, v, _m: routed.append("cudnn") or "cudnn"

    q, k, v = _fake_cuda_qkv(4096, 4096, 48)
    fake_layer = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        attn_impl=b200,
    )

    monkeypatch.setattr(layer_mod, "get_request_skip_softmax_params", lambda: None)

    with set_forward_context(0, None, quality="lossless"):
        # Plain eager: uses FlashInfer cute-dsl.
        assert b200._use_flashinfer_cute_dsl(q, k, v) is True
        assert b200.forward(q, k, v, None) == "fi"

        # BCG warmup / capture: stays on cuDNN SDPA and _captures_cudnn_attention agrees.
        with enable_breakable_cuda_graph():
            assert b200._use_flashinfer_cute_dsl(q, k, v) is False
            assert b200._use_cudnn_sdpa(q, k, v) is True
            assert layer_mod._captures_cudnn_attention(fake_layer, q, k, v) is True
            assert b200.forward(q, k, v, None) == "cudnn"

        # Raw CUDA stream capture (even outside BCG): stays on cuDNN SDPA.
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            assert b200._use_flashinfer_cute_dsl(q, k, v) is False
            assert b200.forward(q, k, v, None) == "cudnn"

        # BCG replay eager breaks (replay_token_scope, outside capture): still uses FlashInfer.
        with replay_token_scope():
            assert b200._use_flashinfer_cute_dsl(q, k, v) is True
            assert b200.forward(q, k, v, None) == "fi"

    assert routed == ["fi", "cudnn", "cudnn", "fi"]

    # Hybrid DynamicCudnnSDPAImpl -> FlashInferCuteDSLImpl checks capture exactly ONCE
    # per forward (and 0 times during forward_into due to _use_cudnn_sdpa short-circuit).
    b200_real_nested = _make_b200_dynamic_impl(num_heads=4, head_size=128)
    capture_checks = 0
    orig_capture_check = fi_mod.is_cuda_graph_capture_active

    def _counting_capture_check() -> bool:
        nonlocal capture_checks
        capture_checks += 1
        return orig_capture_check()

    monkeypatch.setattr(fi_mod, "is_cuda_graph_capture_active", _counting_capture_check)
    monkeypatch.setattr(
        fi_mod, "_flatten_bshd_dense", lambda t, **_: torch.zeros(1024, 4, 128)
    )
    monkeypatch.setattr(
        b200_real_nested.flashinfer_cute_dsl_impl,
        "_run_ragged",
        lambda q3, *_a, **_kw: q3,
    )
    q_hyb, k_hyb, v_hyb = _fake_cuda_qkv(1024, 1024, 4)
    with set_forward_context(0, None, quality="lossless"):
        assert b200_real_nested.forward_into(q_hyb, k_hyb, v_hyb, None, None) is False
        assert capture_checks == 0
        out_hyb = b200_real_nested.forward(q_hyb, k_hyb, v_hyb, None)
        assert out_hyb.shape == (1, 1024, 4, 128)
        assert capture_checks == 1

    # Direct FlashInferCuteDSLImpl still checks capture once per forward and falls back
    # to cuDNN when capturing.
    explicit = FlashInferCuteDSLImpl(
        num_heads=48, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    assert explicit.check_cuda_graph_capture is True
    monkeypatch.setattr(explicit, "_run_ragged", lambda q3, *_a, **_kw: q3)
    capture_checks = 0
    explicit.forward(q_hyb, k_hyb, v_hyb, None)
    assert capture_checks == 1
    with enable_breakable_cuda_graph():
        assert (
            explicit._should_fallback_to_cudnn(
                q, k, v, sq=4096, skv=4096, num_heads=48, num_kv_heads=48
            )
            is True
        )
    assert (
        explicit._should_fallback_to_cudnn(
            q, k, v, sq=4096, skv=4096, num_heads=48, num_kv_heads=48
        )
        is False
    )
