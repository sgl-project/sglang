# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for FlashInferCuteDSLBackend wiring, strided-V handling,
plan caching, packed-varlen padding, hybrid routing, and Ulysses verification."""

from __future__ import annotations

import logging
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    replay_token_scope,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators import (
    ipc_a2a_multi,
)
from sglang.multimodal_gen.runtime.layers.attention import layer as layer_mod
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    flashinfer_cute_dsl as fi_mod,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    sdpa,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
    FlashInferCuteDSLBackend,
    FlashInferCuteDSLImpl,
    _ensure_dense_nhd,
    _flatten_bshd_dense,
    clear_flashinfer_cute_dsl_cache,
    effective_routing_heads,
    pipeline_head_group_routing,
    prefers_flashinfer_cute_dsl_on_sm100,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    PIPELINED_ATTENTION_BACKENDS,
    USPAttention,
    reconcile_transient_verification_mismatch,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    _cached_get_attn_backend,
    get_attn_backend,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
    MemoryOccupationController,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
from sglang.multimodal_gen.runtime.platforms.cuda import CudaPlatformBase
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    DeviceCapability,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
)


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
    def has_device_capability(cls, capability, device_id: int = 0) -> bool:
        return True

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        return cls.device_capability


class _FakeRaggedWrapper:
    """CPU double for flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper."""

    instances: list[_FakeRaggedWrapper] = []
    require_device_indptr: bool = False

    def __init__(
        self, workspace: torch.Tensor, kv_layout: str = "NHD", backend: str = "auto"
    ) -> None:
        self.workspace, self.kv_layout, self.backend = workspace, kv_layout, backend
        self.plan_calls: list[dict] = []
        self.run_calls: list[dict] = []
        self._qo_indptr: list[int] = []
        self._kv_indptr: list[int] = []
        self._causal, self._sm_scale = False, None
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
        self._causal, self._sm_scale = causal, sm_scale
        self.plan_calls.append(
            {"qo_indptr": list(self._qo_indptr), "kv_indptr": list(self._kv_indptr)}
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
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        scale = self._sm_scale if sm_scale is None else sm_scale
        total_q, hq, _ = q.shape
        dst = q.new_empty(total_q, hq, v.shape[-1]) if out is None else out
        lse = torch.zeros(total_q, hq, dtype=torch.float32, device=q.device)
        for qs, qe, ks, ke in zip(
            self._qo_indptr[:-1],
            self._qo_indptr[1:],
            self._kv_indptr[:-1],
            self._kv_indptr[1:],
        ):
            if qs == qe:
                continue
            o_seg = _sdpa_ref(
                q[qs:qe].unsqueeze(0),
                k[ks:ke].unsqueeze(0),
                v[ks:ke].unsqueeze(0),
                scale=scale,
                causal=self._causal,
                enable_gqa=(q.shape[1] != k.shape[1]),
            )[0]
            dst[qs:qe].copy_(o_seg)
        self.run_calls.append({"has_out": out is not None, "return_lse": return_lse})
        return (dst, lse) if return_lse else dst


class _FakeCuda3D:
    def __init__(self, shape: tuple[int, int, int]):
        self.shape = shape
        self.dtype = torch.bfloat16
        self.device = SimpleNamespace(type="cuda")
        self.ndim = 3

    def __getitem__(self, item):
        if isinstance(item, slice):
            start = 0 if item.start is None else item.start
            stop = self.shape[0] if item.stop is None else item.stop
            return _FakeCuda3D((stop - start, self.shape[1], self.shape[2]))
        raise TypeError(item)

    def unsqueeze(self, dim: int):
        assert dim == 0
        return SimpleNamespace(
            shape=(1, *self.shape), dtype=self.dtype, device=self.device, ndim=4
        )


def _sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = 64**-0.5,
    causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    return (
        torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k.float().transpose(1, 2),
            v.float().transpose(1, 2),
            is_causal=causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
        .transpose(1, 2)
        .to(q.dtype)
    )


def _fake_flashinfer_modules() -> dict[str, ModuleType]:
    fi = ModuleType("flashinfer")
    prefill = ModuleType("flashinfer.prefill")
    prefill.BatchPrefillWithRaggedKVCacheWrapper = _FakeRaggedWrapper
    fi.prefill = prefill
    return {"flashinfer": fi, "flashinfer.prefill": prefill}


def _make_dynamic_impl(
    cap: tuple[int, int] = (10, 0), num_heads: int = 56, head_size: int = 128
) -> DynamicCudnnSDPAImpl:
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=cap),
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


def _fake_cuda_tensor(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
    return SimpleNamespace(
        shape=shape, dtype=dtype, device=SimpleNamespace(type="cuda"), ndim=len(shape)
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
    kv_heads = heads if kv_heads is None else kv_heads
    return (
        _fake_cuda_tensor((batch, sq, heads, hd), dtype),
        _fake_cuda_tensor((batch, skv, kv_heads, hd), dtype),
        _fake_cuda_tensor((batch, skv, kv_heads, hd), dtype),
    )


def _route_decision(
    impl,
    sq: int,
    skv: int,
    heads: int,
    *,
    batch: int = 1,
    device=None,
) -> str:
    return impl.pipeline_routing_decision(
        batch=batch,
        sq=sq,
        skv=skv,
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=128,
        value_head_dim=128,
        dtype=torch.bfloat16,
        device=SimpleNamespace(type="cuda") if device is None else device,
    )


@pytest.fixture(autouse=True)
def _reset_state():
    for _ in range(2):
        clear_flashinfer_cute_dsl_cache()
        _cached_get_attn_backend.cache_clear()
        _FakeRaggedWrapper.instances.clear()
        _FakeRaggedWrapper.require_device_indptr = False
        if _ == 0:
            yield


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
    ):
        with patch.dict(sys.modules, _fake_flashinfer_modules()):
            for cap in ((10, 0), (10, 3)):
                _cached_get_attn_backend.cache_clear()
                with patch.object(
                    _FakeCudaPlatform, "device_capability", DeviceCapability(*cap)
                ):
                    assert (
                        get_attn_backend(
                            128, torch.bfloat16, selected_attention_backend=be
                        )
                        is FlashInferCuteDSLBackend
                    )
            for cap, hd, dtype, match in (
                ((8, 0), 128, torch.bfloat16, "Blackwell compute capability"),
                ((9, 0), 128, torch.bfloat16, "Blackwell compute capability"),
                ((12, 0), 128, torch.bfloat16, "Blackwell compute capability"),
                ((10, 0), 128, torch.float32, "float16 or bfloat16"),
                ((10, 0), 512, torch.bfloat16, "head size 512"),
            ):
                _cached_get_attn_backend.cache_clear()
                with (
                    patch.object(
                        _FakeCudaPlatform, "device_capability", DeviceCapability(*cap)
                    ),
                    pytest.raises(ValueError, match=match),
                ):
                    get_attn_backend(hd, dtype, selected_attention_backend=be)

        _cached_get_attn_backend.cache_clear()
        with (
            patch.object(
                _FakeCudaPlatform, "device_capability", DeviceCapability(10, 0)
            ),
            patch.dict(sys.modules, {"flashinfer": None, "flashinfer.prefill": None}),
            pytest.raises(ValueError, match="flashinfer-python"),
        ):
            get_attn_backend(128, torch.bfloat16, selected_attention_backend=be)


def test_cuda_resolver_checks_current_device_ordinal():
    selector = "sglang.multimodal_gen.runtime.layers.attention.selector"
    server_args = ServerArgs.__new__(ServerArgs)
    server_args.attention_backend = None
    server_args._explicit_arg_names = set()
    be = AttentionBackendEnum.FLASHINFER_CUTE_DSL
    queried: list[int] = []

    class _HeteroCudaPlatform(_FakeCudaPlatform):
        caps = {0: DeviceCapability(9, 0), 1: DeviceCapability(10, 0)}

        @classmethod
        def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
            queried.append(device_id)
            return cls.caps[device_id]

    with (
        patch(f"{selector}.get_global_server_args", return_value=server_args),
        patch(f"{selector}.get_global_forced_attn_backend", return_value=None),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform",
            _HeteroCudaPlatform,
        ),
        patch("torch.cuda.is_available", return_value=True),
        patch.dict(sys.modules, _fake_flashinfer_modules()),
    ):
        _cached_get_attn_backend.cache_clear()
        with patch("torch.cuda.current_device", return_value=1):
            assert (
                get_attn_backend(128, torch.bfloat16, selected_attention_backend=be)
                is FlashInferCuteDSLBackend
            )
        _cached_get_attn_backend.cache_clear()
        with (
            patch("torch.cuda.current_device", return_value=0),
            pytest.raises(ValueError, match=r"Blackwell compute capability.*9\.0"),
        ):
            get_attn_backend(128, torch.bfloat16, selected_attention_backend=be)
    assert queried == [1, 0]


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
        q = torch.randn(2, 16, 4, 64, dtype=torch.bfloat16)
        k = torch.randn(2, 12, 2, 64, dtype=torch.bfloat16)
        v = torch.randn(2, 12, 2, 64, dtype=torch.bfloat16)
        out1, out2 = impl.forward(q, k, v, None), impl.forward(q, k, v, None)
        assert out1.shape == (2, 16, 4, 64) and torch.equal(out1, out2)
        assert len(_FakeRaggedWrapper.instances) == 1
        w = _FakeRaggedWrapper.instances[0]
        assert (
            w.backend == "cute-dsl" and len(w.plan_calls) == 1 and len(w.run_calls) == 2
        )
        assert torch.equal(out1, _sdpa_ref(q, k, v, enable_gqa=True))

        # Strided-V from fused QKV split (MiniMax-H3 single-GPU layout)
        inner = 4 * 64
        q_raw, k_raw, v_raw = torch.randn(1, 16, 3 * inner, dtype=torch.bfloat16).split(
            inner, dim=-1
        )
        q_s = q_raw.contiguous().view(1, 16, 4, 64)
        k_s = k_raw.contiguous().view(1, 16, 4, 64)
        v_s = v_raw.view(1, 16, 4, 64)
        assert not v_s.is_contiguous()
        impl_mha = FlashInferCuteDSLImpl(
            num_heads=4, head_size=64, causal=False, softmax_scale=64**-0.5
        )
        out_s, lse = impl_mha.forward(q_s, k_s, v_s, None, return_softmax_lse=True)
        assert out_s.shape == (1, 16, 4, 64) and lse.shape == (1, 4, 16)
        assert torch.equal(out_s, _sdpa_ref(q_s, k_s, v_s))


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
        q, k, v = (torch.randn(total, 4, 64, dtype=torch.bfloat16) for _ in range(3))
        cu = torch.tensor([0, used, total], dtype=torch.int32)

        out = impl.forward_varlen(
            q, k, v, cu_seqlens=cu, max_seqlen=used, cu_seqlens_host=(0, used, total)
        )
        assert out.shape == (total, 4, 64) and torch.all(out[used:] == 0)
        assert _FakeRaggedWrapper.instances[-1].plan_calls[0]["qo_indptr"] == [0, used]
        assert _FakeRaggedWrapper.instances[-1].run_calls[0]["has_out"] is True
        assert torch.equal(
            out[:used],
            _sdpa_ref(q[:used][None], k[:used][None], v[:used][None])[0],
        )

        cu_multi = torch.tensor([0, 10, 28], dtype=torch.int32)
        out_multi = impl.forward_varlen(
            q, k, v, cu_seqlens=cu_multi, max_seqlen=18, cu_seqlens_host=(0, 10, 28)
        )
        for s, e in ((0, 10), (10, 28)):
            assert torch.equal(
                out_multi[s:e], _sdpa_ref(q[s:e][None], k[s:e][None], v[s:e][None])[0]
            )
        out_dyn = impl.forward_varlen(q, k, v, cu_seqlens=cu_multi, max_seqlen=18)
        assert torch.equal(out_dyn, out_multi)


def test_ensure_dense_nhd_zero_copy_and_strided_fallback():
    base = torch.randn(10, 3 * 4 * 16, dtype=torch.bfloat16)
    q_c = base[:, : 4 * 16].contiguous().view(10, 4, 16)
    v_s = base[:, 2 * 4 * 16 :].view(10, 4, 16)
    assert _ensure_dense_nhd(q_c).data_ptr() == q_c.data_ptr()
    assert not v_s.is_contiguous()
    v_dense = _ensure_dense_nhd(v_s)
    b4 = _flatten_bshd_dense(v_s.unsqueeze(0))
    assert v_dense.is_contiguous() and torch.equal(v_dense, v_s)
    assert b4.is_contiguous() and torch.equal(b4, v_s)


def test_triton_strided_copy_preserves_storage_offset_and_strides():
    calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def fake_copy_head_groups(src: torch.Tensor, dst: torch.Tensor) -> None:
        calls.append((tuple(src.shape), tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    mod_name = "sglang.kernels.ops.diffusion.layout.head_group_copy_triton"
    fake_triton = ModuleType(mod_name)
    fake_triton.copy_head_groups = fake_copy_head_groups

    torch.manual_seed(7)
    inner = 4 * 16
    v_3d = (
        torch.randn(10, 3 * inner, dtype=torch.bfloat16)
        .split(inner, dim=-1)[2]
        .view(10, 4, 16)
    )
    v_4d = (
        torch.randn(2, 10, 3 * inner, dtype=torch.bfloat16)
        .split(inner, dim=-1)[2]
        .view(2, 10, 4, 16)
    )
    assert v_3d.storage_offset() == 2 * inner and v_4d.storage_offset() == 2 * inner

    with (
        patch.dict(sys.modules, {mod_name: fake_triton}),
        patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
    ):
        out_3d = fi_mod._ensure_dense_nhd(v_3d, use_triton_strided_copy=True)
        out_4d = fi_mod._flatten_bshd_dense(v_4d, use_triton_strided_copy=True)

    assert calls == [
        ((1, 1, 10, inner), (0, 0, 3 * inner, 1), 2 * inner),
        ((1, 2, 10, inner), (0, 10 * 3 * inner, 3 * inner, 1), 2 * inner),
    ]
    assert out_3d.is_contiguous() and torch.equal(out_3d, v_3d)
    assert out_4d.is_contiguous() and torch.equal(out_4d, v_4d.reshape(20, 4, 16))


def test_plan_lru_eviction_and_device_indptr_fallback():
    with patch.dict(sys.modules, _fake_flashinfer_modules()):
        impl = FlashInferCuteDSLImpl(
            num_heads=2, head_size=64, causal=False, softmax_scale=64**-0.5
        )
        for seq_len in range(4, 4 + fi_mod._MAX_CACHED_PLANS + 5):
            q = torch.randn(1, seq_len, 2, 64, dtype=torch.bfloat16)
            impl.forward(q, q, q, None)
        cache = fi_mod._WRAPPER_POOL._planned[(("cpu", 0), "cute-dsl")]
        assert len(cache) == fi_mod._MAX_CACHED_PLANS


@pytest.mark.parametrize(
    ("sq", "skv", "heads", "kv_heads", "head_dim", "dtype", "causal", "expected"),
    [
        (37760, 37760, 2, 2, 128, torch.bfloat16, False, False),
        (37760, 37760, 3, 3, 128, torch.bfloat16, False, False),
        (37760, 512, 56, 56, 128, torch.bfloat16, False, False),
        (512, 37760, 56, 56, 128, torch.bfloat16, False, False),
        (512, 512, 56, 56, 128, torch.bfloat16, False, False),
        (1024, 1024, 4, 4, 128, torch.bfloat16, False, True),
        (37760, 37760, 4, 4, 128, torch.bfloat16, False, True),
        (37760, 37760, 7, 7, 128, torch.bfloat16, False, True),
        (75600, 75600, 10, 10, 128, torch.bfloat16, False, True),
        (37760, 37760, 14, 14, 128, torch.bfloat16, False, True),
        (75600, 75600, 40, 40, 128, torch.bfloat16, False, True),
        (37760, 37760, 56, 56, 128, torch.bfloat16, False, True),
        (37760, 37760, 56, 56, 128, torch.float16, False, True),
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
    impl = FlashInferCuteDSLImpl(
        num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    cudnn_calls: list[tuple[int, int, int]] = []
    impl._cudnn_fallback = SimpleNamespace(
        forward=lambda q, k, v, _m: (
            cudnn_calls.append((q.shape[1], k.shape[1], q.shape[2])) or "cudnn"
        ),
        forward_varlen=lambda q, k, v, *, cu_seqlens, max_seqlen, cu_seqlens_host=None: (
            cudnn_calls.append((max_seqlen, max_seqlen, q.shape[1])) or "cudnn_varlen"
        ),
    )

    for sq, skv, h in ((37760, 37760, 2), (37760, 37760, 3), (37760, 512, 56)):
        assert impl.forward(*_fake_cuda_qkv(sq, skv, h), None) == "cudnn"
    assert cudnn_calls == [(37760, 37760, 2), (37760, 37760, 3), (37760, 512, 56)]

    for h in (2, 3):
        q3 = _fake_cuda_tensor((37888, h, 128))
        assert (
            impl.forward_varlen(
                q3,
                q3,
                q3,
                cu_seqlens=None,
                max_seqlen=37760,
                cu_seqlens_host=(0, 37760, 37888),
            )
            == "cudnn_varlen"
        )
    for h in (4, 7, 14):
        assert not impl._should_fallback_to_cudnn(
            *_fake_cuda_qkv(37760, 37760, h),
            sq=37760,
            skv=37760,
            num_heads=h,
            num_kv_heads=h,
        )


def test_dynamic_cudnn_sdpa_hybrid_routing_sm100_quality_and_arch_isolation():
    b200 = _make_dynamic_impl((10, 0))
    assert b200._is_sm100_b200 is True and b200.flashinfer_cute_dsl_impl is not None

    for cap in ((10, 3), (9, 0), (8, 0), (12, 0)):
        other = _make_dynamic_impl(cap)
        assert other._is_sm100_b200 is False and other.flashinfer_cute_dsl_impl is None
        with set_forward_context(0, None, quality="lossless"):
            assert (
                other._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, 56))
                is False
            )

    with set_forward_context(0, None, quality="lossless"):
        for h in (4, 7, 10, 14, 40, 56):
            assert b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, h))
            assert b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(75600, 75600, h))
        for h in (2, 3):
            assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, h))
            assert b200._use_cudnn_sdpa(*_fake_cuda_qkv(37760, 37760, h))
        assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 512, 56))
        assert b200._use_cudnn_sdpa(*_fake_cuda_qkv(37760, 512, 56))

    h3_lossless = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    h3_exact = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    with set_forward_context(0, None, forward_batch=h3_lossless):
        assert b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, 14))
        assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 512, 56))
    with set_forward_context(0, None, forward_batch=h3_exact):
        assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, 14))

    with set_forward_context(0, None, quality="exact"):
        assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, 56))
    assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, 56))

    with (
        patch.dict(os.environ, {"SGLANG_DIFFUSION_SM100_FLASHINFER_CUTE_DSL": "0"}),
        set_forward_context(0, None, quality="lossless"),
    ):
        assert not b200._use_flashinfer_cute_dsl(*_fake_cuda_qkv(37760, 37760, 56))
        assert b200._use_cudnn_sdpa(*_fake_cuda_qkv(37760, 37760, 56))

    routed: list[str] = []
    b200.flashinfer_cute_dsl_impl.forward = lambda q, k, v, _m: (
        routed.append(f"fi:{q.shape[1]}x{k.shape[1]}:H{q.shape[2]}") or "fi"
    )
    b200.cudnn_impl.forward = lambda q, k, v, _m: (
        routed.append(f"cudnn:{q.shape[1]}x{k.shape[1]}:H{q.shape[2]}") or "cudnn"
    )
    with set_forward_context(0, None, quality="lossless"):
        assert b200.forward(*_fake_cuda_qkv(37760, 37760, 14), None) == "fi"
        assert b200.forward(*_fake_cuda_qkv(37760, 512, 56), None) == "cudnn"
        assert b200.forward(*_fake_cuda_qkv(37760, 37760, 2), None) == "cudnn"
        assert b200.forward(*_fake_cuda_qkv(37760, 37760, 3), None) == "cudnn"
    assert routed == [
        "fi:37760x37760:H14",
        "cudnn:37760x512:H56",
        "cudnn:37760x37760:H2",
        "cudnn:37760x37760:H3",
    ]


def _patch_h3_pipeline_env(monkeypatch, transport, state=None):
    if state is not None:
        monkeypatch.setattr(ipc_a2a_multi, "IPC_A2A_MULTI", state)
    monkeypatch.setattr(h3, "get_ulysses_ctx", lambda: (4, 0))
    monkeypatch.setenv("SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "-1")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(
        h3.torch, "empty_like", lambda t: torch.empty(t.shape, dtype=t.dtype)
    )
    monkeypatch.setattr(ipc_a2a_multi, "ulysses_pipelined_attention", transport)


def test_ulysses_pipeline_56_heads_u4_consistent_routing_and_verification_isolation(
    monkeypatch,
):
    """56h / Ulysses 4 alternating exact & lossless keeps 7x2 groups on the
    sequential kernel choice and isolates verification keys by route."""
    b200 = _make_dynamic_impl()
    routed: list[tuple[str, int]] = []
    b200.flashinfer_cute_dsl_impl.forward = lambda q, k, v, _m: (
        routed.append(("fi", q.shape[2])) or torch.ones(q.shape)
    )
    b200.cudnn_impl.forward = lambda q, k, v, _m: (
        routed.append(("cudnn", q.shape[2])) or torch.zeros(q.shape)
    )
    attention = SimpleNamespace(
        _attention_backend_enum=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        _attention_impl=b200,
    )
    captured_calls: list[tuple[int, int, tuple]] = []

    def _fake_transport(q, k, v, attend, groups, **options):
        assert "min_group_heads" not in options
        chosen_groups = 7 if groups < 0 else groups
        group_heads = 56 // (4 * chosen_groups)
        captured_calls.append((chosen_groups, group_heads, options["signature"]))
        b200.forward(*_fake_cuda_qkv(37760, 37760, 14), None)
        q_grp = _FakeCuda3D((37888, group_heads, 128))
        return attend(q_grp, q_grp, q_grp)

    _patch_h3_pipeline_env(monkeypatch, _fake_transport)
    q_shard = _FakeCuda3D((9472, 56, 128))
    cu = torch.tensor([0, 37760, 37888], dtype=torch.int32)
    h3_lossless = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    h3_exact = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))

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

    assert [(g, h, s[-1]) for g, h, s in captured_calls] == [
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

    plan_key_g7 = (
        "pipeline",
        ipc_a2a_multi._PipelinePlan(1, 9472, (56, 56, 56), 128, (0, 0, 0), True, 4, 7),
        torch.bfloat16,
    )
    lossless_check = (plan_key_g7, captured_calls[0][2])
    exact_check = (plan_key_g7, captured_calls[1][2])
    assert lossless_check != exact_check
    state = ipc_a2a_multi.IpcA2AMultiState()
    state.mismatched.add(lossless_check)
    assert exact_check not in state.mismatched
    state.verified.add(exact_check)
    assert lossless_check not in state.verified

    explicit = FlashInferCuteDSLImpl(
        num_heads=56, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    assert _route_decision(explicit, 37760, 37760, 14) == "flashinfer_cute_dsl"
    assert _route_decision(explicit, 37760, 512, 14) == "cudnn"
    q2, k2, v2 = _fake_cuda_qkv(37760, 37760, 2)
    assert explicit._should_fallback_to_cudnn(
        q2, k2, v2, sq=37760, skv=37760, num_heads=2, num_kv_heads=2
    )
    with pipeline_head_group_routing(14, 14):
        assert not explicit._should_fallback_to_cudnn(
            q2, k2, v2, sq=37760, skv=37760, num_heads=2, num_kv_heads=2
        )


def test_rank_local_fallback_state_never_alters_pipeline_routing_decision():
    """Rank-local _flashinfer_failed_plans and _cudnn_failed must never change
    pipeline_routing_decision so every Ulysses rank stays on the same collective."""
    rank0, rank1 = _make_dynamic_impl(), _make_dynamic_impl()
    rank0.flashinfer_cute_dsl_impl.forward = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("unsupported tile config")
    )
    rank0.cudnn_impl.forward = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("cuDNN workspace alloc failed")
    )
    rank0.fa_impl.forward = lambda *_a, **_kw: "fa"

    with set_forward_context(0, None, quality="lossless"):
        assert rank0.forward(*_fake_cuda_qkv(75600, 75600, 14), None) == "fa"
    assert len(rank0._flashinfer_failed_plans) == 1 and rank0._cudnn_failed is True
    assert len(rank1._flashinfer_failed_plans) == 0 and rank1._cudnn_failed is False

    for quality, expected in (("lossless", "flashinfer_cute_dsl"), ("exact", "cudnn")):
        with set_forward_context(0, None, quality=quality):
            assert (
                _route_decision(rank0, 75600, 75600, 14)
                == _route_decision(rank1, 75600, 75600, 14)
                == expected
            )


def test_transient_fallback_during_first_sight_allows_verification_retry(monkeypatch):
    """Transient OOM fallback during first-sight verification returns reference
    without poisoning state.mismatched; genuine mismatches stay disabled."""
    b200 = _make_dynamic_impl()
    oom_exc_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    fi_calls = 0

    def _fi_oom_on_first_group(q, k, v, _meta):
        nonlocal fi_calls
        fi_calls += 1
        if fi_calls == 2:
            raise oom_exc_cls("CUDA out of memory. Tried to allocate 512 MiB")
        return torch.ones(q.shape)

    b200.flashinfer_cute_dsl_impl.forward = _fi_oom_on_first_group
    b200.cudnn_impl.forward = lambda q, k, v, _m: torch.zeros(q.shape)
    attention = SimpleNamespace(
        _attention_backend_enum=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        _attention_impl=b200,
    )
    state = ipc_a2a_multi.IpcA2AMultiState()

    def _fake_first_sight_transport(q, k, v, attend, groups, **options):
        check = (("pipeline", "plan-56h-u4-g7", q.dtype), options["signature"])
        if check in state.mismatched:
            return None
        q_grp = _FakeCuda3D((1088, 2, 128))
        if check in state.verified:
            return attend(q_grp, q_grp, q_grp)
        ref, merged = options["sequential"](), attend(q_grp, q_grp, q_grp)
        if torch.equal(merged[:1024, :2], ref[:, :2]):
            state.verified.add(check)
            return merged
        state.mismatched.add(check)
        return ref

    _patch_h3_pipeline_env(monkeypatch, _fake_first_sight_transport, state=state)
    q_shard = _FakeCuda3D((272, 56, 128))
    cu = torch.tensor([0, 1024, 1088], dtype=torch.int32)
    h3_lossless = SimpleNamespace(sampling_params=SimpleNamespace(quality="lossless"))
    call_h3 = lambda: h3._minimax_h3_pipelined_attention(
        attention,
        q_shard,
        q_shard,
        q_shard,
        cu_seqlens=cu,
        cu_seqlens_host=(0, 1024, 1088),
        max_seqlen=1024,
        sequential=lambda: b200.forward(*_fake_cuda_qkv(1024, 1024, 14), None)[0],
    )

    with set_forward_context(0, None, forward_batch=h3_lossless):
        out1 = call_h3()
        assert out1 is not None and torch.all(out1 == 1)
        assert not state.mismatched and not state.verified
        out2 = call_h3()
        assert out2 is not None and torch.all(out2[:1024] == 1)
        assert not state.mismatched and len(state.verified) == 1

    # Rank-agreed MAX reduction: peer transient fallback clears mismatch; genuine stays.
    dist_state = ipc_a2a_multi.IpcA2AMultiState()
    dist_state.group = object()
    check_item = ("pipeline", "plan", ("sig", "flashinfer_cute_dsl"))
    reduced_values: list[int] = []

    def _peer_fallback_reduce(tensor, op=None, group=None):
        reduced_values.append(int(tensor.item()))
        tensor.fill_(1)

    for reduce_fn, expect_cleared in (
        (_peer_fallback_reduce, True),
        (lambda _t, **_: None, False),
    ):
        dist_state.mismatched.add(check_item)
        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.distributed.all_reduce", side_effect=reduce_fn),
        ):
            assert (
                reconcile_transient_verification_mismatch(
                    dist_state, {check_item}, had_transient_fallback=False
                )
                is expect_cleared
            )
            assert (check_item not in dist_state.mismatched) is expect_cleared
    assert reduced_values == [0]


def test_masked_and_varlen_usp_pipelines_ignore_flashinfer_routing(monkeypatch):
    """Masked/varlen USPAttention callbacks skip dense FlashInfer routing while
    dense layouts apply it."""
    b200 = _make_dynamic_impl(num_heads=24)
    usp = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
        attn_impl=b200,
        causal=False,
        softmax_scale=128**-0.5,
        _pipeline_declined=set(),
    )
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
        observed.append(
            (options["signature"][3], options["signature"], attend(None, None, None))
        )
        return "ok"

    monkeypatch.setenv("SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "-1")
    monkeypatch.setattr(layer_mod, "get_ulysses_parallel_world_size", lambda: 4)
    monkeypatch.setattr(layer_mod, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(layer_mod, "get_request_skip_softmax_params", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        ipc_a2a_multi, "ulysses_pipelined_attention", _capture_transport
    )

    probe = lambda *_a: effective_routing_heads(3, 3)
    with set_forward_context(0, None, quality="lossless"):
        for layout in ("masked", "masked-tail", "replicated-prefix-masked"):
            assert (
                USPAttention._pipelined_ulysses(
                    usp, q4, q4, q4, probe, None, layout=layout
                )
                == "ok"
            )
        assert (
            USPAttention._pipelined_ulysses(
                usp, q4, q4, q4, probe, None, layout="dense", uses_dense_impl=True
            )
            == "ok"
        )

    for layout, sig, eff in observed[:3]:
        assert len(sig) == 4 and eff == (3, 3), layout
    assert (
        observed[3][0] == "dense"
        and len(observed[3][1]) == 5
        and observed[3][1][-1] == "flashinfer_cute_dsl"
        and observed[3][2] == (6, 6)
    )


def test_dynamic_cudnn_per_plan_fallback_and_transient_oom_recovery(caplog):
    """Deterministic failures cache per plan key (bounded LRU); transient OOM recovers."""
    b200 = _make_dynamic_impl()
    fi_attempts: list[int] = []
    cudnn_calls: list[int] = []

    def _fi_fail_large_only(q, k, v, _meta):
        fi_attempts.append(q.shape[1])
        if q.shape[1] == 75600:
            raise RuntimeError("unsupported tile config for seq_len=75600")
        return f"fi:{q.shape[1]}"

    b200.flashinfer_cute_dsl_impl.forward = _fi_fail_large_only
    b200.cudnn_impl.forward = lambda q, k, v, _m: (
        cudnn_calls.append(q.shape[1]) or f"cudnn:{q.shape[1]}"
    )

    q_big, q_med = _fake_cuda_qkv(75600, 75600, 14), _fake_cuda_qkv(37760, 37760, 14)
    with (
        caplog.at_level(logging.WARNING),
        set_forward_context(0, None, quality="lossless"),
    ):
        assert b200.forward(*q_big, None) == "cudnn:75600"
        assert b200.forward(*q_big, None) == "cudnn:75600"
        assert b200.forward(*q_med, None) == "fi:37760"
        assert _route_decision(b200, 75600, 75600, 14) == "flashinfer_cute_dsl"

    assert fi_attempts == [75600, 37760] and cudnn_calls == [75600, 75600]
    assert any("Sq=75600, Skv=75600" in rec.getMessage() for rec in caplog.records)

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

    b200.flashinfer_cute_dsl_impl.forward = lambda *_a: (_ for _ in ()).throw(
        RuntimeError("unsupported shape")
    )
    with set_forward_context(0, None, quality="lossless"):
        for i in range(sdpa._MAX_FAILED_FLASHINFER_PLANS + 10):
            sq = 2048 + i
            assert b200.forward(*_fake_cuda_qkv(sq, sq, 14), None) == f"cudnn:{sq}"
    assert len(b200._flashinfer_failed_plans) == sdpa._MAX_FAILED_FLASHINFER_PLANS


def test_cuda_graph_capture_keeps_cudnn_while_bcg_replay_keeps_flashinfer(monkeypatch):
    """When direct cubin capture is unavailable, graph warmup/capture falls back
    to cuDNN while BCG replay keeps FlashInfer; hybrid checks capture once per
    forward (0 in forward_into), direct checks once."""
    monkeypatch.setattr(fi_mod, "_resolve_direct_kernel", lambda *_a, **_kw: None)
    b200 = _make_dynamic_impl(num_heads=48)
    assert b200.flashinfer_cute_dsl_impl.check_cuda_graph_capture is False
    routed: list[str] = []
    b200.flashinfer_cute_dsl_impl.forward = lambda *_a: routed.append("fi") or "fi"
    b200.cudnn_impl.forward = lambda *_a: routed.append("cudnn") or "cudnn"

    q, k, v = _fake_cuda_qkv(4096, 4096, 48)
    fake_layer = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, attn_impl=b200
    )
    monkeypatch.setattr(layer_mod, "get_request_skip_softmax_params", lambda: None)

    with set_forward_context(0, None, quality="lossless"):
        assert (
            b200._use_flashinfer_cute_dsl(q, k, v)
            and b200.forward(q, k, v, None) == "fi"
        )
        with enable_breakable_cuda_graph():
            assert not b200._use_flashinfer_cute_dsl(q, k, v)
            assert b200._use_cudnn_sdpa(q, k, v)
            assert layer_mod._captures_cudnn_attention(fake_layer, q, k, v)
            assert b200.forward(q, k, v, None) == "cudnn"
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            assert not b200._use_flashinfer_cute_dsl(q, k, v)
            assert b200.forward(q, k, v, None) == "cudnn"
        with replay_token_scope():
            assert b200._use_flashinfer_cute_dsl(q, k, v)
            assert b200.forward(q, k, v, None) == "fi"
    assert routed == ["fi", "cudnn", "cudnn", "fi"]

    b200_real = _make_dynamic_impl(num_heads=4)
    capture_checks, orig_check = 0, fi_mod.is_cuda_graph_capture_active

    def _counting_check() -> bool:
        nonlocal capture_checks
        capture_checks += 1
        return orig_check()

    monkeypatch.setattr(fi_mod, "is_cuda_graph_capture_active", _counting_check)
    monkeypatch.setattr(
        fi_mod, "_flatten_bshd_dense", lambda t, **_: torch.zeros(1024, 4, 128)
    )
    monkeypatch.setattr(
        b200_real.flashinfer_cute_dsl_impl, "_run_ragged", lambda q3, *_a, **_kw: q3
    )
    q_hyb, k_hyb, v_hyb = _fake_cuda_qkv(1024, 1024, 4)
    with set_forward_context(0, None, quality="lossless"):
        assert b200_real.forward_into(q_hyb, k_hyb, v_hyb, None, None) is False
        assert capture_checks == 0
        assert b200_real.forward(q_hyb, k_hyb, v_hyb, None).shape == (1, 1024, 4, 128)
        assert capture_checks == 1

    explicit = FlashInferCuteDSLImpl(
        num_heads=48, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    assert explicit.check_cuda_graph_capture is True
    monkeypatch.setattr(explicit, "_run_ragged", lambda q3, *_a, **_kw: q3)
    capture_checks = 0
    explicit.forward(q_hyb, k_hyb, v_hyb, None)
    assert capture_checks == 1
    with enable_breakable_cuda_graph():
        assert explicit._should_fallback_to_cudnn(
            q, k, v, sq=4096, skv=4096, num_heads=48, num_kv_heads=48
        )
    assert not explicit._should_fallback_to_cudnn(
        q, k, v, sq=4096, skv=4096, num_heads=48, num_kv_heads=48
    )


def test_direct_prebuilt_cubin_bcg_capture_non_eviction_and_cold_fail_closed(
    monkeypatch,
):
    """Direct SM100 prebuilt cubin warms up during BCG, captures with pinned
    static indptr buffers that resist eager eviction, and fails closed to cuDNN
    on cold stream captures or quality='exact'."""
    fake_kernel = object()
    prefill_calls: list[dict] = []

    def _fake_prefill(
        q,
        k,
        v,
        o,
        qo_indptr,
        kv_indptr,
        *,
        max_qo_len,
        max_kv_len,
        kernel_fn,
        enable_pdl,
        **_kw,
    ):
        prefill_calls.append(
            {
                "qo_id": id(qo_indptr),
                "kv_id": id(kv_indptr),
                "max_qo_len": max_qo_len,
                "max_kv_len": max_kv_len,
                "kernel_fn": kernel_fn,
                "enable_pdl": enable_pdl,
            }
        )
        o.copy_(q)

    def _fake_resolve(device, dtype, head_dim, *, allow_load):
        if dtype not in (torch.bfloat16, torch.float16) or head_dim != 128:
            return None
        key = ("sm_100a", dtype, head_dim)
        if key in fi_mod._DIRECT_KERNEL_CACHE:
            return fi_mod._DIRECT_KERNEL_CACHE[key]
        if not allow_load:
            return None
        entry = (_fake_prefill, fake_kernel, True)
        fi_mod._DIRECT_KERNEL_CACHE[key] = entry
        return entry

    monkeypatch.setattr(fi_mod, "_resolve_direct_kernel", _fake_resolve)
    monkeypatch.setattr(layer_mod, "get_request_skip_softmax_params", lambda: None)

    b200 = _make_dynamic_impl(num_heads=24)
    q, k, v = _fake_cuda_qkv(4608, 4608, 24)
    fake_layer = SimpleNamespace(
        backend=AttentionBackendEnum.DYNAMIC_CUDNN_SDPA, attn_impl=b200
    )

    with set_forward_context(0, None, quality="lossless"):
        # Cold stream capture BEFORE warmup must fail closed to cuDNN.
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            assert not b200._use_flashinfer_cute_dsl(q, k, v)
            assert b200._use_cudnn_sdpa(q, k, v)

        # BCG warmup (not capturing) resolves the cubin and allows in-graph capture.
        with enable_breakable_cuda_graph():
            assert b200._use_flashinfer_cute_dsl(q, k, v)
            assert b200._can_capture_flashinfer_cute_dsl(q, k, v)
            assert layer_mod._captures_cudnn_attention(fake_layer, q, k, v)
            # Pin static indptr for (0, 4608) as warmup forward would.
            pinned = torch.tensor([0, 4608], dtype=torch.int32)
            fi_mod._CAPTURED_INDPTR_CACHE[(("cuda", 0), (0, 4608))] = pinned

            # Active stream capture AFTER warmup stays on direct FlashInfer cubin.
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_current_stream_capturing", return_value=True),
            ):
                assert b200._use_flashinfer_cute_dsl(q, k, v)
                assert b200._can_capture_flashinfer_cute_dsl(q, k, v)
                assert layer_mod._captures_cudnn_attention(fake_layer, q, k, v)

                # Unwarmed second resolution still fails closed during capture.
                q_cold, k_cold, v_cold = _fake_cuda_qkv(16896, 16896, 24)
                assert not b200._use_flashinfer_cute_dsl(q_cold, k_cold, v_cold)
                assert not b200._can_capture_flashinfer_cute_dsl(q_cold, k_cold, v_cold)

        # Explicit FLASHINFER_CUTE_DSL backend also captures in-graph when direct cubin is ready.
        fi_layer = SimpleNamespace(
            backend=AttentionBackendEnum.FLASHINFER_CUTE_DSL,
            attn_impl=b200.flashinfer_cute_dsl_impl,
        )
        assert layer_mod._captures_cudnn_attention(fi_layer, q, k, v)

        # Pinned indptr survives arbitrary eager shapes beyond _MAX_CACHED_PLANS.
        for s in range(1024, 1024 + 80):
            fi_mod._get_direct_indptr(
                (0, s), torch.device("cpu"), capturing=False, pin_for_graph=False
            )
        assert fi_mod._CAPTURED_INDPTR_CACHE[(("cuda", 0), (0, 4608))] is pinned

    # quality="exact" still keeps FlashInfer disabled during BCG capture.
    with set_forward_context(0, None, quality="exact"), enable_breakable_cuda_graph():
        assert not b200._use_flashinfer_cute_dsl(q, k, v)
        assert not layer_mod._captures_cudnn_attention(fake_layer, q, k, v)


def test_memory_occupation_sleep_clears_and_wake_replans_flashinfer_cache(monkeypatch):
    torch.manual_seed(3)
    with patch.dict(sys.modules, _fake_flashinfer_modules()):
        impl = FlashInferCuteDSLImpl(
            num_heads=4, head_size=64, causal=False, softmax_scale=64**-0.5
        )
        q, k, v = (torch.randn(1, 16, 4, 64, dtype=torch.bfloat16) for _ in range(3))
        out_before = impl.forward(q, k, v, None)
        cu = torch.tensor([0, 16], dtype=torch.int32)
        impl.forward_varlen(q[0], k[0], v[0], cu_seqlens=cu, max_seqlen=16)

        pool = fi_mod._WRAPPER_POOL
        assert pool._workspaces and pool._planned and pool._dynamic
        assert fi_mod._indptr_tensor.cache_info().currsize > 0
        fi_mod._CAPTURED_INDPTR_CACHE[(("cpu", 0), (0, 16))] = torch.tensor(
            [0, 16], dtype=torch.int32
        )
        fi_mod._DIRECT_KERNEL_CACHE[("sm_100a", torch.bfloat16, 128)] = None
        fi_mod._GPU_ARCH_CACHE[("cuda", 0)] = "sm_100a"
        wrappers_before = len(_FakeRaggedWrapper.instances)

        cleared_before_empty_cache: list[bool] = []
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(
            MemoryOccupationController,
            "_clear_torch_device_cache",
            staticmethod(
                lambda: cleared_before_empty_cache.append(
                    not pool._workspaces
                    and not pool._planned
                    and not pool._dynamic
                    and fi_mod._indptr_tensor.cache_info().currsize == 0
                    and not fi_mod._CAPTURED_INDPTR_CACHE
                    and not fi_mod._DIRECT_KERNEL_CACHE
                    and not fi_mod._GPU_ARCH_CACHE
                )
            ),
        )
        pipeline = SimpleNamespace(
            modules={"transformer": torch.nn.Linear(4, 4, bias=False)}
        )
        ctrl = MemoryOccupationController(pipeline, rank=0, use_fsdp_inference=False)
        sleep_res = ctrl.release_memory_occupation()
        assert sleep_res["success"] and sleep_res["sleeping"]
        assert cleared_before_empty_cache == [True]

        wake_res = ctrl.resume_memory_occupation()
        assert wake_res["success"] and not wake_res["sleeping"]
        out_after = impl.forward(q, k, v, None)
        assert torch.equal(out_after, out_before)
        assert pool._workspaces and pool._planned
        assert len(_FakeRaggedWrapper.instances) == wrappers_before + 1


def test_cute_dsl_workspace_is_zero_bytes_while_non_cute_keeps_default():
    pool = fi_mod._WrapperPool()
    ws_cute = pool._workspace(torch.device("cpu"), "cute-dsl")
    ws_other = pool._workspace(torch.device("cpu"), "fa2")
    assert ws_cute.numel() == 0
    assert ws_other.numel() == fi_mod._DEFAULT_WORKSPACE_BYTES
    assert len(pool._workspaces) == 2


def test_flashinfer_cute_dsl_forward_into_and_dynamic_varlen_trailing_padding():
    torch.manual_seed(7)
    _FakeRaggedWrapper.instances.clear()
    with patch.dict(sys.modules, _fake_flashinfer_modules()):
        impl = FlashInferCuteDSLImpl(
            num_heads=4,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            enforce_sm100_guards=False,
            check_cuda_graph_capture=False,
        )
        q, k, v = (torch.randn(1, 32, 4, 128, dtype=torch.bfloat16) for _ in range(3))
        ref = impl.forward(q, k, v, None)
        out = torch.empty_like(q)
        assert impl.forward_into(q, k, v, out, None) is True
        assert torch.equal(out, ref)
        assert _FakeRaggedWrapper.instances[-1].run_calls[-1]["has_out"] is True
        # Rejects None and non-contiguous destination buffers cleanly.
        assert impl.forward_into(q, k, v, None, None) is False
        assert impl.forward_into(q, k, v, out.transpose(1, 2), None) is False

    # DynamicCudnnSDPAImpl routes forward_into and trailing-padding forward_varlen
    # directly into FlashInfer CuTe-DSL without running attention on padding rows.
    b200 = _make_dynamic_impl(num_heads=56, head_size=128)
    b200.packed_trailing_padding = True
    into_calls: list[tuple[tuple[int, ...], bool]] = []

    def _fake_forward_into(q4, k4, v4, dst, _meta):
        into_calls.append((tuple(q4.shape), dst is not None and dst.is_contiguous()))
        dst.fill_(3.0)
        return True

    b200.flashinfer_cute_dsl_impl.forward_into = _fake_forward_into
    b200.cudnn_impl.forward = lambda *_a: (_ for _ in ()).throw(
        AssertionError("cuDNN fallback must not run on padded live segment")
    )
    b200.fa_impl.forward = lambda *_a: (_ for _ in ()).throw(
        AssertionError("FA fallback must not run on trailing padding rows")
    )

    q3 = _FakeCuda3D((1056, 56, 128))
    k3 = _FakeCuda3D((1056, 56, 128))
    v3 = _FakeCuda3D((1056, 56, 128))
    # Give _FakeCuda3D new_empty + slice indexing for CPU varlen test.
    real_out = torch.full((1056, 56, 128), 7.0, dtype=torch.bfloat16)
    q3.new_empty = lambda *shape: real_out
    cu = torch.tensor([0, 1024, 1056], dtype=torch.int32)
    with set_forward_context(0, None, quality="lossless"):
        out_varlen = b200.forward_varlen(
            q3, k3, v3, cu_seqlens=cu, max_seqlen=1024, cu_seqlens_host=(0, 1024, 1056)
        )
    assert out_varlen is real_out
    assert into_calls == [((1, 1024, 56, 128), True)]
    assert torch.all(out_varlen[:1024] == 3.0)
    assert torch.all(out_varlen[1024:] == 0.0)

    # Probe with out=None must still delegate to fa_impl (e.g. FA4 Ulysses into=True)
    # when neither FlashInfer CuTe-DSL nor cuDNN is selected, while returning False
    # when CuTe-DSL is selected (since CuTe-DSL requires a contiguous destination).
    fa_probes: list[bool] = []
    q4_probe = _fake_cuda_qkv(1024, 1024, 56)
    b200_fa = _make_dynamic_impl(num_heads=56, head_size=128)
    b200_fa._use_flashinfer_cute_dsl = lambda *_a: False
    b200_fa._use_cudnn_sdpa = lambda *_a: False
    b200_fa.fa_impl.forward_into = lambda _q, _k, _v, out, _m: (
        fa_probes.append(out is None) or True
    )
    assert b200_fa.forward_into(*q4_probe, None, None) is True
    assert fa_probes == [True]

    b200_fi = _make_dynamic_impl(num_heads=56, head_size=128)
    b200_fi.fa_impl.forward_into = lambda *_a: (_ for _ in ()).throw(
        AssertionError("fa_impl.forward_into must not run on CuTe-DSL probe")
    )
    with set_forward_context(0, None, quality="lossless"):
        assert b200_fi.forward_into(*q4_probe, None, None) is False


def test_minimax_h3_1gpu_fused_qknorm_rope_qkv_fast_path_and_fallback(monkeypatch):
    """MiniMaxH3Attention._attend uses single-launch out-of-place QKNorm+RoPE+V
    and forward_into on 1-GPU strided QKV when CuTe-DSL is active, and falls back
    cleanly when the backend does not prefer dense QKV."""
    attn = object.__new__(h3.MiniMaxH3Attention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = 4
    attn.head_dim = 128
    attn.prefix = "blocks.0.attn"
    attn.bcg_breakpoint = False
    attn._use_fused_qknorm_rope = True
    attn.to_gate_compress = None
    attn.q_norm = torch.nn.RMSNorm(128, eps=1e-5, dtype=torch.bfloat16)
    attn.k_norm = torch.nn.RMSNorm(128, eps=1e-5, dtype=torch.bfloat16)

    oop_qkv_calls: list[tuple[int, bool, bool, bool]] = []
    inplace_calls: list[int] = []
    into_calls: list[tuple[int, bool]] = []

    def _fake_oop_qkv(q, k, v, qo, ko, vo, *args, **kwargs):
        oop_qkv_calls.append(
            (q.shape[0], qo.is_contiguous(), ko.is_contiguous(), vo.is_contiguous())
        )
        qo.copy_(q)
        ko.copy_(k)
        vo.copy_(v)

    def _fake_inplace(q, k, *args, **kwargs):
        inplace_calls.append(q.shape[0])

    class _FakeDenseBackend:
        packed_trailing_padding = True

        def __init__(self, prefer: bool):
            self._prefer = prefer

        def prefers_dense_qkv(self, q, k, v):
            return self._prefer

        def forward_into(self, q, k, v, dst, _meta):
            into_calls.append((q.shape[1], dst.is_contiguous()))
            dst.copy_(q)
            return True

        def forward_varlen(self, q, k, v, **_kw):
            return q.contiguous()

    monkeypatch.setattr(h3, "fused_qknorm_rope_out_of_place_qkv", _fake_oop_qkv)
    monkeypatch.setattr(h3, "fused_inplace_qknorm_rope", _fake_inplace)

    total, used = 1056, 1024
    x = torch.randn(total, 512, dtype=torch.bfloat16)
    qkv = torch.randn(total, 3 * 4 * 128, dtype=torch.bfloat16)
    q, k, v = (t.view(total, 4, 128) for t in qkv.split(4 * 128, dim=-1))
    cos_sin = torch.randn(total, 96, dtype=torch.bfloat16)
    pos = torch.arange(total, dtype=torch.long)
    cu = torch.tensor([0, used, total], dtype=torch.int32)

    # Fast path active on strided QKV with trailing padding.
    attn._attention_impl = _FakeDenseBackend(prefer=True)
    attn._attention_backend_enum = AttentionBackendEnum.DYNAMIC_CUDNN_SDPA
    out = attn._attend(
        x,
        q,
        k,
        v,
        rope_cache=(cos_sin, pos),
        cu_seqlens=cu,
        cu_seqlens_host=(0, used, total),
        max_seqlen=used,
        subblock_sparse_query_block_mask=None,
        ulysses_active=False,
        ring_active=False,
    )
    assert out.shape == (total, 512)
    assert oop_qkv_calls == [(used, True, True, True)]
    assert into_calls == [(used, True)]
    assert inplace_calls == []
    assert torch.all(out[used:] == 0)

    # Fallback when backend declines dense QKV (e.g., quality="exact" or cuDNN).
    attn._attention_impl = _FakeDenseBackend(prefer=False)
    out_fb = attn._attend(
        x,
        q,
        k,
        v,
        rope_cache=(cos_sin, pos),
        cu_seqlens=cu,
        cu_seqlens_host=(0, used, total),
        max_seqlen=used,
        subblock_sparse_query_block_mask=None,
        ulysses_active=False,
        ring_active=False,
    )
    assert out_fb.shape == (total, 512)
    assert inplace_calls == [total]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "tokens,hq,hk,head_dim,rope_dim,dtype,pos_dtype",
    [
        (2048, 56, 56, 128, 96, torch.bfloat16, torch.int64),
        (17, 7, 7, 128, 96, torch.bfloat16, torch.int32),
        (256, 32, 8, 128, 96, torch.float16, torch.int64),
        (512, 16, 16, 64, 48, torch.bfloat16, torch.int64),
    ],
)
def test_fused_qknorm_rope_out_of_place_qkv_bit_exact_cuda(
    tokens, hq, hk, head_dim, rope_dim, dtype, pos_dtype
):
    from sglang.kernels.ops.diffusion import (
        fused_inplace_qknorm_rope,
        fused_qknorm_rope_out_of_place_qkv,
    )

    device = torch.device("cuda")
    torch.manual_seed(13)
    qkv = torch.randn(tokens, (hq + 2 * hk) * head_dim, device=device, dtype=dtype)
    q, k, v = qkv.split([hq * head_dim, hk * head_dim, hk * head_dim], dim=-1)
    q, k, v = (
        q.view(tokens, hq, head_dim),
        k.view(tokens, hk, head_dim),
        v.view(tokens, hk, head_dim),
    )
    qw = torch.randn(head_dim, device=device, dtype=dtype)
    kw = torch.randn(head_dim, device=device, dtype=dtype)
    cache = torch.randn(tokens, rope_dim, device=device, dtype=dtype)
    pos = torch.arange(tokens, device=device, dtype=pos_dtype)

    q_ref, k_ref = q.clone(), k.clone()
    fused_inplace_qknorm_rope(
        q_ref,
        k_ref,
        qw,
        kw,
        cache,
        pos,
        is_neox=True,
        eps=1e-5,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    v_ref = v.contiguous()

    qo = torch.empty(tokens, hq, head_dim, device=device, dtype=dtype)
    ko = torch.empty(tokens, hk, head_dim, device=device, dtype=dtype)
    vo = torch.empty(tokens, hk, head_dim, device=device, dtype=dtype)
    fused_qknorm_rope_out_of_place_qkv(
        q,
        k,
        v,
        qo,
        ko,
        vo,
        qw,
        kw,
        cache,
        pos,
        is_neox=True,
        eps=1e-5,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    assert torch.equal(qo, q_ref)
    assert torch.equal(ko, k_ref)
    assert torch.equal(vo, v_ref)


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (10, 0)
    ),
    reason="SM100 (B200) CUDA required",
)
def test_sm100_direct_cubin_cuda_graph_capture_mutated_replay_and_cold_fail_closed():
    """Live SM100 test: direct prebuilt cubin captures inside CUDA graphs across
    multiple resolutions (contiguous + strided-V), replays bit-identically with
    mutated inputs after intervening eager shapes, and fails closed when cold."""
    device = torch.device("cuda")
    clear_flashinfer_cute_dsl_cache()
    dyn = DynamicCudnnSDPAImpl(
        num_heads=24, head_size=128, causal=False, softmax_scale=128**-0.5
    )

    with set_forward_context(0, None, quality="lossless"):
        # Cold capture without prior warmup fails closed to cuDNN without crashing.
        q_cold = torch.randn(1, 1024, 24, 128, dtype=torch.bfloat16, device=device)
        k_cold = torch.randn(1, 1024, 24, 128, dtype=torch.bfloat16, device=device)
        v_cold = torch.randn(1, 1024, 24, 128, dtype=torch.bfloat16, device=device)
        _ = dyn.cudnn_impl.forward(q_cold, k_cold, v_cold, None)
        torch.cuda.synchronize()
        g_cold = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cold):
            assert not dyn._use_flashinfer_cute_dsl(q_cold, k_cold, v_cold)
            o_cold = dyn.forward(q_cold, k_cold, v_cold, None)
        g_cold.replay()
        torch.cuda.synchronize()
        assert o_cold.shape == q_cold.shape

        # Warmed BCG capture with strided-V (FLUX.2 single-stream layout).
        buf1 = torch.randn(1, 2048, 3 * 24 * 128, dtype=torch.bfloat16, device=device)
        q1 = torch.randn(1, 2048, 24, 128, dtype=torch.bfloat16, device=device)
        k1 = torch.randn(1, 2048, 24, 128, dtype=torch.bfloat16, device=device)
        v1 = buf1[..., 2 * 24 * 128 :].unflatten(-1, (24, 128))
        assert not v1.is_contiguous()
        with enable_breakable_cuda_graph():
            assert dyn._use_flashinfer_cute_dsl(q1, k1, v1)
            _ = dyn.forward(q1, k1, v1, None)
        torch.cuda.synchronize()
        g1 = torch.cuda.CUDAGraph()
        with enable_breakable_cuda_graph(), torch.cuda.graph(g1):
            assert dyn._use_flashinfer_cute_dsl(q1, k1, v1)
            o1_cg = dyn.forward(q1, k1, v1, None)
        torch.cuda.synchronize()

        # Run intervening eager shapes > _MAX_CACHED_PLANS and capture a second graph.
        for s_other in range(1024, 1024 + 24 * 16, 16):
            qt = torch.randn(1, s_other, 24, 128, dtype=torch.bfloat16, device=device)
            _ = dyn.forward(qt, qt, qt, None)
        q2 = torch.randn(1, 4608, 24, 128, dtype=torch.bfloat16, device=device)
        with enable_breakable_cuda_graph():
            _ = dyn.forward(q2, q2, q2, None)
        torch.cuda.synchronize()
        g2 = torch.cuda.CUDAGraph()
        with enable_breakable_cuda_graph(), torch.cuda.graph(g2):
            assert dyn._use_flashinfer_cute_dsl(q2, q2, q2)
            o2_cg = dyn.forward(q2, q2, q2, None)
        torch.cuda.synchronize()

        # Mutate inputs in-place and verify bit-exact parity vs eager direct cubin.
        q1.normal_()
        k1.normal_()
        buf1.normal_()
        g1.replay()
        torch.cuda.synchronize()
        o1_eager = dyn.forward(q1, k1, v1, None)
        assert torch.equal(o1_cg, o1_eager)

        q2.normal_()
        g2.replay()
        torch.cuda.synchronize()
        o2_eager = dyn.forward(q2, q2, q2, None)
        assert torch.equal(o2_cg, o2_eager)
