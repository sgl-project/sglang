"""CPU unit tests for SM120 direct-paged / flat BF16 QSA sparse prefill dispatch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sglang.kernels as K  # noqa: E402
import sglang.kernels.arch as arch_module  # noqa: E402
from sglang.kernels.arch._cuda import CudaArch  # noqa: E402
from sglang.kernels.arch._hip import HipArch  # noqa: E402
from sglang.kernels.arch.base import DeviceArch  # noqa: E402
from sglang.kernels.ops.attention import sm120_qsa_bf16_prefill as sm120_qsa_mod  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_mod  # noqa: E402
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (  # noqa: E402
    QwenSparseAttnBackend,
)
from sglang.srt.utils import device as device_utils  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed torch.Tensor subclass reporting is_cuda=True for GPU-free tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True

    def __getitem__(self, item):
        res = super().__getitem__(item)
        if isinstance(res, torch.Tensor) and not isinstance(res, _FakeCudaTensor):
            return _FakeCudaTensor(res)
        return res


def _fake_cuda(t: torch.Tensor) -> _FakeCudaTensor:
    return _FakeCudaTensor(t)


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


def _hip_arch(gcn_arch: str) -> HipArch:
    arch = HipArch()
    arch.props = SimpleNamespace(gcnArchName=gcn_arch)
    return arch


class _SpyKVEntry:
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        self._k = k
        self._v = v

    def key(self) -> torch.Tensor:
        return self._k

    def value(self) -> torch.Tensor:
        return self._v


class _SpyLayerRouter:
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        self._entry = _SpyKVEntry(k, v)
        self.read_calls = 0

    def read(self, layer_id: int) -> _SpyKVEntry:
        self.read_calls += 1
        return self._entry

    def layer(self, layer_id: int):
        return SimpleNamespace(store=lambda *args, **kwargs: None)


class _SpyKVPool:
    def __init__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_quantized_kv_cache: bool = False,
        use_hnd: bool = False,
        kv_cache_layout: str = "nhd",
        dtype: torch.dtype = torch.bfloat16,
        store_dtype: torch.dtype = torch.bfloat16,
    ):
        self.layer_router = _SpyLayerRouter(k, v)
        self.is_quantized_kv_cache = is_quantized_kv_cache
        self.use_hnd = use_hnd
        self.kv_cache_layout = kv_cache_layout
        self.dtype = dtype
        self.store_dtype = store_dtype


def _make_backend(
    *,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    req_to_token: torch.Tensor | None = None,
    kv_shard_slot_table: torch.Tensor | None = None,
    use_kv_shard_pool: bool = False,
    pool_kwargs: dict | None = None,
):
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.qsa_profile = None
    backend.forward_metadata = None
    backend._fused_kv_pool_eligible = False
    backend._kv_shard_pool = object() if use_kv_shard_pool else None
    if k_cache is not None and v_cache is not None:
        backend.token_to_kv_pool = _SpyKVPool(k_cache, v_cache, **(pool_kwargs or {}))
    else:
        backend.token_to_kv_pool = None
    backend.req_to_token_pool = (
        SimpleNamespace(req_to_token=req_to_token) if req_to_token is not None else None
    )
    backend._is_speculative_paged_mode = lambda mode: False
    backend._resolve_metadata = lambda fb: SimpleNamespace(
        kv_shard_slot_table=kv_shard_slot_table
    )
    return backend


def _make_inputs(
    *,
    extend_lens=(16, 8),
    seq_lens=(16, 8),
    hq=16,
    hkv=2,
    head_dim=256,
    topk=32,
    q_dtype=torch.bfloat16,
    kv_dtype=torch.bfloat16,
    topk_dtype=torch.int32,
    req_idx_dtype=torch.int32,
    padded_q_rows=0,
    include_seq_lens_tensor=True,
    strided_v=False,
    kv_2d=False,
    kv_none=False,
):
    total_q = sum(extend_lens)
    out_rows = total_q + padded_q_rows
    q = _fake_cuda(torch.zeros((out_rows, hq, head_dim), dtype=q_dtype))
    if kv_none:
        k, v = None, None
    elif kv_2d:
        k = _fake_cuda(torch.zeros((out_rows, hkv * head_dim), dtype=kv_dtype))
        v = _fake_cuda(torch.zeros((out_rows, hkv * head_dim), dtype=kv_dtype))
    elif strided_v:
        # Mirrors Qwen4-Exp / Qwen3.5 qkv.split layout: V has non-contiguous stride(0)
        # that is still a multiple of head_dim (16B aligned).
        qkv = torch.zeros((out_rows, hq + 2 * hkv, head_dim), dtype=kv_dtype)
        k = _fake_cuda(qkv[:, hq : hq + hkv, :])
        v = _fake_cuda(qkv[:, hq + hkv :, :])
    else:
        k = _fake_cuda(torch.zeros((out_rows, hkv, head_dim), dtype=kv_dtype))
        v = _fake_cuda(torch.zeros((out_rows, hkv, head_dim), dtype=kv_dtype))

    topk_indices = _fake_cuda(torch.zeros((total_q, topk), dtype=topk_dtype))
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=hq,
        head_dim=head_dim,
        scaling=head_dim**-0.5,
    )
    batch_fields = dict(
        forward_mode=SimpleNamespace(),
        extend_seq_lens_cpu=list(extend_lens),
        seq_lens_cpu=list(seq_lens),
        extend_seq_lens=_fake_cuda(torch.tensor(extend_lens, dtype=torch.int32)),
        out_cache_loc=_fake_cuda(torch.arange(out_rows, dtype=torch.int32)),
        req_pool_indices=_fake_cuda(
            torch.arange(len(extend_lens) + 2, dtype=req_idx_dtype)
        ),
    )
    if include_seq_lens_tensor:
        batch_fields["seq_lens"] = _fake_cuda(
            torch.tensor(list(seq_lens) + [999], dtype=torch.int32)
        )
    fb = SimpleNamespace(**batch_fields)
    return q, k, v, layer, fb, topk_indices


class TestQsaSm120Bf16PrefillDispatch(CustomTestCase):
    def test_kernel_spec_registration_and_arch_gates(self):
        spec = K.select_kernel("attention.sm120_qsa_bf16_prefill")
        self.assertEqual(spec.backend, K.KernelBackend.JIT)
        self.assertEqual(
            spec.target,
            "sglang.kernels.ops.attention.sm120_qsa_bf16_prefill:sm120_qsa_bf16_prefill",
        )
        # SM121 satisfies KernelSpec (_SM12X) for direct callers, while SM90/SM100/SM130/HIP/CPU fail.
        for plat, ok in [
            (
                K.PlatformInfo(
                    device_type="cuda", cuda_arch_major=12, cuda_arch_minor=0
                ),
                True,
            ),
            (
                K.PlatformInfo(
                    device_type="cuda", cuda_arch_major=12, cuda_arch_minor=1
                ),
                True,
            ),
            (
                K.PlatformInfo(
                    device_type="cuda", cuda_arch_major=10, cuda_arch_minor=0
                ),
                False,
            ),
            (
                K.PlatformInfo(
                    device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0
                ),
                False,
            ),
            (
                K.PlatformInfo(
                    device_type="cuda", cuda_arch_major=13, cuda_arch_minor=0
                ),
                False,
            ),
            (K.PlatformInfo(device_type="hip"), False),
            (K.PlatformInfo(device_type="cpu"), False),
        ]:
            self.assertIs(K.capabilities_satisfied(spec.capabilities, plat), ok)

        # _require_sm12x matches family 12 only via current_arch().is_sm(12).
        for arch, ok in [
            (_cuda_arch(12, 0), True),
            (_cuda_arch(12, 1), True),
            (_cuda_arch(10, 0), False),
            (_cuda_arch(9, 0), False),
            (_cuda_arch(13, 0), False),
            (_hip_arch("gfx950"), False),
            (DeviceArch(), False),
        ]:
            with mock.patch.object(arch_module, "_DEVICE_ARCH", arch):
                if ok:
                    sm120_qsa_mod._require_sm12x()
                else:
                    with self.assertRaises(RuntimeError):
                        sm120_qsa_mod._require_sm12x()

    def test_is_sm120_auto_dispatch_gate_exact_12_0_only(self):
        """Auto-dispatch requires exact SM120 (12, 0); SM121 / SM100 / SM90 / CPU fall back."""
        for cap, expected in [
            ((12, 0), True),
            ((12, 1), False),
            ((10, 0), False),
            ((9, 0), False),
        ]:
            q, k, v, layer, fb, topk = _make_inputs()
            backend = _make_backend()
            called = []

            def _fake_kernel(q_, k_, v_, *args, **kwargs):
                called.append((q_.shape, k_.shape, kwargs))
                return torch.zeros_like(q_)

            device_utils.is_sm120.cache_clear()
            try:
                with (
                    mock.patch.object(device_utils, "is_cuda", return_value=True),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=cap
                    ),
                    mock.patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    mock.patch.object(
                        qsa_backend_mod,
                        "is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch.object(
                        qsa_backend_mod,
                        "sm120_qsa_bf16_prefill",
                        side_effect=_fake_kernel,
                    ),
                ):
                    out, cached_kv = backend._try_sm120_qsa_bf16_prefill(
                        q, k, v, layer, fb, topk, layout=None
                    )
                    self.assertIsNone(cached_kv)
                    if expected:
                        self.assertIsNotNone(out)
                        self.assertEqual(len(called), 1)
                    else:
                        self.assertIsNone(out)
                        self.assertEqual(len(called), 0)
            finally:
                device_utils.is_sm120.cache_clear()

    def test_fresh_dispatch_zero_copy_strided_v_and_dp_padding(self):
        """Strided V from qkv.split dispatches without contiguous copy, and DP padding is restored."""
        q, k, v, layer, fb, topk = _make_inputs(
            extend_lens=(16, 8),
            seq_lens=(16, 8),
            padded_q_rows=4,
            strided_v=True,
            include_seq_lens_tensor=False,
        )
        self.assertFalse(v.is_contiguous())
        backend = _make_backend()
        captured = {}

        def _fake_kernel(q_, k_, v_, topk_, cu_q_, kv_lens_, scale_, **kwargs):
            captured["k_ptr"] = k_.data_ptr()
            captured["v_ptr"] = v_.data_ptr()
            captured["v_contig"] = v_.is_contiguous()
            captured["q_shape"] = tuple(q_.shape)
            captured["cu_q"] = cu_q_.tolist()
            captured["cu_q_dtype"] = cu_q_.dtype
            captured["kv_lens"] = kv_lens_.tolist()
            captured["kv_lens_dtype"] = kv_lens_.dtype
            captured["kwargs"] = kwargs
            return torch.ones(q_.shape, dtype=torch.bfloat16)

        with (
            mock.patch.object(qsa_backend_mod, "is_sm120", return_value=True),
            mock.patch.object(qsa_backend_mod, "_is_npu", False),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "sm120_qsa_bf16_prefill", side_effect=_fake_kernel
            ),
            mock.patch.object(
                qsa_backend_mod, "sparse_gqa_fwd_interface_triton"
            ) as triton_spy,
        ):
            out = backend.forward_extend(
                q, k, v, layer, fb, save_kv_cache=False, topk_indices=topk
            )
        triton_spy.assert_not_called()
        self.assertEqual(out.shape, (28, 16 * 256))
        self.assertTrue((out[:24] == 1).all())
        self.assertTrue((out[24:] == 0).all())
        self.assertEqual(captured["v_ptr"], v.data_ptr())
        self.assertFalse(captured["v_contig"])
        self.assertEqual(captured["cu_q"], [0, 16, 24])
        self.assertEqual(captured["cu_q_dtype"], torch.int32)
        self.assertEqual(captured["kv_lens"], [16, 8])
        self.assertEqual(captured["kv_lens_dtype"], torch.int32)
        self.assertIsNotNone(captured["kwargs"]["cu_seqlens_k"])
        self.assertEqual(captured["kwargs"]["max_kv_len"], 16)

    def test_prefix_paged_dispatch_skips_triton_and_reads_pool_once(self):
        """Chunked/prefix BF16 prefill reads KV pool directly, skipping Triton paged/pack paths."""
        k_cache = _fake_cuda(torch.zeros((512, 2, 256), dtype=torch.bfloat16))
        v_cache = _fake_cuda(torch.zeros((512, 2, 256), dtype=torch.bfloat16))
        req_to_token = _fake_cuda(torch.zeros((8, 128), dtype=torch.int32))
        q, k, v, layer, fb, topk = _make_inputs(
            extend_lens=(16, 8), seq_lens=(64, 40), req_idx_dtype=torch.int64
        )
        backend = _make_backend(
            k_cache=k_cache, v_cache=v_cache, req_to_token=req_to_token
        )
        captured = {}

        def _fake_kernel(q_, k_, v_, topk_, cu_q_, kv_lens_, scale_, **kwargs):
            captured["k_cache_ptr"] = k_.data_ptr()
            captured["req_indices"] = kwargs["req_indices"].tolist()
            captured["req_idx_dtype"] = kwargs["req_indices"].dtype
            captured["max_kv_len"] = kwargs["max_kv_len"]
            return torch.zeros(q_.shape, dtype=torch.bfloat16)

        with (
            mock.patch.object(qsa_backend_mod, "is_sm120", return_value=True),
            mock.patch.object(qsa_backend_mod, "_is_npu", False),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "sm120_qsa_bf16_prefill", side_effect=_fake_kernel
            ),
            mock.patch.object(
                qsa_backend_mod, "sparse_gqa_paged_prefill_triton"
            ) as paged_triton_spy,
            mock.patch.object(qsa_backend_mod, "pack_qsa_prefill_kv") as pack_spy,
            mock.patch.object(
                qsa_backend_mod, "sparse_gqa_fwd_interface_triton_ck"
            ) as ck_spy,
        ):
            backend.forward_extend(
                q, k, v, layer, fb, save_kv_cache=True, topk_indices=topk
            )
        paged_triton_spy.assert_not_called()
        pack_spy.assert_not_called()
        ck_spy.assert_not_called()
        self.assertEqual(backend.token_to_kv_pool.layer_router.read_calls, 1)
        self.assertEqual(captured["k_cache_ptr"], k_cache.data_ptr())
        self.assertEqual(captured["req_indices"], [0, 1])
        self.assertEqual(captured["req_idx_dtype"], torch.int64)
        self.assertEqual(captured["max_kv_len"], 64)

    def test_kv_shard_pool_routes_shard_slot_table_and_arange(self):
        k_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.bfloat16))
        v_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.bfloat16))
        shard_table = _fake_cuda(torch.zeros((2, 64), dtype=torch.int32))
        q, k, v, layer, fb, topk = _make_inputs(extend_lens=(10, 6), seq_lens=(32, 24))
        backend = _make_backend(
            k_cache=k_cache,
            v_cache=v_cache,
            kv_shard_slot_table=shard_table,
            use_kv_shard_pool=True,
        )
        captured = {}

        def _fake_kernel(q_, k_, v_, topk_, cu_q_, kv_lens_, scale_, **kwargs):
            captured["req_to_token"] = kwargs["req_to_token"]
            captured["req_indices"] = kwargs["req_indices"].tolist()
            return torch.zeros(q_.shape, dtype=torch.bfloat16)

        with (
            mock.patch.object(qsa_backend_mod, "is_sm120", return_value=True),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "sm120_qsa_bf16_prefill", side_effect=_fake_kernel
            ),
        ):
            out, cached_kv = backend._try_sm120_qsa_bf16_prefill(
                q, k, v, layer, fb, topk, layout=None
            )
        self.assertIsNotNone(out)
        self.assertIsNone(cached_kv)
        self.assertIs(captured["req_to_token"], shard_table)
        self.assertEqual(captured["req_indices"], [0, 1])

    def test_zero_alloc_and_zero_pool_read_on_all_fallback_guards(self):
        """Every early rejection must perform 0 allocations, 0 pool reads, and reach its guard."""
        # Positive control: verify the exact base fixture passes all guards and invokes the kernel.
        for ctrl_name, ctrl_seq_lens in [
            ("fresh_positive", (16, 8)),
            ("prefix_positive", (64, 40)),
        ]:
            with self.subTest(case=ctrl_name):
                q, k, v, layer, fb, topk = _make_inputs(seq_lens=ctrl_seq_lens)
                k_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.bfloat16))
                v_cache = _fake_cuda(torch.zeros_like(k_cache))
                req_to_token = _fake_cuda(torch.zeros((8, 128), dtype=torch.int32))
                backend = _make_backend(
                    k_cache=k_cache, v_cache=v_cache, req_to_token=req_to_token
                )
                with (
                    envs.SGLANG_ENABLE_SM120_QSA_BF16_PREFILL.override(True),
                    mock.patch.object(
                        torch.compiler, "is_compiling", return_value=False
                    ),
                    mock.patch.object(qsa_backend_mod, "is_sm120", return_value=True),
                    mock.patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    mock.patch.object(
                        qsa_backend_mod,
                        "is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch.object(
                        qsa_backend_mod,
                        "sm120_qsa_bf16_prefill",
                        return_value=torch.zeros_like(q),
                    ) as spy_ctrl,
                ):
                    out_ctrl, _ = backend._try_sm120_qsa_bf16_prefill(
                        q, k, v, layer, fb, topk, layout=None, save_kv_cache=True
                    )
                self.assertIsNotNone(out_ctrl)
                spy_ctrl.assert_called_once()

        # Each tuple: (name, inp_kw, cfg, expected_spy_reached) to prevent silent short-circuiting.
        cases = [
            ("is_compiling", {}, dict(compiling=True), "is_compiling"),
            ("env_disabled", {}, dict(env_enabled=False), "is_compiling"),
            ("non_sm120", {}, dict(sm120=False), "is_sm120"),
            ("layout_not_none", {}, dict(layout=object()), "is_sm120"),
            ("batch_invariant", {}, dict(batch_inv=True), "batch_invariant"),
            ("stream_capturing", {}, dict(capturing=True), "stream_capturing"),
            ("fp16_q", dict(q_dtype=torch.float16), {}, "stream_capturing"),
            ("head_dim_128", dict(head_dim=128), {}, "stream_capturing"),
            ("unsupported_group_size_6", dict(hq=12, hkv=2), {}, "can_use"),
            ("kv_2d_direct_caller", dict(kv_2d=True), {}, "stream_capturing"),
            ("kv_none", dict(kv_none=True), {}, "stream_capturing"),
            (
                "quantized_pool",
                dict(seq_lens=(64, 40)),
                dict(pool_kwargs=dict(is_quantized_kv_cache=True)),
                "stream_capturing",
            ),
            (
                "hnd_pool",
                dict(seq_lens=(64, 40)),
                dict(pool_kwargs=dict(use_hnd=True)),
                "stream_capturing",
            ),
            (
                "fp8_pool_attr",
                dict(seq_lens=(64, 40)),
                dict(pool_kwargs=dict(dtype=torch.float8_e4m3fn)),
                "stream_capturing",
            ),
            (
                "missing_shard_table",
                dict(seq_lens=(64, 40)),
                dict(use_kv_shard_pool=True, kv_shard_slot_table=None),
                "resolve_metadata",
            ),
            (
                "save_kv_cache_false_prefix",
                dict(seq_lens=(64, 40)),
                dict(save_kv_cache=False),
                "stream_capturing",
            ),
            (
                "cross_device_k_mismatch",
                {},
                dict(k_meta_device=True),
                "can_use",
            ),
        ]
        for name, inp_kw, cfg, expected_spy in cases:
            with self.subTest(case=name):
                q, k, v, layer, fb, topk = _make_inputs(**inp_kw)
                if cfg.get("k_meta_device", False):
                    k = _fake_cuda(torch.empty(k.shape, dtype=k.dtype, device="meta"))
                k_cache = _fake_cuda(
                    torch.zeros(
                        (256, inp_kw.get("hkv", 2), inp_kw.get("head_dim", 256)),
                        dtype=torch.bfloat16,
                    )
                )
                v_cache = _fake_cuda(torch.zeros_like(k_cache))
                req_to_token = _fake_cuda(torch.zeros((8, 128), dtype=torch.int32))
                backend = _make_backend(
                    k_cache=k_cache,
                    v_cache=v_cache,
                    req_to_token=req_to_token,
                    use_kv_shard_pool=cfg.get("use_kv_shard_pool", False),
                    kv_shard_slot_table=cfg.get("kv_shard_slot_table", None),
                    pool_kwargs=cfg.get("pool_kwargs", None),
                )
                resolve_calls = 0
                orig_resolve = backend._resolve_metadata

                def _spy_resolve(batch):
                    nonlocal resolve_calls
                    resolve_calls += 1
                    return orig_resolve(batch)

                backend._resolve_metadata = _spy_resolve
                with (
                    envs.SGLANG_ENABLE_SM120_QSA_BF16_PREFILL.override(
                        cfg.get("env_enabled", True)
                    ),
                    mock.patch.object(
                        torch.compiler,
                        "is_compiling",
                        return_value=cfg.get("compiling", False),
                    ) as spy_compiling,
                    mock.patch.object(
                        qsa_backend_mod, "is_sm120", return_value=cfg.get("sm120", True)
                    ) as spy_sm120,
                    mock.patch.object(
                        torch.cuda,
                        "is_current_stream_capturing",
                        return_value=cfg.get("capturing", False),
                    ) as spy_capturing,
                    mock.patch.object(
                        qsa_backend_mod,
                        "is_batch_invariant_mode_enabled",
                        return_value=cfg.get("batch_inv", False),
                    ) as spy_batch_inv,
                    mock.patch.object(
                        qsa_backend_mod,
                        "can_use_sm120_qsa_bf16_prefill",
                        wraps=qsa_backend_mod.can_use_sm120_qsa_bf16_prefill,
                    ) as spy_can_use,
                    mock.patch.object(torch, "empty", wraps=torch.empty) as spy_empty,
                    mock.patch.object(torch, "zeros", wraps=torch.zeros) as spy_zeros,
                    mock.patch.object(
                        torch, "arange", wraps=torch.arange
                    ) as spy_arange,
                    mock.patch.object(
                        torch, "tensor", wraps=torch.tensor
                    ) as spy_tensor,
                    mock.patch.object(F, "pad", wraps=F.pad) as spy_pad,
                    mock.patch.object(
                        qsa_backend_mod, "sm120_qsa_bf16_prefill"
                    ) as spy_kernel,
                ):
                    out, cached_kv = backend._try_sm120_qsa_bf16_prefill(
                        q,
                        k,
                        v,
                        layer,
                        fb,
                        topk,
                        layout=cfg.get("layout", None),
                        save_kv_cache=cfg.get("save_kv_cache", True),
                    )
                self.assertIsNone(out)
                self.assertIsNone(cached_kv)
                spy_kernel.assert_not_called()
                spy_counts = {
                    "is_compiling": spy_compiling.call_count,
                    "is_sm120": spy_sm120.call_count,
                    "batch_invariant": spy_batch_inv.call_count,
                    "stream_capturing": spy_capturing.call_count,
                    "can_use": spy_can_use.call_count,
                    "resolve_metadata": resolve_calls,
                }
                self.assertGreaterEqual(
                    spy_counts[expected_spy],
                    1,
                    f"Fallback case {name!r} short-circuited before {expected_spy!r}: {spy_counts}",
                )
                self.assertEqual(spy_empty.call_count, 0)
                self.assertEqual(spy_zeros.call_count, 0)
                self.assertEqual(spy_arange.call_count, 0)
                self.assertEqual(spy_tensor.call_count, 0)
                self.assertEqual(spy_pad.call_count, 0)
                self.assertEqual(backend.token_to_kv_pool.layer_router.read_calls, 0)

    def test_mock_pool_returning_fp8_reuses_single_read_on_fallback(self):
        """If pool metadata lacks dtype but read() returns FP8, fallback reuses it (1 read total)."""
        k_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.float8_e4m3fn))
        v_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.float8_e4m3fn))
        req_to_token = _fake_cuda(torch.zeros((8, 128), dtype=torch.int32))
        q, k, v, layer, fb, topk = _make_inputs(extend_lens=(8,), seq_lens=(32,))
        backend = _make_backend(
            k_cache=k_cache,
            v_cache=v_cache,
            req_to_token=req_to_token,
            pool_kwargs=dict(dtype=torch.bfloat16, store_dtype=torch.bfloat16),
        )
        with (
            mock.patch.object(qsa_backend_mod, "is_sm120", return_value=True),
            mock.patch.object(qsa_backend_mod, "_is_npu", False),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                qsa_backend_mod, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(qsa_backend_mod, "sm120_qsa_bf16_prefill") as spy_sm120,
            mock.patch.object(
                qsa_backend_mod,
                "sparse_gqa_paged_prefill_triton",
                return_value=torch.zeros((8, 16, 256), dtype=torch.bfloat16),
            ) as spy_paged,
            mock.patch.object(qsa_backend_mod, "pack_qsa_prefill_kv") as spy_pack,
        ):
            backend.forward_extend(
                q, k, v, layer, fb, save_kv_cache=True, topk_indices=topk
            )
        spy_sm120.assert_not_called()
        spy_paged.assert_called_once()
        spy_pack.assert_not_called()
        self.assertEqual(backend.token_to_kv_pool.layer_router.read_calls, 1)
        self.assertIs(spy_paged.call_args.args[1], k_cache)
        self.assertIs(spy_paged.call_args.args[2], v_cache)

    def test_save_kv_cache_false_and_shard_fallback_resolve_metadata_before_read(self):
        """Cached-prefix fallback preserves _resolve_metadata -> kv read order and save_kv_cache=False."""
        for case_name, save_kv_cache, sm120_enabled in [
            ("sm120_save_kv_false_packed_fallback", False, True),
            ("non_sm120_save_kv_true_paged_fallback", True, False),
        ]:
            with self.subTest(case=case_name):
                k_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.bfloat16))
                v_cache = _fake_cuda(torch.zeros((256, 2, 256), dtype=torch.bfloat16))
                req_to_token = _fake_cuda(torch.zeros((8, 128), dtype=torch.int32))
                shard_table = _fake_cuda(torch.zeros((2, 64), dtype=torch.int32))
                q, k, v, layer, fb, topk = _make_inputs(
                    extend_lens=(8,), seq_lens=(32,)
                )
                backend = _make_backend(
                    k_cache=k_cache,
                    v_cache=v_cache,
                    req_to_token=req_to_token,
                    kv_shard_slot_table=shard_table,
                    use_kv_shard_pool=True,
                )
                events = []
                orig_resolve = backend._resolve_metadata
                orig_read = backend.token_to_kv_pool.layer_router.read

                def _tracking_resolve(batch):
                    events.append("resolve_metadata")
                    return orig_resolve(batch)

                def _tracking_read(layer_id):
                    events.append("pool_read")
                    return orig_read(layer_id)

                backend._resolve_metadata = _tracking_resolve
                backend.token_to_kv_pool.layer_router.read = _tracking_read

                with (
                    mock.patch.object(
                        qsa_backend_mod, "is_sm120", return_value=sm120_enabled
                    ),
                    mock.patch.object(qsa_backend_mod, "_is_npu", False),
                    mock.patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    mock.patch.object(
                        qsa_backend_mod,
                        "is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch.object(
                        qsa_backend_mod, "sm120_qsa_bf16_prefill"
                    ) as spy_sm120,
                    mock.patch.object(
                        qsa_backend_mod,
                        "sparse_gqa_paged_prefill_triton",
                        return_value=torch.zeros((8, 16, 256), dtype=torch.bfloat16),
                    ) as spy_paged,
                    mock.patch.object(
                        qsa_backend_mod,
                        "pack_qsa_prefill_kv",
                        return_value=(
                            torch.zeros((32, 2, 256)),
                            torch.zeros((32, 2, 256)),
                        ),
                    ) as spy_pack,
                    mock.patch.object(
                        qsa_backend_mod,
                        "sparse_gqa_fwd_interface_triton_ck",
                        return_value=torch.zeros((8, 16, 256), dtype=torch.bfloat16),
                    ) as spy_ck,
                ):
                    backend.forward_extend(
                        q,
                        k,
                        v,
                        layer,
                        fb,
                        save_kv_cache=save_kv_cache,
                        topk_indices=topk,
                    )

                spy_sm120.assert_not_called()
                self.assertEqual(events, ["resolve_metadata", "pool_read"])
                self.assertEqual(backend.token_to_kv_pool.layer_router.read_calls, 1)
                if save_kv_cache:
                    spy_paged.assert_called_once()
                    spy_pack.assert_not_called()
                    spy_ck.assert_not_called()
                    self.assertIs(spy_paged.call_args.args[1], k_cache)
                    self.assertIs(spy_paged.call_args.args[2], v_cache)
                else:
                    spy_paged.assert_not_called()
                    spy_pack.assert_called_once()
                    spy_ck.assert_called_once()
                    self.assertIs(spy_pack.call_args.kwargs["k"], k_cache)
                    self.assertIs(spy_pack.call_args.kwargs["v"], v_cache)

    def test_launch_plan_edge_cases(self):
        with mock.patch.object(sm120_qsa_mod, "_get_sm_count", return_value=188):
            # Large chunk (G=8, TQ=4 -> 1024 tiles * 2 kv_heads = 2048 >= 752): split_k == 1
            mt, ct, tc, sk = sm120_qsa_mod._compute_launch_plan(
                total_q=4096,
                batch_size=1,
                num_kv_heads=2,
                group_size=8,
                topk=2051,
                max_kv_len=16384,
                device_index=0,
            )
            self.assertEqual((mt, ct, tc, sk), (1024, 1024, 8224, 1))

            # Medium prefix-hit chunk (Q=512 -> 256 CTAs < 752): occupancy-aware split_k == 3
            mt, ct, tc, sk = sm120_qsa_mod._compute_launch_plan(
                total_q=512,
                batch_size=1,
                num_kv_heads=2,
                group_size=8,
                topk=2051,
                max_kv_len=16384,
                device_index=0,
            )
            self.assertEqual((mt, ct, tc, sk), (128, 128, 8224, 3))

            # Tiny prefix-hit suffix: adaptive split_k == 16
            mt, ct, tc, sk = sm120_qsa_mod._compute_launch_plan(
                total_q=26,
                batch_size=1,
                num_kv_heads=2,
                group_size=8,
                topk=2051,
                max_kv_len=32768,
                device_index=0,
            )
            self.assertEqual((mt, ct, tc, sk), (7, 7, 8224, 16))

            # max_kv_len == 0: never zero-width or div-by-zero
            mt, ct, tc, sk = sm120_qsa_mod._compute_launch_plan(
                total_q=4,
                batch_size=1,
                num_kv_heads=2,
                group_size=8,
                topk=2051,
                max_kv_len=0,
                device_index=0,
            )
            self.assertEqual((mt, ct, tc, sk), (1, 1, 32, 1))

            # Unchunked Q=32768 & Q=524288: preserves full tile_cap=8224 via chunk_tiles <= 128 MiB
            for huge_q in (32768, 524288):
                mt, ct, tc, sk = sm120_qsa_mod._compute_launch_plan(
                    total_q=huge_q,
                    batch_size=1,
                    num_kv_heads=2,
                    group_size=8,
                    topk=2051,
                    max_kv_len=65536,
                    device_index=0,
                )
                self.assertEqual(tc, 8224)
                self.assertLess(ct, mt)
                self.assertLessEqual(ct * tc * 5, 128 * 1024 * 1024)
                self.assertEqual(sk, 1)

    def test_standalone_api_validation_and_fake_tensor_mode(self):
        q = _fake_cuda(torch.zeros((4, 16, 256), dtype=torch.bfloat16))
        k = _fake_cuda(torch.zeros((8, 2, 256), dtype=torch.bfloat16))
        v = _fake_cuda(torch.zeros((8, 2, 256), dtype=torch.bfloat16))
        idx = _fake_cuda(torch.zeros((4, 8), dtype=torch.int32))
        cu_q = _fake_cuda(torch.tensor([0, 4], dtype=torch.int32))
        kv_lens = _fake_cuda(torch.tensor([8], dtype=torch.int32))
        req_tbl = _fake_cuda(torch.zeros((2, 8), dtype=torch.int32))
        req_idx = _fake_cuda(torch.tensor([0], dtype=torch.int32))

        # Neither flat nor paged
        with self.assertRaises(ValueError):
            sm120_qsa_mod.sm120_qsa_bf16_prefill(q, k, v, idx, cu_q, kv_lens, 0.0625)
        # Both flat and paged
        with self.assertRaises(ValueError):
            sm120_qsa_mod.sm120_qsa_bf16_prefill(
                q,
                k,
                v,
                idx,
                cu_q,
                kv_lens,
                0.0625,
                cu_seqlens_k=cu_q,
                req_to_token=req_tbl,
                req_indices=req_idx,
            )
        # Non-integer cu_seqlens_q / kv_lens / cu_seqlens_k rejected
        bad_f32 = _fake_cuda(torch.tensor([0.0, 4.0], dtype=torch.float32))
        bad_kvl = _fake_cuda(torch.tensor([8.0], dtype=torch.float32))
        with self.assertRaises(ValueError):
            sm120_qsa_mod.sm120_qsa_bf16_prefill(
                q, k, v, idx, bad_f32, kv_lens, 0.0625, cu_seqlens_k=cu_q
            )
        with self.assertRaises(ValueError):
            sm120_qsa_mod.sm120_qsa_bf16_prefill(
                q, k, v, idx, cu_q, bad_kvl, 0.0625, cu_seqlens_k=cu_q
            )
        with self.assertRaises(ValueError):
            sm120_qsa_mod.sm120_qsa_bf16_prefill(
                q, k, v, idx, cu_q, kv_lens, 0.0625, cu_seqlens_k=bad_f32
            )
        # batch_size == 0 with total_q > 0 raises both eagerly and inside launcher
        cu_empty = _fake_cuda(torch.tensor([0], dtype=torch.int32))
        kvl_empty = _fake_cuda(torch.tensor([], dtype=torch.int32))
        with self.assertRaises(ValueError):
            sm120_qsa_mod.sm120_qsa_bf16_prefill(
                q, k, v, idx, cu_empty, kvl_empty, 0.0625, cu_seqlens_k=cu_empty
            )
        with self.assertRaises(ValueError):
            sm120_qsa_mod._launch_sm120_qsa_bf16_prefill(
                q,
                k,
                v,
                idx,
                cu_empty,
                kvl_empty,
                torch.empty_like(q),
                0.0625,
                -1,
                cu_seqlens_k=cu_empty,
            )
        # Empty total_q returns empty BF16 tensor without launching
        q0 = _fake_cuda(torch.zeros((0, 16, 256), dtype=torch.bfloat16))
        idx0 = _fake_cuda(torch.zeros((0, 8), dtype=torch.int32))
        out0 = sm120_qsa_mod.sm120_qsa_bf16_prefill(
            q0, k, v, idx0, cu_empty, kvl_empty, 0.0625, cu_seqlens_k=cu_empty
        )
        self.assertEqual(tuple(out0.shape), (0, 16, 256))
        self.assertEqual(out0.dtype, torch.bfloat16)

        # Standalone FakeTensorMode tracing never accesses FakeTensor.data_ptr()
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            fq = torch.empty((16, 16, 256), dtype=torch.bfloat16, device="cuda")
            fk = torch.empty((64, 2, 256), dtype=torch.bfloat16, device="cuda")
            fv = torch.empty((64, 2, 256), dtype=torch.bfloat16, device="cuda")
            fidx = torch.empty((16, 32), dtype=torch.int32, device="cuda")
            fcu = torch.empty((2,), dtype=torch.int32, device="cuda")
            fkvl = torch.empty((1,), dtype=torch.int32, device="cuda")
            frt = torch.empty((2, 64), dtype=torch.int32, device="cuda")
            fri = torch.empty((1,), dtype=torch.int32, device="cuda")
            self.assertFalse(
                sm120_qsa_mod.can_use_sm120_qsa_bf16_prefill(fq, fk, fv, fidx)
            )
            fout_flat = sm120_qsa_mod.sm120_qsa_bf16_prefill(
                fq, fk, fv, fidx, fcu, fkvl, 0.0625, cu_seqlens_k=fcu
            )
            fout_paged = sm120_qsa_mod.sm120_qsa_bf16_prefill(
                fq,
                fk,
                fv,
                fidx,
                fcu,
                fkvl,
                0.0625,
                req_to_token=frt,
                req_indices=fri,
            )
            self.assertEqual(tuple(fout_flat.shape), (16, 16, 256))
            self.assertEqual(tuple(fout_paged.shape), (16, 16, 256))


if __name__ == "__main__":
    unittest.main()
