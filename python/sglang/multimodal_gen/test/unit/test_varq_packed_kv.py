# SPDX-License-Identifier: Apache-2.0
"""VAR-Q config, packed storage and integration contracts.
CPU exercises the real provider; CUDA covers memory and all code widths.
"""

import importlib.util
import os
import sys
import unittest
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from typing import Any
from unittest.mock import create_autospec, patch

import torch

from sglang.multimodal_gen.configs.quantization.qvg_kv import QVGKVQuantArgs as QVGArgs
from sglang.multimodal_gen.configs.quantization.varq_kv import (
    VARQKVQuantArgs as VARQArgs,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.layers.kvcache.causal_attention_cache import (
    CausalSelfAttentionKVCache,
)
from sglang.multimodal_gen.runtime.layers.kvcache.qvg_packed_cache import (
    QVGPackedCausalKVCache,
)
from sglang.multimodal_gen.runtime.layers.kvcache.varq_packed_cache import (
    VARQPackedCausalKVCache,
)
from sglang.multimodal_gen.runtime.pipelines.wan_causal_dmd_pipeline import (
    WanCausalDMDDenoisingStage as WanStage,
)
from sglang.multimodal_gen.runtime.pipelines.wan_causal_dmd_pipeline import (
    WanCausalDMDPipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.executors.pipeline_executor import (
    PipelineExecutor,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.causal_denoising import (
    CausalDMDDenoisingStage as CausalStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.longlive2 import (
    LongLive2CausalDenoisingStage as LongLiveStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

_HAS_VARQ = importlib.util.find_spec("VAR_Q") is not None
_HAS_CUDA = torch.cuda.is_available()


def _stub(cls, **attrs):
    instance = cls.__new__(cls)
    for name, value in attrs.items():
        setattr(instance, name, value)
    return instance


def _server_args(*, qvg=None, varq=None):
    return create_autospec(
        ServerArgs,
        instance=True,
        kv_cache_quant_config=qvg if qvg is not None else QVGArgs(),
        kv_cache_varq_config=varq if varq is not None else VARQArgs(),
    )


def _data(shape, chunks, nsteps, seed, device="cpu", dtype=None):
    torch.manual_seed(seed)
    return {
        (ci, step): tuple(
            torch.randn(*shape, device=device, dtype=dtype) for _ in range(2)
        )
        for ci in range(chunks)
        for step in range(nsteps)
    }


def _base(B, W, H, D, sink, dev, dtype=torch.float32):
    zeros = torch.zeros(B, W, H, D, device=dev, dtype=dtype)
    index = torch.zeros(1, dtype=torch.long, device=dev)
    return CausalSelfAttentionKVCache(
        k=zeros,
        v=zeros.clone(),
        global_end_index=index,
        local_end_index=index.clone(),
        cache_size=W,
        sink_tokens=sink,
        attention_window_size=W,
    )


def _packed(
    B,
    W,
    H,
    D,
    sink,
    dev,
    quant,
    use_int_indices=False,
    dtype=torch.float32,
    *,
    window=None,
):
    index = torch.zeros(1, dtype=torch.long, device=dev)
    cache_cls = (
        QVGPackedCausalKVCache
        if isinstance(quant, QVGArgs)
        else VARQPackedCausalKVCache
    )
    return cache_cls(
        batch_size=B,
        cache_size=W,
        num_heads=H,
        head_dim=D,
        dtype=dtype,
        device=torch.device(dev),
        use_int_indices=use_int_indices,
        global_end_index=index,
        local_end_index=index.clone(),
        sink_tokens=sink,
        attention_window_size=W if window is None else window,
        quant_args=quant,
    )


def _replay(cache, chunks, C, nsteps, rwt, data):
    views = []
    for ci in range(chunks):
        for step in range(nsteps):
            k, v = data[(ci, step)]
            view = cache.update_and_get_attention_kv(
                key=k, value=v, current_chunk_start=ci * C, recent_window_tokens=rwt
            )
            if step == nsteps - 1:
                views.append((view.k.clone(), view.v.clone()))
    return views


def _quant(bits=4, **flags):
    flat = {f"kv_cache_varq_{name}": value for name, value in flags.items()}
    return VARQArgs.from_dict(dict(kv_cache_varq=f"int{bits}", **flat))


def _assert_symmetric_absmax(x, out, bound, step, top):
    x, out = x.float(), out.float()
    levels = out[0].sort(dim=0).values
    level_counts = 1 + (levels[1:] != levels[:-1]).sum(dim=0)
    assert int(level_counts.max()) <= 2 * bound + 1
    assert bool((out * x >= 0).all())
    assert torch.allclose(out.abs().amax(dim=1), top, rtol=0.02)
    assert float(((out - x).abs() / step).max()) <= 1.5


def _available_provider():
    # Configuration tests check the API, but must never run the codec.
    def unused_codec(*args, **kwargs):
        raise AssertionError("configuration validation must not run the codec")

    provider = SimpleNamespace(
        quantize_tensor=unused_codec, dequantize_tensor=unused_codec
    )
    return patch.dict(sys.modules, {"VAR_Q": provider})


class TestVARQKVQuantArgs(unittest.TestCase):
    def setUp(self):
        self.enterContext(_available_provider())

    def test_defaults_and_widths(self):
        assert not VARQArgs().enabled
        assert not VARQArgs.from_dict({}).enabled
        a = _quant()
        for bits in (8, 6, 4, 3, 2):
            assert _quant(bits).bits == bits
        assert a.enabled
        fields = "bits quant_method compression_ratio max_scale_seq_len pack_to_int32 keep_recent_chunks sink sink_keep_chunks"
        actual = tuple(getattr(a, field) for field in fields.split())
        assert actual == (4, "VARQ", 1.0, None, True, 1, True, 0)
        assert VARQArgs().describe() == "off"
        assert "int4" in VARQArgs(bits=4).describe()

    def test_overrides_and_validation(self):
        a = _quant(2, keep_recent=3, sink=0)
        assert (a.bits, a.keep_recent_chunks, a.sink) == (2, 3, False)
        with self.assertRaises(ValueError):
            _quant(5)
        with self.assertRaisesRegex(ValueError, "require --kv-cache-varq"):
            VARQArgs.from_dict({"kv_cache_varq_keep_recent": 3})

    def test_numeric_and_boolean_validation_is_shared(self):
        bad_counts = (True, "1", "4", -1, 1.5, 2.5, -0.5, float("nan"), float("inf"))
        fields = (
            ("quant_method", "quant_method", ("NOT_A_METHOD", [], {})),
            ("sink", "sink", ("0", "1", 2, -1, 0.0, 1.0, None)),
            ("pack_to_int32", "pack_to_int32", ("0", "1", 2, -1, 0.0, 1.0, None)),
            (
                "compression_ratio",
                "compression_ratio",
                (
                    True,
                    False,
                    "1",
                    "x",
                    None,
                    0,
                    -1,
                    float("nan"),
                    float("inf"),
                    -float("inf"),
                    10**400,
                ),
            ),
            ("max_scale_seq_len", "max_scale_seq_len", (*bad_counts, 0)),
            ("keep_recent_chunks", "keep_recent", (*bad_counts, None)),
            ("sink_keep_chunks", "sink_keep", (*bad_counts, None)),
        )
        # Invalid input must fail before optional-provider discovery.
        with patch.dict(sys.modules, {"VAR_Q": None}):
            for field, flat_name, invalid_values in fields:
                for value in invalid_values:
                    config: dict[str, Any] = {"bits": 4, field: value}
                    for source in (config, VARQArgs(**config)):
                        with self.subTest(
                            field=field, value=value, source=type(source)
                        ):
                            with self.assertRaisesRegex(ValueError, field):
                                ServerArgs._normalize_kv_quant_configs(None, source)
                    # Flat argparse None means unspecified; nested None is explicit.
                    if value is not None:
                        with self.subTest(field=field, value=value, source="flat"):
                            with self.assertRaisesRegex(ValueError, field):
                                VARQArgs.from_dict(
                                    {
                                        "kv_cache_varq": "int4",
                                        f"kv_cache_varq_{flat_name}": value,
                                    }
                                )

    def test_bits_require_an_integer_width(self):
        with patch.dict(sys.modules, {"VAR_Q": None}):
            for bits in (True, False, 4.0, 4.5, "4", float("nan"), float("inf")):
                config: dict = {"bits": bits}
                for source in (config, VARQArgs(**config)):
                    with self.subTest(bits=bits, source=type(source)):
                        with self.assertRaisesRegex(ValueError, "bits"):
                            ServerArgs._normalize_kv_quant_configs(None, source)
                with self.subTest(bits=bits, source="flat"):
                    with self.assertRaisesRegex(ValueError, "kv-cache-varq"):
                        VARQArgs.from_dict({"kv_cache_varq": bits})

    def test_valid_values_normalize_identically(self):
        for flag in (False, True, 0, 1):
            with self.subTest(flag=flag):
                common: dict[str, Any] = dict(
                    sink=flag,
                    pack_to_int32=flag,
                    compression_ratio=2,
                    max_scale_seq_len=2.0,
                )
                config: dict[str, Any] = dict(
                    bits=4, keep_recent_chunks=0.0, sink_keep_chunks=1.0, **common
                )
                flat = _quant(keep_recent=0.0, sink_keep=1.0, **common)
                for source in (config, VARQArgs(**config)):
                    _, nested = ServerArgs._normalize_kv_quant_configs(None, source)
                    self.assertEqual(nested, flat)
                    self.assertIs(nested.sink, bool(flag))
                    self.assertIs(nested.pack_to_int32, bool(flag))
                    self.assertIsInstance(nested.compression_ratio, float)
                    for field in (
                        "max_scale_seq_len",
                        "keep_recent_chunks",
                        "sink_keep_chunks",
                    ):
                        self.assertIs(type(getattr(nested, field)), int)
        self.assertIsNone(VARQArgs(max_scale_seq_len=None).validate().max_scale_seq_len)
        self.assertEqual(_quant(keep_recent=None, sink_keep=None), _quant())
        for bits in (2, 3, 6):
            with (
                self.subTest(bits=bits),
                self.assertRaisesRegex(ValueError, "requires pack_to_int32"),
            ):
                VARQArgs(bits=bits, pack_to_int32=False).validate()

    def test_enabled_config_requires_the_package_at_validation(self):
        # With warmup off, the first pack happens mid-request; the config
        # check moves a missing package to process start.
        with patch.dict(sys.modules, {"VAR_Q": None}):
            with self.assertRaisesRegex(ImportError, "requires the VAR_Q package"):
                _quant()
            VARQArgs().validate()  # off: never touches the package

    def test_incomplete_provider_rejected_at_validation(self):
        for provider in (
            SimpleNamespace(),
            SimpleNamespace(quantize_tensor=None, dequantize_tensor=None),
        ):
            with (
                patch.dict(sys.modules, {"VAR_Q": provider}),
                self.assertRaisesRegex(ImportError, "quantize_tensor"),
            ):
                _quant()

    def test_missing_cuda_is_an_error_only_in_strict_mode(self):
        with patch.object(sys.modules[__name__], "_HAS_CUDA", False):
            for strict, error in (("0", unittest.SkipTest), ("1", RuntimeError)):
                with (
                    patch.dict(os.environ, SGLANG_VARQ_REQUIRE_REAL_CODEC=strict),
                    self.assertRaisesRegex(error, "needs CUDA"),
                ):
                    TestPackedQuantMemory.setUpClass()


class TestPackedStorageEquivalence(unittest.TestCase):
    """Exact storage contracts with codecs disabled or packing deferred."""

    def test_short_window_rejected_before_mutating_current_chunk(self):
        for args, scale, frames, rwt, ints in product(
            (QVGArgs, VARQArgs), (8, 4), (3, 4, 5), (None, 0), (False, True)
        ):
            with self.subTest(
                backend=args, scale=scale, frames=frames, rwt=rwt, ints=ints
            ):
                chunk = 3 * scale
                key = torch.ones(1, chunk, 1, 4)
                cache = _packed(
                    1, frames * scale, 2, 4, chunk, "cpu", args(bits=4), ints
                )
                write = cache.update_and_get_attention_kv
                opts: dict[str, Any] = dict(
                    cache_head_start=1, recent_window_tokens=rwt
                )
                # The first write and its rewrite overlap the sink; count it once.
                for x in (key, key * 2):
                    first = write(key=x, value=-x, current_chunk_start=0, **opts)
                    assert torch.equal(first.k, x) and torch.equal(first.v, -x)
                current = cache._cur
                assert (
                    current is not None
                    and current.k is not None
                    and current.v is not None
                )
                saved_k, saved_v = current.k.clone(), current.v.clone()
                before = self._cursors(cache), cache.resident_nbytes()
                with self.assertRaisesRegex(
                    ValueError, "packed KV cache.*sink.*current chunk"
                ):
                    write(key=key, value=-key, current_chunk_start=chunk, **opts)
                assert (self._cursors(cache), cache.resident_nbytes()) == before
                assert cache._cur is current and not cache._segments
                assert cache._global_end == cache._chunk_tokens == chunk
                assert torch.equal(current.k, saved_k) and torch.equal(
                    current.v, saved_v
                )

    @staticmethod
    def _cursors(cache):
        return (
            cache.global_end_index.item(),
            cache.local_end_index.item(),
            cache.global_end_index_int,
            cache.local_end_index_int,
        )

    def test_each_capacity_must_fit_actual_write_size(self):
        key = torch.ones(1, 4, 2, 4)
        for args, (w, capacity), start in product(
            (QVGArgs, VARQArgs), ((3, 8), (8, 3), (3, 3)), (0, 2)
        ):
            with self.subTest(backend=args, window=w, capacity=capacity, start=start):
                cache = _packed(1, capacity, 2, 4, 0, "cpu", args(bits=4), window=w)
                write = cache.update_and_get_attention_kv
                if start:
                    write(
                        key=key[:, :start], value=key[:, :start], current_chunk_start=0
                    )
                current = cache._cur
                with self.assertRaisesRegex(ValueError, "require at least 4"):
                    write(key=key, value=-key, current_chunk_start=start)
                assert cache._cur is current and not cache._segments
                assert cache._global_end == start and self._cursors(cache)[:2] == (
                    start,
                    start,
                )

    def test_capacity_boundary_and_rolling_view_metadata(self):
        chunk, sink = 4, 4
        for args, window, rwt, ints in product(
            (QVGArgs, VARQArgs), (8, 12), (None, 0, chunk), (False, True)
        ):
            with self.subTest(backend=args, window=window, rwt=rwt, ints=ints):
                # Defer packing to isolate the window and compare K/V exactly.
                q = args(bits=4, sink=False, keep_recent_chunks=100)
                cache = _packed(1, window, 2, 4, sink, "cpu", q, ints, torch.bfloat16)
                dense = _base(1, window, 2, 4, sink, "cpu", torch.bfloat16)
                for ci, step in product(range(6), range(2)):
                    key = torch.full(
                        (1, chunk, 1, 4), 2 * ci + step + 1, dtype=torch.bfloat16
                    )
                    opts: dict[str, Any] = dict(
                        key=key,
                        value=-key,
                        current_chunk_start=ci * chunk,
                        cache_head_start=1,
                        recent_window_tokens=rwt,
                    )
                    view = cache.update_and_get_attention_kv(**opts)
                    expected = dense.update_and_get_attention_kv(**opts)
                    assert torch.equal(view.k, expected.k) and torch.equal(
                        view.v, expected.v
                    )
                    start, end = view.local_start_index, view.local_end_index
                    assert (start, end) == (view.k.shape[1] - chunk, view.k.shape[1])
                    assert torch.equal(view.k[:, start:end], key)
                    assert torch.equal(view.v[:, start:end], -key)
                    global_end = (ci + 1) * chunk
                    local_end = min(window, global_end)
                    assert (view.visible_local_end, view.visible_global_end) == (
                        local_end,
                        global_end,
                    )
                    assert (expected.local_start_index, expected.local_end_index) == (
                        local_end - chunk,
                        local_end,
                    )
                    if rwt == 0 and global_end >= window:
                        assert (start, end) == (sink, sink + chunk)
                    index = 2 if ints else 0
                    assert self._cursors(cache)[index : index + 2] == (
                        global_end,
                        local_end,
                    )

    def _run(self, rwt):
        B, H, D, C, sink, chunks, nsteps = 1, 2, 4, 8, 8, 8, 3
        W = C * 5
        data = _data((B, C, H, D), chunks, nsteps, seed=0)
        base = _base(B, W, H, D, sink, "cpu")
        packed = _packed(B, W, H, D, sink, "cpu", VARQArgs())
        ob = _replay(base, chunks, C, nsteps, rwt, data)
        op = _replay(packed, chunks, C, nsteps, rwt, data)
        for i, ((bk, bv), (pk, pv)) in enumerate(zip(ob, op)):
            self.assertEqual(bk.shape, pk.shape, f"chunk {i} shape")
            self.assertTrue(torch.equal(bk, pk), f"chunk {i} K mismatch")
            self.assertTrue(torch.equal(bv, pv), f"chunk {i} V mismatch")

    def test_view_indices_and_debug_name(self):
        cache = _packed(1, 8, 2, 4, sink=0, dev="cpu", quant=VARQArgs())
        key = torch.zeros(1, 4, 1, 4)
        with self.assertRaisesRegex(ValueError, "VAR-Q packed KV cache"):
            cache.update_and_get_attention_kv(key=key, value=key, current_chunk_start=0)
        with self.assertRaisesRegex(ValueError, "custom VAR-Q"):
            cache.update_and_get_attention_kv(
                key=key, value=key, current_chunk_start=0, debug_name="custom VAR-Q"
            )
        view = cache.update_and_get_attention_kv(
            key=torch.zeros(1, 4, 2, 4),
            value=torch.zeros(1, 4, 2, 4),
            current_chunk_start=0,
        )
        self.assertEqual((view.local_start_index, view.local_end_index), (0, 4))
        view = cache.update_and_get_attention_kv(
            key=torch.ones(1, 4, 2, 4),
            value=torch.ones(1, 4, 2, 4),
            current_chunk_start=4,
        )
        self.assertEqual((view.local_start_index, view.local_end_index), (4, 8))
        self.assertEqual((view.visible_local_end, view.visible_global_end), (8, 8))

    def test_window_selection(self):
        for rwt in (None, 16, 0):
            with self.subTest(recent_window_tokens=rwt):
                self._run(rwt)

    def test_head_slice_exposes_only_its_heads(self):
        B, H, D, C, W, dev = 1, 4, 4, 4, 12, "cpu"
        cache = _packed(B, W, H, D, sink=0, dev=dev, quant=VARQArgs())
        key, value = torch.randn(B, C, 2, D), torch.randn(B, C, 2, D)
        view = cache.update_and_get_attention_kv(
            key=key, value=value, current_chunk_start=0, cache_head_start=1
        )
        assert tuple(view.k.shape) == (B, C, 2, D)
        assert torch.equal(view.k, key)
        assert torch.equal(view.v, value)
        full = cache.update_and_get_attention_kv(
            key=torch.zeros(B, C, H, D),
            value=torch.zeros(B, C, H, D),
            current_chunk_start=C,
        )
        assert float(full.k[:, :C, 0, :].abs().sum()) == 0.0
        assert float(full.k[:, :C, 3, :].abs().sum()) == 0.0
        assert torch.equal(full.k[:, :C, 1:3, :], key)

    def test_enabled_cpu_codec_layout_bytes_and_reset(self):
        calls = []

        def encode(tensor, **kwargs):
            calls.append((tensor.shape, kwargs["kv_role"]))
            return {
                "packed": tensor.to(torch.int8),
                "scale": torch.ones(1, 1, tensor.shape[2], tensor.shape[3]),
                "pack_meta": None,
                "quant_meta": {"qkv_format": "BLHc"},
            }

        def decode(packed, scale, pack_meta, quant_meta, dequant_dtype):
            del scale, pack_meta, quant_meta
            return packed.to(dequant_dtype)

        args = VARQArgs(bits=4, keep_recent_chunks=0, sink=False, pack_to_int32=False)
        cache = _packed(1, 12, 2, 3, sink=0, dev="cpu", quant=args)
        with patch(
            "sglang.multimodal_gen.runtime.layers.kvcache.varq_packed_cache._varq_functions",
            return_value=(encode, decode),
        ):
            chunk = torch.arange(24, dtype=torch.float32).reshape(1, 4, 2, 3)
            for start in (0, 4):
                cache.update_and_get_attention_kv(
                    key=chunk, value=chunk, current_chunk_start=start
                )
        assert calls == [((1, 4, 2, 3), "k"), ((1, 4, 2, 3), "v")]
        packed_bytes = 2 * (4 * 2 * 3 + 2 * 3 * 4)
        current_bytes = 2 * chunk.numel() * chunk.element_size()
        assert cache.resident_nbytes() == packed_bytes + current_bytes
        cache.reset_indices()
        assert cache.resident_nbytes() == 0

    def test_pin_current_chunk_is_rejected(self):
        cache = _packed(1, 12, 2, 3, sink=4, dev="cpu", quant=VARQArgs())
        with self.assertRaises(NotImplementedError):
            cache.pin_current_chunk(4)


class TestPackedQuantMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Gate here so strict mode cannot skip; in-test codec failures must fail.
        reason = None
        if not _HAS_CUDA:
            reason = "needs CUDA"
        elif not _HAS_VARQ:
            reason = "needs the VAR-Q package"
        else:
            try:
                VARQArgs(bits=4).validate_cuda()
            except ImportError as exc:
                reason = str(exc)
        if reason:
            if os.environ.get("SGLANG_VARQ_REQUIRE_REAL_CODEC") == "1":
                raise RuntimeError(f"SGLANG_VARQ_REQUIRE_REAL_CODEC=1 but {reason}")
            raise unittest.SkipTest(reason)

    # Real A100 Gaussian smoke bounds; int2's {-1, 0, 1} loses most values.
    _INT4_MSE_LIMIT = 0.05
    _MSE_LIMITS = {8: 0.001, 6: 0.003, 4: 0.05, 3: 0.15, 2: 0.9}

    @staticmethod
    def _relative_mse(dense, reconstructed):
        dense, reconstructed = dense.float(), reconstructed.float()
        return ((dense - reconstructed).pow(2).mean() / dense.pow(2).mean()).item()

    def test_reconstruction_and_resident_bytes_bf16(self):
        B, H, D, C, sink, chunks, nsteps = 1, 8, 128, 512, 512, 12, 2
        W, dev, dtype = C * 6, "cuda", torch.bfloat16
        data = _data((B, C, H, D), chunks, nsteps, seed=1, device=dev, dtype=dtype)
        dense = _base(B, W, H, D, sink, dev, dtype=dtype)
        ob = _replay(dense, chunks, C, nsteps, None, data)
        assert len(ob) == 12
        resident_bytes = {}
        for bits in (8, 4, 2):
            cache = _packed(B, W, H, D, sink, dev, _quant(bits), dtype=dtype)
            op = _replay(cache, chunks, C, nsteps, None, data)
            resident_bytes[bits] = cache.resident_nbytes()
            if bits == 4:
                assert len(op) == 12
                for ci, (dense_view, packed_view) in enumerate(zip(ob, op)):
                    for role, dense_kv, out in zip(("k", "v"), dense_view, packed_view):
                        with self.subTest(chunk=ci, role=role):
                            assert dense_kv.shape == out.shape
                            assert out.dtype == dtype
                            error = self._relative_mse(dense_kv, out)
                            assert error < self._INT4_MSE_LIMIT
                            assert out.float().abs().mean().item() > 0.0
        assert resident_bytes[8] > resident_bytes[4]
        assert resident_bytes[4] > resident_bytes[2]
        assert resident_bytes[4] < dense.k.numel() * dense.k.element_size() * 2 * 0.7, (
            "packed cache should save >30% resident memory at int4"
        )

    @staticmethod
    def _channel_step(x, bound):
        max_abs = x.float().abs().amax(dim=1, keepdim=True)
        return (max_abs / bound).clamp_min(torch.finfo(torch.float32).tiny)

    _CODE_BOUND = {8: 128, 6: 31, 4: 7, 3: 3, 2: 1}

    def test_all_bitwidths_match_reference_quantizer_bf16(self):
        # Default grouping supports batch > 1 on the real codec.
        b2 = torch.randn(2, 256, 8, 128, device="cuda", dtype=torch.bfloat16)
        cache2 = _packed(2, 256, 8, 128, 0, "cuda", _quant(), dtype=torch.bfloat16)
        out2 = cache2._dequant(cache2._pack_tensor(b2, "k"))
        assert out2.shape == b2.shape and out2.dtype == torch.bfloat16
        B, C, H, D = 1, 512, 8, 128
        dev, dtype = "cuda", torch.bfloat16
        torch.manual_seed(2)
        tensor = torch.randn(B, C, H, D, device=dev, dtype=dtype)
        zeros = torch.zeros_like(tensor)
        errors = {"k": {}, "v": {}}
        bitwidths = (8, 6, 4, 3, 2)
        for bits in bitwidths:
            bound, q = self._CODE_BOUND[bits], _quant(bits)
            assert q.pack_to_int32
            cache = _packed(B, C, H, D, 0, dev, q, dtype=dtype)
            step = self._channel_step(tensor, bound).expand(B, C, H, D)
            top = tensor.float().abs().amax(dim=1)
            for role in ("k", "v"):
                with self.subTest(bits=bits, role=role):
                    out = cache._dequant(cache._pack_tensor(tensor, role))
                    assert tensor.shape == out.shape
                    assert out.dtype == cache.dtype
                    _assert_symmetric_absmax(tensor, out, bound, step, top)
                    errors[role][bits] = self._relative_mse(tensor, out)
                    assert errors[role][bits] < self._MSE_LIMITS[bits]
                    out = cache._dequant(cache._pack_tensor(zeros, role))
                    assert float(out.abs().max()) == 0.0
        for role in ("k", "v"):
            for higher, lower in zip(bitwidths, bitwidths[1:]):
                with self.subTest(role=role, higher=higher, lower=lower):
                    assert errors[role][higher] <= errors[role][lower] + 1e-07


class TestLongLive2QuantSupport(unittest.TestCase):
    def test_single_and_multi_shot_quantizer_support(self):
        init = "_initialize_causal_caches"
        for varq, qvg, sink in (
            (True, False, False),
            (True, False, True),
            (False, True, True),
            (False, False, True),
        ):
            with self.subTest(varq=varq, qvg=qvg, sink=sink):
                stage = _stub(
                    LongLiveStage,
                    _kv_quant_args=QVGArgs(bits=4 if qvg else None),
                    _varq_quant_args=VARQArgs(bits=4 if varq else None),
                )
                if not sink:
                    assert stage._supports_varq_kv_cache_quantization()
                    assert stage._supports_qvg_kv_cache_quantization()
                sink_args = {"global_sink_tokens": 1560}
                kwargs = {"kv_cache_kwargs": sink_args} if sink else {}
                rejected = sink and (varq or qvg)
                context = (
                    self.assertRaisesRegex(ValueError, "global sink")
                    if rejected
                    else nullcontext()
                )
                with patch.object(CausalStage, init) as shared, context:
                    stage._initialize_causal_caches(
                        batch_size=1,
                        max_text_len=4,
                        dtype=torch.float32,
                        device=torch.device("cpu"),
                        **kwargs,
                    )
                if rejected:
                    shared.assert_not_called()
                else:
                    shared.assert_called_once()
                    if sink:
                        assert shared.call_args.kwargs["kv_cache_kwargs"] == sink_args


class _Stop(Exception):
    pass


class TestQuantConfigInstallation(unittest.TestCase):
    def setUp(self):
        self.enterContext(_available_provider())

    def test_cuda_worker_checks_extension_before_first_request(self):
        from sglang.multimodal_gen.runtime.pipelines_core import composed_pipeline_base

        with (
            patch.object(
                composed_pipeline_base.current_platform, "is_cuda", return_value=True
            ),
            patch.dict(sys.modules, {"VAR_Q.fused.flash_dequant_cuda": None}),
        ):
            stage = _stub(WanStage)
            self._check_pipeline([stage], varq=_quant(pack_to_int32=0))
            with self.assertRaisesRegex(ImportError, "CUDA extension"):
                self._check_pipeline([stage], varq=_quant())
        with (
            patch.dict(
                sys.modules, {"VAR_Q.fused.flash_dequant_cuda": SimpleNamespace()}
            ),
            self.assertRaisesRegex(ImportError, "CUDA extension"),
        ):
            _quant().validate_cuda()

    def test_forward_installs_config(self):
        for cls, helper in (
            (WanStage, "_prepare_causal_dmd_forward_context"),
            (LongLiveStage, "_forward_one_shot_common"),
        ):
            with self.subTest(stage=cls.__name__):
                stage = _stub(cls, sink_size=7, sliding_window_num_frames=45)
                varq = _quant()
                with (
                    patch.object(cls, helper, side_effect=_Stop),
                    self.assertRaises(_Stop),
                ):
                    stage.forward(Req.__new__(Req), _server_args(varq=varq))
                assert stage._varq_quant_args is varq
                if cls is WanStage:
                    assert varq.enabled
                else:
                    assert (stage.sink_size, stage.sliding_window_num_frames) == (7, 45)

    def test_stage_config_rejections(self):
        both = _server_args(qvg=QVGArgs(bits=4), varq=_quant())
        enabled, raw = _server_args(varq=_quant()), _server_args(varq={"bits": 4})
        for cls, args, error, pattern in (
            (LongLiveStage, both, ValueError, "mutually"),
            (CausalStage, enabled, ValueError, "does not support VAR-Q"),
            (CausalStage, raw, TypeError, "config object"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(error, pattern):
                _stub(cls)._install_kv_quant_config(args)

    def test_reject_mixed_config_sources(self):
        assert _quant(keep_recent=3).keep_recent_chunks == 3
        assert _quant(pack_to_int32=0).pack_to_int32 is False
        for flat in (
            {"kv_cache_varq": "off"},
            {"kv_cache_varq_quant_method": "G_TOKEN"},
        ):
            with self.subTest(flat=flat):
                with self.assertRaisesRegex(ValueError, "not both"):
                    ServerArgs.from_dict(
                        {
                            "model_path": "robbyant/lingbot-world-v2-14b-causal-fast-diffusers",
                            "kv_cache_varq_config": {"bits": 4},
                            **flat,
                        }
                    )

    def _check_pipeline(
        self,
        stages,
        *,
        qvg=None,
        varq=None,
        role=RoleType.MONOLITHIC,
        deployment=None,
        stage_role=None,
        comfyui=False,
    ):
        from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import (
            Deployment,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
            ComposedPipelineBase,
        )

        class Pipeline(ComposedPipelineBase):
            # A supported model name must not bypass stage capability checks.
            pipeline_name = WanCausalDMDPipeline.pipeline_name

            def load_modules(self, server_args, loaded_modules=None):
                return {}

            def validate_disagg_role(self, role):
                pass  # This fixture supports separate prompt/image encoders.

            def create_pipeline_stages(self, server_args):
                if server_args.comfyui_mode:
                    raise AssertionError("ComfyUI must use its dedicated factory")
                self.add_stages([(stage, str(i)) for i, stage in enumerate(stages)])

            def create_comfyui_stages(self, server_args):
                self.add_stages([(stage, str(i)) for i, stage in enumerate(stages)])

        args = _server_args(qvg=qvg, varq=varq)
        args.disagg_role = role
        args.stage_deployment = "unused.json" if deployment is not None else None
        args.stage_role = stage_role
        args.comfyui_mode = comfyui
        args.pipeline_config = SimpleNamespace(
            task_type=SimpleNamespace(name="T2V"), light_decoder_path=None
        )
        # Exercise construction, real role filtering and both post-init paths;
        # only model loading and the executor are replaced.
        with patch.object(Deployment, "load", return_value=deployment):
            return Pipeline(
                "unused",
                args,
                executor=create_autospec(PipelineExecutor, instance=True),
            )

    def test_pipeline_without_supporting_stage_rejects_quantizer(self):
        enabled = _quant()
        plain_denoiser, inherited_false = (
            _stub(DenoisingStage),
            _stub(CausalStage),
        )

        class DefaultRoleRollout(PipelineStage):
            def forward(self, *args, **kwargs):
                raise NotImplementedError

        rollout = _stub(DefaultRoleRollout)
        self.assertEqual(rollout.role_affinity, RoleType.ENCODER)
        for stages in ([plain_denoiser], [inherited_false], [rollout], []):
            for comfyui in (False, True):
                with (
                    self.subTest(stages=stages, comfyui=comfyui),
                    self.assertRaisesRegex(ValueError, "VAR-Q KV-cache quantization"),
                ):
                    self._check_pipeline(stages, varq=enabled, comfyui=comfyui)
        with self.assertRaisesRegex(ValueError, "QVG KV-cache quantization"):
            self._check_pipeline(
                [plain_denoiser],
                qvg=QVGArgs.from_dict({"kv_cache_quant": "int4"}),
            )
        self._check_pipeline([rollout], varq=VARQArgs())
        self._check_pipeline([plain_denoiser], varq=VARQArgs())
        self._check_pipeline([_stub(WanStage)], varq=_quant(pack_to_int32=0))

        # Nomas, MOVA, Helios, ... inherit PipelineStage directly and only
        # declare the denoiser role; they must be caught too.
        class RoleOnlyDenoiser(PipelineStage):
            @property
            def role_affinity(self):
                return RoleType.DENOISER

            def forward(self, *args, **kwargs):
                raise NotImplementedError

        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
            NomasDenoisingStage,
        )

        for stage in (_stub(RoleOnlyDenoiser), _stub(NomasDenoisingStage)):
            with self.assertRaisesRegex(ValueError, "VAR-Q KV-cache quantization"):
                self._check_pipeline([stage], varq=enabled)

    def test_quantizer_exempts_only_non_denoising_split_workers(self):
        from sglang.multimodal_gen.runtime.disaggregation.deployment.plan import (
            Deployment,
            RoleSpec,
            StageSpec,
        )

        enabled = _quant()
        for role in (
            RoleType.ENCODER,
            RoleType.PROMPT_ENCODER,
            RoleType.IMAGE_ENCODER,
            RoleType.DECODER,
        ):
            with self.subTest(role=role):
                self._check_pipeline([], varq=enabled, role=role)
        with self.assertRaisesRegex(ValueError, "VAR-Q KV-cache quantization"):
            self._check_pipeline([], varq=enabled, role=RoleType.DENOISER)

        class DefaultRoleStage(PipelineStage):
            def forward(self, *args, **kwargs):
                raise NotImplementedError

        components = (("text_encoder",), ("transformer",), ("vae",), ())
        stages = [_stub(DefaultRoleStage) for _ in components]
        deployment = Deployment(
            stages=tuple(
                StageSpec(str(i), components=modules)
                for i, modules in enumerate(components)
            ),
            # Names carry no semantics: placement and components determine work.
            roles={
                str(i): RoleSpec(stages=(i,), endpoints=(f"tcp://worker:{9000 + i}",))
                for i in range(len(stages))
            },
        )
        for stage_role in ("0", "2"):
            pipeline = self._check_pipeline(
                stages, varq=enabled, deployment=deployment, stage_role=stage_role
            )
            self.assertEqual(tuple(pipeline._stage_name_mapping), (stage_role,))
        # Unspecified components do not establish an encoder/decoder-only role.
        for stage_role in ("1", "3"):
            with self.assertRaisesRegex(ValueError, "VAR-Q KV-cache quantization"):
                self._check_pipeline(
                    stages,
                    varq=enabled,
                    deployment=deployment,
                    stage_role=stage_role,
                    role=RoleType.ENCODER,  # Placement overrides the legacy role.
                )

    def test_diffusers_rejects_quantizer_before_loading_weights(self):
        from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import (
            DiffusersPipeline,
        )

        for kwargs, label in (
            ({"varq": _quant()}, "VAR-Q"),
            ({"qvg": QVGArgs(bits=4)}, "QVG"),
            ({}, None),
        ):
            args = _server_args(**kwargs)
            args.disagg_role = RoleType.MONOLITHIC
            args.has_requested_component_attention_backends.return_value = False
            with (
                self.subTest(label=label),
                patch.object(DiffusersPipeline, "_load_diffusers_pipeline") as load,
                self.assertRaisesRegex(ValueError, f"{label} KV-cache quantization")
                if label
                else nullcontext(),
            ):
                DiffusersPipeline(
                    "unused",
                    args,
                    executor=create_autospec(PipelineExecutor, instance=True),
                )
            self.assertEqual(load.call_count, int(label is None))

    def test_server_args_normalization(self):
        qvg, varq = ServerArgs._normalize_kv_quant_configs(None, {"bits": 4})
        assert isinstance(qvg, QVGArgs)
        assert isinstance(varq, VARQArgs)
        assert not qvg.enabled
        assert varq.enabled
        cases = (
            (
                QVGArgs.from_dict({"kv_cache_quant": "int4"}),
                _quant(),
                "mutually",
            ),
            (None, {"bits": 4, "quant_method": "NOT_A_METHOD"}, "quant_method"),
            (None, {"bits": 9}, "bits"),
        )
        for qvg, varq, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    ServerArgs._normalize_kv_quant_configs(qvg, varq)


class TestSharedAllocator(unittest.TestCase):
    def _stage(self, qvg, varq):
        return _stub(
            CausalStage,
            num_transformer_blocks=2,
            _kv_quant_args=qvg,
            _varq_quant_args=varq,
        )

    def _alloc(self, stage, **kwargs):
        return stage._allocate_causal_kv_cache(
            batch_size=1,
            kv_cache_size=16,
            num_attention_heads=2,
            attention_head_dim=4,
            dtype=torch.float32,
            device=torch.device("cpu"),
            **kwargs,
        )

    def test_allocator_selections(self):
        off = self._stage(QVGArgs(), VARQArgs())
        caches = self._alloc(off)
        assert len(caches) == 2
        assert all((type(c) is CausalSelfAttentionKVCache for c in caches))
        assert all((type(c) is not QVGPackedCausalKVCache for c in caches))
        dense = self._alloc(off, global_sink_tokens=4)
        assert all((c.global_sink_tokens == 4 for c in dense))
        enabled = VARQArgs(bits=4)
        caches = self._alloc(self._stage(QVGArgs(), enabled))
        for cache in caches:
            assert type(cache) is VARQPackedCausalKVCache
            assert cache.q is enabled
        qvg = QVGArgs.from_dict({"kv_cache_quant": "int4"})
        caches = self._alloc(self._stage(qvg, VARQArgs()))
        assert all((type(c) is QVGPackedCausalKVCache for c in caches))

    def test_packed_rejects_global_sink_and_growth(self):
        stage = self._stage(QVGArgs(), VARQArgs(bits=4))
        for kwargs in ({"global_sink_tokens": 4}, {"allow_growth": True}):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(
                    NotImplementedError, "global sinks or cache growth"
                ):
                    self._alloc(stage, **kwargs)
        # Grouped scales are batch-1 only on the pinned codec (contiguous
        # CUDA dequant); the default grouping accepts any batch.
        with self.assertRaisesRegex(ValueError, "batch_size 1 only"):
            _packed(2, 16, 2, 4, 0, "cpu", VARQArgs(bits=4, max_scale_seq_len=16))
        _packed(2, 16, 2, 4, 0, "cpu", VARQArgs(bits=4))


@unittest.skipUnless(_HAS_VARQ, "needs the VAR-Q package (CPU implementation)")
class TestRealCodecCPU(unittest.TestCase):
    def test_packed_and_unpacked_roundtrips(self):
        cases = ((4, False, "k"), (4, False, "v"), (8, True, "k"), (4, True, "k"))
        for bits, packed, role in cases:
            with self.subTest(bits=bits, packed=packed, role=role):
                q = _quant(bits)
                q.pack_to_int32 = packed
                cache = _packed(1, 64, 2, 8, 0, "cpu", q)
                torch.manual_seed(7)
                x = torch.randn(1, 64, 2, 8)
                out = cache._dequant(cache._pack_tensor(x, role))
                assert out.shape == x.shape
                assert out.dtype == torch.float32
                bound = TestPackedQuantMemory._CODE_BOUND[bits]
                step = TestPackedQuantMemory._channel_step(x, bound)
                _assert_symmetric_absmax(x, out, bound, step, x.abs().amax(dim=1))

    def test_zero_input_reconstructs_zero(self):
        cache = _packed(1, 64, 2, 8, 0, "cpu", _quant())
        out = cache._dequant(cache._pack_tensor(torch.zeros(1, 64, 2, 8), "v"))
        assert float(out.abs().max()) == 0.0

    def test_non_default_grouping_changes_scale_groups(self):
        default, grouped = _quant(), _quant()
        grouped.max_scale_seq_len = 16
        x, shapes = torch.randn(1, 64, 2, 8), []
        for q in (default, grouped):
            packed = _packed(1, 64, 2, 8, 0, "cpu", q)._pack_tensor(x, "k")
            shapes.append(tuple(packed["scale"].shape))
        assert shapes[0] != shapes[1], "max_scale_seq_len must change the scale groups"


if __name__ == "__main__":
    unittest.main()
