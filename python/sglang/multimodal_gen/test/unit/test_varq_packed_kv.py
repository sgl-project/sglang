# SPDX-License-Identifier: Apache-2.0
"""VAR-Q config, packed storage and integration contracts.
CPU exercises the real provider; CUDA covers memory and all code widths.
"""

import importlib.util
import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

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
    return SimpleNamespace(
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


def _packed(B, W, H, D, sink, dev, quant, use_int_indices=False, dtype=torch.float32):
    index = torch.zeros(1, dtype=torch.long, device=dev)
    return VARQPackedCausalKVCache(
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
        attention_window_size=W,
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


@unittest.skipUnless(_HAS_VARQ, "needs the VAR-Q package")
class TestVARQKVQuantArgs(unittest.TestCase):
    def test_defaults_and_widths(self):
        assert not VARQArgs().enabled
        assert not VARQArgs.from_dict({}).enabled
        a = _quant()
        assert a.enabled
        fields = "bits quant_method compression_ratio max_scale_seq_len pack_to_int32 keep_recent_chunks sink sink_keep_chunks"
        actual = tuple(getattr(a, field) for field in fields.split())
        assert actual == (4, "VARQ", 1.0, None, True, 1, True, 0)
        for bits in (8, 6, 4, 3, 2):
            assert _quant(bits).bits == bits
        assert VARQArgs().describe() == "off"
        assert "int4" in VARQArgs(bits=4).describe()

    def test_overrides_and_validation(self):
        a = _quant(2, keep_recent=3, sink=0)
        assert (a.bits, a.keep_recent_chunks, a.sink) == (2, 3, False)
        with self.assertRaises(ValueError):
            _quant(5)
        for invalid in (dict(compression_ratio=0.0), dict(keep_recent_chunks=-1)):
            with self.subTest(**invalid), self.assertRaises(ValueError):
                VARQArgs(bits=4, **invalid).validate()
        with self.assertRaisesRegex(ValueError, "require --kv-cache-varq"):
            VARQArgs.from_dict({"kv_cache_varq_keep_recent": 3})

    def test_enabled_config_requires_the_package_at_validation(self):
        # With warmup off, the first pack happens mid-request; the config
        # check moves a missing package to process start.
        with patch.dict(sys.modules, {"VAR_Q": None}):
            with self.assertRaisesRegex(ImportError, "requires the VAR_Q package"):
                _quant()
            VARQArgs().validate()  # off: never touches the package


class TestPackedStorageEquivalence(unittest.TestCase):
    """Quantization off: packed bf16 segments must match the dense cache
    bit-for-bit across the sliding-window + eviction lifecycle."""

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

    @unittest.skipUnless(_HAS_VARQ, "needs the VAR-Q package")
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
                from VAR_Q.fused import flash_dequant_cuda

                flash_dequant_cuda.load_extension()
            except (ImportError, FileNotFoundError, RuntimeError) as exc:
                reason = f"VAR-Q CUDA extension unavailable: {exc}"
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


@unittest.skipUnless(_HAS_VARQ, "needs the VAR-Q package")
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
                    _varq_quant_args=_quant() if varq else VARQArgs(),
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


@unittest.skipUnless(_HAS_VARQ, "needs the VAR-Q package")
class TestQuantConfigInstallation(unittest.TestCase):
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
                    stage.forward(SimpleNamespace(), _server_args(varq=varq))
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

    def test_invalid_configs_are_rejected(self):
        cases = [
            ("quant_method", ("NOT_A_METHOD",), "quant_method"),
            (
                "compression_ratio",
                (float("inf"), float("-inf"), float("nan"), 0.0, -1.0),
                "finite positive",
            ),
        ]
        cases += [
            (field, (float("nan"), float("inf"), 1.5, True, "4", -1), field)
            for field in ("max_scale_seq_len", "keep_recent_chunks", "sink_keep_chunks")
        ]
        for field, values, pattern in cases:
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, pattern):
                        VARQArgs(bits=4, **{field: value}).validate()
        assert _quant(keep_recent=3).keep_recent_chunks == 3
        with self.assertRaisesRegex(ValueError, "NaN|keep_recent_chunks"):
            _quant(keep_recent=float("nan"))
        # The flat path must validate the raw value, not int()/bool() it.
        for key, value, pattern in (
            ("keep_recent", 1.5, "keep_recent_chunks"),
            ("keep_recent", True, "keep_recent_chunks"),
            ("max_scale_seq_len", 2.5, "max_scale_seq_len"),
            ("sink_keep", -0.5, "sink_keep_chunks"),
            ("pack_to_int32", 2, "pack_to_int32"),
            ("sink", "1", "sink"),
            ("compression_ratio", "x", "finite positive"),
        ):
            with (
                self.subTest(flat=key, value=value),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                VARQArgs.from_dict(
                    {"kv_cache_varq": "int4", f"kv_cache_varq_{key}": value}
                )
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

    def _check_pipeline(self, stages, *, qvg=None, varq=None):
        stub = _stub(
            WanCausalDMDPipeline,
            server_args=_server_args(qvg=qvg, varq=varq),
            _stages=stages,
            deployment_plan=None,
        )
        stub._reject_unsupported_kv_cache_quantization()

    def test_pipeline_without_supporting_stage_rejects_quantizer(self):
        enabled = _quant()
        plain_denoiser, inherited_false = (
            _stub(DenoisingStage),
            _stub(CausalStage),
        )
        for stage in (plain_denoiser, inherited_false):
            with self.assertRaisesRegex(ValueError, "VAR-Q KV-cache quantization"):
                self._check_pipeline([stage], varq=enabled)
        with self.assertRaisesRegex(ValueError, "QVG KV-cache quantization"):
            self._check_pipeline(
                [plain_denoiser],
                qvg=QVGArgs.from_dict({"kv_cache_quant": "int4"}),
            )
        self._check_pipeline([SimpleNamespace()], varq=enabled)
        self._check_pipeline([], varq=enabled)
        self._check_pipeline([plain_denoiser], varq=VARQArgs())
        self._check_pipeline([_stub(WanStage)], varq=enabled)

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


@unittest.skipUnless(_HAS_VARQ, "needs the VAR-Q package")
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
        enabled = _quant()
        caches = self._alloc(self._stage(QVGArgs(), enabled))
        assert all((type(c) is VARQPackedCausalKVCache for c in caches))
        assert all((c.q is enabled for c in caches))
        qvg = QVGArgs.from_dict({"kv_cache_quant": "int4"})
        caches = self._alloc(self._stage(qvg, VARQArgs()))
        assert all((type(c) is QVGPackedCausalKVCache for c in caches))

    def test_packed_rejects_global_sink_and_growth(self):
        stage = self._stage(QVGArgs(), _quant())
        for kwargs in ({"global_sink_tokens": 4}, {"allow_growth": True}):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(
                    NotImplementedError, "global sinks or cache growth"
                ):
                    self._alloc(stage, **kwargs)
        # Grouped scales are batch-1 only on the pinned codec (contiguous
        # CUDA dequant); the default grouping accepts any batch.
        with self.assertRaisesRegex(ValueError, "batch_size 1 only"):
            _packed(2, 16, 2, 4, 0, "cpu", _quant(max_scale_seq_len=16))
        _packed(2, 16, 2, 4, 0, "cpu", _quant())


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
