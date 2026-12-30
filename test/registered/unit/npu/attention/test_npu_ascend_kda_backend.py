"""Unit tests for the Ascend KDA linear attention backend and kernels."""

import sys
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.srt.environ import envs
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_kda_backend as kda_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (  # noqa: E402
    AscendKDAAttnBackend,
    _AscendKDAExtendKernel,
)
from sglang.srt.layers.attention.linear.kda_backend import (  # noqa: E402
    KDAAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


class _Dispatcher:
    def __init__(self, packed=False):
        self.supports_packed_decode = packed
        self.decode = MagicMock(return_value=torch.zeros(6, 2, 4))
        self.packed_decode = MagicMock(return_value=torch.zeros(2, 2, 4))
        self.extend = MagicMock(return_value=torch.zeros(6, 2, 4))
        self.extend_kernel = MagicMock()
        self.extend_kernel.flash_kda = None


def _make_layer(**overrides) -> Any:
    layer = SimpleNamespace(
        layer_id=0,
        conv_weights=torch.randn(24, 4),
        bias=torch.randn(24),
        q_dim=8,
        k_dim=8,
        v_dim=8,
        num_q_heads=2,
        head_q_dim=4,
        num_k_heads=2,
        head_k_dim=4,
        num_v_heads=2,
        head_v_dim=4,
        A_log=torch.randn(2),
        dt_bias=torch.randn(2),
        lower_bound=None,
    )
    for key, value in overrides.items():
        setattr(layer, key, value)
    return layer


def _make_layer_cache():
    return SimpleNamespace(
        conv=[torch.zeros(4, 4, 24)],
        temporal=torch.zeros(4, 2, 4, 4),
        intermediate_ssm=torch.zeros(4, 1, 3, 2, 4, 4),
        # ReplaySSM buffers passed straight through by packed decode.
        replayssm_d=torch.zeros(4, 2, 4),
        replayssm_k=torch.zeros(4, 2, 4),
        replayssm_g=torch.zeros(4, 2),
    )


def _make_metadata(**overrides) -> Any:
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        mamba_cache_indices=torch.tensor([0, 1], dtype=torch.int32),
        has_mamba_track_mask=False,
        track_conv_indices=None,
        conv_states_mask_indices=None,
        track_ssm_h_src=None,
    )
    for key, value in overrides.items():
        setattr(metadata, key, value)
    return metadata


def _make_backend(dispatcher=None, layer_cache=None):
    backend = object.__new__(AscendKDAAttnBackend)
    backend.kernel_dispatcher = dispatcher or _Dispatcher()
    backend.forward_metadata = _make_metadata()
    backend.verify_intermediate_state_indices = torch.arange(8, dtype=torch.int32)
    backend.conv_states_shape = torch.Size((4, 24, 4))
    backend.state_layer_cache = MagicMock(
        return_value=layer_cache or _make_layer_cache()
    )
    backend.track_mamba_state_decode = MagicMock()
    backend._track_mamba_state_extend = MagicMock()
    return backend


class TestInit(CustomTestCase):
    def test_conv_shape_is_transposed_and_extend_kernel_installed(self):
        conv = torch.zeros(2, 3, 5)
        dispatcher = _Dispatcher()
        model_runner: Any = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                mamba_pool=SimpleNamespace(
                    mamba_cache=SimpleNamespace(conv=[conv]),
                )
            )
        )

        def _base_init(self, model_runner):
            self.kernel_dispatcher = dispatcher

        with (
            patch.object(KDAAttnBackend, "__init__", _base_init),
            envs.SGLANG_NPU_USE_CANN_RECURRENT_KDA.override(False),
        ):
            backend = AscendKDAAttnBackend(model_runner)

        self.assertFalse(envs.SGLANG_NPU_USE_CANN_RECURRENT_KDA.default)
        self.assertEqual(backend.conv_states_shape, torch.Size((2, 5, 3)))
        self.assertIsInstance(
            backend.kernel_dispatcher.extend_kernel, _AscendKDAExtendKernel
        )
        self.assertIsNone(backend._cann_recurrent_kda)

    def test_cann_recurrent_kda_opt_in_resolves_in_init(self):
        conv = torch.zeros(2, 3, 5)
        dispatcher = _Dispatcher()
        model_runner: Any = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                mamba_pool=SimpleNamespace(
                    mamba_cache=SimpleNamespace(conv=[conv]),
                )
            )
        )
        fake_op = MagicMock()

        def _base_init(self, model_runner):
            self.kernel_dispatcher = dispatcher

        with (
            patch.object(KDAAttnBackend, "__init__", _base_init),
            envs.SGLANG_NPU_USE_CANN_RECURRENT_KDA.override(True),
            patch.object(
                kda_mod, "_resolve_cann_recurrent_kda", return_value=fake_op
            ) as resolve_mock,
        ):
            backend = AscendKDAAttnBackend(model_runner)

        resolve_mock.assert_called_once()
        self.assertIs(backend._cann_recurrent_kda, fake_op)

    def test_resolve_cann_recurrent_kda_skips_import_off_arch35(self):
        real_import = __import__

        def _forbid_cann_import(name, *args, **kwargs):
            if name.startswith("cann_ops_transformer"):
                raise AssertionError("must not import cann_ops_transformer off arch35")
            return real_import(name, *args, **kwargs)

        with (
            patch.object(kda_mod, "is_npu_arch35", return_value=False),
            patch("builtins.__import__", side_effect=_forbid_cann_import),
        ):
            self.assertIsNone(kda_mod._resolve_cann_recurrent_kda())

    def test_resolve_cann_recurrent_kda_prefers_sgl_kernel_then_cann_ops(self):
        sgl_op = MagicMock(name="sgl_recurrent_kda")
        cann_op = MagicMock(name="cann_recurrent_kda")
        fake_sgl_kda = types.ModuleType("sgl_kernel_npu.operators.attention.kda")
        fake_sgl_kda.recurrent_kda = sgl_op
        with (
            patch.object(kda_mod, "is_npu_arch35", return_value=True),
            patch.dict(
                sys.modules,
                {"sgl_kernel_npu.operators.attention.kda": fake_sgl_kda},
            ),
        ):
            self.assertIs(kda_mod._resolve_cann_recurrent_kda(), sgl_op)

        empty_sgl_kda = types.ModuleType("sgl_kernel_npu.operators.attention.kda")
        fake_cann_pkg = types.ModuleType("cann_ops_transformer")
        fake_cann_ops = types.ModuleType("cann_ops_transformer.ops")
        fake_cann_ops.recurrent_kda = cann_op
        fake_cann_pkg.ops = fake_cann_ops
        with (
            patch.object(kda_mod, "is_npu_arch35", return_value=True),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu.operators.attention.kda": empty_sgl_kda,
                    "cann_ops_transformer": fake_cann_pkg,
                    "cann_ops_transformer.ops": fake_cann_ops,
                },
            ),
        ):
            self.assertIs(kda_mod._resolve_cann_recurrent_kda(), cann_op)

        with (
            patch.object(kda_mod, "is_npu_arch35", return_value=True),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu.operators.attention.kda": empty_sgl_kda,
                    "cann_ops_transformer": None,
                    "cann_ops_transformer.ops": None,
                },
            ),
        ):
            self.assertIsNone(kda_mod._resolve_cann_recurrent_kda())


class TestGetConvWeightsT(CustomTestCase):
    def test_transposes_and_casts_once(self):
        backend = _make_backend()
        layer = _make_layer()
        first = backend._get_conv_weights_t(layer, torch.bfloat16)
        second = backend._get_conv_weights_t(layer, torch.bfloat16)
        self.assertIs(first, second)
        self.assertEqual(first.shape, (4, 24))
        self.assertEqual(first.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(first, layer.conv_weights.transpose(0, 1).bfloat16())
        )


class TestForwardDecode(CustomTestCase):
    def test_packed_decode_branch(self):
        dispatcher = _Dispatcher(packed=True)
        backend = _make_backend(dispatcher)
        layer = _make_layer()
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(2, 24))
        ):
            out = backend.forward_decode(
                layer,
                SimpleNamespace(batch_size=2),
                torch.zeros(2, 24),
                torch.zeros(2),
                torch.zeros(2),
            )
        self.assertEqual(out.shape, (2, 2, 4))
        kwargs = dispatcher.packed_decode.call_args.kwargs
        self.assertEqual(kwargs["num_v_heads"], 2)
        self.assertEqual(kwargs["head_v_dim"], 4)
        backend.track_mamba_state_decode.assert_called_once()
        # The layer id is forwarded for the fused per-layer track launch.
        self.assertEqual(
            backend.track_mamba_state_decode.call_args.args[-1],
            layer.layer_id,
        )

    def test_packed_decode_requires_one_token_per_sequence(self):
        dispatcher = _Dispatcher(packed=True)
        backend = _make_backend(dispatcher)
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(3, 24))
            ),
            self.assertRaises(AssertionError),
        ):
            backend.forward_decode(
                _make_layer(),
                SimpleNamespace(batch_size=2),
                torch.zeros(3, 24),
                torch.zeros(3),
                torch.zeros(3),
            )

    def test_unpacked_decode_splits_and_views(self):
        dispatcher = _Dispatcher(packed=False)
        backend = _make_backend(dispatcher)
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(2, 24))
        ):
            out = backend.forward_decode(
                _make_layer(),
                SimpleNamespace(batch_size=2),
                torch.zeros(2, 24),
                torch.zeros(2),
                torch.zeros(2),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        kwargs = dispatcher.decode.call_args.kwargs
        self.assertEqual(kwargs["q"].shape, (1, 2, 2, 4))
        self.assertEqual(kwargs["k"].shape, (1, 2, 2, 4))

    def _cann_setup(
        self,
        *,
        num_tokens: int = 2,
        num_k_heads: int = 2,
        num_v_heads: int = 2,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        qkv_dtype: torch.dtype = torch.bfloat16,
        state_dtype: torch.dtype = torch.bfloat16,
        lower_bound: Any = -5.0,
        dt_bias: Any = "default",
        a_log: Any = "default",
        transpose_state: bool = False,
        query_start_loc: Any = None,
        cache_indices: Any = None,
    ):
        q_dim = num_k_heads * head_k_dim
        k_dim = num_k_heads * head_k_dim
        v_dim = num_v_heads * head_v_dim
        qkv_dim = q_dim + k_dim + v_dim
        if dt_bias == "default":
            dt_bias = torch.randn(num_v_heads * head_k_dim, dtype=torch.float32)
        if a_log == "default":
            a_log = torch.randn(1, 1, num_v_heads, 1, dtype=torch.float32)
        layer = _make_layer(
            conv_weights=torch.randn(qkv_dim, 4, dtype=torch.float32),
            bias=None,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            num_q_heads=num_k_heads,
            head_q_dim=head_k_dim,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
        )
        temporal = torch.zeros(
            4, num_v_heads, head_v_dim, head_k_dim, dtype=state_dtype
        )
        if transpose_state:
            temporal = temporal.transpose(-1, -2)
        cache = SimpleNamespace(
            conv=[torch.zeros(4, 4, qkv_dim, dtype=qkv_dtype)],
            temporal=temporal,
            intermediate_ssm=None,
            replayssm_d=None,
            replayssm_k=None,
            replayssm_g=None,
        )
        dispatcher = _Dispatcher(packed=False)
        backend = _make_backend(dispatcher, layer_cache=cache)
        backend.forward_metadata = _make_metadata(
            query_start_loc=(
                query_start_loc
                if query_start_loc is not None
                else torch.arange(0, num_tokens + 1, dtype=torch.int32)
            ),
            mamba_cache_indices=(
                cache_indices
                if cache_indices is not None
                else torch.arange(num_tokens, dtype=torch.int32)
            ),
        )
        qkv = torch.randn(num_tokens, qkv_dim, dtype=qkv_dtype)
        a = torch.randn(num_tokens, num_v_heads * head_k_dim, dtype=qkv_dtype)
        b = torch.randn(1, num_tokens, num_v_heads, dtype=qkv_dtype)
        return backend, dispatcher, layer, cache, qkv, a, b

    def test_cann_recurrent_kda_dispatches_with_expected_args(self):
        backend, dispatcher, layer, cache, qkv, a, b = self._cann_setup(
            num_tokens=2, num_k_heads=2, num_v_heads=4, lower_bound=-5.0
        )
        expected_out = torch.ones(1, 2, 4, 128, dtype=torch.bfloat16)
        fake_op = MagicMock(return_value=(expected_out.clone(), None))
        backend._cann_recurrent_kda = fake_op

        with patch.object(kda_mod, "causal_conv1d", MagicMock(return_value=qkv)):
            out = backend.forward_decode(
                layer, SimpleNamespace(batch_size=2), qkv, a, b
            )

        dispatcher.decode.assert_not_called()
        fake_op.assert_called_once()
        args = fake_op.call_args.args
        kwargs = fake_op.call_args.kwargs
        self.assertEqual(args[0].shape, (1, 2, 2, 128))
        self.assertEqual(args[1].shape, (1, 2, 2, 128))
        self.assertEqual(args[2].shape, (1, 2, 4, 128))
        self.assertEqual(args[3].shape, (1, 2, 4, 128))
        self.assertTrue(args[3].is_contiguous())
        self.assertEqual(args[4].shape, (1, 2, 4))
        self.assertTrue(args[4].is_contiguous())
        self.assertIs(args[5], cache.temporal)
        self.assertEqual(kwargs["layout"], "BSND")
        self.assertAlmostEqual(kwargs["scale"], 128**-0.5)
        self.assertFalse(kwargs["output_final_state"])
        self.assertTrue(kwargs["inplace_final_state"])
        self.assertTrue(kwargs["use_qk_l2norm_in_kernel"])
        self.assertTrue(kwargs["use_gate_in_kernel"])
        self.assertTrue(kwargs["use_beta_sigmoid_in_kernel"])
        self.assertTrue(kwargs["safe_gate"])
        self.assertEqual(kwargs["lower_bound"], -5.0)
        self.assertTrue(kwargs["state_v_first"])
        self.assertEqual(kwargs["A_log"].shape, (4,))
        self.assertEqual(kwargs["dt_bias"].shape, (4 * 128,))
        torch.testing.assert_close(out, expected_out, rtol=0, atol=0)

    def test_cann_recurrent_kda_supports_none_lower_bound_and_dt_bias(self):
        backend, dispatcher, layer, _, qkv, a, b = self._cann_setup(
            state_dtype=torch.float32, lower_bound=None, dt_bias=None
        )
        fake_op = MagicMock(
            return_value=(torch.ones(1, 2, 2, 128, dtype=torch.bfloat16), None)
        )
        backend._cann_recurrent_kda = fake_op

        with patch.object(kda_mod, "causal_conv1d", MagicMock(return_value=qkv)):
            backend.forward_decode(layer, SimpleNamespace(batch_size=2), qkv, a, b)

        dispatcher.decode.assert_not_called()
        kwargs = fake_op.call_args.kwargs
        self.assertFalse(kwargs["safe_gate"])
        self.assertIsNone(kwargs["lower_bound"])
        self.assertIsNone(kwargs["dt_bias"])

    def test_cann_recurrent_kda_zeros_padded_tail_and_resets_mask_in_graph(self):
        qsl = torch.tensor([0, 1, 2, 2], dtype=torch.int32)
        slots = torch.tensor([1, 3, -1], dtype=torch.int32)
        backend, _, layer, _, qkv, a, b = self._cann_setup(
            num_tokens=3, query_start_loc=qsl, cache_indices=slots
        )

        def _fake_recurrent(*args, **kwargs):
            # Simulate aclnnRecurrentKda leaving padding tail rows uninitialized (NaN).
            raw = torch.full((1, 3, 2, 128), 1.5, dtype=torch.bfloat16)
            raw[:, 2:].fill_(float("nan"))
            return raw, None

        backend._cann_recurrent_kda = MagicMock(side_effect=_fake_recurrent)
        with patch.object(kda_mod, "causal_conv1d", MagicMock(return_value=qkv)):
            out0 = backend.forward_decode(
                layer, SimpleNamespace(batch_size=3), qkv, a, b
            )
            cached_first = backend.forward_metadata.ascend_kda_decode_pad_mask[3]
            out1 = backend.forward_decode(
                layer, SimpleNamespace(batch_size=3), qkv, a, b
            )
            cached_second = backend.forward_metadata.ascend_kda_decode_pad_mask[3]

        self.assertIs(cached_first, cached_second)
        for out in (out0, out1):
            self.assertTrue(out.isfinite().all().item())
            torch.testing.assert_close(
                out[:, :2], torch.full((1, 2, 2, 128), 1.5, dtype=torch.bfloat16)
            )
            torch.testing.assert_close(
                out[:, 2:], torch.zeros((1, 1, 2, 128), dtype=torch.bfloat16)
            )

        # In-place query_start_loc update invalidates the cached pad mask.
        qsl.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int32))
        with patch.object(kda_mod, "causal_conv1d", MagicMock(return_value=qkv)):
            out2 = backend.forward_decode(
                layer, SimpleNamespace(batch_size=3), qkv, a, b
            )
        self.assertIsNot(
            backend.forward_metadata.ascend_kda_decode_pad_mask[3], cached_first
        )
        torch.testing.assert_close(
            out2[:, 1:], torch.zeros((1, 2, 2, 128), dtype=torch.bfloat16)
        )

        # Replacing query_start_loc with a different tensor object also invalidates
        # without triggering multi-element tensor boolean comparison.
        backend.forward_metadata.query_start_loc = torch.tensor(
            [0, 1, 2, 3], dtype=torch.int32
        )
        with patch.object(kda_mod, "causal_conv1d", MagicMock(return_value=qkv)):
            out3 = backend.forward_decode(
                layer, SimpleNamespace(batch_size=3), qkv, a, b
            )
        torch.testing.assert_close(
            out3[:, :2], torch.full((1, 2, 2, 128), 1.5, dtype=torch.bfloat16)
        )
        self.assertTrue(out3[:, 2:].isnan().all().item())

        with patch.object(KDAAttnBackend, "init_forward_metadata_in_graph"):
            backend.init_forward_metadata_in_graph(SimpleNamespace())
        self.assertIsNone(backend.forward_metadata.ascend_kda_decode_pad_mask)

    def test_cann_recurrent_kda_falls_back_on_unsupported_inputs(self):
        cases = (
            ("fp16_qkv", dict(qkv_dtype=torch.float16)),
            ("fp16_state", dict(state_dtype=torch.float16)),
            ("transposed_state", dict(transpose_state=True)),
            ("lower_bound_below_min", dict(lower_bound=-5.5)),
            ("lower_bound_zero", dict(lower_bound=0.0)),
            ("unsupported_head_v_dim", dict(head_v_dim=256)),
            ("missing_a_log", dict(a_log=None)),
            (
                "non_fp32_dt_bias",
                dict(dt_bias=torch.randn(2 * 128, dtype=torch.bfloat16)),
            ),
            (
                "multi_token_qsl",
                dict(
                    num_tokens=2,
                    query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
                ),
            ),
            (
                "short_cache_indices",
                dict(
                    num_tokens=2,
                    cache_indices=torch.tensor([0], dtype=torch.int32),
                ),
            ),
        )
        for name, overrides in cases:
            with self.subTest(case=name):
                backend, dispatcher, layer, _, qkv, a, b = self._cann_setup(**overrides)
                fake_op = MagicMock()
                backend._cann_recurrent_kda = fake_op
                with patch.object(
                    kda_mod, "causal_conv1d", MagicMock(return_value=qkv)
                ):
                    backend.forward_decode(
                        layer, SimpleNamespace(batch_size=qkv.shape[0]), qkv, a, b
                    )
                fake_op.assert_not_called()
                dispatcher.decode.assert_called_once()


class TestForwardExtend(CustomTestCase):
    def _forward_batch(self, mode, **overrides) -> Any:
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            extend_prefix_lens=torch.tensor([0, 1]),
            extend_seq_lens_cpu=[3, 3],
            tbo_parent_token_range=None,
        )
        for key, value in overrides.items():
            setattr(forward_batch, key, value)
        return forward_batch

    def test_target_verify_delegates(self):
        backend = _make_backend()
        backend._forward_target_verify = MagicMock(return_value="verify_out")
        out = backend.forward_extend(
            _make_layer(),
            self._forward_batch(ForwardMode.TARGET_VERIFY),
            torch.zeros(6, 24),
            torch.zeros(6),
            torch.zeros(6),
        )
        self.assertEqual(out, "verify_out")
        backend._forward_target_verify.assert_called_once()

    def test_missing_prefix_lens_raises(self):
        backend = _make_backend()
        forward_batch = self._forward_batch(ForwardMode.EXTEND, extend_prefix_lens=None)
        with self.assertRaises(RuntimeError):
            backend.forward_extend(
                _make_layer(),
                forward_batch,
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )

    def test_prefill_without_track(self):
        backend = _make_backend()
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ) as conv,
        ):
            out = backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        self.assertEqual(conv.call_args.kwargs["run_mode"], 0)
        backend._track_mamba_state_extend.assert_not_called()

    def test_prefill_with_track_returns_states(self):
        backend = _make_backend()
        backend.forward_metadata = _make_metadata(
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
            conv_states_mask_indices=torch.tensor([0, 1]),
        )
        backend.kernel_dispatcher.extend.return_value = (
            torch.zeros(6, 2, 4),
            torch.zeros(2, 2, 4, 4),
        )
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
        ):
            out = backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        kwargs = backend.kernel_dispatcher.extend.call_args.kwargs
        self.assertTrue(kwargs["return_intermediate_states"])
        backend._track_mamba_state_extend.assert_called_once()


class TestForwardTargetVerify(CustomTestCase):
    def _backend(self, include_intermediate: bool = True):
        layer_cache = _make_layer_cache()
        layer_cache.intermediate_ssm = MagicMock() if include_intermediate else None
        backend = _make_backend(layer_cache=layer_cache)
        return backend

    def _forward_batch(self, ragged_layout=None) -> Any:
        return SimpleNamespace(
            spec_info=SimpleNamespace(draft_token_num=3),
            ragged_verify_layout=ragged_layout,
        )

    def _patches(self, out):
        return (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
            ),
            patch.object(kda_mod, "kda_target_verify", MagicMock(return_value=out)),
        )

    def test_missing_intermediate_state_raises(self):
        backend = self._backend(include_intermediate=False)
        with self.assertRaises(RuntimeError):
            backend._forward_target_verify(
                _make_layer(),
                self._forward_batch(),
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )

    def test_dense_layout_returns_kernel_output(self):
        backend = self._backend()
        out = torch.zeros(1, 6, 2, 4)
        p1, p2, p3 = self._patches(out)
        with p1, p2, p3 as kernel:
            result = backend._forward_target_verify(
                _make_layer(),
                self._forward_batch(),
                torch.zeros(6, 24),
                # 3D gate exercises the unflatten branch.
                torch.zeros(1, 6, 8),
                torch.zeros(6, 8),
            )
        self.assertIs(result, out)
        kwargs = kernel.call_args.kwargs
        self.assertTrue(kwargs["gates_are_preactivated"])
        self.assertEqual(kwargs["cache_steps"], 3)

    def test_ragged_layout_gathers_dense_indices(self):
        backend = self._backend()
        out = torch.zeros(1, 6, 2, 4)
        indices = torch.tensor([0, 1, 2, 3, 4, 5])
        p1, p2, p3 = self._patches(out)
        with (
            p1,
            p2,
            p3,
            patch.object(
                kda_mod,
                "ragged_verify_dense_scatter_indices",
                MagicMock(return_value=indices),
            ),
        ):
            result = backend._forward_target_verify(
                _make_layer(),
                self._forward_batch(ragged_layout="layout"),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertEqual(result.shape, (1, 6, 2, 4))
        self.assertTrue(torch.equal(result, torch.zeros(1, 6, 2, 4)))


class TestAscendKDAExtendKernel(CustomTestCase):
    def _kernel_inputs(self, num_sequences=2, seq_len=6, heads=2, dim=4):
        q = torch.randn(1, seq_len, heads, dim)
        k = torch.randn(1, seq_len, heads, dim)
        v = torch.randn(1, seq_len, heads, dim)
        g = torch.randn(1, seq_len, heads * dim)
        beta = torch.zeros(1, seq_len, heads)
        ssm_states = torch.zeros(4, heads, dim, dim)
        return q, k, v, g, beta, ssm_states, num_sequences

    def _run(self, cache_indices, return_intermediate_states, layer_states=None):
        (
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            num_sequences,
        ) = self._kernel_inputs()
        if layer_states is not None:
            ssm_states = layer_states
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4, device=ssm_states.device)
        chunk_states = torch.zeros(2, 2, 4, 4)
        outputs = [out, final_state] + [None] * 8 + [chunk_states]
        query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
        with (
            patch.object(
                kda_mod, "fused_kda_gate", return_value=torch.randn_like(q)
            ) as gate,
            patch.object(kda_mod, "l2norm_fwd", MagicMock(side_effect=lambda t: t)),
            patch.object(
                kda_mod, "chunk_kda_fwd", MagicMock(return_value=outputs)
            ) as fwd,
        ):
            result = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=return_intermediate_states,
            )
        return result, fwd, ssm_states, gate

    def test_extend_gathers_from_later_layer_view(self):
        device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
        original = torch.arange(3 * 4 * 2 * 4 * 4).reshape(3, 4, 2, 4, 4).bfloat16()
        pool = original.to(device, copy=True)
        indices = torch.tensor([3, -1], device=device, dtype=torch.int32)
        _, fwd, _, _ = self._run(indices, False, layer_states=pool[2])
        torch.testing.assert_close(
            fwd.call_args.kwargs["initial_state"].cpu(), original[2, [3, 0]].float()
        )
        original[2, 3].fill_(1)
        torch.testing.assert_close(pool.cpu(), original)

    def test_extend_scatters_final_state_and_returns_out(self):
        result, fwd, ssm_states, gate = self._run(
            torch.tensor([1, 2], dtype=torch.int32), False
        )
        self.assertEqual(gate.call_args.args[0].shape, (1, 6, 8))
        self.assertIs(fwd.call_args.args[3], gate.return_value)
        torch.testing.assert_close(fwd.call_args.args[4], torch.full((1, 6, 2), 0.5))

        out = result
        self.assertEqual(out.shape, (6, 2, 4))
        kwargs = fwd.call_args.kwargs
        self.assertEqual(kwargs["cu_seqlens"].dtype, torch.int64)
        self.assertEqual(kwargs["layout"], "BSND")
        self.assertFalse(kwargs["output_h"])
        # Both slots were written back.
        self.assertTrue(torch.equal(ssm_states[1], torch.ones(2, 4, 4)))
        self.assertTrue(torch.equal(ssm_states[0], torch.zeros(2, 4, 4)))

    def test_extend_skips_padded_slot_and_returns_states(self):
        result, fwd, ssm_states, _ = self._run(
            torch.tensor([1, -1], dtype=torch.int32), True
        )
        out, chunk_states = result
        self.assertEqual(out.shape, (6, 2, 4))
        self.assertEqual(chunk_states.shape, (2, 2, 4, 4))
        self.assertTrue(fwd.call_args.kwargs["output_h"])
        # The -1 padded row is gathered from slot 0 but never written back.
        self.assertTrue(torch.equal(ssm_states[2], torch.zeros(2, 4, 4)))


class TestScatterHelpers(CustomTestCase):
    def test_scatter_tokens_to_dense(self):
        value = torch.tensor([[1.0], [2.0], [3.0]])
        indices = torch.tensor([2, 0, 1])
        dense = AscendKDAAttnBackend._scatter_tokens_to_dense(value, indices, 3)
        self.assertEqual(dense.shape, (3, 1))
        self.assertTrue(torch.equal(dense[:, 0], torch.tensor([2.0, 3.0, 1.0])))

    def test_scatter_gate_squeezes_leading_singleton(self):
        value = torch.tensor([[1.0, 2.0, 3.0]])
        indices = torch.tensor([1, 0, 2])
        dense = AscendKDAAttnBackend._scatter_gate_to_dense(value, indices, 3)
        self.assertEqual(dense.shape, (1, 3))
        self.assertTrue(torch.equal(dense, torch.tensor([[2.0, 1.0, 3.0]])))

    def test_scatter_gate_keeps_unbatched_shape(self):
        value = torch.tensor([1.0, 2.0, 3.0])
        indices = torch.tensor([0, 1, 2])
        dense = AscendKDAAttnBackend._scatter_gate_to_dense(value, indices, 3)
        self.assertEqual(dense.shape, (3,))
        self.assertTrue(torch.equal(dense, value))


if __name__ == "__main__":
    unittest.main()
