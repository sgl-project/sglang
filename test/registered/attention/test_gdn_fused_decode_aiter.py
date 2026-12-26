# SPDX-License-Identifier: Apache-2.0

"""Tests for the AITER fused Qwen3-Next GDN decode integration.

The integration is a capability, not a mode: every gate must degrade to the
existing unfused chain rather than raise. These tests pin that, and they pin it
without needing a GPU or AITER for the cases that matter most -- the ones where
the fused path must decline.

The kernel's numerics are covered in AITER's own op tests; what is tested here
is SGLang's side of the contract: the probe, the attempt-and-verify handoff
between the model and the backend, and -- on a device -- that a declined
handoff is the stock chain and a consumed one agrees with it.
"""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.kernels.ops.attention.linear import gdn_fused_decode_aiter as adapter
from sglang.kernels.ops.mamba.causal_conv1d_triton import PAD_SLOT_ID
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen3_next
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# AMD only. The op under test is gfx950, so mi35x is the suite where the
# device-dependent class runs rather than skips. No register_cuda_ci: the fused
# path is unreachable off ROCm by construction.
register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")

_ENV = "SGLANG_QWEN3_NEXT_GDN_FUSED_BACKEND"

# The Qwen3-Next GDN shape at TP4: four key heads, eight value heads, dim 128.
_KH, _VH, _D, _CONV_WIDTH = 4, 8, 128, 4
_GROUP = 2 * _D + 2 * (_VH // _KH) * _D
_CHANNELS = 2 * _KH * _D + _VH * _D
_EPS = 1e-6
# Relative L2 error allowed between the fused kernel and the stock chain. The
# two round to bf16 at different points: across input seeds on gfx950 the error
# is at most 0.005 on the output and 0.001 on the fp32 recurrent state. A
# misread layout gives more than 1, a dropped state update more than 0.15.
_OUTPUT_RTOL, _STATE_RTOL = 0.02, 0.005


class TestGdnFusedDecodeAiterGating(CustomTestCase):
    """The opt-in and the capability probe."""

    def test_disabled_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(_ENV, None)
            self.assertFalse(adapter.enabled())
            self.assertFalse(adapter.available())

    def test_enabled_only_for_aiter_value(self):
        for value, expected in (
            ("aiter", True),
            ("AITER", True),
            ("triton", False),
            ("", False),
            ("1", False),
        ):
            with mock.patch.dict(os.environ, {_ENV: value}):
                self.assertEqual(adapter.enabled(), expected, f"value={value!r}")

    def test_unavailable_when_not_hip(self):
        with (
            mock.patch.dict(os.environ, {_ENV: "aiter"}),
            mock.patch.object(adapter, "is_hip", return_value=False),
        ):
            self.assertFalse(adapter.available())

    def test_unavailable_when_aiter_missing(self):
        with (
            mock.patch.dict(os.environ, {_ENV: "aiter"}),
            mock.patch.object(adapter, "_ops", return_value=(None, None)),
        ):
            self.assertFalse(adapter.available())


class TestGdnFusedDecodeAiterCoverage(CustomTestCase):
    """covered() must decline, with a reason, rather than raise."""

    @staticmethod
    def _args(**over):
        base = dict(
            projected_qkvz=torch.empty(0),
            projected_ba=torch.empty(0),
            conv_state=torch.empty(0),
            ssm_state=torch.empty(0),
            state_indices=torch.empty(0),
            conv_weight=torch.empty(0),
            conv_bias=torch.empty(0),
            A_log=torch.empty(0),
            dt_bias=torch.empty(0),
            norm_weight=torch.empty(0),
            activation="silu",
            quant_dtype=None,
        )
        base.update(over)
        return base

    def test_declines_non_silu_activation(self):
        """The kernel fuses a SiLU conv activation; anything else is wrong numerics.

        AITER's predicate cannot see the activation, so it must be checked on
        the SGLang side.
        """
        for activation in ("gelu", "relu", None):
            ok, reason = adapter.covered(**self._args(activation=activation))
            self.assertFalse(ok, f"activation={activation!r} must decline")
            self.assertIn("SiLU", reason)

    def test_declines_without_conv_bias(self):
        ok, reason = adapter.covered(**self._args(conv_bias=None))
        self.assertFalse(ok)
        self.assertIn("bias", reason.lower())

    def test_declines_when_aiter_unavailable(self):
        with mock.patch.object(adapter, "_ops", return_value=(None, None)):
            ok, reason = adapter.covered(**self._args())
            self.assertFalse(ok)
            self.assertIn("unavailable", reason)

    def test_declines_empty_batch(self):
        """An empty decode batch is left to the stock chain, never launched."""
        supported = mock.Mock(return_value=(True, ""))
        with mock.patch.object(adapter, "_ops", return_value=(mock.Mock(), supported)):
            ok, reason = adapter.covered(
                **self._args(projected_qkvz=torch.empty(0, _KH * _GROUP))
            )
        self.assertFalse(ok)
        self.assertIn("empty", reason)
        supported.assert_not_called()

    def test_reason_is_non_empty_on_every_decline(self):
        """A decline is logged once by the caller; an empty reason is useless."""
        ok, reason = adapter.covered(**self._args(activation="gelu"))
        self.assertFalse(ok)
        self.assertTrue(reason.strip())


class TestGdnFusedDecodeAiterOutputGate(CustomTestCase):
    """The static gate must reject any output gate other than SiLU.

    Shape alone is not enough: GigaChat 3.5 reuses Qwen3GatedDeltaNet with the
    Qwen3-Next GDN shape and a sigmoid output gate.
    """

    def test_accepts_silu_gate(self):
        for gate, act in (("silu", "silu"), ("swish", "silu"), (None, "silu")):
            self.assertTrue(adapter.output_gate_supported(gate, act), f"gate={gate!r}")

    def test_declines_sigmoid_gate(self):
        # GigaChat 3.5's default; the shape checks would let it through.
        self.assertFalse(adapter.output_gate_supported("sigmoid", "silu"))

    def test_unset_gate_resolves_to_hidden_act(self):
        """FusedRMSNormGated falls back to hidden_act when the gate is unset."""
        self.assertFalse(adapter.output_gate_supported(None, "gelu"))
        self.assertFalse(adapter.output_gate_supported(None, None))


class TestGdnFusedDecodeAiterBackendHandoff(CustomTestCase):
    """GDNAttnBackend consumes the Qwen3-Next handoff whole or not at all.

    Qwen3-Next's projections are interleaved per head group. A declined handoff
    must come back untouched, never fall into the tuple branch that unpacks
    Qwen3.5's contiguous layout.
    """

    def setUp(self):
        for patch in (
            mock.patch.object(GDNAttnBackend, "_aiter_gdn_reject_logged", False),
            mock.patch.object(GDNAttnBackend, "_aiter_gdn_engaged_logged", False),
            mock.patch.object(gdn_backend, "rank0_log"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        # Patched on the class, by name: a rename upstream must fail here, not
        # at the first fused decode.
        track = mock.patch.object(
            GDNAttnBackend, "track_mamba_state_decode", autospec=True
        )
        self.track = track.start()
        self.addCleanup(track.stop)

        self.conv = torch.arange(4 * 6 * 3, dtype=torch.float32).reshape(4, 6, 3)
        self.ssm = torch.arange(4 * 2 * 2 * 2, dtype=torch.float32).reshape(4, 2, 2, 2)
        self.cache_indices = torch.tensor([1, 2], dtype=torch.int32)
        self.projections = (torch.ones(2, 8), torch.ones(2, 4))
        self.batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=2)

    def _backend(self, replayssm_write_pos=None):
        backend = object.__new__(GDNAttnBackend)
        backend.pad_slot_id = PAD_SLOT_ID
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.arange(3),
            mamba_cache_indices=self.cache_indices,
            replayssm_write_pos=replayssm_write_pos,
        )
        cache = SimpleNamespace(
            conv=[self.conv],
            temporal=self.ssm,
            replayssm_d=None,
            replayssm_k=None,
            replayssm_g=None,
        )
        backend.state_layer_cache = lambda _layer_id: cache
        return backend

    @staticmethod
    def _layer(**over):
        layer = SimpleNamespace(
            layer_id=7,
            num_v_heads=2,
            head_k_dim=2,
            head_v_dim=2,
            conv_weights=torch.zeros(6, 4),
            bias=None,
            A_log=torch.zeros(2),
            dt_bias=torch.zeros(2),
            activation="silu",
            _gdn_onorm_args=(torch.ones(2), _EPS, torch.zeros(6)),
            _gdn_onorm_consumed=False,
        )
        layer.__dict__.update(over)
        return layer

    def _decode(self, backend, layer):
        qkvz, ba = self.projections
        return backend.forward_decode(layer, self.batch, (qkvz, ba), ba, ba)

    def _assert_handed_back(self, backend, layer, out, run):
        self.assertIsNone(out)
        self.assertFalse(layer._gdn_onorm_consumed)
        run.assert_not_called()
        self.track.assert_not_called()

    def test_declined_handoff_comes_back_untouched(self):
        backend, layer = self._backend(), self._layer()
        conv, ssm = self.conv.clone(), self.ssm.clone()
        with (
            mock.patch.object(adapter, "covered", return_value=(False, "forced")),
            mock.patch.object(adapter, "run") as run,
            # The backend imports the unpackers only on a GPU platform.
            mock.patch.object(
                gdn_backend,
                "can_use_fused_qkvzba_causal_conv1d_update_contiguous",
                create=True,
            ) as contiguous_conv,
            mock.patch.object(
                gdn_backend, "fused_qkvzba_split_reshape_cat_contiguous", create=True
            ) as contiguous_split,
            mock.patch.object(gdn_backend, "causal_conv1d_update") as conv_update,
        ):
            out = self._decode(backend, layer)

        self._assert_handed_back(backend, layer, out, run)
        # Neither Qwen3.5 unpacker, and no stock kernel, saw the tuple.
        contiguous_conv.assert_not_called()
        contiguous_split.assert_not_called()
        conv_update.assert_not_called()
        self.assertTrue(torch.equal(self.conv, conv))
        self.assertTrue(torch.equal(self.ssm, ssm))

    def test_replayssm_ring_takes_precedence(self):
        """An active decode ring owns the recurrent state; the kernel steps aside."""
        backend = self._backend(replayssm_write_pos=torch.zeros(2, dtype=torch.int32))
        layer = self._layer()
        with (
            mock.patch.object(adapter, "covered") as covered,
            mock.patch.object(adapter, "run") as run,
        ):
            out = self._decode(backend, layer)

        self._assert_handed_back(backend, layer, out, run)
        covered.assert_not_called()
        self.assertIn("ReplaySSM", gdn_backend.rank0_log.call_args.args[0])

    def test_consumed_handoff_tracks_all_layers_at_once(self):
        """The fused branch must pass the layer id, like the stock branch.

        Without it the prefix-cache tracker copies per layer instead of once,
        at the last layer, for all of them.
        """
        backend, layer = self._backend(), self._layer()
        fused = torch.full((2, 2, 2), 3.0)
        with (
            mock.patch.object(adapter, "covered", return_value=(True, "")),
            mock.patch.object(adapter, "run", return_value=(fused, None, None)) as run,
        ):
            out = self._decode(backend, layer)

        self.assertIs(out, fused)
        self.assertTrue(layer._gdn_onorm_consumed)
        self.assertIs(run.call_args.kwargs["state_indices"], self.cache_indices)
        self.track.assert_called_once_with(
            backend, self.batch, self.conv, self.ssm, self.cache_indices, layer.layer_id
        )

    def test_tuple_without_a_stash_is_not_the_handoff(self):
        """Qwen3.5 sends a tuple and no stash: the contiguous branch, as before."""

        class ReachedContiguousBranch(Exception):
            pass

        backend, layer = self._backend(), self._layer(_gdn_onorm_args=None)
        with (
            mock.patch.object(adapter, "covered") as covered,
            mock.patch.object(
                gdn_backend,
                "can_use_fused_qkvzba_causal_conv1d_update_contiguous",
                create=True,
                side_effect=ReachedContiguousBranch,
            ),
            self.assertRaises(ReachedContiguousBranch),
        ):
            self._decode(backend, layer)
        covered.assert_not_called()


class TestGdnFusedDecodeAiterModelHandoff(CustomTestCase):
    """Qwen3GatedDeltaNet.forward applies the output norm exactly once.

    A consumed handoff is already normed by the kernel; an unconsumed one runs
    the stock chain, split included, as if the opt-in were off.
    """

    _B, _HV, _V = 2, 2, 4

    def setUp(self):
        self.qkvz, self.ba = torch.ones(self._B, 6), torch.ones(self._B, 4)
        self.split = (
            torch.full((self._B, 6), 2.0),  # mixed_qkv
            torch.full((self._B, self._HV, self._V), 0.5),  # z
            torch.full((self._B, self._HV), 3.0),  # b
            torch.full((self._B, self._HV), 4.0),  # a
        )
        self.core = torch.arange(
            self._B * self._HV * self._V, dtype=torch.float32
        ).reshape(1, self._B, self._HV, self._V)
        self.fused = self.core.squeeze(0) + 100.0

        for patch in (
            mock.patch.object(qwen3_next, "_use_aiter", True),
            mock.patch.object(qwen3_next, "_is_cpu", False),
            mock.patch.object(
                qwen3_next, "fused_qkvzba_split_reshape_cat", return_value=self.split
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _forward(self, *, ready, consume, mode=ForwardMode.DECODE):
        """Run the layer; return its output, the attention calls, and the norm."""
        calls = []

        def attn(forward_batch, mixed_qkv, a, b):
            calls.append((mixed_qkv, a, b, attn._gdn_onorm_args))
            if isinstance(mixed_qkv, tuple):
                attn._gdn_onorm_consumed = consume
                return self.fused if consume else None
            return self.core

        attn._gdn_onorm_args = None
        norm = mock.Mock(side_effect=lambda core, z: core + z)
        module = SimpleNamespace(
            _forward_input_proj=lambda hidden_states: (self.qkvz, self.ba),
            _gdn_fused_decode_ready=ready,
            _gdn_fused_norm_weight=torch.ones(self._V),
            _gdn_fused_conv_bias=torch.zeros(6),
            layer_norm_epsilon=_EPS,
            num_k_heads=1,
            num_v_heads=self._HV,
            attn_tp_size=1,
            head_k_dim=1,
            head_v_dim=self._V,
            attn=attn,
            norm=norm,
            out_proj=lambda x: (x, None),
        )
        out = qwen3_next.Qwen3GatedDeltaNet.forward(
            module, None, SimpleNamespace(forward_mode=mode)
        )
        return out, calls, norm

    def test_consumed_handoff_skips_the_norm(self):
        out, calls, norm = self._forward(ready=True, consume=True)

        norm.assert_not_called()
        qwen3_next.fused_qkvzba_split_reshape_cat.assert_not_called()
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(out, self.fused.reshape(self._B, -1)))

    def test_declined_handoff_is_the_stock_chain(self):
        stock, stock_calls, stock_norm = self._forward(ready=False, consume=False)
        out, calls, norm = self._forward(ready=True, consume=False)

        self.assertTrue(torch.equal(out, stock))
        norm.assert_called_once()
        stock_norm.assert_called_once()
        # The offer, with the stash up, then exactly the call the stock chain
        # makes, with the stash down.
        self.assertEqual(len(calls), 2)
        offered, _, _, stash = calls[0]
        self.assertIs(offered[0], self.qkvz)
        self.assertIs(offered[1], self.ba)
        self.assertIsNotNone(stash)
        self.assertEqual(len(stock_calls), 1)
        for got, want in zip(calls[1], stock_calls[0]):
            self.assertIs(got, want)
        self.assertIsNone(calls[1][3])

    def test_relabelled_decode_is_not_offered(self):
        """DP can relabel a decode as a 1-token extend; that takes the stock chain."""
        _, calls, norm = self._forward(
            ready=True, consume=True, mode=ForwardMode.EXTEND
        )

        self.assertEqual(len(calls), 1)
        self.assertNotIsInstance(calls[0][0], tuple)
        norm.assert_called_once()


def _randn(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, dtype=dtype, device="cuda")


class _Layer(SimpleNamespace):
    """The attention layer as both the model and the backend see it."""

    def __call__(self, forward_batch, mixed_qkv, a, b):
        return self.backend.forward_decode(self, forward_batch, mixed_qkv, a, b)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip, "requires a ROCm GPU"
)
class TestGdnFusedDecodeAiterOnDevice(CustomTestCase):
    """The handoff end to end on a device. Skipped off ROCm, and off gfx950.

    Each arm runs Qwen3GatedDeltaNet.forward against a real GDNAttnBackend over
    its own copy of the same pools, for several tokens.
    """

    _SLOTS, _TOKENS, _RING = 6, 3, 4

    def setUp(self):
        # The probe is opt-in, so enable it for the duration of this test rather
        # than requiring the suite to be run with the env var already set.
        self._env = mock.patch.dict(os.environ, {_ENV: "aiter"})
        self._env.start()
        self.addCleanup(self._env.stop)
        if not adapter.available():
            self.skipTest("aiter fused GDN decode not available here")

        torch.manual_seed(0)
        self.cache_indices = torch.tensor([3, 1, 5], dtype=torch.int32, device="cuda")
        self.batch_size = self.cache_indices.numel()
        # A distinct magnitude per head group, so reading one group's fields
        # from another group's offsets cannot go unnoticed.
        group_scale = torch.arange(1, _KH + 1, device="cuda").repeat_interleave(_GROUP)
        self.steps = [
            (
                (
                    _randn(self.batch_size, _KH * _GROUP).float() * group_scale
                ).bfloat16(),
                _randn(self.batch_size, 2 * _VH),
            )
            for _ in range(self._TOKENS)
        ]
        self.conv = _randn(self._SLOTS, _CHANNELS, _CONV_WIDTH - 1)
        self.ssm = _randn(self._SLOTS, _VH, _D, _D, dtype=torch.float32)
        self.layer_args = dict(
            layer_id=0,
            num_q_heads=_KH,
            num_k_heads=_KH,
            num_v_heads=_VH,
            head_q_dim=_D,
            head_k_dim=_D,
            head_v_dim=_D,
            q_dim=_KH * _D,
            k_dim=_KH * _D,
            v_dim=_VH * _D,
            conv_weights=_randn(_CHANNELS, _CONV_WIDTH),
            bias=_randn(_CHANNELS),
            activation="silu",
            A_log=_randn(_VH, dtype=torch.float32),
            dt_bias=_randn(_VH),
        )
        self.norm = FusedRMSNormGated(
            _D, eps=_EPS, activation="silu", device="cuda", dtype=torch.bfloat16
        )
        self.norm.weight.data.copy_(_randn(_D))

    def test_valid_decode_is_covered_and_wrong_head_ratio_is_not(self):
        """A backend that rejects every input must not pass: accept first."""
        qkvz, ba = self.steps[0]
        args = dict(
            projected_qkvz=qkvz,
            projected_ba=ba,
            conv_state=self.conv.clone(),
            ssm_state=self.ssm.clone(),
            state_indices=self.cache_indices,
            conv_weight=self.layer_args["conv_weights"],
            conv_bias=self.layer_args["bias"],
            A_log=self.layer_args["A_log"],
            dt_bias=self.layer_args["dt_bias"],
            norm_weight=self.norm.weight.data,
            quant_dtype=None,
        )
        ok, reason = adapter.covered(**args, activation="silu")
        self.assertTrue(ok, reason)
        out, _, _ = adapter.run(
            **args, scale=_D**-0.5, norm_eps=_EPS, pad_slot_id=PAD_SLOT_ID
        )
        torch.cuda.synchronize()
        self.assertEqual(tuple(out.shape), (self.batch_size, _VH, _D))
        self.assertTrue(torch.isfinite(out.float()).all())

        # Now change only the head ratio: as many value heads as key heads.
        vh = _KH
        channels = 2 * _KH * _D + vh * _D
        args.update(
            projected_ba=_randn(self.batch_size, 2 * vh),
            conv_state=_randn(self._SLOTS, channels, _CONV_WIDTH - 1),
            ssm_state=_randn(self._SLOTS, vh, _D, _D, dtype=torch.float32),
            conv_weight=_randn(channels, _CONV_WIDTH),
            conv_bias=_randn(channels),
            A_log=_randn(vh, dtype=torch.float32),
            dt_bias=_randn(vh),
        )
        ok, reason = adapter.covered(**args, activation="silu")
        self.assertFalse(ok)
        self.assertIn("2 * num_k_heads", reason)

    def _ring(self, heads, *last, dtype):
        return torch.zeros(
            self._SLOTS, heads, self._RING, *last, dtype=dtype, device="cuda"
        )

    def _row(self, value):
        return torch.full((self.batch_size,), value, dtype=torch.int32, device="cuda")

    def _run_arm(self, *, ready, decline=False, ring=False, relabelled=()):
        """Decode every step through the model; return outputs, pools, counters.

        Steps in ``relabelled`` carry the EXTEND label DP padding gives a decode.
        """
        conv, ssm = self.conv.clone(), self.ssm.clone()
        cache = SimpleNamespace(
            conv=[conv],
            temporal=ssm,
            replayssm_d=self._ring(_VH, _D, dtype=torch.bfloat16) if ring else None,
            replayssm_k=self._ring(_KH, _D, dtype=torch.bfloat16) if ring else None,
            replayssm_g=self._ring(_VH, dtype=torch.float32) if ring else None,
        )
        backend = object.__new__(GDNAttnBackend)
        backend.pad_slot_id = PAD_SLOT_ID
        backend.kernel_dispatcher = GDNKernelDispatcher(
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
        )
        backend.state_layer_cache = lambda _layer_id: cache
        layer = _Layer(backend=backend, **self.layer_args)
        norm = mock.Mock(wraps=self.norm)
        module = SimpleNamespace(
            _gdn_fused_decode_ready=ready,
            _gdn_fused_norm_weight=self.norm.weight.data.contiguous(),
            _gdn_fused_conv_bias=layer.bias,
            layer_norm_epsilon=_EPS,
            num_k_heads=_KH,
            num_v_heads=_VH,
            attn_tp_size=1,
            head_k_dim=_D,
            head_v_dim=_D,
            attn=layer,
            norm=norm,
            out_proj=lambda x: (x, None),
        )
        covered = (
            mock.patch.object(adapter, "covered", return_value=(False, "forced"))
            if decline
            else mock.patch.object(adapter, "covered", wraps=adapter.covered)
        )
        outputs = []
        with (
            mock.patch.object(qwen3_next, "_use_aiter", True),
            covered,
            mock.patch.object(adapter, "run", wraps=adapter.run) as run,
        ):
            for step, projections in enumerate(self.steps):
                backend.forward_metadata = ForwardMetadata(
                    query_start_loc=torch.arange(
                        self.batch_size + 1, dtype=torch.int32, device="cuda"
                    ),
                    mamba_cache_indices=self.cache_indices,
                    # The caller owns the cursor: one ring entry per step, and a
                    # forced flush on the last so the checkpoint is comparable.
                    replayssm_write_pos=self._row(step) if ring else None,
                    replayssm_force_flush=(
                        self._row(int(step == self._TOKENS - 1)) if ring else None
                    ),
                )
                batch = SimpleNamespace(
                    forward_mode=(
                        ForwardMode.EXTEND if step in relabelled else ForwardMode.DECODE
                    ),
                    batch_size=self.batch_size,
                    mamba_track_mask=None,
                )
                module._forward_input_proj = lambda hidden_states: projections
                outputs.append(
                    qwen3_next.Qwen3GatedDeltaNet.forward(module, None, batch).clone()
                )
            torch.cuda.synchronize()
        return SimpleNamespace(
            outputs=outputs,
            conv=conv,
            ssm=ssm,
            norm_calls=norm.call_count,
            launches=run.call_count,
        )

    def _assert_identical(self, arm, stock):
        for step, (got, want) in enumerate(zip(arm.outputs, stock.outputs)):
            self.assertTrue(torch.equal(got, want), f"output differs at token {step}")
        self.assertTrue(torch.equal(arm.conv, stock.conv), "conv window differs")
        self.assertTrue(torch.equal(arm.ssm, stock.ssm), "recurrent state differs")

    def test_declined_handoff_matches_the_opt_in_disabled(self):
        """A per-call decline is the stock chain: same output, same state.

        Bit for bit, over several tokens, with the norm applied once per token.
        Qwen3-Next's projections are interleaved per head group; routing them
        through the contiguous unpackers would read the wrong channels.
        """
        stock = self._run_arm(ready=False)
        declined = self._run_arm(ready=True, decline=True)

        self._assert_identical(declined, stock)
        self.assertEqual(declined.launches, 0)
        self.assertEqual(declined.norm_calls, self._TOKENS)
        self.assertEqual(stock.norm_calls, self._TOKENS)

    def _assert_close(self, arm, stock):
        def error(got, want):
            got, want = got.float(), want.float()
            return ((got - want).norm() / want.norm()).item()

        for step, (got, want) in enumerate(zip(arm.outputs, stock.outputs)):
            self.assertLess(error(got, want), _OUTPUT_RTOL, f"output at token {step}")
        self.assertLess(error(arm.ssm, stock.ssm), _STATE_RTOL, "recurrent state")
        # The conv window holds copied inputs, not computed values.
        self.assertTrue(torch.equal(arm.conv, stock.conv), "conv window differs")
        # Only the decoded slots may change.
        idle = torch.ones(self._SLOTS, dtype=torch.bool, device="cuda")
        idle[self.cache_indices.long()] = False
        self.assertTrue(torch.equal(arm.ssm[idle], self.ssm[idle]))
        self.assertTrue(torch.equal(arm.conv[idle], self.conv[idle]))

    def test_consumed_handoff_agrees_with_the_stock_chain(self):
        """The fused kernel replaces the chain, norm included, token after token."""
        stock = self._run_arm(ready=False)
        fused = self._run_arm(ready=True)

        self.assertEqual(fused.launches, self._TOKENS)
        self.assertEqual(fused.norm_calls, 0, "the kernel already applied the norm")
        self._assert_close(fused, stock)

    def test_kernel_and_stock_steps_can_alternate(self):
        """Without a ring both paths keep the state in the pools, so they mix.

        A decode that DP relabels EXTEND runs the stock chain between two
        kernel steps; each must pick up the state the other left.
        """
        stock = self._run_arm(ready=False)
        mixed = self._run_arm(ready=True, relabelled=(1,))

        self.assertEqual(mixed.launches, self._TOKENS - 1)
        self.assertEqual(mixed.norm_calls, 1)
        self._assert_close(mixed, stock)

    def test_replayssm_ring_matches_replayssm_alone(self):
        """With the decode ring active the kernel never runs, on any token.

        ReplaySSM holds a slot's latest updates in its ring until a flush, so a
        kernel step before or after a ring step would drop or repeat them. DP
        padding produces exactly that mix: a decode relabelled EXTEND is not
        offered to the kernel, and its neighbours are. Per-token outputs and
        the checkpoint after the forced flush must be ReplaySSM's, whichever
        step is relabelled.
        """
        alone = self._run_arm(ready=False, ring=True)
        for relabelled in ((), (0,), (self._TOKENS - 1,)):
            with self.subTest(relabelled=relabelled):
                both = self._run_arm(ready=True, ring=True, relabelled=relabelled)

                self._assert_identical(both, alone)
                self.assertEqual(both.launches, 0)
                self.assertEqual(both.norm_calls, self._TOKENS)


if __name__ == "__main__":
    unittest.main()
