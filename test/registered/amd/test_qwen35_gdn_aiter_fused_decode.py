"""AITER's fused GDN decode for Qwen3.5-family layers on gfx950.

With SGLANG_ENABLE_AITER_GDN_FUSED_DECODE set, ``Qwen3_5GatedDeltaNet`` offers a
decode step's packed projections to ``GDNAttnBackend``, which runs AITER's
``fused_gdn_decode_qkvz`` (unpack, Conv1D update, gated delta rule and gated
RMSNorm in one launch) or declines before it writes any state. AITER tests the
kernel's numerics; these cases guard SGLang's side: which layers arm, which
steps are offered with which of the layer's tensors, which options the AITER
build is called with, that a fused step matches the unfused chain in its output
and both state pools, SiLU- and sigmoid-gated, and that a declined step is the
unfused chain bit for bit.
"""

import contextlib
import inspect
import sys
import types
import unittest
from unittest import mock

import torch
from torch import nn

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.kernels.ops.attention.linear import gdn_fused_decode_aiter_hip as adapter
from sglang.kernels.ops.mamba.causal_conv1d_triton import PAD_SLOT_ID
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen3_5
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

_EPS = 1e-6
_HEAD = 128
_BATCH = 16
_PAD_ROW = 3
_STEPS = 3
# Relative L2 distance between the fused step and the unfused chain, which
# round to bf16 at different points (the kernel also rounds beta to bf16). On
# MI350X over 6 seeds of these cases the largest distance was 0.0064 on the
# output and 0.0045 on the recurrent state, bf16 or fp32. A wrong query scale,
# norm epsilon or projection layout, or a dropped state store, fails them all.
_OUTPUT_RTOL = 2e-2
_STATE_RTOL = 1e-2


def _fused_kernel_runs_here() -> bool:
    if not (torch.cuda.is_available() and torch.version.hip):
        return False
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        return False
    return (
        adapter.unsupported_reason(conv_activation="silu", gate_activation="silu")
        is None
    )


def _sigmoid_gate_runs_here() -> bool:
    """An AITER whose op takes gate_activation (Qwen4-Exp checkpoints such as
    Qwen3.8-Flash-Next and Qwen4-35B-A3B set output_gate_type: sigmoid)."""
    return (
        _fused_kernel_runs_here()
        and adapter.unsupported_reason(
            conv_activation="silu", gate_activation="sigmoid"
        )
        is None
    )


@contextlib.contextmanager
def _uninitialized_memory_is_nan():
    """torch.empty and its kin return NaN, so an output row nobody wrote fails
    a zero check instead of passing on recycled zeros."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill


# The keywords of fused_gdn_decode_qkvz and its predicate in three AITER builds:
# before ROCm/aiter#6488, with it, and with the sigmoid gate and in-kernel
# zeroing of padded rows.
_AITER_INTERLEAVED = ("scale", "norm_eps", "pad_slot_id")
_AITER_FLAT = _AITER_INTERLEAVED + ("qkvz_layout", "out")
_AITER_EPILOGUE = _AITER_FLAT + ("gate_activation", "zero_padded_rows")


def _load_fake_aiter(keywords, predicate_keywords=None):
    """The adapter's probe run on a stand-in for AITER's op module whose op
    takes ``keywords`` and whose predicate takes ``predicate_keywords`` (the
    same by default). Returns what the probe loaded and the list the two
    append their calls to: (name, keywords, ``out`` on entry)."""
    calls = []

    def fused_gdn_decode_qkvz(*args, **kwargs):
        out = kwargs["out"]
        calls.append(("run", kwargs, out.clone()))
        return out, None, None

    def fused_gdn_decode_qkvz_supported(*args, **kwargs):
        calls.append(("supported", kwargs, None))
        return True, ""

    def signature(names):
        return inspect.Signature(
            [inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL)]
            + [
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
                for name in names
            ]
        )

    name = "aiter.ops.triton.gated_delta_net.fused_gdn_decode_qkvz"
    module = types.ModuleType(name)
    for fn, names in (
        (fused_gdn_decode_qkvz, keywords),
        (fused_gdn_decode_qkvz_supported, predicate_keywords or keywords),
    ):
        fn.__signature__ = signature(names)
        setattr(module, fn.__name__, fn)
    # An import finds a module already in sys.modules without its parents.
    with mock.patch.dict(sys.modules, {name: module}):
        return adapter._load.__wrapped__(), calls


def _arm(conv1d, norm, conv_activation="silu", **server_args):
    """``_arm_aiter_fused_decode`` on a module holding a GDN layer's Conv1D,
    gated norm and Conv1D activation, in a server launched with ``server_args``.
    Returns the module and whether it armed."""
    layer = nn.Module()
    layer.conv1d, layer.norm, layer.activation = conv1d, norm, conv_activation
    with published_topology(**server_args):
        return layer, qwen3_5._arm_aiter_fused_decode(layer)


def _gated_norm(gate, width=8):
    """The parts of a gated RMSNorm the arming and the offer read."""
    norm = nn.Module()
    norm.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
    norm.eps, norm.activation = _EPS, gate
    return norm


class _DecliningBackend:
    """The layer's attention: records the operands it is offered, declines."""

    def __call__(self, forward_batch, **projections):
        self.offered = self._gdn_aiter_fused_decode
        return None


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.double()
    return float(
        torch.linalg.vector_norm(actual.double() - expected)
        / torch.linalg.vector_norm(expected).clamp_min(1e-30)
    )


def _slot_metadata(indices, *, replayssm_write_pos=None):
    """The metadata of a decode step whose rows hold these state slots."""
    return ForwardMetadata(
        query_start_loc=torch.arange(
            indices.shape[0] + 1, dtype=torch.int32, device=indices.device
        ),
        mamba_cache_indices=indices,
        replayssm_write_pos=replayssm_write_pos,
    )


def _constructed_backend(device):
    """GDNAttnBackend with the Triton kernels, on a stand-in model runner."""
    runner = mock.Mock(device=device, is_draft_worker=False)
    runner.server_args.enable_mis = False
    runner.spec_algorithm.supports_ragged_verify.return_value = False
    runner.req_to_token_pool.size = 16
    runner.model_config.hf_config.gdn_round_beta_to_input_dtype = False
    runner.token_to_kv_pool.layer_router.part_view.return_value = types.SimpleNamespace(
        size=4,
        enable_linear_replayssm=False,
        replayssm_request_ring=False,
        mamba_cache=types.SimpleNamespace(
            temporal=torch.zeros(4, 1, 4, 4), conv=[torch.zeros(4, 12, 3)]
        ),
    )
    triton = LinearAttnKernelBackend.TRITON
    with (
        published_topology(),
        mock.patch.object(
            gdn_backend,
            "bound_linear_attn_backends",
            return_value=LinearAttnBackends(triton, triton, triton),
        ),
    ):
        return GDNAttnBackend(runner)


def _eager_metadata(
    req_pool_indices, slot_of_request, *, enabled=True, forward_mode=ForwardMode.DECODE
):
    """What GDNAttnBackend prepares for an eager step of these request-table
    rows, whose state slots are ``slot_of_request[row]``."""
    backend = _constructed_backend(req_pool_indices.device)
    batch = types.SimpleNamespace(
        forward_mode=forward_mode,
        logical_forward_mode=forward_mode,
        req_pool_indices=req_pool_indices,
        multi_item_delimiter_indices=None,
        mamba_track_mask=None,
    )

    def prepare(self, forward_batch):
        self.forward_metadata = _slot_metadata(
            slot_of_request[forward_batch.req_pool_indices]
        )

    with (
        envs.SGLANG_ENABLE_AITER_GDN_FUSED_DECODE.override(enabled),
        mock.patch.object(MambaAttnBackendBase, "init_forward_metadata", prepare),
        mock.patch.object(GDNAttnBackend, "_fold_pending_spec_ring"),
        mock.patch.object(GDNAttnBackend, "_fold_decode_ring_before_extend"),
        mock.patch.object(GDNAttnBackend, "_init_target_verify_qkv_routing"),
    ):
        backend.init_forward_metadata(batch)
    return backend.forward_metadata


def _gdn_backend(conv_pool, ssm_pool, metadata, **attrs):
    """GDNAttnBackend's decode methods over these pools, with no model runner."""
    cache = types.SimpleNamespace(
        conv=[conv_pool],
        temporal=ssm_pool,
        replayssm_d=None,
        replayssm_k=None,
        replayssm_g=None,
    )
    backend = types.SimpleNamespace(
        pad_slot_id=PAD_SLOT_ID,
        forward_metadata=metadata,
        state_layer_cache=lambda _layer_id: cache,
        track_mamba_state_decode=mock.Mock(),
        **attrs,
    )
    for name in ("forward_decode", "_forward_decode_aiter_fused"):
        setattr(backend, name, types.MethodType(getattr(GDNAttnBackend, name), backend))
    return backend


class _Layer:
    """One GDN layer's weights, its state pools and the stubs
    ``Qwen3_5GatedDeltaNet.forward`` reaches: a real RadixLinearAttention,
    gated RMSNorm and GDNAttnBackend.forward_decode, an identity out_proj."""

    def __init__(self, *, k_heads, v_heads, head_dim, state_dtype, seed, gate="swish"):
        device = torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def randn(*shape, scale=1.0, dtype=torch.bfloat16):
            return (torch.randn(*shape, generator=gen) * scale).to(device, dtype)

        self.k_heads, self.v_heads, self.head_dim = k_heads, v_heads, head_dim
        conv_dim = (2 * k_heads + v_heads) * head_dim
        self.qkvz_width = 2 * k_heads * head_dim + 2 * v_heads * head_dim
        conv_weight = randn(conv_dim, 4, scale=0.3)
        # A = exp(A_log) in [1, 16), inside the [0.01, 16) that Hugging Face's
        # Qwen3.5 initialises A from.
        a_log = torch.log(torch.rand(v_heads, generator=gen) * 15 + 1).to(device)
        self.attn = RadixLinearAttention(
            layer_id=0,
            num_q_heads=k_heads,
            num_k_heads=k_heads,
            num_v_heads=v_heads,
            head_q_dim=head_dim,
            head_k_dim=head_dim,
            head_v_dim=head_dim,
            conv_weights=conv_weight,
            bias=None,
            activation="silu",
            A_log=a_log,
            dt_bias=randn(v_heads),
        )
        self.norm = RMSNormGated(
            head_dim,
            eps=_EPS,
            group_size=None,
            norm_before_gate=True,
            device=device,
            dtype=torch.bfloat16,
            activation=gate,
        )
        with torch.no_grad():
            self.norm.weight.copy_(1 + randn(head_dim, scale=0.1))
        self.conv1d = types.SimpleNamespace(
            weight=conv_weight.view(conv_dim, 1, 4), bias=None
        )

        slots = 2 * _BATCH + 3
        self.conv_pool = randn(slots, conv_dim, 3, scale=0.5)
        self.ssm_pool = randn(slots, v_heads, head_dim, head_dim, scale=0.05).to(
            state_dtype
        )
        indices = torch.randperm(slots, generator=gen)[:_BATCH].to(torch.int32)
        indices[_PAD_ROW] = PAD_SLOT_ID
        self.indices = indices.to(device)
        self.steps = [
            (randn(_BATCH, self.qkvz_width), randn(_BATCH, 2 * v_heads))
            for _ in range(_STEPS)
        ]
        self.dispatcher = GDNKernelDispatcher(
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
        )

    def aiter_takes_fp32_states_only(self) -> bool:
        """Whether this AITER predates ROCm/aiter#6884, by its predicate's own
        reason, asked without SGLang's adapter in between."""
        op, _ = adapter._load()
        weight = self.attn.conv_weights
        _, reason = op.supported(
            *self.steps[0],
            self.conv_pool,
            self.ssm_pool,
            self.indices,
            weight,
            weight.new_zeros(weight.shape[0]),
            self.attn.A_log,
            self.attn.dt_bias,
            self.norm.weight,
            qkvz_layout="flat",
        )
        return "ssm_state must be fp32, got" in reason

    def run(self, *, armed: bool, metadata=None):
        """Decode every step in place on copies of the pools; returns the
        per-step outputs, the final pools and the steps the kernel consumed."""
        conv_pool, ssm_pool = self.conv_pool.clone(), self.ssm_pool.clone()
        if metadata is None:
            metadata = _slot_metadata(self.indices)
        rows = metadata.mamba_cache_indices.shape[0]
        backend = _gdn_backend(
            conv_pool, ssm_pool, metadata, kernel_dispatcher=self.dispatcher
        )
        shim = types.SimpleNamespace(
            forward=lambda layer, forward_batch, mixed_qkv, a, b: (
                backend.forward_decode(layer, forward_batch, mixed_qkv, a, b)
            )
        )

        conv_bias = None
        if armed:
            with envs.SGLANG_ENABLE_AITER_GDN_FUSED_DECODE.override(True):
                layer, arms = _arm(self.conv1d, self.norm)
            assert arms
            conv_bias = layer.aiter_fused_decode_conv_bias
        module = types.SimpleNamespace(
            attn=self.attn,
            norm=self.norm,
            out_proj=lambda x: (x, None),
            num_k_heads=self.k_heads,
            num_v_heads=self.v_heads,
            head_k_dim=self.head_dim,
            head_v_dim=self.head_dim,
            key_dim=self.k_heads * self.head_dim,
            value_dim=self.v_heads * self.head_dim,
            attn_tp_size=1,
            _aiter_fused_decode_armed=armed,
            aiter_fused_decode_conv_bias=conv_bias,
        )
        for name in ("_forward_aiter_fused_decode", "fix_query_key_value_ordering"):
            method = getattr(qwen3_5.Qwen3_5GatedDeltaNet, name)
            setattr(module, name, types.MethodType(method, module))
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            logical_forward_mode=ForwardMode.DECODE,
            batch_size=rows,
        )

        outputs = []
        with (
            mock.patch(
                "sglang.srt.layers.radix_linear_attention.get_attn_backend",
                return_value=shim,
            ),
            mock.patch.object(adapter, "run", wraps=adapter.run) as fused,
            _uninitialized_memory_is_nan(),
        ):
            for qkvz, ba in self.steps:
                module._forward_input_proj = lambda _h, p=(qkvz[:rows], ba[:rows]): p
                out = qwen3_5.Qwen3_5GatedDeltaNet.forward(module, None, batch)
                outputs.append(out.reshape(rows, self.v_heads, self.head_dim))
        torch.cuda.synchronize()
        return outputs, conv_pool, ssm_pool, fused.call_count


@unittest.skipUnless(
    _fused_kernel_runs_here(), "gfx950 with AITER's flat-layout fused GDN decode"
)
class TestAiterFusedDecodeAgainstUnfusedChain(CustomTestCase):
    # (K heads, V heads, state dtype) of SiLU-gated layers. 16 K / 48 V heads
    # of 128 are Qwen3.6-27B's and Qwen3.8-27B's, whose checkpoints ask for an
    # fp32 state and SGLANG_MAMBA_SSM_DTYPE=bfloat16 gives bf16; 4 / 16 is
    # Qwen3.5-397B at TP4.
    COVERED = (
        (16, 48, torch.bfloat16),
        (16, 48, torch.float32),
        (16, 32, torch.bfloat16),
        (4, 16, torch.bfloat16),
    )
    # Sigmoid-gated layers (output_gate_type: sigmoid): Qwen3.8-Flash-Next
    # (16 / 48) and Qwen4-35B-A3B (16 / 32), whose checkpoints also ask for an
    # fp32 state.
    COVERED_SIGMOID = (
        (16, 48, torch.bfloat16),
        (16, 48, torch.float32),
        (16, 32, torch.float32),
    )
    # Head ratio 8 and head size 64 are outside AITER's kernel.
    DECLINED = ((2, 16, _HEAD), (4, 12, 64))

    def test_fused_step_matches_unfused_chain(self):
        self._check_fused_step(self.COVERED, gate="swish")

    @unittest.skipUnless(
        _sigmoid_gate_runs_here(), "AITER's fused GDN decode with gate_activation"
    )
    def test_sigmoid_gated_step_matches_unfused_chain(self):
        self._check_fused_step(self.COVERED_SIGMOID, gate="sigmoid")

    def _check_fused_step(self, cases, *, gate):
        for k_heads, v_heads, state_dtype in cases:
            for seed in (0, 1, 2):
                with self.subTest(
                    k_heads=k_heads, v_heads=v_heads, state=state_dtype, seed=seed
                ):
                    layer = _Layer(
                        k_heads=k_heads,
                        v_heads=v_heads,
                        head_dim=_HEAD,
                        state_dtype=state_dtype,
                        seed=seed,
                        gate=gate,
                    )
                    reference, fused = layer.run(armed=False), layer.run(armed=True)
                    ref_out, ref_conv, ref_ssm, ref_calls = reference
                    out, conv, ssm, calls = fused
                    if (
                        state_dtype is torch.bfloat16
                        and layer.aiter_takes_fp32_states_only()
                    ):
                        self.assertEqual(calls, 0)
                        self._assert_same_bits(fused, reference)
                        continue
                    self.assertEqual((ref_calls, calls), (0, _STEPS))

                    live = torch.ones(_BATCH, dtype=torch.bool, device="cuda")
                    live[_PAD_ROW] = False
                    for step, (actual, expected) in enumerate(zip(out, ref_out)):
                        error = _rel_l2(actual[live], expected[live])
                        self.assertLess(error, _OUTPUT_RTOL, f"step {step}")
                        self.assertEqual(int(torch.count_nonzero(actual[~live])), 0)
                        self.assertEqual(int(torch.count_nonzero(expected[~live])), 0)

                    # The Conv1D window holds the projected inputs, unrounded.
                    torch.testing.assert_close(conv, ref_conv, rtol=0, atol=0)
                    touched = layer.indices[live].long()
                    untouched = torch.ones(
                        ssm.shape[0], dtype=torch.bool, device=ssm.device
                    )
                    untouched[touched] = False
                    self.assertLess(
                        _rel_l2(ssm[touched], ref_ssm[touched]), _STATE_RTOL
                    )
                    torch.testing.assert_close(
                        ssm[untouched], layer.ssm_pool[untouched], rtol=0, atol=0
                    )

    def _assert_same_bits(self, actual, expected):
        """Equal outputs and equal final states in both pools."""
        for a, b in zip([*actual[0], *actual[1:3]], [*expected[0], *expected[1:3]]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_dp_padding_rows_touch_no_slot(self):
        """An eager step padded for DP attention: two requests, two padding rows."""
        slot_of_request = torch.tensor([0, 7, 13], dtype=torch.int32, device="cuda")
        requests = torch.tensor([1, 2, 0, 0], device="cuda")
        layer = _Layer(
            k_heads=16, v_heads=48, head_dim=_HEAD, state_dtype=torch.float32, seed=0
        )
        padded, unpadded = (
            layer.run(armed=True, metadata=_eager_metadata(rows, slot_of_request))
            for rows in (requests, requests[:2])
        )
        self.assertEqual((padded[3], unpadded[3]), (_STEPS, _STEPS))
        for out in padded[0]:
            self.assertEqual(int(torch.count_nonzero(out[2:])), 0)
        # Slot 0 of an unpadded run is as built, so equal pools leave it alone.
        self._assert_same_bits(([out[:2] for out in padded[0]], *padded[1:]), unpadded)

    def test_declined_step_is_the_unfused_chain(self):
        for k_heads, v_heads, head_dim in self.DECLINED:
            with self.subTest(k_heads=k_heads, v_heads=v_heads, head_dim=head_dim):
                layer = _Layer(
                    k_heads=k_heads,
                    v_heads=v_heads,
                    head_dim=head_dim,
                    state_dtype=torch.bfloat16,
                    seed=0,
                )
                declined = layer.run(armed=True)
                self.assertEqual(declined[3], 0)
                self._assert_same_bits(declined, layer.run(armed=False))


class TestAiterFusedDecodeArming(CustomTestCase):
    """Which layers arm, and the tensors an armed layer offers. The kernel
    hard-codes SiLU after the Conv1D, and its output gate is SiLU unless the
    AITER build takes gate_activation. AITER's per-call predicate cannot see
    either activation."""

    def _arm_layer(
        self,
        aiter,
        *,
        enabled=True,
        conv_activation="silu",
        gate="swish",
        **server_args,
    ):
        conv1d = types.SimpleNamespace(
            weight=torch.zeros(24, 1, 4, dtype=torch.bfloat16), bias=None
        )
        loaded, calls = _load_fake_aiter(aiter)
        with (
            envs.SGLANG_ENABLE_AITER_GDN_FUSED_DECODE.override(enabled),
            mock.patch.object(adapter, "is_hip", return_value=True),
            mock.patch.object(adapter, "_load", return_value=loaded),
        ):
            layer, arms = _arm(
                conv1d, _gated_norm(gate), conv_activation, **server_args
            )
        self.assertEqual(calls, [])
        return layer, arms

    def _offer(self, layer):
        """The operands ``Qwen3_5GatedDeltaNet`` offers its backend for a step."""
        layer.attn = _DecliningBackend()
        self.assertIsNone(
            qwen3_5.Qwen3_5GatedDeltaNet._forward_aiter_fused_decode(
                layer, None, torch.ones(2, 8), torch.ones(2, 4)
            )
        )
        # The offer lasts one call: the attention's next call must not see it.
        self.assertIsNone(layer.attn._gdn_aiter_fused_decode)
        return layer.attn.offered

    def test_silu_gated_layer_arms_with_a_zero_conv_bias(self):
        layer, arms = self._arm_layer(_AITER_FLAT)
        self.assertIs(arms, True)
        _, eps, conv_bias, gate = self._offer(layer)
        self.assertEqual((eps, gate), (_EPS, "swish"))
        self.assertEqual((conv_bias.shape, conv_bias.dtype), ((24,), torch.bfloat16))
        self.assertEqual(int(torch.count_nonzero(conv_bias)), 0)

    def test_zero_conv_bias_survives_a_weight_memory_release(self):
        """Releasing the weights' memory keeps only the model's buffers, and
        resuming copies them back in place. The zero bias must be one of
        them, outside the checkpoint's state dict, and be the tensor the
        kernel receives."""
        from sglang.srt.managers.scheduler_components.weight_updater import (
            _export_static_state,
            _import_static_state,
        )

        layer, _ = self._arm_layer(_AITER_FLAT)
        conv_bias = self._offer(layer)[2]
        self.assertIs(
            dict(layer.named_buffers())["aiter_fused_decode_conv_bias"], conv_bias
        )
        self.assertNotIn("aiter_fused_decode_conv_bias", layer.state_dict())
        saved = _export_static_state(layer)
        conv_bias.fill_(7)  # what a resumed allocation may hold
        _import_static_state(layer, saved)
        self.assertIs(self._offer(layer)[2], conv_bias)
        self.assertEqual(int(torch.count_nonzero(conv_bias)), 0)

    def test_weight_checker_reset_keeps_the_zero_bias(self):
        """The weight checker's reset_tensors randomizes the model's tensors
        for a weight update to restore, and no update writes the zero bias. It
        stays zero, also once a cast or device move has replaced the buffer
        (``load_model_with_cpu_quantization`` ends with ``model.to``)."""
        from sglang.srt.model_executor import weight_checker

        parallel = types.SimpleNamespace(
            tp_rank=0, tp_size=1, dp_rank=0, attn_dp_size=1, pp_rank=0, pp_size=1
        )
        for case, replace in (
            ("as built", lambda layer: layer),
            ("buffer replaced by a cast", lambda layer: layer.to(torch.float32)),
        ):
            with self.subTest(case):
                layer, _ = self._arm_layer(_AITER_FLAT)
                replace(layer)
                with mock.patch.object(
                    weight_checker, "get_parallel", return_value=parallel
                ):
                    checker = weight_checker.WeightChecker(get_model=lambda: layer)
                with (
                    mock.patch.object(weight_checker, "assert_weight_cache_inactive"),
                    torch.no_grad(),
                ):
                    checker._reset_tensors()
                # The reset ran: the norm weight, a weight, is no longer ones.
                self.assertFalse(bool((layer.norm.weight == 1).all()))
                conv_bias = self._offer(layer)[2]
                self.assertEqual(int(torch.count_nonzero(conv_bias)), 0)

    def test_offer_passes_the_tensors_a_loader_installed(self):
        """The IPC weight cache builds the model on the meta device, then
        replaces each parameter and buffer object with the daemon's. An offer
        passes the layer's tensors at that step, not those of the build, and a
        shard saved from the layer restores into one built the same way."""
        from sglang.srt.weight_cache.legacy_ipc import LegacyIpcReader

        for name, is_param, index in (
            ("norm.weight", True, 0),
            ("aiter_fused_decode_conv_bias", False, 2),
        ):
            with self.subTest(name=name):
                layer, _ = self._arm_layer(_AITER_FLAT)
                built = (
                    layer.get_parameter(name) if is_param else layer.get_buffer(name)
                )
                LegacyIpcReader._set_module_tensor(
                    layer, name, torch.zeros_like(built), is_param=is_param
                )
                installed = (
                    layer.get_parameter(name) if is_param else layer.get_buffer(name)
                )
                self.assertIsNot(installed, built)
                self.assertIs(self._offer(layer)[index], installed)
                self._arm_layer(_AITER_FLAT)[0].load_state_dict(layer.state_dict())

    def test_a_loader_keeps_new_and_converted_buffers_in_the_state_dict(self):
        """Only a buffer built as non-persistent stays out: the IPC loader also
        installs buffers the model lacks and buffers that replace a parameter."""
        from sglang.srt.weight_cache.legacy_ipc import LegacyIpcReader

        layer = nn.Linear(2, 2)
        for name in ("scale", "weight"):
            LegacyIpcReader._set_module_tensor(
                layer, name, torch.zeros(2), is_param=False
            )
        self.assertEqual(set(layer.state_dict()), {"scale", "weight", "bias"})

    def test_which_layers_arm(self):
        # Qwen4-Exp checkpoints such as Qwen3.8-Flash-Next and Qwen4-35B-A3B set
        # output_gate_type: sigmoid.
        for aiter, kwargs, arms in (
            (_AITER_FLAT, {"gate": "swish"}, True),
            (_AITER_EPILOGUE, {"gate": "swish"}, True),
            (_AITER_EPILOGUE, {"gate": "sigmoid"}, True),
            (_AITER_FLAT, {"gate": "sigmoid"}, False),
            (_AITER_EPILOGUE, {"conv_activation": "gelu"}, False),
            (_AITER_EPILOGUE, {"gate": "sigmoid", "enabled": False}, False),
        ):
            with self.subTest(options=aiter is _AITER_EPILOGUE, **kwargs):
                layer, armed = self._arm_layer(aiter, **kwargs)
                self.assertIs(armed, arms)
                if arms:
                    self.assertEqual(self._offer(layer)[3], kwargs["gate"])
                else:
                    self.assertNotIn(
                        "aiter_fused_decode_conv_bias", dict(layer.named_buffers())
                    )

    def test_explicit_kernel_choices_do_not_arm(self):
        """An armed layer would bypass the decode kernel that deterministic
        inference or --linear-attn-decode-backend selects."""
        for server_args in (
            {"enable_deterministic_inference": True},
            {"linear_attn_decode_backend": "triton"},
        ):
            with self.subTest(**server_args):
                _, armed = self._arm_layer(_AITER_EPILOGUE, **server_args)
                self.assertIs(armed, False)

    def test_aiter_without_the_flat_layout_does_not_arm(self):
        """An AITER before ROCm/aiter#6488 ships the op for Qwen3-Next's
        interleaved layout only."""
        (op, reason), _ = _load_fake_aiter(_AITER_INTERLEAVED)
        self.assertIsNone(op)
        self.assertIn("ROCm/aiter#6488", reason)

    def test_options_count_only_when_op_and_predicate_take_both(self):
        """The adapter passes the options to both functions, so one that
        lacks either would raise instead of declining."""
        for op_keywords, predicate_keywords, expected in (
            (_AITER_EPILOGUE, _AITER_EPILOGUE, True),
            (_AITER_EPILOGUE, _AITER_FLAT, False),
            (_AITER_FLAT, _AITER_EPILOGUE, False),
            (_AITER_FLAT + ("gate_activation",), _AITER_EPILOGUE, False),
        ):
            with self.subTest(op=op_keywords[5:], predicate=predicate_keywords[5:]):
                (op, _), _ = _load_fake_aiter(op_keywords, predicate_keywords)
                self.assertIs(op.has_epilogue_options, expected)


class TestAiterFusedDecodeEpilogueOptions(CustomTestCase):
    """What the adapter passes to the AITER build: with gate_activation and
    zero_padded_rows, the layer's gate and in-kernel zeroing of padded rows
    into an output it does not clear; without them, neither keyword and an
    output cleared first, since that kernel skips padded rows."""

    def _call(self, aiter, gate):
        (op, _), calls = _load_fake_aiter(aiter)
        tensors = (
            torch.ones(3, 8, dtype=torch.bfloat16),  # projected_qkvz
            torch.ones(3, 4, dtype=torch.bfloat16),  # projected_ba
            torch.zeros(4, 6, 3),  # conv_state
            torch.zeros(4, 2, 2, 2),  # ssm_state [slots, VH, VD, KD]
            torch.tensor([1, -1, 2], dtype=torch.int32),
            torch.zeros(6, 4),  # conv_weight
            torch.zeros(6),  # conv_bias
            torch.zeros(2),  # A_log
            torch.zeros(2),  # dt_bias
            torch.ones(2),  # norm_weight
        )
        with (
            mock.patch.object(adapter, "_load", return_value=(op, "")),
            _uninitialized_memory_is_nan(),
        ):
            self.assertEqual(
                adapter.covered(*tensors, gate_activation=gate), (True, "")
            )
            out = adapter.run(
                *tensors, gate_activation=gate, scale=0.5, norm_eps=_EPS, pad_slot_id=-1
            )
        self.assertEqual([name for name, _, _ in calls], ["supported", "run"])
        (_, supported_kwargs, _), (_, run_kwargs, out_on_entry) = calls
        self.assertIs(run_kwargs["out"], out)
        self.assertEqual((out.shape, out.dtype), ((3, 2, 2), torch.bfloat16))
        return supported_kwargs, run_kwargs, out_on_entry

    def test_kernel_zeroes_padded_rows_and_takes_the_gate(self):
        for gate in ("swish", "sigmoid"):
            with self.subTest(gate=gate):
                supported, launched, out_on_entry = self._call(_AITER_EPILOGUE, gate)
                for kwargs in (supported, launched):
                    self.assertEqual(kwargs["gate_activation"], gate)
                    self.assertIs(kwargs["zero_padded_rows"], True)
                # No memset before the launch: the kernel writes every row.
                self.assertTrue(bool(torch.isnan(out_on_entry).all()))

    def test_older_aiter_gets_a_cleared_output(self):
        supported, launched, out_on_entry = self._call(_AITER_FLAT, "swish")
        for kwargs in (supported, launched):
            self.assertNotIn("gate_activation", kwargs)
            self.assertNotIn("zero_padded_rows", kwargs)
        self.assertEqual(int(torch.count_nonzero(out_on_entry)), 0)


class TestAiterFusedDecodeOfferGate(CustomTestCase):
    """``Qwen3_5GatedDeltaNet.forward`` offers a step to the fused decode only
    in plain decode, outside torch.compile, and when out_proj takes BF16."""

    class _Unfused(Exception):
        pass

    def _offered(
        self, forward_mode, logical_mode=None, *, armed=True, compiling=False, fp8=False
    ):
        offers = []

        def unfused(*args, **kwargs):
            raise self._Unfused

        module = types.SimpleNamespace(
            _aiter_fused_decode_armed=armed,
            _forward_input_proj=lambda _h: (torch.ones(2, 8), torch.ones(2, 4)),
            _forward_aiter_fused_decode=lambda *args: (
                offers.append(args) or torch.zeros(2, 4)
            ),
            fix_query_key_value_ordering=unfused,
            attn=unfused,
            out_proj=None,
            num_k_heads=1,
            num_v_heads=2,
            attn_tp_size=1,
            head_k_dim=2,
            head_v_dim=2,
        )
        batch = types.SimpleNamespace(
            forward_mode=forward_mode,
            logical_forward_mode=logical_mode or forward_mode,
        )
        with (
            mock.patch.object(torch.compiler, "is_compiling", return_value=compiling),
            mock.patch.object(qwen3_5, "_fp8_tuple_input", return_value=fp8),
            mock.patch.object(
                qwen3_5, "fused_qkvzba_split_reshape_cat_contiguous", unfused
            ),
            mock.patch.object(qwen3_5, "qwen3_5_gdn_prefill_projection_views", unfused),
            mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=types.SimpleNamespace(supports_packed_verify=False),
            ),
        ):
            try:
                qwen3_5.Qwen3_5GatedDeltaNet.forward(module, None, batch)
            except self._Unfused:
                pass
        return bool(offers)

    def test_only_plain_decode_is_offered(self):
        self.assertTrue(self._offered(ForwardMode.DECODE))
        for kwargs in (
            {"forward_mode": ForwardMode.DECODE, "armed": False},
            # A decode that DP attention relabels as a 1-token extend.
            {"forward_mode": ForwardMode.EXTEND, "logical_mode": ForwardMode.DECODE},
            {"forward_mode": ForwardMode.EXTEND},
            {"forward_mode": ForwardMode.MIXED},
            {"forward_mode": ForwardMode.TARGET_VERIFY},
            {"forward_mode": ForwardMode.IDLE},
            {"forward_mode": ForwardMode.DECODE, "compiling": True},
            # out_proj takes the per-token FP8 pair the unfused norm emits.
            {"forward_mode": ForwardMode.DECODE, "fp8": True},
        ):
            with self.subTest(**kwargs):
                self.assertFalse(self._offered(**kwargs))


class TestAiterFusedDecodeBackendHandoff(CustomTestCase):
    """GDNAttnBackend runs an offered step whole or writes nothing."""

    def setUp(self):
        self.conv_pool = torch.arange(4 * 6 * 3, dtype=torch.float32).reshape(4, 6, 3)
        self.ssm_pool = torch.arange(4 * 2 * 2 * 2, dtype=torch.float32).reshape(
            4, 2, 2, 2
        )
        self.layer = types.SimpleNamespace(
            layer_id=7,
            num_v_heads=2,
            head_k_dim=2,
            head_v_dim=2,
            conv_weights=torch.zeros(6, 4),
            A_log=torch.zeros(2),
            dt_bias=torch.zeros(2),
            _gdn_aiter_fused_decode=(torch.ones(2), _EPS, torch.zeros(6), "sigmoid"),
            _gdn_aiter_fused_decode_consumed=False,
        )

    def _decode(self, replayssm_write_pos):
        backend = _gdn_backend(
            self.conv_pool,
            self.ssm_pool,
            _slot_metadata(
                torch.tensor([1, 2], dtype=torch.int32),
                replayssm_write_pos=replayssm_write_pos,
            ),
        )
        projections = (torch.ones(2, 8), torch.ones(2, 4))
        batch = types.SimpleNamespace(forward_mode=ForwardMode.DECODE)
        conv, ssm = self.conv_pool.clone(), self.ssm_pool.clone()
        self.calls = mock.Mock()
        self.calls.attach_mock(backend.track_mamba_state_decode, "track")
        with (
            mock.patch.object(adapter, "covered", return_value=(True, "")) as covered,
            mock.patch.object(adapter, "run", return_value=torch.zeros(2, 2, 2)) as run,
        ):
            self.calls.attach_mock(run, "run")
            out = backend.forward_decode(
                self.layer, batch, projections, projections[1], projections[1]
            )
        self.assertTrue(torch.equal(self.conv_pool, conv))
        self.assertTrue(torch.equal(self.ssm_pool, ssm))
        return out, covered, run, backend.track_mamba_state_decode

    def test_replayssm_ring_declines_before_any_state_write(self):
        """The ring holds a slot's latest updates outside the state pool, which
        the fused kernel would read stale and overwrite."""
        out, covered, run, track = self._decode(
            replayssm_write_pos=torch.zeros(2, dtype=torch.int32)
        )
        self.assertIsNone(out)
        self.assertFalse(self.layer._gdn_aiter_fused_decode_consumed)
        covered.assert_not_called()
        run.assert_not_called()
        track.assert_not_called()

    def test_consumed_step_tracks_its_layer(self):
        """Prefix-cache tracking runs after the fused step, with the layer id,
        as for the unfused one; the layer's gate reaches the predicate and
        the launch."""
        out, covered, run, track = self._decode(replayssm_write_pos=None)
        self.assertIs(out, run.return_value)
        for call in (covered, run):
            self.assertEqual(call.call_args.kwargs["gate_activation"], "sigmoid")
        self.assertTrue(self.layer._gdn_aiter_fused_decode_consumed)
        self.assertEqual(track.call_args.args[-1], self.layer.layer_id)
        # Tracking copies the states the launch has just written.
        self.assertEqual([c[0] for c in self.calls.mock_calls], ["run", "track"])

    def test_padding_rows_of_an_eager_decode_hold_the_pad_slot_id(self):
        """AITER's kernel takes a state slot in one row only, while every row
        that DP attention pads maps to the reserved slot 0. The other decode
        kernels keep the slots they had."""
        requests, slots = torch.tensor([2, 1, 0, 0]), torch.tensor([0, 7, 13])
        metadata = _eager_metadata(requests, slots)
        self.assertEqual(
            metadata.aiter_fused_decode_slots.tolist(),
            [13, 7, PAD_SLOT_ID, PAD_SLOT_ID],
        )
        self.assertEqual(metadata.mamba_cache_indices.tolist(), [13, 7, 0, 0])
        for kwargs in ({"enabled": False}, {"forward_mode": ForwardMode.EXTEND}):
            with self.subTest(**kwargs):
                metadata = _eager_metadata(requests, slots, **kwargs)
                self.assertIsNone(metadata.aiter_fused_decode_slots)

    def test_model_refuses_a_backend_that_ignores_the_offer(self):
        """A backend that runs the projections without consuming the offer has
        written the state; the unfused chain must not write it again."""
        module = types.SimpleNamespace(
            attn=lambda *args, **kwargs: torch.zeros(2, 2, 2),
            norm=_gated_norm("swish", width=2),
            aiter_fused_decode_conv_bias=torch.zeros(6),
        )
        with self.assertRaisesRegex(RuntimeError, "without consuming"):
            qwen3_5.Qwen3_5GatedDeltaNet._forward_aiter_fused_decode(
                module, None, torch.ones(2, 8), torch.ones(2, 4)
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
