"""Unit tests for the FlashInfer KDA prefill kernel wrapper and its dispatch.

Both cases are regressions from serving Kimi-K3 with the radix cache on
SM103. FlashInfer's ``recurrent_kda`` runs one of two kernels for a packed
prefill: the flash prefill kernel when some sequence extends more than one
token, and the grouped recurrent kernel otherwise. The grouped kernel binds
``dt_bias`` with a unit leading stride and reads the state pool as bf16.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.kda_backend import KDAKernelDispatcher
from sglang.srt.layers.attention.linear.kernels.kda_b12x_prefill import (
    FlashInferB12xKDAPrefillKernel,
)
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
    FlashInferKDAPrefillKernel,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

H, K, V = 4, 128, 128


def _make_inputs(num_tokens, seq_lens):
    q = torch.zeros(1, num_tokens, H, K, dtype=torch.bfloat16)
    g = torch.zeros(1, num_tokens, H, K, dtype=torch.bfloat16)
    beta = torch.zeros(1, num_tokens, H, dtype=torch.bfloat16)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens), 0)))
    return dict(
        q=q,
        k=q.clone(),
        v=q.clone(),
        g=g,
        beta=beta,
        ssm_states=torch.zeros(8, H, V, K, dtype=torch.float32),
        cache_indices=torch.arange(1, len(seq_lens) + 1),
        query_start_loc=cu,
    )


class _RecurrentKDAContract:
    """Stand-in for ``flashinfer.kda.recurrent_kda`` that enforces the parts
    of the grouped kernel's tensor contract the wrapper is responsible for.

    FlashInfer compiles the grouped kernel with
    ``mark_layout_dynamic(leading_dim=0)`` on ``dt_bias``; CuTe then requires
    ``dt_bias.stride(0) == 1`` and rejects a ``[H, K]`` view ("Expected
    strides[leading_dim] == 1, but got 128").
    """

    def __init__(self):
        self.dt_bias = None

    def __call__(self, q, k, v, g, beta, A_log, dt_bias, **kwargs):
        if dt_bias.stride(0) != 1:
            raise RuntimeError(
                f"Expected strides[leading_dim] == 1, but got {dt_bias.stride(0)}."
            )
        if dt_bias.dtype != torch.float32 or dt_bias.numel() != q.shape[2] * K:
            raise RuntimeError("dt_bias must be float32 with H*K elements")
        self.dt_bias = dt_bias
        return torch.zeros_like(v), None


class _RecordingKernel:
    supports_safe_gate = True
    supports_track_state_snapshot = True

    def __init__(self):
        self.calls = 0

    def extend(self, *args, **kwargs):
        self.calls += 1
        return args[2], None


class TestFlashInferKDAPrefillDtBias(CustomTestCase):
    def test_dt_bias_is_passed_flat_with_unit_stride(self):
        """A ``[H, K]`` ``dt_bias`` (how the layer stores it) must reach FlashInfer
        flattened to ``[H*K]``: the grouped kernel's layout binding rejects a
        two-dimensional view, which surfaced as a compile error on the first
        extend that reused a cached prefix."""
        kernel = FlashInferKDAPrefillKernel.__new__(FlashInferKDAPrefillKernel)
        kernel._recurrent_kda = fake = _RecurrentKDAContract()
        dt_bias = torch.arange(H * K, dtype=torch.float32).view(H, K)
        inputs = _make_inputs(num_tokens=6, seq_lens=[6])

        with patch(
            "sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill"
            ".flashinfer_kda_min_engine_seqs",
            return_value=1,
        ):
            out = kernel.extend(
                inputs.pop("q"),
                inputs.pop("k"),
                inputs.pop("v"),
                inputs.pop("g"),
                inputs.pop("beta"),
                A_log=torch.zeros(H),
                dt_bias=dt_bias,
                lower_bound=-5.0,
                **inputs,
            )

        self.assertEqual(out.shape, (1, 6, H, V))
        self.assertEqual(fake.dt_bias.shape, (H * K,))
        # Same values in the same order as the layer's parameter.
        self.assertTrue(torch.equal(fake.dt_bias, dt_bias.reshape(-1)))


class TestFlashInferKDAPrefillDispatch(CustomTestCase):
    def _make_dispatcher(self):
        flashinfer_kernel = _RecordingKernel()
        with (
            patch(
                "sglang.srt.layers.attention.linear.kda_backend.is_cuda",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill"
                ".FlashInferKDAPrefillKernel",
                return_value=flashinfer_kernel,
            ),
        ):
            dispatcher = KDAKernelDispatcher(
                decode_backend=LinearAttnKernelBackend.TRITON,
                prefill_backend=LinearAttnKernelBackend.FLASHINFER,
                verify_backend=LinearAttnKernelBackend.TRITON,
            )
        self.assertIsInstance(dispatcher.triton_kernel, TritonKDAKernel)
        dispatcher.triton_kernel = triton_kernel = _RecordingKernel()
        return dispatcher, flashinfer_kernel, triton_kernel

    def _extend(self, dispatcher, num_tokens, seq_lens):
        inputs = _make_inputs(num_tokens, seq_lens)
        return dispatcher.extend(
            inputs.pop("q"),
            inputs.pop("k"),
            inputs.pop("v"),
            inputs.pop("g"),
            inputs.pop("beta"),
            A_log=torch.zeros(H),
            dt_bias=torch.zeros(H * K),
            lower_bound=-5.0,
            **inputs,
        )

    def test_one_token_per_sequence_batch_goes_to_triton(self):
        """A packed batch where every sequence extends exactly one token (e.g.
        retracted requests re-entering with a fully cached prefix) would make
        FlashInfer pick its grouped recurrent kernel, which reads the state pool
        as bf16; the KDA pool is fp32, so the launch fails to compile
        ("autovec_copy only supports equal ... bit widths"). Such batches must
        run on Triton, not just the single-sequence ``T == 1`` case."""
        dispatcher, flashinfer_kernel, triton_kernel = self._make_dispatcher()

        self._extend(dispatcher, num_tokens=4, seq_lens=[1, 1, 1, 1])

        self.assertEqual(triton_kernel.calls, 1)
        self.assertEqual(flashinfer_kernel.calls, 0)

    def test_multi_token_batch_stays_on_flashinfer(self):
        """Once any sequence extends more than one token FlashInfer takes the
        flash prefill kernel, which accepts the fp32 pool; the reroute must not
        widen into a blanket Triton fallback for ordinary prefills."""
        dispatcher, flashinfer_kernel, triton_kernel = self._make_dispatcher()

        self._extend(dispatcher, num_tokens=5, seq_lens=[2, 1, 1, 1])

        self.assertEqual(flashinfer_kernel.calls, 1)
        self.assertEqual(triton_kernel.calls, 0)


class _FakeB12xSuite:
    """Stand-in enforcing the ``flashinfer.experimental.b12x.sequence.kda_prefill``
    plan / bind / run tensor contract without importing GPU vendor modules."""

    class PreparedCall:
        def __init__(self, run):
            self.run = run

    class Caps:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def __init__(self, *, fail_bind: bool = False):
        self.fail_bind = fail_bind
        self.plan_calls = 0
        self.bind_calls = 0
        self.run_calls = 0
        self.prepared = False

    def prepare_default(self, req):
        self.prepared = True
        req[1](None)

    def invocation_from_tensors(self, *, A_log, dt_bias, initial_state_indices):
        if A_log.ndim != 1 or A_log.dtype != torch.float32:
            raise RuntimeError("A_log must be 1D float32")
        if dt_bias.ndim != 2 or dt_bias.dtype != torch.float32:
            raise RuntimeError("dt_bias must be 2D float32")
        if initial_state_indices.dtype != torch.int32:
            raise RuntimeError("initial_state_indices must be int32")
        return (A_log.shape, dt_bias.shape)

    def plan(self, caps, *, invocation):
        self.plan_calls += 1
        suite = self

        class _Plan:
            def request(self, *, name, prepare_call):
                return (name, prepare_call)

            def scratch_specs(self):
                class _Spec:
                    nbytes = 4096

                return [_Spec()]

        _ = (caps, invocation, suite)
        return _Plan()

    def bind(self, plan_obj, **kw):
        self.bind_calls += 1
        if self.fail_bind:
            raise RuntimeError("unsupported b12x head count")
        if kw["q"].ndim != 3 or kw["raw_g"].shape != kw["q"].shape:
            raise RuntimeError("b12x expects 3D packed q/k/v/raw_g")
        if kw["dt_bias"].shape != (kw["q"].shape[1], kw["q"].shape[2]):
            raise RuntimeError("b12x expects [H, K] float32 dt_bias")
        return kw

    def run(self, bound, *, lower_bound, max_live_tokens, max_live_seqs):
        self.run_calls += 1
        assert -5.0 <= lower_bound < 0.0
        assert int(bound["num_tokens"].item()) == max_live_tokens
        assert int(bound["num_seqs"].item()) == max_live_seqs
        bound["output"].copy_(bound["v"] + 1.0)
        slots = bound["final_state_indices"].long()
        bound["recurrent_state"][slots] += 2.0


class TestFlashInferB12xKDAPrefill(CustomTestCase):
    def test_sm12x_dispatcher_selects_b12x_prefill_kernel(self):
        with (
            patch(
                "sglang.srt.layers.attention.linear.kda_backend.is_cuda",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kda_backend._is_sm12x_cuda_device",
                return_value=True,
            ),
        ):
            dispatcher = KDAKernelDispatcher(
                decode_backend=LinearAttnKernelBackend.TRITON,
                prefill_backend=LinearAttnKernelBackend.FLASHINFER,
                verify_backend=LinearAttnKernelBackend.TRITON,
            )
        self.assertIsInstance(dispatcher.extend_kernel, FlashInferB12xKDAPrefillKernel)
        self.assertFalse(dispatcher.extend_kernel.uses_state_checkpoints)
        self.assertTrue(dispatcher.extend_kernel.supports_track_state_snapshot)

    def test_rejects_non_sm12x_device_capability(self):
        with self.assertRaisesRegex(ValueError, "SM120/SM121"):
            FlashInferB12xKDAPrefillKernel(
                triton_fallback=_RecordingKernel(), device_capability=(9, 0)
            )

    def test_untracked_prefill_runs_b12x_and_caches_plan(self):
        triton_fallback = _RecordingKernel()
        kernel = FlashInferB12xKDAPrefillKernel(
            triton_fallback=triton_fallback, device_capability=(12, 1)
        )
        fake = _FakeB12xSuite()
        inputs = _make_inputs(num_tokens=64, seq_lens=[32, 32])
        inputs["v"].fill_(3.0)

        with patch(
            "sglang.srt.layers.attention.linear.kernels.kda_b12x_prefill._load_b12x_kda_prefill",
            return_value=(fake, fake),
        ):
            out1 = kernel.extend(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["g"],
                inputs["beta"],
                ssm_states=inputs["ssm_states"],
                cache_indices=inputs["cache_indices"],
                query_start_loc=inputs["query_start_loc"],
                A_log=torch.zeros(H),
                dt_bias=torch.zeros(H * K),
                lower_bound=-5.0,
                beta_is_raw=True,
            )
            out2, h2 = kernel.extend(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["g"],
                inputs["beta"],
                ssm_states=inputs["ssm_states"],
                cache_indices=inputs["cache_indices"],
                query_start_loc=inputs["query_start_loc"],
                A_log=torch.zeros(H),
                dt_bias=torch.zeros(H * K),
                lower_bound=-5.0,
                beta_is_raw=True,
                return_intermediate_states=True,
            )

        self.assertTrue(fake.prepared)
        self.assertEqual(fake.plan_calls, 1)
        self.assertEqual(fake.bind_calls, 2)
        self.assertEqual(fake.run_calls, 2)
        self.assertEqual(triton_fallback.calls, 0)
        self.assertTrue(torch.all(out1 == 4.0))
        self.assertTrue(torch.all(out2 == 4.0))
        self.assertEqual(tuple(h2.shape), (1, 0, H, V, K))
        self.assertTrue(torch.all(inputs["ssm_states"][1:3] == 4.0))

    def test_tracked_or_failed_bind_routes_to_triton_without_state_corruption(self):
        triton_fallback = _RecordingKernel()
        kernel = FlashInferB12xKDAPrefillKernel(
            triton_fallback=triton_fallback, device_capability=(12, 0)
        )
        fake = _FakeB12xSuite(fail_bind=True)
        inputs = _make_inputs(num_tokens=64, seq_lens=[64])

        # 1) Interior track snapshot bypasses b12x directly.
        out_tracked, _ = kernel.extend(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            inputs["g"],
            inputs["beta"],
            ssm_states=inputs["ssm_states"],
            cache_indices=inputs["cache_indices"],
            query_start_loc=inputs["query_start_loc"],
            A_log=torch.zeros(H),
            dt_bias=torch.zeros(H * K),
            lower_bound=-5.0,
            beta_is_raw=True,
            return_intermediate_states=True,
            track_ssm_h_src=torch.tensor([0]),
        )
        self.assertEqual(tuple(out_tracked.shape), (1, 64, H, V))
        self.assertEqual(fake.bind_calls, 0)
        self.assertEqual(triton_fallback.calls, 1)

        # 2) Bind failure falls back cleanly before run() mutates ssm_states.
        with patch(
            "sglang.srt.layers.attention.linear.kernels.kda_b12x_prefill._load_b12x_kda_prefill",
            return_value=(fake, fake),
        ):
            out_fb, _ = kernel.extend(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                inputs["g"],
                inputs["beta"],
                ssm_states=inputs["ssm_states"],
                cache_indices=inputs["cache_indices"],
                query_start_loc=inputs["query_start_loc"],
                A_log=torch.zeros(H),
                dt_bias=torch.zeros(H * K),
                lower_bound=-5.0,
                beta_is_raw=True,
            )
        self.assertEqual(tuple(out_fb.shape), (1, 64, H, V))
        self.assertEqual(fake.bind_calls, 1)
        self.assertEqual(fake.run_calls, 0)
        self.assertEqual(triton_fallback.calls, 2)
        self.assertEqual(float(inputs["ssm_states"].abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
