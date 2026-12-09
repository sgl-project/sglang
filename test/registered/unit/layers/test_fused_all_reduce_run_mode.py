"""A run that asked for the ordinary collective must not request or fire the fused push plane.

That covers `--disable-custom-all-reduce`, `--enable-deterministic-inference` and batch-invariant mode.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import sglang.srt.batch_invariant_ops as batch_invariant_ops  # noqa: E402
from sglang.srt.batch_invariant_ops import (  # noqa: E402
    batch_invariant_ops as invariant_ops,
)
from sglang.srt.layers.moe import qwen4_decode  # noqa: E402
from sglang.srt.layers.quantization import (  # noqa: E402
    mxfp4_flashinfer_trtllm_moe as fused_ar,
)
from sglang.srt.models import minimax_m3, qwen4_exp  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    get_context,
    get_exec,
    get_forward,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def run_config(**fields):
    """Publish the config a run gets, from real ``ServerArgs`` fields."""
    return get_context().override_server_args(device="cuda", tp_size=4, **fields)


class _Qwen4MoeBlock:
    """The Qwen4 decode-finalize preconditions, without loading a model."""

    supports_deferred_finalize = True
    num_experts = 512
    experts = SimpleNamespace(w13_weight=SimpleNamespace(dtype=torch.bfloat16))
    shared_expert_gate = object()
    enable_shared_expert_fusion = False
    alt_stream = None

    def __call__(self, hidden_states, *args, **kwargs):
        return hidden_states


class TestFusedAllReduceRunMode(CustomTestCase):
    def _minimax_fuses_push_plane(self) -> bool:
        # A CPU runner reports neither CUDA nor an SM90+ device, so stub the probes.
        with (
            patch.object(minimax_m3, "_is_cuda", True),
            patch.object(
                minimax_m3, "get_platform", lambda: SimpleNamespace(device_sm=90)
            ),
        ):
            return minimax_m3._uses_push_plane_fusion()

    def _can_fuse_all_reduce(self) -> bool:
        lease = SimpleNamespace(
            world_size=get_parallel().tp_size,
            request=SimpleNamespace(push_slot_bytes=1 << 20),
            get_communicator=None,
        )
        with (
            patch.object(fused_ar, "_fused_all_reduce_lease", lease),
            patch.object(fused_ar, "_fused_all_reduce_registered", True),
            patch.object(fused_ar.ar_fusion, "fits_push_slot", lambda *a: True),
        ):
            return fused_ar.can_fuse_all_reduce(1, 64)

    def _register_requests_a_workspace(self) -> bool:
        """Whether registering the fused collective asks for a multicast lease."""
        from sglang.srt.distributed.device_communicators import symm_workspace

        request = MagicMock(return_value="lease")
        with (
            patch.object(fused_ar, "_fused_all_reduce_lease", None),
            patch.object(fused_ar, "_fused_all_reduce_registered", False),
            patch.object(symm_workspace, "request_group_workspace", request),
            get_parallel().override(tp_group=SimpleNamespace()),
        ):
            fused_ar.register_fused_all_reduce_comm(max_push_size=4 * 1024 * 1024)
            return request.called

    def _qwen4_decode_lease(self):
        mlp = SimpleNamespace(
            supports_deferred_finalize=True,
            num_experts=512,
            experts=SimpleNamespace(w13_weight=SimpleNamespace(dtype=torch.bfloat16)),
            shared_expert_gate=object(),
            enable_shared_expert_fusion=False,
        )
        # A CPU runner reports no CUDA and no SM10x device; the lease accessor is the
        # one named stub, so the test can observe whether it was called.
        lease = MagicMock(return_value="lease")
        with (
            patch.object(qwen4_decode.torch.cuda, "is_available", lambda: True),
            patch.object(
                qwen4_decode.torch.cuda, "get_device_capability", lambda: (10, 0)
            ),
            patch.object(qwen4_decode, "_get_decode_lease", lease),
        ):
            prepared = qwen4_decode.prepare_qwen4_decode_comm(mlp)
        return prepared, lease.called

    def _qwen4_cached_lease(self):
        """The lease the Qwen4 layer caches while it is constructed."""
        # `_is_cuda` is a probe a CPU runner cannot satisfy, and a real
        # Qwen2MoeSparseMoeBlock needs weights, so both are stubbed; the SM10x probe
        # and the lease accessor are stubbed for the same reason as above.
        with (
            patch.object(qwen4_exp, "_is_cuda", True),
            patch.object(qwen4_exp, "Qwen2MoeSparseMoeBlock", _Qwen4MoeBlock),
            patch.object(qwen4_decode.torch.cuda, "is_available", lambda: True),
            patch.object(
                qwen4_decode.torch.cuda, "get_device_capability", lambda: (10, 0)
            ),
            patch.object(qwen4_decode, "_get_decode_lease", lambda: "lease"),
        ):
            return qwen4_exp._prepare_decode_moe_comm(_Qwen4MoeBlock())

    def _qwen4_ffn_branch(self, lease) -> str:
        """Which branch the real FFN selector takes for a layer holding ``lease``."""
        fused = MagicMock(return_value=torch.zeros(1, 8, dtype=torch.bfloat16))
        plain = SimpleNamespace(finish=lambda x: x, defer_moe_finalize=False)
        exit_ctx = MagicMock()
        exit_ctx.__enter__ = MagicMock(return_value=plain)
        exit_ctx.__exit__ = MagicMock(return_value=False)
        layer = SimpleNamespace(
            _decode_moe_comm=lease,
            ffn_boundary=SimpleNamespace(
                prepare=lambda h, b: h,
                complete_now=lambda h, b, already_reduced: h,
                exit=MagicMock(return_value=exit_ctx),
            ),
            mlp=_Qwen4MoeBlock(),
        )
        with (
            patch.object(qwen4_decode, "qwen4_decode_moe", fused),
            get_forward().scoped(attn_input_scattered=False),
        ):
            qwen4_exp.Qwen4ExpLayerExtensionMixin._run_ffn_stage(
                layer, torch.zeros(1, 8, dtype=torch.bfloat16), SimpleNamespace()
            )
        return "fused" if fused.called else "plain"

    def _assert_stands_down(self):
        """Every site that selects, registers or fires the push plane declines."""
        with self.subTest(site="minimax-predicate"):
            self.assertFalse(self._minimax_fuses_push_plane())
        with self.subTest(site="per-forward-gate"):
            self.assertFalse(self._can_fuse_all_reduce())
        with self.subTest(site="registration"):
            self.assertFalse(self._register_requests_a_workspace())
        with self.subTest(site="qwen4-finalize"):
            prepared, lease_requested = self._qwen4_decode_lease()
            self.assertIsNone(prepared)
            self.assertFalse(
                lease_requested, "a disabled run must not request the lease"
            )

    def test_default_run_keeps_the_push_plane(self):
        with run_config():
            execution = get_exec()
            self.assertFalse(execution.comm.disable_custom_all_reduce)
            self.assertFalse(execution.deterministic.enable_deterministic_inference)
            self.assertTrue(self._minimax_fuses_push_plane())
            self.assertTrue(self._can_fuse_all_reduce())
            self.assertTrue(self._register_requests_a_workspace())
            prepared, lease_requested = self._qwen4_decode_lease()
            self.assertEqual(prepared, "lease")
            self.assertTrue(lease_requested)

    def test_disable_custom_all_reduce_stands_down(self):
        with run_config(disable_custom_all_reduce=True):
            execution = get_exec()
            self.assertTrue(execution.comm.disable_custom_all_reduce)
            self.assertFalse(execution.deterministic.enable_deterministic_inference)
            self._assert_stands_down()

    def test_deterministic_inference_stands_down(self):
        with run_config(
            enable_deterministic_inference=True, disable_custom_all_reduce=False
        ):
            execution = get_exec()
            self.assertFalse(execution.comm.disable_custom_all_reduce)
            self.assertTrue(execution.deterministic.enable_deterministic_inference)
            self._assert_stands_down()

    def test_both_flags_stand_down(self):
        with run_config(
            disable_custom_all_reduce=True, enable_deterministic_inference=True
        ):
            execution = get_exec()
            self.assertTrue(execution.comm.disable_custom_all_reduce)
            self.assertTrue(execution.deterministic.enable_deterministic_inference)
            self._assert_stands_down()

    def test_qwen4_forward_stands_down_after_the_mode_turns_on(self):
        """The mode can be turned on after the lease is cached; the selector must stand down."""
        with run_config():
            lease = self._qwen4_cached_lease()
            self.assertEqual(lease, "lease")
            self.assertEqual(self._qwen4_ffn_branch(lease), "fused")
            # The mode entry asks for an accelerator dispatch key and a CPU runner
            # has none, so name CPU for the registration; the context manager itself
            # is the production one, as in test_batch_invariant_context.py.
            with (
                patch.object(
                    invariant_ops, "get_dispatch_device_backend", lambda: "CPU"
                ),
                batch_invariant_ops.set_batch_invariant_mode(True),
            ):
                self.assertTrue(batch_invariant_ops.is_batch_invariant_mode_enabled())
                self.assertEqual(self._qwen4_ffn_branch(lease), "plain")
            self.assertFalse(batch_invariant_ops.is_batch_invariant_mode_enabled())
            self.assertEqual(self._qwen4_ffn_branch(lease), "fused")

    def test_batch_invariant_mode_stands_down_the_forward_gate(self):
        """Runner init enables batch-invariant mode; the shared gate must stand down."""
        with run_config():
            with patch.object(
                batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: True
            ):
                self._assert_stands_down()

    def test_unrelated_comm_knobs_keep_the_push_plane(self):
        """Only the run-mode fields decide; symmetric-memory knobs must not."""
        with run_config(enable_symm_mem=True, enable_torch_symm_mem=True):
            self.assertTrue(self._minimax_fuses_push_plane())
            self.assertTrue(self._can_fuse_all_reduce())
            self.assertTrue(self._register_requests_a_workspace())


if __name__ == "__main__":
    unittest.main()
