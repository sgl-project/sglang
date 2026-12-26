from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    CanaryPass,
    VerifyPlan,
)
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.endpoint import (
    CanaryEndpoint,
    build_endpoints_from_group,
)
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.state import (
    ViolationLog,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import DEFAULT_DEVICE, make_band
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=20, suite="extra-a-test-1-gpu-small-amd")


def _make_endpoint(*, device, kernel_kind=CanaryLaunchTag.HEAD_FULL):
    canary_buf = torch.zeros(4, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device)
    verify_slot_view = torch.zeros(1, dtype=torch.int64, device=device)
    write_slot_view = torch.zeros(1, dtype=torch.int64, device=device)
    kernel_view = torch.zeros(1, dtype=torch.int64, device=device)
    enable_chain_position_assert = torch.ones(1, dtype=torch.int32, device=device)
    return CanaryEndpoint(
        kernel_kind=kernel_kind,
        canary_buf=canary_buf,
        real_kv_sources=(),
        verify_slot_counter_view=verify_slot_view,
        write_slot_counter_view=write_slot_view,
        kernel_run_counter_view=kernel_view,
        enable_chain_position_assert=enable_chain_position_assert,
    )


def _make_kernel_args(device):
    verify_plan = VerifyPlan.allocate(verify_capacity=1, device=device)
    write_plan = WritePlan.allocate(write_req_capacity=1, device=device)
    log = ViolationLog.allocate(ring_capacity=2, device=device)
    return SimpleNamespace(
        verify_plan=verify_plan,
        write_plan=write_plan,
        violation_log=log,
        input_ids=torch.zeros(1, dtype=torch.int64, device=device),
        positions=torch.zeros(1, dtype=torch.int64, device=device),
        write_rows=torch.zeros(1, dtype=torch.int64, device=device),
        enable_verify_token_assert=False,
        expected_inputs=None,
        real_kv_hash_mode=RealKvHashMode.NONE,
    )


class TestSelfUnitEndpoint(CustomTestCase):
    def setUp(self):
        self.device = DEFAULT_DEVICE

    def test_launch_sweep_only_calls_verify(self):
        """Verify sweep launch invokes only the verify kernel."""
        calls: list[str] = []
        with (
            patch.object(
                endpoint_module,
                "launch_canary_verify_kernel",
                lambda **kwargs: calls.append("verify"),
            ),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: calls.append("write"),
            ),
        ):
            ep = _make_endpoint(
                device=self.device, kernel_kind=CanaryLaunchTag.SWEEP_FULL
            )
            args = _make_kernel_args(self.device)
            ep.launch_sweep(
                verify_plan=args.verify_plan,
                violation_log=args.violation_log,
                real_kv_hash_mode=args.real_kv_hash_mode,
            )
        self.assertEqual(calls, ["verify"])

    def test_launch_per_forward_passes_kernel_kind(self):
        """Verify per-forward launch passes the endpoint kernel kind."""
        captured: list[tuple[str, CanaryLaunchTag]] = []
        with (
            patch.object(
                endpoint_module,
                "launch_canary_verify_kernel",
                lambda **kwargs: captured.append(
                    ("verify", kwargs["context"].kernel_kind)
                ),
            ),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: captured.append(
                    ("write", kwargs["context"].kernel_kind)
                ),
            ),
        ):
            ep = _make_endpoint(
                device=self.device, kernel_kind=CanaryLaunchTag.TAIL_SWA
            )
            args = _make_kernel_args(self.device)
            ep.launch_per_forward(
                verify_plan=args.verify_plan,
                write_plan=args.write_plan,
                input_ids=args.input_ids,
                positions=args.positions,
                write_rows=args.write_rows,
                enable_verify_token_assert=args.enable_verify_token_assert,
                expected_inputs=args.expected_inputs,
                violation_log=args.violation_log,
                real_kv_hash_mode=args.real_kv_hash_mode,
            )
        self.assertIn(("verify", CanaryLaunchTag.TAIL_SWA), captured)
        self.assertIn(("write", CanaryLaunchTag.TAIL_SWA), captured)

    def test_each_pass_checks_and_writes_its_part_of_the_one_label(self):
        """The head checks the prefix's identity and stamps the new rows', the
        tail checks the prefix's fingerprints too and seals the new rows, the
        sweep checks both; all three over the band's one set of label rows. A
        head checking fingerprints would read rows its own tail seals later."""
        group = make_band(device=self.device, has_real_kv=True)
        tags = len(CanaryLaunchTag)
        device_state = SimpleNamespace(
            verify_slot_counters=torch.zeros(
                tags, dtype=torch.int64, device=self.device
            ),
            write_slot_counters=torch.zeros(
                tags, dtype=torch.int64, device=self.device
            ),
            kernel_run_counters=torch.zeros(
                tags, dtype=torch.int64, device=self.device
            ),
            enable_chain_position_assert=torch.ones(
                1, dtype=torch.int32, device=self.device
            ),
        )
        launched = []

        def record(kernel):
            def launch(**kwargs):
                context = kwargs["context"]
                self.assertIs(context.canary_buf, group.labels)
                expected_counter = (
                    device_state.verify_slot_counters
                    if kernel == "verify"
                    else device_state.write_slot_counters
                )[context.kernel_kind.value : context.kernel_kind.value + 1]
                self.assertEqual(
                    context.slot_run_counter.data_ptr(), expected_counter.data_ptr()
                )
                if kernel == "write":
                    head = context.kernel_kind.canary_pass is CanaryPass.HEAD
                    self.assertEqual(kwargs["enable_write_input_assert"], head)
                    self.assertIs(
                        kwargs["expected_input_tokens"], oracle.tokens if head else None
                    )
                    self.assertIs(
                        kwargs["expected_input_positions"],
                        oracle.positions if head else None,
                    )
                launched.append(
                    (
                        context.kernel_kind.canary_pass,
                        kernel,
                        kwargs.get("check_fingerprint", kwargs.get("seal")),
                        len(context.real_kv_sources),
                    )
                )

            return launch

        with (
            patch.object(
                endpoint_module, "launch_canary_verify_kernel", record("verify")
            ),
            patch.object(
                endpoint_module, "launch_canary_write_kernel", record("write")
            ),
        ):
            args = _make_kernel_args(self.device)
            oracle = ExpectedInputs.allocate(capacity=1, device=self.device)
            for endpoint in build_endpoints_from_group(
                group=group, device_state=device_state
            ):
                if endpoint.kernel_kind.canary_pass is CanaryPass.SWEEP:
                    endpoint.launch_sweep(
                        verify_plan=args.verify_plan,
                        violation_log=args.violation_log,
                        real_kv_hash_mode=args.real_kv_hash_mode,
                    )
                    continue
                endpoint.launch_per_forward(
                    verify_plan=args.verify_plan,
                    write_plan=args.write_plan,
                    input_ids=args.input_ids,
                    positions=args.positions,
                    write_rows=args.write_rows,
                    enable_verify_token_assert=False,
                    expected_inputs=oracle,
                    violation_log=args.violation_log,
                    real_kv_hash_mode=args.real_kv_hash_mode,
                )
        # (pass, kernel, fingerprint checked or row sealed, fingerprint sources)
        self.assertEqual(
            launched,
            [
                (CanaryPass.HEAD, "verify", False, 0),
                (CanaryPass.HEAD, "write", False, 0),
                (CanaryPass.TAIL, "verify", True, 1),
                (CanaryPass.TAIL, "write", True, 1),
                (CanaryPass.SWEEP, "verify", True, 1),
            ],
        )

    def test_endpoint_shares_violation_log_across_launches(self):
        """Verify endpoints can reuse the same violation log."""
        captured_rings: list[int] = []
        with (
            patch.object(
                endpoint_module,
                "launch_canary_verify_kernel",
                lambda **kwargs: captured_rings.append(
                    kwargs["context"].violation_ring.data_ptr()
                ),
            ),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: None,
            ),
        ):
            shared_log = ViolationLog.allocate(ring_capacity=2, device=self.device)
            ep_a = _make_endpoint(
                device=self.device, kernel_kind=CanaryLaunchTag.SWEEP_FULL
            )
            ep_b = _make_endpoint(
                device=self.device, kernel_kind=CanaryLaunchTag.SWEEP_FULL
            )

            plan = VerifyPlan.allocate(verify_capacity=1, device=self.device)
            ep_a.launch_sweep(
                verify_plan=plan,
                violation_log=shared_log,
                real_kv_hash_mode=RealKvHashMode.NONE,
            )
            ep_b.launch_sweep(
                verify_plan=plan,
                violation_log=shared_log,
                real_kv_hash_mode=RealKvHashMode.NONE,
            )
        self.assertEqual(captured_rings[0], captured_rings[1])
        self.assertEqual(captured_rings[0], shared_log.violation_ring.data_ptr())

    def test_endpoints_write_the_rows_resolve_gave_them(self):
        """The plan resolved each band's new rows before the forward; an endpoint
        that indexed the window table again would write other rows, ones the
        scheduler may have reassigned since."""
        captured: list[torch.Tensor] = []
        with (
            patch.object(
                endpoint_module, "launch_canary_verify_kernel", lambda **kwargs: None
            ),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: captured.append(kwargs["out_cache_loc"]),
            ),
        ):
            args = _make_kernel_args(self.device)
            for kernel_kind in (CanaryLaunchTag.HEAD_SWA, CanaryLaunchTag.TAIL_FULL):
                _make_endpoint(
                    device=self.device, kernel_kind=kernel_kind
                ).launch_per_forward(
                    verify_plan=args.verify_plan,
                    write_plan=args.write_plan,
                    input_ids=args.input_ids,
                    positions=args.positions,
                    write_rows=args.write_rows,
                    enable_verify_token_assert=args.enable_verify_token_assert,
                    expected_inputs=args.expected_inputs,
                    violation_log=args.violation_log,
                    real_kv_hash_mode=args.real_kv_hash_mode,
                )
        self.assertEqual(len(captured), 2)
        for rows in captured:
            self.assertIs(rows, args.write_rows)


if __name__ == "__main__":
    unittest.main()
