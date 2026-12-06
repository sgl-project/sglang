"""Test shared-expert dispatch and stream ordering without CUDA execution."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # Install the CPU stub before importing model modules.

from sglang.srt.layers.moe import gluon_backend, mega_moe  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.models import deepseek_v2  # noqa: E402
from sglang.srt.models.deepseek_common import moe_transport  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSharedExpertDispatcher(CustomTestCase):
    def test_dispatch_respects_external_shared_expert(self):
        for mode in ("full", "piecewise", "eager"):
            for skip in (False, True):
                with self.subTest(mode=mode, skip=skip):
                    moe = SimpleNamespace(
                        gate=SimpleNamespace(e_score_correction_bias_vl=None),
                        is_hash=False,
                        _enable_a2a_moe=False,
                        alt_stream=object(),
                        num_fused_shared_experts=0,
                        layer_id=0,
                        _can_dual_stream_graph=Mock(return_value=mode == "piecewise"),
                        forward_normal=Mock(return_value="normal"),
                        forward_normal_dual_stream=Mock(return_value="dual"),
                    )
                    with (
                        patch.object(
                            gluon_backend, "should_use_gluon_moe", return_value=False
                        ),
                        patch.object(
                            mega_moe, "should_use_mega_moe", return_value=False
                        ),
                        patch.object(
                            deepseek_v2,
                            "get_is_capture_mode",
                            return_value=mode == "full",
                        ),
                        patch.object(
                            deepseek_v2,
                            "is_in_breakable_cuda_graph",
                            return_value=False,
                        ),
                        patch.object(
                            deepseek_v2,
                            "get_forward",
                            return_value=SimpleNamespace(mlp_reduce_scatter=False),
                        ),
                        patch.object(
                            deepseek_v2,
                            "dsv2_flashinfer_moe_dual_stream_graph",
                            return_value="piecewise",
                        ) as piecewise,
                    ):
                        result = deepseek_v2.DeepseekV2MoE.forward(
                            moe, torch.zeros((2, 4)), skip_shared_experts=skip
                        )
                    expected = (
                        "normal"
                        if skip
                        else {
                            "eager": "normal",
                            "full": "dual",
                            "piecewise": "piecewise",
                        }[mode]
                    )
                    self.assertEqual(result, expected)
                    if skip:
                        self.assertIs(
                            moe.forward_normal.call_args.kwargs["skip_shared_experts"],
                            True,
                        )
                        moe.forward_normal_dual_stream.assert_not_called()
                        piecewise.assert_not_called()


class TestSharedExpertTransport(CustomTestCase):
    def test_local_shared_is_added_once_after_routed_return(self):
        for capture in (False, True):
            with self.subTest(capture=capture):
                self._expect_order(capture)

    def _expect_order(self, capture):
        events = []
        main = Mock()
        auxiliary = Mock()
        main.wait_stream.side_effect = lambda other: events.append(("join", other))
        auxiliary.wait_stream.side_effect = lambda other: events.append(("fork", other))
        stream_stack = [main]
        local = SimpleNamespace(shape=(1, 1), is_cuda=True)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        @contextmanager
        def switch_stream(stream):
            stream_stack.append(stream)
            try:
                yield
            finally:
                stream_stack.pop()

        def shared(rows):
            self.assertIs(rows, local)
            events.append(("shared", stream_stack[-1]))
            return torch.tensor([[4.0]])

        def gather(rows, forward_batch):
            self.assertIs(rows, local)
            self.assertIs(forward_batch, batch)
            events.append(("gather", stream_stack[-1]))
            return torch.zeros((1, 1))

        def return_to_local(routed, forward_batch, _):
            self.assertIs(forward_batch, batch)
            events.append(("return", stream_stack[-1]))
            return routed

        moe = SimpleNamespace(
            shared_experts=object(),
            _shared_expert_tp1=True,
            alt_stream=auxiliary,
            num_fused_shared_experts=0,
            _forward_shared_experts=shared,
        )
        parallel = SimpleNamespace(
            tp_size=8, attn_dp_size=8, attn_tp_size=1, attn_cp_size=1
        )
        with (
            patch.object(moe_transport, "_is_cuda", True, create=True),
            patch.object(moe_transport, "_is_hip", False),
            patch.object(moe_transport, "SHARED_EXPERT_LOCAL", True),
            patch.object(moe_transport, "get_moe_a2a_backend", return_value=object()),
            patch.object(moe_transport, "get_parallel", return_value=parallel),
            patch.object(moe_transport, "select_dp_return", return_value=None),
            patch.object(
                moe_transport, "get_is_capture_mode", return_value=capture, create=True
            ),
            patch.object(
                moe_transport,
                "is_in_breakable_cuda_graph",
                return_value=False,
                create=True,
            ),
            patch.object(
                moe_transport,
                "is_in_tc_piecewise_cuda_graph",
                return_value=False,
                create=True,
            ),
            patch.object(moe_transport, "dp_gather", side_effect=gather),
            patch.object(
                moe_transport, "return_to_dp_local", side_effect=return_to_local
            ),
            patch.object(torch.cuda, "current_stream", return_value=main),
            patch.object(torch.cuda, "stream", side_effect=switch_stream),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=capture
            ),
        ):
            stage = moe_transport.MoeRowTransport(
                moe,
                local,
                batch,
                None,
                None,
                boundary_reduction="rs",
                use_cp=False,
                moe_gather=True,
                attn_scatter=False,
            )
            self.assertTrue(stage.do_shared_local)
            events.append(("routed", stream_stack[-1]))
            result = stage.return_output(torch.tensor([[23.0]]))

        prefix = (
            [("fork", main), ("shared", auxiliary)] if capture else [("shared", main)]
        )
        expected = prefix + [("gather", main), ("routed", main), ("return", main)]
        if capture:
            expected.append(("join", auxiliary))
        self.assertEqual(events, expected)
        torch.testing.assert_close(result, torch.tensor([[27.0]]))


if __name__ == "__main__":
    unittest.main()
