# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Weight load reserves the trtllm-gen MXFP4 MoE workspace on a standalone or prefill
server (a disaggregated decode server skips it). Non-gated ReLU2 experts that run
without combine (Ergo) reserve nothing: they skip FlashInfer's finalize, the only step
that takes the workspace. Combined ReLU2 experts size it for ReLU2; sized for a gated
SwiGLU, FlashInfer expects twice the first-projection scales and rejects the weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from flashinfer.tllm_enums import ActivationType

# The quantization package must load before the MoE runner (circular import otherwise).
import sglang.srt.layers.quantization.mxfp4  # noqa: F401
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.runtime_context import get_disagg, get_resources, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN, INTER, EXPERTS, TOP_K = 64, 32, 4, 2
WORKSPACE_BYTES = 4096


def _relu2_layer(*, no_combine):
    # Non-gated MXFP4 experts: one INTER row block each, two FP4 values a byte and
    # one UE8M0 scale per 32 values.
    return SimpleNamespace(
        moe_runner_config=MoeRunnerConfig(
            activation="relu2", is_gated=False, no_combine=no_combine
        ),
        num_experts=EXPERTS,
        num_local_experts=EXPERTS,
        top_k=TOP_K,
        w13_weight=torch.zeros(EXPERTS, INTER, HIDDEN // 2, dtype=torch.uint8),
        w13_weight_scale=torch.zeros(EXPERTS, INTER, HIDDEN // 32, dtype=torch.uint8),
        w2_weight=torch.zeros(EXPERTS, HIDDEN, INTER // 2, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(EXPERTS, HIDDEN, INTER // 32, dtype=torch.uint8),
    )


class TestReserveTrtllmMxfp4MoeWorkspace(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        # A standalone server: not disaggregated, so weight load reserves the workspace.
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
        self.assertEqual(get_disagg().disaggregation_mode, "null")

    def _reserve(self, layer):
        with patch(
            "flashinfer.fused_moe.trtllm_fused_moe_workspace_size",
            return_value=WORKSPACE_BYTES,
        ) as size:
            flashinfer_trtllm.reserve_trtllm_mxfp4_moe_workspace(
                layer=layer,
                hidden_size=HIDDEN,
                intermediate_size=INTER,
                precision="default",
            )
        workspace = get_resources().buffers.get(flashinfer_trtllm._MXFP4_MOE_WORKSPACE)
        return size, workspace

    def test_no_combine_relu2_experts_reserve_nothing(self):
        size, workspace = self._reserve(_relu2_layer(no_combine=True))
        size.assert_not_called()
        self.assertIsNone(workspace)

    def test_combined_relu2_experts_size_a_relu2_workspace(self):
        size, workspace = self._reserve(_relu2_layer(no_combine=False))
        self.assertEqual(
            size.call_args.kwargs["activation_type"], ActivationType.Relu2.value
        )
        self.assertEqual(workspace.numel(), WORKSPACE_BYTES)


if __name__ == "__main__":
    unittest.main()
