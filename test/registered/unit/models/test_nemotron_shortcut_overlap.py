# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Shortcut MoE overlap policy, CLC/SM overrides, and CUDA green-context capture."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
    _CUTEDSL_CLC_OVERRIDE,
    _CUTEDSL_SM_COUNT_OVERRIDE,
    _apply_clc_override,
    override_cutedsl_clc,
    override_cutedsl_sm_count,
)
from sglang.srt.models.nemotron_shortcut_overlap import (
    ShortcutMoEOverlapController,
    ShortcutMoEOverlapPolicy,
    blackwell_sku,
    get_green_side_stream,
    resolve_w4a8_overlap_policy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestShortcutMoEOverlapPolicy(CustomTestCase):
    def test_blackwell_sku_normalization(self):
        for raw, expected in (
            ("NVIDIA GB300", "B300"),
            ("NVIDIA B300 SXM6 AC", "B300"),
            ("NVIDIA_GB300", "B300"),
            ("NVIDIA B200", "B200"),
            ("NVIDIA GB200", "B200"),
            ("NVIDIA H200", None),
            ("NVIDIA H100 80GB HBM3", None),
        ):
            self.assertEqual(blackwell_sku(raw), expected)

    def test_resolve_b300_and_b200_w4a8_policies(self):
        flash_tp4 = resolve_w4a8_overlap_policy(
            num_experts=512,
            top_k=10,
            hidden_size=1536,
            intermediate_size_per_partition=1792,
            device_name="NVIDIA GB300",
        )
        self.assertIsNotNone(flash_tp4)
        self.assertEqual(flash_tp4.priority_max_tokens, 16)
        self.assertIsNone(flash_tp4.side_all_reduce_max_tokens)
        self.assertEqual(flash_tp4.green_min_tokens, 128)
        self.assertEqual(flash_tp4.green_sm_count, 104)
        self.assertIsNone(flash_tp4.clc_min_tokens)
        self.assertIsNone(flash_tp4.forces_clc(64))
        self.assertTrue(flash_tp4.elevates_main_priority(16))
        self.assertFalse(flash_tp4.elevates_main_priority(32))

        nano_tp1 = resolve_w4a8_overlap_policy(
            num_experts=512,
            top_k=10,
            hidden_size=768,
            intermediate_size_per_partition=4096,
            device_name="NVIDIA GB300",
        )
        self.assertIsNotNone(nano_tp1)
        self.assertEqual(nano_tp1.priority_max_tokens, 16)
        self.assertIsNone(nano_tp1.green_sm_count)

        b200_nano_tp2 = resolve_w4a8_overlap_policy(
            num_experts=512,
            top_k=10,
            hidden_size=768,
            intermediate_size_per_partition=2048,
            device_name="NVIDIA B200",
        )
        self.assertIsNotNone(b200_nano_tp2)

        self.assertIsNone(
            resolve_w4a8_overlap_policy(
                num_experts=512,
                top_k=10,
                hidden_size=1536,
                intermediate_size_per_partition=1792,
                device_name="NVIDIA H200",
            )
        )

    def test_env_override_policy(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(
                {
                    "side_all_reduce_max_tokens": 8,
                    "green_min_tokens": 64,
                    "clc_min_tokens": 256,
                    "green_sm_count": 96,
                },
                f,
            )
            path = f.name
        try:
            with envs.SGLANG_SHORTCUT_MOE_OVERLAP_CONFIG.override(path):
                policy = resolve_w4a8_overlap_policy(
                    num_experts=512,
                    top_k=10,
                    hidden_size=1536,
                    intermediate_size_per_partition=1792,
                    device_name="NVIDIA H200",
                )
            self.assertEqual(
                policy,
                ShortcutMoEOverlapPolicy(
                    side_all_reduce_max_tokens=8,
                    green_min_tokens=64,
                    clc_min_tokens=256,
                    green_sm_count=96,
                ),
            )
            self.assertFalse(policy.forces_clc(64))
            self.assertTrue(policy.forces_clc(256))
            self.assertFalse(policy.runs_green_side_stream(32))
            self.assertTrue(policy.runs_green_side_stream(64))

            with envs.SGLANG_SHORTCUT_MOE_OVERLAP_CONFIG.override(
                '{"priority_max_tokens": 0}'
            ):
                inline_policy = resolve_w4a8_overlap_policy(
                    num_experts=512,
                    top_k=10,
                    hidden_size=1536,
                    intermediate_size_per_partition=1792,
                    device_name="NVIDIA GB300",
                )
            self.assertEqual(
                inline_policy, ShortcutMoEOverlapPolicy(priority_max_tokens=0)
            )
            self.assertFalse(inline_policy.elevates_main_priority(1))

            with envs.SGLANG_SHORTCUT_MOE_OVERLAP_CONFIG.override("off"):
                self.assertIsNone(
                    resolve_w4a8_overlap_policy(
                        num_experts=512,
                        top_k=10,
                        hidden_size=1536,
                        intermediate_size_per_partition=1792,
                        device_name="NVIDIA GB300",
                    )
                )
        finally:
            os.unlink(path)

    def test_contextvars_and_clc_override_helper(self):
        self.assertIsNone(_CUTEDSL_CLC_OVERRIDE.get())
        self.assertIsNone(_CUTEDSL_SM_COUNT_OVERRIDE.get())
        with override_cutedsl_clc(False), override_cutedsl_sm_count(104):
            self.assertIs(_CUTEDSL_CLC_OVERRIDE.get(), False)
            self.assertEqual(_CUTEDSL_SM_COUNT_OVERRIDE.get(), 104)
        self.assertIsNone(_CUTEDSL_CLC_OVERRIDE.get())
        self.assertIsNone(_CUTEDSL_SM_COUNT_OVERRIDE.get())

        swap_ab_tactic = (
            16,
            ((512, 16), (2, 1), False),
            ((128, 16), (1, 1), False),
            (4, 4),
            True,
        )
        self.assertEqual(
            _apply_clc_override(object(), [], swap_ab_tactic, False),
            (*swap_ab_tactic[:-1], False),
        )
        # Non-SwapAB 3-tuple tactics have a tuple as the last element and stay untouched.
        noswap_tactic = (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False))
        self.assertEqual(
            _apply_clc_override(object(), [], noswap_tactic, False),
            noswap_tactic,
        )

    def test_controller_resolve_step_policy_decisions(self):
        alt = object()
        green = object()

        # Default policy: preserve autotuned CLC (None) and push-comm side epilogue at all M.
        default_ctrl = ShortcutMoEOverlapController(
            alt_stream=alt, policy=ShortcutMoEOverlapPolicy()
        )
        self.assertEqual(
            default_ctrl.resolve_step(
                num_tokens=256, has_tp_reduce=True, has_push_comm=True
            ),
            (alt, None, None, True),
        )
        self.assertEqual(
            default_ctrl.resolve_step(
                num_tokens=256, has_tp_reduce=True, has_push_comm=False
            ),
            (alt, None, None, False),
        )

        # Explicit policy with side_all_reduce cap, CLC threshold, and green context.
        policy = ShortcutMoEOverlapPolicy(
            side_all_reduce_max_tokens=4,
            green_min_tokens=128,
            clc_min_tokens=1024,
            green_sm_count=104,
        )
        ctrl = ShortcutMoEOverlapController(alt_stream=alt, policy=policy)

        self.assertEqual(
            ctrl.resolve_step(num_tokens=4, has_tp_reduce=True, has_push_comm=True),
            (alt, False, None, False),
        )
        self.assertEqual(
            ctrl.resolve_step(num_tokens=256, has_tp_reduce=False, has_push_comm=False),
            (alt, False, None, True),
        )

        from sglang.srt.models.nemotron_shortcut_overlap import (
            _ACTIVE_CAPTURE_STATE,
            _ActiveCaptureState,
        )

        tok = _ACTIVE_CAPTURE_STATE.set(
            _ActiveCaptureState(is_full_graph=True, num_tokens=4)
        )
        try:
            self.assertEqual(
                ctrl.resolve_step(num_tokens=4, has_tp_reduce=True, has_push_comm=True),
                (alt, False, None, True),
            )
            self.assertEqual(
                ctrl.resolve_step(num_tokens=8, has_tp_reduce=True, has_push_comm=True),
                (alt, False, None, False),
            )
        finally:
            _ACTIVE_CAPTURE_STATE.reset(tok)

        tok = _ACTIVE_CAPTURE_STATE.set(
            _ActiveCaptureState(
                is_full_graph=True,
                num_tokens=256,
                green_stream=green,
                green_sm_count=104,
            )
        )
        try:
            self.assertEqual(
                ctrl.resolve_step(
                    num_tokens=256, has_tp_reduce=True, has_push_comm=True
                ),
                (green, False, 104, False),
            )
        finally:
            _ACTIVE_CAPTURE_STATE.reset(tok)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestShortcutMoEOverlapCuda(CustomTestCase):
    def test_green_stream_and_node_priorities_in_cuda_graph(self):
        from cuda.bindings import driver as cu

        lowest, highest = torch.cuda.Stream.priority_range()
        if lowest == highest:
            self.skipTest("CUDA device has only one stream priority")

        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        sm_count = max(8, (props.multi_processor_count // 2) & ~7)
        green = get_green_side_stream(device, sm_count)
        if green is None:
            self.skipTest("CUDA green contexts unavailable on this driver/GPU")

        policy = ShortcutMoEOverlapPolicy(
            side_all_reduce_max_tokens=None,
            green_min_tokens=128,
            clc_min_tokens=None,
            green_sm_count=sm_count,
        )
        alt = torch.cuda.Stream(device=device)
        ctrl = ShortcutMoEOverlapController(alt_stream=alt, policy=policy)
        default_capture = torch.cuda.Stream(device=device)

        def _node_priorities(graph: torch.cuda.CUDAGraph) -> list[int]:
            raw = cu.CUgraph(int(graph.raw_cuda_graph()))
            count = int(cu.cuGraphGetNodes(raw, 0)[-1])
            nodes = list(cu.cuGraphGetNodes(raw, count)[1])[:count]
            kernel_t = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
            attr = cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_PRIORITY
            return [
                int(cu.cuGraphKernelNodeGetAttribute(n, attr)[1].priority)
                for n in nodes
                if cu.cuGraphNodeGetType(n)[1] == kernel_t
            ]

        x = torch.randn(4096, device="cuda")

        # Small FULL graph: main at highest priority, alt at default (lowest=0).
        with ctrl.cuda_graph_capture_context(
            num_tokens=16, is_full_graph=True, default_stream=default_capture
        ) as cap_s:
            self.assertEqual(cap_s.priority, highest)
            fork_s, _, _, _ = ctrl.resolve_step(
                num_tokens=16, has_tp_reduce=False, has_push_comm=False
            )
            self.assertIs(fork_s, alt)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, stream=cap_s):
                y = x * 2.0
                fork_s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(fork_s):
                    z = x + 1.0
                torch.cuda.current_stream().wait_stream(fork_s)
                out = y + z
            prios = _node_priorities(g)
            self.assertIn(highest, prios)
            self.assertIn(0, prios)
            g.instantiate()
            g.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, x * 2.0 + (x + 1.0))

        # Large FULL graph without FlashInfer sm_count support: keeps default_stream (equal priority).
        with mock.patch(
            "sglang.srt.models.nemotron_shortcut_overlap._flashinfer_cutedsl_supports_sm_count",
            return_value=False,
        ):
            with ctrl.cuda_graph_capture_context(
                num_tokens=256, is_full_graph=True, default_stream=default_capture
            ) as cap_s:
                self.assertIs(cap_s, default_capture)
                fork_s, _, resolved_sms, _ = ctrl.resolve_step(
                    num_tokens=256, has_tp_reduce=False, has_push_comm=False
                )
                self.assertIs(fork_s, alt)
                self.assertIsNone(resolved_sms)

        # Breakable prefill graph (is_full_graph=False) always stays on default_stream.
        with ctrl.cuda_graph_capture_context(
            num_tokens=16, is_full_graph=False, default_stream=default_capture
        ) as cap_s:
            self.assertIs(cap_s, default_capture)

        # Large FULL graph with FlashInfer sm_count support: main at lowest, green side at highest.
        with mock.patch(
            "sglang.srt.models.nemotron_shortcut_overlap._flashinfer_cutedsl_supports_sm_count",
            return_value=True,
        ):
            with ctrl.cuda_graph_capture_context(
                num_tokens=256, is_full_graph=True, default_stream=default_capture
            ) as cap_s:
                self.assertEqual(cap_s.priority, lowest)
                fork_s, _, resolved_sms, _ = ctrl.resolve_step(
                    num_tokens=256, has_tp_reduce=False, has_push_comm=False
                )
                self.assertIs(fork_s, green)
                self.assertEqual(resolved_sms, sm_count)
                g2 = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(g2, stream=cap_s):
                    y2 = x * 3.0
                    fork_s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(fork_s):
                        z2 = x - 1.0
                    torch.cuda.current_stream().wait_stream(fork_s)
                    out2 = y2 + z2
                prios2 = _node_priorities(g2)
                self.assertIn(lowest, prios2)
                self.assertIn(highest, prios2)
                g2.instantiate()
                g2.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(out2, x * 3.0 + (x - 1.0))


if __name__ == "__main__":
    unittest.main()
