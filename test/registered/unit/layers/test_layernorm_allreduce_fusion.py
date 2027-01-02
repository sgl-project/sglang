"""When the flashinfer fused all-reduce + residual add + RMSNorm kernel declines a
batch, forward_with_allreduce_fusion still completes the sum, over the group the
kernel reduces over."""

import contextlib
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed import communication_op
from sglang.srt.layers import flashinfer_comm_fusion, layernorm
from sglang.srt.layers.communication import pcie_ar_fusion
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

HIDDEN = 8
PEERS = 4

# (use_attn_tp_group, MoE topology over tp_size=4, group the kernel reduces over)
FUSION_GROUPS = (
    (True, dict(moe_ep_size=1, moe_tp_size=4), "attn_tp"),
    (False, dict(moe_ep_size=1, moe_tp_size=4), "moe_tp"),
    (False, dict(moe_ep_size=4, moe_tp_size=1), "moe_ep"),
    (False, dict(moe_ep_size=2, moe_tp_size=2), "tp"),
)


class Group:
    def __init__(self, name, reduced):
        self.name = name
        self.reduced = reduced

    def all_reduce(self, x):
        self.reduced.append(self.name)
        return x * PEERS


@contextlib.contextmanager
def declined_fused_kernel(reduced, *, moe_ep_size, moe_tp_size):
    """The fused kernel declines every batch; each all-reduce logs its group."""
    getters = {
        "get_attn_tp_group": "attn_tp",
        "get_tp_group": "tp",
        "get_moe_ep_group": "moe_ep",
        "get_moe_tp_group": "moe_tp",
    }
    with contextlib.ExitStack() as stack:
        for getter, name in getters.items():
            stack.enter_context(
                patch.object(
                    communication_op, getter, return_value=Group(name, reduced)
                )
            )
        # The MoE output's group is read from the parallel state directly.
        stack.enter_context(
            patch.object(
                moe_utils,
                "get_parallel",
                return_value=types.SimpleNamespace(
                    moe_ep_size=moe_ep_size,
                    moe_tp_size=moe_tp_size,
                    moe_dp_size=1,
                    tp_group=Group("tp", reduced),
                    moe_ep_group=Group("moe_ep", reduced),
                    moe_tp_group=Group("moe_tp", reduced),
                ),
            )
        )
        stack.enter_context(patch.object(layernorm, "_use_aiter", False))
        stack.enter_context(
            patch.object(
                flashinfer_comm_fusion,
                "flashinfer_allreduce_residual_rmsnorm",
                return_value=(None, None),
            )
        )
        stack.enter_context(
            get_parallel().override(
                tp_size=PEERS,
                attn_tp_size=PEERS,
                attn_dp_size=1,
                attn_cp_size=1,
                moe_ep_size=moe_ep_size,
                moe_tp_size=moe_tp_size,
                moe_dp_size=1,
            )
        )
        yield


class FoldingNorm:
    """Folds x into the residual in place, as the CUDA RMSNorm kernel does."""

    variance_epsilon = 1e-6

    def forward(self, x, residual, post_residual_addition=None):
        if post_residual_addition is not None:
            residual = residual + post_residual_addition
        residual += x
        return residual * 2, residual


def rmsnorm():
    norm = RMSNorm(HIDDEN, force_native=True)
    norm.weight.data.copy_(torch.randn(HIDDEN))
    return norm


class TestDeclinedFusedAllReduceNorm(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_gemma_honors_non_attention_group_when_attention_tp_is_one(self):
        """CP decode owes the MoE/TP sum even when prefill attention TP is one."""
        reduced = []
        with (
            declined_fused_kernel(reduced, moe_ep_size=1, moe_tp_size=PEERS),
            get_parallel().override(attn_tp_size=1, attn_cp_size=PEERS),
        ):
            norm = GemmaRMSNorm(HIDDEN)
            # Exercise the real norm math on CPU even on a CUDA test host.
            norm._forward_method = norm.forward_native
            norm.weight.data.copy_(torch.randn(HIDDEN))
            norm.refresh_gemma_weight()
            x, residual = torch.randn(3, HIDDEN), torch.randn(3, HIDDEN)
            expected = norm.forward_native(x * PEERS, residual.clone())
            out, residual_out = norm.forward_with_allreduce_fusion(
                x, residual, use_attn_tp_group=False
            )
            self.assertEqual(reduced, ["moe_tp"])
            torch.testing.assert_close(out, expected[0])
            torch.testing.assert_close(residual_out, expected[1])

    def test_declined_kernel_adds_post_residual_addition_once(self):
        for use_attn_tp_group, topology, _ in FUSION_GROUPS:
            with (
                self.subTest(use_attn_tp_group=use_attn_tp_group, **topology),
                declined_fused_kernel([], **topology),
            ):
                norm = rmsnorm()
                x, residual, addition = (torch.randn(3, HIDDEN) for _ in range(3))
                expected = norm.forward_native(x * PEERS, residual + addition)

                out, residual_out = norm.forward_with_allreduce_fusion(
                    x, residual, addition, use_attn_tp_group=use_attn_tp_group
                )

                torch.testing.assert_close(out, expected[0])
                torch.testing.assert_close(residual_out, expected[1])

    def test_declined_kernel_leaves_the_input_residual_unchanged(self):
        with declined_fused_kernel([], moe_ep_size=1, moe_tp_size=4):
            x, residual = torch.randn(3, HIDDEN), torch.randn(3, HIDDEN)
            residual_before = residual.clone()

            _, residual_out = layernorm._forward_with_allreduce_fusion(
                FoldingNorm(), x, residual, None, torch.ones(HIDDEN)
            )

            torch.testing.assert_close(residual, residual_before)
            torch.testing.assert_close(residual_out, residual_before + x * PEERS)

    def test_declined_kernel_runs_rmsnorm_forward_hooks(self):
        reduced = []
        hook_calls = []
        with declined_fused_kernel(reduced, moe_ep_size=1, moe_tp_size=4):
            norm = rmsnorm()

            def stamp_hook(_mod, _inp, output):
                hook_calls.append(1)
                out_tensor, res_tensor = output
                out_patched = out_tensor.clone()
                out_patched[0, 0] = 113.0
                return out_patched, res_tensor

            norm.register_forward_hook(stamp_hook)
            self.assertFalse(pcie_ar_fusion._is_standard_rmsnorm_module(norm))

            x, residual = torch.randn(3, HIDDEN), torch.randn(3, HIDDEN)
            expected = norm.forward_native(x * PEERS, residual.clone())
            out, residual_out = norm.forward_with_allreduce_fusion(
                x, residual, use_attn_tp_group=True
            )

            self.assertEqual(reduced, ["attn_tp"])
            self.assertEqual(len(hook_calls), 1)
            self.assertEqual(float(out[0, 0].item()), 113.0)
            torch.testing.assert_close(out[1:], expected[0][1:])
            torch.testing.assert_close(residual_out, expected[1])


class TestPciePushArFusionRouting(CustomTestCase):
    def test_detect_pcie_topology_and_thresholds(self):
        # 8-GPU dual-switch 4+4 server: [0..3] under switch 0, [4..7] under switch 1.
        def fake_switch(devs):
            s = set(devs)
            return s.issubset({0, 1, 2, 3}) or s.issubset({4, 5, 6, 7})

        with patch.object(
            pcie_ar_fusion, "_all_under_pcie_switch", side_effect=fake_switch
        ):
            self.assertEqual(pcie_ar_fusion.detect_pcie_topology([0, 1]), (2, True))
            self.assertEqual(pcie_ar_fusion.detect_pcie_topology([0, 4]), (2, False))
            self.assertEqual(
                pcie_ar_fusion.detect_pcie_topology([0, 1, 2, 3]), (4, True)
            )
            self.assertEqual(
                pcie_ar_fusion.detect_pcie_topology([0, 1, 4, 5]), (2, False)
            )
            self.assertEqual(
                pcie_ar_fusion.detect_pcie_topology([0, 1, 2, 3, 4, 5, 6, 7]),
                (4, False),
            )

        self.assertEqual(pcie_ar_fusion.default_max_fused_bytes(2, 2, True), 512 * 1024)
        self.assertEqual(pcie_ar_fusion.default_max_fused_bytes(4, 4, True), 256 * 1024)
        self.assertEqual(
            pcie_ar_fusion.default_max_fused_bytes(4, 2, False), 512 * 1024
        )
        self.assertEqual(
            pcie_ar_fusion.default_max_fused_bytes(8, 4, False), 1024 * 1024
        )

    def test_workspace_selects_oneshot_then_island(self):
        ws = pcie_ar_fusion.PciePushArWorkspace(
            rank=0,
            world_size=8,
            island_size=4,
            switch_fabric=False,
            slab_ptrs=[0] * 8,
            own_ptr=0,
            phase_bytes=9 * 256 * 1024,
            oneshot_slot_bytes=64 * 1024,
            island_slot_bytes=256 * 1024,
            oneshot_max_bytes=4 * 1024,
            max_fused_bytes=1024 * 1024,
            device=torch.device("cpu"),
        )
        # Single-row M=1 at H=2048 (4 KiB) takes 1-hop 1-shot push; >= 8 KiB takes 4+4 island routing.
        self.assertEqual(ws.select_mode(4096), (8, 64 * 1024))
        self.assertEqual(ws.select_mode(8 * 1024), (4, 256 * 1024))
        self.assertEqual(ws.select_mode(32 * 1024), (4, 256 * 1024))
        self.assertEqual(ws.select_mode(256 * 1024), (4, 256 * 1024))

    def test_applies_predicate_and_norm_guards(self):
        ws = pcie_ar_fusion.PciePushArWorkspace(
            rank=0,
            world_size=4,
            island_size=4,
            switch_fabric=True,
            slab_ptrs=[0] * 4,
            own_ptr=0,
            phase_bytes=4 * 1024 * 1024,
            oneshot_slot_bytes=1024 * 1024,
            island_slot_bytes=1024 * 1024,
            oneshot_max_bytes=256 * 1024,
            max_fused_bytes=256 * 1024,
            device=torch.device("cpu"),
        )
        x_ok = torch.zeros(32, 2048, dtype=torch.bfloat16)  # 128 KiB <= 256 KiB
        x_big = torch.zeros(128, 2048, dtype=torch.bfloat16)  # 512 KiB > 256 KiB
        with (
            patch.object(pcie_ar_fusion, "_is_cuda", True),
            patch.object(pcie_ar_fusion, "is_dp_attention_enabled", return_value=False),
            patch.object(
                pcie_ar_fusion, "_workspace_store", return_value={"attn_tp": ws}
            ),
            patch.object(
                pcie_ar_fusion.ar_fusion, "fused_push_plane_allowed", return_value=True
            ),
        ):
            self.assertTrue(
                pcie_ar_fusion.pcie_push_ar_fusion_applies(x_ok, use_attn_tp_group=True)
            )
            self.assertFalse(
                pcie_ar_fusion.pcie_push_ar_fusion_applies(
                    x_big, use_attn_tp_group=True
                )
            )
            self.assertFalse(
                pcie_ar_fusion.pcie_push_ar_fusion_applies(
                    x_ok, use_attn_tp_group=False
                )
            )

        norm = RMSNorm(256)
        self.assertTrue(pcie_ar_fusion._is_standard_rmsnorm_module(norm))
        self.assertFalse(
            pcie_ar_fusion._is_standard_rmsnorm_module(RMSNorm(256, force_native=True))
        )
        hook_handle = norm.register_forward_hook(lambda *_a: None)
        self.assertFalse(pcie_ar_fusion._is_standard_rmsnorm_module(norm))
        hook_handle.remove()
        self.assertTrue(pcie_ar_fusion._is_standard_rmsnorm_module(norm))
        norm.fp32_residual = True
        self.assertFalse(pcie_ar_fusion._is_standard_rmsnorm_module(norm))


if __name__ == "__main__":
    unittest.main()
