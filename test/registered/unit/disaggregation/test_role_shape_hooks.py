"""The hooks of the two-shape role switch outside role_shape.py, without a GPU: the launch checks two shapes lift,
and KV on its way to the pool as a reason not to switch."""

import json
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from sglang.srt import runtime_context as rc
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.disaggregation import role_shape
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TWO_SHAPES = json.dumps(
    {
        "prefill": {"ep_size": 8, "moe_a2a_backend": "mori", "moe_dense_tp_size": 1},
        "decode": {"ep_size": 1, "moe_a2a_backend": "none", "moe_dense_tp_size": None},
    }
)


class TwoShapesLaunch(unittest.TestCase):
    def setUp(self):
        rc.reset_context()
        self.addCleanup(rc.reset_context)
        # Rust-server mode does not serve /pd_role_switch (see test_pd_role_switch.py).
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def launch(self, **more):
        base = dict(
            disaggregation_transfer_backend="mori",
            disaggregation_mode="decode",
            disaggregation_decode_host_receive_threshold=1.0,
            enable_pd_role_switch=True,
        )
        sa = ServerArgs(model_path="dummy", **{**base, **more})
        handle_pd_disaggregation(sa)
        return resolved_view(sa)

    def test_two_shapes_lift_the_moe_checks(self):
        moe = dict(ep_size=8, moe_a2a_backend="mori")
        with envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True):
            with self.assertRaisesRegex(ValueError, "expert parallelism"):
                self.launch(**moe)  # one shape
            with envs.SGLANG_PD_ROLE_SWITCH_SHAPES.override(TWO_SHAPES):
                self.launch(**moe)  # two shapes: the MoE shape changes with the role

    def test_the_other_shape_goes_through_its_backends_launch_check(self):
        """Launched as decode without an all-to-all backend, the engine is a megamoe prefill engine later: what
        megamoe refuses at launch is refused now, not at the first forward after a switch."""
        megamoe = TWO_SHAPES.replace("mori", "megamoe")
        with (
            envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True),
            envs.SGLANG_PD_ROLE_SWITCH_SHAPES.override(megamoe),
            mock.patch(
                "sglang.srt.arg_groups.mega_moe_hook.get_platform",
                return_value=NS(is_cuda=False, is_hip=True),
            ),
        ):
            self.launch()
            with self.assertRaisesRegex(ValueError, "megamoe has no two-batch"):
                self.launch(enable_two_batch_overlap=True)
        with (
            envs.SGLANG_PD_ROLE_SWITCH_DUAL_SHAPE.override(True),
            envs.SGLANG_PD_ROLE_SWITCH_SHAPES.override(TWO_SHAPES),
        ):
            self.launch(enable_two_batch_overlap=True)  # not megamoe: not its check


class LinkerBusy(unittest.TestCase):
    def test_kv_on_its_way_to_the_pool_keeps_the_engine_from_switching(self):
        def scheduler(holder, pending):
            linker = (
                NS(**{holder: NS(_offload_queue=NS(unfinished_tasks=pending))})
                if holder
                else NS(_offload_queue=NS(unfinished_tasks=pending))
            )
            return NS(tree_cache=NS(linker=linker))

        for holder in (None, "cache_linker", "_cache_linker"):
            self.assertTrue(role_shape._linker_busy(scheduler(holder, 2)), holder)
            self.assertFalse(role_shape._linker_busy(scheduler(holder, 0)), holder)
        for s in (
            NS(),
            NS(tree_cache=None),
            NS(tree_cache=NS(linker=None)),
            NS(tree_cache=NS(linker=NS())),
        ):
            self.assertFalse(role_shape._linker_busy(s))


if __name__ == "__main__":
    unittest.main()
