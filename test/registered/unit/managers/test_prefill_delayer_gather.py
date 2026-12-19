import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.prefill_delayer import PrefillDelayer
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=17, suite="base-a-test-cpu")

TOPOLOGIES = {
    "tp": dict(tp_size=4),
    "attn_cp": dict(tp_size=4, attn_cp_size=2),
    "dp_attention": dict(tp_size=4, attn_dp_size=2),
    "dp_attention_attn_cp": dict(tp_size=8, attn_dp_size=2, attn_cp_size=2),
}


def _all_gather_over_tp(output, local, group=None):
    """All-gather over the TP group, as ``all_gather_into_tensor`` checks it."""
    world_size = get_parallel().tp_size
    if output.numel() != world_size * local.numel():
        raise RuntimeError(
            f"output holds {output.numel()} elements, not {world_size} x "
            f"{local.numel()}"
        )
    rows = output.view(world_size, -1)
    for rank in range(world_size):
        rows[rank] = local + 100 * rank


class TestPrefillDelayerGather(CustomTestCase):
    def test_standalone_hold_requires_matching_cp_peers(self):
        from sglang.srt.managers import prefill_delayer

        disagg = SimpleNamespace(
            disaggregation_mode="prefill",
            optimistic_prefill_attempts=0,
            disaggregation_decode_allocation_policy="early",
        )
        with (
            published_topology(tp_size=4, attn_cp_size=4),
            patch.object(prefill_delayer, "get_disagg", return_value=disagg),
            get_parallel().override(
                tp_group=SimpleNamespace(cpu_group=None, device_group=None)
            ),
        ):
            schedule = prefill_delayer.get_schedule()
            with schedule.override(prefill_delayer_mode="coalesce"):
                delayer = PrefillDelayer(
                    max_delay_passes=4,
                    token_usage_low_watermark=None,
                    chunk_tokens=16384,
                    allow_standalone_prefill=True,
                )

            def gather(output, local, group):
                output.view(4, -1).copy_(local.expand(4, -1))
                if disagree:
                    output[-1] = 1

            for disagree in (False, True):
                with (
                    self.subTest(disagree=disagree),
                    patch.object(
                        prefill_delayer, "all_gather_single", side_effect=gather
                    ),
                ):
                    result = delayer.negotiate_coalesce(
                        local_prefillable=True,
                        running_batch=0,
                        pending_tokens=128,
                        waiting_queue_len=1,
                        partial=False,
                        token_usage=0.1,
                    )
                    self.assertEqual(result.output_allow, disagree)

    def test_gather_returns_the_first_rank_of_each_dp_group(self):
        for name, topology in TOPOLOGIES.items():
            with (
                self.subTest(name),
                published_topology(**topology),
                patch(
                    "sglang.srt.managers.prefill_delayer.all_gather_single",
                    side_effect=_all_gather_over_tp,
                ),
                get_parallel().override(
                    tp_group=SimpleNamespace(cpu_group=None, device_group=None)
                ),
            ):
                delayer = PrefillDelayer(
                    max_delay_passes=4, token_usage_low_watermark=None
                )
                info = delayer._gather_info(
                    local_prefillable=True,
                    local_token_watermark_force_allow=False,
                    running_batch=3,
                    max_prefill_bs=4,
                    waiting_queue_len=5,
                    queue_timeout_expired=True,
                )
                parallel = get_parallel()
                dp_groups = parallel.num_dp_ranks if parallel.attn_dp_enabled else 1
                ranks_per_dp_group = parallel.tp_size // dp_groups
                local = torch.tensor([1, 0, 3, 4, 5, 1])
                expected = torch.stack(
                    [local + 100 * g * ranks_per_dp_group for g in range(dp_groups)]
                )
                self.assertTrue(torch.equal(info, expected), f"{info} != {expected}")


if __name__ == "__main__":
    unittest.main()
