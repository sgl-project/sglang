import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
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
    def _negotiate(
        self,
        *,
        rank=0,
        partial=False,
        kv_high=False,
        non_overlap=False,
        pp_size=1,
        **cfg,
    ):
        tp_group = SimpleNamespace(
            cpu_group=object(), device_group=object(), device="cpu"
        )

        def gather(output, local, group):
            self.assertIs(group, tp_group.cpu_group)
            self.assertEqual(local.device.type, "cpu")
            rows = output.view(get_parallel().tp_size, local.numel())
            rows.copy_(local)
            if partial or kv_high:
                # In the two-rank scenarios only rank 1 signals a release.
                if pp_size > 1:
                    # The nonleader has no work of its own but can veto a hold.
                    rows[1, :4] = 0
                rows[1 - rank, 4:6] = (
                    torch.tensor([partial, kv_high]) if rank == 0 else 0
                )

        with (
            published_topology(
                ranks=dict(world_rank=rank),
                pp_size=pp_size,
                disaggregation_mode="prefill",
                enable_prefill_delayer=True,
                prefill_delayer_mode="coalesce",
                disable_overlap_schedule=non_overlap,
                **cfg,
            ),
            get_parallel().override(tp_group=tp_group),
            envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.override(
                non_overlap
            ),
            patch("sglang.srt.managers.prefill_delayer.all_gather_single", gather),
        ):
            delayer = PrefillDelayer(
                max_delay_passes=4, token_usage_low_watermark=None, chunk_tokens=1024
            )
            result = delayer.negotiate_coalesce(
                local_prefillable=True,
                running_batch=0,
                pending_tokens=100,
                waiting_queue_len=1,
                partial=rank == 1 and partial,
                token_usage=0.9 if rank == 1 and kv_high else 0.0,
            )
            return result.output_allow, result.output_reason

    def test_non_overlap_prefill_uses_cpu_gather(self):
        """Even with overlap NCCL enabled, a non-overlap worker can hold on CPU."""
        self.assertEqual(
            self._negotiate(tp_size=2, non_overlap=True), (False, "fill_wait")
        )

    def test_legacy_still_requires_overlap(self):
        """Non-overlap workers must opt into coalescing to use the delayer."""
        with (
            published_topology(
                disable_overlap_schedule=True, prefill_delayer_mode="legacy"
            ),
            get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
            self.assertRaisesRegex(AssertionError, "legacy mode"),
        ):
            PrefillDelayer(max_delay_passes=4, token_usage_low_watermark=None)

    def test_disagg_prefill_holds_across_topologies(self):
        """A prefill-only group can wait for a burst without any running decode."""
        for name, topology in TOPOLOGIES.items():
            with self.subTest(name):
                self.assertEqual(self._negotiate(**topology), (False, "fill_wait"))

    def test_disagg_prefill_dp_release(self):
        """Both ranks must release when only one has a continuation or high KV."""
        for reason in ("partial", "kv_high"):
            for rank in (0, 1):
                with self.subTest(reason=reason, rank=rank):
                    decision = self._negotiate(
                        tp_size=2,
                        attn_dp_size=2,
                        rank=rank,
                        partial=reason == "partial",
                        kv_high=reason == "kv_high",
                    )
                    self.assertEqual(decision, (True, reason))

    def test_pp_pressure_on_a_nonleader_ends_the_slot(self):
        """One TP lane at the KV watermark must release the entire first stage."""
        for rank in (0, 1):
            allowed, _ = self._negotiate(
                tp_size=2, pp_size=3, non_overlap=True, rank=rank, kv_high=True
            )
            self.assertTrue(allowed)

    def test_bootstrap_policies_skip_coalescing(self):
        """Optimistic prefill and deferred allocation must not wait for a burst."""
        for attempts, policy in (
            (1, "early"),
            (0, "prefill_start"),
            (0, "prefill_complete"),
        ):
            with self.subTest(policy=policy):
                decision = self._negotiate(
                    optimistic_prefill_attempts=attempts,
                    disaggregation_decode_allocation_policy=policy,
                )
                self.assertEqual(decision, (True, "no_decode"))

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
