"""Unit tests for Tier A read-only policy sandboxes and fallback invariants."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import unittest
from array import array

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.policy_sandbox import (
    DecodeRetractionSandbox,
    PolicyContractViolation,
    WaitingQueueSandbox,
    make_key_waiting_ranker,
    override_retraction_sandbox,
    radix_reclaim_retraction_order,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import decode_retraction_order
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.mem_cache.evict_policy import (
    EvictionNodeView,
    EvictionPolicyViolation,
    SandboxedEvictionStrategy,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _make_tree_node(
    last_access_time: float = 1.0,
    hit_count: int = 0,
    creation_time: float = 0.0,
    priority: int = 0,
    key_len: int = 4,
) -> TreeNode:
    node = TreeNode(priority=priority)
    node.last_access_time = last_access_time
    node.hit_count = hit_count
    node.creation_time = creation_time
    node.key = RadixKey(array("q", [0] * key_len))
    node.lock_ref = 2
    node._tlru_history_len = 16
    node._tlru_cached_prefix_len = 8
    return node


def _make_req(
    rid: str,
    input_len: int = 16,
    output_len: int = 4,
    matched_prefix: int = 0,
    max_new: int = 32,
    arrival_tokens: int = 0,
    priority: int = 0,
) -> Req:
    req = Req(
        rid,
        "",
        array("q", [0] * input_len),
        SamplingParams(max_new_tokens=max_new),
        priority=priority,
    )
    req.output_ids = [1] * output_len
    req.num_matched_prefix_tokens = matched_prefix
    req.arrival_processed_tokens = arrival_tokens
    return req


class TestSandboxedEvictionStrategy(CustomTestCase):
    def test_view_is_immutable_and_hides_lock_ref(self):
        node = _make_tree_node(last_access_time=5.0, hit_count=3)
        view = EvictionNodeView.from_node(node)
        self.assertNotIn("lock_ref", view.__struct_fields__)
        with self.assertRaises(AttributeError):
            view.hit_count = 99  # type: ignore[misc]

    def test_strict_mode_rejects_nan_bool_and_arity_drift(self):
        nodes = [
            _make_tree_node(last_access_time=1.0, hit_count=0),
            _make_tree_node(last_access_time=2.0, hit_count=2),
        ]
        nan_strategy = SandboxedEvictionStrategy(
            lambda v: float("nan") if v.hit_count == 0 else v.last_access_time,
            strict=True,
        )
        with self.assertRaises(EvictionPolicyViolation):
            nan_strategy.get_priority(nodes[0])

        bool_strategy = SandboxedEvictionStrategy(lambda _v: True, strict=True)  # type: ignore[arg-type]
        with self.assertRaises(EvictionPolicyViolation):
            bool_strategy.get_priority(nodes[0])

        drift_strategy = SandboxedEvictionStrategy(
            lambda v: (
                (v.hit_count, v.last_access_time)
                if v.hit_count > 0
                else v.last_access_time
            ),
            strict=True,
        )
        self.assertEqual(drift_strategy.get_priority(nodes[1]), (0.0, 2.0, 2.0))
        with self.assertRaises(EvictionPolicyViolation):
            drift_strategy.get_priority(nodes[0])

    def test_non_strict_fallback_maintains_comparable_tuple_arity(self):
        nodes = [
            _make_tree_node(last_access_time=9.0, hit_count=3),
            _make_tree_node(last_access_time=2.0, hit_count=0),
            _make_tree_node(last_access_time=5.0, hit_count=4),
        ]
        # Second node triggers a division-by-zero; sorting the full batch must still succeed.
        flaky = SandboxedEvictionStrategy(
            lambda v: (1.0 / v.hit_count, v.last_access_time),
            strict=False,
        )
        with self.assertLogs(
            "sglang.srt.mem_cache.evict_policy", level="WARNING"
        ) as cm:
            ordered = sorted(nodes, key=flaky.get_priority)
        self.assertEqual(flaky.fallback_count, 1)
        self.assertIn("falling back to LRU", cm.output[0])
        self.assertEqual([n.last_access_time for n in ordered], [5.0, 9.0, 2.0])


class TestSchedulerPolicySandboxes(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_waiting_sandbox_wires_into_schedule_planner_and_guards_permutations(self):
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        cache = RadixCache.create_simulated(disable=True)
        planner = SchedulePlanner(
            policy="fcfs",
            tree_cache=cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        reqs = [
            _make_req("r_long", input_len=512, output_len=0, arrival_tokens=0),
            _make_req("r_short", input_len=32, output_len=0, arrival_tokens=0),
        ]
        sandbox = WaitingQueueSandbox(
            make_key_waiting_ranker(lambda v, _now: v.uncached_prefill_tokens),
            strict=True,
        )
        planner.set_waiting_sandbox(sandbox)
        ranked = planner.calc_priority(reqs, processed_tokens=64)
        self.assertEqual([r.rid for r in ranked], ["r_short", "r_long"])

        # Dropping a request from the proposed permutation must fail in strict mode.
        dropping_sandbox = WaitingQueueSandbox(
            lambda views, _now: [views[0].rid], strict=True
        )
        with self.assertRaises(PolicyContractViolation):
            dropping_sandbox.rank(reqs)

        # Under OFF invariant level, invalid proposals log once and preserve FCFS order.
        with (
            envs.SGLANG_INVARIANT_CHECK.override(InvariantCheckLevel.OFF),
            self.assertLogs(
                "sglang.srt.managers.policy_sandbox", level="WARNING"
            ) as cm,
        ):
            fallback_sandbox = WaitingQueueSandbox(
                lambda _views, _now: ["unknown_rid"], strict=None
            )
            preserved = fallback_sandbox.rank(reqs)
        self.assertEqual([r.rid for r in preserved], ["r_long", "r_short"])
        self.assertIn("falling back to FCFS", cm.output[0])

    def test_radix_reclaim_retraction_order_prefers_reclaiming_private_kv(self):
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        # Request 0 holds a 4000-token shared prefix and only 16 private tokens.
        # Request 1 holds 0 shared prefix and 2048 private tokens with similar decode progress.
        shared_req = _make_req(
            "shared", input_len=4008, output_len=8, matched_prefix=4000
        )
        private_hog = _make_req(
            "private_hog", input_len=2040, output_len=8, matched_prefix=0
        )
        reqs = [shared_req, private_hog]

        # Default length order retracts shared_req first because -4008 < -2040.
        default_order = decode_retraction_order(reqs)
        self.assertEqual(default_order[-1], 0)

        # Radix-aware retraction sandbox retracts private_hog (index 1) first instead.
        retract_sandbox = DecodeRetractionSandbox(
            radix_reclaim_retraction_order, strict=True
        )
        with override_retraction_sandbox(retract_sandbox):
            radix_order = decode_retraction_order(reqs)
        self.assertEqual(radix_order, [0, 1])

        # Out-of-range indices raise in strict mode and fall back cleanly when non-strict.
        bad_strict = DecodeRetractionSandbox(lambda _v: [0, 0], strict=True)
        with self.assertRaises(PolicyContractViolation):
            bad_strict.order(reqs)

        bad_soft = DecodeRetractionSandbox(lambda _v: [99, 0], strict=False)
        with self.assertLogs(
            "sglang.srt.managers.policy_sandbox", level="WARNING"
        ) as cm:
            recovered = bad_soft.order(reqs)
        self.assertEqual(recovered, default_order)
        self.assertIn("falling back to length order", cm.output[0])


if __name__ == "__main__":
    unittest.main()
