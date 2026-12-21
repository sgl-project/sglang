"""Unit tests for the orchestrator-facing Elastic EP capabilities and scale-mapping contract."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.elastic_ep.capabilities import (
    ACTIVE_MASK_SOURCE_INFERRED_SCALE,
    ACTIVE_MASK_SOURCE_OBSERVED_DP,
    ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL,
    ACTIVE_MASK_SOURCE_STALE,
    ACTIVE_MASK_SOURCE_UNINITIALIZED,
    CAPABILITIES_SCHEMA_VERSION,
    build_elastic_ep_capabilities,
    classify_ep_slots,
    compute_config_fingerprint,
    evaluate_grow_blockers,
    evaluate_shrink_blockers,
    logical_dp_to_physical_ep,
    physical_ep_to_logical_dp,
    validate_scale_target,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestElasticEPScaleMappingAndSlots(CustomTestCase):
    def test_logical_dp_physical_ep_conversion(self):
        self.assertEqual(logical_dp_to_physical_ep(4, 1), 4)
        self.assertEqual(logical_dp_to_physical_ep(3, 2), 6)
        self.assertEqual(physical_ep_to_logical_dp(6, 2), 3)
        self.assertEqual(physical_ep_to_logical_dp(8, 4), 2)

        for bad_dp, bad_w in ((0, 1), (-2, 1), (2, 0), (2, -1)):
            with self.assertRaises(ValueError):
                logical_dp_to_physical_ep(bad_dp, bad_w)

        for bad_ep, bad_w in ((0, 1), (-4, 2), (5, 2), (4, 0)):
            with self.assertRaises(ValueError):
                physical_ep_to_logical_dp(bad_ep, bad_w)

    def test_validate_scale_target_boundaries_and_directions(self):
        # Valid grow, shrink, and noop.
        self.assertEqual(
            validate_scale_target(
                target_ep_size=8,
                effective_ep_size=4,
                max_ep_size=8,
                replica_width=2,
                supported_scale_directions=("grow", "shrink"),
            ),
            (True, None),
        )
        self.assertEqual(
            validate_scale_target(
                target_ep_size=2,
                effective_ep_size=4,
                max_ep_size=8,
                replica_width=2,
                supported_scale_directions=("grow", "shrink"),
            ),
            (True, None),
        )
        self.assertEqual(
            validate_scale_target(
                target_ep_size=4,
                effective_ep_size=4,
                max_ep_size=8,
                replica_width=2,
                supported_scale_directions=(),
            ),
            (True, None),
        )

        # Rejects misaligned granularity, > max_ep_size, < min_ep_size, non-positive, and unsupported shrink.
        ok, msg = validate_scale_target(
            target_ep_size=5,
            effective_ep_size=4,
            max_ep_size=8,
            replica_width=2,
            supported_scale_directions=("grow", "shrink"),
        )
        self.assertFalse(ok)
        self.assertIn("target_granularity", msg)

        ok, msg = validate_scale_target(
            target_ep_size=10,
            effective_ep_size=4,
            max_ep_size=8,
            replica_width=2,
            supported_scale_directions=("grow", "shrink"),
        )
        self.assertFalse(ok)
        self.assertIn("exceeds max_ep_size", msg)

        ok, msg = validate_scale_target(
            target_ep_size=2,
            effective_ep_size=4,
            max_ep_size=8,
            replica_width=2,
            supported_scale_directions=("grow", "shrink"),
            min_ep_size=4,
        )
        self.assertFalse(ok)
        self.assertIn("below min_ep_size", msg)

        ok, msg = validate_scale_target(
            target_ep_size=2,
            effective_ep_size=4,
            max_ep_size=8,
            replica_width=2,
            supported_scale_directions=("grow",),
        )
        self.assertFalse(ok)
        self.assertIn("shrink", msg)

        for kw in (
            dict(target_ep_size=0, effective_ep_size=4, max_ep_size=8),
            dict(target_ep_size=4, effective_ep_size=0, max_ep_size=8),
            dict(target_ep_size=4, effective_ep_size=4, max_ep_size=0),
        ):
            ok, _ = validate_scale_target(
                replica_width=1,
                supported_scale_directions=("grow", "shrink"),
                **kw,
            )
            self.assertFalse(ok)

    def test_classify_ep_slots_matches_launch_cohort_admission_boundary(self):
        # Uninitialized health (active_mask=None): NEVER falsely reports unverified
        # slots as healthy in active_ranks; places them in unknown_ranks instead.
        uninit_initial = classify_ep_slots(
            effective_ep_size=4, initial_ep_size=4, max_ep_size=8
        )
        self.assertEqual(uninit_initial.active_ranks, ())
        self.assertEqual(uninit_initial.unknown_ranks, (0, 1, 2, 3))
        self.assertEqual(uninit_initial.recoverable_inactive_ranks, ())
        self.assertEqual(uninit_initial.appendable_ranks, (4, 5, 6, 7))
        self.assertFalse(uninit_initial.mask_valid)
        self.assertEqual(
            uninit_initial.status_source, ACTIVE_MASK_SOURCE_UNINITIALIZED
        )

        # Initial launch with observed health mask: 4 active, 0 recoverable, 4 appendable.
        initial = classify_ep_slots(
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 1, 1, 1, 0, 0, 0, 0],
        )
        self.assertEqual(initial.active_ranks, (0, 1, 2, 3))
        self.assertEqual(initial.unknown_ranks, ())
        self.assertEqual(initial.recoverable_inactive_ranks, ())
        self.assertEqual(initial.appendable_ranks, (4, 5, 6, 7))
        self.assertTrue(initial.mask_valid)
        self.assertEqual(initial.status_source, ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL)

        # Shrink below launch width (4 -> 2) with observed health: slots 2, 3 (< initial)
        # require recover; 4..7 appendable.
        shrunk_below_launch = classify_ep_slots(
            effective_ep_size=2,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 1, 0, 0, 0, 0, 0, 0],
        )
        self.assertEqual(shrunk_below_launch.active_ranks, (0, 1))
        self.assertEqual(shrunk_below_launch.unknown_ranks, ())
        self.assertEqual(shrunk_below_launch.recoverable_inactive_ranks, (2, 3))
        self.assertEqual(shrunk_below_launch.appendable_ranks, (4, 5, 6, 7))
        self.assertTrue(shrunk_below_launch.mask_valid)

        # Shrink below launch width with uninitialized mask: 0, 1 unknown; 2, 3 still known retired/recoverable.
        shrunk_uninit = classify_ep_slots(
            effective_ep_size=2, initial_ep_size=4, max_ep_size=8
        )
        self.assertEqual(shrunk_uninit.active_ranks, ())
        self.assertEqual(shrunk_uninit.unknown_ranks, (0, 1))
        self.assertEqual(shrunk_uninit.recoverable_inactive_ranks, (2, 3))
        self.assertEqual(shrunk_uninit.appendable_ranks, (4, 5, 6, 7))
        self.assertFalse(shrunk_uninit.mask_valid)

        # Grow 4 -> 6 then shrink 6 -> 4 with observed health: slots 4, 5 (>= initial) are appendable.
        after_append_shrink = classify_ep_slots(
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 1, 1, 1, 0, 0, 0, 0],
        )
        self.assertEqual(after_append_shrink.active_ranks, (0, 1, 2, 3))
        self.assertEqual(after_append_shrink.unknown_ranks, ())
        self.assertEqual(after_append_shrink.recoverable_inactive_ranks, ())
        self.assertEqual(after_append_shrink.appendable_ranks, (4, 5, 6, 7))

        # Sparse mid-cohort fault inside effective_ep_size=6 (both below and above launch width).
        faulted = classify_ep_slots(
            effective_ep_size=6,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 1, 0, 1, 1, 0, 0, 0],
        )
        self.assertEqual(faulted.active_ranks, (0, 1, 3, 4))
        self.assertEqual(faulted.unknown_ranks, ())
        self.assertEqual(faulted.recoverable_inactive_ranks, (2, 5))
        self.assertEqual(faulted.appendable_ranks, (6, 7))
        self.assertTrue(faulted.mask_valid)

        # Inferred post-scale mask: known fault bits stay recoverable, inferred-active
        # slots are reported as unknown (mask_valid=False) until confirmed by heartbeat.
        inferred = classify_ep_slots(
            effective_ep_size=6,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 0, 1, 1, 1, 1, 0, 0],
            status_source=ACTIVE_MASK_SOURCE_INFERRED_SCALE,
        )
        self.assertEqual(inferred.active_ranks, ())
        self.assertEqual(inferred.unknown_ranks, (0, 2, 3, 4, 5))
        self.assertEqual(inferred.recoverable_inactive_ranks, (1,))
        self.assertEqual(inferred.appendable_ranks, (6, 7))
        self.assertFalse(inferred.mask_valid)
        self.assertEqual(inferred.status_source, ACTIVE_MASK_SOURCE_INFERRED_SCALE)

        # Stale mask (e.g. after failed scale): all committed slots are unknown, never active.
        stale = classify_ep_slots(
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 0, 1, 1, 0, 0, 0, 0],
            status_source=ACTIVE_MASK_SOURCE_STALE,
        )
        self.assertEqual(stale.active_ranks, ())
        self.assertEqual(stale.unknown_ranks, (0, 1, 2, 3))
        self.assertEqual(stale.recoverable_inactive_ranks, ())
        self.assertEqual(stale.appendable_ranks, (4, 5, 6, 7))
        self.assertFalse(stale.mask_valid)
        self.assertEqual(stale.status_source, ACTIVE_MASK_SOURCE_STALE)

        # Disjoint full-partition invariant holds across every status source.
        for sc in (
            uninit_initial,
            initial,
            shrunk_below_launch,
            shrunk_uninit,
            faulted,
            inferred,
            stale,
        ):
            parts = (
                list(sc.active_ranks)
                + list(sc.unknown_ranks)
                + list(sc.recoverable_inactive_ranks)
                + list(sc.appendable_ranks)
            )
            self.assertEqual(sorted(parts), list(range(8)))

        # Wider active_mask (e.g. during warming_up or after fail_scale()) is clamped to
        # effective_ep_size so uncommitted ranks >= effective_ep_size never appear active.
        clamped = classify_ep_slots(
            effective_ep_size=2,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 1, 1, 1, 0, 0, 0, 0],
        )
        self.assertEqual(clamped.active_ranks, (0, 1))
        self.assertEqual(clamped.unknown_ranks, ())
        self.assertEqual(clamped.recoverable_inactive_ranks, (2, 3))
        self.assertEqual(clamped.appendable_ranks, (4, 5, 6, 7))

        clamped_with_fault = classify_ep_slots(
            effective_ep_size=2,
            initial_ep_size=4,
            max_ep_size=8,
            active_mask=[1, 0, 1, 1, 0, 0, 0, 0],
        )
        self.assertEqual(clamped_with_fault.active_ranks, (0,))
        self.assertEqual(clamped_with_fault.unknown_ranks, ())
        self.assertEqual(clamped_with_fault.recoverable_inactive_ranks, (1, 2, 3))
        self.assertEqual(clamped_with_fault.appendable_ranks, (4, 5, 6, 7))

        # Invalid bounds and invalid status_source / mask_valid combinations rejected.
        with self.assertRaises(ValueError):
            classify_ep_slots(effective_ep_size=10, initial_ep_size=4, max_ep_size=8)
        with self.assertRaises(ValueError):
            classify_ep_slots(effective_ep_size=4, initial_ep_size=10, max_ep_size=8)
        with self.assertRaises(ValueError):
            classify_ep_slots(
                effective_ep_size=4,
                initial_ep_size=4,
                max_ep_size=8,
                active_mask=[1, 1],
            )
        with self.assertRaises(ValueError):
            classify_ep_slots(
                effective_ep_size=4,
                initial_ep_size=4,
                max_ep_size=8,
                active_mask=None,
                mask_valid=True,
            )
        with self.assertRaises(ValueError):
            classify_ep_slots(
                effective_ep_size=4,
                initial_ep_size=4,
                max_ep_size=8,
                active_mask=None,
                status_source=ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL,
            )
        with self.assertRaises(ValueError):
            classify_ep_slots(
                effective_ep_size=4,
                initial_ep_size=4,
                max_ep_size=8,
                active_mask=[1, 1, 1, 1, 0, 0, 0, 0],
                status_source=ACTIVE_MASK_SOURCE_STALE,
                mask_valid=True,
            )
        with self.assertRaises(ValueError):
            classify_ep_slots(
                effective_ep_size=4,
                initial_ep_size=4,
                max_ep_size=8,
                status_source="bogus_source",
            )


class TestElasticEPCapabilitiesContract(CustomTestCase):
    def test_scalable_nixl_tp1_reports_full_grow_and_shrink_capabilities(self):
        caps = build_elastic_ep_capabilities(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            effective_ep_size=2,
            initial_ep_size=4,
            max_ep_size=8,
            attn_tp_size=1,
            attn_cp_size=1,
            retiree_lifecycle="external",
            reuse_cuda_graph=True,
            active_mask=[1, 1, 0, 0, 0, 0, 0, 0],
            status_source=ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL,
            status_version=3,
            status_updated_at=1700000000.0,
            mooncake_deactivate_ranks_available=True,
        )
        payload = caps.to_dict()
        # Must be strictly JSON-serializable.
        decoded = json.loads(json.dumps(payload))
        self.assertEqual(decoded["schema_version"], CAPABILITIES_SCHEMA_VERSION)
        self.assertEqual(decoded["replica_width"], 1)
        self.assertEqual(decoded["target_granularity"], 1)
        self.assertEqual(decoded["logical_dp_size"], 2)
        self.assertEqual(decoded["max_logical_dp_size"], 8)
        self.assertEqual(decoded["min_ep_size"], 1)
        self.assertEqual(decoded["supported_scale_directions"], ["grow", "shrink"])
        self.assertEqual(decoded["grow_blockers"], [])
        self.assertEqual(decoded["shrink_blockers"], [])
        self.assertEqual(decoded["active_ranks"], [0, 1])
        self.assertEqual(decoded["unknown_ranks"], [])
        self.assertEqual(decoded["recoverable_inactive_ranks"], [2, 3])
        self.assertEqual(decoded["appendable_ranks"], [4, 5, 6, 7])
        self.assertTrue(decoded["mask_valid"])
        self.assertEqual(decoded["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL)
        self.assertEqual(decoded["status_version"], 3)
        self.assertEqual(decoded["status_updated_at"], 1700000000.0)
        self.assertTrue(decoded["capabilities"]["suffix_retirement"])
        self.assertTrue(decoded["capabilities"]["survivor_reconfiguration"])
        self.assertTrue(decoded["capabilities"]["fixed_slot_restoration"])
        self.assertTrue(decoded["capabilities"]["external_retiree_lifecycle"])
        self.assertTrue(decoded["capabilities"]["cuda_graph_reuse"])
        # Explicitly unsupported capabilities remain False.
        self.assertFalse(decoded["capabilities"]["selected_retirement"])
        self.assertFalse(decoded["capabilities"]["identity_remapping"])
        self.assertFalse(decoded["capabilities"]["growth_with_inactive_slots"])
        self.assertFalse(decoded["capabilities"]["shrink_across_inactive_suffix"])
        self.assertFalse(decoded["capabilities"]["surge_replacement"])

    def test_scalable_mooncake_ep_disables_shrink_and_fixed_slot_restoration(self):
        caps = build_elastic_ep_capabilities(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="mooncake",
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            mooncake_deactivate_ranks_available=True,
        )
        self.assertEqual(caps.supported_scale_directions, ("grow",))
        self.assertFalse(caps.suffix_retirement)
        self.assertFalse(caps.fixed_slot_restoration)
        self.assertTrue(
            any("does not support scale-down" in b for b in caps.shrink_blockers)
        )

    def test_non_mooncake_elastic_ep_backend_blocks_grow_and_shrink(self):
        caps = build_elastic_ep_capabilities(
            elastic_ep_backend="nccl",
            moe_a2a_backend="nixl",
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
        )
        self.assertEqual(caps.supported_scale_directions, ())
        self.assertFalse(caps.fixed_slot_restoration)
        self.assertTrue(
            any("--elastic-ep-backend mooncake" in b for b in caps.grow_blockers)
        )
        self.assertTrue(
            any("--elastic-ep-backend mooncake" in b for b in caps.shrink_blockers)
        )

    def test_fixed_slot_restoration_checks_all_parallel_hook_recover_prerequisites(
        self,
    ):
        """fixed_slot_restoration is False if any parallel_hook recover prerequisite is unmet."""
        base = dict(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            pp_size=1,
            tokenizer_worker_num=1,
            load_balance_method="round_robin",
            scalable=True,
        )
        self.assertTrue(build_elastic_ep_capabilities(**base).fixed_slot_restoration)
        for override in (
            {"elastic_ep_backend": "nccl"},
            {"pp_size": 2},
            {"tokenizer_worker_num": 2},
            {"load_balance_method": "shortest_queue"},
            {"scalable": False, "max_ep_size": 4},
            {"moe_a2a_backend": "mooncake", "mooncake_ep_elastic_enabled": True},
        ):
            with self.subTest(override=override):
                cfg = dict(base)
                cfg.update(override)
                self.assertFalse(
                    build_elastic_ep_capabilities(**cfg).fixed_slot_restoration
                )

    def test_attn_tp_gt_1_reports_replica_width_and_blocks_shrink(self):
        caps = build_elastic_ep_capabilities(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            attn_tp_size=2,
            attn_cp_size=1,
        )
        self.assertEqual(caps.replica_width, 2)
        self.assertEqual(caps.target_granularity, 2)
        self.assertEqual(caps.logical_dp_size, 2)
        self.assertEqual(caps.max_logical_dp_size, 4)
        self.assertEqual(caps.supported_scale_directions, ("grow",))
        self.assertEqual(caps.min_ep_size, 4)
        self.assertTrue(any("attn_tp_size == 1" in b for b in caps.shrink_blockers))

    def test_fault_tolerance_only_deployment_blocks_both_grow_and_shrink(self):
        caps = build_elastic_ep_capabilities(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=4,
            scalable=False,
        )
        self.assertEqual(caps.supported_scale_directions, ())
        self.assertFalse(caps.fixed_slot_restoration)
        self.assertTrue(caps.grow_blockers)
        self.assertTrue(caps.shrink_blockers)
        self.assertEqual(caps.slots.appendable_ranks, ())

    def test_evaluate_grow_and_shrink_blockers_cover_every_runtime_guard(self):
        grow_base = dict(
            elastic_ep_backend="mooncake",
            pp_size=1,
            scalable=True,
            tokenizer_worker_num=1,
            load_balance_method="round_robin",
        )
        self.assertEqual(evaluate_grow_blockers(**grow_base), ())
        for override, expected_substr in (
            ({"elastic_ep_backend": None}, "--elastic-ep-backend mooncake"),
            ({"elastic_ep_backend": "nccl"}, "--elastic-ep-backend mooncake"),
            ({"pp_size": 2}, "--pp-size 1"),
            ({"scalable": False}, "--max-ep-size"),
            ({"tokenizer_worker_num": 2}, "--tokenizer-worker-num 1"),
            ({"load_balance_method": "shortest_queue"}, "round_robin"),
        ):
            with self.subTest(kind="grow", override=override):
                cfg = dict(grow_base)
                cfg.update(override)
                blockers = evaluate_grow_blockers(**cfg)
                self.assertTrue(any(expected_substr in b for b in blockers))

        shrink_base = dict(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            pp_size=1,
            disaggregation_mode="null",
            tokenizer_worker_num=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
            attn_tp_size=1,
            scalable=True,
            mooncake_ep_elastic_enabled=False,
            mooncake_deactivate_ranks_available=True,
        )
        self.assertEqual(evaluate_shrink_blockers(**shrink_base), ())

        cases = [
            ({"elastic_ep_backend": "nccl"}, "--elastic-ep-backend mooncake"),
            ({"pp_size": 2}, "--pp-size 1"),
            ({"disaggregation_mode": "decode"}, "no disaggregation"),
            ({"tokenizer_worker_num": 2}, "--tokenizer-worker-num 1"),
            ({"load_balance_method": "shortest_queue"}, "round_robin"),
            ({"attn_dp_enabled": False}, "--attn-dp-size > 1"),
            ({"attn_tp_size": 2}, "attn_tp_size == 1"),
            ({"scalable": False}, "--max-ep-size larger than --tp-size"),
            ({"mooncake_deactivate_ranks_available": False}, "deactivate_ranks"),
            (
                {"moe_a2a_backend": "mooncake", "mooncake_ep_elastic_enabled": True},
                "does not support scale-down",
            ),
        ]
        for override, expected_substr in cases:
            with self.subTest(kind="shrink", override=override):
                cfg = dict(shrink_base)
                cfg.update(override)
                blockers = evaluate_shrink_blockers(**cfg)
                self.assertTrue(
                    any(expected_substr in b for b in blockers),
                    f"Expected {expected_substr!r} in {blockers}",
                )

    def test_config_fingerprint_is_deterministic_and_invariant_to_effective_size(self):
        caps_4 = build_elastic_ep_capabilities(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            effective_ep_size=4,
            initial_ep_size=4,
            max_ep_size=8,
            instance_id="instance-before-restart",
        )
        caps_8 = build_elastic_ep_capabilities(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            effective_ep_size=8,
            initial_ep_size=4,
            max_ep_size=8,
            instance_id="instance-after-restart",
        )
        self.assertTrue(caps_4.config_fingerprint.startswith("sha256:"))
        # Fingerprint stays invariant across resizes and engine restarts (volatile instance_id).
        self.assertEqual(caps_4.config_fingerprint, caps_8.config_fingerprint)
        self.assertEqual(caps_4.to_dict()["instance_id"], "instance-before-restart")
        self.assertEqual(caps_8.to_dict()["instance_id"], "instance-after-restart")

        # Changing any immutable geometry/lifecycle field must alter the fingerprint.
        base_kw = dict(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            initial_ep_size=4,
            max_ep_size=8,
            attn_tp_size=1,
            attn_cp_size=1,
            replica_width=1,
            retiree_lifecycle="exit",
            reuse_cuda_graph=False,
            pp_size=1,
            disaggregation_mode="null",
        )
        base_fp = compute_config_fingerprint(**base_kw)
        for field_name, alt_val in (
            ("moe_a2a_backend", "mooncake"),
            ("initial_ep_size", 2),
            ("max_ep_size", 16),
            ("attn_tp_size", 2),
            ("attn_cp_size", 2),
            ("retiree_lifecycle", "external"),
            ("reuse_cuda_graph", True),
            ("disaggregation_mode", "prefill"),
        ):
            altered = dict(base_kw)
            altered[field_name] = alt_val
            self.assertNotEqual(
                compute_config_fingerprint(**altered),
                base_fp,
                f"Fingerprint did not change when {field_name} changed",
            )

    def test_auth_levels_declares_elastic_ep_capabilities_route(self):
        auth_path = (
            Path(__file__).resolve().parents[4]
            / "python"
            / "sglang"
            / "srt"
            / "utils"
            / "auth_levels.json"
        )
        raw = auth_path.read_text(encoding="utf-8")
        pairs = json.loads(raw, object_pairs_hook=list)
        keys = [k for k, _ in pairs]
        self.assertEqual(
            len(keys), len(set(keys)), "duplicate keys in auth_levels.json"
        )
        self.assertEqual(keys, sorted(keys), "auth_levels.json keys should stay sorted")
        levels = dict(pairs)
        self.assertEqual(levels.get("/elastic_ep_capabilities"), "admin_optional")

    def test_tokenizer_manager_and_http_handler_wiring(self):
        from sglang.srt.entrypoints import elastic_ep as ep_routes
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.runtime_context import should_use_elastic_mooncake_ep

        fake_mgr = SimpleNamespace(
            elastic_instance_id="inst-1111",
            _elastic_ep_size=2,
            elastic_pending_ep_size=None,
            elastic_scale_phase="serving_shrunk",
            elastic_last_error=None,
            elastic_operation_id="op-42",
            elastic_retired_ranks=[2, 3],
            _elastic_launch_ep=lambda: 4,
        )
        parallel = SimpleNamespace(
            max_world_size=8,
            max_ep_size=8,
            elastic_ep_initial_size=4,
            tp_size=4,
            attn_tp_size=1,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
        )
        moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            elastic_ep_retiree_lifecycle="external",
            elastic_ep_reuse_cuda_graph=True,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            state_payload = TokenizerManager.get_elastic_ep_state(fake_mgr)
            payload = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)

        self.assertEqual(state_payload["instance_id"], "inst-1111")
        self.assertEqual(payload["instance_id"], "inst-1111")
        self.assertEqual(payload["effective_ep_size"], 2)
        self.assertEqual(payload["initial_ep_size"], 4)
        self.assertEqual(payload["max_ep_size"], 8)
        # No ActiveRanksOutput received yet: ranks 0, 1 are unknown, NOT falsely active.
        self.assertEqual(payload["active_ranks"], [])
        self.assertEqual(payload["unknown_ranks"], [0, 1])
        self.assertFalse(payload["mask_valid"])
        self.assertEqual(payload["status_source"], ACTIVE_MASK_SOURCE_UNINITIALIZED)
        self.assertEqual(payload["recoverable_inactive_ranks"], [2, 3])
        self.assertEqual(payload["appendable_ranks"], [4, 5, 6, 7])
        self.assertEqual(payload["supported_scale_directions"], ["grow", "shrink"])

        # Restarted manager gets a new instance_id while keeping identical config_fingerprint.
        restarted_mgr = SimpleNamespace(
            elastic_instance_id="inst-2222",
            _elastic_ep_size=2,
            elastic_pending_ep_size=None,
            elastic_scale_phase="idle",
            elastic_last_error=None,
            elastic_operation_id=None,
            elastic_retired_ranks=[],
            _elastic_launch_ep=lambda: 4,
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            restarted_state = TokenizerManager.get_elastic_ep_state(restarted_mgr)
            restarted_caps = TokenizerManager.get_elastic_ep_capabilities(restarted_mgr)
        self.assertEqual(restarted_state["instance_id"], "inst-2222")
        self.assertEqual(restarted_caps["instance_id"], "inst-2222")
        self.assertNotEqual(restarted_caps["instance_id"], payload["instance_id"])
        self.assertEqual(
            restarted_caps["config_fingerprint"], payload["config_fingerprint"]
        )

        # Mooncake EP elastic detection delegates to should_use_elastic_mooncake_ep.
        mooncake_moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="mooncake",
            elastic_ep_retiree_lifecycle="exit",
            elastic_ep_reuse_cuda_graph=False,
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.should_use_elastic_mooncake_ep",
                wraps=should_use_elastic_mooncake_ep,
            ) as spy_mooncake_ep,
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=mooncake_moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            mc_payload = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)
        spy_mooncake_ep.assert_called_once_with(
            max_ep_size=8,
            elastic_ep_initial_size=4,
            tp_size=4,
        )
        self.assertEqual(mc_payload["supported_scale_directions"], ["grow"])
        self.assertFalse(mc_payload["capabilities"]["fixed_slot_restoration"])

        # When max_ep_size is None (fault-tolerance only), should_use_elastic_mooncake_ep is False
        # even if max_world_size > initial_ep (e.g. pp_size > 1), so Mooncake EP shrink blocker
        # does not falsely claim elastic Mooncake EP buffer is enabled.
        mc_non_elastic_parallel = SimpleNamespace(
            max_world_size=8,
            max_ep_size=None,
            elastic_ep_initial_size=None,
            tp_size=4,
            attn_tp_size=1,
            attn_cp_size=1,
            pp_size=2,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=mc_non_elastic_parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=mooncake_moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            mc_non_elastic_payload = TokenizerManager.get_elastic_ep_capabilities(
                fake_mgr
            )
        self.assertFalse(
            any(
                "Elastic Mooncake EP Buffer" in b
                for b in mc_non_elastic_payload["shrink_blockers"]
            )
        )
        self.assertFalse(
            mc_non_elastic_payload["capabilities"]["fixed_slot_restoration"]
        )

        # Non-DP-attention fault-tolerance deployment with dp_size > 1 must not crash.
        fake_ft_mgr = SimpleNamespace(
            elastic_instance_id="inst-ft",
            _elastic_ep_size=8,  # 2 independent DP replicas x TP4 > max_world_size (4)
            _elastic_launch_ep=lambda: 4,
        )
        ft_parallel = SimpleNamespace(
            max_world_size=4,
            max_ep_size=None,
            elastic_ep_initial_size=None,
            tp_size=4,
            attn_tp_size=4,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=False,
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=ft_parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            ft_payload = TokenizerManager.get_elastic_ep_capabilities(fake_ft_mgr)
        self.assertEqual(ft_payload["effective_ep_size"], 4)
        self.assertEqual(ft_payload["supported_scale_directions"], [])
        self.assertFalse(ft_payload["capabilities"]["fixed_slot_restoration"])
        self.assertEqual(ft_payload["instance_id"], "inst-ft")

        # HTTP handler returns 404 when disabled and 200 with payload when enabled.
        with patch.object(
            ep_routes,
            "get_exec",
            return_value=SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=None)),
        ):
            resp_404 = asyncio.run(ep_routes.elastic_ep_capabilities(None))
        self.assertEqual(resp_404.status_code, HTTPStatus.NOT_FOUND)

        fake_global = SimpleNamespace(
            tokenizer_manager=SimpleNamespace(
                get_elastic_ep_capabilities=lambda: payload
            )
        )
        with (
            patch.object(
                ep_routes,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(elastic_ep_backend="mooncake")
                ),
            ),
            patch(
                "sglang.srt.entrypoints.http_server._global_state",
                fake_global,
            ),
        ):
            resp_200 = asyncio.run(ep_routes.elastic_ep_capabilities(None))
        self.assertEqual(resp_200.status_code, HTTPStatus.OK)
        self.assertEqual(json.loads(resp_200.body), payload)

    def test_tokenizer_manager_propagates_active_mask_to_capabilities(self):
        from sglang.srt.managers.io_struct import ActiveRanksOutput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        dispatched = []
        fake_mgr = SimpleNamespace(
            elastic_instance_id="inst-mask",
            _elastic_ep_size=4,
            attn_replica_size=1,
            elastic_active_mask=None,
            _elastic_launch_ep=lambda: 4,
            _dispatch_to_scheduler=dispatched.append,
        )
        parallel = SimpleNamespace(
            max_world_size=8,
            max_ep_size=8,
            elastic_ep_initial_size=4,
            tp_size=4,
            attn_tp_size=1,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
        )
        moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            elastic_ep_retiree_lifecycle="exit",
            elastic_ep_reuse_cuda_graph=False,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }
        ranks = ActiveRanksOutput(
            status=[True, False, True, True, False, False, False, False],
            physical_status=[True, False, True, True, False, False, False, False],
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            TokenizerManager.update_active_ranks(fake_mgr, ranks)
            payload = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)

            # Mismatched length update is safely ignored without blocking dispatch.
            short_ranks = ActiveRanksOutput(
                status=[True, True],
                physical_status=[True, True],
            )
            TokenizerManager.update_active_ranks(fake_mgr, short_ranks)

        self.assertEqual(dispatched, [ranks, short_ranks])
        self.assertEqual(fake_mgr.elastic_active_mask, [1, 0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(payload["active_ranks"], [0, 2, 3])
        self.assertEqual(payload["unknown_ranks"], [])
        self.assertEqual(payload["recoverable_inactive_ranks"], [1])
        self.assertEqual(payload["appendable_ranks"], [4, 5, 6, 7])
        self.assertTrue(payload["mask_valid"])
        self.assertEqual(payload["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL)
        self.assertEqual(payload["status_version"], 1)
        self.assertIsInstance(payload["status_updated_at"], float)

    def test_tokenizer_manager_active_mask_attn_tp2_physical_and_fallback(self):
        from sglang.srt.managers.io_struct import ActiveRanksOutput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        dispatched = []
        fake_mgr = SimpleNamespace(
            elastic_instance_id="inst-tp2",
            _elastic_ep_size=4,
            attn_replica_size=2,
            elastic_active_mask=None,
            _elastic_launch_ep=lambda: 4,
            _dispatch_to_scheduler=dispatched.append,
        )
        parallel = SimpleNamespace(
            max_world_size=8,
            max_ep_size=8,
            elastic_ep_initial_size=4,
            tp_size=4,
            attn_tp_size=2,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
        )
        moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            elastic_ep_retiree_lifecycle="exit",
            elastic_ep_reuse_cuda_graph=False,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }
        physical_msg = ActiveRanksOutput(
            status=[False, True, False, False],
            physical_status=[True, False, True, True, False, False, False, False],
        )
        fallback_msg = ActiveRanksOutput(
            status=[False, True, False, False],
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            # With physical_status, only the faulted rank 1 is inactive; sibling rank 0 stays active.
            TokenizerManager.update_active_ranks(fake_mgr, physical_msg)
            physical_payload = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)

            # Without physical_status, DP-level status expands cleanly by attn_replica_size.
            TokenizerManager.update_active_ranks(fake_mgr, fallback_msg)
            fallback_payload = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)

        self.assertEqual(dispatched, [physical_msg, fallback_msg])
        self.assertEqual(physical_payload["active_ranks"], [0, 2, 3])
        self.assertEqual(physical_payload["unknown_ranks"], [])
        self.assertEqual(physical_payload["recoverable_inactive_ranks"], [1])
        self.assertEqual(physical_payload["appendable_ranks"], [4, 5, 6, 7])
        self.assertTrue(physical_payload["mask_valid"])
        self.assertEqual(
            physical_payload["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
        )
        self.assertEqual(physical_payload["status_version"], 1)

        self.assertEqual(fake_mgr.elastic_active_mask, [0, 0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(fallback_payload["active_ranks"], [2, 3])
        self.assertEqual(fallback_payload["unknown_ranks"], [])
        self.assertEqual(fallback_payload["recoverable_inactive_ranks"], [0, 1])
        self.assertEqual(fallback_payload["appendable_ranks"], [4, 5, 6, 7])
        self.assertTrue(fallback_payload["mask_valid"])
        self.assertEqual(
            fallback_payload["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_DP
        )
        self.assertEqual(fallback_payload["status_version"], 2)

    def test_forward_elastic_scale_update_maintains_active_mask(self):
        from sglang.srt.managers.io_struct import ElasticScaleUpdateReq
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        class _ScaleManager:
            forward_elastic_scale_update = TokenizerManager.forward_elastic_scale_update
            _elastic_ep_size = TokenizerManager._elastic_ep_size
            _clear_staged_scale = TokenizerManager._clear_staged_scale

            def __init__(self, *, worker_count: int, replica_size: int, mask):
                self.elastic_worker_count = worker_count
                self.attn_replica_size = replica_size
                self.elastic_active_mask = list(mask)
                self.elastic_pending_ep_size = 6
                self.elastic_scale_phase = "waiting_for_cohort"
                self.elastic_last_error = None
                self.elastic_retired_ranks = []
                self.elastic_pending_stages = []
                self.elastic_staged_from = None
                self.dispatched = []
                self.fan_outs = []

            def _dispatch_to_scheduler(self, obj):
                self.dispatched.append(obj)

            def _clear_elastic_draining(self):
                pass

            def _open_elastic_shrink_gate(self):
                pass

            def update_control_communicator_fan_out(self, count):
                self.fan_outs.append(count)

        # Grow (attn_replica_size=1): marks newly admitted slots [4, 5] as 1,
        # preserves existing fault bit 0 on rank 1, and tags status_source as
        # inferred_scale (mask_valid=False until confirmed by ActiveRanksOutput).
        grow_mgr = _ScaleManager(
            worker_count=4, replica_size=1, mask=[1, 0, 1, 1, 0, 0, 0, 0]
        )
        grow_mgr.elastic_active_mask_source = ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
        grow_mgr.elastic_active_mask_version = 1
        grow_mgr.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=6,
                slot_offset=4,
                slot_count=2,
                direction="grow",
            )
        )
        self.assertEqual(grow_mgr.elastic_active_mask, [1, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(
            grow_mgr.elastic_active_mask_source, ACTIVE_MASK_SOURCE_INFERRED_SCALE
        )
        self.assertEqual(grow_mgr.elastic_active_mask_version, 2)

        # Grow (attn_replica_size=2): converts logical DP slot_offset/slot_count into
        # physical rank range [4, 6), preserving rank 1's fault bit.
        grow_tp2_mgr = _ScaleManager(
            worker_count=2, replica_size=2, mask=[1, 0, 1, 1, 0, 0, 0, 0]
        )
        grow_tp2_mgr.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=6,
                slot_offset=2,
                slot_count=1,
                direction="grow",
            )
        )
        self.assertEqual(grow_tp2_mgr.elastic_active_mask, [1, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(
            grow_tp2_mgr.elastic_active_mask_source, ACTIVE_MASK_SOURCE_INFERRED_SCALE
        )

        # Shrink: marks retired tail >= effective_ep_size as 0 while preserving
        # surviving fault bit 0 on rank 1, tagged as inferred_scale.
        shrink_mgr = _ScaleManager(
            worker_count=4, replica_size=1, mask=[1, 0, 1, 1, 0, 0, 0, 0]
        )
        shrink_mgr.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=2,
                slot_offset=2,
                slot_count=2,
                direction="shrink",
            )
        )
        self.assertEqual(shrink_mgr.elastic_active_mask, [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(
            shrink_mgr.elastic_active_mask_source, ACTIVE_MASK_SOURCE_INFERRED_SCALE
        )

        # Failed scale without rank departure: marks cached health as stale so
        # orchestrators cannot trust pre-failure health bits.
        fail_mgr = _ScaleManager(
            worker_count=4, replica_size=1, mask=[1, 0, 1, 1, 0, 0, 0, 0]
        )
        fail_mgr.elastic_active_mask_source = ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
        fail_mgr.elastic_active_mask_version = 5
        fail_mgr.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=False,
                effective_ep_size=4,
                error="simulated failure",
            )
        )
        self.assertEqual(fail_mgr.elastic_active_mask, [1, 0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(
            fail_mgr.elastic_active_mask_source, ACTIVE_MASK_SOURCE_STALE
        )
        self.assertEqual(fail_mgr.elastic_active_mask_version, 6)

        # Failed shrink after ranks departed (4 -> 2): clears departed tail [2, 3]
        # and marks remaining mask stale.
        fail_depart_mgr = _ScaleManager(
            worker_count=4, replica_size=1, mask=[1, 1, 1, 1, 0, 0, 0, 0]
        )
        fail_depart_mgr.elastic_active_mask_source = ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
        fail_depart_mgr.forward_elastic_scale_update(
            ElasticScaleUpdateReq(
                success=False,
                effective_ep_size=2,
                error="shrink failed after retirees exited",
            )
        )
        self.assertEqual(fail_depart_mgr.elastic_active_mask, [1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(
            fail_depart_mgr.elastic_active_mask_source, ACTIVE_MASK_SOURCE_STALE
        )

    def test_health_lifecycle_uninitialized_scale_fail_and_recovery(self):
        from sglang.srt.managers.io_struct import (
            ActiveRanksOutput,
            ElasticScaleUpdateReq,
        )
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        class _LifecycleManager:
            update_active_ranks = TokenizerManager.update_active_ranks
            forward_elastic_scale_update = TokenizerManager.forward_elastic_scale_update
            get_elastic_ep_capabilities = TokenizerManager.get_elastic_ep_capabilities
            _elastic_ep_size = TokenizerManager._elastic_ep_size
            _clear_staged_scale = TokenizerManager._clear_staged_scale

            def __init__(self):
                self.elastic_instance_id = "inst-life"
                self.elastic_worker_count = 4
                self.attn_replica_size = 1
                self.elastic_active_mask = None
                self.elastic_active_mask_source = ACTIVE_MASK_SOURCE_UNINITIALIZED
                self.elastic_active_mask_version = 0
                self.elastic_active_mask_updated_at = None
                self.elastic_pending_ep_size = None
                self.elastic_scale_phase = "idle"
                self.elastic_last_error = None
                self.elastic_retired_ranks = []
                self.elastic_pending_stages = []
                self.elastic_staged_from = None
                self.dispatched = []

            def _elastic_launch_ep(self):
                return 4

            def _dispatch_to_scheduler(self, obj):
                self.dispatched.append(obj)

            def _clear_elastic_draining(self):
                pass

            def _open_elastic_shrink_gate(self):
                pass

            def update_control_communicator_fan_out(self, count):
                pass

        mgr = _LifecycleManager()
        parallel = SimpleNamespace(
            max_world_size=8,
            max_ep_size=8,
            elastic_ep_initial_size=4,
            tp_size=4,
            dp_size=4,
            attn_tp_size=1,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
        )
        moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            elastic_ep_retiree_lifecycle="exit",
            elastic_ep_reuse_cuda_graph=False,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            # 1. Before any heartbeat: uninitialized, mask_valid=False, active_ranks=[]
            c0 = mgr.get_elastic_ep_capabilities()
            self.assertFalse(c0["mask_valid"])
            self.assertEqual(c0["status_source"], ACTIVE_MASK_SOURCE_UNINITIALIZED)
            self.assertEqual(c0["active_ranks"], [])
            self.assertEqual(c0["unknown_ranks"], [0, 1, 2, 3])
            self.assertEqual(c0["status_version"], 0)
            self.assertIsNone(c0["status_updated_at"])

            # 2. First observed physical health arrives (rank 2 faulted).
            mgr.update_active_ranks(
                ActiveRanksOutput(
                    status=[True, True, False, True, False, False, False, False],
                    physical_status=[
                        True,
                        True,
                        False,
                        True,
                        False,
                        False,
                        False,
                        False,
                    ],
                )
            )
            c1 = mgr.get_elastic_ep_capabilities()
            self.assertTrue(c1["mask_valid"])
            self.assertEqual(c1["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL)
            self.assertEqual(c1["active_ranks"], [0, 1, 3])
            self.assertEqual(c1["unknown_ranks"], [])
            self.assertEqual(c1["recoverable_inactive_ranks"], [2])
            self.assertEqual(c1["status_version"], 1)

            # 3. Scale commit (grow 4 -> 6): transitions to inferred_scale (mask_valid=False).
            mgr.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=True,
                    effective_ep_size=6,
                    slot_offset=4,
                    slot_count=2,
                    direction="grow",
                )
            )
            c2 = mgr.get_elastic_ep_capabilities()
            self.assertFalse(c2["mask_valid"])
            self.assertEqual(c2["status_source"], ACTIVE_MASK_SOURCE_INFERRED_SCALE)
            self.assertEqual(c2["active_ranks"], [])
            self.assertEqual(c2["unknown_ranks"], [0, 1, 3, 4, 5])
            self.assertEqual(c2["recoverable_inactive_ranks"], [2])
            self.assertEqual(c2["status_version"], 2)

            # 4. Failed scale: transitions to stale (mask_valid=False, all committed unknown).
            mgr.forward_elastic_scale_update(
                ElasticScaleUpdateReq(
                    success=False,
                    effective_ep_size=6,
                    error="peer timeout",
                )
            )
            c3 = mgr.get_elastic_ep_capabilities()
            self.assertFalse(c3["mask_valid"])
            self.assertEqual(c3["status_source"], ACTIVE_MASK_SOURCE_STALE)
            self.assertEqual(c3["active_ranks"], [])
            self.assertEqual(c3["unknown_ranks"], [0, 1, 2, 3, 4, 5])
            self.assertEqual(c3["status_version"], 3)

            # 5. Recovery heartbeat confirms rank 2 recovered and ranks 0..5 healthy.
            mgr.update_active_ranks(
                ActiveRanksOutput(
                    status=[True, True, True, True, True, True, False, False],
                    physical_status=[True, True, True, True, True, True, False, False],
                )
            )
            c4 = mgr.get_elastic_ep_capabilities()
            self.assertTrue(c4["mask_valid"])
            self.assertEqual(c4["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL)
            self.assertEqual(c4["active_ranks"], [0, 1, 2, 3, 4, 5])
            self.assertEqual(c4["unknown_ranks"], [])
            self.assertEqual(c4["recoverable_inactive_ranks"], [])
            self.assertEqual(c4["appendable_ranks"], [6, 7])
            self.assertEqual(c4["status_version"], 4)
            # Config fingerprint stays completely invariant across all health transitions.
            self.assertEqual(c0["config_fingerprint"], c4["config_fingerprint"])

    def test_non_dp_attention_health_reporting_single_vs_multi_replica(self):
        import torch

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        # Single-replica non-DP-attention (attn_dp_enabled=False, dp_size=1):
        # Scheduler reports physical_status; TokenizerManager records it without forwarding to DPC.
        sent = []
        fake_runner = SimpleNamespace(_pending_elastic_scale_update=None)
        fake_scheduler = SimpleNamespace(
            attn_dp_enabled=False,
            ipc_channels=SimpleNamespace(
                send_to_tokenizer=SimpleNamespace(send_output=sent.append)
            ),
            tp_worker=SimpleNamespace(model_runner=fake_runner),
            _publish_pending_elastic_scale=lambda *a: None,
        )
        fake_state = SimpleNamespace(
            active_ranks_cpu=torch.tensor([1, 1, 0, 1], dtype=torch.int32)
        )
        single_parallel = SimpleNamespace(
            max_world_size=4,
            max_ep_size=None,
            elastic_ep_initial_size=None,
            tp_size=4,
            dp_size=1,
            attn_tp_size=4,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=False,
        )
        moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            elastic_ep_retiree_lifecycle="exit",
            elastic_ep_reuse_cuda_graph=False,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=single_parallel,
            ),
            patch.object(
                ElasticEPStateManager,
                "instance",
                return_value=fake_state,
            ),
        ):
            # First tick (before any inference request): emits initial health once.
            Scheduler._maybe_report_active_ranks(fake_scheduler, only_if_changed=True)
            # Second idle tick with unchanged health: suppressed (no ZMQ spam).
            Scheduler._maybe_report_active_ranks(fake_scheduler, only_if_changed=True)
            # Health changes (rank 2 recovers): re-emits immediately.
            fake_state.active_ranks_cpu = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
            Scheduler._maybe_report_active_ranks(fake_scheduler, only_if_changed=True)

        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0].physical_status, [True, True, False, True])
        self.assertEqual(sent[1].physical_status, [True, True, True, True])

        dispatched = []
        fake_mgr = SimpleNamespace(
            elastic_instance_id="inst-nodp-1",
            _elastic_ep_size=4,
            attn_replica_size=4,
            elastic_active_mask=None,
            elastic_active_mask_source=ACTIVE_MASK_SOURCE_UNINITIALIZED,
            elastic_active_mask_version=0,
            elastic_active_mask_updated_at=None,
            _elastic_launch_ep=lambda: 4,
            _dispatch_to_scheduler=dispatched.append,
        )
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=single_parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
        ):
            TokenizerManager.update_active_ranks(fake_mgr, sent[0])
            nodp_caps = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)

        # Must NOT forward ActiveRanksOutput to standalone Scheduler when attn_dp_enabled=False.
        self.assertEqual(dispatched, [])
        self.assertTrue(nodp_caps["mask_valid"])
        self.assertEqual(nodp_caps["active_ranks"], [0, 1, 3])
        self.assertEqual(nodp_caps["recoverable_inactive_ranks"], [2])
        self.assertEqual(nodp_caps["unknown_ranks"], [])

        # Multi-replica non-DP-attention (attn_dp_enabled=False, dp_size=2):
        # Scheduler does NOT emit ambiguous per-replica mask; capabilities reports uninitialized.
        multi_sent = []
        multi_sched = SimpleNamespace(
            attn_dp_enabled=False,
            ipc_channels=SimpleNamespace(
                send_to_tokenizer=SimpleNamespace(send_output=multi_sent.append)
            ),
            tp_worker=SimpleNamespace(model_runner=fake_runner),
            _publish_pending_elastic_scale=lambda *a: None,
        )
        multi_parallel = SimpleNamespace(
            max_world_size=4,
            max_ep_size=None,
            elastic_ep_initial_size=None,
            tp_size=4,
            dp_size=2,
            attn_tp_size=4,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=False,
        )
        with (
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=multi_parallel,
            ),
            patch.object(
                ElasticEPStateManager,
                "instance",
                return_value=fake_state,
            ),
        ):
            Scheduler._maybe_report_active_ranks(multi_sched)
        self.assertEqual(multi_sent, [])

    def test_scheduler_maybe_report_active_ranks_emits_dp_and_physical_status(self):
        import torch

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.managers.io_struct import ActiveRanksOutput
        from sglang.srt.managers.scheduler import Scheduler

        sent = []
        published = []
        fake_runner = SimpleNamespace(_pending_elastic_scale_update=None)
        fake_scheduler = SimpleNamespace(
            attn_dp_enabled=True,
            ipc_channels=SimpleNamespace(
                send_to_tokenizer=SimpleNamespace(send_output=sent.append)
            ),
            tp_worker=SimpleNamespace(model_runner=fake_runner),
            _publish_pending_elastic_scale=published.append,
        )
        fake_state = SimpleNamespace(
            active_ranks_cpu=torch.tensor([1, 0, 1, 1, 0, 0, 0, 0], dtype=torch.int32)
        )
        parallel = SimpleNamespace(attn_tp_size=2, attn_cp_size=1)
        moe_cfg = SimpleNamespace(elastic_ep_backend="mooncake")
        with (
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.elastic_ep.topology.get_parallel",
                return_value=parallel,
            ),
            patch.object(
                ElasticEPStateManager,
                "instance",
                return_value=fake_state,
            ),
        ):
            Scheduler._maybe_report_active_ranks(fake_scheduler)

        self.assertEqual(len(sent), 1)
        self.assertIsInstance(sent[0], ActiveRanksOutput)
        self.assertEqual(sent[0].status, [False, True, False, False])
        self.assertEqual(
            sent[0].physical_status,
            [True, False, True, True, False, False, False, False],
        )
        self.assertEqual(published, [fake_runner])

    def test_idle_scale_success_and_failure_emit_scale_before_fresh_active_ranks(self):
        """Pending ElasticScaleUpdateReq must precede ActiveRanksOutput and clear dedup cache."""
        import torch

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.managers.io_struct import (
            ActiveRanksOutput,
            ElasticScaleUpdateReq,
        )
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        sent = []
        fake_runner = SimpleNamespace(
            _pending_elastic_scale_update=None,
            forward_pass_id=0,
            maybe_retire_ep_ranks=lambda **kw: None,
            maybe_recapture_elastic_graphs=lambda: None,
        )
        fake_scheduler = SimpleNamespace(
            attn_dp_enabled=True,
            ipc_channels=SimpleNamespace(
                send_to_tokenizer=SimpleNamespace(send_output=sent.append)
            ),
            tp_worker=SimpleNamespace(model_runner=fake_runner),
            is_fully_idle=lambda **kw: True,
        )
        fake_scheduler._publish_pending_elastic_scale = (
            lambda mr: Scheduler._publish_pending_elastic_scale(fake_scheduler, mr)
        )
        fake_scheduler._maybe_report_active_ranks = (
            lambda **kw: Scheduler._maybe_report_active_ranks(fake_scheduler, **kw)
        )

        fake_state = SimpleNamespace(
            active_ranks_cpu=torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.int32)
        )
        parallel = SimpleNamespace(
            max_world_size=8,
            max_ep_size=8,
            elastic_ep_initial_size=4,
            tp_size=4,
            dp_size=1,
            attn_tp_size=1,
            attn_cp_size=1,
            pp_size=1,
            load_balance_method="round_robin",
            attn_dp_enabled=True,
        )
        moe_cfg = SimpleNamespace(
            elastic_ep_backend="mooncake",
            moe_a2a_backend="nixl",
            elastic_ep_retiree_lifecycle="external",
            elastic_ep_reuse_cuda_graph=True,
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.pg": SimpleNamespace(deactivate_ranks=lambda *args: None),
        }

        dispatched = []

        class _IdleMgr:
            forward_elastic_scale_update = TokenizerManager.forward_elastic_scale_update
            update_active_ranks = TokenizerManager.update_active_ranks
            get_elastic_ep_capabilities = TokenizerManager.get_elastic_ep_capabilities
            _elastic_ep_size = TokenizerManager._elastic_ep_size
            _clear_staged_scale = TokenizerManager._clear_staged_scale

            def __init__(self):
                self.elastic_instance_id = "inst-idle-scale"
                self.elastic_worker_count = 4
                self.attn_replica_size = 1
                self.elastic_active_mask = None
                self.elastic_active_mask_source = ACTIVE_MASK_SOURCE_UNINITIALIZED
                self.elastic_active_mask_version = 0
                self.elastic_active_mask_updated_at = None
                self.elastic_pending_ep_size = None
                self.elastic_scale_phase = "idle"
                self.elastic_last_error = None
                self.elastic_retired_ranks = []
                self.elastic_pending_stages = []
                self.elastic_staged_from = None

            def _elastic_launch_ep(self):
                return 4

            def _dispatch_to_scheduler(self, obj):
                dispatched.append(obj)

            def _clear_elastic_draining(self):
                pass

            def _open_elastic_shrink_gate(self):
                pass

            def update_control_communicator_fan_out(self, count):
                pass

        fake_mgr = _IdleMgr()

        def _drain_into_tokenizer():
            while sent:
                msg = sent.pop(0)
                if isinstance(msg, ElasticScaleUpdateReq):
                    fake_mgr.forward_elastic_scale_update(msg)
                elif isinstance(msg, ActiveRanksOutput):
                    fake_mgr.update_active_ranks(msg)

        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.elastic_ep.topology.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_exec",
                return_value=SimpleNamespace(moe=moe_cfg),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=1),
            ),
            patch.object(ElasticEPStateManager, "instance", return_value=fake_state),
            patch.object(
                ElasticEPStateManager, "get_scale_phase", return_value="idle"
            ),
            patch.object(
                ElasticEPStateManager, "settle_warmup", return_value=None
            ),
        ):
            # 1. Initial idle tick populates observed_physical [0, 1, 2, 3].
            Scheduler.tick_elastic_scale(fake_scheduler)
            self.assertEqual(len(sent), 1)
            self.assertIsInstance(sent[0], ActiveRanksOutput)
            _drain_into_tokenizer()
            caps0 = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)
            self.assertTrue(caps0["mask_valid"])
            self.assertEqual(caps0["active_ranks"], [0, 1, 2, 3])

            # 2. Failed idle scale leaves physical_status UNCHANGED ([1,1,1,1,0,0,0,0]).
            # Scheduler MUST emit ElasticScaleUpdateReq FIRST and then re-emit
            # ActiveRanksOutput (clearing dedup cache) so TokenizerManager recovers
            # from stale -> observed_physical while still idle!
            fake_runner._pending_elastic_scale_update = ElasticScaleUpdateReq(
                effective_ep_size=4, success=False, error="aborted"
            )
            Scheduler.tick_elastic_scale(fake_scheduler)
            self.assertEqual(len(sent), 2)
            self.assertIsInstance(sent[0], ElasticScaleUpdateReq)
            self.assertIsInstance(sent[1], ActiveRanksOutput)
            _drain_into_tokenizer()
            caps_after_fail = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)
            self.assertTrue(caps_after_fail["mask_valid"])
            self.assertEqual(
                caps_after_fail["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
            )
            self.assertEqual(caps_after_fail["active_ranks"], [0, 1, 2, 3])

            # 3. Successful idle scale-up 4 -> 6: ElasticScaleUpdateReq precedes
            # ActiveRanksOutput so TokenizerManager settles directly at observed_physical.
            fake_state.active_ranks_cpu = torch.tensor(
                [1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.int32
            )
            fake_runner._pending_elastic_scale_update = ElasticScaleUpdateReq(
                effective_ep_size=6,
                success=True,
                slot_offset=4,
                slot_count=2,
                direction="grow",
            )
            Scheduler.tick_elastic_scale(fake_scheduler)
            self.assertEqual(len(sent), 2)
            self.assertIsInstance(sent[0], ElasticScaleUpdateReq)
            self.assertIsInstance(sent[1], ActiveRanksOutput)
            _drain_into_tokenizer()
            caps_after_grow = TokenizerManager.get_elastic_ep_capabilities(fake_mgr)
            self.assertTrue(caps_after_grow["mask_valid"])
            self.assertEqual(
                caps_after_grow["status_source"], ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
            )
            self.assertEqual(caps_after_grow["active_ranks"], [0, 1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
