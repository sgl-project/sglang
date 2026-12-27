"""Post-capture split of the budget between mamba state slots and the KV pool."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import state_vmm_backing
from sglang.srt.mem_cache.kv.storage import RankKVPools
from sglang.srt.mem_cache.state_vmm_backing import SlotStateVmmOwner
from sglang.srt.model_executor.model_runner_components import kv_pool_runtime
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_MB = 1 << 20


class _FakeStatePool:
    """A request pool whose state costs ``per_slot`` bytes per slot plus one
    padding slot, as the backing owner reports it."""

    def __init__(self, *, per_slot, reserved, min_slots):
        self.per_slot = per_slot
        self.mamba_backing = SimpleNamespace(reserved_slots=reserved)
        self.mamba_min_slots = min_slots
        self.final = None

    def mamba_bytes_for(self, slots):
        return (slots + 1) * self.per_slot

    @property
    def mamba_backed_bytes(self):
        return 0 if self.final is None else self.mamba_bytes_for(self.final)

    def finalize_mamba_slots(self, slots):
        self.final = slots


class TestPostCaptureStateSizing(CustomTestCase):
    def _finalize(self, pools, budget, *, ratio=1.0, agreed=None):
        overrides = []
        context = SimpleNamespace(
            override=lambda source, **fields: overrides.append(fields)
        )
        with (
            patch.object(
                kv_pool_runtime,
                "get_schedule",
                return_value=SimpleNamespace(mamba_full_memory_ratio=ratio),
            ),
            patch.object(kv_pool_runtime, "get_context", return_value=context),
            patch.object(
                kv_pool_runtime,
                "_agreed_min",
                side_effect=lambda n: n if agreed is None else min(n, agreed),
            ),
        ):
            used = kv_pool_runtime.finalize_post_capture_state(pools, budget)
        return used, overrides

    def test_ratio_split(self):
        pool = _FakeStatePool(per_slot=10 * _MB, reserved=10_000, min_slots=4)
        used, overrides = self._finalize([pool], 1000 * _MB, ratio=1.5)
        # state : KV = 1.5 : 1 -> 600 MB for state, 10 MB per slot incl. padding.
        self.assertEqual(pool.final, 59)
        self.assertEqual(used, 600 * _MB)
        self.assertEqual(overrides, [{"max_mamba_cache_size": 59}])

    def test_draft_heads_share_the_slot_count(self):
        target = _FakeStatePool(per_slot=8 * _MB, reserved=10_000, min_slots=4)
        draft = _FakeStatePool(per_slot=2 * _MB, reserved=10_000, min_slots=4)
        used, _ = self._finalize([target, draft], 1000 * _MB)
        self.assertEqual((target.final, draft.final), (49, 49))
        self.assertEqual(used, 500 * _MB)

    def test_running_requests_floor(self):
        pool = _FakeStatePool(per_slot=10 * _MB, reserved=10_000, min_slots=80)
        used, _ = self._finalize([pool], 1000 * _MB)
        self.assertEqual(pool.final, 80)
        self.assertEqual(used, 810 * _MB)

    def test_reservation_ceiling(self):
        pool = _FakeStatePool(per_slot=_MB, reserved=30, min_slots=1)
        self._finalize([pool], 1000 * _MB)
        self.assertEqual(pool.final, 30)

    def test_ranks_agree_on_the_smallest(self):
        pool = _FakeStatePool(per_slot=10 * _MB, reserved=10_000, min_slots=4)
        self._finalize([pool], 1000 * _MB, agreed=20)
        self.assertEqual(pool.final, 20)

    def test_floor_beyond_budget_fails(self):
        pool = _FakeStatePool(per_slot=10 * _MB, reserved=10_000, min_slots=200)
        with self.assertRaisesRegex(RuntimeError, "max-running-requests"):
            self._finalize([pool], 1000 * _MB)
        self.assertIsNone(pool.final)

    def test_floor_beyond_reservation_fails(self):
        pool = _FakeStatePool(per_slot=_MB, reserved=10, min_slots=20)
        with self.assertRaisesRegex(RuntimeError, "reserved"):
            self._finalize([pool], 1000 * _MB)

    def test_floor_follows_only_an_explicit_request_limit(self):
        from sglang.srt.mem_cache import kv_cache_configurator as kvc

        fake = SimpleNamespace(_calculate_mamba_ratio=lambda: 3)
        for explicit, expected in ((True, 48), (False, 3), (None, 3)):
            with (
                self.subTest(explicit=explicit),
                patch.object(
                    kvc,
                    "get_schedule",
                    return_value=SimpleNamespace(
                        _max_running_requests_explicitly_set=explicit
                    ),
                ),
            ):
                self.assertEqual(
                    kvc.KVCacheConfigurator._post_capture_mamba_min_slots(fake, 16),
                    expected,
                )

    def test_only_backed_pools_are_sized(self):
        with (
            patch.object(
                state_vmm_backing, "make_device_allocation_prop", return_value=None
            ),
            patch.object(
                state_vmm_backing, "get_device_granularity", return_value=2 * _MB
            ),
        ):
            backing = SlotStateVmmOwner(device="cuda:0", reserved_slots=16)
        target = SimpleNamespace(
            token_to_kv_pool=None,
            req_to_token_pool=SimpleNamespace(mamba_backing=backing),
        )
        sharing_draft = SimpleNamespace(
            token_to_kv_pool=None, req_to_token_pool=target.req_to_token_pool
        )
        no_state = SimpleNamespace(
            token_to_kv_pool=None, req_to_token_pool=SimpleNamespace()
        )
        pools = RankKVPools.from_runners(
            target, (sharing_draft, no_state)
        ).post_capture_state_req_pools()
        self.assertEqual(pools, (target.req_to_token_pool,))


if __name__ == "__main__":
    unittest.main()
