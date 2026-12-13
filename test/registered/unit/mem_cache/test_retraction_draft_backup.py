"""A PD decode's `cpu_tensor` retraction backup copies a request's KV to the CPU
and restores it into the slots the request gets on resume. An EAGLE-family
draft keeps its own KV pool indexed by the same slots, so its rows must move
with the target's, or the draft attends over whatever the new slots held. A
multi-layer EAGLE head that owns its depth on a hybrid model also keeps its own
recurrent state, at the target's state slot: it must follow the request's new
state slot too."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.common import backup_kv_cache, restore_kv_cache
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase

_OLD_SLOTS = [3, 4, 5, 6]
_NEW_SLOTS = [11, 12, 13, 14]


def _pool(layer_num):
    return MHATokenToKVPool(
        size=16,
        page_size=1,
        dtype=torch.float32,
        head_num=1,
        head_dim=4,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
    )


def _fill(pool, slots, base):
    """Each slot's K and V hold ``base`` plus the slot's position in ``slots``."""
    for layer in range(pool.layer_num):
        for i, slot in enumerate(slots):
            pool.k_buffer[layer][slot] = base + i
            pool.v_buffer[layer][slot] = -(base + i)


def _values(pool, slots):
    return [
        (
            pool.k_buffer[layer][slot].unique().tolist(),
            pool.v_buffer[layer][slot].unique().tolist(),
        )
        for layer in range(pool.layer_num)
        for slot in slots
    ]


class _DraftBackupCase(CustomTestCase):
    def setUp(self):
        self.target = _pool(layer_num=2)
        self.draft = _pool(layer_num=1)
        self.allocator = TokenToKVPoolAllocator(
            size=16,
            dtype=torch.float32,
            device="cpu",
            kvcache=self.target,
            need_sort=False,
        )
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros(2, 8, dtype=torch.int64),
            holds_state_slots=False,
        )
        self.req = object.__new__(Req)
        self.req.kv = ReqKvInfo(req_pool_idx=1)
        # seqlen 5: the backup covers the first four tokens' rows.
        self.req.origin_input_ids = [1, 2, 3]
        self.req.output_ids = [4, 5]
        self.req_to_token_pool.req_to_token[1, :4] = torch.tensor(_OLD_SLOTS)
        _fill(self.target, _OLD_SLOTS, base=100)
        _fill(self.draft, _OLD_SLOTS, base=200)

    def _retract_and_resume(self, draft_kv_pools):
        self.assertTrue(
            backup_kv_cache(
                self.req,
                None,
                self.req_to_token_pool,
                self.allocator,
                "cpu_tensor",
                draft_kv_pools,
            )
        )
        # Other requests reuse the freed slots; the request resumes elsewhere.
        _fill(self.target, _OLD_SLOTS + _NEW_SLOTS, base=7)
        _fill(self.draft, _OLD_SLOTS + _NEW_SLOTS, base=7)
        self.req_to_token_pool.req_to_token[1, :4] = torch.tensor(_NEW_SLOTS)
        restore_kv_cache(
            self.req, None, self.req_to_token_pool, self.allocator, "cpu_tensor"
        )
        self.assertIsNone(self.req.kv.retraction_backup)

    def _expected(self, pool, base):
        reference = _pool(pool.layer_num)
        _fill(reference, _NEW_SLOTS, base=base)
        return _values(reference, _NEW_SLOTS)


class TestRetractionDraftBackup(_DraftBackupCase):
    def test_a_draft_pool_s_rows_follow_the_request_into_its_new_slots(self):
        self._retract_and_resume(draft_kv_pools=(self.draft,))
        self.assertEqual(
            _values(self.target, _NEW_SLOTS), self._expected(self.target, 100)
        )
        self.assertEqual(
            _values(self.draft, _NEW_SLOTS), self._expected(self.draft, 200)
        )

    def test_without_the_draft_pool_its_new_slots_keep_what_they_held(self):
        """Before: only the allocator's pool, the target's, moved."""
        self._retract_and_resume(draft_kv_pools=())
        self.assertEqual(
            _values(self.target, _NEW_SLOTS), self._expected(self.target, 100)
        )
        stale = _pool(1)
        _fill(stale, _OLD_SLOTS + _NEW_SLOTS, base=7)
        self.assertEqual(_values(self.draft, _NEW_SLOTS), _values(stale, _NEW_SLOTS))


_OLD_STATE, _NEW_STATE = 2, 5


class _StatePool:
    """A recurrent-state pool: one value per state slot."""

    def __init__(self, base):
        self.data = torch.zeros(8)
        self.data[_OLD_STATE] = base

    def get_cpu_copy(self, indices):
        return self.data[indices].clone()

    def load_cpu_copy(self, state_cpu, indices):
        self.data[indices] = state_cpu


class TestRetractionDraftOwnState(_DraftBackupCase):
    """A draft head that owns its depth (multi-layer EAGLE on a hybrid model)
    keeps recurrent state apart from the target's, at the target's state slot.
    The target's own state goes through its request table; the draft's is
    copied once, beside the draft's KV rows."""

    def setUp(self):
        super().setUp()
        self.target_state = _StatePool(base=100)
        self.draft_state = _StatePool(base=200)
        self.req_to_token_pool.holds_state_slots = True
        self.allocator.state = SimpleNamespace(
            pool=self.target_state, backs_up_state=True
        )
        self.req.kv.mamba_pool_idx = torch.tensor(_OLD_STATE)

    def _retract_and_resume_state(self, draft_state_pools):
        self.assertTrue(
            backup_kv_cache(
                self.req,
                None,
                self.req_to_token_pool,
                self.allocator,
                "cpu_tensor",
                draft_kv_pools=(self.draft,),
                draft_state_pools=draft_state_pools,
            )
        )
        # Other requests reuse the freed slots; the request resumes elsewhere.
        for pool in (self.target_state, self.draft_state):
            pool.data[[_OLD_STATE, _NEW_STATE]] = 7
        _fill(self.target, _OLD_SLOTS + _NEW_SLOTS, base=7)
        _fill(self.draft, _OLD_SLOTS + _NEW_SLOTS, base=7)
        self.req_to_token_pool.req_to_token[1, :4] = torch.tensor(_NEW_SLOTS)
        self.req.kv.mamba_pool_idx = torch.tensor(_NEW_STATE)
        restore_kv_cache(
            self.req, None, self.req_to_token_pool, self.allocator, "cpu_tensor"
        )
        self.assertIsNone(self.req.kv.retraction_backup)

    def test_the_draft_s_own_state_follows_the_request_s_new_state_slot(self):
        self._retract_and_resume_state(draft_state_pools=(self.draft_state,))
        self.assertEqual(float(self.target_state.data[_NEW_STATE]), 100.0)
        self.assertEqual(float(self.draft_state.data[_NEW_STATE]), 200.0)
        self.assertEqual(
            _values(self.draft, _NEW_SLOTS), self._expected(self.draft, 200)
        )

    def test_without_it_the_draft_resumes_on_another_request_s_state(self):
        """Before: the draft's KV rows moved, its own state did not."""
        self._retract_and_resume_state(draft_state_pools=())
        self.assertEqual(float(self.target_state.data[_NEW_STATE]), 100.0)
        self.assertEqual(float(self.draft_state.data[_NEW_STATE]), 7.0)

    def test_a_request_without_a_state_slot_copies_no_state(self):
        self.req.kv.mamba_pool_idx = None
        self.assertTrue(
            backup_kv_cache(
                self.req,
                None,
                self.req_to_token_pool,
                self.allocator,
                "cpu_tensor",
                draft_kv_pools=(self.draft,),
                draft_state_pools=(self.draft_state,),
            )
        )
        self.assertEqual(self.req.kv.retraction_backup.draft_state_copies, ())


class TestDraftKvPoolsOnTargetSlots(CustomTestCase):
    """The pools a spec worker names for the retraction backup."""

    def _worker(self, algorithm, runners):
        allocator = object()
        worker = object.__new__(BaseSpecWorker)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                spec_algorithm=algorithm, token_to_kv_pool_allocator=allocator
            )
        )
        worker._draft_worker = SimpleNamespace(
            draft_runners=[
                SimpleNamespace(
                    runner_ids=SimpleNamespace(is_fused_draft=fused),
                    token_to_kv_pool=pool,
                    token_to_kv_pool_allocator=(
                        allocator if shares_slots else object()
                    ),
                )
                for pool, fused, shares_slots in runners
            ]
        )
        return worker

    @staticmethod
    def _pool_with_state(state):
        router = SimpleNamespace(
            part_view=lambda part: state if part == STATE_PART else None
        )
        return SimpleNamespace(layer_router=router)

    def test_the_eagle_family_names_its_own_pools_once(self):
        pool, step_pools = object(), [object(), object()]
        cases = (
            (SpeculativeAlgorithm.EAGLE, [(pool, False, True)], (pool,)),
            (SpeculativeAlgorithm.EAGLE3, [(pool, False, True)], (pool,)),
            (SpeculativeAlgorithm.STANDALONE, [(pool, False, True)], (pool,)),
            # Multi-layer EAGLE: a runner per step; a pool two steps share counts once.
            (
                SpeculativeAlgorithm.EAGLE,
                [
                    (step_pools[0], False, True),
                    (step_pools[1], False, True),
                    (step_pools[1], False, True),
                ],
                tuple(step_pools),
            ),
            # A fused draft keeps its KV in the target's pool.
            (SpeculativeAlgorithm.EAGLE, [(pool, True, True)], ()),
            # A pool the target's allocator does not index.
            (SpeculativeAlgorithm.EAGLE, [(pool, False, False)], ()),
            (SpeculativeAlgorithm.DFLASH, [(pool, False, True)], ()),
            (SpeculativeAlgorithm.NGRAM, [], ()),
        )
        for algorithm, runners, expected in cases:
            with self.subTest(algorithm=algorithm, runners=len(runners)):
                worker = self._worker(algorithm, runners)
                self.assertEqual(worker.draft_kv_pools_on_target_slots, expected)

    def test_only_a_draft_s_own_state_is_named_and_each_once(self):
        """A draft sharing the target's state is backed up with the target; a
        head that owns its depth has state of its own; none for a draft without
        state, a fused one, or one on another allocator."""
        target_state, own, steps = object(), object(), [object(), object()]
        cases = (
            ([(self._pool_with_state(target_state), False, True)], ()),
            ([(self._pool_with_state(None), False, True)], ()),
            ([(self._pool_with_state(own), False, True)], (own,)),
            (
                [
                    (self._pool_with_state(steps[0]), False, True),
                    (self._pool_with_state(steps[1]), False, True),
                    (self._pool_with_state(steps[1]), False, True),
                ],
                tuple(steps),
            ),
            ([(self._pool_with_state(own), True, True)], ()),
            ([(self._pool_with_state(own), False, False)], ()),
        )
        for runners, expected in cases:
            with self.subTest(runners=len(runners), expected=len(expected)):
                worker = self._worker(SpeculativeAlgorithm.EAGLE, runners)
                worker._target_worker.model_runner.token_to_kv_pool = (
                    self._pool_with_state(target_state)
                )
                self.assertEqual(worker.draft_state_pools_on_target_slots, expected)


if __name__ == "__main__":
    unittest.main()
