import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    decode_retraction_order,
    retract_decode,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _req(output_len: int, input_len: int = 8, priority=None):
    return SimpleNamespace(
        output_ids=[0] * output_len,
        origin_input_ids=[0] * input_len,
        priority=priority,
    )


def _args(policy: str = "length", low_first: bool = False):
    """The retraction order reads the schedule bag, so the policy has to be
    published rather than handed in."""
    return ServerArgs(
        model_path="dummy",
        retraction_policy=policy,
        schedule_low_priority_values_first=low_first,
    )


def _order(reqs, args):
    publish(args, role="test")
    try:
        return decode_retraction_order(reqs)
    finally:
        reset_context()


class TestRetractionOrder(CustomTestCase):
    """The retraction loop pops from the END of the returned list, so the
    last index is the first request retracted."""

    def test_priority_policy_low_values_first(self):
        # Low value = more important; None sorts as least important.
        reqs = [_req(4, priority=2), _req(4, priority=0), _req(4, priority=None)]
        self.assertEqual(_order(reqs, _args("priority", low_first=True)), [1, 0, 2])

    def test_priority_policy_high_values_first(self):
        reqs = [_req(4, priority=2), _req(4, priority=0), _req(4, priority=None)]
        self.assertEqual(_order(reqs, _args("priority", low_first=False)), [0, 1, 2])

    def test_priority_ties_fall_back_to_length(self):
        reqs = [_req(1, priority=1), _req(5, priority=1)]
        self.assertEqual(_order(reqs, _args("priority", low_first=True)), [1, 0])

    def test_decode_bound_is_only_sufficient(self):
        """A shortfall against the bound requires exact pricing before eviction."""
        pool = PagedTokenToKVPoolAllocator(
            size=8,
            page_size=4,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        reqs = [_req(1), _req(1)]
        for req in reqs:
            req.beam_group = None
            req.kv = ReqKvInfo(kv_committed_len=4, kv_allocated_len=4)
        batch = ScheduleBatch(reqs=reqs, token_to_kv_pool_allocator=pool)
        with get_context().override_server_args(
            page_size=4,
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
        ):
            # One free page per request cannot cover an eight-token lookahead.
            self.assertFalse(batch.check_decode_mem())
            reqs[0].kv.kv_allocated_len = 12
            self.assertTrue(batch.check_decode_mem())

    def test_retraction_with_one_slot_left_in_a_page(self):
        """Removing a row that fits its current page must not reduce decode demand."""
        reqs = [_req(i) for i in range(6)]
        for req, length in zip(reqs, [16, 16, 15, 16, 16, 16], strict=True):
            req.beam_group = None
            req.kv = ReqKvInfo(kv_committed_len=length, kv_allocated_len=length)

        def release(req, **kwargs):
            req.kv = ReqKvInfo()
            return True

        pool = SimpleNamespace(
            page_size=16,
            pools_share_memory=False,
            check_decode_capacity=lambda num_tokens, **kwargs: num_tokens <= 32,
        )
        batch = ScheduleBatch(reqs=reqs, token_to_kv_pool_allocator=pool)
        batch.filter_batch = lambda keep_indices: None
        with get_context().override_server_args(
            retraction_policy="length", page_size=16, speculative_algorithm=None
        ):
            victims, aborted = retract_decode(
                batch=batch, request_retirer=SimpleNamespace(retract=release)
            )

        # After the first two, rows 3, 4 and 5 each need another page.
        # Row 2 has room, so removing it still leaves three pages of demand.
        self.assertEqual(victims, reqs[:4])
        self.assertEqual(aborted, [])


if __name__ == "__main__":
    unittest.main()
