"""BaseTopkCapturer.get_topk's index readback and the stream the scheduler
gives it: which capturers get one, and that the rows returned do not change."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_mod
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_TOKENS, NUM_LAYERS, TOPK = 64, 3, 4


def make_capturer(readback_stream=None) -> BaseTopkCapturer:
    cap = object.__new__(BaseTopkCapturer)
    cap.host_cache = SimpleNamespace(
        buffer=torch.arange(NUM_TOKENS * NUM_LAYERS * TOPK, dtype=torch.int32).reshape(
            NUM_TOKENS, NUM_LAYERS, TOPK
        )
    )
    if readback_stream is not None:
        cap.readback_stream = readback_stream
    return cap


def make_pool(device="cpu"):
    # Row r maps position p to slot (7 * r + 3 * p) % NUM_TOKENS.
    rows = torch.arange(4, dtype=torch.int32)[:, None]
    positions = torch.arange(32, dtype=torch.int32)[None, :]
    table = (7 * rows + 3 * positions) % NUM_TOKENS
    return SimpleNamespace(req_to_token=table.to(device)), table


class TestGetTopkReadback(CustomTestCase):
    def test_default_has_no_readback_stream(self):
        self.assertIsNone(make_capturer().readback_stream)

    def test_rows_follow_req_to_token(self):
        cap = make_capturer()
        pool, table = make_pool()
        out = cap.get_topk(
            req_pool_idx=2, seqlen=20, req_to_token_pool=pool, start_len=5
        )
        expected = cap.host_cache.buffer[table[2, 5:19].long()]
        self.assertEqual(out.shape, (14, NUM_LAYERS, TOPK))
        self.assertTrue(torch.equal(out, expected))

    def test_host_indices_ignore_the_stream(self):
        # A req_to_token table on the host is read as before; the stream is unused.
        cap = make_capturer(readback_stream=object())
        pool, table = make_pool()
        out = cap.get_topk(req_pool_idx=1, seqlen=10, req_to_token_pool=pool)
        self.assertTrue(torch.equal(out, cap.host_cache.buffer[table[1, 0:9].long()]))

    def test_host_readback_is_a_copy(self):
        cap = make_capturer()
        pool, table = make_pool()
        indices = cap._read_indices_to_host(pool.req_to_token[0][2:6])
        indices[0] = -1
        self.assertEqual(int(pool.req_to_token[0, 2]), int(table[0, 2]))


class TestSchedulerInitTopkReadbackStream(CustomTestCase):
    def _scheduler(self, *, shared_stream=False):
        forward_stream = object()
        return SimpleNamespace(
            device_module=object(),
            forward_stream=forward_stream,
            schedule_stream=forward_stream if shared_stream else object(),
            copy_stream=object(),
        )

    def _init(self, sched, *, experts, indexer, cuda=True, overlap=True):
        new_stream = object()
        with (
            mock.patch.object(scheduler_mod, "is_cuda", return_value=cuda),
            mock.patch.object(
                scheduler_mod,
                "get_schedule",
                return_value=SimpleNamespace(launches_before_result=overlap),
            ),
            mock.patch.object(
                scheduler_mod, "get_global_experts_capturer", return_value=experts
            ),
            mock.patch.object(
                scheduler_mod, "get_global_indexer_capturer", return_value=indexer
            ),
            mock.patch.object(
                scheduler_mod, "allocate_distinct_stream", return_value=new_stream
            ) as allocate,
        ):
            Scheduler._init_topk_readback_stream(sched)
        return new_stream, allocate

    def _capturer(self, has_host_cache=True):
        return SimpleNamespace(has_host_cache=has_host_cache, readback_stream=None)

    def test_overlap_gives_host_caching_capturers_a_distinct_stream(self):
        sched = self._scheduler()
        experts, indexer = self._capturer(), self._capturer(has_host_cache=False)
        stream, allocate = self._init(sched, experts=experts, indexer=indexer)
        self.assertIs(experts.readback_stream, stream)
        self.assertIsNone(indexer.readback_stream)
        allocate.assert_called_once_with(
            sched.device_module,
            (sched.forward_stream, sched.schedule_stream, sched.copy_stream),
        )

    def test_both_capturers_share_one_stream(self):
        experts, indexer = self._capturer(), self._capturer()
        stream, allocate = self._init(
            self._scheduler(), experts=experts, indexer=indexer
        )
        self.assertIs(experts.readback_stream, stream)
        self.assertIs(indexer.readback_stream, stream)
        allocate.assert_called_once()

    def test_no_capturer_allocates_nothing(self):
        _, allocate = self._init(self._scheduler(), experts=None, indexer=None)
        allocate.assert_not_called()

    def test_left_unset_outside_the_cuda_overlap_loop(self):
        cases = (
            dict(cuda=False),
            dict(overlap=False),
            dict(shared_stream=True),
        )
        for case in cases:
            with self.subTest(**case):
                sched = self._scheduler(shared_stream=case.pop("shared_stream", False))
                experts = self._capturer()
                _, allocate = self._init(sched, experts=experts, indexer=None, **case)
                self.assertIsNone(experts.readback_stream)
                allocate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
