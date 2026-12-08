"""CPU coverage of the platform FutureMap adoption in ``Scheduler.init_overlap``."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_POOL_ROWS = 4


class _GraphOwnedFutureMap(FutureMap):
    """A map whose bonus-token rows are a buffer a captured graph already owns."""

    @classmethod
    def adopt(cls, future_map: FutureMap, output_tokens: torch.Tensor):
        adopted = cls.__new__(cls)
        adopted.__dict__.update(future_map.__dict__)
        adopted.output_tokens_buf = output_tokens
        return adopted


class _GraphRelayPlatform(SRTPlatform):
    def __init__(self):
        self.calls = []
        self.graph_output_tokens = torch.full((_POOL_ROWS,), -1, dtype=torch.int64)

    def adopt_future_map(self, future_map, *, draft_worker, schedule_stream):
        self.calls.append((future_map, draft_worker, schedule_stream))
        return _GraphOwnedFutureMap.adopt(future_map, self.graph_output_tokens)


class TestSchedulerFutureMapAdoption(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.platform = _GraphRelayPlatform()
        for name, value in (
            ("current_platform", self.platform),
            # Stop init_overlap before it creates device streams.
            ("use_mlx", lambda: True),
        ):
            patcher = patch.object(scheduler_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _init_overlap(self, draft_worker):
        scheduler = object.__new__(Scheduler)
        scheduler.device = "cpu"
        scheduler.draft_worker = draft_worker
        scheduler.schedule_stream = object()
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=None)
        )
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.req_to_token_pool = ReqToTokenPool(
            size=_POOL_ROWS - 1,
            row_width=8,
            device="cpu",
            enable_memory_saver=False,
        )
        Scheduler.init_overlap(scheduler)
        return scheduler

    def test_adopted_map_relays_into_platform_buffer(self):
        draft_worker = SimpleNamespace(spec_v2_attn_backends=(None,))
        scheduler = self._init_overlap(draft_worker)

        self.assertEqual(len(self.platform.calls), 1)
        built, passed_worker, passed_stream = self.platform.calls[0]
        self.assertIsInstance(built, FutureMap)
        self.assertEqual(built.req_pool_size, _POOL_ROWS)
        self.assertIs(passed_worker, draft_worker)
        self.assertIs(passed_stream, scheduler.schedule_stream)

        self.assertIsInstance(scheduler.future_map, _GraphOwnedFutureMap)
        scheduler.future_map.stash(
            torch.tensor([1], dtype=torch.int64),
            RelayPayload(bonus_tokens=torch.tensor([7], dtype=torch.int64)),
        )
        self.assertEqual(self.platform.graph_output_tokens.tolist(), [-1, 7, -1, -1])

    def test_platform_adopts_without_draft_worker(self):
        """The map also relays non-speculative decode inputs, so the platform
        is consulted when no draft worker exists."""
        scheduler = self._init_overlap(draft_worker=None)

        self.assertEqual(len(self.platform.calls), 1)
        self.assertIsNone(self.platform.calls[0][1])
        self.assertIsInstance(scheduler.future_map, _GraphOwnedFutureMap)


if __name__ == "__main__":
    unittest.main()
