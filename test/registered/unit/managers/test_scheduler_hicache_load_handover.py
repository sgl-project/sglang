"""A new prefill batch issues its own host-to-device copies before its HiCache
load burst is handed over.

start_loading records the burst's start event on the stream it is called on, so
only a copy issued before the hand-over is ordered ahead of the burst. One issued
after it can wait for the whole burst on the copy engine, and the forward with it.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

TOKENS = [1, 2, 3, 4]


class _Req:
    owner_list = None
    rid = "r"


class _PinnedTokens:
    """Stands in for the pinned host staging; records when it is uploaded."""

    def __init__(self, order):
        self.order = order

    def to(self, device, non_blocking=False):
        self.order.append("upload")
        return torch.tensor(TOKENS, dtype=torch.int64, device=device)


def _batch(order=None, **over):
    fields = dict(
        device="cpu",
        prefill_input_ids_cpu=_PinnedTokens([] if order is None else order),
        mix_running_indices=None,
        input_ids=None,
        hicache_consumer_index=-1,
    )
    fields.update(over)
    return SimpleNamespace(**fields)


class _Scheduler:
    """The state batch formation reads, driving the production methods."""

    _finish_prefill_batch = Scheduler._finish_prefill_batch
    _build_prefill_batch = Scheduler._build_prefill_batch
    _handover_hicache_load = Scheduler._handover_hicache_load

    def __init__(self, order, hicache=True, linker=False):
        self.order = order
        self.enable_hierarchical_cache = hicache
        self.enable_unified_cache_external_linker = linker
        self.enable_hicache_storage = False
        self.enable_priority_scheduling = False
        self.is_mixed_chunk = False
        self.tree_cache = SimpleNamespace(
            storage_prefetch_retries=None,
            ready_to_load_host_cache=lambda: order.append("handover") or 7,
        )
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.chunked_req = None
        self.invariant_checker = Mock()
        self.sampling_params_pool = Mock()
        self.load_inquirer = Mock()
        self.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(prefill_aware_swa=False)
        )
        self.req_to_token_pool = None
        self.token_to_kv_pool_allocator = None
        self.model_config = None
        self.spec_algorithm = None
        self.hisparse_coordinator = None

    def _maybe_log_schedule_decision(self, **kwargs):
        pass

    def _mix_prefill_with_running(self, *, new_batch, running_batch):
        self.order.append("mix")
        return Scheduler._mix_prefill_with_running(
            self, new_batch=new_batch, running_batch=running_batch
        )


def _handover(order, batch, pp_size=1, **flags):
    with get_context().override_server_args(pp_size=pp_size):
        _Scheduler(order, **flags)._handover_hicache_load(batch)


class TestHiCacheLoadHandover(CustomTestCase):
    def test_batch_formation_uploads_before_the_handover(self):
        order = []
        req = _Req()
        new_batch = _batch(
            order,
            reqs=[req],
            prefill_input_ids_cpu=None,
            return_logprob=False,
            input_embeds=None,
        )

        def prepare_for_extend():
            order.append("prepare")
            new_batch.prefill_input_ids_cpu = _PinnedTokens(order)

        new_batch.prepare_for_extend = prepare_for_extend

        s = _Scheduler(order)
        move([req], s.waiting_queue)
        adder = SimpleNamespace(
            can_run_list=[req], preempt_list=[], new_chunked_req=None
        )

        with (
            get_context().override_server_args(pp_size=1),
            patch.object(ScheduleBatch, "init_new", return_value=new_batch),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch("sglang.srt.managers.scheduler.PrefillStats"),
        ):
            built, _ = s._finish_prefill_batch(
                adder, ScheduleBatch(reqs=[]), resumed_req=None
            )

        self.assertIs(built, new_batch)
        # After the mix: a mixed batch must be recognized before the upload.
        self.assertEqual(order, ["prepare", "mix", "upload", "handover"])
        self.assertEqual(built.hicache_consumer_index, 7)

    def test_forward_entry_keeps_the_uploaded_input_ids(self):
        batch = _batch(
            req_pool_indices=torch.tensor([5, 6]),
            enable_overlap=False,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
        )
        _handover([], batch)
        uploaded = batch.input_ids
        self.assertEqual(uploaded.tolist(), TOKENS)
        self.assertIsNone(batch.prefill_input_ids_cpu)

        # A decode gather over the batch's rows would replace the prompt tokens.
        future_map = SimpleNamespace(
            takes_deferred_relay=lambda batch: True,
            output_tokens_buf=torch.arange(100, dtype=torch.int64),
            spec_algo=SimpleNamespace(is_none=lambda: True),
        )
        resolve_forward_inputs(batch, future_map)
        self.assertIs(batch.input_ids, uploaded)

    def test_mixed_batch_keeps_the_deferred_upload(self):
        # Its input_ids also gather the running rows' tokens at forward entry.
        order = []
        batch = _batch(order, mix_running_indices=torch.tensor([0, 1]))
        _handover(order, batch)
        self.assertEqual(order, ["handover"])
        self.assertIsNone(batch.input_ids)
        self.assertIsNotNone(batch.prefill_input_ids_cpu)

    def test_pipeline_stage_keeps_the_deferred_upload(self):
        # Its forward runs on another stream and outlives the batch's input_ids.
        order = []
        batch = _batch(order)
        _handover(order, batch, pp_size=2)
        self.assertEqual(order, ["handover"])
        self.assertIsNone(batch.input_ids)
        self.assertEqual(batch.hicache_consumer_index, 7)

    def test_no_host_loads_leaves_the_batch_untouched(self):
        order = []
        batch = _batch(order)
        _handover(order, batch, hicache=False)
        self.assertEqual(order, [])
        self.assertIsNotNone(batch.prefill_input_ids_cpu)
        self.assertEqual(batch.hicache_consumer_index, -1)

    def test_external_linker_alone_hands_over(self):
        order = []
        batch = _batch(order)
        _handover(order, batch, hicache=False, linker=True)
        self.assertEqual(order, ["upload", "handover"])


if __name__ == "__main__":
    unittest.main()
