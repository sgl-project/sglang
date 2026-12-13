import asyncio
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, Mock, patch

import torch
from torch import nn

from sglang.srt.managers.io_struct import (
    AbortReq,
    AttachHiCacheStorageReqInput,
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    PluginWeightUpdateReqInput,
    PluginWeightUpdateReqOutput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.decl import MHAGeometry
from sglang.srt.mem_cache.kv_weight_version_tracker import (
    KvWeightVersionRecord,
    KvWeightVersionTracker,
)
from sglang.srt.mem_cache.layout.fused_draft import FusedDraftPlacement
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.aio_rwlock import RWLock
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class _ServingStub:
    def __init__(self, weight_version: str):
        self.weight_version = weight_version


class TestSchedulerBatchWeightVersion(CustomTestCase):
    def test_embedding_rejects_enabled_prefill_tracking(self) -> None:
        """Embedding and reward models reject enabled prefill tracking before allocation."""
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.token_to_kv_pool_allocator = None
        scheduler.req_to_token_pool = None
        scheduler.server_args = SimpleNamespace(enable_prefill_weight_versions=True)
        scheduler.model_config = SimpleNamespace(
            is_encoder_decoder=False, is_generation=False
        )

        with self.assertRaisesRegex(
            AssertionError, "does not support embedding or reward"
        ):
            scheduler.init_kv_weight_version_tracker()

    def test_encoder_decoder_rejects_enabled_prefill_tracking(self) -> None:
        """Encoder-decoder models reject prefill tracking before allocating a tracker."""
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.token_to_kv_pool_allocator = None
        scheduler.req_to_token_pool = None
        scheduler.server_args = SimpleNamespace(enable_prefill_weight_versions=True)
        scheduler.model_config = SimpleNamespace(is_encoder_decoder=True)

        with self.assertRaisesRegex(AssertionError, "does not support encoder-decoder"):
            scheduler.init_kv_weight_version_tracker()

    def _scheduler(self) -> Scheduler:
        enter_scope(self, published_topology())
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        scheduler.token_to_kv_pool_allocator = None
        scheduler.req_to_token_pool = None
        scheduler.publish_load_snapshot = MagicMock()
        scheduler.scheduler_stage_metrics = None
        scheduler.load_publisher = MagicMock()
        scheduler.load_inquirer = MagicMock()
        scheduler.tree_cache = SimpleNamespace(
            flush_pending_backups=MagicMock(),
            lease_checkpoint_state_slots=lambda reqs: nullcontext(),
        )
        scheduler.running_reqs = KeyedReqList(ListKind.DECODING)
        scheduler.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        scheduler.invariant_checker = MagicMock()
        scheduler.kv_weight_version_tracker = KvWeightVersionTracker(
            num_slots=8,
            device="cpu",
            req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[3]])),
        )
        scheduler.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=True,
            model_config=SimpleNamespace(think_end_ids=None),
            token_to_kv_pool_allocator=MagicMock(),
            tree_cache=scheduler.tree_cache,
            hisparse_coordinator=None,
            req_to_token_pool=None,
            kv_weight_version_tracker=scheduler.kv_weight_version_tracker,
            decode_offload_manager=None,
            metrics_collector=None,
            metrics_reporter=MagicMock(),
            draft_worker=None,
            model_worker=MagicMock(),
            logprob_result_processor=None,
            output_streamer=MagicMock(),
            beam_coordinator=MagicMock(),
            request_retirer=release_only_retirer(tree_cache=scheduler.tree_cache),
            abort_request=lambda *args, **kwargs: None,
            still_in_batch=lambda req: True,
            prefill_launched_reqs=scheduler.prefill_launched_reqs,
        )
        for name, value in (
            ("get_observability", SimpleNamespace(enable_metrics=False)),
            ("get_server_return_hidden_states_mode", CaptureHiddenMode.NULL),
        ):
            patcher = patch(
                f"sglang.srt.managers.scheduler_components.batch_result_processor.{name}",
                return_value=value,
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        scheduler._record_step_counters = MagicMock()
        scheduler.metrics_reporter = MagicMock()
        scheduler.enable_fpm = False
        scheduler._maybe_clear_mm_inputs = MagicMock()
        scheduler.maybe_send_health_check_signal = MagicMock()
        return scheduler

    def _batch(self) -> ScheduleBatch:
        batch = ScheduleBatch(
            reqs=[],
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.tensor([3], dtype=torch.int64),
        )
        # A launched step, as process_batch_result expects.
        batch.add_inflight_step()
        return batch

    def test_pending_result_uses_version_captured_when_batch_ran(self) -> None:
        """A pending result keeps the forward-time version across a serving update."""
        serving = _ServingStub("v0")
        scheduler = self._scheduler()
        batch = self._batch()
        forward_batch = SimpleNamespace(
            out_cache_loc=batch.out_cache_loc,
            out_cache_loc_virtual=None,
            origin_out_cache_loc=None,
        )

        runner = ModelRunner.__new__(ModelRunner)
        runner.is_draft_worker = False
        runner.server_args = SimpleNamespace(enable_prefill_weight_versions=True)
        with patch(
            "sglang.srt.mem_cache.kv_weight_version_tracker.get_serving",
            return_value=serving,
        ):
            result = GenerationBatchResult(
                next_token_ids=torch.tensor([], dtype=torch.int64),
                kv_weight_version_record=KvWeightVersionRecord.maybe_capture(
                    model_runner=runner, forward_batch=forward_batch
                ),
            )
            queued_batch = batch.copy()
            serving.weight_version = "v1"
            Scheduler.process_batch_result(scheduler, queued_batch, result)

        spans = scheduler.kv_weight_version_tracker._lookup_spans(
            queued_batch.out_cache_loc
        )
        self.assertEqual(
            [(span.version, span.start, span.end) for span in spans], [("v0", 0, 1)]
        )

    def test_spec_decode_does_not_restamp_restored_prefill_slots(self) -> None:
        """Restoring the batch after speculative forward must not relabel old prompt KV."""
        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                scheduler = self._scheduler()
                scheduler.record_batch_in_overlap = lambda batch: None
                batch = self._batch()
                batch.forward_mode = ForwardMode.DECODE
                batch.spec_algorithm = SpeculativeAlgorithm.EAGLE
                tracker = scheduler.kv_weight_version_tracker
                tracker.record(slot_indices=batch.out_cache_loc, version="v0")

                with scheduler._forward_isolation(batch, overlap=overlap):
                    forward_slots = torch.tensor([4, 5, 6])
                    batch.out_cache_loc = forward_slots
                    result = GenerationBatchResult(
                        next_token_ids=torch.tensor([], dtype=torch.int64),
                        accept_lens=torch.tensor([], dtype=torch.int32),
                        speculative_num_draft_tokens=3,
                        kv_weight_version_record=KvWeightVersionRecord.capture(
                            slot_indices=forward_slots, version="v1"
                        ),
                    )
                    forward_slots.fill_(7)
                scheduler.process_batch_result(batch.copy(), result)

                spans = tracker._lookup_spans(torch.tensor([3, 4, 5, 6]))
                self.assertEqual(
                    [(span.version, span.start, span.end) for span in spans],
                    [("v0", 0, 1), ("v1", 1, 4)],
                )

    def test_result_copy_finishes_before_slot_indices_are_consumed(self) -> None:
        """Pending slot copies complete before the tracker reads their contents."""
        scheduler = self._scheduler()
        batch = self._batch()
        record = KvWeightVersionRecord.capture(
            slot_indices=torch.tensor([0]), version="v0"
        )
        synchronize = MagicMock(side_effect=lambda: record.slot_indices.fill_(3))
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([], dtype=torch.int64),
            kv_weight_version_record=record,
            copy_done=SimpleNamespace(synchronize=synchronize),
        )

        scheduler.process_batch_result(batch, result)

        spans = scheduler.kv_weight_version_tracker._lookup_spans(torch.tensor([3]))
        self.assertEqual([span.version for span in spans], ["v0"])
        self.assertIsNone(result.kv_weight_version_record)
        synchronize.assert_called_once_with()


def _runner(result=(True, "ok")):
    runner = Mock()
    runner.weight_updater.get_model.return_value = nn.Module()
    for method in (
        "update_weights_from_disk",
        "update_weights_from_tensor",
        "update_weights_from_ipc",
        "load_weights_from_distributed",
    ):
        getattr(runner.weight_updater, method).return_value = result
    runner.weight_updater.receive_weights_from_distributed.return_value = [
        ("weight", torch.tensor([1.0]))
    ]
    runner.weight_updater.load_rejection = Mock(
        wraps=lambda op: WeightUpdater.load_rejection(runner.weight_updater, op)
    )
    runner.weight_updater.end_weight_update.return_value = None
    return runner


def _request(**fields):
    return SimpleNamespace(
        **{
            "weight_version": "v2",
            "flush_cache": True,
            "torch_empty_cache": False,
            "model_path": "m",
            "recapture_cuda_graph": False,
            "load_format": None,
            "selector": "all",
            "names": ["model.layers.0.weight"],
            "dtypes": ["float32"],
            "shapes": [[1]],
            "group_name": "g",
            "serialized_named_tensors": [b""],
            **fields,
        }
    )


class _WeightUpdaterManagerTestBase(CustomTestCase):
    def setUp(self):
        patcher = patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        # a single rank, whose gathers return its own outcome
        group_gather = patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
            side_effect=lambda obj: [obj],
        )
        group_gather.start()
        self.addCleanup(group_gather.stop)
        gather = patch(
            "torch.distributed.all_gather_object",
            side_effect=lambda outputs, obj, group: outputs.__setitem__(0, obj),
        )
        gather.start()
        self.addCleanup(gather.stop)
        override = get_parallel().override(tp_rank=0, tp_size=1)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        cache_patcher = patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        )
        cache_patcher.start()
        self.addCleanup(cache_patcher.stop)
        mode_patcher = patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        )
        mode_patcher.start()
        self.addCleanup(mode_patcher.stop)
        self.recorded = []

    def _build_manager(self, target, draft):
        return SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                model_runner=target,
                weight_update_runners=lambda: [("target", target)],
                deserialize_own_rank=lambda payloads: [],
            ),
            draft_worker=(
                None
                if draft is None
                else SimpleNamespace(weight_update_runners=lambda: [("draft", draft)])
            ),
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                record_weight_version_change=lambda new_version: self.recorded.append(
                    new_version
                ),
                wait_for_launched_forward=lambda: None,
                # static pools, and no HiCache storage attached
                token_to_kv_pool_allocator=SimpleNamespace(storage=None),
                enable_hicache_storage=False,
            ),
        )

    def _manager(self, target, draft=None, *, session=True):
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            manager = self._build_manager(target, draft)
        if session:
            # update_weights_from_* require an open session
            manager._session = _WeightUpdateSession(selector="all")
        return manager


class TestRecordWeightVersionAfterUpdate(_WeightUpdaterManagerTestBase):
    def test_successful_update_records_the_version(self):
        """A refit that reports success advances the scheduler-side version."""
        output = self._manager(_runner(), session=False).update_weights_from_disk(
            _request()
        )

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])

    def test_failed_update_does_not_record_the_version(self):
        """A refit that fails must leave the version alone, or later tokens are mislabelled."""
        output = self._manager(
            _runner((False, "boom")), session=False
        ).update_weights_from_disk(_request())

        self.assertFalse(output.success)
        self.assertEqual(self.recorded, [])

    def test_successful_distributed_update_records_the_version(self):
        """The distributed refit is the path an RL trainer actually drives, so it must record too."""
        manager = self._manager(_runner())
        output = manager.update_weights_from_distributed(_request())

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])
        output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertTrue(output.success)
        self.assertEqual(self.recorded, ["v2"])


def _unified_storage(*, fused: bool):
    """A small unified plan's own storage: a window model whose full sub-pool
    hosts one fused draft runner's rows, or no draft at all."""
    placement = None
    if fused:
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]},
            geometries={
                "full": MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
                )
            },
        )
    bundle = build_unified_bundle(
        UnifiedGeometry(
            chain="swa",
            full_layer_ids=(0, 1),
            swa_layer_ids=(2, 3),
            fused_draft=placement,
        )
    )
    return bundle.token_to_kv_pool_allocator.storage


class TestFusedDraftWeightUpdate(_WeightUpdaterManagerTestBase):
    """A draft fused into the target's pool has its KV pages, written from the
    target's hidden states, filed in HiCache storage (L3) under the weights
    the server loaded."""

    storage_attached = False
    fused = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Built once, under the allocator tests' context, which is reset after
        # so that every other test finds the context it expects.
        setup_allocator_context()
        try:
            cls._storages = {
                fused: _unified_storage(fused=fused) for fused in (True, False)
            }
        finally:
            reset_context()

    def _build_manager(self, target, draft):
        manager = super()._build_manager(target, draft)
        manager.scheduler.token_to_kv_pool_allocator = SimpleNamespace(
            storage=self._storages[self.fused]
        )
        manager.scheduler.enable_hicache_storage = self.storage_attached
        manager.flush_cache = Mock(return_value=True)
        return manager

    def _attach(self, manager):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_hierarchical_cache = True
        scheduler.is_fully_idle = lambda: True
        scheduler.tree_cache = SimpleNamespace(
            attach_storage_backend=Mock(return_value=(True, "attached"))
        )
        scheduler.weight_updater = manager
        out = scheduler.attach_hicache_storage_wrapped(
            AttachHiCacheStorageReqInput(hicache_storage_backend="file")
        )
        return out, scheduler.tree_cache.attach_storage_backend

    def test_the_guard_reads_real_storages(self):
        """The fused plan's draft has hosts, its full sub-pool; the other
        plan holds no fused draft."""
        self.assertEqual(self._storages[True].plan.fused_draft.hosts(), ("full",))
        self.assertIsNone(self._storages[False].plan.fused_draft)

    def test_attached_storage_refuses_updates_of_either_model_before_any_write(self):
        """With storage attached, an update of the draft or of the target, whose
        hidden states the draft's pages are written from, is refused before
        any runner is touched or the cache flushed: through a disk update, a
        weight-update session or a platform transport. The persisted pages
        stay as they were."""
        self.storage_attached = True
        for selector in ("target", "draft", "all"):
            with self.subTest(selector=selector):
                target, draft = _runner(), _runner()
                manager = self._manager(target, draft, session=False)
                if selector == "all":
                    output = manager.update_weights_from_disk(_request())
                    self.assertFalse(output.success)
                    self.assertIn("Refusing to update", output.message)
                result = manager.begin_weight_update(
                    BeginWeightUpdateReqInput(selector=selector)
                )
                self.assertFalse(result.success)
                self.assertIsNone(manager._session)
                # A platform transport may write parameters itself: refused
                # before it runs.
                handler = Mock(return_value=[])
                platform = patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.current_platform",
                    SimpleNamespace(
                        get_weight_update_handlers=lambda: {"ici": handler}
                    ),
                )
                with platform:
                    manager._session = _WeightUpdateSession(selector=selector)
                    plugin = manager.plugin_weight_update(
                        PluginWeightUpdateReqInput(handler="ici", selector=selector)
                    )
                    manager._session = None
                self.assertFalse(plugin.success)
                handler.assert_not_called()
                for runner in (target, draft):
                    runner.weight_updater.update_weights_from_disk.assert_not_called()
                    runner.weight_updater.begin_weight_update.assert_not_called()
                manager.flush_cache.assert_not_called()
                self.assertIsNone(manager.storage_attach_error())
        self.assertEqual(self.recorded, [])

    def test_abort_all_requests_cancels_running_requests_though_refused(self):
        """An update sent with abort_all_requests aborts the running requests
        before the scheduler evaluates it: the tokenizer sends the abort
        first. So an update the attached storage refuses has still cancelled
        them, and traffic that must keep running needs the flag unset."""
        self.storage_attached = True
        manager = self._manager(_runner(), _runner(), session=False)
        tokenizer = TokenizerManager.__new__(TokenizerManager)
        tokenizer.event_loop = object()  # its handle loop is running
        tokenizer.enable_metrics = False
        tokenizer.elastic_worker_count = 1
        tokenizer.mm_processor = None
        tokenizer.rid_to_state = {
            "running": SimpleNamespace(
                dispatched=True, waiting_at_pause_gate=False, abort_sent=False
            )
        }
        sent = []

        def to_scheduler(obj):
            sent.append(obj)
            if isinstance(obj, UpdateWeightFromDiskReqInput):
                tokenizer.model_update_result.set_result(
                    manager.update_weights_from_disk(obj)
                )

        tokenizer._dispatch_to_scheduler = to_scheduler

        async def update():
            tokenizer.is_pause, tokenizer.is_pause_cond = False, asyncio.Condition()
            tokenizer.model_update_lock = RWLock()
            return await tokenizer.update_weights_from_disk(
                UpdateWeightFromDiskReqInput(
                    model_path="m", load_format="auto", abort_all_requests=True
                )
            )

        success, message, _ = asyncio.run(update())
        self.assertFalse(success)
        self.assertIn("Refusing to update", message)
        abort, refused = sent
        self.assertIsInstance(abort, AbortReq)
        self.assertTrue(abort.matches("running"))
        self.assertIsInstance(refused, UpdateWeightFromDiskReqInput)
        self.assertEqual(self.recorded, [])

    def test_an_update_without_storage_refuses_a_later_attach(self):
        """An update of either model admitted with no storage attached leaves
        the pool's L3 name naming weights the pages may no longer come from,
        so attaching storage is then refused, before the backend is touched."""
        for selector in ("target", "draft"):
            with self.subTest(selector=selector):
                manager = self._manager(_runner(), _runner(), session=False)
                self.assertIsNone(manager.storage_attach_error())
                result = manager.begin_weight_update(
                    BeginWeightUpdateReqInput(selector=selector)
                )
                self.assertTrue(result.success)
                out, attach = self._attach(manager)
                self.assertFalse(out.success)
                self.assertIn("Restart the server", out.message)
                attach.assert_not_called()

    def test_a_plan_without_a_fused_draft_updates_freely(self):
        """A plan whose target pool holds no draft pages, as with a draft
        keeping its KV in a pool of its own, keeps its updates and attaches
        as they were."""
        self.storage_attached, self.fused = True, False
        for selector in ("target", "draft", "all"):
            with self.subTest(selector=selector):
                manager = self._manager(_runner(), _runner(), session=False)
                result = manager.begin_weight_update(
                    BeginWeightUpdateReqInput(selector=selector)
                )
                self.assertTrue(result.success)
                self.assertIsNone(manager.storage_attach_error())


class TestWeightUpdateSession(_WeightUpdaterManagerTestBase):
    def test_rejects_all_runners_before_restoring_any_derived_weights(self):
        """A rejection (the weight cache, a derived-weight cache) is an answer,
        not an exception, and no runner restores its weights."""
        target, draft = _runner(), _runner()
        draft.weight_updater.load_rejection.return_value = (
            "CP decode attention TP requires restart"
        )
        manager = self._manager(target, draft, session=False)
        result = manager.begin_weight_update(BeginWeightUpdateReqInput())
        self.assertFalse(result.success)
        self.assertIn("CP decode attention TP", result.message)
        self.assertIsNone(manager._session)
        target.weight_updater.load_rejection.assert_called_once_with(
            "begin_weight_update"
        )
        target.weight_updater.begin_weight_update.assert_not_called()
        draft.weight_updater.begin_weight_update.assert_not_called()

    def test_shared_draft_weights_reject_updates_before_target_mutation(self):
        for selector in ("all", "target", "draft"):
            with self.subTest(selector=selector):
                target, draft = _runner(), _runner()
                shared = nn.Embedding(3, 2)
                shared._derived_weight_cache_error = (
                    "Shared draft weights require restart"
                )
                for runner in (target, draft):
                    runner.weight_updater.get_model.return_value.embed_tokens = shared
                manager = self._manager(target, draft, session=False)
                result = manager.begin_weight_update(
                    BeginWeightUpdateReqInput(selector=selector)
                )
                self.assertFalse(result.success)
                self.assertIn("require restart", result.message)
                self.assertIsNone(manager._session)
                for runner in (target, draft):
                    runner.weight_updater.begin_weight_update.assert_not_called()
                result = manager.update_weights_from_disk(_request(selector=selector))
                self.assertFalse(result.success)
                self.assertIn("require restart", result.message)
                for runner in (target, draft):
                    runner.weight_updater.update_weights_from_disk.assert_not_called()
                self.assertEqual(self.recorded, [])

    def test_distributed_update_receives_once_on_target_loads_into_each(self):
        """A draft runner that received its own broadcast would deadlock the update group."""
        target, draft = _runner(), _runner()
        weights = target.weight_updater.receive_weights_from_distributed.return_value
        req = _request()

        output = self._manager(target, draft).update_weights_from_distributed(req)

        self.assertTrue(output.success)
        target.weight_updater.receive_weights_from_distributed.assert_called_once_with(
            names=req.names,
            dtypes=req.dtypes,
            shapes=req.shapes,
            group_name=req.group_name,
            load_format=req.load_format,
        )
        target.weight_updater.load_weights_from_distributed.assert_called_once_with(
            weights
        )
        draft.weight_updater.load_weights_from_distributed.assert_called_once_with(
            weights
        )
        draft.weight_updater.receive_weights_from_distributed.assert_not_called()

    def test_end_runs_post_load_on_both_when_load_was_bypassed(self):
        """A P2P/RDMA session never calls load_weights, so end must run post_load_weights."""
        target, draft = _runner(), _runner()
        manager = self._manager(target, draft)

        output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertTrue(output.success)
        for runner in (target, draft):
            runner.weight_updater.end_weight_update.assert_called_once_with(
                run_post_load=True
            )
        self.assertIsNone(manager._session)

    def test_end_reports_an_incomplete_update_and_closes_the_session(self):
        """A fused param whose other half never arrived keeps old values; the caller must hear it."""
        target, draft = _runner(), _runner()
        draft.weight_updater.end_weight_update.return_value = "only one half"
        manager = self._manager(target, draft)

        output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertFalse(output.success)
        self.assertEqual(output.message, "draft: only one half")
        target.weight_updater.end_weight_update.assert_called_once()
        self.assertIsNone(manager._session)

    def test_end_reports_other_ranks_incomplete_update_once(self):
        """Only one rank of the group replies: halves left unpaired on its peers fail its reply, named once."""
        manager = self._manager(_runner())

        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
            return_value=[None, "target: only one half", "target: only one half"],
        ):
            output = manager.end_weight_update(EndWeightUpdateReqInput())

        self.assertFalse(output.success)
        self.assertEqual(output.message, "target: only one half")
        self.assertIsNone(manager._session)

    def test_session_selector_confines_begin_and_end_to_selected_runners(self):
        """end finalizing a runner begin never restored would repack unrestored weights."""
        target, draft = _runner(), _runner()
        manager = self._manager(target, draft, session=False)

        manager.begin_weight_update(BeginWeightUpdateReqInput(selector="draft"))
        manager.end_weight_update(EndWeightUpdateReqInput())

        target.weight_updater.begin_weight_update.assert_not_called()
        target.weight_updater.end_weight_update.assert_not_called()
        draft.weight_updater.begin_weight_update.assert_called_once_with()
        draft.weight_updater.end_weight_update.assert_called_once()

    def test_end_without_session_is_rejected(self):
        """Finalizing runners begin never restored would repack weights twice."""
        target = _runner()

        output = self._manager(target, session=False).end_weight_update(
            EndWeightUpdateReqInput()
        )

        self.assertFalse(output.success)
        self.assertIn("begin_weight_update", output.message)
        target.weight_updater.end_weight_update.assert_not_called()

    def test_update_without_session_is_rejected_without_loading(self):
        """A caller that skips begin gets an error back instead of crashing the scheduler."""
        target = _runner()

        output = self._manager(target, session=False).update_weights_from_distributed(
            _request()
        )

        self.assertFalse(output.success)
        self.assertIn("begin_weight_update", output.message)
        target.weight_updater.receive_weights_from_distributed.assert_not_called()


class TestPluginWeightUpdate(_WeightUpdaterManagerTestBase):
    def setUp(self):
        super().setUp()
        self.flushes = []

    def _manager_serving(self, handlers, *, target=None, draft=None, session=True):
        manager = self._manager(target or _runner(), draft, session=session)
        manager.flush_cache = lambda **kwargs: self.flushes.append(kwargs) or True
        platform = patch(
            "sglang.srt.managers.scheduler_components.weight_updater.current_platform",
            SimpleNamespace(get_weight_update_handlers=lambda: handlers),
        )
        platform.start()
        self.addCleanup(platform.stop)
        return manager

    def test_received_tensors_load_into_every_selected_runner(self):
        """Like update_weights_from_distributed: the transport receives, the core loads target and draft."""
        weights = [("w", object())]
        target, draft = _runner(), _runner()
        manager = self._manager_serving(
            {"ici": lambda *, context, payload: weights}, target=target, draft=draft
        )

        output = manager.plugin_weight_update(
            PluginWeightUpdateReqInput(handler="ici", weight_version="3")
        )

        self.assertTrue(output.success)
        self.assertEqual(output.received_tensor_counts, [1])
        target.weight_updater.load_weights_from_distributed.assert_called_once_with(
            weights
        )
        draft.weight_updater.load_weights_from_distributed.assert_called_once_with(
            weights
        )
        self.assertEqual(self.recorded, ["3"])
        self.assertEqual(len(self.flushes), 1)

    def test_end_runs_post_load_only_after_writes_that_bypassed_load_weights(self):
        """A transport that writes parameters itself returns no tensors, like p2p peer writes."""
        for received, run_post_load in (([("w", object())], False), ([], True)):
            with self.subTest(received=received):
                target = _runner()
                manager = self._manager_serving(
                    {"ici": lambda *, context, payload: received}, target=target
                )
                manager.plugin_weight_update(PluginWeightUpdateReqInput(handler="ici"))
                manager.end_weight_update(EndWeightUpdateReqInput())

                target.weight_updater.end_weight_update.assert_called_once_with(
                    run_post_load=run_post_load
                )

    def test_a_failed_receive_loads_nothing_on_its_rank_and_keeps_the_cache_and_version(
        self,
    ):
        """A rank that failed to receive loads nothing; the request fails and the old KV and version stay."""

        def broken(*, context, payload):
            raise ValueError("no receive buffers")

        target = _runner()
        output = self._manager_serving(
            {"ici": broken}, target=target
        ).plugin_weight_update(
            PluginWeightUpdateReqInput(handler="ici", weight_version="3")
        )

        self.assertFalse(output.success)
        self.assertIn("no receive buffers", output.message)
        target.weight_updater.load_weights_from_distributed.assert_not_called()
        self.assertEqual((self.flushes, self.recorded), ([], []))

    def test_rank_0_reports_another_ranks_failure_from_the_gather(self):
        """Only rank 0 replies: a failure gathered from rank 1 fails the request after rank 0 loaded."""
        gathered = [(1, None), (0, "TP rank 1: no receive buffers")]
        target = _runner()
        manager = self._manager_serving(
            {"ici": lambda *, context, payload: [("w", object())]}, target=target
        )

        with (
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda outputs, obj, group: outputs.__setitem__(
                    slice(None), gathered
                ),
            ),
            get_parallel().override(tp_rank=0, tp_size=2),
        ):
            output = manager.plugin_weight_update(
                PluginWeightUpdateReqInput(handler="ici", weight_version="3")
            )

        self.assertFalse(output.success)
        self.assertIn("TP rank 1", output.message)
        self.assertIn("other TP ranks have loaded", output.message)
        self.assertEqual(output.received_tensor_counts, [])
        target.weight_updater.load_weights_from_distributed.assert_called_once()
        self.assertEqual((self.flushes, self.recorded), ([], []))

    def test_a_runner_that_rejects_loads_fails_the_request_before_the_transport_runs(
        self,
    ):
        """The weight-cache and derived-weight guards cover direct writes too, so they run first."""
        called = []
        target = _runner()
        target.weight_updater.load_rejection.return_value = (
            "[weight_cache] plugin_weight_update is not supported"
        )

        output = self._manager_serving(
            {"ici": lambda *, context, payload: called.append(1) or []}, target=target
        ).plugin_weight_update(PluginWeightUpdateReqInput(handler="ici"))

        self.assertFalse(output.success)
        self.assertIn("weight_cache", output.message)
        self.assertEqual(called, [])

    def test_transport_state_persists_across_calls(self):
        """A transport that registers buffers in one call must find them in the next."""

        def receive(*, context, payload):
            context.state.setdefault("calls", 0)
            context.state["calls"] += 1
            return []

        manager = self._manager_serving({"ici": receive})
        for _ in range(2):
            manager.plugin_weight_update(PluginWeightUpdateReqInput(handler="ici"))

        self.assertEqual(manager._plugin_state["calls"], 2)

    def test_requests_outside_a_session_or_for_unknown_handlers_are_rejected(self):
        """A caller that skips begin, or names a missing transport, gets an error, not a crash."""
        called = []
        handlers = {"ici": lambda *, context, payload: called.append(1) or []}

        outside = self._manager_serving(handlers, session=False).plugin_weight_update(
            PluginWeightUpdateReqInput(handler="ici")
        )
        unknown = self._manager_serving(handlers).plugin_weight_update(
            PluginWeightUpdateReqInput(handler="nccl")
        )

        self.assertFalse(outside.success)
        self.assertIn("begin_weight_update", outside.message)
        self.assertFalse(unknown.success)
        self.assertIn("nccl", unknown.message)
        self.assertEqual(called, [])


class TestReleaseMemoryRefusal(_WeightUpdaterManagerTestBase):
    def test_an_idle_rank_refuses_when_a_tp_peer_is_busy(self):
        """A rank that released alone would wait forever in the group barrier."""
        manager = self._manager(Mock(), session=False)
        manager.scheduler = None
        manager.memory_saver_adapter = Mock()

        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
            return_value=[True, False],
        ):
            output = manager.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=["cuda_graph"])
            )

        self.assertFalse(output.success)
        manager.memory_saver_adapter.pause.assert_not_called()


class TestResumeMemoryOccupation(_WeightUpdaterManagerTestBase):
    def test_kv_resume_restores_padding(self):
        with torch.inference_mode():
            req_to_token = torch.tensor([[0, 0], [11, 11]], dtype=torch.int32)

        def resume(tag):
            # Simulate remapping without preserving the padding row.
            with torch.inference_mode():
                req_to_token[0].fill_(123)

        target = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token)
        )
        manager = self._manager(target, session=False)
        manager.scheduler = None
        manager.memory_saver_adapter = SimpleNamespace(enabled=True, resume=resume)
        manager.offload_tags.add("kv_cache")
        manager.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=["kv_cache"])
        )

        self.assertEqual(req_to_token.tolist(), [[0, 0], [11, 11]])


class TestRepeatedMemoryOccupationRequests(_WeightUpdaterManagerTestBase):
    def test_a_failed_release_retries_only_unreleased_tags(self):
        """A tag released before a later tag failed is not released again on retry."""
        manager = self._manager(Mock(), session=False)
        manager.scheduler = None
        manager.memory_saver_adapter = Mock()
        manager.memory_saver_adapter.pause.side_effect = [None, RuntimeError, None]
        manager.flush_cache = Mock()
        request = ReleaseMemoryOccupationReqInput(tags=["kv_cache", "cuda_graph"])

        with (
            patch("torch.distributed.all_reduce"),
            patch("torch.distributed.barrier"),
            patch("torch.get_device_module"),
        ):
            with self.assertRaises(RuntimeError):
                manager.release_memory_occupation(request)
            manager.release_memory_occupation(request)

        self.assertEqual(
            [c.args[0] for c in manager.memory_saver_adapter.pause.call_args_list],
            ["kv_cache", "cuda_graph", "cuda_graph"],
        )
        self.assertEqual(manager.offload_tags, {"kv_cache", "cuda_graph"})

    def test_a_failed_resume_retries_only_released_tags(self):
        """A tag resumed before a later tag failed is not resumed again on retry."""
        with torch.inference_mode():
            req_to_token = torch.tensor([[123, 123], [11, 11]], dtype=torch.int32)
        target = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token)
        )
        manager = self._manager(target, session=False)
        manager.scheduler = None
        manager.memory_saver_adapter = Mock(enabled=True)
        manager.memory_saver_adapter.resume.side_effect = [None, RuntimeError, None]
        manager.offload_tags.update({"kv_cache", "cuda_graph"})
        request = ResumeMemoryOccupationReqInput(tags=["kv_cache", "cuda_graph"])

        with self.assertRaises(RuntimeError):
            manager.resume_memory_occupation(request)
        self.assertEqual(manager.offload_tags, {"kv_cache"})
        self.assertEqual(req_to_token.tolist(), [[123, 123], [11, 11]])
        manager.resume_memory_occupation(request)

        self.assertEqual(
            [c.args[0] for c in manager.memory_saver_adapter.resume.call_args_list],
            ["cuda_graph", "kv_cache", "kv_cache"],
        )
        self.assertEqual(manager.offload_tags, set())
        self.assertEqual(req_to_token.tolist(), [[0, 0], [11, 11]])


class _RecordingStream:
    """Stands in for a device stream; records the cross-stream waits enqueued on it."""

    def __init__(self, name: str, log: list):
        self.name = name
        self.log = log

    def wait_stream(self, stream: "_RecordingStream") -> None:
        self.log.append(f"{self.name} waits for {stream.name}")


class TestWeightWritesWaitForLaunchedForward(_WeightUpdaterManagerTestBase):
    def setUp(self):
        super().setUp()

        def transport(*, context, payload):
            self.log.append("write transport")
            return [("w", object())]

        platform = patch(
            "sglang.srt.managers.scheduler_components.weight_updater.current_platform",
            SimpleNamespace(get_weight_update_handlers=lambda: {"ici": transport}),
        )
        platform.start()
        self.addCleanup(platform.stop)
        self.log = []

    def _overlap_manager(self, *, session):
        def record_write(name):
            return lambda *args, **kwargs: self.log.append(f"write {name}") or DEFAULT

        target = _runner()
        for name in (
            "begin_weight_update",
            "end_weight_update",
            "update_weights_from_disk",
            "update_weights_from_tensor",
            "update_weights_from_ipc",
            "load_weights_from_distributed",
        ):
            getattr(target.weight_updater, name).side_effect = record_write(name)
        manager = self._manager(target, session=session)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.schedule_stream = _RecordingStream("schedule", self.log)
        scheduler.forward_stream = _RecordingStream("forward", self.log)
        scheduler.record_weight_version_change = lambda new_version: None
        # static pools, and no HiCache storage attached
        scheduler.token_to_kv_pool_allocator = SimpleNamespace(storage=None)
        scheduler.enable_hicache_storage = False
        manager.scheduler = scheduler
        return manager

    def test_weight_writes_wait_for_the_forward_launched_before_the_update(self):
        """An in_place pause can leave the last launched forward reading the weights;
        every update path must order its weight writes after that whole forward."""
        calls = {
            "begin": (
                False,
                lambda m: m.begin_weight_update(BeginWeightUpdateReqInput()),
            ),
            "end": (True, lambda m: m.end_weight_update(EndWeightUpdateReqInput())),
            "disk": (False, lambda m: m.update_weights_from_disk(_request())),
            "ipc": (False, lambda m: m.update_weights_from_ipc(_request())),
            "tensor": (True, lambda m: m.update_weights_from_tensor(_request())),
            "distributed": (
                True,
                lambda m: m.update_weights_from_distributed(_request()),
            ),
            "plugin": (
                True,
                lambda m: m.plugin_weight_update(
                    PluginWeightUpdateReqInput(handler="ici")
                ),
            ),
        }
        for path, (session, call) in calls.items():
            with self.subTest(path=path):
                self.log.clear()

                output = call(self._overlap_manager(session=session))

                self.assertTrue(output.success)
                writes = [i for i, e in enumerate(self.log) if e.startswith("write")]
                self.assertTrue(writes, f"{path} wrote no weights")
                self.assertIn("schedule waits for forward", self.log[: writes[0]])


class TestPluginWeightUpdateReply(CustomTestCase):
    def test_attention_dp_leaders_replies_merge_like_the_distributed_route(self):
        """Under attention DP the tokenizer gets one reply per leader; one failure fails the request."""
        ok = PluginWeightUpdateReqOutput(
            success=True, message="Success", received_tensor_counts=[3, 3]
        )
        failed = PluginWeightUpdateReqOutput(
            success=False, message="TP rank 1: no receive buffers"
        )

        merged_ok = PluginWeightUpdateReqOutput.merged([ok, ok])
        merged_failed = PluginWeightUpdateReqOutput.merged([ok, failed])

        self.assertEqual(
            (merged_ok.success, merged_ok.received_tensor_counts), (True, [3, 3])
        )
        self.assertFalse(merged_failed.success)
        self.assertIn("no receive buffers", merged_failed.message)
        self.assertEqual(merged_failed.received_tensor_counts, [])


if __name__ == "__main__":
    unittest.main()
