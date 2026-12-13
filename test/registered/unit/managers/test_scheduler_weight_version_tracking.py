import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, Mock, patch

import torch
from torch import nn

from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    PluginWeightUpdateReqInput,
    PluginWeightUpdateReqOutput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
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
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv_weight_version_tracker import (
    KvWeightVersionRecord,
    KvWeightVersionTracker,
)
from sglang.srt.mem_cache.utils import storage_namespace_seed
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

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
            "rid": "update-request",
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
        override = get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        epoch = get_flags().storage.override(
            weight_epoch=None, needs_flush=False, needs_weight_retry=False
        )
        epoch.__enter__()
        self.addCleanup(epoch.__exit__, None, None, None)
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
                pause_state=SimpleNamespace(paused=False),
                record_weight_version_change=lambda new_version: self.recorded.append(
                    new_version
                ),
                wait_for_launched_forward=lambda: None,
                tree_cache=None,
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

    def test_each_successful_update_moves_the_storage_epoch(self):
        """Storage written before a weight update must not be read back after it."""
        manager = self._manager(_runner(), session=False)
        epochs = []
        for _ in range(2):
            self.assertTrue(manager.update_weights_from_disk(_request()).success)
            epochs.append(get_flags().storage.weight_epoch)
        self.assertNotIn(None, epochs)
        self.assertEqual(len(set(epochs)), 2)

    def test_unversioned_updates_separate_restarted_workers(self):
        """Two workers can both perform update number one against the same L3."""
        epochs = []
        for rid in ("first-update", "other-update", "first-update"):
            manager = self._manager(_runner(), session=False)
            self.assertTrue(
                manager.update_weights_from_disk(
                    _request(rid=rid, weight_version=None)
                ).success
            )
            epochs.append(get_flags().storage.weight_epoch)
        self.assertNotEqual(epochs[0], epochs[1])
        self.assertEqual(epochs[0], epochs[2])

    def test_disk_retry_invalidates_the_previous_cache(self):
        """A retry that loads the new checkpoint must flush the old checkpoint's KV."""
        from sglang.srt.model_executor.model_runner_components import weight_updater

        loader = Mock(spec=weight_updater.DefaultModelLoader)
        loader.load_weights_and_postprocess.side_effect = [OSError("short read"), None]
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=SimpleNamespace(
                model_path="old", revision=None, dtype=torch.float32
            ),
            custom_weight_loaders={},
            get_model=Mock(return_value=nn.Linear(1, 1)),
            update_model_fields=Mock(),
            recapture_cuda_graph=Mock(),
            get_model_runner=Mock(),
        )
        manager = self._manager(SimpleNamespace(weight_updater=updater), session=False)
        manager.flush_cache = Mock(return_value=True)
        with (
            patch.object(weight_updater, "get_model_loader", return_value=loader),
            patch.object(weight_updater, "get_available_gpu_memory", return_value=1.0),
        ):
            output = manager.update_weights_from_disk(_request(model_path="new"))
        self.assertTrue(output.success, output.message)
        updater.update_model_fields.assert_called_once()
        manager.flush_cache.assert_called_once()
        self.assertIsNotNone(get_flags().storage.weight_epoch)

    def test_retry_uses_the_same_epoch_after_one_rank_fails(self):
        """Two ranks that retry together must agree even if only one failed."""
        epochs = []
        for first in ((False, "iterator unavailable"), (True, "ok")):
            runner = _runner()
            runner.weight_updater.update_weights_from_disk.side_effect = [
                first,
                (True, "ok"),
            ]
            manager = self._manager(runner, session=False)
            manager.update_weights_from_disk(_request())
            self.assertTrue(manager.update_weights_from_disk(_request()).success)
            epochs.append(get_flags().storage.weight_epoch)
        self.assertEqual(epochs[0], epochs[1])

    def test_another_ranks_load_failure_fails_the_disk_update(self):
        """The replying rank can find a checkpoint that a peer cannot open."""
        manager = self._manager(_runner(), session=False)
        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
            side_effect=lambda local: [local, (False, True)],
        ):
            output = manager.update_weights_from_disk(_request())
        self.assertFalse(output.success)
        self.assertIn("another rank", output.message)

    def test_tp_partial_load_invalidates_every_rank_before_reporting_failure(self):
        for path in ("disk", "ipc", "distributed", "tensor"):
            for local_ok in (False, True):
                with (
                    self.subTest(path=path, local_ok=local_ok),
                    get_parallel().override(tp_size=2),
                    get_flags().storage.override(weight_epoch="old", needs_flush=False),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                        side_effect=lambda local: (
                            [local, (not local_ok, not local_ok)]
                            if isinstance(local, tuple)
                            else [local, True]
                        ),
                    ),
                ):
                    manager = self._manager(_runner((local_ok, "rank result")))
                    manager.flush_cache = Mock(return_value=True)
                    update = {
                        "disk": manager.update_weights_from_disk,
                        "ipc": manager.update_weights_from_ipc,
                        "distributed": manager.update_weights_from_distributed,
                        "tensor": manager.update_weights_from_tensor,
                    }[path]
                    self.recorded.clear()
                    result = update(_request())
                    self.assertFalse(result.success)
                    manager.flush_cache.assert_called_once()
                    self.assertNotEqual(get_flags().storage.weight_epoch, "old")
                    self.assertEqual(
                        manager._session.loaded_weights,
                        local_ok and path in ("distributed", "tensor"),
                    )
                    self.assertEqual(self.recorded, [])

    def test_tp_busy_peer_defers_flush_before_the_local_tree_is_reset(self):
        manager = self._manager(_runner(), session=False)
        manager.scheduler.pause_state.paused = True
        manager.is_fully_idle = Mock(return_value=True)
        manager.flush_cache = Mock(return_value=True)
        with (
            get_parallel().override(tp_size=2),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda local: [
                    local,
                    local if isinstance(local, tuple) else False,
                ],
            ),
        ):
            result = manager.update_weights_from_disk(_request())
        self.assertFalse(result.success)
        self.assertIn("/flush_cache", result.message)
        manager.flush_cache.assert_not_called()
        manager.is_fully_idle.assert_called_once_with(ignore_waiting=True)
        self.assertTrue(get_flags().storage.needs_flush)

    def test_partial_update_preserves_the_other_runners_identity(self):
        """A shared draft version must not merge KV from different targets."""

        def update(target_id, draft_version):
            manager = self._manager(_runner(), _runner())
            for request in (
                _request(selector="target", rid=target_id, weight_version=None),
                _request(selector="draft", weight_version=draft_version),
            ):
                self.assertTrue(
                    manager.update_weights_from_distributed(request).success
                )
            return get_flags().storage.weight_epoch

        first = update("target-a", "draft-v1")
        self.assertNotEqual(first, update("target-b", "draft-v1"))
        self.assertNotEqual(first, update("target-a", "draft-v2"))
        self.assertEqual(first, update("target-a", "draft-v1"))

    def test_failed_update_keeps_the_storage_epoch(self):
        """A failed weight update must keep the current storage keys readable."""
        manager = self._manager(_runner((False, "boom")), session=False)
        self.assertFalse(manager.update_weights_from_disk(_request()).success)
        self.assertIsNone(get_flags().storage.weight_epoch)

    def test_target_update_with_failed_draft_moves_the_storage_epoch(self):
        """A target weight update must move the storage keys even if the draft update fails."""
        manager = self._manager(_runner(), _runner((False, "boom")))
        for update in (
            manager.update_weights_from_disk,
            manager.update_weights_from_ipc,
            manager.update_weights_from_distributed,
            manager.update_weights_from_tensor,
        ):
            with (
                self.subTest(update=update.__name__),
                get_flags().storage.override(weight_epoch="v1"),
            ):
                previous = storage_namespace_seed(None, None)
                manager.flush_cache = Mock(return_value=False)
                result = update(_request())
                self.assertFalse(result.success)
                self.assertIn("boom", result.message)
                manager.flush_cache.assert_called_once()
                self.assertIsNotNone(get_flags().storage.weight_epoch)
                self.assertNotEqual(previous, storage_namespace_seed(None, None))
                self.assertEqual(self.recorded, [])

    def test_session_without_loads_moves_the_storage_epoch(self):
        """Storage written before a P2P weight write must not be read back after it."""
        manager = self._manager(_runner())
        manager.flush_cache = Mock(return_value=True)
        self.assertTrue(
            manager.end_weight_update(EndWeightUpdateReqInput(rid="end")).success
        )
        self.assertIsNotNone(get_flags().storage.weight_epoch)
        manager.flush_cache.assert_called_once_with(empty_cache=False)

    def test_direct_write_reports_a_refused_flush(self):
        """End must not report success when the old prefix is still reachable."""
        manager = self._manager(_runner())
        manager.flush_cache = Mock(return_value=False)
        output = manager.end_weight_update(EndWeightUpdateReqInput(rid="end"))
        self.assertFalse(output.success)
        self.assertIn("/flush_cache", output.message)
        self.assertIsNotNone(get_flags().storage.weight_epoch)

    def test_update_without_flush_reports_a_peer_load_failure(self):
        """A missing shard on another rank must fail the update even without a reset."""
        manager = self._manager(_runner(), session=False)
        manager.flush_cache = Mock(side_effect=AssertionError("unexpected flush"))
        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
            side_effect=lambda local: [local, (False, True)],
        ):
            output = manager.update_weights_from_disk(_request(flush_cache=False))
        self.assertFalse(output.success)
        self.assertIn("another rank", output.message)
        self.assertIsNotNone(get_flags().storage.weight_epoch)

    def test_pp_weight_update_waits_for_the_load_vote(self):
        """Resetting one stage while a peer is busy can strand a storage worker."""
        for direct, idle, local_ok, peer_ok, flush in (
            (True, False, True, True, True),
            (True, True, True, True, True),
            (True, True, True, False, False),
            (True, True, False, True, False),
            (False, False, True, True, True),
            (False, True, True, True, True),
            (False, False, False, True, True),
            (False, True, False, True, True),
            (False, True, False, True, False),
            (False, True, True, False, True),
            (False, False, True, False, False),
            (False, False, True, True, False),
        ):
            with (
                self.subTest(
                    direct=direct, idle=idle, local=local_ok, peer=peer_ok, flush=flush
                ),
                get_parallel().override(pp_size=2, attn_tp_rank=0, attn_cp_rank=0),
                get_flags().storage.override(
                    weight_epoch=None, needs_flush=False, needs_weight_retry=False
                ),
            ):
                runner = (
                    _runner() if local_ok else _runner((False, "missing checkpoint"))
                )
                manager = self._manager(runner, session=direct)
                if direct and not local_ok:
                    runner.weight_updater.end_weight_update.return_value = (
                        "missing checkpoint"
                    )
                scheduler = manager.scheduler
                scheduler.pp_group = SimpleNamespace(is_first_rank=True)
                scheduler.send_control_output = Mock()

                def reset(**kwargs):
                    self.assertTrue(get_flags().storage.needs_flush)
                    get_flags().storage.needs_flush = False
                    return True

                scheduler.flush_cache = manager.flush_cache = Mock(side_effect=reset)
                scheduler.pause_state = SimpleNamespace(paused=flush)
                scheduler._pp_flush_idle = lambda: False

                def vote(values, *, across_stages=False):
                    if not across_stages:
                        return values
                    if len(values) == 1:
                        return [values[0] and idle]
                    peer_unchanged = peer_ok if direct and not flush else not peer_ok
                    peer = (not flush or idle, peer_ok, peer_unchanged)
                    return [a and b for a, b in zip(values, peer, strict=True)]

                scheduler._pp_flush_vote = vote
                scheduler._pp_deferred_controls = ()
                scheduler.defer_pp_control = Scheduler.defer_pp_control.__get__(
                    scheduler
                )
                if direct:
                    if not flush:
                        # A bucket was already loaded. Only post-load work remains.
                        manager._update_attempts += 1
                    req = EndWeightUpdateReqInput(rid="end")
                    self.assertIsNone(manager.end_weight_update(req))
                else:
                    req = _request(torch_empty_cache=True, flush_cache=flush)
                    self.assertIsNone(manager.update_weights_from_disk(req))
                # PP0's pending backup finishes after the request is relayed.
                scheduler._pp_flush_idle = lambda: True
                scheduler.flush_cache.assert_not_called()
                scheduler.send_control_output.assert_not_called()

                Scheduler._pp_run_deferred_controls(scheduler)
                if idle and flush:
                    scheduler.flush_cache.assert_called_once_with(
                        empty_cache=not direct, pp_all_idle=True
                    )
                else:
                    scheduler.flush_cache.assert_not_called()
                    if not direct and (local_ok or peer_ok):
                        self.assertTrue(get_flags().storage.needs_flush)
                    if direct and not flush and not (local_ok and peer_ok):
                        self.assertTrue(get_flags().storage.needs_weight_retry)
                        self.assertTrue(get_flags().storage.needs_flush)
                reply, answered = scheduler.send_control_output.call_args.args
                self.assertIs(answered, req)
                self.assertEqual(
                    reply.success, (idle or not flush) and local_ok and peer_ok
                )
                if not local_ok:
                    self.assertIn("missing checkpoint", reply.message)
                elif not peer_ok:
                    self.assertIn("another rank", reply.message)
                elif flush and not idle:
                    self.assertIn("/flush_cache", reply.message)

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

        output = manager.end_weight_update(EndWeightUpdateReqInput(rid="end"))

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

    def test_incomplete_end_keeps_storage_blocked_after_a_successful_bucket(self):
        target = _runner()
        manager = self._manager(target)
        self.assertTrue(manager.update_weights_from_distributed(_request()).success)
        get_flags().storage.needs_flush = False
        target.weight_updater.end_weight_update.return_value = "only one half"
        self.assertFalse(manager.end_weight_update(EndWeightUpdateReqInput()).success)
        self.assertTrue(get_flags().storage.needs_weight_retry)
        self.assertTrue(get_flags().storage.needs_flush)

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
        manager.end_weight_update(EndWeightUpdateReqInput(rid="end"))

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

    def test_failed_draft_after_plugin_target_load_invalidates_kv(self):
        """A transport can update the target before its draft rejects the bucket."""
        manager = self._manager_serving(
            {"ici": lambda *, context, payload: [("w", object())]},
            draft=_runner((False, "bad draft")),
        )
        output = manager.plugin_weight_update(
            PluginWeightUpdateReqInput(handler="ici", weight_version="3")
        )
        self.assertFalse(output.success)
        self.assertIn("bad draft", output.message)
        self.assertIsNotNone(get_flags().storage.weight_epoch)
        self.assertEqual(len(self.flushes), 1)
        self.assertEqual(self.recorded, [])

    def test_end_runs_post_load_only_after_writes_that_bypassed_load_weights(self):
        """A transport that writes parameters itself returns no tensors, like p2p peer writes."""
        for received, run_post_load in (([("w", object())], False), ([], True)):
            with self.subTest(received=received):
                target = _runner()
                manager = self._manager_serving(
                    {"ici": lambda *, context, payload: received}, target=target
                )
                manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(handler="ici", weight_version="v2")
                )
                published_epoch = get_flags().storage.weight_epoch
                flushes = len(self.flushes)
                manager.end_weight_update(EndWeightUpdateReqInput())

                self.assertEqual(len(self.flushes), flushes)
                self.assertEqual(get_flags().storage.weight_epoch, published_epoch)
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
        gathered = [(1, None, True), (0, "TP rank 1: no receive buffers", False)]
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
        self.assertEqual(len(self.flushes), 1)
        self.assertEqual(self.recorded, [])
        self.assertIsNotNone(get_flags().storage.weight_epoch)

    def test_plugin_partial_draft_write_invalidates_the_draft_epoch(self):
        manager = self._manager_serving(
            {"ici": lambda *, context, payload: [("w", object())]}, draft=_runner()
        )
        with (
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda outputs, obj, group: outputs.__setitem__(
                    slice(None), [obj, (0, "peer failed", False)]
                ),
            ),
            get_parallel().override(tp_size=2),
        ):
            result = manager.plugin_weight_update(
                PluginWeightUpdateReqInput(
                    handler="ici", weight_version="3", selector="draft"
                )
            )
        self.assertFalse(result.success)
        self.assertEqual(len(self.flushes), 1)
        self.assertEqual(set(manager._runner_epochs), {"draft"})
        self.assertEqual(self.recorded, [])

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
        for rid in ("first", "second"):
            manager.plugin_weight_update(
                PluginWeightUpdateReqInput(handler="ici", rid=rid)
            )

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
        scheduler.tree_cache = None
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
            "end": (
                True,
                lambda m: m.end_weight_update(EndWeightUpdateReqInput(rid="end")),
            ),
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
                    PluginWeightUpdateReqInput(handler="ici", rid="plugin")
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
