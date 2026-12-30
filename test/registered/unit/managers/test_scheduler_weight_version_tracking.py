import unittest
from concurrent.futures import Future
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, Mock, patch

import torch
from torch import nn

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.distributed.communication_op import control_request_all_gather_object
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    PauseGenerationReqInput,
    PluginWeightUpdateReqInput,
    PluginWeightUpdateReqOutput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import weight_updater as updater
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv_weight_version_tracker import (
    KvWeightVersionRecord,
    KvWeightVersionTracker,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components import (
    weight_updater as runner_updater,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import torch_memory_saver_adapter as saver
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestSchedulerBatchWeightVersion(CustomTestCase):
    def _processor(self) -> SchedulerBatchResultProcessor:
        enter_scope(self, published_topology())
        tree_cache = SimpleNamespace(
            lease_checkpoint_state_slots=lambda reqs: nullcontext(),
            supports_swa=lambda: False,
            supports_prefix_sharing=lambda: False,
        )
        processor = SchedulerBatchResultProcessor(
            is_generation=True,
            model_config=SimpleNamespace(
                think_end_ids=None,
                think_end_lookahead_id=None,
                self_opened_think_start_ids=None,
                think_start_ids=None,
                think_implicit_end_ids=None,
                request_selectable_think_end_id_sequences=None,
            ),
            token_to_kv_pool_allocator=MagicMock(),
            tree_cache=tree_cache,
            hisparse_coordinator=None,
            req_to_token_pool=None,
            kv_weight_version_tracker=KvWeightVersionTracker(
                num_slots=8,
                device="cpu",
                req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[3]])),
            ),
            decode_offload_manager=None,
            metrics_collector=None,
            metrics_reporter=MagicMock(),
            tp_worker=MagicMock(),
            spec_worker=None,
            logprob_result_processor=None,
            output_streamer=MagicMock(),
            beam_coordinator=MagicMock(),
            request_retirer=release_only_retirer(tree_cache=tree_cache),
            abort_request=lambda *args, **kwargs: None,
            still_in_batch=lambda req: True,
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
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
        return processor

    def _batch(self) -> ScheduleBatch:
        batch = ScheduleBatch(
            reqs=[],
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.tensor([3], dtype=torch.int64),
        )
        # A launched step, as process_batch_result expects.
        batch.add_inflight_step()
        return batch

    def test_result_copy_finishes_before_slot_indices_are_consumed(self) -> None:
        """Pending slot copies complete before the tracker reads their contents."""
        processor = self._processor()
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

        processor.process_batch_result_prefill(batch, result)

        spans = processor.kv_weight_version_tracker._lookup_spans(torch.tensor([3]))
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
        override = get_parallel().override(
            tp_rank=0,
            tp_size=1,
            dp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_dp_enabled=False,
            tp_group=SimpleNamespace(cpu_group=None, device_group=None),
        )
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
            spec_worker=(
                None
                if draft is None
                else SimpleNamespace(
                    weight_update_runners=lambda: [("draft", draft)],
                    refresh_weight_copies=lambda: None,
                    draft_weight_update_error=None,
                )
            ),
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                pause_state=PauseState(),
                record_weight_version_change=lambda new_version: self.recorded.append(
                    new_version
                ),
                wait_for_launched_forward=lambda: None,
                emit_graph_memory_usage=lambda: None,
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


class TestDerivedDraftWeightDirectWrite(_WeightUpdaterManagerTestBase):
    """Derived draft weights (such as a DFlash2 draft's hot lm_head rows)
    cannot be updated draft-only via direct writes."""

    def test_draft_only_direct_write_of_a_derived_weight_is_rejected(self):
        """A direct write the draft derives from the target is dropped and later
        re-derived, so draft-only must fail instead of reporting success."""
        draft = _runner()
        draft.model = nn.Module()
        packed = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
        packed.derived_weight_copy = True
        draft.model.lm_head = nn.Module()
        draft.model.lm_head.weight = packed
        manager = self._manager(_runner(), draft, session=True)
        named = [("lm_head.weight", torch.zeros(2, 2))]
        runners = [("draft", draft)]
        error = manager._derived_copy_write_error(runners, named, "direct", "draft")
        self.assertIn("selector='all'", error)
        # The same write with the target selected is skipped on the draft, not rejected.
        self.assertIsNone(
            manager._derived_copy_write_error(runners, named, "direct", "all")
        )
        # Only direct writes bypass the model's loader.
        self.assertIsNone(
            manager._derived_copy_write_error(runners, named, None, "draft")
        )

    def test_partial_native_write_refreshes_derived_rows_before_cache_flush(self):
        """Failed disk/IPC writes can still change the target; serving after
        cache invalidation must see draft copies of those new weights too."""
        for method in ("update_weights_from_disk", "update_weights_from_ipc"):
            with self.subTest(method=method):
                target = torch.tensor([1.0])
                derived = target.clone()
                runner = _runner()
                manager = self._manager(runner, _runner(), session=False)
                refresh = Mock()
                manager.spec_worker.refresh_weight_copies = refresh
                refresh.side_effect = lambda: derived.copy_(target)
                flushed_rows = []
                manager.flush_cache = lambda **kwargs: (
                    flushed_rows.append(derived.item()) or True
                )

                def load(*args, on_load_start=None, **kwargs):
                    if on_load_start is not None:
                        on_load_start()
                    target.fill_(2.0)
                    return False, "partial load"

                getattr(runner.weight_updater, method).side_effect = load
                result = getattr(manager, method)(_request())
                self.assertFalse(result.success)
                self.assertEqual(target.item(), 2.0)
                self.assertEqual(derived.item(), 2.0)
                self.assertEqual(flushed_rows, [2.0])

    def test_peer_derived_copy_refusal_precedes_local_tensor_write(self):
        """A TP peer's draft owns a target-derived row; every participant must
        refuse before a rank without that derived row installs its payload."""
        draft = _runner()
        draft.model = nn.Module()
        draft.model.lm_head = nn.Module()
        weight = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
        draft.model.lm_head.weight = weight
        manager = self._manager(_runner(), draft, session=True)
        manager.tp_worker.deserialize_own_rank.return_value = [
            ("lm_head.weight", torch.ones(2, 2))
        ]

        def load(**kwargs):
            weight.fill_(2.0)
            return True, "loaded"

        draft.weight_updater.update_weights_from_tensor.side_effect = load
        with (
            get_parallel().override(tp_size=2),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda value: [
                    value,
                    ("peer derived-copy refusal", True)
                    if isinstance(value, tuple)
                    else "peer derived-copy refusal",
                ],
            ),
        ):
            result = manager.update_weights_from_tensor(
                _request(selector="draft", load_format="direct", flush_cache=False)
            )
        self.assertFalse(result.success)
        self.assertIn("peer derived-copy refusal", result.message)
        self.assertEqual(weight.count_nonzero().item(), 0)

    def test_stage_without_a_draft_skips_the_refresh(self):
        manager = self._manager(_runner(), session=False)
        self.assertTrue(manager.update_weights_from_disk(_request()).success)


class TestNativeWeightUpdateAgreement(_WeightUpdaterManagerTestBase):
    def test_weight_writes_discard_held_encoder_rows_when_kv_is_kept(self):
        """A paused video chunk must re-encode after a weight write, including
        partial load failure, even when the caller preserves its KV cache."""
        from sglang.srt.managers import mm_schedule

        self.addCleanup(mm_schedule.drop_held_video_tails)
        for route in ("disk", "ipc", "tensor", "distributed"):
            for success in (False, True):
                with self.subTest(route=route, success=success):
                    mm_schedule.drop_held_video_tails()
                    mm_schedule._held_video_tails["paused"] = (
                        mm_schedule._HeldVideoTail(
                            item_key=b"video",
                            group=0,
                            chunk_start=1,
                            epoch=mm_schedule._held_video_tail_epoch,
                            rows=torch.tensor([[1.0]]),
                        )
                    )
                    runner = _runner((success, "ok" if success else "partial load"))
                    manager = self._manager(
                        runner, session=route in ("tensor", "distributed")
                    )
                    if route == "disk":

                        def load(*args, on_load_start=None, **kwargs):
                            if on_load_start is not None:
                                on_load_start()
                            return success, "ok" if success else "partial load"

                        runner.weight_updater.update_weights_from_disk.side_effect = (
                            load
                        )
                    result = getattr(manager, "update_weights_from_" + route)(
                        _request(flush_cache=False)
                    )
                    self.assertEqual(result.success, success)
                    self.assertIsNone(
                        mm_schedule._take_held_video_tail("paused", b"video", 0, 1)
                    )

    def test_plain_dp_fast_reload_uses_the_replica_world(self):
        """Plain DP replicas have separate WORLDs; a replica can safely
        reload FastSafetensors without joining another replica's loader."""
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                resident = ["old"]
                runner = _runner()
                manager = self._manager(runner, session=False)

                def load(*args, on_load_start=None, **kwargs):
                    if on_load_start is not None:
                        on_load_start()
                    resident[0] = "new"
                    return True, "loaded"

                runner.weight_updater.update_weights_from_disk.side_effect = load
                group = SimpleNamespace(
                    cpu_group=object(), device_group=object(), world_size=tp_size
                )
                with get_parallel().override(
                    tp_size=tp_size,
                    dp_size=2,
                    pp_size=1,
                    attn_dp_enabled=False,
                    num_dp_ranks=2,
                    enable_dp_attention_local_control_broadcast=False,
                    tp_group=group,
                ):
                    result = manager.update_weights_from_disk(
                        _request(load_format="FastSafetensors")
                    )
                self.assertTrue(result.success, result.message)
                self.assertEqual(resident, ["new"])

    _routes = ("disk", "distributed", "tensor", "ipc")

    def test_local_dp_instanttensor_loads_on_the_voting_cohort(self):
        for load_format in (
            "instanttensor",
            "InstantTensor",
            "INSTANTTENSOR",
            "fastsafetensors",
            "FastSafetensors",
            "FASTSAFETENSORS",
        ):
            with self.subTest(load_format=load_format):
                runner = _runner()
                manager = self._manager(runner, session=False)
                group = SimpleNamespace(
                    cpu_group=object(), device_group=object(), world_size=2
                )
                with (
                    get_parallel().override(
                        tp_size=4,
                        attn_dp_enabled=True,
                        attn_dp_size=2,
                        num_dp_ranks=2,
                        enable_dp_attention_local_control_broadcast=True,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.get_online_weight_load_group",
                        return_value=group,
                    ),
                ):
                    result = manager.update_weights_from_disk(
                        _request(load_format=load_format)
                    )
                self.assertTrue(result.success)
                runner.weight_updater.prepare_weights_from_disk.assert_called_once_with(
                    "m", load_format.lower(), load_group=group
                )
                self.assertIs(
                    runner.weight_updater.update_weights_from_disk.call_args.kwargs[
                        "load_group"
                    ],
                    group,
                )
                self.assertIs(
                    runner.weight_updater.update_weights_from_disk.call_args.kwargs[
                        "prepared"
                    ],
                    runner.weight_updater.prepare_weights_from_disk.return_value,
                )

    def test_malformed_distributed_manifest_is_rejected_without_receiving(self):
        # Every rank sees the same invalid manifest before any wire operation;
        # returning that error must leave the server and session usable.
        runner = _runner()
        manager = self._manager(runner)
        runner.weight_updater.receive_weights_from_distributed.side_effect = (
            lambda **kw: runner_updater.WeightUpdater.receive_weights_from_distributed(
                SimpleNamespace(_model_update_group={"g": object()}, device="cpu"), **kw
            )
        )
        request = _request(
            names=["a", "b"], dtypes=["float32", "float32"], shapes=[[1]]
        )
        result = manager.update_weights_from_distributed(request)
        self.assertFalse(result.success)
        self.assertIn("equal lengths", result.message)
        runner.weight_updater.receive_weights_from_distributed.assert_not_called()
        self.assertIsNotNone(manager._session)

    def test_refused_native_bucket_does_not_rescale_existing_weights_on_end(self):
        for native_attempt in (True, False):
            with self.subTest(native_attempt=native_attempt):
                norms = torch.ones(2)
                runner = _runner()

                def end(*, run_post_load):
                    if run_post_load:
                        norms.mul_(2)

                runner.weight_updater.end_weight_update.side_effect = end
                manager = self._manager(runner)
                manager.is_fully_idle = lambda **kwargs: False
                if native_attempt:
                    result = manager.update_weights_from_tensor(_request())
                    self.assertFalse(result.success)
                    runner.weight_updater.update_weights_from_tensor.assert_not_called()
                manager.end_weight_update(EndWeightUpdateReqInput())
                self.assertEqual(
                    norms.tolist(), [1.0, 1.0] if native_attempt else [2.0, 2.0]
                )

    def test_local_attention_dp_recapture_rejects_before_loading(self):
        runner = _runner()
        manager = self._manager(runner, session=False)
        with get_parallel().override(
            tp_size=4,
            attn_dp_enabled=True,
            attn_dp_size=2,
            num_dp_ranks=2,
            enable_dp_attention_local_control_broadcast=True,
        ):
            result = manager.update_weights_from_disk(
                _request(recapture_cuda_graph=True)
            )
        self.assertFalse(result.success)
        runner.weight_updater.update_weights_from_disk.assert_not_called()
        runner.weight_updater.recapture_cuda_graph_if_requested.assert_not_called()

    def test_instanttensor_prerequisites_are_agreed_before_starting_the_iterator(self):
        for failure, load_format in (
            (failure, fmt)
            for failure in ("local", "peer", None)
            for fmt in (
                "instanttensor",
                "InstantTensor",
                "INSTANTTENSOR",
                "fastsafetensors",
                "FastSafetensors",
                "FASTSAFETENSORS",
            )
        ):
            with self.subTest(failure=failure, load_format=load_format):
                runner = _runner()
                manager = self._manager(runner, session=False)
                group = SimpleNamespace(
                    cpu_group=object(), device_group=object(), world_size=2
                )
                plan = object()
                events = []

                def prepare(*args, **kwargs):
                    events.append("prepare")
                    if failure == "local":
                        raise ImportError("missing InstantTensor")
                    return plan

                def load(*args, prepared=None, **kwargs):
                    self.assertIs(prepared, plan)
                    events.append("load")
                    return True, "loaded"

                def gather(value):
                    events.append("agree")
                    error = (
                        "TP rank 1: missing InstantTensor"
                        if failure == "peer" and "prepare" in events
                        else None
                    )
                    return [value, (error, True) if isinstance(value, tuple) else error]

                runner.weight_updater.prepare_weights_from_disk.side_effect = prepare
                runner.weight_updater.update_weights_from_disk.side_effect = load
                with (
                    get_parallel().override(tp_size=2, tp_group=group),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.get_online_weight_load_group",
                        return_value=group,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                        side_effect=gather,
                    ),
                ):
                    result = manager.update_weights_from_disk(
                        _request(load_format=load_format, flush_cache=False)
                    )
                self.assertEqual(result.success, failure is None)
                runner.weight_updater.prepare_weights_from_disk.assert_called_once_with(
                    "m", load_format.lower(), load_group=group
                )
                if failure:
                    self.assertIn("InstantTensor", result.message)
                    runner.weight_updater.update_weights_from_disk.assert_not_called()
                else:
                    self.assertLess(events.index("prepare"), events.index("load"))
                    self.assertIn(
                        "agree",
                        events[events.index("prepare") + 1 : events.index("load")],
                    )

    def test_draft_only_reload_flushes_the_stage_without_a_draft(self):
        """DFLASH owns a draft on one PP stage, but matching prefix caches
        must be invalidated on both stages after a draft-only reload."""
        caches = [["warm-prefix"], ["warm-prefix"]]
        for stage in range(2):
            manager = self._manager(_runner(), _runner() if stage else None)
            manager.flush_cache = lambda stage=stage, **kwargs: (
                not caches[stage].clear()
            )
            with get_parallel().override(pp_size=2):
                result = manager.update_weights_from_tensor(
                    _request(selector="draft", weight_version=None)
                )
            self.assertTrue(result.success)
        self.assertEqual(caches, [[], []])

    def test_receive_allocation_failure_does_not_join_an_outcome_gather(self):
        """A peer can still be in the trainer broadcast when buffer allocation
        fails locally; that failure must reach termination without another vote."""
        manager = self._manager(_runner())
        manager.tp_worker.model_runner.weight_updater.receive_weights_from_distributed.side_effect = torch.OutOfMemoryError(
            "receive buffer allocation failed"
        )
        with (
            get_parallel().override(tp_size=2),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=AssertionError("peer is still in the wire operation"),
            ) as gather,
            self.assertRaisesRegex(torch.OutOfMemoryError, "receive buffer"),
        ):
            manager.update_weights_from_distributed(_request())
        gather.assert_not_called()

    def test_local_native_load_is_not_post_processed_again_after_peer_refusal(self):
        """A native bucket may already apply a non-idempotent post-load hook
        locally before a peer refuses; end must not rescale that model again."""

        class ScalingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.Parameter(torch.ones(2))

            def load_weights(self, weights):
                for _, value in weights:
                    self.norm.data[0] = value[0] * 2

            def post_load_weights(self):
                self.norm.data.mul_(2)

        model = ScalingModel()
        runner = _runner()
        runner.weight_updater = runner_updater.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        manager = self._manager(runner)
        manager.tp_worker.deserialize_own_rank = lambda payload: [
            ("norm.0", torch.tensor([3.0]))
        ]

        def gather(value):
            error = (
                "TP rank 1: native load refused" if model.norm[0].item() == 6 else None
            )
            return (
                [value, (error, True)] if isinstance(value, tuple) else [value, error]
            )

        with (
            get_parallel().override(tp_size=2, pp_size=1, pp_rank=0, tp_rank=0),
            patch.object(
                runner_updater,
                "_unsupported_derived_weight_cache_error",
                return_value=None,
            ),
            patch.object(runner_updater, "assert_weight_cache_inactive"),
            patch.object(runner_updater, "monkey_patch_torch_reductions"),
            patch.object(runner_updater.DefaultModelLoader, "postprocess_weights"),
        ):
            with patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=gather,
            ):
                result = manager.update_weights_from_tensor(_request())
            self.assertFalse(result.success)
            with patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda value: [value],
            ):
                manager.end_weight_update(EndWeightUpdateReqInput())
        self.assertEqual(model.norm.tolist(), [6.0, 1.0])
        self.assertEqual(self.recorded, [])

    def test_refusal_before_loading_does_not_claim_a_cache_flush(self):
        # A preceding PP stage may have loaded; the PP verdict must distinguish
        # this refusal from invalidation that actually ran on this stage.
        for route in ("disk", "tensor"):
            with self.subTest(route=route):
                manager = self._manager(_runner())
                manager.is_fully_idle = lambda **kwargs: False
                manager.flush_cache = Mock(return_value=True)
                result = getattr(manager, f"update_weights_from_{route}")(_request())
                self.assertFalse(result.success)
                self.assertFalse(result.cache_flush_attempted)
                manager.flush_cache.assert_not_called()

    def test_required_flush_readiness_is_agreed_before_loading(self):
        """A HiCache write on one TP rank must refuse the update before
        another rank installs weights or clears its warm prefix cache."""
        runner = _runner()
        manager = self._manager(runner, session=False)
        manager.flush_cache = Mock(return_value=True)
        with (
            get_parallel().override(tp_size=2),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda value: [value, "TP rank 1: HiCache write pending"],
            ),
        ):
            result = manager.update_weights_from_disk(_request())
        self.assertFalse(result.success)
        runner.weight_updater.update_weights_from_disk.assert_not_called()
        manager.flush_cache.assert_not_called()
        self.assertEqual(self.recorded, [])

    def test_flush_readiness_uses_paused_waiting_policy_and_allows_bypass(self):
        for paused, flush_cache in ((False, True), (True, True), (False, False)):
            with self.subTest(paused=paused, flush_cache=flush_cache):
                runner = _runner()
                manager = self._manager(runner)
                manager.scheduler.pause_state = SimpleNamespace(paused=paused)
                manager.is_fully_idle = Mock(
                    side_effect=lambda **kw: kw["ignore_waiting"]
                )
                result = manager.update_weights_from_tensor(
                    _request(flush_cache=flush_cache)
                )
                self.assertEqual(result.success, paused or not flush_cache)
                self.assertEqual(
                    runner.weight_updater.update_weights_from_tensor.call_count,
                    int(paused or not flush_cache),
                )
                if flush_cache:
                    manager.is_fully_idle.assert_called_once_with(ignore_waiting=paused)
                else:
                    manager.is_fully_idle.assert_not_called()

    def test_disk_flush_skips_proven_zero_write_refusals_but_not_partial_loads(self):
        """A rejected empty checkpoint must not abort parked OCR windows.
        A possible write on either TP rank still requires invalidation."""
        for local_started, peer_started in (
            (False, False),
            (True, False),
            (False, True),
        ):
            with self.subTest(local_started=local_started, peer_started=peer_started):
                runner = _runner()
                manager = self._manager(runner, session=False)
                manager.flush_cache = Mock(return_value=True)

                def load(*args, on_load_start=None, **kwargs):
                    if local_started and on_load_start is not None:
                        on_load_start()
                    return False, "checkpoint rejected"

                def gather(value):
                    return (
                        [value, ("peer checkpoint rejected", peer_started)]
                        if isinstance(value, tuple)
                        else [value, None]
                    )

                runner.weight_updater.update_weights_from_disk.side_effect = load
                with (
                    get_parallel().override(tp_size=2),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                        side_effect=gather,
                    ),
                ):
                    result = manager.update_weights_from_disk(_request())
                self.assertFalse(result.success)
                self.assertEqual(
                    manager.flush_cache.call_count, int(local_started or peer_started)
                )

    def test_direct_pipeline_versioned_requests_reject_before_mutating(self):
        """Rust transports bypass the Python frontend's PP version guard."""
        for operation in (
            "update_weights_from_disk",
            "update_weights_from_tensor",
            "begin_weight_update",
        ):
            with self.subTest(operation=operation):
                runner = _runner()
                manager = self._manager(runner, session=False)
                with get_parallel().override(pp_size=2):
                    result = getattr(manager, operation)(
                        BeginWeightUpdateReqInput(weight_version="v2")
                        if operation == "begin_weight_update"
                        else _request()
                    )
                self.assertFalse(result.success)
                self.assertIn("pipeline parallelism", result.message)
                getattr(runner.weight_updater, operation).assert_not_called()
                self.assertIsNone(manager._session)

    def test_disk_load_agreement_precedes_graph_recapture(self):
        """A healthy rank must not enter graph warmup while its peer reports
        a recoverable disk-loader refusal through a different collective."""
        for peer_loaded in (False, True):
            with self.subTest(peer_loaded=peer_loaded):
                events = []
                runner = _runner()

                def load(*args, recapture_cuda_graph=False, **kwargs):
                    events.append("load")
                    if recapture_cuda_graph:
                        raise RuntimeError("graph warmup entered before load agreement")
                    return True, "ok"

                runner.weight_updater.update_weights_from_disk.side_effect = load

                def capture(requested):
                    if requested:
                        self.assertIn("agree", events)
                        events.append("capture")

                runner.weight_updater.recapture_cuda_graph_if_requested.side_effect = (
                    capture
                )

                def agree(value):
                    events.append("agree")
                    return [
                        value,
                        (None if peer_loaded else "peer checkpoint missing", True),
                    ]

                manager = self._manager(runner, session=False)
                with (
                    get_parallel().override(tp_size=2),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                        side_effect=agree,
                    ),
                ):
                    result = manager.update_weights_from_disk(
                        _request(recapture_cuda_graph=True, flush_cache=False)
                    )
                self.assertEqual(result.success, peer_loaded)
                self.assertEqual("capture" in events, peer_loaded)

    def test_rejected_receive_keeps_controls_behind_it_and_work_moving(self):
        """A pending drain must let the late shard finish batch sync, while
        a following pause or group teardown cannot overtake the receive."""
        target = _runner()
        updater = self._manager(target, session=False)
        replies = []
        incoming = [AbortReq()]
        self.assertIs(updater.take_held_control_requests(incoming), incoming)
        updater.scheduler.require_mlp_sync = True
        updater.scheduler.pause_state = PauseState()
        updater.scheduler.send_control_output = lambda result, request: replies.append(
            result
        )
        request = UpdateWeightsFromDistributedReqInput(
            names=[], dtypes=[], shapes=[], receive_only_error="unsupported version"
        )
        pause = PauseGenerationReqInput()
        with (
            get_parallel().override(
                pp_size=1,
                num_dp_ranks=2,
                attn_dp_enabled=True,
                enable_dp_attention_local_control_broadcast=True,
            ),
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
        ):
            self.assertTrue(updater.defer_control_request(request))
            self.assertTrue(updater.defer_control_request(pause))
            self.assertFalse(updater.defer_control_request(AbortReq()))
            self.assertEqual(updater.take_held_control_requests(), [])
            self.assertEqual(replies, [])
            target.weight_updater.receive_weights_from_distributed.assert_not_called()
            updater.drain_pending_rejected_receive()
        self.assertFalse(replies[0].success)
        self.assertFalse(replies[0].weights_loaded)
        self.assertEqual(updater.take_held_control_requests(), [pause])
        self.assertIsNone(updater._session)
        self.assertEqual(self.recorded, [])
        target.weight_updater.load_weights_from_distributed.assert_not_called()

    def test_busy_pipeline_disk_reload_does_not_enter_the_loader(self):
        """The verdict ring may wait only on an idle pipeline; refuse before
        changing weights when microbatches are still in flight."""
        target = _runner()
        updater = self._manager(target, session=False)
        updater.is_fully_idle = lambda **kwargs: False
        request = UpdateWeightFromDiskReqInput(model_path="checkpoint")
        with get_parallel().override(pp_size=2):
            result = updater.update_weights_from_disk(request)
        self.assertFalse(result.success)
        self.assertFalse(result.weights_loaded)
        target.weight_updater.update_weights_from_disk.assert_not_called()

    def test_draft_only_update_invalidates_cache_on_every_pipeline_stage(self):
        """A PP stage without the DFLASH draft must clear its prefix too;
        otherwise stages reuse different prefix lengths after one update."""
        prefixes = [["old-prefix"], ["old-prefix"]]
        for stage in range(2):
            target = _runner()
            manager = self._manager(target, _runner() if stage == 1 else None)
            manager.flush_cache = lambda stage=stage, **kwargs: (
                prefixes[stage].clear() or True
            )
            with get_parallel().override(pp_size=2, pp_rank=stage):
                result = manager.update_weights_from_tensor(
                    _request(selector="draft", weight_version=None)
                )
            self.assertTrue(result.success, result.message)
            target.weight_updater.update_weights_from_tensor.assert_not_called()
        self.assertEqual(prefixes, [[], []])

    def test_pipeline_source_preparation_failure_precedes_all_writes(self):
        for load_format in (
            "instanttensor",
            "InstantTensor",
            "INSTANTTENSOR",
            "fastsafetensors",
            "FastSafetensors",
            "FASTSAFETENSORS",
        ):
            with self.subTest(load_format=load_format):
                # Local InstantTensor file discovery can fail on a later PP stage.
                # Every stage must finish preparation before any installs a checkpoint.
                stages, _, replies, dispatch, tick, drain_protocol = (
                    self._pipeline_session_pair([False, False])
                )
                resident = ["old", "old"]
                fail = [True]
                runners = []
                for stage, scheduler in enumerate(stages):
                    manager = scheduler.weight_updater
                    runner = manager.tp_worker.model_runner
                    runners.append(runner)
                    plan = object()

                    def prepare(*args, stage=stage, plan=plan, **kwargs):
                        if fail[0] and stage == 1:
                            raise FileNotFoundError("empty checkpoint directory")
                        return plan

                    def load(*args, stage=stage, plan=plan, prepared=None, **kwargs):
                        if fail[0] and stage == 1 and prepared is None:
                            return False, "empty checkpoint directory"
                        if prepared is not None:
                            self.assertIs(prepared, plan)
                        resident[stage] = "new"
                        return True, "loaded"

                    runner.weight_updater.prepare_weights_from_disk.side_effect = (
                        prepare
                    )
                    runner.weight_updater.update_weights_from_disk.side_effect = load
                    scheduler._request_dispatcher = manager.update_weights_from_disk
                with patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.prepare_instanttensor_load",
                    create=True,
                ):
                    request = UpdateWeightFromDiskReqInput(
                        model_path="new", load_format=load_format
                    )
                    dispatch(0, request)
                    tick(0)
                    dispatch(1, request)
                    drain_protocol()
                    self.assertEqual(resident, ["old", "old"])
                    self.assertEqual(len(replies), 1)
                    self.assertFalse(replies[0].success)
                    for runner in runners:
                        runner.weight_updater.update_weights_from_disk.assert_not_called()
                    fail[0] = False
                    retry = UpdateWeightFromDiskReqInput(
                        model_path="new", load_format=load_format
                    )
                    dispatch(0, retry)
                    tick(0)
                    dispatch(1, retry)
                    drain_protocol()
                self.assertEqual(resident, ["new", "new"])
                self.assertTrue(replies[-1].success)
                for runner in runners:
                    self.assertEqual(
                        runner.weight_updater.prepare_weights_from_disk.call_count, 2
                    )

    def test_pipeline_disk_readiness_precedes_every_stage_write_and_allows_retry(self):
        # A later HiCache write must refuse the whole reload before an earlier
        # stage installs its half of the checkpoint. Retrying after drain works.
        busy = [False, True]
        stages, _, replies, dispatch, tick, drain_protocol = (
            self._pipeline_session_pair(busy)
        )
        resident = ["old", "old"]
        for stage, scheduler in enumerate(stages):
            manager = scheduler.weight_updater

            def load(*args, stage=stage, **kwargs):
                resident[stage] = "new"
                return True, "loaded"

            manager.tp_worker.model_runner.weight_updater.update_weights_from_disk.side_effect = load
            scheduler._request_dispatcher = manager.update_weights_from_disk
        request = UpdateWeightFromDiskReqInput(model_path="new")
        dispatch(0, request)
        tick(0)
        self.assertEqual(resident, ["old", "old"])
        dispatch(1, request)
        drain_protocol()
        self.assertEqual(resident, ["old", "old"])
        self.assertEqual(len(replies), 1)
        self.assertFalse(replies[0].success)
        busy[1] = False
        retry = UpdateWeightFromDiskReqInput(model_path="new")
        dispatch(0, retry)
        tick(0)
        self.assertEqual(resident, ["old", "old"])
        dispatch(1, retry)
        drain_protocol()
        self.assertEqual(resident, ["new", "new"])
        self.assertTrue(
            all(s.weight_updater._pending_session_control is None for s in stages)
        )

    def _pipeline_session_pair(self, busy):
        stages, packed, replies = [], [True, True], []
        for stage in range(2):
            runner = _runner()
            runner.weight_updater.begin_weight_update.side_effect = lambda stage=stage: (
                packed.__setitem__(stage, False)
            )
            runner.weight_updater.end_weight_update.side_effect = (
                lambda stage=stage, **kwargs: packed.__setitem__(stage, True)
            )
            manager = self._manager(runner, session=False)
            manager.is_fully_idle = lambda stage=stage, **kwargs: not busy[stage]
            scheduler = SchedulerPPMixin()
            scheduler.mm_feature_receive_budget = None
            scheduler.record_weight_version_change = (
                Scheduler.record_weight_version_change.__get__(scheduler)
            )
            scheduler.weight_updater = manager
            scheduler.pp_group = SimpleNamespace(
                world_size=2,
                cpu_group=None,
                is_first_rank=stage == 0,
                is_last_rank=stage == 1,
            )
            scheduler._pp_reqs_awaiting_verdict = ()
            scheduler._pp_verdict_send_work = []
            scheduler._pp_send_pyobj_to_next_stage = Mock(return_value=[])
            scheduler._pp_recv_pyobj_from_prev_stage = lambda **kwargs: stages[
                0
            ]._pp_send_pyobj_to_next_stage.call_args.args[0]
            scheduler._request_dispatcher = manager.begin_weight_update
            scheduler.send_control_output = lambda result, request: replies.append(
                result
            )
            scheduler.pause_state = PauseState()
            scheduler.wait_for_launched_forward = lambda: None
            manager.scheduler = scheduler
            stages.append(scheduler)

        exchanges = {}

        def exchange(stage, value):
            future = Future()
            exchanges[stage] = (
                future,
                f"PP stage {stage}: {value}" if isinstance(value, str) else value,
            )
            if len(exchanges) == 2:
                values = [exchanges[i][1] for i in range(2)]
                for pending, _ in exchanges.values():
                    pending.set_result(values)
                exchanges.clear()
            return future

        for stage, scheduler in enumerate(stages):
            scheduler._pp_session_exchange = lambda value, stage=stage: exchange(
                stage, value
            )
            scheduler._pp_poll_session_exchange = lambda future: (
                future.result() if future.done() else None
            )

        def drain_protocol():
            for _ in range(6):
                for stage, scheduler in enumerate(stages):
                    with get_parallel().override(pp_size=2, pp_rank=stage):
                        scheduler._pp_finish_weight_session()

        def dispatch(stage, request):
            with get_parallel().override(pp_size=2, pp_rank=stage):
                if not stages[stage].weight_updater.defer_control_request(request):
                    stages[stage]._pp_dispatch_weight_update(request)

        def tick(stage):
            with get_parallel().override(pp_size=2, pp_rank=stage):
                stages[stage]._pp_finish_weight_session()

        return stages, packed, replies, dispatch, tick, drain_protocol

    def test_pipeline_begin_refusal_leaves_every_session_and_packed_weight_untouched(
        self,
    ):
        """A later HiCache refusal must precede unpacking on every stage,
        including when one stage still holds begin behind a retract pause."""
        busy = [False, True]
        stages, packed, replies, dispatch, _, drain_protocol = (
            self._pipeline_session_pair(busy)
        )
        with get_parallel().override(pp_size=2):
            requests = [BeginWeightUpdateReqInput() for _ in stages]
            for stage, s in enumerate(stages):
                s.weight_updater.take_held_control_requests([requests[stage]])
            # A later stage's pause still holds begin when stage zero gets there.
            dispatch(0, requests[0])
            self.assertEqual(packed, [True, True])
            following = PauseGenerationReqInput()
            self.assertTrue(stages[0].weight_updater.defer_control_request(following))
            self.assertEqual(stages[0].weight_updater.take_held_control_requests(), [])
            drain_protocol()
            self.assertEqual(replies, [])
            dispatch(1, requests[1])
            drain_protocol()
            self.assertFalse(replies[-1].success)
            self.assertIn("PP stage 1", replies[-1].message)
            self.assertEqual(packed, [True, True])
            self.assertTrue(all(s.weight_updater._session is None for s in stages))
            self.assertEqual(
                stages[0].weight_updater.take_held_control_requests(), [following]
            )
            busy[1] = False
            for stage, s in enumerate(stages):
                request = BeginWeightUpdateReqInput()
                s.weight_updater.take_held_control_requests([request])
                dispatch(stage, request)
            drain_protocol()
            self.assertTrue(replies[-1].success)
            self.assertEqual(packed, [False, False])
            self.assertTrue(all(s.weight_updater._session is not None for s in stages))

            busy[1] = True
            for stage in range(2):
                dispatch(stage, EndWeightUpdateReqInput())
            drain_protocol()
            self.assertFalse(replies[-1].success)
            self.assertEqual(packed, [False, False])
            self.assertTrue(
                all(stage.weight_updater._session is not None for stage in stages)
            )
            busy[1] = False
            for stage in range(2):
                dispatch(stage, EndWeightUpdateReqInput())
            drain_protocol()
            self.assertTrue(replies[-1].success)
            self.assertEqual(packed, [True, True])
            self.assertTrue(
                all(stage.weight_updater._session is None for stage in stages)
            )

    def test_decision_and_next_control_can_overtake_a_tail_stage_poll(self):
        """PP0 may acknowledge preparation/cleanup before a tail stage polls
        its finished CPU exchange. Neither following decision may be lost."""
        stages, packed, replies, dispatch, tick, drain = self._pipeline_session_pair(
            [False, False]
        )
        for stage in range(2):
            dispatch(stage, BeginWeightUpdateReqInput(rid="A", phase="prepare"))
            tick(stage)
        tick(0)
        self.assertTrue(replies[-1].success)
        for stage in range(2):
            dispatch(stage, BeginWeightUpdateReqInput(rid="A", phase="cancel"))
        tick(0)
        tick(1)
        tick(1)
        tick(0)
        tick(1)
        tick(0)
        self.assertIsNone(stages[0].weight_updater._pending_session_control)
        before = len(replies)
        cancellation = BeginWeightUpdateReqInput(rid="B", phase="cancel")
        for stage in range(2):
            dispatch(stage, cancellation)
        tick(0)
        tick(1)
        held = stages[1].weight_updater.take_held_control_requests()
        self.assertEqual(held, [cancellation])
        dispatch(1, held[0])
        drain()
        self.assertEqual(len(replies), before + 1)
        self.assertTrue(replies[-1].success)
        self.assertEqual(packed, [True, True])
        self.assertTrue(
            all(
                stage.weight_updater._pending_session_control is None
                for stage in stages
            )
        )

    def test_queued_decision_holds_the_next_preparation_on_every_stage(self):
        """A tail can receive a decision before polling it. A following
        preparation must stay queued on both stages, not disappear at the tail."""
        stages, packed, replies, dispatch, tick, drain = self._pipeline_session_pair(
            [False, False]
        )
        for stage in range(2):
            dispatch(stage, BeginWeightUpdateReqInput(rid="A", phase="prepare"))
            tick(stage)
        tick(0)
        tick(1)
        for stage in range(2):
            dispatch(stage, BeginWeightUpdateReqInput(rid="A", phase="cancel"))
        tick(0)  # PP0 polls its decision before the tail does.
        following = BeginWeightUpdateReqInput(rid="B", phase="prepare")
        for stage in range(2):
            dispatch(stage, following)
        drain()
        for stage, scheduler in enumerate(stages):
            held = scheduler.weight_updater.take_held_control_requests()
            self.assertEqual(held, [following])
            dispatch(stage, held[0])
        drain()
        self.assertEqual(len(replies), 3)
        self.assertTrue(all(reply.success for reply in replies))
        for stage in range(2):
            dispatch(stage, BeginWeightUpdateReqInput(rid="B", phase="cancel"))
        drain()
        self.assertEqual(packed, [True, True])
        self.assertTrue(
            all(s.weight_updater._pending_session_control is None for s in stages)
        )

    def test_ordinary_pipeline_intake_does_not_scan_for_session_controls(self):
        """Session detection must not add a second walk over a poll of
        generation requests; held pauses already retain their own inputs."""

        class OrdinaryPoll(list):
            def __iter__(self):
                raise AssertionError("ordinary intake was scanned a second time")

        requests = OrdinaryPoll([object(), object()])
        manager = self._manager(_runner(), session=False)
        with get_parallel().override(pp_size=2):
            self.assertIs(manager.take_held_control_requests(requests), requests)

    def test_skipped_pipeline_stage_matches_the_refused_load_cache_flush(self):
        """An empty checkpoint must invalidate the same warm prefixes on
        every stage. A busy preflight or flush_cache=False invalidates none."""
        from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqInput

        for route in ("tensor",):
            for busy, flush in ((False, True), (False, False), (True, True)):
                with self.subTest(route=route, busy=busy, flush=flush):
                    caches = [["warm-prefix"], ["warm-prefix"]]
                    runners = [_runner((False, "empty checkpoint")), _runner()]
                    stages = []
                    for stage in range(2):
                        manager = self._manager(runners[stage])
                        manager.is_fully_idle = lambda stage=stage, **kwargs: (
                            not (busy and stage == 0)
                        )
                        manager.flush_cache = lambda stage=stage, **kwargs: (
                            caches[stage].clear() or True
                        )
                        scheduler = SchedulerPPMixin()
                        scheduler.mm_feature_receive_budget = None
                        scheduler.record_weight_version_change = (
                            Scheduler.record_weight_version_change.__get__(scheduler)
                        )
                        scheduler.weight_updater = manager
                        scheduler.pp_group = SimpleNamespace(
                            is_first_rank=stage == 0, is_last_rank=stage == 1
                        )
                        scheduler._pp_reqs_awaiting_verdict = ()
                        scheduler._pp_verdict_send_work = []
                        scheduler._pp_send_pyobj_to_next_stage = Mock(return_value=[])
                        scheduler._pp_recv_pyobj_from_prev_stage = lambda **kwargs: (
                            stages[0]._pp_send_pyobj_to_next_stage.call_args.args[0]
                        )
                        scheduler.send_control_output = Mock()
                        scheduler._request_dispatcher = getattr(
                            manager, f"update_weights_from_{route}"
                        )
                        stages.append(scheduler)
                    request = (
                        UpdateWeightFromDiskReqInput(
                            model_path="empty", flush_cache=flush
                        )
                        if route == "disk"
                        else UpdateWeightsFromTensorReqInput(
                            serialized_named_tensors=[b"", b""], flush_cache=flush
                        )
                    )
                    for stage, scheduler in enumerate(stages):
                        with get_parallel().override(pp_size=2, pp_rank=stage):
                            scheduler._pp_dispatch_weight_update(request)
                    self.assertEqual(
                        caches,
                        [[], []]
                        if flush and not busy
                        else [["warm-prefix"], ["warm-prefix"]],
                    )
                    getattr(
                        runners[1].weight_updater, f"update_weights_from_{route}"
                    ).assert_not_called()

    def test_pipeline_retracted_waiters_do_not_block_a_paused_reload(self):
        """Retracted requests can wait without KV during a pause. They do
        not block a reload; a live KV holder or an unpaused queue still does."""
        for paused, holds_kv, accepted in (
            (True, False, True),
            (False, False, False),
            (True, True, False),
        ):
            with self.subTest(paused=paused, holds_kv=holds_kv):
                scheduler = SimpleNamespace()
                scheduler.pause_state = PauseState()
                if paused:
                    scheduler.pause_state.pause()
                scheduler.running_batch = SimpleNamespace(is_empty=lambda: True)
                scheduler.last_batch = None
                scheduler.running_mbs = scheduler.mbs = []
                scheduler.waiting_queue = [
                    SimpleNamespace(kv=SimpleNamespace(holds_kv=holds_kv))
                ]
                scheduler.request_lists = lambda: {
                    ListKind.WAITING: scheduler.waiting_queue
                }
                scheduler.request_receiver = SimpleNamespace(has_pending=lambda: False)
                scheduler.uocr_runtime = scheduler.decode_offload_manager = None
                scheduler.disaggregation_mode = DisaggregationMode.NULL
                scheduler.enable_hierarchical_cache = scheduler.enable_lmcache = False
                scheduler.enable_unified_cache_external_linker = False
                runner = _runner()
                installed = []
                runner.weight_updater.update_weights_from_disk.side_effect = (
                    lambda *args, **kwargs: installed.append("new") or (True, "ok")
                )
                updater = self._manager(runner, session=False)
                updater.scheduler.pause_state = scheduler.pause_state
                scheduler._pp_microbatches_drained = lambda: (
                    Scheduler._pp_microbatches_drained(scheduler)
                )
                updater.is_fully_idle = lambda **kwargs: Scheduler.is_fully_idle(
                    scheduler, **kwargs
                )
                with (
                    get_parallel().override(pp_size=2),
                    patch(
                        "sglang.srt.managers.scheduler.get_schedule",
                        return_value=SimpleNamespace(launches_before_result=False),
                    ),
                ):
                    result = updater.update_weights_from_disk(
                        UpdateWeightFromDiskReqInput(model_path="checkpoint")
                    )
                self.assertEqual(result.success, accepted)
                self.assertEqual(installed, ["new"] if accepted else [])

    def test_staggered_attention_dp_updates_do_not_wait_for_other_shards(self):
        """A shard receiving control early must finish its update while another
        shard is still in batch sync, including reporting its own peer's refusal."""
        for route in self._routes:
            for attn_tp_size, attn_cp_size in ((2, 1), (1, 2), (2, 2)):
                for peer_failure in (False, True):
                    with self.subTest(
                        route=route,
                        attn_tp_size=attn_tp_size,
                        attn_cp_size=attn_cp_size,
                        peer_failure=peer_failure,
                    ):
                        self.recorded.clear()
                        full_tp = SimpleNamespace(cpu_group=object())
                        attn_tp = SimpleNamespace(
                            cpu_group=object(), world_size=attn_tp_size
                        )
                        attn_cp = SimpleNamespace(
                            cpu_group=object(), world_size=attn_cp_size
                        )
                        peer_failed = False

                        def gather(outputs, value, group):
                            nonlocal peer_failed
                            if group is full_tp.cpu_group:
                                raise RuntimeError(
                                    "Other DP shard is still in batch synchronization"
                                )
                            peer = [
                                (None, True) if isinstance(item, tuple) else None
                                for item in value
                            ]
                            if (
                                peer_failure
                                and not peer_failed
                                and isinstance(value[0], tuple)
                            ):
                                peer[0] = (
                                    "TP rank 1: local shard refused the update",
                                    True,
                                )
                                peer_failed = True
                            outputs[:] = [value, peer]

                        with (
                            get_parallel().override(
                                tp_rank=0,
                                tp_size=2 * attn_tp_size * attn_cp_size,
                                attn_tp_size=attn_tp_size,
                                attn_cp_size=attn_cp_size,
                                attn_dp_size=2,
                                attn_dp_enabled=True,
                                enable_dp_attention_local_control_broadcast=True,
                                tp_group=full_tp,
                                attn_tp_group=attn_tp,
                                attn_cp_group=attn_cp,
                            ),
                            patch(
                                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                                control_request_all_gather_object,
                            ),
                            patch(
                                "torch.distributed.all_gather_object",
                                side_effect=gather,
                            ),
                        ):
                            manager = self._build_manager(_runner(), None)
                            manager._session = _WeightUpdateSession(selector="all")
                            output = getattr(manager, f"update_weights_from_{route}")(
                                _request()
                            )
                        self.assertEqual(output.success, not peer_failure)
                        self.assertEqual(self.recorded, [] if peer_failure else ["v2"])
                        if peer_failure:
                            self.assertIn("local shard refused", output.message)

    def _case(
        self,
        route,
        *,
        local_error=False,
        peer_flush_error=False,
        peer_draft_error=False,
        events=None,
    ):
        events = [] if events is None else events
        target, draft = _runner(), _runner()

        def load(*args, **kwargs):
            events.append("load")
            if local_error:
                raise ValueError("local loader failed")
            return True, "ok"

        def draft_load(*args, **kwargs):
            events.append("draft_load")
            return True, "ok"

        for method in (
            "update_weights_from_disk",
            "load_weights_from_distributed",
            "update_weights_from_tensor",
            "update_weights_from_ipc",
        ):
            getattr(target.weight_updater, method).side_effect = load
            getattr(draft.weight_updater, method).side_effect = draft_load

        manager = self._manager(target, draft)

        def flush(**kwargs):
            events.append("flush")
            return True

        manager.flush_cache = flush
        failed = False

        def gather(value):
            nonlocal failed
            events.append("agree")
            error = None
            if not failed:
                if peer_flush_error and "flush" in events:
                    error = "TP rank 1: peer phase failed"
                elif peer_draft_error:
                    if "draft_load" in events:
                        error = "TP rank 1: peer draft failed"
                elif not peer_flush_error and "load" in events:
                    error = "TP rank 1: peer loader failed"
                failed = error is not None
            return [value, (error, True) if isinstance(value, tuple) else error]

        with (
            get_parallel().override(tp_rank=0, tp_size=2),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=gather,
            ),
        ):
            output = getattr(manager, f"update_weights_from_{route}")(_request())
        return output, manager, draft, events

    def test_peer_load_failure_stops_all_runners_and_preserves_the_version(self):
        """Rank 0 reported success and loaded the draft after a peer target failed."""
        for route in self._routes:
            with self.subTest(route=route):
                self.recorded.clear()
                output, manager, draft, events = self._case(route)
                self.assertFalse(output.success)
                self.assertIn("TP rank 1", output.message)
                self.assertEqual(self.recorded, [])
                self.assertEqual(
                    manager._session.loaded_weights, route in ("tensor", "distributed")
                )
                self.assertEqual(events.count("flush"), 1)
                self.assertLess(events.index("agree"), events.index("flush"))
                for method in (
                    "update_weights_from_disk",
                    "load_weights_from_distributed",
                    "update_weights_from_tensor",
                    "update_weights_from_ipc",
                ):
                    self.assertEqual(
                        getattr(draft.weight_updater, method).call_count, 0
                    )

    def test_peer_draft_failure_fails_every_rank_and_preserves_the_version(self):
        """A draft that loaded here still fails the update when a peer's draft did not,
        so a mixed engine never records the new version."""
        for route in self._routes:
            with self.subTest(route=route):
                self.recorded.clear()
                output, manager, _, events = self._case(route, peer_draft_error=True)
                self.assertFalse(output.success)
                self.assertIn("TP rank 1", output.message)
                self.assertEqual(self.recorded, [])
                self.assertEqual(
                    manager._session.loaded_weights, route in ("tensor", "distributed")
                )
                self.assertEqual(events.count("draft_load"), 1)
                self.assertEqual(events.count("flush"), 1)

    def test_local_exception_terminates_without_entering_the_agreement(self):
        """A rank whose loader raised must not wait in the agreement gather: a healthy
        peer can sit in graph capture's TP barrier, so the gather would hold the
        scheduler's termination until a collective timeout."""
        for route in self._routes:
            with self.subTest(route=route):
                self.recorded.clear()
                events = []
                with self.assertRaisesRegex(ValueError, "local loader failed"):
                    self._case(route, local_error=True, events=events)
                self.assertNotIn("agree", events[events.index("load") :])
                self.assertEqual(self.recorded, [])

    def test_deserialization_exception_terminates_without_entering_the_agreement(self):
        """A rank whose tensor intake raised must exit at once rather than wait in the
        agreement gather, and must not start loading or record a version."""
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                target = _runner()
                manager = self._manager(target)
                manager.tp_worker.deserialize_own_rank = Mock(
                    side_effect=ValueError("invalid tensor payload")
                )
                with (
                    get_parallel().override(tp_rank=0, tp_size=tp_size),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object"
                    ) as gather,
                    self.assertRaisesRegex(ValueError, "invalid tensor payload"),
                ):
                    manager.update_weights_from_tensor(_request())
                gather.assert_not_called()
                target.weight_updater.update_weights_from_tensor.assert_not_called()
                self.assertEqual(self.recorded, [])

    def test_peer_flush_failure_is_reported_after_a_successful_load(self):
        """New weights are recorded, but one rank refusing invalidation fails the RPC."""
        for route in self._routes:
            with self.subTest(route=route):
                self.recorded.clear()
                output, manager, _, _ = self._case(route, peer_flush_error=True)
                self.assertFalse(output.success)
                self.assertIn("peer phase failed", output.message)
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

    def test_direct_plugin_retry_rebuilds_derived_weights_after_a_native_bucket(self):
        # A direct writer replaces a refused or successfully loaded native
        # bucket in the same session. End must rebuild from the final weights.
        for refused, peer_native in ((True, False), (False, False), (True, True)):
            with (
                self.subTest(refused=refused, peer_native=peer_native),
                get_parallel().override(tp_size=2 if peer_native else 1),
            ):
                values = {"weight": 2, "derived": 4}
                runner = _runner()

                def direct(*, context, payload):
                    values["weight"] = 5
                    return []

                manager = self._manager_serving({"direct": direct}, target=runner)
                manager.is_fully_idle = lambda **kwargs: not refused

                def end(*, run_post_load):
                    if run_post_load:
                        values["derived"] = values["weight"] * 2

                runner.weight_updater.end_weight_update.side_effect = end
                native = manager.update_weights_from_tensor(_request())
                self.assertEqual(native.success, not refused)
                manager.is_fully_idle = lambda **kwargs: True
                with patch(
                    "torch.distributed.all_gather_object",
                    side_effect=lambda outputs, value, group: outputs.__setitem__(
                        slice(None),
                        [(0, None), (1, None)] if peer_native else [(0, None)],
                    ),
                ):
                    result = manager.plugin_weight_update(
                        PluginWeightUpdateReqInput(handler="direct")
                    )
                self.assertTrue(result.success)
                manager.end_weight_update(EndWeightUpdateReqInput())
                self.assertEqual(values, {"weight": 5, "derived": 10})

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


class TestReleaseMemoryOccupation(_WeightUpdaterManagerTestBase):
    def test_sync_before_each_pause(self):
        kv = ["release_queue", "release_sync", "pause_sync", "kv_cache", "flush"]
        weights = ["export", "barrier", "pause_sync", "weights"]
        graph = ["pause_sync", "cuda_graph"]
        for tags, expected in (
            (["kv_cache", "weights", "cuda_graph"], kv + weights + graph),
            (["kv_cache"], kv),
            (["weights"], weights),
            (["cuda_graph"], graph),
        ):
            with self.subTest(tags=tags):
                events = []
                manager = self._manager(Mock(), session=False)
                manager.scheduler = SimpleNamespace(
                    pause_state=SimpleNamespace(paused=False),
                    request_lists=dict,
                    disaggregation_mode=updater.DisaggregationMode.DECODE,
                    disagg_decode_prealloc_queue=SimpleNamespace(
                        release_memory_occupation=lambda: events.append("release_queue")
                    ),
                )
                manager.flush_cache = lambda: events.append("flush") or True
                manager.memory_saver_adapter = saver._TorchMemorySaverAdapterReal()
                backend = Mock(enabled=True)
                backend.pause.side_effect = lambda tag: events.append(tag)
                with (
                    patch.object(saver, "_memory_saver", backend, create=True),
                    patch.object(saver, "get_device_module") as device,
                    patch("torch.get_device_module") as release_device,
                    patch.object(updater, "_export_static_state") as export,
                    patch.object(updater, "control_request_barrier") as barrier,
                ):
                    export.side_effect = lambda model: events.append("export")
                    barrier.side_effect = lambda: events.append("barrier")
                    release_device.return_value.synchronize.side_effect = lambda: (
                        events.append("release_sync")
                    )
                    device.return_value.synchronize.side_effect = lambda: events.append(
                        "pause_sync"
                    )
                    result = manager.release_memory_occupation(
                        ReleaseMemoryOccupationReqInput(tags=tags)
                    )
                self.assertTrue(result.success)
                self.assertEqual(events, expected + ["release_sync", "barrier"])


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
        scheduler = SimpleNamespace(
            schedule_stream=_RecordingStream("schedule", self.log),
            forward_stream=_RecordingStream("forward", self.log),
            record_weight_version_change=lambda new_version: None,
            emit_graph_memory_usage=lambda: None,
        )
        scheduler.wait_for_launched_forward = partial(
            Scheduler.wait_for_launched_forward, scheduler
        )
        scheduler.pause_state = SimpleNamespace(paused=False)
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
