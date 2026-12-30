"""Native weight updates preserve rank selection and receive complete manifests."""

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    LocalSerializedTensor,
    WeightUpdater,
)
from sglang.srt.models.gemma import GemmaForCausalLM
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import MultiprocessingSerializer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _updater(model):
    return WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )


def _copies_tagged_by_rank(count):
    return [torch.full((2, 2), float(rank)) for rank in range(count)]


def _update(updater, payload, **ranks):
    with (
        patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ),
        # The CUDA-IPC reduction patch is process-wide and breaks serializing
        # CPU tensors afterwards.
        patch(
            "sglang.srt.model_executor.model_runner_components.weight_updater.monkey_patch_torch_reductions"
        ),
        get_parallel().override(**ranks),
    ):
        return updater.update_weights_from_tensor(
            [("weight", payload)], load_format="direct"
        )


class TestTensorUpdateRank(unittest.TestCase):
    def test_a_narrowed_updater_reads_the_deployment_rank_entry(self):
        model = torch.nn.Linear(2, 2, bias=False)
        per_rank = _copies_tagged_by_rank(2)
        payload = LocalSerializedTensor(
            values=[MultiprocessingSerializer.serialize(t) for t in per_rank]
        )
        success, message = _update(
            _updater(model), payload, tp_size=2, pp_size=1, pp_rank=0, tp_rank=1
        )
        self.assertTrue(success, message)
        self.assertTrue(torch.equal(model.weight.detach(), per_rank[1]))

    def test_a_later_pipeline_stage_reads_its_engine_rank_entry(self):
        model = torch.nn.Linear(2, 2, bias=False)
        per_rank = _copies_tagged_by_rank(4)
        payload = LocalSerializedTensor(
            values=[MultiprocessingSerializer.serialize(t) for t in per_rank]
        )
        success, message = _update(
            _updater(model), payload, tp_size=2, pp_size=2, pp_rank=1, tp_rank=0
        )
        self.assertTrue(success, message)
        self.assertTrue(torch.equal(model.weight.detach(), per_rank[2]))


def _cpu_runner(model):
    return SimpleNamespace(
        weight_updater=WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
    )


class _GemmaNorm(torch.nn.Module):
    load_weights = GemmaForCausalLM.load_weights

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(2, bias=False)


class TestTensorUpdateRebuildsEachIpcTensorOnce(CustomTestCase):
    def setUp(self):
        for patcher in (
            patch("torch.distributed.barrier"),
            patch(
                "sglang.srt.model_executor.model_runner_components.weight_updater.monkey_patch_torch_reductions"
            ),
            patch(
                "sglang.srt.weight_cache.utils.get_model",
                return_value=SimpleNamespace(weight_cache_mode="off"),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _update(
        self,
        named_tensors,
        target,
        draft,
        *,
        selector="all",
        load_format="direct",
        flush_cache=None,
        session=True,
        pipeline_busy=False,
        receive_only_error=None,
    ):
        """``draft=None`` is a PP stage that does not host the draft runner."""
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            manager = SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(
                    model_runner=SimpleNamespace(device="cpu"),
                    weight_update_runners=lambda: [("target", target)],
                    deserialize_own_rank=lambda payloads: named_tensors,
                ),
                spec_worker=SimpleNamespace(
                    weight_update_runners=lambda: (
                        [] if draft is None else [("draft", draft)]
                    ),
                    refresh_weight_copies=lambda: None,
                    draft_weight_update_error=None,
                ),
                memory_saver_adapter=None,
                flush_cache=flush_cache or (lambda **kwargs: True),
                is_fully_idle=lambda **kwargs: not pipeline_busy,
                scheduler=SimpleNamespace(
                    pause_state=SimpleNamespace(paused=False),
                    record_weight_version_change=lambda new_version: None,
                    wait_for_launched_forward=lambda: None,
                ),
            )
        if session:
            manager._session = _WeightUpdateSession(selector=selector)
        request = SimpleNamespace(
            serialized_named_tensors=[b""],
            load_format=load_format,
            selector=selector,
            weight_version=None,
            flush_cache=flush_cache is not None,
            torch_empty_cache=flush_cache is not None,
            receive_only_error=receive_only_error,
        )
        with (
            get_parallel().override(
                tp_rank=1,
                pp_size=2
                if pipeline_busy or (draft is None and selector == "draft")
                else 1,
                pp_rank=0,
                tp_size=2,
                attn_tp_size=2,
                moe_tp_size=2,
                attn_dp_enabled=False,
                tp_group=SimpleNamespace(cpu_group=None, world_size=2),
            ),
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda outputs, value, group: outputs.__setitem__(
                    slice(None), [value, value]
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
            ),
        ):
            return manager.update_weights_from_tensor(request)

    def test_target_and_draft_share_one_rebuild_of_each_ipc_tensor(self):
        target_model = torch.nn.Linear(2, 2, bias=False)
        draft_model = torch.nn.Linear(2, 2, bias=False)
        per_rank = [torch.full((2, 2), float(rank)) for rank in range(2)]
        payload = LocalSerializedTensor(values=[b"rank0", b"rank1"])
        with patch.object(
            LocalSerializedTensor,
            "get",
            autospec=True,
            side_effect=lambda self, rank: per_rank[rank].clone(),
        ) as get:
            output = self._update(
                [("weight", payload)],
                _cpu_runner(target_model),
                _cpu_runner(draft_model),
            )
        self.assertTrue(output.success, output.message)
        get.assert_called_once_with(payload, 1)
        self.assertTrue(torch.equal(target_model.weight.detach(), per_rank[1]))
        self.assertTrue(torch.equal(draft_model.weight.detach(), per_rank[1]))

    def test_a_stage_hosting_no_selected_runner_releases_its_ipc_reference(self):
        """Skipping a draft-less stage must still consume its producer
        reference and invalidate cache entries produced by the old draft."""
        payload = LocalSerializedTensor(values=[b"rank0", b"rank1"])
        rebuilt, cache = [], ["old-prefix"]
        target = torch.nn.Linear(2, 2, bias=False)
        old_weights = target.weight.detach().clone()

        def rebuild(self, rank):
            tensor = torch.zeros(2, 2)
            rebuilt.append(weakref.ref(tensor))
            return tensor

        def flush(**kwargs):
            cache.clear()
            return True

        with patch.object(
            LocalSerializedTensor, "get", autospec=True, side_effect=rebuild
        ) as get:
            output = self._update(
                [("weight", payload)],
                _cpu_runner(target),
                None,
                selector="draft",
                flush_cache=flush,
            )
        self.assertTrue(output.success, output.message)
        get.assert_called_once_with(payload, 1)
        self.assertEqual(cache, [])
        self.assertIsNone(rebuilt[0]())
        torch.testing.assert_close(target.weight, old_weights)

    def test_rebuilt_tensors_are_released_before_the_cache_flush(self):
        """torch_empty_cache returns no block a rebuilt tensor still occupies."""
        rebuilt = []
        alive_at_flush = []

        def get(self, rank):
            tensor = torch.zeros(2, 2)
            rebuilt.append(weakref.ref(tensor))
            return tensor

        def flush_cache(**kwargs):
            alive_at_flush.extend(ref() is not None for ref in rebuilt)
            return True

        payload = LocalSerializedTensor(values=[b"rank0", b"rank1"])
        with patch.object(LocalSerializedTensor, "get", autospec=True, side_effect=get):
            output = self._update(
                [("weight", payload)],
                _cpu_runner(torch.nn.Linear(2, 2, bias=False)),
                _cpu_runner(torch.nn.Linear(2, 2, bias=False)),
                flush_cache=flush_cache,
            )
        self.assertTrue(output.success, output.message)
        self.assertEqual(alive_at_flush, [False])

    def test_local_refusals_consume_the_owned_payload_without_loading(self):
        """Refusing a tensor update cannot leave its producer reference
        outstanding, whether the session is absent or the pipeline is busy."""
        for session, busy, error in (
            (False, False, None),
            (True, True, None),
            (True, False, "frontend refusal"),
        ):
            with self.subTest(session=session, busy=busy, error=error):
                rebuilt = []
                model = torch.nn.Linear(2, 2, bias=False)
                old_weights = model.weight.detach().clone()
                payload = LocalSerializedTensor(values=[b"rank0", b"rank1"])

                def rebuild(self, rank):
                    tensor = torch.zeros(2, 2)
                    rebuilt.append(weakref.ref(tensor))
                    return tensor

                with patch.object(
                    LocalSerializedTensor, "get", autospec=True, side_effect=rebuild
                ) as get:
                    output = self._update(
                        [("weight", payload)],
                        _cpu_runner(model),
                        None,
                        session=session,
                        pipeline_busy=busy,
                        receive_only_error=error,
                    )
                self.assertFalse(output.success)
                get.assert_called_once_with(payload, 1)
                self.assertIsNone(rebuilt[0]())
                torch.testing.assert_close(model.weight, old_weights)

    def test_a_loader_that_adjusts_a_tensor_leaves_it_intact_for_the_next_runner(self):
        """Gemma serves 1 + the checkpoint norm weight; the draft must not get 2 +."""
        target_model, draft_model = _GemmaNorm(), _GemmaNorm()
        payload = LocalSerializedTensor(values=[b"rank0", b"rank1"])
        with patch.object(
            LocalSerializedTensor,
            "get",
            autospec=True,
            side_effect=lambda self, rank: torch.zeros(2),
        ):
            output = self._update(
                [("norm.weight", payload)],
                _cpu_runner(target_model),
                _cpu_runner(draft_model),
                load_format=None,
            )
        self.assertTrue(output.success, output.message)
        for model in (target_model, draft_model):
            self.assertTrue(torch.equal(model.norm.weight.detach(), torch.ones(2)))


class TestDistributedWeightManifest(CustomTestCase):
    def setUp(self):
        self.group = object()
        self.updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: None,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
            _model_update_group={"test": self.group},
        )

    def _receive(self, **changes):
        args = dict(
            names=["w1", "w2"],
            dtypes=["float32", "float32"],
            shapes=[[2], [2]],
            group_name="test",
        )
        args.update(changes)
        return self.updater.receive_weights_from_distributed(**args)

    def test_unequal_metadata_is_rejected_before_receiving_a_prefix(self):
        """A truncated zip reported a successful receive with old weights omitted."""
        cases = (
            {"names": ["w1"]},
            {"names": ["w1", "w2", "w3"]},
            {"names": []},
            {"dtypes": ["float32"]},
            {"dtypes": ["float32"] * 3},
            {"dtypes": []},
            {"shapes": [[2]]},
            {"shapes": [[2]] * 3},
            {"shapes": []},
        )
        for load_format in (None, "flattened_bucket"):
            for changes in cases:
                with (
                    self.subTest(load_format=load_format, changes=changes),
                    patch("torch.distributed.broadcast") as broadcast,
                    patch("torch.empty", wraps=torch.empty) as allocate,
                ):
                    with self.assertRaises(ValueError):
                        self._receive(load_format=load_format, **changes)
                    broadcast.assert_not_called()
                    allocate.assert_not_called()

    def test_invalid_later_entry_does_not_start_earlier_broadcasts(self):
        """An invalid second dtype/shape used to leave the first receive in flight."""
        cases = (
            {"dtypes": ["float32", "not_a_torch_dtype"]},
            {"dtypes": ["float32", "empty"]},
            {"dtypes": ["float32", None]},
            {"shapes": [[2], [-1]]},
            {"shapes": [[2], [1.5]]},
        )
        for changes in cases:
            with (
                self.subTest(changes=changes),
                patch("torch.distributed.broadcast") as broadcast,
            ):
                with self.assertRaises(
                    (AttributeError, TypeError, ValueError, RuntimeError)
                ):
                    self._receive(**changes)
                broadcast.assert_not_called()

    def test_later_allocation_failure_does_not_leave_an_earlier_receive_in_flight(self):
        """Preparing a later buffer must finish before any async receive is posted."""
        first = torch.empty(2)
        with (
            patch("torch.empty", side_effect=[first, RuntimeError("out of memory")]),
            patch("torch.distributed.broadcast") as broadcast,
        ):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self._receive()
            broadcast.assert_not_called()

    def test_valid_scalar_empty_and_mixed_dtype_tensors_keep_their_wire_order(self):
        """Preflight must preserve both native wire formats and async completion."""
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        names = ["scalar", "empty", "vector"]
        payloads = [
            torch.tensor(7.25, dtype=torch.float64),
            torch.empty((0, 3), dtype=torch.float32),
            torch.tensor([9, 10], dtype=torch.int64),
        ]
        bucket = FlattenedTensorBucket(list(zip(names, payloads, strict=True)))
        for load_format in (None, "flattened_bucket"):
            sent = []

            def broadcast(tensor, *, src, group, async_op=False):
                self.assertEqual(src, 0)
                self.assertIs(group, self.group)
                payload = (
                    payloads[len(sent)]
                    if load_format is None
                    else bucket.get_flattened_tensor()
                )
                sent.append(tensor)
                if async_op:
                    return SimpleNamespace(wait=lambda: tensor.copy_(payload))
                tensor.copy_(payload)

            with (
                self.subTest(load_format=load_format),
                patch("torch.distributed.broadcast", side_effect=broadcast),
            ):
                received = self._receive(
                    names=names,
                    dtypes=["double", torch.float32, torch.int64],
                    shapes=[[], [0, 3], torch.Size([2])],
                    load_format=load_format,
                )
                self.assertEqual([name for name, _ in received], names)
                for (_, tensor), expected in zip(received, payloads, strict=True):
                    torch.testing.assert_close(tensor, expected)


if __name__ == "__main__":
    unittest.main()
