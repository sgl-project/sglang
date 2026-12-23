"""Tensor weight payloads are one per engine rank, in pipeline-major order."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import torch

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.entrypoints.http_server_engine import HttpServerEngineAdapter
from sglang.srt.managers.tokenizer_control_mixin import (
    check_one_payload_per_engine_rank,
)
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    unwrap_local_serialized_tensors,
)
from sglang.srt.runtime_context import (
    engine_world_rank,
    engine_world_size,
    get_parallel,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.weight_sync.utils import _engine_rank_trainer_lanes, update_weights
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _payloads_tagged_by_rank(world_size):
    return [
        MultiprocessingSerializer.serialize(torch.full((2,), float(rank)))
        for rank in range(world_size)
    ]


class TestDeserializeOwnRank(unittest.TestCase):
    def setUp(self):
        self.worker = TpModelWorker.__new__(TpModelWorker)
        # The CUDA-IPC reduction patch is process-wide and breaks serializing
        # CPU tensors afterwards.
        patcher = patch("sglang.srt.managers.tp_worker.monkey_patch_torch_reductions")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_later_pipeline_stage_reads_its_world_rank_entry(self):
        with get_parallel().override(tp_size=2, pp_size=2, pp_rank=1, tp_rank=0):
            tensor = self.worker.deserialize_own_rank(_payloads_tagged_by_rank(4))
        self.assertTrue(torch.equal(tensor, torch.full((2,), 2.0)))

    def test_a_single_stage_reads_its_tp_rank_entry(self):
        with get_parallel().override(tp_size=2, pp_size=1, pp_rank=0, tp_rank=1):
            tensor = self.worker.deserialize_own_rank(_payloads_tagged_by_rank(2))
        self.assertTrue(torch.equal(tensor, torch.full((2,), 1.0)))

    def test_unequal_pp_stages_map_every_world_rank_bijectively(self):
        """Stage-local tp_size differs across stages; every rank including coda
        must index its exact WORLD-ordered payload."""
        widths = [2, 4, 2]
        payloads = _payloads_tagged_by_rank(sum(widths))
        seen = []
        for stage, width in enumerate(widths):
            for lane in range(width):
                with get_parallel().override(
                    tp_size=width,
                    pp_size=len(widths),
                    pp_stage_tp_sizes=widths,
                    pp_rank=stage,
                    tp_rank=lane,
                ):
                    world = engine_world_rank(get_parallel())
                    tensor = self.worker.deserialize_own_rank(payloads)
                seen.append(world)
                self.assertTrue(torch.equal(tensor, torch.full((2,), float(world))))
        self.assertEqual(seen, list(range(8)))


class TestSerializePerEngineRank(unittest.TestCase):
    def test_engine_serializes_one_payload_per_engine_rank(self):
        engine = Engine.__new__(Engine)
        with get_parallel().override(tp_size=2, pp_size=2):
            payloads = engine.serialize_tensors_per_rank(
                [("w", torch.zeros(2))], load_format=None
            )
        self.assertEqual(len(payloads), 4)

    def test_unequal_pp_engine_and_http_serialize_sum_of_stage_widths(self):
        """Engine and HTTP sender must emit sum(pp_stage_tp_sizes) payloads, not
        declared tp_size * pp_size."""
        engine = Engine.__new__(Engine)
        with get_parallel().override(tp_size=2, pp_size=3, pp_stage_tp_sizes=[2, 4, 2]):
            self.assertEqual(engine_world_size(get_parallel()), 8)
            payloads = engine.serialize_tensors_per_rank(
                [("w", torch.zeros(2))], load_format=None
            )
            self.assertEqual(len(payloads), 8)
            bucket_payloads = engine.serialize_tensors_per_rank(
                [b"p" for _ in range(8)], load_format="flattened_bucket"
            )
            self.assertEqual(len(bucket_payloads), 8)

        adapter = HttpServerEngineAdapter.__new__(HttpServerEngineAdapter)
        adapter.server_args = ServerArgs(
            model_path="dummy",
            tp_size=2,
            pp_size=3,
            pp_stage_tp_sizes=[2, 4, 2],
        )
        with patch.object(adapter, "_make_request") as make_request:
            adapter.update_weights_from_tensor([("w", torch.zeros(2))])
        body = make_request.call_args.args[1]
        self.assertEqual(len(body["serialized_named_tensors"]), 8)

    def test_http_adapter_posts_one_payload_per_engine_rank(self):
        adapter = HttpServerEngineAdapter.__new__(HttpServerEngineAdapter)
        adapter.server_args = ServerArgs(model_path="dummy", tp_size=2, pp_size=2)
        with patch.object(adapter, "_make_request") as make_request:
            adapter.update_weights_from_tensor([("w", torch.zeros(2))])
        body = make_request.call_args.args[1]
        self.assertEqual(len(body["serialized_named_tensors"]), 4)

    def test_weight_sync_producer_sends_one_payload_per_engine_rank(self):
        engine = Engine.__new__(Engine)
        engine.update_weights_from_tensor = AsyncMock(return_value=(True, "Success"))
        trainer_mesh = MagicMock()
        trainer_mesh["tp"].mesh.size.return_value = (2,)
        trainer_mesh["tp"].mesh.tolist.return_value = [0, 1]
        trainer_mesh["tp"].get_local_rank.return_value = 0

        def gather_both_trainer_ranks(obj, object_gather_list, dst, group):
            [(name, copies)] = obj
            rank_one = [
                MultiprocessingSerializer.serialize(torch.ones(2)) for _ in copies
            ]
            object_gather_list[:] = [obj, [(name, rank_one)]]

        with (
            patch("sglang.srt.utils.patch_torch.monkey_patch_torch_reductions"),
            patch("sglang.srt.weight_sync.utils.dist.broadcast_object_list"),
            patch(
                "sglang.srt.weight_sync.utils.dist.gather_object",
                side_effect=gather_both_trainer_ranks,
            ),
            get_parallel().override(tp_size=2, pp_size=2),
        ):
            asyncio.run(
                update_weights(engine, [("w", torch.zeros(2))], "tp", trainer_mesh)
            )
        request = engine.update_weights_from_tensor.call_args.args[0]
        self.assertEqual(len(request.serialized_named_tensors), 4)
        [(name, handles)] = MultiprocessingSerializer.deserialize(
            request.serialized_named_tensors[3]
        )
        self.assertEqual(name, "w")
        trainer_rank_per_engine_rank = [
            MultiprocessingSerializer.deserialize(v)[0].item() for v in handles.values
        ]
        self.assertEqual(trainer_rank_per_engine_rank, [0, 1, 0, 1])

    def test_weight_sync_producer_end_to_end_across_equal_and_unequal_pp_layouts(self):
        """weight_sync.update_weights must allocate one independently serialized
        copy per consuming engine rank and pass tokenizer, outer worker, and
        nested unwrap checks across every stage width and trainer mesh width."""
        cases = (
            ("equal_2_2_tp2", None, 2, 2, 2, [0, 1, 0, 1]),
            ("unequal_2_4_2_tp2", [2, 4, 2], 2, 3, 2, [0, 1, 0, 1, 0, 1, 0, 1]),
            ("unequal_2_4_2_tp1", [2, 4, 2], 2, 3, 1, [0] * 8),
            ("unequal_2_4_2_tp4", [2, 4, 2], 2, 3, 4, [0, 1, 0, 1, 2, 3, 0, 1]),
            ("unequal_1_4_2_tp1", [1, 4, 2], 1, 3, 1, [0] * 7),
            ("unequal_1_4_2_tp2", [1, 4, 2], 1, 3, 2, [0, 0, 1, 0, 1, 0, 1]),
        )
        worker = TpModelWorker.__new__(TpModelWorker)
        for label, widths, declared_tp, pp_size, trainer_tp, expected_lanes in cases:
            with self.subTest(case=label):
                stage_widths = widths or [declared_tp] * pp_size
                world_size = sum(stage_widths)
                engine = Engine.__new__(Engine)
                engine.update_weights_from_tensor = AsyncMock(
                    return_value=(True, "Success")
                )
                broadcast_state = {}
                gathered_by_lane = [None] * trainer_tp
                serialize_seq = 0
                real_serialize = MultiprocessingSerializer.serialize

                def fake_broadcast(obj_list, src, group):
                    if obj_list[0] is not None:
                        broadcast_state["widths"] = obj_list[0]
                    else:
                        obj_list[0] = broadcast_state["widths"]

                def fake_gather(obj, object_gather_list, dst, group):
                    if object_gather_list is None:
                        gathered_by_lane[current_lane] = obj
                    else:
                        gathered_by_lane[0] = obj
                        object_gather_list[:] = list(gathered_by_lane)

                def tagged_serialize(value):
                    nonlocal serialize_seq
                    if isinstance(value, torch.Tensor):
                        serialize_seq += 1
                        return real_serialize(
                            torch.tensor([float(value[0].item()), float(serialize_seq)])
                        )
                    return real_serialize(value)

                def make_mesh(lane):
                    mesh = MagicMock()
                    mesh["tp"].mesh.size.return_value = (trainer_tp,)
                    mesh["tp"].mesh.tolist.return_value = list(range(trainer_tp))
                    mesh["tp"].get_local_rank.return_value = lane
                    return mesh

                override_kwargs = dict(tp_size=declared_tp, pp_size=pp_size)
                if widths is not None:
                    override_kwargs["pp_stage_tp_sizes"] = widths

                with (
                    patch("sglang.srt.utils.patch_torch.monkey_patch_torch_reductions"),
                    patch(
                        "sglang.srt.managers.tp_worker.monkey_patch_torch_reductions"
                    ),
                    patch(
                        "sglang.srt.model_executor.model_runner_components.weight_updater.monkey_patch_torch_reductions"
                    ),
                    patch(
                        "sglang.srt.weight_sync.utils.dist.broadcast_object_list",
                        side_effect=fake_broadcast,
                    ),
                    patch(
                        "sglang.srt.weight_sync.utils.dist.gather_object",
                        side_effect=fake_gather,
                    ),
                    patch.object(
                        MultiprocessingSerializer,
                        "serialize",
                        side_effect=tagged_serialize,
                    ),
                    get_parallel().override(**override_kwargs),
                ):
                    # Populate broadcast_state on rank 0 first, run non-zero
                    # trainer lanes so gather_object sees every lane's real
                    # per-rank serialized list, then run rank 0 to dispatch.
                    broadcast_state["widths"] = list(stage_widths)
                    for current_lane in range(1, trainer_tp):
                        asyncio.run(
                            update_weights(
                                engine,
                                [("w", torch.full((2,), float(current_lane)))],
                                "tp",
                                make_mesh(current_lane),
                            )
                        )
                    current_lane = 0
                    asyncio.run(
                        update_weights(
                            engine,
                            [("w", torch.full((2,), 0.0))],
                            "tp",
                            make_mesh(0),
                        )
                    )

                    request = engine.update_weights_from_tensor.call_args.args[0]
                    check_one_payload_per_engine_rank(request.serialized_named_tensors)
                    self.assertEqual(len(request.serialized_named_tensors), world_size)
                    self.assertEqual(serialize_seq, world_size)

                    observed_lanes = []
                    observed_copy_ids = []
                    for stage, width in enumerate(stage_widths):
                        for lane in range(width):
                            rank_override = dict(
                                tp_size=width,
                                pp_size=pp_size,
                                pp_rank=stage,
                                tp_rank=lane,
                            )
                            if widths is not None:
                                rank_override["pp_stage_tp_sizes"] = widths
                            with get_parallel().override(**rank_override):
                                named = worker.deserialize_own_rank(
                                    request.serialized_named_tensors
                                )
                                [(name, tensor)] = unwrap_local_serialized_tensors(
                                    named, "cpu"
                                )
                            self.assertEqual(name, "w")
                            observed_lanes.append(int(tensor[0].item()))
                            observed_copy_ids.append(int(tensor[1].item()))
                    self.assertEqual(observed_lanes, expected_lanes)
                    self.assertEqual(len(set(observed_copy_ids)), world_size)

    def test_weight_sync_rejects_invalid_layout_and_mismatched_lane_counts(self):
        with self.assertRaises(ValueError):
            _engine_rank_trainer_lanes([], 2)
        with self.assertRaises(ValueError):
            _engine_rank_trainer_lanes([2, 0, 2], 2)
        with self.assertRaises(ValueError):
            _engine_rank_trainer_lanes([2, 4, 2], 0)

        engine = Engine.__new__(Engine)
        engine.update_weights_from_tensor = AsyncMock(return_value=(True, "Success"))
        mesh = MagicMock()
        mesh["tp"].mesh.size.return_value = (2,)
        mesh["tp"].mesh.tolist.return_value = [0, 1]
        mesh["tp"].get_local_rank.return_value = 0

        def bad_gather(obj, object_gather_list, dst, group):
            [(name, copies)] = obj
            object_gather_list[:] = [obj, [(name, copies[:1])]]

        with (
            patch("sglang.srt.utils.patch_torch.monkey_patch_torch_reductions"),
            patch("sglang.srt.weight_sync.utils.dist.broadcast_object_list"),
            patch(
                "sglang.srt.weight_sync.utils.dist.gather_object",
                side_effect=bad_gather,
            ),
            get_parallel().override(tp_size=2, pp_size=3, pp_stage_tp_sizes=[2, 4, 2]),
        ):
            with self.assertRaisesRegex(
                ValueError, r"trainer lane 1 provided 1.*expected 4"
            ):
                asyncio.run(update_weights(engine, [("w", torch.zeros(2))], "tp", mesh))


class TestPayloadCountCheck(unittest.TestCase):
    def test_a_per_tp_rank_count_is_rejected_under_pipeline_parallelism(self):
        with get_parallel().override(tp_size=2, pp_size=2):
            with self.assertRaisesRegex(ValueError, r"4\b.*got 2"):
                check_one_payload_per_engine_rank([b""] * 2)

    def test_unequal_pp_accepts_world_size_and_rejects_tp_times_pp(self):
        with get_parallel().override(tp_size=2, pp_size=3, pp_stage_tp_sizes=[2, 4, 2]):
            check_one_payload_per_engine_rank([b""] * 8)
            with self.assertRaisesRegex(ValueError, r"8\b.*got 6"):
                check_one_payload_per_engine_rank([b""] * 6)


if __name__ == "__main__":
    unittest.main()
