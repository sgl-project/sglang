import hashlib
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import prefill_cuda_graph_runner
from sglang.srt.model_executor.runner import qwen4_prefill_overlap as overlap
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.prefill_overlap_plans import QWEN4_DEFAULT_MODE, QWEN4_FOUR_CHUNK_MODE
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def batch(**overrides):
    fields = dict(
        batch_size=1,
        input_ids=torch.empty(overlap.ROWS, dtype=torch.int64),
        global_num_token_non_padded_cpu=overlap.ROWS,
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=[overlap.ROWS],
        extend_prefix_lens_cpu=[0],
        spec_info=None,
        contains_mm_inputs=lambda: False,
        mamba_track_mask=None,
        input_embeds=None,
        replace_embeds=None,
        mm_input_embeds=None,
    )
    return SimpleNamespace(**(fields | overrides))


class TestQwen4PrefillOverlap(CustomTestCase):
    def test_compiled_forward_uses_ordinary_path(self):
        def forward(x):
            if overlap.current_overlap() is None:
                return x + 1
            return x + 2

        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        x = torch.tensor([1])
        with overlap.capture_overlap(object()):
            torch.testing.assert_close(forward(x), torch.tensor([3]))
            torch.testing.assert_close(compiled(x), torch.tensor([2]))
        self.assertIsNone(overlap.current_overlap())

    def test_prefill_route_log_matches_request_and_rank(self):
        half_rows = overlap.ROWS // 2
        item = batch(
            rids=["qwen4-route-fixture"],
            num_running_decode_reqs=4,
            extend_seq_lens_cpu=[half_rows],
            extend_prefix_lens_cpu=[half_rows],
        )
        log_route = forward_batch_info.ForwardBatch.log_prefill_graph_route
        flag = forward_batch_info.envs.SGLANG_LOG_PREFILL_GRAPH_ROUTE
        with (
            patch.object(flag, "get", return_value=True),
            patch.object(
                forward_batch_info, "get_parallel", return_value=Mock(tp_rank=2)
            ),
            self.assertLogs(forward_batch_info.logger, level="INFO") as logs,
        ):
            log_route(item, "ordinary", overlap.ROWS)
        payload = json.loads(logs.output[0].split("PREFILL_GRAPH_ROUTE ", 1)[1])
        digest = hashlib.blake2b(b"qwen4-route-fixture", digest_size=8).digest()
        self.assertEqual(
            payload,
            {
                "tp_rank": 2,
                "route": "ordinary",
                "bucket": overlap.ROWS,
                "mode": "EXTEND",
                "running_decode": 4,
                "rids": [int.from_bytes(digest, "little", signed=True)],
                "extend_lens": [half_rows],
                "prefix_lens": [half_rows],
            },
        )
        with patch.object(forward_batch_info.logger, "info") as record:
            with patch.object(flag, "get", return_value=False):
                log_route(item, "ordinary", overlap.ROWS)
            with patch.object(flag, "get", return_value=True):
                log_route(batch(rids=None), "ordinary", overlap.ROWS)
                log_route(
                    batch(rids=item.rids, forward_mode=ForwardMode.DECODE), "eager"
                )
            record.assert_not_called()

    def test_only_cold_eight_k_uses_variant(self):
        self.assertTrue(overlap.eligible_batch(batch()))
        for overrides in (
            {"batch_size": 2},
            {"extend_prefix_lens_cpu": [128]},
            {"extend_seq_lens_cpu": [4096]},
            {"global_num_token_non_padded_cpu": 4096},
            {"mamba_track_mask": torch.ones(1, dtype=torch.bool)},
            {"logical_forward_mode": ForwardMode.MIXED},
            {"forward_mode": ForwardMode.DECODE},
            {"spec_info": object()},
            {"contains_mm_inputs": lambda: True},
        ):
            with self.subTest(overrides=overrides):
                self.assertFalse(overlap.eligible_batch(batch(**overrides)))

    def test_capture_headroom_gate_keeps_the_ordinary_graph(self):
        gib = 1 << 30
        default, alternative = QWEN4_DEFAULT_MODE, QWEN4_FOUR_CHUNK_MODE
        cases = (
            (("off", "off"), [0, 0], False),
            ((default, "off"), [12 * gib, 12 * gib], False),
            ((default, alternative), [16 * gib, 16 * gib], False),
            ((default, default), [12 * gib, 12 * gib - 1], False),
            ((default, default), [16 * gib, 12 * gib], True),
            ((alternative, alternative), [12 * gib, 12 * gib - 1], False),
            ((alternative, alternative), [16 * gib, 12 * gib], True),
        )
        for modes, free_by_rank, admitted in cases:
            votes = [
                ((mode, free_bytes) if mode != "off" else None, None)
                for mode, free_bytes in zip(modes, free_by_rank)
            ]
            for rank, mode in enumerate(modes):
                free_bytes = free_by_rank[rank]
                with self.subTest(mode=mode, rank=rank, admitted=admitted):
                    group = Mock(world_size=2, rank_in_group=rank)
                    group.all_gather_object.return_value = votes
                    capture_runner = SimpleNamespace(
                        model_runner=SimpleNamespace(device="cuda", gpu_id=rank),
                        max_context_size=None,
                        capture_num_tokens=[overlap.ROWS],
                        _capture_shape=Mock(),
                        _capture_tp_prefill_overlap=Mock(),
                        _resolve_overlap_plan=Mock(
                            return_value=SimpleNamespace(mode=mode, source="test")
                        ),
                        _qwen4_overlap=SimpleNamespace(
                            chunk_rows=2048 if mode == alternative else 4096
                        ),
                        _qwen_bcg_hc_sidechannel=True,
                        use_captured_attn_metadata=True,
                        enable_cp_bcg_capture=False,
                        _capture_chunked_prefix=False,
                        _capture_req_slots=1,
                        capture_one_shape=Mock(),
                    )

                    def read_free_memory(device):
                        capture_runner._capture_shape.assert_called_once_with(
                            overlap.ROWS
                        )
                        self.assertEqual(device, rank)
                        return free_bytes, 96 * gib

                    with (
                        patch.object(
                            prefill_cuda_graph_runner, "get_available_gpu_memory"
                        ),
                        patch.object(
                            prefill_cuda_graph_runner,
                            "get_parallel",
                            return_value=SimpleNamespace(tp_rank=1, tp_group=group),
                        ),
                        patch.object(
                            prefill_cuda_graph_runner,
                            "get_exec",
                            return_value=SimpleNamespace(graph=object()),
                        ),
                        patch.object(
                            prefill_cuda_graph_runner,
                            "get_foundry_adapter",
                            return_value=SimpleNamespace(enabled=False),
                        ),
                        patch.object(
                            torch.cuda, "mem_get_info", side_effect=read_free_memory
                        ) as mem_get_info,
                    ):
                        PrefillCudaGraphRunner._capture_one_stream(capture_runner)

                    capture_runner._capture_shape.assert_called_once_with(overlap.ROWS)
                    if admitted:
                        capture_runner.capture_one_shape.assert_called_once_with(
                            overlap.ROWS, overlap_mode=mode
                        )
                    else:
                        capture_runner.capture_one_shape.assert_not_called()
                    if mode == "off":
                        mem_get_info.assert_not_called()
                        group.all_gather_object.assert_not_called()
                    else:
                        group.all_gather_object.assert_called_once_with(votes[rank])

    def test_tp4_keeps_existing_graph_without_optional_setup(self):
        group = Mock(world_size=4, rank_in_group=0)
        parallel = SimpleNamespace(tp_rank=1, tp_group=group)
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(device="cuda", gpu_id=0),
            max_context_size=None,
            capture_num_tokens=[overlap.ROWS],
            _capture_shape=Mock(),
            _capture_tp_prefill_overlap=Mock(),
            _resolve_overlap_plan=Mock(
                return_value=SimpleNamespace(mode=QWEN4_FOUR_CHUNK_MODE, source="test")
            ),
            _qwen_bcg_hc_sidechannel=True,
            capture_one_shape=Mock(),
        )
        with (
            patch.object(prefill_cuda_graph_runner, "get_available_gpu_memory"),
            patch.object(
                prefill_cuda_graph_runner, "get_parallel", return_value=parallel
            ),
            patch.object(
                prefill_cuda_graph_runner,
                "get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(enable_tp_chunk_overlap_prefill=True)
                ),
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(overlap, "_prepare_local") as prepare,
            patch.object(overlap, "has_capture_headroom") as headroom,
        ):
            PrefillCudaGraphRunner._capture_one_stream(runner)
            self.assertIsNone(overlap.build_overlap(None, None, QWEN4_DEFAULT_MODE))
        runner._capture_shape.assert_called_once_with(overlap.ROWS)
        runner.capture_one_shape.assert_not_called()
        headroom.assert_not_called()
        prepare.assert_not_called()
        group.all_gather_object.assert_not_called()

    def test_tp2_rank_decline_prevents_split_collectives(self):
        for candidate in (object(), None):
            group = Mock(world_size=2)
            group.all_gather_object.return_value = [(True, None), (False, None)]
            with (
                patch.object(overlap, "_prepare_local", return_value=candidate),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(tp_group=group),
                ),
                patch.object(overlap, "_qualify_reduction") as qualify,
            ):
                self.assertIsNone(overlap.build_overlap(None, None, QWEN4_DEFAULT_MODE))
            group.all_gather_object.assert_called_once_with(
                (candidate is not None, None)
            )
            qualify.assert_not_called()

    def test_capture_owner_release_order_and_recapture(self):
        capture_runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        calls = Mock()
        capture_runner.backend = calls.backend
        capture_runner.device_module = calls.device
        capture_runner._capture_chunked_prefix = False
        key = capture_runner._qwen4_overlap_key()
        calls.owner.mode = QWEN4_DEFAULT_MODE
        capture_runner._qwen4_overlap = calls.owner
        capture_runner.attn_metadata_buffers = {key: object(), ShapeKey(key.size): 1}

        self.assertEqual(capture_runner._shape_key(key.size, batch()), key)
        self.assertEqual(
            capture_runner._shape_key(key.size, batch(extend_prefix_lens_cpu=[16])),
            ShapeKey(key.size),
        )
        capture_runner.release_qwen4_overlap()
        capture_runner.release_qwen4_overlap()
        self.assertEqual(
            [entry[0] for entry in calls.mock_calls],
            ["device.synchronize", "backend.discard_shape"],
        )
        self.assertEqual(capture_runner.attn_metadata_buffers, {ShapeKey(key.size): 1})
        self.assertEqual(
            capture_runner._shape_key(key.size, batch()), ShapeKey(key.size)
        )

        calls.new_owner.mode = QWEN4_FOUR_CHUNK_MODE
        capture_runner._qwen4_overlap = calls.new_owner
        alternate_key = capture_runner._qwen4_overlap_key(QWEN4_FOUR_CHUNK_MODE)
        self.assertNotEqual(key, alternate_key)
        self.assertEqual(capture_runner._shape_key(key.size, batch()), alternate_key)
        capture_runner.release_qwen4_overlap()
        calls.backend.discard_shape.assert_called_with(alternate_key)
        self.assertIsNone(capture_runner._qwen4_overlap)

    def test_setup_errors_reach_every_rank(self):
        group = Mock()
        group.all_gather_object.return_value = [
            (True, None),
            (False, "RuntimeError: broken local route"),
            (True, None),
            (True, None),
        ]
        with self.assertRaisesRegex(RuntimeError, "broken local route"):
            overlap.validate_local_setup(group, object)
        group.all_gather_object.assert_called_once_with((True, None))

    def test_scope_restores_default_after_failed_capture(self):
        marker = object()
        self.assertIsNone(overlap.current_overlap())
        with self.assertRaisesRegex(RuntimeError, "capture interrupted"):
            with overlap.capture_overlap(marker):
                self.assertIs(overlap.current_overlap(), marker)
                raise RuntimeError("capture interrupted")
        self.assertIsNone(overlap.current_overlap())


if __name__ == "__main__":
    unittest.main()
