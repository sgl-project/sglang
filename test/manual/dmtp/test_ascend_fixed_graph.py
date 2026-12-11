import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2
from sglang.srt.speculative.mtp_anchor_ascend import AnchorAscendForward


class FixedAnchorMetadataTests(unittest.TestCase):
    def test_ascend_rejects_non_4096_window_before_adapter_install(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        class AscendAttnBackend(SimpleNamespace):
            pass

        with self.assertRaisesRegex(ValueError, "Non-4096.*Ascend"):
            MTPFirstController.configure_attention(AscendAttnBackend(), window=2048)

    def make_adapter(self, native_offset=True):
        backend = SimpleNamespace(
            page_size=16,
            speculative_num_draft_tokens=8,
            forward_mtp=None,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(12000).reshape(2, 6000)
            ),
            graph_mode=False,
        )
        backend.init_forward_metadata = lambda batch: setattr(
            backend, "graph_mode", False
        )

        def init_out_graph(batch, in_capture=False):
            backend.graph_mode = True
            backend.forward_metadata = SimpleNamespace(seq_lens=batch.seq_lens)
            if native_offset:
                batch.seq_lens.add_(8)
            else:
                backend.forward_metadata.seq_lens = batch.seq_lens + 8
            if batch.seq_lens_cpu is not None:
                backend.forward_metadata.seq_lens_cpu_list = (
                    batch.seq_lens_cpu.int().tolist()
                )

        backend.init_forward_metadata_out_graph = init_out_graph
        return backend, AnchorAscendForward(backend)

    def test_right_aligned_window_and_mask_match_dynamic_slots(self):
        backend, adapter = self.make_adapter()
        prefixes = [37, 5000]
        blocks = torch.arange(16).reshape(2, 8) + 12000
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor(prefixes),
            req_pool_indices=torch.tensor([0, 1]),
            out_cache_loc=blocks,
        )
        adapter.prepare_fixed_metadata(batch)
        for index, prefix in enumerate(prefixes):
            kept = min(prefix, 4096)
            expected = backend.req_to_token_pool.req_to_token[
                index, prefix - kept : prefix
            ]
            self.assertTrue(
                torch.equal(
                    adapter.visible_slots[index, 4096 - kept : 4096], expected
                )
            )
            self.assertTrue(
                torch.equal(adapter.visible_slots[index, 4096:], blocks[index])
            )
            self.assertFalse(adapter.visible_mask[index, : 4096 - kept].any())
            self.assertTrue(adapter.visible_mask[index, 4096 - kept :].all())
        self.assertEqual(adapter.fixed_preparations, 1)

    def test_padded_graph_batch_accepts_only_raw_output_slots(self):
        _, adapter = self.make_adapter()
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([37, 0]),
            req_pool_indices=torch.tensor([0, 0]),
            out_cache_loc=torch.arange(8),
        )
        adapter.prepare_fixed_metadata(batch)
        self.assertTrue(torch.equal(adapter.visible_slots[0, 4096:], torch.arange(8)))
        self.assertTrue((adapter.visible_slots[1, 4096:] == 0).all())
        self.assertFalse(adapter.visible_mask[1, :4096].any())
        self.assertTrue(adapter.visible_mask[1, 4096:].all())

    def test_metadata_wrappers_select_fixed_only_for_graph_verify(self):
        backend, adapter = self.make_adapter()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            seq_lens_cpu=torch.tensor([45]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        backend.init_forward_metadata(batch)
        self.assertFalse(adapter.fixed_mode)
        backend.init_forward_metadata_out_graph(batch)
        self.assertTrue(adapter.fixed_mode)
        self.assertEqual(adapter.fixed_preparations, 0)
        backend.init_forward_metadata_in_graph(batch)
        self.assertEqual(adapter.fixed_preparations, 1)

    def test_in_graph_metadata_unwinds_native_verify_length_offset(self):
        backend, adapter = self.make_adapter(native_offset=True)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            seq_lens_cpu=torch.tensor([45]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        backend.init_forward_metadata_out_graph(batch)
        self.assertEqual(batch.seq_lens.item(), 45)
        backend.init_forward_metadata_in_graph(batch)
        expected = backend.req_to_token_pool.req_to_token[0, :37]
        self.assertTrue(
            torch.equal(adapter.visible_slots[0, 4096 - 37 : 4096], expected)
        )
        self.assertEqual(adapter.visible_mask[0].sum().item(), 45)

    def test_out_graph_rejects_missing_native_verify_length_offset(self):
        backend, adapter = self.make_adapter(native_offset=False)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            seq_lens_cpu=torch.tensor([45]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        with self.assertRaisesRegex(RuntimeError, r"dense.*prefix \+ 8"):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
        self.assertEqual(adapter.fixed_preparations, 0)

    def test_capture_retains_strict_device_length_validation(self):
        backend, _ = self.make_adapter()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            seq_lens_cpu=torch.tensor([45]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        with patch("torch.equal", wraps=torch.equal) as equal:
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
        self.assertEqual(equal.call_count, 2)

    def test_replay_validates_dense_metadata_without_torch_equal(self):
        backend, adapter = self.make_adapter()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            seq_lens_cpu=torch.tensor([45]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        with patch("torch.equal", side_effect=AssertionError("replay host sync")):
            backend.init_forward_metadata_out_graph(batch)
            backend.init_forward_metadata_in_graph(batch)
        self.assertEqual(batch.seq_lens.item(), 45)
        self.assertEqual(adapter.fixed_preparations, 1)

    def test_replay_rejects_independent_metadata_storage_without_torch_equal(self):
        backend, adapter = self.make_adapter(native_offset=False)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            seq_lens_cpu=torch.tensor([45]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        with patch("torch.equal", side_effect=AssertionError("replay host sync")):
            with self.assertRaisesRegex(RuntimeError, r"dense.*prefix \+ 8"):
                backend.init_forward_metadata_out_graph(batch)
        self.assertEqual(adapter.fixed_preparations, 0)

    def test_capture_dispatches_fixed_attention_without_host_lengths(self):
        _, adapter = self.make_adapter()
        adapter.attention = Mock()
        expected = object()
        adapter.attention.fixed_anchor.return_value = expected
        adapter.fixed_mode = True
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            out_cache_loc=torch.arange(16),
        )
        with patch("torch.npu.is_current_stream_capturing", return_value=True):
            result = adapter(torch.zeros(16, 2), None, None, object(), batch)
        self.assertIs(result, expected)
        self.assertEqual(adapter.capture_calls, 1)
        self.assertEqual(adapter.eager_calls, 0)
        adapter.attention.fixed_anchor.assert_called_once()


class GraphPhaseControlTests(unittest.TestCase):
    @staticmethod
    def runner(graph):
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        cls = DecodeCudaGraphRunner if graph else EagerRunner
        runner = cls.__new__(cls)
        runner.can_run_graph = lambda batch: graph
        if graph:
            runner.backend = SimpleNamespace(replay=lambda *args: None)
        return runner

    def make_worker(self, target_graph=True, draft_graph=True, prefill_graph=False):
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        prefill = self.runner(prefill_graph)
        if prefill_graph:
            self.assertNotIsInstance(prefill, EagerRunner)
        worker = DMTPWorkerV2.__new__(DMTPWorkerV2)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                decode_cuda_graph_runner=self.runner(target_graph),
                prefill_cuda_graph_runner=prefill,
            )
        )
        worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=self.runner(draft_graph),
            prefill_cuda_graph_runner=self.runner(True) if prefill_graph else None,
        )
        return worker

    def install(self, worker, mode="on", target="1", draft="1"):
        env = {
            "SGLANG_DMTP_ASCEND_TARGET_GRAPH": target,
            "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": draft,
            "DMTP_GRAPH_MODE": mode,
        }
        with patch.dict(os.environ, env):
            os.environ.pop("DMTP_GRAPH_CONTROL_FILE", None)
            worker._install_graph_experiment()
        return worker

    def test_target_and_draft_controls_are_independent(self):
        for mode, target_enabled, draft_enabled in (
            ("off", False, False),
            ("target", True, False),
            ("draft", False, True),
            ("on", True, True),
        ):
            with self.subTest(mode=mode):
                worker = self.install(self.make_worker(), mode)
                self.assertEqual(
                    worker.target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(object()),
                    target_enabled,
                )
                self.assertEqual(
                    worker.draft_model_runner.decode_cuda_graph_runner.can_run_graph(object()),
                    draft_enabled,
                )

    def test_mode_is_fixed_and_draft_only_blocks_target_replay(self):
        worker = self.install(
            self.make_worker(), mode="draft", target="0", draft="1"
        )
        target = worker.target_worker.model_runner.decode_cuda_graph_runner
        draft = worker.draft_model_runner.decode_cuda_graph_runner
        with patch.dict(os.environ, {"DMTP_GRAPH_MODE": "off"}):
            for _ in range(3):
                self.assertFalse(target.can_run_graph(object()))
                self.assertTrue(draft.can_run_graph(object()))
                self.assertEqual(worker._graph_experiment_mode(), "draft")
        self.assertEqual(getattr(worker, "_target_replay_counts", {}), {})
        self.assertEqual(set(worker._draft_replay_counts), set())

    def test_legacy_control_file_is_rejected_instead_of_read_per_rank(self):
        worker = self.make_worker()
        with patch.dict(
            os.environ,
            {
                "DMTP_GRAPH_CONTROL_FILE": "rank-dependent-mode",
                "DMTP_GRAPH_MODE": "on",
                "SGLANG_DMTP_ASCEND_TARGET_GRAPH": "1",
                "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "1",
            },
        ):
            with self.assertRaisesRegex(ValueError, "CONTROL_FILE was removed"):
                worker._install_graph_experiment()

    def test_enabled_graph_rejects_eager_decode_runner(self):
        for target_graph, draft_graph, target_flag, draft_flag in (
            (False, True, "1", "0"),
            (True, False, "0", "1"),
        ):
            with self.subTest(target=target_flag, draft=draft_flag):
                worker = self.make_worker(target_graph, draft_graph)
                with self.assertRaisesRegex(ValueError, "full decode graph capture"):
                    self.install(worker, target=target_flag, draft=draft_flag)

    def test_prefill_graph_is_rejected_before_first_request(self):
        worker = self.make_worker(target_graph=False, prefill_graph=True)
        with self.assertRaisesRegex(ValueError, "eager target prefill"):
            self.install(worker)

class GraphPhaseProfilerTests(unittest.TestCase):
    def test_finish_round_writes_tail_without_another_round(self):
        import json
        from unittest.mock import patch

        class Event:
            def record(self, stream):
                pass

            def query(self):
                return True

            def elapsed_time(self, other):
                return 3.5

        with tempfile.TemporaryDirectory() as directory:
            from sglang.srt.speculative.dmtp_worker import GraphPhaseProfiler

            profiler = GraphPhaseProfiler.__new__(GraphPhaseProfiler)
            profiler.path = Path(directory) / "rank0.jsonl"
            profiler.pending = []
            profiler.current = {"serial": 1, "events": []}
            profiler.round_start = Event()
            profiler.round_wall = 0.0
            with (
                patch("torch.npu.current_stream", return_value=object()),
                patch("torch.npu.Event", return_value=Event()),
                patch("torch.npu.synchronize") as synchronize,
            ):
                profiler.finish_round()
            self.assertEqual(profiler.pending, [])
            self.assertIsNone(profiler.current)
            record = json.loads(profiler.path.read_text())
            self.assertEqual(record["events"][-1]["label"], "round")
            self.assertEqual(record["events"][-1]["npu_ms"], 3.5)
            synchronize.assert_called_once_with()


class AscendPrefixReplayTests(unittest.TestCase):
    @staticmethod
    def make_controller(native, cache, final):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = native
        controller.ascend_backend = True
        controller.ascend_sequential = False
        controller.native_replay_chunk_size = 256
        controller.final_buffer = final
        controller.target_hidden_cache = cache
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False
        return controller

    def test_graph_recipe_uses_bounded_native_prefix_chunks(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        calls = []

        class Native:
            target_mapping = SimpleNamespace(req_to_token=torch.arange(16).reshape(1, -1))
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(16).reshape(1, -1)
                    )
                )
            )
            bridge = None

            def append(self, tokens, hidden, reqs, slots, prefixes, lengths, *, continuation=False):
                calls.append((prefixes, lengths, continuation))
                return (tokens + 1000).reshape(-1, 1)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = Native()
        controller.ascend_backend = True
        controller.ascend_sequential = False
        controller.native_replay_chunk_size = 4
        controller.final_buffer = torch.tensor([[100], [101]])
        controller.target_hidden_cache = (1000 + torch.arange(16)).reshape(-1, 1)
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False
        request = SimpleNamespace(
            extend_is_final=True, get_fill_ids=lambda: [*range(8), 100, 101]
        )
        batch = SimpleNamespace(
            extend_lens=[2],
            prefix_lens=[8],
            input_ids=torch.tensor([100, 101]),
            out_cache_loc=torch.tensor([8, 9]),
            req_pool_indices=torch.tensor([0]),
            reqs=[request],
        )
        controller.prefill(batch, torch.tensor([999]), torch.zeros(2, 1))
        self.assertEqual(
            calls,
            [([0], [4], False), ([4], [4], True), ([8], [2], True)],
        )
        self.assertEqual(controller.states[0].hidden.item(), 1999)


    def test_long_initial_prefill_is_bounded_too(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        calls = []

        class Native:
            bridge = None

            def append(self, tokens, hidden, reqs, slots, prefixes, lengths, *, continuation=False):
                calls.append((tokens.tolist(), prefixes, lengths, continuation))
                return (tokens + 1000).reshape(-1, 1)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = Native()
        controller.ascend_backend = True
        controller.ascend_sequential = False
        controller.native_replay_chunk_size = 4
        controller.final_buffer = torch.arange(100, 110).reshape(-1, 1)
        controller.target_hidden_cache = None
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False
        batch = SimpleNamespace(
            extend_lens=[10],
            prefix_lens=[0],
            input_ids=torch.arange(100, 110),
            out_cache_loc=torch.arange(10),
            req_pool_indices=torch.tensor([0]),
            reqs=[SimpleNamespace(extend_is_final=True)],
        )
        controller.prefill(batch, torch.tensor([999]), torch.zeros(10, 1))
        self.assertEqual(
            [(prefixes, lengths, continuation) for _, prefixes, lengths, continuation in calls],
            [([0], [4], False), ([4], [4], True), ([8], [2], True)],
        )
        self.assertEqual(
            [token for tokens, _, _, _ in calls for token in tokens],
            [*range(101, 110), 999],
        )

    def test_prefill_without_final_chunk_metadata_fails_closed(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        native = SimpleNamespace(bridge=None, append=Mock())
        controller = self.make_controller(
            native, None, torch.arange(100, 104).reshape(-1, 1)
        )
        batch = SimpleNamespace(
            extend_lens=[4],
            prefix_lens=[0],
            input_ids=torch.arange(100, 104),
            out_cache_loc=torch.arange(4),
            req_pool_indices=torch.tensor([0]),
            reqs=[SimpleNamespace(get_fill_ids=lambda: list(range(4)))],
        )
        with self.assertRaisesRegex(ValueError, "final-chunk metadata"):
            controller.prefill(batch, torch.tensor([999]), torch.zeros(4, 1))
        native.append.assert_not_called()

    def test_cold_32k_prefill_replays_once_after_the_final_target_chunk(self):
        total = 32768
        width = 256
        mapping = torch.arange(total).reshape(1, -1)
        calls = []

        class Native:
            bridge = None
            target_mapping = SimpleNamespace(req_to_token=mapping)
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    req_to_token_pool=SimpleNamespace(req_to_token=mapping)
                )
            )

            def append(
                self,
                tokens,
                hidden,
                reqs,
                slots,
                prefixes,
                lengths,
                *,
                continuation=False,
            ):
                calls.append((prefixes, lengths, continuation, tokens.numel()))
                return (tokens + 1000).reshape(-1, 1)

        cache = torch.empty(total, 1, dtype=torch.int64)
        controller = self.make_controller(
            Native(), cache, torch.empty(width, 1, dtype=torch.int64)
        )
        request = SimpleNamespace(
            full_untruncated_fill_ids=list(range(total)), extend_end=0
        )
        request.get_fill_ids = lambda: request.full_untruncated_fill_ids[
            : request.extend_end
        ]
        for prefix in range(0, total, width):
            request.extend_end = prefix + width
            controller.final_buffer = (
                1000 + torch.arange(prefix, prefix + width)
            ).reshape(-1, 1)
            batch = SimpleNamespace(
                extend_lens=[width],
                prefix_lens=[prefix],
                input_ids=torch.arange(prefix, prefix + width),
                out_cache_loc=torch.arange(prefix, prefix + width),
                req_pool_indices=torch.tensor([0]),
                reqs=[request],
            )
            controller.prefill(batch, torch.tensor([999]), torch.zeros(width, 1))
            if prefix + width < total:
                self.assertFalse(calls)
                self.assertFalse(controller.states)

        self.assertEqual(len(calls), total // width)
        self.assertEqual(sum(call[3] for call in calls), total)
        self.assertEqual(calls[-1][:3], ([total - width], [width], True))
        self.assertEqual(controller.states[0].anchor, total)
        self.assertTrue(
            torch.equal(cache.flatten(), 1000 + torch.arange(total))
        )

    def test_mixed_prefill_defers_only_incomplete_requests(self):
        mapping = torch.arange(64).reshape(2, 32)
        calls = []

        class Native:
            bridge = None
            target_mapping = SimpleNamespace(req_to_token=mapping)
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    req_to_token_pool=SimpleNamespace(req_to_token=mapping)
                )
            )

            def append(
                self,
                tokens,
                hidden,
                reqs,
                slots,
                prefixes,
                lengths,
                *,
                continuation=False,
            ):
                calls.append(
                    {
                        "tokens": tokens.tolist(),
                        "reqs": reqs.tolist(),
                        "prefixes": prefixes,
                        "lengths": lengths,
                        "continuation": continuation,
                    }
                )
                return (tokens + 1000).reshape(-1, 1)

        def request(ids):
            result = SimpleNamespace(
                full_untruncated_fill_ids=ids,
                extend_end=len(ids),
                extend_is_final=True,
            )
            result.get_fill_ids = lambda: result.full_untruncated_fill_ids[
                : result.extend_end
            ]
            return result

        first = request(list(range(4)))
        second = request(list(range(100, 112)))
        second.extend_end = 4
        second.extend_is_final = False
        controller = self.make_controller(
            Native(),
            torch.empty(64, 1, dtype=torch.int64),
            torch.arange(1000, 1008).reshape(-1, 1),
        )
        controller.native_replay_chunk_size = 4
        batch = SimpleNamespace(
            extend_lens=[4, 4],
            prefix_lens=[0, 0],
            input_ids=torch.tensor([0, 1, 2, 3, 100, 101, 102, 103]),
            out_cache_loc=torch.tensor([0, 1, 2, 3, 32, 33, 34, 35]),
            req_pool_indices=torch.tensor([0, 1]),
            reqs=[first, second],
        )
        controller.prefill(batch, torch.tensor([999, 888]), torch.zeros(8, 1))
        self.assertEqual(list(controller.states), [0])
        self.assertEqual([call["reqs"] for call in calls], [[0]])

        second.extend_end = 12
        second.extend_is_final = True
        controller.final_buffer = torch.arange(1008, 1016).reshape(-1, 1)
        batch = SimpleNamespace(
            extend_lens=[8],
            prefix_lens=[4],
            input_ids=torch.arange(104, 112),
            out_cache_loc=torch.arange(36, 44),
            req_pool_indices=torch.tensor([1]),
            reqs=[second],
        )
        controller.prefill(batch, torch.tensor([888]), torch.zeros(8, 1))
        self.assertEqual([call["reqs"] for call in calls], [[0], [1], [1], [1]])
        self.assertEqual(
            [token for call in calls[1:] for token in call["tokens"]],
            [*range(101, 112), 888],
        )
        self.assertEqual(
            [call["continuation"] for call in calls[1:]],
            [False, True, True],
        )
        self.assertEqual(set(controller.states), {0, 1})


class NativeAttentionMaskTests(unittest.TestCase):
    def test_final_32k_chunk_mask_covers_the_complete_history(self):
        from sglang.srt.speculative.mtp_anchor_ascend import _attention

        with patch(
            "sglang.srt.speculative.mtp_anchor_ascend.scaled_dot_product_attention",
            return_value=torch.zeros(1, 1, 256, 1),
        ) as attention:
            _attention(
                torch.zeros(256, 1, 1),
                torch.zeros(32768, 1, 1),
                torch.zeros(32768, 1, 1),
                scale=1.0,
                causal=True,
            )
        mask = attention.call_args.kwargs["attn_mask"]
        self.assertEqual(mask.shape, (256, 32768))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.numel(), 8 * 1024 * 1024)


class GraphRecipeValidationTests(unittest.TestCase):
    @staticmethod
    def fields():
        return {
            "enable_lora": False,
            "enable_two_batch_overlap": False,
            "enable_unified_memory": False,
            "speculative_dflash_draft_kv_ring": False,
            "disaggregation_mode": "null",
            "speculative_draft_attention_backend": "ascend",
            "quantization": None,
            "enable_strict_thinking": False,
            "enable_hierarchical_cache": False,
            "disable_overlap_schedule": True,
            "page_size": 16,
            "speculative_num_draft_tokens": 8,
            "max_running_requests": 2,
        }

    def test_online_parity_switch_is_rejected(self):
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import validate_recipe

        with (
            get_context().override_server_args(**self.fields()),
            patch.dict(
                os.environ,
                {
                    "SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK": "1",
                    "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "1",
                    "SGLANG_DMTP_ASCEND_TARGET_GRAPH": "1",
                },
            ),
            self.assertRaisesRegex(ValueError, "separate processes"),
        ):
            validate_recipe()

    def test_graph_recipe_errors_name_the_actual_constraint(self):
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import validate_recipe

        cases = (
            ("0", False, True, "eager mode requires decode and prefill graphs"),
            ("1", False, False, "overlap scheduling.*disabled"),
            ("1", True, True, "graph prototype requires decode graphs"),
        )
        for target_graph, graphs_disabled, overlap_disabled, message in cases:
            fields = self.fields()
            fields["disable_overlap_schedule"] = overlap_disabled
            env = {
                "SGLANG_DMTP_ASCEND_TARGET_GRAPH": target_graph,
                "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "0",
                "SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK": "0",
            }
            with (
                self.subTest(message=message),
                get_context().override_server_args(**fields),
                patch(
                    "sglang.srt.speculative.dmtp_runtime.cuda_graph_fully_disabled",
                    return_value=graphs_disabled,
                ),
                patch.dict(os.environ, env),
                self.assertRaisesRegex(ValueError, message),
            ):
                validate_recipe()

    def test_recipe_rejects_legacy_control_file(self):
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import validate_recipe

        with (
            get_context().override_server_args(**self.fields()),
            patch.dict(os.environ, {"DMTP_GRAPH_CONTROL_FILE": "rank-mode"}),
            self.assertRaisesRegex(ValueError, "CONTROL_FILE was removed"),
        ):
            validate_recipe()


class SelectorScopeTests(unittest.TestCase):
    def test_draft_graph_does_not_enable_selector_graphs(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = SimpleNamespace(bridge=object())
        controller.two_graphs = False
        controller.worker = SimpleNamespace(
            draft_model_runner=SimpleNamespace(
                decode_cuda_graph_runner=SimpleNamespace(captured_req_width=8)
            )
        )
        env = {
            "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "1",
            "SGLANG_MTP_PREFIX_CONDITIONER_GRAPH": "0",
            "SGLANG_MTP_PREFIX_HEAD_CONDITIONER_GRAPH": "0",
        }
        with (
            patch.dict(os.environ, env),
            patch(
                "sglang.srt.speculative.dmtp_selector_graph.DMTPSelectorGraphs",
                return_value=SimpleNamespace(last_used=False),
            ) as selector,
        ):
            controller.init_graphs()
        self.assertEqual(selector.call_count, 2)
        self.assertTrue(
            all(not call.kwargs["enable_graph"] for call in selector.call_args_list)
        )


class DecodeGraphCaptureTests(unittest.TestCase):
    def test_ascend_anchor_adapter_passes_draft_capture_guard(self):
        class CaptureReached(Exception):
            pass

        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.ragged_verify_mode = False
        runner.captured_req_width = 8
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(mtp_prefix_graph_preconditioned=True)
        )
        forward_batch = SimpleNamespace(moe_num_token_non_padded=None)
        runner.capture_prepare = Mock(
            return_value=(forward_batch, SimpleNamespace(mtp_anchor_ascend=object()), None)
        )
        runner.tbo_plugin = SimpleNamespace(
            capture_one_batch_size=Mock(side_effect=CaptureReached)
        )
        config = SimpleNamespace(graph=SimpleNamespace(debug_cuda_graph=False))
        with patch(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_exec",
            return_value=config,
        ):
            with self.assertRaises(CaptureReached):
                runner.capture_one_shape(1, Mock())
        self.assertTrue(forward_batch.mtp_prefix_scheduler_ready)
        self.assertTrue(forward_batch.mtp_prefix_preconditioned)


if __name__ == "__main__":
    unittest.main()
