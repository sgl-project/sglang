import asyncio
import os
import pickle
import threading
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from sglang.srt.observability.detokenizer_load import (
    DetokenizerWorkerLoad,
    compare_worker_load,
)
from sglang.srt.sampling.sampling_mask import SamplingMaskChunk
from sglang.srt.utils.weight_versions import WeightVersionSpan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    run_in_child,
)

maybe_stub_sgl_kernel()

from sglang.srt.beam_search.types import BeamSearchSequence
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct, multi_tokenizer_mixin
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchEmbeddingOutput,
    BatchStrOutput,
    BatchTokenIDOutput,
    BeamSearchOutput,
    ConfigureLoggingReq,
    RequestOutputStats,
)
from sglang.srt.managers.multi_tokenizer_mixin import (
    MultiDetokenizerRouter,
    MultiHttpWorkerDetokenizerMixin,
    MultiTokenizerRouter,
    _handle_output_by_index,
    _handle_output_by_indices,
    _send_output_to_tokenizer_workers,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _run_detokenizer_router_child(worker_ipcs, server_args, port_args):
    from sglang.srt.managers import io_struct
    from sglang.srt.managers.multi_tokenizer_mixin import (
        run_multi_detokenizer_router_process,
    )
    from sglang.srt.runtime_context import reset_context

    reset_context()
    io_struct._USE_PICKLE_IPC = True
    run_multi_detokenizer_router_process(
        worker_ipcs, server_args, port_args, enable_metrics=False
    )


def _request_stats(prompt_tokens, cached_tokens, cached_tokens_details=None):
    return RequestOutputStats(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        cached_tokens_details=cached_tokens_details,
        retraction_count=0,
        image_tokens=0,
        audio_tokens=0,
        video_tokens=0,
        time_stats=None,
    )


_REQUEST_STATS_1 = _request_stats(20, 4, {"device": 1, "host": 3})


def _make_batch_str_output() -> BatchStrOutput:
    return BatchStrOutput(
        rids=["rid-0", "rid-1"],
        spec_verify_ct=[0, 0],
        spec_num_correct_drafts=[0, 0],
        spec_correct_drafts_histogram=[[], []],
        finished_reasons=[None, {"type": "length"}],
        output_strs=["first", "second"],
        # Rows [1] and [2, 3].
        output_ids_flat=array("q", [1, 2, 3]),
        output_ids_offsets=[0, 1, 3],
        completion_tokens=[1, 2],
        reasoning_tokens=[0, 0],
        # Only rid-1 has new request stats in this step.
        request_stats=[None, _REQUEST_STATS_1],
        input_token_logprobs_val=[[], []],
        input_token_logprobs_idx=[[], []],
        output_token_logprobs_val=[[], []],
        output_token_logprobs_idx=[[], []],
        input_top_logprobs_val=[[], []],
        input_top_logprobs_idx=[[], []],
        output_top_logprobs_val=[[], []],
        output_top_logprobs_idx=[[], []],
        input_token_ids_logprobs_val=[[], []],
        input_token_ids_logprobs_idx=[[], []],
        output_token_ids_logprobs_val=[[], []],
        output_token_ids_logprobs_idx=[[], []],
        output_token_entropy_val=[0.0, 0.0],
        output_token_sampling_mask=[
            SamplingMaskChunk(
                lengths=np.array([2], np.int32),
                token_ids=np.array([7, 8], np.int32),
                logprobs=np.array([-0.5, -1.0], np.float32),
            ),
            SamplingMaskChunk(
                lengths=np.array([1], np.int32),
                token_ids=np.array([9], np.int32),
                logprobs=np.array([0.0], np.float32),
            ),
        ],
        output_hidden_states=[None, None],
        routed_experts=[None, None],
        indexer_topk=[None, None],
        placeholder_tokens_idx=[None, None],
        placeholder_tokens_val=[None, None],
        weight_versions=[
            [
                WeightVersionSpan(version="v1", start=0, end=3),
                WeightVersionSpan(version="v2", start=3, end=5),
            ],
            [WeightVersionSpan(version="v2", start=0, end=2)],
        ],
        input_top_logprobs_val_flat=[np.array([[1.0]], np.float32), None],
        input_top_logprobs_idx_flat=[np.array([[1]], np.int32), None],
        input_top_logprobs_flat_null_prefix=[0, None],
        beam_search_output=[
            BeamSearchOutput(
                sequences=[
                    BeamSearchSequence(tokens=[11], cum_logprob=-1.0),
                ]
            ),
            None,
        ],
        token_steps=[[1], [2]],
        prefill_weight_versions=[
            [WeightVersionSpan(version="v0", start=0, end=7)],
            None,
        ],
    )


def _make_batch_token_id_output() -> BatchTokenIDOutput:
    return BatchTokenIDOutput(
        rids=["token-rid-0", "token-rid-1"],
        # OutputStreamer leaves the spec_* lists empty without speculative decoding.
        spec_verify_ct=[],
        spec_num_correct_drafts=[],
        spec_correct_drafts_histogram=[],
        spec_num_block_accept_tokens=[],
        spec_num_cap_tokens=[],
        spec_cap_lens_histogram=[],
        finished_reasons=[None, None],
        # Rows [1] and [].
        output_ids_flat=array("q", [1]),
        output_ids_offsets=[0, 1, 1],
        reasoning_tokens=[0, 0],
        completion_tokens=[1, 2],
        input_token_logprobs_val=[[], []],
        input_token_logprobs_idx=[[], []],
        output_token_logprobs_val=[[], []],
        output_token_logprobs_idx=[[], []],
        input_top_logprobs_val=[[], []],
        input_top_logprobs_idx=[[], []],
        output_top_logprobs_val=[[], []],
        output_top_logprobs_idx=[[], []],
        input_token_ids_logprobs_val=[[], []],
        input_token_ids_logprobs_idx=[[], []],
        output_token_ids_logprobs_val=[[], []],
        output_token_ids_logprobs_idx=[[], []],
        output_token_entropy_val=[None, None],
        output_token_sampling_mask=[None, None],
        output_hidden_states=[None, None],
        routed_experts=[None, None],
        indexer_topk=[None, None],
        placeholder_tokens_idx=[None, None],
        placeholder_tokens_val=[None, None],
    )


def _make_batch_embedding_output() -> BatchEmbeddingOutput:
    return BatchEmbeddingOutput(
        rids=["embedding-rid-0", "embedding-rid-1"],
        finished_reasons=[None, None],
        embeddings=[[0.1, 0.2], [0.3, 0.4]],
        request_stats=[_request_stats(10, 3), _request_stats(20, 4)],
        placeholder_tokens_idx=[None, None],
        placeholder_tokens_val=[None, None],
    )


def _make_router(targets_by_rid=None) -> MultiDetokenizerRouter:
    router = MultiDetokenizerRouter.__new__(MultiDetokenizerRouter)
    router.ipc_name_list = ["detok-a", "detok-b"]
    router.num_workers = 2
    router._pick = (targets_by_rid or {}).__getitem__
    return router


async def _cancel_loop_tasks():
    tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class TestMultiTokenizerMixin(CustomTestCase):
    def test_tokenizer_router_loop_failure_kills_the_server(self):
        """A failure in either router loop takes the whole server down; it must
        not leave a live server that no longer forwards requests or outputs."""
        port_args = SimpleNamespace(
            tokenizer_ipc_name="from-detokenizer",
            scheduler_input_ipc_name="to-scheduler",
            tokenizer_worker_ipc_name="from-worker",
            instance_id="test",
        )
        for failing_socket in ("from-worker", "from-detokenizer"):
            with self.subTest(failing_socket=failing_socket):
                killed = threading.Event()
                kill_calls = []

                def fake_kill(pid, include_parent=True):
                    kill_calls.append((pid, include_parent))
                    killed.set()

                async def fake_recv(socket):
                    if socket == failing_socket:
                        raise RuntimeError("recv failed")
                    await asyncio.Event().wait()

                with (
                    patch.multiple(
                        multi_tokenizer_mixin,
                        get_observability=MagicMock(
                            return_value=SimpleNamespace(enable_trace=False)
                        ),
                        get_zmq_socket=lambda context, socket_type, endpoint, bind: (
                            endpoint
                        ),
                        zmq_reader_owner=lambda caller: False,
                        start_disagg_service=lambda: None,
                        async_sock_recv=fake_recv,
                        kill_process_tree=fake_kill,
                        get_parallel=MagicMock(),
                        get_serving=MagicMock(
                            return_value=SimpleNamespace(tokenizer_worker_num=2)
                        ),
                        PushedToRanks=MagicMock(),
                        UnsentToRanks=MagicMock(),
                    ),
                    # The handler exits the router thread after the kill.
                    patch.object(multi_tokenizer_mixin.sys, "exit"),
                ):
                    router = MultiTokenizerRouter(MagicMock(), port_args)
                    try:
                        self.assertTrue(killed.wait(timeout=5))
                    finally:
                        asyncio.run_coroutine_threadsafe(
                            _cancel_loop_tasks(), router._loop
                        ).result(timeout=5)
                        router._loop.call_soon_threadsafe(router._loop.stop)
                        router._thread.join(timeout=5)

                self.assertEqual(kill_calls, [(os.getpid(), True)])

    def test_batch_str_output_keeps_request_stats_per_request(self):
        output = _make_batch_str_output()

        single_output = _handle_output_by_index(output, 1)

        self.assertEqual(single_output.rids, ["rid-1"])
        self.assertEqual(single_output.request_stats, [_REQUEST_STATS_1])
        self.assertEqual(_handle_output_by_index(output, 0).request_stats, [None])

    def test_batch_str_output_keeps_weight_versions_nested_per_request(self):
        """Per-request segment lists stay one level nested after the split."""
        output = _make_batch_str_output()

        self.assertEqual(
            _handle_output_by_index(output, 0).weight_versions,
            [
                [
                    WeightVersionSpan(version="v1", start=0, end=3),
                    WeightVersionSpan(version="v2", start=3, end=5),
                ]
            ],
        )
        self.assertEqual(
            _handle_output_by_index(output, 1).weight_versions,
            [[WeightVersionSpan(version="v2", start=0, end=2)]],
        )

    def test_batch_str_output_keeps_sampling_distribution_aligned(self):
        output = _make_batch_str_output()

        single_output = _handle_output_by_index(output, 0)

        (chunk,) = single_output.output_token_sampling_mask
        self.assertEqual(
            chunk.to_lists(support_logprobs=True), ([[7, 8]], [[-0.5, -1.0]])
        )

    def test_grouped_split_preserves_latest_fields_and_order(self):
        output = _make_batch_str_output()

        grouped = _handle_output_by_indices(output, [1, 0])

        self.assertEqual(grouped.rids, ["rid-1", "rid-0"])
        self.assertEqual(grouped.output_strs, ["second", "first"])
        self.assertEqual(grouped.request_stats, [_REQUEST_STATS_1, None])
        self.assertEqual(
            grouped.weight_versions,
            [
                [WeightVersionSpan(version="v2", start=0, end=2)],
                [
                    WeightVersionSpan(version="v1", start=0, end=3),
                    WeightVersionSpan(version="v2", start=3, end=5),
                ],
            ],
        )
        self.assertEqual(grouped.input_top_logprobs_flat_null_prefix, [None, 0])
        self.assertIsNone(grouped.beam_search_output[0])
        self.assertEqual(
            grouped.beam_search_output[1].sequences[0].tokens,
            [11],
        )
        np.testing.assert_array_equal(
            grouped.input_top_logprobs_val_flat[1], np.array([[1.0]], np.float32)
        )

    def test_split_slices_each_rows_output_ids(self):
        """Rows of different lengths, an empty one included, keep their ids."""
        for output, rows in (
            (_make_batch_str_output(), [[1], [2, 3]]),
            (_make_batch_token_id_output(), [[1], []]),
        ):
            with self.subTest(type=type(output).__name__):
                for i, ids in enumerate(rows):
                    one = _handle_output_by_index(output, i)
                    self.assertEqual(one.output_ids_flat, array("q", ids))
                    self.assertEqual(one.output_ids_offsets, [0, len(ids)])
                grouped = _handle_output_by_indices(output, [1, 0])
                self.assertEqual(grouped.output_ids_flat, array("q", rows[1] + rows[0]))
                self.assertEqual(
                    grouped.output_ids_offsets,
                    [0, len(rows[1]), len(rows[1]) + len(rows[0])],
                )

    def test_dispatch_load_counts_new_ids_per_target_after_split(self):
        """The same streaming rows can generate very different token loads."""
        from prometheus_client import CollectorRegistry, generate_latest

        output = _make_batch_token_id_output()
        output.output_ids_flat = array("q", range(10))
        output.output_ids_offsets = [0, 1, 10]
        output.completion_tokens = [100, 200]
        router = _make_router(dict(zip(output.rids, ["detok-a", "detok-b"])))
        router.socket_mapping = MagicMock()
        registry = CollectorRegistry()
        router.worker_load = DetokenizerWorkerLoad(
            router.ipc_name_list, registry=registry
        )
        before = generate_latest(registry).decode()
        router._send_batch(output)
        router._send_batch(output)
        router._send("detok-a", ConfigureLoggingReq(log_level="warning"))
        router._send("detok-b", _make_batch_embedding_output())
        output.rids = []
        router._send("detok-a", output)
        after = generate_latest(registry).decode()
        result = compare_worker_load(before, after, workers=2, min_rows=4)
        self.assertEqual(result["rows"]["by_worker"], [2, 2])
        self.assertEqual(result["rows"]["status"], "within_threshold")
        self.assertEqual(result["token_ids"]["by_worker"], [2, 18])
        self.assertEqual(result["token_ids"]["peak_workers"], [1])
        self.assertEqual(result["token_ids"]["status"], "skewed")
        self.assertNotIn("detok-a", after)
        self.assertNotIn("token-rid", after)

    def test_grouped_and_fallback_count_only_dispatched_rows(self):
        from prometheus_client import CollectorRegistry, generate_latest

        output = _make_batch_token_id_output()
        router = _make_router(dict.fromkeys(output.rids, "detok-a"))
        router.socket_mapping = MagicMock()
        registry = CollectorRegistry()
        router.worker_load = DetokenizerWorkerLoad(
            router.ipc_name_list, registry=registry
        )
        before = generate_latest(registry).decode()
        router._send_batch(output)
        grouped = generate_latest(registry).decode()
        result = compare_worker_load(before, grouped, workers=2, min_rows=2)
        self.assertEqual(result["rows"]["by_worker"], [2, 0])
        self.assertEqual(result["token_ids"]["by_worker"], [1, 0])

        # The fallback sends one row successfully before the second send fails.
        router.socket_mapping.send_output.side_effect = [None, OSError("send failed")]
        with patch.object(
            multi_tokenizer_mixin, "_split_batch_by_key", return_value=None
        ):
            with self.assertRaises(OSError):
                router._send_batch(output)
        after = generate_latest(registry).decode()
        result = compare_worker_load(grouped, after, workers=2)
        self.assertEqual(result["rows"]["by_worker"], [1, 0])
        self.assertEqual(result["rows"]["status"], "insufficient_rows")
        self.assertEqual(result["token_ids"]["by_worker"], [1, 0])

    def test_load_comparison_rejects_reset_or_incomplete_scrapes(self):
        from prometheus_client import CollectorRegistry, generate_latest

        registry = CollectorRegistry()
        load = DetokenizerWorkerLoad(["a", "b"], registry=registry)
        empty = generate_latest(registry).decode()
        result = compare_worker_load(empty, empty, workers=2)
        self.assertEqual(result["rows"]["status"], "no_data")
        self.assertIsNone(result["token_ids"]["peak_to_mean"])
        load.record("b", 1, 5)
        populated = generate_latest(registry).decode()
        with self.assertRaisesRegex(ValueError, "reset"):
            compare_worker_load(populated, empty, workers=2)
        with self.assertRaisesRegex(ValueError, "Missing"):
            compare_worker_load(empty, populated, workers=3)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare_worker_load(empty, populated + populated, workers=2)

    def test_router_groups_by_target_and_preserves_owner_ipcs(self):
        output = _make_batch_str_output()
        output.http_worker_ipcs = ["worker-a", "worker-a"]
        router = _make_router({"rid-0": "detok-a", "rid-1": "detok-a"})
        sent = []
        router._send = lambda target, obj: sent.append((target, obj))

        router._send_batch(output)

        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][0], "detok-a")
        self.assertEqual(sent[0][1].rids, ["rid-0", "rid-1"])
        self.assertEqual(sent[0][1].http_worker_ipcs, ["worker-a", "worker-a"])
        self.assertEqual(output.rids, ["rid-0", "rid-1"])
        self.assertEqual(output.http_worker_ipcs, ["worker-a", "worker-a"])

    def test_router_keeps_first_target_order_and_does_not_cross_messages(self):
        output = _make_batch_str_output()
        output.http_worker_ipcs = ["worker-b", "worker-a"]
        router = _make_router({"rid-0": "detok-b", "rid-1": "detok-a"})
        sent = []
        router._send = lambda target, obj: sent.append((target, obj))

        router._send_batch(output)

        self.assertEqual(
            [(target, obj.rids, obj.http_worker_ipcs) for target, obj in sent],
            [
                ("detok-b", ["rid-0"], ["worker-b"]),
                ("detok-a", ["rid-1"], ["worker-a"]),
            ],
        )

    def test_router_split_keeps_each_finished_rows_route(self):
        output = _make_batch_token_id_output()
        output.finished_reasons = [None, {"type": "length"}]
        output.http_worker_ipcs = [None, "worker-b"]
        header = DetokenizeHeader(
            prompt_tail_ids=array("q", [1, 2]),
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
            http_worker_ipc="worker-a",
        )
        output.detokenize_headers = [header, None]
        router = _make_router({"token-rid-0": "detok-a", "token-rid-1": "detok-b"})
        sent = []
        router._send = lambda target, obj: sent.append((target, obj))

        router._send_batch(output)

        self.assertEqual(
            [
                (target, obj.detokenize_headers, obj.http_worker_ipcs)
                for target, obj in sent
            ],
            [("detok-a", [header], [None]), ("detok-b", [None], ["worker-b"])],
        )

    def test_embedding_split_preserves_per_request_fields(self):
        output = _make_batch_embedding_output()
        output.pooled_hidden_states = [[1.0], [2.0]]

        split = _handle_output_by_index(output, 1)

        self.assertEqual(split.rids, ["embedding-rid-1"])
        self.assertEqual(split.embeddings, [[0.3, 0.4]])
        self.assertEqual(split.request_stats, [_request_stats(20, 4)])
        self.assertEqual(split.pooled_hidden_states, [[2.0]])

    def test_embedding_split_takes_a_row_of_stacked_pooled_hidden_states(self):
        output = _make_batch_embedding_output()
        output.pooled_hidden_states = [torch.tensor([[1.0, 1.5], [2.0, 2.5]])]

        for index, row in enumerate(([1.0, 1.5], [2.0, 2.5])):
            split = _handle_output_by_index(output, index)
            self.assertEqual(len(split.pooled_hidden_states), 1)
            self.assertEqual(split.pooled_hidden_states[0].tolist(), row)

    def test_router_keys_on_rid_not_tokenizer_worker_ipc(self):
        output = _make_batch_str_output()
        output.http_worker_ipcs = ["worker-a", None]
        router = _make_router()
        router._pick = lambda key: f"detok-for-{key}"
        sent = []
        router._send = lambda target, obj: sent.append(
            (target, obj.rids, obj.http_worker_ipcs)
        )

        router._send_batch(output)

        self.assertEqual(
            sent,
            [
                ("detok-for-rid-0", ["rid-0"], ["worker-a"]),
                ("detok-for-rid-1", ["rid-1"], [None]),
            ],
        )

    def test_router_broadcasts_logging_config_and_routes_single_req_by_rid(self):
        router = _make_router()
        router.recv_from_scheduler = object()
        router._pick = lambda key: f"detok-for-{key}"
        sent = []
        router._send = lambda target, obj: sent.append((target, type(obj).__name__))

        with (
            patch(
                "sglang.srt.managers.multi_tokenizer_mixin.sock_recv",
                side_effect=[
                    ConfigureLoggingReq(log_level="debug"),
                    AbortReq(rid="rid-0", http_worker_ipc="worker-a"),
                    EOFError("end of input"),
                ],
            ),
            self.assertRaisesRegex(EOFError, "end of input"),
        ):
            router.event_loop()

        self.assertEqual(
            sent,
            [
                ("detok-a", "ConfigureLoggingReq"),
                ("detok-b", "ConfigureLoggingReq"),
                ("detok-for-rid-0", "AbortReq"),
            ],
        )

    def test_router_reuses_batch_with_plain_custom_columns(self):
        output = _make_batch_token_id_output()
        output.customized_info = {"uocr_doc_forced_tokens": [[11], [22]]}
        with (
            patch.object(io_struct, "_USE_PICKLE_IPC", False),
            patch.object(
                multi_tokenizer_mixin,
                "_group_batch_by_key",
                wraps=multi_tokenizer_mixin._group_batch_by_key,
            ) as group,
        ):
            parts = list(
                multi_tokenizer_mixin._split_batch_by_key(output, ["left", "right"])
            )
        self.assertIs(group.call_args.args[0], output)
        self.assertEqual(
            [part.customized_info["uocr_doc_forced_tokens"] for _, part in parts],
            [[[11]], [[22]]],
        )

    def test_router_decodes_custom_columns_once_before_fanout(self):
        # Interleave a group and a singleton. A short column forces the
        # whole batch back to per-request sends without rescanning either column.
        for short in (False, True):
            with (
                self.subTest(short=short),
                patch.object(io_struct, "_USE_PICKLE_IPC", False),
            ):
                output = _handle_output_by_indices(
                    _make_batch_token_id_output(), [0, 1, 0]
                )
                output.rids = ["a", "b", "c"]
                output.http_worker_ipcs = ["x", "y", "z"]
                counts = [1, 2] if short else [1, 2, 3]
                scores = [[(i, 0.5)] for i in range(3)]
                output.customized_info = io_struct.encode_customized_info(
                    {"counts": counts, "scores": scores}
                )
                router = _make_router({"a": "left", "b": "right", "c": "left"})
                sent = []
                router._send = lambda target, obj: sent.append((target, obj))
                with patch.object(
                    io_struct,
                    "decode_object_values",
                    wraps=io_struct.decode_object_values,
                ) as decode:
                    router._send_batch(output)
                self.assertEqual(decode.call_count, 2)
                groups = [[0], [1], [2]] if short else [[0, 2], [1]]
                self.assertEqual(len(sent), len(groups))
                for (target, obj), indices in zip(sent, groups):
                    part = io_struct.msgpack_decode(io_struct.msgpack_encode(obj))
                    self.assertEqual(target, "right" if indices == [1] else "left")
                    self.assertEqual(part.rids, [output.rids[i] for i in indices])
                    self.assertEqual(
                        part.http_worker_ipcs,
                        [output.http_worker_ipcs[i] for i in indices],
                    )
                    self.assertEqual(
                        io_struct.decode_customized_info(part.customized_info),
                        {
                            "counts": [
                                counts[i] if i < len(counts) else None for i in indices
                            ],
                            "scores": [scores[i] for i in indices],
                        },
                    )

    def test_return_path_batching_preserves_owner_order(self):
        output = _handle_output_by_indices(_make_batch_str_output(), [0, 1, 0])
        output.rids = ["rid-0", "rid-1", "rid-2"]
        output.output_strs = ["first", "second", "third"]
        output.customized_info = {"row": [1, 2, 3]}
        ipcs = ["worker-b", "worker-a", "worker-b"]
        output.http_worker_ipcs = list(ipcs)
        original = pickle.dumps(output)
        sent = []
        mapping = SimpleNamespace(
            send_output=lambda target, obj, *, is_tokenizer: sent.append(
                (target, obj.rids, obj.output_strs, obj.http_worker_ipcs, is_tokenizer)
            )
        )

        expected_grouped = [
            (
                "worker-b",
                ["rid-0", "rid-2"],
                ["first", "third"],
                ["worker-b", "worker-b"],
                True,
            ),
            ("worker-a", ["rid-1"], ["second"], ["worker-a"], True),
        ]
        expected_individual = [
            ("worker-b", ["rid-0"], ["first"], None, True),
            ("worker-a", ["rid-1"], ["second"], None, True),
            ("worker-b", ["rid-2"], ["third"], None, True),
        ]
        for batching in (True, False):
            sent.clear()
            with (
                self.subTest(batching=batching),
                envs.SGLANG_BATCH_TOKENIZER_OUTPUTS.override(batching),
                patch.object(io_struct, "_USE_PICKLE_IPC", False),
                patch.object(
                    io_struct,
                    "decode_object_values",
                    wraps=io_struct.decode_object_values,
                ) as decode,
            ):
                _send_output_to_tokenizer_workers(output, ipcs, mapping)
                decode.assert_called_once_with([1, 2, 3])
            self.assertEqual(
                sent, expected_grouped if batching else expected_individual
            )
            self.assertEqual(pickle.dumps(output), original)

    def test_return_path_falls_back_before_sending_any_group(self):
        output = _make_batch_embedding_output()
        output.rids.append("embedding-rid-2")
        output.embeddings.append([0.5, 0.6])
        output.request_stats.append(_request_stats(30, 5))
        output.finished_reasons.append(None)
        sent = []
        mapping = SimpleNamespace(
            send_output=lambda target, obj, *, is_tokenizer: sent.append((target, obj))
        )

        _send_output_to_tokenizer_workers(
            output, ["worker-b", "worker-a", "worker-a"], mapping
        )

        self.assertEqual(
            [(target, obj.rids) for target, obj in sent],
            [
                ("worker-b", ["embedding-rid-0"]),
                ("worker-a", ["embedding-rid-1"]),
                ("worker-a", ["embedding-rid-2"]),
            ],
        )

    def test_event_loop_sends_one_message_per_owner(self):
        output = _make_batch_str_output()
        output.http_worker_ipcs = ["worker-a", "worker-a"]
        worker = MultiHttpWorkerDetokenizerMixin()
        worker.recv_from_scheduler = object()
        worker.soft_watchdog = MagicMock()
        worker._request_dispatcher = lambda obj: obj
        sent = []
        mapping = SimpleNamespace(
            send_output=lambda target, obj, *, is_tokenizer: sent.append(
                (target, obj.rids)
            )
        )

        with (
            patch(
                "sglang.srt.managers.multi_tokenizer_mixin.SocketMapping",
                return_value=mapping,
            ),
            patch(
                "sglang.srt.managers.multi_tokenizer_mixin.sock_recv",
                side_effect=[output, EOFError("end of input")],
            ),
            self.assertRaisesRegex(EOFError, "end of input"),
        ):
            worker.multi_http_worker_event_loop()

        self.assertEqual(sent, [("worker-a", ["rid-0", "rid-1"])])

    def test_detokenizer_router_process_uses_multimodal_msgpack_ipc(self):
        """With detokenizer_worker_num=2 and default SGLANG_USE_PICKLE_IPC=1, a
        MultiDetokenizerRouter child must publish server_args so it decodes
        and forwards MessagePack frames instead of calling recv_pyobj."""
        import multiprocessing as mp
        import tempfile
        import zlib

        import zmq

        from sglang.srt.managers import io_struct
        from sglang.srt.runtime_context import get_context
        from sglang.srt.server_args import ServerArgs
        from sglang.srt.utils.network import get_zmq_socket

        server_args = ServerArgs(model_path="dummy", detokenizer_worker_num=2)
        server_args.resolve_once()
        server_args._model_config = SimpleNamespace(is_multimodal=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            router_ipc = f"ipc://{tmpdir}/detok_router"
            worker_ipcs = [f"ipc://{tmpdir}/detok_w0", f"ipc://{tmpdir}/detok_w1"]
            port_args = SimpleNamespace(detokenizer_ipc_name=router_ipc)

            # Pick two rids that hash to distinct detokenizer workers.
            rid_by_worker = {}
            idx = 0
            while len(rid_by_worker) < 2:
                rid = f"mm-rid-{idx}"
                rid_by_worker.setdefault(zlib.crc32(rid.encode()) % 2, rid)
                idx += 1
            rids = [rid_by_worker[0], rid_by_worker[1]]

            # Fork before creating zmq.Context so libzmq threads are not
            # inherited by the child.
            proc = mp.get_context("fork").Process(
                target=run_in_child,
                args=(
                    _run_detokenizer_router_child,
                    worker_ipcs,
                    server_args,
                    port_args,
                ),
            )
            proc.start()
            ctx = None
            workers = []
            sched_tx = None
            try:
                ctx = zmq.Context()
                workers = [
                    get_zmq_socket(ctx, zmq.PULL, ipc, bind=True) for ipc in worker_ipcs
                ]
                for sock in workers:
                    sock.setsockopt(zmq.RCVTIMEO, 15000)
                sched_tx = get_zmq_socket(ctx, zmq.PUSH, router_ipc, bind=False)

                batch = _make_batch_token_id_output()
                batch.rids = rids
                with (
                    get_context().override_server_args(
                        _model_config=SimpleNamespace(is_multimodal=True)
                    ),
                    patch.object(io_struct, "_USE_PICKLE_IPC", True),
                    patch("pickle.dumps", side_effect=AssertionError),
                    patch("pickle.loads", side_effect=AssertionError),
                ):
                    io_struct.sock_send(sched_tx, batch)
                    io_struct.sock_send(
                        sched_tx, ConfigureLoggingReq(log_level="warning")
                    )

                    received_rids = []
                    for worker_idx, sock in enumerate(workers):
                        out = io_struct.sock_recv(sock)
                        self.assertIsInstance(out, BatchTokenIDOutput)
                        self.assertEqual(out.rids, [rids[worker_idx]])
                        received_rids.extend(out.rids)
                        ctrl = io_struct.sock_recv(sock)
                        self.assertIsInstance(ctrl, ConfigureLoggingReq)
                        self.assertEqual(ctrl.log_level, "warning")

                    self.assertEqual(received_rids, rids)
                    self.assertTrue(proc.is_alive())
            finally:
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=10)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=5)
                if sched_tx is not None:
                    sched_tx.close(linger=0)
                for sock in workers:
                    sock.close(linger=0)
                if ctx is not None:
                    ctx.term()


if __name__ == "__main__":
    unittest.main()
