"""Dense embeddings cross the processes as float32 arrays and reach each caller
in the form it asked for, with the values `Tensor.tolist()` gives."""

import asyncio
import json
import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.entrypoints import http_server
from sglang.srt.managers.io_struct import (
    BatchEmbeddingOutput,
    EmbeddingReqInput,
    RequestOutputStats,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.multi_tokenizer_mixin import _handle_output_by_index
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_STATS = RequestOutputStats(
    prompt_tokens=3,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)


def _scheduler_output(embeddings, encoding_formats) -> BatchEmbeddingOutput:
    """What the scheduler sends for one pooled batch."""
    reqs = [
        SimpleNamespace(
            rid=str(i),
            http_worker_ipc=None,
            finished=lambda: True,
            finished_reason=FINISH_LENGTH(length=1),
            pooled_hidden_state=None,
            encoding_format=encoding_format,
        )
        for i, encoding_format in enumerate(encoding_formats)
    ]
    rows = SchedulerBatchResultProcessor._convert_embeddings(
        None,
        result=SimpleNamespace(embeddings=embeddings),
        batch=SimpleNamespace(reqs=reqs),
        still_in_batch_rows=[True] * len(reqs),
    )
    for req, row in zip(reqs, rows):
        req.embedding = SchedulerBatchResultProcessor._convert_embedding_for_response(
            row, req.encoding_format
        )
    sent = []
    streamer = SchedulerOutputStreamer(
        send_to_detokenizer=SimpleNamespace(send_output=sent.append),
        tree_cache=None,
        server_args=SimpleNamespace(enable_lmcache=False),
        is_generation=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        skip_tokenizer_init=False,
        enable_hicache_storage=lambda: False,
    )
    with (
        patch.object(
            SchedulerOutputStreamer, "build_request_stats", lambda self, req: _STATS
        ),
        patch("sglang.srt.managers.scheduler_components.output_streamer.record_send"),
    ):
        streamer._stream_output_embedding(reqs)
    return sent[0]


def _tokenizer_manager_embedding(output, i, encoding_format):
    """What the tokenizer manager hands to the caller of request i."""
    obj = EmbeddingReqInput(
        input_ids=[1, 2, 3],
        rid=str(i),
        encoding_format=encoding_format,
        log_metrics=False,
    )
    state = ReqState([], False, asyncio.Event(), obj, APIServerReqTimeStats())
    manager = Mock(
        spec=TokenizerManager,
        rid_to_state={str(i): state},
        server_args=Mock(weight_version="1", dp_size=1),
        enable_metrics=False,
        enable_trace=False,
        enable_lora=False,
        dump_requests_folder="",
        crash_dump_folder="",
    )
    row = _handle_output_by_index(output, i)
    asyncio.run(TokenizerManager._handle_batch_output(manager, row))
    return state.out_list[-1]["embedding"]


class TestArrayEmbeddings(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            speculative_algorithm=None, batch_notify_size=1
        )
        override.install()
        self.addCleanup(override.restore)

    def test_every_format_gets_the_values_of_the_tensor(self):
        hops = {
            "pickle": lambda x: pickle.loads(
                pickle.dumps(x, protocol=pickle.HIGHEST_PROTOCOL)
            ),
            "msgpack": lambda x: msgpack_decode(msgpack_encode(x)),
        }
        formats = [None, "float", "numpy", "tensor"]
        for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
            embeddings = torch.randn(4, 8, dtype=torch.float64).to(dtype)
            expected = embeddings.tolist()
            for name, hop in hops.items():
                output = hop(hop(_scheduler_output(embeddings, formats)))
                for i, encoding_format in enumerate(formats):
                    with self.subTest(dtype=dtype, hop=name, format=encoding_format):
                        embedding = _tokenizer_manager_embedding(
                            output, i, encoding_format
                        )
                        if encoding_format == "tensor":
                            self.assertEqual(embedding.dtype, dtype)
                            embedding = embedding.tolist()
                        elif isinstance(embedding, np.ndarray):
                            self.assertEqual(encoding_format, "numpy")
                            embedding = embedding.tolist()
                        self.assertIs(type(embedding), list)
                        self.assertEqual(embedding, expected[i])

    def test_rows_are_sent_as_their_own_bytes(self):
        """A row must not carry the rest of its batch, as a pickled view of a
        torch tensor does."""
        output = _scheduler_output(torch.randn(64, 1024), [None] * 64)

        self.assertEqual(output.embeddings, [[]] * 64)
        self.assertLess(len(pickle.dumps(output, protocol=5)), 64 * 1024 * 4 * 1.2)

    def test_per_token_rows_and_scalars(self):
        per_token = [torch.randn(2, 4), torch.randn(3, 4)]
        output = _scheduler_output(per_token, [None, None])
        self.assertEqual(
            [_tokenizer_manager_embedding(output, i, None) for i in range(2)],
            [t.tolist() for t in per_token],
        )

        scores = torch.tensor([0.5, -1.0])
        output = _scheduler_output(scores, [None, None])
        self.assertIsNone(output.array_embeddings)
        self.assertEqual(output.embeddings, [0.5, -1.0])


class TestNativeEmbeddingRoutes(CustomTestCase):
    def _post(self, embedding, body=None, **result):
        """The response of /encode, and the format the engine was asked for."""
        seen = []

        async def generate_request(obj, request):
            seen.append(obj.encoding_format)
            yield {"embedding": embedding, "meta_info": {"prompt_tokens": 3}, **result}

        app = FastAPI()
        app.post("/encode")(http_server.encode_request)
        state = SimpleNamespace(
            tokenizer_manager=SimpleNamespace(generate_request=generate_request)
        )
        with patch.object(http_server, "_global_state", state):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/encode", json=body or {"input_ids": [1, 2, 3]})
        return response, seen[0]

    def test_arrays_print_the_values_of_the_list(self):
        array = np.array([0.1, -1e-7, 1 / 3, 1e30], dtype=np.float32)

        response, encoding_format = self._post(array)

        self.assertEqual(encoding_format, "numpy")
        self.assertEqual(
            json.loads(response.content),
            {"embedding": array.tolist(), "meta_info": {"prompt_tokens": 3}},
        )

    def test_per_token_arrays_of_any_memory_layout(self):
        array = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)

        for rows in (array, array.T, np.asfortranarray(array)):
            response, _ = self._post(rows)
            self.assertEqual(response.json()["embedding"], rows.tolist())

    def test_results_that_are_not_arrays_are_unchanged(self):
        for embedding in ({7: 0.5}, 0.25, [[0.5], [0.25]]):
            with self.subTest(embedding=embedding):
                response, _ = self._post(embedding)
                expected = {"7": 0.5} if isinstance(embedding, dict) else embedding
                self.assertEqual(response.json()["embedding"], expected)

        response, encoding_format = self._post(
            [0.5], {"text": "a", "encoding_format": "x"}
        )
        self.assertEqual((response.json()["embedding"], encoding_format), ([0.5], "x"))

    def test_aborted_result_without_embedding(self):
        aborted = {"text": "", "meta_info": {"finish_reason": {"type": "abort"}}}

        self.assertIs(http_server._native_embedding_response(aborted), aborted)

    def test_non_finite_values_are_still_an_error(self):
        response, _ = self._post(np.array([0.5, np.nan], dtype=np.float32))

        self.assertEqual(response.status_code, 500)


if __name__ == "__main__":
    unittest.main()
