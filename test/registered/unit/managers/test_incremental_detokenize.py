import copy
import pickle
import threading
import unittest
from array import array
from unittest import mock

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers import detokenizer_manager, multi_tokenizer_mixin
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import (
    DetokenizeHeader,
    DetokenizeStateTable,
)
from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput,
    BeamSearchOutput,
    DetokenizeReleaseReq,
    flatten_output_ids,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.state_capturer.indexer_topk_codec import ZSTD, IndexerTopkEncoder
from sglang.srt.state_capturer.routed_experts_codec import (
    BASE64_INT32,
    RoutedExpertsEncoder,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SPECIAL = 100


class _Tokenizer:
    """Renders each id; ids from SPECIAL up are special tokens."""

    is_fast = True

    def decode(self, ids, skip_special_tokens, spaces_between_special_tokens):
        return "".join(
            f"<{t}>" if t >= SPECIAL else f"{t}."
            for t in ids
            if not (skip_special_tokens and t >= SPECIAL)
        )

    def batch_decode(self, ids_list, **kwargs):
        return [self.decode(ids, **kwargs) for ids in ids_list]


def _header(prompt_tail_ids, *, skip_special_tokens=True, ipc="worker-a"):
    return DetokenizeHeader(
        prompt_tail_ids=array("q", prompt_tail_ids),
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=True,
        no_stop_trim=False,
        http_worker_ipc=ipc,
    )


def _output(sent, rows, *, ipc="worker-a"):
    """rows: (rid, output_ids, header or None, finished). sent: by rid, the
    output ids the scheduler sent so far, which sets each row's completion_tokens."""
    n = len(rows)
    completion_tokens = []
    for rid, ids, header, _ in rows:
        sent[rid] = (0 if header is not None else sent.get(rid, 0)) + len(ids)
        completion_tokens.append(sent[rid])
    headers = [header for _, _, header, _ in rows]
    output_ids_flat, output_ids_offsets = flatten_output_ids(
        ids for _, ids, _, _ in rows
    )
    return BatchTokenIDOutput(
        rids=[rid for rid, _, _, _ in rows],
        finished_reasons=[
            {"type": "length"} if finished else None for *_, finished in rows
        ],
        output_ids_flat=output_ids_flat,
        output_ids_offsets=output_ids_offsets,
        detokenize_headers=headers if any(headers) else None,
        http_worker_ipcs=(
            [ipc if finished else None for *_, finished in rows]
            if any(finished for *_, finished in rows)
            else None
        ),
        reasoning_tokens=[0] * n,
        completion_tokens=completion_tokens,
        input_token_logprobs_val=None,
        input_token_logprobs_idx=None,
        output_token_logprobs_val=None,
        output_token_logprobs_idx=None,
        input_top_logprobs_val=None,
        input_top_logprobs_idx=None,
        output_top_logprobs_val=None,
        output_top_logprobs_idx=None,
        input_token_ids_logprobs_val=None,
        input_token_ids_logprobs_idx=None,
        output_token_ids_logprobs_val=None,
        output_token_ids_logprobs_idx=None,
        output_token_entropy_val=None,
        output_token_sampling_mask=None,
        output_hidden_states=None,
        routed_experts=None,
        indexer_topk=None,
        placeholder_tokens_idx=None,
        placeholder_tokens_val=None,
    )


def _detokenizer(capacity=16):
    detok = DetokenizerManager.__new__(DetokenizerManager)
    detok.tokenizer = _Tokenizer()
    detok.vocab_size = None
    detok.detokenize_state_table = DetokenizeStateTable(capacity=capacity)
    detok.disable_tokenizer_batch_decode = False
    detok.is_tool_call_parser_gpt_oss = False
    detok.tool_close_token_ids = frozenset()
    detok.output_store_enabled = False
    detok.routed_experts_encoder = RoutedExpertsEncoder(BASE64_INT32)
    detok.indexer_topk_encoder = IndexerTopkEncoder()
    return detok


class _Drained(Exception):
    pass


def _deliver(detok, outputs):
    """Run the multi-tokenizer event loop over outputs; return each row that
    reaches a tokenizer worker as (worker, rid, text, finished)."""
    queue = list(outputs)
    received = []

    def recv(_socket):
        if not queue:
            raise _Drained
        return queue.pop(0)

    def send(worker, out):
        received.extend(
            (worker, rid, text, reason is not None)
            for rid, text, reason in zip(
                out.rids, out.output_strs, out.finished_reasons
            )
        )

    detok.recv_from_scheduler = None
    detok.soft_watchdog = mock.MagicMock()
    detok.init_request_dispatcher()
    with (
        mock.patch.object(multi_tokenizer_mixin, "sock_recv", side_effect=recv),
        mock.patch.object(
            multi_tokenizer_mixin,
            "get_zmq_socket",
            side_effect=lambda _context, _type, ipc, _bind: ipc,
        ),
        mock.patch.object(multi_tokenizer_mixin, "sock_send", side_effect=send),
    ):
        try:
            detok.multi_http_worker_event_loop()
        except _Drained:
            pass
    return received


class TestDetokenizeState(CustomTestCase):
    def setUp(self) -> None:
        self.enterContext(get_context().override_server_args(kv_canary="none"))

    def test_later_rows_decode_with_the_first_rows_header(self):
        detok = _detokenizer()
        sent = {}
        header = _header([1, 2], skip_special_tokens=False)

        steps = [
            ([3], header, False),
            ([SPECIAL, 4], None, False),
            ([5], None, True),
        ]
        texts = []
        for ids, row_header, finished in steps:
            out = detok.handle_batch_token_id_out(
                _output(sent, [("r", ids, row_header, finished)])
            )
            self.assertEqual(out.http_worker_ipcs, ["worker-a"])
            texts += out.output_strs

        self.assertEqual(texts, ["3.", f"<{SPECIAL}>4.", "5."])
        self.assertIsNone(detok.detokenize_state_table.get("r"))

    def test_new_header_replaces_the_state_of_a_reused_rid(self):
        detok = _detokenizer()
        sent = {}
        detok.handle_batch_token_id_out(
            _output(sent, [("r", [3], _header([1]), False)])
        )

        out = detok.handle_batch_token_id_out(
            _output(sent, [("r", [7], _header([6], ipc="worker-b"), False)])
        )

        self.assertEqual(out.output_strs, ["7."])
        self.assertEqual(out.http_worker_ipcs, ["worker-b"])
        self.assertEqual(list(detok.detokenize_state_table.get("r").decode_ids), [6, 7])

    def test_a_row_without_state_drops_only_its_text(self):
        """A row still in flight when its request was released (overlap scheduling)
        loses only its own text."""
        detok = _detokenizer()
        sent = {}
        detok.handle_batch_token_id_out(
            _output(
                sent,
                [
                    ("gone", [3], _header([1]), False),
                    ("kept", [4], _header([2]), False),
                ],
            )
        )

        detok.init_request_dispatcher()
        detok._request_dispatcher(DetokenizeReleaseReq(rid="gone"))
        self.assertIsNone(detok.detokenize_state_table.get("gone"))
        with self.assertLogs(
            "sglang.srt.managers.detokenizer_manager", level="WARNING"
        ) as logs:
            out = detok.handle_batch_token_id_out(
                _output(sent, [("gone", [], None, False), ("kept", [6], None, False)])
            )

        self.assertIn("rid='gone'", logs.output[0])
        self.assertEqual(out.output_strs, ["", "6."])
        self.assertEqual(out.http_worker_ipcs, [None, "worker-a"])

    def test_a_finished_row_without_state_reaches_its_tokenizer_worker(self):
        detok = _detokenizer(capacity=1)
        sent = {}
        outputs = [
            _output(sent, [("a", [3], _header([1]), False)]),
            _output(sent, [("b", [4], _header([2], ipc="worker-b"), False)]),
            _output(sent, [("a", [5], None, True)]),
        ]

        with self.assertLogs(
            "sglang.srt.managers.detokenizer_manager", level="WARNING"
        ):
            delivered = _deliver(detok, outputs)

        self.assertEqual(
            delivered,
            [
                ("worker-a", "a", "3.", False),
                ("worker-b", "b", "4.", False),
                ("worker-a", "a", "", True),
            ],
        )

    def test_a_finished_row_routes_by_its_ipc_not_the_stored_headers(self):
        """One rid is in flight on two tokenizer workers at once."""
        detok = _detokenizer()
        sent = {}
        outputs = [
            _output(sent, [("r", [3], _header([1]), False)]),
            _output(sent, [("r", [4], _header([2], ipc="worker-b"), False)]),
            _output(sent, [("r", [5], None, True)], ipc="worker-a"),
        ]

        delivered = _deliver(detok, outputs)

        self.assertEqual(
            [(worker, finished) for worker, _, _, finished in delivered],
            [("worker-a", False), ("worker-b", False), ("worker-a", True)],
        )

    def test_an_idle_batch_reaches_no_worker(self):
        """A DP rank with no work still sends a batch; its fan-out must not crash."""
        detok = _detokenizer()
        sent = {}
        outputs = [
            _output(sent, []),
            _output(sent, [("r", [3], _header([1]), True)]),
        ]

        delivered = _deliver(detok, outputs)

        self.assertEqual(delivered, [("worker-a", "r", "3.", True)])

    def test_header_prompt_tail_is_clamped_to_the_vocab(self):
        """Multimodal placeholder ids in the prompt tail decode as 0."""
        table = DetokenizeStateTable(capacity=1)

        s = table.start(rid="r", header=_header([-101, 3, 12]), vocab_size=10)

        self.assertEqual(s.decode_ids, [0, 3, 0])

    def test_a_row_that_does_not_continue_the_received_ids_raises_an_alarm(self):
        """A break warns (raises in CI) and still decodes; beam rows are exempt."""
        detok = _detokenizer()
        sent = {}
        detok.handle_batch_token_id_out(
            _output(sent, [("r", [3], _header([1]), False)])
        )
        with envs.SGLANG_IS_IN_CI.override(True):
            detok.handle_batch_token_id_out(
                _output(sent, [("r", [4], _header([2]), False)])
            )

        skipped = _output({"r": 5}, [("r", [5], None, False)])
        with envs.SGLANG_IS_IN_CI.override(True), self.assertRaises(RuntimeError):
            detok.handle_batch_token_id_out(skipped)
        with envs.SGLANG_IS_IN_CI.override(False):
            with self.assertLogs(
                "sglang.srt.managers.incremental_detokenize", level="WARNING"
            ):
                out = detok.handle_batch_token_id_out(skipped)
            self.assertEqual(out.output_strs, ["5."])
            self.assertEqual(out.http_worker_ipcs, ["worker-a"])

            beam = _output(sent, [("r", [8], None, True)])
            beam.completion_tokens = [9]
            beam.beam_search_output = [BeamSearchOutput(sequences=[])]
            with self.assertNoLogs("sglang.srt.managers", level="WARNING"):
                out = detok.handle_batch_token_id_out(
                    _output({"r": 6}, [("r", [7], None, False)])
                )
                self.assertEqual(out.output_strs, ["7."])
                out = detok.handle_batch_token_id_out(beam)
            self.assertEqual(out.output_strs, ["8."])


def _indexer_rows(seed, num_rows):
    """int32 [num_rows, 3, 16]: each row's ids distinct and unsorted, the last four -1."""
    rng = np.random.default_rng(seed)
    rows = np.argsort(rng.random((num_rows, 3, 512)), axis=-1)[..., :16]
    rows[..., 12:] = -1
    return rows.astype(np.int32)


def _row_outputs(sent, rows_per_output):
    """One finished request an output, in order, with the rows given for each; None
    for an output without rows."""
    outputs = []
    for i, rows in enumerate(rows_per_output):
        output = _output(sent, [(f"r{i}", [i], _header([1]), True)])
        output.indexer_topk = None if rows is None else [rows]
        outputs.append(output)
    return outputs


def _handled(detok, outputs):
    """What handle_batch_token_id_out returns for each output, pickled."""
    return [pickle.dumps(detok.handle_batch_token_id_out(output)) for output in outputs]


def _sent_by_event_loop(detok, outputs):
    """Run the event loop over outputs. Returns the outputs it sends, pickled, and
    how many it held unsent as it took each one."""
    queue = list(outputs)
    sent, unsent = [], []

    def recv(_socket):
        if not queue:
            raise _Drained
        unsent.append(len(outputs) - len(queue) - len(sent))
        return queue.pop(0)

    detok.recv_from_scheduler = mock.Mock(poll=lambda _timeout: bool(queue))
    detok.send_to_tokenizer = None
    detok.soft_watchdog = mock.MagicMock()
    detok.init_request_dispatcher()
    with (
        mock.patch.object(detokenizer_manager, "sock_recv", side_effect=recv),
        mock.patch.object(
            detokenizer_manager,
            "sock_send",
            side_effect=lambda _socket, out: sent.append(pickle.dumps(out)),
        ),
    ):
        try:
            detok.event_loop()
        except _Drained:
            pass
    return sent, unsent


class TestEventLoopRowEncoding(CustomTestCase):
    """The event loop encodes indexer top-k rows off its thread; what it sends, and
    in which order, is what encoding them in the loop sent."""

    def setUp(self) -> None:
        self.enterContext(get_context().override_server_args(kv_canary="none"))

    def _detokenizer(self, encoding):
        detok = _detokenizer()
        detok.indexer_topk_encoder = IndexerTopkEncoder(encoding)
        return detok

    def _hold_first_encode_until(self, detok, release_on):
        """Makes the first output's rows finish encoding only once those of output
        ``release_on`` start to."""
        encode = detok.indexer_topk_encoder.encode_per_request
        released = threading.Event()
        calls = []

        def held(rows_list):
            calls.append(None)
            if len(calls) == 1:
                self.assertTrue(released.wait(timeout=60))
            elif len(calls) == release_on:
                released.set()
            return encode(rows_list)

        detok.indexer_topk_encoder.encode_per_request = held

    def test_sends_the_bytes_of_the_handler_in_arrival_order(self):
        # A long first encode, three chunks of rows, then outputs that are ready
        # before it: one chunk, no rows, a row-less request next to one with rows.
        rows_per_output = [_indexer_rows(0, 130), _indexer_rows(1, 5), None]
        rows_per_output += [_indexer_rows(2, 70), _indexer_rows(3, 1)]
        for encoding in (BASE64_INT32, ZSTD):
            with self.subTest(encoding=encoding):
                outputs = _row_outputs({}, rows_per_output)
                outputs[3].indexer_topk = [None] + outputs[3].indexer_topk
                expected = _handled(self._detokenizer(encoding), copy.deepcopy(outputs))
                detok = self._detokenizer(encoding)
                self._hold_first_encode_until(detok, release_on=4)

                sent, _ = _sent_by_event_loop(detok, outputs)

                self.assertEqual(sent, expected)
                # The handler alone, as the multi-worker loop calls it, still encodes.
                self.assertIsInstance(pickle.loads(expected[0]).indexer_topk[0], str)

    def test_holds_a_bounded_number_of_outputs_unsent(self):
        outputs = _row_outputs({}, [_indexer_rows(i, 2) for i in range(7)])
        expected = _handled(self._detokenizer(ZSTD), copy.deepcopy(outputs))
        detok = self._detokenizer(ZSTD)
        # The loop takes output 4 with three unsent, then waits for the first.
        self._hold_first_encode_until(detok, release_on=4)

        with mock.patch.object(detokenizer_manager, "_MAX_UNSENT_OUTPUTS", 3):
            sent, unsent = _sent_by_event_loop(detok, outputs)

        self.assertEqual(sent, expected)
        self.assertEqual(max(unsent), 3)

    def test_raises_a_row_encode_error(self):
        """run_detokenizer_process reports what the loop raises and stops the server."""
        rows = _indexer_rows(0, 2)
        rows[1, 0, 1] = rows[1, 0, 0]  # A repeated id, which the zstd format refuses.
        outputs = _row_outputs({}, [_indexer_rows(1, 2), rows])
        detok = self._detokenizer(ZSTD)

        with self.assertRaisesRegex(ValueError, "duplicate valid indices"):
            _sent_by_event_loop(detok, outputs)


if __name__ == "__main__":
    unittest.main()
