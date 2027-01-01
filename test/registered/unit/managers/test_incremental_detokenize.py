import unittest
from array import array
from unittest import mock

from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers import multi_tokenizer_mixin
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import (
    PROMPT_TAIL_LEN,
    DetokenizeHeader,
    DetokenizeState,
    DetokenizeStateTable,
)
from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput,
    BeamSearchOutput,
    DetokenizeReleaseReq,
    flatten_output_ids,
)
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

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

    def test_evicted_row_still_scrubs_internal_trim_fields(self):
        detok = _detokenizer(capacity=1)
        sent = {}
        detok.handle_batch_token_id_out(
            _output(sent, [("a", [3], _header([1]), False)])
        )
        detok.handle_batch_token_id_out(
            _output(sent, [("b", [4], _header([2]), False)])
        )
        evicted_finish = _output(sent, [("a", [5], None, True)])
        evicted_finish.finished_reasons = [
            {
                "type": "stop",
                "matched": "E[0-9]",
                "_trim_str": "E7",
                "_trim_suffix_len": 0,
            }
        ]
        with self.assertLogs(
            "sglang.srt.managers.detokenizer_manager", level="WARNING"
        ):
            out = detok.handle_batch_token_id_out(evicted_finish)
        self.assertEqual(out.finished_reasons[0], {"type": "stop", "matched": "E[0-9]"})


def _byte_fallback_tokenizer():
    # Gemma's decoder chain; ids 0-255 are the <0xNN> byte pieces.
    vocab = {f"<0x{b:02X}>": b for b in range(256)}
    for piece in ["<unk>", "A", "▁ok", "\U0001d4f1", "\U0001d4ea"]:
        vocab[piece] = len(vocab)
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")


BF = _byte_fallback_tokenizer()


def _ids(*pieces):
    return [p if isinstance(p, int) else BF.convert_tokens_to_ids(p) for p in pieces]


def _no_trim(output, finished_reason, no_stop_trim):
    return output


def _detokenize(tok, prompt_ids, output_ids, chunk_size=None):
    """Feed output_ids the way the detokenizer does; chunk_size=None is non-streaming."""
    header = DetokenizeHeader(
        prompt_tail_ids=array("q", prompt_ids[-PROMPT_TAIL_LEN:]),
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        no_stop_trim=False,
        http_worker_ipc=None,
    )
    state = DetokenizeState.from_header(header=header, vocab_size=len(tok))
    step = chunk_size or len(output_ids)
    chunks = [output_ids[i : i + step] for i in range(0, len(output_ids), step)]
    pieces, sent = [], 0
    for i, chunk in enumerate(chunks):
        sent += len(chunk)
        finished_reason = {"type": "length"} if i == len(chunks) - 1 else None
        state.append_row(
            rid="rid",
            output_ids=chunk,
            completion_tokens=sent,
            is_beam=False,
            vocab_size=len(tok),
        )
        read_ids, surr_ids = state.decode_inputs(
            finished_reason=finished_reason, trim_matched_stop=_no_trim
        )
        pieces.append(
            state.step(
                read_text=tok.decode(read_ids, skip_special_tokens=True),
                surr_text=tok.decode(surr_ids, skip_special_tokens=True),
                finished_reason=finished_reason,
                trim_matched_stop=_no_trim,
            )
        )
    return "".join(pieces)


class TestByteFallbackPromptBoundary(CustomTestCase):
    """A token-id prompt can end inside a UTF-8 character. Every character generated
    after that one is sent, with no U+FFFD for the bytes the output completed."""

    def _assert_all_modes(self, prompt_ids, output_ids, expected):
        for chunk_size in (None, 1, 2):
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    _detokenize(BF, prompt_ids, output_ids, chunk_size), expected
                )

    def test_byte_fallback_completed_char_keeps_following_chars(self):
        # Prompt ends with 3 of the 4 bytes of U+1D4E3; the output completes it.
        prompt = _ids("A", 0xF0, 0x9D, 0x93)
        output = _ids(0xA3, "\U0001d4f1", "\U0001d4ea", "▁ok")
        self._assert_all_modes(prompt, output, "\U0001d4f1\U0001d4ea ok")

    def test_byte_fallback_prompt_chars_in_dangling_run_stay_skipped(self):
        # The byte run holds a whole prompt-side char (E0 B8 83) before the straddler.
        prompt = _ids("A", 0xE0, 0xB8, 0x83, 0xE0, 0xB8)
        output = _ids(0xA6, "▁ok")
        self._assert_all_modes(prompt, output, " ok")

    def test_byte_fallback_byte_run_continuing_past_boundary(self):
        # After the straddler, the output keeps emitting byte pieces (U+0E03 U+0E26).
        prompt = _ids("A", 0xE0, 0xB8)
        output = _ids(0x83, 0xE0, 0xB8, 0x83, 0xE0, 0xB8, 0xA6, "▁ok")
        self._assert_all_modes(prompt, output, "ฃฦ ok")


if __name__ == "__main__":
    unittest.main()
