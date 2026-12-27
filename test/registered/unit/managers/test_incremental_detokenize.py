import random
import unittest
from array import array
from unittest import mock

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers import multi_tokenizer_mixin
from sglang.srt.managers.detokenize_byte_tables import (
    _bytes_to_unicode,
    build_byte_tables,
)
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


def _header(
    prompt_tail_ids, *, skip_special_tokens=True, ipc="worker-a", has_stop_strs=False
):
    return DetokenizeHeader(
        prompt_tail_ids=array("q", prompt_tail_ids),
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=True,
        no_stop_trim=False,
        http_worker_ipc=ipc,
        has_stop_strs=has_stop_strs,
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


class _RewritingTokenizer(PreTrainedTokenizerFast):
    """A remote-code style tokenizer whose decode rewrites its text."""

    rewrite = staticmethod(lambda text, skip_special_tokens: text)

    def decode(self, token_ids, skip_special_tokens=False, **kwargs):
        text = super().decode(
            token_ids, skip_special_tokens=skip_special_tokens, **kwargs
        )
        if isinstance(text, list):  # batch_decode passes the whole batch
            return [self.rewrite(t, skip_special_tokens) for t in text]
        return self.rewrite(text, skip_special_tokens)


class _BatchRewritingTokenizer(PreTrainedTokenizerFast):
    """A tokenizer whose batched decode alone renders an added token apart."""

    def batch_decode(self, sequences, **kwargs):
        texts = super().batch_decode(sequences, **kwargs)
        return [text.replace("<tool>", "[tool]") for text in texts]


def _byte_level_tokenizer(
    *, decoder=None, clean_up_spaces=False, cls=PreTrainedTokenizerFast, rewrite=None
):
    """A small byte-level BPE tokenizer, with a special and an added token."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoder or decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|eot|>"],
        show_progress=False,
    )
    corpus = ["hello world, it's 中文测试 🎉🎉 שלום עולם ကမ္ဘာပေါ် ab STOP"] * 4
    tok.train_from_iterator(corpus, trainer)
    tok.add_tokens(["<tool>"])
    tokenizer = cls(
        tokenizer_object=tok,
        eos_token="<|eot|>",
        clean_up_tokenization_spaces=clean_up_spaces,
        # transformers skips the cleanup for BPE unless forced.
        clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=clean_up_spaces,
    )
    if rewrite is not None:
        tokenizer.rewrite = rewrite
    return tokenizer


def _byte_id(tokenizer, byte: int) -> int:
    return tokenizer.convert_tokens_to_ids(_bytes_to_unicode()[byte])


def _stream(
    detok,
    rows,
    *,
    skip_special_tokens=True,
    finished_reason=None,
    prompt_tail_ids=(),
    has_stop_strs=False,
):
    """Send rows as one request's outputs; the last row finishes it."""
    sent, texts = {}, []
    for i, ids in enumerate(rows):
        header = (
            _header(
                list(prompt_tail_ids),
                skip_special_tokens=skip_special_tokens,
                has_stop_strs=has_stop_strs,
            )
            if i == 0
            else None
        )
        last = i == len(rows) - 1
        obj = _output(sent, [("r", ids, header, last)])
        if last and finished_reason is not None:
            obj.finished_reasons = [dict(finished_reason)]
        texts += detok.handle_batch_token_id_out(obj).output_strs
    return texts


class TestByteTables(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tokenizer = _byte_level_tokenizer()
        cls.tables, cls.summary = build_byte_tables(cls.tokenizer)

    def setUp(self) -> None:
        self.enterContext(get_context().override_server_args(kv_canary="none"))
        self.assertIsNotNone(self.tables, self.summary)

    def _detok(self, tokenizer=None):
        detok = _detokenizer()
        detok.tokenizer = tokenizer or self.tokenizer
        detok.byte_tables = self.tables
        return detok

    def test_byte_level_streams_equal_a_one_shot_decode(self):
        """Rows of any size, cut anywhere inside a character, with special and
        added tokens and invalid bytes, stream the one-shot decode."""
        tok = self.tokenizer
        n = len(tok)
        weighted = [_byte_id(tok, b) for b in range(256)]
        weighted += tok.convert_tokens_to_ids(["<|eot|>", "<tool>"])
        rng = random.Random(0)
        for case in range(200):
            ids = [
                rng.choice(weighted) if rng.random() < 0.4 else rng.randrange(n)
                for _ in range(rng.randint(1, 60))
            ]
            rows, rest = [], ids
            while rest:
                width = rng.randint(1, 9)
                rows.append(rest[:width])
                rest = rest[width:]
            for skip in (True, False):
                with self.subTest(case=case, skip_special_tokens=skip):
                    texts = _stream(self._detok(), rows, skip_special_tokens=skip)
                    self.assertEqual(
                        "".join(texts), tok.decode(ids, skip_special_tokens=skip)
                    )

    def test_text_that_never_completes_decodes_only_each_rows_ids(self):
        """A long run of skipped special tokens or stray bytes never sends a
        row's window back to the tokenizer, so no row costs the run's length."""
        tok = self.tokenizer
        eot = tok.convert_tokens_to_ids("<|eot|>")
        stray = _byte_id(tok, 0x80)
        rows = [[eot] * 16] * 100 + [[stray] * 16] * 100
        with (
            mock.patch.object(
                tok, "decode", side_effect=AssertionError("decoded a window")
            ),
            mock.patch.object(
                tok, "batch_decode", side_effect=AssertionError("decoded a window")
            ),
        ):
            texts = _stream(self._detok(), rows)
        self.assertEqual("".join(texts), "\ufffd" * 1600)

    def test_a_row_ending_inside_a_character_waits_for_its_stop_string(self):
        """The text of a row cut inside a character waits, since it may begin a
        stop string; the finished row trims the whole stop string."""
        tok = self.tokenizer
        head = tok.encode("ab ST", add_special_tokens=False)
        tail = tok.encode("OP", add_special_tokens=False)
        rows = [head + [_byte_id(tok, 0xC3)], [_byte_id(tok, 0xA9)] + tail]
        texts = _stream(
            self._detok(),
            rows,
            finished_reason={"type": "stop", "matched": "ST\u00e9OP"},
            has_stop_strs=True,
        )
        self.assertEqual(texts, ["", "ab "])

    def test_a_row_ending_in_an_invalid_byte_waits_for_a_stop_regex(self):
        """A stop regex can match U+FFFD, and the scheduler checks no regex
        prefix, so text ending in one waits; the finished row trims it."""
        tok = self.tokenizer
        rows = [
            tok.encode("ab ST", add_special_tokens=False) + [_byte_id(tok, 0x80)],
            [tok.convert_tokens_to_ids("<|eot|>")],
            tok.encode("OP", add_special_tokens=False),
        ]
        texts = _stream(
            self._detok(),
            rows,
            finished_reason={
                "type": "stop",
                "matched": "ST.OP",
                "_trim_str": "ST\ufffdOP",
            },
            has_stop_strs=True,
        )
        self.assertEqual(texts, ["", "", "ab "])

    def test_without_stop_strings_a_cut_row_sends_its_whole_characters(self):
        tok = self.tokenizer
        rows = [
            tok.encode("ab ", add_special_tokens=False) + [_byte_id(tok, 0xC3)],
            [_byte_id(tok, 0xA9)] + tok.encode(" x", add_special_tokens=False),
        ]
        self.assertEqual(_stream(self._detok(), rows), ["ab ", "\u00e9 x"])

    def test_a_held_run_of_cut_characters_streams_a_one_shot_decode(self):
        tok = self.tokenizer
        rows = [[_byte_id(tok, 0xC3)]] * 300 + [[_byte_id(tok, 0xA9)]]
        texts = _stream(self._detok(), rows, has_stop_strs=True)
        self.assertEqual(texts[:-1], [""] * 300)
        self.assertEqual(texts[-1], tok.decode(sum(rows, [])))

    def test_the_prompt_tail_is_context_not_text(self):
        """Output text starts after the context; a character the context cut
        belongs to the context, as in the window path."""
        tok = self.tokenizer
        hi = tok.encode("hi ", add_special_tokens=False)
        ab = tok.encode("ab", add_special_tokens=False)
        zhong = [_byte_id(tok, b) for b in "\u4e2d".encode()]
        cases = [
            (hi, [ab], "ab"),
            (hi + zhong[:2], [[zhong[2]] + ab], "ab"),
            (hi + zhong[:1], [[zhong[1]], [zhong[2]] + ab], "ab"),
            # A surrogate prefix: one cut, two replacement characters.
            (hi + [_byte_id(tok, 0xED), _byte_id(tok, 0xA0)], [ab], "ab"),
            (hi + [_byte_id(tok, 0xED)], [[_byte_id(tok, 0xA0)] + ab], "\ufffdab"),
        ]
        for prompt_tail_ids, rows, want in cases:
            with self.subTest(prompt_tail_ids=prompt_tail_ids):
                texts = _stream(self._detok(), rows, prompt_tail_ids=prompt_tail_ids)
                self.assertEqual("".join(texts), want)

    def test_a_matched_stop_token_is_trimmed_with_special_tokens_kept(self):
        tok = self.tokenizer
        eot = tok.convert_tokens_to_ids("<|eot|>")
        rows = [tok.encode("hello", add_special_tokens=False), [eot]]
        texts = _stream(
            self._detok(),
            rows,
            skip_special_tokens=False,
            finished_reason={"type": "stop", "matched": eot},
        )
        self.assertEqual(texts, ["hello", ""])

    def test_tokenizers_the_tables_cannot_cover_get_none(self):
        cases = {
            "not ByteLevel": _byte_level_tokenizer(decoder=decoders.Metaspace()),
            "space cleanup": _byte_level_tokenizer(clean_up_spaces=True),
            "not fast": _Tokenizer(),
            "decode differs": _byte_level_tokenizer(
                cls=_RewritingTokenizer,
                rewrite=lambda text, skip: text.replace("<tool>", "[tool]"),
            ),
            "a lone id decodes differently": _byte_level_tokenizer(
                cls=_RewritingTokenizer,
                rewrite=lambda text, skip: (
                    "[tool]" if not skip and text == "<tool>" else text
                ),
            ),
            "batched decode differs": _byte_level_tokenizer(
                cls=_BatchRewritingTokenizer
            ),
            "added ids decode together": _byte_level_tokenizer(
                cls=_RewritingTokenizer,
                rewrite=lambda text, skip: text.replace(
                    "<tool><|eot|>", "<tool> <|eot|>"
                ),
            ),
        }
        for name, tok in cases.items():
            with self.subTest(name):
                tables, summary = build_byte_tables(tok)
                self.assertIsNone(tables, summary)

    def test_a_subclass_loading_its_own_tokenizer_gets_the_tables(self):
        """A DetokenizerManager subclass whose init_tokenizer never calls the
        base one still builds the tables for its tokenizer."""
        tok = self.tokenizer

        class _OwnTokenizer(DetokenizerManager):
            def init_tokenizer(self, server_args):
                self.tokenizer = tok

        with (
            envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(True),
            mock.patch.object(DetokenizerManager, "init_ipc_channels"),
            mock.patch.object(DetokenizerManager, "init_running_status"),
            mock.patch.object(DetokenizerManager, "init_request_dispatcher"),
        ):
            detok = _OwnTokenizer(server_args=None, port_args=None)
        self.assertIsNotNone(detok.byte_tables)

    def test_the_switch_off_keeps_the_window(self):
        detok = self._detok()
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(False):
            self.assertIsNone(detok._init_byte_tables())
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(True):
            self.assertIsNotNone(detok._init_byte_tables())


if __name__ == "__main__":
    unittest.main()
