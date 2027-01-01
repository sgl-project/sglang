"""Beam search output invariants: per-beam stop trimming and packed IPC parity.

1. A group's returned beams mix stop-finished and length-finished ones, so stop
   trimming must consult each beam's own finish reason, never the leader's.
2. Columnar PackedBeamOutput (device-history fast path) must match the legacy
   BeamSearchOutput tokens, float64 scores, public response schema, isolated
   finish_reason dicts, and msgpack tagged-union round-trip.
"""

import unittest
from array import array
from types import SimpleNamespace

import msgspec
import numpy as np
import torch

from sglang.srt.beam_search import BeamGroup, joint_select, select_final_topk
from sglang.srt.beam_search.joint_select import FinalSelect
from sglang.srt.beam_search.output import (
    beam_completion_tokens,
    build_beam_search_out,
    decode_beam_search_output,
    pack_beam_search_output,
    try_build_beam_search_out_dict,
)
from sglang.srt.beam_search.types import (
    PACKED_SCORE_DTYPE,
    PACKED_TOKEN_DTYPE,
    BeamSearchSequence,
    PackedBeamOutput,
)
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader
from sglang.srt.managers.io_struct import (
    BatchStrOutput,
    BatchTokenIDOutput,
    BeamSearchOutput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

STOP_ID = 99


def _trim(output, finished_reason, no_stop_trim):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
    )
    return DetokenizerManager.trim_matched_stop(
        stub, output, finished_reason, no_stop_trim
    )


def _header(*, no_stop_trim):
    return DetokenizeHeader(
        prompt_tail_ids=array("q"),
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        no_stop_trim=no_stop_trim,
        http_worker_ipc=None,
    )


class _IdTokenizer:
    """Renders the token list it was handed, so assertions read the trim result."""

    def decode(self, tokens, **kwargs):
        return ",".join(str(t) for t in tokens)

    def batch_decode(self, token_lists, **kwargs):
        return [self.decode(t) for t in token_lists]


def _select(cum, logprobs, tokens, k):
    return joint_select(
        torch.tensor(cum, dtype=torch.float32),
        torch.tensor(logprobs, dtype=torch.float32),
        torch.tensor(tokens, dtype=torch.int64),
        torch.tensor([STOP_ID], dtype=torch.int64),
        k,
    )


def _mixed_group(*, stop_wins: bool) -> BeamGroup:
    """A finished group with one stop-matched and one length-finished beam;
    stop_wins picks which of the two scores higher, i.e. the leader's reason."""
    group = BeamGroup(beam_width=2, stop_token_ids=[STOP_ID], max_new_tokens=3)
    group.advance(_select([0.0], [[-0.1, -0.2, -0.3, -0.4]], [[1, 2, 3, 4]], 2))

    # Bounded on both sides: low enough that the 3-token length beam outscores it
    # once normalized (-0.12), high enough to stay inside the examined window --
    # a stop candidate ranked past k survivors never finishes at all.
    stop_logprob = -0.05 if stop_wins else -0.15
    group.advance(
        _select(
            [-0.1, -0.2],
            [[stop_logprob, -0.2, -0.5, -0.9], [-0.11, -0.4, -0.8, -1.2]],
            [[STOP_ID, 5, 6, 7], [8, 9, 10, 11]],
            2,
        )
    )
    assert len(group.completed) == 1, "the stop candidate should have finished"

    # max_new_tokens: the surviving frontier finishes by length.
    group.advance_final(
        select_final_topk(
            group.frontier_cum_logprobs,
            torch.tensor([[-0.1, -0.9], [-0.05, -0.9]], dtype=torch.float32),
            torch.tensor([[12, 13], [14, 15]], dtype=torch.int64),
            2,
        )
    )
    group.final_results = group.finalize()
    return group


def _pack_response(group):
    packed = pack_beam_search_output(SimpleNamespace(beam_group=group))
    recv_obj = SimpleNamespace(
        beam_search_output=[packed],
        # The leader's reason, which the trim must not consult.
        finished_reasons=[{"type": "stop", "matched": STOP_ID}],
    )
    return packed, recv_obj


def _decode_output(recv_obj, headers, *, disable_batch_decode):
    return decode_beam_search_output(
        recv_obj,
        headers,
        tokenizer=_IdTokenizer(),
        disable_batch_decode=disable_batch_decode,
        trim_matched_stop=_trim,
    )


def _decode(group, *, disable_batch_decode):
    packed, recv_obj = _pack_response(group)
    _decode_output(
        recv_obj,
        [_header(no_stop_trim=False)],
        disable_batch_decode=disable_batch_decode,
    )
    return {tuple(s.tokens): s.text for s in packed.sequences}


class TestDecodeBeamSearchOutput(CustomTestCase):
    def _assert_mixed_group_trims(self, *, stop_wins, disable_batch_decode):
        group = _mixed_group(stop_wins=stop_wins)
        texts = _decode(group, disable_batch_decode=disable_batch_decode)
        matched = [r for r in group.final_results if r.matched_token is not None]
        length = [r for r in group.final_results if r.matched_token is None]
        self.assertEqual(len(matched), 1, group.final_results)
        self.assertEqual(len(length), 1, group.final_results)

        # The stop token is trimmed off the matched beam...
        stop_tokens = tuple(matched[0].tokens)
        self.assertEqual(stop_tokens[-1], STOP_ID)
        self.assertEqual(texts[stop_tokens], ",".join(map(str, stop_tokens[:-1])))
        # ...and the length-finished beam keeps every token.
        len_tokens = tuple(length[0].tokens)
        self.assertEqual(texts[len_tokens], ",".join(map(str, len_tokens)))

    def test_leader_matched_does_not_trim_the_length_beam(self):
        for disable_batch_decode in (True, False):
            with self.subTest(disable_batch_decode=disable_batch_decode):
                self._assert_mixed_group_trims(
                    stop_wins=True, disable_batch_decode=disable_batch_decode
                )

    def test_leader_length_still_trims_the_matched_beam(self):
        for disable_batch_decode in (True, False):
            with self.subTest(disable_batch_decode=disable_batch_decode):
                self._assert_mixed_group_trims(
                    stop_wins=False, disable_batch_decode=disable_batch_decode
                )

    def test_no_stop_trim_keeps_the_stop_token(self):
        group = _mixed_group(stop_wins=True)
        packed, recv_obj = _pack_response(group)
        _decode_output(
            recv_obj, [_header(no_stop_trim=True)], disable_batch_decode=True
        )
        for seq in packed.sequences:
            self.assertEqual(seq.text, ",".join(map(str, seq.tokens)))

    def test_non_beam_item_in_a_mixed_batch_is_skipped(self):
        group = _mixed_group(stop_wins=True)
        packed = pack_beam_search_output(SimpleNamespace(beam_group=group))
        recv_obj = SimpleNamespace(
            beam_search_output=[None, packed],
            finished_reasons=[None, {"type": "stop", "matched": STOP_ID}],
        )
        _decode_output(
            recv_obj,
            [_header(no_stop_trim=False), _header(no_stop_trim=False)],
            disable_batch_decode=False,
        )
        self.assertTrue(all(s.text is not None for s in packed.sequences))

    def test_beam_row_without_detokenize_state_is_skipped(self):
        """A row with no header gets no beam text instead of failing the whole batch."""
        for disable_batch_decode in (True, False):
            with self.subTest(disable_batch_decode=disable_batch_decode):
                group = _mixed_group(stop_wins=True)
                packed, recv_obj = _pack_response(group)
                _decode_output(
                    recv_obj, [None], disable_batch_decode=disable_batch_decode
                )
                self.assertTrue(all(s.text is None for s in packed.sequences))


def _batch_output(cls, **fields):
    empty = {f.name: [] for f in msgspec.structs.fields(cls) if f.required}
    if "output_ids_flat" in empty:
        empty["output_ids_flat"] = array("q")
    return cls(**{**empty, **fields})


def _run_fixed_group(device_history: bool, length_penalty: float = 0.8) -> BeamGroup:
    gen = torch.Generator().manual_seed(42)
    group = BeamGroup(
        beam_width=6,
        num_return=4,
        max_new_tokens=3,
        length_penalty=length_penalty,
        device_history=device_history,
    )
    empty_stop = torch.empty(0, dtype=torch.int64)
    for step in range(3):
        n_par = 1 if step == 0 else 6
        lp = -torch.rand((n_par, 12), generator=gen, dtype=torch.float32)
        toks = torch.randint(1, 50000, (n_par, 12), generator=gen, dtype=torch.int64)
        cum = torch.zeros(1) if step == 0 else group.frontier_cum_logprobs
        if step < 2:
            group.advance(joint_select(cum, lp, toks, empty_stop, 6))
        else:
            group.advance_final(select_final_topk(cum, lp, toks, 6))
    return group


class TestPackedBeamOutput(CustomTestCase):
    def test_finalize_packed_unsorted_tiebreak(self):
        group = BeamGroup(
            beam_width=4,
            num_return=3,
            max_new_tokens=1,
            length_penalty=-0.5,
            device_history=True,
        )
        group.advance_final(
            FinalSelect(
                tokens=torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64),
                parent_idx=torch.zeros(5, dtype=torch.int64),
                cum_logprobs=torch.tensor([-3.0, -1.0, -2.0, -0.5, -1.0]),
            )
        )
        expected = group.finalize()[:3]
        packed = group.finalize_packed()
        toks = (
            np.frombuffer(packed.tokens_bytes, dtype=PACKED_TOKEN_DTYPE)
            .reshape(packed.num_beams, packed.seq_len)
            .tolist()
        )
        scores = np.frombuffer(packed.scores_bytes, dtype=PACKED_SCORE_DTYPE).tolist()
        self.assertEqual(toks, [[40], [20], [50]])
        self.assertEqual(scores, [r.beam_score for r in expected])

    def test_end_to_end_schema_parity_with_legacy(self):
        fr = FINISH_LENGTH(length=3).to_json()
        base_meta = {"id": "req-1", "prompt_tokens": 25}
        for disable_batch_decode in (False, True):
            for include_text in (False, True):
                carriers = []
                for dev in (True, False):
                    g = _run_fixed_group(device_history=dev)
                    g.final_results = g.finalize_packed() if dev else g.finalize()
                    c = pack_beam_search_output(SimpleNamespace(beam_group=g))
                    if include_text:
                        decode_beam_search_output(
                            SimpleNamespace(
                                beam_search_output=[c], finished_reasons=[fr]
                            ),
                            [_header(no_stop_trim=False)],
                            tokenizer=_IdTokenizer(),
                            disable_batch_decode=disable_batch_decode,
                            trim_matched_stop=_trim,
                        )
                    carriers.append(c)

                packed_out, legacy_out = carriers
                self.assertEqual(
                    beam_completion_tokens(packed_out),
                    beam_completion_tokens(legacy_out),
                )
                cls = BatchStrOutput if include_text else BatchTokenIDOutput
                extra = {"output_strs": [""]} if include_text else {}
                got, ref = [
                    build_beam_search_out(
                        try_build_beam_search_out_dict(
                            _batch_output(
                                cls,
                                rids=["req-1"],
                                finished_reasons=[fr],
                                beam_search_output=[c],
                                **extra,
                            ),
                            0,
                            base_meta,
                        )
                    )
                    for c in carriers
                ]
                self.assertEqual(got, ref)
                beams = got["meta_info"]["beam_results"]
                fr_ids = [id(b["meta_info"]["finish_reason"]) for b in beams]
                self.assertEqual(len(set(fr_ids)), len(beams))
                self.assertNotIn(id(packed_out.finish_reason), fr_ids)

    def test_msgpack_tagged_union_roundtrip(self):
        toks = np.arange(12, dtype=PACKED_TOKEN_DTYPE).reshape(4, 3)
        scores = np.array([-0.1, -0.2, -0.3, -0.4], dtype=PACKED_SCORE_DTYPE)
        fr = FINISH_LENGTH(length=3).to_json()
        packed = PackedBeamOutput(
            tokens_bytes=toks.tobytes(),
            scores_bytes=scores.tobytes(),
            num_beams=4,
            seq_len=3,
            finish_reason=fr,
        )
        legacy = BeamSearchOutput(
            sequences=[
                BeamSearchSequence(
                    tokens=[1, 2, 3],
                    cum_logprob=-0.6,
                    beam_score=-0.2,
                    finish_reason=fr,
                )
            ]
        )
        mixed_tok = _batch_output(
            BatchTokenIDOutput,
            rids=["r0", "r1", "r2"],
            finished_reasons=[None, fr, fr],
            beam_search_output=[None, packed, legacy],
        )
        self.assertEqual(
            msgpack_decode(msgpack_encode(mixed_tok)).beam_search_output,
            [None, packed, legacy],
        )
        packed.texts = ["a", "b", "c", "d"]
        batch_str = _batch_output(
            BatchStrOutput,
            rids=["r0", "r1"],
            output_strs=["", ""],
            finished_reasons=[None, fr],
            beam_search_output=[None, packed],
        )
        self.assertEqual(
            msgpack_decode(msgpack_encode(batch_str)).beam_search_output,
            [None, packed],
        )


if __name__ == "__main__":
    unittest.main()
