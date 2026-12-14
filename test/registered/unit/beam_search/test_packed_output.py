"""Unit tests for PackedBeamOutput (columnar beam finalization & flat-bytes IPC)."""

import pickle
import unittest
from array import array
from types import SimpleNamespace

import msgspec
import numpy as np
import torch

from sglang.srt.beam_search import BeamGroup, joint_select, select_final_topk
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.joint_select import FinalSelect
from sglang.srt.beam_search.output import (
    _build_beam_search_out_dict,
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
from sglang.srt.managers.multi_tokenizer_mixin import (
    _handle_output_by_index,
    _handle_output_by_indices,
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


def _header(
    *, skip_special_tokens=True, spaces_between_special_tokens=True, no_stop_trim=False
):
    return DetokenizeHeader(
        prompt_tail_ids=array("q"),
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
        no_stop_trim=no_stop_trim,
        http_worker_ipc=None,
    )


def _batch_output(cls, **fields):
    empty = {f.name: [] for f in msgspec.structs.fields(cls) if f.required}
    if "output_ids_flat" in empty:
        empty["output_ids_flat"] = array("q")
    return cls(**{**empty, **fields})


class _IdTokenizer:
    def decode(self, tokens, **kwargs):
        return ",".join(str(t) for t in tokens)

    def batch_decode(self, token_lists, **kwargs):
        return [self.decode(t) for t in token_lists]


class _Leader:
    """Weak-referenceable stub leader Req for coordinator lifecycle tests."""

    def __init__(self, beam_group):
        self.beam_group = beam_group
        self.to_finish = None
        self.finished_reason = None

    def finish_outside_step(self, reason):
        self.finished_reason = reason

    def clear_requested_finish(self):
        self.to_finish = None


def _run_group(
    *,
    beam_width: int,
    num_return: int,
    max_new_tokens: int,
    length_penalty: float,
    device_history: bool,
    seed: int = 0,
) -> BeamGroup:
    gen = torch.Generator().manual_seed(seed)
    group = BeamGroup(
        beam_width=beam_width,
        num_return=num_return,
        max_new_tokens=max_new_tokens,
        length_penalty=length_penalty,
        device_history=device_history,
    )
    vocab = max(beam_width * 2, 16)
    empty_stop = torch.empty(0, dtype=torch.int64)
    for step in range(max_new_tokens):
        num_parents = 1 if step == 0 else beam_width
        cand_k = min(beam_width * 2, vocab)
        logprobs = -torch.rand(
            (num_parents, cand_k), generator=gen, dtype=torch.float32
        )
        tokens = torch.randint(
            1, 50000, (num_parents, cand_k), generator=gen, dtype=torch.int64
        )
        cum = (
            torch.zeros(1, dtype=torch.float32)
            if step == 0
            else group.frontier_cum_logprobs
        )
        if step < max_new_tokens - 1:
            sel = joint_select(cum, logprobs, tokens, empty_stop, beam_width)
            group.advance(sel)
        else:
            sel = select_final_topk(cum, logprobs, tokens, beam_width)
            group.advance_final(sel)
    return group


class _DenseModelConfig:
    hf_config = SimpleNamespace()
    model_path = ""
    vocab_size = 0
    revision = None
    is_draft_model = False


def _make_coordinator() -> BeamCoordinator:
    return BeamCoordinator(
        model_config=_DenseModelConfig,
        spec_algorithm=None,
        dllm_enabled=False,
        max_req_len=0,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=SimpleNamespace(storage=None),
        tree_cache=None,
        future_map=None,
    )


class TestBeamGroupFinalizePacked(CustomTestCase):
    def test_parity_with_finalize_across_shapes(self):
        cases = [
            (1, 1, 1, 1.0),
            (4, 4, 3, 1.0),
            (8, 3, 3, 0.6),
            (16, 16, 4, 0.0),
            (32, 10, 3, 1.5),
            (8, 5, 3, -0.5),
        ]
        for idx, (beam_width, num_return, max_new_tokens, length_penalty) in enumerate(
            cases
        ):
            with self.subTest(
                beam_width=beam_width,
                num_return=num_return,
                max_new_tokens=max_new_tokens,
                length_penalty=length_penalty,
            ):
                group = _run_group(
                    beam_width=beam_width,
                    num_return=num_return,
                    max_new_tokens=max_new_tokens,
                    length_penalty=length_penalty,
                    device_history=True,
                    seed=100 + idx,
                )
                expected = group.finalize()[:num_return]
                packed = group.finalize_packed()
                self.assertIsNotNone(packed)
                self.assertEqual(packed.num_beams, len(expected))
                self.assertEqual(packed.seq_len, max_new_tokens)

                toks = (
                    np.frombuffer(packed.tokens_bytes, dtype=PACKED_TOKEN_DTYPE)
                    .reshape(packed.num_beams, packed.seq_len)
                    .tolist()
                )
                scores = np.frombuffer(
                    packed.scores_bytes, dtype=PACKED_SCORE_DTYPE
                ).tolist()
                self.assertEqual(toks, [r.tokens for r in expected])
                for got, ref in zip(scores, expected):
                    self.assertAlmostEqual(got, ref.beam_score, places=12)

    def test_unsorted_final_select_with_ties_and_extra_rows(self):
        group = BeamGroup(
            beam_width=4,
            num_return=3,
            max_new_tokens=1,
            length_penalty=0.7,
            device_history=True,
        )
        # 5 unsorted rows (> beam_width=4) with an exact score tie between rows 1 and 4.
        unsorted = FinalSelect(
            tokens=torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64),
            parent_idx=torch.zeros(5, dtype=torch.int64),
            cum_logprobs=torch.tensor(
                [-3.0, -1.0, -2.0, -0.5, -1.0], dtype=torch.float32
            ),
        )
        group.advance_final(unsorted)

        expected = group.finalize()[: group.num_return]
        packed = group.finalize_packed()
        self.assertIsNotNone(packed)
        self.assertEqual(packed.num_beams, 3)

        toks = (
            np.frombuffer(packed.tokens_bytes, dtype=PACKED_TOKEN_DTYPE)
            .reshape(packed.num_beams, packed.seq_len)
            .tolist()
        )
        scores = np.frombuffer(packed.scores_bytes, dtype=PACKED_SCORE_DTYPE).tolist()
        # Tie at -1.0 must preserve original order: token 20 before token 50.
        self.assertEqual(toks, [[40], [20], [50]])
        self.assertEqual(toks, [r.tokens for r in expected])
        for got, ref in zip(scores, expected):
            self.assertAlmostEqual(got, ref.beam_score, places=12)

    def test_num_return_zero_returns_none(self):
        group = _run_group(
            beam_width=4,
            num_return=0,
            max_new_tokens=2,
            length_penalty=1.0,
            device_history=True,
            seed=7,
        )
        self.assertIsNone(group.finalize_packed())
        group.packed_final = group.finalize_packed()
        self.assertIsNone(pack_beam_search_output(SimpleNamespace(beam_group=group)))

    def test_coordinator_lifecycle_device_vs_host_history(self):
        # 1. device_history=True -> _finish_group populates packed_final only.
        coord = _make_coordinator()
        dev_group = _run_group(
            beam_width=4,
            num_return=3,
            max_new_tokens=3,
            length_penalty=1.0,
            device_history=True,
            seed=11,
        )
        dev_leader = _Leader(dev_group)
        dev_group.leader = dev_leader
        coord._num_live_groups = 1
        coord._finish_group(dev_group)

        self.assertIsNotNone(dev_group.packed_final)
        self.assertIsNone(dev_group.final_results)
        self.assertEqual(
            dev_leader.finished_reason.to_json(), FINISH_LENGTH(length=3).to_json()
        )
        self.assertTrue(dev_group.retired)

        # 2. device_history=False -> _finish_group populates final_results only.
        coord_host = _make_coordinator()
        host_group = _run_group(
            beam_width=4,
            num_return=3,
            max_new_tokens=3,
            length_penalty=1.0,
            device_history=False,
            seed=11,
        )
        host_leader = _Leader(host_group)
        host_group.leader = host_leader
        coord_host._num_live_groups = 1
        coord_host._finish_group(host_group)

        self.assertIsNotNone(host_group.final_results)
        self.assertIsNone(host_group.packed_final)
        self.assertEqual(
            host_leader.finished_reason.to_json(), FINISH_LENGTH(length=3).to_json()
        )

        # 3. _abort_group and retire_group clear packed_final.
        coord_abort = _make_coordinator()
        aborted = _run_group(
            beam_width=4,
            num_return=2,
            max_new_tokens=2,
            length_penalty=1.0,
            device_history=True,
            seed=13,
        )
        aborted.packed_final = aborted.finalize_packed()
        abort_leader = _Leader(aborted)
        aborted.leader = abort_leader
        coord_abort._num_live_groups = 1
        coord_abort._abort_group(aborted)
        self.assertIsNone(aborted.packed_final)
        self.assertIsNone(pack_beam_search_output(abort_leader))

        coord_retire = _make_coordinator()
        retired = _run_group(
            beam_width=4,
            num_return=2,
            max_new_tokens=2,
            length_penalty=1.0,
            device_history=True,
            seed=17,
        )
        retired.packed_final = retired.finalize_packed()
        retire_leader = _Leader(retired)
        retired.leader = retire_leader
        coord_retire._num_live_groups = 1
        coord_retire.retire_group(retire_leader)
        self.assertIsNone(retired.packed_final)
        self.assertIsNone(pack_beam_search_output(retire_leader))


class TestPackedBeamOutputPipeline(CustomTestCase):
    def test_end_to_end_schema_parity_with_legacy(self):
        for disable_batch_decode in (False, True):
            for include_text in (False, True):
                with self.subTest(
                    disable_batch_decode=disable_batch_decode,
                    include_text=include_text,
                ):
                    packed_group = _run_group(
                        beam_width=6,
                        num_return=4,
                        max_new_tokens=3,
                        length_penalty=0.8,
                        device_history=True,
                        seed=42,
                    )
                    packed_group.packed_final = packed_group.finalize_packed()
                    packed_out = pack_beam_search_output(
                        SimpleNamespace(beam_group=packed_group)
                    )

                    legacy_group = _run_group(
                        beam_width=6,
                        num_return=4,
                        max_new_tokens=3,
                        length_penalty=0.8,
                        device_history=False,
                        seed=42,
                    )
                    legacy_group.final_results = legacy_group.finalize()
                    legacy_out = pack_beam_search_output(
                        SimpleNamespace(beam_group=legacy_group)
                    )

                    self.assertIsInstance(packed_out, PackedBeamOutput)
                    self.assertIsInstance(legacy_out, BeamSearchOutput)
                    self.assertEqual(
                        beam_completion_tokens(packed_out),
                        beam_completion_tokens(legacy_out),
                    )
                    self.assertEqual(beam_completion_tokens(packed_out), 12)

                    fr = FINISH_LENGTH(length=3).to_json()
                    if include_text:
                        for carrier in (packed_out, legacy_out):
                            decode_beam_search_output(
                                SimpleNamespace(
                                    beam_search_output=[carrier],
                                    finished_reasons=[fr],
                                ),
                                [_header()],
                                tokenizer=_IdTokenizer(),
                                disable_batch_decode=disable_batch_decode,
                                trim_matched_stop=_trim,
                            )
                        recv_cls = BatchStrOutput
                        extra = {"output_strs": [""]}
                    else:
                        recv_cls = BatchTokenIDOutput
                        extra = {}

                    base_meta = {"id": "req-1", "prompt_tokens": 25}
                    recv_packed = _batch_output(
                        recv_cls,
                        rids=["req-1"],
                        finished_reasons=[fr],
                        beam_search_output=[packed_out],
                        **extra,
                    )
                    recv_legacy = _batch_output(
                        recv_cls,
                        rids=["req-1"],
                        finished_reasons=[fr],
                        beam_search_output=[legacy_out],
                        **extra,
                    )

                    got_raw = try_build_beam_search_out_dict(recv_packed, 0, base_meta)
                    ref_raw = try_build_beam_search_out_dict(recv_legacy, 0, base_meta)
                    self.assertIsNotNone(got_raw)
                    self.assertEqual(
                        build_beam_search_out(got_raw),
                        build_beam_search_out(ref_raw),
                    )

    def test_finish_reason_mutation_isolation(self):
        for include_text in (False, True):
            with self.subTest(include_text=include_text):
                group = _run_group(
                    beam_width=6,
                    num_return=4,
                    max_new_tokens=3,
                    length_penalty=0.8,
                    device_history=True,
                    seed=42,
                )
                group.packed_final = group.finalize_packed()
                packed_out = pack_beam_search_output(SimpleNamespace(beam_group=group))
                self.assertIsInstance(packed_out, PackedBeamOutput)

                fr = FINISH_LENGTH(length=3).to_json()
                if include_text:
                    decode_beam_search_output(
                        SimpleNamespace(
                            beam_search_output=[packed_out],
                            finished_reasons=[fr],
                        ),
                        [_header()],
                        tokenizer=_IdTokenizer(),
                        disable_batch_decode=False,
                        trim_matched_stop=_trim,
                    )
                    recv = _batch_output(
                        BatchStrOutput,
                        rids=["req-1"],
                        output_strs=[""],
                        finished_reasons=[fr],
                        beam_search_output=[packed_out],
                    )
                else:
                    recv = _batch_output(
                        BatchTokenIDOutput,
                        rids=["req-1"],
                        finished_reasons=[fr],
                        beam_search_output=[packed_out],
                    )

                out = build_beam_search_out(
                    try_build_beam_search_out_dict(
                        recv, 0, {"id": "req-1", "prompt_tokens": 25}
                    )
                )
                beams = out["meta_info"]["beam_results"]
                self.assertEqual(len(beams), 4)
                fr_ids = [id(b["meta_info"]["finish_reason"]) for b in beams]
                self.assertEqual(len(set(fr_ids)), 4)
                self.assertNotIn(id(packed_out.finish_reason), fr_ids)

                # Mutating the second beam must not affect the leader, siblings, or wire carrier.
                beams[1]["meta_info"]["finish_reason"]["length"] = 999
                self.assertEqual(out["meta_info"]["finish_reason"]["length"], 3)
                self.assertEqual(beams[0]["meta_info"]["finish_reason"]["length"], 3)
                self.assertEqual(beams[2]["meta_info"]["finish_reason"]["length"], 3)
                self.assertEqual(beams[3]["meta_info"]["finish_reason"]["length"], 3)
                self.assertEqual(packed_out.finish_reason["length"], 3)

                # Mutating the first beam must not affect siblings or wire carrier.
                beams[0]["meta_info"]["finish_reason"]["length"] = 777
                self.assertEqual(beams[2]["meta_info"]["finish_reason"]["length"], 3)
                self.assertEqual(packed_out.finish_reason["length"], 3)

        # Nested finish_reason dicts (e.g. ignored_stop) and None are also handled cleanly.
        toks = np.arange(9, dtype=PACKED_TOKEN_DTYPE).reshape(3, 3)
        scores = np.array([-0.1, -0.2, -0.3], dtype=PACKED_SCORE_DTYPE)
        nested_fr = FINISH_LENGTH(length=3, ignored_stop_position=2).to_json()
        nested_carrier = PackedBeamOutput(
            tokens_bytes=toks.tobytes(),
            scores_bytes=scores.tobytes(),
            num_beams=3,
            seq_len=3,
            finish_reason=nested_fr,
        )
        recv_nested = _batch_output(
            BatchTokenIDOutput,
            rids=["req-nested"],
            finished_reasons=[nested_fr],
            beam_search_output=[nested_carrier],
        )
        out_nested = build_beam_search_out(
            try_build_beam_search_out_dict(recv_nested, 0, {"id": "req-nested"})
        )
        nested_beams = out_nested["meta_info"]["beam_results"]
        nested_beams[1]["meta_info"]["finish_reason"]["ignored_stop"]["position"] = 99
        self.assertEqual(
            out_nested["meta_info"]["finish_reason"]["ignored_stop"]["position"], 2
        )
        self.assertEqual(
            nested_beams[2]["meta_info"]["finish_reason"]["ignored_stop"]["position"], 2
        )
        self.assertEqual(nested_carrier.finish_reason["ignored_stop"]["position"], 2)

        none_carrier = PackedBeamOutput(
            tokens_bytes=toks.tobytes(),
            scores_bytes=scores.tobytes(),
            num_beams=3,
            seq_len=3,
            finish_reason=None,
        )
        recv_none = _batch_output(
            BatchTokenIDOutput,
            rids=["req-none"],
            finished_reasons=[FINISH_LENGTH(length=3).to_json()],
            beam_search_output=[none_carrier],
        )
        out_none = build_beam_search_out(
            try_build_beam_search_out_dict(recv_none, 0, {"id": "req-none"})
        )
        self.assertEqual(
            [
                b["meta_info"]["finish_reason"]
                for b in out_none["meta_info"]["beam_results"]
            ],
            [None, None, None],
        )

    def test_evicted_header_emits_empty_text(self):
        group = _run_group(
            beam_width=4,
            num_return=3,
            max_new_tokens=3,
            length_penalty=1.0,
            device_history=True,
            seed=21,
        )
        group.packed_final = group.finalize_packed()
        packed_out = pack_beam_search_output(SimpleNamespace(beam_group=group))
        fr = FINISH_LENGTH(length=3).to_json()

        decode_beam_search_output(
            SimpleNamespace(beam_search_output=[packed_out], finished_reasons=[fr]),
            [None],
            tokenizer=_IdTokenizer(),
            disable_batch_decode=False,
            trim_matched_stop=_trim,
        )
        self.assertIsInstance(packed_out, PackedBeamOutput)
        self.assertIsNone(packed_out.texts)

        recv = _batch_output(
            BatchStrOutput,
            rids=["req-evicted"],
            output_strs=[""],
            finished_reasons=[fr],
            beam_search_output=[packed_out],
        )
        out_dict = try_build_beam_search_out_dict(recv, 0, {"id": "req-evicted"})
        self.assertIsNotNone(out_dict)
        self.assertEqual([b["text"] for b in out_dict["beam_results"]], ["", "", ""])

    def test_zero_beam_packed_guard(self):
        empty_packed = PackedBeamOutput(
            tokens_bytes=b"",
            scores_bytes=b"",
            num_beams=0,
            seq_len=3,
            finish_reason=FINISH_LENGTH(length=3).to_json(),
        )
        group = SimpleNamespace(packed_final=empty_packed, final_results=None)
        self.assertIsNone(pack_beam_search_output(SimpleNamespace(beam_group=group)))

        carrier = empty_packed
        decode_beam_search_output(
            SimpleNamespace(beam_search_output=[carrier], finished_reasons=[None]),
            [_header()],
            tokenizer=_IdTokenizer(),
            disable_batch_decode=False,
            trim_matched_stop=_trim,
        )
        self.assertEqual(carrier.texts, [])

        recv = _batch_output(
            BatchTokenIDOutput,
            rids=["req-empty"],
            finished_reasons=[FINISH_LENGTH(length=3).to_json()],
            beam_search_output=[carrier],
        )
        self.assertIsNone(try_build_beam_search_out_dict(recv, 0, {"id": "req-empty"}))
        self.assertEqual(
            _build_beam_search_out_dict(carrier, {"id": "req-empty"}, recv),
            {"beam_results": []},
        )

    def test_mixed_batch_packed_and_legacy_stop_trimmed(self):
        for disable_batch_decode in (False, True):
            with self.subTest(disable_batch_decode=disable_batch_decode):
                dev_group = _run_group(
                    beam_width=3,
                    num_return=2,
                    max_new_tokens=3,
                    length_penalty=1.0,
                    device_history=True,
                    seed=99,
                )
                dev_group.packed_final = dev_group.finalize_packed()
                packed_carrier = pack_beam_search_output(
                    SimpleNamespace(beam_group=dev_group)
                )

                legacy_carrier = BeamSearchOutput(
                    sequences=[
                        BeamSearchSequence(
                            tokens=[10, 20, STOP_ID],
                            cum_logprob=-0.5,
                            beam_score=-0.5 / 3,
                            finish_reason={"type": "stop", "matched": STOP_ID},
                        ),
                        BeamSearchSequence(
                            tokens=[10, 21, 30],
                            cum_logprob=-0.9,
                            beam_score=-0.3,
                            finish_reason=FINISH_LENGTH(length=3).to_json(),
                        ),
                    ]
                )

                recv_obj = SimpleNamespace(
                    beam_search_output=[None, packed_carrier, legacy_carrier],
                    finished_reasons=[
                        None,
                        FINISH_LENGTH(length=3).to_json(),
                        {"type": "stop", "matched": STOP_ID},
                    ],
                )
                decode_beam_search_output(
                    recv_obj,
                    [_header(), _header(), _header(no_stop_trim=False)],
                    tokenizer=_IdTokenizer(),
                    disable_batch_decode=disable_batch_decode,
                    trim_matched_stop=_trim,
                )
                expected_packed_rows = (
                    np.frombuffer(packed_carrier.tokens_bytes, dtype=PACKED_TOKEN_DTYPE)
                    .reshape(packed_carrier.num_beams, packed_carrier.seq_len)
                    .tolist()
                )
                self.assertEqual(
                    packed_carrier.texts,
                    [",".join(map(str, row)) for row in expected_packed_rows],
                )
                self.assertEqual(legacy_carrier.sequences[0].text, "10,20")
                self.assertEqual(legacy_carrier.sequences[1].text, "10,21,30")

    def test_msgpack_pickle_and_multi_tokenizer_slicing(self):
        # 1. Production-width (B=1800, seq_len=3) msgpack round-trip + wire-size guard.
        num_beams, seq_len = 1800, 3
        toks = np.arange(num_beams * seq_len, dtype=PACKED_TOKEN_DTYPE).reshape(
            num_beams, seq_len
        )
        scores = np.linspace(-0.1, -10.0, num_beams, dtype=PACKED_SCORE_DTYPE)
        fr = FINISH_LENGTH(length=seq_len).to_json()

        packed_carrier = PackedBeamOutput(
            tokens_bytes=toks.tobytes(),
            scores_bytes=scores.tobytes(),
            num_beams=num_beams,
            seq_len=seq_len,
            finish_reason=fr,
        )
        legacy_carrier = BeamSearchOutput(
            sequences=[
                BeamSearchSequence(
                    tokens=row.tolist(),
                    cum_logprob=float(sc * seq_len),
                    beam_score=float(sc),
                    finish_reason=fr,
                )
                for row, sc in zip(toks, scores)
            ]
        )

        batch_tok = _batch_output(
            BatchTokenIDOutput,
            rids=["rid-packed"],
            finished_reasons=[fr],
            beam_search_output=[packed_carrier],
        )
        batch_legacy = _batch_output(
            BatchTokenIDOutput,
            rids=["rid-legacy"],
            finished_reasons=[fr],
            beam_search_output=[legacy_carrier],
        )

        packed_wire = msgpack_encode(batch_tok)
        legacy_wire = msgpack_encode(batch_legacy)
        self.assertLess(len(packed_wire), len(legacy_wire) // 2)

        # Single-hop and double-hop native msgpack round-trip (pre-decode).
        hop1 = msgpack_decode(packed_wire)
        hop2 = msgpack_decode(msgpack_encode(hop1))
        self.assertIsInstance(hop2.beam_search_output[0], PackedBeamOutput)
        self.assertEqual(hop2.beam_search_output[0], packed_carrier)

        # BeamSearchOutput only carries sequences (mutual exclusion via tagged union).
        with self.assertRaises(TypeError):
            BeamSearchOutput()

        # Mixed tagged-union batch round-trip (None + pre-decode PackedBeamOutput + BeamSearchOutput).
        small_legacy = BeamSearchOutput(
            sequences=[
                BeamSearchSequence(
                    tokens=[1, 2, 3],
                    cum_logprob=-0.6,
                    beam_score=-0.2,
                    finish_reason=fr,
                )
            ]
        )
        small_packed_pre_decode = PackedBeamOutput(
            tokens_bytes=toks[:4].tobytes(),
            scores_bytes=scores[:4].tobytes(),
            num_beams=4,
            seq_len=seq_len,
            finish_reason=fr,
        )
        mixed_tok = _batch_output(
            BatchTokenIDOutput,
            rids=["r0", "r1", "r2"],
            finished_reasons=[None, fr, fr],
            beam_search_output=[None, small_packed_pre_decode, small_legacy],
        )
        mixed_decoded = msgpack_decode(msgpack_encode(mixed_tok))
        self.assertIsNone(mixed_decoded.beam_search_output[0])
        self.assertIsInstance(mixed_decoded.beam_search_output[1], PackedBeamOutput)
        self.assertIsInstance(mixed_decoded.beam_search_output[2], BeamSearchOutput)
        self.assertEqual(mixed_decoded.beam_search_output[1], small_packed_pre_decode)
        self.assertIsNone(mixed_decoded.beam_search_output[1].texts)
        self.assertEqual(mixed_decoded.beam_search_output[2], small_legacy)

        # Pickle round-trip.
        self.assertEqual(
            pickle.loads(pickle.dumps(batch_tok)).beam_search_output[0],
            packed_carrier,
        )

        # Post-decode BatchStrOutput double-hop round-trip with texts populated.
        small_packed = PackedBeamOutput(
            tokens_bytes=toks[:4].tobytes(),
            scores_bytes=scores[:4].tobytes(),
            num_beams=4,
            seq_len=seq_len,
            finish_reason=fr,
            texts=["a", "b", "c", "d"],
        )
        batch_str = _batch_output(
            BatchStrOutput,
            rids=["r0", "r1", "r2"],
            output_strs=["", "", ""],
            output_ids_offsets=[0, 0, 0, 0],
            finished_reasons=[None, fr, None],
            completion_tokens=[0, 12, 0],
            reasoning_tokens=[0, 0, 0],
            spec_verify_ct=[0, 0, 0],
            spec_num_correct_drafts=[0, 0, 0],
            spec_correct_drafts_histogram=[[], [], []],
            request_stats=[None, None, None],
            input_token_logprobs_val=[[], [], []],
            input_token_logprobs_idx=[[], [], []],
            output_token_logprobs_val=[[], [], []],
            output_token_logprobs_idx=[[], [], []],
            input_top_logprobs_val=[[], [], []],
            input_top_logprobs_idx=[[], [], []],
            output_top_logprobs_val=[[], [], []],
            output_top_logprobs_idx=[[], [], []],
            input_token_ids_logprobs_val=[[], [], []],
            input_token_ids_logprobs_idx=[[], [], []],
            output_token_ids_logprobs_val=[[], [], []],
            output_token_ids_logprobs_idx=[[], [], []],
            output_token_entropy_val=[0.0, 0.0, 0.0],
            output_token_sampling_mask=[None, None, None],
            output_hidden_states=[None, None, None],
            routed_experts=[None, None, None],
            indexer_topk=[None, None, None],
            placeholder_tokens_idx=[None, None, None],
            placeholder_tokens_val=[None, None, None],
            weight_versions=[None, None, None],
            input_top_logprobs_val_flat=[None, None, None],
            input_top_logprobs_idx_flat=[None, None, None],
            input_top_logprobs_flat_null_prefix=[None, None, None],
            beam_search_output=[None, small_packed, None],
            token_steps=[[], [], []],
            prefill_weight_versions=[None, None, None],
        )
        str_hop2 = msgpack_decode(
            msgpack_encode(msgpack_decode(msgpack_encode(batch_str)))
        )
        self.assertEqual(str_hop2.beam_search_output[1], small_packed)

        # Multi-tokenizer router slicing preserves packed payload.
        single = _handle_output_by_index(batch_str, 1)
        self.assertEqual(single.beam_search_output, [small_packed])
        grouped = _handle_output_by_indices(batch_str, [0, 1])
        self.assertIsNone(grouped.beam_search_output[0])
        self.assertEqual(grouped.beam_search_output[1], small_packed)


if __name__ == "__main__":
    unittest.main()
