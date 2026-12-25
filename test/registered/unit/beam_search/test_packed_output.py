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


def _trim(output, finished_reason, no_stop_trim):
    stub = SimpleNamespace(
        is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
    )
    return DetokenizerManager.trim_matched_stop(
        stub, output, finished_reason, no_stop_trim
    )


def _header():
    return DetokenizeHeader(
        prompt_tail_ids=array("q"),
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        no_stop_trim=False,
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
            group.advance(joint_select(cum, logprobs, tokens, empty_stop, beam_width))
        else:
            group.advance_final(select_final_topk(cum, logprobs, tokens, beam_width))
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


class TestPackedBeamOutput(CustomTestCase):
    def test_finalize_packed_parity_and_unsorted_tiebreak(self):
        cases = [
            (1, 1, 1, 1.0),
            (8, 3, 3, 0.6),
            (16, 16, 4, 0.0),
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
                self.assertEqual(scores, [r.beam_score for r in expected])

        # Unsorted FinalSelect (> beam_width) with exact score tie between rows 1 and 4.
        group = BeamGroup(
            beam_width=4,
            num_return=3,
            max_new_tokens=1,
            length_penalty=0.7,
            device_history=True,
        )
        group.advance_final(
            FinalSelect(
                tokens=torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64),
                parent_idx=torch.zeros(5, dtype=torch.int64),
                cum_logprobs=torch.tensor(
                    [-3.0, -1.0, -2.0, -0.5, -1.0], dtype=torch.float32
                ),
            )
        )
        expected = group.finalize()[: group.num_return]
        packed = group.finalize_packed()
        toks = (
            np.frombuffer(packed.tokens_bytes, dtype=PACKED_TOKEN_DTYPE)
            .reshape(packed.num_beams, packed.seq_len)
            .tolist()
        )
        scores = np.frombuffer(packed.scores_bytes, dtype=PACKED_SCORE_DTYPE).tolist()
        self.assertEqual(toks, [[40], [20], [50]])
        self.assertEqual(scores, [r.beam_score for r in expected])

    def test_coordinator_lifecycle_device_vs_host_history(self):
        for device_history, expected_type in (
            (True, PackedBeamOutput),
            (False, list),
        ):
            coord = _make_coordinator()
            group = _run_group(
                beam_width=4,
                num_return=3,
                max_new_tokens=3,
                length_penalty=1.0,
                device_history=device_history,
                seed=11,
            )
            leader = _Leader(group)
            group.leader = leader
            coord._num_live_groups = 1
            coord._finish_group(group)

            self.assertIsInstance(group.final_results, expected_type)
            self.assertEqual(
                leader.finished_reason.to_json(), FINISH_LENGTH(length=3).to_json()
            )
            self.assertTrue(group.retired)

        # _abort_group and retire_group clear packed results so streaming emits None.
        for action in ("abort", "retire"):
            coord = _make_coordinator()
            group = _run_group(
                beam_width=4,
                num_return=2,
                max_new_tokens=2,
                length_penalty=1.0,
                device_history=True,
                seed=13,
            )
            group.final_results = group.finalize_packed()
            leader = _Leader(group)
            group.leader = leader
            coord._num_live_groups = 1
            if action == "abort":
                coord._abort_group(group)
            else:
                coord.retire_group(leader)
            self.assertIsNone(group.final_results)
            self.assertIsNone(pack_beam_search_output(leader))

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
                    packed_group.final_results = packed_group.finalize_packed()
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

                    got = build_beam_search_out(
                        try_build_beam_search_out_dict(recv_packed, 0, base_meta)
                    )
                    ref = build_beam_search_out(
                        try_build_beam_search_out_dict(recv_legacy, 0, base_meta)
                    )
                    self.assertEqual(got, ref)

                    # Each beam dict must own an isolated finish_reason copy.
                    beams = got["meta_info"]["beam_results"]
                    fr_ids = [id(b["meta_info"]["finish_reason"]) for b in beams]
                    self.assertEqual(len(set(fr_ids)), len(beams))
                    self.assertNotIn(id(packed_out.finish_reason), fr_ids)

    def test_msgpack_and_pickle_roundtrip(self):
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
        self.assertEqual(
            msgpack_decode(packed_wire).beam_search_output[0], packed_carrier
        )
        self.assertEqual(
            pickle.loads(pickle.dumps(batch_tok)).beam_search_output[0],
            packed_carrier,
        )

        # Mixed tagged-union batch: None + PackedBeamOutput + BeamSearchOutput.
        small_packed = PackedBeamOutput(
            tokens_bytes=toks[:4].tobytes(),
            scores_bytes=scores[:4].tobytes(),
            num_beams=4,
            seq_len=seq_len,
            finish_reason=fr,
        )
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
        mixed_tok = _batch_output(
            BatchTokenIDOutput,
            rids=["r0", "r1", "r2"],
            finished_reasons=[None, fr, fr],
            beam_search_output=[None, small_packed, small_legacy],
        )
        mixed_decoded = msgpack_decode(msgpack_encode(mixed_tok))
        self.assertEqual(
            mixed_decoded.beam_search_output, [None, small_packed, small_legacy]
        )

        # Post-decode BatchStrOutput round-trip with texts populated.
        decoded_packed = PackedBeamOutput(
            tokens_bytes=toks[:4].tobytes(),
            scores_bytes=scores[:4].tobytes(),
            num_beams=4,
            seq_len=seq_len,
            finish_reason=fr,
            texts=["a", "b", "c", "d"],
        )
        batch_str = _batch_output(
            BatchStrOutput,
            rids=["r0", "r1"],
            output_strs=["", ""],
            finished_reasons=[None, fr],
            beam_search_output=[None, decoded_packed],
        )
        self.assertEqual(
            msgpack_decode(msgpack_encode(batch_str)).beam_search_output,
            [None, decoded_packed],
        )


if __name__ == "__main__":
    unittest.main()
