"""Unit tests for the streaming-session in-place token-array share protocol
(`Session.create_req` / `finish_req` / `abort_req`):

- token arrays are extended in place and shared across turns (no per-turn copy);
- committed_* lengths recorded at finish_req trim away tokens appended by a
  turn that aborted before finishing (mid-turn and first-turn aborts);
- max_new_tokens overshoot falls back to a fill_ids rebuild instead of
  carrying an inconsistent array;
- which turns of a streaming session share its history (`SessionParams.share_history`);
- what a fork of a streaming session reads (a negative `SessionParams.offset`).

And for non-streaming sessions, that a close (explicit or by the timeout
reaper) does not free media a request still reads: one unfinished, or one a
launched step still carries.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule, mm_utils
from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    OpenSessionReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import (
    _active_mm_items,
    _embed_mm_inputs_with_split,
    embed_mm_inputs,
    strip_mm_features_for_pp_relay,
)
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    SESSION_MM_ACCOUNTED_BYTES_KEY,
    SESSION_MM_RELEASED_KEY,
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
    filter_identity_metadata,
    stamp_mm_item_accounting,
)
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.model_executor.forward_batch_info import _build_forward_token_modalities
from sglang.srt.multimodal.cache.identity import resolve_multimodal_item_identity
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport.cuda_ipc import (
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.transport.cuda_vmm import (
    CudaVmmPackedTensorTransportProxy,
    _CudaVmmPackedTensorLayout,
    _CudaVmmPackedTransportOwner,
)
from sglang.srt.multimodal.transport.receive_budget import ReceiveFeatureBudget
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session import session_controller
from sglang.srt.session.session_controller import (
    Session,
    SessionController,
    _mm_items_retained_bytes,
)
from sglang.test.test_utils import CustomTestCase

VOCAB = 1 << 20


def _recv(
    rid, input_ids, max_new_tokens=8, parent=None, share_history=None, offset=None
):
    return SimpleNamespace(
        rid=rid,
        input_ids=array("q", input_ids),
        mm_inputs=None,
        session_params=SimpleNamespace(
            id="s",
            rid=parent,
            offset=offset,
            replace=False,
            drop_previous_output=False,
            share_history=share_history,
        ),
        sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
        lora_id=None,
        custom_logit_processor=None,
        stream=False,
        return_logprob=False,
        top_logprobs_num=0,
        token_ids_logprob=None,
        return_sampling_mask=False,
        sampling_logprobs_mode="selected",
        require_reasoning=False,
        initial_reasoning_state=None,
        return_hidden_states=False,
        return_routed_experts=False,
        routed_experts_start_len=0,
        bootstrap_host=None,
        bootstrap_port=None,
        bootstrap_room=None,
        routed_dp_rank=None,
        disagg_prefill_dp_rank=None,
        priority=None,
        routing_key=None,
        extra_key=None,
        cache_salt=None,
        http_worker_ipc=None,
        time_stats=None,
        filler_seed=None,
    )


class TestSessionTokenShare(CustomTestCase):
    def setUp(self):
        self.session = Session(capacity_of_str_len=0, session_id="s", streaming=True)

    def _create(self, rid, input_ids, max_new_tokens=8):
        return self.session.create_req(
            _recv(rid, input_ids, max_new_tokens=max_new_tokens),
            tokenizer=None,
            vocab_size=VOCAB,
        )

    def _decode_and_finish(self, req, output, baked=None):
        """Simulate decode then a successful finish.

        `baked` output tokens are folded into the fill array before the rest
        arrive (mix_with_running refreshes mid-decode, so the bake is often
        partial).
        """
        if baked is None:
            baked = len(output)
        req.output_ids.extend(output[:baked])
        req.refresh_fill_ids()
        req.output_ids.extend(output[baked:])
        self.session.finish_req(req)

    def test_offset_branch_keeps_only_whole_media_before_the_cut(self):
        session = Session(capacity_of_str_len=0, session_id="s", streaming=False)
        parent = session.create_req(
            _recv("a", [1, 2, 3, 4, 5]), tokenizer=None, vocab_size=VOCAB
        )
        parent.finished_reason = object()
        image = MultimodalInputs(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, offsets=[(1, 2)])]
        )
        # Dropped by a cut before it, so later text at its position is not media.
        late = MultimodalInputs(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, offsets=[(3, 4)])]
        )
        encoder = MultimodalInputs(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE)], num_image_tokens=2
        )
        # (media, offset, rejected, media the branch inherits)
        for i, (media, offset, rejected, inherited) in enumerate(
            (
                (image, -5, False, None),
                (image, -3, True, None),
                (image, -2, False, image),
                (late, -3, False, None),
                (encoder, -4, True, None),
                (encoder, -3, False, encoder),
            )
        ):
            with (
                self.subTest(offset=offset, encoder=media is encoder),
                get_parallel().override(tp_rank=0),
            ):
                parent.multimodal_inputs = media
                request = _recv(f"b{i}", [9], parent="a")
                request.session_params.offset = offset
                child = session.create_req(request, tokenizer=None, vocab_size=VOCAB)
                self.assertEqual(isinstance(child.to_finish, FINISH_ABORT), rejected)
                if not rejected:
                    self.assertIs(child.multimodal_inputs, inherited)
                self.assertIs(parent.multimodal_inputs, media)

    def test_full_media_namespace_survives_text_only_turns(self):
        first = self._create("first", [1, 2, 3])
        first.extend_image_inputs(
            MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(modality=Modality.IMAGE, identity=b"A" * 32)
                ]
            )
        )
        first_salt = first.cache_salt
        self._decode_and_finish(first, [4])
        second = self._create("second", [5])
        self.assertEqual(second.cache_salt, first_salt)
        second.extend_image_inputs(
            MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(modality=Modality.IMAGE, identity=b"B" * 32)
                ]
            )
        )
        self.assertNotEqual(second.cache_salt, first_salt)
        self.assertEqual(first.cache_salt, first_salt)
        self._decode_and_finish(second, [6])
        third = self._create("third", [7])
        self.assertEqual(third.cache_salt, second.cache_salt)

    def test_causal_media_history_survives_append_and_abort(self):
        image = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(1, 2)])
        image.set_identity(b"A" * 32)
        first = self._create("first", [1] + image.padding_sequence(2) + [4])
        first.media_prefix_enabled = True
        first.extend_image_inputs(
            MultimodalInputs(mm_items=[image], causal_media_prefix=True)
        )
        original_salt = first.cache_salt
        self.assertTrue(original_salt.startswith("sglang-mm-v1:"))
        self.assertFalse(first.media_prefix_identity.boundaries)
        self._decode_and_finish(first, [5])

        extra = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(5, 5)])
        extra.set_identity(b"B" * 32)
        second = self._create("second", extra.padding_sequence(1) + [7])
        second.extend_image_inputs(
            MultimodalInputs(mm_items=[extra], causal_media_prefix=True)
        )
        self.assertTrue(second.cache_salt.startswith("sglang-mm-v1:"))
        self.assertNotEqual(second.cache_salt, original_salt)
        self.assertFalse(second.media_prefix_identity.boundaries)
        self.assertEqual(first.cache_salt, original_salt)
        self.session.abort_req()
        third = self._create("third", [8])
        self.assertEqual(third.cache_salt, original_salt)
        self.assertFalse(third.media_prefix_identity.boundaries)
        self.assertEqual(len(third.multimodal_inputs.mm_items), 1)

    def test_forward_modalities_cover_the_session_context(self):
        """Regression: per-token modalities were a stored list each turn had to
        splice; it missed the reply tokens and text-only turns, so the forward
        read labels at the wrong positions or ran out of them."""
        I = Modality.IMAGE.value

        def image_inputs(offset):
            item = MultimodalDataItem(
                modality=Modality.IMAGE, offsets=[(offset, offset + 1)]
            )
            item.set_identity(bytes([offset]) * 32)
            return MultimodalInputs(mm_items=[item])

        def labels(*spans):
            # spans: (req, prefix_len, extend_len) rows of one forward batch.
            out = _build_forward_token_modalities(
                [req.multimodal_inputs for req, _, _ in spans],
                [prefix for _, prefix, _ in spans],
                [extend for _, _, extend in spans],
                sum(extend for _, _, extend in spans),
                torch.device("cpu"),
            )
            return None if out is None else out.tolist()

        for label, first_image, history in (
            ("image history", True, [0, I, I, 0]),
            ("text-only history", False, [0] * 4),
        ):
            with self.subTest(label):
                self.setUp()
                first = self._create("first", [1, 2, 2, 3])
                if first_image:
                    first.extend_image_inputs(image_inputs(1))
                self._decode_and_finish(first, [4, 5])

                # The context is 4 prompt and 2 reply tokens; the image follows.
                second = self._create("second", [6, 7, 7])
                second.extend_image_inputs(image_inputs(7))
                self.assertEqual(labels((second, 0, 9)), history + [0, 0] + [0, I, I])
                # A chunk starting inside the image, batched after another row.
                self.assertEqual(labels((first, 0, 1), (second, 8, 1)), [0, I])
                self.session.abort_req()

                # A text-only turn after the aborted image turn.
                third = self._create("third", [8])
                expected = history + [0, 0, 0] if first_image else None
                self.assertEqual(labels((third, 0, 7)), expected)
                self.assertIsNone(labels((third, 6, 1)))

    def test_normal_multi_turn_share_and_carry(self):
        in1, out1 = list(range(100, 110)), [1, 2, 3]
        r1 = self._create("r1", in1)
        self.assertEqual(list(r1.origin_input_ids), in1)
        self._decode_and_finish(r1, out1, baked=2)  # partial bake
        self.assertEqual(self.session.committed_origin_len, len(in1))
        self.assertEqual(self.session.committed_fill_len, len(in1) + 2)

        in2, out2 = [7, 8], [4, 5]
        r2 = self._create("r2", in2)
        # In-place share: same objects, extended to the new prompt.
        self.assertIs(r2.origin_input_ids, r1.origin_input_ids)
        self.assertEqual(list(r2.origin_input_ids), in1 + out1 + in2)
        # Carry: the fill array handed over and equal to the new origin.
        self.assertIs(r2.full_untruncated_fill_ids, r1.full_untruncated_fill_ids)
        self.assertEqual(list(r2.full_untruncated_fill_ids), list(r2.origin_input_ids))
        self._decode_and_finish(r2, out2)

        r3 = self._create("r3", [9])
        self.assertEqual(list(r3.origin_input_ids), in1 + out1 + in2 + out2 + [9])
        self.assertEqual(list(r3.full_untruncated_fill_ids), list(r3.origin_input_ids))

    def test_multimodal_counts_follow_committed_history(self):
        """An aborted turn's count edits must not leak into the next turn."""
        r1 = self._create("r1", [1])
        r1.mm_image_tokens, r1.mm_audio_tokens, r1.mm_video_tokens = (2, 3, 4)
        r1.mm_token_counts_ready = True
        self._decode_and_finish(r1, [])

        r2 = self._create("r2", [2])
        self.assertEqual(r2.get_mm_token_counts(), (2, 3, 4))
        r2.mm_image_tokens = 5
        self.session.abort_req()

        r3 = self._create("r3", [3])
        self.assertEqual(r3.get_mm_token_counts(), (2, 3, 4))

    def test_mid_turn_abort_then_continue(self):
        in1, out1 = list(range(200, 210)), [1, 2, 3]
        r1 = self._create("r1", in1)
        self._decode_and_finish(r1, out1)

        # Turn 2 extends the shared arrays, decodes a bit, then aborts:
        # finish_req never runs, turns still points at r1.
        r2 = self._create("r2", [50, 51])
        self.assertEqual(list(r2.origin_input_ids), in1 + out1 + [50, 51])
        r2.output_ids.extend([6, 7])
        r2.refresh_fill_ids()
        self.session.abort_req()
        self.assertEqual(self.session.committed_origin_len, len(in1))

        # Turn 3 must see exactly r1's history — no [50, 51], no doubled out1.
        r3 = self._create("r3", [60])
        self.assertEqual(list(r3.origin_input_ids), in1 + out1 + [60])
        self.assertEqual(list(r3.full_untruncated_fill_ids), list(r3.origin_input_ids))

        # Two aborted attempts in a row heal idempotently.
        self.session.abort_req()
        r4 = self._create("r4", [70])
        self.assertEqual(list(r4.origin_input_ids), in1 + out1 + [70])
        self.assertEqual(list(r4.full_untruncated_fill_ids), list(r4.origin_input_ids))

    def test_first_turn_abort(self):
        self._create("r1", [1, 2, 3])
        self.assertTrue(self.session._inflight)
        self.session.abort_req()
        self.assertFalse(self.session._inflight)
        # No finish_req ran: nothing committed, next turn starts from scratch.
        self.assertIsNone(self.session.committed_origin_len)
        r2 = self._create("r2", [4, 5])
        self.assertEqual(list(r2.origin_input_ids), [4, 5])
        self._decode_and_finish(r2, [9])
        r3 = self._create("r3", [6])
        self.assertEqual(list(r3.origin_input_ids), [4, 5, 9, 6])

    def test_max_new_tokens_overshoot_falls_back(self):
        in1 = list(range(300, 310))
        r1 = self._create("r1", in1, max_new_tokens=4)
        # Spec-decode overshoot: 6 tokens decoded and baked into the fill
        # array, then output trimmed to finished_len (like _trim_overshoot)
        # before finish.
        r1.output_ids.extend([1, 2, 3, 4, 5, 6])
        r1.refresh_fill_ids()
        del r1.output_ids[4:]
        self.session.finish_req(r1)
        self.assertEqual(
            self.session.committed_fill_len, len(in1) + 6
        )  # fill kept the overshoot

        # Next turn: out_tail is output[:max_new]; the carried fill has more
        # baked than out_tail, so the carry is dropped and the fill rebuilds.
        r2 = self._create("r2", [50])
        self.assertEqual(list(r2.origin_input_ids), in1 + [1, 2, 3, 4] + [50])
        self.assertEqual(len(r2.full_untruncated_fill_ids), 0)  # carry skipped
        r2.refresh_fill_ids()
        self.assertEqual(list(r2.full_untruncated_fill_ids), list(r2.origin_input_ids))


class TestSessionTeardown(CustomTestCase):
    """A non-streaming session's turns share their parents' media items; the
    session frees them all at close."""

    def setUp(self):
        self.controller = SessionController(MagicMock())
        self.controller.open(
            SimpleNamespace(
                session_id="s", capacity_of_str_len=0, streaming=False, timeout=None
            )
        )
        self.session = self.controller.get("s")
        self.now = 0.0

    def _create(self, rid, parent=None, image=None):
        req = self.session.create_req(
            _recv(rid, [1, 2], parent=parent),
            tokenizer=None,
            vocab_size=VOCAB,
        )
        if image is not None:
            req.extend_image_inputs(
                MultimodalInputs(
                    mm_items=[
                        MultimodalDataItem(
                            modality=Modality.IMAGE,
                            identity=image * 32,
                            feature=torch.ones(1),
                        )
                    ]
                )
            )
        return req

    @staticmethod
    def _finish(req):
        req.finish_outside_step(FINISH_LENGTH(length=1))

    def _reap(self):
        self.now += 2.0
        self.controller.maybe_reap(self.now)

    def _close(self):
        self.controller.close(CloseSessionReqInput(session_id="s"))

    def test_close_waits_for_unfinished_reader(self):
        """A close, explicit or by timeout, waits for an unfinished child that
        reads its parent's image, then frees the image."""
        for by_timeout in (False, True):
            with self.subTest(by_timeout=by_timeout):
                self.setUp()
                parent = self._create("parent", image=b"A")
                self._finish(parent)
                child = self._create("child", parent="parent")
                [item] = child.multimodal_inputs.mm_items
                if by_timeout:
                    self.session.timeout = 1.0
                    self.session.last_active_time -= 2.0
                    self._reap()
                else:
                    self._close()
                self.assertIn("s", self.controller)
                self.assertIsNotNone(item.feature)
                self._finish(child)
                self._reap()
                self.assertNotIn("s", self.controller)
                self.assertIsNone(item.feature)

    def test_close_waits_for_a_finished_reader_a_step_still_carries(self):
        """A turn finished while a launched step still reads its media keeps
        the session until that step is processed."""
        parent = self._create("parent", image=b"A")
        [item] = parent.multimodal_inputs.mm_items
        parent.inflight_steps = 1
        self._finish(parent)
        self._close()
        self.assertIn("s", self.controller)
        self.assertIsNotNone(item.feature)
        parent.inflight_steps = 0
        self._reap()
        self.assertNotIn("s", self.controller)
        self.assertIsNone(item.feature)


class TestSessionShareHistory(CustomTestCase):
    def _turns(self, session, share_history, count):
        reqs = []
        for k in range(count):
            req = session.create_req(
                _recv(f"r{k}", [10 + k], share_history=share_history),
                tokenizer=None,
                vocab_size=VOCAB,
            )
            reqs.append(req)
            if req.to_finish is None:
                req.output_ids.append(1)
                session.finish_req(req)
        return reqs

    def test_every_turn_shares_only_when_asked(self):
        for share_history in (None, False, True):
            session = Session(
                capacity_of_str_len=0,
                session_id="s",
                streaming=True,
                share_history_supported=True,
            )
            reqs = self._turns(session, share_history=share_history, count=3)
            self.assertEqual(
                [r.shares_history for r in reqs], [bool(share_history)] * 3
            )

    def test_rejected_where_it_cannot_work(self):
        for streaming, supported in [(False, True), (True, False)]:
            session = Session(
                capacity_of_str_len=0,
                session_id="s",
                streaming=streaming,
                share_history_supported=supported,
            )
            # An abort logs on rank 0 only.
            with get_parallel().override(tp_rank=0):
                (req,) = self._turns(session, share_history=True, count=1)
            self.assertIsNotNone(req.to_finish, (streaming, supported))
            self.assertFalse(req.shares_history)


class TestSessionFork(CustomTestCase):
    def setUp(self):
        self.session = Session(capacity_of_str_len=0, session_id="s", streaming=True)

    def _turn(self, rid, input_ids, output, finish=True):
        req = self.session.create_req(
            _recv(rid, input_ids), tokenizer=None, vocab_size=VOCAB
        )
        req.output_ids.extend(output)
        if finish:
            self.session.finish_req(req)
        return req

    def _fork(self, input_ids, at=None, offset=-1):
        recv = _recv("fork", input_ids, parent=at, offset=offset)
        fork = self.session.create_req(recv, tokenizer=None, vocab_size=VOCAB)
        self.assertIsNone(fork.session)
        return fork

    def test_fork_continues_from_any_finished_turn(self):
        # Drop the turn's last two output tokens (3, 4).
        self._turn("r1", [10, 11], [1, 2, 3, 4])
        self.session.last_active_time = 0.0
        fork = self._fork([99], offset=-2)
        self.assertEqual(list(fork.origin_input_ids), [10, 11, 1, 2, 99])
        self.assertGreater(self.session.last_active_time, 0.0)
        # The session goes on, and the fork's ids stay as they were.
        self._turn("r2", [12], [5, 6])
        r3 = self._turn("r3", [13], [7])
        self.assertEqual(list(r3.origin_input_ids), [10, 11, 1, 2, 3, 4, 12, 5, 6, 13])
        self.assertEqual(list(fork.origin_input_ids), [10, 11, 1, 2, 99])
        # Earlier turns, after the session moved on.
        self.assertEqual(
            list(self._fork([99], at="r1", offset=-2).origin_input_ids),
            [10, 11, 1, 2, 99],
        )
        self.assertEqual(
            list(self._fork([99], at="r2").origin_input_ids),
            [10, 11, 1, 2, 3, 4, 12, 5, 99],
        )

    def test_fork_in_a_session_whose_turns_carry_media(self):
        # Padding gives a media turn new ids, so its unpadded ids are a separate
        # array that does not line up with them.
        r1 = self._turn("r1", [10, 11, 12, 13, 14, 15], [1, 2, 3, 4], finish=False)
        r1.origin_input_ids_unpadded = array("q", [10, 11])
        self.session.finish_req(r1)
        r2 = self._turn("r2", [20], [5], finish=False)
        r2.origin_input_ids_unpadded = array("q", [20])
        self.session.finish_req(r2)
        fork = self._fork([99], at="r1", offset=-2)
        self.assertEqual(
            list(fork.origin_input_ids), [10, 11, 12, 13, 14, 15, 1, 2, 99]
        )
        self.assertEqual(list(fork.origin_input_ids_unpadded), [99])

    def test_fork_while_the_next_turn_is_running(self):
        self._turn("r1", [10, 11], [1, 2])
        # r2 has extended the shared arrays with r1's output and its own input.
        self._turn("r2", [12], [3], finish=False)
        fork = self._fork([99], at="r1")
        self.assertEqual(list(fork.origin_input_ids), [10, 11, 1, 99])
        self.assertTrue(self.session._inflight)

    def test_fork_owns_its_view_of_the_media_before_its_turn(self):
        def image(start, end):
            return MultimodalDataItem(
                modality=Modality.IMAGE, offsets=[(start, end)], feature=torch.ones(1)
            )

        r1 = self._turn("r1", list(range(10, 20)), [1, 2])
        before, after = image(2, 5), image(14, 17)
        r1.multimodal_inputs = MultimodalInputs(
            mm_items=[before, after], image_offsets=[2, 14], image_pad_len=[4, 4]
        )
        self._turn("r2", [30], [3])

        fork = self._fork([99], at="r1")
        (kept,) = fork.multimodal_inputs.mm_items
        self.assertEqual(kept.offsets, [(2, 5)])
        self.assertEqual(fork.multimodal_inputs.image_offsets, [2])
        self.assertIs(kept.feature, before.feature)
        # The fork releases its media when it finishes; the session keeps its own.
        fork.multimodal_inputs.release_features()
        self.assertIsNotNone(before.feature)

        inside = MultimodalInputs(mm_items=[image(4, 6)])
        with self.assertRaises(ValueError):
            Session._fork_media(inside, end=5, fork_len=6)

    def test_fork_media_metadata_covers_the_fork_and_nothing_past_it(self):
        # The session's position table runs past the fork point (an image at 12
        # in a later turn) and stops short of the fork's own token at 11.
        positions = torch.tensor([0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 20, 21])
        self._turn("r1", list(range(10, 20)), [1, 2])
        session_mm = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE, offsets=[(2, 5)], feature=torch.ones(1)
                )
            ],
            mrope_positions=positions.expand(3, -1),
            mrope_position_delta=torch.tensor([[8]]),
        )
        self.session.turns["r1"].multimodal_inputs = session_mm
        fork = self._fork([99], offset=-1)
        mm = fork.multimodal_inputs
        self.assertEqual(len(fork.origin_input_ids), 12)
        self.assertEqual(
            mm.mrope_positions[0].tolist(), [0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9]
        )
        self.assertEqual(mm.mrope_position_delta.tolist(), [[-2]])

    def test_an_image_the_fork_brings_continues_the_context_positions(self):
        session_image = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE, offsets=[(2, 5)], feature=torch.ones(1)
                )
            ],
            mrope_positions=torch.tensor([0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9]).expand(
                3, -1
            ),
            mrope_position_delta=torch.tensor([[-2]]),
        )
        # The cut keeps 11 tokens; the fork adds a 2-token image and a text token.
        for label, session_mm, context in (
            ("session with an image", session_image, [0, 1, 2, 2, 2, 3, 4, 5, 6, 7, 8]),
            ("text-only session", None, list(range(11))),
        ):
            with self.subTest(label):
                self.setUp()
                self._turn("r1", list(range(10, 20)), [1, 2])
                self.session.turns["r1"].multimodal_inputs = session_mm
                recv = _recv("fork", [7, 7, 99], offset=-1)
                recv.mm_inputs = MagicMock()
                fork = self.session.create_req(recv, tokenizer=None, vocab_size=VOCAB)
                fork.extend_image_inputs(
                    MultimodalInputs(
                        mm_items=[
                            MultimodalDataItem(
                                modality=Modality.IMAGE,
                                offsets=[(11, 13)],
                                feature=torch.ones(1),
                            )
                        ],
                        mrope_positions=torch.tensor([0, 0, 1]).expand(3, -1),
                        mrope_position_delta=torch.tensor([[-1]]),
                    )
                )
                mm = fork.multimodal_inputs
                next_position = context[-1] + 1
                self.assertEqual(
                    mm.mrope_positions[0].tolist(),
                    context + [next_position, next_position, next_position + 1],
                )
                self.assertEqual(
                    mm.mrope_position_delta.tolist(), [[next_position + 2 - 14]]
                )

    def test_fork_offset_reaches_back_only_through_its_turn_output(self):
        self._turn("r1", [10], [1, 2])
        with get_parallel().override(tp_rank=0):
            self.assertIsNone(self._fork([99], at="r1", offset=-2).to_finish)
            self.assertIsNotNone(self._fork([99], at="r1", offset=-3).to_finish)


class TestStreamingSessionMmFeatureRelease(CustomTestCase):
    def _append_packed_turn(
        self,
        session: Session,
        rid: str,
        num_tokens: int,
        buf_bytes: int,
        *,
        with_copy_event: bool = False,
        has_causal: bool = True,
    ):
        req = session.create_req(
            _recv(rid, list(range(num_tokens))), tokenizer=None, vocab_size=VOCAB
        )
        start = len(req.origin_input_ids) - num_tokens
        packed = torch.arange(buf_bytes, dtype=torch.uint8)
        chunk = buf_bytes // 3
        events = []
        items = []
        for cam in range(3):
            feat = packed.narrow(0, cam * chunk, chunk)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(start + cam * 2, start + cam * 2 + 1)],
                feature=feat,
            )
            item.set_pad_value()
            if with_copy_event:
                evt = MagicMock()
                evt.query.return_value = False
                item.model_specific_data[CUDA_IPC_FEATURE_COPY_EVENT_KEY] = evt
                events.append(evt)
            items.append(item)
        mm = MultimodalInputs(mm_items=items, has_causal_image_positions=has_causal)
        req.extend_image_inputs(mm)
        req.output_ids.extend([99, 100])
        req.finished_reason = FINISH_LENGTH(length=2)
        session.finish_req(req)
        return req, items, events

    def test_bounds_retained_bytes_deduplicates_packed_views_and_preserves_identity(
        self,
    ):
        # 16 KiB cap with 10 KiB packed 3-camera turns keeps at most 1 turn live
        session = Session(
            capacity_of_str_len=0,
            session_id="s",
            streaming=True,
            max_retained_mm_feature_bytes=16_384,
        )
        all_items = []
        all_events = []
        saved_identities = []
        for step in range(5):
            req, items, events = self._append_packed_turn(
                session,
                f"r{step}",
                num_tokens=10,
                buf_bytes=10_240,
                with_copy_event=True,
            )
            self.assertEqual(req._session_mm_items, [])
            all_items.append(items)
            all_events.append(events)
            saved_identities.append(
                [(it.identity, it.hash, it.pad_value) for it in items]
            )
            committed = len(req.origin_input_ids) + len(req.output_ids)
            session.release_committed_mm_features(committed)
            retained = _mm_items_retained_bytes(req.multimodal_inputs.mm_items, 0)
            self.assertLessEqual(retained, 16_384)

        # turns 0..3 were evicted (all 3 sibling narrow views freed together), turn 4 kept
        for step in range(4):
            for item, (ident, h, pv), evt in zip(
                all_items[step], saved_identities[step], all_events[step]
            ):
                self.assertIsNone(item.feature)
                self.assertEqual(item.identity, ident)
                self.assertEqual(item.hash, h)
                self.assertEqual(item.pad_value, pv)
                self.assertEqual(item.cache_key, ident)
                evt.synchronize.assert_called_once()
        for item in all_items[4]:
            self.assertIsNotNone(item.feature)

        # namespace hashing still works after earlier features were released
        last_req = session.turns["r4"]
        last_req.bind_multimodal_cache_namespace()
        self.assertIsNotNone(last_req.cache_salt)

        # forking across released media aborts cleanly instead of crashing
        with get_parallel().override(tp_rank=0):
            fork = session.create_req(
                _recv("fork", [7], parent="r0", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
        self.assertIsInstance(fork.to_finish, FINISH_ABORT)
        self.assertIn("features were released", fork.to_finish.message)

    def test_non_streaming_and_non_causal_sessions_retain_mm_features(self):
        non_streaming = Session(
            capacity_of_str_len=0,
            session_id="ns",
            streaming=False,
            max_retained_mm_feature_bytes=0,
        )
        req, items, _ = self._append_packed_turn(
            non_streaming, "r0", num_tokens=10, buf_bytes=4096
        )
        self.assertEqual(non_streaming.release_committed_mm_features(100), 0)
        self.assertTrue(all(it.feature is not None for it in items))

        non_causal = Session(
            capacity_of_str_len=0,
            session_id="nc",
            streaming=True,
            max_retained_mm_feature_bytes=0,
        )
        req2, items2, _ = self._append_packed_turn(
            non_causal, "r0", num_tokens=10, buf_bytes=4096, has_causal=False
        )
        self.assertEqual(non_causal.release_committed_mm_features(100), 0)
        self.assertTrue(all(it.feature is not None for it in items2))

    def test_committed_proxy_under_budget_avoids_reconstruction_and_over_budget_drops_cleanly(
        self,
    ):
        # under budget: unused deferred IPC proxy (cache hit) must NOT trigger
        # GPU reconstruction or stream sync during request retirement, while
        # owned host copies stay retained and forkable and pool leases offload
        # cleanly via offload_embedding_pool_views
        session = Session(
            capacity_of_str_len=0,
            session_id="s",
            streaming=True,
            max_retained_mm_feature_bytes=1024 * 1024,
        )
        req = session.create_req(
            _recv("r0", list(range(12))), tokenizer=None, vocab_size=VOCAB
        )
        proxy = MagicMock(spec=CudaIpcTensorTransportProxy)
        proxy.consumer_count = 1
        proxy.nbytes = 4096
        proxy.storage_accounting_key = ("ipc_proxy", id(proxy))
        proxy.reconstruct_on_target_device.side_effect = RuntimeError("CUDA OOM")
        proxy_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 2)],
            feature=proxy,
            hash=123,
            pad_value=456,
        )
        proxy_item.set_identity(b"\x01" * 32)
        owned_ipc_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(7, 8)],
            feature=torch.ones(4096, dtype=torch.uint8),
            hash=789,
            pad_value=999,
            model_specific_data={DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True},
        )
        owned_ipc_item.set_identity(b"\x03" * 32)
        req.extend_image_inputs(MultimodalInputs(mm_items=[proxy_item, owned_ipc_item]))
        req.output_ids.extend([99])
        req.finished_reason = FINISH_LENGTH(length=1)
        session.finish_req(req)

        released = session.release_committed_mm_features(12)
        self.assertEqual(released, 0)
        self.assertEqual(session._released_mm_before_pos, 0)
        proxy.reconstruct_on_target_device.assert_not_called()
        self.assertIsNotNone(owned_ipc_item.feature)

        # single-image session with owned host copy after deferred IPC stays forkable
        owned_session = Session(
            capacity_of_str_len=0,
            session_id="s-owned",
            streaming=True,
            max_retained_mm_feature_bytes=1024 * 1024,
        )
        req_owned = owned_session.create_req(
            _recv("r0", list(range(12))), tokenizer=None, vocab_size=VOCAB
        )
        req_owned.extend_image_inputs(MultimodalInputs(mm_items=[owned_ipc_item]))
        req_owned.output_ids.extend([99])
        req_owned.finished_reason = FINISH_LENGTH(length=1)
        owned_session.finish_req(req_owned)
        self.assertEqual(owned_session.release_committed_mm_features(12), 0)
        with get_parallel().override(tp_rank=0):
            fork = owned_session.create_req(
                _recv("fork-ok", [7], parent="r0", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
        self.assertIsNone(fork.to_finish)

        # over budget: proxies and leases drop immediately without copying
        over_session = Session(
            capacity_of_str_len=0,
            session_id="s-over",
            streaming=True,
            max_retained_mm_feature_bytes=0,
        )
        req2 = over_session.create_req(
            _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        proxy2 = MagicMock(spec=CudaIpcTensorTransportProxy)
        proxy2.consumer_count = 1
        proxy2.nbytes = 4096
        proxy2.storage_accounting_key = ("ipc_proxy", id(proxy2))
        proxy_item2 = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 2)],
            feature=proxy2,
            hash=123,
            pad_value=456,
        )
        proxy_item2.set_identity(b"\x04" * 32)
        lease_item2 = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(4, 5)],
            feature=None,
            precomputed_embeddings=torch.ones(2, 4),
        )
        lease_item2.set_identity(b"\x05" * 32)
        lease_item2.set_embedding_pool_lease(object())
        req2.extend_image_inputs(MultimodalInputs(mm_items=[proxy_item2, lease_item2]))
        req2.output_ids.extend([99])
        req2.finished_reason = FINISH_LENGTH(length=1)
        over_session.finish_req(req2)

        self.assertEqual(over_session.release_committed_mm_features(10), 2)
        proxy2.release_without_reconstruction.assert_called_once_with(1)
        proxy2.reconstruct_on_target_device.assert_not_called()
        self.assertIsNone(proxy_item2.feature)
        self.assertIsNone(lease_item2.get_embedding_pool_lease())
        self.assertIsNone(lease_item2.precomputed_embeddings)

    def test_tp_ranks_agree_when_one_rank_falls_back_from_embedding_pool(self):
        # Rank 0 receives a 4 KiB view into a 128 KiB EmbeddingPool (> 32 KiB
        # cap) while rank 1 falls back to a standalone 4 KiB tensor. Both must
        # charge 4 KiB, retain the item under the 32 KiB cap, and allow forks.
        pool_buffer = torch.zeros(128 * 1024, dtype=torch.uint8)
        pooled_view = pool_buffer[:4096].view(torch.float32).reshape(32, 32)
        pooled_view.fill_(1.0)
        self.assertEqual(pooled_view.untyped_storage().nbytes(), 128 * 1024)
        self.assertEqual(pooled_view.nbytes, 4096)
        unpooled_tensor = torch.ones((32, 32), dtype=torch.float32)

        forks = []
        for has_lease, emb in ((True, pooled_view), (False, unpooled_tensor)):
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(1, 4)],
                feature=None,
                precomputed_embeddings=emb,
            )
            if has_lease:
                item.set_embedding_pool_lease(object())
            mm = MultimodalInputs.from_processor_output(
                MultimodalProcessorOutput(input_ids=list(range(10)), mm_items=[item])
            )
            self.assertEqual(
                item.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY], 4096
            )
            session = Session(
                capacity_of_str_len=0,
                session_id=f"tp-{int(has_lease)}",
                streaming=True,
                max_retained_mm_feature_bytes=32 * 1024,
            )
            req = session.create_req(
                _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
            )
            req.extend_image_inputs(mm)
            req.output_ids.extend([99, 100])
            req.finished_reason = FINISH_LENGTH(length=2)
            session.finish_req(req)
            self.assertEqual(session.release_committed_mm_features(12), 0)
            self.assertEqual(session._released_mm_before_pos, 0)
            # Scheduler._release_mm_inputs offloads retained pool leases on finish
            req.multimodal_inputs.offload_embedding_pool_views()
            self.assertIsNone(item.get_embedding_pool_lease())
            self.assertEqual(
                item.precomputed_embeddings.untyped_storage().nbytes(), 4096
            )
            with get_parallel().override(tp_rank=0):
                forks.append(
                    session.create_req(
                        _recv("fork", [7], parent="r0", offset=-1),
                        tokenizer=None,
                        vocab_size=VOCAB,
                    )
                )
        self.assertIsNone(forks[0].to_finish)
        self.assertIsNone(forks[1].to_finish)

        # Over cap: two 20 KiB slices from the 128 KiB pool vs a 40 KiB
        # unpooled concat buffer must evict the same first slice on both ranks
        unpooled_concat = torch.ones(40_960, dtype=torch.uint8)
        for label, has_lease, slices in (
            (
                "pooled",
                True,
                (
                    pool_buffer[:20_480].view(torch.float32).reshape(160, 32),
                    pool_buffer[20_480:40_960].view(torch.float32).reshape(160, 32),
                ),
            ),
            (
                "unpooled",
                False,
                (
                    unpooled_concat[:20_480].view(torch.float32).reshape(160, 32),
                    unpooled_concat[20_480:40_960].view(torch.float32).reshape(160, 32),
                ),
            ),
        ):
            with self.subTest(label):
                items = []
                for idx, emb in enumerate(slices):
                    it = MultimodalDataItem(
                        modality=Modality.IMAGE,
                        offsets=[(idx * 4 + 1, idx * 4 + 3)],
                        feature=None,
                        precomputed_embeddings=emb,
                    )
                    if has_lease:
                        it.set_embedding_pool_lease(object())
                    items.append(it)
                mm = MultimodalInputs.from_processor_output(
                    MultimodalProcessorOutput(input_ids=list(range(12)), mm_items=items)
                )
                self.assertEqual(
                    [
                        it.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY]
                        for it in items
                    ],
                    [20_480, 20_480],
                )
                s = Session(
                    capacity_of_str_len=0,
                    session_id=f"tp-over-{label}",
                    streaming=True,
                    max_retained_mm_feature_bytes=32 * 1024,
                )
                req = s.create_req(
                    _recv("r0", list(range(12))), tokenizer=None, vocab_size=VOCAB
                )
                req.extend_image_inputs(mm)
                req.output_ids.extend([99])
                req.finished_reason = FINISH_LENGTH(length=1)
                s.finish_req(req)
                self.assertEqual(s.release_committed_mm_features(13), 1)
                self.assertEqual(s._released_mm_before_pos, 4)
                self.assertIsNone(items[0].precomputed_embeddings)
                self.assertIsNotNone(items[1].precomputed_embeddings)
                # Surviving slice is compacted off the shared 40 KiB / 128 KiB buffer
                self.assertEqual(
                    items[1].precomputed_embeddings.untyped_storage().nbytes(), 20_480
                )

    def test_mid_turn_abort_after_release_fails_cleanly_on_next_turn(self):
        session = Session(
            capacity_of_str_len=0,
            session_id="s",
            streaming=True,
            max_retained_mm_feature_bytes=1024,
        )
        req, _, _ = self._append_packed_turn(
            session, "r0", num_tokens=10, buf_bytes=4096
        )
        session.release_committed_mm_features(len(req.origin_input_ids) + 2)
        session.on_streaming_slot_released()
        with get_parallel().override(tp_rank=0):
            nxt = session.create_req(
                _recv("r1", [1, 2]), tokenizer=None, vocab_size=VOCAB
            )
        self.assertIsInstance(nxt.to_finish, FINISH_ABORT)
        self.assertIn("reusable KV prefix no longer covers", nxt.to_finish.message)

    def test_flush_cache_and_shrunk_reusable_prefix_reject_append_after_release(self):
        class _StubCache:
            def __init__(self, reusable: int):
                self.reusable = reusable

            def streaming_session_reusable_prefix_len(self, session_id: str) -> int:
                return self.reusable

            def release_radix_session(self, session_id: str) -> None:
                pass

            def release_session(self, session_id: str) -> None:
                pass

        cache = _StubCache(reusable=12)
        controller = SessionController(cache)
        controller.open(
            OpenSessionReqInput(session_id="s", capacity_of_str_len=0, streaming=True)
        )
        session = controller.get("s")
        session.max_retained_mm_feature_bytes = 1024
        req, _, _ = self._append_packed_turn(
            session, "r0", num_tokens=10, buf_bytes=4096
        )
        session.release_committed_mm_features(len(req.origin_input_ids) + 2)
        self.assertGreater(session._released_mm_before_pos, 0)

        # while the parked slot still covers released media, append succeeds
        with get_parallel().override(tp_rank=0):
            ok = session.create_req(
                _recv("r1", [1, 2]), tokenizer=None, vocab_size=VOCAB
            )
        self.assertIsNone(ok.to_finish)
        session.abort_req()

        # if the parked prefix disappears (e.g. /flush_cache resets slots), append rejects
        cache.reusable = 0
        with get_parallel().override(tp_rank=0):
            rejected = session.create_req(
                _recv("r2", [1, 2]), tokenizer=None, vocab_size=VOCAB
            )
        self.assertIsInstance(rejected.to_finish, FINISH_ABORT)
        self.assertIn("reusable KV prefix no longer covers", rejected.to_finish.message)

        # explicit on_cache_reset also rejects even without a slot-length query
        controller2 = SessionController(None)
        controller2.open(
            OpenSessionReqInput(session_id="s2", capacity_of_str_len=0, streaming=True)
        )
        s2 = controller2.get("s2")
        s2.max_retained_mm_feature_bytes = 1024
        req2, _, _ = self._append_packed_turn(s2, "r0", num_tokens=10, buf_bytes=4096)
        s2.release_committed_mm_features(len(req2.origin_input_ids) + 2)
        controller2.on_cache_reset()
        with get_parallel().override(tp_rank=0):
            rejected2 = s2.create_req(
                _recv("r1", [1, 2]), tokenizer=None, vocab_size=VOCAB
            )
        self.assertIsInstance(rejected2.to_finish, FINISH_ABORT)

    def test_pp_stages_agree_on_eviction_and_fork_admission(self):
        # PP stage 0 receives the full feature tensor and relays a feature-stripped
        # copy to PP stage 1; both stages must compute identical eviction state
        stage0_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 4)],
            feature=torch.ones(8192, dtype=torch.uint8),
            hash=98765,
        )
        stage0_item.set_pad_value()
        stage0_out = MultimodalProcessorOutput(
            input_ids=list(range(10)), mm_items=[stage0_item]
        )
        wire_req = TokenizedGenerateReqInput(
            rid="r0",
            input_text="",
            input_ids=list(range(10)),
            mm_inputs=stage0_out,
            sampling_params=SamplingParams(max_new_tokens=2),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            input_embeds=None,
            token_type_ids=None,
        )
        [stage1_wire_req] = strip_mm_features_for_pp_relay([wire_req])
        self.assertIsNone(stage1_wire_req.mm_inputs.mm_items[0].feature)

        stage0_mm = MultimodalInputs.from_processor_output(stage0_out)
        stage1_mm = MultimodalInputs.from_processor_output(stage1_wire_req.mm_inputs)
        self.assertIsNone(stage1_mm.mm_items[0].feature)

        sessions = []
        for sid, mm in (("s0", stage0_mm), ("s1", stage1_mm)):
            s = Session(
                capacity_of_str_len=0,
                session_id=sid,
                streaming=True,
                max_retained_mm_feature_bytes=4096,
            )
            req = s.create_req(
                _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
            )
            req.extend_image_inputs(mm)
            req.output_ids.extend([99, 100])
            req.finished_reason = FINISH_LENGTH(length=2)
            s.finish_req(req)
            released = s.release_committed_mm_features(12)
            self.assertEqual(released, 1)
            sessions.append(s)

        self.assertEqual(
            sessions[0]._released_mm_before_pos, sessions[1]._released_mm_before_pos
        )
        self.assertEqual(sessions[0]._released_mm_before_pos, 5)
        with get_parallel().override(tp_rank=0):
            fork0 = sessions[0].create_req(
                _recv("f0", [7], parent="r0", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
            fork1 = sessions[1].create_req(
                _recv("f1", [7], parent="r0", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
        self.assertIsInstance(fork0.to_finish, FINISH_ABORT)
        self.assertIsInstance(fork1.to_finish, FINISH_ABORT)

    def test_step3_vl_patch_pixel_values_counted_and_released_preserving_grid_metadata(
        self,
    ):
        session = Session(
            capacity_of_str_len=0,
            session_id="step3",
            streaming=True,
            max_retained_mm_feature_bytes=8192,
        )
        req = session.create_req(
            _recv("r0", list(range(12))), tokenizer=None, vocab_size=VOCAB
        )
        grid = torch.tensor([[1, 2, 2]], dtype=torch.int64)
        crops = torch.ones((16, 1024), dtype=torch.uint8)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(2, 5)],
            feature=torch.ones(1024, dtype=torch.uint8),
            model_specific_data={
                "patch_pixel_values": crops,
                "image_grid_thw": grid,
            },
        )
        item.set_pad_value()
        req.extend_image_inputs(MultimodalInputs(mm_items=[item]))
        req.output_ids.extend([99])
        req.finished_reason = FINISH_LENGTH(length=1)
        session.finish_req(req)

        # thumbnail is 1 KiB (< 8 KiB cap), but 16 KiB crops exceed cap -> evict both
        released = session.release_committed_mm_features(13)
        self.assertEqual(released, 1)
        self.assertIsNone(item.feature)
        self.assertNotIn("patch_pixel_values", item.model_specific_data)
        self.assertIn("image_grid_thw", item.model_specific_data)
        self.assertEqual(_mm_items_retained_bytes([item], 0), 0)

    def test_llava_image_offsets_and_unsupported_model_skip_eviction(self):
        # LLaVA / LLaVA-Vid populate image_offsets and read pixel_values[0].ndim
        llava_session = Session(
            capacity_of_str_len=0,
            session_id="llava",
            streaming=True,
            max_retained_mm_feature_bytes=0,
        )
        req = llava_session.create_req(
            _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        item = MultimodalDataItem(
            modality=Modality.IMAGE, offsets=[(2, 5)], feature=torch.ones(1024)
        )
        item.set_pad_value()
        req.extend_image_inputs(
            MultimodalInputs(mm_items=[item], image_offsets=[2], image_pad_len=[4])
        )
        req.output_ids.extend([99])
        req.finished_reason = FINISH_LENGTH(length=1)
        llava_session.finish_req(req)
        self.assertEqual(llava_session.release_committed_mm_features(11), 0)
        self.assertIsNotNone(item.feature)

        # explicit mm_eviction_supported=False (e.g. transformers backend) skips eviction
        unsupported = Session(
            capacity_of_str_len=0,
            session_id="tf",
            streaming=True,
            max_retained_mm_feature_bytes=0,
            mm_eviction_supported=False,
        )
        req2, items2, _ = self._append_packed_turn(
            unsupported, "r0", num_tokens=10, buf_bytes=4096
        )
        self.assertEqual(unsupported.release_committed_mm_features(100), 0)
        self.assertTrue(all(it.feature is not None for it in items2))

    def test_retract_keeps_session_mm_items_for_queued_abort_cleanup(self):
        session = Session(
            capacity_of_str_len=0,
            session_id="s",
            streaming=True,
            max_retained_mm_feature_bytes=1024 * 1024,
        )
        req = session.create_req(
            _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        proxy = MagicMock(spec=CudaIpcTensorTransportProxy)
        proxy.consumer_count = 1
        proxy.nbytes = 4096
        proxy.storage_accounting_key = ("ipc_proxy", id(proxy))
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 2)],
            feature=proxy,
            hash=111,
            pad_value=222,
        )
        item.set_identity(b"\x03" * 32)
        req.extend_image_inputs(MultimodalInputs(mm_items=[item]))

        # retract calls finish_req with finished_reason=None -> must keep _session_mm_items
        session.finish_req(req)
        self.assertEqual(req._session_mm_items, [item])
        req.release_mm_inputs_on_abort()
        proxy.release_without_reconstruction.assert_called_once_with(1)
        self.assertEqual(req._session_mm_items, [])

    def test_dp_vision_live_non_owner_feature_none_kept_while_released_item_dropped(
        self,
    ):
        # under TP=2 + DP vision, a live non-owner video clip has feature=None
        # without SESSION_MM_RELEASED_KEY; both ranks must keep live items and
        # drop only items explicitly marked released
        released_clip = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(1, 2), (4, 5)],
            feature=None,
            model_specific_data={SESSION_MM_RELEASED_KEY: True},
        )
        released_clip.set_identity(b"\x10" * 32)
        live_non_owner_clip = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(7, 8), (9, 10)],
            feature=None,
        )
        live_non_owner_clip.set_identity(b"\x15" * 32)
        new_clip = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(12, 13), (15, 16)],
            feature=torch.ones(4, 8),
        )
        new_clip.set_identity(b"\x20" * 32)

        mm = MultimodalInputs(
            mm_items=[released_clip, live_non_owner_clip, new_clip],
            released_mm_before_pos=6,
        )
        active = _active_mm_items(mm, extend_prefix_len=11)
        self.assertEqual(active, [live_non_owner_clip, new_clip])

        # fast path when nothing was evicted skips filtering completely
        non_evicted = MultimodalInputs(
            mm_items=[live_non_owner_clip, new_clip], released_mm_before_pos=0
        )
        self.assertEqual(
            _active_mm_items(non_evicted, extend_prefix_len=11),
            [live_non_owner_clip, new_clip],
        )

        # TP rank 0 (owner) and TP rank 1 (non-owner with feature=None after DP
        # pinning) both stamp pre-pinning accounting and agree on eviction
        rank_sessions = []
        for rank in (0, 1):
            raw_item = MultimodalDataItem(
                modality=Modality.VIDEO,
                offsets=[(1, 4)],
                feature=torch.ones(8192, dtype=torch.uint8),
                hash=54321,
            )
            raw_item.set_pad_value()
            mm_rank = MultimodalInputs.from_processor_output(
                MultimodalProcessorOutput(
                    input_ids=list(range(10)), mm_items=[raw_item]
                )
            )
            if rank == 1:
                # simulate non-owner DP vision rank releasing its local feature
                mm_rank.mm_items[0].feature = None
            s = Session(
                capacity_of_str_len=0,
                session_id=f"dp-{rank}",
                streaming=True,
                max_retained_mm_feature_bytes=4096,
            )
            req = s.create_req(
                _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
            )
            req.extend_image_inputs(mm_rank)
            req.output_ids.extend([99])
            req.finished_reason = FINISH_LENGTH(length=1)
            s.finish_req(req)
            self.assertEqual(s.release_committed_mm_features(11), 1)
            rank_sessions.append(s)
        self.assertEqual(
            rank_sessions[0]._released_mm_before_pos,
            rank_sessions[1]._released_mm_before_pos,
        )

    def test_embed_mm_inputs_drops_released_items_before_precomputed_embedding_path(
        self,
    ):
        # turn 0's precomputed embedding was released; turn 1 brings a new
        # encoder-provided precomputed embedding with no raw pixels
        released_img = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 2)],
            feature=None,
            precomputed_embeddings=None,
            model_specific_data={SESSION_MM_RELEASED_KEY: True},
        )
        released_img.set_identity(b"\x30" * 32)
        expected = torch.arange(2 * 8, dtype=torch.float32).reshape(2, 8)
        new_img = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(12, 13)],
            feature=None,
            precomputed_embeddings=expected,
        )
        new_img.set_identity(b"\x40" * 32)

        mm = MultimodalInputs(
            mm_items=[released_img, new_img],
            im_token_id=9,
            released_mm_before_pos=3,
        )
        # chunk covers positions [10, 16); positions 12, 13 hold new_img's pad values
        input_ids = torch.tensor(
            [1, 2, *new_img.padding_sequence(2), 3, 4], dtype=torch.long
        )
        emb_layer = torch.nn.Embedding(16, 8)

        def fail_vit(_items):
            raise AssertionError("raw ViT path must not run for precomputed items")

        out, _ = embed_mm_inputs(
            mm_inputs_list=[mm],
            extend_prefix_lens=[10],
            extend_seq_lens=[6],
            input_ids=input_ids.clone(),
            input_embedding=emb_layer,
            data_embedding_func_mapping={Modality.IMAGE: fail_vit},
        )
        torch.testing.assert_close(out[2:4], expected)

        # adaptive encoder split path must also classify this request as precomputed
        fake_fb = SimpleNamespace(
            extend_seq_lens_cpu=[6],
            mm_inputs=[mm],
        )
        out_split, _ = _embed_mm_inputs_with_split(
            mm_inputs_list=[mm],
            extend_prefix_lens=[10],
            extend_seq_lens=[6],
            input_ids=input_ids.clone(),
            forward_batch=fake_fb,
            input_embedding=emb_layer,
            data_embedding_func_mapping={Modality.IMAGE: fail_vit},
        )
        torch.testing.assert_close(out_split[2:4], expected)

    def test_embed_mm_inputs_skips_released_pre_prefix_video_items(self):
        # multi-span video item from turn 0 was released before extend_prefix_len=10
        released_video = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(2, 3), (5, 6)],
            feature=None,
            model_specific_data={SESSION_MM_RELEASED_KEY: True},
        )
        released_video.set_identity(b"\x10" * 32)
        live_video = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(12, 13), (15, 16)],
            feature=torch.ones(4, 8),
        )
        live_video.set_identity(b"\x20" * 32)

        encoded_items = []
        expected = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)

        def fake_embed(items):
            encoded_items.extend(items)
            return expected

        mm = MultimodalInputs(
            mm_items=[released_video, live_video],
            video_token_id=7,
            released_mm_before_pos=7,
        )
        pad2 = live_video.padding_sequence(2)
        input_ids = torch.tensor([1, 2, *pad2, 3, *pad2, 4, 5, 6], dtype=torch.long)
        emb_layer = torch.nn.Embedding(16, 8)
        with patch.object(
            mm_schedule, "embedding_cache", MultiModalStaticCache(max_size=0)
        ):
            out, _ = embed_mm_inputs(
                mm_inputs_list=[mm],
                extend_prefix_lens=[10],
                extend_seq_lens=[10],
                input_ids=input_ids,
                input_embedding=emb_layer,
                data_embedding_func_mapping={Modality.VIDEO: fake_embed},
            )
        self.assertEqual(encoded_items, [live_video])
        torch.testing.assert_close(out[2:4], expected[:2])
        torch.testing.assert_close(out[5:7], expected[2:])

    def test_pp_appended_turn_relays_turn_local_offsets_for_stage1(self):
        # Stage 0 ingests and shifts offsets for an appended image turn BEFORE
        # relaying recv_reqs to Stage 1; Stage 1 must receive turn-local offsets
        # so it shifts once and agrees on eviction and fork admission.
        stages = [
            Session(
                capacity_of_str_len=0,
                session_id=f"pp-{rank}",
                streaming=True,
                max_retained_mm_feature_bytes=4096,
            )
            for rank in (0, 1)
        ]
        # Turn 0: 100 text tokens + 2 output tokens -> prefix_len = 102
        for session in stages:
            req0 = session.create_req(
                _recv("r0", list(range(100))), tokenizer=None, vocab_size=VOCAB
            )
            req0.output_ids.extend([200, 201])
            req0.finished_reason = FINISH_LENGTH(length=2)
            session.finish_req(req0)

        # Turn 1 arrives on Stage 0 with an 8 KiB image at turn-local offsets [(1, 4)]
        stage0_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 4)],
            feature=torch.ones(8192, dtype=torch.uint8),
            hash=77777,
        )
        stage0_item.set_pad_value()
        wire_req = TokenizedGenerateReqInput(
            rid="r1",
            input_text="",
            input_ids=list(range(10)),
            mm_inputs=MultimodalProcessorOutput(
                input_ids=list(range(10)), mm_items=[stage0_item]
            ),
            sampling_params=SamplingParams(max_new_tokens=2),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            input_embeds=None,
            token_type_ids=None,
        )

        # Stage 0 ingest: create_req -> from_processor_output -> adjust_mm_offsets
        req1_stage0 = stages[0].create_req(
            _recv("r1", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        prefix_len = len(req1_stage0.origin_input_ids) - len(wire_req.input_ids)
        self.assertEqual(prefix_len, 102)
        mm_stage0 = MultimodalInputs.from_processor_output(wire_req.mm_inputs)
        SessionController.adjust_mm_offsets(
            prefix_len, mm_stage0, req1_stage0.origin_input_ids
        )
        req1_stage0.extend_image_inputs(mm_stage0)
        self.assertEqual(mm_stage0.mm_items[0].offsets, [(103, 106)])

        # PP relay runs AFTER Stage 0 ingest and must see turn-local offsets
        [stage1_wire_req] = strip_mm_features_for_pp_relay([wire_req])
        self.assertIsNone(stage1_wire_req.mm_inputs.mm_items[0].feature)
        self.assertEqual(stage1_wire_req.mm_inputs.mm_items[0].offsets, [(1, 4)])

        # Stage 1 ingest shifts turn-local offsets once to match Stage 0
        req1_stage1 = stages[1].create_req(
            _recv("r1", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        mm_stage1 = MultimodalInputs.from_processor_output(stage1_wire_req.mm_inputs)
        SessionController.adjust_mm_offsets(
            prefix_len, mm_stage1, req1_stage1.origin_input_ids
        )
        req1_stage1.extend_image_inputs(mm_stage1)
        self.assertEqual(mm_stage1.mm_items[0].offsets, [(103, 106)])

        committed = len(req1_stage0.origin_input_ids) + 2
        for session, req in ((stages[0], req1_stage0), (stages[1], req1_stage1)):
            req.output_ids.extend([300, 301])
            req.finished_reason = FINISH_LENGTH(length=2)
            session.finish_req(req)
            self.assertEqual(session.release_committed_mm_features(committed), 1)
        self.assertEqual(
            stages[0]._released_mm_before_pos, stages[1]._released_mm_before_pos
        )
        self.assertEqual(stages[0]._released_mm_before_pos, 107)
        with get_parallel().override(tp_rank=0):
            fork0 = stages[0].create_req(
                _recv("f0", [7], parent="r1", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
            fork1 = stages[1].create_req(
                _recv("f1", [7], parent="r1", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
        self.assertIsInstance(fork0.to_finish, FINISH_ABORT)
        self.assertIsInstance(fork1.to_finish, FINISH_ABORT)

    def test_packed_vmm_proxies_match_host_staged_storage_accounting(self):
        # Two 20 KiB packed VMM clips share one 40 KiB owner. A rank that still
        # sees proxies and a rank that host-stages into a shared 40 KiB buffer
        # must both stamp [0, 40 KiB] and evict the exact same clips.
        def _make_packed_items():
            owner = _CudaVmmPackedTransportOwner(
                fabric_handle=b"h",
                posix_socket_path=None,
                allocation_size=65536,
                data_offset=0,
                data_nbytes=40_960,
                control_offset=0,
                consumer_count=1,
            )
            items = []
            for idx in range(2):
                proxy = CudaVmmPackedTensorTransportProxy(
                    owner=owner,
                    layout=_CudaVmmPackedTensorLayout(
                        relative_offset=idx * 20_480,
                        data_nbytes=20_480,
                        shape=(20_480,),
                        dtype=torch.uint8,
                    ),
                )
                item = MultimodalDataItem(
                    modality=Modality.VIDEO,
                    offsets=[(idx * 3 + 1, idx * 3 + 2)],
                    feature=proxy,
                    hash=1000 + idx,
                    pad_value=2000 + idx,
                )
                item.set_identity(bytes([idx + 1]) * 32)
                items.append(item)
            return items

        proxy_items = _make_packed_items()
        stamp_mm_item_accounting(proxy_items)
        self.assertEqual(
            [
                it.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY]
                for it in proxy_items
            ],
            [0, 40_960],
        )

        # Host-staged narrow views of one 40 KiB packed buffer get identical charges
        packed_host = torch.zeros(40_960, dtype=torch.uint8)
        staged_items = [
            MultimodalDataItem(
                modality=Modality.VIDEO,
                offsets=[(idx * 3 + 1, idx * 3 + 2)],
                feature=packed_host.narrow(0, idx * 20_480, 20_480),
                hash=1000 + idx,
                pad_value=2000 + idx,
            )
            for idx in range(2)
        ]
        stamp_mm_item_accounting(staged_items)
        self.assertEqual(
            [
                it.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY]
                for it in staged_items
            ],
            [0, 40_960],
        )

        # ReceiveFeatureBudget.materialize stamps before calling _stage_on_host
        budget_items = _make_packed_items()
        budget_out = MultimodalProcessorOutput(
            input_ids=list(range(10)), mm_items=budget_items
        )
        budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=1)
        staged_bytes_seen = []

        def fake_stage(items):
            staged_bytes_seen.extend(
                it.model_specific_data.get(SESSION_MM_ACCOUNTED_BYTES_KEY)
                for it in items
            )
            buf = torch.zeros(40_960, dtype=torch.uint8)
            for idx, it in enumerate(items):
                it.feature = buf.narrow(0, idx * 20_480, 20_480)

        with (
            patch.object(budget, "_check_host_room"),
            patch.object(budget, "_stage_on_host", side_effect=fake_stage),
            patch.object(budget, "_track_gpu_copies"),
        ):
            mm_budget = budget.materialize(
                budget_out, requires_mm_token_modalities=False
            )
        self.assertEqual(staged_bytes_seen, [0, 40_960])
        self.assertEqual(
            [
                it.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY]
                for it in mm_budget.mm_items
            ],
            [0, 40_960],
        )

        # Under a 32 KiB cap, both ranks evict both clips (zero surviving clips)
        for label, items in (
            ("proxy_rank", proxy_items),
            ("staged_rank", staged_items),
        ):
            with self.subTest(label):
                for it in items:
                    if isinstance(it.feature, CudaVmmPackedTensorTransportProxy):
                        it.feature = MagicMock(
                            spec=CudaIpcTensorTransportProxy,
                            consumer_count=1,
                            nbytes=40_960,
                        )
                s = Session(
                    capacity_of_str_len=0,
                    session_id=label,
                    streaming=True,
                    max_retained_mm_feature_bytes=32_768,
                )
                req = s.create_req(
                    _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
                )
                req.extend_image_inputs(MultimodalInputs(mm_items=items))
                req.output_ids.extend([99])
                req.finished_reason = FINISH_LENGTH(length=1)
                s.finish_req(req)
                self.assertEqual(s.release_committed_mm_features(11), 2)
                self.assertTrue(
                    all(
                        it.model_specific_data.get(SESSION_MM_RELEASED_KEY, False)
                        for it in items
                    )
                )

    def test_fork_before_released_image_resets_released_mm_before_pos(self):
        session = Session(
            capacity_of_str_len=0,
            session_id="s-fork-reset",
            streaming=True,
            max_retained_mm_feature_bytes=1024 * 1024,
        )
        # Turn 0 has a retained image at [1, 3]; Turn 1 has a later released
        # image at [14, 17] setting parent released_mm_before_pos = 18.
        req0 = session.create_req(
            _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        kept_img = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 3)],
            feature=torch.ones(1024, dtype=torch.uint8),
        )
        kept_img.set_pad_value()
        req0.extend_image_inputs(MultimodalInputs(mm_items=[kept_img]))
        req0.output_ids.extend([99, 100])
        req0.finished_reason = FINISH_LENGTH(length=2)
        session.finish_req(req0)

        req1 = session.create_req(
            _recv("r1", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        released_img = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(14, 17)],
            feature=None,
            model_specific_data={SESSION_MM_RELEASED_KEY: True},
        )
        released_img.set_identity(b"\x55" * 32)
        req1.extend_image_inputs(
            MultimodalInputs(mm_items=[released_img], released_mm_before_pos=18)
        )
        req1.multimodal_inputs.released_mm_before_pos = 18
        req1.output_ids.extend([101, 102])
        req1.finished_reason = FINISH_LENGTH(length=2)
        session.finish_req(req1)

        # Fork from r0 (length 12 < parent's 18): all kept media are live, so
        # the fork view must reset released_mm_before_pos to 0
        with get_parallel().override(tp_rank=0):
            fork0 = session.create_req(
                _recv("fork-r0", [7], parent="r0", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
            fork1 = session.create_req(
                _recv("fork-r1", [7], parent="r1", offset=-1),
                tokenizer=None,
                vocab_size=VOCAB,
            )
        self.assertIsNone(fork0.to_finish)
        self.assertEqual(len(fork0.multimodal_inputs.mm_items), 1)
        self.assertEqual(fork0.multimodal_inputs.released_mm_before_pos, 0)
        # Fork from r1 includes the released image and still aborts
        self.assertIsInstance(fork1.to_finish, FINISH_ABORT)

    def test_mm_feature_buffer_restores_original_dtype_and_bytes(self):
        bf16_pixels = torch.ones((64, 16), dtype=torch.bfloat16)
        self.assertEqual(bf16_pixels.nbytes, 2048)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 4)],
            feature=bf16_pixels,
        )
        out = MultimodalProcessorOutput(input_ids=list(range(10)), mm_items=[item])

        def fake_try_add_to_buffer(tensor):
            # mimics _GPU_FEATURE_BUFFER which is float32
            return tensor.to(dtype=torch.float32)

        with (
            envs.SGLANG_MM_BUFFER_SIZE_MB.override(1),
            patch.object(mm_utils, "is_feature_buffer_initialized", return_value=True),
            patch.object(mm_utils, "reset_buffer_offset"),
            patch.object(
                mm_utils, "try_add_to_buffer", side_effect=fake_try_add_to_buffer
            ),
        ):
            mm = MultimodalInputs.from_processor_output(out)

        retained = mm.mm_items[0]
        self.assertEqual(retained.feature.dtype, torch.bfloat16)
        self.assertEqual(retained.feature.nbytes, 2048)
        self.assertEqual(
            retained.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY], 2048
        )

    def test_embed_mm_inputs_with_split_filters_active_items_once_per_req(self):
        emb_layer = torch.nn.Embedding(16, 8)
        precomp_tensor = torch.arange(2 * 8, dtype=torch.float32).reshape(2, 8)
        precomp_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(2, 3)],
            feature=None,
            precomputed_embeddings=precomp_tensor,
        )
        precomp_item.set_identity(b"\x60" * 32)
        raw_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(2, 3)],
            feature=torch.ones(2, 8),
        )
        raw_item.set_identity(b"\x61" * 32)

        mm_precomp = MultimodalInputs(
            mm_items=[precomp_item], im_token_id=9, released_mm_before_pos=1
        )
        mm_raw = MultimodalInputs(
            mm_items=[raw_item], im_token_id=9, released_mm_before_pos=1
        )
        ids_precomp = torch.tensor(
            [1, 2, *precomp_item.padding_sequence(2), 3, 4], dtype=torch.long
        )
        ids_raw = torch.tensor(
            [1, 2, *raw_item.padding_sequence(2), 3, 4], dtype=torch.long
        )

        # Uniform precomputed batch: 1 req -> 1 _active_mm_items call
        with patch.object(
            mm_utils, "_active_mm_items", wraps=mm_utils._active_mm_items
        ) as spy_uniform:
            _embed_mm_inputs_with_split(
                mm_inputs_list=[mm_precomp],
                extend_prefix_lens=[0],
                extend_seq_lens=[6],
                input_ids=ids_precomp.clone(),
                forward_batch=SimpleNamespace(
                    extend_seq_lens_cpu=[6], mm_inputs=[mm_precomp]
                ),
                input_embedding=emb_layer,
                data_embedding_func_mapping={Modality.IMAGE: lambda _items: None},
            )
        self.assertEqual(spy_uniform.call_count, 1)

        # Mixed batch (1 precomputed + 1 raw): 2 reqs -> 2 _active_mm_items calls
        with (
            patch.object(
                mm_schedule, "embedding_cache", MultiModalStaticCache(max_size=0)
            ),
            patch.object(
                mm_utils, "_active_mm_items", wraps=mm_utils._active_mm_items
            ) as spy_mixed,
        ):
            _embed_mm_inputs_with_split(
                mm_inputs_list=[mm_precomp, mm_raw],
                extend_prefix_lens=[0, 0],
                extend_seq_lens=[6, 6],
                input_ids=torch.cat([ids_precomp, ids_raw]),
                forward_batch=SimpleNamespace(
                    extend_seq_lens_cpu=[6, 6], mm_inputs=[mm_precomp, mm_raw]
                ),
                input_embedding=emb_layer,
                data_embedding_func_mapping={
                    Modality.IMAGE: lambda items: torch.ones(2 * len(items), 8)
                },
            )
        self.assertEqual(spy_mixed.call_count, 2)

    def test_host_staged_unhashed_vmm_item_matches_gpu_identity_after_accounting_stamp(
        self,
    ):
        # ReceiveFeatureBudget.materialize stamps SESSION_MM_ACCOUNTED_BYTES_KEY
        # before _stage_on_host hashes unhashed items. Both _stage_on_host and
        # MultimodalDataItem._input_identity must filter session internal keys
        # identically so host-staged and GPU ranks derive the same pad_value.
        pixels = torch.arange(256, dtype=torch.float32).reshape(16, 16)
        gpu_item = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(1, 4)],
            feature=pixels.clone(),
            model_specific_data={"video_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        host_item = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(1, 4)],
            feature=pixels.clone(),
            model_specific_data={"video_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        stamp_mm_item_accounting([gpu_item])
        stamp_mm_item_accounting([host_item])
        self.assertIn(SESSION_MM_ACCOUNTED_BYTES_KEY, host_item.model_specific_data)

        # GPU path uses MultimodalDataItem.set_pad_value -> _input_identity
        gpu_item.set_pad_value()

        # Host-staging path uses filter_identity_metadata + resolve_multimodal_item_identity
        host_item.set_identity(
            resolve_multimodal_item_identity(
                feature=host_item.feature,
                precomputed_embeddings=host_item.precomputed_embeddings,
                modality=host_item.modality.name,
                input_format=host_item.format.name,
                metadata=filter_identity_metadata(host_item.model_specific_data),
                namespace=host_item.processor_fingerprint,
            )
        )
        host_item.set_pad_value()

        self.assertEqual(host_item.identity, gpu_item.identity)
        self.assertEqual(host_item.pad_value, gpu_item.pad_value)
        self.assertEqual(host_item.cache_key, gpu_item.cache_key)

    def test_surviving_packed_ipc_view_is_compacted_after_sibling_eviction_or_cross_req_offload(
        self,
    ):
        # Subtest 1: two 20 KiB IPC images arrive as distinct proxies, then
        # Qwen3-VL offloads both into one 40 KiB packed host buffer. Under a
        # 32 KiB cap, evicting the first must compact the surviving view to 20 KiB.
        proxies = []
        items = []
        for idx in range(2):
            p = MagicMock(spec=CudaIpcTensorTransportProxy)
            p.consumer_count = 1
            p.nbytes = 20_480
            p.storage_accounting_key = ("ipc_proxy", id(p))
            proxies.append(p)
            it = MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(idx * 4 + 1, idx * 4 + 3)],
                feature=p,
                hash=500 + idx,
                pad_value=600 + idx,
            )
            it.set_identity(bytes([0x70 + idx]) * 32)
            items.append(it)
        stamp_mm_item_accounting(items)
        self.assertEqual(
            [it.model_specific_data[SESSION_MM_ACCOUNTED_BYTES_KEY] for it in items],
            [20_480, 20_480],
        )

        packed_host = torch.arange(40_960, dtype=torch.uint8)
        events = []
        for idx, it in enumerate(items):
            it.feature = packed_host.narrow(0, idx * 20_480, 20_480)
            evt = MagicMock()
            evt.query.return_value = False
            it.model_specific_data[CUDA_IPC_FEATURE_COPY_EVENT_KEY] = evt
            events.append(evt)

        s = Session(
            capacity_of_str_len=0,
            session_id="packed-ipc",
            streaming=True,
            max_retained_mm_feature_bytes=32 * 1024,
        )
        req = s.create_req(
            _recv("r0", list(range(12))), tokenizer=None, vocab_size=VOCAB
        )
        req.extend_image_inputs(MultimodalInputs(mm_items=items))
        req.output_ids.extend([99])
        req.finished_reason = FINISH_LENGTH(length=1)
        s.finish_req(req)

        self.assertEqual(s.release_committed_mm_features(13), 1)
        self.assertIsNone(items[0].feature)
        self.assertIsNotNone(items[1].feature)
        events[0].synchronize.assert_called_once()
        events[1].synchronize.assert_called_once()
        self.assertEqual(items[1].feature.untyped_storage().nbytes(), 20_480)
        torch.testing.assert_close(items[1].feature, packed_host[20_480:])

        # Subtest 2: cross-request packed offload where a 4 KiB session image
        # shares a 44 KiB host buffer with another request's 40 KiB image.
        cross_buf = torch.arange(44 * 1024, dtype=torch.uint8)
        cross_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 3)],
            feature=cross_buf.narrow(0, 0, 4096),
            hash=700,
            pad_value=800,
            model_specific_data={SESSION_MM_ACCOUNTED_BYTES_KEY: 4096},
        )
        cross_item.set_identity(b"\x79" * 32)
        s2 = Session(
            capacity_of_str_len=0,
            session_id="cross-req",
            streaming=True,
            max_retained_mm_feature_bytes=32 * 1024,
        )
        req2 = s2.create_req(
            _recv("r0", list(range(10))), tokenizer=None, vocab_size=VOCAB
        )
        req2.extend_image_inputs(MultimodalInputs(mm_items=[cross_item]))
        req2.output_ids.extend([99])
        req2.finished_reason = FINISH_LENGTH(length=1)
        s2.finish_req(req2)

        self.assertEqual(s2.release_committed_mm_features(11), 0)
        self.assertEqual(cross_item.feature.untyped_storage().nbytes(), 4096)
        torch.testing.assert_close(cross_item.feature, cross_buf[:4096])

    def test_text_only_followup_turns_skip_mm_release_scan(self):
        session = Session(
            capacity_of_str_len=0,
            session_id="text-followup",
            streaming=True,
            max_retained_mm_feature_bytes=1024 * 1024,
        )
        req0, _, _ = self._append_packed_turn(
            session, "r0", num_tokens=10, buf_bytes=4096
        )
        self.assertEqual(
            session.release_committed_mm_features(len(req0.origin_input_ids) + 2), 0
        )

        # Follow-up text-only turns must hit the O(1) fast path without scanning
        # retained items or compacting views again
        with (
            patch.object(
                session_controller,
                "_mm_items_retained_bytes",
                wraps=session_controller._mm_items_retained_bytes,
            ) as spy_bytes,
            patch.object(
                session_controller,
                "_compact_oversized_mm_views",
                wraps=session_controller._compact_oversized_mm_views,
            ) as spy_compact,
        ):
            for step in range(1, 5):
                req_t = session.create_req(
                    _recv(f"t{step}", [10, 11, 12]), tokenizer=None, vocab_size=VOCAB
                )
                req_t.output_ids.extend([99])
                req_t.finished_reason = FINISH_LENGTH(length=1)
                session.finish_req(req_t)
                self.assertEqual(
                    session.release_committed_mm_features(
                        len(req_t.origin_input_ids) + 1
                    ),
                    0,
                )
        self.assertEqual(spy_bytes.call_count, 0)
        self.assertEqual(spy_compact.call_count, 0)


if __name__ == "__main__":
    unittest.main()
