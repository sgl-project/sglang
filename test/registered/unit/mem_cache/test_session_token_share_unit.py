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
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.io_struct import CloseSessionReqInput
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    _build_forward_token_modalities,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session, SessionController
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
            evict_attention_to=None,
            evict_attention_keep_first_token_ids=None,
            mrope_positions=None,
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

    @staticmethod
    def _branch_mrope_rows(branch):
        length = len(branch.origin_input_ids) + len(branch.output_ids)
        batch = SimpleNamespace(
            multimodal_inputs=[branch.multimodal_inputs],
            extend_lens=[length],
            prefix_lens=[0],
            reqs=[branch],
        )
        return ForwardBatch.extend_mrope_positions_cpu(
            batch=batch, seq_lens_cpu=torch.tensor([length])
        )

    def test_offset_branch_positions_stop_at_the_cut(self):
        """A text-only branch that drops a later image continues its M-RoPE
        positions from the kept tokens, not from the dropped image's rows."""
        session = Session(capacity_of_str_len=0, session_id="s", streaming=False)
        parent = session.create_req(
            req=_recv(rid="a", input_ids=list(range(10, 22))),
            tokenizer=None,
            vocab_size=VOCAB,
        )
        parent.output_ids.extend([1, 2])
        parent.finished_reason = object()
        # Image A at 2..4 and image B at 8..11, each on one temporal position.
        positions = torch.tensor([0, 1, 2, 2, 2, 3, 4, 5, 6, 6, 6, 6])
        delta = torch.tensor([[-5]])
        parent.multimodal_inputs = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(modality=Modality.IMAGE, offsets=[(2, 4)]),
                MultimodalDataItem(modality=Modality.IMAGE, offsets=[(8, 11)]),
            ],
            mrope_positions=positions.expand(3, -1),
            mrope_position_delta=delta,
            # A text append and decode have already cached the parent's delta.
            mrope_position_delta_repeated_cache=(delta - 1).repeat(3, 1),
            mrope_position_delta_device_cache=delta.flatten(),
        )
        # Both offsets cut just before image B. Its first two positions are 6, 6.
        for i, offset in enumerate((8, -6)):
            with self.subTest(offset=offset), get_context().override_server_args():
                request = _recv(
                    rid=f"b{i}", input_ids=[99, 100], parent="a", offset=offset
                )
                branch = session.create_req(
                    req=request, tokenizer=None, vocab_size=VOCAB
                )
                mm = branch.multimodal_inputs
                self.assertEqual(len(mm.mm_items), 1)
                rows = self._branch_mrope_rows(branch)
                self.assertEqual(rows.tolist(), [[0, 1, 2, 2, 2, 3, 4, 5, 6, 7]] * 3)
                for length, expected in ((10, 7), (11, 8), (12, 9)):
                    pos = ForwardBatch._expand_mrope_from_input(
                        mm_input=mm, seq_len=length
                    )
                    self.assertEqual(pos.flatten().tolist(), [expected] * 3)
                self.assertEqual(
                    mm.get_mrope_position_delta_on_device("cpu").tolist(), [-2]
                )
                branch.output_ids.append(101)
                branch.is_retracted = True
                branch.init_next_round_input()
                rows = self._branch_mrope_rows(branch)
                self.assertEqual(rows[:, 10].tolist(), [8, 8, 8])
                self.assertEqual(
                    parent.multimodal_inputs.mrope_positions[0].tolist(),
                    positions.tolist(),
                )

    def test_offset_branch_reprefill_after_last_image_pad(self):
        """After retraction, text following an image starts past its largest
        spatial position, not just past its temporal position."""
        session = Session(capacity_of_str_len=0, session_id="s", streaming=False)
        parent = session.create_req(
            req=_recv(rid="a", input_ids=list(range(10, 22))),
            tokenizer=None,
            vocab_size=VOCAB,
        )
        parent.finished_reason = object()
        # Two 2x2 images. The cut keeps A's last pad at [2, 3, 3] but not B.
        parent.multimodal_inputs = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(modality=Modality.IMAGE, offsets=[(2, 5)]),
                MultimodalDataItem(modality=Modality.IMAGE, offsets=[(8, 11)]),
            ],
            mrope_positions=torch.tensor(
                [
                    [0, 1, 2, 2, 2, 2, 4, 5, 6, 6, 6, 6],
                    [0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7],
                    [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 6, 7],
                ]
            ),
            mrope_position_delta=torch.tensor([[-4]]),
        )
        with get_context().override_server_args():
            branch = session.create_req(
                req=_recv(rid="b", input_ids=[99], parent="a", offset=6),
                tokenizer=None,
                vocab_size=VOCAB,
            )
            branch.output_ids.append(100)
            branch.is_retracted = True
            branch.init_next_round_input()
            rows = self._branch_mrope_rows(branch)
        self.assertEqual(
            rows.T.tolist(),
            [
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [2, 2, 3],
                [2, 3, 2],
                [2, 3, 3],
                [4, 4, 4],
                [5, 5, 5],
            ],
        )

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
                session_id="s",
                capacity_of_str_len=0,
                streaming=False,
                timeout=None,
                attention_eviction=False,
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


if __name__ == "__main__":
    unittest.main()
