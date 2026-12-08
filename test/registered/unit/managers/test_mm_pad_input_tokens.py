"""Unit tests for padding multimodal token spans with wide pad sentinels."""

import unittest
from array import array
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    duplicate_pad_mm_input_ids,
    pad_mm_token_pairs,
    pad_mm_tokens,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.session.session_controller import Session, SessionController
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

IMAGE_TOKEN_ID = 9


class TestMultimodalTokensPadding(CustomTestCase):
    def test_llava_image_offsets_survive_session_append_and_branch(self):
        # LLaVA records the position of each padded image in the current turn.
        parent = MultimodalInputs(mm_items=[], image_pad_len=[4])
        parent.image_offsets = [3]
        SessionController.adjust_mm_offsets(60, parent, array("q"))
        self.assertEqual(parent.image_offsets, [63])

        appended = MultimodalInputs(mm_items=[], image_pad_len=[2, 4])
        appended.image_offsets = [0, 3]
        SessionController.adjust_mm_offsets(70, appended, array("q"))
        branch = replace(parent)
        branch.merge(appended)
        self.assertEqual(branch.image_offsets, [63, 70, 73])
        self.assertEqual(branch.image_pad_len, [4, 2, 4])
        self.assertEqual(parent.image_offsets, [63])

    def test_encoder_slots_precede_retained_decoder_history(self):
        inputs = MultimodalInputs(mm_items=[])

        def pad(turn, mm):
            mm.num_image_tokens = 2
            return array("q", [51, 51]) + turn

        self.assertEqual(
            duplicate_pad_mm_input_ids(
                array("q", [10, 11, 12]), inputs, pad, prefix_len=2
            ),
            array("q", [51, 51, 10, 11, 12]),
        )

    def test_evs_rebased_offsets_index_the_saved_prompt(self):
        item = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(1, 2)],
            model_specific_data={"pre_chunked_input_ids": [0, 1, 2]},
        )
        prompt = array("q", [42, 43, 0, 1, 2])
        SessionController.adjust_mm_offsets(
            2, MultimodalInputs(mm_items=[item]), prompt
        )
        self.assertEqual(item.offsets, [(3, 4)])
        self.assertEqual(item.pre_chunked_input_ids, prompt)
        self.assertIsNot(item.pre_chunked_input_ids, prompt)

    def test_offset_branch_drops_future_images_and_clips_the_boundary(self):
        items = [
            MultimodalDataItem(modality=Modality.IMAGE, offsets=[(a, a + 4)])
            for a in (3, 1000)
        ]
        parent = MultimodalInputs(
            mm_items=items, image_offsets=[3, 1000], image_pad_len=[5, 5]
        )
        self.assertIsNone(Session._trim_llava_inputs(parent, 3))
        partial = Session._trim_llava_inputs(parent, 5)
        self.assertEqual(partial.image_pad_len, [2])
        self.assertEqual(partial.mm_items[0].offsets, [(3, 4)])
        self.assertTrue(partial.has_clipped_embedding_spans)
        branch = Session._trim_llava_inputs(parent, 10)
        self.assertFalse(branch.has_clipped_embedding_spans)
        addition = MultimodalInputs(
            mm_items=[items[1]], image_offsets=[12], image_pad_len=[5]
        )
        branch.merge(addition)
        self.assertEqual(branch.image_offsets, [3, 12])
        self.assertEqual(parent.image_offsets, [3, 1000])
        self.assertEqual(parent.mm_items[0].offsets, [(3, 7)])

    def test_packed_branch_keeps_encoder_rows_and_counts_only_retained_tokens(self):
        from sglang.srt.managers.mm_schedule import _item_overlap

        item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(3, 7), (10, 14)])
        parent = MultimodalInputs(
            mm_items=[item], image_offsets=[3, 10], image_pad_len=[5, 5]
        )
        branch = Session._trim_llava_inputs(parent, 12)
        self.assertTrue(branch.has_clipped_embedding_spans)
        self.assertFalse(parent.has_clipped_embedding_spans)
        child = branch.mm_items[0]
        self.assertEqual(branch.compute_mm_token_counts(), (7, 0, 0))
        self.assertEqual(child.offsets, [(3, 7), (10, 11)])
        self.assertEqual(_item_overlap(child, 10, 12), 10)
        shorter = Session._trim_llava_inputs(branch, 5)
        self.assertEqual(shorter.compute_mm_token_counts(), (2, 0, 0))
        self.assertEqual(_item_overlap(shorter.mm_items[0], 3, 5), 10)
        self.assertEqual(parent.mm_items[0].offsets, [(3, 7), (10, 14)])
        self.assertNotIn("session_full_embedding_tokens", item.model_specific_data)

    def test_packed_branch_with_a_discarded_item_stays_on_the_per_item_path(self):
        from sglang.srt.managers.mm_schedule import _item_overlap

        first = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(3, 4), (6, 7)])
        dropped = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(12, 13)])
        parent = MultimodalInputs(
            mm_items=[first, dropped], image_offsets=[3, 6, 12], image_pad_len=[2, 2, 2]
        )
        branch = Session._trim_llava_inputs(parent, 10)
        appended = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(10, 11)])
        branch.merge(
            MultimodalInputs(mm_items=[appended], image_offsets=[10], image_pad_len=[2])
        )
        self.assertTrue(branch.has_clipped_embedding_spans)
        self.assertIsNone(_item_overlap(branch.mm_items[1], 10, 12))
        self.assertEqual(_item_overlap(branch.mm_items[2], 10, 12), 2)
        self.assertEqual(dropped.offsets, [(12, 13)])

    def test_appended_turn_preserves_saved_image_keys(self):
        # Branch twice from A, first with B and then with A. The tokens and
        # feature positions must agree with one-shot padding on both branches.
        bos, start, end = 1, 8, 10
        image = array("q", [start, *([IMAGE_TOKEN_ID] * 4), end])

        def media(key, start_at):
            item = MultimodalDataItem(
                modality=Modality.IMAGE, offsets=[(start_at, start_at + 3)]
            )
            item.set_hash(key)
            return item

        for pad in (
            partial(pad_mm_token_pairs, data_token_pairs=[(start, end)]),
            pad_mm_tokens,
        ):
            first = MultimodalInputs(
                mm_items=[media(23, 1)], im_token_id=IMAGE_TOKEN_ID
            )
            parent = pad(image, first) + array("q", [42])
            for key in (61, 23):
                with self.subTest(pad=pad, key=key):
                    turn = MultimodalInputs(
                        mm_items=[media(key, 2)], im_token_id=IMAGE_TOKEN_ID
                    )
                    incoming = SimpleNamespace(
                        input_ids=array("q", [bos]) + image, mm_inputs=turn
                    )
                    Session._strip_bos_token(
                        incoming, SimpleNamespace(bos_token_id=bos)
                    )
                    result = duplicate_pad_mm_input_ids(
                        parent + incoming.input_ids, turn, pad, prefix_len=len(parent)
                    )
                    SessionController.adjust_mm_offsets(len(parent), turn, result)
                    full = MultimodalInputs(
                        mm_items=[media(23, 1), media(key, len(parent) + 1)],
                        im_token_id=IMAGE_TOKEN_ID,
                    )
                    self.assertEqual(
                        result, pad(image + array("q", [42]) + image, full)
                    )
                    self.assertEqual(turn.mm_items[0].offsets, full.mm_items[1].offsets)
                    if hasattr(turn, "data_offsets"):
                        self.assertEqual(turn.data_offsets, [len(parent)])
                    self.assertEqual(parent, result[: len(parent)])

    def test_bos_strip_keeps_only_consistent_pre_padded_turns(self):
        for padded, expected in (
            ([1, 72, 73], [72, 73]),
            ([1, 72], None),
            ([7, 72, 73], None),
        ):
            with self.subTest(padded=padded):
                mm = MultimodalInputs(mm_items=[], padded_input_ids=padded)
                turn = SimpleNamespace(input_ids=array("q", [1, 9, 9]), mm_inputs=mm)
                Session._strip_bos_token(turn, SimpleNamespace(bos_token_id=1))
                self.assertEqual(mm.padded_input_ids, expected)

    def test_truncated_prompt_pads_only_the_kept_part_of_each_span(self):
        # 2 text tokens, image A at [2, 7], image B at [8, 11], 1 text token;
        # auto-truncation cut the prompt at 5 tokens, inside A and before B.
        full = array("q", [1, 2] + [IMAGE_TOKEN_ID] * 10 + [3])
        cut = full[:5]
        a = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(2, 7)])
        a.set_hash(0xAAAA)
        b = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(8, 11)])
        b.set_hash(0xBBBB)
        mm_inputs = MultimodalInputs(mm_items=[a, b], im_token_id=IMAGE_TOKEN_ID)
        pattern = MultiModalityDataPaddingPatternMultimodalTokens()

        padded = pattern.pad_input_tokens(cut, mm_inputs)

        # The kept prefix matches the untruncated padding, so the radix key
        # of the kept tokens does not depend on where the prompt was cut.
        self.assertEqual(
            list(padded), list(pattern.pad_input_tokens(full, mm_inputs)[:5])
        )
        self.assertEqual(list(padded[2:]), a.padding_sequence(3))
        self.assertEqual(list(cut), [1, 2] + [IMAGE_TOKEN_ID] * 3)


if __name__ == "__main__":
    unittest.main()
