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

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IMAGE_TOKEN_ID = 9


class TestMultimodalTokensPadding(CustomTestCase):
    def test_llava_image_offsets_survive_session_append_and_branch(self):
        # LLaVA records the position of each padded image in the current turn.
        parent = MultimodalInputs(mm_items=[], image_pad_len=[4])
        parent.image_offsets = [3]
        SessionController.adjust_mm_offsets(60, parent)
        self.assertEqual(parent.image_offsets, [63])

        appended = MultimodalInputs(mm_items=[], image_pad_len=[2, 4])
        appended.image_offsets = [0, 3]
        SessionController.adjust_mm_offsets(70, appended)
        branch = replace(parent)
        branch.merge(appended)
        self.assertEqual(branch.image_offsets, [63, 70, 73])
        self.assertEqual(branch.image_pad_len, [4, 2, 4])
        self.assertEqual(parent.image_offsets, [63])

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
                    SessionController.adjust_mm_offsets(len(parent), turn)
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
