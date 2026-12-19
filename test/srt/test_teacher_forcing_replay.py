"""Unit tests for opt-in SpecDec-aware teacher-forcing replay hook."""

from types import SimpleNamespace
import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dspark_components.dspark_verify import (
    _apply_dspark_teacher_forcing,
)
from sglang.srt.speculative.eagle_utils import _apply_eagle_tree_teacher_forcing


class TestTeacherForcingReplay(unittest.TestCase):
    def test_req_gating_and_clamping(self):
        with envs.SGLANG_ENABLE_TEACHER_FORCING.override(False):
            sp = SamplingParams(
                max_new_tokens=100,
                custom_params={"forced_output_token_ids": [10, 20, 30]},
            )
            req = Req(rid="r0", origin_input_text="hi", origin_input_ids=[1, 2], sampling_params=sp)
            self.assertIsNone(req.forced_output_token_ids)
            self.assertEqual(req.sampling_params.max_new_tokens, 100)

        with envs.SGLANG_ENABLE_TEACHER_FORCING.override(True):
            sp = SamplingParams(
                max_new_tokens=500,
                min_new_tokens=10,
                custom_params={
                    "forced_output_token_ids": [10, 20, 30],
                    "forced_ignore_eos": True,
                },
            )
            req = Req(rid="r1", origin_input_text="hi", origin_input_ids=[1, 2], sampling_params=sp)
            self.assertEqual(req.forced_output_token_ids, [10, 20, 30])
            self.assertEqual(req.sampling_params.max_new_tokens, 3)
            self.assertEqual(req.sampling_params.min_new_tokens, 3)
            self.assertTrue(req.sampling_params.ignore_eos)

    def test_tp_worker_next_tokens_override_prefill_and_decode(self):
        reqs = [
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=[10, 11, 12, 13]),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=[10, 11, 12, 13]),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=None),
        ]
        batch = SimpleNamespace(reqs=reqs, seq_lens=torch.tensor([100, 102, 100], dtype=torch.int64))
        sampled = torch.tensor([500, 501, 502], dtype=torch.int64)
        out = TpModelWorker._apply_teacher_forcing_next_tokens(batch, sampled)
        self.assertEqual(out.tolist(), [10, 12, 502])

    def test_eagle_tree_teacher_forcing_chain_and_branching(self):
        # Row 0: linear chain 0 -> 1 -> 2 -> 3 with candidates [10, 11, 12, 99], forced [10..19] (offset=1) -> accept [0, 1, 2], bonus=13
        # Row 1: branching tree: root 0 has children 1 (tok=99) and sibling 2 (tok=11), node 2 has child 3 (tok=12) -> accept [0, 2, 3], bonus=13
        # Row 2: near end of sequence (L=10, offset=8, 2 left: [18, 19]) -> max_drafts=1 -> accept [0, 1], bonus=19 (no overflow!)
        # Row 3: non-forced row -> preserved untouched
        reqs = [
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=list(range(10, 20))),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=list(range(10, 20))),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=list(range(10, 20))),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=None),
        ]
        batch = SimpleNamespace(reqs=reqs, seq_lens=torch.tensor([100, 100, 107, 100], dtype=torch.int64))
        verify_input = SimpleNamespace(
            max_tree_depth=4,
            retrieve_index=torch.tensor(
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=torch.int64
            ),
            retrieve_next_token=torch.tensor(
                [[1, 2, 3, -1], [1, -1, 3, -1], [1, 2, 3, -1], [1, 2, 3, -1]], dtype=torch.int64
            ),
            retrieve_next_sibling=torch.tensor(
                [[-1, -1, -1, -1], [-1, 2, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int64
            ),
        )
        candidates = torch.tensor(
            [[10, 11, 12, 99], [10, 99, 11, 12], [17, 18, 19, 99], [50, 51, 52, 53]], dtype=torch.int64
        )
        predict = torch.full((16,), 777, dtype=torch.int32)
        accept_lens = torch.tensor([1, 1, 1, 3], dtype=torch.int32)
        accept_index = torch.tensor(
            [[0, -1, -1, -1], [4, -1, -1, -1], [8, -1, -1, -1], [12, 13, 14, -1]], dtype=torch.int32
        )

        predict, accept_lens, accept_index = _apply_eagle_tree_teacher_forcing(
            batch=batch,
            verify_input=verify_input,
            candidates=candidates,
            predict=predict,
            accept_lens=accept_lens,
            accept_index=accept_index,
        )
        self.assertEqual(accept_lens.tolist(), [3, 3, 2, 3])
        self.assertEqual(accept_index[0].tolist(), [0, 1, 2, -1])
        self.assertEqual(int(predict[2].item()), 13)
        self.assertEqual(accept_index[1].tolist(), [4, 6, 7, -1])
        self.assertEqual(int(predict[7].item()), 13)
        self.assertEqual(accept_index[2].tolist(), [8, 9, -1, -1])
        self.assertEqual(int(predict[9].item()), 19)
        self.assertEqual(accept_index[3].tolist(), [12, 13, 14, -1])
        self.assertEqual(int(predict[14].item()), 777)

    def test_dspark_teacher_forcing_all_cases(self):
        reqs = [
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=list(range(10, 20))),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=list(range(10, 20))),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=list(range(10, 20))),
            SimpleNamespace(origin_input_ids=[0] * 100, forced_output_token_ids=None),
        ]
        candidates = torch.tensor(
            [[10, 11, 12, 13, 14, 15], [10, 11, 12, 99, 14, 15], [17, 18, 19, 99, 99, 99], [50, 51, 52, 53, 54, 55]],
            dtype=torch.int64,
        )
        prefix_lens = torch.tensor([100, 100, 107, 100], dtype=torch.int64)
        cap_lens = torch.tensor([6, 6, 3, 6], dtype=torch.int32)
        c_len, bonus, trim = _apply_dspark_teacher_forcing(
            candidates=candidates,
            prefix_lens=prefix_lens,
            reqs=reqs,
            gamma=5,
            verify_num_draft_tokens=6,
            cap_lens=cap_lens,
            correct_len=torch.tensor([0, 0, 0, 3], dtype=torch.int32),
            bonus=torch.tensor([999, 999, 999, 777], dtype=torch.int32),
            cap_trim_lens=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        )
        self.assertEqual(c_len.tolist(), [5, 2, 1, 3])
        self.assertEqual(bonus.tolist(), [16, 13, 19, 777])
        self.assertEqual(trim.tolist(), [0, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
