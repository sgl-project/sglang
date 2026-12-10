import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.step5_dsa_indexer import STEP5_PAGE_SIZE
from sglang.srt.configs.step5 import step5_verify_tokens
from sglang.srt.layers.attention.step5_backend import (
    Step5AttnBackend,
    Step5CompressionPlan,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

REGION = 8


def _mapping(num_requests: int, row_width: int) -> torch.Tensor:
    starts = STEP5_PAGE_SIZE * (1 + torch.arange(num_requests + 1) * row_width // 64)
    mapping = (starts[:, None] + torch.arange(row_width)).int()
    mapping[0] = 0
    return mapping


class TestStep5VerifyPlan(CustomTestCase):
    def test_verify_window_plan_matches_the_prefill_plan(self):
        width, bases = 4, [13, 20, 2]
        req_to_token = _mapping(len(bases), 128)
        slots = torch.arange(1, len(bases) + 1)
        positions = torch.tensor([b + i for b in bases for i in range(width)])
        verify, query_slots, query_positions = Step5CompressionPlan.for_decode(
            request_slots=slots,
            positions=positions,
            valid_rows=torch.tensor([len(bases)]),
            req_to_token=req_to_token,
            compressed_index_key_pages=int(req_to_token.max()) // STEP5_PAGE_SIZE + 1,
            position_limit=req_to_token.shape[1],
            region_size=REGION,
            tokens_per_request=width,
        )
        prefill = Step5CompressionPlan.for_prefill(
            request_slots=slots,
            prefix_lengths=bases,
            append_lengths=[width] * len(bases),
            req_to_token=req_to_token,
            compressed_index_key_pages=int(req_to_token.max()) // STEP5_PAGE_SIZE + 1,
            region_size=REGION,
        )
        for field in (
            "input_start_positions",
            "input_start_rows",
            "input_lengths",
            "request_mapping_valid",
        ):
            self.assertTrue(
                torch.equal(getattr(verify, field), getattr(prefill, field)), field
            )
            self.assertTrue(getattr(verify, field).is_contiguous(), field)
        self.assertEqual(verify.num_input_tokens, prefill.num_input_tokens)
        completes = torch.tensor([b % REGION + width >= REGION for b in bases])
        self.assertTrue(
            torch.equal(
                verify.compressed_key_write_indices[0][completes],
                prefill.compressed_key_write_indices[0][completes],
            )
        )
        prefill_slots, prefill_positions = prefill.prefill_query_layout()
        self.assertTrue(torch.equal(query_slots, prefill_slots))
        self.assertTrue(torch.equal(query_positions, prefill_positions))


def _backend(*, context_len: int, row_width: int, verify_tokens: int):
    backend = Step5AttnBackend.__new__(Step5AttnBackend)
    backend.context_len = context_len
    backend.region_size = REGION
    backend.verify_tokens = verify_tokens
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros(2, row_width, dtype=torch.int32)
    )
    return backend


def _batch(mode: ForwardMode, *, seq_len=None, host_bound=None):
    return SimpleNamespace(
        forward_mode=mode,
        seq_lens_cpu=None if seq_len is None else torch.tensor([7, seq_len]),
        max_seq_len_host=host_bound,
    )


class TestStep5ScoreWidth(CustomTestCase):
    def test_verify_window_scores_every_completed_region(self):
        backend = _backend(context_len=8192, row_width=8199, verify_tokens=4)
        verify = _batch(ForwardMode.TARGET_VERIFY, seq_len=4101)
        self.assertEqual(backend._last_query_position(verify, 4), 4104)
        decode = _batch(ForwardMode.DECODE, seq_len=4105)
        self.assertEqual(backend._last_query_position(decode, 1), 4104)

    def test_host_bound_covers_one_forward_in_flight(self):
        backend = _backend(context_len=8192, row_width=8199, verify_tokens=4)
        verify = _batch(ForwardMode.TARGET_VERIFY, host_bound=4105)
        self.assertEqual(backend._last_query_position(verify, 4), 4108)
        self.assertIsNone(
            backend._last_query_position(_batch(ForwardMode.TARGET_VERIFY), 4)
        )

    def test_graph_score_width_fits_the_request_row(self):
        backend = _backend(context_len=8128, row_width=8199, verify_tokens=4)
        self.assertEqual(backend._score_capacity(4), 8199 // REGION)
        self.assertEqual(backend._score_capacity(1), (8128 - 1) // REGION)

    def test_draft_width_without_speculation_is_one(self):
        self.assertEqual(
            step5_verify_tokens(
                speculative_algorithm=None, speculative_num_draft_tokens=16
            ),
            1,
        )
        self.assertEqual(
            step5_verify_tokens(
                speculative_algorithm="EAGLE", speculative_num_draft_tokens=4
            ),
            4,
        )


if __name__ == "__main__":
    unittest.main()
