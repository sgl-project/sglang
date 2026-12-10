import unittest

import torch

from sglang.kernels.ops.attention.step5_dsa_indexer import STEP5_PAGE_SIZE
from sglang.srt.layers.attention.step5_backend import Step5CompressionPlan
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


if __name__ == "__main__":
    unittest.main()
