import unittest

import torch
from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaEmbeddings

from sglang.srt.models.roberta import _packed_position_ids
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestXLMRobertaPackedPositions(unittest.TestCase):
    def test_padding_in_ragged_requests(self):
        for rows in (
            [[1, 4, 1, 5, 1]],
            [[1, 4, 1, 5, 1], [1, 1], [], [8], [3, 9, 1], [1, 7]],
        ):
            with self.subTest(rows=rows):
                ids = [torch.tensor(row, dtype=torch.long) for row in rows]
                expected = torch.cat(
                    [
                        XLMRobertaEmbeddings.create_position_ids_from_input_ids(
                            row.unsqueeze(0), padding_idx=1
                        ).squeeze(0)
                        for row in ids
                    ]
                )
                actual = _packed_position_ids(
                    torch.cat(ids),
                    torch.tensor([len(row) for row in rows]),
                    torch.cat([torch.arange(len(row)) for row in rows]),
                    padding_idx=1,
                )
                torch.testing.assert_close(actual, expected)

    def test_requires_positions_to_restart_per_request(self):
        with self.assertRaises(AssertionError):
            _packed_position_ids(
                torch.tensor([2, 5, 3]),
                torch.tensor([2, 1]),
                torch.tensor([0, 1, 2]),
                padding_idx=1,
            )


if __name__ == "__main__":
    unittest.main()
