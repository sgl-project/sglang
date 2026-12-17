import unittest
from types import SimpleNamespace

import torch

from sglang.srt.batch_overlap.two_batch_overlap import _model_forward_tbo_merge_key
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDeepseekV4TboMerge(unittest.TestCase):
    def test_mhc_outputs_merge_with_padding_and_no_residual(self):
        chunks = (torch.arange(6).reshape(3, 2), torch.arange(6, 10).reshape(2, 2))
        outputs = [
            dict(
                hidden_states=chunk,
                residual=None,
                forward_batch=SimpleNamespace(tbo_parent_token_range=token_range),
            )
            for chunk, token_range in zip(chunks, ((0, 2), (2, 3)))
        ]
        hidden = _model_forward_tbo_merge_key(*outputs, "hidden_states", original_len=3)
        torch.testing.assert_close(hidden, torch.cat((chunks[0][:2], chunks[1][:1])))


if __name__ == "__main__":
    unittest.main()
