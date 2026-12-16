import builtins
import sys
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.layers.logprob_processor import (
    InputLogprobProcessor,
    compute_row_log_normalizer,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLogprobDevice(unittest.TestCase):
    def test_cuda_dispatch_and_chunk_values(self):
        logits = torch.tensor([[4, 1, 2, 3], [2, 1, 4, 3], [1, 4, 2, 3]]).float()
        logits += 2**23
        ids = torch.tensor([1, 2, 0])
        rows = torch.arange(3)
        expected = logits.log_softmax(-1)
        module = "sglang.srt.layers.logsumexp"
        cases = product(("npu", "cpu", "cuda"), (True, False), (2, 3), (0, 2, 4))
        for device, fast, size, k in cases:
            with self.subTest(device=device, fast=fast, size=size, k=k):
                # Keep arithmetic on CPU while emulating transfer_to_npu's alias.
                states = Mock()
                states.shape = logits.shape
                states.device = SimpleNamespace(type=device)
                states.is_cuda = device != "cpu"
                states.float.return_value = logits
                states.__getitem__ = Mock(side_effect=logits.__getitem__)
                processor = InputLogprobProcessor.__new__(InputLogprobProcessor)
                processor.enable_fast_input_logprobs = fast
                processor.enable_logprobs_chunk = True
                processor.logprobs_chunk_size = size
                borrow = Mock(return_value=False)
                processor._can_borrow_logprob_memory = borrow
                meta = SimpleNamespace(
                    sample_indices_cpu=[2],
                    input_logprob_indices_cpu=rows.tolist(),
                    extend_return_top_logprob=bool(k),
                    extend_token_ids_logprob=False,
                    input_candidate_selectors=None,
                    top_logprobs_nums=[k],
                    extend_logprob_pruned_lens_cpu=[3],
                    extend_input_logprob_token_ids_gpu=ids,
                )
                maximum = logits.amax(-1)
                norm = (maximum, (logits - maximum[:, None]).logsumexp(-1))
                normalizer = Mock(return_value=norm)
                fused = Mock(
                    side_effect=lambda x, n: (
                        *compute_row_log_normalizer(x),
                        *x.topk(n),
                    )
                )
                kernels = SimpleNamespace(
                    row_logsumexp=normalizer,
                    row_logsumexp_topk=fused,
                    FUSED_TOPK_MAX_K=2,
                )
                with (
                    # The mock reports is_cuda=True for NPU, as transfer_to_npu does;
                    # the NPU process flag must be set to match.
                    patch(
                        "sglang.srt.layers.logprob_processor._is_npu", device == "npu"
                    ),
                    patch.dict(sys.modules, {module: kernels}),
                    patch("builtins.__import__", wraps=builtins.__import__) as imports,
                ):
                    actual = compute_row_log_normalizer(states)
                    result, sampled = processor.forward(
                        states,
                        rows[-1:],
                        rows,
                        [0] * 3,
                        None,
                        lambda x, *args, **kwargs: x,
                        meta,
                    )
                cuda = device == "cuda"
                self.assertEqual(normalizer.call_count, int(cuda))
                self.assertEqual(borrow.call_count, int(cuda))
                self.assertEqual(
                    sum(c.args[0] == module for c in imports.call_args_list),
                    int(cuda) + int(cuda and fast),
                )
                self.assertEqual(
                    fused.call_count,
                    (3 + size - 1) // size if cuda and fast and k == 2 else 0,
                )
                torch.testing.assert_close(actual, norm)
                torch.testing.assert_close(sampled, logits[-1:])
                torch.testing.assert_close(result.token_logprobs, expected[rows, ids])
                if k:
                    vals, idx = expected.topk(k)
                    torch.testing.assert_close(
                        torch.cat(result.top_logprobs_val[0]), vals
                    )
                    torch.testing.assert_close(
                        torch.cat(result.top_logprobs_idx[0]), idx.int()
                    )


if __name__ == "__main__":
    unittest.main()
