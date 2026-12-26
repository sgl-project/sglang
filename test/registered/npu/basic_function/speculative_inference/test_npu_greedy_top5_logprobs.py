import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.kernels.ops.sampling import topk as sampling_topk
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    ("vocab_size", "installed", "sorted_flag", "use_kernel"),
    [
        (256, True, True, True),
        (256, True, False, True),
        (257, True, True, False),
        (256, False, True, False),
    ],
)
def test_deepselect_dispatch_on_cpu(vocab_size, installed, sorted_flag, use_kernel):
    scores = torch.arange(2 * vocab_size, dtype=torch.float32).reshape(2, vocab_size)
    expected = scores.topk(5, sorted=sorted_flag)
    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)
    backend.topk.return_value = expected
    with patch.object(
        sampling_topk,
        "_get_npu_deep_select",
        return_value=backend if installed else None,
    ):
        values, indices = sampling_topk._npu_topk(scores, 5, sorted=sorted_flag)
    if use_kernel:
        backend.topk.assert_called_once_with(
            scores, 5, sorted=sorted_flag, indices_type=torch.int64
        )
    else:
        backend.topk.assert_not_called()
    torch.testing.assert_close(values, expected.values)
    torch.testing.assert_close(indices, expected.indices)


def test_deepselect_skipped_on_non_arch35_npu(monkeypatch):
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)
    expected = scores.topk(5, sorted=True)
    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)
    monkeypatch.setitem(sys.modules, "deep_select", backend)
    sampling_topk._get_npu_deep_select.cache_clear()
    try:
        with patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
            return_value=False,
        ):
            values, indices = sampling_topk._npu_topk(scores, 5, sorted=True)
    finally:
        sampling_topk._get_npu_deep_select.cache_clear()
    backend.topk.assert_not_called()
    torch.testing.assert_close(values, expected.values)
    torch.testing.assert_close(indices, expected.indices)


@pytest.mark.parametrize(
    ("vocab_size", "greedy", "k", "expect_deepselect"),
    [
        pytest.param(129280, True, 5, True, id="greedy-top5"),
        pytest.param(129281, True, 5, False, id="unaligned-rows"),
        pytest.param(129280, False, 5, False, id="sampling"),
        pytest.param(129280, True, 3, False, id="other-k"),
    ],
)
def test_spec_top_logprobs(vocab_size, greedy, k, expect_deepselect):
    pytest.importorskip("torch_npu")
    from sglang.srt.hardware_backend.npu.utils import is_ascend_950

    if not is_ascend_950():
        pytest.skip("requires Ascend 950")
    deep_select = pytest.importorskip("deep_select")
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.layers.logprob_processor import compute_spec_logprobs

    batch_size, width = 8, 4
    rows = batch_size * width
    # Give each verify row five distinct winners so a stride or row mix-up is visible.
    offsets = torch.tensor([0, vocab_size - 1, 32, 96, 256])
    ids = (torch.arange(rows)[:, None] + offsets) % vocab_size
    logits = torch.full((rows, vocab_size), -16.0)
    scores = torch.arange(5, 0, -1, dtype=torch.float32)
    logits.scatter_(1, ids, scores.expand(rows, -1))
    logits = logits.to("npu")
    predict = ids[:, 1].contiguous()
    batch = SimpleNamespace(
        seq_lens=[131072] * batch_size,
        sampling_info=SimpleNamespace(
            facts=SimpleNamespace(all_greedy=greedy),
            temperatures=torch.ones((batch_size, 1), device="npu"),
        ),
        top_logprobs_nums=[k] * batch_size,
        token_ids_logprobs=None,
    )
    output = LogitsProcessorOutput(next_token_logits=logits)

    with patch.object(deep_select, "topk", wraps=deep_select.topk) as select:
        compute_spec_logprobs(
            batch, output, logits, predict.to("npu"), width=width
        )
    if expect_deepselect:
        select.assert_called_once()
        assert select.call_args.args[1] == k
    else:
        select.assert_not_called()

    logprobs = torch.log_softmax(logits, dim=-1).cpu()
    values, indices = logprobs.topk(k, dim=-1)
    torch.testing.assert_close(output.next_token_top_logprobs_idx.cpu(), indices)
    torch.testing.assert_close(output.next_token_top_logprobs_val.cpu(), values)
    torch.testing.assert_close(
        output.next_token_logprobs.cpu(),
        logprobs.gather(1, predict[:, None]).reshape(batch_size, width),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
