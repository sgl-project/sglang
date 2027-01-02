"""Integration tests for NPU greedy speculative Top-5 logprobs wiring."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.sampling import topk as sampling_topk
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class _FakeNpuTensor(torch.Tensor):
    @property
    def device(self):
        return SimpleNamespace(type="npu")


def test_radix_topk_requires_explicit_opt_in_on_npu():
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)
    expected = scores.topk(3, sorted=True)
    fake_npu_scores = scores.as_subclass(_FakeNpuTensor)
    with (
        patch.object(sampling_topk, "_get_npu_radix_topk") as get_npu_op,
        patch.object(sampling_topk, "_flashinfer_top_k", None),
    ):
        values, indices = sampling_topk.radix_topk(fake_npu_scores, 3, sorted=True)
    get_npu_op.assert_not_called()
    torch.testing.assert_close(values.as_subclass(torch.Tensor), expected.values)
    torch.testing.assert_close(indices.as_subclass(torch.Tensor), expected.indices)


def test_radix_topk_falls_back_when_sgl_kernel_npu_op_unavailable():
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)
    expected = scores.topk(5, sorted=True)
    fake_npu_scores = scores.as_subclass(_FakeNpuTensor)
    with (
        patch.object(sampling_topk, "_get_npu_radix_topk", return_value=None),
        patch.object(sampling_topk, "_flashinfer_top_k", None),
    ):
        values, indices = sampling_topk.radix_topk(
            fake_npu_scores, 5, sorted=True, use_npu_kernel=True
        )
    torch.testing.assert_close(values.as_subclass(torch.Tensor), expected.values)
    torch.testing.assert_close(indices.as_subclass(torch.Tensor), expected.indices)


@pytest.mark.parametrize(
    (
        "vocab_size",
        "greedy",
        "edits_logits",
        "batch_invariant",
        "k",
        "pos_inf_row",
        "expect_npu_kernel",
    ),
    [
        pytest.param(129280, True, False, False, 5, None, True, id="greedy-top5"),
        pytest.param(
            129280, True, False, False, 5, 2, True, id="greedy-top5-pos-inf-row"
        ),
        pytest.param(129280, False, False, False, 5, None, False, id="sampling"),
        pytest.param(129280, True, False, False, 3, None, False, id="other-k"),
        pytest.param(
            129280, True, True, False, 5, None, False, id="masked-grammar-all-neg-inf"
        ),
        pytest.param(129280, True, False, True, 5, None, False, id="batch-invariant"),
    ],
)
def test_spec_top_logprobs(
    vocab_size,
    greedy,
    edits_logits,
    batch_invariant,
    k,
    pos_inf_row,
    expect_npu_kernel,
):
    pytest.importorskip("torch_npu")
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        pytest.skip("requires NPU arch35")
    sampling_topk._get_npu_radix_topk.cache_clear()
    npu_op = sampling_topk._get_npu_radix_topk()
    if npu_op is None:
        pytest.skip("requires sgl_kernel_npu.operators.sample.radix_topk")

    from sglang.srt.layers import logprob_processor
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.layers.logprob_processor import compute_spec_logprobs
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    batch_size, width = 8, 4
    rows = batch_size * width
    offsets = torch.tensor([0, vocab_size - 1, 32, 96, 256])
    ids = (torch.arange(rows)[:, None] + offsets) % vocab_size
    logits = torch.full((rows, vocab_size), -16.0)
    scores = torch.arange(5, 0, -1, dtype=torch.float32)
    logits.scatter_(1, ids, scores.expand(rows, -1))
    if edits_logits:
        logits[0].fill_(float("-inf"))
    if pos_inf_row is not None:
        logits[pos_inf_row, 7] = float("inf")
    logits = logits.to("npu")
    predict = ids[:, 1].contiguous()
    batch = SimpleNamespace(
        seq_lens=[131072] * batch_size,
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(all_greedy=greedy, grammar=edits_logits),
            temperatures=torch.ones((batch_size, 1), device="npu"),
        ),
        top_logprobs_nums=[k] * batch_size,
        token_ids_logprobs=None,
    )
    output = LogitsProcessorOutput(next_token_logits=logits)

    with (
        patch.object(
            logprob_processor,
            "is_batch_invariant_mode_enabled",
            return_value=batch_invariant,
        ),
        patch.object(
            sampling_topk,
            "_get_npu_radix_topk",
            return_value=lambda *a, **kw: (called.append(a[1]), npu_op(*a, **kw))[1],
        ),
    ):
        called = []
        compute_spec_logprobs(batch, output, logits, predict.to("npu"), width=width)
    if expect_npu_kernel:
        assert called == [k]
    else:
        assert called == []

    logprobs = torch.log_softmax(logits, dim=-1).cpu()
    logprobs.clamp_(min=torch.finfo(logprobs.dtype).min)
    values, indices = logprobs.topk(k, dim=-1)
    top_idx = output.next_token_top_logprobs_idx.cpu()
    top_val = output.next_token_top_logprobs_val.cpu()
    nan_row = 0 if edits_logits else pos_inf_row
    if nan_row is not None:
        assert torch.isnan(top_val[nan_row]).all()
        assert ((top_idx[nan_row] >= 0) & (top_idx[nan_row] < vocab_size)).all()
        keep = [r for r in range(rows) if r != nan_row]
        torch.testing.assert_close(top_idx[keep], indices[keep])
        torch.testing.assert_close(top_val[keep], values[keep])
    else:
        torch.testing.assert_close(top_idx, indices)
        torch.testing.assert_close(top_val, values)
    torch.testing.assert_close(
        output.next_token_logprobs.cpu(),
        logprobs.gather(1, predict[:, None]).reshape(batch_size, width),
        equal_nan=True,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
