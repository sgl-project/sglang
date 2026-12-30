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
            scores,
            5,
            sorted=sorted_flag,
            indices_type=torch.int64,
            abort_when_nan_found=False,
        )
    else:
        backend.topk.assert_not_called()
    torch.testing.assert_close(values, expected.values)
    torch.testing.assert_close(indices, expected.indices)


class _FakeNpuTensor(torch.Tensor):
    @property
    def device(self):
        return SimpleNamespace(type="npu")


class _NoCopyTensor(torch.Tensor):
    def contiguous(self, *args, **kwargs):
        raise AssertionError("should not materialize a contiguous copy")


def test_radix_topk_requires_explicit_opt_in_on_npu():
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)
    expected = scores.topk(3, sorted=True)
    fake_npu_scores = scores.as_subclass(_FakeNpuTensor)
    with (
        patch.object(sampling_topk, "_npu_topk") as npu_topk,
        patch.object(sampling_topk, "_flashinfer_top_k", None),
    ):
        values, indices = sampling_topk.radix_topk(fake_npu_scores, 3, sorted=True)
    npu_topk.assert_not_called()
    torch.testing.assert_close(values.as_subclass(torch.Tensor), expected.values)
    torch.testing.assert_close(indices.as_subclass(torch.Tensor), expected.indices)


@pytest.mark.parametrize("bad_version", ["1.0.0", "1.1.0rc1", "1.1.0.dev0"])
def test_deepselect_skipped_on_incompatible_old_version(monkeypatch, bad_version):
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)
    expected = scores.topk(5, sorted=True)

    def _old_topk(input, topk, return_value=True):
        raise AssertionError(f"DeepSelect {bad_version} should not be invoked for FP32")

    old_backend = SimpleNamespace(
        __version__=bad_version,
        get_stride_requirement=lambda: (32, 32),
        topk=_old_topk,
    )
    monkeypatch.setitem(sys.modules, "deep_select", old_backend)
    sampling_topk._get_npu_deep_select.cache_clear()
    try:
        with patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
            return_value=True,
        ):
            values, indices = sampling_topk._npu_topk(scores, 5, sorted=True)
    finally:
        sampling_topk._get_npu_deep_select.cache_clear()
    torch.testing.assert_close(values, expected.values)
    torch.testing.assert_close(indices, expected.indices)


def test_deepselect_materializes_copy_for_strided_or_unaligned_base_view():
    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)

    # Non-unit inner stride (stride(1) == 2) with 32B-aligned vocab (256 * 4B):
    # must materialize a contiguous copy before invoking DeepSelect.
    strided_view = torch.arange(2 * 512, dtype=torch.float32).reshape(2, 512)[:, ::2]
    expected_strided = strided_view.topk(5, sorted=True)
    backend.topk.return_value = expected_strided
    with patch.object(sampling_topk, "_get_npu_deep_select", return_value=backend):
        values, indices = sampling_topk._npu_topk(strided_view, 5, sorted=True)
    backend.topk.assert_called_once()
    passed = backend.topk.call_args.args[0]
    assert passed.is_contiguous() and passed is not strided_view
    torch.testing.assert_close(values, expected_strided.values)
    torch.testing.assert_close(indices, expected_strided.indices)

    # Unit inner stride & 32B-aligned row stride, but 4B-aligned base pointer ([:, 1:257]):
    # must materialize an aligned contiguous copy before invoking DeepSelect.
    backend.topk.reset_mock()
    unaligned_base = torch.arange(2 * 288, dtype=torch.float32).reshape(2, 288)[
        :, 1:257
    ]
    assert unaligned_base.data_ptr() % 32 != 0
    expected_base = unaligned_base.topk(5, sorted=True)
    backend.topk.return_value = expected_base
    with patch.object(sampling_topk, "_get_npu_deep_select", return_value=backend):
        values, indices = sampling_topk._npu_topk(unaligned_base, 5, sorted=True)
    backend.topk.assert_called_once()
    passed = backend.topk.call_args.args[0]
    assert passed.is_contiguous() and passed.data_ptr() % 32 == 0
    torch.testing.assert_close(values, expected_base.values)
    torch.testing.assert_close(indices, expected_base.indices)


def test_deepselect_clamps_nan_sentinel_indices_on_device():
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)
    expected = scores.topk(5, sorted=True)
    raw_val = expected.values.clone()
    raw_val[1].fill_(float("nan"))
    raw_idx = expected.indices.clone()
    raw_idx[1].fill_(0x3F3F3F3F)
    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)
    backend.topk.return_value = (raw_val, raw_idx)
    with patch.object(sampling_topk, "_get_npu_deep_select", return_value=backend):
        values, indices = sampling_topk._npu_topk(scores, 5, sorted=True)
    torch.testing.assert_close(values[0], expected.values[0])
    torch.testing.assert_close(indices[0], expected.indices[0])
    assert torch.isnan(values[1]).all()
    assert ((indices[1] >= 0) & (indices[1] < 256)).all()


def test_deepselect_avoids_copy_on_aligned_view_and_unaligned_fallback():
    backend = Mock()
    backend.get_stride_requirement.return_value = (32, 32)

    # Non-contiguous view with unaligned column count (257 * 4B = 1028B): falls back
    # without calling contiguous() on the score matrix.
    raw_unaligned = torch.arange(2 * 514, dtype=torch.float32).reshape(2, 514)[:, ::2]
    unaligned_view = raw_unaligned.as_subclass(_NoCopyTensor)
    expected_unaligned = raw_unaligned.topk(5, sorted=True)
    with patch.object(sampling_topk, "_get_npu_deep_select", return_value=backend):
        values, indices = sampling_topk._npu_topk(unaligned_view, 5, sorted=True)
    backend.topk.assert_not_called()
    torch.testing.assert_close(
        values.as_subclass(torch.Tensor), expected_unaligned.values
    )
    torch.testing.assert_close(
        indices.as_subclass(torch.Tensor), expected_unaligned.indices
    )

    # Non-contiguous view with unit inner stride and 32B-aligned row stride (288 * 4B):
    # goes directly to DeepSelect without materializing a contiguous copy.
    raw_aligned = torch.arange(2 * 288, dtype=torch.float32).reshape(2, 288)[:, :256]
    aligned_view = raw_aligned.as_subclass(_NoCopyTensor)
    expected_aligned = raw_aligned.topk(5, sorted=True)
    backend.topk.return_value = expected_aligned
    with patch.object(sampling_topk, "_get_npu_deep_select", return_value=backend):
        values, indices = sampling_topk._npu_topk(aligned_view, 5, sorted=True)
    backend.topk.assert_called_once()
    assert backend.topk.call_args.args[0] is aligned_view
    torch.testing.assert_close(values, expected_aligned.values)
    torch.testing.assert_close(indices, expected_aligned.indices)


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
    (
        "vocab_size",
        "greedy",
        "edits_logits",
        "batch_invariant",
        "k",
        "pos_inf_row",
        "expect_deepselect",
    ),
    [
        pytest.param(129280, True, False, False, 5, None, True, id="greedy-top5"),
        pytest.param(
            129280, True, False, False, 5, 2, True, id="greedy-top5-pos-inf-row"
        ),
        pytest.param(129281, True, False, False, 5, None, False, id="unaligned-rows"),
        pytest.param(129280, False, False, False, 5, None, False, id="sampling"),
        pytest.param(129280, True, False, False, 3, None, False, id="other-k"),
        pytest.param(
            129280, True, True, False, 5, None, False, id="masked-grammar-all-neg-inf"
        ),
        pytest.param(129280, True, False, True, 5, None, False, id="batch-invariant"),
    ],
)
def test_spec_top_logprobs(
    vocab_size, greedy, edits_logits, batch_invariant, k, pos_inf_row, expect_deepselect
):
    pytest.importorskip("torch_npu")
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        pytest.skip("requires NPU Arch35")
    deep_select = pytest.importorskip("deep_select")
    sampling_topk._get_npu_deep_select.cache_clear()
    if sampling_topk._get_npu_deep_select() is None:
        pytest.skip("requires DeepSelect >= 1.1.0 with FP32 topk support")
    from sglang.srt.layers import logprob_processor
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.layers.logprob_processor import compute_spec_logprobs
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    batch_size, width = 8, 4
    rows = batch_size * width
    # Give each verify row five distinct winners so a stride or row mix-up is visible.
    offsets = torch.tensor([0, vocab_size - 1, 32, 96, 256])
    ids = (torch.arange(rows)[:, None] + offsets) % vocab_size
    logits = torch.full((rows, vocab_size), -16.0)
    scores = torch.arange(5, 0, -1, dtype=torch.float32)
    logits.scatter_(1, ids, scores.expand(rows, -1))
    if edits_logits:
        # Fully masked row becomes NaN after log_softmax; must stay on torch.topk.
        logits[0].fill_(float("-inf"))
    if pos_inf_row is not None:
        # Single +inf with edits_logits=False also yields an all-NaN log_softmax row;
        # DeepSelect must neither trap nor leak its 0x3F3F3F3F sentinel ID.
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
        patch.object(deep_select, "topk", wraps=deep_select.topk) as select,
    ):
        compute_spec_logprobs(batch, output, logits, predict.to("npu"), width=width)
    if expect_deepselect:
        select.assert_called_once()
        assert select.call_args.args[1] == k
    else:
        select.assert_not_called()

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
