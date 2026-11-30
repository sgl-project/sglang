from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize("has_host_mirror", [False, True])
def test_prefill_uses_host_cumulative_query_lengths(has_host_mirror):
    from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
        DeepseekV4AscendAttnBackend,
    )

    expected_offsets = [0, 0, 5, 7]
    copies = []

    class CountHostCopies(torch.Tensor):
        def cpu(self, *args, **kwargs):
            copies.append(True)
            return self.as_subclass(torch.Tensor).cpu(*args, **kwargs)

    host_lengths = torch.tensor(expected_offsets, dtype=torch.int64)
    fm = SimpleNamespace(
        actual_seq_lengths_q_pa=host_lengths.clone().as_subclass(CountHostCopies)
    )
    if has_host_mirror:
        fm.actual_seq_lengths_q_pa_cpu = host_lengths
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.forward_metadata = fm
    batch = SimpleNamespace(
        batch_size=3,
        seq_lens=torch.tensor([15, 60, 102]),
        extend_prefix_lens=None,
        extend_prefix_lens_cpu=[15, 55, 100],
    )

    offsets, prefix = backend._build_seq_metadata_prefill(batch)

    assert len(copies) == (0 if has_host_mirror else 1)
    assert offsets == expected_offsets
    assert prefix == [15, 55, 100]
    assert fm.dsv4_max_input_capacity == 5
    torch.testing.assert_close(fm.start_pos, torch.tensor(prefix, dtype=torch.int32))
    torch.testing.assert_close(
        fm.seqused.as_subclass(torch.Tensor), torch.tensor([0, 5, 2], dtype=torch.int32)
    )
