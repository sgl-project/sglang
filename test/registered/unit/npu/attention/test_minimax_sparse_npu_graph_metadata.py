"""Capture bounds for direct KV page lookup in MiniMax sparse attention."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.minimax_sparse.npu_backend import (
    MiniMaxNPUSparseAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "mode", [ForwardMode.DECODE, ForwardMode.IDLE, ForwardMode.TARGET_VERIFY]
)
@pytest.mark.parametrize("row_width", [16, 17, 19])
def test_capture_uses_complete_kv_pages(mode, row_width):
    backend = object.__new__(MiniMaxNPUSparseAttnBackend)
    backend.max_kv_len = row_width
    backend.page_size = 4
    backend.speculative_num_draft_tokens = 3
    backend._verify_meta_cg = {}
    batch = SimpleNamespace(forward_mode=mode, seq_lens=torch.tensor([1]))

    backend.init_forward_metadata_out_graph(batch, in_capture=True)

    assert backend._max_seqlen_k == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
