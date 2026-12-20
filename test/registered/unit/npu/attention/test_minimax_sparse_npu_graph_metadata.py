"""Graph metadata for MiniMax sparse attention on NPU."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.minimax_sparse.npu_backend import (
    MiniMaxNPUSparseAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _backend(row_width):
    backend = object.__new__(MiniMaxNPUSparseAttnBackend)
    backend.max_kv_len = row_width
    backend.page_size = 4
    backend.speculative_num_draft_tokens = 3
    backend._verify_meta_cg = {}
    return backend


@pytest.mark.parametrize(
    "mode", [ForwardMode.DECODE, ForwardMode.IDLE, ForwardMode.TARGET_VERIFY]
)
@pytest.mark.parametrize("row_width", [16, 17, 19])
def test_capture_uses_complete_kv_pages(mode, row_width):
    backend = _backend(row_width)
    batch = SimpleNamespace(forward_mode=mode, seq_lens=torch.tensor([1]))

    backend.init_forward_metadata_out_graph(batch, in_capture=True)

    assert backend._max_seqlen_k == 16


def test_verify_metadata_tracks_lengths_and_request_order():
    backend = _backend(16)
    backend.req_to_token = torch.arange(32, dtype=torch.int32).view(2, 16)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        seq_lens=torch.tensor([8, 12]),
        req_pool_indices=torch.tensor([0, 1]),
    )
    backend.init_forward_metadata_in_graph(batch)
    metadata = backend._verify_meta_cg[(2, 3)]
    assert metadata.per_query_seq_lens.tolist() == [6, 7, 8, 10, 11, 12]
    assert metadata.per_query_req.tolist() == [0, 0, 0, 1, 1, 1]

    batch.seq_lens = batch.seq_lens_cpu = torch.tensor([5, 9])
    batch.req_pool_indices = torch.tensor([1, 0])
    backend.init_forward_metadata_out_graph(batch)
    assert metadata.per_query_seq_lens.tolist() == [3, 4, 5, 7, 8, 9]
    assert metadata.per_query_req.tolist() == [1, 1, 1, 0, 0, 0]
    assert metadata.native_bt.tolist() == [[4, 5, 6, 7]] * 3 + [[0, 1, 2, 3]] * 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
