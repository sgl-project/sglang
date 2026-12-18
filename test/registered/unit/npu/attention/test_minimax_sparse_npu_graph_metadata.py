"""CPU contracts for MiniMax NPU sparse target-verify graph metadata."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.layers.attention.minimax_sparse import base, npu_backend
from sglang.srt.layers.attention.minimax_sparse.npu_backend import (
    MiniMaxNPUSparseAttnBackend,
)
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _target_verify_mode():
    return SimpleNamespace(
        is_decode_or_idle=lambda: False,
        is_target_verify=lambda: True,
    )


def _backend(row_width=16) -> MiniMaxNPUSparseAttnBackend:
    config = SimpleNamespace(
        sparse_attention_config={
            "sparse_attention_freq": [1],
            "sparse_index_dim": 8,
            "sparse_block_size": 4,
            "sparse_init_block": 1,
            "sparse_local_block": 1,
            "sparse_topk_blocks": 2,
        }
    )
    runner = SimpleNamespace(
        token_to_kv_pool=Mock(spec=MiniMaxSparseKVPool, page_size=4),
        req_to_token_pool=SimpleNamespace(
            row_width=row_width,
            req_to_token=torch.arange(2 * row_width).view(2, row_width),
        ),
        hisparse_coordinator=None,
        server_args=SimpleNamespace(kv_cache_dtype="auto"),
        model_config=SimpleNamespace(hf_config=config),
    )
    # The optional native kernel probes the SoC at import time. Metadata
    # construction and replay only need the result of that probe.
    native_op = (
        "sgl_kernel_npu.operators.attention.flash_decode_bnsd_with_gqa_share_sparse"
    )
    with (
        patch.dict(
            sys.modules,
            {native_op: SimpleNamespace(_get_native_sparse_op=lambda: None)},
        ),
        patch.object(
            base,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=3),
        ),
        patch.object(npu_backend, "check_cuda_graph_backend", return_value=False),
    ):
        return MiniMaxNPUSparseAttnBackend(runner)


def _batch(*, seq_lens=(5, 9), seq_lens_cpu=(8, 12), reqs=(0, 1)):
    return SimpleNamespace(
        forward_mode=_target_verify_mode(),
        positions=torch.tensor([5, 6, 7, 9, 10, 11], dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens_cpu, dtype=torch.int64),
        req_pool_indices=torch.tensor(reqs, dtype=torch.int64),
        extend_seq_lens_cpu=[3, 3],
    )


@pytest.mark.parametrize(
    "seq_lens,seq_lens_cpu",
    [((5, 9), (8, 12)), ((5, 9), (5, 9)), ((8, 12), (8, 12))],
)
def test_verify_uses_causal_positions(seq_lens, seq_lens_cpu):
    backend = _backend()
    batch = _batch(seq_lens=seq_lens, seq_lens_cpu=seq_lens_cpu)

    backend.init_forward_metadata(batch)

    metadata = backend._verify_meta_cg[(2, 3)]
    lengths, requests = backend._verify_queries(batch, 3)
    torch.testing.assert_close(metadata.per_query_seq_lens, lengths)
    torch.testing.assert_close(metadata.per_query_req, requests)
    torch.testing.assert_close(
        metadata.per_query_seq_lens,
        torch.tensor([6, 7, 8, 10, 11, 12], dtype=torch.int32),
    )


@pytest.mark.parametrize("row_width", [16, 17, 19])
def test_verify_capture_uses_complete_pages(row_width):
    backend = _backend(row_width)
    batch = _batch()

    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    backend.init_forward_metadata_in_graph(batch)

    assert backend._max_seqlen_k == 16
    assert backend._verify_meta_cg[(2, 3)].native_bt.shape == (6, 4)


def test_graph_replay_refreshes_verify_metadata_in_place():
    backend = _backend()
    batch = _batch()

    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    backend.init_forward_metadata_in_graph(batch)
    metadata = backend._verify_meta_cg[(2, 3)]
    seq_lens_ptr = metadata.per_query_seq_lens.data_ptr()
    req_ptr = metadata.per_query_req.data_ptr()
    block_table_ptr = metadata.native_bt.data_ptr()

    # The graph buffers already include all three verify tokens.
    batch.positions.copy_(torch.tensor([2, 3, 4, 6, 7, 8]))
    batch.seq_lens.copy_(torch.tensor([5, 9]))
    batch.seq_lens_cpu.copy_(torch.tensor([5, 9]))
    batch.req_pool_indices.copy_(torch.tensor([1, 0]))
    backend.init_forward_metadata_out_graph(batch)

    assert metadata.per_query_seq_lens.data_ptr() == seq_lens_ptr
    assert metadata.per_query_req.data_ptr() == req_ptr
    assert metadata.native_bt.data_ptr() == block_table_ptr
    torch.testing.assert_close(
        metadata.per_query_seq_lens,
        torch.tensor([3, 4, 5, 7, 8, 9], dtype=torch.int32),
    )
    torch.testing.assert_close(
        metadata.per_query_req,
        torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.int64),
    )
    torch.testing.assert_close(
        metadata.native_bt,
        torch.tensor(
            [
                [4, 5, 6, 7],
                [4, 5, 6, 7],
                [4, 5, 6, 7],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
            ],
            dtype=torch.int32,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
