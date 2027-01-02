"""Eager and replay contracts for MiniMax NPU sparse target-verify graph metadata."""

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
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _target_verify_mode():
    return SimpleNamespace(
        is_decode_or_idle=lambda: False,
        is_target_verify=lambda: True,
    )


def _backend(row_width=16, page_size=4, ndt=3) -> MiniMaxNPUSparseAttnBackend:
    config = SimpleNamespace(
        sparse_attention_config={
            "sparse_attention_freq": [1],
            "sparse_index_dim": 8,
            "sparse_block_size": page_size,
            "sparse_init_block": 0,
            "sparse_local_block": 1,
            "sparse_topk_blocks": 2,
        }
    )
    runner = SimpleNamespace(
        token_to_kv_pool=Mock(spec=MiniMaxSparseKVPool, page_size=page_size),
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
            return_value=SimpleNamespace(speculative_num_draft_tokens=ndt),
        ),
        patch.object(npu_backend, "check_cuda_graph_backend", return_value=False),
    ):
        return MiniMaxNPUSparseAttnBackend(runner)


def _batch(*, seq_lens=(5, 9), seq_lens_cpu=(8, 12), reqs=(0, 1)):
    return SimpleNamespace(
        forward_mode=_target_verify_mode(),
        max_seq_len_host=None,
        spec_info=None,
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
    assert metadata.native_bt is None
    lengths, requests = backend._verify_queries(batch, 3)
    torch.testing.assert_close(metadata.per_query_seq_lens, lengths)
    torch.testing.assert_close(metadata.per_query_req, requests)
    torch.testing.assert_close(
        metadata.per_query_seq_lens,
        torch.tensor([6, 7, 8, 10, 11, 12], dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "spec_input_type,cpu,hint",
    [
        (SpecInputType.EAGLE_VERIFY, 128, 132),
        (SpecInputType.EAGLE_VERIFY, 128, 128),
        (SpecInputType.EAGLE_VERIFY, 128, None),
        (SpecInputType.DFLASH_VERIFY, 132, 132),
        (SpecInputType.DFLASH_VERIFY, 132, 128),
        (SpecInputType.DFLASH_VERIFY, 132, None),
    ],
)
def test_verify_crosses_page_in_both_kernels(spec_input_type, cpu, hint):
    backend = _backend(row_width=384, page_size=128, ndt=4)
    batch = _batch(seq_lens=(128,), seq_lens_cpu=(cpu,), reqs=(0,))
    batch.positions = torch.arange(128, 132)
    batch.max_seq_len_host = hint
    batch.extend_seq_lens_cpu = [4]
    batch.spec_info = SimpleNamespace(
        spec_input_type=spec_input_type,
        draft_token_num=4,
    )
    backend.init_forward_metadata(batch)
    metadata = backend._verify_meta_cg[(1, 4)]
    assert metadata.per_query_seq_lens.tolist() == [129, 130, 131, 132]

    indexer = Mock(return_value=(None, torch.zeros(4, 1, 3, dtype=torch.int32)))
    attention = Mock()
    q, kv = torch.zeros(4, 1, 8), torch.zeros(3, 128, 1, 8)
    with patch.dict(
        sys.modules,
        {
            "sgl_kernel_npu.operators.indexer": SimpleNamespace(
                flash_decode_bnsd_with_topk_idx=indexer
            ),
            "sgl_kernel_npu.operators.attention": SimpleNamespace(
                flash_decode_bnsd_with_gqa_share_sparse=attention
            ),
        },
    ):
        backend._forward_npu_triton_verify(
            q, kv, kv, q, kv, None, batch, prefix_lens=None
        )
    assert indexer.call_args.kwargs["max_seqlen"] == 132
    for kernel in (indexer, attention):
        assert kernel.call_args.kwargs["max_num_blocks"] == 2
        assert kernel.call_args.kwargs["seq_lens"].tolist() == [129, 130, 131, 132]


@pytest.mark.parametrize("hint, expected", [(260, 260), (400, 384)])
def test_verify_preserves_larger_host_bound_within_capacity(hint, expected):
    backend = _backend(row_width=384, page_size=128, ndt=4)
    batch = _batch(seq_lens=(128,), seq_lens_cpu=(128,), reqs=(0,))
    batch.max_seq_len_host = hint
    batch.spec_info = SimpleNamespace(
        spec_input_type=SpecInputType.EAGLE_VERIFY,
        draft_token_num=4,
    )

    backend.init_forward_metadata_out_graph(batch)

    assert backend._max_seqlen_k == expected


@pytest.mark.parametrize("row_width", [16, 17, 19])
def test_verify_capture_uses_complete_pages(row_width):
    backend = _backend(row_width)
    batch = _batch()

    backend._native_sparse_ok = True
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    with patch.object(npu_backend, "_native_attn_enabled", return_value=True):
        backend.init_forward_metadata_in_graph(batch)

    assert backend._max_seqlen_k == 16
    assert backend._verify_meta_cg[(2, 3)].native_bt.shape == (6, 4)


@pytest.mark.parametrize("native", [False, True])
def test_eager_verify_builds_only_required_tables(native):
    backend = _backend()
    backend._native_sparse_ok = True
    batch = _batch()
    with (
        patch.object(npu_backend, "_native_attn_enabled", return_value=native),
        patch.object(
            backend,
            "_build_native_block_table",
            wraps=backend._build_native_block_table,
        ) as build,
    ):
        backend.init_forward_metadata(batch)
        backend.init_forward_metadata(batch)
    assert build.call_count == (2 if native else 0)
    native_bt = backend._verify_meta_cg[(2, 3)].native_bt
    if native:
        assert native_bt[:, 0].tolist() == [0, 0, 0, 4, 4, 4]
    else:
        assert native_bt is None


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an Ascend NPU",
)
def test_graph_replay_refreshes_verify_metadata_in_place():
    backend = _backend()
    backend._native_sparse_ok = True
    backend.req_to_token = backend.req_to_token.int().npu()
    batch = _batch()
    batch.positions = batch.positions.npu()
    batch.req_pool_indices = batch.req_pool_indices.npu()

    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    graph = torch.npu.NPUGraph()
    with patch.object(npu_backend, "_native_attn_enabled", return_value=True):
        backend.init_forward_metadata_in_graph(batch)
        with torch.npu.graph(graph):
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
    backend.req_to_token[1, 0] = 32
    backend.init_forward_metadata_out_graph(batch)
    graph.replay()

    assert metadata.per_query_seq_lens.data_ptr() == seq_lens_ptr
    assert metadata.per_query_req.data_ptr() == req_ptr
    assert metadata.native_bt.data_ptr() == block_table_ptr
    torch.testing.assert_close(
        metadata.per_query_seq_lens.cpu(),
        torch.tensor([3, 4, 5, 7, 8, 9], dtype=torch.int32),
    )
    torch.testing.assert_close(
        metadata.per_query_req.cpu(),
        torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.int64),
    )
    torch.testing.assert_close(
        metadata.native_bt.cpu(),
        torch.tensor(
            [
                [8, 5, 6, 7],
                [8, 5, 6, 7],
                [8, 5, 6, 7],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
            ],
            dtype=torch.int32,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
