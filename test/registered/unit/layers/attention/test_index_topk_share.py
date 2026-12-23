import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.layers.attention import index_topk_share
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.cp import interleave
from sglang.srt.layers.cp.seed_rows import gather_seed_rows
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _batch(
    reuse: bool, carried, *, is_extend: bool = False, seed_buf=None, seed_select=None
) -> SimpleNamespace:
    return SimpleNamespace(
        reuse_dsa_topk_indices=reuse,
        forward_mode=ForwardMode.DRAFT_EXTEND_V2 if is_extend else ForwardMode.DECODE,
        spec_info=SimpleNamespace(
            dsa_topk_indices=carried,
            dsa_seed_topk_capture=seed_buf,
            dsa_seed_topk_select=seed_select,
        ),
    )


def test_mtp_carry_reads_and_publishes_when_reuse_enabled():
    batch = _batch(reuse=True, carried="old")
    state = IndexTopKShareState.from_mtp_carry(batch)

    assert state.topk_indices == "old"
    state.update("new")
    state.publish()

    assert state.topk_indices == "new"
    assert batch.spec_info.dsa_topk_indices == "new"


def test_publish_captures_draft_extend_seed():
    seed_buf = torch.zeros(2, 3, dtype=torch.int64)
    batch = _batch(reuse=False, carried=None, is_extend=True, seed_buf=seed_buf)
    state = IndexTopKShareState.from_mtp_carry(batch)

    assert state.should_publish
    state.update(torch.arange(12, dtype=torch.int64).view(4, 3))
    with patch.object(
        index_topk_share, "get_attn_backend", return_value=AttentionBackend()
    ):
        state.publish()

    assert torch.equal(seed_buf, torch.arange(6, dtype=torch.int64).view(2, 3))
    assert batch.spec_info.dsa_topk_indices is None


def test_mtp_iteration_clears_batch_state():
    batch = _batch(reuse=False, carried="stale")

    with IndexTopKShareState.mtp_iteration(batch) as state:
        assert state is not None
        assert batch.reuse_dsa_topk_indices
        assert batch.spec_info.dsa_topk_indices is None
        batch.spec_info.dsa_topk_indices = "draft-topk"

    assert not batch.reuse_dsa_topk_indices
    assert batch.spec_info.dsa_topk_indices is None


def test_mtp_iteration_clears_batch_state_on_exception():
    batch = _batch(reuse=False, carried=None)

    with pytest.raises(RuntimeError, match="draft step blew up"):
        with IndexTopKShareState.mtp_iteration(batch):
            batch.spec_info.dsa_topk_indices = "draft-topk"
            raise RuntimeError("draft step blew up")

    assert not batch.reuse_dsa_topk_indices
    assert batch.spec_info.dsa_topk_indices is None


def _capture(
    indices, *, fused=True, ragged=True, flattened=True, select=None, path="mha"
):
    # Two requests share their first two physical slots. Logical index 5 is
    # outside the four-slot physical pool, but maps to the valid physical slot 2.
    table = torch.tensor([[3, 1, 0], [3, 1, 2]], dtype=torch.int32)
    metadata = SimpleNamespace(
        page_table_1=table,
        page_table_1_flattened=table.flatten() if flattened else None,
        indexer_seq_lens_cpu=torch.tensor([3, 3]),
    )
    # Exercise the real seed export method without initializing GPU resources.
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend.use_fused_topk = fused
    backend.get_topk_transform_method = Mock(
        return_value=TopkTransformMethod.RAGGED if ragged else TopkTransformMethod.PAGED
    )
    backend.forward_metadata = metadata
    rows = len(indices) if select is None else len(select)
    capture = torch.full((rows + 1, indices.shape[1]), -99, dtype=torch.int32)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reuse_dsa_topk_indices=False,
        spec_info=SimpleNamespace(
            dsa_seed_topk_capture=capture,
            dsa_seed_topk_select=select,
        ),
    )
    with patch.object(index_topk_share, "get_attn_backend", return_value=backend):
        if path == "mha":
            indexer = Mock(return_value=indices)
            forward_mha.forward_dsa_indexer_for_mha(
                indexer,
                hidden_states=None,
                q_lora=None,
                positions=None,
                forward_batch=batch,
            )
            assert indexer.call_args.kwargs["return_indices"]
        else:
            # Long prefills take sparse MLA and export through publish().
            state = IndexTopKShareState.from_mtp_carry(batch)
            state.update(indices)
            state.publish()
    assert torch.all(capture[-1] == -99)
    return capture[:-1]


@pytest.mark.parametrize("path", ["mha", "publish"])
@pytest.mark.parametrize("flattened", [True, False])
@pytest.mark.parametrize("select", [None, torch.tensor([2, 0])])
def test_ragged_seed_maps_shared_prefix_and_preserves_padding(flattened, select, path):
    """Export physical slots, even when shared prefixes make ragged offsets larger."""
    indices = torch.tensor([[0, 2, -1], [3, 4, -1], [5, 1, -1]], dtype=torch.int32)
    original = indices.clone()
    expected = torch.tensor([[3, 0, -1], [3, 1, -1], [2, 1, -1]], dtype=torch.int32)
    if select is not None:
        expected = expected[select]
    actual = _capture(indices, flattened=flattened, select=select, path=path)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(indices, original)


@pytest.mark.parametrize("path", ["mha", "publish"])
@pytest.mark.parametrize("fused,ragged", [(True, False), (False, True), (False, False)])
def test_paged_and_unfused_seed_contracts_are_preserved(fused, ragged, path):
    indices = torch.tensor([[2, 0, -1], [1, 2, -1]], dtype=torch.int32)
    actual = _capture(indices, fused=fused, ragged=ragged, path=path)
    torch.testing.assert_close(actual, indices)


@pytest.mark.parametrize("path", ["mha", "publish"])
@pytest.mark.parametrize("invalid", [-2, 6])
def test_invalid_ragged_indices_are_not_clamped(invalid, path):
    with pytest.raises((IndexError, RuntimeError)):
        _capture(torch.tensor([[invalid, -1]], dtype=torch.int32), path=path)


@pytest.mark.parametrize("size", [2, 4, 16])
def test_interleave_seed_only_gathers_candidates(size):
    source = torch.arange(32 * size * 5).view(-1, 5)
    select = torch.tensor([1, 12, 12, 31, -1])
    for rank in range(size):

        def gather(rows):
            offsets = select.remainder(len(source)) // size
            assert torch.equal(rows, source[rank::size][offsets])
            return torch.cat([source[r::size][offsets] for r in range(size)])

        result = gather_seed_rows(source[rank::size], select, size, gather)
        assert torch.equal(result, source[select])


def test_publish_nextn_preserves_carry_and_selected_seed():
    buf = torch.zeros(2, 3, dtype=torch.int32)
    batch = _batch(
        True, None, is_extend=True, seed_buf=buf, seed_select=torch.tensor([1, 3])
    )
    state = IndexTopKShareState.from_mtp_carry(batch)
    rows = torch.arange(12, dtype=torch.int32).view(4, 3)
    with patch.object(
        index_topk_share, "get_attn_backend", return_value=AttentionBackend()
    ):
        state.publish_nextn(rows)
    assert batch.spec_info.dsa_topk_indices is rows
    assert torch.equal(buf, rows[[1, 3]])


@pytest.mark.parametrize(
    "total,local_rows,expect_compact",
    [(16, 8, True), (15, 8, False), (16, 9, False)],
    ids=["dense", "ragged", "padded-shard"],
)
def test_publish_nextn_selects_dense_interleave_only(total, local_rows, expect_compact):
    # Simulate the NPU device tag on CPU. Rank 0 owns even rows.
    padded = torch.arange(local_rows * 2 * 3, dtype=torch.int32).view(-1, 3)
    source = padded[:total]
    local = padded[::2]
    # -1 must select the last logical row, even when each shard has padding.
    select = torch.tensor([1, 8, -1])
    shard = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        shape=local.shape,
        index_select=local.index_select,
    )
    buf = torch.empty(3, 3, dtype=source.dtype)
    batch = _batch(False, None, is_extend=True, seed_buf=buf, seed_select=select)
    batch.forward_mode = ForwardMode.EXTEND
    batch.attn_cp_metadata = interleave.InterleaveCPStrategy(2).build_metadata(
        total, [2, 7, total - 9]
    )

    def gather(rows):
        offsets = select.remainder(local_rows * 2) // 2
        assert torch.equal(rows, local[offsets])
        return torch.cat([rows, padded[1::2][offsets]])

    with (
        patch.object(index_topk_share, "is_cp_active", return_value=True),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(attn_cp_size=2),
        ),
        patch.object(
            interleave, "attn_cp_interleave_gather", side_effect=gather
        ) as compact,
        patch.object(
            index_topk_share, "cp_gather_after_forward", return_value=source
        ) as full,
        patch.object(
            index_topk_share, "get_attn_backend", return_value=AttentionBackend()
        ),
    ):
        IndexTopKShareState.from_mtp_carry(batch).publish_nextn(shard)

    assert torch.equal(buf, source[select])
    expected_calls = (1, 0) if expect_compact else (0, 1)
    assert (compact.call_count, full.call_count) == expected_calls


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
