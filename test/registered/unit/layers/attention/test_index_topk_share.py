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


def _make_dsa_backend(table, seq_lens, *, fused=True, ragged=True, flattened=True):
    flat = (
        torch.cat([table[i, :length] for i, length in enumerate(seq_lens.tolist())])
        if flattened and len(seq_lens) > 0
        else (table.new_empty(0) if flattened else None)
    )
    metadata = SimpleNamespace(
        page_table_1=table,
        page_table_1_flattened=flat,
        indexer_seq_lens_cpu=seq_lens,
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
    return backend


def _capture(
    indices, *, fused=True, ragged=True, flattened=True, select=None, path="mha"
):
    # Two requests share their first two physical slots. Logical index 5 is
    # outside the four-slot physical pool, but maps to the valid physical slot 2.
    table = torch.tensor([[3, 1, 0], [3, 1, 2]], dtype=torch.int32)
    backend = _make_dsa_backend(
        table, torch.tensor([3, 3]), fused=fused, ragged=ragged, flattened=flattened
    )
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


@pytest.mark.parametrize("flattened", [True, False])
def test_cp_interleave_ragged_seed_translates_before_gather(flattened):
    # 2-rank interleave CP, 3 reqs (extend lens [1, 1, 2], 4 tokens):
    # Rank 0 owns tokens 0, 2 (kv lens [2, 3] -> flat len 5); Rank 1 owns 1, 3
    # (kv lens [5, 3] -> flat len 8). Physical slots >= 10 catch double-mapping.
    t0 = torch.tensor([[10, 11, 0], [30, 31, 32]], dtype=torch.int32)
    t1 = torch.tensor([[20, 21, 22, 23, 24], [30, 31, 32, 0, 0]], dtype=torch.int32)
    locals_ = [
        torch.tensor([[1, 0, -1], [4, 2, -1], [-1, -1, -1]], dtype=torch.int32),
        torch.tensor([[4, 0, -1], [7, 5, -1], [-1, -1, -1]], dtype=torch.int32),
    ]
    backends = [
        _make_dsa_backend(t0, torch.tensor([2, 3]), flattened=flattened),
        _make_dsa_backend(t1, torch.tensor([5, 3]), flattened=flattened),
    ]
    translated = [
        b.prepare_mtp_seed_indices(x, ForwardMode.EXTEND)
        for b, x in zip(backends, locals_)
    ]
    select = torch.tensor([0, 1, 3])
    expected = torch.tensor(
        [[11, 10, -1], [24, 20, -1], [32, 30, -1]], dtype=torch.int32
    )

    for rank, (backend, local_topk) in enumerate(zip(backends, locals_)):
        original = local_topk.clone()
        prepare_spy = Mock(wraps=backend.prepare_mtp_seed_indices)
        backend.prepare_mtp_seed_indices = prepare_spy
        capture = torch.full((4, 3), -99, dtype=torch.int32)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reuse_dsa_topk_indices=False,
            spec_info=SimpleNamespace(
                dsa_seed_topk_capture=capture, dsa_seed_topk_select=select
            ),
        )
        sent = []

        def fake_gather(x, _fb, _rank=rank):
            sent.append(x.clone())
            shards = [translated[0][:2], translated[1][:2]]
            shards[_rank] = x[:2]
            return torch.stack(shards, dim=1).reshape(4, -1)

        with (
            patch.object(index_topk_share, "get_attn_backend", return_value=backend),
            patch.object(index_topk_share, "is_cp_active", return_value=True),
            patch.object(
                index_topk_share, "cp_gather_after_forward", side_effect=fake_gather
            ),
        ):
            state = IndexTopKShareState.from_mtp_carry(batch)
            state.update(local_topk)
            assert state.topk_indices is local_topk and not sent
            state.publish()

        assert prepare_spy.call_count == 1 and len(sent) == 1
        torch.testing.assert_close(sent[0], translated[rank])
        torch.testing.assert_close(capture[:-1], expected)
        assert torch.all(capture[-1] == -99)
        torch.testing.assert_close(local_topk, original)


@pytest.mark.parametrize("flattened", [True, False])
def test_prepare_mtp_seed_indices_empty_local_shard(flattened):
    backend = _make_dsa_backend(
        torch.empty((0, 0), dtype=torch.int32),
        torch.tensor([], dtype=torch.int32),
        flattened=flattened,
    )
    empty = torch.empty((0, 3), dtype=torch.int32)
    assert backend.prepare_mtp_seed_indices(empty, ForwardMode.EXTEND).shape == (0, 3)
    padded = torch.full((2, 3), -1, dtype=torch.int32)
    torch.testing.assert_close(
        backend.prepare_mtp_seed_indices(padded, ForwardMode.EXTEND), padded
    )
    with pytest.raises(IndexError):
        backend.prepare_mtp_seed_indices(
            torch.tensor([[0, -1, -1]], dtype=torch.int32), ForwardMode.EXTEND
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
