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


@pytest.mark.parametrize("flattened", [True, False])
def test_cp_interleave_ragged_seed_translates_before_gather_and_empty_shard(flattened):
    from types import MethodType

    i32 = lambda v: torch.tensor(v, dtype=torch.int32)
    gm = Mock(return_value=TopkTransformMethod.RAGGED)

    def _mk(t, lens):
        fl = (torch.cat([t[i, :n] for i, n in enumerate(lens)]) if lens else i32([])) if flattened else None  # fmt: skip
        md = SimpleNamespace(page_table_1=t, page_table_1_flattened=fl, indexer_seq_lens_cpu=i32(lens))  # fmt: skip
        b = SimpleNamespace(use_fused_topk=True, get_topk_transform_method=gm, forward_metadata=md)  # fmt: skip
        b.resolve = lambda _: b
        b.prepare_mtp_seed_indices = MethodType(DeepseekSparseAttnBackend.prepare_mtp_seed_indices, b)  # fmt: skip
        return b

    bs = [_mk(i32([[10, 11, 0], [30, 31, 32]]), [2, 3]), _mk(i32([[20, 21, 22, 23, 24], [30, 31, 32, 0, 0]]), [5, 3])]  # fmt: skip
    ls = [i32([[1, 0, -1], [4, 2, -1], [-1, -1, -1]]), i32([[4, 0, -1], [7, 5, -1], [-1, -1, -1]])]  # fmt: skip
    tr = [b.prepare_mtp_seed_indices(x, ForwardMode.EXTEND) for b, x in zip(bs, ls)]
    for r, (b, lk) in enumerate(zip(bs, ls)):
        cap, sent = torch.full((4, 3), -99, dtype=torch.int32), []
        si = SimpleNamespace(dsa_seed_topk_capture=cap, dsa_seed_topk_select=i32([0, 1, 3]).long())  # fmt: skip
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, reuse_dsa_topk_indices=False, spec_info=si)  # fmt: skip
        g = lambda x, _f, r=r: sent.append(x.clone()) or torch.stack([x[:2] if i == r else tr[i][:2] for i in (0, 1)], 1).reshape(4, -1)  # fmt: skip
        with patch.object(index_topk_share, "get_attn_backend", lambda: b), patch.object(index_topk_share, "is_cp_active", lambda _: True), patch.object(index_topk_share, "cp_gather_after_forward", g):  # fmt: skip
            st = IndexTopKShareState.from_mtp_carry(fb)
            st.update(lk)
            assert not sent
            st.publish()
        torch.testing.assert_close(sent[0], tr[r])
        torch.testing.assert_close(cap[:-1], i32([[11, 10, -1], [24, 20, -1], [32, 30, -1]]))  # fmt: skip
    eb, pad = _mk(torch.empty((0, 0), dtype=torch.int32), []), torch.full((2, 3), -1, dtype=torch.int32)  # fmt: skip
    assert eb.prepare_mtp_seed_indices(torch.empty((0, 3), dtype=torch.int32), ForwardMode.EXTEND).shape == (0, 3)  # fmt: skip
    torch.testing.assert_close(eb.prepare_mtp_seed_indices(pad, ForwardMode.EXTEND), pad)  # fmt: skip
    with pytest.raises(IndexError):
        eb.prepare_mtp_seed_indices(i32([[0, -1, -1]]), ForwardMode.EXTEND)


def test_own_chain_draft_disables_mtp_seed_reuse_across_page_boundary():
    from sglang.srt.configs.glm5_next import Glm5NextConfig
    from sglang.srt.disaggregation.utils import get_dsa_seed_metadata_dim
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.speculative import eagle_draft_extend
    from sglang.srt.speculative.standalone_worker_v2 import StandaloneWorkerV2

    cfg = Glm5NextConfig(index_topk=65, index_share_for_mtp_iteration=True, index_kpool=1)  # fmt: skip
    cfg.architectures = ["Glm5NextForConditionalGenerationNextN"]
    dr, sw = SimpleNamespace(model_config=SimpleNamespace(hf_config=cfg)), SimpleNamespace(topk=1)  # fmt: skip
    sw.draft_runner = dr
    with patch.object(eagle_draft_extend, "_is_mlu", False):
        st = eagle_draft_extend.init_dsa_index_share_state(dr, topk=1)
    StandaloneWorkerV2._init_dsa_index_share_state(sw)
    assert (st.enabled, st.seed_from_draft_extend, st.seed_topk_width, get_dsa_seed_metadata_dim(cfg), sw.index_share_for_mtp_iteration) == (False, False, None, 0, False)  # fmt: skip
    fb = _batch(reuse=False, carried=torch.cat((torch.arange(64, dtype=torch.int32), torch.tensor([-1], dtype=torch.int32))).view(1, 65))  # fmt: skip
    with IndexTopKShareState.mtp_iteration(fb, enabled=st.enabled, keep_carry_seed=st.seed_from_draft_extend):  # fmt: skip
        assert IndexTopKShareState.from_mtp_carry(fb).topk_indices is None
    seq65, pt1 = torch.tensor([65], dtype=torch.int32), torch.arange(128, dtype=torch.int32).view(1, 128)  # fmt: skip
    amd = SimpleNamespace(real_page_table=pt1, page_table_1=pt1, dsa_seqlens_expanded=seq65, cu_seqlens_q=None, topk_indices_offset=None)  # fmt: skip
    im = DSAIndexerMetadata(amd, TopkTransformMethod.PAGED, DSATopKBackend("torch"), force_unfused_topk=True)  # fmt: skip
    lg = torch.arange(128, dtype=torch.float32).view(1, 128)
    lg[0, 65:] = float("-inf")
    with envs.SGLANG_DSA_FUSE_TOPK.override(False):
        eager, graph = im.topk_transform(lg, 65), im.topk_transform(lg, 65, ke_offset=seq65, row_slice=slice(0, 1))  # fmt: skip
    assert torch.equal(eager, graph) and set(eager[0].tolist()) == set(range(65))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
