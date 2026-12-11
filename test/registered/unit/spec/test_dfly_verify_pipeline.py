from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dfly
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dfly_glm53, dfly_worker_v2
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dfly_utils import DFlyRequestState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize("standalone", [False, True])
def test_dfly_reads_block_size_from_the_selected_checkpoint(monkeypatch, standalone):
    args = ServerArgs(
        model_path="target",
        device="cuda",
        revision="target-rev",
        speculative_algorithm="DFLY",
        speculative_draft_model_path="draft" if standalone else None,
        speculative_draft_model_revision="draft-rev" if standalone else None,
    )
    arch = (
        "Glm5NextForConditionalGeneration"
        if standalone
        else "HYV4FlashForConditionalGeneration"
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[arch])
    )

    # Use different sizes to detect accidental reads from the target.
    def get_config(path, *, revision, **_):
        if standalone:
            assert (path, revision) == ("draft", "draft-rev")
            return SimpleNamespace(dflash_config={"block_size": 6})
        assert (path, revision) == ("target", "target-rev")
        return SimpleNamespace(dfly_block_size=8)

    monkeypatch.setattr("sglang.srt.hf_transformers.get_config", get_config)
    _handle_dfly(args)
    assert resolution_result(args, "speculative_num_draft_tokens") == (
        6 if standalone else 8
    )


def test_dfly_rejects_an_external_draft_for_hunyuan():
    args = ServerArgs(
        model_path="target",
        device="cuda",
        speculative_algorithm="DFLY",
        speculative_draft_model_path="draft",
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["HYV4FlashForConditionalGeneration"])
    )
    with pytest.raises(ValueError, match="external DFLY draft"):
        _handle_dfly(args)


def test_glm_dfly_loads_at_the_selected_revision_and_binds_target_weights(monkeypatch):
    config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["DFlyGlm53DraftModel"])
    )
    build_config = Mock(return_value=config)
    monkeypatch.setattr(dfly_glm53.ModelConfig, "from_server_args", build_config)
    monkeypatch.setattr(
        dfly_glm53,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_draft_model_path="draft",
            speculative_draft_model_revision="draft-rev",
            speculative_draft_load_format="safetensors",
        ),
    )
    monkeypatch.setattr(dfly_glm53, "get_parallel", lambda: SimpleNamespace(tp_rank=1))
    load_config = object()
    monkeypatch.setattr(dfly_glm53, "build_load_config", Mock(return_value=load_config))
    monkeypatch.setattr(dfly_glm53, "draft_model_build_scope", nullcontext)
    draft = Mock(spec=dfly_glm53.DFlyGlm53DraftModel)
    load = Mock(return_value=draft)
    monkeypatch.setattr(dfly_glm53, "load_srt_model", load)
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=object()), lm_head=object()
    )
    runner = SimpleNamespace(
        model=target, model_config=SimpleNamespace(context_len=4096), device="cpu"
    )
    args = object()

    assert dfly_glm53.load_glm53_dfly_draft(args, runner) is draft

    build_config.assert_called_once_with(
        args,
        model_path="draft",
        model_revision="draft-rev",
        is_draft_model=True,
        context_length=4096,
    )
    assert load.call_args.kwargs["load_config"] is load_config
    assert dfly_glm53.build_load_config.call_args.kwargs["tp_rank"] == 1
    draft.bind_target.assert_called_once_with(target.model.embed_tokens, target.lm_head)
    draft.bind_target_cache.assert_called_once_with(target.model)
    assert target.dfly is draft


@pytest.mark.parametrize("standalone", [False, True])
def test_dfly_worker_binds_draft_buffers_via_scheduler_interface(
    monkeypatch, standalone
):
    config = SimpleNamespace(
        block_size=6,
        num_layers=1,
        target_index_topk=3,
        target_index_layers=(0,),
        draft_index_topk=9,
    )
    draft = SimpleNamespace(dfly_config=config, bind_buffers=Mock())
    indexer = SimpleNamespace()
    target = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))]
        ),
        dfly=None if standalone else draft,
    )
    runner = SimpleNamespace(
        model=target,
        device=torch.device("cpu"),
        dtype=torch.float32,
        model_config=SimpleNamespace(hidden_size=4),
    )
    load = Mock(return_value=draft)
    monkeypatch.setattr(dfly_glm53, "load_glm53_dfly_draft", load)
    monkeypatch.setattr(
        dfly_worker_v2,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_draft_model_path="draft" if standalone else "target",
            speculative_num_draft_tokens=6,
        ),
    )
    monkeypatch.setattr(
        dfly_worker_v2, "get_model", lambda: SimpleNamespace(model_path="target")
    )
    monkeypatch.setattr(dfly_worker_v2, "SpecTpSync", Mock())
    monkeypatch.setattr(dfly_worker_v2, "get_dp_tp_group", Mock())
    monkeypatch.setattr(dfly_worker_v2, "check_simulate_acc_token_mode", Mock())
    monkeypatch.setattr(dfly_worker_v2, "SIMULATE_ACC_LEN", -1)
    monkeypatch.setattr(dfly_worker_v2.DFlyWorkerV2, "_max_verify_rows", lambda _: 12)
    args = object()
    worker = dfly_worker_v2.DFlyWorkerV2(
        args, gpu_id=0, nccl_port=0, target_worker=SimpleNamespace(model_runner=runner)
    )
    worker.alloc_memory_pool(
        req_to_token_pool=SimpleNamespace(req_to_token=torch.empty((3, 16))),
        sampling_params_pool=object(),
    )

    if standalone:
        load.assert_called_once_with(args, runner)
    else:
        load.assert_not_called()
    draft.bind_buffers.assert_called_once()
    kwargs = draft.bind_buffers.call_args.kwargs
    assert ("draft_rows" in kwargs) == (not standalone)
    assert ("draft_counts" in kwargs) == (not standalone)
    assert kwargs["state"].hidden.shape == (3, 4)
    assert kwargs["candidates_out"].shape == (12,)
    assert indexer.dfly_topk_capture.data_ptr() == worker._topk_capture.data_ptr()


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY])
def test_dfly_captures_kpool_indices_even_with_no_return_value(mode):
    from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool

    output = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    capture = torch.zeros_like(output)
    indexer = SimpleNamespace(
        dfly_topk_capture=capture, _forward_cuda_impl=Mock(return_value=output)
    )
    batch = SimpleNamespace(forward_mode=mode, extend_seq_lens=torch.tensor([2, 0, 1]))

    result = IndexerKPool.forward_cuda(
        indexer, None, None, None, batch, 0, return_indices=False, use_cuda_graph=False
    )

    assert result is None
    assert indexer._forward_cuda_impl.call_args.args[-1] is True
    expected = (
        [[3, 4], [-1, -1], [5, 6]] if mode == ForwardMode.EXTEND else output.tolist()
    )
    assert capture.tolist() == expected


@pytest.mark.parametrize("standalone", [False, True])
def test_dfly_publishes_and_commits_the_same_final_verify_rows(monkeypatch, standalone):
    device = torch.device("cpu")
    width = 6
    draft_input = DFlashDraftInputV2.create_idle_input(device=device)
    draft_input.bonus_tokens = torch.tensor([1, 2])
    batch = SimpleNamespace(
        spec_info=draft_input,
        seq_lens=torch.tensor([11, 21]),
        req_pool_indices=torch.tensor([2, 0]),
        input_ids=None,
        out_cache_loc=None,
    )
    tokens = torch.tensor([[1, 3, 4, 5, 6, 7], [2, 8, 9, 10, 11, 12]])
    candidate_buffer = torch.empty_like(tokens).view(-1)
    positions = (batch.seq_lens[:, None] + torch.arange(width)).view(-1)
    hidden = torch.arange(12, dtype=torch.float32).view(-1, 1)
    topk = torch.arange(24, dtype=torch.int32).view(1, 12, 2)
    logits_output = SimpleNamespace(
        next_token_logits=torch.zeros(12, 32),
        hidden_states=hidden,
        gather_vocab_shard=Mock(),
    )
    patched_logits = torch.ones_like(logits_output.next_token_logits)
    patched_info = object()
    barrier = Mock()
    expected_tree = object()

    def forward(**_):
        candidate_buffer.copy_(tokens.flatten())
        return SimpleNamespace(
            logits_output=logits_output,
            can_run_cuda_graph=True,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )

    def build_tree(candidates):
        torch.testing.assert_close(candidates, tokens)
        return expected_tree

    def adjust(output, *, host_tree, barrier):
        assert output is logits_output
        assert host_tree is expected_tree
        assert output.gather_vocab_shard.call_count == int(standalone)
        barrier()
        return patched_logits, patched_info

    def accept(*, candidates, next_token_logits, sampling_info, draft_input):
        assert draft_input is batch.spec_info
        assert sampling_info is patched_info and next_token_logits is patched_logits
        torch.testing.assert_close(candidates, tokens)
        return torch.tensor([3, 2]), torch.tensor([13, 14]), None

    def bind_verify(bound_batch, rows):
        assert bound_batch is batch
        assert rows.draft_tokens.data_ptr() == candidate_buffer.data_ptr()
        if standalone:
            torch.testing.assert_close(rows.positions, positions.view_as(tokens))
        else:
            assert rows.positions is None
        return SimpleNamespace(
            needs_host_tree=True,
            adjust=adjust,
            commit=lambda accept, **_: accept.first_row_only(torch.tensor([0])),
        )

    hasher = SimpleNamespace(commit_verify=Mock())
    model = SimpleNamespace() if standalone else SimpleNamespace(engram_hasher=hasher)
    worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
    worker.device = device
    worker.block_size = width
    worker._standalone_draft = standalone
    worker._topk_capture = topk
    worker.state = DFlyRequestState(
        pool_size=3,
        hidden_size=1,
        num_layers=1,
        target_topk=2,
        dtype=torch.float32,
        device=device,
    )
    worker.dfly = SimpleNamespace(candidates_out=candidate_buffer)
    worker._target_worker = SimpleNamespace(
        forward_batch_generation=forward, sampling_barrier=barrier
    )
    worker.model_runner = SimpleNamespace(
        model=SimpleNamespace(model=model),
        sampling_pipeline=SimpleNamespace(bind_verify=bind_verify),
    )
    worker._prepare_verify = Mock(return_value=SimpleNamespace(positions=positions))
    worker._accept = accept
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(dfly_worker_v2.HostVerifyTree, "from_block", build_tree)
    monkeypatch.setattr(dfly_worker_v2, "make_draft_input_v2", SimpleNamespace)
    monkeypatch.setattr(dfly_worker_v2, "SIMULATE_ACC_LEN", -1)
    commit_kda = Mock()
    monkeypatch.setattr(dfly_worker_v2, "commit_mamba_states_after_verify", commit_kda)
    publish = Mock(
        side_effect=(lambda _: commit_kda.assert_called_once()) if standalone else None
    )

    decoded = worker._forward_decode(batch, publish)

    barrier.assert_called_once()
    assert decoded.accept_lens.tolist() == [1, 3]
    assert decoded.new_seq_lens.tolist() == [12, 24]
    assert decoded.next_draft_input.bonus_tokens.tolist() == [3, 14]
    assert publish.call_args.args[0] is decoded.new_seq_lens
    source_rows = torch.tensor([0, 8])
    torch.testing.assert_close(
        worker.state.hidden[batch.req_pool_indices], hidden[source_rows]
    )
    torch.testing.assert_close(
        worker.state.topk[:, batch.req_pool_indices], topk[:, source_rows]
    )
    if standalone:
        commit_kda.assert_called_once()
        target_worker, commit_batch, lengths, rows, commit_width = (
            commit_kda.call_args.args
        )
        assert target_worker is worker._target_worker and commit_batch is batch
        assert lengths is decoded.accept_lens and commit_width == width
        assert rows.tolist() == [list(range(6)), list(range(6, 12))]
        hasher.commit_verify.assert_not_called()
    else:
        commit_kda.assert_not_called()
        hasher.commit_verify.assert_called_once()
        torch.testing.assert_close(hasher.commit_verify.call_args.args[1], source_rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
