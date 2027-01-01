from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dfly
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dfly_worker_v2
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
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


def test_glm_dfly_requires_external_draft():
    args = ServerArgs(model_path="target", device="cuda", speculative_algorithm="DFLY")
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"])
    )
    with pytest.raises(ValueError, match="speculative-draft-model-path"):
        _handle_dfly(args)


def test_glm_sampled_request_requires_target_only_verification(monkeypatch):
    from sglang.srt.speculative import dflash_utils
    from sglang.srt.speculative.dfly_validation import validate_dfly_request

    req = SimpleNamespace(sampling_params=SimpleNamespace(top_k=-1))
    monkeypatch.setattr(dflash_utils, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", False)
    assert "target-only sampling" in validate_dfly_request(
        req, targets_hy4_flash=False, targets_glm53=True
    )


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


def test_glm_dfly_commit_survives_reorder_and_slot_reuse(monkeypatch):
    from sglang.srt.managers import overlap_utils
    from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
    from sglang.srt.speculative import dfly_glm53, spec_utils
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # Exercise both the anchor relay and the separate GLM hidden/index state.
    device = torch.device("cpu")
    pool = SimpleNamespace(req_to_token=torch.empty((4, 32)))
    spec = SimpleNamespace(
        speculative_num_draft_tokens=6,
        speculative_eagle_topk=1,
        speculative_algorithm="DFLY",
        enable_multi_layer_eagle=False,
    )
    for mod in (overlap_utils, spec_utils, dfly_worker_v2):
        monkeypatch.setattr(mod, "get_spec", lambda: spec)
    fm = FutureMap(device, SpeculativeAlgorithm.DFLY, pool)
    indexer = SimpleNamespace()
    kda = torch.full((4,), -1, dtype=torch.long)

    def update_state(*, req_pool_indices, last_correct_step_indices, **_):
        kda[req_pool_indices] = last_correct_step_indices.long()

    class Draft:
        dfly_config = SimpleNamespace(
            block_size=6,
            mask_token_id=154821,
            num_layers=1,
            target_index_topk=2,
            target_index_layers=(0,),
        )

        def bind_buffers(self, *, state, candidates_out):
            self.candidates_out = candidates_out

    runner = SimpleNamespace(
        device=device,
        dtype=torch.float32,
        model=SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))]
            )
        ),
        model_config=SimpleNamespace(
            hidden_size=1,
            hf_config=SimpleNamespace(
                architectures=["Glm5NextForConditionalGeneration"]
            ),
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _: None)
        ),
        attn_backend=SimpleNamespace(update_mamba_state_after_mtp_verify=update_state),
    )
    monkeypatch.setattr(spec_utils, "mambaish_config", lambda _: True)
    monkeypatch.setattr(dfly_glm53, "load_glm53_dfly_draft", lambda *_: Draft())
    monkeypatch.setattr(
        dfly_worker_v2, "get_dp_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(dfly_worker_v2, "SIMULATE_ACC_LEN", -1)
    monkeypatch.setattr(dfly_worker_v2.DFlyWorkerV2, "_max_verify_rows", lambda _: 12)
    target = SimpleNamespace(model_runner=runner, sampling_barrier=None)
    worker = dfly_worker_v2.DFlyWorkerV2(None, 0, 0, target)
    worker.alloc_memory_pool(req_to_token_pool=pool)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    worker._allocate_verify_slots = lambda batch: torch.arange(12)
    worker._prepare_verify_batch = lambda batch, draft_input, **kw: SimpleNamespace(
        positions=kw["positions"], ids=kw["verify_ids"]
    )
    worker._accept = lambda **_: (torch.tensor([3, 2]), torch.tensor([13, 14]), None)

    def decode(slots, anchors, base):
        indices = torch.tensor(slots)
        batch = SimpleNamespace(
            req_pool_indices=indices,
            req_pool_indices_cpu=indices,
            seq_lens=torch.tensor([11, 21]),
            spec_info=DFlashDraftInputV2.create_idle_input(device=device),
            forward_mode=ForwardMode.DECODE,
            mamba_track_indices=None,
            input_ids=None,
            out_cache_loc=None,
        )
        fm._resolve_spec_extras(batch)
        assert batch.spec_info.bonus_tokens.tolist() == anchors
        hidden = torch.arange(12, dtype=torch.float32).view(-1, 1) + base
        topk = torch.arange(24, dtype=torch.int32).view(12, 2) + base

        def forward(*, forward_batch, **_):
            assert forward_batch.ids[:, 0].tolist() == anchors
            tokens = worker.dfly.candidates_out.view(2, 6)
            tokens.copy_(forward_batch.ids)
            tokens[:, 1] = torch.tensor([3, 8]) + base
            indexer.dfly_topk_capture.copy_(topk)
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    hidden_states=hidden, gather_vocab_shard=lambda: None
                ),
                can_run_cuda_graph=True,
                routed_experts_output=None,
                indexer_topk_output=None,
                kv_weight_version_record=None,
            )

        target.forward_batch_generation = forward

        def bind_verify(_, rows):
            assert rows.positions[:, 0].tolist() == [11, 21]
            return SimpleNamespace(
                needs_host_tree=False,
                adjust=lambda *a, **kw: (None, None),
                commit=lambda accept, **kw: accept.first_row_only(torch.tensor([0])),
            )

        runner.sampling_pipeline = SimpleNamespace(bind_verify=bind_verify)

        def publish(lens):
            assert lens.tolist() == [12, 24]
            assert kda[indices].tolist() == [0, 2]

        decoded = worker._forward_decode(batch, publish)
        assert decoded.accept_lens.tolist() == [1, 3]
        assert decoded.next_draft_input.bonus_tokens.tolist() == [3 + base, 14]
        torch.testing.assert_close(worker.state.hidden[indices], hidden[[0, 8]])
        torch.testing.assert_close(worker.state.topk[0, indices], topk[[0, 8]])
        fm.defer_relay(
            indices,
            RelayPayload.from_draft_input(decoded.next_draft_input),
            decoded.next_draft_input,
        )

    fm.stash(torch.tensor([2, 1]), RelayPayload(bonus_tokens=torch.tensor([1, 2])))
    decode([2, 1], [1, 2], 0)
    decode([1, 2], [14, 3], 100)
    # Request 1 finishes. A fresh prefill replaces all of its state, leaving 2 live.
    reused = torch.tensor([1])
    indexer.dfly_topk_capture[0] = torch.tensor([701, 702])
    worker._save_prefill(
        SimpleNamespace(req_pool_indices=reused, batch_size=lambda: 1),
        torch.tensor([[700.0]]),
    )
    fm.stash(reused, RelayPayload(bonus_tokens=torch.tensor([777])))
    kda[1] = -1
    assert worker.state.hidden[[2, 1], 0].tolist() == [108, 700]
    assert worker.state.topk[0, [2, 1]].tolist() == [[116, 117], [701, 702]]
    assert kda[[2, 1]].tolist() == [2, -1]
    decode([2, 1], [14, 777], 200)
    assert kda.tolist() == [-1, 2, 0, -1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
