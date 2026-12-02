"""Speculative sampling masks must describe the inputs used by verification."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput, SamplingMaskStatus
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def verify_case(monkeypatch):
    raw_probs = torch.tensor(
        [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]], dtype=torch.float32
    )
    logits = raw_probs.log()
    logits_output = LogitsProcessorOutput(
        next_token_logits=logits, hidden_states=torch.zeros((2, 1))
    )
    adjusted_logits = logits.masked_fill(torch.tensor([True, False, False]), -torch.inf)
    request_rows = torch.tensor([0])
    info = SamplingBatchInfo(
        vocab_size=3,
        device="cpu",
        temperatures=logits.new_ones((1, 1)),
        top_ks=torch.tensor([2], dtype=torch.int32),
        top_ps=logits.new_tensor([0.6]),
        min_ps=logits.new_zeros((1,)),
        sampling_seeds=torch.tensor([123]),
        sampling_mask_batch_indices=request_rows,
        sampling_mask_top_ks=[2],
        sampling_support_logprobs_capture_indices=request_rows,
        facts=SamplingFacts(
            need_top_k=True, max_top_k=2, need_top_p=True, watermark=True, seeded=True
        ),
    )

    def apply_watermark(input_logits, *, keep_logits, **_):
        assert input_logits is logits
        assert keep_logits
        return adjusted_logits

    # Use the real VerifyStep: a watermark can return a new tensor and indicate
    # that request filters have already been applied. Keep the raw logit buffer.
    watermark = SimpleNamespace(
        apply=apply_watermark, request_filtered_rows=request_rows, commit=Mock()
    )
    engine = SimpleNamespace(bind_verify=Mock(return_value=watermark))
    pipeline = SamplingPipeline(sampler=None, watermark=engine)
    monkeypatch.setattr(BlockAccept, "compute_logprobs", Mock())
    # Always use the PyTorch renormalizer for this CPU test, even on a CUDA host.
    monkeypatch.setattr(dflash_utils, "top_p_renorm_prob", None)

    seq_lens = torch.tensor([3])
    monkeypatch.setattr(seq_lens, "record_stream", Mock())
    draft_input = make_draft_input_v2(
        bonus_tokens=torch.tensor([0]), new_seq_lens=seq_lens
    )
    draft_input.max_top_k = draft_input.uniform_top_k_value = 2
    batch = SimpleNamespace(
        spec_info=draft_input,
        sampling_info=info,
        forward_mode=ForwardMode.DECODE,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_sum=3,
        req_pool_indices=request_rows,
        reqs=[],
        return_logprob=True,
        is_extend_in_batch=False,
        can_run_decode_cuda_graph=False,
        hisparse_coordinator=None,
        forward_iter=0,
        spec_verify_tier_num_tokens=0,
    )
    target_result = GenerationBatchResult(logits_output=logits_output)
    model_runner = SimpleNamespace(
        model=SimpleNamespace(
            lm_head=SimpleNamespace(weight=torch.zeros((3, 1))),
            get_input_embeddings=lambda: lambda ids: torch.zeros((*ids.shape, 1)),
        ),
        sampling_pipeline=pipeline,
        ngram_embedding_manager=SimpleNamespace(update_after_verify=Mock()),
    )
    target = SimpleNamespace(
        model_runner=model_runner,
        forward_batch_generation=Mock(return_value=target_result),
    )

    def accept(*, sampling_info, **kwargs):
        verify_logits = kwargs.get("next_token_logits", kwargs.get("target_logits"))
        assert verify_logits is adjusted_logits
        assert sampling_info is not info
        assert sampling_info.top_ps.tolist() == [1.0]
        # Token 2 is excluded by stale logits or stale top_p, but is now legal.
        return BlockAccept(
            tokens=torch.tensor([[2, 1]]),
            accept_lens=torch.tensor([2], dtype=torch.int32),
            num_correct_drafts=torch.tensor([1], dtype=torch.int32),
            bonus_tokens=torch.tensor([1]),
            new_seq_lens=seq_lens + 2,
            cap_trim_lens=torch.zeros(1, dtype=torch.int32),
        )

    return SimpleNamespace(
        batch=batch,
        target=target,
        target_result=target_result,
        accept=accept,
        raw_logits=logits,
        raw_probs=raw_probs,
    )


def _decode_dflash(case, monkeypatch):
    from sglang.srt.speculative import dflash_worker_v2 as mod

    # Stub model and KV work, not the worker's verify/accept/capture sequence.
    worker = mod.DFlashWorkerV2.__new__(mod.DFlashWorkerV2)
    worker._target_worker = case.target
    worker.model_runner = case.target.model_runner
    worker.device = "cpu"
    worker.block_size = 2
    worker.draft_model = SimpleNamespace()
    worker.draft_parallel_layout = None
    worker._mask_token_id = 0
    worker._block_pos_offsets = torch.arange(2)
    worker._draft_block_ids_buf = None
    worker._draft_block_spec_info = mod.make_draft_block_spec_info(
        draft_token_num=2, device=worker.device
    )
    worker._use_triton_prepare_block = False
    worker._full_embed_gpu = None
    worker._noise_embed_scale = 1.0
    worker.use_compact_draft_cache = False
    worker.draft_kv_ring = None
    worker.selector = worker.lilicorr = worker._draft_sampler = None
    worker._is_domino = worker._batched_small_copy = False
    worker._need_mamba_verify_commit = False
    worker._target_logits_processor = worker._acceptance_estimator = None
    worker._info_dumper = Mock(enabled=False)
    worker._validate_phase1_sampling_support = Mock()
    worker._append_target_hidden_decode = Mock()
    draft_tokens = torch.tensor([2])
    worker._greedy_sample_from_vocab_parallel_head = Mock(return_value=draft_tokens)
    worker._plan_verify = Mock(return_value=(None, None, None))
    worker._accept_block = case.accept

    cache_locs = torch.tensor([3, 4])
    worker.model_runner.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.arange(5).view(1, -1)
    )
    iteration = SimpleNamespace(bind=Mock(), write_ids=Mock(return_value=cache_locs))
    worker.model_runner.runner_ids = SimpleNamespace(plan=Mock(return_value=iteration))
    worker.draft_model_runner = SimpleNamespace(
        runner_ids=object(),
        forward=Mock(
            return_value=SimpleNamespace(
                logits_output=LogitsProcessorOutput(None, torch.zeros((2, 1))),
                can_run_graph=False,
            )
        ),
    )
    parallel = SimpleNamespace(attn_dp_enabled=False)
    monkeypatch.setattr(mod, "get_parallel", lambda: parallel)
    monkeypatch.setattr(mod, "draft_tp_context", lambda _: nullcontext())
    monkeypatch.setattr(mod, "enable_num_token_non_padded", lambda: False)
    monkeypatch.setattr(mod, "assign_extend_cache_locs_func", lambda **_: cache_locs)
    monkeypatch.setattr(
        mod.DFlashVerifyInput,
        "prepare_for_verify",
        Mock(return_value=(Mock(spec=["mark_forward_metadata_ready"]), False)),
    )
    return worker.forward_batch_generation(case.batch)


def _decode_dspark(case, monkeypatch):
    from sglang.srt.speculative.dspark_components import dspark_worker_v2 as mod

    worker = mod.DSparkWorkerV2.__new__(mod.DSparkWorkerV2)
    worker._target_worker = case.target
    worker.model_runner = case.target.model_runner
    worker.device = "cpu"
    worker.verify_num_draft_tokens = 2
    worker._block_pos_offsets = torch.arange(2)
    worker._draft_is_moe = worker._prepare_inputs_once = False
    worker._simulated_num_correct_drafts = worker._verify_inputs_ready = None
    worker._verify_epilogue = None
    worker._sim_draw_ahead = worker._need_mamba_verify_commit = False
    worker._draft_context = nullcontext
    worker._observers = SimpleNamespace(
        begin_step=Mock(), segment=lambda _: nullcontext(), observe_verify_step=Mock()
    )
    proposal = SimpleNamespace(
        draft_block_ids=torch.tensor([[0, 2]]),
        draft_block=SimpleNamespace(
            draft_tokens=torch.tensor([[2]]), greedy_mask=torch.tensor([False])
        ),
        verify_ids=None,
        confidence=None,
        confidence_raw=None,
        acceptance_features=None,
        folded=False,
    )
    worker._proposer = SimpleNamespace(propose=Mock(return_value=proposal))
    worker._verify_planner = SimpleNamespace(
        mode_value="static",
        resolve_verify_token_budget=Mock(return_value=None),
        schedule_layout=Mock(return_value=None),
        should_run_compact=Mock(return_value=False),
    )
    worker._verify_executor = SimpleNamespace(
        verify_epilogue=None,
        begin_simulated_step=Mock(),
        run_non_compact=Mock(return_value=case.target_result),
        accept_and_finalize=case.accept,
        commit_hidden=Mock(),
    )
    window = SimpleNamespace(positions_2d=torch.tensor([[3, 4]]))
    monkeypatch.setattr(mod, "alloc_verify_window", Mock(return_value=window))
    return worker._forward_decode(case.batch, on_publish=None)


@pytest.mark.parametrize(
    "decode", [_decode_dflash, _decode_dspark], ids=["dflash", "dspark"]
)
def test_speculative_sampling_mask_uses_adjusted_verify_inputs(
    decode, verify_case, monkeypatch
):
    result = decode(verify_case, monkeypatch)
    assert result.next_token_ids.tolist() == [2, 1]
    assert result.logits_output.next_token_logits is verify_case.raw_logits
    torch.testing.assert_close(verify_case.raw_logits.exp(), verify_case.raw_probs)

    mask = result.logits_output.sampling_mask_output
    assert mask is not None
    assert mask.num_accept_tokens.tolist() == [2]
    assert mask.token_ids.tolist() == [[[1, 2], [1, 2]]]
    assert mask.lengths.tolist() == [[2, 2]]
    assert mask.statuses.tolist() == [[SamplingMaskStatus.OK, SamplingMaskStatus.OK]]
    probs = verify_case.raw_probs
    expected_support = probs.new_tensor([[[2 / 3, 1 / 3], [3 / 4, 1 / 4]]]).log()
    torch.testing.assert_close(mask.support_logprobs, expected_support)
    torch.testing.assert_close(
        mask.selected_logprobs, probs.new_tensor([[1 / 3, 3 / 4]]).log()
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
