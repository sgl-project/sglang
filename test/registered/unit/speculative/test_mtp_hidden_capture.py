"""Unit tests for --enable-return-mtp-hidden-states via NEXTN / EAGLEWorkerV2."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    resolve_spec_aux_hidden_state_config,
    validate_native_mtp_draft_config,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.eagle_info import (
    EagleDraftExtendInput,
    EagleDraftInput,
    EagleVerifyInput,
    SpecInputType,
)
from sglang.srt.speculative.eagle_worker_v2 import (
    EagleDraftWorker,
    EAGLEWorkerV2,
    _select_target_hidden_states_for_draft,
    shift_prefill_mtp_hidden_states,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# --- ServerArgs validation & resolution --------------------------------------


@pytest.mark.parametrize(
    "fields,match",
    [
        (
            dict(aux_hidden_state_capture="dflash"),
            "requires --enable-return-aux-hidden-states",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                aux_hidden_state_capture="bogus",
                return_aux_hidden_state_layer_ids=[1, 2],
            ),
            "--aux-hidden-state-capture must be",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                aux_hidden_state_capture="dflash",
                return_aux_hidden_state_layer_ids=[1, 2],
                speculative_algorithm="EAGLE3",
            ),
            "only coexists with --speculative-algorithm NEXTN",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                aux_hidden_state_capture="eagle3",
                speculative_algorithm="NEXTN",
            ),
            "cannot be combined with --speculative-algorithm NEXTN",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="EAGLE3",
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
            ),
            "Auxiliary hidden-state capture EAGLE3 cannot be combined",
        ),
        (
            dict(enable_return_mtp_hidden_states=True),
            "requires --disable-radix-cache",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                speculative_algorithm="DFLASH",
            ),
            "requires --speculative-algorithm NEXTN",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                speculative_draft_model_path="draft",
            ),
            "drop --speculative-draft-model-path",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                enable_multi_layer_eagle=True,
            ),
            "--enable-multi-layer-eagle",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                pp_size=2,
            ),
            "only supports pp_size == 1",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                chunked_prefill_size=2048,
            ),
            "--chunked-prefill-size -1",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                enable_mixed_chunk=True,
            ),
            "--enable-mixed-chunk",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                return_hidden_states_mode="last",
            ),
            "requires --return-hidden-states-mode full",
        ),
    ],
)
def test_server_args_rejects_invalid_mtp_capture_config(fields, match):
    with pytest.raises(ValueError, match=match):
        ServerArgs(model_path="dummy", **fields).resolve_once()


def test_server_args_standalone_mtp_capture_resolves_nextn_defaults():
    from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

    with published_topology(
        enable_return_mtp_hidden_states=True,
        disable_radix_cache=True,
    ):
        assert get_exec().features.enable_return_mtp_hidden_states is True
        assert get_spec().speculative_algorithm == "NEXTN"
        assert get_spec().speculative_num_steps == 1
        assert get_spec().speculative_eagle_topk == 1
        assert get_spec().speculative_num_draft_tokens == 2
        assert get_schedule().chunked_prefill_size == -1
        assert get_exec().features.return_hidden_states_mode == "full"


@pytest.mark.parametrize(
    "extra_fields",
    [
        dict(
            aux_hidden_state_capture="dflash",
            speculative_algorithm="NEXTN",
        ),
        dict(
            aux_hidden_state_capture="dflash",
        ),
        dict(
            speculative_algorithm="DFLASH",
        ),
    ],
)
def test_server_args_combined_aux_and_mtp_capture(extra_fields):
    from sglang.srt.runtime_context import get_exec, get_spec

    with published_topology(
        enable_return_aux_hidden_states=True,
        return_aux_hidden_state_layer_ids=[2, 6, 10],
        enable_return_mtp_hidden_states=True,
        disable_radix_cache=True,
        **extra_fields,
    ):
        assert get_exec().features.aux_hidden_state_capture == "dflash"
        assert get_exec().features.enable_return_mtp_hidden_states is True
        assert get_spec().speculative_algorithm == "NEXTN"


# --- Draft config validation & SpecAuxHiddenStateConfig coexistence ----------


def _fake_model_config(
    arch,
    *,
    num_layers=28,
    num_nextn=None,
    mtp_layers=None,
    is_hybrid_swa=False,
    swa_layers=(),
):
    hf_cfg = SimpleNamespace(
        architectures=[arch] if arch else [], num_hidden_layers=num_layers
    )
    if num_nextn is not None:
        hf_cfg.num_nextn_predict_layers = num_nextn
    if mtp_layers is not None:
        hf_cfg.mtp_num_hidden_layers = mtp_layers
    return SimpleNamespace(
        model_path="dummy",
        hf_config=hf_cfg,
        hf_text_config=hf_cfg,
        num_hidden_layers=num_layers,
        num_attention_layers=num_layers,
        num_nextn_predict_layers=num_nextn,
        is_hybrid_swa=is_hybrid_swa,
        is_compressed_kv_arch=False,
        swa_attention_layer_ids=list(swa_layers),
    )


def test_validate_native_mtp_draft_config_never_falls_back_to_trunk_layers():
    target = _fake_model_config("Qwen3_5ForCausalLM", num_layers=36, mtp_layers=1)
    draft = _fake_model_config("Qwen3_5ForCausalLMMTP", num_layers=36, mtp_layers=1)
    assert (
        validate_native_mtp_draft_config(
            target_model_config=target, draft_model_config=draft
        )
        == 1
    )

    # Architectures like NemotronShortcutForCausalLMMTP / Ernie4_5_MoeForCausalLMMTP
    # leave num_nextn_predict_layers=None and mtp_num_hidden_layers=None while
    # retaining trunk num_hidden_layers=56; layer count must resolve to 1, not 56.
    nemotron_target = _fake_model_config(
        "Nemotron4ForConditionalGeneration", num_layers=56
    )
    nemotron_draft = _fake_model_config("NemotronShortcutForCausalLMMTP", num_layers=56)
    assert (
        validate_native_mtp_draft_config(
            target_model_config=nemotron_target, draft_model_config=nemotron_draft
        )
        == 1
    )

    # Rejects missing native MTP mapping or zero MTP layers.
    no_mtp_draft = _fake_model_config("LlamaForCausalLM", num_layers=32)
    with pytest.raises(ValueError, match="no native MTP draft mapping"):
        validate_native_mtp_draft_config(
            target_model_config=_fake_model_config("LlamaForCausalLM", num_layers=32),
            draft_model_config=no_mtp_draft,
        )
    with pytest.raises(ValueError, match="mtp_num_hidden_layers=0"):
        validate_native_mtp_draft_config(
            target_model_config=_fake_model_config(
                "Qwen3_5ForCausalLM", num_layers=36, mtp_layers=0
            ),
            draft_model_config=_fake_model_config(
                "Qwen3_5ForCausalLMMTP", num_layers=1
            ),
        )


def test_resolve_spec_aux_coexists_dflash_aux_with_nextn_draft_kv():
    target_cfg = _fake_model_config("Qwen3_5ForCausalLM", num_layers=32, mtp_layers=1)
    draft_cfg = _fake_model_config("Qwen3_5ForCausalLMMTP", num_layers=1, num_nextn=1)
    args = ServerArgs(
        model_path="dummy",
        enable_return_aux_hidden_states=True,
        aux_hidden_state_capture="dflash",
        return_aux_hidden_state_layer_ids=[4, 12, 20],
        enable_return_mtp_hidden_states=True,
        disable_radix_cache=True,
    )
    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dflash",
            return_aux_hidden_state_layer_ids=[4, 12, 20],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state.ModelConfig.from_server_args",
            return_value=draft_cfg,
        ),
    ):
        resolved = resolve_spec_aux_hidden_state_config(
            server_args=args,
            model_config=target_cfg,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            is_draft_worker=False,
        )
        draft_resolved = resolve_spec_aux_hidden_state_config(
            server_args=args,
            model_config=draft_cfg,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            is_draft_worker=True,
        )

    assert resolved.dflash_use_aux_hidden_state is True
    assert resolved.dflash_target_layer_ids == [4, 12, 20]
    assert resolved.dflash_draft_num_layers is None
    assert resolved.draft_kv_num_layers == 1
    assert resolved.eagle_draft_num_layers == 1
    assert resolved.draft_model_config is draft_cfg
    assert draft_resolved.dflash_use_aux_hidden_state is False


# --- Real LogitsProcessor nested draft isolation & forward -------------------


def test_logits_processor_disable_target_aux_capture_isolates_nested_draft():
    class _NestedDraftLanguageModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.logits_processor = LogitsProcessor(cfg, skip_all_gather=True)

    class _NestedMultimodalDraft(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.language_model = _NestedDraftLanguageModel(cfg)

    cfg = SimpleNamespace(vocab_size=16)
    lm_head = nn.Linear(4, 16, bias=False)
    meta = LogitsMetadata(
        forward_mode=ForwardMode.EXTEND,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        extend_seq_lens=torch.tensor([3, 2]),
    )
    hidden = torch.randn(5, 4)
    aux_layers = [torch.randn(5, 4) for _ in range(3)]

    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dflash",
            return_aux_hidden_state_layer_ids=[1, 3, 5],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.layers.logits_processor.lm_head_vp_group",
            return_value=None,
        ),
    ):
        target_lp = LogitsProcessor(cfg, skip_all_gather=True)
        draft_model = _NestedMultimodalDraft(cfg)
        draft_lp = draft_model.language_model.logits_processor

        assert target_lp.keep_last_hidden_states is True
        assert target_lp.expected_aux_hidden_states == 3
        assert draft_lp.keep_last_hidden_states is True
        assert draft_lp.expected_aux_hidden_states == 3

        # Before isolation, running draft LogitsProcessor without aux layers fails.
        with pytest.raises(ValueError, match="names 3 layers"):
            draft_lp(
                input_ids=None,
                hidden_states=hidden,
                lm_head=lm_head,
                logits_metadata=meta,
                aux_hidden_states=None,
            )

        LogitsProcessor.disable_target_aux_capture(draft_model)
        assert draft_lp.keep_last_hidden_states is False
        assert draft_lp.expected_aux_hidden_states is None

        # Draft LogitsProcessor now runs cleanly with aux_hidden_states=None.
        draft_out = draft_lp(
            input_ids=None,
            hidden_states=hidden,
            lm_head=lm_head,
            logits_metadata=meta,
            aux_hidden_states=None,
        )
        assert draft_out.next_token_logits.shape == (2, 16)
        torch.testing.assert_close(draft_out.hidden_states, hidden)
        assert draft_out.last_hidden_states is None

        # Target LogitsProcessor still packs aux layers into hidden_states and
        # retains post-norm hidden states on last_hidden_states.
        target_out = target_lp(
            input_ids=None,
            hidden_states=hidden,
            lm_head=lm_head,
            logits_metadata=meta,
            aux_hidden_states=list(aux_layers),
        )
        assert target_out.hidden_states.shape == (5, 12)
        torch.testing.assert_close(target_out.last_hidden_states, hidden)


# --- ForwardObserver support & shifting / DP unpad ---------------------------


def test_supports_forward_observer_allows_single_layer_eagle_only():
    runner = ModelRunner.__new__(ModelRunner)
    runner.is_draft_worker = False
    runner.is_generation = True

    with published_topology():
        runner.spec_algorithm = SpeculativeAlgorithm.NONE
        assert runner.supports_forward_observer() is True

        runner.spec_algorithm = SpeculativeAlgorithm.EAGLE
        assert runner.supports_forward_observer() is True

        runner.spec_algorithm = SpeculativeAlgorithm.EAGLE3
        assert runner.supports_forward_observer() is False

        runner.spec_algorithm = SpeculativeAlgorithm.FROZEN_KV_MTP
        assert runner.supports_forward_observer() is False

        runner.spec_algorithm = SpeculativeAlgorithm.DFLASH
        assert runner.supports_forward_observer() is False

        runner.is_draft_worker = True
        runner.spec_algorithm = SpeculativeAlgorithm.EAGLE
        assert runner.supports_forward_observer() is False

    runner.is_draft_worker = False
    runner.spec_algorithm = SpeculativeAlgorithm.EAGLE
    with published_topology(enable_multi_layer_eagle=True):
        assert runner.supports_forward_observer() is False


def test_shift_prefill_mtp_hidden_states_multi_request_and_edge_cases():
    raw = torch.arange(1, 25, dtype=torch.float32).reshape(6, 4)
    shifted = shift_prefill_mtp_hidden_states(raw, [3, 1, 2])

    assert shifted.shape == (6, 4)
    torch.testing.assert_close(shifted[0], torch.zeros(4))
    torch.testing.assert_close(shifted[1:3], raw[0:2])
    torch.testing.assert_close(shifted[3], torch.zeros(4))
    torch.testing.assert_close(shifted[4], torch.zeros(4))
    torch.testing.assert_close(shifted[5], raw[4])

    # Single-request fast path (len(starts) == 1)
    raw_single_req = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    torch.testing.assert_close(
        shift_prefill_mtp_hidden_states(raw_single_req, [3]),
        torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]]),
    )

    # Single-token request & empty batch
    torch.testing.assert_close(
        shift_prefill_mtp_hidden_states(torch.ones(1, 4), [1]), torch.zeros(1, 4)
    )
    empty = shift_prefill_mtp_hidden_states(torch.empty(0, 4), [])
    assert empty.shape == (0, 4)

    with pytest.raises(RuntimeError, match="returned 6 rows for 5"):
        shift_prefill_mtp_hidden_states(raw, [3, 2])


def test_dp_post_forward_mlp_sync_batch_preserves_full_draft_extend_and_hc_rows():
    # Case 1: Standard MTP / DeepseekV4 NextN (token-shaped hidden_states [8, 4])
    fb = ForwardBatch.__new__(ForwardBatch)
    fb.forward_mode = ForwardMode.EXTEND
    fb.capture_hidden_mode = CaptureHiddenMode.FULL
    fb.batch_size = 2
    fb._original_forward_mode = None
    fb._original_batch_size = None
    fb._original_num_tokens = 5
    fb.seq_lens_sum = 5
    fb.extend_seq_lens = torch.tensor([3, 2, 0])
    fb.spec_info = EagleDraftExtendInput(
        hidden_states=torch.randn(8, 4),
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )
    assert fb.spec_info.spec_input_type == SpecInputType.EAGLE_DRAFT_EXTEND

    logits_out = LogitsProcessorOutput(
        next_token_logits=torch.randn(3, 16),
        hidden_states=torch.randn(8, 4),
        last_hidden_states=torch.randn(8, 4),
    )
    fb.post_forward_mlp_sync_batch(logits_out)

    assert logits_out.next_token_logits.shape == (2, 16)
    assert logits_out.hidden_states.shape == (5, 4)
    assert logits_out.last_hidden_states.shape == (5, 4)

    # Case 2: Qwen4Exp HC MTP (per-request seed hidden_states [padded_bs=3, 16],
    # token-shaped last_hidden_states [padded_tokens=8, 4])
    fb_hc = ForwardBatch.__new__(ForwardBatch)
    fb_hc.forward_mode = ForwardMode.EXTEND
    fb_hc.capture_hidden_mode = CaptureHiddenMode.FULL
    fb_hc.batch_size = 2
    fb_hc._original_forward_mode = None
    fb_hc._original_batch_size = None
    fb_hc._original_num_tokens = 5
    fb_hc.seq_lens_sum = 5
    fb_hc.extend_seq_lens = torch.tensor([3, 2, 0])
    fb_hc.spec_info = EagleDraftExtendInput(
        hidden_states=torch.randn(8, 16),
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )
    logits_hc = LogitsProcessorOutput(
        next_token_logits=torch.randn(3, 16),
        hidden_states=torch.randn(3, 16),
        last_hidden_states=torch.randn(8, 4),
    )
    fb_hc.post_forward_mlp_sync_batch(logits_hc)
    assert logits_hc.next_token_logits.shape == (2, 16)
    assert logits_hc.hidden_states.shape == (2, 16)
    assert logits_hc.last_hidden_states.shape == (5, 4)

    # Case 3: TARGET_VERIFY with DFlash aux capture (both unpad to bs * num_tokens_per_req = 4)
    fb_verify = ForwardBatch.__new__(ForwardBatch)
    fb_verify.forward_mode = ForwardMode.TARGET_VERIFY
    fb_verify.capture_hidden_mode = CaptureHiddenMode.FULL
    fb_verify.batch_size = 2
    fb_verify._original_forward_mode = None
    fb_verify._original_batch_size = None
    fb_verify._original_num_tokens = 4
    fb_verify.spec_info = SimpleNamespace(
        spec_input_type=SpecInputType.EAGLE_VERIFY,
        num_tokens_per_req=2,
        is_draft_input=lambda: False,
    )
    logits_verify = LogitsProcessorOutput(
        next_token_logits=torch.randn(6, 16),
        hidden_states=torch.randn(6, 12),
        last_hidden_states=torch.randn(6, 4),
    )
    fb_verify.post_forward_mlp_sync_batch(logits_verify)
    assert logits_verify.hidden_states.shape == (4, 12)
    assert logits_verify.last_hidden_states.shape == (4, 4)


def _build_real_tp_and_eagle_workers(*, observer):
    draft_worker = EagleDraftWorker.__new__(EagleDraftWorker)
    draft_worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
    draft_worker.can_split_prefill_draft_extend = False
    draft_worker.seed_dsa_topk_from_draft_extend = False
    draft_worker.topk = 1
    draft_worker.use_fused_draft_sample = False
    draft_worker.parallel_layout = SimpleNamespace(local_dp=True)
    draft_worker.draft_runtime = SimpleNamespace(note_draft_extend=lambda: None)
    draft_worker.draft_runner = SimpleNamespace(canary_manager=None)

    raw_draft_hidden = torch.tensor(
        [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0], [40.0, 41.0], [50.0, 51.0]]
    )
    draft_fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        extend_seq_lens=torch.tensor([3, 2]),
        extend_seq_lens_cpu=[3, 2],
        return_logprob=False,
        mm_input_embeds=None,
    )
    captured_draft_inputs = {}

    def _fake_draft_forward(fb):
        captured_draft_inputs["shifted_input_ids"] = captured_draft_inputs[
            "batch_ref"
        ].input_ids.clone()
        captured_draft_inputs["draft_global_num_tokens"] = list(
            captured_draft_inputs["batch_ref"].global_num_tokens
        )
        captured_draft_inputs["target_hidden"] = captured_draft_inputs[
            "batch_ref"
        ].spec_info.hidden_states
        return SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]]),
                hidden_states=raw_draft_hidden,
            )
        )

    draft_worker.draft_runner.forward = _fake_draft_forward

    aux_packed = torch.randn(5, 6)
    target_last_hidden = torch.randn(5, 2)
    target_fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        is_prefill_only=False,
        iteration_ids="ITER_IDS",
        apply_deprecated_skip_attn_backend_init=lambda _v: None,
    )
    target_logits = LogitsProcessorOutput(
        next_token_logits=torch.tensor([[0.0, 5.0, 0.0], [4.0, 0.0, 0.0]]),
        hidden_states=aux_packed,
        last_hidden_states=target_last_hidden,
    )

    # Real TpModelWorker executing forward_batch_generation & maybe_run_forward_observer!
    target_worker = TpModelWorker.__new__(TpModelWorker)
    target_worker.pp_group = SimpleNamespace(is_last_rank=True)
    target_worker.set_hicache_consumer = lambda _idx: None
    target_worker.is_dllm = lambda: False
    target_worker._samples_behind_barrier = lambda _b, _fb: False
    target_worker._maybe_finalize_elastic_cuda_graph_scale = lambda: None
    target_worker._model_runner = SimpleNamespace(
        forward_observer=observer,
        forward=lambda _fb, pp_proxy_tensors=None: SimpleNamespace(
            logits_output=target_logits,
            can_run_graph=False,
            expert_distribution_metrics=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        ),
        sample=lambda _logits, _fb, **_kw: torch.tensor([999, 888]),
    )

    spec_worker = EAGLEWorkerV2.__new__(EAGLEWorkerV2)
    spec_worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
    spec_worker._target_worker = target_worker
    spec_worker._draft_worker = draft_worker
    spec_worker._async_copy_disagg_draft_to_cpu = False

    return (
        spec_worker,
        target_fb,
        draft_fb,
        aux_packed,
        target_last_hidden,
        raw_draft_hidden,
        captured_draft_inputs,
    )


def test_eagle_worker_v2_prefill_real_tp_worker_and_dp_coordination_restoration():
    observer_snapshots = []

    def _after_forward(obs_batch, obs_fb, obs_logits, *, can_run_graph):
        observer_snapshots.append(
            dict(
                input_ids=obs_batch.input_ids.clone(),
                spec_info=obs_batch.spec_info,
                global_num_tokens=list(obs_batch.global_num_tokens),
                global_num_tokens_for_logprob=list(
                    obs_batch.global_num_tokens_for_logprob
                ),
                fb=obs_fb,
                aux=obs_logits.hidden_states,
                last=obs_logits.last_hidden_states,
                mtp=(
                    obs_logits.mtp_hidden_states.clone()
                    if obs_logits.mtp_hidden_states is not None
                    else None
                ),
                can_run_graph=can_run_graph,
            )
        )
        return "AUX_DEVICE_OUT"

    observer = SimpleNamespace(after_forward=_after_forward)
    (
        spec_worker,
        target_fb,
        draft_fb,
        aux_packed,
        target_last_hidden,
        raw_draft_hidden,
        captured_draft_inputs,
    ) = _build_real_tp_and_eagle_workers(observer=observer)

    orig_ids = torch.tensor([101, 102, 103, 201, 202])
    orig_spec = object()
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        hicache_consumer_index=0,
        input_ids=orig_ids.clone(),
        spec_info=orig_spec,
        seq_lens=torch.tensor([3, 2]),
        extend_lens=[3, 2],
        reqs=[
            SimpleNamespace(is_prefill_only=False),
            SimpleNamespace(is_prefill_only=False),
        ],
        chunked_req=None,
        chunked_req_next_prompt_token=None,
        global_num_tokens=[5, 4],
        global_num_tokens_for_logprob=[5, 4],
        return_logprob=False,
        sampling_info=SimpleNamespace(
            temperatures=torch.ones(2, 1),
            top_ks=torch.full((2,), 3),
            sampling_seeds=None,
            grammars=None,
        ),
    )
    captured_draft_inputs["batch_ref"] = batch

    # Real DPSpecPrefillCoordinationPlan: draft_worker.parallel_layout.local_dp=True
    # slices batch.global_num_tokens from [5, 4] to [5] during "draft_extend".
    plan = DPSpecPrefillCoordinationPlan(
        counts=[5, 4],
        logprob_counts=[5, 4],
        prefills=torch.tensor([True, True]),
        draft_width=2,
        verify_width=2,
    )

    fb_iter = iter([target_fb, draft_fb])
    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dflash",
            return_aux_hidden_state_layer_ids=[1, 2, 3],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.managers.tp_worker.ForwardBatch.init_new",
            side_effect=lambda *_a, **_kw: next(fb_iter),
        ),
        patch(
            "sglang.srt.managers.tp_worker.is_beam_only_batch",
            return_value=False,
        ),
        patch(
            "sglang.srt.managers.tp_worker.capture_pre_sample_logits",
            lambda *_a, **_kw: None,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.draft_tp_context",
            lambda _layout: nullcontext(),
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.draft_model_scope",
            nullcontext,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
            side_effect=lambda logits, *_a: torch.softmax(logits, dim=-1),
        ),
    ):
        result = spec_worker._forward_prefill_batch(batch, coordination_plan=plan)

    # 1. Draft extend saw local_dp global_num_tokens=[5], shifted tokens, and target_last_hidden.
    assert captured_draft_inputs["draft_global_num_tokens"] == [5]
    assert captured_draft_inputs["shifted_input_ids"].tolist() == [
        102,
        103,
        999,
        202,
        888,
    ]
    assert captured_draft_inputs["target_hidden"] is target_last_hidden

    # 2. EagleDraftInput received last-token seed hidden states [bs=2, D=2] (rows 2 and 4).
    torch.testing.assert_close(
        result.next_draft_input.hidden_states, raw_draft_hidden[[2, 4]]
    )

    # 3. ForwardObserver ran ONCE after MTP capture, with restored target-phase batch state!
    assert len(observer_snapshots) == 1
    snap = observer_snapshots[0]
    assert snap["input_ids"].tolist() == [101, 102, 103, 201, 202]
    assert snap["spec_info"] is orig_spec
    assert snap["global_num_tokens"] == [5, 4]
    assert snap["global_num_tokens_for_logprob"] == [5, 4]
    assert snap["fb"] is target_fb
    assert snap["aux"] is aux_packed
    assert snap["last"] is target_last_hidden
    torch.testing.assert_close(
        snap["mtp"],
        torch.tensor(
            [[0.0, 0.0], [10.0, 11.0], [20.0, 21.0], [0.0, 0.0], [40.0, 41.0]]
        ),
    )
    assert result.forward_auxiliary_output == "AUX_DEVICE_OUT"
    assert result.observer_forward_batch is None


def test_eagle_worker_v2_does_not_defer_observer_when_mtp_capture_disabled():
    events = []
    observer = SimpleNamespace(
        after_forward=lambda _b, _fb, logits, *, can_run_graph: (
            events.append(("observer", logits.mtp_hidden_states)) or "IMMEDIATE_OUT"
        )
    )
    (
        spec_worker,
        target_fb,
        draft_fb,
        _aux_packed,
        _target_last_hidden,
        _raw_draft_hidden,
        captured_draft_inputs,
    ) = _build_real_tp_and_eagle_workers(observer=observer)

    orig_draft_fwd = spec_worker._draft_worker.draft_runner.forward

    def _tracked_draft_fwd(fb):
        events.append(("draft_extend", None))
        return orig_draft_fwd(fb)

    spec_worker._draft_worker.draft_runner.forward = _tracked_draft_fwd

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        hicache_consumer_index=0,
        input_ids=torch.tensor([101, 102, 103, 201, 202]),
        spec_info=None,
        seq_lens=torch.tensor([3, 2]),
        extend_lens=[3, 2],
        reqs=[
            SimpleNamespace(is_prefill_only=False),
            SimpleNamespace(is_prefill_only=False),
        ],
        chunked_req=None,
        chunked_req_next_prompt_token=None,
        global_num_tokens=[5],
        global_num_tokens_for_logprob=[5],
        return_logprob=False,
        sampling_info=SimpleNamespace(
            temperatures=torch.ones(2, 1),
            top_ks=torch.full((2,), 3),
            sampling_seeds=None,
            grammars=None,
        ),
    )
    captured_draft_inputs["batch_ref"] = batch

    fb_iter = iter([target_fb, draft_fb])
    with (
        published_topology(speculative_algorithm="NEXTN"),
        patch(
            "sglang.srt.managers.tp_worker.ForwardBatch.init_new",
            side_effect=lambda *_a, **_kw: next(fb_iter),
        ),
        patch(
            "sglang.srt.managers.tp_worker.is_beam_only_batch",
            return_value=False,
        ),
        patch(
            "sglang.srt.managers.tp_worker.capture_pre_sample_logits",
            lambda *_a, **_kw: None,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.draft_tp_context",
            lambda _layout: nullcontext(),
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.draft_model_scope",
            nullcontext,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
            side_effect=lambda logits, *_a: torch.softmax(logits, dim=-1),
        ),
    ):
        result = spec_worker._forward_prefill_batch(batch)

    # Without --enable-return-mtp-hidden-states, ForwardObserver runs immediately
    # inside TpModelWorker.forward_batch_generation BEFORE draft_extend.
    assert events == [("observer", None), ("draft_extend", None)]
    assert result.forward_auxiliary_output == "IMMEDIATE_OUT"


def test_draft_extend_for_decode_selects_last_hidden_states_over_packed_aux():
    draft_worker = EagleDraftWorker.__new__(EagleDraftWorker)
    draft_worker.device = "cpu"
    draft_worker.topk = 1
    draft_worker.speculative_num_draft_tokens = 2
    draft_worker.plan_stream = None
    draft_worker.plan_stream_ctx = nullcontext()
    draft_worker.cuda_graph_runner_for_draft_extend = None
    draft_worker.seed_dsa_topk_from_draft_extend = False
    draft_worker.use_fused_draft_sample = False
    draft_worker.draft_runtime = SimpleNamespace(
        note_draft_extend=lambda: None,
        extend_tokens=lambda *, runner, batch, stock, active: stock(),
    )
    draft_worker.draft_runner = SimpleNamespace(
        canary_manager=None,
        forward=lambda _fb: SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.tensor(
                    [[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]]
                ),
                hidden_states=torch.randn(4, 2),
            )
        ),
    )

    aux_packed = torch.randn(4, 6)
    target_last_hidden = torch.randn(4, 2)
    batch_result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=torch.randn(4, 2),
            hidden_states=aux_packed,
            last_hidden_states=target_last_hidden,
        ),
        accept_lens=torch.tensor([2, 1]),
        next_token_ids=torch.tensor([11, 12, 21, 0]),
        new_seq_lens=torch.tensor([7, 5]),
        next_draft_input=EagleDraftInput(),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens=torch.tensor([5, 4]),
        seq_lens_cpu=torch.tensor([5, 4]),
        spec_info=EagleVerifyInput.__new__(EagleVerifyInput),
        sampling_info=SimpleNamespace(
            temperatures=torch.ones(2, 1),
            top_ks=torch.full((2,), 2),
            sampling_seeds=None,
        ),
    )
    captured = {}

    def _fake_prepare(draft_extend_input, *_args, **_kwargs):
        captured["hidden_states"] = draft_extend_input.hidden_states
        batch.spec_info = draft_extend_input
        return SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.long),
            forward_mode=ForwardMode.EXTEND,
        )

    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dflash",
            return_aux_hidden_state_layer_ids=[1, 2, 3],
            speculative_algorithm="NEXTN",
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.prepare_for_draft_extend",
            side_effect=_fake_prepare,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
            side_effect=lambda logits, *_a: torch.softmax(logits, dim=-1),
        ),
    ):
        draft_worker._draft_extend_for_decode(batch, batch_result)

    assert captured["hidden_states"] is target_last_hidden


def test_select_target_hidden_states_for_draft_prefers_last_hidden_over_aux():
    aux = torch.randn(4, 12)
    last = torch.randn(4, 4)
    out_with_aux = LogitsProcessorOutput(
        next_token_logits=None, hidden_states=aux, last_hidden_states=last
    )
    assert _select_target_hidden_states_for_draft(out_with_aux) is last

    out_plain = LogitsProcessorOutput(next_token_logits=None, hidden_states=last)
    assert _select_target_hidden_states_for_draft(out_plain) is last


# --- Multi-stream HC target & draft adapters (Qwen4Exp & DeepSeek-V4) --------


def test_select_target_hidden_states_prefers_mtp_target_hc_over_last_hidden():
    aux = torch.randn(4, 12)
    last = torch.randn(4, 4)
    hc = torch.randn(4, 16)
    out = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=aux,
        last_hidden_states=last,
        mtp_target_hidden_states=hc,
    )
    assert _select_target_hidden_states_for_draft(out) is hc


def test_dp_post_forward_mlp_sync_batch_unpads_mtp_target_hidden_states():
    # Case 1: EXTEND (unpads to _original_num_tokens = 5)
    fb = ForwardBatch.__new__(ForwardBatch)
    fb.forward_mode = ForwardMode.EXTEND
    fb.capture_hidden_mode = CaptureHiddenMode.FULL
    fb.batch_size = 2
    fb._original_forward_mode = None
    fb._original_batch_size = None
    fb._original_num_tokens = 5
    fb.seq_lens_sum = 5
    fb.positions = torch.arange(8)
    fb.seq_lens = torch.tensor([3, 2, 0])
    fb.req_pool_indices = torch.arange(3)
    fb.req_pool_indices_cpu = None
    fb.seq_lens_cpu = None
    fb.spec_info = None

    logits_out = LogitsProcessorOutput(
        next_token_logits=torch.randn(8, 16),
        hidden_states=torch.randn(8, 12),
        last_hidden_states=torch.randn(8, 4),
        mtp_target_hidden_states=torch.randn(8, 16),
    )
    fb.post_forward_mlp_sync_batch(logits_out)

    assert logits_out.hidden_states.shape == (5, 12)
    assert logits_out.last_hidden_states.shape == (5, 4)
    assert logits_out.mtp_target_hidden_states.shape == (5, 16)

    # Case 2: TARGET_VERIFY (unpads to bs * num_tokens_per_req = 4)
    fb_verify = ForwardBatch.__new__(ForwardBatch)
    fb_verify.forward_mode = ForwardMode.TARGET_VERIFY
    fb_verify.capture_hidden_mode = CaptureHiddenMode.FULL
    fb_verify.batch_size = 2
    fb_verify._original_forward_mode = None
    fb_verify._original_batch_size = None
    fb_verify._original_num_tokens = 4
    fb_verify.spec_info = SimpleNamespace(
        spec_input_type=SpecInputType.EAGLE_VERIFY,
        num_tokens_per_req=2,
        is_draft_input=lambda: False,
    )
    logits_verify = LogitsProcessorOutput(
        next_token_logits=torch.randn(6, 16),
        hidden_states=torch.randn(6, 12),
        last_hidden_states=torch.randn(6, 4),
        mtp_target_hidden_states=torch.randn(6, 16),
    )
    fb_verify.post_forward_mlp_sync_batch(logits_verify)
    assert logits_verify.hidden_states.shape == (4, 12)
    assert logits_verify.last_hidden_states.shape == (4, 4)
    assert logits_verify.mtp_target_hidden_states.shape == (4, 16)


def test_graph_runners_and_swa_replay_slice_mtp_target_hidden_states():
    from sglang.srt.model_executor.encoder_swa_replay import (
        drop_folded_rows,
    )
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )

    # 1. Non-power-of-2 batch (bs=3, draft_tokens=2 -> raw_num_token=6) replaying
    # a bs=4 (8-token) TARGET_VERIFY decode CUDA graph.
    captured_out = LogitsProcessorOutput(
        next_token_logits=torch.randn(8, 16),
        hidden_states=torch.randn(8, 12),
        last_hidden_states=torch.randn(8, 4),
        mtp_target_hidden_states=torch.randn(8, 16),
    )
    dec_runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    dec_runner.model_runner = SimpleNamespace(device_timer=None, is_draft_worker=False)
    dec_runner.backend = SimpleNamespace(
        supports_shared_read_events=False,
        replay_session=nullcontext,
        prepare_replay=lambda _fb: True,
        replay=lambda _key, _fb: captured_out,
    )
    dec_runner.model_context = nullcontext
    dec_runner._replay_graph_key = SimpleNamespace(size=4, attention_variant="default")
    dec_runner.ragged_verify_mode = False
    dec_runner._process_output_after_replay = lambda out, _fb: out
    dec_runner.is_dllm = False
    dec_runner.raw_num_token = 6

    fb_verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=3)
    with patch(
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner.device_timer_ctx",
        lambda *_a: nullcontext(),
    ):
        replayed = dec_runner.execute(fb_verify)
    assert replayed.next_token_logits.shape == (6, 16)
    assert replayed.hidden_states.shape == (6, 12)
    assert replayed.last_hidden_states.shape == (6, 4)
    assert replayed.mtp_target_hidden_states.shape == (6, 16)
    torch.testing.assert_close(
        replayed.mtp_target_hidden_states, captured_out.mtp_target_hidden_states[:6]
    )

    # 2. PrefillCudaGraphRunner._trim_logits_output preserves & slices mtp_target_hidden_states.
    pre_runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
    pre_runner.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.EAGLE)
    pre_runner._is_full_backend = True
    pre_runner.raw_bs = 2
    pre_runner.raw_num_tokens = 5
    trimmed = pre_runner._trim_logits_output(captured_out)
    assert trimmed.next_token_logits.shape == (2, 16)
    assert trimmed.hidden_states.shape == (5, 12)
    assert trimmed.last_hidden_states.shape == (5, 4)
    assert trimmed.mtp_target_hidden_states.shape == (5, 16)

    # 3. encoder_swa_replay.drop_folded_rows slices mtp_target_hidden_states.
    folded = SimpleNamespace(
        num_rows=6,
        keep_rows=torch.tensor([1, 2, 4, 5]),
    )
    folded_out = LogitsProcessorOutput(
        next_token_logits=torch.randn(2, 16),
        hidden_states=torch.randn(6, 12),
        last_hidden_states=torch.randn(6, 4),
        mtp_target_hidden_states=torch.randn(6, 16),
    )
    drop_folded_rows(logits_output=folded_out, folded=folded, tail_lens=None)
    assert folded_out.hidden_states.shape == (4, 12)
    assert folded_out.last_hidden_states.shape == (4, 4)
    assert folded_out.mtp_target_hidden_states.shape == (4, 16)


def test_qwen4_exp_mtp_keeps_contracted_full_states_on_last_hidden_and_hc_on_hidden():
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    stub = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
    stub.hc_count = 4
    stub.hidden_size = 2

    contracted = torch.randn(5, 2)
    hc_states = torch.randn(5, 8)

    fb_full = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        extend_seq_lens=torch.tensor([3, 2]),
        spec_info=SimpleNamespace(select_index=None),
    )
    stub.capture_contracted_hidden = True
    if True:
        out_full = LogitsProcessorOutput(
            next_token_logits=None, hidden_states=contracted
        )
        stub._set_hc_logits_hidden_states(out_full, hc_states, fb_full)
        assert out_full.last_hidden_states is contracted
        assert out_full.hidden_states.shape == (2, 8)
        torch.testing.assert_close(out_full.hidden_states, hc_states[[2, 4]])

        fb_last = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.LAST,
            extend_seq_lens=torch.tensor([3, 2]),
            spec_info=SimpleNamespace(select_index=None),
        )
        out_last = LogitsProcessorOutput(
            next_token_logits=None, hidden_states=contracted
        )
        stub._set_hc_logits_hidden_states(out_last, hc_states, fb_last)
        assert out_last.last_hidden_states is None
        torch.testing.assert_close(out_last.hidden_states, hc_states[[2, 4]])

    # When capture_contracted_hidden is False, last_hidden_states stays None.
    stub.capture_contracted_hidden = False
    if True:
        out_no_cap = LogitsProcessorOutput(
            next_token_logits=None, hidden_states=contracted
        )
        stub._set_hc_logits_hidden_states(out_no_cap, hc_states, fb_full)
        assert out_no_cap.last_hidden_states is None


def test_deepseek_v4_nextn_real_logits_processor_and_prefill_cp_path():
    from sglang.srt.model_executor.runner import eager_runner
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

    contracted = torch.randn(4, 2)
    pre_hc_head = torch.randn(4, 8)
    ids = torch.zeros(4, dtype=torch.long)
    pos = torch.arange(4, dtype=torch.long)

    with (
        published_topology(
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.layers.logits_processor.lm_head_vp_group",
            return_value=None,
        ),
    ):
        stub = DeepseekV4ForCausalLMNextN.__new__(DeepseekV4ForCausalLMNextN)
        nn.Module.__init__(stub)
        stub.pp_group = SimpleNamespace(is_last_rank=True)
        stub.capture_aux_hidden_states = False
        stub.capture_contracted_hidden = True
        stub.model = lambda _ids, _pos, _fb, **_kw: (contracted, pre_hc_head)
        stub.lm_head = nn.Linear(2, 12, bias=False)
        stub.logits_processor = LogitsProcessor(
            SimpleNamespace(vocab_size=12), skip_all_gather=True
        )
        LogitsProcessor.disable_target_aux_capture(stub)

        meta_full = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            extend_seq_lens=torch.tensor([2, 2]),
        )
        out_full = stub.forward(ids, pos, meta_full)
        torch.testing.assert_close(out_full.hidden_states, pre_hc_head)
        torch.testing.assert_close(out_full.last_hidden_states, contracted)
        assert out_full.next_token_logits.shape == (2, 12)

        meta_last = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.LAST,
            extend_seq_lens=torch.tensor([2, 2]),
        )
        out_last = stub.forward(ids, pos, meta_last)
        torch.testing.assert_close(out_last.hidden_states, pre_hc_head[[1, 3]])
        assert out_last.last_hidden_states is None

        # Prefill CP path: EagerRunner._execute_extend_cp invokes model.model(...)
        # followed by model.postprocess_cp_output(...), bypassing model.forward(...).
        @nullcontext
        def _unused():
            pass

        from contextlib import contextmanager

        @contextmanager
        def _fake_cp_shard(*_args):
            yield torch.zeros(2, 2), torch.arange(2), torch.zeros(2, dtype=torch.long)

        cp_fb = ForwardBatch.__new__(ForwardBatch)
        cp_fb.input_ids = ids
        cp_fb.positions = pos
        cp_fb.forward_mode = ForwardMode.EXTEND
        cp_fb.capture_hidden_mode = CaptureHiddenMode.FULL
        cp_fb.extend_seq_lens = torch.tensor([2, 2])
        cp_fb.extend_seq_lens_cpu = [2, 2]
        cp_fb.extend_logprob_start_lens_cpu = [2, 2]
        cp_fb.extend_prefix_lens_cpu = [0, 0]
        cp_fb.return_logprob = False
        cp_fb.top_logprobs_nums = None
        cp_fb.token_ids_logprobs = None
        cp_fb.input_candidate_selectors = None
        cp_fb.extend_input_logprob_token_ids_gpu = None
        cp_fb.next_token_logits_buffer = None
        cp_fb.is_prefill_only = False
        cp_fb.attn_tp_sequence_sharded = False
        cp_fb.beam = None
        cp_fb.global_num_tokens_gpu = None
        cp_fb.dp_local_start_pos = None
        cp_fb.dp_local_num_tokens = None
        cp_fb.global_dp_buffer_len = None
        cp_fb.global_num_tokens_for_logprob_cpu = None
        cp_fb.global_num_tokens_for_logprob_gpu = None
        cp_fb.mm_input_embeds = None
        cp_fb.token_indices_to_pool = None
        cp_fb.spec_info = None
        cp_fb.attn_cp_metadata = object()

        stub.model = lambda *_a, **_kw: (contracted[:2], pre_hc_head[:2])
        runner = SimpleNamespace(model_runner=SimpleNamespace(model=stub))
        with (
            patch.object(eager_runner, "cp_shard_model_inputs", _fake_cp_shard),
            patch.object(
                deepseek_v4,
                "cp_gather_after_forward",
                side_effect=lambda _val, _fb, _stream: (contracted, pre_hc_head),
            ),
            patch.object(torch.cuda, "current_stream", return_value=None),
        ):
            out_cp = eager_runner.EagerRunner._execute_extend_cp(
                runner, cp_fb, {"input_embeds": torch.zeros(4, 2)}
            )
        torch.testing.assert_close(out_cp.hidden_states, pre_hc_head)
        torch.testing.assert_close(out_cp.last_hidden_states, contracted)


def test_qwen4_exp_and_deepseek_v4_targets_expose_mtp_target_only_with_draft():
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    qwen_stub = Qwen4ExpForConditionalGeneration.__new__(
        Qwen4ExpForConditionalGeneration
    )
    qwen_stub.pp_group = SimpleNamespace(is_last_rank=True)
    qwen_stub.capture_aux_hidden_states = True
    qwen_stub.capture_hc_with_aux = False
    qwen_stub.capture_mtp_target_hidden = True
    hc_target = torch.randn(3, 8)
    qwen_stub.model = SimpleNamespace(last_hc_hidden_states=hc_target)
    aux_layers = [torch.randn(3, 2) for _ in range(3)]
    aux_packed = torch.cat(aux_layers, dim=-1)
    last_contracted = torch.randn(3, 2)
    meta_full = LogitsMetadata(
        forward_mode=ForwardMode.EXTEND,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        extend_seq_lens=torch.tensor([3]),
    )

    # 1. Combined aux + MTP capture (speculative_algorithm == "NEXTN"):
    # exposes mtp_target_hidden_states and leaves hidden_states_token_indices=None.
    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dspark",
            return_aux_hidden_state_layer_ids=[1, 2, 3],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.layers.logits_processor.lm_head_vp_group",
            return_value=None,
        ),
    ):
        with patch(
            "sglang.srt.models.qwen3_vl.Qwen3VLForConditionalGeneration.forward",
            return_value=LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=aux_packed,
                last_hidden_states=last_contracted,
            ),
        ):
            out_qwen = qwen_stub.forward(
                torch.zeros(3, dtype=torch.long), torch.arange(3), meta_full
            )
        assert out_qwen.hidden_states is aux_packed
        assert out_qwen.last_hidden_states is last_contracted
        assert out_qwen.mtp_target_hidden_states is hc_target

        # DMTPWorkerV2 inference path (capture_hc_with_aux=True) keeps concatenating
        # HC onto hidden_states and leaves mtp_target_hidden_states=None.
        qwen_stub.capture_hc_with_aux = True
        with patch(
            "sglang.srt.models.qwen3_vl.Qwen3VLForConditionalGeneration.forward",
            return_value=LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=aux_packed,
                last_hidden_states=last_contracted,
            ),
        ):
            out_dmtp = qwen_stub.forward(
                torch.zeros(3, dtype=torch.long), torch.arange(3), meta_full
            )
        assert out_dmtp.hidden_states.shape == (3, 14)
        assert out_dmtp.mtp_target_hidden_states is None
        qwen_stub.capture_hc_with_aux = False

        # Real DeepseekV4ForCausalLM._get_dspark_prefill_tail + real LogitsProcessor
        dsv4_stub = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        nn.Module.__init__(dsv4_stub)
        dsv4_stub.capture_aux_hidden_states = True
        dsv4_stub.capture_mtp_target_hidden = True
        dsv4_stub.model = SimpleNamespace(late_layer_start=None)
        dsv4_stub.lm_head = nn.Linear(2, 12, bias=False)
        dsv4_stub.logits_processor = LogitsProcessor(
            SimpleNamespace(vocab_size=12), skip_all_gather=True
        )
        pre_hc_head = torch.randn(3, 8)
        out_dsv4 = dsv4_stub._postprocess_output(
            ((last_contracted, pre_hc_head), aux_packed),
            torch.zeros(3, dtype=torch.long),
            meta_full,
        )
        torch.testing.assert_close(out_dsv4.hidden_states, aux_packed)
        torch.testing.assert_close(out_dsv4.last_hidden_states, last_contracted)
        assert out_dsv4.mtp_target_hidden_states is pre_hc_head
        assert out_dsv4.hidden_states_token_indices is None

    # 2. Standalone aux capture (capture_mtp_target_hidden=False when no draft):
    # does NOT retain mtp_target_hidden_states.
    qwen_stub.capture_mtp_target_hidden = False
    if True:
        with patch(
            "sglang.srt.models.qwen3_vl.Qwen3VLForConditionalGeneration.forward",
            return_value=LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=aux_packed,
                last_hidden_states=last_contracted,
            ),
        ):
            out_standalone = qwen_stub.forward(
                torch.zeros(3, dtype=torch.long), torch.arange(3), meta_full
            )
        assert out_standalone.mtp_target_hidden_states is None


def test_deepseek_v41_disables_decoder_swa_bounded_replay_for_aux_capture():
    from sglang.srt.arg_groups import deepseek_v4_hook
    from sglang.srt.arg_groups.validation_hook import handle_aux_hidden_state_capture
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig

    fake_mc = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41"))
    fake_cuda = SimpleNamespace(is_cuda=True, is_hip=False)

    # Without aux capture, DeepSeek-V4.1 resolves enable_decoder_swa_bounded_replay=True.
    args_plain = ServerArgs(model_path="dummy", cuda_graph_config=CudaGraphConfig())
    with (
        patch.object(deepseek_v4_hook, "model_config_of", return_value=fake_mc),
        patch.object(deepseek_v4_hook, "get_platform", return_value=fake_cuda),
    ):
        deepseek_v4_hook.validate_deepseek_v41_features(args_plain)
    assert (
        deepseek_v4_hook.resolving_view(args_plain).enable_decoder_swa_bounded_replay
        is True
    )

    # With --enable-return-aux-hidden-states, it auto-resolves to False, preventing
    # late_layer_start from populating hidden_states_token_indices.
    args = ServerArgs(
        model_path="dummy",
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DSPARK",
        return_aux_hidden_state_layer_ids=[4, 8],
        cuda_graph_config=CudaGraphConfig(),
    )
    handle_aux_hidden_state_capture(args)
    with (
        patch.object(deepseek_v4_hook, "model_config_of", return_value=fake_mc),
        patch.object(deepseek_v4_hook, "get_platform", return_value=fake_cuda),
    ):
        deepseek_v4_hook.validate_deepseek_v41_features(args)
    assert (
        deepseek_v4_hook.resolving_view(args).enable_decoder_swa_bounded_replay is False
    )

    # Explicit --enable-decoder-swa-bounded-replay + --enable-return-aux-hidden-states fails fast.
    args_explicit = ServerArgs(
        model_path="dummy",
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DSPARK",
        return_aux_hidden_state_layer_ids=[4, 8],
        enable_decoder_swa_bounded_replay=True,
        cuda_graph_config=CudaGraphConfig(),
    )
    handle_aux_hidden_state_capture(args_explicit)
    with (
        patch.object(deepseek_v4_hook, "model_config_of", return_value=fake_mc),
        pytest.raises(
            ValueError,
            match="--enable-decoder-swa-bounded-replay cannot be combined with --enable-return-aux-hidden-states",
        ),
    ):
        deepseek_v4_hook.validate_deepseek_v41_features(args_explicit)


def test_hc_target_to_qwen4_exp_mtp_to_forward_observer_closed_loop():
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    qwen_mtp = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
    qwen_mtp.hc_count = 4
    qwen_mtp.hidden_size = 2
    qwen_mtp.capture_contracted_hidden = True

    raw_contracted_mtp = torch.tensor(
        [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0], [40.0, 41.0], [50.0, 51.0]]
    )
    raw_hc_mtp = torch.arange(40, dtype=torch.float32).reshape(5, 8)
    target_aux = torch.randn(5, 6)
    target_last_contracted = torch.randn(5, 2)
    target_hc = torch.randn(5, 8)

    draft_fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        batch_size=2,
        extend_seq_lens=torch.tensor([3, 2]),
        extend_seq_lens_cpu=[3, 2],
        return_logprob=False,
        mm_input_embeds=None,
        spec_info=SimpleNamespace(select_index=None),
    )
    seen_draft_target_hidden = {}

    def _hc_draft_forward(fb):
        seen_draft_target_hidden["value"] = batch.spec_info.hidden_states
        out = LogitsProcessorOutput(
            next_token_logits=torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]]),
            hidden_states=raw_contracted_mtp,
        )
        qwen_mtp._set_hc_logits_hidden_states(out, raw_hc_mtp, fb)
        return SimpleNamespace(logits_output=out)

    observer_calls = []
    observer = SimpleNamespace(
        after_forward=lambda b, fb, logits, *, can_run_graph: observer_calls.append(
            (
                logits.hidden_states,
                logits.last_hidden_states,
                logits.mtp_hidden_states.clone(),
            )
        )
        or "HC_OBS_OK"
    )
    (
        spec_worker,
        target_fb,
        _unused_draft_fb,
        _unused_aux,
        _unused_last,
        _unused_raw,
        _unused_cap,
    ) = _build_real_tp_and_eagle_workers(observer=observer)
    spec_worker._draft_worker.draft_runner.forward = _hc_draft_forward
    target_logits = LogitsProcessorOutput(
        next_token_logits=torch.tensor([[0.0, 5.0, 0.0], [4.0, 0.0, 0.0]]),
        hidden_states=target_aux,
        last_hidden_states=target_last_contracted,
        mtp_target_hidden_states=target_hc,
    )
    spec_worker._target_worker._model_runner.forward = (
        lambda _fb, pp_proxy_tensors=None: SimpleNamespace(
            logits_output=target_logits,
            can_run_graph=False,
            expert_distribution_metrics=None,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )
    )

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        hicache_consumer_index=0,
        input_ids=torch.tensor([101, 102, 103, 201, 202]),
        spec_info=None,
        seq_lens=torch.tensor([3, 2]),
        extend_lens=[3, 2],
        reqs=[
            SimpleNamespace(is_prefill_only=False),
            SimpleNamespace(is_prefill_only=False),
        ],
        chunked_req=None,
        chunked_req_next_prompt_token=None,
        global_num_tokens=[5],
        global_num_tokens_for_logprob=[5],
        return_logprob=False,
        sampling_info=SimpleNamespace(
            temperatures=torch.ones(2, 1),
            top_ks=torch.full((2,), 3),
            sampling_seeds=None,
            grammars=None,
        ),
    )

    fb_iter = iter([target_fb, draft_fb])
    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dflash",
            return_aux_hidden_state_layer_ids=[1, 2, 3],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.managers.tp_worker.ForwardBatch.init_new",
            side_effect=lambda *_a, **_kw: next(fb_iter),
        ),
        patch(
            "sglang.srt.managers.tp_worker.is_beam_only_batch",
            return_value=False,
        ),
        patch(
            "sglang.srt.managers.tp_worker.capture_pre_sample_logits",
            lambda *_a, **_kw: None,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.draft_tp_context",
            lambda _layout: nullcontext(),
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.draft_model_scope",
            nullcontext,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
            side_effect=lambda logits, *_a: torch.softmax(logits, dim=-1),
        ),
    ):
        res = spec_worker._forward_prefill_batch(batch)

    # Draft extend received uncontracted [5, 8] HC target streams, NOT [5, 2] or [5, 6].
    assert seen_draft_target_hidden["value"] is target_hc
    # Next draft step seed kept per-request [2, 8] HC streams (rows 2 and 4).
    torch.testing.assert_close(res.next_draft_input.hidden_states, raw_hc_mtp[[2, 4]])
    # ForwardObserver received [5, 6] aux, [5, 2] target last_hidden, and shifted [5, 2] mtp_hidden.
    assert len(observer_calls) == 1
    obs_aux, obs_last, obs_mtp = observer_calls[0]
    assert obs_aux is target_aux
    assert obs_last is target_last_contracted
    torch.testing.assert_close(
        obs_mtp,
        torch.tensor(
            [[0.0, 0.0], [10.0, 11.0], [20.0, 21.0], [0.0, 0.0], [40.0, 41.0]]
        ),
    )
    assert res.forward_auxiliary_output == "HC_OBS_OK"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
