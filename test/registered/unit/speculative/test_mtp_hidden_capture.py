"""Unit tests for --enable-return-mtp-hidden-states via NEXTN / EAGLEWorkerV2."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    resolve_spec_aux_hidden_state_config,
    validate_native_mtp_draft_config,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput, SpecInputType
from sglang.srt.speculative.eagle_worker_v2 import (
    EagleDraftWorker,
    EAGLEWorkerV2,
    _select_target_hidden_states_for_draft,
    shift_prefill_mtp_hidden_states,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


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
            "cannot be combined with EAGLE3",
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


def test_server_args_standalone_mtp_capture_defaults_nextn_and_unchunked():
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


def test_validate_native_mtp_draft_config_checks_mtp_num_hidden_layers_before_trunk():
    target = _fake_model_config("Qwen3_5ForCausalLM", num_layers=36, mtp_layers=1)
    # Draft config did not set num_nextn_predict_layers and still carries trunk num_layers=36;
    # validate_native_mtp_draft_config must read mtp_num_hidden_layers=1 rather than 36.
    draft = _fake_model_config("Qwen3_5ForCausalLMMTP", num_layers=36, mtp_layers=1)
    assert (
        validate_native_mtp_draft_config(
            target_model_config=target, draft_model_config=draft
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
    # Req 0 (len=3): row 0 zero, rows 1..2 <- raw[0..1]
    torch.testing.assert_close(shifted[0], torch.zeros(4))
    torch.testing.assert_close(shifted[1:3], raw[0:2])
    # Req 1 (len=1): row 3 zero
    torch.testing.assert_close(shifted[3], torch.zeros(4))
    # Req 2 (len=2): row 4 zero, row 5 <- raw[4]
    torch.testing.assert_close(shifted[4], torch.zeros(4))
    torch.testing.assert_close(shifted[5], raw[4])

    # Single-token request
    raw_single = torch.ones(1, 4)
    torch.testing.assert_close(
        shift_prefill_mtp_hidden_states(raw_single, [1]), torch.zeros(1, 4)
    )

    with pytest.raises(RuntimeError, match="returned 6 rows for 5"):
        shift_prefill_mtp_hidden_states(raw, [3, 2])


def test_dp_post_forward_mlp_sync_batch_preserves_full_draft_extend_rows():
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


def test_eagle_worker_v2_prefill_captures_mtp_and_preserves_batch_for_observer():
    # Setup a lightweight EAGLEWorkerV2 + EagleDraftWorker harness.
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
        extend_prefix_lens_cpu=[0, 0],
        return_logprob=False,
        mm_input_embeds=None,
    )
    captured_draft_inputs = {}

    def _fake_draft_forward(fb):
        captured_draft_inputs["shifted_input_ids"] = batch.input_ids.clone()
        captured_draft_inputs["target_hidden"] = batch.spec_info.hidden_states
        return SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]]),
                hidden_states=raw_draft_hidden,
            )
        )

    draft_worker.draft_runner.forward = _fake_draft_forward

    orig_ids = torch.tensor([101, 102, 103, 201, 202])
    orig_spec = object()
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=orig_ids,
        spec_info=orig_spec,
        extend_lens=[3, 2],
        seq_lens=torch.tensor([3, 2]),
        reqs=[SimpleNamespace(rid="r0"), SimpleNamespace(rid="r1")],
        chunked_req=None,
        chunked_req_next_prompt_token=None,
        sampling_info=SimpleNamespace(
            temperatures=torch.ones(2, 1),
            top_ks=torch.full((2,), 3),
            sampling_seed=None,
        ),
    )

    aux_packed = torch.randn(5, 6)
    target_last_hidden = torch.randn(5, 2)
    target_fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    target_logits = LogitsProcessorOutput(
        next_token_logits=torch.randn(2, 3),
        hidden_states=aux_packed,
        last_hidden_states=target_last_hidden,
    )

    observer_snapshots = []

    def _after_forward(obs_batch, obs_fb, obs_logits, *, can_run_graph):
        observer_snapshots.append(
            dict(
                input_ids=obs_batch.input_ids.clone(),
                spec_info=obs_batch.spec_info,
                fb=obs_fb,
                aux=obs_logits.hidden_states,
                last=obs_logits.last_hidden_states,
                mtp=obs_logits.mtp_hidden_states.clone(),
                can_run_graph=can_run_graph,
            )
        )
        return "AUX_DEVICE_OUT"

    observer = SimpleNamespace(after_forward=_after_forward)
    target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(forward_observer=observer)
    )

    def _target_fwd(b, **kwargs):
        assert kwargs.get("run_forward_observer") is False
        return GenerationBatchResult(
            logits_output=target_logits,
            next_token_ids=torch.tensor([999, 888]),
            can_run_cuda_graph=False,
            observer_forward_batch=target_fb,
        )

    def _maybe_run_obs(b, fb, res):
        res.forward_auxiliary_output = observer.after_forward(
            b, fb, res.logits_output, can_run_graph=res.can_run_cuda_graph
        )

    target_worker.forward_batch_generation = _target_fwd
    target_worker.maybe_run_forward_observer = _maybe_run_obs

    spec_worker = EAGLEWorkerV2.__new__(EAGLEWorkerV2)
    spec_worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
    spec_worker._target_worker = target_worker
    spec_worker._draft_worker = draft_worker

    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            aux_hidden_state_capture="dflash",
            return_aux_hidden_state_layer_ids=[1, 2, 3],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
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
            "sglang.srt.speculative.eagle_worker_v2.ForwardBatch.init_new",
            return_value=draft_fb,
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.renorm_draft_probs",
            side_effect=lambda logits, *_a: torch.softmax(logits, dim=-1),
        ),
    ):
        result = spec_worker._forward_prefill_batch(batch)

    # 1. Draft extend received shifted tokens [102, 103, 999, 202, 888] and target_last_hidden (NOT packed aux).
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

    # 3. ForwardObserver ran ONCE after MTP capture, with unmutated batch.input_ids & batch.spec_info!
    assert len(observer_snapshots) == 1
    snap = observer_snapshots[0]
    assert snap["input_ids"].tolist() == [101, 102, 103, 201, 202]
    assert snap["spec_info"] is orig_spec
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
    out_full = LogitsProcessorOutput(next_token_logits=None, hidden_states=contracted)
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
    out_last = LogitsProcessorOutput(next_token_logits=None, hidden_states=contracted)
    stub._set_hc_logits_hidden_states(out_last, hc_states, fb_last)
    assert out_last.last_hidden_states is None
    torch.testing.assert_close(out_last.hidden_states, hc_states[[2, 4]])


def test_deepseek_v4_nextn_keeps_contracted_full_states_on_last_hidden():
    from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

    stub = DeepseekV4ForCausalLMNextN.__new__(DeepseekV4ForCausalLMNextN)
    contracted = torch.randn(4, 2)
    pre_hc_head = torch.randn(4, 8)
    stub.model = lambda ids, pos, fb: (contracted, pre_hc_head)
    stub.lm_head = None
    stub.logits_processor = lambda ids, hs, head, fb, **kw: LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=kw["hidden_states_before_norm"],
    )

    ids = torch.zeros(4, dtype=torch.long)
    pos = torch.arange(4, dtype=torch.long)

    out_full = stub.forward(
        ids, pos, SimpleNamespace(capture_hidden_mode=CaptureHiddenMode.FULL)
    )
    assert out_full.hidden_states is pre_hc_head
    assert out_full.last_hidden_states is contracted

    out_last = stub.forward(
        ids, pos, SimpleNamespace(capture_hidden_mode=CaptureHiddenMode.LAST)
    )
    assert out_last.hidden_states is pre_hc_head
    assert out_last.last_hidden_states is None


def test_qwen4_exp_and_deepseek_v4_targets_expose_mtp_target_hidden_states():
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    qwen_stub = Qwen4ExpForConditionalGeneration.__new__(
        Qwen4ExpForConditionalGeneration
    )
    qwen_stub.pp_group = SimpleNamespace(is_last_rank=True)
    qwen_stub.capture_aux_hidden_states = True
    qwen_stub.capture_hc_with_aux = False
    qwen_stub.model = SimpleNamespace(last_hc_hidden_states=torch.randn(3, 8))
    aux_packed = torch.randn(3, 6)
    last_contracted = torch.randn(3, 2)
    fb_full = SimpleNamespace(capture_hidden_mode=CaptureHiddenMode.FULL)

    with patch(
        "sglang.srt.models.qwen3_vl.Qwen3VLForConditionalGeneration.forward",
        return_value=LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=aux_packed,
            last_hidden_states=last_contracted,
        ),
    ):
        out_qwen = qwen_stub.forward(
            torch.zeros(3, dtype=torch.long), torch.arange(3), fb_full
        )
    assert out_qwen.hidden_states is aux_packed
    assert out_qwen.last_hidden_states is last_contracted
    assert out_qwen.mtp_target_hidden_states is qwen_stub.model.last_hc_hidden_states

    dsv4_stub = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    dsv4_stub.capture_aux_hidden_states = True
    dsv4_stub.lm_head = None
    dsv4_stub._get_dspark_prefill_tail = lambda _fb: None
    pre_hc_head = torch.randn(3, 8)
    dsv4_stub.logits_processor = lambda *_a, **_k: LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=aux_packed,
        last_hidden_states=last_contracted,
    )
    out_dsv4 = dsv4_stub._postprocess_output(
        ((last_contracted, pre_hc_head), aux_packed),
        torch.zeros(3, dtype=torch.long),
        fb_full,
    )
    assert out_dsv4.hidden_states is aux_packed
    assert out_dsv4.last_hidden_states is last_contracted
    assert out_dsv4.mtp_target_hidden_states is pre_hc_head


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
