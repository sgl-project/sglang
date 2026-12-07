"""Unit tests for --enable-return-mtp-hidden-states (native MTP capture)."""

import gc
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    resolve_spec_aux_hidden_state_config,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.state_capturer.mtp_hidden import (
    MTPHiddenCapturer,
    assemble_shifted_mtp_hidden_states,
    build_shifted_mtp_inputs,
    validate_native_mtp_draft_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _FakeReq:
    def __init__(self, rid: str, fill_ids=None):
        self.rid = rid
        self.origin_input_ids = fill_ids


# --- ServerArgs validation ---------------------------------------------------


@pytest.mark.parametrize(
    "fields,match",
    [
        (
            dict(enable_return_mtp_hidden_states=True),
            "requires --disable-radix-cache",
        ),
        (
            dict(
                enable_return_mtp_hidden_states=True,
                disable_radix_cache=True,
                speculative_algorithm="NEXTN",
            ),
            "cannot be combined with live speculative decoding",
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
                pp_size=2,
            ),
            "only supports pp_size == 1",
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


def test_server_args_standalone_mtp_capture():
    from sglang.srt.runtime_context import get_exec, get_spec

    with published_topology(
        enable_return_mtp_hidden_states=True,
        disable_radix_cache=True,
    ):
        features = get_exec().features
        assert features.enable_return_mtp_hidden_states is True
        assert get_spec().speculative_algorithm is None
        assert features.return_hidden_states_mode == "full"
        assert features.aux_hidden_state_capture is None


def test_server_args_combined_aux_and_mtp_capture():
    from sglang.srt.runtime_context import get_exec, get_spec

    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[1, 2, 3],
        enable_return_mtp_hidden_states=True,
        disable_radix_cache=True,
    ):
        features = get_exec().features
        assert features.aux_hidden_state_capture == "dflash"
        assert features.enable_return_mtp_hidden_states is True
        assert get_spec().speculative_algorithm is None
        assert features.return_hidden_states_mode == "full"


# --- Native MTP config validation & spec_aux_hidden_state resolution ---------


def _fake_model_config(arch: str, *, num_nextn=None, mtp_num_layers=None):
    text_cfg = SimpleNamespace()
    if mtp_num_layers is not None:
        text_cfg.mtp_num_hidden_layers = mtp_num_layers
    if num_nextn is not None:
        text_cfg.num_nextn_predict_layers = num_nextn
    hf_cfg = SimpleNamespace(architectures=[arch])
    return SimpleNamespace(
        hf_config=hf_cfg,
        hf_text_config=text_cfg,
        num_nextn_predict_layers=num_nextn,
        num_hidden_layers=1,
        is_hybrid_swa=False,
        is_compressed_kv_arch=False,
        swa_attention_layer_ids=[],
    )


def test_validate_native_mtp_draft_config_accepts_native_mapping():
    target = _fake_model_config("Qwen3_5MoeForConditionalGeneration", mtp_num_layers=1)
    draft = _fake_model_config("Qwen3_5ForCausalLMMTP", num_nextn=1)
    assert (
        validate_native_mtp_draft_config(
            target_model_config=target, draft_model_config=draft
        )
        == 1
    )


def test_validate_native_mtp_draft_config_rejects_unmapped_arch():
    target = _fake_model_config("Qwen3ForCausalLM")
    draft = _fake_model_config("Qwen3ForCausalLM")
    with pytest.raises(ValueError, match="no native MTP draft mapping"):
        validate_native_mtp_draft_config(
            target_model_config=target, draft_model_config=draft
        )


def test_validate_native_mtp_draft_config_rejects_zero_mtp_layers():
    target = _fake_model_config("Qwen3_5MoeForConditionalGeneration", mtp_num_layers=0)
    draft = _fake_model_config("Qwen3_5ForCausalLMMTP", num_nextn=1)
    with pytest.raises(ValueError, match="mtp_num_hidden_layers=0"):
        validate_native_mtp_draft_config(
            target_model_config=target, draft_model_config=draft
        )


def test_resolve_spec_aux_populates_mtp_draft_config():
    target = _fake_model_config("Qwen3_5MoeForConditionalGeneration", mtp_num_layers=1)
    draft = _fake_model_config("Qwen3_5ForCausalLMMTP", num_nextn=1)
    with (
        published_topology(
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.model_executor.model_runner_components."
            "spec_aux_hidden_state.ModelConfig.from_server_args",
            return_value=draft,
        ) as mock_from_args,
    ):
        cfg = resolve_spec_aux_hidden_state_config(
            server_args=None,
            model_config=target,
            spec_algorithm=SpeculativeAlgorithm.from_string(None),
            is_draft_worker=False,
        )
    mock_from_args.assert_called_once_with(
        None, is_draft_model=True, speculative_algorithm="NEXTN"
    )
    assert cfg.draft_model_config is draft
    assert cfg.draft_kv_num_layers == 1
    assert cfg.eagle_draft_num_layers == 1


def test_resolve_spec_aux_noop_when_mtp_disabled():
    target = _fake_model_config("Qwen3ForCausalLM")
    with published_topology():
        cfg = resolve_spec_aux_hidden_state_config(
            server_args=None,
            model_config=target,
            spec_algorithm=SpeculativeAlgorithm.from_string(None),
            is_draft_worker=False,
        )
    assert cfg.draft_model_config is None
    assert cfg.eagle_draft_num_layers is None


# --- Shifted input/output alignment & chunked prefill ------------------------


def test_shifted_inputs_and_outputs_variable_length_batch():
    # Three requests with lengths 4, 1, 3 (total 8 tokens)
    r1 = _FakeReq("r1", fill_ids=[10, 11, 12, 13])
    r2 = _FakeReq("r2", fill_ids=[20])
    r3 = _FakeReq("r3", fill_ids=[30, 31, 32])
    reqs = [r1, r2, r3]
    input_ids = torch.tensor([10, 11, 12, 13, 20, 30, 31, 32], dtype=torch.long)
    orig_ids = input_ids.clone()
    mm = torch.arange(8 * 2, dtype=torch.float32).reshape(8, 2)
    orig_mm = mm.clone()

    draft_ids, rotated_mm, plans = build_shifted_mtp_inputs(
        input_ids=input_ids,
        reqs=reqs,
        extend_lens=[4, 1, 3],
        prefix_lens=[0, 0, 0],
        decoding_req_ids=set(),
        mm_input_embeds=mm,
    )
    # Must never mutate inputs.
    torch.testing.assert_close(input_ids, orig_ids)
    torch.testing.assert_close(mm, orig_mm)

    assert draft_ids.tolist() == [11, 12, 13, 0, 0, 31, 32, 0]
    torch.testing.assert_close(rotated_mm[0:3], mm[1:4])
    torch.testing.assert_close(rotated_mm[5:7], mm[6:8])

    # Toy causal MTP: raw[k] = [draft_ids[k], target_h[k]]
    target_h = torch.arange(8, dtype=torch.float32).unsqueeze(-1)
    raw = torch.stack([draft_ids.float(), target_h.squeeze(-1)], dim=-1)
    pending = {}
    out = assemble_shifted_mtp_hidden_states(
        raw_mtp_hidden=raw,
        plans=plans,
        pending_boundary_hidden=pending,
        reqs=reqs,
    )
    assert pending == {}
    expected = torch.tensor(
        [
            [0.0, 0.0],  # r1[0]: zero pad
            [11.0, 0.0],  # r1[1]: (id[1]=11, h[0]=0)
            [12.0, 1.0],  # r1[2]: (id[2]=12, h[1]=1)
            [13.0, 2.0],  # r1[3]: (id[3]=13, h[2]=2)
            [0.0, 0.0],  # r2[0]: L=1 -> zero pad
            [0.0, 0.0],  # r3[0]: zero pad
            [31.0, 5.0],  # r3[1]: (id[1]=31, h[0]=5)
            [32.0, 6.0],  # r3[2]: (id[2]=32, h[1]=6)
        ]
    )
    torch.testing.assert_close(out, expected)


def test_chunked_prefill_matches_unchunked_elementwise():
    full_ids = [101, 102, 103, 104, 105, 106, 107]
    target_h = torch.randn(len(full_ids), 4)

    def _toy_mtp(draft_ids, hidden):
        return hidden * 2.0 + draft_ids.float().unsqueeze(-1)

    # Unchunked reference
    req_full = _FakeReq("full", fill_ids=full_ids)
    d_full, _, p_full = build_shifted_mtp_inputs(
        input_ids=torch.tensor(full_ids, dtype=torch.long),
        reqs=[req_full],
        extend_lens=[len(full_ids)],
        prefix_lens=[0],
        decoding_req_ids=set(),
    )
    ref = assemble_shifted_mtp_hidden_states(
        raw_mtp_hidden=_toy_mtp(d_full, target_h),
        plans=p_full,
        pending_boundary_hidden={},
        reqs=[req_full],
    )

    # 3-chunk prefill: chunks of lengths 3, 2, 2
    req_chunked = _FakeReq("chunked", fill_ids=full_ids)
    pending = {}
    chunks = []
    offset = 0
    for clen in (3, 2, 2):
        c_ids = torch.tensor(full_ids[offset : offset + clen], dtype=torch.long)
        c_h = target_h[offset : offset + clen]
        d_c, _, p_c = build_shifted_mtp_inputs(
            input_ids=c_ids,
            reqs=[req_chunked],
            extend_lens=[clen],
            prefix_lens=[offset],
            decoding_req_ids=set(),
        )
        out_c = assemble_shifted_mtp_hidden_states(
            raw_mtp_hidden=_toy_mtp(d_c, c_h),
            plans=p_c,
            pending_boundary_hidden=pending,
            reqs=[req_chunked],
        )
        chunks.append(out_c)
        offset += clen

    assert pending == {}
    torch.testing.assert_close(torch.cat(chunks, dim=0), ref)


def test_chunked_prefill_uses_batch_chunked_req_next_prompt_token():
    # Real SGLang chunked prefill slices fill_ids to the current chunk while
    # ScheduleBatch exposes chunked_req + chunked_req_next_prompt_token.
    req = _FakeReq("chunked_tok", fill_ids=None)
    draft_ids, _, plans = build_shifted_mtp_inputs(
        input_ids=torch.tensor([10, 11, 12], dtype=torch.long),
        reqs=[req],
        extend_lens=[3],
        prefix_lens=[0],
        decoding_req_ids=set(),
        chunked_req=req,
        chunked_req_next_prompt_token=77,
    )
    assert draft_ids.tolist() == [11, 12, 77]
    assert plans[0].has_more_chunks is True


def test_mixed_batch_leaves_decode_rows_zero():
    prefill_req = _FakeReq("p1", fill_ids=[10, 11, 12])
    decode_req = _FakeReq("d1", fill_ids=[99])
    reqs = [prefill_req, decode_req]
    input_ids = torch.tensor([10, 11, 12, 99], dtype=torch.long)
    draft_ids, _, plans = build_shifted_mtp_inputs(
        input_ids=input_ids,
        reqs=reqs,
        extend_lens=[3, 1],
        prefix_lens=[0, 5],
        decoding_req_ids={id(decode_req)},
    )
    raw = torch.ones(4, 3)
    out = assemble_shifted_mtp_hidden_states(
        raw_mtp_hidden=raw,
        plans=plans,
        pending_boundary_hidden={},
        reqs=reqs,
    )
    torch.testing.assert_close(out[0], torch.zeros(3))
    torch.testing.assert_close(out[1:3], torch.ones(2, 3))
    torch.testing.assert_close(out[3], torch.zeros(3))


def test_unexpected_prefix_hit_fails_fast():
    req = _FakeReq("radix_hit", fill_ids=[1, 2, 3, 4])
    _, _, plans = build_shifted_mtp_inputs(
        input_ids=torch.tensor([3, 4], dtype=torch.long),
        reqs=[req],
        extend_lens=[2],
        prefix_lens=[2],
        decoding_req_ids=set(),
    )
    with pytest.raises(RuntimeError, match="--disable-radix-cache"):
        assemble_shifted_mtp_hidden_states(
            raw_mtp_hidden=torch.ones(2, 4),
            plans=plans,
            pending_boundary_hidden={},
            reqs=[req],
        )


def test_aborted_chunked_request_releases_boundary_state_on_gc():
    pending = {}
    req = _FakeReq("aborted", fill_ids=[1, 2, 3, 4])
    _, _, plans = build_shifted_mtp_inputs(
        input_ids=torch.tensor([1, 2], dtype=torch.long),
        reqs=[req],
        extend_lens=[2],
        prefix_lens=[0],
        decoding_req_ids=set(),
    )
    assemble_shifted_mtp_hidden_states(
        raw_mtp_hidden=torch.ones(2, 4),
        plans=plans,
        pending_boundary_hidden=pending,
        reqs=[req],
    )
    assert "aborted" in pending
    del req
    gc.collect()
    assert "aborted" not in pending


# --- MTPHiddenCapturer.capture integration (mocked runner) -------------------


def _make_stub_capturer():
    capturer = MTPHiddenCapturer.__new__(MTPHiddenCapturer)
    capturer.speculative_algorithm = SpeculativeAlgorithm.from_string("NEXTN")
    capturer.parallel_layout = None
    capturer._pending_boundary_hidden = {}
    capturer.draft_runner = MagicMock()
    return capturer


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.IDLE])
def test_capture_skips_decode_and_idle_batches(mode):
    capturer = _make_stub_capturer()
    batch = SimpleNamespace(reqs=[], decoding_reqs=None)
    fb = SimpleNamespace(forward_mode=mode)
    out = LogitsProcessorOutput(next_token_logits=None)

    capturer.capture(batch, fb, out)

    capturer.draft_runner.forward.assert_not_called()
    assert out.mtp_hidden_states is None


@pytest.mark.parametrize("use_aux", [False, True])
def test_capture_attaches_shifted_mtp_without_mutating_batch(use_aux):
    capturer = _make_stub_capturer()
    req = _FakeReq("r0", fill_ids=[5, 6, 7])
    input_ids = torch.tensor([5, 6, 7], dtype=torch.long)
    orig_ids = input_ids.clone()
    target_h = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    batch = SimpleNamespace(reqs=[req], decoding_reqs=None, input_ids=input_ids)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=input_ids,
        extend_seq_lens_cpu=[3],
        extend_prefix_lens_cpu=[0],
        iteration_ids=None,
    )
    logits_out = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.zeros(3, 6) if use_aux else target_h,
        last_hidden_states=target_h if use_aux else None,
    )

    draft_fb = SimpleNamespace()

    def _fake_forward(dfb):
        assert dfb.input_ids.tolist() == [6, 7, 0]
        torch.testing.assert_close(dfb.spec_info.hidden_states, target_h)
        assert dfb.return_logprob is False
        assert dfb.spec_algorithm == SpeculativeAlgorithm.from_string("NEXTN")
        raw = dfb.spec_info.hidden_states + dfb.input_ids.float().unsqueeze(-1)
        return SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None, hidden_states=raw
            )
        )

    capturer.draft_runner.forward.side_effect = _fake_forward

    from contextlib import nullcontext

    with (
        patch("sglang.srt.state_capturer.mtp_hidden.draft_pp_context", nullcontext),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.draft_tp_context",
            lambda _layout: nullcontext(),
        ),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.speculative_moe_backend_context",
            nullcontext,
        ),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.speculative_moe_a2a_backend_context",
            nullcontext,
        ),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.ForwardBatch.init_new",
            return_value=draft_fb,
        ) as mock_init_new,
    ):
        capturer.capture(batch, fb, logits_out)

    mock_init_new.assert_called_once_with(
        batch,
        capturer.draft_runner,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        return_hidden_states_before_norm=False,
        iteration_ids=None,
    )
    torch.testing.assert_close(batch.input_ids, orig_ids)
    torch.testing.assert_close(fb.input_ids, orig_ids)

    expected = torch.tensor([[0.0, 0.0], [7.0, 8.0], [10.0, 11.0]])
    torch.testing.assert_close(logits_out.mtp_hidden_states, expected)


# --- Multi-stream HC models (Qwen4-Exp / Qwen3.8-Flash-Next & DeepSeek-V4) ---


def test_capture_prefers_mtp_target_hidden_states_for_hc_models():
    """HC models pass [N, hc * D] via mtp_target_hidden_states and output [N, D]."""
    capturer = _make_stub_capturer()
    req = _FakeReq("hc0", fill_ids=[10, 11, 12])
    input_ids = torch.tensor([10, 11, 12], dtype=torch.long)
    hc_target = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)
    contracted_last = torch.zeros(3, 2)

    batch = SimpleNamespace(reqs=[req], decoding_reqs=None, input_ids=input_ids)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        input_ids=input_ids,
        extend_seq_lens_cpu=[3],
        extend_prefix_lens_cpu=[0],
        iteration_ids=None,
    )
    logits_out = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=torch.zeros(3, 6),  # packed aux
        last_hidden_states=contracted_last,
        mtp_target_hidden_states=hc_target,
    )

    draft_fb = SimpleNamespace()

    def _fake_hc_mtp_forward(dfb):
        # Draft MTP must receive the full HC width [3, 8], not contracted [3, 2].
        torch.testing.assert_close(dfb.spec_info.hidden_states, hc_target)
        # Contracted post-norm output has shape [3, 2].
        raw = dfb.spec_info.hidden_states.view(3, 4, 2).mean(dim=1)
        return SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None, hidden_states=raw
            )
        )

    capturer.draft_runner.forward.side_effect = _fake_hc_mtp_forward

    from contextlib import nullcontext

    with (
        patch("sglang.srt.state_capturer.mtp_hidden.draft_pp_context", nullcontext),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.draft_tp_context",
            lambda _layout: nullcontext(),
        ),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.speculative_moe_backend_context",
            nullcontext,
        ),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.speculative_moe_a2a_backend_context",
            nullcontext,
        ),
        patch(
            "sglang.srt.state_capturer.mtp_hidden.ForwardBatch.init_new",
            return_value=draft_fb,
        ),
    ):
        capturer.capture(batch, fb, logits_out)

    expected_raw = hc_target.view(3, 4, 2).mean(dim=1)
    assert logits_out.mtp_hidden_states.shape == (3, 2)
    torch.testing.assert_close(logits_out.mtp_hidden_states[0], torch.zeros(2))
    torch.testing.assert_close(logits_out.mtp_hidden_states[1:], expected_raw[:-1])


def test_qwen4_exp_mtp_respects_capture_contracted_flag():
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    stub = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
    stub.hc_count = 4
    stub.hidden_size = 2

    contracted = torch.randn(5, 2)
    hc_states = torch.randn(5, 8)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor([3, 2]),
        spec_info=SimpleNamespace(select_index=None),
    )

    # Capture-only mode: keeps full-sequence contracted [5, 2] untouched.
    stub._capture_contracted_mtp_hidden = True
    out_capture = LogitsProcessorOutput(
        next_token_logits=None, hidden_states=contracted
    )
    stub._set_hc_logits_hidden_states(out_capture, hc_states, fb)
    assert out_capture.hidden_states is contracted

    # Stock speculative serving: keeps existing last-token HC behavior [2, 8].
    stub._capture_contracted_mtp_hidden = False
    out_stock = LogitsProcessorOutput(next_token_logits=None, hidden_states=contracted)
    stub._set_hc_logits_hidden_states(out_stock, hc_states, fb)
    assert out_stock.hidden_states.shape == (2, 8)
    torch.testing.assert_close(out_stock.hidden_states, hc_states[[2, 4]])


def test_deepseek_v4_nextn_respects_capture_contracted_flag():
    from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

    stub = DeepseekV4ForCausalLMNextN.__new__(DeepseekV4ForCausalLMNextN)
    contracted = torch.randn(4, 2)
    pre_hc_head = torch.randn(4, 8)
    stub.model = lambda ids, pos, fb: (contracted, pre_hc_head)
    stub.lm_head = None

    recorded = []

    def _fake_lp(input_ids, hidden_states, lm_head, forward_batch, **kwargs):
        recorded.append((hidden_states, kwargs.get("hidden_states_before_norm")))
        return LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden_states
        )

    stub.logits_processor = _fake_lp
    ids = torch.zeros(4, dtype=torch.long)
    pos = torch.arange(4, dtype=torch.long)

    stub._capture_contracted_mtp_hidden = True
    stub.forward(ids, pos, SimpleNamespace())
    assert recorded[-1][0] is contracted
    assert recorded[-1][1] is None

    stub._capture_contracted_mtp_hidden = False
    stub.forward(ids, pos, SimpleNamespace())
    assert recorded[-1][0] is contracted
    assert recorded[-1][1] is pre_hc_head


def test_qwen4_exp_target_preserves_aux_and_exposes_mtp_target_hc():
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    stub = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    stub.pp_group = SimpleNamespace(is_last_rank=True)
    stub.capture_aux_hidden_states = False
    layer0 = SimpleNamespace(_is_layer_to_capture=True)
    stub.model = SimpleNamespace(
        layers=[layer0],
        last_hc_hidden_states=torch.randn(3, 8),
        _dflash_completed_layer_ids=(),
    )
    stub.set_dflash_layers_to_capture([5, 15, 25, 35, 45])
    assert stub.capture_aux_hidden_states is True
    assert stub.model._dflash_completed_layer_ids == (5, 15, 25, 35, 45)
    assert layer0._is_layer_to_capture is False

    aux_packed = torch.randn(3, 10)
    last_contracted = torch.randn(3, 2)
    fb = SimpleNamespace(capture_hidden_mode=CaptureHiddenMode.FULL)

    with (
        published_topology(
            enable_return_aux_hidden_states=True,
            speculative_algorithm="DFLASH",
            return_aux_hidden_state_layer_ids=[5, 15, 25, 35, 45],
            enable_return_mtp_hidden_states=True,
            disable_radix_cache=True,
        ),
        patch(
            "sglang.srt.models.qwen3_vl.Qwen3VLForConditionalGeneration.forward",
            return_value=LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=aux_packed,
                last_hidden_states=last_contracted,
            ),
        ),
    ):
        out = stub.forward(torch.zeros(3, dtype=torch.long), torch.arange(3), fb)
    # Packed aux hidden states must NOT be clobbered by HC states.
    assert out.hidden_states is aux_packed
    assert out.last_hidden_states is last_contracted
    assert out.mtp_target_hidden_states is stub.model.last_hc_hidden_states


def test_deepseek_v4_target_exposes_pre_hc_head_only_when_mtp_capture_enabled():
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

    stub = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    stub.capture_aux_hidden_states = True
    stub.lm_head = None
    stub._get_dspark_prefill_tail = lambda _fb: None

    contracted = torch.randn(3, 2)
    pre_hc_head = torch.randn(3, 8)
    aux_packed = torch.randn(3, 6)
    stub.logits_processor = lambda *_a, **_k: LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=aux_packed,
        last_hidden_states=contracted,
    )

    ids = torch.zeros(3, dtype=torch.long)
    fb = SimpleNamespace(capture_hidden_mode=CaptureHiddenMode.FULL)

    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DSPARK",
        return_aux_hidden_state_layer_ids=[1, 2, 3],
        enable_return_mtp_hidden_states=True,
        disable_radix_cache=True,
    ):
        out_on = stub._postprocess_output(
            ((contracted, pre_hc_head), aux_packed), ids, fb
        )
    assert out_on.hidden_states is aux_packed
    assert out_on.last_hidden_states is contracted
    assert out_on.mtp_target_hidden_states is pre_hc_head

    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DSPARK",
        return_aux_hidden_state_layer_ids=[1, 2, 3],
    ):
        out_off = stub._postprocess_output(
            ((contracted, pre_hc_head), aux_packed), ids, fb
        )
    assert out_off.mtp_target_hidden_states is None


def test_return_aux_hidden_state_source_validation_and_qwen4_modes():
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    # CLI validation: requires --enable-return-aux-hidden-states and valid source
    with pytest.raises(ValueError, match="requires --enable-return-aux-hidden-states"):
        ServerArgs(
            model_path="dummy", return_aux_hidden_state_source="post_next_hc_mix"
        ).resolve_once()

    with pytest.raises(ValueError, match="layer_output_mean"):
        ServerArgs(
            model_path="dummy",
            enable_return_aux_hidden_states=True,
            speculative_algorithm="DFLASH",
            return_aux_hidden_state_layer_ids=[0, 1],
            return_aux_hidden_state_source="bogus",
        ).resolve_once()

    for src in ("layer_output_mean", "post_next_hc_mix"):
        args = ServerArgs(
            model_path="dummy",
            enable_return_aux_hidden_states=True,
            speculative_algorithm="DFLASH",
            return_aux_hidden_state_layer_ids=[0, 3],
            return_aux_hidden_state_source=src,
        )
        args.resolve_once()
        assert args.return_aux_hidden_state_source == src

    # Qwen4ExpForConditionalGeneration.set_dflash_layers_to_capture configures both modes
    layers = [SimpleNamespace(_is_layer_to_capture=False) for _ in range(4)]
    model_stub = SimpleNamespace(
        layers=layers,
        _dflash_capture_source=None,
        _dflash_completed_layer_ids=(),
        _dflash_capture_final_hc_mix=False,
    )
    wrapper = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    wrapper.pp_group = SimpleNamespace(is_last_rank=True)
    wrapper.model = model_stub
    wrapper.capture_aux_hidden_states = False

    # Mode 1: layer_output_mean
    wrapper.set_dflash_layers_to_capture([0, 3], source="layer_output_mean")
    assert model_stub._dflash_capture_source == "layer_output_mean"
    assert model_stub._dflash_completed_layer_ids == (0, 3)
    assert model_stub._dflash_capture_final_hc_mix is False
    assert [layer._is_layer_to_capture for layer in layers] == [
        False,
        False,
        False,
        False,
    ]

    # Mode 2: post_next_hc_mix (layer 0 -> layer 1 entry, layer 3 -> final hc_mixer)
    wrapper.set_dflash_layers_to_capture([0, 3], source="post_next_hc_mix")
    assert model_stub._dflash_capture_source == "post_next_hc_mix"
    assert model_stub._dflash_completed_layer_ids == ()
    assert model_stub._dflash_capture_final_hc_mix is True
    assert [layer._is_layer_to_capture for layer in layers] == [
        False,
        True,
        False,
        False,
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
