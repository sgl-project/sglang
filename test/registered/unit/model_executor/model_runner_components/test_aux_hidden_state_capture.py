"""Unit tests for --enable-return-aux-hidden-states (aux capture without a draft)."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    configure_aux_hidden_state_capture,
)
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    resolve_spec_aux_hidden_state_config,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB, HIDDEN, NUM_AUX = 11, 4, 3


def _resolve(*, is_draft_worker=False, num_layers=32, num_loops=1):
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            num_hidden_layers=num_layers, num_loops=num_loops
        )
    )
    return resolve_spec_aux_hidden_state_config(
        server_args=None,
        model_config=model_config,
        spec_algorithm=SpeculativeAlgorithm.from_string(None),
        is_draft_worker=is_draft_worker,
    )


# --- server arguments --------------------------------------------------------


@pytest.mark.parametrize(
    "fields,match",
    [
        (
            dict(return_aux_hidden_state_layer_ids=[1, 2]),
            "requires --enable-return-aux-hidden-states",
        ),
        (
            dict(return_aux_hidden_state_source="layer_output_mean"),
            "requires --enable-return-aux-hidden-states",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="DFLASH",
                return_aux_hidden_state_layer_ids=[0, 1],
                return_aux_hidden_state_source="invalid_source",
            ),
            "layer_output_mean",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="DSPARK",
                return_aux_hidden_state_layer_ids=[0, 1],
                return_aux_hidden_state_source="layer_output_mean",
            ),
            "only supported with DFLASH",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="EAGLE3",
                return_aux_hidden_state_source="layer_output_mean",
            ),
            "only supported with DFLASH",
        ),
        (
            dict(enable_return_aux_hidden_states=True),
            "needs --speculative-algorithm",
        ),
        (
            dict(enable_return_aux_hidden_states=True, speculative_algorithm="EAGLE"),
            "needs --speculative-algorithm",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="EAGLE3",
                speculative_draft_model_path="draft",
            ),
            "drop --speculative-draft-model-path",
        ),
        (
            dict(enable_return_aux_hidden_states=True, speculative_algorithm="DFLASH"),
            "requires --return-aux-hidden-state-layer-ids",
        ),
        (
            dict(enable_return_aux_hidden_states=True, speculative_algorithm="DSPARK"),
            "requires --return-aux-hidden-state-layer-ids",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="EAGLE3",
                pp_size=2,
            ),
            "only supports pp_size == 1",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="EAGLE3",
                return_aux_hidden_state_layer_ids=[],
            ),
            "must not be empty",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="DFLASH",
                return_aux_hidden_state_layer_ids=[1, 1],
            ),
            "must not repeat",
        ),
        (
            dict(
                enable_return_aux_hidden_states=True,
                speculative_algorithm="DFLASH",
                return_aux_hidden_state_layer_ids=[-1],
            ),
            "must be non-negative",
        ),
    ],
)
def test_invalid_combinations_are_rejected(fields, match):
    with pytest.raises(ValueError, match=match):
        ServerArgs(model_path="dummy", **fields).resolve_once()


# --- aux capture config ------------------------------------------------------


def test_eagle3_capture_without_draft():
    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="EAGLE3",
        return_aux_hidden_state_layer_ids=[1, 5],
    ):
        config = _resolve()
    assert config.eagle_use_aux_hidden_state
    assert config.eagle_aux_hidden_state_layer_ids == [1, 5]
    assert not config.dflash_use_aux_hidden_state
    # No draft runs, so the KV pool must not reserve draft layers.
    assert config.eagle_draft_num_layers is None
    assert config.dflash_draft_num_layers is None


@pytest.mark.parametrize("method,is_dspark", [("dflash", False), ("dspark", True)])
def test_dflash_family_capture_without_draft(method, is_dspark):
    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm=method.upper(),
        return_aux_hidden_state_layer_ids=[1, 16, 31],
    ):
        config = _resolve()
    assert config.dflash_use_aux_hidden_state
    assert config.dflash_target_layer_ids == [1, 16, 31]
    assert config.is_dspark is is_dspark
    assert not config.eagle_use_aux_hidden_state
    assert config.dflash_draft_num_layers is None


def test_draft_runner_never_captures():
    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[1],
    ):
        config = _resolve(is_draft_worker=True)
    assert not config.dflash_use_aux_hidden_state


def test_layer_id_beyond_target_depth_is_rejected():
    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[1, 8],
    ):
        with pytest.raises(ValueError, match="out of range"):
            _resolve(num_layers=8)


def test_loop_models_span_num_hidden_layers_times_num_loops():
    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[1, 12],
    ):
        config = _resolve(num_layers=8, num_loops=2)
    assert config.dflash_target_layer_ids == [1, 12]


class _Model:
    def __init__(self, *hooks):
        self.calls = []
        for hook in hooks:
            setattr(self, hook, lambda ids, _hook=hook: self.calls.append((_hook, ids)))


def test_model_without_eagle3_hook_is_rejected():
    with pytest.raises(ValueError, match="set_eagle3_layers_to_capture"):
        configure_aux_hidden_state_capture(
            model=_Model("set_dflash_layers_to_capture"),
            eagle_use_aux_hidden_state=True,
            eagle_aux_hidden_state_layer_ids=None,
            dflash_use_aux_hidden_state=False,
            dflash_target_layer_ids=None,
            is_dspark=False,
        )


# --- logits processor --------------------------------------------------------


def _logits_metadata(capture_hidden_mode, extend_seq_lens):
    return LogitsMetadata(
        forward_mode=ForwardMode.EXTEND,
        capture_hidden_mode=capture_hidden_mode,
        extend_seq_lens=torch.tensor(extend_seq_lens),
        extend_seq_lens_cpu=list(extend_seq_lens),
    )


def _run_logits_processor(capture_hidden_mode, *, with_aux=True, **server_fields):
    extend_seq_lens = [3, 2]
    num_tokens = sum(extend_seq_lens)
    hidden_states = torch.randn(num_tokens, HIDDEN)
    aux = [torch.randn(num_tokens, HIDDEN) for _ in range(NUM_AUX)]
    lm_head_weight = torch.randn(VOCAB, HIDDEN)
    with published_topology(**server_fields):
        processor = LogitsProcessor(SimpleNamespace(vocab_size=VOCAB))
        with patch.object(
            processor,
            "_get_logits",
            side_effect=lambda states, *args, **kwargs: states @ lm_head_weight.T,
        ):
            output = processor(
                torch.zeros(num_tokens, dtype=torch.long),
                hidden_states,
                None,
                _logits_metadata(capture_hidden_mode, extend_seq_lens),
                aux_hidden_states=aux if with_aux else None,
            )
    return output, hidden_states, aux


def test_full_capture_keeps_last_hidden_next_to_aux():
    output, hidden_states, aux = _run_logits_processor(
        CaptureHiddenMode.FULL,
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[0, 1, 2],
    )
    torch.testing.assert_close(output.hidden_states, torch.cat(aux, dim=-1))
    torch.testing.assert_close(output.last_hidden_states, hidden_states)


def test_fewer_captured_layers_than_requested_fails_fast():
    with pytest.raises(ValueError, match="captured 3 aux hidden states"):
        _run_logits_processor(
            CaptureHiddenMode.FULL,
            enable_return_aux_hidden_states=True,
            speculative_algorithm="DFLASH",
            return_aux_hidden_state_layer_ids=[0, 1, 2, 3],
        )


def test_missing_aux_in_capture_only_mode_fails_fast():
    with pytest.raises(ValueError, match="captured 0 aux hidden states"):
        _run_logits_processor(
            CaptureHiddenMode.NULL,
            with_aux=False,
            enable_return_aux_hidden_states=True,
            speculative_algorithm="DFLASH",
            return_aux_hidden_state_layer_ids=[0, 1, 2],
        )


def test_last_hidden_is_not_kept_without_the_flag():
    # Stock EAGLE3/DFLASH serving also captures FULL + aux; it must not change.
    output, _, aux = _run_logits_processor(CaptureHiddenMode.FULL)
    torch.testing.assert_close(output.hidden_states, torch.cat(aux, dim=-1))
    assert output.last_hidden_states is None


@pytest.mark.parametrize(
    "capture_hidden_mode,with_aux",
    [
        (CaptureHiddenMode.LAST, True),
        (CaptureHiddenMode.NULL, True),
        (CaptureHiddenMode.FULL, False),
    ],
)
def test_last_hidden_only_under_full_aux_capture(capture_hidden_mode, with_aux):
    output, _, _ = _run_logits_processor(
        capture_hidden_mode,
        with_aux=with_aux,
        enable_return_aux_hidden_states=True,
        speculative_algorithm="EAGLE3",
    )
    assert output.last_hidden_states is None


def test_dflash_capture_source_resolved_in_spec_aux_config():
    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[0, 3],
        return_aux_hidden_state_source="layer_output_mean",
    ):
        config = _resolve()
    assert config.dflash_use_aux_hidden_state is True
    assert config.dflash_target_layer_ids == [0, 3]
    assert config.dflash_capture_source == "layer_output_mean"


def test_dflash_source_rejected_without_explicit_model_capability():
    class _KwargsModel:
        # Accepting **kwargs alone must not masquerade as source support.
        def set_dflash_layers_to_capture(self, layer_ids, **kwargs):
            raise AssertionError("should not be called")

    for model in (_Model("set_dflash_layers_to_capture"), _KwargsModel()):
        with pytest.raises(
            ValueError, match="does not support --return-aux-hidden-state-source"
        ):
            configure_aux_hidden_state_capture(
                model=model,
                eagle_use_aux_hidden_state=False,
                eagle_aux_hidden_state_layer_ids=None,
                dflash_use_aux_hidden_state=True,
                dflash_target_layer_ids=[0, 1],
                is_dspark=False,
                dflash_capture_source="layer_output_mean",
            )


def test_dflash_source_forwarded_to_models_declaring_support():
    recorded = []

    class _SourceAwareModel:
        supported_dflash_capture_sources = ("layer_output_mean", "post_next_hc_mix")

        def set_dflash_layers_to_capture(self, layer_ids, *, source="post_next_hc_mix"):
            recorded.append((list(layer_ids), source))

    model = _SourceAwareModel()
    configure_aux_hidden_state_capture(
        model=model,
        eagle_use_aux_hidden_state=False,
        eagle_aux_hidden_state_layer_ids=None,
        dflash_use_aux_hidden_state=True,
        dflash_target_layer_ids=[0, 3],
        is_dspark=False,
        dflash_capture_source="layer_output_mean",
    )
    assert recorded == [([0, 3], "layer_output_mean")]


def test_qwen4_exp_forward_dflash_aux_capture_sources():
    from contextlib import contextmanager

    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpVLModel,
    )

    num_tokens, hidden_size, hc_count, num_layers = 4, 8, 4, 3
    torch.manual_seed(0)

    class _StubHCLayer(torch.nn.Module):
        def __init__(self, layer_idx: int):
            super().__init__()
            self.ple = None
            self.attn_hyper_connection = SimpleNamespace(hc_norm=None)
            self.entry_mixed = torch.randn(num_tokens, hidden_size) + layer_idx * 10.0
            self.stream_output = (
                torch.randn(num_tokens, hc_count * hidden_size) + (layer_idx + 1) * 5.0
            )

        @contextmanager
        def hc_norms(self, prepared_norm, next_norm):
            yield SimpleNamespace(output=None)

        def forward(
            self,
            *,
            positions,
            hidden_states,
            forward_batch,
            ple_batch,
            captured_last_layer_outputs=None,
        ):
            if captured_last_layer_outputs is not None:
                captured_last_layer_outputs.capture(self.entry_mixed)
            return self.stream_output

    vl_model = Qwen4ExpVLModel.__new__(Qwen4ExpVLModel)
    torch.nn.Module.__init__(vl_model)
    vl_model.config = SimpleNamespace(num_hidden_layers=num_layers)
    vl_model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    vl_model._start_layer = 0
    vl_model._end_layer = num_layers
    vl_model.hc_count = hc_count
    vl_model.hidden_size = hidden_size
    vl_model.has_ple = False
    vl_model.layers = torch.nn.ModuleList(
        [_StubHCLayer(layer_idx) for layer_idx in range(num_layers)]
    )
    vl_model.hyper_connection_mixer = GatedResidual(
        HyperConnectionConfig(
            hc_count=hc_count,
            hidden_size=hidden_size,
            params_dtype=torch.float32,
            hc_lowrank=4,
            rms_norm_eps=1e-6,
            hc_per_branch_norm=True,
        ),
        use_combine=False,
    )
    vl_model.capture_final_mix = False
    vl_model.layers_to_capture = []
    vl_model.last_hc_hidden_states = None

    wrapper = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(wrapper)
    wrapper.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    wrapper.model = vl_model
    wrapper.capture_aux_hidden_states = False

    input_ids = torch.arange(num_tokens, dtype=torch.long)
    positions = torch.arange(num_tokens, dtype=torch.long)
    input_embeds = torch.randn(num_tokens, hidden_size)

    def _run_forward():
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=input_ids,
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([num_tokens]),
            out_cache_loc=torch.arange(num_tokens),
            seq_lens_sum=num_tokens,
            extend_seq_lens=torch.tensor([num_tokens]),
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        return vl_model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=fb,
            input_embeds=input_embeds,
        )

    with pytest.raises(ValueError, match="layer_output_mean"):
        wrapper.set_dflash_layers_to_capture([0], source="invalid")

    with published_topology(
        enable_return_aux_hidden_states=True,
        speculative_algorithm="DFLASH",
        return_aux_hidden_state_layer_ids=[0, 2],
        return_aux_hidden_state_source="layer_output_mean",
    ):
        # 1. layer_output_mean: captures arithmetic mean across the 4 HC streams after layers 0 and 2.
        wrapper.set_dflash_layers_to_capture([0, 2], source="layer_output_mean")
        assert wrapper.capture_aux_hidden_states is True
        final_hidden, aux_list = _run_forward()
        assert len(aux_list) == 2
        expected_l0 = (
            vl_model.layers[0]
            .stream_output.unflatten(-1, (hc_count, hidden_size))
            .mean(dim=-2)
        )
        expected_l2 = (
            vl_model.layers[2]
            .stream_output.unflatten(-1, (hc_count, hidden_size))
            .mean(dim=-2)
        )
        torch.testing.assert_close(aux_list[0], expected_l0)
        torch.testing.assert_close(aux_list[1], expected_l2)

        # 2. Switch to default post_next_hc_mix on [0, 2]: layer 1 entry mix + terminal final_norm mix.
        wrapper.set_dflash_layers_to_capture([0, 2])
        final_hidden_mix, aux_list_mix = _run_forward()
        assert len(aux_list_mix) == 2
        torch.testing.assert_close(aux_list_mix[0], vl_model.layers[1].entry_mixed)
        torch.testing.assert_close(aux_list_mix[1], final_hidden_mix)

        # 3. Switch back to layer_output_mean on [1]: verifies no stale final-mix or entry-mix state remains.
        wrapper.set_dflash_layers_to_capture([1], source="layer_output_mean")
        _, aux_list_single = _run_forward()
        assert len(aux_list_single) == 1
        expected_l1 = (
            vl_model.layers[1]
            .stream_output.unflatten(-1, (hc_count, hidden_size))
            .mean(dim=-2)
        )
        torch.testing.assert_close(aux_list_single[0], expected_l1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
