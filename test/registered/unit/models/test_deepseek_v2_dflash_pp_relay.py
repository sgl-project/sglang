"""DFLASH aux hidden states relayed across DeepSeek-V2 / GLM-5 PP stages.

The draft runs on the last PP stage only, so it must receive the capture layers
owned by every earlier stage, in layer order; otherwise the last stage fails
with "captured 2 of 6 aux hidden states".
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM, DeepseekV2Model
from sglang.srt.models.kimi_k25 import KimiK25ForConditionalGeneration
from sglang.srt.models.mistral_large_3 import MistralLarge3ForCausalLM
from sglang.srt.models.pixtral import PixtralForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

HIDDEN, TOKENS, NUM_LAYERS = 4, 3, 78
# GLM-5.3 with its DFLASH draft and SGLANG_PP_LAYER_PARTITION=20,20,20,18.
PARTITION = (20, 20, 20, 18)
TARGET_LAYER_IDS = [5, 19, 33, 47, 61, 75]


class _Layer:
    """Adds one to the stream, so the input of layer i is filled with i."""

    def __init__(self):
        self.attn_boundary = SimpleNamespace(from_pp=self._from_pp)

    @staticmethod
    def _from_pp(tensors, forward_batch):
        residual_batch.start(forward_batch)
        return tensors["hidden_states"]

    def __call__(
        self, positions, hidden_states, *args, captured_last_layer_outputs, **kwargs
    ):
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.capture(hidden_states)
        return hidden_states + 1, None


def _build_stage(rank, partition, layer_ids):
    start = sum(partition[:rank])
    model = SimpleNamespace(
        start_layer=start,
        end_layer=start + partition[rank],
        pp_group=SimpleNamespace(
            world_size=len(partition),
            is_first_rank=rank == 0,
            is_last_rank=rank == len(partition) - 1,
        ),
        config=SimpleNamespace(hidden_size=HIDDEN, num_hidden_layers=NUM_LAYERS),
        layers=[_Layer() for _ in range(NUM_LAYERS)],
        layers_to_capture=[],
        num_inherited_aux_captures=0,
        next_full_attention_layer_id={},
        first_k_dense_replace=0,
        use_dsa=False,
        llama_4_scaling_config=None,
        embed_tokens=lambda input_ids: torch.zeros(TOKENS, HIDDEN),
        norm=lambda hidden_states: hidden_states,
        _dsa_forward_uses_topk=lambda forward_batch: False,
    )
    causal_lm = SimpleNamespace(
        model=model,
        pp_group=model.pp_group,
        config=model.config,
        pp_proxy_dspark_hidden_size=0,
    )
    DeepseekV2ForCausalLM.set_dflash_layers_to_capture(causal_lm, layer_ids)
    return causal_lm


def _forward(causal_lm, pp_proxy_tensors=None):
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, can_run_tbo=False, residual_stream=None
    )
    return DeepseekV2Model.forward(
        causal_lm.model,
        torch.zeros(TOKENS, dtype=torch.int64),
        torch.arange(TOKENS),
        forward_batch,
        pp_proxy_tensors=pp_proxy_tensors,
    )


def _hidden_only_proxy():
    return PPProxyTensors({"hidden_states": torch.zeros(TOKENS, HIDDEN)})


class TestDeepseekV2DFlashPPRelay(CustomTestCase):
    def setUp(self):
        topology = published_topology()
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)

    def test_pipeline_captures_what_a_single_stage_does(self):
        for layer_ids, inherited in (
            (TARGET_LAYER_IDS, [0, 1, 3, 4]),
            # The inputs of a stage's first layer and of the final norm; the
            # middle stage captures nothing and only passes on.
            ([19, 77], [0, 0, 1, 1]),
        ):
            with self.subTest(layer_ids=layer_ids):
                _, expected = _forward(_build_stage(0, (NUM_LAYERS,), layer_ids))
                self.assertEqual(
                    expected[0].tolist(),
                    [float(i + 1) for i in layer_ids for _ in range(HIDDEN)],
                )
                output = None
                for rank in range(len(PARTITION)):
                    stage = _build_stage(rank, PARTITION, layer_ids)
                    self.assertEqual(
                        stage.pp_proxy_dspark_hidden_size, HIDDEN * inherited[rank]
                    )
                    self.assertEqual(
                        stage.capture_aux_hidden_states, rank == len(PARTITION) - 1
                    )
                    output = _forward(stage, output)
                torch.testing.assert_close(output[1], expected)

    def test_missing_relay_is_rejected(self):
        # Every later stage, not only the last one: its own captures would
        # otherwise reach the draft in place of the earlier stages'.
        for rank in range(1, len(PARTITION)):
            with (
                self.subTest(rank=rank),
                self.assertRaisesRegex(RuntimeError, "relays a total width of 0"),
            ):
                _forward(
                    _build_stage(rank, PARTITION, TARGET_LAYER_IDS),
                    _hidden_only_proxy(),
                )

    def test_eager_warmup_proxy_carries_the_relayed_captures(self):
        stage = _build_stage(len(PARTITION) - 1, PARTITION, TARGET_LAYER_IDS)
        model_runner = SimpleNamespace(
            device="cpu",
            model_config=SimpleNamespace(
                hidden_size=HIDDEN,
                vocab_size=8,
                dtype=torch.float32,
                is_encoder_decoder=False,
            ),
            attn_backend=SimpleNamespace(get_cuda_graph_seq_len_fill_value=lambda: 1),
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            get_pp_proxy_topk_size=lambda: None,
            get_pp_proxy_residual_num_blocks=lambda: None,
            get_pp_proxy_dspark_hidden_size=lambda: stage.pp_proxy_dspark_hidden_size,
        )
        with published_topology(pp_size=len(PARTITION)):
            buffers = BaseRunner._alloc_dummy_decode_buffers(
                SimpleNamespace(model_runner=model_runner), TOKENS
            )
        _, aux = _forward(stage, PPProxyTensors(buffers.pp_proxy_tensors))
        self.assertEqual(aux.shape, (TOKENS, HIDDEN * len(TARGET_LAYER_IDS)))

    def test_multimodal_wrappers_report_the_relayed_width(self):
        # They forward set_dflash_layers_to_capture, so their stages relay; the
        # runners size the proxy from the wrapper, not from its language model.
        language_model = Mock(spec=MistralLarge3ForCausalLM)
        language_model.get_pp_proxy_dspark_hidden_size.return_value = 12
        for wrapper in (
            KimiK25ForConditionalGeneration,
            PixtralForConditionalGeneration,
        ):
            with self.subTest(wrapper=wrapper.__name__):
                self.assertEqual(
                    wrapper.get_pp_proxy_dspark_hidden_size(
                        SimpleNamespace(language_model=language_model)
                    ),
                    12,
                )


if __name__ == "__main__":
    unittest.main()
