"""DSV4/V4.1 ownership through model construction and CPU checkpoint loading."""

import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.distributed.vpp_layout import VPPLayout
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    resolve_layer_indices,
)
from sglang.srt.models import deepseek_v4
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Attention(nn.Module):
    compress_ratio = 0

    def __init__(self):
        super().__init__()
        self.refreshed = 0

    def refresh_attn_sink_cache(self):
        self.refreshed += 1


class _Decoder(nn.Module):
    engram = None

    def __init__(self, *, layer_id, prefix, **kwargs):
        super().__init__()
        self.layer_id = layer_id
        self.prefix = prefix
        self.weight = nn.Parameter(torch.zeros(1))
        self.self_attn = _Attention()
        self.mlp = nn.Identity()
        self.refreshed = 0

    def refresh_mhc_norm_weight_cache(self):
        self.refreshed += 1


def _config(model_type):
    return SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        quantization_config={},
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        engram_layer_ids=[],
        engram_num_embeddings=[],
        hidden_size=4,
        vocab_size=8,
        num_hidden_layers=8,
        hc_mult=2,
        hc_pre_from_prev_sublayer=True,
        compress_ratios=[0] * 8,
        language_model_only=True,
        model_type=model_type,
        rms_norm_eps=1e-6,
        hc_eps=1e-6,
        q_lora_rank=4,
        vision_n_layers=0,
        n_routed_experts=0,
        tie_word_embeddings=False,
    )


@contextmanager
def _cpu_construction(rank, *, bounded_replay=False):
    """Replace accelerator operators while retaining model/list/loader behavior."""
    with ExitStack() as stack:
        stack.enter_context(published_topology(pp_size=2, ranks=dict(world_rank=rank)))
        stack.enter_context(
            get_parallel().override(
                pp_group=SimpleNamespace(
                    world_size=2,
                    rank_in_group=rank,
                    is_first_rank=rank == 0,
                    is_last_rank=rank == 1,
                )
            )
        )
        for name in ("_is_cuda", "_is_hip", "_is_npu", "_is_xpu"):
            stack.enter_context(patch.object(deepseek_v4, name, False))
        stack.enter_context(
            patch.object(deepseek_v4, "DeepseekV4DecoderLayer", _Decoder)
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "VocabParallelEmbedding",
                lambda *args, **kw: nn.Embedding(8, 4),
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "ParallelLMHead",
                lambda *args, **kw: nn.Linear(4, 8, bias=False),
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(init_context=lambda *a, **kw: None),
            )
        )
        if bounded_replay:
            stack.enter_context(
                patch.object(
                    deepseek_v4,
                    "get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_decoder_swa_bounded_replay=True)
                    ),
                )
            )
        yield


class TestDeepseekV4LayerOwnership(CustomTestCase):
    def test_constructor_exports_owned_ids_and_loads_both_chunks(self):
        """The gap inside the compatibility span must never be loaded or initialized."""
        layout = VPPLayout(8, 2)
        for model_type in ("deepseek_v4", "deepseek_v41"):
            for rank in range(2):
                with (
                    self.subTest(model_type=model_type, rank=rank),
                    _cpu_construction(rank),
                ):
                    config = _config(model_type)
                    model = deepseek_v4.DeepseekV4ForCausalLM(config, vpp_layout=layout)
                    owned = layout.layer_ids_for_rank(rank)
                    self.assertEqual(model.layer_ids, owned)
                    self.assertEqual(model.vpp_stages, layout.stages_for_rank(rank))
                    self.assertEqual(model.start_layer, min(owned))
                    self.assertEqual(model.end_layer, max(owned) + 1)
                    info = resolve_layer_indices(
                        model=model,
                        model_config=SimpleNamespace(
                            hf_config=SimpleNamespace(
                                architectures=["DeepseekV4ForCausalLM"]
                            ),
                            num_hidden_layers=8,
                            num_attention_layers=8,
                            num_nextn_predict_layers=None,
                            swa_attention_layer_ids=None,
                        ),
                        is_draft_worker=False,
                    )
                    self.assertEqual(info.layer_ids, owned)
                    self.assertEqual(info.num_effective_layers, 4)
                    weights = [
                        (f"model.layers.{i}.weight", torch.tensor([float(i + 1)]))
                        for i in owned
                    ]
                    # This stacked projection would index a nonexistent parameter
                    # if the loader filtered by the broad span instead of ownership.
                    gap = 2 if rank == 0 else 4
                    weights.append(
                        (f"model.layers.{gap}.self_attn.q_a_proj.weight", torch.ones(1))
                    )
                    with patch.object(model, "_prewarm_mhc_kernels"):
                        model.load_weights(weights)
                    for idx, layer in enumerate(model.model.layers):
                        if idx in owned:
                            torch.testing.assert_close(
                                layer.weight, torch.tensor([float(idx + 1)])
                            )
                            self.assertEqual(layer.self_attn.refreshed, 1)
                            self.assertEqual(layer.refreshed, 1)
                        else:
                            self.assertIsInstance(layer, PPMissingLayer)
                    self.assertEqual(model.routed_experts_weights_of_layer, {})
                    self.assertIsNone(model.model.decoder_replay_tail)
                    with self.assertRaisesRegex(
                        NotImplementedError, "logical-stage execution"
                    ):
                        model.model._forward_impl(None, None, None, None)

    def test_ordinary_pp_keeps_contiguous_ownership(self):
        for rank, expected in ((0, (0, 1, 2, 3)), (1, (4, 5, 6, 7))):
            with self.subTest(rank=rank), _cpu_construction(rank):
                model = deepseek_v4.DeepseekV4ForCausalLM(_config("deepseek_v41"))
                self.assertEqual(model.layer_ids, expected)
                self.assertIsNone(model.vpp_layout)
                self.assertEqual(model.vpp_stages, ())

    def test_layout_mismatch_fails_before_allocating_layers(self):
        with _cpu_construction(0):
            for layout, message in (
                (VPPLayout(10, 2), "layer count"),
                (VPPLayout(8, 1), "physical size"),
            ):
                with (
                    self.subTest(layout=layout),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    deepseek_v4.DeepseekV4Model(
                        _config("deepseek_v41"), vpp_layout=layout
                    )

    def test_remote_tail_source_is_not_dereferenced_during_construction(self):
        """The last source can live on the other physical rank."""
        with _cpu_construction(0, bounded_replay=True):
            config = _config("deepseek_v41")
            config.kv_source_layer_ids = config.index_source_layer_ids = [6]
            config.candidate_source_layer_id = 6
            model = deepseek_v4.DeepseekV4Model(config, vpp_layout=VPPLayout(8, 2))
            self.assertIsInstance(model.layers[6], PPMissingLayer)
            self.assertEqual(model.late_layer_start, 6)
            self.assertTrue(model.tail_writes_source_kv)


if __name__ == "__main__":
    unittest.main()
