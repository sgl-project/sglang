"""DeepSeek-V4 state a presharded load has to rebuild. CPU only.

A presharded checkpoint holds the parameters post_load_weights already rewrote,
so the loader runs post_load_presharded_weights instead. It has to rebuild the
caches derived from those parameters and the links between layers, exactly as
post_load_weights does, without rerunning the parameter rewrites.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.load_config import LoadConfig  # noqa: E402
from sglang.srt.layers.attention.dsv4.compressor import Compressor  # noqa: E402
from sglang.srt.model_loader.loader import PreshardedModelLoader  # noqa: E402
from sglang.srt.models import deepseek_v4  # noqa: E402
from sglang.srt.models.deepseek_v4 import (  # noqa: E402
    DeepseekV4ForCausalLM,
    DeepseekV4PlatformDecoderLayer,
    MQALayer,
)
from sglang.srt.models.deepseek_v4_dspark import (  # noqa: E402
    DeepseekV4ForCausalLMDSpark,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _norm(vals):
    norm = nn.Module()
    norm.weight = nn.Parameter(torch.tensor(vals), requires_grad=False)
    return norm


class _Attention(MQALayer):
    def __init__(self, idx, events):
        nn.Module.__init__(self)
        self.use_mega_attention = False
        self.attn_sink = nn.Parameter(
            torch.tensor([5.0, 6.0 + idx]), requires_grad=False
        )
        self._attn_sink_local_slice = slice(0, 2)
        self._attn_sink_local = torch.zeros(4)
        self.compress_ratio = 128
        self.compressor = SimpleNamespace(
            ape_converted=False,
            apply_ape_hotfix=lambda: events.append(("ape_hotfix", idx)),
        )


class _PlatformLayer(DeepseekV4PlatformDecoderLayer):
    def __init__(self, idx, events):
        nn.Module.__init__(self)
        self.input_layernorm = _norm([1.0 + idx, 2.0])
        self.post_attention_layernorm = _norm([3.0, 4.0 + idx])
        self.hc_pre_from_prev_sublayer = False
        self.self_attn = _Attention(idx, events)

    def bind_next(self, next_layer):
        self.bound_next = next_layer


class _TinyModel(DeepseekV4ForCausalLM):
    def __init__(self, events):
        nn.Module.__init__(self)
        self.quant_config = None
        self.wo_a_fp8 = False
        self._mhc_prewarmed_at_load = True
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(_PlatformLayer(i, events) for i in range(3))
        self.model.start_layer, self.model.end_layer = 0, 3


class TestDeepseekV4PreshardedPostLoad(CustomTestCase):
    def _assert_rebuilt(self, layers):
        for idx, layer in enumerate(layers):
            torch.testing.assert_close(
                layer._input_layernorm_weight_bf16,
                torch.tensor([1.0 + idx, 2.0], dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                layer._post_attention_layernorm_weight_bf16,
                torch.tensor([3.0, 4.0 + idx], dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                layer.self_attn._attn_sink_local,
                torch.tensor([5.0, 6.0 + idx, 0.0, 0.0]),
            )
        self.assertIs(layers[1].bound_next, layers[2])
        self.assertIsNone(layers[2].bound_next)

    def test_presharded_hook_matches_post_load_weights(self):
        for hook, rewrites in (
            ("post_load_weights", [("ape_hotfix", i) for i in range(3)]),
            # The checkpoint already holds the rewritten parameters.
            ("post_load_presharded_weights", []),
        ):
            with self.subTest(hook=hook):
                events = []
                model = _TinyModel(events)
                getattr(model, hook)()
                self._assert_rebuilt(model.model.layers)
                self.assertEqual(events, rewrites)

    def test_nextn_presharded_hook_is_a_noop(self):
        model = _TinyModel([])
        model.model.decoder = model.model.layers[0]
        del model.model.layers
        model.post_load_presharded_weights()
        self.assertEqual(
            model.model.decoder.self_attn._attn_sink_local.count_nonzero(), 0
        )

    def test_presharded_finalizes_engram_and_restores_fp4_norm(self):
        model = _TinyModel([])
        embed = mock.Mock()
        embed.host_table.dirty = False
        model.model.layers[1].engram = SimpleNamespace(embed=embed)
        c = Compressor(
            SimpleNamespace(hidden_size=16, rms_norm_eps=1e-6),
            layer_id=0,
            is_in_indexer=True,
            freqs_cis=torch.ones(4),
            compress_ratio=4,
            head_dim=64,
        )
        c._init_fp4_norm_weight()
        c.norm.weight.data.fill_(3.0)
        c.ape_converted = False
        model.compressor = c
        model.post_load_presharded_weights()
        embed.finish_load.assert_called_once_with(label="layer 1")
        self.assertTrue(embed.host_table.dirty)
        self.assertTrue(c.ape_converted)
        torch.testing.assert_close(c.norm.fp4_weight_bf16, c.norm.weight.bfloat16())

    def test_grouped_fp8_wo_a_layout_before_copy(self):
        model = _TinyModel([])
        layers = model.model.layers
        model.wo_a_fp8 = True
        for layer in layers:
            attn = layer.self_attn
            attn.n_local_groups = 1
            attn.o_lora_rank = 1024
            attn.wo_a = SimpleNamespace(
                weight=torch.empty(1024, 4096, device="meta"),
                weight_scale_inv=nn.Parameter(torch.empty(8, 32), requires_grad=False),
            )
        with (
            mock.patch.object(deepseek_v4, "_FP8_WO_A_UE8M0", False),
            mock.patch.object(deepseek_v4, "_wo_a_weight_scale_to_e8m0", None),
        ):
            model.prepare_presharded_weights()
        for layer in layers:
            scale = layer.self_attn.wo_a.weight_scale_inv
            self.assertEqual(scale.shape, (1, 8, 32))
            self.assertFalse(scale.format_ue8m0)

    def test_mega_rebuild_does_not_permute_saved_query_weights(self):
        from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega

        model = _TinyModel([])
        attn = model.model.layers[0].self_attn
        attn.use_mega_attention = True
        attn.use_sm103_wo_a_einsum = False
        attn.n_local_heads = 64
        attn.n_local_groups = attn.o_lora_rank = 1
        attn.wo_a = nn.Linear(4096, 1, bias=False)
        attn.wq_b = nn.Linear(1, 64 * 512, bias=False)
        attn.wq_b.weight_scale_inv = nn.Parameter(
            torch.empty(256, 1), requires_grad=False
        )
        method = mock.Mock(
            use_mxfp8=False, block_fp8_as_mxfp8=True, weight_block_size=[128, 128]
        )
        attn.wq_b.quant_method = method
        model.prepare_presharded_weights()
        self.assertEqual(attn.wq_b.weight_scale_inv.shape, (2048, 1))
        self.assertEqual(method.weight_block_size, [16, 128])
        saved = torch.arange(64 * 512, dtype=torch.float32).view(-1, 1)
        attn.wq_b.weight.data.copy_(saved)
        with (
            mock.patch.object(
                mega, "interleave_query_rows", side_effect=AssertionError
            ),
            mock.patch.object(mega, "quantize_wo_a") as quantize,
        ):
            model.post_load_presharded_weights()
        self.assertTrue(attn.mega_wq_b_permuted)
        self.assertIs(attn.mega_wo_a, quantize.return_value)
        torch.testing.assert_close(attn.wq_b.weight, saved)

    def test_shared_rope_tables_stay_out_of_presharded_extras(self):
        model = _TinyModel([])
        model.attn = nn.Module()
        model.attn.register_buffer("freqs_cis", torch.ones(4), persistent=False)
        model.attn.mega_cos_sin_cache = torch.zeros(4)
        model.attn.indexer = nn.Module()
        model.attn.indexer.compressor = nn.Module()
        model.attn.compressor = nn.Module()
        for consumer in (
            model.attn.compressor,
            model.attn.indexer,
            model.attn.indexer.compressor,
        ):
            consumer.freqs_cis = model.attn.freqs_cis
        model.attn.other = torch.ones(2)
        self.assertEqual(
            set(PreshardedModelLoader._collect_extra_tensors(model)), {"attn.other"}
        )
        # Legacy dumps contain aliases; loading one must keep the constructor's table.
        loader = PreshardedModelLoader(
            LoadConfig(model_loader_extra_config={"verify_on_load": True})
        )
        name = "attn.indexer.compressor.freqs_cis"
        hashes = []
        loader._apply_presharded_file(
            items=[dict(name=name, stored_key=name, is_extra=True)],
            cached={name: torch.zeros(4)},
            model=model,
            state_dict={},
            target_device=torch.device("cpu"),
            loaded_param_keys=set(),
            verify_hashes=hashes,
        )
        self.assertIs(model.attn.indexer.compressor.freqs_cis, model.attn.freqs_cis)
        self.assertEqual(hashes[0][0], name)

    def test_dspark_presharded_hook_rebuilds_stage_caches(self):
        stage = _PlatformLayer(0, [])
        DeepseekV4ForCausalLMDSpark.post_load_presharded_weights(
            SimpleNamespace(stages=[stage])
        )
        torch.testing.assert_close(
            stage._input_layernorm_weight_bf16,
            torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        )


if __name__ == "__main__":
    unittest.main()
