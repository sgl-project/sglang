"""CPU unit tests for Mistral Large 4: SSMax sharding, DSpark,
the scoping of ML4-only MoE paths, and KV-sharing-aware pipeline stages."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.layers.linear as linear_mod
import sglang.srt.model_loader.weight_utils as weight_utils_mod
import sglang.srt.models.deepseek_v2 as deepseek_v2_mod
import sglang.srt.models.dspark as dspark_mod
import sglang.srt.models.dspark_mla as dspark_mla_mod
import sglang.srt.models.mistral_large_4 as mistral_large_4_mod
from sglang.srt.configs.model_config import is_mistral_large_4
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.distributed.utils import (
    get_pp_indices,
)
from sglang.srt.layers.moe import topk as topk_mod
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.mistral_large_4 import MistralLarge4AttentionMLA
from sglang.srt.runtime_context import get_context, get_model, override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestMistralLarge4DPAttention(CustomTestCase):
    def test_sharded_head_param_uses_attn_tp_group(self):
        full_weights = torch.arange(32, dtype=torch.float32)
        cases = [
            # Full DP attention (TP4, DP4 -> attn_tp_size=1, attn_tp_rank=0)
            (
                SimpleNamespace(
                    attn_tp_group=None,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    tp_size=4,
                    tp_rank=2,
                ),
                32,
                full_weights,
            ),
            # Hybrid DP+TP (TP4, DP2 -> attn_tp_size=2, attn_tp_rank=1)
            (
                SimpleNamespace(
                    attn_tp_group=None,
                    attn_tp_size=2,
                    attn_tp_rank=1,
                    tp_size=4,
                    tp_rank=3,
                ),
                16,
                full_weights[16:32],
            ),
        ]
        for parallel, num_local_heads, expected in cases:
            for on_cpu in (False, True):
                with (
                    self.subTest(
                        attn_tp_size=parallel.attn_tp_size,
                        attn_tp_rank=parallel.attn_tp_rank,
                        is_cpu=on_cpu,
                    ),
                    patch.object(linear_mod, "get_parallel", return_value=parallel),
                    patch.object(weight_utils_mod, "is_cpu", return_value=on_cpu),
                ):
                    attn = SimpleNamespace(num_local_heads=num_local_heads)
                    param = MistralLarge4AttentionMLA._sharded_head_param(attn)
                    param.weight_loader(param, full_weights)
                    self.assertTrue(torch.equal(param.data, expected))


class TestMistralLarge4DSparkRNNHead(CustomTestCase):
    def test_block_projected_steps_match_the_rnn_head(self):
        """Projecting the block's hidden states once in init_state keeps every step's
        bias and state equal to RNNHead's per-step joint projection."""
        torch.manual_seed(0)
        bs, steps, rank, hidden, vocab = 3, 4, 8, 16, 32
        ref_head = dspark_mod.RNNHead(
            vocab_size=vocab, markov_rank=rank, hidden_size=hidden
        )
        head = dspark_mla_mod.MistralLarge4RNNHead(
            vocab_size=vocab, markov_rank=rank, hidden_size=hidden
        )
        head.load_state_dict(ref_head.state_dict())
        hidden_states = torch.randn(bs, steps, hidden)
        tokens = torch.randint(0, vocab, (bs, steps))
        ref_state = ref_head.init_state(hidden_states)
        state = head.init_state(hidden_states)
        for step in range(steps):
            step_hidden = hidden_states[:, step]
            ref_bias, ref_state = ref_head.step_bias(
                tokens[:, step], hidden_states=step_hidden, state=ref_state
            )
            bias, state = head.step_bias(
                tokens[:, step], hidden_states=step_hidden, state=state
            )
            torch.testing.assert_close(bias, ref_bias)
            torch.testing.assert_close(state.state, ref_state)


def _ml4_dspark_draft():
    config = PretrainedConfig(
        hidden_size=8,
        num_hidden_layers=2,
        vocab_size=256,
        intermediate_size=16,
        num_attention_heads=2,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=2,
        v_head_dim=4,
        hidden_act="silu",
        markov_rank=32,
        markov_head_type="rnn",
        dspark_draft_input="position_specific",
        dspark_block_size=4,
        softmax_tanh_gating=30.0,
        dflash_config={"block_size": 4, "target_layer_ids": [0, 1]},
    )
    # The YaRN rope imports a GPU rotary kernel; these tests never run attention.
    with (
        published_topology(),
        patch.object(dspark_mla_mod, "_plain_yarn_rope", return_value=None),
    ):
        return dspark_mla_mod.MistralLarge4DSparkModel(config)


class TestMistralLarge4DSparkWeightReload(CustomTestCase):
    def test_merged_q_kv_a_weight_rebuilds_in_place(self):
        attn = _ml4_dspark_draft().layers[0].self_attn.bfloat16()
        attn.build_merged_q_kv_a_weight()
        merged = attn._q_kv_a_weight
        # A loader can rebind the parameter while captured graphs retain the buffer.
        new_q = torch.randn_like(attn.q_proj.weight)
        attn.q_proj.weight.data = new_q.clone()
        attn.build_merged_q_kv_a_weight()
        self.assertEqual(attn._q_kv_a_weight.data_ptr(), merged.data_ptr())
        self.assertEqual(attn.q_proj.weight.data_ptr(), merged.data_ptr())
        torch.testing.assert_close(merged[: attn.q_size], new_q)

    def test_direct_update_on_a_pruned_draft_repacks_the_context_projections(self):
        from sglang.srt.model_executor.model_runner_components import weight_updater

        model = _ml4_dspark_draft().bfloat16()
        model.fc = linear_mod.ReplicatedLinear(16, 8, bias=False)
        attn = model.layers[0].self_attn
        attn._q_kv_a_fp8 = object()
        stacked = model._stacked_kv_a_fp8 = object()
        model.prune_to_ctx_kv_injection()
        self.assertIsNone(attn._q_kv_a_fp8)
        self.assertIs(model._stacked_kv_a_fp8, stacked)

        new_w = torch.randn_like(model.fc.weight)
        with patch.object(
            dspark_mla_mod._Fp8BlockDraftWeight, "maybe_pack", return_value=None
        ) as pack:
            weight_updater._model_load_weights_direct(model, [("fc.weight", new_w)])
        kv, fc = pack.call_args_list
        self.assertIs(kv.args[0], model._stacked_kv_a_weight)
        self.assertIs(fc.args[0], model.fc.weight)
        torch.testing.assert_close(model.fc.weight, new_w)

    def test_direct_update_requantizes_the_cached_mxfp8_markov_bias_in_place(self):
        from sglang.srt.model_executor.model_runner_components import weight_updater

        model = _ml4_dspark_draft()
        head = model.markov_head
        head._w2_rows = slice(128, 256)
        latent = torch.randn(3, 32)
        new_w = torch.randn_like(head.markov_w2.weight)
        splits = head._get_split_joint_weights()
        joint = torch.randn_like(head.joint_proj.weight)

        def bias():
            return dspark_mod._mxfp8_weight_matmul(
                latent, head._w2_weight(), head.markov_w2
            )

        # Exercise the cache on CPU with BF16 rounding and a reference matmul.
        flashinfer = SimpleNamespace(
            mxfp8_quantize=lambda x, **_: (
                x.float(),
                torch.zeros(len(x), 1, dtype=torch.uint8),
            ),
            block_scale_interleave=lambda x: x,
            mm_mxfp8=lambda h, w, *_, **kw: h @ w,
        )
        cache = dspark_mod._mxfp8_weight_cache
        with patch.dict("sys.modules", flashinfer=flashinfer):
            bias()
            _, packed, scales = cache[head.markov_w2]
            weight_updater._model_load_weights_direct(
                model,
                [
                    ("markov_head.markov_w2.weight", new_w),
                    ("markov_head.joint_proj.weight", joint),
                ],
            )
            actual = bias()
        self.assertIs(cache[head.markov_w2][1], packed)
        self.assertIs(cache[head.markov_w2][2], scales)
        expected = latent.bfloat16().float() @ new_w[128:].bfloat16().float().t()
        torch.testing.assert_close(actual, expected)
        for old, current in zip(splits, head._get_split_joint_weights()):
            self.assertEqual(old.data_ptr(), current.data_ptr())
        rank = head.markov_rank
        torch.testing.assert_close(splits[0], joint[:, : 2 * rank])
        torch.testing.assert_close(splits[1], joint[:, rank : 2 * rank])
        torch.testing.assert_close(splits[2], joint[:, 2 * rank :])

    def test_target_only_update_refreshes_shared_mxfp8_head_in_place(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        draft = _ml4_dspark_draft()
        head = draft.lm_head = nn.Linear(32, 128, bias=False)
        worker = SimpleNamespace(_hosts_draft=True, draft_model=draft)
        packed = torch.zeros_like(head.weight)
        scales = torch.zeros(128, 1)
        cache = dspark_mod._mxfp8_weight_cache
        cache[head] = (dspark_mod._weight_cache_key(head.weight), packed, scales)
        updated = torch.ones_like(head.weight)
        weight_utils_mod.default_weight_loader(head.weight, updated)
        with patch.object(
            dspark_mod, "_mxfp8_quantize_weight", lambda w: (w, w.amax(1, keepdim=True))
        ):
            DSparkWorkerV2.refresh_weight_copies(SimpleNamespace(_hosts_draft=False))
            DSparkWorkerV2.refresh_weight_copies(worker)
        self.assertIs(cache[head][1], packed)
        self.assertIs(cache[head][2], scales)
        torch.testing.assert_close(packed, updated)
        torch.testing.assert_close(scales, torch.ones_like(scales))

    def test_dspark_lm_head_dtype_none_keeps_native_on_sm100_ml4(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.speculative_hook import _resolve_dspark_lm_head_dtype
        from sglang.srt.server_args import ServerArgs

        config = PretrainedConfig(model_type="mistral_large_4")
        for dtype, expected in ((None, "mxfp8"), ("none", None)):
            with self.subTest(dtype=dtype), override_platform(is_sm100=True):
                args = ServerArgs(
                    model_path="dummy", speculative_dspark_lm_head_dtype=dtype
                )
                args._model_config = SimpleNamespace(hf_config=config)
                _resolve_dspark_lm_head_dtype(args)
                self.assertEqual(
                    resolving_view(args).speculative_dspark_lm_head_dtype, expected
                )


_ML4_TEXT = {
    "architectures": ["MistralLarge4ForCausalLM"],
    "model_type": "mistral_large_4",
}
_ML3_TEXT = {"architectures": ["MistralLarge3ForCausalLM"], "model_type": "deepseek_v3"}
_ML4_SCOPING_CASES = {
    "Mistral Large 4": (_ML4_TEXT, True),
    "Pixtral Mistral Large 4": (
        {
            "architectures": ["PixtralForConditionalGeneration"],
            "text_config": _ML4_TEXT,
        },
        True,
    ),
    "Mistral Large 3": (_ML3_TEXT, False),
    "Pixtral Mistral Large 3": (
        {
            "architectures": ["PixtralForConditionalGeneration"],
            "text_config": _ML3_TEXT,
        },
        False,
    ),
    "DeepSeek V3": (
        {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"},
        False,
    ),
    "DeepSeek V3.2": (
        {"architectures": ["DeepseekV32ForCausalLM"], "model_type": "deepseek_v32"},
        False,
    ),
    "DeepSeek V2 Lite": (
        {"architectures": ["DeepseekV2ForCausalLM"], "model_type": "deepseek_v2"},
        False,
    ),
    "GLM-5": (
        {"architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa"},
        False,
    ),
    "Kimi K2": (
        {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "kimi_k2"},
        False,
    ),
    "Kimi K3.1": (
        {"architectures": ["KimiK31ForConditionalGeneration"], "model_type": "kimi_k3"},
        False,
    ),
}


def _build_single_group_moe(arch_fields: dict):
    """A DeepseekV2MoE with ML4's routing shape: one group, no bias, no fused shared."""
    config = SimpleNamespace(
        routed_scaling_factor=1.0,
        n_shared_experts=None,
        n_routed_experts=16,
        num_experts_per_tok=2,
        hidden_act="silu",
        hidden_size=8,
        moe_intermediate_size=8,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        num_hash_layers=0,
        vocab_size=4,
        **arch_fields,
    )
    experts_kwargs = {}
    experts = SimpleNamespace(
        should_fuse_routed_scaling_factor_in_topk=False,
        runner_backend=None,
        routing_method_type=None,
    )

    def _experts_cls(**kwargs):
        experts_kwargs.update(kwargs)
        return experts

    exec_config = SimpleNamespace(
        moe=SimpleNamespace(enable_waterfill=False, ep_num_redundant_experts=0)
    )
    with (
        get_context().override_server_args(),
        override_platform(is_sm100=True),
        patch.object(
            deepseek_v2_mod,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=1, moe_ep_size=1),
        ),
        patch.object(deepseek_v2_mod, "get_exec", return_value=exec_config),
        patch.object(topk_mod, "get_exec", return_value=exec_config),
        get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=0)
        ),
        patch.object(
            deepseek_v2_mod,
            "MoEGate",
            return_value=SimpleNamespace(e_score_correction_bias=None),
        ),
        patch.object(deepseek_v2_mod, "get_moe_impl_class", return_value=_experts_cls),
        patch.object(
            deepseek_v2_mod,
            "SboFlags",
            SimpleNamespace(fuse_shared_experts_inside_sbo=lambda: False),
        ),
    ):
        moe = DeepseekV2MoE(config=config, layer_id=0)
    return moe, experts_kwargs


class _StubIndexer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


class TestMistralLarge4IndexerLogits(CustomTestCase):
    def _flydsl_logits(self, gfx942):
        config = SimpleNamespace(
            architectures=["MistralLarge4ForCausalLM"],
            num_hidden_layers=1,
            rms_norm_eps=1e-6,
            indexer_norm_eps=1e-6,
            ssmax_scaling=False,
            index_topk=8,
            index_n_heads=4,
            index_head_dim=128,
        )
        with (
            published_topology(device="cpu"),
            patch.object(mistral_large_4_mod, "use_aiter_gfx942", lambda: gfx942),
            patch.object(deepseek_v2_mod, "dsa_indexer_cls", lambda: _StubIndexer),
            patch.object(deepseek_v2_mod, "get_rope_wrapper", lambda *a, **k: None),
            patch.object(MistralLarge4AttentionMLA, "_build_nope_projections"),
        ):
            attn = MistralLarge4AttentionMLA(
                config=config,
                hidden_size=8,
                num_heads=8,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=8,
                q_lora_rank=8,
                kv_lora_rank=8,
                layer_id=0,
            )
        return attn.indexer.flydsl_prefill_logits

    def test_flydsl_prefill_logits_only_on_gfx942(self):
        self.assertTrue(self._flydsl_logits(gfx942=True))
        self.assertFalse(self._flydsl_logits(gfx942=False))


class TestMistralLarge4MoEScoping(CustomTestCase):
    def test_ml4_only_moe_behaviors_stay_off_for_other_deepseek_family_models(self):
        for name, (fields, is_ml4) in _ML4_SCOPING_CASES.items():
            with self.subTest(model=name):
                self.assertEqual(is_mistral_large_4(fields), is_ml4)
                if "text_config" in fields:
                    continue
                moe, experts_kwargs = _build_single_group_moe(fields)
                # Plain top-k and block-FP8 deferred finalize are ML4-only.
                self.assertEqual(moe.topk.topk_config.use_grouped_topk, not is_ml4)
                self.assertEqual(
                    experts_kwargs["enable_qwen35_fp8_deferred_finalize"], is_ml4
                )


_ML4_NUM_LAYERS = 72
_ML4_KV_SOURCES = list(range(_ML4_NUM_LAYERS))
for _consumer in range(39, _ML4_NUM_LAYERS, 4):
    _ML4_KV_SOURCES[_consumer] = 35


class TestMistralLarge4PipelineParallel(CustomTestCase):
    def test_default_partitions_keep_provider_with_consumers(self):
        expected = {
            1: [(0, 72)],
            2: [(0, 35), (35, 72)],
            3: [(0, 17), (17, 35), (35, 72)],
            4: [(0, 11), (11, 23), (23, 35), (35, 72)],
        }
        for pp_size, ranges in expected.items():
            with self.subTest(pp_size=pp_size):
                got = [
                    get_pp_indices(
                        _ML4_NUM_LAYERS,
                        rank,
                        pp_size,
                        kv_source_layers=_ML4_KV_SOURCES,
                    )
                    for rank in range(pp_size)
                ]
                self.assertEqual(got, ranges)

    def test_non_sharing_matches_legacy_even_split(self):
        identity = list(range(10))
        for pp_size in (1, 2, 3, 4):
            for rank in range(pp_size):
                self.assertEqual(
                    get_pp_indices(10, rank, pp_size, kv_source_layers=identity),
                    get_pp_indices(10, rank, pp_size),
                )

    def test_multiple_disjoint_kv_sharing_groups(self):
        # 16 layers: provider 2 -> {4, 6}, provider 10 -> {12, 14}
        sources = list(range(16))
        sources[4] = sources[6] = 2
        sources[12] = sources[14] = 10
        got = [
            get_pp_indices(16, rank, 2, kv_source_layers=sources) for rank in range(2)
        ]
        self.assertEqual(got, [(0, 8), (8, 16)])

    def test_custom_valid_partition_accepted(self):
        for partitions in ([35, 37], [34, 38], [16, 19, 37]):
            part = ",".join(map(str, partitions))
            with (
                self.subTest(partition=part),
                patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": part}),
            ):
                self.assertEqual(
                    get_pp_indices(
                        _ML4_NUM_LAYERS,
                        len(partitions) - 1,
                        len(partitions),
                        kv_source_layers=_ML4_KV_SOURCES,
                    ),
                    (_ML4_NUM_LAYERS - partitions[-1], _ML4_NUM_LAYERS),
                )

    def test_custom_partition_splitting_kv_sharing_layers_raises(self):
        for part in ("36,36", "24,24,24", "18,18,18,18"):
            with (
                self.subTest(partition=part),
                patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": part}),
                self.assertRaisesRegex(
                    ValueError,
                    r"SGLANG_PP_LAYER_PARTITION=.*KV-sharing layers 35-71",
                ),
            ):
                get_pp_indices(
                    _ML4_NUM_LAYERS,
                    0,
                    len(part.split(",")),
                    kv_source_layers=_ML4_KV_SOURCES,
                )

    def test_pp_size_exceeding_layer_groups_raises(self):
        # ML4 has 36 layer groups: [0]..[34] and [35..71].
        with self.assertRaisesRegex(ValueError, r"Cannot split 36 .* into 37"):
            get_pp_indices(_ML4_NUM_LAYERS, 0, 37, kv_source_layers=_ML4_KV_SOURCES)


if __name__ == "__main__":
    unittest.main()
