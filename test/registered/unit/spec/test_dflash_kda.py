"""DFlash drafts with KDA layers: SpecForge checkpoint loading, and the
recurrent state the draft owns beside the target's."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig

from sglang.srt.configs.kimi_linear import KimiLinearConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.kv_cache_configurator import runner_state
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.unified_draft_pool import runner_state_layer_ids
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_draft_state import DFlashDraftState
from sglang.srt.speculative.dflash_kda_forward import FusedKDAForwardHelper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

HIDDEN, HEADS, HEAD_DIM, CONV = 16, 2, 4, 4
PROJ = HEADS * HEAD_DIM
KDA_LAYERS, MLA_LAYERS = (0, 2), (1,)


def _draft_config(*, full_rank_gate=True, **overrides):
    fields = dict(
        architectures=["DFlashDraftModel"],
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=3,
        num_target_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        max_position_embeddings=4096,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=6,
        linear_attn_config={
            # 1-based, as Kimi Linear lists them.
            "kda_layers": [i + 1 for i in KDA_LAYERS],
            "full_attn_layers": [i + 1 for i in MLA_LAYERS],
            "num_heads": HEADS,
            "head_dim": HEAD_DIM,
            "short_conv_kernel_size": CONV,
            **(
                {"use_full_rank_gate": True, "gate_lower_bound": -5.0}
                if full_rank_gate
                else {}
            ),
        },
        dflash_config={
            "attention_mode": "mla",
            "block_size": 4,
            "target_layer_ids": [0],
        },
    )
    fields.update(overrides)
    return KimiLinearConfig(**fields)


def _model_config(hf_config, *, is_draft_model=True, speculative_algorithm=None):
    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_config = hf_config
    model_config.hf_text_config = hf_config
    model_config.is_draft_model = is_draft_model
    model_config.speculative_algorithm = speculative_algorithm
    model_config.disable_hybrid_swa_memory = False
    model_config.num_nextn_predict_layers = getattr(
        hf_config, "num_nextn_predict_layers", None
    )
    model_config._derive_hybrid_model()
    return model_config


def _specforge_kda_checkpoint(layer_id, *, full_rank_gate):
    """One KDA layer under SpecForge's names: flat A_log and conv weights, a
    low-rank decay gate, and a full-rank or low-rank output gate."""
    shapes = {
        "q_proj.weight": (PROJ, HIDDEN),
        "k_proj.weight": (PROJ, HIDDEN),
        "v_proj.weight": (PROJ, HIDDEN),
        "b_proj.weight": (HEADS, HIDDEN),
        "f_a_proj.weight": (HEAD_DIM, HIDDEN),
        "f_b_proj.weight": (PROJ, HEAD_DIM),
        "q_conv1d.weight": (PROJ, CONV),
        "k_conv1d.weight": (PROJ, CONV),
        "v_conv1d.weight": (PROJ, CONV),
        "A_log": (HEADS,),
        "dt_bias": (PROJ,),
        "o_norm.weight": (HEAD_DIM,),
        "o_proj.weight": (HIDDEN, PROJ),
    }
    if full_rank_gate:
        shapes["g_proj.weight"] = (PROJ, HIDDEN)
    else:
        shapes["g_a_proj.weight"] = (HEAD_DIM, HIDDEN)
        shapes["g_b_proj.weight"] = (PROJ, HEAD_DIM)
    return {
        f"layers.{layer_id}.self_attn.{name}": torch.randn(shape)
        for name, shape in shapes.items()
    }


def _loaded_draft(*, full_rank_gate):
    model = DFlashDraftModel(_draft_config(full_rank_gate=full_rank_gate))
    checkpoint = {}
    for layer_id in KDA_LAYERS:
        checkpoint.update(
            _specforge_kda_checkpoint(layer_id, full_rank_gate=full_rank_gate)
        )
    model.load_weights(checkpoint.items())
    return model, checkpoint


def _state_tensors(state):
    cache = state.pool.mamba_cache
    return [*cache.conv, cache.temporal]


class TestDFlashKDA(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")

    def test_loads_specforge_kda_weights(self):
        """Every SpecForge tensor has to land where the K3 KDA layer reads it,
        for both gate layouts, including the flat A_log and conv weights."""
        for full_rank_gate in (True, False):
            with self.subTest(full_rank_gate=full_rank_gate):
                torch.manual_seed(0)
                model, checkpoint = _loaded_draft(full_rank_gate=full_rank_gate)

                hidden = torch.randn(5, HIDDEN)
                for layer_id in KDA_LAYERS:
                    attn = model.layers[layer_id].self_attn
                    weights = {
                        name.rsplit("self_attn.", 1)[1]: weight
                        for name, weight in checkpoint.items()
                        if name.startswith(f"layers.{layer_id}.")
                    }
                    with torch.no_grad():
                        qkv, beta, decay_gate, output_gate = attn.forward_qkvbfg_fused(
                            hidden
                        )
                    expected_qkv = torch.cat(
                        [
                            hidden @ weights[f"{name}_proj.weight"].T
                            for name in ("q", "k", "v")
                        ],
                        dim=-1,
                    )
                    expected_decay_gate = (
                        hidden @ weights["f_a_proj.weight"].T
                    ) @ weights["f_b_proj.weight"].T
                    expected_output_gate = (
                        hidden @ weights["g_proj.weight"].T
                        if full_rank_gate
                        else (hidden @ weights["g_a_proj.weight"].T)
                        @ weights["g_b_proj.weight"].T
                    )
                    for actual, expected in (
                        (qkv, expected_qkv),
                        (beta, hidden @ weights["b_proj.weight"].T),
                        (decay_gate, expected_decay_gate),
                        (output_gate, expected_output_gate),
                    ):
                        torch.testing.assert_close(
                            actual, expected, atol=1e-5, rtol=1e-5
                        )
                    torch.testing.assert_close(
                        attn.qkv_conv1d.weight.squeeze(1),
                        torch.cat(
                            [
                                weights[f"{name}_conv1d.weight"]
                                for name in ("q", "k", "v")
                            ]
                        ),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        attn.A_log.flatten(), weights["A_log"], rtol=0, atol=0
                    )
                    for name in ("dt_bias", "o_norm.weight", "o_proj.weight"):
                        torch.testing.assert_close(
                            dict(attn.named_parameters())[name],
                            weights[name],
                            rtol=0,
                            atol=0,
                        )
                    self.assertEqual(
                        attn.attn.lower_bound, -5.0 if full_rank_gate else None
                    )

    def test_stacked_projection_matches_each_layer(self):
        """One GEMM over every KDA layer's stacked rows has to give each layer
        the q, k, v, decay gate and beta its own projections give, for both
        output gate layouts."""
        for full_rank_gate in (True, False):
            with self.subTest(full_rank_gate=full_rank_gate):
                torch.manual_seed(0)
                model, _ = _loaded_draft(full_rank_gate=full_rank_gate)
                attns = [model.layers[layer_id].self_attn for layer_id in KDA_LAYERS]
                hidden = torch.randn(5, HIDDEN)
                with torch.no_grad():
                    stacked = FusedKDAForwardHelper(attns).project(hidden)
                    for i, attn in enumerate(attns):
                        qkv, beta, decay_gate, _ = attn.forward_qkvbfg_fused(hidden)
                        for actual, expected in zip(stacked, (qkv, decay_gate, beta)):
                            torch.testing.assert_close(
                                actual[i], expected, atol=1e-5, rtol=1e-5
                            )

    def test_kda_layers_keep_state_even_when_labeled_sliding(self):
        draft = _model_config(
            _draft_config(layer_types=["sliding_attention"] * 3, sliding_window=256)
        )
        self.assertEqual(draft.draft_state_layer_ids, list(KDA_LAYERS))
        self.assertEqual(draft.draft_full_attention_layer_ids, list(MLA_LAYERS))
        self.assertIsNone(draft.swa_attention_layer_ids)
        self.assertEqual(runner_state_layer_ids(draft, runner=None), KDA_LAYERS)

    def test_dflash_full_and_sliding_attention_layers(self):
        dense_config = LlamaConfig(
            architectures=["DFlashDraftModel"],
            num_hidden_layers=3,
            dflash_config={"block_size": 4},
        )
        dense_draft = _model_config(dense_config)
        self.assertEqual(dense_draft.draft_state_layer_ids, [])
        self.assertEqual(dense_draft.draft_full_attention_layer_ids, [0, 1, 2])
        dense_config.layer_types = [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ]
        dense_config.sliding_window = 256
        del dense_config.dflash_config
        mixed_draft = _model_config(dense_config, speculative_algorithm="DFLASH")
        self.assertEqual(mixed_draft.draft_full_attention_layer_ids, [0, 1, 2])

    def test_mtp_and_target_layer_ids(self):
        mtp_head = _model_config(_draft_config(dflash_config=None))
        self.assertEqual(mtp_head.draft_state_layer_ids, [])
        self.assertEqual(mtp_head.draft_full_attention_layer_ids, [0])
        self.assertEqual(runner_state_layer_ids(mtp_head, runner=None), ())

        window_mtp = _model_config(
            _draft_config(architectures=["MiMoV2MTP"], dflash_config=None)
        )
        self.assertEqual(window_mtp.draft_full_attention_layer_ids, [0])

        target = _model_config(_draft_config(), is_draft_model=False)
        self.assertEqual(target.draft_state_layer_ids, [])
        self.assertEqual(target.draft_full_attention_layer_ids, [])
        self.assertEqual(target.hf_config.full_attention_layer_ids, list(MLA_LAYERS))

    def test_prefill_clears_and_copies_the_draft_slots_alone(self):
        """The draft's pool is cloned beside the target's on the same slot ids.
        A reused slot has to start from zero, and a prefix hit has to restore
        the draft's checkpoint, both without touching the target's state."""
        cache_params = _draft_config().mamba2_cache_params
        target = HybridReqToTokenPool(
            size=4,
            mamba_size=8,
            mamba_spec_state_size=4,
            row_width=32,
            device="cpu",
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=list(KDA_LAYERS),
            enable_mamba_extra_buffer=False,
        )
        clone = target.clone_with_new_mamba(
            mamba_size=8,
            mamba_spec_state_size=4,
            cache_params=cache_params,
            device="cpu",
            enable_mamba_extra_buffer=False,
            mamba_layer_ids=list(KDA_LAYERS),
        )
        draft_state = runner_state(clone, None, table_owns_state=True)
        router = KVLayerRouter.from_layer_maps(
            SimpleNamespace(start_layer=0, layer_transfer_counter=None),
            [("full", object(), {MLA_LAYERS[0]: 0})],
        )
        draft_state.bind_routes(router)
        for tensor in (*_state_tensors(target.state), *_state_tensors(draft_state)):
            tensor.fill_(1.0)
        for tensor in _state_tensors(draft_state):
            tensor[:, 2] = 3.0
        target_before = [tensor.clone() for tensor in _state_tensors(target.state)]

        runner = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(layer_router=router),
            req_to_token_pool=clone,
            runner_ids=SimpleNamespace(
                state_ids=lambda sub_pool: SimpleNamespace(ids=lambda ids: ids)
            ),
        )
        DFlashDraftState(draft_runner=runner, kda_layers=[])._clear_and_copy_slots(
            SimpleNamespace(
                mamba_clear_indices=torch.tensor([1]),
                mamba_cow_src_indices=torch.tensor([2]),
                mamba_cow_dst_indices=torch.tensor([5]),
            )
        )
        for tensor in _state_tensors(draft_state):
            self.assertTrue((tensor[:, 1] == 0).all())
            self.assertTrue((tensor[:, 5] == 3.0).all())
            self.assertTrue((tensor[:, 3] == 1.0).all())
        for before, now in zip(target_before, _state_tensors(target.state)):
            self.assertTrue(torch.equal(before, now))


if __name__ == "__main__":
    unittest.main()
