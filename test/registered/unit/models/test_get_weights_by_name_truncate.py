"""Weight inspection returns the truncated rows without materializing the full tensor."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Exaone4Config, GraniteConfig, LlamaConfig, OPTConfig
from transformers import EmbeddingGemma2Config

from sglang.srt.models.embedding_gemma2 import EmbeddingGemma2Model
from sglang.srt.models.exaone4 import Exaone4ForCausalLM
from sglang.srt.models.granite import GraniteForCausalLM
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.models.opt import OPTForCausalLM
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

HIDDEN = 32
HEADS = 4
KV_HEADS = 2
INTERMEDIATE = 48
TRUNCATE_SIZES = (None, 0, 1, 3, 100, -1, -2, -100)


def _common():
    return dict(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        vocab_size=64,
        max_position_embeddings=32,
    )


def _build_models(tie=False):
    models = {
        "llama": LlamaForCausalLM(LlamaConfig(**_common(), tie_word_embeddings=tie)),
        "granite": GraniteForCausalLM(
            GraniteConfig(**_common(), tie_word_embeddings=tie)
        ),
        "opt": OPTForCausalLM(
            OPTConfig(
                hidden_size=HIDDEN,
                ffn_dim=INTERMEDIATE,
                num_hidden_layers=1,
                num_attention_heads=HEADS,
                vocab_size=64,
                max_position_embeddings=32,
                word_embed_proj_dim=HIDDEN,
                tie_word_embeddings=tie,
            )
        ),
        "exaone4": Exaone4ForCausalLM(
            Exaone4Config(
                **_common(),
                tie_word_embeddings=tie,
                sliding_window=None,
                sliding_window_pattern=None,
                layer_types=["full_attention"],
            )
        ),
    }
    for model in models.values():
        for i, param in enumerate(model.parameters()):
            with torch.no_grad():
                param.copy_(
                    torch.arange(param.numel(), dtype=torch.float32).reshape(
                        param.shape
                    )
                    / 7.0
                    + i
                )
    return models


class TestGetWeightsByNameTruncate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        reset_context()
        cls._rope_patch = patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        cls._rope_patch.start()
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )
        cls.models = _build_models(tie=False)
        cls.tied_models = _build_models(tie=True)
        cls.gemma = EmbeddingGemma2Model(EmbeddingGemma2Config())

    @classmethod
    def tearDownClass(cls):
        cls._rope_patch.stop()
        reset_context()

    def _read(self, model, name, truncate_size, tp_size=1):
        """Call get_weights_by_name and record the shape of every tensor moved by .cpu()."""
        moved = []
        original_cpu = torch.Tensor.cpu

        def recording_cpu(tensor, *args, **kwargs):
            moved.append(tuple(tensor.shape))
            return original_cpu(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "cpu", recording_cpu):
            result = model.get_weights_by_name(
                name, truncate_size=truncate_size, tp_size=tp_size
            )
        return result, moved

    def _check(self, model, name, full_rows, truncate_size, tp_size=1):
        expected = full_rows.to(torch.float32).numpy().tolist()[:truncate_size]
        result, moved = self._read(model, name, truncate_size, tp_size)
        self.assertIsNotNone(result)
        self.assertEqual(result, expected)
        self.assertTrue(moved, "expected the result to pass through .cpu()")
        # Only the rows that are returned may be copied to CPU / turned into a list.
        self.assertLessEqual(max(shape[0] for shape in moved), len(expected))

    def test_plain_parameters_match_full_list_truncation(self):
        cases = {
            "llama": [
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.self_attn.o_proj.weight",
                "model.layers.0.input_layernorm.weight",
                "model.embed_tokens.weight",
            ],
            "granite": [
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.input_layernorm.weight",
            ],
            "exaone4": [
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.self_attn.q_norm.weight",
            ],
            "opt": [
                "model.decoder.layers.0.fc2.weight",
                "model.decoder.layers.0.fc2.bias",
                "model.decoder.embed_positions.weight",
            ],
        }
        for key, names in cases.items():
            model = self.models[key]
            params = dict(model.named_parameters())
            for name in names:
                for truncate_size in TRUNCATE_SIZES:
                    with self.subTest(
                        model=key, name=name, truncate_size=truncate_size
                    ):
                        self._check(model, name, params[name].data, truncate_size)

    def test_embedding_gemma2_matches_full_list_truncation(self):
        params = dict(self.gemma.named_parameters())
        for name in (
            "language_model.layers.0.mlp.down_proj.weight",
            "language_model.layers.0.self_attn.q_norm.weight",
        ):
            for truncate_size in TRUNCATE_SIZES:
                with self.subTest(name=name, truncate_size=truncate_size):
                    self._check(self.gemma, name, params[name].data, truncate_size)

    def test_packed_projection_shards_are_truncated_after_selection(self):
        for key, model in self.models.items():
            params = dict(model.named_parameters())
            prefix = "model.decoder.layers.0" if key == "opt" else "model.layers.0"
            qkv = params[f"{prefix}.self_attn.qkv_proj.weight"].data
            head_dim = HIDDEN // HEADS
            q_rows = HEADS * head_dim
            kv_rows = (HEADS if key == "opt" else KV_HEADS) * head_dim
            shards = {
                f"{prefix}.self_attn.q_proj.weight": qkv[:q_rows],
                f"{prefix}.self_attn.k_proj.weight": qkv[q_rows : q_rows + kv_rows],
                f"{prefix}.self_attn.v_proj.weight": qkv[q_rows + kv_rows :],
            }
            if key != "opt":
                gate_up = params[f"{prefix}.mlp.gate_up_proj.weight"].data
                shards[f"{prefix}.mlp.gate_proj.weight"] = gate_up[:INTERMEDIATE]
                shards[f"{prefix}.mlp.up_proj.weight"] = gate_up[INTERMEDIATE:]
            for name, rows in shards.items():
                for truncate_size in TRUNCATE_SIZES:
                    with self.subTest(
                        model=key, name=name, truncate_size=truncate_size
                    ):
                        self._check(model, name, rows, truncate_size)

    def test_tied_lm_head_is_truncated_before_materialization(self):
        for key in ("llama", "granite", "exaone4"):
            model = self.tied_models[key]
            embed = model.model.embed_tokens.weight.data
            for truncate_size in TRUNCATE_SIZES:
                with self.subTest(model=key, truncate_size=truncate_size):
                    self._check(model, "lm_head.weight", embed, truncate_size)

    def test_row_parallel_tp_gather_keeps_all_columns(self):
        """Row-parallel shards are joined along dim 1, so the row limit applies
        to the gathered tensor and must keep every gathered column."""
        for key, model in self.models.items():
            if key == "opt":
                continue  # OPT gathers nothing by name: its projections are out_proj/fc2.
            weight = dict(model.named_parameters())[
                "model.layers.0.mlp.down_proj.weight"
            ].data
            tp_size = 2

            def gather(outputs, local):
                for rank, out in enumerate(outputs):
                    out.copy_(local + rank * 1000)

            with patch("torch.distributed.all_gather", side_effect=gather):
                gathered = torch.cat(
                    [weight + rank * 1000 for rank in range(tp_size)], dim=1
                )
                for truncate_size in TRUNCATE_SIZES:
                    with self.subTest(model=key, truncate_size=truncate_size):
                        self._check(
                            model,
                            "model.layers.0.mlp.down_proj.weight",
                            gathered,
                            truncate_size,
                            tp_size=tp_size,
                        )


if __name__ == "__main__":
    unittest.main()
