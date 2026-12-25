"""Weight-loading regressions for Bolt E4B NVFP4 DFlash.

Checkpoint: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4.
"""

import itertools
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import Qwen3Config

from sglang.srt.environ import envs
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDFlashHeadWeights(CustomTestCase):
    def setUp(self):
        self.enterContext(published_topology())

    def make_model(self, *, num_context_features=1):
        config = Qwen3Config(
            hidden_size=8,
            num_hidden_layers=1,
            vocab_size=64,
            has_own_lm_head=True,
            dflash_config={"target_layer_ids": list(range(num_context_features))},
        )
        with patch.object(DFlashDraftModel, "decoder_layer_cls") as layer_cls:
            layer_cls.return_value = nn.Module()
            layer_cls.return_value.self_attn = nn.Identity()
            return DFlashDraftModel(config)

    def test_checkpoint_head_is_loaded_instead_of_silently_discarded(self):
        for prefix in ("", "model."):
            with self.subTest(prefix=prefix):
                model = self.make_model()
                weight = torch.arange(512, dtype=torch.float32).reshape(64, 8)
                model.load_weights([(prefix + "lm_head.weight", weight)])
                torch.testing.assert_close(model.own_lm_head.weight, weight)

    def test_partial_updates_preserve_the_loaded_head(self):
        model = self.make_model()
        head = torch.arange(512, dtype=torch.float32).reshape(64, 8)
        model.load_weights([("lm_head.weight", head)])

        norm = torch.full((8,), 0.25)
        model.load_weights([("norm.weight", norm)])
        torch.testing.assert_close(model.norm.weight, norm)
        torch.testing.assert_close(model.own_lm_head.weight, head)

        updated_head = -head
        model.load_weights([("lm_head.weight", updated_head)])
        torch.testing.assert_close(model.own_lm_head.weight, updated_head)
        torch.testing.assert_close(model.norm.weight, norm)

    def test_partial_update_after_a_loader_bypasses_load_weights(self):
        model = self.make_model()
        head = torch.arange(512, dtype=torch.float32).reshape(64, 8)
        with torch.no_grad():
            model.own_lm_head.weight.copy_(head)
        model.post_load_weights()

        norm = torch.full((8,), 0.5)
        model.load_weights([("norm.weight", norm)])
        torch.testing.assert_close(model.norm.weight, norm)
        torch.testing.assert_close(model.own_lm_head.weight, head)

    def test_owned_head_rejects_incompatible_output_paths(self):
        for dflash_config in (
            {"selector_rank": 1, "selector_top_k": 1},
            {
                "projector_type": "domino",
                "shift_label": True,
                "pure_draft_prefix_len": 1,
                "gru_hidden_dim": 4,
                "emb_dim": 4,
            },
        ):
            with self.subTest(dflash_config=dflash_config):
                config = Qwen3Config(
                    hidden_size=8,
                    num_hidden_layers=1,
                    has_own_lm_head=True,
                    dflash_config=dflash_config,
                )
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    DFlashDraftModel(config)

    def test_declared_head_cannot_remain_uninitialized(self):
        with self.assertRaisesRegex(ValueError, "missing head weights"):
            self.make_model().load_weights([])

    def test_owned_head_loads_tp_split_fc(self):
        """Each TP rank must load its rows from the full FC even with an owned head."""
        self.enterContext(envs.SGLANG_OPT_DFLASH_TP_AUX_FC.override(True))
        self.enterContext(patch("sglang.srt.models.dflash._is_cuda", False))
        fc = torch.arange(8 * 24, dtype=torch.float32).reshape(8, 24)
        head = torch.arange(512, dtype=torch.float32).reshape(64, 8)

        for rank, prefix in itertools.product((0, 1), ("", "model.", "encoder.")):
            with (
                self.subTest(rank=rank, prefix=prefix),
                published_topology(tp_size=2, ranks={"world_rank": rank}),
            ):
                model = self.make_model(num_context_features=3)
                name = prefix + "fc.weight"
                local_fc = fc.chunk(2)[rank]
                local_head = head.chunk(2)[rank]
                model.load_weights([(name, fc), ("lm_head.weight", head)])
                torch.testing.assert_close(model.fc.weight, local_fc)
                torch.testing.assert_close(model.own_lm_head.weight, local_head)

                model.load_weights([(name, -fc)])
                torch.testing.assert_close(model.fc.weight, -local_fc)
                torch.testing.assert_close(model.own_lm_head.weight, local_head)

                with self.assertRaisesRegex(ValueError, r"fc\.weight shape mismatch"):
                    model.load_weights([(name, local_fc)])


if __name__ == "__main__":
    unittest.main()
