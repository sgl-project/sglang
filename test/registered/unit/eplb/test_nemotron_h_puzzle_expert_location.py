"""The expert count a NemotronH Puzzle checkpoint declares.

Every launch builds trivial expert-location metadata before the weights load, so
the layout this property reads decides whether the model boots at all. The
published Puzzle checkpoints set ``n_routed_experts`` once at the top level and
leave it out of the per-block dicts.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.nemotron_h import NemotronHPuzzleConfig
from sglang.srt.eplb.expert_location import compute_initial_expert_location_metadata
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

# The published block sequence and the two per-block keys that vary: 88 blocks,
# 40 of them MoE. The routed expert count is uniform and lives at the top level.
LAYER_TYPES = (
    "mamba moe mamba moe mamba moe mamba attention moe mamba moe mamba moe mamba moe "
    "mamba attention moe mamba moe mamba moe mamba moe mamba attention moe mamba moe "
    "mamba moe mamba moe mamba moe mamba attention moe mamba moe mamba moe mamba moe "
    "mamba moe mamba attention moe mamba moe mamba moe mamba moe mamba moe mamba "
    "attention moe mamba moe mamba moe mamba moe mamba moe mamba attention moe mamba moe "
    "mamba moe mamba moe mamba attention moe mamba moe mamba moe mamba moe mamba moe"
).split()
# (num_experts_per_tok, moe_intermediate_size) of each MoE block, in order.
MOE_BLOCKS = list(
    zip(
        [
            int(x)
            for x in (
                "4 8 10 8 8 8 12 8 10 8 12 14 12 12 12 12 12 12 10 12 12 12 14 10 10 12 8 12 10 8 8 "
                "10 10 10 12 12 14 16 18 18"
            ).split()
        ],
        [
            int(x)
            for x in (
                "1280 1280 1280 1280 1280 1280 1280 1280 1280 1280 2688 1536 2688 1536 1536 2688 2688 "
                "2688 1536 2688 2688 1792 1792 1280 1280 1280 1280 1280 1280 1280 1280 1280 1280 1280 "
                "1280 1280 1280 1280 1792 2048"
            ).split()
        ],
    )
)
NUM_ROUTED_EXPERTS = 512
MTP_BLOCK_CONFIGS = [
    {"block_type": "attention"},
    {"block_type": "moe", "moe_intermediate_size": 2688, "num_experts_per_tok": 22},
]


def block_configs(per_block_experts=None):
    """The checkpoint's block dicts; per_block_experts adds the per-block key."""
    blocks = []
    moe_idx = 0
    for layer_type in LAYER_TYPES:
        if layer_type != "moe":
            blocks.append({"block_type": layer_type})
            continue
        num_experts_per_tok, moe_intermediate_size = MOE_BLOCKS[moe_idx]
        block = {
            "block_type": "moe",
            "moe_intermediate_size": moe_intermediate_size,
            "num_experts_per_tok": num_experts_per_tok,
        }
        if per_block_experts is not None:
            block["n_routed_experts"] = per_block_experts[moe_idx]
        blocks.append(block)
        moe_idx += 1
    return blocks


def puzzle_config(blocks, n_routed_experts=NUM_ROUTED_EXPERTS):
    return NemotronHPuzzleConfig(
        architectures=["NemotronHPuzzleForCausalLM"],
        block_configs=blocks,
        mtp_block_configs=MTP_BLOCK_CONFIGS,
        layers_block_type=LAYER_TYPES,
        num_nextn_predict_layers=1,
        n_routed_experts=n_routed_experts,
        hidden_size=4096,
        intermediate_size=21504,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=131072,
        mamba_num_heads=128,
        mamba_head_dim=64,
        ssm_state_size=96,
        conv_kernel=4,
        expand=2,
        n_group=1,
        topk_group=1,
        moe_shared_expert_intermediate_size=5376,
        moe_latent_size=1024,
        n_shared_experts=1,
        routed_scaling_factor=5.0,
        mlp_hidden_act="relu2",
        max_position_embeddings=262144,
        dtype="bfloat16",
    )


def moe_block_index(layer_idx):
    """Position of a MoE layer in MOE_BLOCKS, or None for a non-MoE layer."""
    if LAYER_TYPES[layer_idx] != "moe":
        return None
    return sum(1 for layer_type in LAYER_TYPES[:layer_idx] if layer_type == "moe")


class TestPuzzleExpertLocation(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")

    def initial_metadata(self, config):
        """The metadata the default launch builds, from a real checkpoint dir."""
        with TemporaryDirectory() as checkpoint:
            config.save_pretrained(checkpoint)
            model_config = ModelConfig(model_path=checkpoint)
            return compute_initial_expert_location_metadata(model_config, moe_ep_rank=0)

    def test_default_launch_reads_the_top_level_count(self):
        """A checkpoint that sets n_routed_experts once must still boot."""
        metadata = self.initial_metadata(puzzle_config(block_configs()))
        self.assertEqual(metadata.num_logical_experts, NUM_ROUTED_EXPERTS)
        self.assertEqual(metadata.num_layers, len(LAYER_TYPES))

    def test_a_block_count_still_overrides_the_top_level(self):
        """The per-block key stays an override where a block carries it."""
        per_block = [64] * len(MOE_BLOCKS)
        per_block[3] = 512
        config = puzzle_config(block_configs(per_block_experts=per_block))
        self.assertEqual(config.max_n_routed_experts, 512)

        uniform = puzzle_config(block_configs(per_block_experts=[64] * len(MOE_BLOCKS)))
        self.assertEqual(uniform.max_n_routed_experts, 64)

    def test_every_layer_resolves_the_fields_its_block_carries(self):
        """Model construction reads top-k and the expert width per layer."""
        config = puzzle_config(block_configs())
        for layer_idx in range(len(LAYER_TYPES)):
            layer_config = config.get_nemotron_h_config_for_layer(layer_idx)
            moe_idx = moe_block_index(layer_idx)
            with self.subTest(layer=layer_idx, block=LAYER_TYPES[layer_idx]):
                self.assertEqual(layer_config.n_routed_experts, NUM_ROUTED_EXPERTS)
                if moe_idx is None:
                    continue
                num_experts_per_tok, moe_intermediate_size = MOE_BLOCKS[moe_idx]
                self.assertEqual(layer_config.num_experts_per_tok, num_experts_per_tok)
                self.assertEqual(
                    layer_config.moe_intermediate_size, moe_intermediate_size
                )

    def test_the_eplb_check_reads_the_top_level_count(self):
        """--enable-eplb must validate the published layout, not raise KeyError."""
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _validate_expert_remap,
        )

        cfg = SimpleNamespace(
            moe_runner_backend="auto", enable_eplb=True, moe_a2a_backend="none"
        )
        _validate_expert_remap(
            cfg, puzzle_config(block_configs()), "NemotronHPuzzleForCausalLM"
        )

        per_block = [64] * len(MOE_BLOCKS)
        per_block[0] = 512
        with self.assertRaisesRegex(ValueError, "same routed expert count"):
            _validate_expert_remap(
                cfg,
                puzzle_config(block_configs(per_block_experts=per_block)),
                "NemotronHPuzzleForCausalLM",
            )

    def test_the_mtp_block_reads_its_own_fields_and_the_top_level_count(self):
        """The draft config is a copy whose block list is the MTP one."""
        mtp_config = puzzle_config(block_configs()).get_mtp_config()
        moe_layer = mtp_config.get_nemotron_h_config_for_layer(1)
        self.assertEqual(moe_layer.num_experts_per_tok, 22)
        self.assertEqual(moe_layer.moe_intermediate_size, 2688)
        self.assertEqual(mtp_config.max_n_routed_experts, NUM_ROUTED_EXPERTS)


if __name__ == "__main__":
    unittest.main()
