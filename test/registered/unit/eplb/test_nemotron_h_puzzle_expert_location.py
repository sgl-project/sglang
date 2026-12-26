"""The expert count a NemotronH Puzzle checkpoint declares.

Every launch builds trivial expert-location metadata before the weights load, so
the layout this property reads decides whether the model boots at all. The
published Puzzle checkpoints set ``n_routed_experts`` once at the top level and
leave it out of the per-block dicts.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import copy
import json
import os
import pickle
import unittest
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import LlamaConfig

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.nemotron_h import NemotronHConfig, NemotronHPuzzleConfig
from sglang.srt.eplb.expert_location import compute_initial_expert_location_metadata
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.runtime_context import get_context, get_parallel, reset_context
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
# The published Bolt wrapper shares that block sequence and sets the count only
# inside the blocks: n_routed_experts and moe_intermediate_size, in order.
BOLT_PER_BLOCK = [
    int(x)
    for x in (
        "240 240 240 304 240 240 240 304 304 432 432 240 432 304 304 432 368 368 368 432 "
        "368 496 432 240 368 368 304 240 240 240 240 368 368 432 432 496 432 432 496 368"
    ).split()
]
BOLT_INTERMEDIATE_SIZES = [
    int(x)
    for x in (
        "2048 1536 2048 2304 2304 2048 2048 2304 2048 2560 2304 2048 2304 2560 2304 2304 "
        "2304 2048 2304 2560 2560 2560 2560 2304 2304 2560 2048 2304 2304 2048 2048 2048 "
        "2304 2304 2560 2560 2560 2560 2560 2560"
    ).split()
]
MTP_BLOCK_CONFIGS = [
    {"block_type": "attention"},
    {"block_type": "moe", "moe_intermediate_size": 2688, "num_experts_per_tok": 22},
]
# The ways a config reaches the model without being constructed from a file.
CLONES = {
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda config: pickle.loads(pickle.dumps(config)),
}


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


def homogeneous_block_configs(moe_intermediate_size=1280, num_experts_per_tok=8):
    """The published block sequence with one expert width and top-k everywhere."""
    blocks = block_configs()
    for block in blocks:
        if block["block_type"] == "moe":
            block["moe_intermediate_size"] = moe_intermediate_size
            block["num_experts_per_tok"] = num_experts_per_tok
    return blocks


def puzzle_config(
    blocks,
    n_routed_experts=NUM_ROUTED_EXPERTS,
    moe_intermediate_size=None,
    num_experts_per_tok=None,
    layers_block_type=LAYER_TYPES,
    mtp_block_configs=MTP_BLOCK_CONFIGS,
    num_nextn_predict_layers=1,
):
    """The published layout; None leaves that top-level key out."""
    top_level = {}
    if n_routed_experts is not None:
        top_level["n_routed_experts"] = n_routed_experts
    if moe_intermediate_size is not None:
        top_level["moe_intermediate_size"] = moe_intermediate_size
    if num_experts_per_tok is not None:
        top_level["num_experts_per_tok"] = num_experts_per_tok
    return NemotronHPuzzleConfig(
        architectures=["NemotronHPuzzleForCausalLM"],
        block_configs=blocks,
        mtp_block_configs=mtp_block_configs,
        layers_block_type=layers_block_type,
        num_nextn_predict_layers=num_nextn_predict_layers,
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
        **top_level,
    )


def moe_block_index(layer_idx):
    """Position of a MoE layer in MOE_BLOCKS, or None for a non-MoE layer."""
    if LAYER_TYPES[layer_idx] != "moe":
        return None
    return sum(1 for layer_type in LAYER_TYPES[:layer_idx] if layer_type == "moe")


class _FakeSocket:
    """A zmq socket that records what the expert backup classes send."""

    def __init__(self):
        self.sent = []

    def bind(self, address):
        pass

    def connect(self, address):
        pass

    def setsockopt(self, *args):
        pass

    def send_pyobj(self, obj, flags=0, protocol=None):
        self.sent.append(obj)

    def recv_pyobj(self, flags=0):
        # One engine: readiness for the manager, a backup reply for the client.
        return SimpleNamespace(
            rank=0, weight_pointer_map={}, session_id="session", buffer_size=0
        )

    def close(self):
        pass


class _FakeZmq:
    """The part of the zmq module the expert backup classes use."""

    PULL, PUB, SUB, PUSH, SUBSCRIBE = "PULL", "PUB", "SUB", "PUSH", "SUBSCRIBE"

    def __init__(self):
        self.sockets = []

    def Context(self, io_threads):  # noqa: N802 - the zmq name
        return self

    def socket(self, socket_type):
        socket = _FakeSocket()
        self.sockets.append(socket)
        return socket


class _FakeTransferEngine:
    """Records the transfers the client would have made."""

    def __init__(self):
        self.calls = []
        self.engine = SimpleNamespace(batch_transfer_sync_read=self._read)

    def _read(self, session_id, local_ptrs, server_ptrs, sizes):
        self.calls.append((session_id, len(local_ptrs)))
        return 0


def stub_backup_weights(manager):
    """Stand in for reading expert weights from disk."""
    manager.session_id = "session"
    manager.continuous_buffer = torch.empty(0, dtype=torch.uint8)


def stub_transfer_client(client):
    """Stand in for the transfer engine setup."""
    client.transfer_engine = _FakeTransferEngine()
    client.params_dict = {}


def gather_local_ip(object_list, obj, group=None):
    """A single-process all_gather: every rank is this host."""
    object_list[:] = ["127.0.0.1"] * len(object_list)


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

    def metadata_from_config_json(self, config_dict):
        """The same metadata, from a config.json a converter wrote by hand."""
        with TemporaryDirectory() as checkpoint:
            with open(os.path.join(checkpoint, "config.json"), "w") as file:
                json.dump(config_dict, file)
            model_config = ModelConfig(model_path=checkpoint)
            return compute_initial_expert_location_metadata(model_config, moe_ep_rank=0)

    def saved_config_json(self, config):
        """The config.json save_pretrained writes for this config."""
        with TemporaryDirectory() as checkpoint:
            config.save_pretrained(checkpoint)
            return self.config_json_at(checkpoint)

    @staticmethod
    def config_json_at(checkpoint):
        """The config.json a checkpoint directory holds."""
        with open(os.path.join(checkpoint, "config.json")) as file:
            return json.load(file)

    def model_config_from_config_json(self, config_dict):
        """The ModelConfig a converter's own config.json gives."""
        checkpoint = TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        with open(os.path.join(checkpoint.name, "config.json"), "w") as file:
            json.dump(config_dict, file)
        return ModelConfig(model_path=checkpoint.name)

    def server_args_for(self, config, **kwargs):
        """The ServerArgs resolution and startup checks a launch performs."""
        checkpoint = TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        if isinstance(config, dict):
            with open(os.path.join(checkpoint.name, "config.json"), "w") as file:
                json.dump(config, file)
        else:
            config.save_pretrained(checkpoint.name)
        server_args = ServerArgs(
            model_path=checkpoint.name,
            device="cpu",
            disable_radix_cache=True,
            disable_overlap_schedule=True,
            **kwargs,
        )
        server_args.resolve_once()
        server_args.check_server_args()
        return server_args

    def lora_adapter_dir(self, target_modules):
        """A PEFT adapter config naming these targets; no weights are read."""
        adapter = TemporaryDirectory()
        self.addCleanup(adapter.cleanup)
        with open(os.path.join(adapter.name, "adapter_config.json"), "w") as file:
            json.dump(
                {
                    "peft_type": "LORA",
                    "r": 16,
                    "lora_alpha": 16,
                    "target_modules": target_modules,
                },
                file,
            )
        return adapter.name

    @staticmethod
    def lora_launch():
        """The context and the stubs a CPU launch of a LoRA manager needs."""
        stack = ExitStack()
        stack.enter_context(get_context().override_server_args(enable_lora=True))
        stack.enter_context(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_cp_size=1,
                attn_dp_size=1,
                moe_tp_size=1,
                moe_ep_size=1,
            )
        )
        # The adapter's weights are the only part a CPU test cannot build.
        for name, replacement in (
            ("load_lora_weights", lambda self, lora_ref: None),
            ("init_lora_modules", lambda self: None),
            ("update_lora_info", lambda self: None),
        ):
            stack.enter_context(mock.patch.object(LoRAManager, name, replacement))
        return stack

    def lora_manager(self, config, server_args, target_modules):
        """The manager a launch builds for an adapter whose PEFT config is these."""
        path = self.lora_adapter_dir(target_modules)
        base_model = torch.nn.Linear(2, 2)
        base_model.config = config
        return LoRAManager(
            base_model=base_model,
            base_hf_config=config,
            max_device_loras=2,
            load_config=None,
            dtype=torch.float32,
            server_args=server_args,
            lora_backend="triton",
            lora_paths=[
                LoRARef(lora_name="a", lora_path=path, lora_id=path, pinned=False)
            ],
        )

    @staticmethod
    def counts(model_config):
        """(public attribute, launch max, layer 1's own count) of a text config."""
        text_config = model_config.hf_text_config
        return (
            text_config.n_routed_experts,
            text_config.max_n_routed_experts,
            text_config.get_nemotron_h_config_for_layer(1).n_routed_experts,
        )

    def assert_count_left_out(self, serialized, *, nested=False):
        """No public key and no storage name in one serialized form."""
        config = json.loads(serialized) if isinstance(serialized, str) else serialized
        if nested:
            config = config["llm_config"]
        self.assertNotIn("n_routed_experts", config)
        self.assertNotIn("_declared_n_routed_experts", config)

    def bolt_wrapper_config(self):
        """The published Bolt config.json, written without the config class."""
        moe_blocks = iter(zip(BOLT_PER_BLOCK, BOLT_INTERMEDIATE_SIZES, strict=True))
        blocks = []
        for layer_type in LAYER_TYPES:
            block = {"block_type": layer_type}
            if layer_type == "moe":
                n_routed_experts, moe_intermediate_size = next(moe_blocks)
                block["moe_intermediate_size"] = moe_intermediate_size
                block["n_routed_experts"] = n_routed_experts
                block["num_experts_per_tok"] = 9
            blocks.append(block)
        return {
            "architectures": ["NemotronH_Omni_Reasoning_V3"],
            "model_type": "nemotron_h_omni",
            "dtype": "bfloat16",
            "force_image_size": 512,
            "patch_size": 16,
            "video_temporal_patch_size": 2,
            "vision_config": {
                "model_type": "radio",
                "image_size": 224,
                "patch_size": 16,
                "video_temporal_patch_size": 2,
            },
            "llm_config": {
                "architectures": ["NemotronHPuzzleForCausalLM"],
                "model_type": "nemotron_h_puzzle",
                "block_configs": blocks,
                "layers_block_type": LAYER_TYPES,
                "mtp_block_configs": [],
                "num_nextn_predict_layers": 0,
                "num_experts": 512,
                "num_local_experts": 512,
                "hidden_size": 4096,
                "intermediate_size": 2688,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 131072,
                "mamba_num_heads": 128,
                "mamba_head_dim": 64,
                "ssm_state_size": 128,
                "conv_kernel": 4,
                "expand": 2,
                "n_group": 1,
                "topk_group": 1,
                "moe_shared_expert_intermediate_size": 5376,
                "moe_latent_size": 1024,
                "n_shared_experts": 1,
                "routed_scaling_factor": 5.0,
                "mlp_hidden_act": "relu2",
                "max_position_embeddings": 262144,
                "dtype": "bfloat16",
            },
        }

    def omni_wrapper_config(self, llm_config):
        """The published Bolt wrapper fields around a language config."""
        config = self.bolt_wrapper_config()
        config["llm_config"] = llm_config
        return config

    def labs3_wrapper_config(self):
        """The published Labs-3 layout inside the published omni wrapper shape."""
        return self.omni_wrapper_config(puzzle_config(block_configs()).to_dict())

    def homogeneous_wrapper_config(self, num_experts_per_tok=8):
        """A wrapper whose inner layout shares one width and one top-k."""
        return self.omni_wrapper_config(
            puzzle_config(
                homogeneous_block_configs(
                    moe_intermediate_size=1280,
                    num_experts_per_tok=num_experts_per_tok,
                ),
                moe_intermediate_size=1280,
                num_experts_per_tok=num_experts_per_tok,
            ).to_dict()
        )

    def plain_omni_wrapper_config(self):
        """The published omni wrapper fields around a plain NemotronHConfig."""
        inner = NemotronHConfig(
            architectures=["NemotronHForCausalLM"],
            layers_block_type=LAYER_TYPES,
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
            n_routed_experts=128,
            num_experts_per_tok=2,
            moe_intermediate_size=1280,
            moe_shared_expert_intermediate_size=5376,
            moe_latent_size=1024,
            n_shared_experts=1,
            routed_scaling_factor=5.0,
            mlp_hidden_act="relu2",
            max_position_embeddings=262144,
            dtype="bfloat16",
        ).to_dict()
        inner["model_type"] = "nemotron_h"
        inner["architectures"] = ["NemotronHForCausalLM"]
        inner.pop("block_configs", None)
        inner.pop("mtp_block_configs", None)
        return self.omni_wrapper_config(inner)

    def reloaded(self, config):
        """What from_pretrained gives back for this config's own save."""
        with TemporaryDirectory() as checkpoint:
            config.save_pretrained(checkpoint)
            return type(config).from_pretrained(checkpoint)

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
            moe_runner_backend="auto",
            enable_eplb=True,
            moe_a2a_backend="none",
            eplb_rebalance_layers_per_chunk=None,
            pp_size=1,
        )
        _validate_expert_remap(
            cfg,
            puzzle_config(homogeneous_block_configs()),
            "NemotronHPuzzleForCausalLM",
        )

        with self.assertRaisesRegex(ValueError, "one expert weight shape"):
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

    def test_eplb_startup_rejects_a_layout_with_mixed_expert_widths(self):
        """A rebalance copies through one scratch buffer sized from the first layer."""
        with self.assertRaisesRegex(ValueError, "one expert weight shape"):
            self.server_args_for(
                puzzle_config(block_configs()),
                enable_eplb=True,
                tp_size=2,
                ep_size=2,
            )
        # One layer per chunk sizes the scratch from that layer's own weights.
        self.server_args_for(
            puzzle_config(block_configs()),
            enable_eplb=True,
            tp_size=2,
            ep_size=2,
            eplb_rebalance_layers_per_chunk=1,
        )
        # A layout whose MoE layers share one width still launches.
        self.server_args_for(
            puzzle_config(homogeneous_block_configs(1280)),
            enable_eplb=True,
            tp_size=2,
            ep_size=2,
        )

    def test_eplb_startup_rejects_a_layer_whose_latent_width_differs(self):
        """The scratch also carries the expert hidden axis, not only the width."""
        blocks = homogeneous_block_configs(1280)
        blocks[1]["moe_latent_size"] = 2048
        with self.assertRaisesRegex(ValueError, r"\[\(1024, 1280\), \(2048, 1280\)\]"):
            self.server_args_for(
                puzzle_config(blocks),
                enable_eplb=True,
                tp_size=2,
                ep_size=2,
            )
        # That layer's own chunk sizes its scratch from itself.
        self.server_args_for(
            puzzle_config(blocks),
            enable_eplb=True,
            tp_size=2,
            ep_size=2,
            eplb_rebalance_layers_per_chunk=1,
        )

    def test_modes_without_a_rebalance_keep_their_own_expert_shapes(self):
        """Only EPLB migrates weights through scratch; a static map does not."""
        self.server_args_for(
            puzzle_config(block_configs()),
            init_expert_location=json.dumps({"logical_count": NUM_ROUTED_EXPERTS}),
        )
        self.server_args_for(
            puzzle_config(block_configs()),
            ep_num_redundant_experts=2,
        )

    def test_eplb_chunks_each_pipeline_stage_separately(self):
        """A stage chunks its own layers, so a global chunk can straddle one."""
        blocks = [
            {
                "block_type": "moe",
                "moe_intermediate_size": width,
                "num_experts_per_tok": 4,
            }
            for width in (256, 256, 512, 512)
        ]
        config = puzzle_config(
            blocks,
            layers_block_type=["moe"] * len(blocks),
            mtp_block_configs=[],
            num_nextn_predict_layers=0,
        )
        # Stage 1 builds layers [1, 4) and chunks them as [1, 2] and [3].
        with mock.patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": "1,3"}):
            with self.assertRaisesRegex(ValueError, r"layers \[1, 2\] resolve"):
                self.server_args_for(
                    config,
                    enable_eplb=True,
                    pp_size=2,
                    tp_size=2,
                    ep_size=2,
                    eplb_rebalance_layers_per_chunk=2,
                )

    def test_lora_startup_rejects_a_layout_the_pool_cannot_size(self):
        """The routed pool reads one top-level width for every layer."""
        with self.assertRaisesRegex(ValueError, "top-level moe_intermediate_size"):
            self.server_args_for(
                puzzle_config(block_configs()),
                enable_lora=True,
                max_lora_rank=16,
                lora_target_modules=["down_proj"],
            )
        # A dense-only target set never allocates the routed-expert buffers.
        self.server_args_for(
            puzzle_config(block_configs()),
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["qkv_proj", "o_proj"],
        )
        # A layout whose blocks share the top-level width still launches.
        self.server_args_for(
            puzzle_config(homogeneous_block_configs(1280), moe_intermediate_size=1280),
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["down_proj"],
        )

    def test_lora_paths_alone_is_gated_by_the_adapters_own_targets(self):
        """--lora-target-modules is optional: the pool's targets come from the adapters."""
        self.server_args_for(
            puzzle_config(block_configs()),
            enable_lora=True,
            lora_paths=[
                {
                    "lora_name": "attention_only",
                    "lora_path": self.lora_adapter_dir(["q_proj", "o_proj"]),
                }
            ],
        )

    def test_the_resolved_targets_decide_the_routed_expert_refusal(self):
        """init_state resolves the pool's targets from the adapters before it allocates."""
        config = puzzle_config(block_configs())
        server_args = self.server_args_for(
            config,
            enable_lora=True,
            lora_paths=[
                {
                    "lora_name": "attention_only",
                    "lora_path": self.lora_adapter_dir(["q_proj", "o_proj"]),
                }
            ],
        )
        pool_allocated = []
        with (
            self.lora_launch(),
            mock.patch.object(
                LoRAManager,
                "init_memory_pool",
                lambda self: pool_allocated.append(True),
            ),
        ):
            manager = self.lora_manager(config, server_args, ["q_proj", "o_proj"])
        self.assertEqual(sorted(manager.target_modules), ["o_proj", "qkv_proj"])
        self.assertTrue(pool_allocated)
        for target_modules in (["down_proj"], ["gate_up_proj"]):
            with (
                self.subTest(target_modules=target_modules),
                self.lora_launch(),
                self.assertRaisesRegex(ValueError, "top-level moe_intermediate_size"),
            ):
                self.lora_manager(config, server_args, target_modules)

    def test_a_non_puzzle_config_with_block_configs_is_left_alone(self):
        """DeciLM carries block_configs of config objects, not Nemotron-H block dicts."""
        deci_lm = LlamaConfig(
            vocab_size=1000,
            hidden_size=2048,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=8,
            intermediate_size=8192,
        )
        deci_lm.block_configs = [
            SimpleNamespace(attention=SimpleNamespace(no_op=False))
        ]
        server_args = self.server_args_for(
            puzzle_config(block_configs()),
            enable_lora=True,
            lora_paths=[
                {"lora_name": "a", "lora_path": self.lora_adapter_dir(["down_proj"])}
            ],
        )
        pool_allocated = []
        with (
            self.lora_launch(),
            mock.patch.object(
                LoRAManager,
                "init_memory_pool",
                lambda self: pool_allocated.append(True),
            ),
        ):
            manager = self.lora_manager(deci_lm, server_args, ["down_proj"])
        self.assertEqual(sorted(manager.target_modules), ["down_proj"])
        self.assertTrue(pool_allocated)

    def test_the_omni_wrapper_is_gated_through_its_text_config(self):
        """The wrapper reaches the check only as the inner Puzzle config."""
        wrapper = self.model_config_from_config_json(
            self.bolt_wrapper_config()
        ).hf_config
        self.assertIsInstance(wrapper.get_text_config(), NemotronHPuzzleConfig)
        server_args = self.server_args_for(
            self.bolt_wrapper_config(),
            enable_lora=True,
            lora_paths=[
                {"lora_name": "a", "lora_path": self.lora_adapter_dir(["down_proj"])}
            ],
        )
        with (
            self.lora_launch(),
            self.assertRaisesRegex(ValueError, "top-level moe_intermediate_size"),
        ):
            self.lora_manager(wrapper, server_args, ["down_proj"])

    def test_lora_gate_up_aliases_are_routed_expert_targets(self):
        """gate_proj/up_proj normalize to the same routed target as gate_up_proj."""
        for alias in ("gate_proj", "up_proj"):
            for kind, config in (
                ("direct", lambda: puzzle_config(block_configs())),
                ("omni", self.bolt_wrapper_config),
            ):
                with self.subTest(alias=alias, kind=kind):
                    with self.assertRaisesRegex(
                        ValueError, "top-level moe_intermediate_size"
                    ):
                        self.server_args_for(
                            config(),
                            enable_lora=True,
                            max_lora_rank=16,
                            lora_target_modules=[alias],
                        )
        # Normalization must not turn attention-only or disabled LoRA into routed LoRA.
        self.server_args_for(
            puzzle_config(block_configs()),
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["qkv_proj", "o_proj"],
        )
        self.server_args_for(
            puzzle_config(block_configs()),
            enable_lora=False,
            max_lora_rank=16,
            lora_target_modules=["gate_proj"],
        )
        # The alias still reaches the real routed check on a uniform-width layout.
        self.server_args_for(
            puzzle_config(homogeneous_block_configs(1280), moe_intermediate_size=1280),
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["gate_proj"],
        )

    def test_a_puzzle_config_under_another_arch_name_is_gated(self):
        """An overridden architectures list still builds the per-block top-k."""
        config = puzzle_config(block_configs())
        config.architectures = ["NemotronHForCausalLM"]
        with self.assertRaisesRegex(ValueError, "one top-k width"):
            self.server_args_for(config, enable_return_routed_experts=True)

    def test_return_routed_experts_startup_rejects_a_per_layer_top_k(self):
        """The capturer allocates one top-k width for every layer."""
        with self.assertRaisesRegex(ValueError, "one top-k width"):
            self.server_args_for(
                puzzle_config(block_configs()), enable_return_routed_experts=True
            )
        # A layout whose blocks select the top-level width still launches.
        self.server_args_for(
            puzzle_config(
                homogeneous_block_configs(num_experts_per_tok=8),
                num_experts_per_tok=8,
            ),
            enable_return_routed_experts=True,
        )

    def test_per_token_recorder_startup_rejects_more_than_eight_columns(self):
        """The detail gatherer has eight top-k columns; the layout selects up to 18."""
        with self.assertRaisesRegex(ValueError, "8 top-k columns"):
            self.server_args_for(
                puzzle_config(block_configs()),
                expert_distribution_recorder_mode="per_token",
            )
        # Four experts fit in the eight columns.
        self.server_args_for(
            puzzle_config(
                homogeneous_block_configs(num_experts_per_tok=4),
                num_experts_per_tok=4,
            ),
            expert_distribution_recorder_mode="per_token",
        )

    def test_the_published_bolt_wrapper_loads_the_puzzle_language_config(self):
        """The nested object the new gates read is the actual Puzzle class."""
        model_config = self.model_config_from_config_json(self.bolt_wrapper_config())
        outer = model_config.hf_config
        text = model_config.hf_text_config
        self.assertEqual(outer.architectures[0], "NemotronH_Omni_Reasoning_V3")
        self.assertIsInstance(text, NemotronHPuzzleConfig)
        self.assertIs(text, outer.llm_config)
        self.assertEqual(text.max_n_routed_experts, 496)
        widths = {
            text.get_nemotron_h_config_for_layer(layer_idx).moe_intermediate_size
            for layer_idx, block in enumerate(text.block_configs)
            if block["block_type"] == "moe"
        }
        top_ks = {
            text.get_nemotron_h_config_for_layer(layer_idx).num_experts_per_tok
            for layer_idx, block in enumerate(text.block_configs)
            if block["block_type"] == "moe"
        }
        self.assertEqual(widths, {1536, 2048, 2304, 2560})
        self.assertEqual(top_ks, {9})

    def test_the_omni_wrapper_rejects_heterogeneous_eplb(self):
        """The rebalance scratch is sized from one inner layer; the wrapper shares it."""
        with self.assertRaisesRegex(
            ValueError, r"same routed expert count.*\[240, 304, 368, 432, 496\]"
        ):
            self.server_args_for(
                self.bolt_wrapper_config(),
                enable_eplb=True,
                tp_size=2,
                ep_size=2,
            )
        with self.assertRaisesRegex(
            ValueError, r"one expert weight shape.*\(1024, 1280\)"
        ):
            self.server_args_for(
                self.labs3_wrapper_config(),
                enable_eplb=True,
                tp_size=2,
                ep_size=2,
            )
        # A wrapper whose inner layout shares width and count still launches.
        self.server_args_for(
            self.homogeneous_wrapper_config(),
            enable_eplb=True,
            tp_size=2,
            ep_size=2,
        )

    def test_the_omni_wrapper_rejects_routed_lora(self):
        """The routed pool reads the inner top-level width for every layer."""
        with self.assertRaisesRegex(
            ValueError,
            r"top-level moe_intermediate_size \(7688\).*\[1536, 2048, 2304, 2560\]",
        ):
            self.server_args_for(
                self.bolt_wrapper_config(),
                enable_lora=True,
                max_lora_rank=16,
                lora_target_modules=["down_proj"],
            )
        with self.assertRaisesRegex(
            ValueError,
            r"top-level moe_intermediate_size \(7688\).*\[1280, 1536, 1792, 2048, 2688\]",
        ):
            self.server_args_for(
                self.labs3_wrapper_config(),
                enable_lora=True,
                max_lora_rank=16,
                lora_target_modules=["down_proj"],
            )
        # A wrapper whose inner blocks share the top-level width still launches.
        self.server_args_for(
            self.homogeneous_wrapper_config(),
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["down_proj"],
        )

    def test_the_omni_wrapper_rejects_a_per_layer_top_k(self):
        """The capturer allocates one top-k width for the inner layers too."""
        with self.assertRaisesRegex(ValueError, r"select \[9\] experts"):
            self.server_args_for(
                self.bolt_wrapper_config(), enable_return_routed_experts=True
            )
        with self.assertRaisesRegex(
            ValueError, r"select \[4, 8, 10, 12, 14, 16, 18\] experts"
        ):
            self.server_args_for(
                self.labs3_wrapper_config(), enable_return_routed_experts=True
            )
        # A wrapper whose inner blocks select the top-level width still launches.
        self.server_args_for(
            self.homogeneous_wrapper_config(num_experts_per_tok=8),
            enable_return_routed_experts=True,
        )

    def test_the_omni_wrapper_per_token_recorder_limit(self):
        """The detail gatherer's eight columns apply to the inner layers too."""
        with self.assertRaisesRegex(ValueError, "up to 9 experts"):
            self.server_args_for(
                self.bolt_wrapper_config(),
                expert_distribution_recorder_mode="per_token",
            )
        with self.assertRaisesRegex(ValueError, "up to 18 experts"):
            self.server_args_for(
                self.labs3_wrapper_config(),
                expert_distribution_recorder_mode="per_token",
            )
        # A wrapper whose inner blocks select at most 8 fits the columns.
        self.server_args_for(
            self.homogeneous_wrapper_config(num_experts_per_tok=4),
            expert_distribution_recorder_mode="per_token",
        )

    def test_a_plain_language_config_is_not_gated(self):
        """A non-Puzzle config has no block layout; the gates must skip it."""
        config = NemotronHConfig(
            architectures=["NemotronHForCausalLM"],
            layers_block_type=LAYER_TYPES,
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
            n_routed_experts=128,
            num_experts_per_tok=2,
            moe_intermediate_size=1280,
            moe_shared_expert_intermediate_size=5376,
            moe_latent_size=1024,
            n_shared_experts=1,
            routed_scaling_factor=5.0,
            mlp_hidden_act="relu2",
            max_position_embeddings=262144,
            dtype="bfloat16",
        )
        self.server_args_for(
            config,
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["qkv_proj", "o_proj"],
        )
        self.server_args_for(
            config,
            enable_return_routed_experts=True,
        )
        self.server_args_for(
            config,
            expert_distribution_recorder_mode="per_token",
        )

        # The omni wrapper branch must not read block_configs from a plain inner.
        wrapper = self.plain_omni_wrapper_config()
        model_config = self.model_config_from_config_json(wrapper)
        self.assertEqual(
            model_config.hf_config.architectures[0], "NemotronH_Omni_Reasoning_V3"
        )
        self.assertIsInstance(model_config.hf_text_config, NemotronHConfig)
        self.assertNotIsInstance(model_config.hf_text_config, NemotronHPuzzleConfig)
        self.assertFalse(hasattr(model_config.hf_text_config, "block_configs"))
        self.server_args_for(wrapper)
        self.server_args_for(
            wrapper,
            enable_lora=True,
            max_lora_rank=16,
            lora_target_modules=["qkv_proj", "o_proj"],
        )
        self.server_args_for(wrapper, enable_return_routed_experts=True)
        self.server_args_for(wrapper, expert_distribution_recorder_mode="per_token")

    def per_block_model_config(self, per_block_count):
        """A real ModelConfig for a checkpoint that declares the count per block only."""
        config = puzzle_config(
            block_configs(per_block_experts=[per_block_count] * len(MOE_BLOCKS)),
            n_routed_experts=None,
        )
        checkpoint = TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        config.save_pretrained(checkpoint.name)
        return ModelConfig(model_path=checkpoint.name)

    def test_a_block_only_count_reaches_the_lora_and_elastic_ep_readers(self):
        """A per-block-only count leaves those readers at what main gives them: 8."""
        from sglang.srt.elastic_ep import expert_backup_client, expert_backup_manager
        from sglang.srt.lora.mem_pool import LoRAMemoryPool

        for per_block_count in (8, 512):
            model_config = self.per_block_model_config(per_block_count)
            with self.subTest(reader="LoRAMemoryPool", per_block=per_block_count):
                self.assertEqual(
                    LoRAMemoryPool.get_num_routed_experts(
                        SimpleNamespace(config=model_config.hf_config)
                    ),
                    8,
                )

            zmq = _FakeZmq()
            # The default mamba radix cache strategy needs a GPU platform, so the
            # CPU launch resolves with the cache off.
            server_args = ServerArgs(
                model_path=model_config.model_path,
                device="cpu",
                disable_radix_cache=True,
                disable_overlap_schedule=True,
            )
            publish(server_args, role="test")
            with self.subTest(reader="ExpertBackupManager", per_block=per_block_count):
                with (
                    mock.patch.dict(os.environ, {"SGLANG_HOST_IP": "127.0.0.1"}),
                    mock.patch.object(expert_backup_manager, "zmq", zmq),
                    mock.patch.object(
                        expert_backup_manager,
                        "signal",
                        SimpleNamespace(pause=lambda: None),
                    ),
                    mock.patch.object(
                        expert_backup_manager.ExpertBackupManager,
                        "backup_weights_from_disk",
                        stub_backup_weights,
                    ),
                    mock.patch.object(
                        expert_backup_manager.ExpertBackupManager,
                        "start_transfer_server",
                        lambda manager: None,
                    ),
                ):
                    manager = expert_backup_manager.ExpertBackupManager(
                        server_args, None
                    )
                self.assertEqual(manager.expert_num, 8)
                self.assertEqual((manager.idmn, manager.idmx), (0, 8))

            with self.subTest(reader="ExpertBackupClient", per_block=per_block_count):
                get_parallel().override_permanently(
                    world_group=SimpleNamespace(cpu_group=None)
                )
                with (
                    mock.patch.object(expert_backup_client, "zmq", _FakeZmq()),
                    mock.patch.object(
                        expert_backup_client, "get_local_ip_auto", lambda: "127.0.0.1"
                    ),
                    mock.patch.object(
                        expert_backup_client.torch.distributed,
                        "all_gather_object",
                        gather_local_ip,
                    ),
                    mock.patch.object(
                        expert_backup_client,
                        "get_global_expert_location_metadata",
                        lambda: SimpleNamespace(),
                    ),
                    mock.patch.object(
                        expert_backup_client.ExpertBackupClient,
                        "start_transfer_client",
                        stub_transfer_client,
                    ),
                ):
                    client = expert_backup_client.ExpertBackupClient(
                        model_config=model_config, get_model=lambda: None
                    )
                    # use_backup is set before the transfer engine is installed.
                    client._receive_thread.join(timeout=6)
                    self.assertFalse(client._receive_thread.is_alive())
                    self.assertTrue(client.use_backup)
                    client.update_weights()
                    # update_weights adds to this attribute, so None would raise.
                    self.assertEqual(client.model_config.hf_config.n_routed_experts, 8)
                self.assertEqual(len(client.transfer_engine.calls), 1)

    def test_a_json_override_after_construction_reaches_every_reader(self):
        """--json-model-override-args sets the attribute after construction."""
        for name, declared, override in (
            ("undeclared -> 512", None, 512),
            ("undeclared -> 8", None, 8),
            ("top-level 512 -> 64", NUM_ROUTED_EXPERTS, 64),
        ):
            config = puzzle_config(block_configs(), n_routed_experts=declared)
            with TemporaryDirectory() as checkpoint:
                config.save_pretrained(checkpoint)
                model_config = ModelConfig(
                    model_path=checkpoint,
                    model_override_args=json.dumps({"n_routed_experts": override}),
                )
            with self.subTest(case=name):
                self.assertEqual(model_config.hf_config.n_routed_experts, override)
                self.assertEqual(
                    model_config.hf_text_config.max_n_routed_experts, override
                )
                self.assertEqual(
                    model_config.hf_text_config.get_nemotron_h_config_for_layer(
                        1
                    ).n_routed_experts,
                    override,
                )
                self.assertEqual(
                    compute_initial_expert_location_metadata(
                        model_config, moe_ep_rank=0
                    ).num_logical_experts,
                    override,
                )

    def test_the_bolt_wrapper_launches_from_its_raw_llm_config(self):
        """The published Bolt checkpoint keeps the Puzzle config under llm_config."""
        model_config = self.model_config_from_config_json(self.bolt_wrapper_config())
        metadata = compute_initial_expert_location_metadata(model_config, moe_ep_rank=0)
        self.assertEqual(metadata.num_logical_experts, 496)
        self.assertEqual(metadata.num_layers, len(LAYER_TYPES))
        self.assertEqual(self.counts(model_config), (8, 496, 240))
        wrapper = model_config.hf_config
        for name, serialized in (
            ("to_dict", wrapper.to_dict()),
            ("to_diff_dict", wrapper.to_diff_dict()),
            ("to_json_string(use_diff=False)", wrapper.to_json_string(use_diff=False)),
            ("to_json_string(use_diff=True)", wrapper.to_json_string(use_diff=True)),
        ):
            with self.subTest(exit=name):
                self.assert_count_left_out(serialized, nested=True)

    def test_the_published_bolt_config_survives_a_save_and_reload(self):
        """ModelConfig load, save, ModelConfig load: the wrapper keeps its counts."""
        loaded = self.model_config_from_config_json(self.bolt_wrapper_config())
        self.assertEqual(self.counts(loaded), (8, 496, 240))
        checkpoint = TemporaryDirectory()
        self.addCleanup(checkpoint.cleanup)
        loaded.hf_config.save_pretrained(checkpoint.name)
        self.assert_count_left_out(self.config_json_at(checkpoint.name), nested=True)
        self.assertEqual(
            self.counts(ModelConfig(model_path=checkpoint.name)), (8, 496, 240)
        )

    def test_a_declared_count_and_an_override_survive_the_round_trip(self):
        """The same round trip with a declared count, and with a JSON override."""
        for name, override, expected in (
            ("declared", None, NUM_ROUTED_EXPERTS),
            ("override 64", 64, 64),
        ):
            config = puzzle_config(block_configs())
            with TemporaryDirectory() as first, TemporaryDirectory() as second:
                config.save_pretrained(first)
                loaded = ModelConfig(
                    model_path=first,
                    model_override_args=json.dumps(
                        {} if override is None else {"n_routed_experts": override}
                    ),
                )
                loaded.hf_config.save_pretrained(second)
                with self.subTest(case=name):
                    self.assertEqual(
                        self.config_json_at(second)["n_routed_experts"], expected
                    )
                    self.assertEqual(
                        self.counts(ModelConfig(model_path=second)),
                        (expected, expected, expected),
                    )

    def test_a_checkpoint_that_declares_no_count_fails_loudly(self):
        """A config with no count at either level must not fall back to 8."""
        no_count = puzzle_config(block_configs(), n_routed_experts=None)
        message = "MoE block 1 of block_configs sets no n_routed_experts"
        with self.subTest(case="max"):
            with self.assertRaisesRegex(ValueError, message):
                no_count.max_n_routed_experts
        with self.subTest(case="per-layer"):
            with self.assertRaisesRegex(ValueError, message):
                no_count.get_nemotron_h_config_for_layer(1)
        with self.subTest(case="dict exits"):
            for name, serialized in (
                ("to_dict", no_count.to_dict()),
                ("to_diff_dict", no_count.to_diff_dict()),
            ):
                with self.subTest(exit=name):
                    self.assert_count_left_out(serialized)
            explicit_null = NemotronHPuzzleConfig.from_dict(
                {**no_count.to_dict(), "n_routed_experts": None}
            )
            self.assert_count_left_out(explicit_null.to_dict())
        with self.subTest(case="after save and reload"):
            self.assert_count_left_out(self.saved_config_json(no_count))
            reloaded = self.reloaded(no_count)
            with self.assertRaisesRegex(ValueError, message):
                reloaded.max_n_routed_experts
            with self.assertRaisesRegex(ValueError, message):
                reloaded.get_nemotron_h_config_for_layer(1)
        with self.subTest(case="pickle"):
            with self.assertRaisesRegex(ValueError, message):
                pickle.loads(pickle.dumps(no_count)).max_n_routed_experts
        with self.subTest(case="config.json without the key"):
            config_dict = puzzle_config(block_configs()).to_dict()
            config_dict.pop("n_routed_experts", None)
            with self.assertRaisesRegex(ValueError, message):
                self.metadata_from_config_json(config_dict)

    def test_the_error_names_the_first_block_without_a_count(self):
        """A null block counts as unset, and the message names that block."""
        message = "MoE block 10 of block_configs sets no n_routed_experts"
        for missing in ("key", "null"):
            blocks = block_configs(per_block_experts=[512] * len(MOE_BLOCKS))
            if missing == "key":
                del blocks[10]["n_routed_experts"]
            else:
                blocks[10]["n_routed_experts"] = None
            config = puzzle_config(blocks, n_routed_experts=None)
            with self.subTest(case=missing):
                with self.assertRaisesRegex(ValueError, message):
                    config.max_n_routed_experts
                with self.assertRaisesRegex(ValueError, message):
                    config.get_nemotron_h_config_for_layer(10)

    def test_the_mtp_error_names_the_mtp_block_list(self):
        """A draft block index is not a model layer index."""
        config = puzzle_config(
            block_configs(per_block_experts=[512] * len(MOE_BLOCKS)),
            n_routed_experts=None,
        )
        with self.assertRaisesRegex(
            ValueError, "MoE block 1 of mtp_block_configs sets no n_routed_experts"
        ):
            config.get_mtp_config().max_n_routed_experts

    def test_the_eplb_check_uses_the_same_resolver(self):
        """--enable-eplb validates through the same helper as the launch."""
        from sglang.srt.arg_groups.model_overrides.nemotron_h import (
            _validate_expert_remap,
        )

        cfg = SimpleNamespace(
            moe_runner_backend="auto", enable_eplb=True, moe_a2a_backend="none"
        )
        with self.assertRaisesRegex(
            ValueError, "MoE block 1 of block_configs sets no n_routed_experts"
        ):
            _validate_expert_remap(
                cfg,
                puzzle_config(block_configs(), n_routed_experts=None),
                "NemotronHPuzzleForCausalLM",
            )

    def test_the_top_level_count_reaches_every_layer_and_survives_a_reload(self):
        """The published Labs-3 layout declares the count once, at the top level."""
        config = puzzle_config(block_configs())
        self.assertEqual(
            self.saved_config_json(config)["n_routed_experts"], NUM_ROUTED_EXPERTS
        )
        reloaded = self.reloaded(config)
        for layer_idx in range(len(LAYER_TYPES)):
            with self.subTest(layer=layer_idx):
                self.assertEqual(
                    reloaded.get_nemotron_h_config_for_layer(
                        layer_idx
                    ).n_routed_experts,
                    NUM_ROUTED_EXPERTS,
                )

    def test_a_per_block_only_checkpoint_resolves_every_layer(self):
        """The published Bolt wrapper sets the count only inside the blocks."""
        config = puzzle_config(
            block_configs(per_block_experts=BOLT_PER_BLOCK), n_routed_experts=None
        )
        self.assertEqual(config.max_n_routed_experts, 496)
        for name, serialized in (
            ("to_json_string(use_diff=False)", config.to_json_string(use_diff=False)),
            ("to_json_string(use_diff=True)", config.to_json_string(use_diff=True)),
        ):
            with self.subTest(exit=name):
                self.assert_count_left_out(serialized)
        reloaded = self.reloaded(config)
        self.assertEqual(reloaded.max_n_routed_experts, 496)
        for layer_idx in range(len(LAYER_TYPES)):
            moe_idx = moe_block_index(layer_idx)
            if moe_idx is None:
                continue
            with self.subTest(layer=layer_idx):
                self.assertEqual(
                    reloaded.get_nemotron_h_config_for_layer(
                        layer_idx
                    ).n_routed_experts,
                    BOLT_PER_BLOCK[moe_idx],
                )
        self.assertEqual(self.initial_metadata(config).num_logical_experts, 496)

    def test_a_declared_top_level_8_survives_a_reload(self):
        """8 is also the class default, so a declared 8 must not be dropped."""
        config = puzzle_config(block_configs(), n_routed_experts=8)
        saved = self.saved_config_json(config)
        self.assertEqual(saved["n_routed_experts"], 8)
        self.assertNotIn("_declared_n_routed_experts", saved)
        for name, clone in CLONES.items():
            with self.subTest(clone=name):
                self.assertEqual(clone(config).max_n_routed_experts, 8)
                self.assertEqual(
                    clone(config).get_nemotron_h_config_for_layer(1).n_routed_experts, 8
                )

    def test_a_null_block_count_falls_back_to_the_top_level(self):
        """JSON null means unset, so the top-level count applies."""
        blocks = block_configs()
        blocks[10]["n_routed_experts"] = None
        config = puzzle_config(blocks)
        self.assertEqual(config.max_n_routed_experts, NUM_ROUTED_EXPERTS)
        reloaded = self.reloaded(config)
        self.assertEqual(reloaded.max_n_routed_experts, NUM_ROUTED_EXPERTS)
        self.assertEqual(
            reloaded.get_nemotron_h_config_for_layer(10).n_routed_experts,
            NUM_ROUTED_EXPERTS,
        )

    def test_copies_resolve_the_count_the_same_way(self):
        """Every clone keeps the top-level and the per-block resolution."""
        cases = {
            "top-level": (puzzle_config(block_configs()), NUM_ROUTED_EXPERTS),
            "per-block": (
                puzzle_config(
                    block_configs(per_block_experts=BOLT_PER_BLOCK),
                    n_routed_experts=None,
                ),
                496,
            ),
        }
        for name, (config, expected) in cases.items():
            for op, clone in CLONES.items():
                with self.subTest(case=name, op=op):
                    self.assertEqual(clone(config).max_n_routed_experts, expected)
                    self.assertEqual(
                        clone(config)
                        .get_nemotron_h_config_for_layer(48)
                        .n_routed_experts,
                        expected,
                    )
        no_count = puzzle_config(block_configs(), n_routed_experts=None)
        for op, clone in CLONES.items():
            with self.subTest(case="no count", op=op):
                with self.assertRaisesRegex(
                    ValueError, "MoE block 1 of block_configs sets no n_routed_experts"
                ):
                    clone(no_count).max_n_routed_experts

    def test_the_bolt_wrapper_nests_the_same_resolution(self):
        """The published Bolt checkpoint keeps this config under llm_config."""
        from sglang.srt.configs.nano_nemotron_vl import (
            NemotronH_Omni_Reasoning_V3_Config,
        )

        def wrapper(config):
            return NemotronH_Omni_Reasoning_V3_Config(
                architectures=["NemotronH_Omni_Reasoning_V3"],
                vision_config={"image_size": 512, "patch_size": 16},
                llm_config=config.to_dict(),
            )

        per_block = puzzle_config(
            block_configs(per_block_experts=BOLT_PER_BLOCK), n_routed_experts=None
        )
        self.assertEqual(wrapper(per_block).get_text_config().max_n_routed_experts, 496)
        with TemporaryDirectory() as checkpoint:
            wrapper(per_block).save_pretrained(checkpoint)
            reloaded = NemotronH_Omni_Reasoning_V3_Config.from_pretrained(checkpoint)
        nested = reloaded.get_text_config()
        self.assertEqual(nested.max_n_routed_experts, 496)
        self.assertEqual(
            nested.get_nemotron_h_config_for_layer(48).n_routed_experts, 496
        )

        no_count = puzzle_config(block_configs(), n_routed_experts=None)
        with TemporaryDirectory() as checkpoint:
            wrapper(no_count).save_pretrained(checkpoint)
            reloaded = NemotronH_Omni_Reasoning_V3_Config.from_pretrained(checkpoint)
        with self.assertRaisesRegex(
            ValueError, "MoE block 1 of block_configs sets no n_routed_experts"
        ):
            reloaded.get_text_config().max_n_routed_experts

    def test_the_mtp_block_reads_its_own_fields_and_the_top_level_count(self):
        """The draft config is a copy whose block list is the MTP one."""
        mtp_config = puzzle_config(block_configs()).get_mtp_config()
        moe_layer = mtp_config.get_nemotron_h_config_for_layer(1)
        self.assertEqual(moe_layer.num_experts_per_tok, 22)
        self.assertEqual(moe_layer.moe_intermediate_size, 2688)
        self.assertEqual(mtp_config.max_n_routed_experts, NUM_ROUTED_EXPERTS)


if __name__ == "__main__":
    unittest.main()
