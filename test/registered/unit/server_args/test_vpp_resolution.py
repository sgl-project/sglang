"""Resolution writes are recorded, not just applied.

The projection that replaces field materialization reads the declaration stash,
so a resolution write that bypasses the stash is invisible to it. These tests
compare the raw input, resolved record, declaration result, and published bags
across representative configurations. A field that moves without a declaration
or is projected into the wrong namespace therefore fails on observed state.
"""

import argparse
import json
import os
import pathlib
import tempfile
import unittest
import unittest.mock
from types import SimpleNamespace

import msgspec
import msgspec.structs

import sglang
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_SRT = pathlib.Path(sglang.__file__).resolve().parent / "srt"

# Every field of the record: resolution has no bare-assignment writer left, so
# the scan states that as a whole rather than a converted-so-far list.
_RESOLVED_FIELDS = frozenset(field.name for field in msgspec.structs.fields(ServerArgs))

# Shapes the agreement check runs on. Each needs a real config.json:
# `model_path="dummy"` takes the pipeline's early return.
_MINI_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
}


def _stash_overlay(server_args):
    overlay = {}
    for _source, declared in getattr(server_args, "_resolved_overrides", None) or ():
        overlay.update(declared)
    return overlay


class TestVPPResolution(CustomTestCase):
    """CLI, published topology and model loading must agree on logical ownership."""

    def setUp(self):
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)

    @staticmethod
    def model_config(**changes):
        config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v4"
            ),
            num_hidden_layers=12,
            is_generation=True,
            is_multimodal=False,
        )
        config.__dict__.update(changes)
        return config

    def test_complete_pipeline_keeps_vpp_eager_after_model_defaults(self):
        """Later model/backend defaults must not undo the explicit-stage contract."""
        from sglang.srt.arg_groups.model_override_base import (
            model_config_of,
            resolving_view,
        )
        from sglang.srt.configs.vpp import resolve_vpp_layout

        config = {
            **_MINI_CONFIG,
            "architectures": ["DeepseekV4ForCausalLM"],
            "model_type": "deepseek_v4",
            "num_hidden_layers": 12,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_nope_head_dim": 448,
            "qk_rope_head_dim": 64,
            "v_head_dim": 512,
            "kv_lora_rank": 512,
            "q_lora_rank": 16,
            "sliding_window": 128,
            "index_head_dim": 128,
            "rope_scaling": {},
            "compress_ratios": [4, 128] * 6,
            "kv_source_layer_ids": list(range(12)),
        }
        with tempfile.TemporaryDirectory(prefix="vpp_resolution_") as path:
            with open(os.path.join(path, "config.json"), "w") as handle:
                json.dump(config, handle)
            for role in ("prefill",):
                with self.subTest(role=role):
                    args = ServerArgs(
                        model_path=path,
                        device="cuda",
                        pp_size=2,
                        pp_virtual_stages=2,
                        random_seed=42,
                        disaggregation_mode=role,
                    )
                    args.resolve_once()
                    cfg = resolving_view(args)
                    layout = resolve_vpp_layout(model_config_of(args), cfg)
                    self.assertEqual(layout.logical_size, 4)
                    self.assertEqual(cfg.attention_backend, "dsv4")
                    self.assertEqual(
                        (
                            cfg.cuda_graph_config.prefill.backend,
                            cfg.cuda_graph_config.decode.backend,
                        ),
                        ("disabled", "disabled"),
                    )
                    self.assertTrue(cfg.disable_overlap_schedule)
                    self.assertFalse(cfg.enable_attn_tp_input_scattered)

    def test_cli_declarations_survive_publication_and_pickling(self):
        from sglang.srt.arg_groups.arg_utils import add_cli_args_from_dataclass
        from sglang.srt.arg_groups.cuda_graph_hook import handle_cuda_graph_config
        from sglang.srt.arg_groups.fields.parallel import Parallel
        from sglang.srt.arg_groups.vpp_hook import handle_vpp
        from sglang.srt.configs.vpp import resolve_vpp_layout
        from sglang.srt.runtime_context import (
            get_exec,
            get_parallel,
            get_schedule,
            publish,
            reset_context,
        )

        parser = argparse.ArgumentParser()
        add_cli_args_from_dataclass(parser, Parallel)
        self.assertEqual(parser.parse_args([]).pp_vpp_max_inflight, 8)
        parsed = parser.parse_args(
            "--pp-size 2 --pp-virtual-stages 2 --pp-vpp-max-inflight 4 "
            "--pp-vpp-layer-partition 1 2 3 6".split()
        )
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            random_seed=42,
            pp_size=parsed.pp_size,
            pp_virtual_stages=parsed.pp_virtual_stages,
            pp_vpp_layer_partition=parsed.pp_vpp_layer_partition,
            pp_vpp_max_inflight=parsed.pp_vpp_max_inflight,
            disaggregation_mode="prefill",
        )
        model_config = self.model_config()
        with unittest.mock.patch(
            "sglang.srt.arg_groups.vpp_hook.model_config_of", return_value=model_config
        ):
            handle_vpp(args)
        handle_cuda_graph_config(args)
        args._resolution_finished = True
        import pickle

        child = pickle.loads(pickle.dumps(args))
        self.addCleanup(reset_context)
        publish(child, role="scheduler")
        self.assertEqual(get_parallel().pp_vpp_max_inflight, 4)
        layout = resolve_vpp_layout(model_config, get_parallel())
        self.assertEqual(layout.layer_ids_for_rank(0), (0, 3, 4, 5))
        self.assertEqual(layout.layer_ids_for_rank(1), (1, 2, 6, 7, 8, 9, 10, 11))
        self.assertEqual(
            [
                getattr(get_exec().graph.cuda_graph_config, p).backend
                for p in ("prefill", "decode")
            ],
            ["disabled", "disabled"],
        )
        self.assertTrue(get_schedule().disable_overlap_schedule)
        self.assertFalse(args.disable_cuda_graph)  # The startup seed stays raw.
        self.assertFalse(args.disable_overlap_schedule)

    def test_pd_prefill_keeps_eager_resolution(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.vpp_hook import handle_vpp

        for role in ("prefill",):
            for backend in ("mooncake", "nixl"):
                with self.subTest(role=role, backend=backend):
                    args = ServerArgs(
                        model_path="dummy",
                        device="cuda",
                        pp_size=2,
                        pp_virtual_stages=2,
                        disaggregation_mode=role,
                        disaggregation_transfer_backend=backend,
                    )
                    with unittest.mock.patch(
                        "sglang.srt.arg_groups.vpp_hook.model_config_of",
                        return_value=self.model_config(),
                    ):
                        handle_vpp(args)
                    cfg = resolving_view(args)
                    self.assertTrue(cfg.disable_cuda_graph)
                    self.assertTrue(cfg.disable_overlap_schedule)
                    self.assertEqual(cfg.disaggregation_mode, role)

    def test_unsupported_modes_fail_before_model_configuration(self):
        from sglang.srt.arg_groups.vpp_hook import handle_vpp, validate_vpp_options

        for changes, error in (
            ({"pp_virtual_stages": 0}, "positive integer"),
            ({"pp_vpp_max_inflight": 0}, "--pp-vpp-max-inflight"),
            ({"pp_vpp_max_inflight": 1}, "--pp-vpp-max-inflight"),
            ({"pp_vpp_max_inflight": -1}, "--pp-vpp-max-inflight"),
            ({"pp_size": 1}, "--pp-size"),
            ({"pp_size": 3}, "--pp-size 2"),
            ({"pp_virtual_stages": 3}, "--pp-virtual-stages 2"),
            ({"pp_async_batch_depth": -1}, "async batch"),
            ({"disaggregation_mode": "decode"}, "--disaggregation-mode prefill"),
            ({"disaggregation_mode": "null"}, "--disaggregation-mode prefill"),
            ({"attn_cp_size": 2}, "context parallelism"),
            ({"enable_attn_tp_input_scattered": True}, "input scattering"),
            ({"enable_two_batch_overlap": True}, "two-batch overlap"),
            (
                {"enable_pd_role_switch": True},
                "runtime role switch",
            ),
            (
                {"disaggregation_mode": "prefill", "optimistic_prefill_attempts": 1},
                "without optimistic prefill",
            ),
            (
                {
                    "disaggregation_decode_allocation_policy": "prefill_complete",
                },
                "early allocation",
            ),
            (
                {
                    "disaggregation_transfer_backend": "mori",
                },
                "Mooncake or NIXL",
            ),
            (
                {
                    "disaggregation_decode_enable_offload_kvcache": True,
                },
                "KV offload",
            ),
            ({"lora_paths": ["adapter"]}, "LoRA"),
            ({"speculative_algorithm": "DSPARK"}, "speculative decoding"),
            ({"device": "cpu"}, "CUDA"),
            ({"pp_vpp_layer_partition": [2, 4]}, "one positive layer count"),
        ):
            with self.subTest(changes=changes):
                args = ServerArgs(
                    model_path="dummy",
                    **{
                        "device": "cuda",
                        "pp_size": 2,
                        "pp_virtual_stages": 2,
                        "disaggregation_mode": "prefill",
                        **changes,
                    },
                )
                with (
                    unittest.mock.patch(
                        "sglang.srt.arg_groups.vpp_hook.model_config_of",
                        side_effect=AssertionError(
                            "model config read before validation"
                        ),
                    ),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    handle_vpp(args)
        with (
            unittest.mock.patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": "6,6"}),
            self.assertRaisesRegex(ValueError, "unset SGLANG_PP_LAYER_PARTITION"),
        ):
            validate_vpp_options(
                ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    pp_size=2,
                    pp_virtual_stages=2,
                    disaggregation_mode="prefill",
                )
            )

    def test_model_depth_and_explicit_graphs_cannot_override_vpp_contract(self):
        from sglang.srt.arg_groups.vpp_hook import handle_vpp
        from sglang.srt.configs.vpp import resolve_vpp_layout

        for fields in (
            {"cuda_graph_backend_decode": "full"},
            {"cuda_graph_config": {"prefill": {"backend": "breakable"}}},
            {"pp_vpp_layer_partition": [1, 1, 1, 1]},
        ):
            with (
                self.subTest(fields=fields),
                unittest.mock.patch(
                    "sglang.srt.arg_groups.vpp_hook.model_config_of",
                    return_value=self.model_config(),
                ),
                self.assertRaises(ValueError),
            ):
                handle_vpp(
                    ServerArgs(
                        model_path="dummy",
                        device="cuda",
                        pp_size=2,
                        pp_virtual_stages=2,
                        disaggregation_mode="prefill",
                        **fields,
                    )
                )
        topology = SimpleNamespace(
            pp_size=2, pp_virtual_stages=2, pp_vpp_layer_partition=None
        )
        with self.assertRaisesRegex(ValueError, "stage count"):
            resolve_vpp_layout(self.model_config(num_hidden_layers=3), topology)
        with self.assertRaisesRegex(ValueError, "draft"):
            resolve_vpp_layout(self.model_config(), topology, is_draft_worker=True)
        with self.assertRaisesRegex(ValueError, "language-model-only"):
            resolve_vpp_layout(
                self.model_config(
                    hf_config=SimpleNamespace(
                        architectures=["DeepseekV4ForCausalLM"],
                        model_type="deepseek_v41",
                    )
                ),
                topology,
            )

    def test_v41_nested_config_resolves_text_only_vpp(self):
        from sglang.srt.configs.deepseek_v41 import DeepseekV41Config
        from sglang.srt.configs.vpp import resolve_vpp_layout

        config = DeepseekV41Config(
            architectures=["DeepseekV41ForCausalLM"],
            text_config={
                "num_hidden_layers": 40,
                "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
                "kv_source_layer_ids": [2, 8, 14, 20],
            },
            vision_config={"num_hidden_layers": 32},
        )
        model = self.model_config(
            hf_config=config, num_hidden_layers=40, is_lm_only=True
        )
        layout = resolve_vpp_layout(
            model,
            SimpleNamespace(
                pp_size=2, pp_virtual_stages=2, pp_vpp_layer_partition=None
            ),
        )
        self.assertEqual(config.architectures, ["DeepseekV4ForCausalLM"])
        self.assertEqual(config.vision_n_layers, 32)
        self.assertEqual(layout.partition, (10, 10, 10, 10))

    def test_v41_full_resolution_allows_vpp_and_keeps_ordinary_pp_guard(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view

        config = {
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "text_config": {
                **_MINI_CONFIG,
                "num_hidden_layers": 40,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_nope_head_dim": 448,
                "qk_rope_head_dim": 64,
                "v_head_dim": 512,
                "kv_lora_rank": 512,
                "q_lora_rank": 16,
                "sliding_window": 128,
                "index_head_dim": 128,
                "rope_scaling": {},
                "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
                "kv_source_layer_ids": [2, 8, 14, 20],
            },
            "vision_config": {"num_hidden_layers": 32},
        }
        with tempfile.TemporaryDirectory(prefix="v41_vpp_resolution_") as path:
            with open(os.path.join(path, "config.json"), "w") as handle:
                json.dump(config, handle)
            for role in ("prefill",):
                with self.subTest(role=role):
                    args = ServerArgs(
                        model_path=path,
                        device="cuda",
                        pp_size=2,
                        pp_virtual_stages=2,
                        language_model_only=True,
                        enable_decoder_swa_bounded_replay=True,
                        random_seed=42,
                        disaggregation_mode=role,
                    )
                    args.resolve_once()
                    cfg = resolving_view(args)
                    self.assertEqual(cfg.cuda_graph_config.decode.backend, "disabled")
                    self.assertEqual(cfg.cuda_graph_config.prefill.backend, "disabled")
                    self.assertTrue(cfg.enable_decoder_swa_bounded_replay)
            for role in ("null", "prefill", "decode"):
                with (
                    self.subTest(ordinary_pp_role=role),
                    self.assertRaisesRegex(ValueError, "PP prefill does not support"),
                ):
                    ServerArgs(
                        model_path=path,
                        device="cuda",
                        pp_size=2,
                        language_model_only=True,
                        disaggregation_mode=role,
                    ).resolve_once()

    def test_default_pp_does_not_resolve_a_vpp_model(self):
        from sglang.srt.arg_groups.vpp_hook import handle_vpp
        from sglang.srt.configs.vpp import resolve_vpp_layout

        args = ServerArgs(model_path="dummy", device="cpu", pp_size=2)
        handle_vpp(args)
        self.assertIsNone(resolve_vpp_layout(object(), args))
        self.assertEqual(_stash_overlay(args), {})

    def test_pp1_decode_keeps_default_resolution(self):
        from sglang.srt.arg_groups.vpp_hook import handle_vpp

        args = ServerArgs(
            model_path="dummy", device="cuda", disaggregation_mode="decode"
        )
        handle_vpp(args)
        self.assertEqual(args.pp_virtual_stages, 1)
        self.assertEqual(_stash_overlay(args), {})


if __name__ == "__main__":
    unittest.main()
