"""The MoE runner --lora-backend triton_v2 picks when --moe-runner-backend is auto."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from sglang.srt.arg_groups.lora_hook import (
    check_lora_moe_runner_args,
    resolve_lora_moe_runner_backend,
)
from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.configs.inkling import InklingModelConfig
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.srt.environ import envs
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.moe.families import family_of_config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="weekly", runner_config="cpu")

MOE_TARGETS = ["gate_proj", "up_proj", "down_proj"]
ATTENTION_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# compressed-tensors (weights, input_activations) quantization args.
BLOCK_FP8 = (
    dict(strategy="block", block_structure=[128, 128]),
    dict(strategy="group", group_size=128, dynamic=True),
)
CHANNEL_FP8 = (dict(strategy="channel"), dict(strategy="token", dynamic=True))
TENSOR_FP8 = (dict(strategy="tensor"), dict(strategy="tensor", dynamic=False))


def _compressed_tensors(*groups) -> dict:
    return {
        "quant_method": "compressed-tensors",
        "config_groups": {
            f"group_{index}": {
                "targets": ["Linear"],
                "weights": {"type": "float", "num_bits": 8, **weights},
                "input_activations": {"type": "float", "num_bits": 8, **activations},
            }
            for index, (weights, activations) in enumerate(groups)
        },
    }


def _adapter(directory: str, name: str, target_modules) -> str:
    path = Path(directory) / name
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"target_modules": target_modules})
    )
    return str(path)


def _args(
    moe_runner_backend="auto",
    lora_backend="triton_v2",
    *,
    quantization=None,
    resolved_quantization=None,
    is_fp4_experts=False,
    hf_quant_config=None,
    compression_config=None,
    hf_text_config=None,
    experts=128,
    **fields,
) -> ServerArgs:
    """`quantization` is the flag; ModelConfig resolves it (or the checkpoint's
    method when it is unset) to `resolved_quantization`, default the same."""
    args = ServerArgs(
        model_path="dummy",
        quantization=quantization,
        lora_backend=lora_backend,
        moe_runner_backend=moe_runner_backend,
        **fields,
    )
    text_config = (
        hf_text_config
        if hf_text_config is not None
        else PretrainedConfig(num_experts=experts)
    )
    args._model_config = SimpleNamespace(
        quantization=resolved_quantization or quantization,
        is_fp4_experts=is_fp4_experts,
        hf_quant_config=hf_quant_config or {},
        hf_text_config=text_config,
        hf_config=PretrainedConfig(
            quantization_config=hf_quant_config,
            text_config=text_config,
            compression_config=compression_config,
        ),
    )
    return args


def _resolve(**kwargs) -> dict:
    return resolve_lora_moe_runner_backend(ResolvedView(_args(**kwargs)))


def _check(backend, **kwargs):
    kwargs.setdefault("moe_a2a_backend", "none")
    check_lora_moe_runner_args(_args(backend, enable_lora=True, **kwargs))


class TestLoraMoeRunnerDefault(CustomTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.moe_adapter = _adapter(directory, "moe", MOE_TARGETS)
        self.attention_adapter = _adapter(directory, "attention", ATTENTION_TARGETS)

    def assert_runner(self, backend, **kwargs):
        self.assertEqual(
            _resolve(**kwargs), {"moe_runner_backend": backend} if backend else {}
        )

    def test_mixtral_regex_uses_block_sparse_moe(self):
        """Mixtral exposes routed experts under block_sparse_moe."""
        config = PretrainedConfig(num_hidden_layers=2, num_local_experts=8)
        config.model_type = "mixtral"
        with tempfile.TemporaryDirectory() as directory:
            for parent, backend in (
                ("block_sparse_moe", "lora_cutedsl"),
                ("mlp", None),
            ):
                adapter = _adapter(
                    directory,
                    parent,
                    rf"model\.layers\.1\.{parent}\.experts\.7\.(gate|up|down)_proj",
                )
                self.assert_runner(backend, hf_text_config=config, lora_paths=[adapter])

    def test_shared_preloads_keep_native_fp8_runner(self):
        """A shared down list and shared gate regex must keep the native runner for DeepEP."""
        for shared, fields in (
            ("shared_experts", dict(n_shared_experts=1)),
            ("shared_expert", dict(shared_expert_intermediate_size=64)),
        ):
            config = PretrainedConfig(num_hidden_layers=2, num_experts=8, **fields)
            with tempfile.TemporaryDirectory() as directory:
                gate = _adapter(directory, "gate", rf".*\.{shared}\.(gate|up)_proj")
                for parent, runner in (
                    (shared, None),
                    (f"model.layers.1.mlp.{shared}", None),
                    ("experts", "lora_marlin"),
                ):
                    with self.subTest(parent=parent, shared=shared):
                        down = _adapter(directory, parent, [f"{parent}.down_proj"])
                        self.assert_runner(
                            runner,
                            quantization="fp8",
                            hf_text_config=config,
                            lora_paths=[down, gate],
                        )

    def test_inkling_fused_shared_sink_selects_lora_runner(self):
        """triton_v2 fails at startup when Inkling's fused shared sink keeps the native runner."""
        shared = "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
        save_file(
            {shared: torch.ones(2, 4)},
            Path(self.moe_adapter) / "adapter_model.safetensors",
        )
        for interleaved, quantization, backend in (
            (False, None, "lora_cutedsl"),
            (True, "modelopt_fp4", "lora_marlin"),
            (True, None, None),
        ):
            with self.subTest(interleaved=interleaved, quantization=quantization):
                config = InklingModelConfig(
                    n_routed_experts=8,
                    n_shared_experts=1,
                    shared_expert_sink=True,
                    inference_moe_w13_interleaved=interleaved,
                )
                self.assert_runner(
                    backend,
                    quantization=quantization,
                    hf_text_config=config,
                    lora_paths=[self.moe_adapter],
                )

    def test_wildcard_uses_preloaded_expert_weights(self):
        """A shared-only wildcard also matches the synthetic packed down projection.
        Selecting a routed runner for that adapter would reject DeepEP at startup.
        """

        config = PretrainedConfig(
            num_hidden_layers=2, n_routed_experts=8, n_shared_experts=1
        )
        pattern = r".*\.mlp\.([^.]+\.down_proj|shared_experts\.(gate|up)_proj)"
        prefix = "base_model.model.model.layers.1.mlp."
        with tempfile.TemporaryDirectory() as directory:
            for parent, runner in (
                ("shared_experts", None),
                ("experts", "lora_marlin"),
            ):
                with self.subTest(parent=parent):
                    adapter = _adapter(directory, parent, pattern)
                    down_shape = (8, 2, 4) if parent == "experts" else (2, 4)
                    gate_key = f"{prefix}shared_experts.gate_proj.lora_A.weight"
                    down_key = f"{prefix}{parent}.down_proj.lora_A.weight"
                    save_file(
                        {gate_key: torch.ones(2, 4), down_key: torch.ones(down_shape)},
                        str(Path(adapter) / "adapter_model.safetensors"),
                    )
                    self.assert_runner(
                        runner,
                        quantization="fp8",
                        hf_text_config=config,
                        lora_paths=[adapter],
                    )

    def test_dense_gate_completes_packed_expert_pair(self):
        """Dropping the dense projection leaves triton_v2 on an incompatible runner."""

        config = PretrainedConfig(
            num_hidden_layers=2,
            first_k_dense_replace=1,
            n_routed_experts=8,
            n_shared_experts=1,
        )
        with tempfile.TemporaryDirectory() as directory:

            def preload(label, target, key, shape, binary=False):
                path = _adapter(directory, label, target)
                name = f"base_model.model.model.layers.{key}.lora_A.weight"
                weights = {name: torch.ones(shape)}
                if binary:
                    torch.save(weights, Path(path) / "adapter_model.bin")
                else:
                    save_file(weights, str(Path(path) / "adapter_model.safetensors"))
                return path

            down = preload(
                "down", ["experts.down_proj"], "1.mlp.experts.down_proj", (8, 2, 4)
            )
            shared = preload(
                "shared", ["down_proj"], "1.mlp.shared_experts.down_proj", (2, 4)
            )
            shared_bin = preload(
                "shared_bin",
                ["down_proj"],
                "1.mlp.shared_experts.down_proj",
                (2, 4),
                binary=True,
            )
            routed_bin = preload(
                "routed_bin",
                ["down_proj"],
                "1.mlp.experts.down_proj",
                (8, 2, 4),
                binary=True,
            )
            for label, pattern in (
                ("optional", r".*\.mlp\.(?:experts\.)?(gate|up)_proj"),
                ("dense", r".*\.mlp\.(gate|up)_proj"),
            ):
                gate = preload(label, pattern, "0.mlp.gate_proj", (2, 4))
                for paths, runner in (
                    ([gate, down], "lora_marlin"),
                    ([down, gate], "lora_marlin"),
                    ([gate, shared], None),
                    ([gate, shared_bin], None),
                    ([gate, routed_bin], "lora_marlin"),
                ):
                    with self.subTest(pattern=pattern, paths=paths):
                        self.assert_runner(
                            runner,
                            quantization="fp8",
                            hf_text_config=config,
                            lora_paths=paths,
                        )

    def test_cached_binary_shared_adapter_keeps_native_runner_offline(self):
        """A missing Hub connection must not force shared-only FP8 adapters onto Marlin."""

        adapter = Path(self.moe_adapter)
        name = "model.layers.0.mlp.shared_experts.down_proj.lora_A.weight"
        torch.save({name: torch.ones(2, 4)}, adapter / "adapter_model.bin")

        with (
            patch(
                "sglang.srt.lora.lora_config.snapshot_download", return_value=adapter
            ),
            patch(
                "sglang.srt.model_loader.weight_utils.find_local_repo_dir",
                return_value=str(adapter),
            ),
            patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
        ):
            self.assert_runner(None, quantization="fp8", lora_paths=["org/shared"])

    def test_adapter_index_does_not_hide_routed_shard(self):
        """Only the model index can exclude a separate routed shard at load time."""

        adapter = Path(self.moe_adapter)
        shared = "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
        routed = "model.layers.0.mlp.experts.down_proj.lora_A.weight"
        save_file({shared: torch.ones(2, 4)}, adapter / "adapter_model.safetensors")
        save_file({routed: torch.ones(8, 2, 4)}, adapter / "experts.safetensors")
        index = adapter / "adapter_model.safetensors.index.json"
        index.write_text(
            json.dumps({"weight_map": {shared: "adapter_model.safetensors"}})
        )
        self.assert_runner(
            "lora_marlin", quantization="fp8", lora_paths=[self.moe_adapter]
        )
        index.rename(adapter / "model.safetensors.index.json")
        self.assert_runner(None, quantization="fp8", lora_paths=[self.moe_adapter])

    def test_packed_3d_routed_factors_select_lora_runner(self):
        """Packed 3D routed factors count as routed even without an `experts.` key."""

        adapter = Path(self.moe_adapter)
        routed = "model.layers.0.mlp.routed_experts.gate_up_proj.lora_A.weight"
        save_file({routed: torch.ones(8, 2, 4)}, adapter / "adapter_model.safetensors")
        self.assert_runner(
            "lora_marlin", quantization="fp8", lora_paths=[self.moe_adapter]
        )

    def test_3d_weight_outside_layers_keeps_native_runner(self):
        """Kimi-VL's 3D position embedding must not make a shared-only adapter routed."""

        adapter = Path(self.moe_adapter)
        shared = "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
        pos_emb = "vision_tower.patch_embed.pos_emb.weight"
        save_file(
            {shared: torch.ones(2, 4), pos_emb: torch.ones(4, 4, 8)},
            adapter / "adapter_model.safetensors",
        )
        self.assert_runner(None, quantization="fp8", lora_paths=[self.moe_adapter])

    def test_pt_preload_ignores_shared_safetensors(self):
        """A shared safetensors file must not hide routed weights selected by --load-format pt."""

        adapter = Path(self.moe_adapter)
        shared = "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
        routed = "model.layers.0.mlp.experts.down_proj.lora_A.weight"
        save_file({shared: torch.ones(2, 4)}, adapter / "adapter_model.safetensors")
        torch.save({routed: torch.ones(8, 2, 4)}, adapter / "experts.pt")
        self.assert_runner(
            "lora_marlin",
            quantization="fp8",
            load_format="pt",
            lora_paths=[self.moe_adapter],
        )

    def test_presharded_and_mistral_preload_read_adapter_files_as_auto(self):
        """Presharded and Mistral load formats (any case) must probe PEFT adapter files."""

        adapter = Path(self.moe_adapter)
        shared = "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
        save_file({shared: torch.ones(2, 4)}, adapter / "adapter_model.safetensors")
        for load_format in ("presharded", "MISTRAL"):
            with self.subTest(load_format=load_format):
                self.assert_runner(
                    None,
                    quantization="fp8",
                    load_format=load_format,
                    lora_paths=[self.moe_adapter],
                )

    def test_staggered_weight_file_order_does_not_need_parallel_config(self):
        """SGLANG_SORT_WEIGHT_FILES > 0 must not make the runner probe read the TP rank."""

        adapter = Path(self.moe_adapter)
        shared = "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight"
        save_file({shared: torch.ones(2, 4)}, adapter / "adapter_model.safetensors")
        with envs.SGLANG_SORT_WEIGHT_FILES.override(2):
            self.assert_runner(None, quantization="fp8", lora_paths=[self.moe_adapter])
            self.assertEqual(envs.SGLANG_SORT_WEIGHT_FILES.get(), 2)

    def test_hub_adapter_includes_separate_routed_weights(self):
        """Probing a single Hub file can leave the loader with a partial snapshot."""

        adapter = Path(self.moe_adapter)
        shared = {
            "model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight": torch.ones(
                2, 4
            )
        }
        routed = {
            "model.layers.0.mlp.experts.down_proj.lora_A.weight": torch.ones(8, 2, 4)
        }
        with (
            patch(
                "sglang.srt.lora.lora_config.snapshot_download", return_value=adapter
            ),
            patch(
                "sglang.srt.model_loader.loader.download_weights_from_hf",
                return_value=str(adapter),
            ) as download,
            patch(
                "sglang.srt.model_loader.loader.download_safetensors_index_file_from_hf"
            ),
        ):
            for ext, save in (("bin", torch.save), ("safetensors", save_file)):
                with self.subTest(ext=ext):
                    save(shared, str(adapter / f"adapter_model.{ext}"))
                    self.assert_runner(
                        None, quantization="fp8", lora_paths=["org/split"]
                    )
                    save(routed, str(adapter / f"experts.{ext}"))
                    self.assert_runner(
                        "lora_marlin", quantization="fp8", lora_paths=["org/split"]
                    )
                    self.assertIn(f"*.{ext}", download.call_args.args[2])

    def test_modelscope_shared_adapter_skips_hub_weight_download(self):
        """A Hub weight timeout must not block a ModelScope adapter preload."""

        adapter = Path(self.moe_adapter)
        name = "model.layers.0.mlp.shared_experts.down_proj.lora_A.weight"
        torch.save({name: torch.ones(2, 4)}, adapter / "adapter_model.bin")
        with (
            patch(
                "sglang.srt.lora.lora_config.snapshot_download", return_value=adapter
            ),
            patch(
                "sglang.srt.model_loader.loader.DefaultModelLoader._maybe_download_from_modelscope",
                return_value=str(adapter),
            ) as resolve,
            patch(
                "sglang.srt.model_loader.loader.download_weights_from_hf",
                side_effect=TimeoutError,
            ) as download,
        ):
            self.assert_runner(None, quantization="fp8", lora_paths=["org/shared"])
        resolve.assert_called_once_with("org/shared", None)
        download.assert_not_called()

    def test_hub_adapter_download_failure_stops_runner_selection(self):
        """Startup must not reuse a partial snapshot after a shard download fails."""
        with (
            patch(
                "sglang.srt.lora.lora_config.snapshot_download",
                return_value=self.moe_adapter,
            ),
            patch(
                "sglang.srt.model_loader.loader.download_weights_from_hf",
                side_effect=TimeoutError("experts.bin"),
            ) as download,
            self.assertRaisesRegex(TimeoutError, "experts.bin"),
        ):
            _resolve(
                quantization="fp8",
                lora_paths=["org/split"],
                download_dir=self.moe_adapter,
            )
        self.assertEqual(download.call_args.args[1], self.moe_adapter)

    def test_minimax_m3_null_moe_layer_freq(self):
        config = PretrainedConfig(
            num_hidden_layers=2, num_experts=8, moe_layer_freq=None
        )
        with tempfile.TemporaryDirectory() as directory:
            attention = _adapter(
                directory, "attention", r"^model\.layers\.0\.self_attn\.q_proj$"
            )
            routed = _adapter(
                directory, "routed", r"^model\.layers\.1\.mlp\.experts\.7\.down_proj$"
            )
            self.assert_runner(None, hf_text_config=config, lora_paths=[attention])
            self.assert_runner(
                "lora_cutedsl", hf_text_config=config, lora_paths=[routed]
            )

    def test_family_default_vendor(self):
        cases = [
            (dict(quantization=None), "lora_cutedsl"),
            (dict(quantization="fp8"), "lora_marlin"),
            (dict(quantization="mxfp8"), "lora_marlin"),
            # Packed NVFP4 experts leave MiniMax's override to pick the runner.
            (
                dict(
                    resolved_quantization="mxfp8",
                    hf_quant_config=dict(
                        quant_method="mxfp8",
                        moe_quant_algo="NVFP4",
                        moe_quant_format="nvfp4-pack-quantized",
                    ),
                ),
                None,
            ),
            (dict(quantization="modelopt_fp4"), "lora_marlin"),
            (dict(quantization="fp8", is_fp4_experts=True), "lora_marlin"),
            (dict(quantization="w8a8_fp8"), "lora_marlin"),
            (dict(quantization="awq"), None),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                self.assert_runner(expected, lora_paths=[self.moe_adapter], **kwargs)

    def test_compressed_tensors_family_from_the_config_groups(self):
        int4 = dict(type="int", num_bits=4, strategy="group", group_size=128)
        cases = (
            (_compressed_tensors(BLOCK_FP8), "fp8"),
            (_compressed_tensors(CHANNEL_FP8), "fp8_channel"),
            (_compressed_tensors(TENSOR_FP8), "fp8_tensor"),
            (_compressed_tensors(BLOCK_FP8, CHANNEL_FP8), None),
            (_compressed_tensors((int4, {})), None),
            ({}, None),
        )
        for config, family in cases:
            with self.subTest(config=config):
                args = _args(quantization="compressed-tensors", hf_quant_config=config)
                self.assertEqual(family_of_config(args._model_config), family)

    def test_compressed_tensors_defaults_to_marlin(self):
        for field, quant_args in (
            ("hf_quant_config", BLOCK_FP8),
            ("compression_config", TENSOR_FP8),
        ):
            with self.subTest(field=field):
                self.assert_runner(
                    "lora_marlin",
                    lora_paths=[self.moe_adapter],
                    quantization="compressed-tensors",
                    **{field: _compressed_tensors(quant_args)},
                )

    def test_explicit_runners_admit_the_served_quantizations(self):
        for kwargs in (
            dict(quantization="fp8"),
            dict(quantization="fp8", is_fp4_experts=True),
            dict(quantization="mxfp8"),
            dict(quantization="w8a8_fp8"),
            dict(quantization="compressed-tensors"),
            # ModelOpt's CLI name resolves to the checkpoint's NVFP4 method.
            dict(quantization="modelopt", resolved_quantization="modelopt_fp4"),
            dict(resolved_quantization="modelopt_mixed"),
        ):
            with self.subTest(**kwargs):
                _check("lora_cutedsl", **kwargs)
        # With no flag, the checkpoint's own method is checked.
        with self.assertRaisesRegex(ValueError, "cannot serve awq MoE weights"):
            _check("lora_cutedsl", resolved_quantization="awq")

    def test_gates_targets_and_lora_paths_forms(self):
        moe, attention = [self.moe_adapter], [self.attention_adapter]
        dense_nemotron_h = NemotronHConfig(layers_block_type=["mlp"])
        moe_nemotron_h = NemotronHConfig(layers_block_type=["moe"])
        dense_gemma4, moe_gemma4 = (
            PretrainedConfig(
                model_type="gemma4_text", enable_moe_block=enabled, num_experts=128
            )
            for enabled in (False, True)
        )
        cases = [
            (dict(lora_paths=moe, moe_runner_backend="lora_triton"), None),
            (dict(lora_paths=moe, lora_backend="triton"), None),
            (dict(lora_paths=moe, enable_lora=False), None),
            (dict(lora_paths=moe, experts=0), None),
            # Dense NemotronH (n_routed_experts defaults to 8) and Gemma4 configs.
            (dict(lora_paths=moe, hf_text_config=dense_nemotron_h), None),
            (dict(lora_paths=moe, hf_text_config=moe_nemotron_h), "lora_cutedsl"),
            (dict(lora_paths=moe, hf_text_config=dense_gemma4), None),
            (dict(lora_paths=moe, hf_text_config=moe_gemma4), "lora_cutedsl"),
            (dict(lora_paths=attention, quantization="fp8"), None),
            # The adapters' union decides, as the manager's target set does.
            (dict(lora_paths=attention + moe), "lora_cutedsl"),
            # --lora-target-modules wins over the adapters.
            (dict(lora_paths=moe, lora_target_modules=["q_proj", "o_proj"]), None),
            (dict(lora_paths=attention, lora_target_modules=["all"]), "lora_cutedsl"),
            (
                dict(
                    enable_lora=True, lora_target_modules=["gate_up_proj", "down_proj"]
                ),
                "lora_cutedsl",
            ),
            (dict(lora_paths=[f"moe={self.moe_adapter}"]), "lora_cutedsl"),
            (dict(lora_paths={"moe": self.moe_adapter}), "lora_cutedsl"),
            (
                dict(lora_paths=[{"lora_name": "moe", "lora_path": self.moe_adapter}]),
                "lora_cutedsl",
            ),
            (
                dict(lora_paths=[LoRARef(lora_name="moe", lora_path=self.moe_adapter)]),
                "lora_cutedsl",
            ),
        ]
        for index, (kwargs, expected) in enumerate(cases):
            with self.subTest(case=index):
                self.assert_runner(expected, **kwargs)

    def test_adapter_without_a_target_list_does_not_decide_the_runner(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        for name, config in (("missing", {}), ("null", {"target_modules": None})):
            with self.subTest(name=name):
                path = Path(directory) / name
                path.mkdir()
                (path / "adapter_config.json").write_text(json.dumps(config))
                self.assert_runner(None, lora_paths=[str(path)])
                self.assert_runner(
                    "lora_cutedsl", lora_paths=[str(path), self.moe_adapter]
                )


if __name__ == "__main__":
    unittest.main()
