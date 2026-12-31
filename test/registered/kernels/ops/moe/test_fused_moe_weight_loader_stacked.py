"""FusedMoE.weight_loader must load a stacked tensor (expert_id None) exactly as the
per-expert loop loads it."""

import unittest
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3MoeConfig

from sglang.srt import runtime_context
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration
from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

E, H, I, TOPK, BLOCK = 8, 256, 384, 2, 128


def _dense_checkpoint():
    gen = torch.Generator(device="cuda").manual_seed(0)
    return {
        ("w13_weight", "w1"): torch.randn(E, I, H, device="cuda", generator=gen),
        ("w13_weight", "w3"): torch.randn(E, I, H, device="cuda", generator=gen),
        ("w2_weight", "w2"): torch.randn(E, H, I, device="cuda", generator=gen),
    }


def _block_fp8_checkpoint():
    gen = torch.Generator(device="cuda").manual_seed(1)
    checkpoint = {}
    for prefix, shard_id, shape in (
        ("w13", "w1", (I, H)),
        ("w13", "w3", (I, H)),
        ("w2", "w2", (H, I)),
    ):
        weight = torch.randn(E, *shape, device="cuda", generator=gen)
        scale = torch.rand(
            E, shape[0] // BLOCK, shape[1] // BLOCK, device="cuda", generator=gen
        )
        checkpoint[f"{prefix}_weight", shard_id] = weight.to(torch.float8_e4m3fn)
        checkpoint[f"{prefix}_weight_scale_inv", shard_id] = scale
    return checkpoint


class TestFusedMoEWeightLoaderStacked(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29641)
        torch.set_default_device("cuda")

    @classmethod
    def tearDownClass(cls):
        torch.set_default_device("cpu")

    @contextmanager
    def _runtime(self, backend, tp_size=1, tp_rank=0, ep_size=1):
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=backend),
            patch.object(runtime_context, "_validate_parallel"),
            get_parallel().override(
                moe_ep_size=ep_size,
                moe_ep_rank=0,
                moe_tp_size=tp_size,
                moe_tp_rank=tp_rank,
                tp_size=tp_size,
                tp_rank=tp_rank,
            ),
        ):
            yield

    @staticmethod
    def _build(quant_config):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        return FusedMoE(
            num_experts=E,
            hidden_size=H,
            intermediate_size=I,
            layer_id=0,
            top_k=TOPK,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="model.layers.0.mlp.experts",
        ).cuda()

    @staticmethod
    def _load_per_expert(layer, checkpoint):
        for (name, shard_id), stack in checkpoint.items():
            param = layer.get_parameter(name)
            for expert_id in range(stack.shape[0]):
                param.weight_loader(param, stack[expert_id], name, shard_id, expert_id)

    @staticmethod
    def _load_stacked(layer, checkpoint):
        for (name, shard_id), stack in checkpoint.items():
            param = layer.get_parameter(name)
            param.weight_loader(param, stack, name, shard_id, None)

    def _assert_same_weights(self, looped, stacked, checkpoint):
        for name in {name for name, _ in checkpoint}:
            expected = looped.get_parameter(name).data
            actual = stacked.get_parameter(name).data
            self.assertEqual(actual.shape, expected.shape, name)
            self.assertTrue(
                torch.equal(
                    actual.contiguous().view(torch.uint8),
                    expected.contiguous().view(torch.uint8),
                ),
                name,
            )

    def _assert_stacked_matches_loop(self, looped, stacked, checkpoint, one_copy):
        """``one_copy``: the stack must load without the per-expert loader, or with it."""
        self._load_per_expert(looped, checkpoint)
        with patch.object(
            stacked, "_weight_loader_impl", wraps=stacked._weight_loader_impl
        ) as per_expert:
            self._load_stacked(stacked, checkpoint)
        self.assertEqual(per_expert.called, not one_copy)
        self._assert_same_weights(looped, stacked, checkpoint)

    def _assert_equivalent(
        self, backend, quant_config, checkpoint, tp_size, one_copy=True
    ):
        for tp_rank in range(tp_size):
            with self._runtime(backend, tp_size, tp_rank):
                self._assert_stacked_matches_loop(
                    self._build(quant_config),
                    self._build(quant_config),
                    checkpoint,
                    one_copy,
                )

    def test_unquantized(self):
        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        for backend in (MoeRunnerBackend.TRITON, MoeRunnerBackend.FLASHINFER_TRTLLM):
            for tp_size in (1, 2):
                with self.subTest(backend=backend.value, tp_size=tp_size):
                    self._assert_equivalent(backend, None, checkpoint, tp_size)

    def test_online_mxfp8(self):
        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                self._assert_equivalent(
                    MoeRunnerBackend.FLASHINFER_TRTLLM,
                    Fp8Config(use_mxfp8=True),
                    checkpoint,
                    tp_size,
                )

    def test_block_fp8_weights_and_scales(self):
        self._assert_equivalent(
            MoeRunnerBackend.TRITON,
            Fp8Config(
                is_checkpoint_fp8_serialized=True, weight_block_size=[BLOCK, BLOCK]
            ),
            _block_fp8_checkpoint(),
            tp_size=1,
        )

    def test_expert_parallelism_loads_expert_by_expert(self):
        # Checkpoint expert ids are not the rank's local ids.
        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        with self._runtime(MoeRunnerBackend.TRITON, ep_size=2):
            self._assert_stacked_matches_loop(
                self._build(None), self._build(None), checkpoint, one_copy=False
            )

    @contextmanager
    def _expert_location(self, physical_to_logical):
        from sglang.srt.eplb.expert_location import ExpertLocationMetadata

        metadata = SimpleNamespace(
            physical_to_logical_map_cpu=physical_to_logical.cpu().unsqueeze(0),
            num_logical_experts=E,
            num_physical_experts=E,
        )
        metadata.logical_to_all_physical = partial(
            ExpertLocationMetadata.logical_to_all_physical, metadata
        )
        with patch(
            "sglang.srt.layers.moe.fused_moe_triton.layer."
            "get_global_expert_location_metadata",
            return_value=metadata,
        ):
            yield

    def test_identity_expert_location_loads_in_one_copy(self):
        # The CPU map is compared under a CUDA default device.
        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        with (
            self._runtime(MoeRunnerBackend.TRITON),
            self._expert_location(torch.arange(E, device="cpu")),
        ):
            self._assert_stacked_matches_loop(
                self._build(None), self._build(None), checkpoint, one_copy=True
            )

    def test_permuted_expert_location_loads_expert_by_expert(self):
        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        with (
            self._runtime(MoeRunnerBackend.TRITON),
            self._expert_location(torch.arange(E, device="cpu").roll(1)),
        ):
            self._assert_stacked_matches_loop(
                self._build(None), self._build(None), checkpoint, one_copy=False
            )

    def test_modelopt_quant_config_loads_expert_by_expert(self):
        # A ModelOpt config reaches Fp8MoEMethod and UnquantizedFusedMoEMethod
        # for a mixed-precision checkpoint or an excluded layer, and _load_w2
        # takes only 2D tensors under it.
        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        with self._runtime(MoeRunnerBackend.TRITON):
            looped, stacked = self._build(None), self._build(None)
            for layer in (looped, stacked):
                layer.quant_config = SimpleNamespace(get_name=lambda: "modelopt_mixed")
            self._assert_stacked_matches_loop(
                looped, stacked, checkpoint, one_copy=False
            )

    def test_cast_loads_expert_by_expert(self):
        # float32 tensors into bfloat16 parameters.
        self._assert_equivalent(
            MoeRunnerBackend.TRITON,
            None,
            _dense_checkpoint(),
            tp_size=1,
            one_copy=False,
        )

    def test_transposed_view_loads_expert_by_expert(self):
        # What a model hands over after transposing a checkpoint tensor.
        checkpoint = {
            k: v.to(torch.bfloat16).transpose(-1, -2).contiguous().transpose(-1, -2)
            for k, v in _dense_checkpoint().items()
        }
        self._assert_equivalent(
            MoeRunnerBackend.TRITON, None, checkpoint, tp_size=1, one_copy=False
        )

    def test_rejects_a_shard_the_per_expert_loader_rejects(self):
        with self._runtime(MoeRunnerBackend.TRITON):
            layer = self._build(None)
            stack = torch.randn(E, I, H, dtype=torch.bfloat16)
            with self.assertRaises(ValueError):
                layer.w13_weight.weight_loader(
                    layer.w13_weight, stack, "w13_weight", "w13", None
                )

    def test_qwen3_moe_stacked_experts(self):
        """Load both Transformers expert tensors in gate-up order without transposing."""
        config = Qwen3MoeConfig(
            vocab_size=512,
            num_hidden_layers=1,
            hidden_size=H,
            num_attention_heads=4,
            num_key_value_heads=2,
            moe_intermediate_size=I,
            num_experts=E,
            num_experts_per_tok=TOPK,
        )
        with self._runtime(MoeRunnerBackend.TRITON):
            model = Qwen3MoeForCausalLM(config).bfloat16()
            experts = model.model.layers[0].mlp.experts
            gate_up = torch.randn(E, 2 * I, H, dtype=torch.bfloat16)
            down = torch.randn(E, H, I, dtype=torch.bfloat16)
            prefix = "model.layers.0.mlp.experts."
            model.load_weights(
                [(prefix + "gate_up_proj", gate_up), (prefix + "down_proj", down)]
            )
            for name, param, weight, truncated in (
                ("gate_up_proj", experts.w13_weight, gate_up, gate_up[:-1]),
                ("down_proj", experts.w2_weight, down, down[:, :, :-1]),
            ):
                with self.subTest(name=name):
                    torch.testing.assert_close(param, weight, atol=0, rtol=0)
                with (
                    self.subTest(truncated=name),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    model.load_weights([(prefix + name, truncated)])

    def test_qwen3_expert_layout_is_per_weight(self):
        checkpoint = {k: v.bfloat16() for k, v in _dense_checkpoint().items()}
        gate = checkpoint["w13_weight", "w1"]
        up = checkpoint["w13_weight", "w3"]
        down = checkpoint["w2_weight", "w2"]
        with self._runtime(MoeRunnerBackend.TRITON):
            expected = self._build(None)
            self._load_per_expert(expected, checkpoint)
            for cls, prefix in (
                (Qwen3VLMoeForConditionalGeneration, ""),
                (Qwen3OmniMoeForConditionalGeneration, "thinker."),
            ):
                with self.subTest(model=cls.__name__):
                    layer = self._build(None)
                    layer.w2_weight.data.zero_()
                    text = SimpleNamespace(
                        num_experts=E, encoder_only=False, language_only=False
                    )
                    model = SimpleNamespace(
                        config=text if not prefix else SimpleNamespace(),
                        thinker=SimpleNamespace(config=text, visual=object()),
                        visual=object(),
                        vision_weight_prefixes=getattr(
                            cls, "vision_weight_prefixes", ()
                        ),
                        model=SimpleNamespace(start_layer=0, end_layer=1),
                        named_parameters=partial(
                            layer.named_parameters,
                            prefix=prefix + "model.layers.0.mlp.experts",
                        ),
                    )
                    experts = prefix + "model.language_model.layers.0.mlp.experts."
                    weights = [
                        (
                            experts + "gate_up_proj",
                            torch.cat([gate, up], dim=1).transpose(1, 2).contiguous(),
                        )
                    ]
                    weights.extend(
                        (f"{experts}{i}.down_proj.weight", down[i]) for i in range(E)
                    )
                    cls.load_weights(model, iter(weights))
                    self._assert_same_weights(expected, layer, checkpoint)

    def test_wrapped_loader_gets_one_expert_per_call(self):
        """A quant method's wrapper around the loader expects one expert per call
        (online NVFP4, the NPU and XPU loaders, ...), so it never sees a stack."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        checkpoint = {k: v.to(torch.bfloat16) for k, v in _dense_checkpoint().items()}
        expert_ids = []

        def wrap(native):
            def loader(param, loaded_weight, weight_name, shard_id, expert_id):
                expert_ids.append(expert_id)
                native(param, loaded_weight, weight_name, shard_id, expert_id)

            return loader

        with self._runtime(MoeRunnerBackend.TRITON):
            looped, stacked = self._build(None), self._build(None)
            self._load_per_expert(looped, checkpoint)
            for name in {name for name, _ in checkpoint}:
                param = stacked.get_parameter(name)
                param.weight_loader = wrap(param.weight_loader)
            for (name, shard_id), stack in checkpoint.items():
                FusedMoE.load_stacked_expert_weights(
                    param=stacked.get_parameter(name),
                    loaded_weight=stack,
                    weight_name=name,
                    shard_id=shard_id,
                )
            self.assertEqual(expert_ids, list(range(E)) * len(checkpoint))
            self._assert_same_weights(looped, stacked, checkpoint)


if __name__ == "__main__":
    unittest.main()
