"""On SM90, auto runs ModelOpt NVFP4 MoE and linear layers on Humming as W4A16.
Both must load a ModelOpt checkpoint's tensors as they are (packed e2m1 weights,
e4m3 block scales, one global scale per shard, an unused input scale) and match
a dequantized float32 reference."""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe import moe_align_single_token as align_single_token
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.humming import (
    HummingLinearMethod,
    HummingMoEMethod,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import assert_output_close, init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

E, H, N_INTER, TOPK = 8, 1024, 512, 2
GROUP_SIZE = 16
DEVICE = torch.device("cuda")
# NVFP4 (W4A4) checkpoints carry an input scale that W4A16 execution ignores;
# W4A16_NVFP4 checkpoints carry none.
QUANT_ALGOS = ("NVFP4", "W4A16_NVFP4")


def _quant_config(quant_algo):
    return ModelOptFp4Config.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": quant_algo,
            "group_size": GROUP_SIZE,
            "exclude_modules": ["lm_head"],
        }
    )


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
ACTIVATIONS = {"silu": F.silu, "gelu": F.gelu}
# Decode, a small batch, and a prefill chunk that spans several M tiles.
NUM_TOKENS = (1, 32, 300)


def _random_shard(rows, cols, global_scale, gen, quant_algo):
    """e2m1 codes packed two per byte (low nibble = even input column), e4m3
    block scales, and the dequantized float32 weight they encode."""
    codes = torch.randint(0, 16, (rows, cols), device=DEVICE, generator=gen)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    lut = torch.tensor(E2M1, device=DEVICE)
    values = lut[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    block_scale = (
        torch.rand(rows, cols // GROUP_SIZE, device=DEVICE, generator=gen) + 0.5
    ).to(torch.float8_e4m3fn)
    dequant = (
        values * block_scale.float().repeat_interleave(GROUP_SIZE, dim=1) * global_scale
    )
    tensors = {
        "weight": packed,
        "weight_scale": block_scale,
        "weight_scale_2": torch.tensor(global_scale, device=DEVICE),
    }
    if quant_algo == "NVFP4":
        # W4A4 checkpoints carry it; W4A16 execution must not apply it.
        tensors["input_scale"] = torch.tensor(0.25, device=DEVICE)
    return tensors, dequant


def _assert_matches(tc, out, ref):
    """Direction and scale: cosine alone cannot see a uniform scale error, such
    as an input scale applied to 16-bit activations."""
    assert_output_close(tc, out, ref, cos_threshold=0.999)
    ratio = (out.float().norm() / ref.norm()).item()
    tc.assertAlmostEqual(ratio, 1.0, delta=0.01)


def _sm90() -> bool:
    return torch.cuda.get_device_capability() == (9, 0)


@unittest.skipUnless(torch.cuda.is_available() and _sm90(), "needs an SM90 GPU")
class TestModelOptNvfp4Sm90Humming(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29637)
        torch.set_default_device("cuda")

    def _scope(self, runner=MoeRunnerBackend.AUTO):
        return (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=runner),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        )

    def _moe(
        self,
        activation,
        w3_scale_ratio=1.0,
        quant_algo="NVFP4",
        routed_scaling_factor=None,
        runner=MoeRunnerBackend.AUTO,
    ):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts

        gen = torch.Generator(device=DEVICE).manual_seed(0)
        shards, w13, w2 = {}, [], []
        for expert_id in range(E):
            # ModelOpt usually exports one global scale for the fused gate and
            # up shards; w3_scale_ratio != 1 gives the up shard its own.
            w13_scale = 2e-3 * (1 + expert_id / E)
            dense = {}
            for shard_id, (rows, cols), global_scale in (
                ("w1", (N_INTER, H), w13_scale),
                ("w3", (N_INTER, H), w13_scale * w3_scale_ratio),
                ("w2", (H, N_INTER), 3e-3),
            ):
                shards[expert_id, shard_id], dense[shard_id] = _random_shard(
                    rows, cols, global_scale, gen, quant_algo
                )
            w13.append(torch.cat([dense["w1"], dense["w3"]]))
            w2.append(dense["w2"])
        w13, w2 = torch.stack(w13), torch.stack(w2)

        scope = self._scope(runner)
        humming = runner == MoeRunnerBackend.AUTO
        with scope[0], scope[1], scope[2]:
            model = torch.nn.Module()
            model.experts = FusedMoE(
                num_experts=E,
                hidden_size=H,
                intermediate_size=N_INTER,
                layer_id=0,
                top_k=TOPK,
                params_dtype=torch.bfloat16,
                quant_config=_quant_config(quant_algo),
                prefix="model.layers.0.mlp.experts",
                activation=activation,
                routed_scaling_factor=routed_scaling_factor,
            ).cuda()
            self.assertIs(
                type(model.experts.quant_method),
                HummingMoEMethod if humming else ModelOptNvFp4FusedMoEMethod,
            )
            for (expert_id, shard_id), tensors in shards.items():
                prefix = "w2" if shard_id == "w2" else "w13"
                for suffix, tensor in tensors.items():
                    name = f"{prefix}_{suffix}"
                    model.experts.weight_loader(
                        getattr(model.experts, name),
                        tensor,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
            DefaultModelLoader.postprocess_weights(model, DEVICE)

            # (num_tokens, whether one of the first token's top-k ids is -1, as a
            # route that no expert on this rank serves)
            for m, invalid in [(m, False) for m in NUM_TOKENS] + [(1, True)]:
                torch.manual_seed(m)
                x = torch.randn(m, H, dtype=torch.bfloat16)
                topk_output = select_experts(
                    hidden_states=x,
                    router_logits=torch.randn(m, E, dtype=torch.float32),
                    # As DeepSeek builds it: top-k applies the factor only
                    # when the layer fuses it there.
                    topk_config=TopKConfig(
                        top_k=TOPK,
                        renormalize=True,
                        routed_scaling_factor=routed_scaling_factor,
                        apply_routed_scaling_factor_on_output=(
                            model.experts.should_fuse_routed_scaling_factor_in_topk
                        ),
                    ),
                )
                if invalid:
                    topk_output.topk_ids[0, 1] = -1
                with mock.patch.object(
                    align_single_token,
                    "moe_align_single_token",
                    wraps=align_single_token.moe_align_single_token,
                ) as single_token:
                    out = model.experts.forward(x.clone(), topk_output)
                # One decode token takes the one-warp alignment, as on Marlin.
                if humming:
                    self.assertEqual(single_token.called, m == 1)
                if not isinstance(out, torch.Tensor):
                    out = out[0] if isinstance(out, tuple) else out.hidden_states
                ref = torch.zeros(m, H, device=DEVICE)
                act = ACTIVATIONS[activation]
                for t in range(m):
                    for k in range(TOPK):
                        e = int(topk_output.topk_ids[t, k])
                        if e < 0:
                            continue
                        gate_up = w13[e] @ x[t].float()
                        h = act(gate_up[:N_INTER]) * gate_up[N_INTER:]
                        ref[t] += topk_output.topk_weights[t, k].float() * (w2[e] @ h)
                if not model.experts.should_fuse_routed_scaling_factor_in_topk:
                    # Otherwise the top-k weights above already carry it.
                    ref *= routed_scaling_factor or 1.0
                with self.subTest(
                    runner=runner.value,
                    routed_scaling_factor=routed_scaling_factor,
                    activation=activation,
                    num_tokens=m,
                    invalid_id=invalid,
                    w3_scale_ratio=w3_scale_ratio,
                    quant_algo=quant_algo,
                ):
                    _assert_matches(self, out, ref)
        return model.experts

    def test_moe_matches_the_dequantized_reference(self):
        for quant_algo in QUANT_ALGOS:
            for activation in ACTIVATIONS:
                self._moe(activation, quant_algo=quant_algo)

    def test_moe_keeps_separate_gate_and_up_global_scales(self):
        """A checkpoint whose w1 and w3 carry different global scales."""
        self._moe("silu", w3_scale_ratio=1.5)

    def test_moe_applies_routed_scaling_factor_once_like_marlin(self):
        """A model that sets routed_scaling_factor and does not fuse it into
        top-k (DeepSeek, GLM) gets it from the runner. Humming must scale the
        output exactly once, as the ModelOpt Marlin method it replaces does."""
        for runner in (MoeRunnerBackend.AUTO, MoeRunnerBackend.MARLIN):
            self._moe("silu", routed_scaling_factor=2.5, runner=runner)

    def test_merged_linear_keeps_each_shards_global_scale(self):
        """A fused projection whose shards carry different global scales, as
        ModelOpt exports gate_up_proj and qkv_proj."""
        for quant_algo in QUANT_ALGOS:
            self._merged_linear(quant_algo)

    def test_parameters_stay_dense_for_the_weight_checker(self):
        """Shards that share one global scale, as ModelOpt exports most
        qkv_proj, gate_up_proj and w13 layers. Every parameter keeps dense
        strides, as ModelOpt's do, so raw_checksum can hash it."""
        from sglang.srt.model_executor.weight_checker import _sha256_tensor

        layers = [self._merged_linear(q, scales=(2e-3, 2e-3)) for q in QUANT_ALGOS]
        layers += [self._moe("silu", quant_algo=q) for q in QUANT_ALGOS]
        for layer in layers:
            for name, param in layer.named_parameters():
                with self.subTest(layer=type(layer).__name__, name=name):
                    dense = torch.empty(param.shape, device="meta").stride()
                    self.assertEqual(param.stride(), dense)
                    _sha256_tensor(param.data)

    def _merged_linear(self, quant_algo, scales=(1.5e-3, 4e-3)):
        from sglang.srt.layers.linear import MergedColumnParallelLinear

        gen = torch.Generator(device=DEVICE).manual_seed(1)
        sizes = (768, 512)
        shards = [
            _random_shard(rows, H, scale, gen, quant_algo)
            for rows, scale in zip(sizes, scales)
        ]
        quant_config = _quant_config(quant_algo)
        # The model loader sets the model's mapping before building its layers.
        quant_config.packed_modules_mapping = {}
        scope = self._scope()
        with scope[0], scope[1], scope[2]:
            layer = MergedColumnParallelLinear(
                input_size=H,
                output_sizes=list(sizes),
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix="model.layers.0.mlp.gate_up_proj",
            ).cuda()
            self.assertIs(type(layer.quant_method), HummingLinearMethod)
            for shard_id, (tensors, _) in enumerate(shards):
                for name, tensor in tensors.items():
                    param = getattr(layer, name)
                    param.weight_loader(param, tensor, shard_id)
            layer.quant_method.process_weights_after_loading(layer)
            weight = torch.cat([dense for _, dense in shards])
            for m in NUM_TOKENS:
                torch.manual_seed(m)
                x = torch.randn(m, H, dtype=torch.bfloat16)
                out, _ = layer(x)
                with self.subTest(num_tokens=m, quant_algo=quant_algo, scales=scales):
                    _assert_matches(self, out, x.float() @ weight.T)
        return layer


if __name__ == "__main__":
    unittest.main()
