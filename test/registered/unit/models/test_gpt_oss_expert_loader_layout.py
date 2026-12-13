"""GPT-OSS packed expert checkpoints follow the destination expert layout."""

import re
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.amx_utils import dim_is_supported, dtype_is_supported
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import mxfp4 as mxfp4_module
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
    QuarkW4A8MXFp4MoE,
)
from sglang.srt.layers.quantization.quark.weights import (
    _load_gptoss_quark_expert_weights,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="nightly", runner_config="1-gpu-small")

EXPERT_PATTERN = re.compile(
    r"^(.*\.mlp\.experts)\.(\d+)\.(gate_up_proj|down_proj)\."
    r"(weight|weight_scale|input_scale|bias)$"
)


def loading_scope(changed):
    if not changed:
        return nullcontext()
    return get_parallel().override(
        tp_size=1,
        tp_rank=0,
        tp_group=None,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_tp_group=None,
        attn_dp_size=1,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
        moe_ep_group=None,
        moe_dp_size=1,
        moe_dp_rank=0,
    )


def quark_config():
    return QuarkConfig(
        quant_config={
            "packed_modules_mapping": {},
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "is_dynamic": False,
                    "scale_format": "e8m0",
                },
                "input_tensors": {
                    "dtype": "fp8_e4m3",
                    "qscheme": "per_tensor",
                    "is_dynamic": False,
                },
                "output_tensors": None,
                "bias": None,
            },
        },
        is_prequantized=True,
    )


def build_model(
    kind, intermediate=384, original=None, device="cuda", dtype=torch.bfloat16
):
    config = SimpleNamespace(
        hidden_size=128,
        intermediate_size=intermediate,
        num_local_experts=4,
        num_hidden_layers=1,
    )
    if original is not None:
        config.original_intermediate_size = original
    model = GptOssForCausalLM.__new__(GptOssForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = config
    model.quant_config = (
        Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        if kind == "mxfp4"
        else quark_config()
        if kind == "quark"
        else None
    )
    # Quark's W4A8 runner is AMD-only. Keep native parameter construction and
    # the checkpoint loader while avoiding runner creation in this CUDA test.
    runner_scope = (
        patch.object(QuarkW4A8MXFp4MoE, "create_moe_runner", return_value=None)
        if kind == "quark"
        else nullcontext()
    )
    with torch.device(device), runner_scope:
        experts = FusedMoE(
            num_experts=4,
            top_k=2,
            hidden_size=128,
            intermediate_size=intermediate,
            layer_id=0,
            gemm1_alpha=1.702,
            gemm1_clamp_limit=10.0,
            quant_config=model.quant_config,
            params_dtype=dtype,
            with_bias=True,
            use_weight_loader_fused=kind == "unquantized",
            reduce_results=False,
            prefix="model.layers.0.mlp.experts",
        )
    if kind == "mxfp4":
        assert isinstance(experts.quant_method, Mxfp4MoEMethod)
    elif kind == "quark":
        assert isinstance(experts.scheme, QuarkW4A8MXFp4MoE)
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].mlp = torch.nn.Module()
    model.model.layers[0].mlp.experts = experts
    return model, experts


def values(shape, dtype, offset=0, device="cuda"):
    count = 1
    for size in shape:
        count *= size
    indices = torch.arange(count, device=device) + offset
    data = (
        (indices % 16 + (indices // 16 % 16) * 16)
        if dtype == torch.uint8
        else (indices % 31 - 15) / 64
    )
    return data.to(dtype).reshape(shape)


def load_experts(model, kind, *, changed=False, offset=0, blocks=None):
    module = model.model.layers[0].mlp.experts
    config = model.config
    intermediate = getattr(
        config, "original_intermediate_size", config.intermediate_size
    )
    hidden = config.hidden_size
    device = module.w13_weight.device
    source = {
        "w13_weight": values(
            (4, 2 * intermediate, hidden // 2), torch.uint8, offset, device
        ),
        "w2_weight": values(
            (4, hidden, intermediate // 2), torch.uint8, offset + 3, device
        ),
        "w13_weight_scale": values(
            (4, 2 * intermediate, hidden // 32), torch.uint8, offset + 5, device
        ),
        "w2_weight_scale": values(
            (4, hidden, intermediate // 32), torch.uint8, offset + 7, device
        ),
        "w13_weight_bias": values(
            (4, 2 * intermediate), module.w13_weight_bias.dtype, offset + 11, device
        ),
        "w2_weight_bias": values(
            (4, hidden), module.w2_weight_bias.dtype, offset + 13, device
        ),
    }
    if kind == "quark":
        source["w13_input_scale"] = values((4,), torch.float32, offset + 17, device)
        source["w2_input_scale"] = values((4,), torch.float32, offset + 19, device)
    source.update(blocks or {})
    prefix = "model.layers.0.mlp.experts"
    suffixes = (
        ("w13_weight", "gate_up_proj", "blocks"),
        ("w2_weight", "down_proj", "blocks"),
        ("w13_weight_scale", "gate_up_proj", "scales"),
        ("w2_weight_scale", "down_proj", "scales"),
        ("w13_weight_bias", "gate_up_proj", "bias"),
        ("w2_weight_bias", "down_proj", "bias"),
    )
    checkpoint = []
    if kind == "mxfp4":
        for param_name, projection, suffix in suffixes:
            data = source[param_name]
            if suffix == "blocks":
                data = data.unflatten(-1, (-1, 16))
            checkpoint.append((f"{prefix}.{projection}_{suffix}", data))
        checkpoint.append((f"{prefix}.unused_tensor", torch.ones(1, device=device)))
    else:
        for expert in range(4):
            for param_name, projection, suffix in suffixes:
                suffix = {"blocks": "weight", "scales": "weight_scale"}.get(
                    suffix, suffix
                )
                checkpoint.append(
                    (
                        f"{prefix}.{expert}.{projection}.{suffix}",
                        source[param_name][expert],
                    )
                )
            for param_name, projection in (
                ("w13_input_scale", "gate_up_proj"),
                ("w2_input_scale", "down_proj"),
            ):
                checkpoint.append(
                    (
                        f"{prefix}.{expert}.{projection}.input_scale",
                        source[param_name][expert],
                    )
                )
        checkpoint.append(("not-an-expert-weight", torch.ones(1, device=device)))
    before = {name: param.detach().clone() for name, param in module.named_parameters()}
    with loading_scope(changed):
        loaded = (
            model._load_mxfp4_experts_weights(iter(checkpoint))
            if kind == "mxfp4"
            else _load_gptoss_quark_expert_weights(
                model, iter(checkpoint), EXPERT_PATTERN
            )
        )
    width = (
        (config.intermediate_size // 32 + module.moe_tp_size - 1) // module.moe_tp_size
    ) * 32
    start = module.moe_tp_rank * width
    stop = min(start + width, intermediate)
    expert_start = module.moe_ep_rank * module.num_local_experts
    expert_stop = expert_start + module.num_local_experts
    expected = {}
    for name, original_data in source.items():
        data = original_data[expert_start:expert_stop]
        target = before[name]
        if name.startswith("w13") and "input_scale" not in name:
            if kind == "mxfp4":
                data = data[:, 2 * start : 2 * stop]
                if data.dim() == 3:
                    target[:, : data.shape[1], : data.shape[2]] = data
                else:
                    target[:, : data.shape[1]] = data
            else:
                gate = data[:, 0::2, ...][:, start:stop]
                up = data[:, 1::2, ...][:, start:stop]
                half = target.shape[1] // 2
                if data.dim() == 3:
                    target[:, : gate.shape[1], : gate.shape[2]] = gate
                    target[:, half : half + up.shape[1], : up.shape[2]] = up
                else:
                    target[:, : gate.shape[1]] = gate
                    target[:, half : half + up.shape[1]] = up
        elif name == "w2_weight":
            data = data[..., start // 2 : stop // 2]
            target[:, : data.shape[1], : data.shape[2]] = data
        elif name == "w2_weight_scale":
            data = data[..., start // 32 : stop // 32]
            target[:, : data.shape[1], : data.shape[2]] = data
        elif name == "w2_weight_bias":
            target[:, : data.shape[1]] = (
                data if module.moe_tp_rank == 0 else torch.zeros_like(data)
            )
        else:
            target.copy_(data)
        torch.testing.assert_close(getattr(module, name), target, rtol=0, atol=0)
        expected[name] = target
    assert loaded == {f"{prefix}.{name}" for name in source}
    return expected


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestGptOssExpertLoaderLayout(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def check_loads(self, changed):
        with torch.inference_mode():
            for ep_size in (1, 2, 4):
                for rank in range(4):
                    reset_context()
                    publish(
                        ServerArgs(
                            model_path="dummy",
                            device="cuda",
                            tp_size=4,
                            ep_size=ep_size,
                            moe_runner_backend="triton",
                        ),
                        role="test",
                        ranks=SpawnRanks(world_rank=rank),
                    )
                    for kind in ("mxfp4", "quark"):
                        for intermediate, original in (
                            ((384, None), (288, None), (384, 288))
                            if kind == "mxfp4"
                            else ((384, None), (512, None))
                        ):
                            model, _ = build_model(kind, intermediate, original)
                            for offset in (0, 11):
                                load_experts(
                                    model, kind, changed=changed, offset=offset
                                )

    def test_normal_down_projection_bias_uses_the_expert_rank(self):
        with torch.inference_mode():
            for rank in range(4):
                reset_context()
                publish(
                    ServerArgs(
                        model_path="dummy",
                        device="cuda",
                        tp_size=4,
                        moe_runner_backend="triton",
                    ),
                    role="test",
                    ranks=SpawnRanks(world_rank=rank),
                )
                model, module = build_model("unquantized")
                for changed in (False, True):
                    bias = values((4, 128), module.w2_weight_bias.dtype)
                    expected = bias.clone() if rank == 0 else torch.zeros_like(bias)
                    with loading_scope(changed):
                        model._load_normal_weights(
                            [("model.layers.0.mlp.experts.down_proj_bias", bias)],
                            is_nextn=False,
                            weight_name_mapping=None,
                        )
                    torch.testing.assert_close(
                        module.w2_weight_bias, expected, rtol=0, atol=0
                    )

    def test_native_loaders_after_scope_exit(self):
        self.check_loads(True)


def whole_block_blocks(intermediate, hidden, seed=1211):
    """One gpt-oss expert block, packed the way the checkpoint ships it."""
    generator = torch.Generator().manual_seed(seed)

    def packed(*shape):
        return torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8)

    def scales(*shape):
        return torch.randint(120, 135, shape, generator=generator, dtype=torch.uint8)

    return {
        "w13_weight": packed(4, 2 * intermediate, hidden // 2),
        "w13_weight_scale": scales(4, 2 * intermediate, hidden // 32),
        "w2_weight": packed(4, hidden, intermediate // 2),
        "w2_weight_scale": scales(4, hidden, intermediate // 32),
    }


@unittest.skipIf(torch.cuda.is_available(), "exercises the CPU weight layout")
class TestGptOssWholeBlockShard(CustomTestCase):
    """gpt-oss gives each TP rank whole 32-wide mxfp4 blocks, so a slice can be
    wider than intermediate_size / tp and used to overflow the weight buffers.
    """

    INTERMEDIATE, HIDDEN = 2880, 128

    def setUp(self):
        # Latched at import from the host.
        latch = patch.object(mxfp4_module, "_is_cpu", True)
        latch.start()
        self.addCleanup(latch.stop)

    def random_blocks(self):
        return whole_block_blocks(self.INTERMEDIATE, self.HIDDEN)

    def check_ranks(self, tp_size, shards):
        dequantize = mxfp4_module._dequant_mxfp4_to_bf16
        blocks = self.random_blocks()
        gates, ups, downs = [], [], []
        for rank, shard in enumerate(shards):
            with (
                get_context().override_server_args(
                    device="cpu", tp_size=tp_size, moe_runner_backend="triton"
                ),
                get_parallel().override(tp_rank=rank, moe_tp_rank=rank, moe_ep_rank=0),
            ):
                model, module = build_model("mxfp4", self.INTERMEDIATE, device="cpu")
                load_experts(model, "mxfp4", blocks=blocks)
            w13 = dequantize(module.w13_weight, module.w13_weight_scale)
            w2 = dequantize(module.w2_weight, module.w2_weight_scale)
            gate, up = w13[:, 0::2], w13[:, 1::2]
            gates.append(gate[:, :shard])
            ups.append(up[:, :shard])
            downs.append(w2[..., :shard])
            for tail in (gate[:, shard:], up[:, shard:], w2[..., shard:]):
                self.assertEqual(torch.count_nonzero(tail), 0)

        w13 = dequantize(blocks["w13_weight"], blocks["w13_weight_scale"])
        w2 = dequantize(blocks["w2_weight"], blocks["w2_weight_scale"])
        for ranks, full in (
            (torch.cat(gates, dim=1), w13[:, 0::2]),
            (torch.cat(ups, dim=1), w13[:, 1::2]),
            (torch.cat(downs, dim=-1), w2),
        ):
            torch.testing.assert_close(ranks, full, rtol=0, atol=0)

    def test_ranks_rebuild_the_checkpoint(self):
        # 1440 is already 45 whole blocks, so tp=2 never overflowed.
        for tp_size, shards in (
            (2, [1440] * 2),
            (4, [736] * 3 + [672]),
            (8, [384] * 7 + [192]),
        ):
            with self.subTest(tp_size=tp_size), torch.inference_mode():
                self.check_ranks(tp_size, shards)

    def test_empty_tail_ranks_rebuild_the_checkpoint(self):
        # 2880 / 16 = 180 -> 192 per rank, so ranks 0-14 are the whole
        # checkpoint and rank 15 is pure padding. 2880 / 32 = 90 -> 96, so
        # ranks 30 and 31 are pure padding. Sequential logical ranks, not a
        # distributed run.
        for tp_size, shards in (
            (16, [192] * 15 + [0]),
            (32, [96] * 30 + [0, 0]),
        ):
            with self.subTest(tp_size=tp_size), torch.inference_mode():
                self.check_ranks(tp_size, shards)


@unittest.skipIf(torch.cuda.is_available(), "exercises the CPU weight layout")
class TestGptOssCpuAmxShardFallback(CustomTestCase):
    """The CPU AMX packer takes w13 before it looks at w2, and gpt-oss tp=4
    gives w2 a packed K of 368 = 32 * 11.5, which its tile rejects. The whole
    block must then run on the native bf16 path.
    """

    INTERMEDIATE, HIDDEN, TOKENS = 2880, 128, 8

    def setUp(self):
        # Latched at import from the host.
        latch = patch.object(mxfp4_module, "_is_cpu", True)
        latch.start()
        self.addCleanup(latch.stop)

    def rank_scope(self, tp_size, rank):
        scope = ExitStack()
        scope.enter_context(
            get_context().override_server_args(
                device="cpu", tp_size=tp_size, moe_runner_backend="triton"
            )
        )
        scope.enter_context(
            get_parallel().override(tp_rank=rank, moe_tp_rank=rank, moe_ep_rank=0)
        )
        return scope

    def loaded_layer(self, blocks, dtype=torch.bfloat16):
        model, module = build_model(
            "mxfp4", self.INTERMEDIATE, device="cpu", dtype=dtype
        )
        load_experts(model, "mxfp4", blocks=blocks)
        self.assertIsInstance(module.quant_method, Mxfp4MoEMethod)
        return module

    @staticmethod
    def tiles(weight):
        # The packer's own tile gate. Expert weights are never the conv shape
        # that takes the other branch of it.
        return dim_is_supported(weight) and dtype_is_supported(weight)

    def process(self, module, *, amx, calls=None):
        packer = mxfp4_module._amx_process_weight_after_loading

        def spy(layer, names):
            if calls is not None:
                calls.append(tuple(names))
            return packer(layer, names)

        with (
            patch.object(mxfp4_module, "_is_cpu_amx_available", amx),
            patch.object(mxfp4_module, "_amx_process_weight_after_loading", spy),
        ):
            module.quant_method.process_weights_after_loading(module)

    def forward(self, module):
        hidden_states = torch.randn(
            self.TOKENS, self.HIDDEN, generator=torch.Generator().manual_seed(9)
        ).bfloat16()
        experts = torch.arange(self.TOKENS, dtype=torch.int32) % 4
        topk = StandardTopKOutput(
            torch.ones(self.TOKENS, 2),
            torch.stack((experts, (experts + 1) % 4), dim=1),
            torch.zeros(self.TOKENS, 4),
        )
        output = module.quant_method.apply(
            module,
            StandardDispatchOutput(
                hidden_states=hidden_states,
                hidden_states_scale=None,
                topk_output=topk,
            ),
        )
        return output.hidden_states.float()

    def test_tp4_down_projection_takes_the_whole_shard_to_bf16(self):
        blocks = whole_block_blocks(self.INTERMEDIATE, self.HIDDEN)
        shards = [736] * 3 + [672]
        gates, ups, downs, outputs = [], [], [], []
        with torch.inference_mode():
            with self.rank_scope(1, 0):
                module = self.loaded_layer(blocks)
                self.process(module, amx=False)
                reference = self.forward(module)
            for rank, shard in enumerate(shards):
                with self.rank_scope(4, rank):
                    module = self.loaded_layer(blocks)
                    # w13 is (4, 1472, 64); w2 is (4, 128, 368), so its packed K
                    # is 16 mod 32 and the tile rejects it.
                    self.assertTrue(self.tiles(module.w13_weight))
                    self.assertFalse(self.tiles(module.w2_weight))
                    calls = []
                    self.process(module, amx=True, calls=calls)
                    self.assertEqual(calls, [])
                    self.assertFalse(mxfp4_module.use_intel_amx_backend(module))
                    output = self.forward(module)
                self.assertEqual(module.w13_weight.dtype, torch.bfloat16)
                self.assertEqual(module.w2_weight.dtype, torch.bfloat16)
                self.assertFalse(hasattr(module, "w13_weight_scale"))
                gate, up = module.w13_weight[:, 0::2], module.w13_weight[:, 1::2]
                gates.append(gate[:, :shard])
                ups.append(up[:, :shard])
                downs.append(module.w2_weight[..., :shard])
                for tail in (
                    gate[:, shard:],
                    up[:, shard:],
                    module.w2_weight[..., shard:],
                ):
                    self.assertEqual(torch.count_nonzero(tail), 0)
                outputs.append(output)

        dequantize = mxfp4_module._dequant_mxfp4_to_bf16
        full_w13 = dequantize(blocks["w13_weight"], blocks["w13_weight_scale"])
        full_w2 = dequantize(blocks["w2_weight"], blocks["w2_weight_scale"])
        for ranks, full in (
            (torch.cat(gates, dim=1), full_w13[:, 0::2]),
            (torch.cat(ups, dim=1), full_w13[:, 1::2]),
            (torch.cat(downs, dim=-1), full_w2),
        ):
            torch.testing.assert_close(ranks, full, rtol=0, atol=0)
        torch.testing.assert_close(
            sum(outputs), reference, rtol=0, atol=0.02 * reference.abs().max().item()
        )

    def test_tp4_fallback_refuses_the_online_update(self):
        # A reload writes the checkpoint's packed e2m1 shards into the parameters
        # the fallback replaces, so the updater must refuse before any write.
        blocks = whole_block_blocks(self.INTERMEDIATE, self.HIDDEN)
        with torch.inference_mode(), self.rank_scope(4, 0):
            module = self.loaded_layer(blocks)
            self.assertIsNone(_unsupported_derived_weight_cache_error(module))
            self.process(module, amx=True)
            self.assertFalse(mxfp4_module.use_intel_amx_backend(module))
            self.assertIn(
                "dequantized fallback",
                _unsupported_derived_weight_cache_error(module),
            )

    def test_tp4_fallback_refuses_fp16(self):
        # tp=4 rejects w2's packed K of 368 on any host, and a legal MXFP4 weight
        # (E2M1 6 under an E8M0 scale byte of 141) is 98304, past the fp16 max,
        # so the fallback refuses fp16 instead of dequantizing the block to Inf.
        blocks = whole_block_blocks(self.INTERMEDIATE, self.HIDDEN)
        with torch.inference_mode(), self.rank_scope(4, 0):
            module = self.loaded_layer(blocks, dtype=torch.float16)
            self.assertTrue(self.tiles(module.w13_weight))
            self.assertFalse(self.tiles(module.w2_weight))
            calls = []
            with self.assertRaisesRegex(ValueError, "bfloat16"):
                self.process(module, amx=True, calls=calls)
            self.assertEqual(calls, [])

    def test_tp8_aligned_shard_still_reaches_the_amx_packer(self):
        # At TP8, w2 is (4, 128, 192), so its packed K is a multiple of 32.
        blocks = whole_block_blocks(self.INTERMEDIATE, self.HIDDEN)
        for rank in (0, 7):
            with (
                self.subTest(rank=rank),
                torch.inference_mode(),
                self.rank_scope(8, rank),
            ):
                module = self.loaded_layer(blocks)
                self.assertTrue(self.tiles(module.w13_weight))
                self.assertTrue(self.tiles(module.w2_weight))
                calls = []
                self.process(module, amx=True, calls=calls)
                # The pre-check must not reject an aligned shard: the packer is
                # still invoked with both projections, exactly as before. What
                # follows the call is host-dependent (an AMX host with the CPU
                # sgl_kernel keeps the packed uint8 layout), so it is not pinned
                # here; test_tp4_* covers the fallback state.
                self.assertEqual(calls, [("w13_weight", "w2_weight")])


if __name__ == "__main__":
    unittest.main()
