"""Online FP8 linear layers on XPU (``--quantization fp8`` on an unquantized checkpoint)
quantize each weight while it loads (``XPUOnlineFp8LinearMethod`` in
``hardware_backend/xpu/quantization/fp8_online_linear.py``). The result must be bitwise
identical to the path without it (``Fp8LinearMethod``): load the weight in the
checkpoint dtype and quantize it after loading."""

import tempfile
import unittest
from unittest import mock

import torch
from transformers import DeepseekV2Config, Qwen2Config

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hardware_backend.xpu.quantization.fp8_online_linear import (
    XPUOnlineFp8LinearMethod,
)
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.model_loader.loader import _get_quantization_config
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
HIDDEN = 256
INTER = 384
HEADS, KV_HEADS, HEAD_DIM = 4, 2, 64
FP8_MODULE = "sglang.srt.layers.quantization.fp8"
ONLINE_MODULE = "sglang.srt.hardware_backend.xpu.quantization.fp8_online_linear"
BF16 = torch.bfloat16
ONLINE = Fp8Config(is_checkpoint_fp8_serialized=False)


def _rand(*shape, seed=0, mag=0.02):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=gen) * mag).to(torch.bfloat16)


def _checkpoint(seed=0):
    """BF16 checkpoint tensors, a different magnitude per shard so a misplaced shard
    or scale is visible."""
    q, k, v = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    return {
        "q": _rand(q, HIDDEN, seed=seed, mag=0.01),
        "k": _rand(k, HIDDEN, seed=seed + 1, mag=0.02),
        "v": _rand(v, HIDDEN, seed=seed + 2, mag=0.03),
        "gate": _rand(INTER, HIDDEN, seed=seed + 3, mag=0.04),
        "up": _rand(INTER, HIDDEN, seed=seed + 4, mag=0.05),
        "down": _rand(HIDDEN, INTER, seed=seed + 5, mag=0.06),
        "proj": _rand(HIDDEN, HIDDEN, seed=seed + 6, mag=0.07),
    }


def _layer(kind):
    """The layer, built through its constructor with the online FP8 config, on XPU."""
    with torch.device(DEV):
        if kind == "qkv":
            return QKVParallelLinear(
                HIDDEN,
                HEAD_DIM,
                HEADS,
                KV_HEADS,
                bias=False,
                params_dtype=BF16,
                quant_config=ONLINE,
            )
        if kind == "gate_up":
            return MergedColumnParallelLinear(
                HIDDEN,
                [INTER, INTER],
                bias=False,
                params_dtype=BF16,
                quant_config=ONLINE,
            )
        if kind == "down":
            return RowParallelLinear(
                INTER, HIDDEN, bias=False, params_dtype=BF16, quant_config=ONLINE
            )
        return ReplicatedLinear(
            HIDDEN, HIDDEN, bias=False, params_dtype=BF16, quant_config=ONLINE
        )


def _reference_layer(kind):
    """The same layer with Fp8LinearMethod, which loads the weight in the
    checkpoint dtype and quantizes it after loading."""
    with mock.patch(f"{ONLINE_MODULE}.XPUOnlineFp8LinearMethod", Fp8LinearMethod):
        layer = _layer(kind)
    assert type(layer.quant_method) is Fp8LinearMethod
    return layer


# What a model's load_weights passes to each weight_loader, in checkpoint order.
LOADS = {
    "qkv": [("q", "q"), ("k", "k"), ("v", "v")],
    "qkv_reversed": [("v", "v"), ("q", "q"), ("k", "k")],
    "qkv_fused": [(("q", "k", "v"), None)],
    "gate_up": [("gate", 0), ("up", 1)],
    "gate_up_reversed": [("up", 1), ("gate", 0)],
    "gate_up_fused": [(("gate", "up"), None)],
    "down": [("down", None)],
    "proj": [("proj", None)],
}
KIND = {
    "qkv": "qkv",
    "qkv_reversed": "qkv",
    "qkv_fused": "qkv",
    "gate_up": "gate_up",
    "gate_up_reversed": "gate_up",
    "gate_up_fused": "gate_up",
    "down": "down",
    "proj": "proj",
}


def _load(layer, loads, ckpt, upto=None):
    param = dict(layer.named_parameters())["weight"]
    for i, (names, shard_id) in enumerate(loads):
        if upto is not None and i >= upto:
            break
        if isinstance(names, tuple):
            tensor = torch.cat([ckpt[n] for n in names])
        else:
            tensor = ckpt[names]
        args = () if shard_id is None else (shard_id,)
        param.weight_loader(param, tensor.to(DEV), *args)
        # A model looks its parameters up once; the loader must not need a fresh one.


def _process(layer):
    layer.quant_method.process_weights_after_loading(layer)


@unittest.skipUnless(is_xpu(), "needs an XPU device")
class TestXpuOnlineFp8Linear(CustomTestCase):
    def setUp(self):
        load_format = mock.patch(f"{ONLINE_MODULE}._load_format", return_value="auto")
        self.load_format = load_format.start()
        self.addCleanup(load_format.stop)
        self._publish(1, 0)
        self.addCleanup(reset_context)

    def _publish(self, tp_size, tp_rank, **server_args):
        reset_context()
        publish(
            ServerArgs(model_path="dummy", device=DEV, tp_size=tp_size, **server_args),
            role="test",
            ranks=SpawnRanks(world_rank=tp_rank),
        )

    def assertSameWeights(self, layer, ref):
        for attr in ("weight", "weight_scale"):
            got, want = getattr(layer, attr), getattr(ref, attr)
            self.assertEqual(got.shape, want.shape, attr)
            self.assertEqual(got.dtype, want.dtype, attr)
            self.assertEqual(got.stride(), want.stride(), attr)
            if got.dtype == torch.float32:
                self.assertTrue(torch.equal(got, want), attr)
            else:
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), want.view(torch.uint8)), attr
                )
        self.assertIsNone(layer.input_scale)
        self.assertEqual(
            layer.quant_method.use_per_token_if_dynamic,
            ref.quant_method.use_per_token_if_dynamic,
        )
        # Both run the same GEMM (W8A16 or scaled_mm).
        self.assertEqual(
            getattr(layer, "xpu_fp8_w8a16", None), getattr(ref, "xpu_fp8_w8a16", None)
        )

    def test_bitwise_identical_to_quantizing_after_loading(self):
        ckpt = _checkpoint()
        x = _rand(5, HIDDEN, seed=9).to(DEV)
        for tp_size, tp_rank in ((1, 0), (2, 0), (2, 1)):
            for name, loads in LOADS.items():
                with self.subTest(tp_size=tp_size, tp_rank=tp_rank, loads=name):
                    self._publish(tp_size, tp_rank)
                    ref = _reference_layer(KIND[name])
                    _load(ref, loads, ckpt)
                    self.assertEqual(ref.weight.dtype, torch.bfloat16)
                    _process(ref)

                    layer = _layer(KIND[name])
                    self.assertIsInstance(layer.quant_method, XPUOnlineFp8LinearMethod)
                    self.assertTrue(layer.weight.is_meta)
                    _load(layer, loads, ckpt)
                    # Quantized as soon as this rank's copy is complete.
                    self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                    _process(layer)
                    self.assertSameWeights(layer, ref)
                    if KIND[name] != "down":
                        torch.testing.assert_close(
                            layer(x)[0], ref(x)[0], atol=0, rtol=0
                        )

    def test_layers_hold_no_weight_memory_until_they_load(self):
        torch.xpu.synchronize()
        before = torch.xpu.memory_allocated()
        layers = [_layer("gate_up") for _ in range(8)]
        torch.xpu.synchronize()
        self.assertLess(torch.xpu.memory_allocated() - before, 1 << 20)
        ckpt = _checkpoint()
        _load(layers[0], LOADS["gate_up"], ckpt)
        torch.xpu.synchronize()
        # One FP8 weight (1 byte per element) plus its per-channel scales.
        fp8_bytes = 2 * INTER * HIDDEN + 2 * INTER * 4
        self.assertLessEqual(torch.xpu.memory_allocated() - before, fp8_bytes + 4096)

    def test_reload_quantizes_again(self):
        first, second = _checkpoint(seed=0), _checkpoint(seed=100)
        ref = _reference_layer("qkv")
        _load(ref, LOADS["qkv"], second)
        _process(ref)
        layer = _layer("qkv")
        _load(layer, LOADS["qkv"], first)
        _process(layer)
        _load(layer, LOADS["qkv"], second)
        _process(layer)
        self.assertSameWeights(layer, ref)

    def test_incomplete_weight_is_quantized_after_loading(self):
        ckpt = _checkpoint()
        ref = _reference_layer("gate_up")
        _load(ref, LOADS["gate_up"], ckpt, upto=1)
        layer = _layer("gate_up")
        _load(layer, LOADS["gate_up"], ckpt, upto=1)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        # The unloaded half of the reference is uninitialized memory; give both the
        # same contents there.
        ref.weight.data[INTER:] = layer.weight.data[INTER:]
        _process(ref)
        _process(layer)
        self.assertSameWeights(layer, ref)

    def test_never_loaded_weight_is_materialized(self):
        layer = _layer("proj")
        _process(layer)
        self.assertEqual(layer.weight.device.type, DEV)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(layer.weight.shape), (HIDDEN, HIDDEN))

    def test_processing_twice_is_a_no_op(self):
        ckpt = _checkpoint()
        ref = _reference_layer("proj")
        _load(ref, LOADS["proj"], ckpt)
        _process(ref)
        layer = _layer("proj")  # square: shape alone cannot tell the layouts apart
        _load(layer, LOADS["proj"], ckpt)
        _process(layer)
        _process(layer)
        self.assertSameWeights(layer, ref)

    def test_falls_back_where_parameters_are_touched_before_loading(self):
        ckpt = _checkpoint()
        ref = _reference_layer("gate_up")
        _load(ref, LOADS["gate_up"], ckpt)
        _process(ref)
        cases = {
            "dummy load format": dict(load_format="dummy"),
            "cpu offload": dict(server_args=dict(cpu_offload_gb=1)),
            "layer built off the XPU": dict(device="cpu"),
        }
        for case, opts in cases.items():
            with self.subTest(case=case):
                self._publish(1, 0, **opts.get("server_args", {}))
                self.load_format.return_value = opts.get("load_format", "auto")
                device = opts.get("device", DEV)
                with torch.device(device):
                    layer = MergedColumnParallelLinear(
                        HIDDEN,
                        [INTER, INTER],
                        bias=False,
                        params_dtype=BF16,
                        quant_config=ONLINE,
                    )
                self.assertFalse(getattr(layer, "xpu_online_fp8_linear", False))
                self.assertFalse(layer.weight.is_meta)
                self.assertEqual(layer.weight.device.type, device)
                layer.to(DEV)
                _load(layer, LOADS["gate_up"], ckpt)
                _process(layer)
                self.assertSameWeights(layer, ref)
        self.load_format.return_value = "auto"

    def test_selected_only_for_online_fp8_on_xpu(self):
        layer = _layer("proj")
        self.assertIsInstance(layer.quant_method, XPUOnlineFp8LinearMethod)
        for config in (
            Fp8Config(is_checkpoint_fp8_serialized=True),
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]),
        ):
            with self.subTest(config=config):
                with torch.device(DEV):
                    other = ReplicatedLinear(
                        HIDDEN,
                        HIDDEN,
                        bias=False,
                        params_dtype=BF16,
                        quant_config=config,
                    )
                self.assertIs(type(other.quant_method), Fp8LinearMethod)
        with mock.patch(f"{FP8_MODULE}._is_xpu", False), torch.device(DEV):
            off_xpu = ReplicatedLinear(
                HIDDEN, HIDDEN, bias=False, params_dtype=BF16, quant_config=ONLINE
            )
        self.assertIs(type(off_xpu.quant_method), Fp8LinearMethod)
        # A model whose post_load_weights reads the checkpoint weights (MLA
        # kv_b_proj absorption) keeps quantizing after loading.
        after_load = Fp8Config(is_checkpoint_fp8_serialized=False)
        after_load.model_post_load_weights = True
        with torch.device(DEV):
            kv_b_proj = ReplicatedLinear(
                HIDDEN, HIDDEN, bias=False, params_dtype=BF16, quant_config=after_load
            )
        self.assertIs(type(kv_b_proj.quant_method), Fp8LinearMethod)
        # MLA kv_b_proj is absorbed from the checkpoint weight, in post_load_weights
        # or (MiniCPM3, the DeepSeek loader) inside load_weights.
        with torch.device(DEV):
            mla = ReplicatedLinear(
                HIDDEN,
                HIDDEN,
                bias=False,
                params_dtype=BF16,
                quant_config=ONLINE,
                prefix="model.layers.0.self_attn.kv_b_proj",
            )
        self.assertIs(type(mla.quant_method), Fp8LinearMethod)

    def test_loader_flags_models_with_post_load_weights(self):
        # The loader sets model_post_load_weights from the model class: MLA models
        # (DeepseekV2 and the models built on it) define post_load_weights.
        for config_cls, arch, expected in (
            (DeepseekV2Config, "DeepseekV2ForCausalLM", True),
            (Qwen2Config, "Qwen2ForCausalLM", False),
        ):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as path:
                config_cls(
                    num_hidden_layers=1,
                    hidden_size=256,
                    intermediate_size=512,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    vocab_size=1024,
                    architectures=[arch],
                    torch_dtype="bfloat16",
                ).save_pretrained(path)
                server_args = ServerArgs(
                    model_path=path, device=DEV, quantization="fp8"
                )
                reset_context()
                publish(server_args, role="test", ranks=SpawnRanks(world_rank=0))
                quant_config = _get_quantization_config(
                    ModelConfig.from_server_args(server_args), LoadConfig()
                )
                self.assertIsInstance(quant_config, Fp8Config)
                self.assertIs(quant_config.model_post_load_weights, expected)


if __name__ == "__main__":
    unittest.main()
