"""Online FP8 MoE on XPU (``--quantization fp8`` on an unquantized checkpoint) quantizes each
of w13 / w2 while it loads, one layer at a time
(``XPUOnlineFp8MoEMethod`` in ``hardware_backend/xpu/quantization/fp8_online_moe.py``).
The result must be bitwise identical to the path every other platform takes
(``Fp8MoEMethod``): load the experts in the checkpoint dtype and quantize them after
loading."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.xpu.quantization.fp8_online_moe import (
    XPUOnlineFp8MoEMethod,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import requires_global_experts
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")

DEV = "xpu"
HIDDEN = 256
INTERMEDIATE = 384
NUM_EXPERTS = 4
SHARD_DIM = {"w1": 0, "w3": 0, "w2": 1}
FP8_MODULE = "sglang.srt.layers.quantization.fp8"
ONLINE_MODULE = "sglang.srt.hardware_backend.xpu.quantization.fp8_online_moe"


class _StubFusedMoE(torch.nn.Module):
    """Only the surface create_weights and the loader's narrowing helpers touch. The
    narrowing helpers are the real ones."""

    _load_model_weight_or_group_weight_scale = (
        FusedMoE._load_model_weight_or_group_weight_scale
    )
    _load_w13 = FusedMoE._load_w13
    _load_w2 = FusedMoE._load_w2
    _weight_loader_expert_ids = FusedMoE._weight_loader_expert_ids
    _map_global_expert_id_to_local_expert_id = (
        FusedMoE._map_global_expert_id_to_local_expert_id
    )
    # use_weight_loader_fused=True (GptOss, Inkling): a whole w13 / w2, no expert_id.
    weight_loader_fused = FusedMoE.weight_loader_fused

    quant_config = None
    scheme = None
    use_flashinfer_trtllm_moe = False
    use_padded_loading = False
    use_presharded_weights = False
    uses_expert_location = False
    _has_fused_shared = False

    def __init__(self, tp_size: int, tp_rank: int, ep_size: int = 1, ep_rank: int = 0):
        super().__init__()
        self.moe_tp_size = tp_size
        self.moe_tp_rank = tp_rank
        # weight_loader_fused narrows fused [E_global, ...] checkpoints under EP (#57228).
        self.moe_ep_size = ep_size
        self.moe_ep_rank = ep_rank
        self.num_local_experts = NUM_EXPERTS
        self._num_local_routed = NUM_EXPERTS
        self._num_global_routed = NUM_EXPERTS * ep_size
        self._expert_storage_rank = ep_rank
        self.moe_runner_config = SimpleNamespace(is_gated=True)

    def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id):
        """FusedMoE.weight_loader: global -> local expert (EP), then TP narrowing."""
        for local_expert_id in self._weight_loader_expert_ids(
            expert_id, require_global_experts=requires_global_experts(param)
        ):
            self._load_model_weight_or_group_weight_scale(
                shard_dim=SHARD_DIM[shard_id],
                expert_data=param.data[local_expert_id],
                shard_id=shard_id,
                loaded_weight=loaded_weight,
            )


def _checkpoint(num_experts=NUM_EXPERTS):
    """Per-expert gate / up / down in BF16, with a different magnitude per expert so a
    scale stored into the wrong expert is visible."""
    gen = torch.Generator().manual_seed(0)
    experts = []
    for e in range(num_experts):
        mag = 0.01 * (e + 1)

        def rand(*shape):
            return (torch.randn(*shape, generator=gen) * mag).to(torch.bfloat16)

        experts.append(
            {
                "w1": rand(INTERMEDIATE, HIDDEN),
                "w3": rand(INTERMEDIATE, HIDDEN),
                "w2": rand(HIDDEN, INTERMEDIATE),
            }
        )
    return experts


def _make(tp_size, tp_rank, xpu=True, ep_size=1, ep_rank=0, fused=False):
    """A layer as create_weights leaves it: ``XPUOnlineFp8MoEMethod``, or with
    ``xpu=False`` the ``Fp8MoEMethod`` every other platform uses. ``fused`` binds
    ``FusedMoE.weight_loader_fused`` as FusedMoE does for use_weight_loader_fused."""
    cls = XPUOnlineFp8MoEMethod if xpu else Fp8MoEMethod
    method = cls(Fp8Config(is_checkpoint_fp8_serialized=False))
    layer = _StubFusedMoE(tp_size, tp_rank, ep_size, ep_rank)
    layer.quant_method = method
    with torch.device(DEV):
        method.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE // tp_size,
            params_dtype=torch.bfloat16,
            weight_loader=layer.weight_loader_fused if fused else layer.weight_loader,
        )
    return method, layer


def _load(layer, order, ckpt):
    """What a model's load_weights does: look the parameters up once, then call each
    one's weight_loader."""
    params = dict(layer.named_parameters())
    for e, shard_id in order:
        name = "w2_weight" if shard_id == "w2" else "w13_weight"
        param = params[name]
        param.weight_loader(param, ckpt[e][shard_id], name, shard_id, e)


def _load_fused(layer, ckpt):
    """GptOss-style load_weights: one [E, 2I, H] gate_up and one [E, H, I] down
    tensor, through each parameter's weight_loader without an expert_id."""
    w13 = torch.stack([torch.cat([e["w1"], e["w3"]]) for e in ckpt])
    w2 = torch.stack([e["w2"] for e in ckpt])
    params = dict(layer.named_parameters())
    for name, shard_id, tensor in (("w13_weight", "w13", w13), ("w2_weight", "w2", w2)):
        params[name].weight_loader(params[name], tensor, name, shard_id)


def _process(method, layer):
    method.process_weights_after_loading(layer)


# Qwen3.5 / Qwen3.6 fused checkpoints: every expert's gate, then every expert's up,
# then every down. Per-expert checkpoints: gate, up, down of one expert at a time.
ORDERS = {
    "fused": [(e, s) for s in ("w1", "w3", "w2") for e in range(NUM_EXPERTS)],
    "per_expert": [(e, s) for e in range(NUM_EXPERTS) for s in ("w3", "w2", "w1")],
}


class _NoMoeRunnerBackend:
    # Answers False to every MoeRunnerBackend.is_*() predicate, including future ones.
    def __getattr__(self, name):
        if name.startswith("is_"):
            return lambda: False
        raise AttributeError(name)


class _BackendMocked(CustomTestCase):
    def setUp(self):
        backend = mock.patch(
            f"{FP8_MODULE}.get_moe_runner_backend",
            return_value=_NoMoeRunnerBackend(),
        )
        backend.start()
        self.addCleanup(backend.stop)
        load_format = mock.patch(f"{ONLINE_MODULE}._load_format", return_value="auto")
        self.load_format = load_format.start()
        self.addCleanup(load_format.stop)


@unittest.skipUnless(is_xpu(), "needs an XPU device")
class TestXpuOnlineFp8MoE(_BackendMocked):
    def assertSameWeights(self, layer, ref):
        for attr in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            got, want = getattr(layer, attr), getattr(ref, attr)
            self.assertEqual(got.shape, want.shape, attr)
            self.assertEqual(got.dtype, want.dtype, attr)
            if got.dtype == torch.float32:
                self.assertTrue(torch.equal(got, want), attr)
            else:
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), want.view(torch.uint8)), attr
                )

    def test_bitwise_identical_to_quantizing_after_loading(self):
        ckpt = _checkpoint()
        for tp_size, tp_rank in ((1, 0), (2, 0), (2, 1)):
            for order_name, order in ORDERS.items():
                with self.subTest(tp_size=tp_size, tp_rank=tp_rank, order=order_name):
                    ref_method, ref = _make(tp_size, tp_rank, xpu=False)
                    _load(ref, order, ckpt)
                    self.assertEqual(ref.w13_weight.dtype, torch.bfloat16)
                    _process(ref_method, ref)

                    method, layer = _make(tp_size, tp_rank)
                    self.assertTrue(layer.w13_weight.is_meta)
                    _load(layer, order, ckpt)
                    # Quantized by the loader, before process_weights_after_loading.
                    self.assertEqual(layer.w13_weight.dtype, ref.w13_weight.dtype)
                    self.assertEqual(layer.w2_weight.dtype, ref.w2_weight.dtype)
                    _process(method, layer)

                    self.assertSameWeights(layer, ref)
                    # Distinct per-expert scales, so a swapped expert would fail above.
                    self.assertEqual(
                        layer.w2_weight_scale.unique().numel(), NUM_EXPERTS
                    )

    def test_reload_quantizes_again(self):
        ckpt = _checkpoint()
        method, layer = _make(1, 0)
        _load(layer, ORDERS["per_expert"], ckpt)
        _process(method, layer)
        first = layer.w13_weight.clone()
        # A weight update looks the (now FP8) parameters up again and reloads them.
        _load(layer, ORDERS["fused"], ckpt)
        _process(method, layer)
        self.assertTrue(
            torch.equal(layer.w13_weight.view(torch.uint8), first.view(torch.uint8))
        )

    def test_incomplete_weight_is_quantized_after_loading(self):
        ckpt = _checkpoint()
        order = [o for o in ORDERS["per_expert"] if o != (2, "w3")]
        method, layer = _make(1, 0)
        _load(layer, order, ckpt)
        self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)
        _process(method, layer)
        self.assertNotEqual(layer.w13_weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (NUM_EXPERTS,))

    def test_ep_nonlocal_experts_after_local_loading(self):
        # EP=2: this rank holds global experts [ep_rank * 4, ep_rank * 4 + 4). The
        # checkpoint also delivers the other rank's experts, here after every local
        # weight is complete and quantized; they must not start a reload.
        ckpt = _checkpoint(2 * NUM_EXPERTS)
        for ep_rank in (0, 1):
            local = range(ep_rank * NUM_EXPERTS, (ep_rank + 1) * NUM_EXPERTS)
            nonlocal_ = [e for e in range(2 * NUM_EXPERTS) if e not in local]
            order = [(e, s) for e in local for s in ("w1", "w3", "w2")]
            order += [(e, s) for e in nonlocal_ for s in ("w1", "w3", "w2")]
            with self.subTest(ep_rank=ep_rank):
                ref_method, ref = _make(1, 0, xpu=False, ep_size=2, ep_rank=ep_rank)
                _load(ref, order, ckpt)
                _process(ref_method, ref)

                method, layer = _make(1, 0, ep_size=2, ep_rank=ep_rank)
                _load(layer, order[: 3 * NUM_EXPERTS], ckpt)
                quantized = {n: getattr(layer, n) for n in ("w13_weight", "w2_weight")}
                self.assertEqual(layer.w13_weight.dtype, ref.w13_weight.dtype)
                _load(layer, order[3 * NUM_EXPERTS :], ckpt)
                for n, param in quantized.items():
                    self.assertIs(getattr(layer, n), param, n)
                _process(method, layer)
                self.assertSameWeights(layer, ref)

    def test_fused_weight_loader(self):
        # use_weight_loader_fused=True: FusedMoE.weight_loader_fused takes no expert_id.
        ckpt = _checkpoint()
        for tp_size, tp_rank in ((1, 0), (2, 0), (2, 1)):
            with self.subTest(tp_size=tp_size, tp_rank=tp_rank):
                ref_method, ref = _make(tp_size, tp_rank, xpu=False, fused=True)
                _load_fused(ref, ckpt)
                _process(ref_method, ref)

                method, layer = _make(tp_size, tp_rank, fused=True)
                self.assertTrue(layer.w13_weight.is_meta)
                _load_fused(layer, ckpt)
                self.assertEqual(layer.w13_weight.dtype, ref.w13_weight.dtype)
                self.assertEqual(layer.w2_weight.dtype, ref.w2_weight.dtype)
                _process(method, layer)
                self.assertSameWeights(layer, ref)

    def test_dummy_load_format(self):
        # DummyModelLoader: initialize_dummy_weights(model), then
        # process_weights_after_loading; the experts must be allocated for the first.
        self.load_format.return_value = "dummy"
        ref_method, ref = _make(1, 0, xpu=False)
        method, layer = _make(1, 0)
        self.assertFalse(getattr(layer, "xpu_online_fp8_moe", False))
        self.assertFalse(layer.w13_weight.is_meta)
        for m, l in ((ref_method, ref), (method, layer)):
            initialize_dummy_weights(l)
            _process(m, l)
        self.assertSameWeights(layer, ref)

    def test_never_loaded_weight_is_materialized(self):
        # The checkpoint never delivers this layer's experts.
        method, layer = _make(1, 0)
        _process(method, layer)
        for name in ("w13_weight", "w2_weight"):
            self.assertFalse(getattr(layer, name).is_meta, name)
        self.assertTrue(torch.isfinite(layer.w13_weight_scale).all())


def _quant_method(config, xpu):
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    with mock.patch(f"{FP8_MODULE}._is_xpu", xpu):
        return config.get_quant_method(layer, prefix="model.layers.0.mlp.experts")


@unittest.skipUnless(is_xpu(), "needs an XPU device")
class TestQuantMethodSelection(_BackendMocked):
    def test_xpu_online_checkpoint(self):
        method = _quant_method(Fp8Config(is_checkpoint_fp8_serialized=False), True)
        self.assertIs(type(method), XPUOnlineFp8MoEMethod)

    def test_fp8_checkpoint_and_other_platforms_unchanged(self):
        for serialized, xpu in ((True, True), (False, False), (True, False)):
            with self.subTest(serialized=serialized, xpu=xpu):
                config = Fp8Config(is_checkpoint_fp8_serialized=serialized)
                self.assertIs(type(_quant_method(config, xpu)), Fp8MoEMethod)

    def test_fp8_moe_method_loads_in_checkpoint_dtype(self):
        _, layer = _make(1, 0, xpu=False)
        self.assertFalse(getattr(layer, "xpu_online_fp8_moe", False))
        self.assertFalse(layer.w13_weight.is_meta)
        self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)
        self.assertEqual(layer.w13_weight.weight_loader, layer.weight_loader)


if __name__ == "__main__":
    unittest.main()
