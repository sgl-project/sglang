import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.awq import AWQXPUConfig
from sglang.srt.layers.quantization.gptq import GPTQXPUConfig
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Method
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

PREFIX = "model.layers.0.mlp.experts"
GPTQ_CONFIG = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
}
AWQ_CONFIG = {
    "quant_method": "awq",
    "bits": 4,
    "group_size": 128,
    "zero_point": True,
}
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
EXPERTS, HIDDEN, INTERMEDIATE, TOP_K, GROUP = 4, 256, 384, 2, 128


def _pack_int32(values, bits, dim):
    per_word = 32 // bits
    moved = values.movedim(dim, -1).to(torch.int64)
    moved = moved.reshape(*moved.shape[:-1], -1, per_word)
    shifts = torch.arange(per_word, device=values.device) * bits
    packed = (moved << shifts).sum(-1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed)
    return packed.to(torch.int32).movedim(-1, dim)


def _checkpoint(fmt, out_features, in_features, device):
    groups = in_features // GROUP
    codes = torch.randint(0, 16, (in_features, out_features), device=device)
    scales = (torch.rand(groups, out_features, device=device) * 0.02 + 0.005).half()
    if fmt == "gptq_sym":
        stored = torch.full((groups, out_features), 7, device=device)
        zeros = stored + 1
    else:
        stored = torch.randint(0, 16, (groups, out_features), device=device)
        if fmt == "gptq":
            stored[:, 0::4] = 15
            zeros = (stored + 1) & 0xF
        else:
            zeros = stored
    dense = (codes - zeros.repeat_interleave(GROUP, 0)) * scales.to(
        torch.bfloat16
    ).float().repeat_interleave(GROUP, 0)
    if fmt == "awq":
        order = torch.tensor(AWQ_ORDER, device=device)
        qweight = _pack_int32(
            codes.view(in_features, -1, 8)[..., order].flatten(1), 4, 1
        )
        qzeros = _pack_int32(stored.view(groups, -1, 8)[..., order].flatten(1), 4, 1)
    else:
        qweight = _pack_int32(codes, 4, 0)
        qzeros = _pack_int32(stored, 4, 1)
    return {"qweight": qweight, "qzeros": qzeros, "scales": scales}, dense.T


@unittest.skipIf(not is_xpu(), "needs an Intel GPU")
class TestXPUGPTQAWQMoEForward(CustomTestCase):
    def _forward(self, config_cls, config, fmt, moe_tp_size=2):
        backends = [MoeRunnerBackend.TRITON]
        if moe_wna16._xpu_int4_moe_kernel_supported():
            backends.append(MoeRunnerBackend.AUTO)
        for backend in backends:
            with (
                self.subTest(backend=backend.value),
                mock.patch.object(
                    moe_wna16, "get_moe_runner_backend", return_value=backend
                ),
            ):
                self._forward_with_backend(
                    config_cls, config, fmt, moe_tp_size, backend
                )

    def _forward_with_backend(self, config_cls, config, fmt, moe_tp_size, backend):
        device = torch.device("xpu")
        torch.manual_seed(0)
        weights = {}
        for e in range(EXPERTS):
            for proj, (n, k) in (
                ("gate_proj", (INTERMEDIATE, HIDDEN)),
                ("up_proj", (INTERMEDIATE, HIDDEN)),
                ("down_proj", (HIDDEN, INTERMEDIATE)),
            ):
                weights[e, proj] = _checkpoint(fmt, n, k, device)

        tokens = 16
        x = torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16) * 0.5
        logits = torch.randn(tokens, EXPERTS, device=device)
        topk_weights, topk_ids = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)

        output = torch.zeros(tokens, HIDDEN, device=device)
        for rank in range(moe_tp_size):
            with (
                published_topology(tp_size=moe_tp_size, ranks=dict(world_rank=rank)),
                get_parallel().override(
                    tp_group=SimpleNamespace(world_size=moe_tp_size, device=device)
                ),
            ):
                with torch.device(device):
                    layer = FusedMoE(
                        num_experts=EXPERTS,
                        hidden_size=HIDDEN,
                        intermediate_size=INTERMEDIATE,
                        layer_id=0,
                        top_k=TOP_K,
                        params_dtype=torch.bfloat16,
                        quant_config=config_cls.from_config(config),
                        prefix=PREFIX,
                    )
                self.assertIsInstance(layer.quant_method, MoeWNA16Method)
                for (e, proj), (tensors, _) in weights.items():
                    weight, shard_id = {
                        "gate_proj": ("w13", "w1"),
                        "up_proj": ("w13", "w3"),
                        "down_proj": ("w2", "w2"),
                    }[proj]
                    for suffix, tensor in tensors.items():
                        param = getattr(layer, f"{weight}_{suffix}")
                        param.weight_loader(
                            param,
                            tensor,
                            f"{PREFIX}.{weight}_{suffix}",
                            shard_id=shard_id,
                            expert_id=e,
                        )
                layer.quant_method.process_weights_after_loading(layer)
                self.assertEqual(
                    layer._xpu_int4_native, backend == MoeRunnerBackend.AUTO
                )
                dispatch_output = StandardDispatchOutput(
                    hidden_states=x.clone(),
                    hidden_states_scale=None,
                    topk_output=StandardTopKOutput(
                        topk_weights, topk_ids.to(torch.int32), logits
                    ),
                )
                output += layer.quant_method.apply(
                    layer, dispatch_output
                ).hidden_states.float()

        expected = torch.zeros(tokens, HIDDEN, device=device)
        for t in range(tokens):
            for j in range(TOP_K):
                e = int(topk_ids[t, j])
                gate = weights[e, "gate_proj"][1] @ x[t].float()
                up = weights[e, "up_proj"][1] @ x[t].float()
                down = weights[e, "down_proj"][1] @ (F.silu(gate) * up)
                expected[t] += float(topk_weights[t, j]) * down
        error = (output - expected).norm() / expected.norm()
        self.assertLess(float(error), 2e-2)

    def test_gptq_v1_zero_points_wrap(self):
        self._forward(GPTQXPUConfig, {**GPTQ_CONFIG, "sym": False}, "gptq")

    def test_gptq_v2_zero_points(self):
        config = {**GPTQ_CONFIG, "sym": False, "checkpoint_format": "gptq_v2"}
        self._forward(GPTQXPUConfig, config, "gptq_v2")

    def test_gptq_symmetric(self):
        self._forward(GPTQXPUConfig, GPTQ_CONFIG, "gptq_sym")

    def test_awq(self):
        self._forward(AWQXPUConfig, AWQ_CONFIG, "awq")

    def test_without_moe_tensor_parallel(self):
        self._forward(GPTQXPUConfig, {**GPTQ_CONFIG, "sym": False}, "gptq", 1)


if __name__ == "__main__":
    unittest.main()
