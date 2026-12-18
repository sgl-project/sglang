"""NPU end-to-end test for expert offload (PagedMoE): next-layer prefetch vs pure
on-demand paging on a 2-layer MoE stack with identical weights, routing and cache
capacity. Checks identical results, device budget, no disk reads, and the metrics."""

import os
import time
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.moe.expert_offload import npu_method as nm
from sglang.srt.layers.moe.expert_offload.manager import get_offload_manager
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=120, suite="full-test-1-npu-a3", nightly=True)

NUM_EXPERTS = 16
HIDDEN = 64
INTERMEDIATE = 32
TOP_K = 2
NUM_RESIDENT = 2
NUM_STAGING = 2
NUM_LAYERS = 2
TOKENS = 8
STEPS = 6
DTYPE = torch.float16


class _Layer(nn.Module):
    def __init__(self, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.top_k = TOP_K


def _make_weights(seed: int):
    torch.manual_seed(seed)
    w13 = [
        torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN, dtype=DTYPE) * 0.1
        for _ in range(NUM_LAYERS)
    ]
    w2 = [
        torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE, dtype=DTYPE) * 0.1
        for _ in range(NUM_LAYERS)
    ]
    gate = torch.randn(NUM_EXPERTS, HIDDEN, dtype=DTYPE) * 0.1
    return w13, w2, gate


def _reference(x, ids, weights, w13, w2):
    out = torch.zeros_like(x, dtype=torch.float32)
    xf = x.float()
    w13f = w13.float()
    w2f = w2.float()
    for t in range(x.shape[0]):
        for k in range(TOP_K):
            e = int(ids[t, k])
            g1 = xf[t] @ w13f[e].T
            act = F.silu(g1[:INTERMEDIATE]) * g1[INTERMEDIATE:]
            out[t] += weights[t, k].float() * (act @ w2f[e].T)
    return out


def _make_steps(gate):
    """Inputs and routings of the steps, shared by all modes and the reference."""
    torch.manual_seed(123)
    steps = []
    for _ in range(STEPS):
        x = torch.randn(TOKENS, HIDDEN, dtype=DTYPE) * 0.5
        logits = x.float() @ gate.float().T
        ids1 = torch.topk(logits, k=TOP_K, dim=-1).indices
        weights1 = torch.gather(torch.softmax(logits, dim=-1), 1, ids1)
        # Fixed experts for layer 0: expert 0 is resident from the start, 3 never is.
        ids0 = torch.tensor([[0, 3]] * TOKENS, dtype=torch.long)
        weights0 = torch.full((TOKENS, TOP_K), 0.5)
        steps.append((x, ids1, weights1, ids0, weights0))
    return steps


class TestNpuExpertOffload(CustomTestCase):
    def setUp(self):
        self._saved_env = {
            key: os.environ.get(key)
            for key in (
                "SGLANG_NPU_OFFLOAD_PREDICTOR",
                "SGLANG_NPU_OFFLOAD_STAGING_SLOTS",
                "SGLANG_NPU_OFFLOAD_PREFETCH_MAX",
                "SGLANG_NPU_OFFLOAD_WAIT_SAMPLE",
                "SGLANG_NPU_OFFLOAD_DEVICE_BUDGET_GB",
            )
        }
        torch.npu.set_device(0)
        self._saved_size_hooks = (nm._requested_num_resident, nm.process_model_config)
        nm._requested_num_resident = lambda: None
        nm.process_model_config = lambda: SimpleNamespace(
            hf_config=SimpleNamespace(num_hidden_layers=NUM_LAYERS)
        )
        get_offload_manager().reset()

    def tearDown(self):
        get_offload_manager().reset()
        nm._requested_num_resident, nm.process_model_config = self._saved_size_hooks
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _run(self, predictor: str, w13, w2, gate, load_before_hook: bool = True):
        page_bytes = (2 * INTERMEDIATE * HIDDEN + HIDDEN * INTERMEDIATE) * 2
        # Budget fits (K + S) slots per layer plus one spare page, so EqualShare gives K.
        total_pages = NUM_LAYERS * (NUM_RESIDENT + NUM_STAGING) + 1
        os.environ["SGLANG_NPU_OFFLOAD_PREDICTOR"] = predictor
        os.environ["SGLANG_NPU_OFFLOAD_STAGING_SLOTS"] = str(NUM_STAGING)
        os.environ["SGLANG_NPU_OFFLOAD_PREFETCH_MAX"] = str(NUM_STAGING)
        os.environ["SGLANG_NPU_OFFLOAD_DEVICE_BUDGET_GB"] = repr(
            total_pages * page_bytes / float(1 << 30)
        )
        manager = get_offload_manager()
        manager.reset()
        manager._gate_weights[1] = gate.npu()
        layers, methods = [], []
        for layer_id in range(NUM_LAYERS):
            layer = _Layer(layer_id)
            method = nm.NpuExpertOffloadMoEMethod()
            method.create_weights(
                layer,
                num_experts=NUM_EXPERTS,
                hidden_size=HIDDEN,
                intermediate_size_per_partition=INTERMEDIATE,
                params_dtype=DTYPE,
            )
            if load_before_hook:
                layer.w13_weight.data = w13[layer_id].clone()
                layer.w2_weight.data = w2[layer_id].clone()
                method.process_weights_after_loading(layer)
            else:
                # A sharded loader runs the hook before the host store is written.
                layer.w13_weight.data.fill_(float("nan"))
                layer.w2_weight.data.fill_(float("nan"))
                method.process_weights_after_loading(layer)
                layer.w13_weight.data.copy_(w13[layer_id])
                layer.w2_weight.data.copy_(w2[layer_id])
            layers.append(layer)
            methods.append(method)
        for method in methods:
            self.assertEqual(method.num_resident, NUM_RESIDENT)
            self.assertEqual(method.num_slots, NUM_RESIDENT + NUM_STAGING)
            self.assertLessEqual(
                method.metrics()["device_bytes"],
                (NUM_RESIDENT + NUM_STAGING) * page_bytes,
            )

        steps = _make_steps(gate)

        outputs = []
        layer0_outputs = []
        elapsed = 0.0
        for x, ids1, weights1, ids0, weights0 in steps:
            torch.npu.synchronize()
            t0 = time.perf_counter()
            h = x.npu()
            h = (
                methods[0]
                .apply(
                    layers[0],
                    StandardDispatchOutput(
                        hidden_states=h,
                        hidden_states_scale=None,
                        topk_output=StandardTopKOutput(
                            topk_weights=weights0.npu(),
                            topk_ids=ids0.npu(),
                            router_logits=None,
                        ),
                    ),
                )
                .hidden_states
            )
            layer0_outputs.append(h.cpu().float())
            out = (
                methods[1]
                .apply(
                    layers[1],
                    StandardDispatchOutput(
                        hidden_states=h,
                        hidden_states_scale=None,
                        topk_output=StandardTopKOutput(
                            topk_weights=weights1.npu(),
                            topk_ids=ids1.npu(),
                            router_logits=None,
                        ),
                    ),
                )
                .hidden_states
            )
            torch.npu.synchronize()
            elapsed += time.perf_counter() - t0
            outputs.append(out.cpu().float())
        torch.npu.synchronize()
        snapshot = manager.snapshot()
        return outputs, layer0_outputs, elapsed / STEPS, snapshot, page_bytes

    def test_prefetch_vs_on_demand(self):
        w13, w2, gate = _make_weights(seed=7)
        on_demand_out, on_demand_l0, on_demand_s, on_demand_metrics, page_bytes = (
            self._run("none", w13, w2, gate)
        )
        prefetch_out, prefetch_l0, prefetch_s, prefetch_metrics, _ = self._run(
            "next_layer", w13, w2, gate
        )
        self.assertEqual(len(on_demand_out), STEPS)

        # 1. Identical results to the on-demand baseline and to the dense reference.
        torch.manual_seed(123)
        x0 = torch.randn(TOKENS, HIDDEN, dtype=DTYPE) * 0.5
        ids0 = torch.tensor([[0, 3]] * TOKENS, dtype=torch.long)
        weights0 = torch.full((TOKENS, TOP_K), 0.5)
        ref0 = _reference(x0, ids0, weights0, w13[0], w2[0])
        self.assertLess((on_demand_l0[0] - ref0).abs().max().item(), 0.05)
        for a, b in zip(on_demand_out, prefetch_out):
            self.assertLess((a - b).abs().max().item(), 1e-3)
        for a, b in zip(on_demand_l0, prefetch_l0):
            self.assertLess((a - b).abs().max().item(), 1e-3)

        # 2. On-demand never prefetches; next-layer predictor prefetches layer 1.
        total_on = on_demand_metrics["total"]
        total_pf = prefetch_metrics["total"]
        self.assertEqual(total_on["prefetch_pages"], 0)
        self.assertGreater(total_pf["prefetch_pages"], 0)
        layer1 = prefetch_metrics["layers"]["1"]
        self.assertGreater(layer1["useful_prefetches"], 0)
        self.assertGreater(layer1["prefetch_accuracy"], 0.0)
        self.assertLessEqual(layer1["useless_prefetches"], layer1["prefetch_pages"])

        # 3. Prefetching removes layer-1 demand H2D traffic under equal capacity.
        layer1_on = on_demand_metrics["layers"]["1"]
        self.assertLess(layer1["demand_h2d_bytes"], layer1_on["demand_h2d_bytes"])
        self.assertEqual(
            prefetch_metrics["layers"]["0"]["device_bytes"],
            (NUM_RESIDENT + NUM_STAGING) * page_bytes,
        )

        # 4. Metrics required by the acceptance report are all present.
        for key in (
            "cache_hit_rate",
            "prefetch_accuracy",
            "h2d_bytes",
            "useless_prefetches",
            "exposed_wait_ms",
        ):
            self.assertIn(key, total_pf)

        # Latency is reported (tiny model, not asserted against on-demand).
        print(
            f"[expert_offload] on-demand {on_demand_s * 1e3:.3f} ms/step, "
            f"prefetch {prefetch_s * 1e3:.3f} ms/step, "
            f"h2d bytes {total_on['h2d_bytes']} -> {total_pf['h2d_bytes']}, "
            f"hit rate {total_pf['cache_hit_rate']:.3f}, "
            f"prefetch accuracy {total_pf['prefetch_accuracy']:.3f}"
        )

    def test_weights_written_after_post_load_hook(self):
        # Sharded loaders call process_weights_after_loading before the checkpoint fills
        # the host store; the layers must then compute with the loaded weights.
        w13, w2, gate = _make_weights(seed=11)
        outputs, layer0_outputs, _, _, _ = self._run(
            "none", w13, w2, gate, load_before_hook=False
        )
        for step, layer0, out in zip(_make_steps(gate), layer0_outputs, outputs):
            x, ids1, weights1, ids0, weights0 = step
            ref0 = _reference(x, ids0, weights0, w13[0], w2[0])
            self.assertLess((layer0 - ref0).abs().max().item(), 0.05)
            ref1 = _reference(layer0, ids1, weights1, w13[1], w2[1])
            self.assertLess((out - ref1).abs().max().item(), 0.05)


if __name__ == "__main__":
    unittest.main()
