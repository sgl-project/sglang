"""Compare single-layer BF16 Paged Experts graph replay on one Ascend NPU.

Run with SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1 and MemFabric available.
Weights are seeded or read from layer 0 of Qwen3.6-35B-A3B. Routes are synthetic.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe.expert_pool import ExpertPool
from sglang.srt.hardware_backend.npu.moe.expert_store import (
    MemFabricPageIn,
    NpuExpertStore,
)
from sglang.srt.hardware_backend.npu.moe.paged_experts import AscendRunnerContract
from sglang.srt.hardware_backend.npu.moe.paged_overlap import AscendOverlapExecutor
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.paged_experts import PagedExpertsMoEMethod
from sglang.srt.layers.moe.paged_experts.executor import DeviceExecutor
from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

EXPERTS, SLOTS, TOP_K = 256, 210, 8
HIDDEN, INTERMEDIATE = 2048, 512
DTYPE = torch.bfloat16
WARMUP = 8


def make_layer(model_dir):
    rows = {
        "w13_weight": ((2 * INTERMEDIATE, HIDDEN), DTYPE),
        "w2_weight": ((HIDDEN, INTERMEDIATE), DTYPE),
    }
    store = NpuExpertStore(rows, EXPERTS, ExpertPool.instance())
    if not isinstance(store.backend, MemFabricPageIn):
        raise RuntimeError("This benchmark requires MemFabric mapped host weights")
    if model_dir is None:
        for weight in store.host.values():
            weight.normal_(std=weight.shape[-1] ** -0.5)
    else:
        from safetensors import safe_open

        index = json.loads((model_dir / "model.safetensors.index.json").read_bytes())
        for name, projection in (
            ("w13_weight", "gate_up_proj"),
            ("w2_weight", "down_proj"),
        ):
            key = f"model.language_model.layers.0.mlp.experts.{projection}"
            with safe_open(model_dir / index["weight_map"][key], framework="pt") as f:
                src, dst = f.get_tensor(key), store.host[name]
                assert src.dtype == dst.dtype and src.shape == dst.shape
                dst.copy_(src)

    initial = {name: w[:SLOTS].npu() for name, w in store.host.items()}
    layer = SimpleNamespace(**{name: w.clone() for name, w in initial.items()})
    base = UnquantizedFusedMoEMethod()
    base.create_moe_runner(
        layer,
        MoeRunnerConfig(
            num_experts=SLOTS,
            num_local_experts=SLOTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            top_k=TOP_K,
            params_dtype=DTYPE,
            inplace=False,
        ),
    )
    methods = {}
    for arm, enabled in (("A", False), ("B", True)):
        method = PagedExpertsMoEMethod(
            base, UnquantizedFormat(), EXPERTS, SLOTS, graphs=True
        )
        method.contract = AscendRunnerContract()
        method.store = store
        with envs.SGLANG_ENABLE_NPU_PAGED_EXPERTS_OVERLAP.override(enabled):
            method._build(layer)
        methods[arm] = method
    assert type(methods["A"].device_executor) is DeviceExecutor
    candidate = methods["B"].device_executor
    assert (
        isinstance(candidate, AscendOverlapExecutor) and candidate.compute is not None
    )
    return layer, initial, methods


def make_samples(batch, counts):
    rng = np.random.default_rng(29311 + batch)
    slots = list(range(SLOTS))
    ages = [0] * SLOTS
    routes = []
    for step, count in enumerate(counts, 1):
        hits = rng.choice(slots, batch * TOP_K - count, replace=False).tolist()
        misses = rng.choice(
            sorted(set(range(EXPERTS)) - set(slots)), count, replace=False
        )
        ids = rng.permutation(hits + misses.tolist())
        routes.append(ids.reshape(batch, TOP_K))
        victims = sorted(
            (i for i, e in enumerate(slots) if e not in hits), key=ages.__getitem__
        )
        for i, expert in zip(victims, (e for e in ids if e in misses)):
            slots[i] = int(expert)
        for expert in ids:
            ages[slots.index(expert)] = step
    x = torch.randn(len(routes), batch, HIDDEN, dtype=DTYPE).npu()
    weights = torch.rand(len(routes), batch, TOP_K).softmax(-1).npu()
    ids = torch.tensor(np.stack(routes), dtype=torch.int32, device="npu")
    return list(zip(x.unbind(), weights.unbind(), ids.unbind()))


def capture(layer, initial, method, batch):
    inputs = StandardDispatchOutput(
        hidden_states=torch.zeros((batch, HIDDEN), dtype=DTYPE, device="npu"),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=torch.zeros((batch, TOP_K), device="npu"),
            topk_ids=torch.zeros((batch, TOP_K), dtype=torch.int32, device="npu"),
            router_logits=None,
        ),
    )
    r = method.device_executor.residency
    state = (r.step, r.count, r.slot_expert, r.expert_slot, r.slot_lastuse)
    resident = torch.arange(SLOTS, device="npu", dtype=torch.int32)
    method.apply(layer, inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = method.apply(layer, inputs).hidden_states

    def step(sample):
        x, weights, ids = sample
        inputs.hidden_states.copy_(x)
        inputs.topk_output.topk_weights.copy_(weights)
        inputs.topk_output.topk_ids.copy_(ids)
        graph.replay()

    def run(samples, *, verify=False):
        for name, weight in initial.items():
            vars(layer)[name].copy_(weight)
        r.slot_expert.copy_(resident)
        r.expert_slot.fill_(-1)
        r.expert_slot[:SLOTS].copy_(resident)
        for buf in (r.step, r.count, r.slot_lastuse, r.src, r.dst):
            buf.zero_()
        for sample in samples[:WARMUP]:
            step(sample)
        torch.npu.synchronize()
        results, plans = [], []
        window = samples[WARMUP:]
        t0 = time.perf_counter()
        for sample in window:
            step(sample)
            if verify:
                results.append(output.clone())
                plans.append(torch.cat(state))
        torch.npu.synchronize()
        elapsed = time.perf_counter() - t0
        if verify:
            return torch.stack(results).cpu(), torch.stack(plans).cpu()
        return elapsed * 1000 / len(window)

    return run


def compare(runners, batch, case, counts, rounds):
    samples = make_samples(batch, counts)
    ref, state = runners["A"](samples, verify=True)
    out, actual = runners["B"](samples, verify=True)
    assert torch.isfinite(ref).all()
    assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8))
    assert torch.equal(state, actual)
    assert state[:, 1].tolist() == counts[WARMUP:]
    timings = {"A": [], "B": []}
    for i in range(rounds):
        for arm in "AB" if i % 4 in (0, 3) else "BA":
            timings[arm].append(runners[arm](samples))
    print(
        json.dumps(
            dict(
                batch=batch,
                case=case,
                values=ref.numel(),
                sha256=hashlib.sha256(
                    ref.view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
                misses=counts[WARMUP:],
                ms_per_layer=timings,
                speedup_pct=100 * (sum(timings["A"]) / sum(timings["B"]) - 1),
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--batch", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or not envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
        parser.error("Enable assertions and set SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1")
    if args.steps <= 0 or args.rounds <= 0 or args.rounds % 4:
        parser.error("Use positive steps and a positive multiple of four rounds")
    if min(args.batch) < 1 or max(args.batch) * TOP_K >= SLOTS:
        parser.error("Batch size must be positive and batch * top_k < slots")
    torch.manual_seed(1413)
    layer, initial, methods = make_layer(args.model_dir)
    print(torch.npu.get_device_name(), torch.__version__, args, flush=True)
    for batch in args.batch:
        torch.manual_seed(1413 + batch)
        runners = {arm: capture(layer, initial, m, batch) for arm, m in methods.items()}
        mixed = [0, 4, 1, 2, 0, 1, 0, 3, 4, 2, 1, 0]
        for case, pattern in (
            ("hit", [0]),
            ("one", [1]),
            ("four", [4]),
            ("mixed", mixed),
        ):
            counts = [pattern[i % len(pattern)] for i in range(WARMUP + args.steps)]
            compare(runners, batch, case, counts, args.rounds)


if __name__ == "__main__":
    main()
