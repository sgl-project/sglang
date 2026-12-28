"""Single-GPU MoE dispatch regression: python test/manual/live_update/bench_moe_dispatch.py

Compare a verified, explicitly recorded stage against full operator recapture
and a fresh interpreter. This is not a measurement of automatic source support;
use check_moe_dispatch_service.py for the server decision on these same edits.
Add --automatic to discover calls and generate canaries from captured metadata.
Add --stress to repeat private module turnover and ABI changes in one process,
including device cache eviction while the patched graph and undo are live.
"""

import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import msgspec
import torch
from moe_dispatch_cases import (
    CASES,
    CONTROLS,
    MOE_PATH,
    candidate_source,
    control_baseline,
)

os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"

from sglang.kernels.ops.moe import fused_moe_triton_kernels as moe  # noqa: E402
from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.operator_update import (  # noqa: E402
    OperatorTransaction,
)
from sglang.srt.live_update.cuda_graph.operators import Operator  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import verify_stage_swap  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    KernelCommunication,
    OpSwap,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

OP = MOE_PATH + "::moe_sum_reduce_triton"
SHAPES = [(n, k, 2112) for n in (1, 3, 4, 5, 8) for k in (2, 8)]
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    functions=(
        FunctionPlan(function=OP, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()}),
    ),
    kernel_paths=(MOE_PATH,),
)
SWAP = OpSwap(
    op=OP,
    communication=KernelCommunication.LOCAL,
    covered_functions=(OP,),
    covered_kernel_paths=(MOE_PATH,),
    expected_sites=len(SHAPES),
)


def load(path):
    spec = importlib.util.spec_from_file_location("dispatch_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, round((time.perf_counter() - start) * 1000, 2)


def data(shape, seed):
    # Exact binary fractions avoid reassociation tolerances masking a bad launch.
    rng = torch.Generator().manual_seed(seed)
    return torch.randint(-16, 17, shape, generator=rng).to("cuda", torch.bfloat16) / 16


def buffers():
    return [
        (
            data(shape, i),
            torch.zeros((shape[0], shape[2]), dtype=torch.bfloat16, device="cuda"),
            0.5,
        )
        for i, shape in enumerate(SHAPES)
    ]


def warm(fn, inputs):
    for args in inputs:
        for _ in range(2):
            fn(*args)
    torch.cuda.synchronize()


def capture(fn, inputs, *, record=False, operators=()):
    registry = get_registry()
    graphs = []
    for args in inputs:
        g = torch.cuda.CUDAGraph(keep_graph=not (record or operators))
        with (
            registry.scope("decode", operators=operators)
            if record or operators
            else registry.suspended()
        ):
            with torch.cuda.graph(g):
                if record:
                    registry.record_op(OP, fn, *args)
                else:
                    fn(*args)
        if not (record or operators):
            g.instantiate()
        graphs.append(g)
    return graphs


def launches(graphs, *, recorded):
    entries = {e.graph(): e for e in get_registry().entries()} if recorded else {}
    result = []
    for g in graphs:
        raw = entries[g].template if recorded else driver.as_graph(g.raw_cuda_graph())
        (node,) = driver.kernel_nodes(raw)
        result.append((node.name, node.func, node.launch))
    return result


def replay(graphs, inputs):
    digest = hashlib.sha256()
    for seed in (0, 100):
        for i, (g, (x, out, scale)) in enumerate(zip(graphs, inputs, strict=True)):
            x.copy_(data(x.shape, seed + i))
            out.fill_(float("nan"))
            g.replay()
            expected = (x.float().sum(1) * scale).to(out.dtype)
            assert torch.equal(out, expected), (i, seed, x.shape)
            digest.update(out.view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def check_dispatch(case, nodes, tuned):
    for (n, k, width), (name, _, launch) in zip(SHAPES, nodes, strict=True):
        symbol, tile, warps = "_moe_sum_reduce_kernel", 2048, 16
        if case == "small_batch" and n < 4:
            symbol, tile, warps = "_small_batch_reduce", 256, 4
        if case == "block_size":
            tile = 512
        if case == "moe_selection" and k == 2:
            symbol = "_top2_expert_reduce"
        if case == "autotune":
            warps = tuned[n, k, width]
            assert warps in (4, 8)
        if case in (*CONTROLS, "preloaded"):
            if k == 2 or case == "selection_only":
                symbol, warps = "_unrolled_expert_reduce", 4
            else:
                warps = tuned[n, k, width]
                assert warps in ((4, 8, 16) if case == "config_only" else (4, 8))
        assert symbol in name, (case, n, k, name)
        assert launch.grid == (n, (width + tile - 1) // tile, 1), launch
        assert launch.block == (warps * 32, 1, 1), launch


def choices(module, case):
    if case not in ("autotune", "preloaded", "config_only"):
        return {}
    cache = module._moe_sum_reduce_kernel.cache
    result = {tuple(key[:3]): config.num_warps for key, config in cache.items()}
    assert set(result) == {s for s in SHAPES if case == "autotune" or s[1] == 8}, result
    return result


def fresh(path):
    inputs = buffers()
    module = load(path)
    fn = module.moe_sum_reduce_triton
    _, warm_ms = timed(lambda: warm(fn, inputs))
    graphs, capture_ms = timed(lambda: capture(fn, inputs))
    check_dispatch(
        path.stem, launches(graphs, recorded=False), choices(module, path.stem)
    )
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "digest": replay(graphs, inputs),
                "fresh_warm_ms": warm_ms,
                "fresh_capture_ms": capture_ms,
            }
        )
    )


def evict_compiled(*generations):
    """Drop JIT owners, not the autotuner's chosen config for each shape."""
    seen = set()
    for bindings in generations:
        for name, wrapper in bindings.items():
            jit = wrapper if hasattr(wrapper, "device_caches") else wrapper.fn
            if id(jit) not in seen:
                assert jit.device_caches, name
                jit.device_caches.clear()
                seen.add(id(jit))


def signature(nodes):
    """Fresh compilation may change CUfunction addresses, not the launch ABI."""
    return [(name, launch, driver.param_layout(func)) for name, func, launch in nodes]


def exercise(path, base, automatic, *, evict=False):
    case = path.stem
    inputs = buffers()
    old = base.moe_sum_reduce_triton
    warm(old, inputs)
    op = Operator(OP, old, output=1)
    live = capture(
        old, inputs, record=not automatic, operators=(op,) if automatic else ()
    )
    before = launches(live, recorded=True)
    original = "preloaded" if case in CONTROLS else "baseline"
    check_dispatch(original, before, choices(base, original))
    if evict:
        # Commit rebinds the live module's symbols to staged definitions.
        original_bindings = {name: getattr(base, name) for name, _, _ in before}
    baseline = replay(live, inputs)
    step = GraphStep()
    if automatic:
        source, target = Path(base.__file__).read_text(), path.read_text()
        original_code = old.__code__
        transaction, verify_ms = timed(
            lambda: OperatorTransaction.from_dispatch(step, base, PLAN, source, target)
        )
        prepared = transaction.prepared[OP]
        warm_ms = None  # included in verification
        swap, new = prepared.swap, prepared.launch
        module = type(base)("staged")
        vars(module).update(new.__globals__)
    else:
        module = load(path)
        new = module.moe_sum_reduce_triton
        scratch = buffers()
        _, warm_ms = timed(lambda: warm(new, scratch))
        samples = [(args, {}) for args in scratch]
        swap, verify_ms = timed(lambda: verify_stage_swap(SWAP, old, new, samples))
    tuned = choices(module, case)
    assert swap.canary_verified and not swap.mismatches, swap.mismatches
    assert len(swap.stage_launches) == len(SHAPES)
    partial = dict(swap.stage_launches)
    partial.popitem()
    incomplete = msgspec.structs.replace(swap, stage_launches=partial)
    assert (
        GraphStep().decide(plan=PLAN, swaps=[incomplete]).action
        is GraphAction.RECAPTURE
    )

    def apply():
        if automatic:
            return transaction.commit()
        decision = step.decide(plan=PLAN, swaps=[swap])
        assert decision.action in (GraphAction.PATCH, GraphAction.REINSTANTIATE), (
            decision.reasons
        )
        return step.rebuild(op_impls={OP: new})

    receipt, apply_ms = timed(apply)
    try:
        if automatic:
            assert old.__code__ is new.__code__
            warm(old, inputs)
        after = launches(live, recorded=True)
        check_dispatch(case, after, tuned)
        assert receipt.graphs == receipt.nodes == len(SHAPES)
        changed = sum(a != b for a, b in zip(before, after, strict=True))
        assert changed > 0
        if evict:
            # Only capture and transaction owners should keep both generations
            # alive. Check the patched graph and undo before any recompilation.
            expected_launches = signature(after)
            evict_compiled(
                original_bindings, {name: getattr(module, name) for name, _, _ in after}
            )
            gc.collect()
            assert launches(live, recorded=True) == after
        patched = replay(live, inputs)
    finally:
        _, undo_ms = timed(transaction.rollback if automatic else step.undo)
        if automatic:
            assert old.__code__ is original_code
    assert launches(live, recorded=True) == before
    assert replay(live, inputs) == baseline
    for graph in live:
        graph.reset()
    get_registry().entries()
    # Rewarm after eviction before capturing with independent tensors.
    ref_inputs = buffers()
    _, rewarm_ms = timed(lambda: warm(new, ref_inputs))
    forced, recapture_ms = timed(lambda: capture(new, ref_inputs))
    forced_nodes = launches(forced, recorded=False)
    if evict:
        assert signature(forced_nodes) == expected_launches
    else:
        assert forced_nodes == after
    reference = json.loads(path.with_suffix(".json").read_text())
    assert replay(forced, ref_inputs) == patched == reference.pop("digest") == baseline
    assert choices(module, case) == tuned
    print(
        "VERIFIED",
        case,
        receipt.action.value,
        dict(
            shapes=len(SHAPES),
            evicted=evict,
            changed=changed,
            warps=list(tuned.values()),
            warm_ms=warm_ms,
            verify_ms=verify_ms,
            apply_ms=apply_ms,
            undo_ms=undo_ms,
            rewarm_ms=rewarm_ms,
            recapture_ms=recapture_ms,
            **reference,
        ),
        flush=True,
    )


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--fresh":
        fresh(Path(sys.argv[2]))
        return
    source = Path(moe.__file__).read_text()
    with tempfile.TemporaryDirectory() as tmp:
        base = moe
        cases = CASES
        flags = set(sys.argv[1:])
        if flags - {"--controls", "--automatic", "--stress"} or (
            "--stress" in flags and "--automatic" not in flags
        ):
            raise SystemExit("expected [--controls] [--automatic [--stress]]")
        if "--controls" in flags:
            cases = CONTROLS
            source = control_baseline(source)
            seed = Path(tmp) / "preloaded.py"
            seed.write_text(source)
            base = load(seed)
        for case in cases:
            path = Path(tmp) / (case + ".py")
            path.write_text(candidate_source(source, case))
            print("STAGE", case, "fresh process", flush=True)
            subprocess.run(
                [sys.executable, __file__, "--fresh", str(path)],
                env=dict(os.environ, TRITON_CACHE_DIR=str(path.with_suffix(".cache"))),
                check=True,
            )
            exercise(path, base, "--automatic" in flags)
        if "--stress" in flags:
            # Recompile after dropping all owners. CUfunction values can
            # be recycled across modules with different parameter layouts.
            for _ in range(5):
                for case in cases:
                    gc.collect()
                    exercise(Path(tmp) / (case + ".py"), base, True, evict=True)


if __name__ == "__main__":
    main()
