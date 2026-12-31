"""Swap a kernel in a running engine's CUDA graphs for one from a separately built .so, then release it.

    SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 python scripts/playground/live_update_cuda_graph_newso/demo.py \\
        --model-path Qwen/Qwen3-0.6B [--tp-size 2]

Every step is one live_update.cuda_graph rpc on an idle engine, followed by 24 greedy prompts. The new kernel
(newso_silu.cuh) is a different implementation with the ABI and launch rule of SiLU-and-mul and the same math,
so outputs must stay equal to the baseline; a device-side counter shows when CUDA graph replays launch it.

    patch       every SiLU node launches the new kernel (the canary first checks repointed nodes at more shapes)
    refuse      releasing the new .so is refused while graphs or a pending undo can launch it
    release     after undo, the new .so is unloaded (gone from /proc/self/maps)
    cycles      a new build per cycle, each released after undo: no library stays mapped
    retire      a retired commit drops its undo records; swap back, retire, release
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")
os.environ["PYTHONPATH"] = os.pathsep.join([HERE, os.environ.get("PYTHONPATH", "")])
sys.path.insert(0, HERE)

import sglang as sgl  # noqa: E402

ACT = "sglang.kernels.ops.activation.activation"
SILU, NEW = f"{ACT}:silu_and_mul", "newso_silu:silu_and_mul"
SITE = "sglang.srt.layers.activation:silu_and_mul"
PROMPTS = [
    f"Question {i}: explain step by step why the sky looks blue, then summarize it in one sentence."
    for i in range(24)
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="Qwen/Qwen3-0.6B")
    p.add_argument("--intermediate-size", type=int, default=3072)
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument(
        "--engine-kwargs",
        default="{}",
        help="more sgl.Engine arguments as JSON, e.g. '{\"pp_size\": 2}'",
    )
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--out-dir", default="/tmp/live_update_cuda_graph_newso")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    h = args.intermediate_size // args.tp_size
    shapes = [[8, 2 * h], [256, 2 * h]]
    import newso_silu

    t = time.perf_counter()
    newso_silu.prebuild(
        args.cycles + 2
    )  # the prepare stage: build every library before the ranks need it
    prebuild_s = time.perf_counter() - t
    engine_kwargs = json.loads(args.engine_kwargs)
    # Match the main demo's prompt batching as well as its cold-cache state.
    if not engine_kwargs.get("enable_dynamic_batch_tokenizer") and all(
        engine_kwargs.get(key, 1) == 1
        for key in ("dp_size", "attn_dp_size", "dwdp_size")
    ):
        engine_kwargs.setdefault("enable_tokenizer_batch_encode", True)
    llm = sgl.Engine(
        model_path=args.model_path,
        tp_size=args.tp_size,
        disable_flashinfer_autotune=True,
        **engine_kwargs,
    )
    try:
        run_demo(llm, args, shapes, prebuild_s)
    finally:
        llm.shutdown()


def run_demo(llm, args, shapes, prebuild_s):
    log, step = {}, [0]

    def rpc(name, **kw):
        step[0] += 1
        path = os.path.join(args.out_dir, f"{step[0]:02d}_{name}.json")
        deadline = time.monotonic() + 5.0
        t = time.perf_counter()
        while True:
            try:
                llm.collective_rpc(
                    "live_update_cuda_graph", out=path, shapes=shapes, **kw
                )
                break
            except RuntimeError as exc:
                if "not idle" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
                t = time.perf_counter()
        with open(path) as f:
            r = json.load(f)
        if isinstance(r, dict):
            r["rpc_wall_s"] = round(time.perf_counter() - t, 4)
        log[f"{step[0]:02d}_{name}"] = r
        return r

    def call(name, fn):
        return rpc(name, op="call", fn=f"newso_silu:{fn}")["value"]

    def nodes(name):
        n = rpc(name, op="references")["nodes"]
        return dict(
            new=sum(v for k, v in n.items() if "live_update_demo" in k),
            silu=sum(v for k, v in n.items() if "ActivationKindE0" in k),
        )

    def gen():
        # Match the cold baseline even after a repeated call or a failed update.
        result = llm.flush_cache()
        if not result.success:
            raise RuntimeError(result.message or "Cache flush failed before generation")
        return [
            o["text"]
            for o in llm.generate(PROMPTS, {"temperature": 0, "max_new_tokens": 32})
        ]

    def same(a, b):
        return f"{sum(x == y for x, y in zip(a, b))}/{len(a)}"

    def release(name):
        return rpc(name, op="release", kernel_of=NEW, release="newso_silu:release")

    checks, timeline = {"prebuild_s": round(prebuild_s, 1)}, []
    base = gen()
    checks["new .so not loaded before the swap"] = (
        call("maps_before", "mapped_sos") == []
    )

    patch = rpc("patch", op="swap", old=SILU, new=NEW, call_site=SITE, pdl_safe=True)
    checks["patch plan"] = patch["plan"]["action"]
    checks["canary mismatches"] = (
        patch["plan"]["swaps"][0]["mismatches"] if patch["plan"]["swaps"] else None
    )
    timeline.append(("patched", nodes("nodes_patched")))
    c0 = call("launches_before_bench", "launches")
    rpc("bench_patched", op="bench")
    checks["new kernel launches during graph-only replay"] = (
        call("launches_after_bench", "launches") - c0
    )
    checks["patched equals base"] = same(base, gen())
    checks["release refused while patched"] = not release("release_patched")["released"]

    rpc("undo", op="undo")
    timeline.append(("undone", nodes("nodes_undone")))
    c0 = call("launches_before_bench_undone", "launches")
    rpc("bench_undone", op="bench")
    checks["new kernel launches after undo"] = (
        call("launches_after_bench_undone", "launches") - c0
    )
    r = release("release_undone")
    checks["released after undo, nothing mapped"] = (
        r["released"] and r["result"]["mapped_after"] == []
    )
    checks["after release equals base"] = same(base, gen())

    for i in range(args.cycles):
        call(f"cycle{i}_next_build", "next_build")
        rpc(
            f"cycle{i}_patch",
            op="swap",
            old=SILU,
            new=NEW,
            call_site=SITE,
            pdl_safe=True,
        )
        out = gen()
        rpc(f"cycle{i}_undo", op="undo")
        release(f"cycle{i}_release")
        mem = call(f"cycle{i}_memory", "memory")
        timeline.append(
            (
                f"cycle{i}",
                dict(
                    mapped=len(call(f"cycle{i}_maps", "mapped_sos")),
                    equal=same(base, out),
                    **mem,
                ),
            )
        )

    call("retire_next_build", "next_build")
    rpc("retire_patch", op="swap", old=SILU, new=NEW, call_site=SITE, pdl_safe=True)
    rpc("retire", op="retire", keep=0)
    timeline.append(("patched + retired", nodes("nodes_retired")))
    checks["retired equals base"] = same(base, gen())
    rpc("swap_back", op="swap", old=NEW, new=SILU, call_site=SITE, pdl_safe=True)
    rpc("retire_back", op="retire", keep=0)
    timeline.append(("swapped back + retired", nodes("nodes_swapped_back")))
    r = release("release_retired")
    checks["released after swap back + retire"] = (
        r["released"] and r["result"]["mapped_after"] == []
    )
    checks["final equals base"] = same(base, gen())

    log["checks"], log["timeline"] = checks, timeline
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(log, f, indent=1, default=str)
    for k, v in checks.items():
        print(f"{k}: {v}")
    for k, v in timeline:
        print(k, v)


if __name__ == "__main__":
    main()
