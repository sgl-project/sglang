"""Live-update the CUDA graphs of a running engine without recapturing them, and undo each change.

    SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 python scripts/playground/live_update_cuda_graph_demo.py --model-path Qwen/Qwen3-0.6B

Each step is one commit through live_update.cuda_graph.rpc on an idle engine, followed by 24 greedy prompts:

    patch       SiLU act_and_mul swapped for GELU-tanh in every graph (same arguments and launcher)
    override    SiLU kept, launched with another block size
    serialize   GELU-tanh declared not PDL-safe: its programmatic in-edges become full ones (new executables)
    duplicate   every SiLU node followed by a copy of itself (new executables; SiLU is idempotent)
    plan        decisions for Python edits, without applying them
"""

import argparse
import json
import os
import time

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import sglang as sgl  # noqa: E402

ACT = "sglang.kernels.ops.activation.activation"
SILU, GELU = f"{ACT}:silu_and_mul", f"{ACT}:gelu_tanh_and_mul"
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
    p.add_argument("--out-dir", default="/tmp/live_update_cuda_graph_demo")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    engine_kwargs = json.loads(args.engine_kwargs)
    # Submit the accuracy prompts together to reduce variation in batch sizes.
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
        run_demo(llm, args)
    finally:
        llm.shutdown()


def run_demo(llm, args):
    h = args.intermediate_size // args.tp_size  # per rank
    shapes = [[8, 2 * h], [256, 2 * h]]
    log = {}

    def generate():
        # Match the cold baseline even after a repeated call or a failed update.
        result = llm.flush_cache()
        if not result.success:
            raise RuntimeError(result.message or "Cache flush failed before generation")
        return [
            o["text"]
            for o in llm.generate(PROMPTS, {"temperature": 0, "max_new_tokens": 32})
        ]

    def rpc(name, **kw):
        path = os.path.join(args.out_dir, f"{name}.json")
        deadline = time.monotonic() + 5.0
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
        with open(path) as f:
            log[name] = json.load(f)
        if kw["op"] in ("swap", "edit") and not log[name]["applied"]:
            reasons = log[name]["plan"]["reasons"]
            raise SystemExit(f"{name} not applied; plan.reasons: {reasons}")
        return log[name]

    def same(a, b):
        return sum(x == y for x, y in zip(a, b))

    base = generate()
    rpc("inventory", op="inventory", ops=[SILU, GELU])
    rpc("bench_captured", op="bench")

    rpc("patch", op="swap", old=SILU, new=GELU, call_site=SITE, pdl_safe=True)
    patched = generate()
    patched_again = generate()
    rpc("bench_patched", op="bench")
    rpc("undo_patch", op="undo")
    back = generate()

    rpc("override", op="swap", old=SILU, new=SILU, block=[128, 1, 1], pdl_safe=True)
    override = generate()
    rpc("undo_override", op="undo")

    rpc("serialize", op="swap", old=SILU, new=GELU, call_site=SITE, pdl_safe=False)
    serialized = generate()
    rpc("bench_serialized", op="bench")
    rpc("undo_serialize", op="undo")

    rpc("duplicate", op="edit", kind="duplicate", kernel_of=SILU)
    duplicated = generate()
    rpc("bench_duplicated", op="bench")
    rpc("undo_duplicate", op="undo")

    rpc(
        "plan_captured_python",
        op="plan",
        function="srt/layers/activation.py::SiluAndMul.forward_cuda",
        stages=["fwd", "graphs"],
    )
    rpc(
        "plan_eager_python",
        op="plan",
        function="srt/layers/logits_processor.py::LogitsProcessor._get_logits",
        stages=["fwd"],
    )
    final = generate()

    n = len(PROMPTS)
    checks = {
        "patch changed outputs": (n - same(base, patched), n),
        "patch repeated equals patch": (same(patched, patched_again), n),
        "undo equals base": (same(base, back), n),
        "override equals base": (same(base, override), n),
        "serialize equals patch": (same(patched, serialized), n),
        "duplicate equals base": (same(base, duplicated), n),
        "final equals base": (same(base, final), n),
    }
    log["checks"] = {k: f"{a}/{b}" for k, (a, b) in checks.items()}
    log["texts"] = dict(
        base=base,
        patched=patched,
        patched_again=patched_again,
        serialized=serialized,
    )
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(log, f, indent=1)
    for k, v in log["checks"].items():
        print(f"{k}: {v}")
    for k in ("patch", "override", "serialize", "duplicate"):
        print(k, log[k].get("plan", {}).get("action", ""), log[k].get("receipt"))
    for k in (
        "bench_captured",
        "bench_patched",
        "bench_serialized",
        "bench_duplicated",
    ):
        print(k, log[k]["us"])
    for k in ("plan_captured_python", "plan_eager_python"):
        print(k, log[k]["plan"]["action"], log[k]["plan"]["reasons"])


if __name__ == "__main__":
    main()
