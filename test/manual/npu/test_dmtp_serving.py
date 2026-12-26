"""Qwen4 Ascend DMTP acceptance, greedy parity and throughput on real weights.

Run on the same NPU allocation for all modes, with the Qwen4 NPU recipe's
runtime environment. Set --eager to repeat the checks without ACLGraph.
"""

import argparse
import statistics
import time

import sglang as sgl


PROMPTS = [
    "Continue the sequence: 1, 2, 3, 4, 5,",
    "Write a Python function that reverses a linked list. Explain each step.",
    "Context: "
    + "The quick brown fox jumps over the lazy dog. " * 240
    + "\nQuestion: What animal jumps over the dog? Explain your answer.",
]
SAMPLING = {"temperature": 0, "max_new_tokens": 128, "ignore_eos": True}


def run_mode(args, name, spec_options):
    engine = sgl.Engine(
        model_path=args.target,
        tp_size=args.tp_size,
        device="npu",
        trust_remote_code=True,
        attention_backend="ascend",
        json_model_override_args='{"language_model_only": true}',
        mamba_ssm_dtype="bfloat16",
        context_length=4096,
        chunked_prefill_size=512,
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=4,
        cuda_graph_bs_decode=[1, 2, 4],
        cuda_graph_max_bs_decode=4,
        disable_cuda_graph=args.eager,
        disable_radix_cache=True,
        enable_metrics=True,
        **spec_options,
    )
    try:
        if not args.eager:
            info = engine.get_server_info()
            graph_key = "target_verify" if spec_options else "decode"
            graph_times = info["startup_time"]["cuda_graph"]
            assert graph_times[graph_key] > 0, graph_times
            if name == "dmtp":
                assert graph_times["draft_decode"] > 0, graph_times
                assert graph_times["draft_extend"] > 0, graph_times
        results = {}
        for bs in (1, 3):
            prompts = PROMPTS[:bs]
            # One real generation warms both prefill and decode graph buckets.
            reference = engine.generate(prompts, SAMPLING, return_logprob=True)
            times = []
            ttft_ms, tpot_ms = [], []
            for _ in range(args.repeats):
                started = time.perf_counter()
                outputs = engine.generate(prompts, SAMPLING)
                times.append(time.perf_counter() - started)
                for output in outputs:
                    meta = output["meta_info"]
                    if "first_token_latency" in meta:
                        ttft_ms.append(1000 * meta["first_token_latency"])
                    if meta.get("decode_throughput", 0) > 0:
                        tpot_ms.append(1000 / meta["decode_throughput"])
                assert [x["output_ids"] for x in outputs] == [
                    x["output_ids"] for x in reference
                ], (name, bs, "repeated greedy output differs")
            throughput = sum(len(x["output_ids"]) for x in outputs) / statistics.median(
                times
            )
            accept_lengths = (
                [x["meta_info"]["spec_accept_length"] for x in outputs]
                if spec_options
                else []
            )
            if name == "dmtp":
                assert max(accept_lengths) > 1, (name, bs, accept_lengths)
            ttft = f"{statistics.median(ttft_ms):.2f}" if ttft_ms else "n/a"
            tpot = f"{statistics.median(tpot_ms):.2f}" if tpot_ms else "n/a"
            print(
                f"{name} bs={bs}: {throughput:.2f} output tok/s, "
                f"median TTFT={ttft} ms, median TPOT={tpot} ms, "
                f"accept_lengths={accept_lengths}",
                flush=True,
            )
            results[bs] = reference, throughput
        return results
    finally:
        engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--draft", default="Piggy12/Qwen4-35B-A3B-dmtp")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--mem-fraction-static", type=float, default=0.8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    modes = {
        "baseline": {},
        "mtp": dict(
            speculative_algorithm="NEXTN",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        ),
        "dmtp": dict(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=args.draft,
            speculative_draft_attention_backend="ascend",
            speculative_draft_kv_cache_dtype="bf16",
        ),
    }
    results = {name: run_mode(args, name, options) for name, options in modes.items()}
    for bs, (baseline, baseline_tps) in results["baseline"].items():
        for name in ("mtp", "dmtp"):
            actual, actual_tps = results[name][bs]
            logprob_error = 0.0
            for expected, output in zip(baseline, actual, strict=True):
                assert output["output_ids"] == expected["output_ids"], (
                    name,
                    bs,
                    "token mismatch",
                )
                ref_probs = expected["meta_info"]["output_token_logprobs"]
                out_probs = output["meta_info"]["output_token_logprobs"]
                assert [row[1] for row in out_probs] == output["output_ids"]
                logprob_error = max(
                    logprob_error,
                    max(
                        abs(a[0] - b[0])
                        for a, b in zip(ref_probs, out_probs, strict=True)
                    ),
                )
            print(
                f"{name} bs={bs}: exact greedy token parity, "
                f"max logprob difference={logprob_error:.6f}, "
                f"speedup vs baseline={actual_tps / baseline_tps:.3f}x",
                flush=True,
            )
        print(
            f"DMTP/MTP speedup bs={bs}: {results['dmtp'][bs][1] / results['mtp'][bs][1]:.3f}x"
        )


if __name__ == "__main__":
    main()
