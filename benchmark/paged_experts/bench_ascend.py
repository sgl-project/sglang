"""Paired low-concurrency measurements against two sequential, equally sized servers."""

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import psutil
import requests


def disk_counters(pid):
    root = psutil.Process(pid)
    counters = {}
    for proc in [root, *root.children(recursive=True)]:
        # Linux /proc/PID/stat field 12 is majflt. comm may contain spaces or ')'.
        fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
        counters[proc.pid] = (proc.io_counters().read_bytes, int(fields[9]))
    return counters


class HostMemorySampler:
    """Sample peak child-process RSS across model loading and serving."""

    def __init__(self, interval=0.25):
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._parent = psutil.Process(os.getpid())
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _sample(self):
        total = 0
        for proc in self._parent.children(recursive=True):
            try:
                total += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if total > self.peak_bytes:
            self.peak_bytes = total

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self._sample()
        return self.peak_bytes


def stats(url):
    response = requests.get(url + "/server_info", timeout=120)
    response.raise_for_status()
    return response.json()["internal_states"][0]["paged_experts"]


def run(args, directory, predict, concurrency):
    from sglang.test.test_utils import (
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        popen_launch_server,
        terminate_and_kill_process_tree,
    )

    directory.mkdir()
    url = f"http://127.0.0.1:{args.port}"
    flags = [
        "--device",
        "npu",
        "--enable-paged-experts",
        "--paged-experts-num-resident",
        str(args.slots),
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--disable-radix-cache",
        "--disable-shared-experts-fusion",
        "--skip-server-warmup",
        "--dtype",
        "bfloat16",
        "--load-format",
        args.load_format,
        "--context-length",
        "4096",
        "--max-total-tokens",
        "4096",
        *(args.server_arg or ()),
    ]
    rss_sampler = HostMemorySampler().start()
    with (directory / "server.log").open("w") as log:
        server = popen_launch_server(
            str(args.model),
            url,
            args.launch_timeout or DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=flags,
            device="npu",
            return_stdout_stderr=(log, log),
            env={"SGLANG_NPU_PAGED_EXPERTS_PREFETCH": str(int(predict))},
        )
        load_host_rss_peak_bytes = rss_sampler.peak_bytes
        try:
            sampling = {"max_new_tokens": 32, "ignore_eos": True, "temperature": 0}
            r = requests.post(
                url + "/generate",
                json={"input_ids": [1, 42, 17, 14], "sampling_params": sampling},
                timeout=900,
            )
            r.raise_for_status()
            tokens = r.json()["output_ids"]
            if len(tokens) != 32:
                raise RuntimeError("Incomplete warmup generation")
            warm_ids = [
                [3 + (row + col) % 128 for col in range(128)]
                for row in range(concurrency)
            ]
            r = requests.post(
                url + "/generate",
                json={"input_ids": warm_ids, "sampling_params": sampling},
                timeout=900,
            )
            r.raise_for_status()
            batch = r.json()
            multi = [
                item["output_ids"]
                for item in (batch if isinstance(batch, list) else [batch])
            ]
            if len(multi) != concurrency or any(len(seq) != 32 for seq in multi):
                raise RuntimeError("Incomplete multi-request warmup")
            tokens = [tokens, *multi]
            if args.dataset_path:
                dataset_args = [
                    "--dataset-name", "custom",
                    "--dataset-path", str(args.dataset_path.resolve()),
                    "--sharegpt-output-len", str(args.output_length),
                    "--apply-chat-template",
                ]
            else:
                dataset_args = [
                    "--dataset-name", "random-ids",
                    "--random-input-len", str(args.input_length),
                    "--random-output-len", str(args.output_length),
                    "--random-range-ratio", "1",
                ]
            bench_command = [
                    sys.executable,
                    "-m",
                    "sglang.benchmark.serving",
                    "--backend",
                    "sglang",
                    "--base-url",
                    url,
                    "--model",
                    str(args.model),
                    *dataset_args,
                    "--max-concurrency",
                    str(concurrency),
                    "--seed",
                    str(args.seed),
                    "--num-prompts",
                    str(args.prompts),
                    "--warmup-requests",
                    "0",
                    "--temperature",
                    "0",
                    "--output-details",
            ]
            if args.warm_dataset:
                subprocess.run(
                    bench_command + ["--output-file", str(directory / "warm.jsonl")],
                    check=True,
                )
            before = stats(url)
            io_start = disk_counters(server.pid)
            result_file = directory / "serving.jsonl"
            subprocess.run(bench_command + ["--output-file", str(result_file)], check=True)
            io_end = disk_counters(server.pid)
            after = stats(url)
            if io_start.keys() != io_end.keys():
                raise RuntimeError(
                    "Server process tree changed during the I/O measurement"
                )
            serving = json.loads(result_file.read_text().splitlines()[-1])
            if serving["completed"] != args.prompts:
                raise RuntimeError("Incomplete benchmark requests")
            measured_ids = serving.get("output_token_ids")
            if (
                not measured_ids
                or len(measured_ids) != args.prompts
                or any(
                    ids is None or len(ids) != request_len
                    for ids, request_len in zip(
                        measured_ids, serving["output_lens"], strict=True
                    )
                )
            ):
                raise RuntimeError("Missing output token IDs from native SGLang benchmark")
            budget_bytes = int(os.getenv("SGLANG_NPU_PAGED_EXPERTS_MB", "0")) * 2**20
            if budget_bytes and any(
                state["expert_hbm_bytes"] > budget_bytes for state in (before, after)
            ):
                raise RuntimeError("Expert weights exceeded the configured HBM budget")
            counters = {
                k: after[k] - before[k]
                for k in (
                    "demand_pages",
                    "demand_hits",
                    "prefetches",
                    "useful_prefetches",
                    "useless_prefetches",
                    "h2d_bytes",
                    "d2d_bytes",
                    "exposed_wait_ms",
                )
            }
            counters["demand_hit_rate"] = counters["demand_hits"] / max(
                1, counters["demand_pages"]
            )
            counters["prefetch_accuracy"] = counters["useful_prefetches"] / max(
                1, counters["prefetches"]
            )
            counters["effective_hit_rate"] = (
                counters["demand_hits"] + counters["useful_prefetches"]
            ) / max(1, counters["demand_pages"])
            evidence = dict(
                model=str(args.model),
                server_flags=flags,
                predict=predict,
                concurrency=concurrency,
                slots=args.slots,
                expert_budget_bytes=budget_bytes,
                warmup_tokens=tokens,
                generated_token_ids=measured_ids,
                generated_texts=serving["generated_texts"],
                median_itl_ms=serving["median_itl_ms"],
                output_tokens_per_second=serving["output_throughput"],
                counters=counters,
                before=before,
                after=after,
                device_read_bytes=sum(v[0] - io_start[k][0] for k, v in io_end.items()),
                major_faults=sum(v[1] - io_start[k][1] for k, v in io_end.items()),
                load_host_rss_peak_bytes=load_host_rss_peak_bytes,
                serving_host_rss_peak_bytes=rss_sampler.peak_bytes,
            )
            (directory / "evidence.json").write_text(json.dumps(evidence, indent=2))
            return evidence
        finally:
            rss_sampler.stop()
            terminate_and_kill_process_tree(server)


def compare_performance(pairs):
    verdicts = {}
    for concurrency, measurements in pairs.items():
        latency_improvements = [
            demand["median_itl_ms"] - predict["median_itl_ms"]
            for demand, predict in measurements
        ]
        throughput_improvements = [
            predict["output_tokens_per_second"] - demand["output_tokens_per_second"]
            for demand, predict in measurements
        ]
        repeated = len(measurements) >= 2
        verdicts[concurrency] = dict(
            trials=len(measurements),
            itl_improvements_ms=latency_improvements,
            throughput_improvements_tokens_per_second=throughput_improvements,
            reproducible_itl_improvement=repeated and all(
                value > 0 for value in latency_improvements
            ),
            reproducible_throughput_improvement=repeated and all(
                value > 0 for value in throughput_improvements
            ),
        )
    return verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--prompts", type=int, default=32)
    parser.add_argument("--input-length", type=int, default=128)
    parser.add_argument("--output-length", type=int, default=128)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--warm-dataset", action="store_true")
    parser.add_argument("--seed", type=int, default=1427)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument(
        "--require-performance",
        action="store_true",
        help="Fail unless a low-concurrency case improves the same metric in every pair.",
    )
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--launch-timeout", type=int, default=0)
    parser.add_argument("--load-format", default="safetensors")
    parser.add_argument("--server-arg", action="append", default=[])
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or not args.model.is_dir():
        parser.error("Use Linux and a local safetensors model directory")
    if args.warm_dataset and not args.dataset_path:
        parser.error("A warm-dataset run needs exactly the same local prompt file for both modes")
    if min(
        args.slots,
        args.prompts,
        args.repeats,
        args.input_length,
        args.output_length,
        *args.concurrency,
    ) < 1:
        parser.error("Counts must be positive")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("Concurrency values must be distinct")
    if args.require_performance and args.repeats < 2:
        parser.error("Reproducibility requires at least two paired trials")
    if args.require_performance and args.warm_dataset:
        parser.error("Use fresh measured prompts for the performance gate")
    args.results.mkdir(parents=True, exist_ok=False)
    pairs = {concurrency: [] for concurrency in args.concurrency}
    for repeat in range(args.repeats):
        for concurrency in args.concurrency:
            pair = []
            for predict in (False, True) if repeat % 2 == 0 else (True, False):
                label = "predict" if predict else "demand"
                path = args.results / f"r{repeat}-c{concurrency}-{label}"
                pair.append(run(args, path, predict, concurrency))
            if pair[0]["warmup_tokens"] != pair[1]["warmup_tokens"]:
                raise RuntimeError("Different greedy output IDs in paired runs")
            if pair[0]["generated_token_ids"] != pair[1]["generated_token_ids"]:
                raise RuntimeError("Different output token IDs in paired measured requests")
            if pair[0]["generated_texts"] != pair[1]["generated_texts"]:
                raise RuntimeError("Different generated text in paired measured requests")
            if (
                pair[0]["after"]["expert_hbm_bytes"]
                != pair[1]["after"]["expert_hbm_bytes"]
            ):
                raise RuntimeError("Different expert HBM budgets in paired runs")
            if any(e["device_read_bytes"] or e["major_faults"] for e in pair):
                raise RuntimeError(
                    "Investigate serving-time disk I/O; see evidence.json"
                )
            demand, predict = sorted(pair, key=lambda result: result["predict"])
            pairs[concurrency].append((demand, predict))
    verdicts = compare_performance(pairs)
    (args.results / "performance.json").write_text(json.dumps(verdicts, indent=2))
    if args.require_performance and not any(
        verdict["reproducible_itl_improvement"]
        or verdict["reproducible_throughput_improvement"]
        for verdict in verdicts.values()
    ):
        raise RuntimeError("No reproducible improvement; see performance.json")


if __name__ == "__main__":
    main()
