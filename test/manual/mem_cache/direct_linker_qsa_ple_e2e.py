"""Manual e2e: direct external linker (Mooncake) with QSA compressed indexer +
GDN/Mamba state + PLE side states.

Accuracy: a device hit and an L3 (storage) hit must decode bit-for-bit
identically, with the whole prefix restored from the store and no device hit.
Perf: cold prefill vs device hit vs storage hit, 1-token requests.

Every knob is an env var, so the same script runs on any box that can serve
the model and reach an RDMA device:

    E2E_MODEL            model path (default /models/Qwen4-35B-A3B-FP8)
    E2E_TP               tensor parallel size (default 2)
    E2E_PREFIX_LEN       cached prefix length (default 2560)
    E2E_LOAD_MODE        linker load mode (default layer_wise)
    E2E_ATTN_BACKEND     attention backend (default triton)
    E2E_MEM_FRACTION     --mem-fraction-static (default 0.6)
    E2E_MAX_TOTAL_TOKENS --max-total-tokens (default 16384)
    E2E_NUM_SAMPLES      samples per phase (default 4)
    E2E_MAX_NEW_TOKENS   decode length of the accuracy phase (default 32)
    E2E_DETERMINISTIC    1 adds --enable-deterministic-inference (default 1)
    E2E_NO_CUDA_GRAPH    1 disables the decode and prefill CUDA graphs
    E2E_SERVER_TIMEOUT   server launch timeout in seconds (default 3600)

A request whose length is an exact multiple of the page size never lands in
the tree, so the prefix is sent on its own first and only prefix + suffix is
used for the hit arms.
"""

import os
import random
import statistics
import sys
import time
import traceback

from sglang.test.kits.unified_radix_cache_kit import _random_suffixes
from sglang.test.kl_test_utils import (
    _extract_output_logprobs,
    _flush_cache,
    _generate,
)
from sglang.test.mooncake_utils import MooncakeTestServices
from sglang.test.test_utils import (
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
    unified_radix_tree_server_env,
)

MODEL = os.environ.get("E2E_MODEL", "/models/Qwen4-35B-A3B-FP8")
TP_SIZE = int(os.environ.get("E2E_TP", "2"))
PAGE_SIZE = 64
TRACK_INTERVAL = 128
PREFIX_LEN = int(os.environ.get("E2E_PREFIX_LEN", "1024"))
MAX_NEW_TOKENS = int(os.environ.get("E2E_MAX_NEW_TOKENS", "32"))
NUM_SAMPLES = int(os.environ.get("E2E_NUM_SAMPLES", "4"))
SERVER_TIMEOUT = int(os.environ.get("E2E_SERVER_TIMEOUT", "3600"))
DETERMINISTIC = os.environ.get("E2E_DETERMINISTIC", "1") == "1"
LOAD_MODE = os.environ.get("E2E_LOAD_MODE", "layer_wise")
MEM_FRACTION = os.environ.get("E2E_MEM_FRACTION", "0.6")
MAX_TOTAL_TOKENS = os.environ.get("E2E_MAX_TOTAL_TOKENS", "16384")
ATTN_BACKEND = os.environ.get("E2E_ATTN_BACKEND", "triton")


def make_input_ids(num_samples, length, seed=7):
    rng = random.Random(seed)
    return [
        [rng.randrange(10, 100_000) for _ in range(length)] for _ in range(num_samples)
    ]


def timed_generate(base_url, ids, max_new_tokens, **kwargs):
    t0 = time.perf_counter()
    result = _generate(base_url, [ids], max_new_tokens, **kwargs)[0]
    return result, (time.perf_counter() - t0) * 1e3


def details_of(result):
    meta = result["meta_info"]
    return meta["cached_tokens"], (meta.get("cached_tokens_details") or {})


def main():
    base_url = f"http://127.0.0.1:{find_available_port(30000)}"
    mooncake = MooncakeTestServices()
    mooncake.start()
    print(
        f"[e2e] mooncake up: master={mooncake.master_port} store={mooncake.store_port} "
        f"device={mooncake.device}",
        flush=True,
    )

    other_args = [
        "--trust-remote-code",
        "--tp-size",
        str(TP_SIZE),
        "--page-size",
        str(PAGE_SIZE),
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--mamba-track-interval",
        str(TRACK_INTERVAL),
        "--mem-fraction-static",
        MEM_FRACTION,
        "--max-total-tokens",
        MAX_TOTAL_TOKENS,
        "--max-running-requests",
        "1",
        "--attention-backend",
        ATTN_BACKEND,
        "--enable-cache-report",
        "--enable-unified-cache-external-linker",
        "--unified-cache-external-linker-config",
        f'{{"load_mode":"{LOAD_MODE}"}}',
    ]
    if DETERMINISTIC:
        other_args.append("--enable-deterministic-inference")
    if os.environ.get("E2E_NO_CUDA_GRAPH") == "1":
        other_args += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]

    print(f"[e2e] launching {MODEL} tp={TP_SIZE} load_mode={LOAD_MODE}", flush=True)
    process = popen_launch_server(
        MODEL,
        base_url,
        timeout=SERVER_TIMEOUT,
        other_args=other_args,
        env=unified_radix_tree_server_env("python", **mooncake.server_env()),
    )
    try:
        input_ids = make_input_ids(NUM_SAMPLES, PREFIX_LEN + 1)
        prompts = [list(ids[: PREFIX_LEN + 1]) for ids in input_ids]

        print("[e2e] warming device cache", flush=True)
        for ids in prompts:
            _generate(base_url, [ids], 1)

        requests = [
            prompt + suffix
            for prompt, suffix in zip(
                prompts, _random_suffixes(len(prompts), PAGE_SIZE - 1, seed=100)
            )
        ]

        def run():
            return [
                _generate(base_url, [ids], MAX_NEW_TOKENS, return_logprob=True)[0]
                for ids in requests
            ]

        print("[e2e] device hit pass", flush=True)
        device_results = run()
        print("[e2e] flushing device cache", flush=True)
        _flush_cache(base_url)
        print("[e2e] L3 hit pass", flush=True)
        l3_results = run()

        failures = []
        for i, (device, l3) in enumerate(zip(device_results, l3_results)):
            for label, result in (("device", device), ("l3", l3)):
                cached, details = details_of(result)
                storage = int(details.get("storage", 0))
                device_hits = int(details.get("device", 0))
                ratio = storage / PREFIX_LEN
                print(
                    f"[e2e] sample={i} {label}: cached_tokens={cached} "
                    f"storage={storage} ({ratio:.1%}) device={device_hits} "
                    f"details={details}",
                    flush=True,
                )
                if cached != PREFIX_LEN:
                    failures.append(
                        f"sample {i} {label}: cached_tokens={cached} != {PREFIX_LEN}"
                    )
                if label == "device" and storage:
                    failures.append(f"sample {i} device pass hit storage={storage}")
                if label == "l3":
                    if ratio < 0.9:
                        failures.append(
                            f"sample {i} l3: only {ratio:.1%} restored from the store"
                        )
                    if device_hits:
                        failures.append(
                            f"sample {i} l3: {device_hits} tokens came from the device"
                        )
            if l3["output_ids"] != device["output_ids"]:
                failures.append(f"sample {i}: output_ids differ")
            if _extract_output_logprobs(l3) != _extract_output_logprobs(device):
                failures.append(f"sample {i}: output logprobs differ")

        print("[e2e] === perf: 1-token requests ===", flush=True)
        # Each sample gets a fresh prefix and sends the bare prefix first: that
        # is the shape the accuracy pass above proved lands in the tree and in
        # the store. The two hit arms then send prefix+suffix, exactly as there.
        perf_prompts = make_input_ids(NUM_SAMPLES, PREFIX_LEN + 1, seed=2024)
        perf_suffixes = _random_suffixes(NUM_SAMPLES, PAGE_SIZE - 1, seed=2025)
        cold_ms, device_ms, l3_ms = [], [], []
        for i, (prompt, suffix) in enumerate(zip(perf_prompts, perf_suffixes)):
            result, ms = timed_generate(base_url, prompt, 1)
            cold_ms.append(ms)
            cold_cached, cold_details = details_of(result)
            result, ms = timed_generate(base_url, prompt + suffix, 1)
            device_ms.append(ms)
            device_cached, device_details = details_of(result)
            _flush_cache(base_url)
            result, ms = timed_generate(base_url, prompt + suffix, 1)
            l3_ms.append(ms)
            l3_cached, l3_details = details_of(result)
            print(
                f"[perf] sample={i} cold={cold_ms[-1]:.1f}ms device={device_ms[-1]:.1f}ms "
                f"l3={l3_ms[-1]:.1f}ms",
                flush=True,
            )
            for label, cached, details in (
                ("cold", cold_cached, cold_details),
                ("device", device_cached, device_details),
                ("l3", l3_cached, l3_details),
            ):
                print(
                    f"[perf]   {label}: cached={cached} details={details}", flush=True
                )
            if cold_cached:
                failures.append(
                    f"perf {i}: cold arm was not cold (cached={cold_cached} {cold_details})"
                )
            if int(device_details.get("device", 0)) != PREFIX_LEN or int(
                device_details.get("storage", 0)
            ):
                failures.append(
                    f"perf {i}: device arm is not a device hit ({device_details})"
                )
            if int(l3_details.get("storage", 0)) != PREFIX_LEN:
                failures.append(f"perf {i}: l3 arm is not a storage hit ({l3_details})")

        def summarize(name, values):
            if not values:
                return
            print(
                f"[perf] {name}: median={statistics.median(values):.1f}ms "
                f"min={min(values):.1f}ms max={max(values):.1f}ms",
                flush=True,
            )

        summarize("cold prefill", cold_ms)
        summarize("device hit", device_ms)
        summarize("storage hit", l3_ms)

        if failures:
            print("[e2e] FAIL", flush=True)
            for f in failures:
                print("  -", f, flush=True)
            return 1
        print("[e2e] PASS: L3 hit decodes bit-for-bit like a device hit", flush=True)
        return 0
    finally:
        terminate_and_kill_process_tree(process, wait_timeout=60)
        mooncake.stop()


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 2
    print(f"[e2e] exit={rc}", flush=True)
    sys.exit(rc)
