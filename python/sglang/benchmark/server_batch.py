"""
Benchmark the latency of running a single batch with a server.

This script launches a server, or connects to a running one with --base-url, and uses the HTTP interface.
It accepts server arguments (the same as launch_server.py) and benchmark arguments (e.g., batch size, input lengths).
With --base-url, no server is launched and no model is needed: results name the server's model unless --model-path is given.

Usage:
python3 -m sglang.benchmark.server_batch --model meta-llama/Meta-Llama-3.1-8B --batch-size 1 16 64 --input-len 1024 --output-len 8

python3 -m sglang.benchmark.server_batch --base-url http://localhost:30000 --batch-size 16 --input-len 1024 --output-len 8
python3 -m sglang.benchmark.server_batch --base-url http://localhost:30000 --batch-size 16 --input-len 1024 --output-len 8 --show-report --profile --profile-by-stage
python3 -m sglang.benchmark.server_batch --base-url http://localhost:30000 --batch-size 16 --input-len 1024 --output-len 8 --result-filename results.jsonl --profile
"""

import argparse
import dataclasses
import itertools
import json
import os
import random
import re
import threading
import time
import warnings
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import nullcontext
from functools import lru_cache
from typing import ClassVar, List, Optional, Tuple

import numpy as np
import requests
from pydantic import BaseModel
from tabulate import tabulate
from transformers import AutoProcessor, PreTrainedTokenizer

from sglang.benchmark.datasets import DATASET_MAPPING, DatasetRow
from sglang.benchmark.datasets.generated_shared_prefix import (
    GeneratedSharedPrefixDataset,
)
from sglang.benchmark.datasets.longbench_v2 import LongBenchV2Dataset
from sglang.benchmark.datasets.mmmu import MMMUDataset
from sglang.benchmark.datasets.random import RandomDataset
from sglang.benchmark.endpoint import DEFAULT_TIMEOUT, acquire_endpoint
from sglang.benchmark.options import (
    BatchRunArgs,
    DatasetArgs,
    LoraArgs,
    RequestArgs,
    ServerEndpointArgs,
    ServerProfileArgs,
)
from sglang.benchmark.stream_metrics import (
    BatchStreamRecorder,
    validate_finish_reason,
)
from sglang.benchmark.traffic_requests import get_server_info, server_accept_length
from sglang.benchmark.utils import dp_listener_urls, get_processor, get_tokenizer
from sglang.profiler import run_profile
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_blackwell
from sglang.srt.utils.auth import admin_auth_headers
from sglang.test.nightly_bench_utils import save_results_as_pydantic_models
from sglang.test.test_utils import is_in_ci, write_github_step_summary

# Replay recorded text prompts (encoded client-side); recorded completion
# lens are ignored -- --output-len caps every request.
REPLAY_TEXT_DATASETS = ("sharegpt", "custom")


def get_cache_tokens_from_metrics(url: str) -> Optional[tuple]:
    """
    Get cached_tokens_total and prompt_tokens_total from Prometheus /metrics endpoint.
    Returns (cached_tokens_total, prompt_tokens_total) or None if metrics are not available.
    """
    try:
        response = requests.get(url + "/metrics", timeout=5)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError:
            return None

        # Parse Prometheus text format
        # Looking for: sglang:cached_tokens_total{...} <value>
        #              sglang:prompt_tokens_total{...} <value>
        cached_tokens_total = 0.0
        prompt_tokens_total = 0.0

        for line in response.text.split("\n"):
            if line.startswith("sglang:cached_tokens_total{"):
                match = re.search(
                    r"sglang:cached_tokens_total\{[^}]*\}\s+([\d.eE+-]+)", line
                )
                if match:
                    cached_tokens_total += float(match.group(1))
            elif line.startswith("sglang:prompt_tokens_total{"):
                match = re.search(
                    r"sglang:prompt_tokens_total\{[^}]*\}\s+([\d.eE+-]+)", line
                )
                if match:
                    prompt_tokens_total += float(match.group(1))

        return (cached_tokens_total, prompt_tokens_total)
    except Exception as e:
        print(f"Warning: Failed to get cache tokens from metrics: {e}")
        return None


def calculate_cache_hit_rate(
    before: Optional[tuple], after: Optional[tuple]
) -> Optional[float]:
    """
    Calculate cache hit rate from before/after metrics snapshots.
    Returns cached_tokens_delta / prompt_tokens_delta for the benchmark run.
    """
    if before is None or after is None:
        return None

    cached_delta = after[0] - before[0]
    prompt_delta = after[1] - before[1]

    if prompt_delta > 0:
        return cached_delta / prompt_delta
    return None


def _get_cache_tokens_once_counted(
    url: str, prompt_tokens: Optional[float], timeout_s: float = 30.0
) -> Optional[tuple]:
    """`get_cache_tokens_from_metrics` once /metrics counts at least
    `prompt_tokens` prompt tokens (None: read right away).

    A server with one listener per DP rank serves /metrics from one of them,
    which sees the other listeners' counters only after a delay; waiting for
    the prompt tokens this client sent keeps a before/after delta exact.
    """
    if prompt_tokens is not None:
        deadline = time.perf_counter() + timeout_s
    while prompt_tokens is not None:
        metrics = get_cache_tokens_from_metrics(url)
        if metrics is None or metrics[1] >= prompt_tokens:
            break
        if time.perf_counter() >= deadline:
            print(
                f"WARNING: /metrics counted {metrics[1]:.0f} prompt tokens after "
                f"{timeout_s:.0f} s, short of the {prompt_tokens:.0f} sent; the "
                f"cache hit rate may be off."
            )
            break
        time.sleep(0.1)
    return get_cache_tokens_from_metrics(url)


@dataclasses.dataclass
class ServerBatchArgs(
    BatchRunArgs,
    ServerEndpointArgs,
    ServerProfileArgs,
    LoraArgs,
    RequestArgs,
    DatasetArgs,
):
    profile_steps: Optional[int] = 5
    dataset_name: str = "random"
    gsp_num_groups: int = 1

    # Accepted for one release; server_batch benchmarks an SGLang server only.
    backend: Optional[str] = None

    client_stream_interval: int = 1
    input_len_list: str = ""
    local_tokenizer_path: str = ""
    skip_warmup: bool = False
    skip_token_capacity_check: bool = False
    show_report: bool = False
    fixed_prompt_file: str = ""
    parallel_batch: bool = False
    pydantic_result_filename: Optional[str] = None
    append_to_github_summary: bool = True
    cache_hit_rate: float = 0.0
    flush_hicache_storage: bool = False
    server_args_for_metrics: Optional[List[str]] = None
    enable_multi_batch: bool = False

    DATASET_NAMES: ClassVar[Tuple[str, ...]] = (
        "mmmu",
        "random",
        "random-ids",
        "generated-shared-prefix",
        "sharegpt",
        "custom",
        "longbench_v2",
    )
    DATASET_NAME_HELP: ClassVar[str] = (
        "Name of the dataset to benchmark on. sharegpt and custom replay recorded "
        "text prompts with --output-len in place of their recorded output lengths."
    )

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser):
        super().add_cli_args(parser)
        parser.add_argument(
            "--backend",
            type=str,
            choices=["sglang"],
            default=cls.backend,
            help="Deprecated and will be removed in the next release.",
        )
        parser.add_argument(
            "--client-stream-interval",
            type=int,
            default=cls.client_stream_interval,
        )
        parser.add_argument(
            "--input-len-list",
            type=str,
            default=cls.input_len_list,
            help="Comma-separated per-request input lengths for random/random-ids "
            "batches: request i gets entry i modulo the list length, and the "
            "reported input_len is the batch's mean.",
        )
        parser.add_argument(
            "--local-tokenizer-path",
            type=str,
            default=cls.local_tokenizer_path,
            help=(
                "Local tokenizer path to use when benchmarking an external "
                "SGLang server via --base-url. Defaults to the tokenizer path "
                "reported by /server_info."
            ),
        )
        parser.add_argument("--skip-warmup", action="store_true")
        parser.add_argument(
            "--skip-token-capacity-check",
            action="store_true",
            help="Skip the raw-token capacity check; keep max-running-requests checks.",
        )
        parser.add_argument("--show-report", action="store_true")
        parser.add_argument(
            "--fixed-prompt-file",
            type=str,
            default=cls.fixed_prompt_file,
            help="Use this file's prompt for every request in the batch, "
            "bypassing --dataset-name.",
        )
        parser.add_argument("--parallel-batch", action="store_true")
        parser.add_argument(
            "--pydantic-result-filename",
            type=str,
            default=cls.pydantic_result_filename,
            help="Store the results as pydantic models in the JSON format to this file.",
        )
        parser.add_argument(
            "--no-append-to-github-summary",
            action="store_false",
            dest="append_to_github_summary",
            help="Disable appending the output of this run to github ci summary",
        )
        parser.add_argument(
            "--cache-hit-rate",
            type=float,
            default=cls.cache_hit_rate,
            help="Cache hit rate for benchmarking (0.0-1.0). "
            "0.0 means no cache hits (flush all), 0.4 means 40%% of input tokens are cached.",
        )
        parser.add_argument(
            "--flush-hicache-storage",
            action="store_true",
            default=cls.flush_hicache_storage,
            help="Also clear the hierarchical cache's storage tier before each case; "
            "/flush_cache resets the radix tree and the host tier only.",
        )
        parser.add_argument(
            "--server-args-for-metrics",
            type=str,
            nargs="*",
            default=None,
            help="Server launch arguments to record in metrics output (for tracking configurations).",
        )
        parser.add_argument(
            "--enable-multi-batch",
            action="store_true",
            help=(
                "Allow --batch-size to exceed the server's "
                "effective_max_running_requests_per_dp * num_dp_ranks. The surplus "
                "requests are queued by the scheduler and promoted as slots "
                "free, so the batch is served as multiple sequential batches "
                "at the running-batch cap. Useful for stabilizing throughput "
                "measurements: driving more total prompts through a "
                "fixed running batch amortizes per-request prefill and "
                "first-step transients into steady-state decode. "
                "NOTE: only `overall_throughput` (= total_tokens / wall_time) "
                "is meaningful in this mode; input_throughput, "
                "output_throughput, last_ttft, and ITL assume one-shot "
                "batching and will be misleading."
            ),
        )


# The old name, kept for callers outside the repo for one release.
BenchArgs = ServerBatchArgs


class ServerBatchResult(BaseModel):
    run_name: str
    batch_size: int
    input_len: int
    output_len: int
    latency: float
    input_throughput: float
    output_throughput: float
    overall_throughput: float
    last_ttft: float
    last_gen_throughput: float
    acc_length: float
    total_output_tokens: Optional[int] = None
    num_early_stopped: Optional[int] = None
    steady_state_output_throughput: Optional[float] = None
    steady_state_window_s: Optional[float] = None
    cache_hit_rate: Optional[float] = None
    profile_link: Optional[str] = None

    def dump_to_jsonl(self, result_filename: str):
        with open(result_filename, "a") as fout:
            res = {
                "run_name": self.run_name,
                "batch_size": self.batch_size,
                "input_len": self.input_len,
                "output_len": self.output_len,
                "latency": round(self.latency, 4),
                "input_throughput": round(self.input_throughput, 2),
                "output_throughput": round(self.output_throughput, 2),
                "overall_throughput": round(self.overall_throughput, 2),
                "last_ttft": round(self.last_ttft, 4),
                "last_gen_throughput": round(self.last_gen_throughput, 2),
                "acc_length": round(self.acc_length, 2),
                "total_output_tokens": self.total_output_tokens,
                "num_early_stopped": self.num_early_stopped,
                "steady_state_output_throughput": (
                    round(self.steady_state_output_throughput, 2)
                    if self.steady_state_output_throughput is not None
                    else None
                ),
                "steady_state_window_s": (
                    round(self.steady_state_window_s, 4)
                    if self.steady_state_window_s is not None
                    else None
                ),
                "cache_hit_rate": (
                    round(self.cache_hit_rate, 4)
                    if self.cache_hit_rate is not None
                    else None
                ),
            }
            fout.write(json.dumps(res) + "\n")


# The old name, kept for callers outside the repo for one release.
BenchOneCaseResult = ServerBatchResult


def _http_session(trust_env: bool) -> requests.Session:
    """A session for one request; `trust_env=False` skips the environment's
    proxy. Requests to DP rank listeners do: the server publishes them at its
    own address, which a proxy bypass list covering only loopback misses."""
    session = requests.Session()
    session.trust_env = trust_env
    return session


def _warmup_cache(
    url: str,
    input_ids: List[List[int]],
    input_len: int,
    cache_hit_rate: float,
    dataset_name: str = "random",
    image_data: Optional[List] = None,
    trust_env: bool = True,
):
    """Warm up the cache by sending prefix tokens to populate the radix/prefix cache.

    Args:
        url: Server URL
        input_ids: List of input token id lists
        input_len: Length of input tokens
        cache_hit_rate: Fraction of input tokens to cache (0.0-1.0)
        dataset_name: Name of the dataset (used to determine if image data should be included)
        image_data: Optional image data for VLM models
        trust_env: False to skip the environment's proxy (see `_http_session`)
    """
    cached_token_len = int(input_len * cache_hit_rate)
    if cached_token_len <= 0:
        return

    print(
        f"Warming up cache with {cache_hit_rate * 100:.1f}% hit rate "
        f"({cached_token_len} tokens per request)"
    )
    # Create prefix input_ids for cache warming
    cache_warmup_input_ids = [ids[:cached_token_len] for ids in input_ids]

    cache_warmup_payload = {
        "input_ids": cache_warmup_input_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 1,  # Minimal output, just to populate cache
            "ignore_eos": True,
        },
        "stream": False,
    }
    if dataset_name == "mmmu" and image_data is not None:
        # include image data in cache warmup
        cache_warmup_payload["image_data"] = image_data

    with _http_session(trust_env) as session:
        warmup_response = session.post(
            url + "/generate",
            json=cache_warmup_payload,
            timeout=DEFAULT_TIMEOUT,
        )
    warmup_response.raise_for_status()
    print("Cache warmup completed")


def _flush_cache_with_retry(
    url: str, endpoint: str, max_retries: int = 3, admin_api_key: Optional[str] = None
):
    """Post to a cache flush endpoint with retries on failure."""
    headers = admin_auth_headers(admin_api_key)
    for attempt in range(max_retries):
        try:
            response = requests.post(
                url + endpoint, headers=headers, timeout=DEFAULT_TIMEOUT
            )
            if response.status_code == 200:
                return
            if attempt >= max_retries - 1:
                response.raise_for_status()
        except requests.RequestException:
            if attempt >= max_retries - 1:
                raise
        time.sleep(2)


# /generate fields holding one entry per prompt of a batch.
_PER_PROMPT_FIELDS = ("input_ids", "image_data", "lora_path")


def _round_robin_parts(batch_size: int, num_parts: int) -> List[List[int]]:
    """Batch indices per part, prompt i in part i % num_parts (as the DP
    controller places a batch's prompts on ranks); empty parts are dropped."""
    parts = [list(range(part, batch_size, num_parts)) for part in range(num_parts)]
    return [indices for indices in parts if indices]


def _sub_batch_payload(payload: dict, indices: List[int]) -> dict:
    """`payload` restricted to the prompts at `indices`; shared fields as is."""
    sub_payload = dict(payload)
    for field in _PER_PROMPT_FIELDS:
        if isinstance(payload.get(field), list):
            sub_payload[field] = [payload[field][i] for i in indices]
    return sub_payload


def _stream_sub_batch(
    gen_url: str,
    body: bytes,
    indices: List[int],
    recorder: BatchStreamRecorder,
    ignore_eos: bool,
    trust_env: bool,
    lock,
    stop: Optional[threading.Event],
) -> None:
    """Stream one batched /generate into `recorder`, its chunk index i
    recorded as batch index indices[i]. Returns early once `stop` is set."""
    with (
        _http_session(trust_env) as session,
        session.post(
            gen_url,
            data=body,
            headers={"Content-Type": "application/json"},
            stream=True,
            timeout=DEFAULT_TIMEOUT,
        ) as response,
    ):
        response.raise_for_status()
        for chunk in response.iter_lines(decode_unicode=False):
            if stop is not None and stop.is_set():
                return
            chunk = chunk.decode("utf-8")
            if chunk and chunk.startswith("data:"):
                if chunk == "data: [DONE]":
                    break
                data = json.loads(chunk[5:].strip("\n"))
                if "error" in data:
                    raise RuntimeError(f"Request has failed. {data}.")

                finish_reason = data["meta_info"]["finish_reason"]
                if finish_reason is not None:
                    validate_finish_reason(finish_reason, ignore_eos=ignore_eos)
                # Chunk times are taken under the lock, so the recorder sees
                # them in order across concurrent sub-batches.
                with lock:
                    recorder.record_chunk(
                        index=indices[data["index"]],
                        completion_tokens=data["meta_info"]["completion_tokens"],
                        finish_type=(
                            finish_reason["type"] if finish_reason is not None else None
                        ),
                        now=time.perf_counter(),
                    )


def _stream_batch(
    sub_batches: List[Tuple[str, bytes, List[int]]],
    recorder: BatchStreamRecorder,
    ignore_eos: bool,
    trust_env: bool,
) -> None:
    """Stream a batched /generate into `recorder`, as `sub_batches` of
    (/generate URL, encoded body, batch indices of its prompts).

    With several sub-batches (one per DP rank listener), they stream
    concurrently into the one recorder under their batch indices, so its
    timings and token counts cover the whole batch. A failed sub-batch fails
    the call and stops the rest.
    """
    if len(sub_batches) == 1:
        _stream_sub_batch(
            *sub_batches[0],
            recorder,
            ignore_eos,
            trust_env,
            nullcontext(),
            None,
        )
        return

    lock = threading.Lock()
    stop = threading.Event()
    failed = None
    with ThreadPoolExecutor(max_workers=len(sub_batches)) as pool:
        futures = [
            pool.submit(
                _stream_sub_batch,
                gen_url,
                body,
                indices,
                recorder,
                ignore_eos,
                trust_env,
                lock,
                stop,
            )
            for gen_url, body, indices in sub_batches
        ]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        failed = next((f for f in done if f.exception() is not None), None)
        if failed is not None:
            # The other streams return at their next chunk, closing their
            # connections; leaving the pool waits for them.
            stop.set()
    if failed is not None:
        failed.result()


def _server_info_field(server_info: dict, name: str):
    """A field of /server_info; a PD router reports its prefill workers' instead."""
    if name in server_info:
        return server_info[name]
    if "prefill" in server_info:
        return server_info["prefill"][0][name]
    return None


@lru_cache(maxsize=None)
def _load_hf_config(name_or_path: str):
    if not name_or_path:
        return None

    from transformers import AutoConfig

    try:
        return AutoConfig.from_pretrained(name_or_path, trust_remote_code=True)
    except Exception as e:
        print(
            f"Warning: could not load config for {name_or_path!r} ({e}); "
            "falling back to the HF chat template for --apply-chat-template."
        )
        return None


def _encode_fixed_prompt(
    tok_inner, prompt_text: str, apply_chat_template: bool
) -> List[int]:
    if not apply_chat_template:
        return tok_inner.encode(prompt_text)

    from sglang.srt.entrypoints.openai.chat_encoding import (
        encode_simple_chat,
        resolve_chat_encoding_spec,
    )

    hf_config = _load_hf_config(getattr(tok_inner, "name_or_path", "") or "")
    spec = (
        resolve_chat_encoding_spec(hf_config=hf_config, tokenizer=tok_inner)
        if hf_config is not None
        else None
    )
    return encode_simple_chat(
        tokenizer=tok_inner,
        spec=spec,
        messages=[{"role": "user", "content": prompt_text}],
    )


def _load_dataset_rows(
    bench_args: ServerBatchArgs,
    batch_size: int,
    input_len: int,
    output_len: int,
    tokenizer: PreTrainedTokenizer | AutoProcessor,
    model_id: Optional[str],
) -> List[DatasetRow]:
    """One batch of --dataset-name rows."""
    dataset_name = bench_args.dataset_name
    if dataset_name in ("random", "random-ids"):
        dataset = RandomDataset(
            input_len=input_len,
            output_len=output_len,
            num_requests=batch_size,
            range_ratio=1.0,
            dataset_path=bench_args.dataset_path,
            return_text=False,
            random_sample=dataset_name == "random",
        )
    elif dataset_name == "mmmu":
        dataset = MMMUDataset(
            num_requests=batch_size, backend="sglang", fixed_output_len=output_len
        )
    elif dataset_name == "generated-shared-prefix":
        num_groups = min(bench_args.gsp_num_groups, batch_size)
        dataset = GeneratedSharedPrefixDataset(
            num_groups=num_groups,
            prompts_per_group=(batch_size + num_groups - 1) // num_groups,
            system_prompt_len=bench_args.gsp_system_prompt_len,
            question_len=bench_args.gsp_question_len,
            output_len=bench_args.gsp_output_len,
            range_ratio=1.0,
            seed=bench_args.seed,
            fast_prepare=False,
            send_routing_key=False,
            num_turns=1,
            ordered=False,
        )
    elif dataset_name == "longbench_v2":
        dataset = LongBenchV2Dataset(
            dataset_path=bench_args.dataset_path,
            num_requests=batch_size,
            fixed_output_len=None,
            context_len=None,
        )
    elif dataset_name in REPLAY_TEXT_DATASETS:
        dataset = DATASET_MAPPING[dataset_name](
            dataset_path=bench_args.dataset_path,
            num_requests=batch_size,
            fixed_output_len=None,
            context_len=None,
            prompt_suffix="",
            apply_chat_template=bench_args.apply_chat_template,
        )
    else:
        supported_datasets = (
            "random",
            "random-ids",
            "mmmu",
            "generated-shared-prefix",
            "longbench_v2",
        ) + REPLAY_TEXT_DATASETS
        raise ValueError(
            f"Unsupported dataset for batch benchmark: {dataset_name}. "
            f"Supported: {supported_datasets}"
        )
    return dataset.load(tokenizer=tokenizer, model_id=model_id)


def run_one_case(
    url: str,
    bench_args: ServerBatchArgs,
    batch_size: int,
    input_len: int,
    output_len: int,
    tokenizer: PreTrainedTokenizer | AutoProcessor,
    admin_api_key: Optional[str] = None,
    listener_urls: Optional[List[str]] = None,
    trace_prefix: Optional[str] = None,
):
    """Run one batch of `bench_args` against `url`, under the profiler with
    this trace prefix when `trace_prefix` is given. With `listener_urls`
    (every DP rank's listener, see `dp_listener_urls`), the batch's /generate
    and its cache warmup are spread over them; control and metrics requests
    still go to `url`, whose server fans them out to every rank."""
    ignore_eos = not bench_args.disable_ignore_eos
    # Where the batch's prompts go; item i goes to gen_bases[i % len(gen_bases)].
    gen_bases = listener_urls or [url]
    _flush_cache_with_retry(url, "/flush_cache", admin_api_key=admin_api_key)
    # /flush_cache resets the radix tree and the host tier; a storage tier
    # persists across it and would serve the same prompts on the next case.
    if bench_args.flush_hicache_storage:
        _flush_cache_with_retry(
            url, "/hicache/storage-backend/clear", admin_api_key=admin_api_key
        )

    tok_inner = getattr(tokenizer, "tokenizer", tokenizer)
    if bench_args.fixed_prompt_file:
        with open(bench_args.fixed_prompt_file) as f:
            prompt_ids = _encode_fixed_prompt(
                tok_inner, f.read(), bench_args.apply_chat_template
            )
        input_ids = [list(prompt_ids) for _ in range(batch_size)]
        input_len = len(prompt_ids)
        image_data = None
    else:
        input_requests = _load_dataset_rows(
            bench_args,
            batch_size,
            input_len,
            output_len,
            tokenizer,
            model_id=getattr(tok_inner, "name_or_path", None),
        )

        if bench_args.dataset_name == "generated-shared-prefix":
            input_requests = input_requests[:batch_size]
            input_ids = [tokenizer.encode(req.prompt) for req in input_requests]
            input_len = sum(len(ids) for ids in input_ids) // len(input_ids)
            output_len = bench_args.gsp_output_len
            image_data = None
        elif bench_args.dataset_name == "mmmu":
            input_ids = [tok_inner.encode(req.prompt) for req in input_requests]
            image_data = [req.image_data for req in input_requests]
        elif bench_args.dataset_name == "longbench_v2":
            # Real long documents, so the requested ISL is a TRUNCATION rather
            # than one short message tiled up to length. Truncate to exactly
            # input_len (instead of averaging, as the replay datasets do) so the
            # shape under test matches the tiled `random` arm token for token
            # and the only variable left is how the prompts route.
            input_ids = [tok_inner.encode(req.prompt) for req in input_requests]
            input_ids = [ids[:input_len] for ids in input_ids if len(ids) >= input_len]
            if len(input_ids) < batch_size:
                raise ValueError(
                    f"longbench_v2 yielded only {len(input_ids)} prompts of >= "
                    f"{input_len} tokens for batch size {batch_size}"
                )
            input_ids = input_ids[:batch_size]
            image_data = None
        elif bench_args.dataset_name in REPLAY_TEXT_DATASETS:
            if len(input_requests) < batch_size:
                raise ValueError(
                    f"{bench_args.dataset_name} produced only "
                    f"{len(input_requests)} usable prompts for batch size "
                    f"{batch_size}; use a smaller batch size or a larger dataset."
                )
            input_ids = [tok_inner.encode(req.prompt) for req in input_requests]
            input_len = sum(len(ids) for ids in input_ids) // len(input_ids)
            image_data = None
        else:
            input_ids = [req.prompt for req in input_requests]
            image_data = None
            if bench_args.input_len_list:
                lens = _batch_input_lens(bench_args.input_len_list, batch_size)
                input_ids = [
                    (ids * (n // len(ids) + 1))[:n] for ids, n in zip(input_ids, lens)
                ]
                input_len = sum(lens) // batch_size

    payload = {
        "sampling_params": {
            "temperature": bench_args.temperature,
            "max_new_tokens": output_len,
            "ignore_eos": ignore_eos,
            "stream_interval": bench_args.client_stream_interval,
        },
        "return_logprob": bench_args.return_logprob,
        "stream": True,
        **(
            {"parallel_batch": bench_args.parallel_batch}
            if bench_args.parallel_batch
            else {}
        ),
    }
    payload["input_ids"] = input_ids
    if image_data is not None:
        payload["image_data"] = image_data
    if bench_args.fake_prefill:
        payload["bootstrap_host"] = FAKE_BOOTSTRAP_HOST
        payload["bootstrap_room"] = 0
    if bench_args.lora_name:
        # SGLang /generate accepts lora_path as either a string (applied
        # to every prompt) or a list matching the batch size (per-prompt
        # adapter). See io_struct.GenerateReqInput._normalize_lora_path.
        if len(bench_args.lora_name) == 1:
            payload["lora_path"] = bench_args.lora_name[0]
        else:
            payload["lora_path"] = list(
                itertools.islice(
                    bench_args.sample_lora_names(seed=bench_args.seed), batch_size
                )
            )

    # Over several listeners, /metrics catches up with the requests sent through
    # the others only after a delay: count the prompt tokens sent from here on,
    # and read /metrics once it has counted them (when the server serves it).
    prompt_tokens_sent = None
    if len(gen_bases) > 1:
        baseline = get_cache_tokens_from_metrics(url)
        if baseline is not None:
            prompt_tokens_sent = baseline[1]

    # Warm up cache if cache_hit_rate > 0.0, each prefix on the listener (DP
    # rank) that serves its prompt below.
    if bench_args.cache_hit_rate > 0.0:
        if prompt_tokens_sent is not None:
            cached_token_len = int(input_len * bench_args.cache_hit_rate)
            prompt_tokens_sent += sum(len(ids[:cached_token_len]) for ids in input_ids)
        for gen_base, indices in zip(
            gen_bases, _round_robin_parts(len(input_ids), len(gen_bases))
        ):
            _warmup_cache(
                url=gen_base,
                input_ids=[input_ids[i] for i in indices],
                input_len=input_len,
                cache_hit_rate=bench_args.cache_hit_rate,
                dataset_name=bench_args.dataset_name,
                image_data=(
                    [image_data[i] for i in indices] if image_data is not None else None
                ),
                trust_env=not listener_urls,
            )

    # Turn on profiler
    profile_link = None
    if trace_prefix is not None:
        profile_link: str = run_profile(
            url=url,
            num_steps=bench_args.profile_steps,
            activities=bench_args.profile_activities,
            output_dir=bench_args.profile_output_dir,
            profile_by_stage=bench_args.profile_by_stage,
            profile_prefix=trace_prefix,
            start_step=bench_args.profile_start_step,
            admin_api_key=admin_api_key,
        )

    # Get metrics before the request (for cache hit rate calculation)
    metrics_before = _get_cache_tokens_once_counted(url, prompt_tokens_sent)

    # Run the request
    sub_batches = [
        (
            gen_base + "/generate",
            json.dumps(_sub_batch_payload(payload, indices)).encode(),
            indices,
        )
        for gen_base, indices in zip(
            gen_bases, _round_robin_parts(len(input_ids), len(gen_bases))
        )
    ]
    tic = time.perf_counter()
    # mmmu can silently return fewer prompts than requested.
    recorder = BatchStreamRecorder(batch_size=len(input_ids))
    _stream_batch(sub_batches, recorder, ignore_eos, trust_env=not listener_urls)
    missing = recorder.missing_indices()
    if missing:
        raise RuntimeError(f"No stream chunk received for request indices {missing}.")
    last_ttft = recorder.all_started_time - tic

    # Compute metrics
    latency = time.perf_counter() - tic
    total_output_tokens = recorder.total_output_tokens
    num_early_stopped = recorder.num_early_stopped
    steady_state_window = recorder.steady_state_window()
    if ignore_eos and bench_args.dataset_name not in REPLAY_TEXT_DATASETS:
        # Historical numerator; CI throughput floors are calibrated to it.
        decode_window_tokens = float(total_output_tokens)
    else:
        # Count only tokens generated inside the denominator's window.
        decode_window_tokens = total_output_tokens - recorder.tokens_before_all_started
    steady_state_output_throughput = (
        steady_state_window.output_throughput
        if steady_state_window is not None
        else None
    )
    if ignore_eos and total_output_tokens != batch_size * output_len:
        print(
            f"WARNING: generated {total_output_tokens} tokens but requested "
            f"{batch_size * output_len}; the server clamped max_new_tokens or "
            f"served fewer prompts, so throughput uses the actual count."
        )

    if bench_args.dataset_name in REPLAY_TEXT_DATASETS:
        total_input_tokens = sum(len(ids) for ids in input_ids)
    else:
        total_input_tokens = batch_size * input_len
    input_throughput = total_input_tokens / last_ttft
    output_throughput = decode_window_tokens / (latency - last_ttft)
    overall_throughput = (total_input_tokens + total_output_tokens) / latency

    server_info = get_server_info(url, timeout=DEFAULT_TIMEOUT)
    acc_length = server_accept_length(server_info)
    if acc_length is None:
        acc_length = -1
    last_gen_throughput = -1
    for internal_state in server_info.get("internal_states", []):
        val_thr = internal_state.get("last_gen_throughput")
        if val_thr is not None:
            last_gen_throughput = val_thr

    # Calculate cache hit rate from before/after metrics delta
    if prompt_tokens_sent is not None:
        prompt_tokens_sent += sum(len(ids) for ids in input_ids)
    metrics_after = _get_cache_tokens_once_counted(url, prompt_tokens_sent)
    metrics_cache_hit_rate = calculate_cache_hit_rate(metrics_before, metrics_after)

    # Print results
    print(f"batch size: {batch_size}")
    print(f"input_len: {input_len}")
    print(f"output_len: {output_len}")
    print(f"latency: {latency:.2f} s")
    print(f"input throughput: {input_throughput:.2f} tok/s")
    if output_len != 1:
        print(f"output throughput: {output_throughput:.2f} tok/s")
    print(f"last_ttft: {last_ttft:.2f} s")
    print(f"last generation throughput: {last_gen_throughput:.2f} tok/s")
    if acc_length > 0:
        print(f"acc_length: {acc_length:.2f} ")
    if metrics_cache_hit_rate is not None:
        print(f"cache hit rate: {metrics_cache_hit_rate:.4f}")
    if not ignore_eos:
        print(
            f"total output tokens: {total_output_tokens} "
            f"(requested {batch_size * output_len})"
        )
        print(f"early-stopped requests: {num_early_stopped}/{batch_size}")
        if steady_state_window is not None:
            print(
                f"steady-state output throughput: "
                f"{steady_state_output_throughput:.2f} tok/s "
                f"over a {steady_state_window.duration:.2f} s full-batch window"
            )
        else:
            print(
                "WARNING: no steady-state full-batch window (a request finished "
                "before the last one started decoding); steady-state metrics "
                "are n/a."
            )

    # Dump results
    result = ServerBatchResult(
        run_name=bench_args.run_name,
        batch_size=batch_size,
        input_len=input_len,
        output_len=output_len,
        latency=latency,
        input_throughput=input_throughput,
        output_throughput=output_throughput,
        overall_throughput=overall_throughput,
        last_ttft=last_ttft,
        last_gen_throughput=last_gen_throughput,
        acc_length=acc_length,
        total_output_tokens=total_output_tokens,
        num_early_stopped=num_early_stopped,
        steady_state_output_throughput=steady_state_output_throughput,
        steady_state_window_s=(
            steady_state_window.duration if steady_state_window is not None else None
        ),
        cache_hit_rate=metrics_cache_hit_rate,
        profile_link=profile_link,
    )

    # Save and return the results
    if bench_args.result_filename:
        result.dump_to_jsonl(bench_args.result_filename)

    return result


def _parse_input_len_list(input_len_list: str) -> List[int]:
    entries = [entry.strip() for entry in input_len_list.split(",")]
    if not all(entry.isdecimal() and int(entry) > 0 for entry in entries):
        raise ValueError(
            "--input-len-list must be comma-separated positive integers, "
            f"got {input_len_list!r}"
        )
    return [int(entry) for entry in entries]


def _batch_input_lens(input_len_list: str, batch_size: int) -> List[int]:
    """Per-request input lengths of a batch: --input-len-list cycled to its size."""
    lens = _parse_input_len_list(input_len_list)
    return [lens[i % len(lens)] for i in range(batch_size)]


def should_skip_due_to_token_capacity(
    batch_size,
    input_len,
    output_len,
    skip_token_capacity_threshold,
    input_len_list="",
    num_dp_ranks=1,
):
    input_tokens = (
        sum(_batch_input_lens(input_len_list, batch_size))
        if input_len_list
        else batch_size * input_len
    )
    resident_tokens = input_tokens + batch_size * output_len
    if input_len_list and num_dp_ranks > 1:
        # Requests land on DP rank i % num_dp_ranks (the DP controller's
        # round-robin, or the client's split over per-rank listeners), so a
        # ragged batch fills its heaviest rank first; the
        # requests past that rank's share of the pool would queue.
        lens = _batch_input_lens(input_len_list, batch_size)
        heaviest = max(
            sum(n + output_len for n in lens[rank::num_dp_ranks])
            for rank in range(num_dp_ranks)
        )
        resident_tokens = max(resident_tokens, heaviest * num_dp_ranks)
    if resident_tokens > skip_token_capacity_threshold:
        print(
            "=" * 8
            + f"Skip benchmark {batch_size=} {input_len=} {output_len=}: {resident_tokens=} > {skip_token_capacity_threshold=} due to kv cache limit."
            + "=" * 8
        )
        return True
    return False


def _warn_ragged_waves(
    batch_size, running_cap, output_len, token_capacity, input_len_list, num_dp_ranks
):
    """Check later groups at the requested width, assuming round-robin placement."""
    lengths = _batch_input_lens(input_len_list, batch_size)
    for start in range(running_cap, batch_size, running_cap):
        wave = lengths[start : start + running_cap]
        peak = max(
            sum(n + output_len for n in wave[rank::num_dp_ranks])
            for rank in range(num_dp_ranks)
        )
        if peak * num_dp_ranks > token_capacity:
            print(
                f"WARNING: batch size {batch_size}, prompts [{start}, "
                f"{start + len(wave)}) would need up to {peak} tokens on one "
                f"rank at a running cap of {running_cap}. This exceeds an equal "
                "share of the KV pool. Actual overlap depends on scheduling."
            )
            return


def should_skip_due_to_max_running_requests(
    batch_size, skip_max_running_requests_threshold
):
    if batch_size > skip_max_running_requests_threshold:
        print(
            "=" * 8
            + f"Skip benchmark {batch_size=} > {skip_max_running_requests_threshold=} due to max running requests limit."
            + "=" * 8
        )
        return True
    return False


def get_report_summary(
    results: List[ServerBatchResult],
    bench_args: ServerBatchArgs,
    server_args: ServerArgs,
):
    summary = (
        f"\nInput lens: {bench_args.input_len}. Output lens: {bench_args.output_len}."
    )
    if bench_args.cache_hit_rate > 0.0:
        summary += f" Cache hit rate: {bench_args.cache_hit_rate * 100:.1f}%."
    summary += "\n"

    if is_blackwell():
        hourly_cost_per_gpu = 4  # $4/hour for one B200
    else:
        hourly_cost_per_gpu = 2  # $2/hour for one H100
    input_util = 0.7

    # sort result by input_len
    results.sort(key=lambda x: x.input_len)
    rows = []
    headers = [
        "batch size",
        "input len",
        "latency (s)",
        "input throughput (tok/s)",
        "output throughput (tok/s)",
        "acc length",
        "ITL (ms)",
        "input cost ($/1M)",
        "output cost ($/1M)",
        "cache hit rate",
    ]
    if bench_args.disable_ignore_eos:
        headers += [
            "steady output throughput (tok/s)",
            "steady ITL (ms)",
            "early stops",
        ]
    if bench_args.profile:
        headers.append("profile")

    for res in results:
        hourly_cost = hourly_cost_per_gpu * server_args.tp_size
        accept_length = f"{res.acc_length:.2f}" if res.acc_length > 0 else "n/a"
        # 0 when every request's first chunk is also its finish chunk.
        if res.output_throughput > 0:
            itl_ms = f"{1000 * res.batch_size / res.output_throughput:.2f}"
            output_cost = f"{1e6 / res.output_throughput / 3600 * hourly_cost:.2f}"
        else:
            itl_ms = output_cost = "n/a"
        input_cost = 1e6 / (res.input_throughput * input_util) / 3600 * hourly_cost
        cache_hit_rate = (
            f"{res.cache_hit_rate:.4f}" if res.cache_hit_rate is not None else "n/a"
        )

        row = [
            res.batch_size,
            res.input_len,
            f"{res.latency:.2f}",
            f"{res.input_throughput:.2f}",
            f"{res.output_throughput:.2f}",
            accept_length,
            itl_ms,
            f"{input_cost:.2f}",
            output_cost,
            cache_hit_rate,
        ]
        if bench_args.disable_ignore_eos:
            if res.steady_state_output_throughput is not None:
                steady_tput = f"{res.steady_state_output_throughput:.2f}"
                steady_itl = (
                    f"{1000 * res.batch_size / res.steady_state_output_throughput:.2f}"
                )
            else:
                steady_tput = steady_itl = "n/a"
            row += [
                steady_tput,
                steady_itl,
                f"{res.num_early_stopped}/{res.batch_size}",
            ]
        if bench_args.profile:
            if res.profile_link:
                row.append(f"[Profile]({res.profile_link})")
            else:
                row.append("n/a")
        rows.append(row)

    summary += tabulate(rows, headers=headers, tablefmt="github")
    summary += "\n"

    return summary


def run_benchmark_internal(server_args: ServerArgs, bench_args: ServerBatchArgs):
    # Validate flags that depend only on bench_args before launching a server.
    if bench_args.backend is not None:
        warnings.warn(
            "server_batch --backend is deprecated and will be removed in the next "
            "release; server_batch benchmarks an SGLang server only.",
            FutureWarning,
            stacklevel=2,
        )
        if bench_args.backend != "sglang":
            raise ValueError(
                f"server_batch benchmarks an SGLang server only, got backend="
                f"{bench_args.backend!r}."
            )
    if bench_args.disable_ignore_eos:
        if bench_args.fake_prefill:
            raise ValueError(
                "--disable-ignore-eos is incompatible with --fake-prefill: "
                "decode conditions on uninitialized KV, so EOS timing is "
                "meaningless."
            )
        if bench_args.client_stream_interval != 1:
            raise ValueError(
                "--disable-ignore-eos requires --client-stream-interval 1: the "
                "steady-state window needs per-token cumulative counts, and "
                "larger intervals quantize them by up to interval-1 tokens per "
                "request."
            )

    if bench_args.input_len_list:
        _parse_input_len_list(bench_args.input_len_list)
    if bench_args.input_len_list and (
        bench_args.dataset_name not in ("random", "random-ids")
        or bench_args.fixed_prompt_file
        or len(bench_args.input_len) > 1
    ):
        raise ValueError(
            "--input-len-list sizes random/random-ids prompts and replaces "
            "--input-len: use one of those datasets, one --input-len value and "
            "no --fixed-prompt-file."
        )

    if bench_args.dataset_name in REPLAY_TEXT_DATASETS:
        if bench_args.fixed_prompt_file:
            raise ValueError(
                "--fixed-prompt-file bypasses --dataset-name; drop one of them."
            )
        if bench_args.dataset_name == "custom" and not os.path.isfile(
            bench_args.dataset_path
        ):
            raise ValueError(
                "--dataset-name custom requires --dataset-path pointing at a "
                f"JSONL conversation file; got {bench_args.dataset_path!r}."
            )
        if len(bench_args.input_len) > 1:
            raise ValueError(
                "Replay datasets take prompt lengths from the recorded data; "
                "sweeping --input-len is meaningless. Pass at most one value "
                "(used only by the token-capacity skip guard)."
            )
        print(
            "NOTE: replay prompts have recorded lengths; the token-capacity "
            f"skip guard assumes --input-len ({bench_args.input_len[0]}) per "
            "prompt, so set it near the trace's mean length."
        )

    # set random seed
    random.seed(bench_args.seed)
    np.random.seed(bench_args.seed)

    # Resolve the benchmark target: launch a server, or connect to --base-url.
    endpoint = acquire_endpoint(server_args, bench_args.base_url)
    base_url = endpoint.base_url

    # Get tokenizer and server info
    server_info = get_server_info(base_url, timeout=DEFAULT_TIMEOUT)
    tokenizer_path = bench_args.local_tokenizer_path or _server_info_field(
        server_info, "tokenizer_path"
    )
    if bench_args.dataset_name == "mmmu":
        # mmmu implies this is a MLLM
        tokenizer = get_processor(tokenizer_path)
    else:
        tokenizer = get_tokenizer(tokenizer_path)

    internal_states = server_info.get("internal_states", [])
    internal_state = internal_states[0] if internal_states else {}
    # Replicas times attention-DP groups, as in `num_dp_ranks_of`.
    num_dp_ranks = (internal_state.get("dp_size", None) or 1) * (
        internal_state.get("attn_dp_size", None) or 1
    )
    # A server whose DP ranks each have their own listener lists them;
    # spread every batch over them, as the DP controller would behind one
    # URL. Empty otherwise, and the batch goes to base_url as one request.
    listener_urls = dp_listener_urls(server_info)
    if listener_urls:
        print(f"Spreading each batch over the DP rank listeners {listener_urls}")
        # Such a server's internal states may not carry the DP sizes.
        num_dp_ranks = max(num_dp_ranks, len(listener_urls))

    # Get effective max running requests
    max_running_requests_per_dp = internal_state.get(
        "effective_max_running_requests_per_dp", -1
    )

    # Get token capacity
    skip_token_capacity_threshold = 0

    for state in internal_states:
        skip_token_capacity_threshold += state.get("memory_usage", {}).get(
            "token_capacity", 1000000000
        )

    if bench_args.skip_token_capacity_check:
        skip_token_capacity_threshold = float("inf")

    # Router /server_info responses carry "router_manager"; worker
    # responses never do, so its presence confirms a router by design.
    if not internal_states and server_info.get("router_manager"):
        print(
            "WARNING: base_url points at a PD router; worker internal "
            "states are unavailable, so the max-running-requests and "
            "token-capacity skip guards are disabled."
        )
        skip_max_running_requests_threshold = float("inf")
        skip_token_capacity_threshold = float("inf")
    else:
        assert max_running_requests_per_dp > 0, (
            f"effective_max_running_requests_per_dp is not set, {max_running_requests_per_dp=}"
        )
        skip_max_running_requests_threshold = max_running_requests_per_dp * num_dp_ranks

    print(f"{max_running_requests_per_dp=}")
    print(f"{num_dp_ranks=}")
    print(f"{skip_max_running_requests_threshold=}")
    print(f"{skip_token_capacity_threshold=}")

    # Under --enable-multi-batch the client intentionally sends more prompts
    # than the server's running cap; surplus requests are queued (no KV
    # reservation) and promoted batch-by-batch. Peak live KV footprint is
    # bounded by the running cap, not by bs, so re-scope both guards:
    #   * max_running_requests: disabled (the whole point of the flag).
    #   * token_capacity: check against min(bs, running_cap) * (il + ol).
    effective_running_cap: Optional[int] = None
    if bench_args.enable_multi_batch:
        if skip_max_running_requests_threshold != float("inf"):
            effective_running_cap = skip_max_running_requests_threshold
        skip_max_running_requests_threshold = float("inf")

        # Multi-batch only kicks in when the client sends strictly more prompts
        # than the server's running cap; otherwise every prompt fits in a
        # single wave and the flag is a no-op for that case (but its metric
        # caveats — misleading input/output throughput and TTFT — still apply).
        # Warn loudly so the user can fix the batch-size sweep.
        if effective_running_cap is not None:
            noop_bs = sorted(
                {bs for bs in bench_args.batch_size if bs <= effective_running_cap}
            )
            if noop_bs:
                print(
                    f"WARNING: --enable-multi-batch is set but batch size(s) "
                    f"{noop_bs} are <= running cap ({effective_running_cap}); "
                    f"those cases will run as a single wave and the flag is a "
                    f"no-op for them. Use batch_size > {effective_running_cap} "
                    f"to actually exercise multi-batch."
                )

    bench_args.validate_lora()

    if bench_args.apply_chat_template and not (
        bench_args.fixed_prompt_file or bench_args.dataset_name in REPLAY_TEXT_DATASETS
    ):
        raise ValueError(
            "--apply-chat-template requires --fixed-prompt-file or a replay "
            "text dataset (sharegpt/custom): the other datasets generate "
            "token ids directly, so there is no prompt text to run through a "
            "chat template."
        )

    # Warmup
    if not bench_args.skip_warmup:
        warmup_args = dataclasses.replace(
            bench_args,
            disable_ignore_eos=False,
            run_name="",
            result_filename="",
            cache_hit_rate=0.0,
            input_len_list="",
        )
        batch_size_unique = list(set(bench_args.batch_size))
        print("=" * 8 + " Warmup Begin " + "=" * 8)
        print(f"Warmup with batch_size={batch_size_unique}")
        for bs in batch_size_unique:
            run_one_case(
                base_url,
                warmup_args,
                batch_size=bs,
                input_len=1024,
                output_len=16,
                tokenizer=tokenizer,
                admin_api_key=server_args.admin_api_key,
                listener_urls=listener_urls,
            )
        print("=" * 8 + " Warmup End   " + "=" * 8 + "\n")

    results = []
    profile_results = []
    try:
        # Benchmark all cases
        cases = []
        for bs, il, ol in itertools.product(
            bench_args.batch_size, bench_args.input_len, bench_args.output_len
        ):
            kv_footprint_bs = (
                bs if effective_running_cap is None else min(bs, effective_running_cap)
            )
            if should_skip_due_to_max_running_requests(
                bs, skip_max_running_requests_threshold
            ) or should_skip_due_to_token_capacity(
                kv_footprint_bs,
                il,
                ol,
                skip_token_capacity_threshold,
                bench_args.input_len_list,
                num_dp_ranks,
            ):
                continue
            if (
                effective_running_cap is not None
                and bs > effective_running_cap
                and bench_args.input_len_list
                and not bench_args.skip_token_capacity_check
            ):
                _warn_ragged_waves(
                    bs,
                    effective_running_cap,
                    ol,
                    skip_token_capacity_threshold,
                    bench_args.input_len_list,
                    num_dp_ranks,
                )
            cases.append((bs, il, ol))
            results.append(
                run_one_case(
                    base_url,
                    bench_args,
                    bs,
                    il,
                    ol,
                    tokenizer,
                    admin_api_key=server_args.admin_api_key,
                    listener_urls=listener_urls,
                )
            )

        # Profile all cases
        if bench_args.profile:
            try:
                for bs, il, ol in cases:
                    profile_results.append(
                        run_one_case(
                            base_url,
                            bench_args,
                            bs,
                            il,
                            ol,
                            tokenizer,
                            admin_api_key=server_args.admin_api_key,
                            listener_urls=listener_urls,
                            trace_prefix=(bench_args.profile_prefix or "")
                            + f"bs-{bs}-il-{il}",
                        )
                    )
            except Exception as e:
                print(f"Error profiling, some profile traces may not be dumped: {e}")

            # Replace the profile link for any successful profile results
            for res, profile_res in zip(results, profile_results, strict=False):
                res.profile_link = profile_res.profile_link
    finally:
        endpoint.close()

    print(f"\nResults are saved to {bench_args.result_filename}")

    if not bench_args.show_report:
        return results, server_info

    # Print summary
    summary = get_report_summary(results, bench_args, server_args)
    print(summary)

    if is_in_ci() and bench_args.append_to_github_summary:
        write_github_step_summary(summary)

    return results, server_info


def run_benchmark(server_args: ServerArgs, bench_args: ServerBatchArgs):
    cfg = resolving_view(server_args)
    results, server_info = run_benchmark_internal(server_args, bench_args)

    # Save results as pydantic models in the JSON format
    if bench_args.pydantic_result_filename:
        save_results_as_pydantic_models(
            results,
            pydantic_result_filename=bench_args.pydantic_result_filename,
            model_path=cfg.model_path or _server_info_field(server_info, "model_path"),
            server_args=bench_args.server_args_for_metrics,
        )

    return results, server_info


def cli_main():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    ServerBatchArgs.add_cli_args(parser)
    # A model is required only to launch a server; --base-url connects to one.
    model_path_action = next(a for a in parser._actions if a.dest == "model_path")
    model_path_action.required = False
    args = parser.parse_args()
    if args.base_url is None and args.model_path is None:
        parser.error("--model-path is required unless --base-url is given")

    server_args = ServerArgs.from_cli_args(args)
    if server_args.model_path is not None:
        server_args.resolve_once()
    bench_args = ServerBatchArgs.from_cli_args(args)

    run_benchmark(server_args, bench_args)


if __name__ == "__main__":
    cli_main()
