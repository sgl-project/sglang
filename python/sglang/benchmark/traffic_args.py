# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/6366efc67b0aedd2c1721c14385370e50b297fb3/benchmarks/benchmark_serving.py

"""``TrafficArgs``: the options of the traffic benchmark and their flags."""

import argparse
import math
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

from sglang.benchmark.datasets import DATASET_RESULT_ARG_KEYS
from sglang.benchmark.goodput import GOODPUT_SLO_METRICS
from sglang.benchmark.options import (
    GSP_ARGUMENT_GROUP,
    DatasetArgs,
    LoraArgs,
    RequestArgs,
    ServerEndpointArgs,
    ServerProfileArgs,
    argument_group,
)
from sglang.benchmark.traffic_requests import (
    ASYNC_REQUEST_FUNCS,
    DEFAULT_SGLANG_FLUSH_CACHE_TIMEOUT,
    EMBEDDING_BACKENDS,
)


def dataset_specific_args(args: "TrafficArgs") -> Dict[str, Any]:
    """Return dataset-shaping args relevant to ``args.dataset_name``."""
    result_keys = DATASET_RESULT_ARG_KEYS.get(args.dataset_name, ())
    return {key: getattr(args, key) for key in result_keys}


def _unit_interval_float(value) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a value in (0, 1], got {value!r}"
        ) from exc
    if not 0 < ratio <= 1:
        raise argparse.ArgumentTypeError(f"expected a value in (0, 1], got {value!r}")
    return ratio


def _finite_positive_float(value) -> float:
    """argparse type for a finite, strictly positive float."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a finite float > 0, got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a finite float > 0, got {value!r}")
    return parsed


def _parse_request_rate(value: str) -> float:
    rate = float(value)
    if not rate > 0:
        raise argparse.ArgumentTypeError(
            f"expected a positive rate or 'inf', got {value!r}"
        )
    return rate


def _goodput_slo(pair: str) -> Tuple[str, float]:
    """argparse type for one --goodput KEY:VALUE entry; VALUE is in milliseconds."""
    name, _, value = pair.partition(":")
    if name not in GOODPUT_SLO_METRICS:
        raise argparse.ArgumentTypeError(
            f"expected KEY:VALUE with KEY in {', '.join(GOODPUT_SLO_METRICS)}, "
            f"got {pair!r}"
        )
    return name, _finite_positive_float(value)


class _GoodputProfile(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        name, *pairs = values
        profiles = namespace.goodput_profiles or {}
        if not name or ":" in name or not pairs:
            raise argparse.ArgumentError(
                self, "expected NAME KEY:VALUE [KEY:VALUE ...]"
            )
        if name in profiles:
            raise argparse.ArgumentError(self, f"duplicate profile {name!r}")
        try:
            slos = dict(map(_goodput_slo, pairs))
        except argparse.ArgumentTypeError as exc:
            raise argparse.ArgumentError(self, str(exc)) from exc
        if len(slos) != len(pairs):
            raise argparse.ArgumentError(self, f"duplicate SLO in profile {name!r}")
        namespace.goodput_profiles = {**profiles, name: slos}


def validate_parsed_gsp_args(
    parser: argparse.ArgumentParser, args: "TrafficArgs"
) -> None:
    """Reject unsupported GSP argument combinations at parse time.

    Invoked from the CLI entry point right after ``parser.parse_args()`` so
    users see a clear argparse-style error before any server, model, or
    tokenizer setup runs and masks the real cause with an unrelated network
    failure.
    """
    if (
        args.dataset_name == "generated-shared-prefix"
        and args.tokenize_prompt
        and args.gsp_num_turns > 1
    ):
        parser.error("--tokenize-prompt requires --gsp-num-turns=1")

    distribution = args.gsp_group_distribution
    alpha = args.gsp_zipf_alpha
    if distribution == "zipf" and alpha is None:
        parser.error(
            "--gsp-group-distribution=zipf requires --gsp-zipf-alpha "
            "(a finite float > 0)"
        )
    if distribution == "uniform" and alpha is not None:
        parser.error(
            "--gsp-zipf-alpha is only meaningful with "
            "--gsp-group-distribution=zipf; remove --gsp-zipf-alpha "
            "or set --gsp-group-distribution=zipf"
        )


@dataclass
class _TrafficEndpointArgs(ServerEndpointArgs):
    backend: str = "sglang"

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--backend",
            type=str,
            choices=list(ASYNC_REQUEST_FUNCS),
            default=cls.backend,
            help="Backend server type.",
        )
        super().add_cli_args(parser)


@dataclass
class TrafficArgs(
    ServerProfileArgs,
    LoraArgs,
    RequestArgs,
    DatasetArgs,
    _TrafficEndpointArgs,
):
    host: str = "0.0.0.0"
    port: Optional[int] = None
    ready_check_timeout_sec: int = 60
    dataset_offset: int = 0
    agentic_max_turns: Optional[int] = None
    speed_bench_category: Optional[str] = None
    speed_bench_output_len: int = 512
    model: Optional[str] = None
    served_model_name: Optional[str] = None
    tokenizer: Optional[str] = None
    num_prompts: int = 1000
    sharegpt_output_len: Optional[int] = None
    sharegpt_context_len: Optional[int] = None
    random_input_len: int = 1024
    random_output_len: int = 1024
    random_range_ratio: float = 0.0
    timed_trace_chunk_hash_size: int = 16
    timed_trace_sec_multiplier: float = 1.0
    timed_trace_label_timestamp: str = "timestamp"
    timed_trace_label_input_length: str = "input_length"
    timed_trace_label_output_length: str = "output_length"
    timed_trace_label_hash_ids: str = "hash_ids"
    image_count: int = 1
    image_resolution: str = "1080p"
    random_image_count: bool = False
    image_format: str = "jpeg"
    image_content: str = "random"
    request_rate: float = float("inf")
    use_trace_timestamps: bool = False
    max_concurrency: Optional[int] = None
    output_file: Optional[str] = None
    output_details: bool = False
    goodput: Optional[List[Tuple[str, float]]] = None
    print_requests: bool = False
    disable_tqdm: bool = False
    disable_stream: bool = False
    top_logprobs_num: int = 0
    token_ids_logprob: Optional[List[int]] = None
    logprob_start_len: int = -1
    return_routed_experts: bool = False
    cache_report: bool = False
    top_p: float = 1.0
    extra_request_body: Optional[str] = None
    admin_api_key: Optional[str] = None
    plot_throughput: bool = False
    steady_state_concurrency_ratio: Optional[float] = None
    profile_num_steps: Optional[int] = None
    profile_stages: Optional[List[str]] = None
    prompt_suffix: str = ""
    pd_separated: bool = False
    profile_prefill_url: Optional[List[str]] = None
    profile_decode_url: Optional[List[str]] = None
    flush_cache: bool = False
    flush_cache_timeout: float = DEFAULT_SGLANG_FLUSH_CACHE_TIMEOUT
    warmup_requests: int = 1
    tokenize_prompt: bool = False
    gsp_prompts_per_group: int = 16
    gsp_range_ratio: float = 1.0
    gsp_fast_prepare: bool = False
    gsp_send_routing_key: bool = False
    gsp_num_turns: int = 1
    gsp_ordered: bool = False
    gsp_group_distribution: str = "uniform"
    gsp_zipf_alpha: Optional[float] = None
    mooncake_slowdown_factor: float = 1.0
    mooncake_num_rounds: int = 1
    mooncake_workload: str = "conversation"
    tag: Optional[str] = None
    header: Optional[List[str]] = None
    rust_client: bool = False
    rust_worker_threads: Optional[int] = None
    goodput_profiles: Optional[Dict[str, Dict[str, float]]] = None

    def validate_goodput_profiles(self) -> None:
        e2el_only = self.disable_stream or self.backend in EMBEDDING_BACKENDS
        for name, slos in (self.goodput_profiles or {}).items():
            if not name or not slos:
                raise ValueError(
                    "Each goodput profile needs a name and at least one SLO"
                )
            for metric, target in slos.items():
                if (
                    metric not in GOODPUT_SLO_METRICS
                    or not math.isfinite(target)
                    or target <= 0
                ):
                    raise ValueError(
                        f"Invalid SLO for profile {name!r}: {metric}:{target}"
                    )
                if e2el_only and metric != "e2el":
                    raise ValueError(
                        f"--goodput-profile {name}: TTFT and TPOT require streaming "
                        "generation. Use e2el for non-streaming or embedding requests."
                    )

    @classmethod
    def from_namespace(cls, namespace: Any) -> "TrafficArgs":
        """The options a namespace sets, each one it lacks at its default."""
        return cls(
            **{
                f.name: getattr(namespace, f.name)
                for f in fields(cls)
                if hasattr(namespace, f.name)
            }
        )

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        # Each option group adds its flags through its own class rather than
        # through super(), so they keep their place among traffic's own flags.
        _TrafficEndpointArgs.add_cli_args(parser)
        parser.add_argument(
            "--host", type=str, default=cls.host, help="Default host is 0.0.0.0."
        )
        parser.add_argument(
            "--port",
            type=int,
            help="If not set, the default port is configured according to its default value for different LLM Inference Engines.",
        )
        parser.add_argument(
            "--ready-check-timeout-sec",
            type=int,
            default=cls.ready_check_timeout_sec,
            help="Maximum time in seconds to wait for the server to be ready before benchmarking. Set to 0 to skip. Default: 60.",
        )
        DatasetArgs.add_cli_args(parser)
        parser.add_argument(
            "--dataset-offset",
            type=int,
            default=cls.dataset_offset,
            help="Rotate the conversation list by this many entries before sampling "
            "(agentic-trace dataset), so successive sweep steps start on fresh "
            "conversations.",
        )
        parser.add_argument(
            "--agentic-max-turns",
            type=int,
            default=cls.agentic_max_turns,
            help="Cap each conversation to at most this many turns (agentic-trace "
            "dataset). Default: use all turns in the trace.",
        )
        parser.add_argument(
            "--speed-bench-category",
            type=str,
            default=cls.speed_bench_category,
            choices=["low_entropy", "mixed", "high_entropy"],
            help="Category filter for the speed-bench dataset.",
        )
        parser.add_argument(
            "--speed-bench-output-len",
            type=int,
            default=cls.speed_bench_output_len,
            help="Fixed output length for speed-bench requests (default: 512).",
        )
        parser.add_argument(
            "--model",
            type=str,
            help="Name or path of the model. If not set, the default model will request /v1/models for conf.",
        )
        parser.add_argument(
            "--served-model-name",
            type=str,
            help="The name of the model as served by the serving service. If not set, this defaults to the value of --model.",
        )
        parser.add_argument(
            "--tokenizer",
            type=str,
            help="Name or path of the tokenizer. If not set, using the model conf.",
        )
        parser.add_argument(
            "--num-prompts",
            type=int,
            default=cls.num_prompts,
            help="Number of prompts to process. Default is 1000.",
        )
        parser.add_argument(
            "--sharegpt-output-len",
            type=int,
            default=cls.sharegpt_output_len,
            help="Output length for each request. Overrides the output length from the ShareGPT dataset.",
        )
        parser.add_argument(
            "--sharegpt-context-len",
            type=int,
            default=cls.sharegpt_context_len,
            help="The context length of the model for the ShareGPT dataset. Requests longer than the context length will be dropped.",
        )
        parser.add_argument(
            "--random-input-len",
            type=int,
            default=cls.random_input_len,
            help="Number of input tokens per request, used only for random and image dataset.",
        )
        parser.add_argument(
            "--random-output-len",
            default=cls.random_output_len,
            type=int,
            help="Number of output tokens per request, used only for random and image dataset.",
        )
        parser.add_argument(
            "--random-range-ratio",
            type=float,
            default=cls.random_range_ratio,
            help="Range of sampled ratio of input/output length, "
            "used only for random and image dataset.",
        )
        # timed-trace dataset args (Rust client only; defaults mirror the Rust flags)
        parser.add_argument(
            "--timed-trace-chunk-hash-size",
            type=int,
            default=cls.timed_trace_chunk_hash_size,
            help="Tokens per hash_ids entry of a timed trace; each hash expands to "
            "a chunk this long, the last one partial.",
        )
        parser.add_argument(
            "--timed-trace-sec-multiplier",
            type=float,
            default=cls.timed_trace_sec_multiplier,
            help="Multiplies a timed trace's timestamps into seconds "
            "(0.001 for a trace in milliseconds).",
        )
        parser.add_argument(
            "--timed-trace-label-timestamp",
            type=str,
            default=cls.timed_trace_label_timestamp,
            help="Field name of the timestamp in the timed trace.",
        )
        parser.add_argument(
            "--timed-trace-label-input-length",
            type=str,
            default=cls.timed_trace_label_input_length,
            help="Field name of the input length in the timed trace.",
        )
        parser.add_argument(
            "--timed-trace-label-output-length",
            type=str,
            default=cls.timed_trace_label_output_length,
            help="Field name of the output length in the timed trace.",
        )
        parser.add_argument(
            "--timed-trace-label-hash-ids",
            type=str,
            default=cls.timed_trace_label_hash_ids,
            help="Field name of the hash ids in the timed trace.",
        )
        # image dataset args
        parser.add_argument(
            "--image-count",
            type=int,
            default=cls.image_count,
            help="Number of images per request (only available with the image dataset)",
        )
        parser.add_argument(
            "--image-resolution",
            type=str,
            default=cls.image_resolution,
            help=(
                "Resolution of images for image dataset. "
                "Supports presets 4k/1080p/720p/360p, custom 'heightxwidth' "
                "(e.g., 1080x1920), or random 'random:<min_h>x<min_w>-<max_h>x<max_w>' "
                "bounds (e.g., random:256x256-1024x1024)."
            ),
        )
        parser.add_argument(
            "--random-image-count",
            action="store_true",
            help="Enable Random Image Count",
        )
        parser.add_argument(
            "--image-format",
            type=str,
            default=cls.image_format,
            help=("Format of images for image dataset. Supports jpeg and png."),
        )
        parser.add_argument(
            "--image-content",
            type=str,
            default=cls.image_content,
            help=("Content for images for image dataset. Supports random and blank."),
        )
        parser.add_argument(
            "--request-rate",
            type=_parse_request_rate,
            default=cls.request_rate,
            help="Number of requests per second. If this is inf, then all the requests are sent at time 0. "
            "Otherwise, we use Poisson process to synthesize the request arrival times. Default is inf.",
        )
        parser.add_argument(
            "--use-trace-timestamps",
            action="store_true",
            help="Use timestamps from the trace file for request scheduling. Only valid for 'mooncake' dataset.",
        )
        parser.add_argument(
            "--max-concurrency",
            type=int,
            default=cls.max_concurrency,
            help="Maximum number of concurrent requests. This can be used "
            "to help simulate an environment where a higher level component "
            "is enforcing a maximum number of concurrent requests. While the "
            "--request-rate argument controls the rate at which requests are "
            "initiated, this argument will control how many are actually allowed "
            "to execute at a time. This means that when used in combination, the "
            "actual request rate may be lower than specified with --request-rate, "
            "if the server is not processing requests fast enough to keep up.",
        )
        parser.add_argument("--output-file", type=str, help="Output JSONL file name.")
        parser.add_argument(
            "--output-details",
            action="store_true",
            help="Output details of benchmarking.",
        )
        parser.add_argument(
            "--goodput",
            nargs="+",
            type=_goodput_slo,
            default=cls.goodput,
            metavar="KEY:VALUE",
            help="SLOs for goodput as KEY:VALUE pairs in milliseconds, with KEY in "
            f"{', '.join(GOODPUT_SLO_METRICS)}, e.g. --goodput ttft:500 tpot:50. A request "
            "counts toward goodput only if it succeeds and meets every given SLO.",
        )
        parser.add_argument(
            "--goodput-profile",
            dest="goodput_profiles",
            action=_GoodputProfile,
            nargs="+",
            metavar=("NAME", "KEY:VALUE"),
            help="Score a named set of latency SLOs in milliseconds, e.g. "
            "--goodput-profile interactive ttft:500 tpot:50. Repeat to compare "
            "profiles on the same requests.",
        )
        parser.add_argument(
            "--print-requests",
            action="store_true",
            help="Print requests immediately during benchmarking. Useful to quickly realize issues.",
        )
        parser.add_argument(
            "--disable-tqdm",
            action="store_true",
            help="Specify to disable tqdm progress bar.",
        )
        parser.add_argument(
            "--disable-stream",
            action="store_true",
            help="Disable streaming mode.",
        )
        RequestArgs.add_cli_args(parser)
        parser.add_argument(
            "--top-logprobs-num",
            type=int,
            default=cls.top_logprobs_num,
            help="Number of top logprobs to return per token. Only used with --return-logprob.",
        )
        parser.add_argument(
            "--token-ids-logprob",
            type=int,
            nargs="+",
            default=cls.token_ids_logprob,
            help="Token IDs to probe logprobs for. E.g. --token-ids-logprob 1 2 10 100 1000. Only used with --return-logprob.",
        )
        parser.add_argument(
            "--logprob-start-len",
            type=int,
            default=cls.logprob_start_len,
            help="Start position for returning input logprobs. -1 means no input logprobs, 0 means all. Only used with --return-logprob.",
        )
        parser.add_argument(
            "--return-routed-experts",
            action="store_true",
            help="Return routed experts.",
        )
        parser.add_argument(
            "--cache-report",
            action="store_true",
            help="Collect and display cache hit statistics after the benchmark. "
            "Supported with sglang backends (native, oai, oai-chat).",
        )
        parser.add_argument(
            "--top-p",
            type=float,
            default=cls.top_p,
            help="Nucleus sampling parameter.",
        )
        parser.add_argument(
            "--extra-request-body",
            metavar='{"key1": "value1", "key2": "value2"}',
            type=str,
            help="Append given JSON object to the request payload. You can use this to specify "
            "additional generate params like sampling params.",
        )
        ServerProfileArgs.add_cli_args(parser)
        parser.add_argument(
            "--admin-api-key",
            type=str,
            default=cls.admin_api_key,
            help="The server's --admin-api-key, which --profile requires and "
            "--flush-cache uses when the server has one (default: SGLANG_ADMIN_API_KEY).",
        )
        parser.add_argument(
            "--plot-throughput",
            action="store_true",
            help="Plot throughput and concurrent requests over time. Requires termplotlib and gnuplot.",
        )
        parser.add_argument(
            "--steady-state-concurrency-ratio",
            type=_unit_interval_float,
            default=cls.steady_state_concurrency_ratio,
            help=(
                "Also report metrics over the steady state: the longest continuous "
                "interval whose concurrency is at least this fraction of peak "
                "concurrency, which leaves out ramp-up and drain. Must be in (0, 1]."
            ),
        )
        parser.add_argument(
            "--profile-num-steps", type=int, default=cls.profile_num_steps
        )
        parser.add_argument("--profile-stages", nargs="+", default=cls.profile_stages)
        LoraArgs.add_cli_args(parser)
        parser.add_argument(
            "--prompt-suffix",
            type=str,
            default=cls.prompt_suffix,
            help="Suffix applied to the end of all user prompts, followed by assistant prompt suffix.",
        )
        parser.add_argument(
            "--pd-separated",
            action="store_true",
            help="Benchmark PD disaggregation server",
        )

        # Create a mutually exclusive group for profiling URLs
        # In PD separated mode, prefill and decode workers must be profiled separately
        profile_url_group = parser.add_mutually_exclusive_group()
        profile_url_group.add_argument(
            "--profile-prefill-url",
            type=str,
            nargs="*",
            default=cls.profile_prefill_url,
            help="URL(s) of the prefill worker(s) for profiling in PD separated mode. "
            "Can specify multiple URLs: --profile-prefill-url http://localhost:30000 http://localhost:30001. "
            "NOTE: Cannot be used together with --profile-decode-url. "
            "In PD separated mode, prefill and decode workers must be profiled separately.",
        )
        profile_url_group.add_argument(
            "--profile-decode-url",
            type=str,
            nargs="*",
            default=cls.profile_decode_url,
            help="URL(s) of the decode worker(s) for profiling in PD separated mode. "
            "Can specify multiple URLs: --profile-decode-url http://localhost:30010 http://localhost:30011. "
            "NOTE: Cannot be used together with --profile-prefill-url. "
            "In PD separated mode, prefill and decode workers must be profiled separately.",
        )
        parser.add_argument(
            "--flush-cache",
            action="store_true",
            help="Flush the cache before running the benchmark",
        )
        parser.add_argument(
            "--flush-cache-timeout",
            type=_finite_positive_float,
            default=cls.flush_cache_timeout,
            help="Maximum seconds to wait for an SGLang server to become idle before flushing the cache",
        )
        parser.add_argument(
            "--warmup-requests",
            type=int,
            default=cls.warmup_requests,
            help="Number of warmup requests to run before the benchmark",
        )
        parser.add_argument(
            "--tokenize-prompt",
            action="store_true",
            help="Use integer ids instead of string for inputs. Useful to control prompt lengths accurately",
        )

        group = argument_group(parser, GSP_ARGUMENT_GROUP)
        group.add_argument(
            "--gsp-prompts-per-group",
            type=int,
            default=cls.gsp_prompts_per_group,
            help="Number of prompts per system prompt group for generated-shared-prefix dataset",
        )
        group.add_argument(
            "--gsp-range-ratio",
            type=float,
            # WARN: The default 1.0 is for backward compatibility, and is different from the default 0.0 for random dataset
            default=cls.gsp_range_ratio,
            help="Range of sampled ratio of input/output length, used only for gsp dataset.",
        )
        group.add_argument(
            "--gsp-fast-prepare",
            action="store_true",
            help="Speedup preparing by removing statistics computation, which will make some output statistics inaccurate but suitable for pressure tests.",
        )
        group.add_argument(
            "--gsp-send-routing-key",
            action="store_true",
            help="Send routing key in requests via X-SGL-Routing-Key header. Requests with the same prefix share the same routing key.",
        )
        group.add_argument(
            "--gsp-num-turns",
            type=int,
            default=cls.gsp_num_turns,
            help="Number of turns for multi-turn conversations. If > 1, each prompt becomes a list of questions sharing the same system prefix.",
        )
        group.add_argument(
            "--gsp-ordered",
            action="store_true",
            help="Keep requests in order without shuffling. By default, requests are shuffled randomly.",
        )
        group.add_argument(
            "--gsp-group-distribution",
            type=str,
            choices=["uniform", "zipf"],
            default=cls.gsp_group_distribution,
            help=(
                "Prefix-group sampling distribution for generated-shared-prefix. "
                "'uniform' (default) assigns each group an equal number of requests. "
                "'zipf' samples each request's group by rank with "
                "p(rank) = (1/rank**alpha) / sum_k(1/k**alpha); rank starts at 1 "
                "and group index 0 is the hottest. Requires --gsp-zipf-alpha "
                "(a finite float > 0) when set to 'zipf'. Total request count is "
                "still num_groups * prompts_per_group, identical to uniform mode; "
                "only the per-request group assignment changes. The on-disk "
                "dataset cache uses a distinct key per (group_distribution, "
                "zipf_alpha), so uniform-mode caches are never mixed with "
                "zipf-mode caches and zipf runs with different alpha use "
                "separate files."
            ),
        )
        group.add_argument(
            "--gsp-zipf-alpha",
            type=_finite_positive_float,
            default=cls.gsp_zipf_alpha,
            help=(
                "Zipf exponent alpha for --gsp-group-distribution=zipf, with "
                "p(rank) = (1/rank**alpha) / sum_k(1/k**alpha) and rank starting "
                "at 1. Must be a finite float strictly greater than 0; larger "
                "values concentrate requests on lower-ranked (hotter) groups."
            ),
        )
        mooncake_group = parser.add_argument_group("mooncake dataset arguments")
        mooncake_group.add_argument(
            "--mooncake-slowdown-factor",
            type=float,
            default=cls.mooncake_slowdown_factor,
            help="Slowdown factor for replaying the mooncake trace. "
            "A value of 2.0 means the replay is twice as slow. "
            "NOTE: --request-rate is IGNORED in mooncake mode.",
        )
        mooncake_group.add_argument(
            "--mooncake-num-rounds",
            type=int,
            default=cls.mooncake_num_rounds,
            help="Number of conversation rounds for each session in the mooncake dataset. "
            "A value > 1 will enable true multi-turn session benchmarking.",
        )
        mooncake_group.add_argument(
            "--mooncake-workload",
            type=str,
            default=cls.mooncake_workload,
            choices=[
                "mooncake",
                "conversation",
                "synthetic",
                "toolagent",
            ],
            help="Underlying workload for the mooncake dataset.",
        )
        parser.add_argument(
            "--tag", type=str, default=cls.tag, help="The tag to be dumped to output."
        )
        parser.add_argument(
            "--header",
            type=str,
            nargs="+",
            default=cls.header,
            help="Custom HTTP headers in Key=Value format. Example: --header MyHeader=MY_VALUE MyAnotherHeader=myanothervalue",
        )
        parser.add_argument(
            "--rust-client",
            action="store_true",
            help="Run through the Rust client (sglang.srt.rust_extensions._bench), "
            "which parses each response stream on its own thread instead of one "
            "shared asyncio thread. Same metrics and result keys; fewer backends "
            "and datasets (see rust/sglang-bench/README.md). For a command line "
            "that skips this module's model-tooling imports entirely, run "
            "`python -m sglang.benchmark.rust_client` instead.",
        )
        parser.add_argument(
            "--rust-worker-threads",
            type=int,
            default=cls.rust_worker_threads,
            help="Response-stream parsing threads for --rust-client. "
            "Defaults to the available parallelism.",
        )
