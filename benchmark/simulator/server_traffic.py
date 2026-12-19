"""SGLang serving benchmark adapter for simulator traffic.

This script deliberately reuses SGLang's benchmark implementation and dataset
loaders.  It only owns the simulator-specific parts of the protocol:

* convert request-rate or trace timestamps into logical arrival timestamps;
* inject the internal ``sampling_params.custom_params.simulation`` metadata;
* avoid client-side pacing in OFFLINE mode; and
* aggregate the logical-time statistics in completed responses.

User datasets must not contain simulator metadata.
"""

import argparse
import contextlib
import importlib
import json
import re
import sys
from types import SimpleNamespace
from typing import AsyncGenerator, List, Optional
from unittest.mock import patch

import aiohttp
import numpy as np
from sglang_simulator.compat import (
    serving_benchmark_module_name,
    serving_benchmark_takes_hooks,
    validate_benchmark_runtime,
)
from sglang_simulator.dataset.autobench import register_autobench_dataset
from sglang_simulator.simulation.utils import summarize_request_outputs
from sglang_simulator.utils.json import CustomJsonEncoder

from sglang.benchmark.datasets.common import DatasetRow

register_autobench_dataset()

server_traffic = importlib.import_module(serving_benchmark_module_name())
_TAKES_HOOKS = serving_benchmark_takes_hooks(server_traffic)
if _TAKES_HOOKS:
    from sglang.benchmark import traffic_metrics, traffic_requests
else:
    # Older releases keep request handling and metrics in one module.
    traffic_metrics = traffic_requests = server_traffic

_ORIGINAL_AIOHTTP_REQUEST = None
_ORIGINAL_CALCULATE_METRICS = traffic_metrics.calculate_metrics
_ORIGINAL_GET_REQUEST = server_traffic.get_request
_ORIGINAL_RUN_BENCHMARK = server_traffic.run_benchmark
_SIMULATOR_MODE = "offline"
_USE_TRACE_TIMESTAMPS = False


class _DurationReplacingStream:
    """Keep SGLang's output format but print the simulated duration."""

    def __init__(self, target, metrics):
        self.target = target
        self.metrics = metrics

    def write(self, text):
        if "Benchmark duration (s):" in text and "duration" in self.metrics:
            text = "{:<40} {:<10.2f}".format(
                "Benchmark duration (s):", self.metrics["duration"]
            )
        return self.target.write(text)

    def flush(self):
        return self.target.flush()


def _set_simulation_metadata(
    request: DatasetRow, *, created_time_ms: float, total_request: int
) -> None:
    """Attach transient metadata without replacing dataset-specific parameters."""
    extra_request_body = dict(request.extra_request_body or {})
    extra_request_body["simulation"] = {
        "created_time_ms": created_time_ms,
        "total_request": total_request,
    }
    request.extra_request_body = extra_request_body


async def simulator_get_request(
    input_requests: List[DatasetRow],
    request_rate: float,
    use_trace_timestamps: bool = False,
    slowdown_factor: float = 1.0,
) -> AsyncGenerator[DatasetRow, None]:
    """Generate simulator traffic while retaining official BLOCKING pacing."""
    # The benchmark may not forward --use-trace-timestamps to get_request(),
    # so preserve the parsed value in this adapter.
    use_trace_timestamps = use_trace_timestamps or _USE_TRACE_TIMESTAMPS
    if _SIMULATOR_MODE == "blocking":
        async for request in _ORIGINAL_GET_REQUEST(
            input_requests,
            request_rate,
            use_trace_timestamps=use_trace_timestamps,
            slowdown_factor=slowdown_factor,
        ):
            yield request
        return

    total_request = len(input_requests)
    if use_trace_timestamps:
        if any(request.timestamp is None for request in input_requests):
            raise ValueError(
                "--use-trace-timestamps requires every request to have timestamp"
            )
        input_requests.sort(key=lambda request: request.timestamp)
        trace_start_time_ms = input_requests[0].timestamp if input_requests else 0.0
        for request in input_requests:
            created_time_ms = (
                float(request.timestamp) - float(trace_start_time_ms)
            ) * slowdown_factor
            _set_simulation_metadata(
                request,
                created_time_ms=created_time_ms,
                total_request=total_request,
            )
            yield request
        return

    created_time_ms = 0.0
    for request in input_requests:
        _set_simulation_metadata(
            request,
            created_time_ms=created_time_ms,
            total_request=total_request,
        )
        yield request
        if request_rate != float("inf"):
            created_time_ms += np.random.exponential(1.0 / request_rate) * 1000.0


def install_aiohttp_json_hijack(
    *, hijack_url_regex: Optional[str] = r"/generate(?:\?.*)?$"
) -> None:
    """Move transient metadata into the already-built sampling parameters."""
    global _ORIGINAL_AIOHTTP_REQUEST
    if _ORIGINAL_AIOHTTP_REQUEST is not None:
        return

    pattern = re.compile(hijack_url_regex) if hijack_url_regex else None
    _ORIGINAL_AIOHTTP_REQUEST = aiohttp.ClientSession._request

    async def patched_request(self, method, url, **kwargs):
        if pattern is None or pattern.search(str(url)):
            payload = kwargs.get("json")
            if isinstance(payload, dict) and "simulation" in payload:
                simulation = payload.pop("simulation")
                sampling_params = payload.setdefault("sampling_params", {})
                custom_params = sampling_params.setdefault("custom_params", {})
                custom_params["simulation"] = simulation
                kwargs["json"] = payload
        return await _ORIGINAL_AIOHTTP_REQUEST(self, method, url, **kwargs)

    aiohttp.ClientSession._request = patched_request


def summarize_outputs(responses, wall_duration):
    outputs = []
    for response in responses:
        if not response.success:
            continue
        row = getattr(response, "simulation_output", None)
        if row is None:
            raise RuntimeError("OFFLINE /generate response is missing meta_info.output")
        gaps = row["gen_token_latencies"]
        response.start_time = row["created_time"]
        response.output_len = row["output_length"]
        response.latency = sum(gaps)
        response.ttft = gaps[0] if gaps else 0.0
        response.itl = gaps[1:]
        outputs.append(row)
    metrics, _ = summarize_request_outputs(outputs)
    metrics["time_cost"] = wall_duration
    return metrics


def _run_offline_benchmark(args):
    metrics = {}
    request_outputs = []
    record_prompt_len = traffic_requests._record_server_prompt_len

    def record_response(data, response):
        record_prompt_len(data, response)
        meta = data.get("meta_info") or {}
        if meta.get("finish_reason") and "output" in meta:
            response.simulation_output = meta["output"][-1]

    def calculate(*, outputs, dur_s, **kwargs):
        metrics.update(summarize_outputs(outputs, dur_s))
        request_outputs.extend(
            getattr(row, "simulation_output", None) for row in outputs
        )
        result, lengths = _ORIGINAL_CALCULATE_METRICS(
            outputs=outputs, dur_s=metrics["duration"], **kwargs
        )
        for key, value in metrics.items():
            if hasattr(result, key):
                setattr(result, key, value)
        return result, lengths

    def dump_result(record):
        record = {**record, **metrics}
        if args.output_details:
            record["request_outputs"] = request_outputs
        return json.dumps(record, cls=CustomJsonEncoder)

    # The native benchmark calls json.dumps for its final JSONL record.
    with (
        patch.object(
            server_traffic, "json", SimpleNamespace(loads=json.loads, dumps=dump_result)
        ),
        patch.object(traffic_requests, "_record_server_prompt_len", record_response),
        contextlib.redirect_stdout(_DurationReplacingStream(sys.stdout, metrics)),
    ):
        if _TAKES_HOOKS:
            result = _ORIGINAL_RUN_BENCHMARK(
                args, get_request=simulator_get_request, calculate_metrics=calculate
            )
        else:
            with patch.object(server_traffic, "calculate_metrics", calculate):
                result = _ORIGINAL_RUN_BENCHMARK(args)
    return {**result, **metrics, "request_outputs": request_outputs}


def simulator_run_benchmark(args: argparse.Namespace):
    global _USE_TRACE_TIMESTAMPS
    if args.backend != "sglang":
        raise ValueError(
            "benchmark/simulator/server_traffic.py requires --backend sglang"
        )
    if args.dataset_name == "mooncake":
        raise ValueError(
            "Mooncake's multi-round scheduler is not supported by the simulator "
            "benchmark adapter"
        )
    _USE_TRACE_TIMESTAMPS = getattr(args, "use_trace_timestamps", False)
    if _SIMULATOR_MODE == "offline":
        return _run_offline_benchmark(args)
    return _ORIGINAL_RUN_BENCHMARK(args)


def _extract_simulator_args(argv: list[str]) -> tuple[str, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--simulator-mode",
        choices=("offline", "blocking"),
        default="offline",
        help=argparse.SUPPRESS,
    )
    args, remaining = parser.parse_known_args(argv)
    return args.simulator_mode, remaining


def _simulator_argument_parser(base_parser):
    """Include simulator-owned datasets in SGLang's hard-coded CLI choices."""

    class SimulatorArgumentParser(base_parser):
        def add_argument(self, *name_or_flags, **kwargs):
            choices = kwargs.get("choices")
            if (
                "--dataset-name" in name_or_flags
                and choices is not None
                and "autobench" not in choices
            ):
                kwargs["choices"] = [*choices, "autobench"]
            if "--warmup-requests" in name_or_flags:
                kwargs["default"] = 0
            return super().add_argument(*name_or_flags, **kwargs)

    return SimulatorArgumentParser


def cli_main() -> None:
    global _SIMULATOR_MODE
    validate_benchmark_runtime()
    if any(argument in ("-h", "--help") for argument in sys.argv[1:]):
        print(
            "SGLang Simulator option: "
            "--simulator-mode {offline,blocking} (default: offline)\n"
        )
    _SIMULATOR_MODE, remaining = _extract_simulator_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *remaining]
    install_aiohttp_json_hijack()
    print(f"SGLang Simulator benchmark mode: {_SIMULATOR_MODE.upper()}")

    if _TAKES_HOOKS:
        parser_class = _simulator_argument_parser(argparse.ArgumentParser)
        simulator_run_benchmark(server_traffic.parse_cli_args(parser_class))
        return

    server_traffic.get_request = simulator_get_request
    server_traffic.run_benchmark = simulator_run_benchmark
    original_parser = server_traffic.ArgumentParser
    server_traffic.ArgumentParser = _simulator_argument_parser(original_parser)
    try:
        server_traffic.cli_main()
    finally:
        server_traffic.ArgumentParser = original_parser


if __name__ == "__main__":
    cli_main()
