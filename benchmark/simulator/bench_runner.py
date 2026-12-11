"""In-process benchmark runner for SGLang Simulator."""

import asyncio
import atexit
import json
import os
import time
from contextlib import nullcontext
from typing import Iterator, Optional

import numpy as np
from sglang_simulator.dataset import BaseDataset, GenericRequest
from sglang_simulator.simulation.benchmark import BaseBenchmarkRunner, BenchmarkConfig
from sglang_simulator.simulation.manager import Envs
from sglang_simulator.utils.logger import get_logger

SGLANG_SIMULATOR_OUTPUT_DIR = os.getenv(
    "SGLANG_SIMULATOR_OUTPUT_DIR", "/tmp/sglang_simulator/output"
)
os.environ["SGLANG_SIMULATOR_OUTPUT_DIR"] = SGLANG_SIMULATOR_OUTPUT_DIR

if os.getenv("SGLANG_SIMULATOR_OUTPUT_MODE") is None:
    os.environ["SGLANG_SIMULATOR_OUTPUT_MODE"] = "OFFLINE"

# Import the simulator engine only after configuring its worker environment.
from sglang_simulator.simulation.sglang.engine import (  # noqa: E402
    SGLangSimulationEngine,
)

# isort: split
# Import SGLang after engine.py installs the simulator hooks.
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.utils.common import temp_set_env  # noqa: E402

logger = get_logger("sglang_simulator")


async def _gather_with_cleanup(*awaitables):
    """Cancel and drain sibling tasks before propagating a failure or cancellation."""
    tasks = [asyncio.ensure_future(awaitable) for awaitable in awaitables]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done() and (
                not isinstance(task, asyncio.Task) or not task.cancelling()
            ):
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class SGLangBenchmarkRunner(BaseBenchmarkRunner):
    """Run an OFFLINE workload, selecting the streaming runner in BLOCKING mode."""

    blocking = False

    def __new__(cls, *args, **kwargs):
        if cls is SGLangBenchmarkRunner and Envs.simulation_mode() == "BLOCKING":
            cls = SGLangBlockingBenchmarkRunner
        return super().__new__(cls)

    def __init__(self, server_args: ServerArgs, output_dir: Optional[str] = None):
        # A spawned scheduler reads its output directory from the environment as
        # it starts, so set it per runner: a PD run has several in one process.
        self.output_dir = output_dir or SGLANG_SIMULATOR_OUTPUT_DIR
        self.metrics_path = f"{self.output_dir}/metrics.json"

        with temp_set_env(
            allow_sglang=True,
            SGLANG_SIMULATOR_OUTPUT_DIR=self.output_dir,
            SGLANG_SIMULATOR_OUTPUT_MODE="BLOCKING" if self.blocking else "OFFLINE",
        ):
            self.engine = SGLangSimulationEngine(server_args=server_args)

        self.server_args = self.engine.server_args
        self._shutdown = False

    def flush_cache(self):
        self.engine.flush_cache()

    def clear_hicache_storage(self):
        self.engine.loop.run_until_complete(
            self.engine.tokenizer_manager.clear_hicache_storage()
        )

    @staticmethod
    def _arrivals(dataset, ignore_timestamp, request_rate):
        yield_delay = 0
        for req in dataset:
            if ignore_timestamp:
                created_time = yield_delay
                yield_delay += np.random.exponential(1.0 / request_rate)
            else:
                created_time = req.custom_params.get("created_time", 0)
            yield req, created_time

    def get_request(
        self,
        dataset: BaseDataset,
        ignore_timestamp: bool = False,
        request_rate: float = float("inf"),
    ) -> Iterator[tuple[GenericRequest, dict]]:
        for req, created_time in self._arrivals(
            dataset, ignore_timestamp, request_rate
        ):
            simulation_params = {
                "total_request": len(dataset),  # Include the warmup requests.
                "created_time": created_time,
            }
            # The PD runner sets this on the decode pass; Decode waits for it.
            if "kv_xfer_visible_s" in req.custom_params:
                simulation_params["kv_xfer_visible_s"] = req.custom_params[
                    "kv_xfer_visible_s"
                ]

            yield (req, simulation_params)

    async def async_benchmark(
        self,
        benchmark_config: BenchmarkConfig,
        dataset: BaseDataset,
    ):
        await self.engine.tokenizer_manager.start_profile()

        if os.path.exists(self.metrics_path):
            with open(self.metrics_path, "w") as metrics_file:
                # Clear data from a previous benchmark in the same process.
                pass

        tasks = []
        logger.info(f"Created {len(dataset)} request tasks.")
        for req, simulation_params in self.get_request(
            dataset,
            ignore_timestamp=benchmark_config.ignore_request_timestamp,
            request_rate=benchmark_config.request_rate,
        ):
            task = asyncio.create_task(
                self.engine.async_generate(
                    prompt=req.prompt,
                    input_ids=req.token_ids,
                    sampling_params={
                        "ignore_eos": True,
                        "max_new_tokens": req.output_length,
                        "custom_params": {
                            # Transfer simulation arguments through sampling params.
                            "simulation": simulation_params
                        },
                    },
                    **req.extra_args,
                )
            )
            tasks.append(task)

        await _gather_with_cleanup(*tasks)

        # Trigger the simulator's profile handler to flush final metrics.
        await self.engine.tokenizer_manager.start_profile()

        if os.path.exists(self.metrics_path):
            with open(self.metrics_path) as metrics_file:
                metrics = json.load(metrics_file)
        else:
            logger.error(
                f"Failed to load metrics from serving backend. The metrics file "
                f"should be loaded from {self.metrics_path}."
            )
            return None

        return metrics

    def benchmark(self, benchmark_config: BenchmarkConfig, dataset: BaseDataset):
        return self.engine.loop.run_until_complete(
            self.async_benchmark(benchmark_config, dataset)
        )

    def get_iteration_stats(self) -> list[dict]:
        data = []
        file_path = f"{self.output_dir}/iteration.jsonl"
        if os.path.exists(file_path):
            with open(file_path) as stats_file:
                line = stats_file.readline()
                while line:
                    data.append(json.loads(line))
                    line = stats_file.readline()
        else:
            logger.error(f"The iteration statistics data({file_path}) does not exist.")
        return data

    def get_request_stats(self) -> list[dict]:
        data = []
        file_path = f"{self.output_dir}/request.jsonl"
        if os.path.exists(file_path):
            with open(file_path) as stats_file:
                line = stats_file.readline()
                while line:
                    data.append(json.loads(line))
                    line = stats_file.readline()
        else:
            logger.error(f"The request statistics data({file_path}) does not exist.")
        return data

    def shutdown(self):
        if self._shutdown:
            return None

        logger.info("Attempting to shut down the SGLang backend engine.")
        try:
            return self.engine.shutdown()
        finally:
            self._shutdown = True
            atexit.unregister(self.engine.shutdown)


class SGLangBlockingBenchmarkRunner(SGLangBenchmarkRunner):
    """Pace requests on the wall clock and measure streaming responses on the client."""

    blocking = True

    def __init__(self, server_args: ServerArgs, output_dir: str | None = None):
        super().__init__(server_args, output_dir)
        self._client_requests = []

    async def async_benchmark(
        self, benchmark_config: BenchmarkConfig, dataset: BaseDataset
    ):
        arrivals = sorted(
            self._arrivals(
                dataset,
                benchmark_config.ignore_request_timestamp,
                benchmark_config.request_rate,
            ),
            key=lambda item: item[1],
        )
        origin = arrivals[0][1] if arrivals else 0
        limit = (
            asyncio.Semaphore(benchmark_config.max_concurrency)
            if benchmark_config.max_concurrency
            else nullcontext()
        )
        start = time.perf_counter()

        async def issue(req, arrival):
            await asyncio.sleep(
                max(0, arrival - origin - (time.perf_counter() - start))
            )
            async with limit:
                sent = time.perf_counter()
                stream = await self.engine.async_generate(
                    prompt=req.prompt,
                    input_ids=req.token_ids,
                    sampling_params={
                        "ignore_eos": True,
                        "max_new_tokens": req.output_length,
                    },
                    **{**req.extra_args, "stream": True},
                )
                meta = None
                ttft = previous = None
                itls = []
                output_tokens = 0
                async for chunk in stream:
                    now = time.perf_counter()
                    meta = chunk["meta_info"]
                    count = meta["completion_tokens"]
                    if count > output_tokens:
                        if previous is None:
                            ttft = now - sent
                        else:
                            new_tokens = count - output_tokens
                            itls.extend([(now - previous) / new_tokens] * new_tokens)
                        previous = now
                        output_tokens = count
                if meta is None:
                    raise RuntimeError("Engine stream ended without a response")
                if (meta.get("finish_reason") or {}).get("type") == "abort":
                    raise RuntimeError(
                        f"Engine aborted request: {meta['finish_reason']}"
                    )
                return {
                    "created_time": sent - start,
                    "input_length": meta["prompt_tokens"],
                    "output_length": output_tokens,
                    "latency": time.perf_counter() - sent,
                    "ttft": ttft,
                    "itl": itls,
                }

        self._client_requests = []
        rows = await _gather_with_cleanup(
            *(issue(req, arrival) for req, arrival in arrivals)
        )
        duration = time.perf_counter() - start
        self._client_requests = rows
        total_input = sum(row["input_length"] for row in rows)
        total_output = sum(row["output_length"] for row in rows)
        metrics = {
            "completed": len(rows),
            "total_input": total_input,
            "total_output": total_output,
            "duration": duration,
            "request_throughput": len(rows) / duration,
            "input_throughput": total_input / duration,
            "output_throughput": total_output / duration,
            "total_throughput": (total_input + total_output) / duration,
        }
        samples = {
            "e2e_latency": [row["latency"] for row in rows],
            "ttft": [row["ttft"] for row in rows if row["ttft"] is not None],
            "itl": [gap for row in rows for gap in row["itl"]],
            "tpot": [
                (row["latency"] - row["ttft"]) / (row["output_length"] - 1)
                for row in rows
                if row["output_length"] > 1
            ],
        }
        for name, values in samples.items():
            ms = np.asarray(values or [0]) * 1000
            metrics[f"mean_{name}_ms"] = float(ms.mean())
            metrics[f"median_{name}_ms"] = float(np.median(ms))
            metrics[f"std_{name}_ms"] = float(ms.std())
            for percentile in (90, 95, 99):
                metrics[f"p{percentile}_{name}_ms"] = float(
                    np.percentile(ms, percentile)
                )
        return metrics

    def get_iteration_stats(self) -> list[dict]:
        return []

    def get_request_stats(self) -> list[dict]:
        return self._client_requests
