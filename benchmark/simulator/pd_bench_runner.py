"""In-process benchmark runner for prefill/decode disaggregation."""

import asyncio
import heapq
import json
import math
import random
from dataclasses import asdict, replace
from typing import Optional, Sequence, Union

import numpy as np
from sglang_simulator.compat import validate_pd_simulation_mode
from sglang_simulator.dataset import BaseDataset, SimpleDataset
from sglang_simulator.simulation.benchmark import BaseBenchmarkRunner, BenchmarkConfig
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.kv_waves import plan_kv_transfers
from sglang_simulator.simulation.types import RequestStats
from sglang_simulator.simulation.utils import calc_metrics
from sglang_simulator.utils.logger import get_logger

from benchmark.simulator.bench_runner import (
    SGLANG_SIMULATOR_OUTPUT_DIR,
    SGLangBenchmarkRunner,
)
from sglang.srt.server_args import ServerArgs

logger = get_logger("sglang_simulator")

# Every request needs a bootstrap endpoint even though nothing is transferred:
# a Req without a bootstrap room is not a disaggregated request and never enters
# the prefill bootstrap queue.
DEFAULT_BOOTSTRAP_PORT = 30500

_STAT_TIME_KEYS = ("created_time", "queue_start", "queue_end", "last_event_time")


def _router_bindings():
    try:
        import sgl_router_policy
    except ImportError as error:
        raise ImportError(
            "PD routing requires sgl-router-policy built from "
            "this checkout's sgl-router/bindings/python."
        ) from error
    return sgl_router_policy


class _InstancePool:
    """Router-local in-flight counts, released by request completion events."""

    def __init__(self, urls: list[str]):
        self.urls = urls
        self._loads = [0] * len(urls)
        self._inflight = []

    def snapshot(self, arrival: float) -> list[tuple[str, int]]:
        while self._inflight and self._inflight[0][0] <= arrival:
            self._loads[heapq.heappop(self._inflight)[1]] -= 1
        return list(zip(self.urls, self._loads))

    def dispatched(self, index: int, arrival: float, end: Optional[float]):
        if end is not None:
            if not math.isfinite(end):
                raise ValueError("Request completion time must be finite")
            if end > arrival:
                self._loads[index] += 1
                heapq.heappush(self._inflight, (end, index))


class PDRouter:
    """Pick a prefill and a decode instance per request with sgl-router policies.

    Policy arguments are the router's CLI flags in snake_case; removed gateway
    flags are rejected. Decode defaults to ``power_of_two`` and also supports
    ``legacy_host_affinity``. HTTP and gRPC share the same selection semantics;
    instances are identified by HTTP URLs and token IDs come from the dataset.
    ``end_times`` maps rid to a completion time, or to per-role
    ``{"prefill": ..., "decode": ...}`` times. Without them, the benchmark
    estimates in-flight load from the completion events of the previous round.
    """

    POLICIES = (
        "round_robin",
        "random",
        "power_of_two",
        "load_based",
        "session_aware",
        "cache_aware",
        "sticky",
        "fused_score",
        "score_policy",
    )
    DECODE_POLICIES = ("power_of_two", "legacy_host_affinity")

    def __init__(
        self,
        prefill_policy: str = "round_robin",
        decode_policy: Optional[str] = None,
        end_times: Optional[dict] = None,
        prefill_urls: Optional[Sequence[str]] = None,
        decode_urls: Optional[Sequence[str]] = None,
        connection: str = "http",
        **policy_args,
    ):
        decode_policy = decode_policy or "power_of_two"
        if connection not in ("http", "grpc"):
            raise ValueError(f"Unknown connection {connection!r}: http or grpc")
        if prefill_policy not in self.POLICIES:
            raise ValueError(
                f"Unsupported sgl-router prefill policy: {prefill_policy}; old gateway policies must be migrated"
            )
        if decode_policy not in self.DECODE_POLICIES:
            raise ValueError(
                f"Unsupported sgl-router decode policy: {decode_policy}; expected {self.DECODE_POLICIES}"
            )
        self.prefill_policy = prefill_policy
        self.decode_policy = decode_policy
        self.connection = connection
        self.end_times = end_times
        self.prefill_urls = list(prefill_urls) if prefill_urls is not None else None
        self.decode_urls = list(decode_urls) if decode_urls is not None else None
        self.policy_args = policy_args
        self._args = []
        for name, value in policy_args.items():
            flag = "--" + name.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    self._args.append(flag)
                else:
                    raise ValueError(f"Omit {name} instead of passing False")
            elif isinstance(value, (list, tuple)):
                self._args.extend((flag, ",".join(map(str, value))))
            else:
                self._args.extend((flag, str(value)))
        self._new_router()

    def _new_router(self):
        return _router_bindings().PyRouter(
            self.prefill_policy, self.decode_policy, self._args
        )

    @staticmethod
    def _pool(urls, count: int, worker_type: str) -> _InstancePool:
        if count < 1:
            raise ValueError("PD routing requires at least one instance per role")
        if urls is None:
            urls = [f"http://{worker_type}-{index}:30000" for index in range(count)]
        if len(urls) != count:
            raise ValueError(f"{len(urls)} {worker_type} URLs for {count} instances")
        return _InstancePool(urls)

    def assign(
        self,
        requests: Sequence,
        num_prefill: int,
        num_decode: int,
        end_times: Optional[dict] = None,
    ) -> list[tuple[int, int]]:
        """Route in arrival order from fresh policy state; load and sessions carry across requests."""
        router = self._new_router()
        prefill = self._pool(self.prefill_urls, num_prefill, "prefill")
        decode = self._pool(self.decode_urls, num_decode, "decode")
        end_times = self.end_times if end_times is None else end_times
        end_times = end_times or {}
        pairs = []
        for req in requests:
            arrival = float(req.custom_params.get("created_time", 0))
            end = end_times.get(req.extra_args.get("rid"))
            request = {
                "created_time": arrival,
                "input_length": req.input_length,
                "output_length": req.output_length,
                "tokens": list(req.token_ids) if req.token_ids is not None else None,
                "headers": req.custom_params.get("headers") or {},
                "prefix": req.custom_params.get("routing_prefix"),
                "engine_loads": req.custom_params.get("routing_engine_loads"),
            }
            p, d = router.route(
                prefill.snapshot(arrival),
                decode.snapshot(arrival),
                json.dumps(request, allow_nan=False),
            )
            prefill.dispatched(
                p, arrival, end.get("prefill") if isinstance(end, dict) else end
            )
            decode.dispatched(
                d, arrival, end.get("decode") if isinstance(end, dict) else end
            )
            pairs.append((p, d))
        return pairs


class PDDisaggBenchmarkRunner(BaseBenchmarkRunner):
    """Run one workload across prefill instances and decode instances.

    The instances never exchange KV cache. Each request is routed to one
    prefill and one decode instance. The workload runs twice: once on the
    prefill instances, then once on the decode instances with each request's
    clock moved to the moment its own prefill finished. Transfer time is
    modelled between the two passes from prefill statistics alone, so the
    instances need no live coordination; instances of the same role run
    concurrently.

    Routing happens before both passes. When the router reads instance load
    and has no completion times, the workload runs ``routing_rounds`` times,
    each round routed with the completion times of the round before.
    """

    def __init__(
        self,
        prefill_server_args: Union[ServerArgs, Sequence[ServerArgs]],
        decode_server_args: Union[ServerArgs, Sequence[ServerArgs]],
        output_dir: Optional[str] = None,
        seed: int = 0,
        router: Optional[PDRouter] = None,
        routing_rounds: int = 2,
    ):
        validate_pd_simulation_mode()
        if routing_rounds < 1:
            raise ValueError("routing_rounds must be >= 1")
        self.router = router or PDRouter()
        base_dir = output_dir or SGLANG_SIMULATOR_OUTPUT_DIR
        # Separate directories: every instance writes its own request.jsonl.
        self.prefill_runners = [
            SGLangBenchmarkRunner(args, output_dir=f"{base_dir}/prefill_{index}")
            for index, args in enumerate(_as_list(prefill_server_args))
        ]
        self.decode_runners = [
            SGLangBenchmarkRunner(args, output_dir=f"{base_dir}/decode_{index}")
            for index, args in enumerate(_as_list(decode_server_args))
        ]
        self.routing_rounds = routing_rounds
        self._rng = random.Random(seed)
        self.routes = {}
        self.transfers = {}
        self.prefill_stats = {}
        self.decode_stats = {}
        self.request_stats = []
        self._shutdown = False

    def assign_bootstrap_endpoints(self, dataset: BaseDataset) -> None:
        """Give every request one bootstrap room for both passes, as PD needs."""
        for req in dataset:
            # A non-fake placeholder host marks the request as PD and keeps the
            # prefill prefix cache; the simulated transport never contacts it.
            req.extra_args.setdefault("bootstrap_host", "127.0.0.1")
            req.extra_args.setdefault("bootstrap_port", DEFAULT_BOOTSTRAP_PORT)
            req.extra_args.setdefault("bootstrap_room", self._rng.randint(0, 2**63 - 1))

    def route_requests(
        self, dataset: BaseDataset, end_times: Optional[dict] = None
    ) -> None:
        """Route every request to a prefill and a decode instance by arrival."""
        arrivals = sorted(
            dataset, key=lambda req: req.custom_params.get("created_time", 0)
        )
        pairs = self.router.assign(
            arrivals, len(self.prefill_runners), len(self.decode_runners), end_times
        )
        self.routes = {
            req.extra_args["rid"]: pair for req, pair in zip(arrivals, pairs)
        }

    @staticmethod
    def _merge_gen_token_latencies(
        prefill_stat: dict, decode_stat: dict
    ) -> tuple[list, float]:
        """Merge both passes and attribute Decode transfer wait to TTFT."""
        prefill_gen = list(prefill_stat["gen_token_latencies"])
        # Prefill generated the only token; the Decode handoff adds only its wait.
        decode_gen = (
            []
            if decode_stat.get("output_length") == 1
            else list(decode_stat["gen_token_latencies"])
        )
        merged = prefill_gen + decode_gen
        created = decode_stat["created_time"]
        queue_end = decode_stat["queue_end"]
        if not prefill_gen or min(created, queue_end) < 0:
            return merged, 0.0
        wait = max(queue_end - created, 0.0)
        if not decode_gen:
            merged[0] += wait
            return merged, wait
        first_decode = len(prefill_gen)
        shifted = min(wait, merged[first_decode])
        merged[first_decode] -= shifted
        merged[0] += shifted
        return merged, shifted

    def build_combined_request_stats(self, dataset: BaseDataset) -> list:
        """Pair both passes by rid and build client-visible request timelines."""
        combined = []
        for req in dataset:
            rid = req.extra_args.get("rid")
            p_stat = self.prefill_stats.get(rid)
            d_stat = self.decode_stats.get(rid)
            if p_stat is None or d_stat is None:
                continue
            latencies, wait = self._merge_gen_token_latencies(p_stat, d_stat)
            # The prefill pass owns arrival, queueing and cache-hit accounting.
            stat = RequestStats(**p_stat)
            stat.gen_token_latencies = latencies
            stat.last_event_time = stat.created_time + sum(latencies)
            stat.decode_first_token_wait = wait
            stat.prefill_instance, stat.decode_instance = self.routes[rid]
            transfer = self.transfers.get(rid)
            if transfer is not None:
                for key, value in transfer.as_stats().items():
                    setattr(stat, key, value)
            combined.append(stat)
        return combined

    def annotate_kv_transfers(
        self, dataset: BaseDataset, kv_layouts: Sequence[Optional[dict]]
    ) -> Optional[int]:
        """Schedule KV transfers from the Prefill pass and annotate Decode inputs.

        ``kv_layouts`` holds what each prefill instance reports in its metrics.
        Returns the number of annotated requests, or None when no
        ``kv_transfer_config`` is set. An invalid configuration raises.
        """
        kv_cfg = ConfigManager.get_kv_transfer_config()
        if not kv_cfg:
            logger.info("KV transfer model disabled: kv_transfer_config is empty")
            return None
        nominal_gb = ConfigManager.get_accelerator_info().inter_node_bandwidth_gb
        plan = plan_kv_transfers(
            self.prefill_stats,
            self.routes,
            kv_layouts,
            kv_cfg,
            accelerator_bandwidth=None if nominal_gb is None else nominal_gb * 1e9,
        )
        self.transfers = plan.transfers
        for req in dataset:
            transfer = self.transfers.get(req.extra_args.get("rid"))
            if transfer is not None:
                req.custom_params["kv_xfer_visible_s"] = transfer.visible_s
        logger.info(
            "KV waves: annotated %d/%d requests on %d transfer queue(s); estimator=%s",
            len(self.transfers),
            len(dataset),
            plan.num_queues,
            plan.estimator.describe(),
        )
        return len(self.transfers)

    def carry_prefill_end_to_decode(self, dataset: BaseDataset) -> int:
        """Move each request's clock to the end of its own prefill.

        Returns the number of requests that were re-based, so a caller can tell
        a silent pairing failure from a genuinely empty run.
        """
        rebased = 0
        for req in dataset:
            stat = self.prefill_stats.get(req.extra_args.get("rid"))
            if stat is None or "last_event_time" not in stat:
                continue
            # Decode holds the request for the unhidden transfer on top of this.
            req.custom_params["created_time"] = float(stat["last_event_time"])
            rebased += 1
        return rebased

    def _run_pass(
        self,
        runners: list,
        role_index: int,
        config: BenchmarkConfig,
        dataset: BaseDataset,
    ) -> tuple[list, dict]:
        """Run each instance on its own requests; return metrics and stats.

        An instance reports times relative to its own first arrival; they are
        shifted back so that every instance shares the workload's timeline.
        """
        subsets = [[] for _ in runners]
        for req in dataset:
            subsets[self.routes[req.extra_args["rid"]][role_index]].append(req)
        jobs = [(index, reqs) for index, reqs in enumerate(subsets) if reqs]
        if not jobs:
            return [None] * len(runners), {}

        async def run_all():
            return await asyncio.gather(
                *(
                    runners[index].async_benchmark(config, SimpleDataset(reqs=reqs))
                    for index, reqs in jobs
                )
            )

        if len(jobs) == 1:
            index, reqs = jobs[0]
            results = [runners[index].benchmark(config, SimpleDataset(reqs=reqs))]
        else:
            # Every engine in this process shares one event loop.
            results = runners[jobs[0][0]].engine.loop.run_until_complete(run_all())

        metrics = [None] * len(runners)
        stats = {}
        for (index, reqs), result in zip(jobs, results):
            metrics[index] = result
            origin = min(req.custom_params.get("created_time", 0) for req in reqs)
            for stat in runners[index].get_request_stats():
                if stat.get("rid") is None:
                    continue
                for key in _STAT_TIME_KEYS:
                    stat[key] += origin
                for chunk in stat.get("kv_prefill_chunks", []):
                    chunk["t"] += origin
                stats[stat["rid"]] = stat
        return metrics, stats

    def benchmark(self, benchmark_config: BenchmarkConfig, dataset: BaseDataset):
        self.assign_bootstrap_endpoints(dataset)
        for index, req in enumerate(dataset):
            # Pairs the passes: request.jsonl is in completion order, not ours.
            req.extra_args.setdefault("rid", f"pd-{index}")
        # The passes move each request's clock; give the caller its dataset back.
        original = [dict(req.custom_params) for req in dataset]
        try:
            return self._benchmark_rounds(benchmark_config, dataset)
        finally:
            for req, params in zip(dataset, original):
                req.custom_params = params

    def _benchmark_rounds(
        self, benchmark_config: BenchmarkConfig, dataset: BaseDataset
    ) -> dict:
        if benchmark_config.ignore_request_timestamp:
            # Generate arrivals once for the whole workload, as a single
            # instance would, before they are split across instances.
            arrival = 0.0
            for req in dataset:
                req.custom_params["created_time"] = arrival
                arrival += np.random.exponential(1.0 / benchmark_config.request_rate)
        # Every pass replays created_time: generated arrivals above, then each
        # request's prefill end on the decode pass.
        config = replace(benchmark_config, ignore_request_timestamp=False)
        arrivals = [req.custom_params.get("created_time", 0) for req in dataset]
        end_times = self.router.end_times
        rounds = self.routing_rounds if end_times is None else 1
        for round_index in range(rounds):
            if round_index:
                end_times = {
                    rid: {
                        "prefill": stat["last_event_time"],
                        # A single-token request ends on the prebuilt path, after its KV wait.
                        "decode": max(
                            self.decode_stats[rid]["last_event_time"],
                            self.decode_stats[rid]["queue_end"],
                        ),
                    }
                    for rid, stat in self.prefill_stats.items()
                    if rid in self.decode_stats
                }
                for req, arrival in zip(dataset, arrivals):
                    req.custom_params["created_time"] = arrival
                    req.custom_params.pop("kv_xfer_visible_s", None)
                self.flush_cache()
            previous = self.routes
            self.route_requests(dataset, end_times)
            if round_index:
                changed = sum(
                    previous[rid] != pair for rid, pair in self.routes.items()
                )
                logger.info(
                    "PD routing round %d/%d: %d of %d requests changed instance",
                    round_index + 1,
                    rounds,
                    changed,
                    len(self.routes),
                )
            metrics = self._simulate(config, dataset)
        return metrics

    def _simulate(self, config: BenchmarkConfig, dataset: BaseDataset) -> dict:
        """Run both passes over the routed workload."""
        logger.info("PD pass 1/2: %d prefill instance(s)", len(self.prefill_runners))
        prefill_metrics, self.prefill_stats = self._run_pass(
            self.prefill_runners, 0, config, dataset
        )

        annotated = self.annotate_kv_transfers(
            dataset, [(metrics or {}).get("kv_layout") for metrics in prefill_metrics]
        )
        if annotated is not None and annotated != len(dataset):
            logger.warning(
                "KV annotation incomplete: %d of %d requests.",
                annotated,
                len(dataset),
            )

        rebased = self.carry_prefill_end_to_decode(dataset)
        if rebased != len(dataset):
            logger.warning(
                "PD pairing incomplete: %d of %d requests carried a prefill end "
                "time into the decode pass.",
                rebased,
                len(dataset),
            )

        logger.info("PD pass 2/2: %d decode instance(s)", len(self.decode_runners))
        decode_metrics, self.decode_stats = self._run_pass(
            self.decode_runners, 1, config, dataset
        )
        self.request_stats = self.build_combined_request_stats(dataset)
        # Aggregate metrics start at the first arrival; the stats themselves keep
        # the workload timeline that routing feedback reads.
        origin = min((stat.created_time for stat in self.request_stats), default=0.0)
        metric_stats = [
            replace(
                stat, **{key: getattr(stat, key) - origin for key in _STAT_TIME_KEYS}
            )
            for stat in self.request_stats
        ]
        combined_metrics = calc_metrics(metric_stats)

        return {
            **combined_metrics,
            "prefill": prefill_metrics,
            "decode": decode_metrics,
            "paired_requests": rebased,
        }

    def get_request_stats(self) -> list[dict]:
        """Combined client-visible statistics across Prefill, transfer and Decode."""
        return [asdict(stat) for stat in self.request_stats]

    def get_decode_request_stats(self) -> list[dict]:
        return list(self.decode_stats.values())

    def get_prefill_request_stats(self) -> list[dict]:
        return list(self.prefill_stats.values())

    def flush_cache(self):
        for runner in self.prefill_runners + self.decode_runners:
            runner.flush_cache()

    def shutdown(self):
        if self._shutdown:
            return
        self._shutdown = True
        errors = []
        for runner in self.prefill_runners + self.decode_runners:
            try:
                runner.shutdown()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]


def _as_list(server_args) -> list:
    if isinstance(server_args, ServerArgs):
        return [server_args]
    server_args = list(server_args)
    if not server_args:
        raise ValueError("PD disaggregation needs at least one instance per role")
    return server_args
