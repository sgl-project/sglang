"""In-process benchmark runner for prefill/decode disaggregation."""

import heapq
import math
import random
from dataclasses import asdict, replace
from itertools import count
from typing import Optional, Sequence, Union
from urllib.parse import urlsplit

import numpy as np
from sglang_simulator.compat import resolved_server_arg, validate_pd_simulation_mode
from sglang_simulator.dataset import BaseDataset, GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BaseBenchmarkRunner, BenchmarkConfig
from sglang_simulator.simulation.benchmark.routing_policy import (
    ROUTING_POLICIES,
    SelectionContext,
    Worker,
)
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.decode_radix_cache import (
    DecodeRadixCache,
    compute_decode_prefix_hits,
)
from sglang_simulator.simulation.sglang.kv_waves import plan_kv_transfers
from sglang_simulator.simulation.types import RequestStats
from sglang_simulator.simulation.utils import calc_metrics
from sglang_simulator.utils.logger import get_logger

from benchmark.simulator.bench_runner import (
    SGLANG_SIMULATOR_OUTPUT_DIR,
    SGLangBenchmarkRunner,
    _gather_with_cleanup,
)
from sglang.srt.server_args import ServerArgs

logger = get_logger("sglang_simulator")

# Every request needs a bootstrap endpoint even though nothing is transferred:
# a Req without a bootstrap room is not a disaggregated request and never enters
# the prefill bootstrap queue.
DEFAULT_BOOTSTRAP_PORT = 30500

_STAT_TIME_KEYS = ("created_time", "queue_start", "queue_end", "last_event_time")


class _InstancePool:
    """Router-local in-flight counts, released by request completion events."""

    def __init__(self, urls: list[str]):
        self.workers = [Worker(i, url) for i, url in enumerate(urls)]
        self._inflight = []

    def workers_at(self, arrival: float) -> list[Worker]:
        while self._inflight and self._inflight[0][0] <= arrival:
            _, index = heapq.heappop(self._inflight)
            self.workers[index].active_requests -= 1
        return self.workers

    def dispatched(self, index: int, arrival: float, end: Optional[float]):
        if end is not None:
            if not math.isfinite(end):
                raise ValueError("Request completion time must be finite")
            if end > arrival:
                self.workers[index].active_requests += 1
                heapq.heappush(self._inflight, (end, index))


class PDRouter:
    """Choose P/D workers with simulator-local policies and offline completion loads."""

    POLICIES = tuple(ROUTING_POLICIES)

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
                f"Unsupported prefill policy: {prefill_policy}; expected {self.POLICIES}"
            )
        if decode_policy not in self.POLICIES:
            raise ValueError(
                f"Unsupported decode policy: {decode_policy}; expected {self.POLICIES}"
            )
        self.prefill_policy = prefill_policy
        self.decode_policy = decode_policy
        self.connection = connection
        self.end_times = end_times
        self.prefill_urls = list(prefill_urls) if prefill_urls is not None else None
        self.decode_urls = list(decode_urls) if decode_urls is not None else None
        if policy_args:
            raise ValueError(f"Unsupported policy arguments: {sorted(policy_args)}")

    @staticmethod
    def _pool(urls, count: int, worker_type: str) -> _InstancePool:
        if count < 1:
            raise ValueError("PD routing requires at least one instance per role")
        if urls is None:
            urls = [f"http://{worker_type}-{index}:30000" for index in range(count)]
        if len(urls) != count:
            raise ValueError(f"{len(urls)} {worker_type} URLs for {count} instances")
        for url in urls:
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError(f"Invalid {worker_type} worker URL: {url!r}")
            # Reading port also validates its syntax and range.
            _ = parsed.port
        return _InstancePool(urls)

    def assign(
        self,
        requests: Sequence,
        num_prefill: int,
        num_decode: int,
        end_times: Optional[dict] = None,
    ) -> list[tuple[int, int]]:
        """Use fresh policies per round and per-role in-flight loads in arrival order."""
        prefill = self._pool(self.prefill_urls, num_prefill, "prefill")
        decode = self._pool(self.decode_urls, num_decode, "decode")
        end_times = self.end_times if end_times is None else end_times
        end_times = end_times or {}
        urls = [worker.url for worker in prefill.workers + decode.workers]
        if len(set(urls)) != len(urls):
            raise ValueError("Duplicate worker URL across PD pools")
        pairs = []
        previous_arrival = 0.0
        prefill_policy = ROUTING_POLICIES[self.prefill_policy]()
        decode_policy = ROUTING_POLICIES[self.decode_policy]()
        for req in requests:
            arrival = float(req.custom_params.get("created_time", 0))
            if not math.isfinite(arrival) or arrival < previous_arrival:
                raise ValueError(
                    "created_time must be finite, non-negative and non-decreasing"
                )
            previous_arrival = arrival
            if any(
                req.custom_params.get(key) is not None
                for key in ("routing_prefix", "routing_engine_loads")
            ):
                raise ValueError(
                    "Thin policies do not replay routing_prefix or routing_engine_loads"
                )
            end = end_times.get(req.extra_args.get("rid"))
            p = prefill_policy.select(
                prefill.workers_at(arrival), SelectionContext(req)
            )
            if p is None:
                raise ValueError("No prefill worker selected")
            d = decode_policy.select(
                decode.workers_at(arrival), SelectionContext(req, prefill_url=p.url)
            )
            if d is None:
                raise ValueError("No decode worker selected")
            prefill.dispatched(
                p.index, arrival, end.get("prefill") if isinstance(end, dict) else end
            )
            decode.dispatched(
                d.index, arrival, end.get("decode") if isinstance(end, dict) else end
            )
            pairs.append((p.index, d.index))
        return pairs


class RecordedPDRouter:
    """Replay explicit P/D placement by rid without claiming native Router behavior."""

    end_times = {}

    def __init__(self, routes: dict[str, tuple[int, int]]):
        self.routes = dict(routes)

    def assign(self, requests, num_prefill, num_decode, end_times=None):
        if num_prefill < 1 or num_decode < 1:
            raise ValueError("PD pools must be non-empty")
        pairs = []
        seen = set()
        for req in requests:
            rid = req.extra_args.get("rid")
            if rid is None or rid in seen or rid not in self.routes:
                raise ValueError(
                    f"Missing, duplicate or unrecorded request id: {rid!r}"
                )
            seen.add(rid)
            pair = self.routes[rid]
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Invalid P/D assignment for {rid}: {pair!r}")
            p, d = pair
            if (
                type(p) is not int
                or type(d) is not int
                or not (0 <= p < num_prefill and 0 <= d < num_decode)
            ):
                raise ValueError(
                    f"P/D assignment outside the instance pools for {rid}: {pair!r}"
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
        prefill_args = _as_list(prefill_server_args)
        decode_args = _as_list(decode_server_args)
        for args in decode_args:
            if _decode_radix_cache_enabled(args) and bool(
                resolved_server_arg(args, "enable_hierarchical_cache", False)
            ):
                raise ValueError(
                    "Decode-side HiCache is not supported in PD simulation with "
                    "disaggregation_decode_enable_radix_cache"
                )
        self.router = router if router is not None else PDRouter()
        base_dir = output_dir or SGLANG_SIMULATOR_OUTPUT_DIR
        self.prefill_runners = []
        self.decode_runners = []
        self._shutdown = False
        # Separate directories: every instance writes its own request.jsonl.
        try:
            for role, args_list, runners in (
                ("prefill", prefill_args, self.prefill_runners),
                ("decode", decode_args, self.decode_runners),
            ):
                for index, args in enumerate(args_list):
                    runners.append(
                        SGLangBenchmarkRunner(
                            args, output_dir=f"{base_dir}/{role}_{index}"
                        )
                    )
        except BaseException:
            try:
                self.shutdown()
            except Exception:
                logger.exception(
                    "Failed to shut down PD instances after a startup error"
                )
            raise
        self.routing_rounds = routing_rounds
        self._rng = random.Random(seed)
        self.decode_radix_caches = _build_decode_radix_caches(self.decode_runners)
        self.routes = {}
        self.transfers = {}
        self.decode_prefix_hits = {}
        self.prefill_stats = {}
        self.decode_stats = {}
        self.request_stats = []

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
            stat.output_length = d_stat.get("output_length", stat.output_length)
            stat.gen_token_latencies = latencies
            stat.last_event_time = stat.created_time + sum(latencies)
            stat.decode_first_token_wait = wait
            stat.prefill_instance, stat.decode_instance = self.routes[rid]
            transfer = self.transfers.get(rid)
            if transfer is not None:
                for key, value in transfer.as_stats().items():
                    setattr(stat, key, value)
            elif rid in getattr(self, "decode_prefix_hits", ()):
                stat.kv_xfer_decode_hit_tokens = self.decode_prefix_hits[rid]
            combined.append(stat)
        return combined

    def _resolve_request_tokens(self, req: GenericRequest, d_index: int) -> list[int]:
        if req.token_ids is not None:
            return req.token_ids
        if req.prompt is not None and 0 <= d_index < len(self.decode_runners):
            runner = self.decode_runners[d_index]
            engine = getattr(runner, "engine", None)
            tm = getattr(engine, "tokenizer_manager", None)
            tokenizer = getattr(tm, "tokenizer", None)
            if tokenizer is not None:
                return list(tokenizer.encode(req.prompt))
        return []

    def compute_decode_prefix_hits(self, dataset: BaseDataset) -> dict[str, int]:
        """Match and update decode-side radix caches for enabled decode instances."""
        caches = getattr(self, "decode_radix_caches", None)
        if not caches or not any(cache is not None for cache in caches):
            self.decode_prefix_hits = {}
            return {}
        req_tokens = []
        for req in dataset:
            rid = req.extra_args.get("rid")
            if rid is None:
                continue
            route = self.routes.get(rid)
            if route is None:
                continue
            req_tokens.append((rid, self._resolve_request_tokens(req, route[1])))
        self.decode_prefix_hits = compute_decode_prefix_hits(
            req_tokens, self.prefill_stats, self.routes, caches
        )
        return self.decode_prefix_hits

    def annotate_kv_transfers(
        self, dataset: BaseDataset, kv_layouts: Sequence[Optional[dict]]
    ) -> Optional[int]:
        """Schedule KV transfers from the Prefill pass and annotate Decode inputs.

        ``kv_layouts`` holds what each prefill instance reports in its metrics.
        Returns the number of annotated requests, or None when no
        ``kv_transfer_config`` is set. An invalid configuration raises.
        """
        decode_hits = self.compute_decode_prefix_hits(dataset)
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
            rooms={
                req.extra_args["rid"]: req.extra_args["bootstrap_room"]
                for req in dataset
            },
            accelerator_bandwidth=None if nominal_gb is None else nominal_gb * 1e9,
            decode_prefix_lens=decode_hits if decode_hits else None,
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

    def carry_prefill_end_to_decode(
        self, dataset: BaseDataset
    ) -> tuple[list[GenericRequest], list[str]]:
        """Rebase Decode inputs and report the IDs without a Prefill end time."""
        ready, missing = [], []
        for req in dataset:
            rid = req.extra_args["rid"]
            stat = self.prefill_stats.get(rid)
            if stat is None or "last_event_time" not in stat:
                missing.append(rid)
                continue
            req.custom_params["created_time"] = float(stat["last_event_time"])
            ready.append(req)
        return ready, missing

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
            return await _gather_with_cleanup(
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
        # A dataset may return the same record twice. Each occurrence owns its
        # request ID, bootstrap metadata and simulated timestamps for both passes.
        requests = [
            replace(
                req,
                token_ids=None if req.token_ids is None else list(req.token_ids),
                extra_args=dict(req.extra_args),
                custom_params=dict(req.custom_params),
            )
            for req in dataset
        ]
        reserved = set()
        for req in requests:
            rid = req.extra_args.get("rid")
            if rid is None:
                continue
            if not isinstance(rid, str) or not rid:
                raise ValueError(f"PD request id must be a non-empty string: {rid!r}")
            if rid in reserved:
                raise ValueError(f"Duplicate PD request id: {rid!r}")
            reserved.add(rid)

        # Reserve the usual position-based IDs and use a separate range only
        # when an explicit caller ID collides with one of them.
        spare = count(len(requests))
        for index, req in enumerate(requests):
            if req.extra_args.get("rid") is None:
                rid = f"pd-{index}"
                while rid in reserved:
                    rid = f"pd-{next(spare)}"
                req.extra_args["rid"] = rid

        workload = SimpleDataset(reqs=requests)
        self.assign_bootstrap_endpoints(workload)
        return self._benchmark_rounds(benchmark_config, workload)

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

        decode_requests, missing_prefill = self.carry_prefill_end_to_decode(dataset)
        decode_dataset = SimpleDataset(reqs=decode_requests)
        logger.info("PD pass 2/2: %d decode instance(s)", len(self.decode_runners))
        decode_metrics, self.decode_stats = self._run_pass(
            self.decode_runners, 1, config, decode_dataset
        )
        missing_decode = [
            req.extra_args["rid"]
            for req in decode_dataset
            if req.extra_args["rid"] not in self.decode_stats
        ]
        if missing_prefill or missing_decode:
            logger.warning(
                "PD pairing incomplete: %d missing Prefill, %d missing Decode.",
                len(missing_prefill),
                len(missing_decode),
            )
        self.request_stats = self.build_combined_request_stats(decode_dataset)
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
        total_decode_hit_tokens = sum(
            stat.kv_xfer_decode_hit_tokens for stat in self.request_stats
        )
        total_input = combined_metrics["total_input"]

        return {
            **combined_metrics,
            "kv_xfer_decode_hit_tokens": total_decode_hit_tokens,
            "kv_xfer_decode_hit_ratio": (
                0.0 if total_input == 0 else total_decode_hit_tokens / total_input
            ),
            "prefill": prefill_metrics,
            "decode": decode_metrics,
            "prefill_rebased": len(decode_requests),
            "paired_requests": len(self.request_stats),
            "missing_prefill_request_ids": missing_prefill,
            "missing_decode_request_ids": missing_decode,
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
        for cache in getattr(self, "decode_radix_caches", ()):
            if cache is not None:
                cache.clear()
        self.decode_prefix_hits = {}

    def shutdown(self):
        if self._shutdown:
            return
        self._shutdown = True
        errors = []
        for runner in reversed(self.prefill_runners + self.decode_runners):
            try:
                runner.shutdown()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]


def _decode_radix_cache_enabled(server_args) -> bool:
    return bool(
        resolved_server_arg(
            server_args, "disaggregation_decode_enable_radix_cache", False
        )
    )


def _resolve_decode_kv_capacity(runner) -> Optional[int]:
    engine = getattr(runner, "engine", None)
    init_result = getattr(engine, "_scheduler_init_result", None)
    scheduler_infos = getattr(init_result, "scheduler_infos", None)
    if scheduler_infos and "max_total_num_tokens" in scheduler_infos[0]:
        return int(scheduler_infos[0]["max_total_num_tokens"])
    server_args = getattr(runner, "server_args", None)
    if server_args is not None:
        max_tokens = resolved_server_arg(server_args, "max_total_tokens", None)
        if max_tokens is not None:
            return int(max_tokens)
    return None


def _build_decode_radix_caches(
    decode_runners: Sequence,
) -> list[Optional[DecodeRadixCache]]:
    caches: list[Optional[DecodeRadixCache]] = []
    for runner in decode_runners:
        server_args = getattr(runner, "server_args", None)
        if server_args is None or not _decode_radix_cache_enabled(server_args):
            caches.append(None)
            continue
        page_size = int(resolved_server_arg(server_args, "page_size", 1))
        capacity = _resolve_decode_kv_capacity(runner)
        caches.append(DecodeRadixCache(page_size=page_size, capacity_tokens=capacity))
    return caches


def _as_list(server_args) -> list:
    if isinstance(server_args, ServerArgs):
        return [server_args]
    server_args = list(server_args)
    if not server_args:
        raise ValueError("PD disaggregation needs at least one instance per role")
    return server_args
