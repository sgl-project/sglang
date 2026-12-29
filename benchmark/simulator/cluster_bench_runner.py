"""In-process OFFLINE benchmark runner for multi-instance co-located serving clusters."""

from dataclasses import asdict, replace
from typing import Optional, Sequence, Union

from sglang_simulator.dataset import BaseDataset, SimpleDataset
from sglang_simulator.simulation.benchmark import BaseBenchmarkRunner, BenchmarkConfig
from sglang_simulator.simulation.benchmark.routing_policy import (
    ROUTING_POLICIES,
    SelectionContext,
)
from sglang_simulator.simulation.manager import Envs
from sglang_simulator.simulation.types import RequestStats
from sglang_simulator.simulation.utils import calc_metrics
from sglang_simulator.utils.logger import get_logger

from benchmark.simulator.bench_runner import (
    SGLANG_SIMULATOR_OUTPUT_DIR,
    SGLangBenchmarkRunner,
)
from benchmark.simulator.pd_bench_runner import (
    PDRouter,
    _clear_runners_hicache_storage,
    _populate_synthetic_arrivals,
    _prepare_workload_requests,
    _rebase_stats_to_origin,
    _restore_hicache_l3_keys,
    _run_instance_subsets,
    _shutdown_runners,
    _snapshot_hicache_l3_keys,
    _validate_routing_arrival,
)
from sglang.srt.server_args import ServerArgs

logger = get_logger("sglang_simulator")


class ClusterRouter:
    """Route requests across co-located serving replicas in arrival order."""

    POLICIES = tuple(ROUTING_POLICIES)

    def __init__(
        self,
        policy: str = "round_robin",
        end_times: Optional[dict] = None,
        worker_urls: Optional[Sequence[str]] = None,
        **policy_args,
    ):
        if policy not in self.POLICIES:
            raise ValueError(
                f"Unsupported routing policy: {policy}; expected {self.POLICIES}"
            )
        if policy_args:
            raise ValueError(f"Unsupported policy arguments: {sorted(policy_args)}")
        self.policy = policy
        self.end_times = end_times
        self.worker_urls = list(worker_urls) if worker_urls is not None else None

    def assign(
        self,
        requests: Sequence,
        num_instances: int,
        end_times: Optional[dict] = None,
    ) -> list[int]:
        if num_instances < 1:
            raise ValueError("Cluster routing requires at least one instance")
        pool = PDRouter._pool(self.worker_urls, num_instances, "worker")
        urls = [w.url for w in pool.workers]
        if len(set(urls)) != len(urls):
            raise ValueError("Duplicate worker URL in cluster pool")
        resolved_ends = (self.end_times if end_times is None else end_times) or {}
        policy_impl = ROUTING_POLICIES[self.policy]()
        indices = []
        previous_arrival = 0.0
        for req in requests:
            arrival = previous_arrival = _validate_routing_arrival(
                req, previous_arrival
            )
            worker = policy_impl.select(pool.workers_at(arrival), SelectionContext(req))
            if worker is None:
                raise ValueError("No cluster worker selected")
            pool.dispatched(
                worker.index,
                arrival,
                resolved_ends.get(req.extra_args.get("rid")),
            )
            indices.append(worker.index)
        return indices


class RecordedClusterRouter:
    """Replay explicit replica placement by request id."""

    policy: Optional[str] = None
    end_times: Optional[dict] = None

    def __init__(self, routes: dict[str, int]):
        self.routes = dict(routes)

    def assign(
        self, requests: Sequence, num_instances: int, end_times=None
    ) -> list[int]:
        if num_instances < 1:
            raise ValueError("Cluster pool must be non-empty")
        indices = []
        seen = set()
        for req in requests:
            rid = req.extra_args.get("rid")
            if rid is None or rid in seen or rid not in self.routes:
                raise ValueError(
                    f"Missing, duplicate or unrecorded request id: {rid!r}"
                )
            seen.add(rid)
            idx = self.routes[rid]
            if type(idx) is not int or not (0 <= idx < num_instances):
                raise ValueError(
                    f"Cluster assignment outside the instance pool for {rid}: {idx!r}"
                )
            indices.append(idx)
        return indices


class ClusterBenchmarkRunner(BaseBenchmarkRunner):
    """Run one OFFLINE workload across multiple co-located SGLang instances."""

    def __init__(
        self,
        server_args: Union[ServerArgs, Sequence[ServerArgs]],
        output_dir: Optional[str] = None,
        router: Optional[Union[ClusterRouter, RecordedClusterRouter]] = None,
        routing_rounds: int = 2,
    ):
        if Envs.simulation_mode() != "OFFLINE":
            raise ValueError(
                "ClusterBenchmarkRunner requires SGLANG_SIMULATOR_OUTPUT_MODE=OFFLINE"
            )
        if routing_rounds < 1:
            raise ValueError("routing_rounds must be >= 1")
        args_list = (
            [server_args] if isinstance(server_args, ServerArgs) else list(server_args)
        )
        if not args_list:
            raise ValueError("ClusterBenchmarkRunner needs at least one instance")

        self.router = router if router is not None else ClusterRouter()
        self.routing_rounds = routing_rounds
        base_dir = output_dir or SGLANG_SIMULATOR_OUTPUT_DIR
        self.runners: list[SGLangBenchmarkRunner] = []
        self._shutdown = False
        try:
            for index, args in enumerate(args_list):
                self.runners.append(
                    SGLangBenchmarkRunner(
                        args, output_dir=f"{base_dir}/replica_{index}"
                    )
                )
        except BaseException:
            try:
                self.shutdown()
            except Exception:
                logger.exception(
                    "Failed to shut down cluster instances after a startup error"
                )
            raise

        self.routes: dict[str, int] = {}
        self.raw_stats: dict[str, dict] = {}
        self.request_stats: list[RequestStats] = []

    def route_requests(
        self, dataset: BaseDataset, end_times: Optional[dict] = None
    ) -> None:
        arrivals = sorted(
            dataset, key=lambda req: req.custom_params.get("created_time", 0)
        )
        indices = self.router.assign(arrivals, len(self.runners), end_times)
        self.routes = {
            req.extra_args["rid"]: idx for req, idx in zip(arrivals, indices)
        }

    def benchmark(
        self, benchmark_config: BenchmarkConfig, dataset: BaseDataset
    ) -> dict:
        self.request_stats = []
        self.raw_stats = {}
        requests = _prepare_workload_requests(
            dataset, id_prefix="cluster", role_label="Cluster"
        )
        _populate_synthetic_arrivals(requests, benchmark_config)

        workload = SimpleDataset(reqs=requests)
        config = replace(benchmark_config, ignore_request_timestamp=False)
        end_times = self.router.end_times
        uses_load_feedback = (
            end_times is None
            and len(self.runners) > 1
            and len(requests) > 1
            and self.router.policy not in (None, "round_robin")
        )
        rounds = self.routing_rounds if uses_load_feedback else 1
        l3_snapshot = _snapshot_hicache_l3_keys(self.runners) if rounds > 1 else None

        instance_metrics: list[Optional[dict]] = []
        for round_index in range(rounds):
            if round_index:
                end_times = {
                    rid: stat["last_event_time"] for rid, stat in self.raw_stats.items()
                }
                self.flush_cache()
                _restore_hicache_l3_keys(l3_snapshot)
            previous = self.routes
            self.route_requests(workload, end_times)
            if round_index:
                changed = sum(previous[rid] != idx for rid, idx in self.routes.items())
                logger.info(
                    "Cluster routing round %d/%d: %d of %d requests changed instance",
                    round_index + 1,
                    rounds,
                    changed,
                    len(self.routes),
                )
            subsets: list[list] = [[] for _ in self.runners]
            for req in workload:
                subsets[self.routes[req.extra_args["rid"]]].append(req)
            instance_metrics, self.raw_stats = _run_instance_subsets(
                self.runners, subsets, config
            )
            failed_replicas = [
                idx
                for idx, reqs in enumerate(subsets)
                if reqs and instance_metrics[idx] is None
            ]
            missing_rids = [
                req.extra_args["rid"]
                for req in workload
                if req.extra_args["rid"] not in self.raw_stats
            ]
            if failed_replicas or missing_rids:
                raise RuntimeError(
                    f"Cluster benchmark incomplete: failed replicas={failed_replicas}, "
                    f"missing {len(missing_rids)}/{len(workload)} request stats "
                    f"({missing_rids[:5]})"
                )

        self.request_stats = []
        for req in workload:
            rid = req.extra_args["rid"]
            stat = RequestStats(**self.raw_stats[rid])
            stat.prefill_instance = stat.decode_instance = self.routes[rid]
            self.request_stats.append(stat)

        return {
            **calc_metrics(_rebase_stats_to_origin(self.request_stats)),
            "instances": instance_metrics,
        }

    def get_request_stats(self) -> list[dict]:
        return [
            {**asdict(stat), "instance": stat.decode_instance}
            for stat in self.request_stats
        ]

    def flush_cache(self):
        for runner in self.runners:
            runner.flush_cache()

    def clear_hicache_storage(self):
        _clear_runners_hicache_storage(self.runners)

    def shutdown(self):
        if self._shutdown:
            return
        self._shutdown = True
        _shutdown_runners(self.runners)
