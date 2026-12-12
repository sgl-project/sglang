"""DPBudget + DataParallelController dispatch tests.

The e2e counterpart, over the real scheduler load-report path, is
test/registered/disaggregation/test_disaggregation_dp_attention.py.

Fragility: scheduler tests bypass `DataParallelController.__init__` via `__new__` and
inject only the attrs the schedulers read (`workers`, `_active_workers`, `_draining_slots`,
`round_robin_counter`, `dp_budget`). `status` / `dp_active` / `max_dp_size` are for
`update_active_ranks`. Update `_make_controller` if a scheduler starts reading another
attr. `maybe_external_dp_rank_routing` is exercised as the real method, no mock. The
refresh-throttle tests inject `load_snapshot_reader` and `_last_refresh_time` on top of
those. The abort-route test also sets `control_message_step` and builds the real
dispatch table with `init_dispatcher`.
"""

import importlib
import threading
import time
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import msgspec.structs
import zmq

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import io_struct
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    DPRoutingUnavailable,
    LoadBalanceMethod,
    WorkerPortHandshake,
)
from sglang.srt.managers.decode_session_placement import DecodeSessionPlacement
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


# Dispatch is asserted through worker.send_pyobj on SimpleNamespace reqs, which
# only the pickle codec sends.
_pickle_ipc = patch.object(io_struct, "_USE_PICKLE_IPC", True)


def setUpModule():
    _pickle_ipc.start()


def tearDownModule():
    _pickle_ipc.stop()


_BASE_LOAD = msgspec.structs.replace(
    LoadSnapshot(dp_rank=0),
    max_total_num_tokens=4096,
    max_running_requests=128,
)


def _load(**overrides) -> LoadSnapshot:
    return msgspec.structs.replace(_BASE_LOAD, **overrides)


def _make_controller(
    num_dp_ranks: int, max_dp_size: int | None = None
) -> DataParallelController:
    """Bypass __init__; inject only the attrs dispatch methods read."""
    if max_dp_size is None:
        max_dp_size = num_dp_ranks
    ctl = DataParallelController.__new__(DataParallelController)
    ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(max_dp_size)]
    ctl.max_dp_size = max_dp_size
    ctl.launch_dp_size = num_dp_ranks
    ctl.dp_active = [True] * num_dp_ranks + [False] * (max_dp_size - num_dp_ranks)
    ctl.status = list(ctl.dp_active)
    ctl._active_workers = list(range(num_dp_ranks))
    ctl._active_count_cache = num_dp_ranks
    ctl._draining_slots = set()
    ctl.load_balance_method = LoadBalanceMethod.ROUND_ROBIN
    ctl.round_robin_counter = 0
    ctl.health_round_robin_counter = 0
    ctl.dp_budget = DPBudget(num_dp_ranks=num_dp_ranks)
    return ctl


def _req(
    routed_dp_rank=None,
    bootstrap_room=None,
    input_ids=None,
    rid="USER",
    time_stats=None,
    input_embeds=None,
):
    """Req stand-in; SimpleNamespace avoids pinning to the Req dataclass schema.

    As with a real input_embeds request, passing input_embeds leaves input_ids None.
    """
    return SimpleNamespace(
        time_stats=time_stats,
        rid=rid,
        routed_dp_rank=routed_dp_rank,
        bootstrap_room=bootstrap_room,
        input_ids=None if input_embeds is not None else (input_ids or []),
        input_embeds=input_embeds,
    )


class TestControllerEventLoop(CustomTestCase):
    def test_idle_poll_feeds_watchdog_and_ready_socket_drains(self):
        ctl = _make_controller(2)
        ctl.recv_from_tokenizer = MagicMock()
        ctl.soft_watchdog = MagicMock()
        ctl._request_dispatcher = MagicMock()
        requests = [object(), object()]
        prefix = "sglang.srt.managers.data_parallel_controller"

        with (
            patch(
                f"{prefix}.get_device",
                return_value=SimpleNamespace(soft_watchdog_timeout=0.05),
            ),
            patch(f"{prefix}.zmq.Poller") as poller_cls,
            patch(f"{prefix}.sock_recv", side_effect=[*requests, zmq.Again()]) as recv,
        ):
            poller = poller_cls.return_value

            def poll(timeout_ms):
                self.assertEqual(timeout_ms, 25)
                iteration = poller.poll.call_count
                if iteration <= 2:
                    self.assertEqual(ctl.soft_watchdog.feed.call_count, iteration)
                    recv.assert_not_called()
                    return (
                        []
                        if iteration == 1
                        else [(ctl.recv_from_tokenizer, zmq.POLLIN)]
                    )
                raise StopIteration

            poller.poll.side_effect = poll
            with self.assertRaises(StopIteration):
                ctl.event_loop()

        poller.register.assert_called_once_with(ctl.recv_from_tokenizer, zmq.POLLIN)
        self.assertEqual(
            ctl._request_dispatcher.call_args_list, [call(req) for req in requests]
        )
        self.assertEqual(
            recv.call_args_list, [call(ctl.recv_from_tokenizer, flags=zmq.NOBLOCK)] * 3
        )


class TestJoinerWorkerPortAdmission(CustomTestCase):
    def _launch_joiner(self, parallel, handshake, launch):
        controller = DataParallelController.__new__(DataParallelController)
        controller._receive_ports_as_client = MagicMock(return_value=handshake)
        controller.launch_tensor_parallel_group = launch
        execution = SimpleNamespace(
            moe=SimpleNamespace(is_ep_scale_joiner=True, is_ep_offset_joiner=True)
        )

        with (
            patch(
                "sglang.srt.managers.data_parallel_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_exec",
                return_value=execution,
            ),
        ):
            controller.launch_dp_attention_schedulers(
                SimpleNamespace(), SimpleNamespace()
            )

    def test_topology_mismatch_is_rejected_before_scheduler_launch(self):
        mismatches = [
            # A wider joiner would map physical offset 4 onto active primary slot 2.
            ((1, 1), (2, 1), 1),
            # A narrower joiner would select beyond the primary's reserved slots.
            ((2, 1), (1, 1), 2),
        ]
        for primary, joining, num_dp_ranks in mismatches:
            with self.subTest(primary=primary, joining=joining):
                parallel = SimpleNamespace(
                    dist_init_addr="127.0.0.1:20000",
                    ep_join_rank_offset=4,
                    num_dp_ranks=num_dp_ranks,
                    attn_tp_size=joining[0],
                    attn_cp_size=joining[1],
                )
                handshake = WorkerPortHandshake(
                    worker_ports=[1000, 1001, 1002, 1003],
                    attn_tp_size=primary[0],
                    attn_cp_size=primary[1],
                )
                launch = MagicMock()

                with self.assertRaisesRegex(ValueError, "same attention topology"):
                    self._launch_joiner(parallel, handshake, launch)

                launch.assert_not_called()


class TestLocalKvHintSources(CustomTestCase):
    @staticmethod
    def _source(rank, block_size=64):
        return {
            "dp_rank": rank,
            "endpoint": f"tcp://127.0.0.1:{5557 + rank}",
            "topic": "kv",
            "block_size": block_size,
        }

    def test_scheduler_reports_backend_sources_only_when_present(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.kv_events_publisher import (
            SchedulerKvEventsPublisher,
        )
        from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

        hint = {
            "dp_rank": 0,
            "capabilities": ["router_hint"],
            "source_control_endpoint": "tcp://worker-a:29017",
        }
        component = SchedulerKvEventsPublisher.__new__(SchedulerKvEventsPublisher)
        component.storage_advertise_host = None
        component.kv_event_publisher = MagicMock()
        component.kv_event_publisher.describe_local_source.return_value = self._source(
            0
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.max_total_num_tokens = 64
        scheduler.max_req_len = 38
        scheduler.max_req_input_len = 32
        scheduler.startup_time = {}
        scheduler.page_size = 64
        scheduler.enable_hierarchical_cache = True
        scheduler.enable_unified_cache_external_linker = False
        scheduler.kv_events_publisher = component
        for reported, publishes in ((None, False), (hint, False), (hint, True)):
            with self.subTest(hint=reported is not None, publishes=publishes):
                cache = SimpleNamespace(
                    cache_controller=SimpleNamespace(
                        storage_backend=SimpleNamespace(
                            get_kv_hint_source=lambda r=reported: r
                        )
                    ),
                    storage_kv_events_enabled=publishes,
                )
                cache.storage_kv_hint_sources = lambda c=cache: (
                    BasePrefixCache.storage_kv_hint_sources(c)
                )
                scheduler.tree_cache = cache
                with (
                    patch.object(Scheduler, "_hicache_l3_layout", return_value={}),
                    get_context().override_server_args(dcp_size=1),
                ):
                    info = scheduler.get_init_info()
                if reported is None:
                    self.assertNotIn("kv_hint_sources", info)
                else:
                    self.assertEqual(info["kv_hint_sources"], [hint])
                # Raw event sources follow a publishing backend.
                if publishes:
                    self.assertEqual(info["kv_event_sources"], [self._source(0)])
                else:
                    self.assertNotIn("kv_event_sources", info)

    def test_controller_collects_all_scheduler_sources(self):
        from sglang.srt.managers import data_parallel_controller as module

        controller = DataParallelController.__new__(DataParallelController)
        controller.env_lock = threading.Lock()
        controller._scheduler_init_info_lock = threading.Lock()
        controller._scheduler_init_infos = []
        controller.scheduler_procs = []
        controller.local_kv_hint_sources = []
        controller.local_kv_event_sources = []
        controller.run_scheduler_process_func = MagicMock()
        controller.attn_replica_size = 1
        controller.prelaunched_schedulers = None
        # TP8/DP4 over two nodes: this follower's four schedulers own ranks 2,3.
        readers = [
            MagicMock(
                recv=MagicMock(
                    return_value={
                        "max_total_num_tokens": 64,
                        "max_req_len": 38,
                        "max_req_input_len": 32,
                        "kv_hint_sources": [
                            {
                                "dp_rank": source["dp_rank"],
                                "capabilities": ["router_hint"],
                                "source_control_endpoint": source["endpoint"],
                            }
                            for source in sources
                        ],
                        "kv_event_sources": sources,
                    }
                )
            )
            for sources in ([self._source(2)], [], [self._source(3)], [])
        ]
        with (
            get_context().override_server_args(
                tp_size=8,
                attn_dp_size=4,
                nnodes=2,
                node_rank=1,
                pp_size=1,
                attn_cp_size=1,
            ),
            patch.object(module.mp, "Process"),
            patch.object(
                module.mp,
                "Pipe",
                side_effect=[(reader, MagicMock()) for reader in readers],
            ),
            patch.object(module.PortArgs, "init_new", return_value=MagicMock()),
            patch.object(module.TorchMemorySaverAdapter, "create"),
            patch.object(module.numa_utils, "configure_subprocess"),
            patch.object(
                module, "maybe_reindex_device_id", return_value=nullcontext(0)
            ),
        ):
            controller.launch_tensor_parallel_group(
                MagicMock(), MagicMock(), 0, None, [7000, 7001, 7002, 7003]
            )
        self.assertEqual(
            [source["dp_rank"] for source in controller.local_kv_hint_sources], [2, 3]
        )
        self.assertEqual(
            [source["dp_rank"] for source in controller.local_kv_event_sources], [2, 3]
        )

    def _run_controller_process(self, *, hint_sources, event_sources=()):
        from sglang.srt.managers import data_parallel_controller as module

        controller = SimpleNamespace(
            scheduler_procs=[],
            get_init_info=lambda: {
                "max_total_num_tokens": 64,
                "max_req_input_len": 32,
                "startup_time": {},
            },
            local_kv_hint_sources=hint_sources,
            local_kv_event_sources=list(event_sources),
            event_loop=MagicMock(),
        )
        pipe = MagicMock()
        with (
            patch.object(module, "DataParallelController", return_value=controller),
            patch.object(module.setproctitle, "setproctitle"),
            patch.object(module.faulthandler, "enable"),
            patch.object(module, "kill_itself_when_parent_died"),
            patch.object(module.psutil, "Process"),
            patch.object(module, "load_plugins"),
            patch.object(module, "publish"),
            patch.object(module, "configure_logger"),
            patch.object(
                module,
                "get_observability",
                return_value=SimpleNamespace(enable_trace=False),
            ),
            patch.object(
                module, "get_parallel", return_value=SimpleNamespace(node_rank=0)
            ),
            patch.object(
                module,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(is_ep_scale_joiner=False)
                ),
            ),
        ):
            module.run_data_parallel_controller_process(MagicMock(), MagicMock(), pipe)
        return pipe.send.call_args.args[0]

    def test_controller_forwards_backend_sources_only_when_present(self):
        """An in-process engine discovers a publishing backend's sources."""
        info = self._run_controller_process(
            hint_sources=[{"dp_rank": 1}, {"dp_rank": 0}],
            event_sources=[self._source(1), self._source(0)],
        )
        self.assertEqual(info["kv_event_sources"], [self._source(0), self._source(1)])
        self.assertEqual(info["kv_hint_sources"], [{"dp_rank": 0}, {"dp_rank": 1}])
        # Without backend sources the reply is unchanged.
        info = self._run_controller_process(hint_sources=[])
        self.assertNotIn("kv_hint_sources", info)
        self.assertNotIn("kv_event_sources", info)


class TestStorageOwnedKvEventPublisher(CustomTestCase):
    """A backend publishing its own residency gets an owner-scoped source."""

    OWNER = "a" * 32 + ":" + "b" * 32 + "/" + "0" * 16 + "/" + "c" * 32

    def _owner_source(self):
        return {
            "dp_rank": 0,
            "capabilities": ["router_hint"],
            "source_control_endpoint": "tcp://10.0.0.7:29017",
            "cache_owner_id": self.OWNER,
        }

    def _publisher(self, kv_events_config, *, publishes, sources=(), bound=None):
        """``bound`` is the publisher's local endpoint; None for a wildcard."""
        from sglang.srt.managers.scheduler_components import kv_events_publisher

        tree_cache = SimpleNamespace(
            storage_kv_events_enabled=publishes,
            storage_kv_hint_sources=lambda: list(sources),
        )
        created = MagicMock()

        def describe(block_size, advertise_host=None):
            if bound == "none":
                return None
            return {
                "dp_rank": 0,
                "endpoint": bound or f"tcp://{advertise_host or '127.0.0.1'}:5557",
                "topic": "",
                "block_size": block_size,
            }

        created.describe_local_source.side_effect = describe
        with (
            patch.object(
                kv_events_publisher.EventPublisherFactory,
                "create",
                return_value=created,
            ) as create,
            patch.object(
                kv_events_publisher,
                "get_parallel",
                return_value=SimpleNamespace(
                    pp_rank=0,
                    attn_tp_rank=0,
                    attn_cp_rank=0,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    dp_rank=0,
                ),
            ),
            patch(
                "sglang.srt.disaggregation.kv_events.get_parallel",
                return_value=SimpleNamespace(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0),
            ),
        ):
            publisher = kv_events_publisher.SchedulerKvEventsPublisher(
                kv_events_config=kv_events_config,
                tree_cache=tree_cache,
                send_metrics_from_scheduler=None,
                max_running_requests=1,
                max_total_num_tokens=1,
                get_stats=lambda: None,
            )
        return publisher, create

    def test_other_configurations_keep_the_configured_source(self):
        import json

        config = json.dumps({"publisher": "zmq", "topic": "kv"})
        router_only = {
            "dp_rank": 0,
            "capabilities": ["router_hint"],
            "source_control_endpoint": "tcp://10.0.0.7:29017",
        }
        for publishes, sources in ((False, [router_only]), (True, [router_only])):
            with self.subTest(publishes=publishes):
                publisher, create = self._publisher(
                    config, publishes=publishes, sources=sources
                )
                self.assertEqual(create.call_args.args[0], config)
                (reported,) = publisher.local_kv_event_sources(64)
                self.assertEqual(reported["endpoint"], "tcp://127.0.0.1:5557")
                self.assertNotIn("format", reported)

    def test_publishing_backend_requires_kv_events(self):
        with self.assertRaisesRegex(ValueError, "kv-events-config"):
            self._publisher(None, publishes=True)

    def test_owner_source_rejects_unsubscribable_publishers_at_launch(self):
        """Fail in SGLang, not later in the external state agent."""
        import json

        dynamo = json.dumps({"publisher": "zmq", "format": "dynamo"})
        for config, bound, message in (
            (json.dumps({"publisher": "zmq"}), None, '"format": "dynamo"'),
            # Null, connect-mode and inproc publishers report no source.
            (dynamo, "none", "routable TCP endpoint"),
            (dynamo, "ipc:///tmp/kv", "routable TCP endpoint"),
            (dynamo, "tcp://127.0.0.1:5557", "routable TCP endpoint"),
            (dynamo, "tcp://127.1:5557", "routable TCP endpoint"),
            (dynamo, "tcp://[::1]:5557", "routable TCP endpoint"),
            (dynamo, "tcp://localhost:5557", "routable TCP endpoint"),
            (dynamo, "tcp://*:5557", "routable TCP endpoint"),
        ):
            with (
                self.subTest(bound=bound),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._publisher(
                    config, publishes=True, sources=[self._owner_source()], bound=bound
                )
        # A concrete routable bind is reported as is.
        publisher, _ = self._publisher(
            dynamo,
            publishes=True,
            sources=[self._owner_source()],
            bound="tcp://10.0.0.8:5557",
        )
        (reported,) = publisher.local_kv_event_sources(64)
        self.assertEqual(reported["endpoint"], "tcp://10.0.0.8:5557")


class TestRayAttentionDpPortArgs(CustomTestCase):
    def test_scheduler_actors_share_the_launcher_instance_id(self):
        """Under DP attention every scheduler actor derives its own PortArgs but must
        keep the launcher's instance_id, which names the load-snapshot SHM file and
        the drain notification; this holds for both placement-group branches."""
        ray = ModuleType("ray")
        ray.remote = lambda cls: cls
        ray.get = lambda refs: []
        placement = ModuleType("ray.util.placement_group")
        placement.PlacementGroup = object
        strategies = ModuleType("ray.util.scheduling_strategies")
        strategies.PlacementGroupSchedulingStrategy = object
        stubs = {
            "ray": ray,
            "ray.util": ModuleType("ray.util"),
            "ray.util.placement_group": placement,
            "ray.util.scheduling_strategies": strategies,
        }
        parallel = SimpleNamespace(
            nnodes=1,
            attn_dp_enabled=True,
            tp_size=2,
            pp_size=1,
            attn_dp_size=2,
            attn_cp_size=1,
        )
        launcher_port_args = SimpleNamespace(
            nccl_port=1234,
            instance_id="launcher",
            detokenizer_ipc_name="detokenizer",
            tokenizer_ipc_name="tokenizer",
        )
        srt_package = importlib.import_module("sglang.srt")
        with patch.dict("sys.modules", stubs), patch.dict(vars(srt_package)):
            ray_dp = importlib.import_module("sglang.srt.ray.data_parallel_controller")
            for is_custom_pg in (False, True):
                with self.subTest(is_custom_pg=is_custom_pg):
                    controller = ray_dp.RayDataParallelController.__new__(
                        ray_dp.RayDataParallelController
                    )
                    controller.scheduler_actors = []
                    controller.event_loop_refs = []
                    controller.is_custom_pg = is_custom_pg
                    controller.bundle_for_node = [0]
                    controller.rank0_node_ip = "127.0.0.1"
                    controller.pg = object()
                    # Like the real init_new, each call mints a new instance_id.
                    rank_port_args = [
                        SimpleNamespace(instance_id=f"rank-{i}") for i in range(2)
                    ]
                    actor_port_args = []

                    def create_actor(**kwargs):
                        actor_port_args.append(kwargs["port_args"])
                        remote = SimpleNamespace(remote=lambda: None)
                        return SimpleNamespace(get_info=remote, run_event_loop=remote)

                    with (
                        patch.object(ray_dp, "get_parallel", return_value=parallel),
                        patch.object(
                            ray_dp,
                            "_calculate_rank_ranges",
                            return_value=(range(1), range(2), 1, 2),
                        ),
                        patch.object(ray_dp, "_compute_world_size", return_value=2),
                        patch.object(
                            ray_dp, "_resolve_bundle_indices", return_value=[0, 1]
                        ),
                        patch.object(
                            ray_dp.PortArgs, "init_new", side_effect=rank_port_args
                        ),
                        patch.object(
                            ray_dp, "_create_scheduler_actor", side_effect=create_actor
                        ),
                    ):
                        controller._launch_ray_tp_group(
                            SimpleNamespace(),
                            launcher_port_args,
                            dp_rank=None,
                            worker_ports=[7000, 7001],
                        )
                    self.assertEqual(
                        [args.instance_id for args in actor_port_args],
                        ["launcher", "launcher"],
                    )


class TestDPBudgetUpdateBudget(CustomTestCase):
    def test_partial_update_only_affects_reported_rank(self):
        budget = DPBudget(num_dp_ranks=3)
        budget.update_budget(
            [
                _load(
                    dp_rank=0, timestamp=1.0, num_running_reqs=10, num_total_tokens=100
                ),
                _load(
                    dp_rank=1, timestamp=1.0, num_running_reqs=20, num_total_tokens=200
                ),
                _load(
                    dp_rank=2, timestamp=1.0, num_running_reqs=30, num_total_tokens=300
                ),
            ]
        )
        budget.update_budget(
            [
                _load(
                    dp_rank=1,
                    timestamp=2.0,
                    num_running_reqs=1,
                    num_waiting_reqs=1,
                    num_total_tokens=50,
                )
            ]
        )
        self.assertEqual(budget.total_requests, [10, 2, 30])
        self.assertEqual(budget.total_tokens, [100, 50, 300])


class TestDecodeDispatchReceipts(CustomTestCase):
    def make_controller(self):
        ctl = _make_controller(2)
        ctl.load_balance_method = LoadBalanceMethod.DECODE_SESSION_TOKENS
        ctl.dp_budget.track_dispatches = True
        ctl.decode_sessions = DecodeSessionPlacement(2, reserved_decode_tokens=512)
        return ctl

    def dispatch(self, ctl, size, force=None):
        req = _req(input_ids=[0] * size, routed_dp_rank=force)
        req.session_id = "session"
        req.cache_salt = None
        req.sampling_params = SimpleNamespace(max_new_tokens=32000)
        ctl.decode_session_tokens_scheduler(req)
        return req

    def test_fresh_report_preserves_request_not_yet_received(self):
        ctl = self.make_controller()
        self.dispatch(ctl, 56897)
        ctl.dp_budget.update_budget(
            [
                _load(
                    dp_rank=rank,
                    timestamp=1,
                    max_total_num_tokens=60000,
                    num_total_tokens=10000 if rank else 0,
                    dp_dispatch_ack_seq=0,
                    dp_dispatch_ack_cum_tokens=0,
                )
                for rank in range(2)
            ]
        )
        self.assertEqual(ctl.dp_budget.total_tokens, [56897, 10000])
        self.assertEqual(ctl.dp_budget.total_requests, [1, 0])
        # Even a shrinking turn must not reuse the apparently empty home
        # while its earlier dispatch is still outside the scheduler snapshot.
        self.dispatch(ctl, 30000)
        self.assertEqual(ctl.decode_sessions.sessions[("session", None)].rank, 1)
        self.assertEqual(ctl.workers[1].send_pyobj.call_count, 1)

    def test_partial_receipt_removes_only_accounted_prompt_estimates(self):
        ctl = self.make_controller()
        first = self.dispatch(ctl, 40, force=0)
        second = self.dispatch(ctl, 25, force=0)
        self.assertEqual((first.dp_dispatch_seq, first.dp_dispatch_cum_tokens), (1, 40))
        self.assertEqual(
            (second.dp_dispatch_seq, second.dp_dispatch_cum_tokens), (2, 65)
        )
        ctl.dp_budget.update_budget(
            [
                _load(
                    dp_rank=0,
                    timestamp=1,
                    num_total_tokens=45,
                    num_running_reqs=1,
                    dp_dispatch_ack_seq=1,
                    dp_dispatch_ack_cum_tokens=40,
                )
            ]
        )
        self.assertEqual(ctl.dp_budget.total_tokens[0], 70)
        self.assertEqual(ctl.dp_budget.total_requests[0], 2)
        ctl.dp_budget.update_budget(
            [
                _load(
                    dp_rank=0,
                    timestamp=2,
                    num_total_tokens=60,
                    num_running_reqs=2,
                    dp_dispatch_ack_seq=2,
                    dp_dispatch_ack_cum_tokens=65,
                )
            ]
        )
        self.assertEqual(ctl.dp_budget.total_tokens[0], 60)
        self.assertEqual(ctl.dp_budget.total_requests[0], 2)

    def test_health_override_does_not_create_unreceived_user_load(self):
        from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

        ctl = self.make_controller()
        req = _req(input_ids=[0], routed_dp_rank=0)
        req.rid = HEALTH_CHECK_RID_PREFIX + "receipt"
        self.assertTrue(ctl.maybe_external_dp_rank_routing(req))
        self.assertEqual(ctl.dp_budget.sent_sequences, [0, 0])
        self.assertEqual(ctl.dp_budget.sent_tokens, [0, 0])

    def test_receipt_wire_round_trip_and_legacy_defaults(self):
        from array import array

        from sglang.srt.managers.io_struct import (
            TokenizedEmbeddingReqInput,
            TokenizedGenerateReqInput,
            msgpack_decode,
            msgpack_encode,
        )
        from sglang.srt.sampling.sampling_params import SamplingParams

        common = dict(
            input_text="",
            input_ids=array("q", [1, 2]),
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(),
        )
        requests = [
            TokenizedEmbeddingReqInput(**common),
            TokenizedGenerateReqInput(
                **common,
                input_embeds=None,
                return_logprob=False,
                logprob_start_len=0,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=True,
            ),
        ]
        for req in requests:
            with self.subTest(kind=type(req).__name__):
                req.dp_dispatch_seq = 3
                req.dp_dispatch_cum_tokens = 56897
                decoded = msgpack_decode(
                    msgpack_encode(msgpack_decode(msgpack_encode(req)))
                )
                self.assertEqual(
                    (decoded.dp_dispatch_seq, decoded.dp_dispatch_cum_tokens),
                    (3, 56897),
                )
                wire = msgspec.msgpack.decode(msgpack_encode(req))
                self.assertEqual(wire[-2:], [3, 56897])
                legacy = msgpack_decode(msgspec.msgpack.encode(wire[:-2]))
                self.assertEqual(
                    (legacy.dp_dispatch_seq, legacy.dp_dispatch_cum_tokens), (0, 0)
                )
                self.assertEqual(list(legacy.input_ids), [1, 2])

    def test_legacy_snapshot_and_untracked_policy_keep_existing_behavior(self):
        ctl = self.make_controller()
        self.dispatch(ctl, 40)
        ctl.dp_budget.update_budget(
            [_load(dp_rank=0, timestamp=1, num_total_tokens=12)]
        )
        self.assertEqual(ctl.dp_budget.total_tokens[0], 12)
        ctl.dp_budget.track_dispatches = False
        ctl.dp_budget.update_budget(
            [
                _load(
                    dp_rank=0,
                    timestamp=2,
                    num_total_tokens=15,
                    dp_dispatch_ack_seq=0,
                    dp_dispatch_ack_cum_tokens=0,
                )
            ]
        )
        self.assertEqual(ctl.dp_budget.total_tokens[0], 15)


class TestRoundRobinScheduler(CustomTestCase):
    def test_cycles_through_active_workers_in_order(self):
        ctl = _make_controller(num_dp_ranks=4)
        for _ in range(8):
            ctl.round_robin_scheduler(_req())
        # 8 reqs across 4 active workers — 2 each, in round-robin order
        for i, worker in enumerate(ctl.workers):
            self.assertEqual(worker.send_pyobj.call_count, 2, f"worker {i} call count")

    def test_skips_inactive_workers(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl._active_workers = [0, 2]
        for _ in range(6):
            ctl.round_robin_scheduler(_req())
        # Only workers 0 and 2 are active — should split 6 reqs evenly
        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 3)
        ctl.workers[1].send_pyobj.assert_not_called()
        self.assertEqual(ctl.workers[2].send_pyobj.call_count, 3)
        ctl.workers[3].send_pyobj.assert_not_called()

    def test_routed_dp_rank_bypasses_counter(self):
        """External dp-rank routing must not advance the counter."""
        ctl = _make_controller(num_dp_ranks=4)
        ctl.round_robin_scheduler(_req(routed_dp_rank=2))
        ctl.workers[2].send_pyobj.assert_called_once()
        self.assertEqual(
            ctl.round_robin_counter,
            0,
            "external routing must not advance the round-robin counter",
        )
        # Subsequent round-robin req still lands on worker 0
        ctl.round_robin_scheduler(_req())
        ctl.workers[0].send_pyobj.assert_called_once()


class TestDispatchingWithTrace(CustomTestCase):
    def _make_traced_controller(self) -> DataParallelController:
        ctl = _make_controller(num_dp_ranks=4)
        ctl.refresh_load_budget_on_dispatch = True
        ctl.refresh_load_budget = MagicMock()
        ctl.dispatching = MagicMock()
        ctl.dispatch_health_check = MagicMock()
        return ctl

    def test_batch_aborts_only_the_unroutable_item(self):
        """The batch itself has no rid, so aborting it would leave every item hanging."""
        for dispatch in ("dispatch_batch_generate", "dispatch_batch_embedding"):
            with self.subTest(dispatch=dispatch):
                ctl = self._make_traced_controller()
                reqs = [_req(rid=rid) for rid in ("a", "b", "c")]
                ctl.dispatching_with_trace = MagicMock(
                    side_effect=[None, DPRoutingUnavailable("retired"), None]
                )
                ctl._abort_undispatchable = MagicMock()
                getattr(ctl, dispatch)(reqs)
                self.assertEqual(ctl.dispatching_with_trace.call_count, 3)
                self.assertEqual(
                    ctl._abort_undispatchable.call_args_list,
                    [call(reqs[1], "retired")],
                )


class TestHealthCheckScheduler(CustomTestCase):
    def test_health_and_user_round_robin_state_are_independent(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.round_robin_scheduler(_req())
        self.assertEqual(ctl.health_round_robin_counter, 0)
        ctl.dispatch_health_check(_req(rid="HEALTH_CHECK"))
        self.assertEqual(ctl.round_robin_counter, 1)
        self.assertEqual(ctl.health_round_robin_counter, 1)
        ctl.round_robin_scheduler(_req())
        self.assertEqual(ctl.round_robin_counter, 2)
        self.assertEqual(ctl.health_round_robin_counter, 1)


class TestFollowBootstrapRoomScheduler(CustomTestCase):
    def test_dispatches_by_bootstrap_room_modulo(self):
        ctl = _make_controller(num_dp_ranks=4)
        for room, expected_rank in [
            (0, 0),
            (1, 1),
            (4, 0),
            (5, 1),
            (100, 0),
            (101, 1),
        ]:
            ctl.follow_bootstrap_room_scheduler(_req(bootstrap_room=room))
            ctl.workers[expected_rank].send_pyobj.assert_called()


class TestTotalRequestsScheduler(CustomTestCase):
    def test_dispatches_to_min_request_worker(self):
        ctl = _make_controller(num_dp_ranks=4)
        ctl.dp_budget.total_requests = [5, 3, 1, 4]
        ctl.total_requests_scheduler(_req())
        ctl.workers[2].send_pyobj.assert_called_once()
        for i in (0, 1, 3):
            ctl.workers[i].send_pyobj.assert_not_called()
        self.assertEqual(
            ctl.dp_budget.total_requests[2],
            2,
            "DPBudget must record the dispatch by incrementing the counter",
        )


class TestUpdateActiveRanks(CustomTestCase):
    def test_refreshes_active_workers_and_masks_unprovisioned_slots(self):
        """Verify that status updates refresh the worker cache and preserve masking of
        unprovisioned slots."""
        ctl = _make_controller(num_dp_ranks=2, max_dp_size=4)
        # Rank 1 dies; trailing True values would leak onto slots 2 and 3
        # if we copied ranks.status without intersecting dp_active.
        ctl.update_active_ranks(ActiveRanksOutput(status=[True, False, True, True]))
        self.assertEqual(ctl.status, [True, False, False, False])
        self.assertEqual(ctl._active_workers, [0])
        self.assertEqual(ctl._active_count_cache, 1)

        ctl.round_robin_scheduler(_req())
        ctl.round_robin_scheduler(_req())
        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 2)
        for i in (1, 2, 3):
            ctl.workers[i].send_pyobj.assert_not_called()

        ctl.update_active_ranks(ActiveRanksOutput(status=[True, True, False, False]))
        self.assertEqual(ctl._active_workers, [0, 1])


class TestRefreshLoadBudgetThrottle(CustomTestCase):
    @staticmethod
    def _controller_with_reader(num_dp_ranks, snapshots):
        ctl = _make_controller(num_dp_ranks)
        ctl.load_snapshot_reader = MagicMock()
        ctl.load_snapshot_reader.read_all.return_value = snapshots
        return ctl

    def test_throttled_refresh_spreads_a_burst_across_ranks(self):
        idle = [_load(dp_rank=i, timestamp=1.0, num_total_tokens=0) for i in range(4)]
        ctl = self._controller_with_reader(num_dp_ranks=4, snapshots=idle)
        # A refresh stamp in the future keeps every call inside the window, so
        # the burst runs entirely on speculative counters.
        ctl._last_refresh_time = time.perf_counter() + 3600.0

        for _ in range(8):
            ctl.refresh_load_budget()
            ctl.total_tokens_scheduler(_req(input_ids=[0] * 100))

        ctl.load_snapshot_reader.read_all.assert_not_called()
        self.assertEqual(
            ctl.dp_budget.total_tokens,
            [200, 200, 200, 200],
            "speculative increments should spread the burst evenly",
        )
        for i, worker in enumerate(ctl.workers):
            self.assertEqual(
                worker.send_pyobj.call_count, 2, f"worker {i} should get 2 of 8 reqs"
            )

    def test_refresh_outside_window_overwrites_speculative_increments(self):
        reported = [
            _load(dp_rank=0, timestamp=2.0, num_total_tokens=10),
            _load(dp_rank=1, timestamp=2.0, num_total_tokens=20),
        ]
        ctl = self._controller_with_reader(num_dp_ranks=2, snapshots=reported)
        ctl._last_refresh_time = 0.0  # window has long passed
        ctl.dp_budget.total_tokens = [999, 999]

        ctl.refresh_load_budget()

        ctl.load_snapshot_reader.read_all.assert_called_once()
        self.assertEqual(
            ctl.dp_budget.total_tokens,
            [10, 20],
            "a fresh snapshot must replace the speculative state",
        )
        self.assertGreater(ctl._last_refresh_time, 0.0)

    def test_unchanged_snapshot_does_not_reset_the_burst(self):
        frozen = [_load(dp_rank=i, timestamp=1.0, num_total_tokens=0) for i in range(2)]
        ctl = self._controller_with_reader(num_dp_ranks=2, snapshots=frozen)
        ctl._last_refresh_time = 0.0
        ctl.refresh_load_budget()  # adopts timestamp 1.0

        for _ in range(4):
            ctl.total_tokens_scheduler(_req(input_ids=[0] * 50))
        after_burst = list(ctl.dp_budget.total_tokens)

        ctl._last_refresh_time = 0.0  # let the next refresh through the throttle
        ctl.refresh_load_budget()  # same timestamp -> update_budget skips it

        self.assertEqual(
            after_burst, [100, 100], "burst should have spread over both ranks"
        )
        self.assertEqual(
            ctl.dp_budget.total_tokens,
            after_burst,
            "a stale-timestamp snapshot must not wipe the speculative state",
        )


_RECEIVER = "sglang.srt.managers.scheduler_components.request_receiver."


def _dp_attention_leader(*, rank: int, local_control: bool) -> SimpleNamespace:
    """Leader of DP group `rank` under --tp 2 --attn-dp-size 2."""
    return SimpleNamespace(
        attn_dp_enabled=True,
        enable_dp_attention_local_control_broadcast=local_control,
        attn_tp_rank=0,
        attn_cp_rank=0,
        attn_tp_size=1,
        attn_cp_size=1,
        tp_size=2,
        tp_group=SimpleNamespace(rank=rank, ranks=[0, 1], cpu_group=object()),
    )


def _receive_round(*, pulled_by_rank: list, local_control: bool) -> list:
    """One lock-step iteration of both leaders; returns what each one applies.

    Global rank 0 is the source of the tp_group control broadcast.
    """
    receiver = SchedulerRequestReceiver(
        recv_from_tokenizer=None,
        recv_skipper=None,
        input_blocker=None,
        mm_receiver=None,
        model_config=SimpleNamespace(is_multimodal=False),
        max_recv_per_poll=-1,
        request_retirer=None,
        get_last_batch=lambda: None,
        rust_server_mode=False,
    )
    sent_by_src = []

    def broadcast_pyobj(data, rank, dist_group, src):
        if rank == src:
            sent_by_src.append(data)
        return sent_by_src[-1]

    applied = []
    for rank, pulled in enumerate(pulled_by_rank):
        with (
            patch(
                _RECEIVER + "get_parallel",
                return_value=_dp_attention_leader(
                    rank=rank, local_control=local_control
                ),
            ),
            patch(
                _RECEIVER + "is_control_broadcast_local",
                return_value=local_control,
            ),
            patch(
                _RECEIVER + "attn_cp_tp_broadcast_pyobj",
                side_effect=lambda reqs: reqs,
            ),
            patch(_RECEIVER + "broadcast_pyobj", side_effect=broadcast_pyobj),
        ):
            applied.append(receiver._broadcast_reqs_across_ranks(list(pulled)))
    return applied


class TestDPAttentionAbortRoute(CustomTestCase):
    def test_abort_is_applied_after_its_request_on_the_owner_rank(self):
        """An accepted abort for a request on DP rank 1 must reach rank 1 after the
        request, even when rank 1 drained its socket just before the request arrived."""
        for local_control in (False, True):
            with self.subTest(local_control=local_control):
                ctl = _make_controller(num_dp_ranks=2)
                ctl.control_message_step = 1 if local_control else 2  # tp_size
                ctl.init_dispatcher()
                gen = TokenizedGenerateReqInput(
                    rid="victim",
                    routed_dp_rank=1,
                    input_text="",
                    input_ids=[1],
                    input_embeds=None,
                    mm_inputs=None,
                    token_type_ids=None,
                    sampling_params=SamplingParams(),
                    return_logprob=False,
                    logprob_start_len=0,
                    top_logprobs_num=0,
                    token_ids_logprob=None,
                    stream=False,
                )
                abort = AbortReq(rid="victim")

                ctl.round_robin_scheduler(gen)
                ctl._request_dispatcher(abort)
                sockets = [
                    [c.args[0] for c in worker.send_pyobj.call_args_list]
                    for worker in ctl.workers
                ]
                # Rank 1 polls before the controller forwards; rank 0 polls after.
                first = _receive_round(
                    pulled_by_rank=[sockets[0], []], local_control=local_control
                )
                second = _receive_round(
                    pulled_by_rank=[[], sockets[1]], local_control=local_control
                )

                self.assertEqual(first[1] + second[1], [gen, abort])
                self.assertEqual((first[0] + second[0]).count(abort), 1)


if __name__ == "__main__":
    unittest.main()
