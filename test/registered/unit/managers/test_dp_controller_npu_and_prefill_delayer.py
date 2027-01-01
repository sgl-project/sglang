"""Unit tests for multi-replica DP isolation, bootstrap loopback/port resolution,
PrefillDelayer mid-chunk piggybacking, and DP prefill/decode interval edge cases."""

import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.distributed.bootstrap import _resolve_dist_init_method
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    _compute_npu_dp_hccl_base_port,
)
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context, get_parallel, get_serving
from sglang.srt.server_args import PortArgs

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestNpuPureDpControllerIsolation(CustomTestCase):
    def test_hccl_base_port_computation_disjoint_and_bounded(self):
        ports = [_compute_npu_dp_hccl_base_port("28000", 30000, r) for r in range(4)]
        self.assertEqual(ports, [28000, 28128, 28256, 28384])

        low_ports = [
            _compute_npu_dp_hccl_base_port("15000", 30000, r) for r in range(2)
        ]
        self.assertEqual(low_ports, [15000, 15128])

        wrapped = [_compute_npu_dp_hccl_base_port("65450", 30000, r) for r in range(2)]
        for p in wrapped:
            self.assertGreaterEqual(p, 1024)
            self.assertLessEqual(p, 65520 - 128)
        self.assertNotEqual(wrapped[0], wrapped[1])

        auto_ports = [_compute_npu_dp_hccl_base_port(None, 30123, r) for r in range(4)]
        self.assertEqual(len(set(auto_ports)), 4)
        for i in range(1, len(auto_ports)):
            self.assertEqual(auto_ports[i] - auto_ports[i - 1], 128)

    def test_launch_tensor_parallel_group_isolates_and_restores_hccl_port(self):
        ctl = SimpleNamespace()
        ctl.local_kv_hint_sources = []
        ctl.local_kv_event_sources = []
        ctl._record_scheduler_init_infos = (
            DataParallelController._record_scheduler_init_infos.__get__(ctl)
        )
        ctl.env_lock = threading.Lock()
        ctl.attn_replica_size = 1
        ctl.prelaunched_schedulers = None
        ctl.scheduler_procs = []
        ctl.run_scheduler_process_func = MagicMock()
        ctl._scheduler_init_info_lock = threading.Lock()
        ctl._scheduler_init_infos = []

        observed_env = []

        class _FakeProc:
            def __init__(self, target=None, args=()):
                self.args = args

            def start(self):
                dp_rank = self.args[5]
                observed_env.append((dp_rank, os.environ.get("HCCL_IF_BASE_PORT")))

        class _FakeReader:
            def recv(self):
                return {
                    "max_total_num_tokens": 4096,
                    "max_req_len": 2048,
                    "max_req_input_len": 2047,
                    "startup_time": None,
                }

        parallel = SimpleNamespace(
            attn_dp_enabled=False,
            num_dp_ranks=2,
            pp_size=1,
            tp_size=2,
            nnodes=1,
            node_rank=0,
            moe_dp_size=1,
            ep_size=1,
            ep_join_rank_offset=0,
        )
        exec_ctx = SimpleNamespace(
            features=SimpleNamespace(enable_memory_saver=False),
            moe=SimpleNamespace(is_ep_offset_joiner=False),
        )
        device_ctx = SimpleNamespace(base_gpu_id=0, gpu_id_step=1)
        server_args = SimpleNamespace(device="npu", port=30000, enable_numa=False)
        port_args = SimpleNamespace()

        with (
            patch(
                "sglang.srt.managers.data_parallel_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_exec",
                return_value=exec_ctx,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_device",
                return_value=device_ctx,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.mp.Pipe",
                side_effect=lambda duplex=False: (_FakeReader(), MagicMock()),
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.mp.Process",
                side_effect=_FakeProc,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.numa_utils.configure_subprocess",
            ),
            patch.dict(os.environ, {"HCCL_IF_BASE_PORT": "29000"}, clear=False),
        ):
            DataParallelController.launch_tensor_parallel_group(
                ctl, server_args, port_args, 0, 0
            )
            DataParallelController.launch_tensor_parallel_group(
                ctl, server_args, port_args, 2, 1
            )
            self.assertEqual(os.environ.get("HCCL_IF_BASE_PORT"), "29000")

        self.assertEqual(
            observed_env,
            [(0, "29000"), (0, "29000"), (1, "29128"), (1, "29128")],
        )

    def test_launch_dp_schedulers_propagates_ipc_channels_and_distinct_nccl_ports(self):
        ctl = SimpleNamespace()
        ctl.local_kv_hint_sources = []
        ctl.local_kv_event_sources = []
        ctl.context = MagicMock()
        ctl.workers = [None, None]
        captured_port_args = []

        def _fake_launch_thread(server_args, tmp_port_args, base_gpu_id, dp_rank, ev):
            captured_port_args.append((dp_rank, base_gpu_id, tmp_port_args))
            ev.set()

        ctl.launch_tensor_parallel_group_thread = _fake_launch_thread

        parent_port_args = PortArgs(
            tokenizer_ipc_name="ipc:///tmp/parent_tok",
            scheduler_input_ipc_name="ipc:///tmp/parent_sched",
            detokenizer_ipc_name="ipc:///tmp/parent_detok",
            nccl_port=28500,
            metrics_ipc_name="ipc:///tmp/parent_metrics",
            tokenizer_worker_ipc_name="ipc:///tmp/parent_tok_worker",
            decoupled_spec_ipc_config=None,
            load_collector_ipc_name="ipc:///tmp/parent_load",
            instance_id="inst_abc123",
        )
        fresh_ports = iter(
            [
                PortArgs(
                    tokenizer_ipc_name="ipc:///tmp/r0_tok",
                    scheduler_input_ipc_name="ipc:///tmp/r0_sched",
                    detokenizer_ipc_name="ipc:///tmp/r0_detok",
                    nccl_port=28500,
                    metrics_ipc_name="ipc:///tmp/r0_metrics",
                    tokenizer_worker_ipc_name="ipc:///tmp/r0_tok_worker",
                    decoupled_spec_ipc_config=None,
                    load_collector_ipc_name="",
                    instance_id="r0_id",
                ),
                PortArgs(
                    tokenizer_ipc_name="ipc:///tmp/r1_tok",
                    scheduler_input_ipc_name="ipc:///tmp/r1_sched",
                    detokenizer_ipc_name="ipc:///tmp/r1_detok",
                    nccl_port=28500,
                    metrics_ipc_name="ipc:///tmp/r1_metrics",
                    tokenizer_worker_ipc_name="ipc:///tmp/r1_tok_worker",
                    decoupled_spec_ipc_config=None,
                    load_collector_ipc_name="",
                    instance_id="r1_id",
                ),
            ]
        )
        parallel = SimpleNamespace(num_dp_ranks=2, tp_size=2, pp_size=1, node_rank=0)
        device_ctx = SimpleNamespace(gpu_id_step=1)
        server_args = SimpleNamespace(nccl_port=28500)

        with (
            patch(
                "sglang.srt.managers.data_parallel_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_device",
                return_value=device_ctx,
            ),
            patch.object(PortArgs, "init_new", side_effect=lambda _: next(fresh_ports)),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_free_port_below_ephemeral",
                return_value=28501,
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.bind_port",
                side_effect=lambda p: MagicMock(port=p),
            ),
            patch(
                "sglang.srt.managers.data_parallel_controller.get_zmq_socket",
                return_value=MagicMock(),
            ),
        ):
            DataParallelController.launch_dp_schedulers(
                ctl, server_args, parent_port_args
            )

        self.assertEqual(len(captured_port_args), 2)
        (_, gpu0, pa0), (_, gpu1, pa1) = sorted(captured_port_args, key=lambda x: x[0])
        self.assertEqual((gpu0, gpu1), (0, 2))
        self.assertEqual((pa0.nccl_port, pa1.nccl_port), (28500, 28501))
        self.assertNotEqual(pa0.scheduler_input_ipc_name, pa1.scheduler_input_ipc_name)
        for pa in (pa0, pa1):
            self.assertEqual(pa.tokenizer_ipc_name, "ipc:///tmp/parent_tok")
            self.assertEqual(pa.detokenizer_ipc_name, "ipc:///tmp/parent_detok")
            self.assertEqual(pa.metrics_ipc_name, "ipc:///tmp/parent_metrics")
            self.assertEqual(
                pa.tokenizer_worker_ipc_name, "ipc:///tmp/parent_tok_worker"
            )
            self.assertEqual(pa.load_collector_ipc_name, "ipc:///tmp/parent_load")
            self.assertEqual(pa.instance_id, "inst_abc123")


class TestBootstrapResolveDistInitMethod(CustomTestCase):
    def test_single_node_wildcard_hosts_normalize_to_loopback(self):
        cases = [
            ("0.0.0.0", "tcp://127.0.0.1:31234"),
            ("*", "tcp://127.0.0.1:31234"),
            ("::", "tcp://[::1]:31234"),
            ("[::]", "tcp://[::1]:31234"),
            ("10.10.0.5", "tcp://10.10.0.5:31234"),
        ]
        for host, expected in cases:
            with (
                self.subTest(host=host),
                published_topology(tp_size=2),
                get_serving().override(host=host),
            ):
                self.assertEqual(_resolve_dist_init_method(dist_port=31234), expected)

    def test_single_node_pure_dp_uses_per_replica_dist_port_even_with_dist_init_addr(
        self,
    ):
        with (
            published_topology(tp_size=2),
            get_parallel().override(
                num_dp_ranks=2,
                attn_dp_enabled=False,
                nnodes=1,
                dist_init_addr="0.0.0.0:29500",
            ),
        ):
            self.assertEqual(
                _resolve_dist_init_method(dist_port=31001), "tcp://127.0.0.1:31001"
            )
            self.assertEqual(
                _resolve_dist_init_method(dist_port=31002), "tcp://127.0.0.1:31002"
            )

        # Under DP-attention, all ranks join a single shared process group on na.port.
        with (
            published_topology(tp_size=4, attn_dp_size=2),
            get_parallel().override(dist_init_addr="0.0.0.0:29500"),
        ):
            self.assertEqual(
                _resolve_dist_init_method(dist_port=31001), "tcp://127.0.0.1:29500"
            )


class TestPrefillDelayerMidChunkPiggyback(CustomTestCase):
    def test_midchunk_rank_allows_peer_dp_ranks_to_piggyback(self):
        rank_inputs = []

        def _make_delayer():
            with (
                get_context().override_server_args(),
                get_parallel().override(
                    attn_dp_enabled=True,
                    num_dp_ranks=4,
                    attn_tp_size=1,
                    attn_cp_size=1,
                    tp_group=SimpleNamespace(
                        cpu_group=None, device_group=None, device="cpu"
                    ),
                ),
            ):
                d = PrefillDelayer(max_delay_passes=10, token_usage_low_watermark=0.15)
            d.skip_first_delayer = False
            d._gather_info = lambda **_: torch.tensor(
                [
                    [
                        int(inp["prefillable"]),
                        0,
                        inp["running_bs"],
                        1,
                        inp["waiting"],
                        0,
                        int(inp["force_extend"]),
                    ]
                    for inp in rank_inputs
                ],
                dtype=torch.int64,
            )
            return d

        delayers = [_make_delayer() for _ in range(4)]

        # Without mid-chunk force_extend, mixed [1, 1, 0, 0] delays prefill.
        rank_inputs[:] = [
            dict(prefillable=True, running_bs=3, waiting=1, force_extend=False),
            dict(prefillable=True, running_bs=2, waiting=1, force_extend=False),
            dict(prefillable=False, running_bs=3, waiting=0, force_extend=False),
            dict(prefillable=False, running_bs=3, waiting=0, force_extend=False),
        ]
        for i, d in enumerate(delayers):
            exec_pass = PrefillDelayerSinglePassExecutor(d, token_usage=0.6)
            allowed = exec_pass.negotiate_should_allow_prefill(
                local_prefillable=rank_inputs[i]["prefillable"],
                running_batch=rank_inputs[i]["running_bs"],
                max_prefill_bs=1,
                max_running_requests=8,
                waiting_queue_len=rank_inputs[i]["waiting"],
                local_force_extend=rank_inputs[i]["force_extend"],
            )
            exec_pass.finalize(actual_prefill_bs=0)
            self.assertFalse(allowed)

        # When Rank 0 is mid-chunk (force_extend=True), Rank 1 piggybacks immediately.
        rank_inputs[0]["force_extend"] = True
        for i, d in enumerate(delayers):
            exec_pass = PrefillDelayerSinglePassExecutor(d, token_usage=0.6)
            allowed = exec_pass.negotiate_should_allow_prefill(
                local_prefillable=rank_inputs[i]["prefillable"],
                running_batch=rank_inputs[i]["running_bs"],
                max_prefill_bs=1,
                max_running_requests=8,
                waiting_queue_len=rank_inputs[i]["waiting"],
                local_force_extend=rank_inputs[i]["force_extend"],
            )
            exec_pass.finalize(actual_prefill_bs=1 if i < 2 else 0)
            self.assertTrue(allowed)
            self.assertIsNone(d._curr_state)


class TestSchedulerDpPrefillDecodeInterval(CustomTestCase):
    def test_empty_cluster_batch_clears_remaining_interval(self):
        scheduler = SimpleNamespace()
        scheduler.prefill_decode_interval = 6
        scheduler._prefill_decode_interval_remaining = 0
        scheduler.prefill_decode_interval_min_bs = 0
        scheduler.require_mlp_sync = True

        Scheduler._arm_prefill_decode_interval(
            scheduler, SimpleNamespace(is_extend_in_batch=True)
        )
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 6)

        # First round defers; when mlp_sync confirms cluster-wide None batch,
        # _arm_prefill_decode_interval(None) clears the remaining 5 rounds.
        empty_rb = SimpleNamespace(
            batch_size=lambda: 0, is_empty=lambda: True, is_prefill_only=False
        )
        self.assertTrue(Scheduler._should_defer_prefill(scheduler, empty_rb))
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 5)
        Scheduler._arm_prefill_decode_interval(scheduler, None)
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)
        self.assertFalse(Scheduler._should_defer_prefill(scheduler, empty_rb))

    def test_deferring_rank_reports_running_batch_to_prefill_delayer(self):
        observations = []

        def negotiate(**values):
            observations.append(values)
            return SimpleNamespace(
                output_allow=False,
                output_reason="delay",
                wait_forward_passes=0,
                wait_seconds=0.0,
                input_estimation="mixed",
            )

        delayer = SimpleNamespace(
            coalesce=False,
            _metrics_collector=None,
            _debug_log_enabled=False,
            _negotiate_should_allow_prefill=negotiate,
        )
        scheduler = SimpleNamespace()
        scheduler.require_mlp_sync = True
        scheduler.prefill_decode_interval_min_bs = 4
        scheduler.prefill_delayer = delayer
        scheduler.max_prefill_bs = 2
        scheduler.max_running_requests = 16
        scheduler.waiting_queue = [object(), object(), object()]

        running_batch = SimpleNamespace(batch_size=lambda: 7)
        Scheduler._negotiate_prefill_delayer_while_deferring(scheduler, running_batch)

        self.assertEqual(
            observations,
            [
                dict(
                    local_prefillable=False,
                    token_usage=0.0,
                    running_batch=7,
                    max_prefill_bs=2,
                    max_running_requests=16,
                    waiting_queue_len=3,
                    local_force_extend=False,
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
