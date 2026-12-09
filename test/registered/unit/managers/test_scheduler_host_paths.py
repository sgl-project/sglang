"""Unit tests for three scheduler-host paths:

- `_LeaderMesh` and `HierTagExchange` in
  srt/managers/scheduler_components/shm_tag_exchange.py: the host leaders of a
  multi-host shared-memory exchange swap rows over TCP, for any number of hosts;
- `enable_async_logging` in srt/utils/log_utils.py and its
  --enable-scheduler-async-logging switch in the scheduler process;
- --hicache-load-block-quota on the MHA host pool's per-layer load-back.
"""

import logging
import socket
import threading
import unittest
from contextlib import nullcontext
from datetime import timedelta
from logging.handlers import QueueHandler
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler_components import shm_tag_exchange
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import mha as mha_host
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.server_args import prepare_server_args
from sglang.srt.utils import log_utils, stale_shm_cleanup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# A broken protocol fails here instead of waiting out the 30-minute default.
_TIMEOUT_S = 30.0


def _init_gloo(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=_TIMEOUT_S),
    )


def _loopback():
    return patch("sglang.srt.utils.network.get_local_ip_auto", return_value="127.0.0.1")


def _payload(host: int, call: int) -> bytes:
    # Lengths differ per host and per call, and host 0's first payload is empty.
    return bytes((host * 31 + call + i) % 256 for i in range(host * 7 + call * 3))


def _leader_mesh_rank(rank: int, world: int, init_file: str) -> None:
    _init_gloo(rank, world, init_file)
    try:
        with _loopback():
            mesh = shm_tag_exchange._LeaderMesh(
                dist.group.WORLD, host=rank, num_hosts=world, timeout_s=_TIMEOUT_S
            )
        others = [h for h in range(world) if h != rank]
        assert mesh.peers == others, (rank, mesh.peers)

        # Each pair shares one connection, opened by the higher host to the
        # lower host's listening port.
        ends = {
            peer: (sock.getsockname(), sock.getpeername())
            for peer, sock in mesh.socks.items()
        }
        every = [None] * world
        dist.all_gather_object(every, ends)
        for low in range(world):
            listen_ports = {every[low][high][0][1] for high in range(low + 1, world)}
            assert len(listen_ports) <= 1, (low, listen_ports)
            for high in range(low + 1, world):
                low_local, low_remote = every[low][high]
                high_local, high_remote = every[high][low]
                assert (low_local, low_remote) == (high_remote, high_local)

        for call in range(4):
            got = mesh.swap(_payload(rank, call))
            assert got == {h: _payload(h, call) for h in others}, (rank, call)
    finally:
        dist.destroy_process_group()


def _hier_exchange_rank(
    rank: int, world: int, init_file: str, hosts: tuple, tcp: bool
) -> None:
    _init_gloo(rank, world, init_file)
    try:
        with (
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.override(tcp),
            patch.object(socket, "gethostname", return_value=f"host{hosts[rank]}"),
            _loopback(),
            _shm_names(),
        ):
            exchange = shm_tag_exchange.HierTagExchange(dist.group.WORLD, "mesh")
        try:
            members = [
                [r for r in range(world) if hosts[r] == h] for h in dict.fromkeys(hosts)
            ]
            assert exchange.members == members, exchange.members
            assert (exchange.mesh is not None) == (tcp and exchange.is_leader)
            gloo = (
                patch.object(
                    shm_tag_exchange.dist,
                    "all_gather",
                    side_effect=AssertionError("leaders took the gloo all_gather"),
                )
                if tcp
                else nullcontext()
            )
            with gloo:
                for seq in range(1, 4):
                    rows = exchange.allgather([seq, 10 * seq + rank])
                    assert rows == [[seq, 10 * seq + r] for r in range(world)], (
                        rank,
                        rows,
                    )
        finally:
            exchange.local.close()
            exchange.full.close()
    finally:
        dist.destroy_process_group()


def _shm_names():
    # macOS caps POSIX shared-memory names at 30 bytes;
    # elsewhere keep the prefix the CI stale-shm sweep reclaims.
    import sys

    if sys.platform == "darwin":
        return patch.object(stale_shm_cleanup, "_SGL_SHM_PREFIX", "s")
    return nullcontext()


class TestLeaderMesh(CustomTestCase):
    def _run(self, fn, world, *args):
        with TemporaryDirectory() as directory:
            fork_ranks(
                fn,
                args=(world, str(Path(directory) / "gloo-init"), *args),
                nprocs=world,
            )

    def test_every_pair_of_leaders_swaps_its_payloads(self):
        """Each leader gets every other leader's payload of the same call, over
        one connection per pair, whatever the number of hosts."""
        for world in (2, 3, 4):
            with self.subTest(hosts=world):
                self._run(_leader_mesh_rank, world)

    def test_leaders_exchange_over_tcp(self):
        """With SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP=1 the host leaders use
        the TCP mesh, not the gloo all_gather, and every rank, leader or not,
        reads every rank's row in rank order. Hosts hold different numbers of
        interleaved ranks, so payloads differ in length."""
        # hosts[rank] is the host of that rank.
        for hosts in ((0, 1), (0, 1, 0), (0, 1, 2, 1), (0, 1, 2, 3)):
            with self.subTest(hosts=hosts):
                self._run(_hier_exchange_rank, len(hosts), hosts, True)

    def test_leaders_keep_the_gloo_all_gather_without_the_switch(self):
        self._run(_hier_exchange_rank, 3, (0, 1, 0), False)


class _BlockingHandler(logging.Handler):
    """A sink that blocks in emit until released, recording what it wrote."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.records = []

    def emit(self, record):
        self.entered.set()
        self.resume.wait(_TIMEOUT_S)
        self.records.append(record)


def _restore_root_logger(handlers, level):
    root = logging.getLogger()
    root.handlers = handlers
    root.setLevel(level)


class TestAsyncLogging(CustomTestCase):
    def setUp(self):
        root = logging.getLogger()
        self.addCleanup(_restore_root_logger, list(root.handlers), root.level)
        root.setLevel(logging.INFO)

    def _capture_exit_hooks(self, register):
        """Run every exit hook `register` caught, once, at the latest on cleanup;
        returns the hooks and a function that runs them now."""
        hooks = [c.args[0] for c in register.call_args_list]
        stopped = []

        def stop():
            if not stopped:
                stopped.append(True)
                for hook in hooks:
                    hook()

        self.addCleanup(stop)
        return hooks, stop

    def _enable(self, **kwargs):
        """enable_async_logging, returning its registered exit hook."""
        with patch.object(log_utils.atexit, "register") as register:
            log_utils.enable_async_logging(**kwargs)
        hooks, stop = self._capture_exit_hooks(register)
        self.assertEqual(len(hooks), 1)
        return stop

    def test_a_blocked_sink_does_not_block_the_logging_thread(self):
        sink = _BlockingHandler()
        logging.getLogger().handlers = [sink]
        stop = self._enable(max_queued=3)
        logger = logging.getLogger("sglang.test.async_logging")

        logger.info("r0")
        self.assertTrue(sink.entered.wait(_TIMEOUT_S))
        # The sink holds r0; the queue takes three more and drops the rest,
        # all without waiting for the sink.
        for i in range(1, 6):
            logger.info("r%d", i)
        (handler,) = logging.getLogger().handlers
        self.assertEqual(handler.dropped, 2)
        self.assertEqual(sink.records, [])

        created = sink.records
        sink.resume.set()
        stop()
        self.assertEqual([r.getMessage() for r in created], ["r0", "r1", "r2", "r3"])
        # Records keep the logging thread's identity and their enqueue time.
        self.assertEqual({r.thread for r in created}, {threading.get_ident()})
        self.assertEqual(
            [r.created for r in created], sorted(r.created for r in created)
        )
        # The exit hook hands the sink back to the root logger.
        self.assertEqual(logging.getLogger().handlers, [sink])

    def test_handler_levels_still_apply(self):
        info, error = _RecordingHandler(logging.INFO), _RecordingHandler(logging.ERROR)
        logging.getLogger().handlers = [info, error]
        stop = self._enable()
        logger = logging.getLogger("sglang.test.async_logging")
        logger.info("note")
        logger.error("boom")
        stop()
        self.assertEqual(info.messages, ["note", "boom"])
        self.assertEqual(error.messages, ["boom"])

    def test_enabling_twice_or_without_handlers_is_a_no_op(self):
        root = logging.getLogger()
        root.handlers = []
        with patch.object(log_utils.atexit, "register") as register:
            log_utils.enable_async_logging()
        hooks, _ = self._capture_exit_hooks(register)
        self.assertEqual((root.handlers, hooks), ([], []))

        sink = _RecordingHandler(logging.INFO)
        root.handlers = [sink]
        self._enable()
        wrapped = list(root.handlers)
        with patch.object(log_utils.atexit, "register") as register:
            log_utils.enable_async_logging()
        hooks, _ = self._capture_exit_hooks(register)
        self.assertEqual((root.handlers, hooks), (wrapped, []))

    def test_scheduler_process_switch(self):
        """--enable-scheduler-async-logging moves the scheduler process's log
        sink behind a queue; without it the sink stays on the root logger."""
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                argv = ["--model-path", "dummy"]
                if enabled:
                    argv.append("--enable-scheduler-async-logging")
                self.assertEqual(
                    prepare_server_args(argv).enable_scheduler_async_logging, enabled
                )
                # The switch comes from the published config; the raw record
                # passed in disagrees on purpose.
                override = rc.get_context().override_server_args(
                    enable_scheduler_async_logging=enabled
                )
                override.install()
                server_args = prepare_server_args(
                    ["--model-path", "dummy"]
                    + ([] if enabled else ["--enable-scheduler-async-logging"])
                )
                self.addCleanup(override.restore)
                with (
                    rc.get_parallel().override(dp_rank=None, tp_rank=0, moe_ep_rank=0),
                    patch.object(scheduler_module, "kill_itself_when_parent_died"),
                    patch.object(scheduler_module.setproctitle, "setproctitle"),
                    patch.object(scheduler_module.faulthandler, "enable"),
                    patch.object(log_utils.atexit, "register") as register,
                ):
                    scheduler_module.configure_scheduler_process(server_args, gpu_id=0)
                _, stop = self._capture_exit_hooks(register)
                handlers = list(logging.getLogger().handlers)
                stop()
                self.assertEqual(
                    [isinstance(h, QueueHandler) for h in handlers], [enabled]
                )


class _RecordingHandler(logging.Handler):
    def __init__(self, level):
        super().__init__(level)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _copy_one_layer(
    *, k_cache_dst, v_cache_dst, k_cache_src, v_cache_src, indices_dst, indices_src, **_
):
    k_cache_dst[indices_dst] = k_cache_src[indices_src].to(k_cache_dst.dtype)
    v_cache_dst[indices_dst] = v_cache_src[indices_src].to(v_cache_dst.dtype)


class TestHiCacheLoadBlockQuota(CustomTestCase):
    """The per-layer load-back kernel gets --hicache-load-block-quota; unset,
    it gets None, which keeps the kernel's own default."""

    LAYERS = 2

    def setUp(self):
        # prepare_server_args reconfigures the root logger.
        root = logging.getLogger()
        self.addCleanup(_restore_root_logger, list(root.handlers), root.level)

    def _host(self, layout):
        device = MHATokenToKVPool(
            size=15,
            page_size=2,
            dtype=torch.float16,
            head_num=2,
            head_dim=4,
            layer_num=self.LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )
        host = MHATokenToKVPoolHost(
            buffer_info=device.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=2,
            layout=layout,
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=device.size,
            start_layer=device.start_layer,
            end_layer=device.end_layer,
            write_back_staging=device.hicache_write_back_staging,
        )
        # The JIT kernel is CUDA-only; its stand-in below does the same copy.
        host.can_use_jit = True
        return device, host

    def _load_layer(self, layout, quota):
        override = rc.get_context().override_server_args(hicache_load_block_quota=quota)
        override.install()
        self.addCleanup(override.restore)
        device, host = self._host(layout)
        for buffer in host.kv_buffer:
            buffer.copy_(torch.randn_like(buffer, dtype=torch.float32))
        host_indices = torch.tensor([2, 3, 6, 7])
        device_indices = torch.tensor([4, 5, 8, 9])
        quotas = []

        def kernel(**kwargs):
            quotas.append(kwargs["block_quota"])
            _copy_one_layer(**kwargs)

        with patch.object(mha_host, "jit_transfer_hicache_one_layer", kernel):
            host.load_to_device_per_layer(
                device, host_indices, device_indices, layer_id=1, io_backend="kernel"
            )
        for device_buffer, host_buffer in zip(
            (device.k_buffer[1], device.v_buffer[1]), host.kv_buffer
        ):
            # layer_first is [layer, slot, ...], page_first [slot, layer, ...].
            rows = (
                host_buffer[1, host_indices]
                if layout == "layer_first"
                else host_buffer[host_indices, 1]
            )
            torch.testing.assert_close(device_buffer[device_indices], rows)
        return quotas

    def test_load_back_passes_the_quota(self):
        for layout in ("layer_first", "page_first"):
            for quota in (None, 4):
                with self.subTest(layout=layout, quota=quota):
                    self.assertEqual(self._load_layer(layout, quota), [quota])

    def test_flag_parses_and_defaults_to_unset(self):
        server_args = prepare_server_args(
            ["--model-path", "dummy", "--hicache-load-block-quota", "4"]
        )
        self.assertEqual(server_args.hicache_load_block_quota, 4)
        server_args = prepare_server_args(["--model-path", "dummy"])
        self.assertIsNone(server_args.hicache_load_block_quota)


if __name__ == "__main__":
    unittest.main()
