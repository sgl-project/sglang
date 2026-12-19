"""Global TCPStore master IP when ranks disagree on how to find it (#53700)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import multiprocessing as mp
import os
import socket
import unittest
from datetime import timedelta

import psutil

from sglang.srt.utils.network import get_free_port
from sglang.test.test_utils import CustomTestCase

_WORLD_SIZE = 2


def _find_own_ipv4():
    for addrs in psutil.net_if_addrs().values():
        for addr in addrs:
            if addr.family == socket.AF_INET and not addr.address.startswith("127."):
                return addr.address
    return None


def _create_store(rank, init_method, store_port, dynamic_ranks, env_ranks, results):
    # Rank 0's own address; it differs from a "localhost" rendezvous host.
    os.environ["SGLANG_HOST_IP"] = "127.0.0.1"
    if rank in env_ranks:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
    else:
        os.environ.pop("MASTER_ADDR", None)
    os.environ["SGLANG_TCP_STORE_PORT"] = str(store_port)

    import torch.distributed as dist

    from sglang.srt.distributed import parallel_state
    from sglang.srt.distributed.utils import get_global_tcp_store

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=_WORLD_SIZE,
        timeout=timedelta(seconds=10),
    )
    parallel_state._create_global_tcp_store(
        rank=rank,
        world_size=_WORLD_SIZE,
        dist_init_addr=init_method,
        allow_dynamic_membership=rank in dynamic_ranks,
        required=True,
    )
    results.put((rank, get_global_tcp_store().host))
    dist.destroy_process_group()


class TestGlobalTcpStoreMasterIp(CustomTestCase):
    def _run(
        self,
        dynamic_ranks=(),
        env_ranks=(),
        rendezvous_host="127.0.0.1",
        query="",
        expected_host="127.0.0.1",
    ):
        ctx = mp.get_context("spawn")
        results = ctx.Queue()
        init_method = f"tcp://{rendezvous_host}:{get_free_port()}{query}"
        args = (init_method, get_free_port(), dynamic_ranks, env_ranks, results)
        procs = [
            ctx.Process(target=_create_store, args=(rank, *args))
            for rank in range(_WORLD_SIZE)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join()

        self.assertEqual([p.exitcode for p in procs], [0] * _WORLD_SIZE)
        hosts = dict(results.get(timeout=5) for _ in range(_WORLD_SIZE))
        self.assertEqual(hosts, {0: expected_host, 1: expected_host})

    def test_only_rank0_allows_dynamic_membership(self):
        self._run(dynamic_ranks={0})

    def test_master_addr_set_on_rank0_only(self):
        self._run(env_ranks={0})

    def test_master_addr_set_on_rank1_only(self):
        self._run(env_ranks={1})

    def test_store_host_is_rank0_address_not_rendezvous_host(self):
        # The rendezvous host (e.g. a k8s Service) may not forward the store port.
        self._run(rendezvous_host="localhost")

    def test_dynamic_keeps_rendezvous_host_owned_by_rank0(self):
        # Dynamic launches may open the store port only on the --dist-init-addr NIC.
        own_ip = _find_own_ipv4()
        if own_ip is None:
            self.skipTest("no non-loopback IPv4 address on this host")
        self._run(dynamic_ranks={0, 1}, rendezvous_host=own_ip, expected_host=own_ip)

    def test_dynamic_skips_loopback_rendezvous_host(self):
        # Peers on other nodes cannot reach rank 0 through its loopback.
        self._run(dynamic_ranks={0, 1}, rendezvous_host="localhost")

    def test_init_method_with_query_string(self):
        # As set through SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.
        self._run(dynamic_ranks={0, 1}, query="?use_libuv=0")


class TestIsOwnRoutableAddress(CustomTestCase):
    def test_own_nic_address(self):
        from sglang.srt.distributed.parallel_state import _is_own_routable_address

        own_ip = _find_own_ipv4()
        if own_ip is None:
            self.skipTest("no non-loopback IPv4 address on this host")
        self.assertTrue(_is_own_routable_address(own_ip))

    def test_loopback_and_wildcard_are_skipped(self):
        from sglang.srt.distributed.parallel_state import _is_own_routable_address

        for host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::"):
            with self.subTest(host=host):
                self.assertFalse(_is_own_routable_address(host))

    def test_foreign_address_is_not_own(self):
        from sglang.srt.distributed.parallel_state import _is_own_routable_address

        # TEST-NET-1 (RFC 5737), never assigned to a host.
        self.assertFalse(_is_own_routable_address("192.0.2.1"))


if __name__ == "__main__":
    unittest.main()
