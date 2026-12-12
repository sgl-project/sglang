"""Unit tests for encoder embedding transfer over NIXL: no NIXL install, no GPU."""

import asyncio
import concurrent.futures
import ctypes
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import zmq

import sglang.srt.disaggregation.encoder.nixl_engine as nixl_engine
import sglang.srt.disaggregation.encoder.receiver as encoder_receiver
import sglang.srt.disaggregation.encoder.server as encoder_server
from sglang.srt.disaggregation.encoder.nixl_engine import NixlEmbeddingEngine
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EmbeddingPool,
    MMReceiverGrpc,
    MMReceiverHTTP,
    WaitingRDMARequest,
)
from sglang.srt.disaggregation.encoder.server import MMEncoder
from sglang.srt.disaggregation.nixl.transport import NixlTransport
from sglang.srt.environ import envs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.serialization import safe_pickle_loads
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _covers(regions, addr, length, kind):
    return any(
        region_kind == kind and ptr <= addr and addr + length <= ptr + size
        for ptr, size, region_kind in regions
    )


class LoopbackNixlAgent:
    """In-process NIXL agent. A WRITE copies bytes between host regions, and
    only into a region the peer has registered and this agent has loaded."""

    def __init__(self, name, fabric):
        self.name = name
        self._fabric = fabric
        fabric[name] = self
        self.regions = set()
        self.loaded = {}
        self.loads = []
        self.polls_before_done = 0
        self.final_state = "DONE"
        self.state_checks = 0

    def register_memory(self, descs, kind):
        self.regions.update((ptr, length, kind) for ptr, length, _, _ in descs)
        return descs

    def get_reg_descs(self, descs, kind):
        return descs, kind

    def deregister_memory(self, reg_descs):
        descs, kind = reg_descs
        self.regions.difference_update(
            (ptr, length, kind) for ptr, length, _, _ in descs
        )

    def get_agent_metadata(self):
        return json.dumps({"name": self.name, "regions": sorted(self.regions)}).encode()

    def add_remote_agent(self, metadata):
        peer = json.loads(metadata)
        self.loaded[peer["name"]] = {tuple(region) for region in peer["regions"]}
        self.loads.append(peer["name"])
        return peer["name"]

    def check_remote_metadata(self, name):
        return name in self.loaded

    def remove_remote_agent(self, name):
        del self.loaded[name]

    def get_xfer_descs(self, descs, kind):
        return [(addr, length, kind) for addr, length, _ in descs.tolist()]

    def initialize_xfer(self, op, src, dst, peer_name):
        assert op == "WRITE"
        for addr, length, kind in src:
            if not _covers(self.regions, addr, length, kind):
                raise RuntimeError("source is not registered")
        writable = self.loaded[peer_name] & self._fabric[peer_name].regions
        for addr, length, kind in dst:
            if not _covers(writable, addr, length, kind):
                raise RuntimeError("destination is not registered")
        return {"copies": list(zip(src, dst)), "polls": self.polls_before_done}

    def transfer(self, xfer):
        for (src, length, _), (dst, _, _) in xfer["copies"]:
            ctypes.memmove(dst, src, length)
        return "PROC"

    def check_xfer_state(self, xfer):
        self.state_checks += 1
        if xfer["polls"] > 0:
            xfer["polls"] -= 1
            return "PROC"
        return self.final_state


def _engine(name, fabric, device=-1):
    agent = LoopbackNixlAgent(name, fabric)
    return NixlEmbeddingEngine(NixlTransport(agent=agent), device=device), agent


class TestNixlEmbeddingEngine(CustomTestCase):
    def setUp(self):
        self.fabric = {}
        self.encoder, self.encoder_agent = _engine("encoder", self.fabric)
        self.language, self.language_agent = _engine("language", self.fabric)
        self.source = torch.arange(64, dtype=torch.uint8)
        self.landing = torch.zeros(128, dtype=torch.uint8)
        self.encoder.register(self.source.data_ptr(), self.source.nbytes)
        self.language.register(self.landing.data_ptr(), self.landing.nbytes)

    def _send(self, session_id=None, landing=None, offset=0):
        landing = self.landing if landing is None else landing
        return self.encoder.transfer_sync(
            self.language.session_id if session_id is None else session_id,
            self.source.data_ptr(),
            landing.data_ptr() + offset,
            self.source.nbytes,
        )

    def _assert_send_fails(self, reason, **kwargs):
        with self.assertLogs(nixl_engine.logger, level="ERROR") as logs:
            self.assertEqual(self._send(**kwargs), -1)
        self.assertIn(reason, logs.output[0])

    def test_write_lands_at_the_address_the_peer_names(self):
        self.assertEqual(self._send(offset=32), 0)

        self.assertEqual(self.landing[32:96].tolist(), self.source.tolist())
        self.assertEqual(int(self.landing[:32].sum() + self.landing[96:].sum()), 0)

    def test_peer_is_loaded_once_while_its_session_is_unchanged(self):
        self._send()
        self._send(offset=64)

        self.assertEqual(self.encoder_agent.loads, ["language"])

    def test_a_new_registration_changes_the_session_and_reaches_the_writer(self):
        first_session = self.language.session_id
        second_landing = torch.zeros(64, dtype=torch.uint8)
        self.language.register(second_landing.data_ptr(), second_landing.nbytes)

        self.assertNotEqual(self.language.session_id, first_session)
        self._send(session_id=first_session)
        self._assert_send_fails(
            "destination is not registered",
            session_id=first_session,
            landing=second_landing,
        )
        self.assertEqual(self._send(landing=second_landing), 0)
        self.assertEqual(second_landing.tolist(), self.source.tolist())

    def test_write_is_polled_until_nixl_concludes(self):
        self.encoder_agent.polls_before_done = 3

        self.assertEqual(self._send(), 0)
        self.assertEqual(self.encoder_agent.state_checks, 4)

    def test_failed_write_returns_minus_one_and_logs_the_nixl_reason(self):
        self.encoder_agent.final_state = "ERR"
        self._assert_send_fails("NIXL write to language failed: NIXL reported ERR")

        self.encoder_agent.final_state = "DONE"
        self.assertEqual(self._send(), 0)

    def test_unregistered_source_is_rejected(self):
        other = torch.zeros(8, dtype=torch.uint8)
        with self.assertLogs(nixl_engine.logger, level="ERROR") as logs:
            ret = self.encoder.transfer_sync(
                self.language.session_id, other.data_ptr(), self.landing.data_ptr(), 8
            )

        self.assertEqual(ret, -1)
        self.assertIn("is not registered", logs.output[0])

    def test_buffer_stays_registered_until_its_last_deregister(self):
        """Concurrent sends of one embedding each register and deregister it."""
        ptr = self.source.data_ptr()
        self.encoder.register(ptr, self.source.nbytes)

        self.encoder.deregister(ptr)
        self.assertEqual(self._send(), 0)

        self.encoder.deregister(ptr)
        self.assertEqual(self.encoder_agent.regions, set())
        self._assert_send_fails("is not registered")

    def test_session_id_of_another_backend_or_agent_is_rejected(self):
        session_id = self.language.session_id
        for bad in (
            "10.0.0.1:12345",
            "nixl:language:not-a-session",
            session_id.replace("nixl:language:", "nixl:other:"),
        ):
            with self.subTest(bad=bad[:24]):
                self._assert_send_fails("Invalid NIXL session id", session_id=bad)

    def test_a_peer_nixl_dropped_is_loaded_again(self):
        self._send()
        self.encoder_agent.remove_remote_agent("language")

        self.assertEqual(self._send(), 0)
        self.assertEqual(self.encoder_agent.loads, ["language", "language"])

    def test_idle_peers_beyond_the_cap_are_unloaded(self):
        other, _ = _engine("other", self.fabric)
        other_landing = torch.zeros(64, dtype=torch.uint8)
        other.register(other_landing.data_ptr(), other_landing.nbytes)

        with patch.object(nixl_engine, "_MAX_PEERS", 1):
            self._send()
            self._send(session_id=other.session_id, landing=other_landing)
            self.assertEqual(set(self.encoder_agent.loaded), {"other"})
            # An unloaded peer is loaded again by its next send.
            self.assertEqual(self._send(), 0)

    def test_a_failed_unload_of_an_idle_peer_does_not_fail_the_send(self):
        other, _ = _engine("other", self.fabric)
        other_landing = torch.zeros(64, dtype=torch.uint8)
        other.register(other_landing.data_ptr(), other_landing.nbytes)

        with (
            patch.object(nixl_engine, "_MAX_PEERS", 1),
            patch.object(
                self.encoder_agent,
                "remove_remote_agent",
                side_effect=RuntimeError("already gone"),
            ),
        ):
            self._send()
            with self.assertLogs(nixl_engine.logger, level="ERROR") as logs:
                ret = self._send(session_id=other.session_id, landing=other_landing)

        self.assertEqual(ret, 0)
        self.assertIn("Failed to unload idle NIXL peer language", logs.output[0])
        self.assertEqual(other_landing.tolist(), self.source.tolist())

    def test_close_releases_every_registration(self):
        self._send()
        self.encoder.close()

        self.assertEqual(self.encoder_agent.regions, set())
        self.assertEqual(self.encoder_agent.loaded, {})


class TestNixlEmbeddingEngineCreate(CustomTestCase):
    def _create(self, params="{}", ib_devices=None, ucx_net_devices=None, **kwargs):
        """Create an engine under a fixed environment; returns what the
        transport was created with and the kind of memory the engine registers."""
        created = {}
        agent = LoopbackNixlAgent("agent", {})

        def create(**transport_kwargs):
            created.update(transport_kwargs)
            return NixlTransport(agent=agent)

        with (
            patch.dict(os.environ),
            envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.override("UCX"),
            envs.SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS.override(params),
            patch(
                "sglang.srt.distributed.device_communicators."
                "mooncake_transfer_engine.get_ib_devices_for_gpu",
                return_value=ib_devices,
            ) as ib_device_query,
            patch.object(NixlTransport, "create", side_effect=create),
        ):
            os.environ.pop("UCX_NET_DEVICES", None)
            if ucx_net_devices is not None:
                os.environ["UCX_NET_DEVICES"] = ucx_net_devices
            engine = NixlEmbeddingEngine.create(**kwargs)
        created["ib_device_queries"] = ib_device_query.call_args_list
        buffer = torch.zeros(8, dtype=torch.uint8)
        engine.register(buffer.data_ptr(), buffer.nbytes)
        (_, _, memory_kind) = next(iter(agent.regions))
        return created, memory_kind

    def test_backend_comes_from_the_pd_nixl_environment(self):
        created, memory_kind = self._create(
            params='{"ucx_error_handling_mode": "none"}',
            ib_devices="mlx5_0,mlx5_1",
            device_type="cuda",
            gpu_id=2,
            ib_device="mlx5_0,mlx5_1",
        )

        self.assertEqual(created["ib_device_queries"], [call("mlx5_0,mlx5_1", 2)])
        self.assertEqual(created["backend"], "UCX")
        self.assertEqual(
            created["backend_params"],
            {"ucx_error_handling_mode": "none", "device_list": "mlx5_0, mlx5_1"},
        )
        self.assertEqual(created["gpu_id"], 2)
        self.assertEqual(memory_kind, "VRAM")

    def test_ucx_net_devices_overrides_the_ib_device_flag(self):
        created, _ = self._create(
            ib_devices="mlx5_0",
            ucx_net_devices="mlx5_3:1",
            device_type="cuda",
            gpu_id=0,
            ib_device="mlx5_0",
        )

        self.assertEqual(created["backend_params"], {})

    def test_ib_device_follows_the_pd_rules(self):
        """Port suffixes and a disagreeing device_list are refused, as in PD."""
        for params, ib_devices, error in (
            ("{}", "mlx5_0:1", "without port suffixes"),
            ('{"device_list": "mlx5_1"}', "mlx5_0", "Conflicting NIXL UCX device_list"),
        ):
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    self._create(
                        params=params,
                        ib_devices=ib_devices,
                        device_type="cuda",
                        gpu_id=0,
                        ib_device=ib_devices,
                    )

    def test_cpu_engine_registers_host_memory(self):
        _, memory_kind = self._create(device_type="cpu", gpu_id=0)

        self.assertEqual(memory_kind, "DRAM")

    def test_backend_params_must_be_a_string_map(self):
        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            self._create(params='{"a": 1}', device_type="cpu", gpu_id=0)


class TestEncoderSendOverNixl(CustomTestCase):
    def setUp(self):
        fabric = {}
        engine, self.encoder_agent = _engine("encoder", fabric)
        self.language, _ = _engine("language", fabric)
        pool = EmbeddingPool(
            device_type="cpu", gpu_id=0, size_bytes=4096, engine=self.language
        )
        self.embedding = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        self.landing, self.address, _ = pool.try_alloc(self.embedding.nbytes)
        self.mm_data = EmbeddingData(
            "rid", 1, 0, torch.tensor([[1, 2, 3]]), Modality.IMAGE, self.embedding
        )

        context = zmq.Context()
        self.pull = context.socket(zmq.PULL)
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.addCleanup(context.term)
        self.addCleanup(self.pull.close, linger=0)
        self.addCleanup(executor.shutdown)
        self.port = self.pull.bind_to_random_port("tcp://127.0.0.1")

        self.encoder = MMEncoder.__new__(MMEncoder)
        self.encoder._element_size = self.embedding.element_size()
        self.encoder.engine = engine
        self.encoder.transfer_backend = "nixl"
        self.encoder.sync_context = context
        self.encoder.executor = executor
        self.encoder.send_timeout = 5
        self.encoder._register_shared_mr(self.mm_data, self.embedding)

    def _send(self):
        with patch.object(
            encoder_server,
            "get_disagg",
            return_value=SimpleNamespace(encoder_transfer_backend="nixl"),
        ):
            asyncio.run(
                self.encoder._send(
                    self.embedding,
                    self.mm_data,
                    f"127.0.0.1:{self.port}",
                    session_id=self.language.session_id,
                    buffer_address=self.address,
                )
            )

    def test_send_writes_the_embedding_then_acks_without_a_payload(self):
        self._send()

        self.assertTrue(self.pull.poll(5000))
        ack = safe_pickle_loads(self.pull.recv())
        self.assertEqual(ack.req_id, "rid")
        self.assertIsNone(ack.embedding)
        self.assertEqual(ack.shape, [6, 4])
        torch.testing.assert_close(
            self.landing.view(torch.float32).reshape(6, 4), self.embedding
        )

        self.encoder._deregister_shared_mr(self.mm_data)
        self.assertEqual(self.encoder_agent.regions, set())

    def test_failed_write_fails_the_send_and_is_still_timed(self):
        self.encoder_agent.final_state = "ERR"
        metrics = Mock()

        with (
            patch.object(encoder_server, "encoder_metrics_collector", metrics),
            self.assertLogs(nixl_engine.logger, level="ERROR"),
            self.assertRaisesRegex(
                encoder_server.InternalError, "nixl transfer_sync failed for rid"
            ),
        ):
            self._send()

        self.assertEqual(metrics.observe_transfer.call_args.kwargs, {"backend": "nixl"})


class TestNixlReceiver(CustomTestCase):
    @staticmethod
    def _receiver():
        receiver = MMReceiverHTTP.__new__(MMReceiverHTTP)
        receiver.device_type = "cpu"
        receiver.gpu_id = 0
        return receiver

    def test_scheduler_rank_registers_one_landing_pool(self):
        language, agent = _engine("language", {})
        receiver = self._receiver()

        with (
            patch.object(
                NixlEmbeddingEngine, "create", return_value=language
            ) as create,
            patch.object(
                encoder_receiver,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_ib_device="mlx5_0"),
            ),
            envs.SGLANG_EMBEDDING_POOL_SIZE_MB.override(1),
        ):
            receiver._init_nixl_receive()

        create.assert_called_once_with(device_type="cpu", gpu_id=0, ib_device="mlx5_0")
        self.assertIs(receiver.embeddings_engine, language)
        self.assertEqual(
            agent.regions, {(receiver.embedding_pool.base, 1024 * 1024, "DRAM")}
        )

    def test_nixl_needs_the_landing_pool(self):
        with envs.SGLANG_EMBEDDING_POOL_SIZE_MB.override(0):
            with self.assertRaisesRegex(ValueError, "SGLANG_EMBEDDING_POOL_SIZE_MB"):
                self._receiver()._init_nixl_receive()

    def test_nixl_requests_take_the_rdma_receive_path(self):
        receiver = self._receiver()
        receiver.encoder_transfer_backend = "nixl"
        receiver.embeddings_engine = object()
        receiver.embedding_pool = object()
        receiver.dtype = torch.float16
        receiver._process_waiting_requests = Mock(return_value=([], []))

        receiver.process_waiting_requests([])

        args, kwargs = receiver._process_waiting_requests.call_args
        self.assertIs(args[1], WaitingRDMARequest)
        self.assertIs(kwargs["embeddings_engine"], receiver.embeddings_engine)
        self.assertIs(kwargs["embedding_pool"], receiver.embedding_pool)

    def test_grpc_encoders_reject_nixl(self):
        with patch.object(
            encoder_receiver,
            "get_disagg",
            return_value=SimpleNamespace(encoder_transfer_backend="nixl"),
        ):
            with self.assertRaisesRegex(NotImplementedError, "nixl"):
                MMReceiverGrpc(None)


if __name__ == "__main__":
    unittest.main()
