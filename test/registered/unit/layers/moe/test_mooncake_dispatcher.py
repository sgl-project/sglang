"""CPU-only regression tests for Mooncake EP elastic fault mask publication."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

import sglang.srt.layers.moe.token_dispatcher.mooncake as mooncake_mod
from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPState,
    ElasticEPStateManager,
    maybe_rebalance_after_rank_fault,
)
from sglang.srt.layers.moe.token_dispatcher.mooncake import (
    EPBuffer,
    _MooncakeEPDispatcherImpl,
)
from sglang.srt.layers.moe.utils import DeepEPMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _TrackingElasticBuffer:
    """Model the vendor's connected slots and 1=masked convention on CPU."""

    def __init__(self, rank, capacity):
        self.rank = rank
        self.group_size = capacity
        self.connected = {rank}
        self.mask = [int(i != rank) for i in range(capacity)]
        self.connect_calls = []
        self.disconnect_calls = []
        self.mask_updates = []

    def update_memory_buffers(self, **kwargs):
        assert kwargs["num_ranks"] == self.group_size

    def set_tcp_store_group(self, store):
        pass

    def connect_ranks(self, ranks):
        self.connect_calls.append(ranks)
        for rank in ranks:
            if rank == self.rank:
                continue
            if rank in self.connected:
                raise ValueError("rank already connected")
            self.connected.add(rank)
            self.mask[rank] = 0

    def disconnect_ranks(self, ranks):
        self.disconnect_calls.append(ranks)
        for rank in ranks:
            if rank == self.rank:
                continue
            if rank not in self.connected:
                raise ValueError("rank was never connected")
            self.connected.remove(rank)
            self.mask[rank] = 1

    def update_mask_buffer(self, rank, masked):
        self.mask_updates.append((rank, masked))
        self.mask[rank] = int(masked)

    def query_mask_buffer(self, output):
        output.copy_(torch.tensor(self.mask, dtype=torch.int32, device=output.device))


class TestMooncakeEPBuffer(CustomTestCase):
    def _buffer_args(self):
        return dict(
            group=SimpleNamespace(size=lambda: 2),
            hidden_size=16,
            param_bytes=2,
            deepep_mode=DeepEPMode.LOW_LATENCY,
            num_max_dispatch_tokens_per_rank=4,
            num_experts=4,
            num_local_experts=2,
        )

    def test_legacy_buffer_reuse_does_not_read_parallel(self):
        """Legacy buffer reuse must not read the parallel configuration."""
        buffer = MagicMock()
        factory = MagicMock(return_value=buffer)
        resources = SimpleNamespace(buffers={})
        parallel = SimpleNamespace(
            max_ep_size=None, elastic_ep_initial_size=None, tp_size=2
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=factory),
        }
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_resources",
                return_value=resources,
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_parallel",
                return_value=parallel,
            ) as get_parallel,
        ):
            self.assertIs(EPBuffer.get_ep_buffer(**self._buffer_args()), buffer)
            EPBuffer.on_scale(2, 4)
            get_parallel.reset_mock()
            self.assertIs(EPBuffer.get_ep_buffer(**self._buffer_args()), buffer)
            get_parallel.assert_not_called()
            buffer.connect_ranks.assert_not_called()

    def test_shrink_retire_and_recover_with_and_without_graph_reuse(self):
        """Only connected retirees are disconnected; grow activates them again."""
        for reuse in (False, True):
            buffer = _TrackingElasticBuffer(rank=0, capacity=4)
            factory = MagicMock()
            factory.create_elastic.return_value = buffer
            resources = SimpleNamespace(buffers={})
            parallel = SimpleNamespace(
                max_ep_size=4, elastic_ep_initial_size=2, tp_size=2
            )
            modules = {
                "mooncake": SimpleNamespace(),
                "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=factory),
            }
            with (
                self.subTest(reuse=reuse),
                patch.dict(sys.modules, modules),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.get_resources",
                    return_value=resources,
                ),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.get_parallel",
                    return_value=parallel,
                ),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(elastic_ep_reuse_cuda_graph=reuse)
                    ),
                ),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.dist.get_rank",
                    return_value=0,
                ),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.dist.get_world_size",
                    return_value=2,
                ),
                patch.object(
                    ElasticEPStateManager, "get_ep_join_rank_offset", return_value=0
                ),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.get_global_tcp_store",
                    return_value=object(),
                ),
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.nixl_wired_barrier_via_store"
                ) as wired,
            ):
                self.assertIs(EPBuffer.get_ep_buffer(**self._buffer_args()), buffer)
                state = resources.buffers["mooncake_ep_state"]
                self.assertEqual(buffer.mask, [0, 0, 1, 1])
                self.assertEqual(state.dispatch_ep_size, 4 if reuse else 2)
                self.assertEqual(
                    buffer.mask_updates, [(2, True), (3, True)] if reuse else []
                )

                EPBuffer.on_scale(2, 3)
                EPBuffer.get_ep_buffer(**self._buffer_args())
                self.assertEqual(buffer.mask, [0, 0, 0, 1])
                if reuse:
                    buffer.mask[3] = 0  # A peerless slot must be masked again.
                EPBuffer.on_retire([2, 3])  # rank 3 was never connected
                self.assertEqual(buffer.disconnect_calls, [[2]])
                self.assertEqual(buffer.mask, [0, 0, 1, 1])
                self.assertEqual(state.connected_ep_size, 2)
                self.assertEqual(state.dispatch_ep_size, 4 if reuse else 2)

                EPBuffer.on_scale(2, 4)
                EPBuffer.get_ep_buffer(**self._buffer_args())
                self.assertEqual(buffer.mask, [0, 0, 0, 0])
                self.assertEqual(buffer.connected, {0, 1, 2, 3})
                EPBuffer.on_scale(4, 2)
                EPBuffer.get_ep_buffer(**self._buffer_args())
                self.assertEqual(buffer.mask, [0, 0, 1, 1])
                self.assertEqual(buffer.connected, {0, 1})
                self.assertEqual(state.dispatch_ep_size, 4 if reuse else 2)
                self.assertEqual(wired.call_args_list, [call(2), call(3), call(4)])

    def test_recover_joiner_connects_offset_width_and_pending_target(self):
        buffer = _TrackingElasticBuffer(rank=2, capacity=4)
        factory = MagicMock()
        factory.create_elastic.return_value = buffer
        resources = SimpleNamespace(buffers={})
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=factory),
        }
        with (
            patch.dict(sys.modules, modules),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_resources",
                return_value=resources,
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_parallel",
                return_value=SimpleNamespace(
                    max_ep_size=4, elastic_ep_initial_size=3, tp_size=1
                ),
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(elastic_ep_reuse_cuda_graph=True)
                ),
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.dist.get_rank",
                return_value=0,
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.dist.get_world_size",
                return_value=1,
            ),
            patch.object(
                ElasticEPStateManager, "get_ep_join_rank_offset", return_value=2
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_global_tcp_store",
                return_value=object(),
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.nixl_wired_barrier_via_store"
            ) as wired,
        ):
            EPBuffer.on_scale(3, 4)
            EPBuffer.get_ep_buffer(**self._buffer_args())
            factory.create_elastic.assert_called_once()
            self.assertEqual(factory.create_elastic.call_args.kwargs["rank"], 2)
            self.assertEqual(buffer.connect_calls, [[0, 1, 2, 3]])
            self.assertEqual(buffer.mask, [0, 0, 0, 0])
            state = resources.buffers["mooncake_ep_state"]
            self.assertEqual((state.connected_ep_size, state.dispatch_ep_size), (4, 4))
            wired.assert_called_once_with(4)

    def test_mask_unwired_ignores_error_on_already_masked_slot(self):
        buffer = _TrackingElasticBuffer(rank=0, capacity=4)
        buffer.connect_ranks([1, 2])
        buffer.disconnect_ranks([2])
        buffer.mask[3] = 0

        def update_mask_buffer(rank, masked):
            if rank == 2:
                raise RuntimeError("slot already disconnected")
            buffer.mask_updates.append((rank, masked))
            buffer.mask[rank] = int(masked)

        buffer.update_mask_buffer = update_mask_buffer
        state = SimpleNamespace(buffer=buffer)
        with patch.object(mooncake_mod.logger, "warning") as warning:
            EPBuffer._mask_unwired(state, [2, 3])
        self.assertEqual(buffer.mask, [0, 0, 1, 1])
        warning.assert_not_called()

    def test_mask_unwired_warns_when_readback_still_unmasked(self):
        buffer = _TrackingElasticBuffer(rank=0, capacity=4)
        buffer.connect_ranks([1, 2, 3])
        buffer.update_mask_buffer = lambda rank, masked: None
        state = SimpleNamespace(buffer=buffer)
        with self.assertLogs(mooncake_mod.logger, level="WARNING") as caught:
            EPBuffer._mask_unwired(state, [3])
        self.assertEqual(len(caught.records), 1)
        self.assertIn("[3]", caught.output[0])


class _FakeEPLBManager:
    def __init__(self):
        self.rebalance_calls = 0

    def rebalance(self):
        self.rebalance_calls += 1
        yield


class _FakeEvent:
    def __init__(self, on_wait):
        self._on_wait = on_wait

    def current_stream_wait(self):
        self._on_wait()


class _FakeElasticMooncakeBuffer:
    def __init__(self, capacity, faulted_rank):
        self._mask = torch.zeros(capacity, dtype=torch.int32)
        self._faulted_rank = faulted_rank
        self.queries = 0

    def _discover_fault(self):
        self._mask[self._faulted_rank] = 1

    def combine(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        handle,
        async_finish,
        return_recv_hook,
    ):
        if return_recv_hook:
            return hidden_states, None, self._discover_fault
        return hidden_states, _FakeEvent(self._discover_fault), None

    def query_mask_buffer(self, output):
        self.queries += 1
        output.copy_(self._mask)

    def update_mask_buffer(self, rank, masked):
        self._mask[rank] = int(masked)


class TestMooncakeElasticCombineFaultMask(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.now = 100.0
        self.ticks = {}
        active = torch.ones(4, dtype=torch.int32)
        self.inst = ElasticEPState(
            active_ranks=active,
            last_active_ranks=active.clone(),
            active_ranks_cpu=active.clone(),
            effective_ep_size=4,
            original_ep_size=4,
        )
        self.resources = SimpleNamespace(buffers={})
        self.buffer = _FakeElasticMooncakeBuffer(4, faulted_rank=3)
        self.eplb = _FakeEPLBManager()
        for p in (
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_resources",
                return_value=self.resources,
            ),
            patch.object(ElasticEPStateManager, "_instance", self.inst),
            patch.object(
                ElasticEPStateManager,
                "_poll_faults",
                staticmethod(ElasticEPStateManager._poll_faults_mooncake),
            ),
            patch.object(EPBuffer, "is_elastic_ep_enabled", return_value=True),
            patch.object(
                mooncake_mod, "time", SimpleNamespace(monotonic=lambda: self.now)
            ),
            patch.object(mooncake_mod, "is_device_stream_capturing", lambda _: False),
            patch.object(mooncake_mod, "beat_heartbeat", lambda: None),
            patch.object(
                mooncake_mod,
                "read_heartbeats",
                lambda ranks: {rank: self.ticks.get(rank, 0) for rank in ranks},
            ),
            patch("torch.distributed.is_initialized", return_value=False),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.state = EPBuffer._state()
        self.state.buffer = self.buffer
        self.state.elastic_ep = True
        self.state.connected_ep_size = 4

    def _settle(self):
        for now in (100.0, 130.0):
            self.now = now
            EPBuffer.poll_rank_faults()

    def _check_combine_fault(self, return_recv_hook):
        self._settle()
        fake_mooncake = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=object),
        }
        with (
            patch.dict(sys.modules, fake_mooncake),
            patch.object(
                _MooncakeEPDispatcherImpl, "_get_buffer", return_value=self.buffer
            ),
        ):
            impl = _MooncakeEPDispatcherImpl(
                group=SimpleNamespace(size=lambda: 4),
                router_topk=2,
                permute_fusion=False,
                num_experts=4,
                num_local_experts=1,
                hidden_size=16,
                params_dtype=torch.bfloat16,
                return_recv_hook=return_recv_hook,
                deepep_mode=DeepEPMode.LOW_LATENCY,
            )
            hidden = torch.zeros((2, 16), dtype=torch.bfloat16)
            topk_ids = torch.zeros((2, 2), dtype=torch.int64)
            topk_weights = torch.ones((2, 2), dtype=torch.float32)
            combine_state = impl.combine_a(hidden, topk_ids, topk_weights)
            self.assertIs(impl.combine_b(*combine_state), hidden)
        for now in (131.0, 137.0):
            self.now = now
            self.assertFalse(maybe_rebalance_after_rank_fault(eplb_manager=self.eplb))
            self.assertEqual(self.inst.active_ranks.tolist(), [1, 1, 1, 1])
        self.now = 142.0
        self.assertTrue(maybe_rebalance_after_rank_fault(eplb_manager=self.eplb))
        self.assertEqual(self.inst.active_ranks.tolist(), [1, 1, 1, 0])
        self.assertEqual(self.eplb.rebalance_calls, 1)

    def test_fault_discovered_in_final_combine_recv_hook_triggers_rebalance(self):
        self._check_combine_fault(True)

    def test_fault_discovered_after_final_combine_event_wait_triggers_rebalance(self):
        self._check_combine_fault(False)

    def test_a_beating_peer_stays_in_the_mask(self):
        self._settle()
        self.buffer._mask[3] = 1
        stale = mooncake_mod._FAULT_HEARTBEAT_STALE_S
        for step in range(4):
            self.ticks[3] = step + 1
            self.now = 131.0 + step * stale * 0.6
            EPBuffer.poll_rank_faults()
            self.assertEqual(self.inst.active_ranks.tolist(), [1, 1, 1, 1])


class _FakeLegacyMooncakeBuffer:
    """Records raw active_ranks references without retaining them across recv_hook."""

    def __init__(self, group_size: int):
        self.group_size = group_size
        self.seen_tensors: list[torch.Tensor] = []
        self.seen_ptrs: list[int] = []
        self.timeout_rank: int | None = None

    def dispatch(
        self,
        hidden_states,
        topk_ids,
        active_ranks,
        num_max_dispatch_tokens_per_rank,
        num_experts,
        timeout_us,
        use_fp8=False,
        async_finish=False,
        return_recv_hook=False,
    ):
        self.seen_tensors.append(active_ranks)
        self.seen_ptrs.append(active_ranks.data_ptr())
        timeout_rank = self.timeout_rank

        def _hook():
            if timeout_rank is not None:
                active_ranks[timeout_rank] = 0

        masked_m = torch.ones(num_experts, dtype=torch.int32)
        return hidden_states, masked_m, ("handle",), None, _hook

    def combine(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        active_ranks,
        timeout_us,
        handle,
        async_finish=False,
        return_recv_hook=False,
    ):
        self.seen_tensors.append(active_ranks)
        self.seen_ptrs.append(active_ranks.data_ptr())
        return hidden_states, None, (lambda: None)


class TestMooncakeLegacyPersistentActiveRanks(CustomTestCase):
    def _make_impl(self, group_size: int = 4):
        return _MooncakeEPDispatcherImpl(
            group=SimpleNamespace(size=lambda: group_size),
            router_topk=2,
            permute_fusion=False,
            num_experts=8,
            num_local_experts=2,
            hidden_size=16,
            params_dtype=torch.bfloat16,
            return_recv_hook=True,
            deepep_mode=DeepEPMode.LOW_LATENCY,
        )

    def test_legacy_active_ranks_persists_across_hooks_layers_and_timeouts(self):
        """Non-elastic dispatch/combine must reuse one persistent active_ranks
        tensor so deferred recv_hook never sees a freed pointer and peer
        timeout masks propagate across subsequent phases and layers."""
        resources = SimpleNamespace(buffers={})
        fake_buffer = _FakeLegacyMooncakeBuffer(group_size=4)
        fake_mooncake = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=object),
        }

        with (
            patch.dict(sys.modules, fake_mooncake),
            patch.object(ElasticEPStateManager, "_instance", None),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.mooncake.get_resources",
                return_value=resources,
            ),
            patch.object(EPBuffer, "is_elastic_ep_enabled", return_value=False),
            patch.object(
                _MooncakeEPDispatcherImpl, "_get_buffer", return_value=fake_buffer
            ),
        ):
            layer0 = self._make_impl(group_size=4)
            layer1 = self._make_impl(group_size=4)
            hidden = torch.zeros((2, 16), dtype=torch.bfloat16)
            topk_ids = torch.zeros((2, 2), dtype=torch.int64)
            topk_weights = torch.ones((2, 2), dtype=torch.float32)

            fake_buffer.timeout_rank = 1
            _, _, _, hook = layer0._dispatch_core(hidden, topk_ids, use_fp8=False)
            state_ranks = resources.buffers["mooncake_ep_state"].active_ranks
            self.assertIsNotNone(state_ranks)
            self.assertIs(fake_buffer.seen_tensors[0], state_ranks)
            self.assertEqual(state_ranks.tolist(), [1, 1, 1, 1])

            # Simulate peer timeout write during deferred recv_hook.
            hook()
            self.assertEqual(state_ranks.tolist(), [1, 0, 1, 1])

            # Combine on layer0 and dispatch on layer1 reuse the exact same tensor.
            layer0._combine_core(hidden, topk_ids, topk_weights)
            fake_buffer.timeout_rank = None
            layer1._dispatch_core(hidden, topk_ids, use_fp8=False)

            self.assertEqual(len(set(fake_buffer.seen_ptrs)), 1)
            self.assertFalse(hasattr(layer0, "_active_ranks"))
            self.assertFalse(hasattr(layer1, "_active_ranks"))
            self.assertEqual(fake_buffer.seen_tensors[-1].tolist(), [1, 0, 1, 1])

            # Polling logs a warning once for newly masked ranks.
            with (
                patch(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake.time.monotonic",
                    side_effect=[10.0, 12.0, 14.0],
                ),
                self.assertLogs(
                    "sglang.srt.layers.moe.token_dispatcher.mooncake",
                    level="WARNING",
                ) as logs,
            ):
                EPBuffer.poll_masked_ranks()
                # Already-logged rank does not repeat on the next poll.
                EPBuffer.poll_masked_ranks()
                state_ranks[2] = 0
                EPBuffer.poll_masked_ranks()
            self.assertEqual(len(logs.output), 2)
            self.assertIn("[1]", logs.output[0])
            self.assertIn("[2]", logs.output[1])

            # Rebuilding the resource store gives all layers the fresh shared tensor.
            resources.buffers.clear()
            refreshed0 = layer0._get_active_ranks(hidden.device)
            refreshed1 = layer1._get_active_ranks(hidden.device)
            self.assertIsNot(refreshed0, state_ranks)
            self.assertIs(refreshed0, refreshed1)
            self.assertEqual(refreshed0.tolist(), [1, 1, 1, 1])

    def test_capture_miss_raises_and_preallocated_hit_reuses(self):
        """A capture-time cache miss must raise rather than allocate a graph-private
        temporary; once pre-allocated outside capture, capture calls reuse it."""
        resources = SimpleNamespace(buffers={})
        group = SimpleNamespace(size=lambda: 4)
        fake_mooncake = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=object),
        }
        mod = "sglang.srt.layers.moe.token_dispatcher.mooncake"

        with (
            patch.dict(sys.modules, fake_mooncake),
            patch.object(ElasticEPStateManager, "_instance", None),
            patch(f"{mod}.get_resources", return_value=resources),
            patch.object(EPBuffer, "is_elastic_ep_enabled", return_value=False),
            patch(f"{mod}.is_device_stream_capturing", return_value=True) as cap,
        ):
            impl = self._make_impl(group_size=4)
            with self.assertRaises(TypeError):
                impl._get_active_ranks()  # device is required
            with self.assertRaisesRegex(RuntimeError, "not pre-allocated"):
                impl._get_active_ranks(torch.device("cpu"))
            self.assertIsNone(resources.buffers["mooncake_ep_state"].active_ranks)

            # Once populated outside capture, subsequent capture calls reuse it.
            cap.return_value = False
            warmed = EPBuffer.get_active_ranks(group, torch.device("cpu"))
            self.assertIs(resources.buffers["mooncake_ep_state"].active_ranks, warmed)

            cap.return_value = True
            reused = impl._get_active_ranks(torch.device("cpu"))
            self.assertIs(reused, warmed)

    def test_get_ep_buffer_capture_miss_raises_before_creating_buffer(self):
        """Cold get_ep_buffer during graph capture must raise before calling
        Buffer(...) or publishing state.buffer."""
        factory = MagicMock()
        resources = SimpleNamespace(buffers={})
        parallel = SimpleNamespace(
            max_ep_size=None, elastic_ep_initial_size=None, tp_size=2
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=factory),
        }
        mod = "sglang.srt.layers.moe.token_dispatcher.mooncake"

        with (
            patch.dict(sys.modules, modules),
            patch.object(ElasticEPStateManager, "_instance", None),
            patch(f"{mod}.get_resources", return_value=resources),
            patch(f"{mod}.get_parallel", return_value=parallel),
            patch(f"{mod}.is_device_stream_capturing", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "graph capture"):
                EPBuffer.get_ep_buffer(
                    group=SimpleNamespace(size=lambda: 2),
                    hidden_size=16,
                    param_bytes=2,
                    deepep_mode=DeepEPMode.LOW_LATENCY,
                    num_max_dispatch_tokens_per_rank=4,
                    num_experts=4,
                    num_local_experts=2,
                )
            factory.assert_not_called()
            self.assertIsNone(resources.buffers["mooncake_ep_state"].buffer)

    def test_get_ep_buffer_capture_with_prewarmed_active_ranks_still_raises(self):
        """Even if active_ranks is already pre-warmed, first-time Buffer(...)
        construction during graph capture must raise without creating Buffer."""
        factory = MagicMock()
        resources = SimpleNamespace(buffers={})
        parallel = SimpleNamespace(
            max_ep_size=None, elastic_ep_initial_size=None, tp_size=2
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=factory),
        }
        mod = "sglang.srt.layers.moe.token_dispatcher.mooncake"
        group = SimpleNamespace(size=lambda: 2)

        with (
            patch.dict(sys.modules, modules),
            patch.object(ElasticEPStateManager, "_instance", None),
            patch(f"{mod}.get_resources", return_value=resources),
            patch(f"{mod}.get_parallel", return_value=parallel),
            patch(f"{mod}.is_device_stream_capturing", return_value=False) as cap,
        ):
            warmed = EPBuffer.get_active_ranks(group, torch.device("cpu"))
            self.assertIsNotNone(warmed)
            self.assertIsNone(resources.buffers["mooncake_ep_state"].buffer)

            cap.return_value = True
            with self.assertRaisesRegex(RuntimeError, "graph capture"):
                EPBuffer.get_ep_buffer(
                    group=group,
                    hidden_size=16,
                    param_bytes=2,
                    deepep_mode=DeepEPMode.LOW_LATENCY,
                    num_max_dispatch_tokens_per_rank=4,
                    num_experts=4,
                    num_local_experts=2,
                )
            factory.assert_not_called()
            self.assertIsNone(resources.buffers["mooncake_ep_state"].buffer)

    def test_active_ranks_mismatch_raises_instead_of_replacing_in_place(self):
        """Requesting a different ep_size or device on an existing state must
        raise instead of freeing the old persistent tensor in place."""
        resources = SimpleNamespace(buffers={})
        mod = "sglang.srt.layers.moe.token_dispatcher.mooncake"

        with (
            patch.object(ElasticEPStateManager, "_instance", None),
            patch(f"{mod}.get_resources", return_value=resources),
        ):
            first = EPBuffer.get_active_ranks(
                SimpleNamespace(size=lambda: 4), torch.device("cpu")
            )
            with self.assertRaisesRegex(RuntimeError, "cannot be resized or moved"):
                EPBuffer.get_active_ranks(
                    SimpleNamespace(size=lambda: 8), torch.device("cpu")
                )
            with self.assertRaisesRegex(RuntimeError, "cannot be resized or moved"):
                EPBuffer.get_active_ranks(
                    SimpleNamespace(size=lambda: 4), torch.device("meta")
                )
            self.assertIs(resources.buffers["mooncake_ep_state"].active_ranks, first)

    def test_get_ep_buffer_preallocates_without_cuda_gate_and_resolves_platform(self):
        """get_ep_buffer must pre-allocate active_ranks on the active platform
        device without gating on torch.cuda.is_available()."""
        buffer = MagicMock()
        factory = MagicMock(return_value=buffer)
        resources = SimpleNamespace(buffers={})
        parallel = SimpleNamespace(
            max_ep_size=None, elastic_ep_initial_size=None, tp_size=2
        )
        modules = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=factory),
        }
        mod = "sglang.srt.layers.moe.token_dispatcher.mooncake"

        with (
            patch.dict(sys.modules, modules),
            patch.object(ElasticEPStateManager, "_instance", None),
            patch(f"{mod}.get_resources", return_value=resources),
            patch(f"{mod}.get_parallel", return_value=parallel),
            patch(f"{mod}.torch.cuda.is_available", return_value=False),
        ):
            EPBuffer.get_ep_buffer(
                group=SimpleNamespace(size=lambda: 2),
                hidden_size=16,
                param_bytes=2,
                deepep_mode=DeepEPMode.LOW_LATENCY,
                num_max_dispatch_tokens_per_rank=4,
                num_experts=4,
                num_local_experts=2,
            )
            state = resources.buffers["mooncake_ep_state"]
            self.assertIsNotNone(state.active_ranks)
            self.assertEqual(state.active_ranks.tolist(), [1, 1])

        # Non-CUDA accelerator platforms (e.g. XPU / MUSA) resolve via platform + module.
        with (
            patch(f"{mod}.current_platform", SimpleNamespace(device_type="xpu")),
            patch(
                f"{mod}.get_device_module",
                return_value=SimpleNamespace(current_device=lambda: 3),
            ),
        ):
            self.assertEqual(EPBuffer._current_device(), torch.device("xpu", 3))

    def test_poll_masked_ranks_async_device_path_is_non_blocking_and_capture_safe(self):
        """Accelerator polling uses pinned async D2H + Event.query(), skips
        graph capture, and skips non-pinned (e.g. CC) environments."""
        mod = "sglang.srt.layers.moe.token_dispatcher.mooncake"

        class _FakeHostTensor:
            def __init__(self, size: int):
                self._values = [1] * size
                self.copy_calls: list[bool] = []

            def numel(self) -> int:
                return len(self._values)

            def copy_(self, src, non_blocking: bool = False):
                self.copy_calls.append(non_blocking)
                self._values = list(src._values)

            def tolist(self):
                return list(self._values)

        fake_active = SimpleNamespace(
            device=torch.device("cuda", 0),
            shape=(4,),
            dtype=torch.int32,
            numel=lambda: 4,
            _values=[1, 0, 1, 1],
        )
        fake_host = _FakeHostTensor(4)
        fake_event = MagicMock()
        fake_event.query.return_value = False
        fake_stream = object()
        state = SimpleNamespace(
            active_ranks=fake_active,
            active_ranks_host=None,
            mask_copy_event=None,
            mask_copy_in_flight=False,
            logged_masked_ranks=set(),
            last_mask_poll=None,
            mask_poll_disabled_logged=False,
        )
        resources = SimpleNamespace(buffers={"mooncake_ep_state": state})

        with (
            patch(f"{mod}.get_resources", return_value=resources),
            patch(f"{mod}.is_device_stream_capturing", return_value=True) as cap,
            patch(f"{mod}.is_pin_memory_available", return_value=False) as pin_avail,
            patch(f"{mod}.torch.empty", return_value=fake_host) as empty_mock,
            patch(f"{mod}.create_device_event", return_value=fake_event),
            patch(f"{mod}.current_device_stream", return_value=fake_stream),
            patch(f"{mod}.time.monotonic", side_effect=[10.0, 10.1, 10.2, 10.3, 10.4]),
        ):
            # Capture: immediate no-op before touching event/copy.
            EPBuffer.poll_masked_ranks()
            self.assertFalse(state.mask_copy_in_flight)
            fake_event.query.assert_not_called()

            # Non-pinned environment: warn once and skip instead of synchronous D2H.
            cap.return_value = False
            with self.assertLogs(mod, level="WARNING") as disabled_logs:
                EPBuffer.poll_masked_ranks()
                EPBuffer.poll_masked_ranks()
            self.assertEqual(len(disabled_logs.output), 1)
            self.assertIn("pinned host memory is unavailable", disabled_logs.output[0])
            self.assertTrue(state.mask_poll_disabled_logged)
            self.assertFalse(state.mask_copy_in_flight)
            self.assertEqual(fake_host.copy_calls, [])

            # Pinned environment: enqueue async copy + record event.
            pin_avail.return_value = True
            EPBuffer.poll_masked_ranks()
            empty_mock.assert_called_once_with(
                (4,), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self.assertTrue(state.mask_copy_in_flight)
            self.assertEqual(fake_host.copy_calls, [True])
            fake_event.record.assert_called_once_with(fake_stream)

            # Event still pending: do not block or log.
            EPBuffer.poll_masked_ranks()
            self.assertTrue(state.mask_copy_in_flight)
            self.assertEqual(state.logged_masked_ranks, set())

            # Event landed: read host mirror and log warning once.
            fake_event.query.return_value = True
            with self.assertLogs(mod, level="WARNING") as logs:
                EPBuffer.poll_masked_ranks()
            self.assertFalse(state.mask_copy_in_flight)
            self.assertEqual(state.logged_masked_ranks, {1})
            self.assertIn("[1]", logs.output[0])


if __name__ == "__main__":
    unittest.main()
