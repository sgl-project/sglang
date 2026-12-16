"""CPU-only regression tests for Mooncake EP elastic fault mask publication."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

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
    """Simulates Mooncake EP combine where a peer timeout is discovered only
    during the deferred receive phase (or after the async combine completes)."""

    def __init__(self, capacity: int, active_ep_size: int, faulted_rank: int):
        self._mask = torch.ones(capacity, dtype=torch.int32)
        self._mask[:active_ep_size] = 0
        self._faulted_rank = faulted_rank

    def _discover_fault(self):
        self._mask[self._faulted_rank] = 1

    def combine(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        handle,
        async_finish: bool,
        return_recv_hook: bool,
    ):
        if return_recv_hook:
            return hidden_states, None, self._discover_fault
        return hidden_states, _FakeEvent(self._discover_fault), None

    def query_mask_buffer(self, output: torch.Tensor):
        output.copy_(self._mask)


class TestMooncakeElasticCombineFaultMask(CustomTestCase):
    def _run_final_layer_combine(self, *, return_recv_hook: bool):
        capacity = 4
        active_ep_size = 2
        faulted_rank = 1

        active = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
        state = ElasticEPState(
            active_ranks=active,
            last_active_ranks=active.clone(),
            active_ranks_cpu=active.clone(),
            effective_ep_size=active_ep_size,
            original_ep_size=active_ep_size,
        )
        fake_buffer = _FakeElasticMooncakeBuffer(
            capacity=capacity,
            active_ep_size=active_ep_size,
            faulted_rank=faulted_rank,
        )
        fake_eplb = _FakeEPLBManager()
        fake_mooncake = {
            "mooncake": SimpleNamespace(),
            "mooncake.mooncake_ep_buffer": SimpleNamespace(Buffer=object),
        }

        with (
            patch.dict(sys.modules, fake_mooncake),
            patch.object(ElasticEPStateManager, "_instance", state),
            patch.object(EPBuffer, "is_elastic_ep_enabled", return_value=True),
            patch.object(EPBuffer, "get_dispatch_ep_size", return_value=active_ep_size),
            patch.object(
                _MooncakeEPDispatcherImpl, "_get_buffer", return_value=fake_buffer
            ),
        ):
            impl = _MooncakeEPDispatcherImpl(
                group=SimpleNamespace(size=lambda: active_ep_size),
                router_topk=2,
                permute_fusion=False,
                num_experts=4,
                num_local_experts=2,
                hidden_size=16,
                params_dtype=torch.bfloat16,
                return_recv_hook=return_recv_hook,
                deepep_mode=DeepEPMode.LOW_LATENCY,
            )
            hidden = torch.zeros((2, 16), dtype=torch.bfloat16)
            topk_ids = torch.zeros((2, 2), dtype=torch.int64)
            topk_weights = torch.ones((2, 2), dtype=torch.float32)

            combine_state = impl.combine_a(hidden, topk_ids, topk_weights)
            impl.combine_b(*combine_state)

            triggered = maybe_rebalance_after_rank_fault(eplb_manager=fake_eplb)

        return state, triggered, fake_eplb.rebalance_calls

    def test_fault_discovered_in_final_combine_recv_hook_triggers_rebalance(self):
        """A peer timeout first detected in the final MoE layer's combine recv
        hook must be published to ElasticEPState.active_ranks so post-forward
        rebalance/retry triggers instead of returning incomplete expert outputs."""
        state, triggered, rebalance_calls = self._run_final_layer_combine(
            return_recv_hook=True
        )
        self.assertEqual(state.active_ranks.tolist(), [1, 0, 0, 0])
        self.assertTrue(triggered)
        self.assertEqual(rebalance_calls, 1)

    def test_fault_discovered_after_final_combine_event_wait_triggers_rebalance(self):
        """In the async-event combine mode, fault mask publication must wait
        until event.current_stream_wait() completes so a timeout in the final
        MoE combine is observed by post-forward fault detection."""
        state, triggered, rebalance_calls = self._run_final_layer_combine(
            return_recv_hook=False
        )
        self.assertEqual(state.active_ranks.tolist(), [1, 0, 0, 0])
        self.assertTrue(triggered)
        self.assertEqual(rebalance_calls, 1)

    def test_capacity_mask_through_shrink_and_pending_recover(self):
        """Reserved slots stay inactive, while a real post-recover fault is reported."""
        active = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
        state = ElasticEPState(
            active_ranks=active,
            last_active_ranks=active.clone(),
            active_ranks_cpu=active.clone(),
            effective_ep_size=2,
            original_ep_size=4,
        )
        buffer = _FakeElasticMooncakeBuffer(4, 2, faulted_rank=1)
        eplb = _FakeEPLBManager()
        impl = object.__new__(_MooncakeEPDispatcherImpl)
        impl._elastic_ep = True
        impl._elastic_state = state
        impl._mask_buffer = torch.empty_like(active)
        impl.return_recv_hook = True
        with (
            patch.object(ElasticEPStateManager, "_instance", state),
            patch.object(ElasticEPStateManager, "_poll_faults", None),
            patch.object(EPBuffer, "get_dispatch_ep_size", return_value=4),
            patch.object(_MooncakeEPDispatcherImpl, "_get_buffer", return_value=buffer),
            patch("torch.distributed.is_initialized", return_value=False),
        ):
            impl.combine_b(None, None, lambda: None)
            self.assertEqual(state.active_ranks.tolist(), [1, 1, 0, 0])
            self.assertFalse(maybe_rebalance_after_rank_fault(eplb_manager=eplb))

            state.pending_ep_size = 3
            buffer._mask[1] = 1
            impl.combine_b(None, None, lambda: None)
            self.assertFalse(maybe_rebalance_after_rank_fault(eplb_manager=eplb))

            buffer._mask[:] = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
            ElasticEPStateManager.commit_scale()
            impl.combine_b(None, None, lambda: None)
            self.assertEqual(state.active_ranks.tolist(), [1, 1, 1, 0])
            self.assertFalse(maybe_rebalance_after_rank_fault(eplb_manager=eplb))

            buffer._mask[1] = 1
            impl.combine_b(None, None, lambda: None)
            self.assertTrue(maybe_rebalance_after_rank_fault(eplb_manager=eplb))
            self.assertEqual(state.active_ranks.tolist(), [1, 0, 1, 0])
            self.assertEqual(eplb.rebalance_calls, 1)


if __name__ == "__main__":
    unittest.main()
