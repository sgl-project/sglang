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

    def test_elastic_buffer_connects_new_ranks_and_rejects_shrink(self):
        """Growing connects new ranks; a rejected shrink preserves the target."""
        buffer = MagicMock()
        factory = MagicMock()
        factory.create_elastic.return_value = buffer
        resources = SimpleNamespace(buffers={})
        parallel = SimpleNamespace(max_ep_size=4, elastic_ep_initial_size=2, tp_size=2)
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
        ):
            self.assertIs(EPBuffer.get_ep_buffer(**self._buffer_args()), buffer)
            EPBuffer.on_scale(2, 4)
            self.assertIs(EPBuffer.get_ep_buffer(**self._buffer_args()), buffer)
            state = resources.buffers["mooncake_ep_state"]
            self.assertEqual(state.connected_ep_size, 4)
            self.assertEqual(
                buffer.connect_ranks.call_args_list, [call([0, 1]), call([2, 3])]
            )
            with self.assertRaisesRegex(RuntimeError, "does not support scale-down"):
                EPBuffer.on_scale(4, 2)
            self.assertEqual(state.scale_to, 4)
            self.assertEqual(state.dispatch_ep_size, 4)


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
            self.assertIs(layer0._active_ranks, state_ranks)
            self.assertIs(layer1._active_ranks, state_ranks)
            self.assertEqual(fake_buffer.seen_tensors[-1].tolist(), [1, 0, 1, 1])

    def test_capture_guardrail_does_not_cache_graph_private_active_ranks(self):
        """Cold allocation during graph capture must not leak into EPBuffer state."""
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
            capturing_ranks = impl._get_active_ranks(torch.device("cpu"))
            self.assertEqual(capturing_ranks.tolist(), [1, 1, 1, 1])
            self.assertIsNone(resources.buffers["mooncake_ep_state"].active_ranks)
            self.assertIsNone(impl._active_ranks)

            # Once populated outside capture, subsequent capture calls reuse it.
            cap.return_value = False
            warmed = EPBuffer.get_active_ranks(group, torch.device("cpu"))
            self.assertIs(resources.buffers["mooncake_ep_state"].active_ranks, warmed)

            cap.return_value = True
            reused = EPBuffer.get_active_ranks(group, torch.device("cpu"))
            self.assertIs(reused, warmed)


if __name__ == "__main__":
    unittest.main()
