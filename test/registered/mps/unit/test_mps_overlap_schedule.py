"""Invariants for standard overlap scheduling on Apple MPS.

Guards:
- Standard Torch MPS eager leaves overlap scheduling enabled while keeping
  ``mlx-compiled`` on the normal loop.
- ``TorchNativeAttnBackend.forward_decode`` reads host-mirrored decode lengths
  and pool indices without indexing device tensors and stays parity-exact with
  the tensor fallback.
- MPS async D2H/H2D helpers, ``PinnedSmallD2HRing``, and mixed-batch
  ``FutureMap`` input resolution preserve exact values across multi-step
  overlapped event syncs without ``pin_memory`` or ``record_stream``.
"""

import types
import unittest
from unittest import mock

import torch

from sglang.srt.arg_groups import platform_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.managers.overlap_utils import FutureMap, resolve_forward_inputs
from sglang.srt.managers.utils import PinnedSmallD2HRing
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils.device import async_d2h, async_h2d, async_h2d_stack
from sglang.test.ci.ci_register import register_mps_ci
from sglang.test.test_utils import CustomTestCase

register_mps_ci(est_time=5, suite="extra-unit-test-mps")


class TestMpsOverlapScheduleConfig(CustomTestCase):
    def test_handle_mps_backends_enables_standard_overlap_and_gates_mlx_compiled(self):
        from sglang.srt import server_args

        with (
            mock.patch.object(server_args, "use_mlx", return_value=False),
            mock.patch.object(platform_hook, "use_mlx", return_value=False),
            override_platform(is_mps=True),
            mock.patch.object(server_args, "validate_mps_runtime"),
        ):
            sa = ServerArgs(model_path="dummy", device="mps")
            sa.resolve_once()
            self.assertFalse(resolution_result(sa, "disable_overlap_schedule"))

            sa_disabled = ServerArgs(
                model_path="dummy", device="mps", disable_overlap_schedule=True
            )
            sa_disabled.resolve_once()
            self.assertTrue(resolution_result(sa_disabled, "disable_overlap_schedule"))

        # mlx-compiled stays on the normal loop until its lookahead path integrates.
        sa_compiled = ServerArgs(model_path="dummy", device="mps")
        view = types.SimpleNamespace(
            device="mps",
            mps_execution_backend="mlx-compiled",
            disable_overlap_schedule=False,
        )
        with (
            mock.patch.object(platform_hook, "resolving_view", return_value=view),
            mock.patch.object(platform_hook, "use_mlx", return_value=False),
        ):
            platform_hook.handle_mps_backends(sa_compiled)
        self.assertTrue(resolution_result(sa_compiled, "disable_overlap_schedule"))


class TestTorchNativeCpuMirrors(CustomTestCase):
    def test_decode_uses_cpu_mirrors_and_matches_tensor_fallback(self):
        num_layers_slots = 16
        num_heads = 2
        head_dim = 4
        k_cache = torch.randn(num_layers_slots, num_heads, head_dim)
        v_cache = torch.randn(num_layers_slots, num_heads, head_dim)
        req_to_token = torch.arange(num_layers_slots, dtype=torch.int32).view(2, 8)

        kv_layer = types.SimpleNamespace(key=lambda: k_cache, value=lambda: v_cache)
        layer_router = types.SimpleNamespace(
            routes_to=lambda _kind: False, read=lambda _lid: kv_layer
        )
        model_runner = types.SimpleNamespace(
            device=torch.device("cpu"),
            req_to_token_pool=types.SimpleNamespace(req_to_token=req_to_token),
            token_to_kv_pool=types.SimpleNamespace(layer_router=layer_router),
            runner_ids=None,
        )
        backend = TorchNativeAttnBackend(model_runner)

        q = torch.randn(2, num_heads * head_dim)
        layer = types.SimpleNamespace(
            layer_id=0,
            qk_head_dim=head_dim,
            v_head_dim=head_dim,
            tp_q_head_num=num_heads,
            tp_k_head_num=num_heads,
            scaling=head_dim**-0.5,
            is_cross_attention=False,
            sliding_window_size=None,
        )
        seq_lens = torch.tensor([3, 5], dtype=torch.int64)
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)

        fb_fallback = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens=seq_lens,
            seq_lens_cpu=None,
            req_pool_indices=req_pool_indices,
            req_pool_indices_cpu=None,
            encoder_lens=None,
            out_cache_loc=None,
        )
        backend.init_forward_metadata(fb_fallback)
        out_fallback = backend.forward_decode(
            q, None, None, layer, fb_fallback, save_kv_cache=False
        )

        # With CPU mirrors present, GPU seq_lens/req_pool_indices are never indexed.
        class _Unindexable:
            shape = (2,)

            def __getitem__(self, _idx):
                raise AssertionError("device tensor must not be indexed")

        fb_cpu = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens=_Unindexable(),
            seq_lens_cpu=seq_lens,
            req_pool_indices=_Unindexable(),
            req_pool_indices_cpu=req_pool_indices,
            encoder_lens=None,
            out_cache_loc=None,
        )
        backend.init_forward_metadata(fb_cpu)
        out_cpu = backend.forward_decode(
            q, None, None, layer, fb_cpu, save_kv_cache=False
        )
        torch.testing.assert_close(out_cpu, out_fallback)


@unittest.skipUnless(
    hasattr(torch, "mps") and torch.mps.is_available(), "requires Apple MPS"
)
class TestMpsOverlapRuntime(CustomTestCase):
    def test_async_d2h_and_pinned_ring_multi_step_parity(self):
        device = torch.device("mps")
        src = torch.empty(4, dtype=torch.int64, device=device)
        ring = PinnedSmallD2HRing()
        events = [torch.mps.Event() for _ in range(4)]
        in_flight = []

        try:
            for step in range(8):
                src.fill_(step + 10)
                slot = ring.next_slot()
                host_ring = ring.copy(slot, "next_token_ids", src, stream=None)
                host_direct = async_d2h(src)
                ev = events[step & 3]
                ev.record()
                in_flight.append((step, ev, host_ring, host_direct))
                if len(in_flight) >= 2:
                    prev_step, prev_ev, prev_ring, prev_direct = in_flight.pop(0)
                    prev_ev.synchronize()
                    expected = [prev_step + 10] * 4
                    self.assertEqual(prev_ring.tolist(), expected)
                    self.assertEqual(prev_direct.tolist(), expected)

            for prev_step, prev_ev, prev_ring, prev_direct in in_flight:
                prev_ev.synchronize()
                expected = [prev_step + 10] * 4
                self.assertEqual(prev_ring.tolist(), expected)
                self.assertEqual(prev_direct.tolist(), expected)
        finally:
            del events

    def test_resolve_forward_inputs_mixed_batch_on_mps(self):
        device = torch.device("mps")
        pool = types.SimpleNamespace(
            req_to_token=torch.zeros((8, 16), dtype=torch.int32, device=device)
        )
        with get_context().override_server_args(
            device="mps", disable_overlap_schedule=False
        ):
            future_map = FutureMap(
                device=device,
                spec_algo=SpeculativeAlgorithm.NONE,
                req_to_token_pool=pool,
            )
            future_map.stash_bonus_tokens(
                torch.tensor([1, 3], dtype=torch.int64, device=device),
                torch.tensor([42, 99], dtype=torch.int64, device=device),
            )
            batch = types.SimpleNamespace(
                device=device,
                prefill_input_ids_cpu=torch.tensor([7, 8], dtype=torch.int64),
                mix_running_indices=torch.tensor(
                    [1, 3], dtype=torch.int64, device=device
                ),
                input_ids=None,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
            resolve_forward_inputs(batch, future_map)
            torch.mps.synchronize()
            self.assertEqual(batch.input_ids.cpu().tolist(), [7, 8, 42, 99])

    def test_async_h2d_helpers_roundtrip_on_mps(self):
        device = torch.device("mps")
        t = async_h2d([3, 1, 4, 1, 5], dtype=torch.int64, device=device)
        stacked = async_h2d_stack(
            [
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([3, 4], dtype=torch.int32),
            ],
            device=device,
        )
        torch.mps.synchronize()
        self.assertEqual(t.device.type, "mps")
        self.assertEqual(t.cpu().tolist(), [3, 1, 4, 1, 5])
        self.assertEqual(stacked.device.type, "mps")
        self.assertEqual(stacked.cpu().tolist(), [[1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main()
