"""K3 symmetric buffers without a multicast mapping, and LayerNorm SP's
reservation of its buffers before the KV cache is sized."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MAX_ROWS = 16
WORLD_SIZE = 4


class _FakeSymmetricMemory:
    """``empty_strided_p2p`` / ``rendezvous`` on CPU; ``multicast_ptr`` is 0 when
    the driver refused this rank's multicast binding."""

    def __init__(self, multicast_ptr: int):
        self.multicast_ptr = multicast_ptr
        self.rendezvous_calls = 0

    def empty_strided_p2p(self, size, stride, dtype, device, group_name):
        return torch.zeros(size, dtype=dtype)

    def rendezvous(self, region):
        self.rendezvous_calls += 1
        return SimpleNamespace(multicast_ptr=self.multicast_ptr)


class TestK3SymmBufferWithoutMulticast(CustomTestCase):
    def _run(self, *, local_multicast_ptr: int, peers_mapped: bool, body):
        fake = _FakeSymmetricMemory(local_multicast_ptr)
        buffers = {}

        def get_buffer(name, factory):
            if name not in buffers:
                buffers[name] = factory()
            return buffers[name]

        def all_gather_object(votes, mine, group):
            votes[:] = [mine] + [peers_mapped] * (len(votes) - 1)

        tp_group = SimpleNamespace(cpu_group=SimpleNamespace(group_name="tp"))
        with (
            patch("torch._C._distributed_c10d._SymmetricMemory", fake),
            patch(
                "torch.distributed.distributed_c10d._resolve_process_group",
                lambda name: name,
            ),
            patch("torch.distributed.get_world_size", lambda group: WORLD_SIZE),
            patch("torch.distributed.all_gather_object", all_gather_object),
            patch("torch.cuda.current_device", lambda: 0),
            patch.object(k3_ar_fusion, "_max_buffer_rows", lambda: MAX_ROWS),
            patch.object(k3_ar_fusion.ctx, "get_buffer", get_buffer),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                lambda: SimpleNamespace(tp_group=tp_group),
            ),
            patch.object(k3_ar_fusion, "_BUFS", []),
        ):
            body()
        return fake

    def test_refused_binding_falls_back_instead_of_crashing(self):
        """A rendezvous without a multicast address (e.g. cuMulticastBindMem
        out of memory) must leave try_symm_buffer's callers on their NCCL path,
        not kill the scheduler, and must not be retried on every call."""

        def body():
            for rows in (1, MAX_ROWS):
                self.assertIsNone(
                    k3_ar_fusion.try_symm_buffer("sp_gather_8", rows, 8, torch.bfloat16)
                )
            with self.assertRaisesRegex(RuntimeError, "sp_gather_8"):
                k3_ar_fusion.symm_buffer("sp_gather_8", 1, 8, torch.bfloat16)

        fake = self._run(local_multicast_ptr=0, peers_mapped=True, body=body)
        self.assertEqual(fake.rendezvous_calls, 1)

    def test_every_rank_falls_back_when_one_peer_has_no_mapping(self):
        """The ranks must agree: a rank whose own mapping succeeded still takes
        the NCCL path when a peer's did not, or the collective would hang."""

        def body():
            self.assertIsNone(
                k3_ar_fusion.try_symm_buffer("sp_gather_8", 4, 8, torch.bfloat16)
            )

        self._run(local_multicast_ptr=0x1000, peers_mapped=False, body=body)

    def test_mapped_buffer_is_returned_with_its_multicast_alias(self):
        def body():
            out = k3_ar_fusion.try_symm_buffer("sp_gather_8", 4, 8, torch.bfloat16)
            self.assertEqual(tuple(out.shape), (4, 8))
            self.assertEqual(k3_ar_fusion.get_mc_ptr(out), 0x1000)
            # A name is fixed to the width and dtype it was created with.
            self.assertIsNone(
                k3_ar_fusion.try_symm_buffer("sp_gather_8", 4, 16, torch.bfloat16)
            )

        self._run(local_multicast_ptr=0x1000, peers_mapped=True, body=body)


class TestReserveLayerNormSpBuffers(CustomTestCase):
    def test_reserves_the_buffers_the_sp_pass_reads(self):
        """reserve_sp_buffers must create exactly the names sp_all_gather and
        sp_partial_rows look up, or the SP pass still creates them after the KV
        cache took the memory."""
        requested = []

        def try_symm_buffer(name, rows, width, dtype):
            requested.append((name, width))
            return None

        parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=WORLD_SIZE))
        partial_widths = {
            k3_sp_collective.SP_MOE_LATENT: 6,
            k3_sp_collective.SP_MOE_SHARED: 8,
        }
        with (
            patch.object(k3_sp_collective, "_sp_multicast", lambda: True),
            patch.object(k3_ar_fusion, "try_symm_buffer", try_symm_buffer),
            patch.object(k3_sp_collective, "get_parallel", lambda: parallel),
            patch.object(
                k3_sp_collective.layernorm_sp,
                "all_gather_token_rows",
                lambda rows, total_rows: rows,
            ),
        ):
            k3_sp_collective.reserve_sp_buffers(
                gather_width=8, partial_widths=partial_widths
            )
            reserved, requested[:] = set(requested), []

            like = torch.zeros(5, 8, dtype=torch.bfloat16)
            k3_sp_collective.sp_all_gather(like[:2], total_rows=5)
            for name, width in partial_widths.items():
                k3_sp_collective.sp_partial_rows(name, like, width)
        self.assertEqual(set(requested), reserved)
        self.assertEqual(len(reserved), 3)


class TestKimiK3ReservationOrder(CustomTestCase):
    def test_fusion_buffers_bind_before_sp_buffers(self):
        """The TP workspace and the all-reduce fusion buffers have no NCCL
        fallback, so they must bind before the SP buffers, which can fall back,
        take multicast resources."""
        from sglang.srt.models.kimi_k3 import KimiK3LinearForCausalLM, KimiK3MoE

        partial_widths = {
            k3_sp_collective.SP_MOE_LATENT: 4,
            k3_sp_collective.SP_MOE_SHARED: 8,
        }
        layer = SimpleNamespace(
            self_attn=SimpleNamespace(
                all_reduce_fusion=True,
                o_proj=SimpleNamespace(weight=torch.empty(8, 2)),
            ),
            mlp=KimiK3MoE.__new__(KimiK3MoE),
        )
        model = SimpleNamespace(
            config=SimpleNamespace(hidden_size=8),
            model=SimpleNamespace(layers=[layer]),
        )
        calls = []
        with (
            patch.object(KimiK3MoE, "ar_fusion_buffer_width", lambda self, h: 12),
            patch.object(
                KimiK3MoE, "sp_partial_widths", lambda self, h: partial_widths
            ),
            patch.object(k3_ar_fusion, "enabled", lambda: True),
            patch.object(
                k3_ar_fusion,
                "finalize_workspace",
                lambda: calls.append(("workspace",)),
            ),
            patch.object(
                k3_ar_fusion,
                "symm_buffer",
                lambda name, rows, width, dtype: calls.append((name, width)),
            ),
            patch.object(
                k3_sp_collective,
                "reserve_sp_buffers",
                lambda **kwargs: calls.append(("sp", kwargs)),
            ),
        ):
            KimiK3LinearForCausalLM._reserve_layernorm_sp_buffers(model)
        self.assertEqual(
            calls,
            [
                ("workspace",),
                (k3_ar_fusion.ATTN_O_PROJ, 8),
                (k3_ar_fusion.MOE_LATENT_SHARED, 12),
                ("sp", {"gather_width": 8, "partial_widths": partial_widths}),
            ],
        )


if __name__ == "__main__":
    unittest.main()
