"""CPU unit tests for attention-TP2 symmetric-memory push comm."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed._symmetric_memory as symm_mem

from sglang.srt.layers import attn_tp_push_comm
from sglang.srt.runtime_context import get_resources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_fake_comm(rank: int = 0, max_rows: int = 8, hidden: int = 16):
    comm = object.__new__(attn_tp_push_comm._AttnTpPushComm)
    comm.rank = rank
    comm.peer = 1 - rank
    comm.max_rows = max_rows
    comm.hidden = hidden
    comm.device = torch.device("cpu")
    comm.num_ctas = 64
    comm._fused_available = True
    comm._late_reader_cycles = 0
    comm.slots = {}
    comm._fused_slots = {}
    return comm


class TestAttnTpPushComm(CustomTestCase):
    def tearDown(self):
        get_resources().attn_tp_push_comm = None
        super().tearDown()

    def test_takes_checks_shape_dtype_device_and_stride(self):
        comm = _make_fake_comm(max_rows=8, hidden=16)
        full = torch.zeros(4, 16, dtype=torch.bfloat16)
        shard = torch.zeros(2, 16, dtype=torch.bfloat16)
        self.assertTrue(comm.takes(full, shard))
        # Boundary: max_rows accepted, max_rows + 2 and 0 rejected.
        self.assertTrue(
            comm.takes(
                torch.zeros(8, 16, dtype=torch.bfloat16),
                torch.zeros(4, 16, dtype=torch.bfloat16),
            )
        )
        self.assertFalse(
            comm.takes(
                torch.zeros(10, 16, dtype=torch.bfloat16),
                torch.zeros(5, 16, dtype=torch.bfloat16),
            )
        )
        self.assertFalse(
            comm.takes(
                torch.zeros(0, 16, dtype=torch.bfloat16),
                torch.zeros(0, 16, dtype=torch.bfloat16),
            )
        )
        # Wrong shard dim / hidden width / odd rows / dtype / non-unit last stride.
        self.assertFalse(comm.takes(full, torch.zeros(2, 16, 1, dtype=torch.bfloat16)))
        self.assertFalse(comm.takes(full, torch.zeros(2, 8, dtype=torch.bfloat16)))
        self.assertFalse(
            comm.takes(
                torch.zeros(3, 16, dtype=torch.bfloat16),
                torch.zeros(2, 16, dtype=torch.bfloat16),
            )
        )
        self.assertFalse(comm.takes(full.float(), shard))
        self.assertFalse(comm.takes(full, shard.float()))
        strided = torch.zeros(2, 32, dtype=torch.bfloat16)[:, ::2]
        self.assertFalse(comm.takes(full, strided))

    def test_fused_and_fallback_dispatch(self):
        comm = _make_fake_comm(rank=1, max_rows=8, hidden=16)
        sentinel = (object(), object(), object(), object(), object(), object())
        comm._fused_slots = {"gather": sentinel, "scatter": sentinel}
        full = torch.zeros(4, 16, dtype=torch.bfloat16)
        shard = torch.zeros(2, 16, dtype=torch.bfloat16)
        with (
            patch.object(attn_tp_push_comm, "attn_tp_push_all_gather") as mock_ag,
            patch.object(attn_tp_push_comm, "attn_tp_push_reduce_scatter") as mock_rs,
        ):
            comm.all_gather_into_tensor(full, shard)
            comm.reduce_scatter_tensor(shard, full)
        mock_ag.assert_called_once_with(
            full,
            shard,
            *sentinel[:5],
            rank=1,
            num_ctas=64,
            late_reader_cycles=0,
        )
        mock_rs.assert_called_once_with(
            shard,
            full,
            *sentinel[:5],
            rank=1,
            num_ctas=64,
            late_reader_cycles=0,
        )

        # When JIT is unavailable, falls back to the PyTorch _exchange path.
        comm._fused_available = False
        barriers = []
        fake_handle = SimpleNamespace(barrier=lambda channel: barriers.append(channel))
        received = torch.ones(2, 16, dtype=torch.bfloat16)
        with (
            patch.object(comm, "_exchange", return_value=(received, fake_handle)) as ex,
            patch.object(attn_tp_push_comm, "attn_tp_push_all_gather") as mock_ag2,
        ):
            comm.all_gather_into_tensor(full, shard)
        mock_ag2.assert_not_called()
        ex.assert_called_once_with("gather", shard)
        self.assertEqual(barriers, [1])

    def test_init_local_gen_failure_falls_back_uniformly(self):
        class _FakeHandle:
            def __init__(self, buf):
                self._buf = buf

            def get_buffer(self, _peer, _shape, _dtype):
                return self._buf

            def barrier(self, channel=0):
                pass

        fake_group = SimpleNamespace(
            rank_in_group=1,
            device_group=SimpleNamespace(group_name="fake_tp2"),
            cpu_group=object(),
        )
        fake_props = SimpleNamespace(major=9, multi_processor_count=132)
        all_reduce_inputs = []

        def _fake_all_reduce(tensor, op=None, group=None):
            all_reduce_inputs.append(tensor.tolist())
            self.assertIs(group, fake_group.cpu_group)
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            # Peer supports fusion but has fewer CTAs.
            if tensor.numel() == 2:
                tensor[1] = 32

        with (
            patch.object(symm_mem, "empty", torch.empty),
            patch.object(symm_mem, "rendezvous", lambda buf, _: _FakeHandle(buf)),
            patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
            patch.object(attn_tp_push_comm, "warmup_attn_tp_push_kernel"),
            patch.object(
                torch, "zeros", side_effect=RuntimeError("simulated local_gen OOM")
            ),
            patch.object(torch.distributed, "all_reduce", side_effect=_fake_all_reduce),
        ):
            comm = attn_tp_push_comm._AttnTpPushComm(
                group=fake_group, max_rows=8, hidden=16, device=torch.device("cpu")
            )

        self.assertEqual(all_reduce_inputs, [[0, 64], [1]])
        self.assertEqual(comm.num_ctas, 32)
        self.assertFalse(comm._fused_available)
        self.assertEqual(comm._fused_slots, {})
        self.assertEqual(set(comm.slots.keys()), {"gather", "scatter"})
        self.assertEqual(comm.slots["gather"][0].shape, (4, 16))

    def test_workspace_failure_skips_rendezvous_on_both_ranks(self):
        group = SimpleNamespace(rank_in_group=0)
        props = SimpleNamespace(major=9, multi_processor_count=132)
        for local_failure in (True, False):
            # Fail the final allocation, or simulate only the peer failing it.
            allocations = [torch.empty(1) for _ in range(4)]
            if local_failure:
                allocations[-1] = torch.OutOfMemoryError("scatter flags")
            with (
                self.subTest(local_failure=local_failure),
                patch.object(symm_mem, "empty", side_effect=allocations) as allocate,
                patch.object(symm_mem, "rendezvous") as rendezvous,
                patch.object(torch.cuda, "get_device_properties", return_value=props),
                patch.object(attn_tp_push_comm, "warmup_attn_tp_push_kernel"),
                patch.object(
                    attn_tp_push_comm, "_tp_min", side_effect=[[1, 64], [0]]
                ) as vote,
                self.assertRaises(attn_tp_push_comm._PushCommUnavailable),
            ):
                attn_tp_push_comm._AttnTpPushComm(
                    group=group, max_rows=8, hidden=16, device=torch.device("cpu")
                )
            self.assertEqual(allocate.call_count, 4)
            vote.assert_called_with(group, int(not local_failure))
            rendezvous.assert_not_called()

    def test_initialize_clears_stale_comm_and_falls_back_on_error(self):
        get_resources().attn_tp_push_comm = object()
        fake_parallel = SimpleNamespace(
            attn_tp_group=SimpleNamespace(world_size=2, cpu_group=object()),
            attn_tp_size=2,
            tp_size=8,
        )
        with patch.object(
            attn_tp_push_comm, "get_parallel", return_value=fake_parallel
        ):
            attn_tp_push_comm.initialize_attn_tp_push_comm(
                hidden_size=16, uses_megamoe=False
            )
        self.assertIsNone(get_resources().attn_tp_push_comm)

        with (
            patch.object(attn_tp_push_comm, "get_parallel", return_value=fake_parallel),
            patch.object(attn_tp_push_comm, "is_cuda", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch(
                "sglang.srt.distributed.device_communicators.custom_all_reduce_utils.in_one_nvlink_domain",
            ) as probe,
            patch.object(attn_tp_push_comm, "_tp_min", return_value=[0]) as vote,
            patch.object(attn_tp_push_comm, "_AttnTpPushComm") as init,
        ):
            # A negative probe on either rank must keep both out of rendezvous.
            for local_ok in (True, False):
                probe.return_value = local_ok
                attn_tp_push_comm.initialize_attn_tp_push_comm(
                    hidden_size=16, uses_megamoe=True
                )
                self.assertIsNone(get_resources().attn_tp_push_comm)
                vote.assert_called_once_with(fake_parallel.attn_tp_group, int(local_ok))
                vote.reset_mock()
                init.assert_not_called()

            probe.return_value = True
            vote.return_value = [1]
            init.side_effect = attn_tp_push_comm._PushCommUnavailable(
                "allocation failed"
            )
            attn_tp_push_comm.initialize_attn_tp_push_comm(
                hidden_size=16, uses_megamoe=True
            )
            self.assertIsNone(get_resources().attn_tp_push_comm)

            # An error after the vote must not switch just one rank to NCCL.
            init.side_effect = RuntimeError("rendezvous failed")
            with self.assertRaisesRegex(RuntimeError, "rendezvous failed"):
                attn_tp_push_comm.initialize_attn_tp_push_comm(
                    hidden_size=16, uses_megamoe=True
                )
        self.assertIsNone(get_resources().attn_tp_push_comm)


if __name__ == "__main__":
    unittest.main()
