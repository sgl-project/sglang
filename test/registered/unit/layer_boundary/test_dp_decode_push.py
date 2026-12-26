"""DP-aware CARv2 boundary routing; the device test checks the TP8 and TP16 reductions."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    AllReduceConfig,
    Heuristic,
)
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers import dp_attention
from sglang.srt.layers.layer_boundary import ops, prepare
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDpDecodePush(CustomTestCase):
    def test_32_row_slot_checks_one_slot_in_both_directions(self):
        batch = SimpleNamespace(
            batch_size=32, global_dp_buffer_len=128, dp_decode_slot_start=32
        )
        hidden = torch.empty((128, 7168), dtype=torch.bfloat16)
        dp = SimpleNamespace(buffer_hidden_size=7168, buffer_dtype=torch.bfloat16)
        sizes = []

        def eligible(n):
            sizes.append(n)
            return n <= 768 * 1024

        ca = SimpleNamespace(rank=2, fits_push_slot=eligible)
        parallel = SimpleNamespace(
            tp_size=8,
            tp_rank=2,
            attn_tp_rank=0,
            attn_dp_size=4,
            attn_tp_size=2,
            tp_group=SimpleNamespace(ca_comm=ca),
        )
        with (
            dp_attention.envs.SGLANG_DP_DECODE_CARV2_PUSH.override(True),
            patch.object(dp_attention, "get_parallel", return_value=parallel),
            patch.object(
                dp_attention, "get_flags", return_value=SimpleNamespace(dp=dp)
            ),
            patch.object(dp_attention, "CustomAllReduceV2", SimpleNamespace),
            patch("sglang.srt.utils.is_gfx1250_supported", return_value=True),
        ):
            comm = dp_attention._dp_decode_push_comm
            self.assertIs(comm(batch, hidden[:32], True), ca)
            self.assertIs(comm(batch, hidden, False), ca)
            self.assertEqual(sizes, [448 * 1024] * 2)

    def test_tp16_slots_and_norm_scratch(self):
        dp = SimpleNamespace(buffer_hidden_size=7168, buffer_dtype=torch.bfloat16)
        ca = SimpleNamespace(
            rank=5,
            fits_push_slot=lambda n: True,
            _rmsnorm_partials=torch.empty(4096),
        )
        parallel = SimpleNamespace(
            tp_size=16,
            tp_rank=5,
            attn_tp_rank=1,
            attn_dp_size=8,
            attn_tp_size=2,
            tp_group=SimpleNamespace(ca_comm=ca),
        )
        with (
            dp_attention.envs.SGLANG_DP_DECODE_CARV2_PUSH.override(True),
            dp_attention.envs.SGLANG_DP_DECODE_CARV2_NORM.override("both"),
            patch.object(dp_attention, "get_parallel", return_value=parallel),
            patch.object(
                dp_attention, "get_flags", return_value=SimpleNamespace(dp=dp)
            ),
            patch.object(dp_attention, "CustomAllReduceV2", SimpleNamespace),
            patch("sglang.srt.utils.is_gfx1250_supported", return_value=True),
            patch(
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                side_effect=RuntimeError("scratch fits"),
            ),
            patch("sglang.srt.layers.layernorm.RMSNorm", SimpleNamespace),
        ):
            rmsnorm = SimpleNamespace(_forward_method=None, forward_aiter=None)
            for rows in (10, 32):
                batch = SimpleNamespace(
                    batch_size=rows,
                    global_dp_buffer_len=8 * rows,
                    dp_decode_slot_start=2 * rows,
                )
                full = torch.empty((8 * rows, 7168), dtype=torch.bfloat16)
                comm = dp_attention._dp_decode_push_comm
                self.assertIs(comm(batch, full[:rows], True), ca)
                self.assertIs(comm(batch, full, False), ca)
                norm = partial(
                    dp_attention.try_dp_decode_push_norm, batch, residual=full[:rows]
                )
                # 256 rows x 28 segments exceed the scratch; every other case fits.
                if rows == 32:
                    self.assertIsNone(norm(full[:rows], norm=rmsnorm, dispatch=True))
                else:
                    with self.assertRaisesRegex(RuntimeError, "scratch fits"):
                        norm(full[:rows], norm=rmsnorm, dispatch=True)
                with self.assertRaisesRegex(RuntimeError, "scratch fits"):
                    norm(full, norm=rmsnorm, dispatch=False)
                parallel.attn_dp_size = 4
                self.assertIsNone(comm(batch, full[:rows], True))
                parallel.attn_dp_size = 8

    def test_slot_limit_ignores_dense_one_shot_cutoff(self):
        slot = 32 * 7168 * 2
        cutoff = Heuristic(384 * 1024, 0, 0, two_shot_push_threshold=32 << 20)
        ca = SimpleNamespace(
            disabled=False,
            forced_algo=None,
            _max_push_size=2 << 20,
            _can_use_graph=lambda: False,
            config=AllReduceConfig(
                graph=cutoff,
                eager=cutoff,
                num_push_blocks=64,
                num_pull_blocks=32,
                num_mc_blocks=None,
            ),
        )
        fits = partial(CustomAllReduceV2.fits_push_slot, ca)
        self.assertFalse(CustomAllReduceV2.uses_one_shot_push(ca, slot))
        self.assertTrue(fits(slot))
        self.assertFalse(fits(slot + 8))
        ca._max_push_size = slot - 16
        self.assertFalse(fits(slot))
        ca._max_push_size = slot
        ca.forced_algo = AllReduceAlgo.TWO_SHOT_PUSH
        self.assertFalse(fits(slot))
        ca.forced_algo = AllReduceAlgo.ONE_SHOT_PUSH
        self.assertTrue(fits(slot))
        ca.disabled = True
        self.assertFalse(fits(slot))

    def test_fused_combine_only_for_plain_tp_read(self):
        group = object()
        batch = SimpleNamespace(dp_decode_slot_start=0)
        x = torch.ones(8, 4)
        residual = torch.ones_like(x[:2])
        owed = prepare.UnreducedOutput(
            x, group=group, reduce_to_dp_local=lambda t: t[:2]
        )
        step = partial(
            prepare._update_read,
            pre_move=None,
            enters_stack=False,
            read=prepare.NORM_QUANT_READOUT,
        )
        run = partial(
            prepare._run_entry,
            owed,
            residual,
            batch,
            None,
            step=step,
            read=prepare.NORM_QUANT_READOUT,
            is_plain_add=True,
            carried_fusions=(),
        )
        result = (residual, residual)
        with (
            patch.object(
                prepare, "get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch.object(
                prepare, "try_dp_decode_push_norm", return_value=result
            ) as fuse,
            patch.object(
                prepare, "complete_owed", side_effect=RuntimeError("fallback")
            ),
        ):
            self.assertIs(run(), result)
            for kwargs in (
                {"quant_format": "fp8"},
                {"post_residual_addition": residual},
                {"is_plain_add": False, "update": SimpleNamespace(is_plain_add=False)},
                {"step": partial(prepare._update_read, pre_move=object())},
            ):
                with self.assertRaisesRegex(RuntimeError, "fallback"):
                    run(**kwargs)
            fuse.assert_called_once_with(batch, x, residual, None, dispatch=False)

    def test_dispatch_keeps_local_pre_norm_sum(self):
        batch = SimpleNamespace(batch_size=2, dp_decode_slot_start=4)
        full = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
        hidden = torch.zeros_like(full[:2])
        residual = torch.ones_like(hidden)
        with (
            patch.object(prepare, "try_dp_decode_push", return_value=full) as push,
            patch.object(prepare, "dp_gather_sum") as gather,
            patch.object(prepare, "dp_scatter") as scatter,
        ):
            normed, back = prepare._dp_gather_sum_read(
                hidden, residual, batch, lambda x: x * 2, gathers_residual=False
            )
        push.assert_called_once_with(batch, hidden, residual)
        gather.assert_not_called()
        scatter.assert_not_called()
        torch.testing.assert_close(normed, full * 2)
        torch.testing.assert_close(back, full[4:6])

    def test_dispatch_skips_the_push_for_a_sliced_residual(self):
        batch = SimpleNamespace(batch_size=2, dp_decode_slot_start=4)
        full = torch.ones(8, 4)
        hidden, residual = full[:2].clone(), full[:2].clone()
        parallel = SimpleNamespace(attn_tp_rank=0)
        with (
            patch.object(prepare, "get_parallel", return_value=parallel),
            patch.object(prepare, "attn_tp_gather", return_value=residual) as sliced,
            patch.object(prepare, "try_dp_decode_push") as push,
            patch.object(prepare, "try_dp_decode_push_norm") as fuse,
            patch.object(prepare, "dp_gather_sum", return_value=full) as gather,
            patch.object(prepare, "dp_scatter") as scatter,
        ):
            prepare._dp_gather_sum_read(
                hidden, residual[:1], batch, lambda x: x, gathers_residual=True
            )
        push.assert_not_called()
        fuse.assert_not_called()
        for step in (sliced, gather, scatter):
            step.assert_called_once()

    def test_deferred_combine_keeps_other_groups_on_original_path(self):
        group = SimpleNamespace()
        batch = SimpleNamespace(dp_decode_slot_start=0)
        full = torch.ones((8, 4))
        local = full[:2]
        other = SimpleNamespace(all_reduce=lambda x: x)
        with (
            patch.object(
                ops, "get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch.object(ops, "try_dp_decode_push", return_value=local) as push,
            patch.object(ops, "to_dp_local", return_value=local) as fallback,
        ):
            self.assertIs(ops.all_reduce_to_dp_local(group, batch, full), local)
            fallback.assert_not_called()
            self.assertIs(ops.all_reduce_to_dp_local(other, batch, full), local)
            push.assert_called_once_with(batch, full)
            fallback.assert_called_once()

    def test_push_requires_fixed_slots_and_push_capacity(self):
        batch = SimpleNamespace(batch_size=2, global_dp_buffer_len=8)
        hidden = torch.ones((2, 7168), dtype=torch.bfloat16)
        dp = SimpleNamespace(buffer_hidden_size=7168, buffer_dtype=torch.bfloat16)
        ca = SimpleNamespace(rank=2, fits_push_slot=lambda n: False)
        parallel = SimpleNamespace(
            tp_size=8,
            tp_rank=2,
            attn_tp_rank=0,
            attn_dp_size=4,
            attn_tp_size=2,
            tp_group=SimpleNamespace(ca_comm=ca),
        )
        with (
            dp_attention.envs.SGLANG_DP_DECODE_CARV2_PUSH.override(True),
            patch.object(dp_attention, "get_parallel", return_value=parallel),
            patch.object(
                dp_attention, "get_flags", return_value=SimpleNamespace(dp=dp)
            ),
            patch.object(dp_attention, "CustomAllReduceV2", SimpleNamespace),
        ):
            push = dp_attention.try_dp_decode_push
            self.assertIsNone(push(batch, hidden, hidden))
            batch.dp_decode_slot_start = 2
            self.assertIsNone(push(batch, hidden, hidden))
            ca.fits_push_slot = lambda n: True
            self.assertIsNone(push(batch, hidden, hidden.float()))
            self.assertIsNone(push(batch, hidden))
            batch.dp_decode_slot_start = 0
            self.assertIsNone(push(batch, hidden, hidden))


if __name__ == "__main__":
    unittest.main()
