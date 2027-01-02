"""Receive bounds and supported layouts for the Muse Spark attention-DP path."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import rocm_muse_spark, runtime_context
from sglang.srt.layers import dp_attention
from sglang.srt.layers.moe import utils as moe_utils
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.rocm_muse_spark import dp_ep

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


class TestMuseDP(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.parallel = SimpleNamespace(
            attn_dp_size=2,
            attn_dp_rank=1,
            attn_tp_size=1,
            attn_cp_size=1,
            tp_size=2,
            moe_ep_size=2,
            pp_size=1,
            enable_dp_lm_head=True,
            tp_group=None,
        )
        self.enterContext(
            patch.object(dp_ep, "get_parallel", return_value=self.parallel)
        )

    def test_rows(self):
        # A meta tensor forbids a sync even if a future change tries to read the live count.
        total = torch.empty(1, device="meta", dtype=torch.int32)
        with (
            patch.object(
                runtime_context,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="DFLASH"),
            ),
            patch.object(dp_attention, "get_is_extend_in_batch", return_value=False),
            patch.object(dp_attention, "get_dp_global_num_tokens") as counts,
        ):
            self.assertTrue(dp_ep.counts_are_rows())
            self.assertTrue(dp_ep.verify_step())
            for rows, expected in [
                ([0, 0], 8),
                ([17, 0], 24),
                ([7, 9], 16),
                ([16, 17], 32),
            ]:
                with self.subTest(rows=rows):
                    counts.return_value = rows
                    self.assertEqual(dp_ep.receive_rows(rows[1], 32, total), expected)

    def test_stale_or_missing_counts_keep_full_receive_view(self):
        with (
            patch.object(
                runtime_context,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch.object(dp_attention, "get_is_extend_in_batch", return_value=True),
            patch.object(dp_attention, "get_dp_global_num_tokens") as counts,
        ):
            self.assertTrue(dp_ep.counts_are_rows())
            self.assertFalse(dp_ep.verify_step())
            for rows in (None, [4], [4, 3], [4, 5], [-1, 4], [None, 4]):
                with self.subTest(rows=rows):
                    counts.return_value = rows
                    self.assertEqual(dp_ep.receive_rows(4, 64, torch.tensor([12])), 64)

            # The local count matches, but the peer sent more rows than
            # advertised. Truncating at eight would silently corrupt output.
            counts.return_value = [4, 4]
            with self.assertRaisesRegex(RuntimeError, "receive view"):
                dp_ep.receive_rows(4, 64, torch.tensor([12]))

    def test_mixed_extend_verify(self):
        # The peer's two requests can each contribute eight verify rows.
        with (
            patch.object(
                runtime_context,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="DFLASH"),
            ),
            patch.object(dp_attention, "get_is_extend_in_batch", return_value=True),
            patch.object(dp_attention, "get_dp_global_num_tokens", return_value=[2, 3]),
        ):
            self.assertFalse(dp_ep.counts_are_rows())
            self.assertFalse(dp_ep.verify_step())
            self.assertEqual(dp_ep.receive_rows(3, 64, torch.tensor([19])), 24)
            with patch.object(dp_ep, "_capturing", return_value=True):
                total = torch.empty(1, device="meta", dtype=torch.int32)
                self.assertEqual(dp_ep.receive_rows(3, 64, total), 64)

    def test_padding_is_not_dispatched(self):
        ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
        with forward_context(
            ForwardContext(
                attn_backend=None, moe_num_token_non_padded=lambda: torch.tensor(1)
            )
        ):
            dp_ep.drop_padding_rows(ids)
        self.assertEqual(ids.tolist(), [[1, 2], [-1, -1], [-1, -1]])

    def test_received_padding_drops_stale_experts(self):
        from sglang.srt.layers.moe.token_dispatcher import moriep

        # The fixed-size buffer still names local experts beyond the two live rows.
        with (
            patch.object(moriep, "MoriEPDispatcher") as dispatcher,
            patch.object(
                moe_utils, "get_deepep_mode", return_value=moe_utils.DeepEPMode.NORMAL
            ),
            patch.object(
                runtime_context,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch.object(dp_attention, "get_dp_global_num_tokens", return_value=[2, 0]),
        ):
            ids = torch.full((16, 2), 3, dtype=torch.int32)
            scores = torch.ones(16, 2)
            rows = torch.ones(16, 4, dtype=torch.bfloat16)
            dispatcher.return_value.dispatch.return_value = (
                moriep.MoriEPNormalDispatchOutput(
                    rows,
                    None,
                    ids,
                    scores,
                    torch.tensor([2]),
                    ids[:0],
                    scores[:0],
                    rows.dtype,
                )
            )
            received = dp_ep.ExpertDispatch(4, 4, 2).dispatch(
                rows[:0], scores[:0], ids[:0]
            )
        self.assertEqual(received.ids.tolist(), [[3, 3]] * 2 + [[-1, -1]] * 6)
        self.assertEqual(received.rows.shape, (8, 4))
        self.assertEqual(received.scores.shape, (8, 2))

    def test_validate(self):
        # mxfp4_moe imports AITER on ROCm.
        with (
            patch.object(
                rocm_muse_spark,
                "mxfp4_moe",
                SimpleNamespace(GFX1250_A8W4=False),
                create=True,
            ),
            patch.object(
                moe_utils,
                "get_moe_a2a_backend",
                return_value=moe_utils.MoeA2ABackend.MORI,
            ) as backend,
        ):
            dp_ep.validate(["sparse", "sparse"])
            with self.assertRaisesRegex(NotImplementedError, "dense"):
                dp_ep.validate(["sparse", "dense"])
            for field, value in (
                ("attn_tp_size", 2),
                ("attn_cp_size", 2),
                ("moe_ep_size", 1),
                ("pp_size", 2),
                ("enable_dp_lm_head", False),
            ):
                with (
                    self.subTest(field=field),
                    patch.object(self.parallel, field, value),
                ):
                    with self.assertRaises(NotImplementedError):
                        dp_ep.validate(["sparse"])
            backend.return_value = moe_utils.MoeA2ABackend.NONE
            with self.assertRaisesRegex(NotImplementedError, "mori"):
                dp_ep.validate(["sparse"])


if __name__ == "__main__":
    unittest.main()
