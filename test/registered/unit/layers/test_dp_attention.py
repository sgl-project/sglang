"""CPU unit tests for publishing DP-attention buffer sizes from a ForwardBatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import dp_attention
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    _DpGatheredBufferWrapper,
    _dp_gather_via_all_gather,
    dp_reduce_scatter_tensor,
    get_dp_global_num_tokens,
    get_global_dp_buffer_len,
    get_local_dp_buffer_len,
    is_dp_max_padding,
    set_dp_buffer_len,
    set_dp_buffer_len_from_batch,
)
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _batch(**overrides):
    fields = dict(
        global_dp_buffer_len=8,
        global_num_tokens_cpu=[3, 1],
        global_num_tokens_padded_cpu=[4, 4],
        global_num_tokens_gpu=torch.tensor([3, 1]),
        dp_padding_mode=DpPaddingMode.MAX_LEN,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestSetDpBufferLenFromBatch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_dp_buffer_len, 0, 0, False)

    def test_publishes_the_padded_list_and_this_ranks_entry(self):
        batch = _batch()
        with get_parallel().override(attn_dp_rank=1, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_global_dp_buffer_len(), 8)
        self.assertEqual(get_local_dp_buffer_len(), 4)
        self.assertTrue(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [4, 4])
        self.assertIs(
            _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
            batch.global_num_tokens_gpu,
        )

    def test_falls_back_to_the_raw_list_when_no_padded_list_is_carried(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_padded_cpu=None,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with get_parallel().override(attn_dp_rank=0, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 3)
        self.assertFalse(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [3, 1])

    def test_elastic_joiner_uses_its_expanded_world_slot(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_cpu=[3, 1, 0],
            global_num_tokens_padded_cpu=None,
            global_num_tokens_gpu=torch.tensor([3, 1, 0]),
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with (
            get_flags().dp.override(
                use_world_group_for_gather=True,
                joiner_skip_all_gather=False,
            ),
            get_parallel().override(
                num_dp_ranks=3,
                tp_rank=0,
                ep_join_rank_offset=4,
                attn_tp_size=2,
                attn_cp_size=1,
                attn_dp_rank=0,
            ),
        ):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 0)


class _FakeGroup:
    def __init__(self, world_size: int = 16):
        self.world_size = world_size
        self.device_group = object()
        self.ag_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.rs_calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def all_gather_into_tensor(self, out: torch.Tensor, inp: torch.Tensor):
        self.ag_calls.append((out, inp))

    def reduce_scatter_tensor(self, out: torch.Tensor, inp: torch.Tensor):
        self.rs_calls.append((out, inp))


class _FakeMulticastWorkspace:
    def __init__(self, *, ag_supported: bool = True, rs_supported: bool = True):
        self.ag_supported = ag_supported
        self.rs_supported = rs_supported
        self.ag_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.rs_calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def supports_all_gather(self, inp: torch.Tensor, out: torch.Tensor) -> bool:
        return self.ag_supported

    def supports_reduce_scatter_bf16(
        self, inp: torch.Tensor, out: torch.Tensor
    ) -> bool:
        return self.rs_supported

    def all_gather(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.ag_calls.append((inp, out))
        return out

    def reduce_scatter_bf16(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.rs_calls.append((inp, out))
        return out


class TestMulticastDenseCollectives(unittest.TestCase):
    def setUp(self):
        dp_attention._multicast_dense_workspaces.clear()
        self.addCleanup(dp_attention._multicast_dense_workspaces.clear)

    def test_sizing_and_rs_auto_threshold(self):
        ctor = MagicMock(side_effect=lambda *a, **kw: _FakeMulticastWorkspace())
        with (
            envs.SGLANG_OPT_MULTICAST_DENSE_MLP.override(True),
            patch.object(dp_attention, "MNNVLMulticastCollectiveWorkspace", ctor),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            dp_attention._get_multicast_dense_workspace(_FakeGroup(16), 4096)
            self.assertEqual(
                ctor.call_args.kwargs["max_stage_bytes"], 16 * 224 * 4096 * 2
            )
            self.assertTrue(ctor.call_args.kwargs["enable_reduce_scatter"])

            dp_attention._get_multicast_dense_workspace(_FakeGroup(32), 4096)
            self.assertEqual(
                ctor.call_args.kwargs["max_stage_bytes"], 32 * 64 * 4096 * 2
            )
            self.assertFalse(ctor.call_args.kwargs["enable_reduce_scatter"])

            with (
                envs.SGLANG_OPT_MULTICAST_DENSE_RS.override(True),
                envs.SGLANG_OPT_MULTICAST_DVP_MAX_DENSE_ROWS.override(128),
            ):
                dp_attention._get_multicast_dense_workspace(_FakeGroup(32), 4096)
                self.assertEqual(
                    ctor.call_args.kwargs["max_stage_bytes"], 32 * 128 * 4096 * 2
                )
                self.assertTrue(ctor.call_args.kwargs["enable_reduce_scatter"])

    def test_capture_guard_defers_init_while_init_failure_caches_fallback(self):
        g = _FakeGroup(16)
        ctor = MagicMock(return_value=_FakeMulticastWorkspace())
        with (
            envs.SGLANG_OPT_MULTICAST_DENSE_MLP.override(True),
            patch.object(dp_attention, "MNNVLMulticastCollectiveWorkspace", ctor),
        ):
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                self.assertIsNone(dp_attention._get_multicast_dense_workspace(g, 4096))
                ctor.assert_not_called()
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ):
                self.assertIsInstance(
                    dp_attention._get_multicast_dense_workspace(g, 4096),
                    _FakeMulticastWorkspace,
                )
                ctor.assert_called_once()

        g_fail = _FakeGroup(16)
        failing_ctor = MagicMock(side_effect=RuntimeError("multicast unavailable"))
        with (
            envs.SGLANG_OPT_MULTICAST_DENSE_MLP.override(True),
            patch.object(
                dp_attention, "MNNVLMulticastCollectiveWorkspace", failing_ctor
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            self.assertIsNone(dp_attention._get_multicast_dense_workspace(g_fail, 4096))
            self.assertIsNone(dp_attention._get_multicast_dense_workspace(g_fail, 4096))
            failing_ctor.assert_called_once()

    def test_gather_and_reduce_scatter_dispatch_and_nccl_fallback(self):
        tp_group = _FakeGroup(4)
        attn_tp_group = _FakeGroup(2)
        ws = _FakeMulticastWorkspace()
        local_tokens = torch.zeros((2, 16), dtype=torch.bfloat16)
        global_tokens = torch.zeros((8, 16), dtype=torch.bfloat16)
        rs_out = torch.zeros((2, 16), dtype=torch.bfloat16)
        rs_in = torch.zeros((8, 16), dtype=torch.bfloat16)

        with (
            envs.SGLANG_OPT_MULTICAST_DENSE_MLP.override(True),
            patch.object(dp_attention, "MNNVLMulticastCollectiveWorkspace", None),
            get_parallel().override(
                tp_group=tp_group,
                tp_size=4,
                tp_rank=0,
                attn_tp_size=1,
                attn_dp_size=4,
                attn_cp_size=1,
            ),
            get_flags().dp.override(use_world_group_for_gather=False),
        ):
            _dp_gather_via_all_gather(global_tokens, local_tokens, None, True)
            dp_reduce_scatter_tensor(rs_out, rs_in)
        self.assertEqual((len(tp_group.ag_calls), len(tp_group.rs_calls)), (1, 1))

        with (
            envs.SGLANG_OPT_MULTICAST_DENSE_MLP.override(True),
            patch.object(
                dp_attention, "MNNVLMulticastCollectiveWorkspace", return_value=ws
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            get_parallel().override(
                tp_group=tp_group,
                tp_size=4,
                tp_rank=0,
                attn_tp_size=1,
                attn_dp_size=4,
                attn_cp_size=1,
            ),
            get_flags().dp.override(use_world_group_for_gather=False),
        ):
            _dp_gather_via_all_gather(global_tokens, local_tokens, None, True)
            dp_reduce_scatter_tensor(rs_out, rs_in)
            self.assertEqual((len(ws.ag_calls), len(ws.rs_calls)), (1, 1))
            self.assertEqual((len(tp_group.ag_calls), len(tp_group.rs_calls)), (1, 1))

            ws.ag_supported = ws.rs_supported = False
            _dp_gather_via_all_gather(global_tokens, local_tokens, None, True)
            dp_reduce_scatter_tensor(rs_out, rs_in)
            self.assertEqual((len(ws.ag_calls), len(ws.rs_calls)), (1, 1))
            self.assertEqual((len(tp_group.ag_calls), len(tp_group.rs_calls)), (2, 2))

            ws.ag_supported = ws.rs_supported = True
            with get_parallel().override(
                tp_group=tp_group,
                attn_tp_group=attn_tp_group,
                tp_size=4,
                tp_rank=0,
                attn_tp_size=2,
                attn_tp_rank=0,
                attn_dp_size=2,
                attn_cp_size=1,
            ):
                _dp_gather_via_all_gather(
                    torch.zeros((4, 16), dtype=torch.bfloat16), local_tokens, None, True
                )
                dp_reduce_scatter_tensor(
                    torch.zeros((4, 16), dtype=torch.bfloat16), rs_in
                )
            self.assertEqual((len(ws.ag_calls), len(ws.rs_calls)), (2, 2))


if __name__ == "__main__":
    unittest.main()
