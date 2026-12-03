"""Unit tests for AscendOpsDispatcher dispatch and combine paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.moe.token_dispatcher import ascend_ops as disp
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
    AscendOpsDispatcher,
    _AllGatherState,
    _AllToAllVState,
    _MC2State,
)
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

_HIDDEN = 8


def _dispatcher(**attrs):
    dispatcher = object.__new__(AscendOpsDispatcher)
    dispatcher.moe_ascend_ops_config = AscendOpsConfig()
    dispatcher.tp_group = "tp-group"
    dispatcher.ep_group = "ep-group"
    dispatcher.ep_size = 1
    dispatcher.ep_rank = 0
    dispatcher.num_experts = 2
    dispatcher.num_local_experts = 2
    dispatcher.top_k = 1
    dispatcher.hidden_size = _HIDDEN
    dispatcher.quant_config = None
    dispatcher._ep_comm_name = "hccl-comm"
    dispatcher._pad_buffers = {}
    for key, value in attrs.items():
        setattr(dispatcher, key, value)
    return dispatcher


def _topk(num_tokens, hidden=_HIDDEN, dtype=torch.bfloat16):
    return (
        torch.zeros(num_tokens, hidden, dtype=dtype),
        torch.zeros(num_tokens, 1, dtype=torch.int64),
        torch.ones(num_tokens, 1, dtype=torch.float32),
    )


class TestEpCommName(CustomTestCase):
    def test_uses_backend_name_and_caches_it(self):
        backend = MagicMock()
        backend.get_hccl_comm_name.return_value = "hccl-7"
        dispatcher = _dispatcher(
            ep_rank=7,
            _ep_comm_name=None,
            ep_group=SimpleNamespace(_get_backend=lambda device: backend),
        )

        with patch.object(disp.torch, "device", return_value="npu"):
            self.assertEqual(dispatcher._get_ep_comm_name(), "hccl-7")
            self.assertEqual(dispatcher._get_ep_comm_name(), "hccl-7")
        backend.get_hccl_comm_name.assert_called_once_with(7)

    def test_falls_back_to_group_name(self):
        group = MagicMock(spec=["_get_backend", "get_hccl_comm_name"])
        group._get_backend.return_value = SimpleNamespace()
        group.get_hccl_comm_name.return_value = "group-comm"
        dispatcher = _dispatcher(ep_rank=1, _ep_comm_name=None, ep_group=group)

        with patch.object(disp.torch, "device", return_value="npu"):
            self.assertEqual(dispatcher._get_ep_comm_name(), "group-comm")
        group.get_hccl_comm_name.assert_called_once_with(1)


class TestDispatchMc2(CustomTestCase):
    def _dispatch_output(self, num_tokens=2, hidden=_HIDDEN):
        return (
            torch.zeros(num_tokens, hidden, dtype=torch.bfloat16),
            torch.zeros(num_tokens, 1, dtype=torch.float32),
            torch.zeros(num_tokens, 4, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(num_tokens, dtype=torch.float32),
        )

    def test_bf16_decode_builds_mc2_state(self):
        dispatcher = _dispatcher()
        hidden, topk_ids, topk_weights = _topk(2)
        output = self._dispatch_output()

        kernel = MagicMock(return_value=output)
        with patch.object(
            disp,
            "torch_npu",
            SimpleNamespace(npu_moe_distribute_dispatch_v2=kernel),
            create=True,
        ):
            result = dispatcher._dispatch_mc2(
                hidden, topk_ids, topk_weights, padded_bs=2, dtype_mode="low_latency"
            )

        self.assertIs(result.hidden_states, output[0])
        self.assertIsNone(result.hidden_states_scale)
        self.assertIs(result.expert_tokens, output[3])
        self.assertEqual(result.group_list_type, 1)
        self.assertEqual(result.exec_mode, "mc2")
        self.assertIsNotNone(result.topk_ids)
        self.assertEqual(result.topk_ids.dtype, torch.int32)
        self.assertIsInstance(result.forward_state, _MC2State)
        self.assertEqual(result.forward_state.num_tokens, 2)
        self.assertIsNone(result.forward_state.x_active_mask)
        self.assertEqual(result.forward_state.ep_send_counts.shape, (1,))

        call = kernel.call_args
        self.assertEqual(call.args[2], "hccl-comm")
        self.assertEqual(call.kwargs["quant_mode"], 0)
        self.assertEqual(call.kwargs["comm_alg"], "fullmesh_v1")
        self.assertNotIn("y_dtype", call.kwargs)

    def test_padding_marks_active_rows(self):
        dispatcher = _dispatcher()
        hidden, topk_ids, topk_weights = _topk(2)
        output = self._dispatch_output(num_tokens=4)

        kernel = MagicMock(return_value=output)
        with patch.object(
            disp,
            "torch_npu",
            SimpleNamespace(npu_moe_distribute_dispatch_v2=kernel),
            create=True,
        ):
            result = dispatcher._dispatch_mc2(
                hidden, topk_ids, topk_weights, padded_bs=4, dtype_mode="low_latency"
            )

        call = kernel.call_args
        padded_x = call.args[0]
        self.assertEqual(tuple(padded_x.shape), (4, _HIDDEN))
        mask = call.kwargs["x_active_mask"]
        self.assertEqual(mask.tolist(), [True, True, False, False])
        self.assertIsInstance(result.forward_state, _MC2State)
        self.assertIs(result.forward_state.x_active_mask, mask)
        self.assertEqual(result.forward_state.num_tokens, 2)

    def test_mxfp8_decode_splits_scale_pairs(self):
        dispatcher = _dispatcher(quant_config={"dispatcher_output_dtype": "mxfp8"})
        hidden, topk_ids, topk_weights = _topk(2, hidden=64)
        output = list(self._dispatch_output(num_tokens=2, hidden=64))
        output[1] = torch.zeros(2, 2, dtype=torch.float32)

        kernel = MagicMock(return_value=tuple(output))
        with patch.object(
            disp,
            "torch_npu",
            SimpleNamespace(npu_moe_distribute_dispatch_v2=kernel),
            create=True,
        ):
            result = dispatcher._dispatch_mc2(
                hidden, topk_ids, topk_weights, padded_bs=2, dtype_mode="low_latency"
            )

        self.assertEqual(kernel.call_args.kwargs["quant_mode"], 4)
        self.assertEqual(
            kernel.call_args.kwargs["y_dtype"],
            disp._TORCH_DTYPE_TO_ATEN[torch.float8_e4m3fn],
        )
        self.assertIsNotNone(result.hidden_states_scale)
        self.assertEqual(tuple(result.hidden_states_scale.shape), (2, 1, 2))

    def test_mxfp8_requires_hidden_multiple_of_64(self):
        dispatcher = _dispatcher(quant_config={"dispatcher_output_dtype": "mxfp8"})
        hidden, topk_ids, topk_weights = _topk(2, hidden=32)
        output = list(self._dispatch_output(num_tokens=2, hidden=32))
        output[1] = torch.zeros(2, 1, dtype=torch.float32)

        kernel = MagicMock(return_value=tuple(output))
        with patch.object(
            disp,
            "torch_npu",
            SimpleNamespace(npu_moe_distribute_dispatch_v2=kernel),
            create=True,
        ):
            with self.assertRaisesRegex(ValueError, "multiple of 64"):
                dispatcher._dispatch_mc2(
                    hidden,
                    topk_ids,
                    topk_weights,
                    padded_bs=2,
                    dtype_mode="low_latency",
                )


class TestCombineMc2(CustomTestCase):
    def test_trims_padding_and_forwards_state(self):
        dispatcher = _dispatcher()
        state = _MC2State(
            num_tokens=2,
            assist_info_for_combine=torch.zeros(4, 4, dtype=torch.int32),
            ep_send_counts=torch.zeros(1, dtype=torch.int32),
            x_active_mask=None,
            expand_scales=None,
            topk_ids=torch.zeros(4, 1, dtype=torch.int32),
            topk_weights=torch.ones(4, 1, dtype=torch.float32),
        )
        combined = torch.arange(4 * _HIDDEN, dtype=torch.bfloat16).view(4, _HIDDEN)

        kernel = MagicMock(return_value=combined)
        with patch.object(
            disp,
            "torch_npu",
            SimpleNamespace(npu_moe_distribute_combine_v2=kernel),
            create=True,
        ):
            result = dispatcher._combine_mc2(combined, state)

        self.assertEqual(tuple(result.shape), (2, _HIDDEN))
        self.assertTrue(torch.equal(result, combined[:2]))
        call = kernel.call_args
        self.assertEqual(call.args[5], "hccl-comm")
        self.assertEqual(call.kwargs["global_bs"], 0)
        self.assertEqual(call.kwargs["comm_quant_mode"], 0)


class TestCombineAllGather(CustomTestCase):
    def _state(self, sizes, input_dtype=torch.bfloat16):
        return _AllGatherState(
            group="tp-group", row_sizes=sizes, input_dtype=input_dtype
        )

    def test_even_rows_reduce_scatter_in_place(self):
        dispatcher = _dispatcher()
        contributions = torch.arange(4 * _HIDDEN, dtype=torch.bfloat16).view(4, _HIDDEN)

        def _reduce_scatter(output, padded, group=None):
            output.copy_(padded[: output.shape[0]])

        with (
            patch.object(disp.dist, "get_rank", return_value=0),
            patch.object(
                disp.dist, "reduce_scatter_tensor", side_effect=_reduce_scatter
            ),
        ):
            result = dispatcher._combine_allgather(contributions, self._state([2, 2]))

        self.assertTrue(torch.equal(result, contributions[:2]))

    def test_uneven_rows_are_padded_per_rank(self):
        dispatcher = _dispatcher()
        contributions = torch.arange(4 * _HIDDEN, dtype=torch.bfloat16).view(4, _HIDDEN)
        captured = {}

        def _reduce_scatter(output, padded, group=None):
            captured["padded"] = padded.clone()
            output.copy_(padded[: output.shape[0]])

        with (
            patch.object(disp.dist, "get_rank", return_value=0),
            patch.object(
                disp.dist, "reduce_scatter_tensor", side_effect=_reduce_scatter
            ),
        ):
            result = dispatcher._combine_allgather(contributions, self._state([1, 3]))

        padded = captured["padded"]
        self.assertEqual(tuple(padded.shape), (6, _HIDDEN))
        # rank 0 contributes 1 row, rank 1 contributes 3, each at its own offset.
        self.assertTrue(torch.equal(padded[0], contributions[0]))
        self.assertEqual(padded[1:3].abs().sum().item(), 0)
        self.assertTrue(torch.equal(padded[3:6], contributions[1:4]))
        self.assertEqual(tuple(result.shape), (1, _HIDDEN))


class TestCombineAllToAllV(CustomTestCase):
    def test_reverses_transfer_then_finalizes_routing(self):
        dispatcher = _dispatcher()
        source_order = torch.arange(4, dtype=torch.bfloat16).reshape(4, 1)
        state = _AllToAllVState(
            group="tp-group",
            input_splits=[2],
            output_splits=[2],
            topk_weights=torch.ones(4, 1, dtype=torch.float32),
            topk_ids=torch.zeros(4, 1, dtype=torch.int32),
            expanded_row_idx=torch.zeros(4, dtype=torch.int64),
            hidden_shape=torch.Size([4, 1]),
        )

        with (
            patch.object(
                AscendOpsDispatcher, "_alltoall_single", return_value=source_order
            ) as alltoall,
            patch.object(
                disp,
                "npu_moe_finalize_routing",
                MagicMock(side_effect=lambda x, idx, topk_weights=None: x),
            ) as finalize,
        ):
            result = dispatcher._combine_alltoallv(source_order, state)

        self.assertEqual(tuple(result.shape), (4, 1))
        self.assertTrue(torch.equal(result, source_order))
        alltoall.assert_called_once_with(
            source_order, state.input_splits, state.output_splits, "tp-group"
        )
        finalize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
