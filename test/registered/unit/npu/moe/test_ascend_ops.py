"""Unit tests for sglang.srt.layers.moe.token_dispatcher.ascend_ops."""

import unittest
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import ascend_allgather_row_sizes_for_batch
from sglang.srt.layers.moe.token_dispatcher import ascend_ops as disp
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
    AscendOpsDispatcher,
    AscendOpsDispatchOutput,
    _AllGatherState,
    _AllToAllVState,
    _MC2State,
    _MegaMoEState,
)
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


_HIDDEN = 8


class _NpuAllocationsOnCpu(TorchFunctionMode):
    """Let the dispatcher build its own MC2 mask on a CPU-only runner."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") == "npu":
            kwargs["device"] = "cpu"
        return func(*args, **kwargs)


def _dispatcher(*, capacity=0, **attrs):
    with (
        patch.object(
            disp, "get_parallel", return_value=_parallel(tp_size=1, ep_size=1)
        ),
        envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(capacity),
        _NpuAllocationsOnCpu(),
    ):
        dispatcher = AscendOpsDispatcher(_runner_config(num_experts=2, top_k=1))
    dispatcher._ep_comm_name = "hccl-comm"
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
        dispatcher = _dispatcher(capacity=4)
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


class TestNpuAllGatherRowSizes(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_parallel().override(
                tp_size=8, attn_tp_size=8, attn_dp_size=1, attn_cp_size=1
            )
        )

    def test_prefill_matches_the_padded_tp_split(self):
        for rows in (8192, 11, 3):
            with self.subTest(rows=rows):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    global_num_tokens_cpu=[rows - 1],
                    global_num_tokens_padded_cpu=[rows],
                )
                sizes = ascend_allgather_row_sizes_for_batch(
                    batch, use_cp=False, use_tp_attn_a2a_scatter=True
                )
                self.assertEqual(
                    sizes, [len(t) for t in torch.empty(rows).tensor_split(8)]
                )

    def test_exchange_counts_when_the_split_is_unknown(self):
        for mode, split, rows in (
            (ForwardMode.EXTEND, False, [8]),
            (ForwardMode.EXTEND, None, [8]),
            (ForwardMode.EXTEND, True, None),
            (ForwardMode.EXTEND, True, [4, 4]),
            (ForwardMode.TARGET_VERIFY, True, [8]),
        ):
            with self.subTest(mode=mode, split=split, rows=rows):
                batch = SimpleNamespace(
                    forward_mode=mode, global_num_tokens_padded_cpu=rows
                )
                self.assertIsNone(
                    ascend_allgather_row_sizes_for_batch(
                        batch, use_cp=False, use_tp_attn_a2a_scatter=split
                    )
                )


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
            patch.object(disp, "reduce_scatter_single", side_effect=_reduce_scatter),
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
            patch.object(disp, "reduce_scatter_single", side_effect=_reduce_scatter),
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


def _parallel(tp_size=2, ep_size=2) -> Any:
    return SimpleNamespace(
        tp_group=SimpleNamespace(device_group="tp"),
        moe_ep_group=SimpleNamespace(
            device_group="ep", world_size=ep_size, rank_in_group=0
        ),
        tp_size=tp_size,
        moe_ep_size=ep_size,
    )


def _ops_config(prefill: str) -> Any:
    return AscendOpsConfig(prefill=prefill, ll_dispatch_alg="a", ll_combine_alg="b")


def _runner_config(**overrides) -> Any:
    base = dict(
        num_experts=4,
        num_local_experts=2,
        top_k=2,
        hidden_size=8,
        num_fused_shared_experts=0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestDispatchOutputFormat(CustomTestCase):
    def test_format(self):
        out = AscendOpsDispatchOutput(
            hidden_states=torch.zeros(2, 4),
            hidden_states_scale=None,
            topk_weights=None,
            topk_ids=None,
            expert_tokens=None,
            group_list_type=1,
            exec_mode="mc2",
            forward_state="state",
        )
        self.assertEqual(out.format.name, "ASCEND_OPS")


class TestDispatcherInit(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(_NpuAllocationsOnCpu())

    def test_arch22_bf16_draft_buffer_compatibility(self):
        """Only BF16 drafts with incompatible EP buffers need the MC2 fallback."""
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
            NPUW8A8Int8MoEMethod,
        )

        config = AscendOpsConfig(prefill="fused_op", decode="fused_op")
        parallel = _parallel()
        parallel.moe_ep_group.device_group = torch.distributed.ProcessGroup(0, 2)
        layer = SimpleNamespace(
            is_draft=True,
            w2_kernel=NPUUnquantMoEMethod(),
            w13_weight=torch.ones(2, 8, _HIDDEN, dtype=torch.bfloat16),
        )
        runner = disp.MoeRunnerConfig(
            layer=layer,
            num_experts=4,
            num_local_experts=2,
            top_k=1,
            hidden_size=_HIDDEN,
            intermediate_size_per_partition=4,
        )
        hidden, ids, weights = _topk(2)
        with (
            patch.object(disp, "get_parallel", return_value=parallel),
            patch.object(disp, "get_exec") as get_exec,
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            patch.object(disp, "max_prefill_buffer_tokens", return_value=8),
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(4),
        ):
            get_exec.return_value.moe.enable_eplb = False
            target = SimpleNamespace(is_draft=False, w2_kernel=NPUUnquantMoEMethod())
            AscendOpsDispatcher(replace(runner, layer=target), config)
            compatible = AscendOpsDispatcher(runner, config)
            with get_forward().scoped(is_extend_in_batch=False):
                out = compatible.dispatch(hidden, (weights, ids, None))
            self.assertIsInstance(out.forward_state, _MegaMoEState)
            other = AscendOpsDispatcher(replace(runner, top_k=2), config)
            self.assertFalse(other.moe_ascend_ops_config.uses_fused_op)

            quantized = SimpleNamespace(is_draft=False, w2_kernel=NPUW8A8Int8MoEMethod())
            AscendOpsDispatcher(replace(runner, layer=quantized), config)
            d = AscendOpsDispatcher(runner, config)
        draft = d.moe_ascend_ops_config
        self.assertEqual((draft.prefill, draft.decode), ("alltoallv", "low_latency"))
        self.assertEqual((config.prefill, config.decode), ("fused_op", "fused_op"))
        *_, mask = d._pad_batch(hidden, ids, weights, num_tokens=2, padded_bs=4)
        self.assertEqual(mask.tolist(), [True, True, False, False])

        with (
            prefill_graph_scope(full_graph=False),
            get_forward().scoped(is_extend_in_batch=False),
            self.assertRaisesRegex(ValueError, "prefill=alltoallv"),
        ):
            d.dispatch(hidden, (weights, ids, None))

    def test_default_prefill(self):
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops.get_parallel",
            return_value=_parallel(),
        ):
            d = AscendOpsDispatcher(
                _runner_config(),
                _ops_config("alltoallv"),
            )
        self.assertEqual(d.num_experts, 4)
        self.assertEqual(d.ep_size, 2)
        self.assertEqual(d.tp_group, "tp")

    def test_allgather_valid(self):
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops.get_parallel",
            return_value=_parallel(tp_size=2, ep_size=2),
        ):
            d = AscendOpsDispatcher(
                _runner_config(num_experts=4, num_local_experts=2),
                _ops_config("allgather"),
            )
        self.assertEqual(d.ep_size, 2)

    def test_allgather_invalid_raises(self):
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops.get_parallel",
            return_value=_parallel(tp_size=4, ep_size=2),
        ):
            with self.assertRaises(ValueError):
                AscendOpsDispatcher(
                    _runner_config(),
                    _ops_config("allgather"),
                )


class TestPadBatch(CustomTestCase):
    def test_pads_and_masks(self):
        d = _dispatcher(capacity=4)
        hs = torch.ones(2, 4)
        ids = torch.zeros(2, 2, dtype=torch.int64)
        w = torch.ones(2, 2)
        px, pids, pw, mask = d._pad_batch(hs, ids, w, num_tokens=2, padded_bs=4)
        self.assertEqual(px.shape, (4, 4))
        self.assertTrue(mask[:2].all())
        self.assertFalse(mask[2:].any())
        self.assertTrue(torch.equal(px[:2], hs))

    def test_reuse_preserves_each_batch_mask(self):
        d = _dispatcher(capacity=4)
        hs, ids, w = _topk(3)
        *_, first_mask = d._pad_batch(hs, ids, w, num_tokens=3, padded_bs=4)
        *_, second_mask = d._pad_batch(
            hs[:2], ids[:2], w[:2], num_tokens=2, padded_bs=4
        )
        # The shorter batch must not change the mask held by the first graph.
        self.assertEqual(first_mask.tolist(), [True, True, True, False])
        self.assertEqual(second_mask.tolist(), [True, True, False, False])


class TestDispatchLowLatency(CustomTestCase):
    def test_over_pad_limit_raises(self):
        d = _dispatcher(capacity=4)
        hs = torch.zeros(8, 4)
        with self.assertRaises(ValueError):
            d._dispatch_low_latency(hs, torch.zeros(8, 2), torch.zeros(8, 2))

    def test_delegates_to_mc2(self):
        d = _dispatcher(capacity=8)
        hs = torch.zeros(4, 4)
        with patch.object(
            AscendOpsDispatcher, "_dispatch_mc2", return_value="out"
        ) as mc2:
            out = d._dispatch_low_latency(hs, torch.zeros(4, 2), torch.zeros(4, 2))
        self.assertEqual(out, "out")
        mc2.assert_called_once()
        self.assertEqual(mc2.call_args.kwargs["padded_bs"], 8)


class TestMegaMoEStateContract(CustomTestCase):
    def _fused_dispatcher(self):
        d = _dispatcher(ep_size=4, _fused_decode_capacity=8, _fused_buffer_capacity=8)
        d.moe_ascend_ops_config = AscendOpsConfig(decode="fused_op")
        return d

    def test_arch22_bf16_experts_keep_nd_layout(self):
        """Mixed modes need both contiguous ND experts and the BF16 GMM stack."""
        from sglang.srt.hardware_backend.npu.moe import mega_moe
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        weight = torch.arange(48, dtype=torch.bfloat16).reshape(2, 4, 6)
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            patch.object(
                mega_moe,
                "format_cast",
                create=True,
                side_effect=AssertionError("BF16 MegaMoE weights must stay in ND"),
            ),
        ):
            for prefill, decode, keep_stack in (
                ("alltoallv", "fused_op", True),
                ("fused_op", "low_latency", True),
                ("fused_op", "fused_op", False),
            ):
                with self.subTest(prefill=prefill, decode=decode):
                    config = AscendOpsConfig(prefill=prefill, decode=decode)
                    layer = SimpleNamespace(
                        dispatcher=_dispatcher(moe_ascend_ops_config=config),
                        w13_weight=torch.nn.Parameter(
                            weight.clone(), requires_grad=False
                        ),
                    )
                    NPUUnquantMoEMethod().process_weights_after_loading(layer, "w13")
                    experts = layer._mega_moe_w13_weights
                    self.assertTrue(all(expert.is_contiguous() for expert in experts))
                    torch.testing.assert_close(
                        torch.stack(experts), weight.transpose(1, 2)
                    )
                    if keep_stack:
                        torch.testing.assert_close(layer.w13_weight, weight)
                    else:
                        self.assertEqual(layer.w13_weight.numel(), 0)

    def test_valid_topk_ids_flag_is_consumed_once(self):
        d = self._fused_dispatcher()
        hs = torch.zeros(4, _HIDDEN)
        ids = torch.zeros(4, 2, dtype=torch.int32)
        weights = torch.ones(4, 2)
        with get_forward().scoped(npu_moe_valid_topk_ids=True):
            first = d._dispatch_fused_op(hs, weights, ids, is_prefill=False)
            second = d._dispatch_fused_op(hs, weights, ids, is_prefill=False)
        self.assertTrue(first.forward_state.valid_topk_ids)
        self.assertFalse(second.forward_state.valid_topk_ids)
        self.assertEqual(first.forward_state.ep_size, 4)

    def test_valid_topk_ids_defaults_false(self):
        d = self._fused_dispatcher()
        out = d._dispatch_fused_op(
            torch.zeros(4, _HIDDEN),
            torch.ones(4, 2),
            torch.zeros(4, 2, dtype=torch.int32),
            is_prefill=False,
        )
        self.assertFalse(out.forward_state.valid_topk_ids)


class _OpRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


class TestMegaMoEFastPrepare(CustomTestCase):
    def setUp(self):
        from sglang.srt.hardware_backend.npu.moe import mega_moe as mega_mod

        self.mega_mod = mega_mod
        mega_mod._ROW_INDICES.clear()
        mega_mod._DUMMY_IDS.clear()
        mega_mod._STATIC_ACTIVE_MASKS.clear()
        mega_mod._MASK_CACHE.clear()
        mega_mod._MASK_CACHE_OWNER = None

    def _run_layers(
        self,
        *,
        rows=6,
        capacity=96,
        topk=2,
        num_experts=8,
        ep_size=4,
        num_non_padded=4,
        valid_topk_ids=True,
        layers=1,
        fail_compact=False,
        ccl_buffer_size=200 * 1024 * 1024,
        arch35=False,
        valid_compact_index_soc=True,
        quantized=True,
    ):
        hidden = _HIDDEN
        local_experts = num_experts // ep_size
        inter = 4
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
            NPUUnquantMoEMethod,
            NPUW8A8Int8MoEMethod,
        )

        if arch35:
            kernel = MagicMock(spec=NPUMXFP8MoEMethod)
            layer = SimpleNamespace(
                w13_kernel=kernel,
                w2_kernel=kernel,
                w13_weight=torch.zeros(hidden, 2 * inter, dtype=torch.bfloat16),
                w13_weight_scale=torch.zeros(1, 1, 1, 2, dtype=torch.uint8),
                w2_weight=torch.zeros(inter, hidden, dtype=torch.bfloat16),
                w2_weight_scale=torch.zeros(1, 1, 1, 2, dtype=torch.uint8),
            )
        elif quantized:
            layer = SimpleNamespace(
                w2_kernel=MagicMock(spec=NPUW8A8Int8MoEMethod),
                _mega_moe_w13_weights=[
                    torch.zeros(hidden, 2 * inter, dtype=torch.int8)
                    for _ in range(local_experts)
                ],
                w13_weight_scale=torch.ones(
                    local_experts, 2 * inter, dtype=torch.uint64
                ),
                _mega_moe_w2_weights=[
                    torch.zeros(inter, hidden, dtype=torch.int8)
                    for _ in range(local_experts)
                ],
                w2_weight_scale=torch.ones(local_experts, hidden, dtype=torch.uint64),
            )
        else:
            layer = SimpleNamespace(
                w2_kernel=MagicMock(spec=NPUUnquantMoEMethod),
                _mega_moe_w13_weights=[
                    torch.zeros(hidden, 2 * inter, dtype=torch.bfloat16)
                    for _ in range(local_experts)
                ],
                _mega_moe_w2_weights=[
                    torch.zeros(inter, hidden, dtype=torch.bfloat16)
                    for _ in range(local_experts)
                ],
            )
        config = SimpleNamespace(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size_per_partition=inter,
            activation="silu",
            gemm1_clamp_limit=None,
            gemm1_alpha=None,
            swiglu_limit=10.0,
        )
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(rows, hidden, generator=gen).bfloat16()
        ids = torch.stack(
            [
                torch.randperm(num_experts, generator=gen)[:topk].to(torch.int32)
                for _ in range(rows)
            ]
        )
        weights = torch.softmax(torch.randn(rows, topk, generator=gen), dim=-1)
        if num_non_padded is not None and num_non_padded < rows:
            weights[num_non_padded:] = 0
        count = (
            None
            if num_non_padded is None
            else torch.tensor(num_non_padded, dtype=torch.int32)
        )
        compact_failed = [False]

        def _fake_mega_moe(**kw):
            if fail_compact and kw["x"].shape[0] < capacity and not compact_failed[0]:
                compact_failed[0] = True
                raise RuntimeError("compact index unsupported")
            return (
                torch.zeros_like(kw["x"]),
                torch.zeros(local_experts, dtype=torch.int32),
            )

        fake_op = MagicMock(side_effect=_fake_mega_moe)

        state = _MegaMoEState(
            group="ep",
            topk_ids=ids,
            topk_weights=weights,
            buffer_capacity=capacity,
            valid_topk_ids=valid_topk_ids,
            ep_size=ep_size,
        )
        recorder = _OpRecorder()
        with (
            patch.object(self.mega_mod, "_mega_moe_ops", return_value=(fake_op, None)),
            patch.object(
                self.mega_mod,
                "_get_symm_buffer",
                return_value=SimpleNamespace(ccl_buffer_size=ccl_buffer_size),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=arch35,
            ),
            patch.object(
                self.mega_mod,
                "_is_valid_compact_index_soc",
                return_value=valid_compact_index_soc and not arch35,
            ),
            (
                patch.object(
                    self.mega_mod,
                    "_arch35_expert_args",
                    side_effect=lambda layer, prefix: (
                        [getattr(layer, f"{prefix}_weight").transpose(-1, -2)],
                        [getattr(layer, f"{prefix}_weight_scale")],
                        None,
                    ),
                )
                if arch35
                else nullcontext()
            ),
            patch.object(self.mega_mod, "has_forward_context", return_value=True),
            patch.object(
                self.mega_mod,
                "get_forward_context",
                return_value=SimpleNamespace(moe_num_token_non_padded=lambda: count),
            ),
            recorder,
        ):
            outputs = [
                self.mega_mod.run_mega_moe(x, config, state) for _ in range(layers)
            ]
        return fake_op, recorder, outputs

    @staticmethod
    def _op_names(recorder):
        return [str(op) for op in recorder.ops]

    def test_compact_index_drops_capacity_pad_and_shares_mask(self):
        fake_op, recorder, outputs = self._run_layers(layers=3, num_non_padded=4)
        self.assertEqual(len(outputs), 3)
        self.assertEqual(fake_op.call_count, 3)
        masks = []
        for call in fake_op.call_args_list:
            kw = call.kwargs
            self.assertEqual(tuple(kw["x"].shape), (6, _HIDDEN))
            self.assertEqual(tuple(kw["topk_ids"].shape), (6, 2))
            self.assertEqual(tuple(kw["topk_weights"].shape), (6, 2))
            self.assertEqual(kw["x_active_mask"].dtype, torch.int8)
            self.assertEqual(kw["x_active_mask"].tolist(), [1, 1, 1, 1, 0, 0])
            masks.append(kw["x_active_mask"])
        self.assertIs(masks[0], masks[1])
        self.assertIs(masks[1], masks[2])

        names = self._op_names(recorder)
        for forbidden in (
            "aten.pad",
            "aten.cat",
            "aten.where",
            "aten.all",
            "aten.any",
            "aten.masked_fill",
        ):
            self.assertFalse(
                any(forbidden in n for n in names),
                f"unexpected {forbidden} in fast prepare: {names}",
            )
        self.assertLessEqual(
            sum("aten.arange" in n for n in names),
            1,
            f"row indices must be cached across layers: {names}",
        )
        lt_count = sum("aten.lt" in n for n in names)
        self.assertEqual(lt_count, 1, f"mask must be built once, got: {names}")

    def test_no_padding_when_count_is_none(self):
        fake_op, recorder, _ = self._run_layers(num_non_padded=None)
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (6, _HIDDEN))
        self.assertIsNone(kw["x_active_mask"])
        names = self._op_names(recorder)
        for forbidden in ("aten.pad", "aten.cat", "aten.where", "aten.lt"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_legacy_capacity_keeps_padding(self):
        fake_op, recorder, _ = self._run_layers(
            rows=6, capacity=1024, topk=8, num_experts=288, ep_size=16, num_non_padded=4
        )
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (1024, _HIDDEN))
        self.assertEqual(tuple(kw["topk_ids"].shape), (1024, 8))
        self.assertEqual(kw["topk_ids"][6].tolist(), list(range(8)))
        self.assertEqual(kw["topk_ids"][0].tolist()[0] >= 0, True)
        self.assertEqual(kw["x_active_mask"].shape, (1024,))
        self.assertEqual(kw["x_active_mask"][:4].tolist(), [1, 1, 1, 1])
        self.assertEqual(int(kw["x_active_mask"][4:].sum()), 0)
        names = self._op_names(recorder)
        for forbidden in ("aten.where", "aten.all", "aten.any"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_fallback_when_topk_ids_not_validated(self):
        fake_op, recorder, _ = self._run_layers(valid_topk_ids=False)
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertTrue(any("aten.where" in n for n in self._op_names(recorder)))

    def test_provider_uses_fast_prepare_without_compact_index(self):
        fake_op, recorder, _ = self._run_layers(topk=9, num_experts=32)
        kw = fake_op.call_args.kwargs
        # Provider skips sanitize but still pads when compact index does not apply.
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertEqual(kw["x_active_mask"].shape, (96,))
        self.assertEqual(kw["x_active_mask"][:4].tolist(), [1, 1, 1, 1])
        self.assertEqual(int(kw["x_active_mask"][4:].sum()), 0)
        names = self._op_names(recorder)
        for forbidden in ("aten.where", "aten.all", "aten.any"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_bf16_skips_sanitize_without_compact_index(self):
        fake_op, recorder, _ = self._run_layers(quantized=False)
        kw = fake_op.call_args.kwargs
        # BF16 cannot use CompactIndex, so it still pads.
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertEqual(kw["x_active_mask"].dtype, torch.int8)
        self.assertEqual(kw["x_active_mask"][:4].tolist(), [1, 1, 1, 1])
        names = self._op_names(recorder)
        for forbidden in ("aten.where", "aten.all", "aten.any"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_arch35_skips_sanitize_and_zeroes_padded_x(self):
        fake_op, recorder, _ = self._run_layers(arch35=True, layers=3)
        names = self._op_names(recorder)
        self.assertEqual(fake_op.call_count, 3)
        for call in fake_op.call_args_list:
            kw = call.kwargs
            self.assertEqual(tuple(kw["x"].shape), (6, _HIDDEN))
            self.assertIsNone(kw["x_active_mask"])
            # Rows >= num_token_non_padded are zeroed; real rows are kept.
            self.assertEqual(float(kw["x"][4:].abs().sum()), 0.0)
            self.assertGreater(float(kw["x"][:4].abs().sum()), 0.0)
        for forbidden in ("aten.pad", "aten.cat", "aten.all", "aten.any"):
            self.assertFalse(any(forbidden in n for n in names), names)
        self.assertEqual(sum("aten.where" in n for n in names), 3, names)
        self.assertEqual(sum("aten.lt" in n for n in names), 1, names)

    def test_arch35_falls_back_without_token_count(self):
        fake_op, recorder, _ = self._run_layers(arch35=True, num_non_padded=None)
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (6, _HIDDEN))
        self.assertIsNone(kw["x_active_mask"])
        names = self._op_names(recorder)
        self.assertTrue(any("aten.all" in n for n in names), names)

    def test_mask_cache_is_scoped_to_each_forward_context(self):
        count = torch.tensor(4, dtype=torch.int32)

        class _Batch:
            def moe_num_token_non_padded(self):
                return count

        batch = _Batch()
        warmup_ctx = SimpleNamespace(
            moe_num_token_non_padded=batch.moe_num_token_non_padded
        )
        capture_ctx = SimpleNamespace(
            moe_num_token_non_padded=batch.moe_num_token_non_padded
        )
        with (
            patch.object(self.mega_mod, "has_forward_context", return_value=True),
            patch.object(self.mega_mod, "get_forward_context", return_value=warmup_ctx),
        ):
            warmup_l1 = self.mega_mod._get_active_mask(6, count)
            warmup_l2 = self.mega_mod._get_active_mask(6, count)
        with (
            patch.object(self.mega_mod, "has_forward_context", return_value=True),
            patch.object(
                self.mega_mod, "get_forward_context", return_value=capture_ctx
            ),
        ):
            capture_l1 = self.mega_mod._get_active_mask(6, count)
            capture_l2 = self.mega_mod._get_active_mask(6, count)
        self.assertIs(warmup_l1, warmup_l2)
        self.assertIs(capture_l1, capture_l2)
        self.assertIsNot(warmup_l1, capture_l1)

    def test_compact_index_failure_propagates_without_retry(self):
        with self.assertRaisesRegex(RuntimeError, "compact index unsupported"):
            self._run_layers(layers=2, fail_compact=True)

    def test_compact_index_skipped_when_ccl_window_too_small(self):
        fake_op, recorder, _ = self._run_layers(ccl_buffer_size=0)
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertEqual(kw["x_active_mask"].shape, (96,))
        names = self._op_names(recorder)
        for forbidden in ("aten.where", "aten.all", "aten.any"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_unsupported_soc_skips_compact_index(self):
        fake_op, _, _ = self._run_layers(
            valid_compact_index_soc=False, num_non_padded=4
        )
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertEqual(kw["x_active_mask"].shape, (96,))
        self.assertEqual(kw["x_active_mask"][:4].tolist(), [1, 1, 1, 1])
        self.assertEqual(int(kw["x_active_mask"][4:].sum()), 0)

    def test_padded_fast_prepare_passes_static_mask_without_token_count(self):
        """Non-compact fast prep padding without num_token_non_padded must
        return a cached int8 active mask marking tail rows inactive, return
        None when unpadded, and not cache masks created during stream capture."""
        state = _MegaMoEState(
            group="ep",
            topk_ids=torch.zeros((6, 8), dtype=torch.int64),
            topk_weights=torch.ones((6, 8), dtype=torch.float32),
            buffer_capacity=512,
            valid_topk_ids=True,
            ep_size=16,
        )
        x = torch.randn((6, _HIDDEN), dtype=torch.bfloat16)
        px, pids, pw, mask1 = self.mega_mod._prepare_inputs_fast(
            x, state, is_arch35=False, compact_index=False, num_token_non_padded=None
        )
        self.assertEqual(tuple(px.shape), (512, _HIDDEN))
        self.assertEqual(tuple(pids.shape), (512, 8))
        self.assertEqual(tuple(pw.shape), (512, 8))
        self.assertIsNotNone(mask1)
        self.assertEqual(tuple(mask1.shape), (512,))
        self.assertEqual(mask1.dtype, torch.int8)
        self.assertEqual(mask1[:6].tolist(), [1] * 6)
        self.assertEqual(int(mask1[6:].sum()), 0)

        _, _, _, mask2 = self.mega_mod._prepare_inputs_fast(
            x, state, is_arch35=False, compact_index=False, num_token_non_padded=None
        )
        self.assertIs(mask1, mask2)

        state_full = _MegaMoEState(
            group="ep",
            topk_ids=torch.zeros((6, 8), dtype=torch.int64),
            topk_weights=torch.ones((6, 8), dtype=torch.float32),
            buffer_capacity=6,
            valid_topk_ids=True,
            ep_size=16,
        )
        _, _, _, mask_full = self.mega_mod._prepare_inputs_fast(
            x,
            state_full,
            is_arch35=False,
            compact_index=False,
            num_token_non_padded=None,
        )
        self.assertIsNone(mask_full)

        self.mega_mod._STATIC_ACTIVE_MASKS.clear()
        with patch.object(self.mega_mod, "_is_npu_stream_capturing", return_value=True):
            _, _, _, mask_cap = self.mega_mod._prepare_inputs_fast(
                x,
                state,
                is_arch35=False,
                compact_index=False,
                num_token_non_padded=None,
            )
        self.assertIsNotNone(mask_cap)
        self.assertEqual(mask_cap[:6].tolist(), [1] * 6)
        self.assertEqual(int(mask_cap[6:].sum()), 0)
        self.assertEqual(self.mega_mod._STATIC_ACTIVE_MASKS, {})


class TestMegaMoEShared(CustomTestCase):
    @staticmethod
    def _shared_mxfp8():
        def projection(n, k):
            weight = (torch.arange(n * k) % 17).reshape(n, k).to(torch.float8_e4m3fn)
            scale = torch.arange(n * k // 32, dtype=torch.uint8).reshape(n, k // 64, 2)
            proj = torch.nn.Module()
            proj.weight = torch.nn.Parameter(weight.T, requires_grad=False)
            proj.weight_scale_inv = torch.nn.Parameter(
                scale.transpose(0, 1), requires_grad=False
            )
            proj.bias = None
            return proj

        config = SimpleNamespace(hidden_size=192, intermediate_size_per_partition=64)
        shared = torch.nn.Module()
        shared.gate_up_proj = projection(128, 192)
        shared.down_proj = projection(192, 64)
        return shared, config

    def test_shared_mxfp8_layout_and_reload(self):
        from sglang.srt.hardware_backend.npu.moe.mega_moe_shared import (
            shared_expert_args,
        )

        shared, config = self._shared_mxfp8()
        args = shared_expert_args(shared, config, torch.clone)
        self.assertIs(args, shared_expert_args(shared, config, torch.clone))
        for i, proj in enumerate((shared.gate_up_proj, shared.down_proj), 1):
            w = args[f"shared_l{i}_weights"][0]
            sf = args[f"shared_l{i}_weights_sf"][0]
            self.assertTrue(w.is_contiguous() and sf.is_contiguous())
            self.assertEqual(sf.dtype, torch.float8_e8m0fnu)
            torch.testing.assert_close(w[0].float().T, proj.weight.float())
            torch.testing.assert_close(
                sf[0].view(torch.uint8).transpose(0, 1), proj.weight_scale_inv
            )

        shared.down_proj.weight = torch.nn.Parameter(
            torch.zeros_like(shared.down_proj.weight), requires_grad=False
        )
        new = shared_expert_args(shared, config, torch.clone)
        self.assertFalse(new["shared_l2_weights"][0].float().any())
        shared.gate_up_proj.weight_scale_inv = torch.nn.Parameter(
            torch.ones(3, 128, 2), requires_grad=False
        )
        with self.assertRaisesRegex(ValueError, "MXFP8 projection 1"):
            shared_expert_args(shared, config, torch.clone)

    def test_shared_mxfp8_direct_update_preserves_buffers(self):
        from sglang.srt.hardware_backend.npu.moe.mega_moe_shared import (
            shared_expert_args,
        )
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )

        shared, config = self._shared_mxfp8()
        with torch.inference_mode():
            args = shared_expert_args(shared, config, torch.clone)
        pointers = {key: value[0].data_ptr() for key, value in args.items()}
        updates = [
            (name, torch.full(param.shape, i, dtype=torch.float32).to(param.dtype))
            for i, (name, param) in enumerate(shared.named_parameters(), 1)
        ]
        _model_load_weights_direct(shared, updates)

        self.assertIs(args, shared_expert_args(shared, config, torch.clone))
        for key, ptr in pointers.items():
            self.assertEqual(args[key][0].data_ptr(), ptr)
        for i, proj in enumerate((shared.gate_up_proj, shared.down_proj), 1):
            w = args[f"shared_l{i}_weights"][0]
            sf = args[f"shared_l{i}_weights_sf"][0]
            torch.testing.assert_close(w[0].float().T, proj.weight.float())
            torch.testing.assert_close(
                sf[0].view(torch.uint8).transpose(0, 1), proj.weight_scale_inv
            )

    def test_shared_empty_rank_and_padding(self):
        from sglang.srt.hardware_backend.npu.moe import mega_moe as mega
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
        )

        layer = SimpleNamespace(
            w13_kernel=NPUMXFP8MoEMethod("w13"),
            w2_kernel=NPUMXFP8MoEMethod("w2"),
            w13_weight=torch.empty(2, 64, 128, dtype=torch.float8_e4m3fn),
            w13_weight_scale=torch.ones(2, 1, 128, 2, dtype=torch.uint8),
            w2_weight=torch.empty(2, 64, 64, dtype=torch.float8_e4m3fn),
            w2_weight_scale=torch.ones(2, 1, 64, 2, dtype=torch.uint8),
        )
        config = SimpleNamespace(
            layer=layer,
            num_experts=4,
            activation="silu",
            gemm1_clamp_limit=None,
            gemm1_alpha=None,
            swiglu_limit=10.0,
        )

        def provider(*, x, topk_weights, shared_l1_weights, **kwargs):
            # Model the provider's unweighted shared add with a scalar MLP.
            self.assertGreater(x.shape[0], 0)
            self.assertIsNone(kwargs["x_active_mask"])
            if rows:
                torch.testing.assert_close(kwargs["topk_ids"], ids)
            return x * (topk_weights.sum(1, keepdim=True) + shared_l1_weights[0]), None

        for rows in (0, 3):
            x = torch.ones(rows, 64)
            x[1:] = float("nan")
            ids = torch.tensor([[0, 1], [3, 1], [2, 0]], dtype=torch.int32)[:rows]
            weights = torch.full((rows, 2), 1.25)
            state = _MegaMoEState(
                "ep", ids, weights, buffer_capacity=8, valid_topk_ids=True, ep_size=2
            )
            weights[1:] = 0  # TopK zeroes routing weights for padded rows.
            count = torch.tensor(min(rows, 1))
            with (
                get_forward().scoped(
                    npu_mega_moe_shared_args={"shared_l1_weights": [3.0]}
                ),
                patch.object(mega, "_resolve_num_token_non_padded", return_value=count),
                patch.object(mega, "_mega_moe_ops", return_value=(provider, None)),
                patch.object(mega, "_get_symm_buffer", return_value=object()),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=True,
                ),
            ):
                output = mega.run_mega_moe(x, config, state)
            torch.testing.assert_close(output, x.nan_to_num() * 5.5)


if __name__ == "__main__":
    unittest.main()
