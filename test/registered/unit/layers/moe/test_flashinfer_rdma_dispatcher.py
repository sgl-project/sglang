import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.layers.moe.token_dispatcher.flashinfer import FlashinferCombineInput
from sglang.srt.layers.moe.token_dispatcher.flashinfer_rdma import (
    FlashinferRdmaDispatcher,
    _shared_state,
    _validate_parallel_topology,
    close_flashinfer_rdma_buffers,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MODULE = "sglang.srt.layers.moe.token_dispatcher.flashinfer_rdma"


def _parallel(ep, rank):
    return SimpleNamespace(
        tp_size=ep,
        attn_dp_size=ep,
        attn_tp_size=1,
        attn_cp_size=1,
        attn_dcp_size=1,
        moe_ep_size=ep,
        moe_tp_size=1,
        moe_dp_size=1,
        tp_rank=rank,
        attn_dp_rank=rank,
        moe_ep_rank=rank,
    )


def _dispatcher(
    *,
    ep=4,
    rank=0,
    topk=2,
    hidden=64,
    capacity=8,
    combine="nvfp4",
    dispatch="nvfp4",
    state=None,
    adaptive=False,
    group=None,
):
    if group is None:
        group = Mock()
        group.size.return_value, group.rank.return_value = ep, rank
    parallel = _parallel(ep, rank)
    parallel.tp_group = parallel.moe_ep_group = Mock(device_group=group)
    config = SimpleNamespace(
        runner_backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
        apply_router_weight_on_input=False,
    )
    with (
        patch(f"{MODULE}.get_parallel", return_value=parallel),
        patch(
            f"{MODULE}.get_spec",
            return_value=SimpleNamespace(speculative_adaptive=adaptive),
        ),
        patch(f"{MODULE}.dist.get_process_group_ranks", return_value=list(range(ep))),
        patch(
            f"{MODULE}._shared_state",
            return_value=state if state is not None else SimpleNamespace(owner=None),
        ),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        envs.SGLANG_FLASHINFER_RDMA_WIRE_DTYPE.override(combine),
        envs.SGLANG_FLASHINFER_RDMA_DISPATCH_DTYPE.override(dispatch),
    ):
        return FlashinferRdmaDispatcher(
            group, topk, ep * 2, 2, hidden, config, capacity
        )


class TestFlashinferRdmaDispatcher(CustomTestCase):
    def test_nvfp4_dispatch_and_combine_codec_contract(self):
        for combine, dispatch in (
            ("nvfp4", None),
            ("nvfp4", "nvfp4"),
            ("bf16", "nvfp4"),
        ):
            with self.subTest(combine=combine, dispatch=dispatch):
                dispatcher = _dispatcher(combine=combine, dispatch=dispatch)
                self.assertEqual(dispatcher.dispatch_dtype, "nvfp4")
                self.assertEqual(dispatcher.combine_dtype, combine)
        for combine, dispatch in (
            ("bf16", None),
            ("nvfp4", "bf16"),
            ("nvfp4", "mxfp8"),
        ):
            with (
                self.subTest(combine=combine, dispatch=dispatch),
                self.assertRaisesRegex(ValueError, "require NVFP4 dispatch"),
            ):
                _dispatcher(combine=combine, dispatch=dispatch)

    def test_combine_codec_preserves_nvfp4_dispatch_layout(self):
        module = "flashinfer.comm.rdma_moe_alltoall"
        buffer = Mock()
        fake = SimpleNamespace(
            RdmaMoeAlltoAll=buffer,
            RdmaMoeAlltoAllConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        resources = SimpleNamespace(buffers={})
        group = Mock()
        group.size.return_value = 4
        cpu = torch.device("cpu")
        with (
            patch.dict("sys.modules", {module: fake}),
            patch(f"{MODULE}.get_resources", return_value=resources),
            patch(f"{MODULE}.torch.cuda.current_device", return_value=0),
            patch(f"{MODULE}.torch.device", return_value=cpu),
        ):
            states = []
            for combine in ("bf16", "nvfp4"):
                state = _shared_state(
                    group,
                    hidden=64,
                    num_experts=8,
                    topk=2,
                    capacity=8,
                    combine_dtype=combine,
                )
                states.append(state)
                config = buffer.call_args.kwargs["config"]
                self.assertEqual(config.communication_dtype, combine)
                self.assertEqual(state.packed.shape, (64, 32))
                self.assertEqual(state.packed_sf.shape, (64, 4))
                self.assertEqual(state.packed.dtype, torch.uint8)
                if combine == "bf16":
                    self.assertEqual(config.dispatch_dtype, "nvfp4")
            self.assertEqual(len({id(s) for s in states}), 2)
            self.assertIs(
                _shared_state(
                    group,
                    hidden=64,
                    num_experts=8,
                    topk=2,
                    capacity=8,
                    combine_dtype="nvfp4",
                ),
                states[-1],
            )
            self.assertEqual(buffer.call_count, 2)

    def test_live_rows_bound_and_metadata_fallback(self):
        for ep in (4, 8, 16, 32):
            full = ep * 54 * 6
            state = SimpleNamespace(packed=torch.empty(full, 1))
            dispatcher = _dispatcher(ep=ep, topk=6, capacity=54, state=state)
            cases = [
                ([6] * ep, 6, ep * 6 * dispatcher.topk),
                ([0, 3] + [1] * (ep - 2), 0, (ep + 1) * dispatcher.topk),
                ([0] * ep, 0, dispatcher.topk),
                ([54] * ep, 54, full),
                (None, 6, full),
                ([6] * (ep - 1), 6, full),
                ([6] * ep, 12, full),
            ]
            for sizes, tokens, expected in cases:
                with (
                    self.subTest(ep=ep, sizes=sizes, tokens=tokens),
                    patch(f"{MODULE}.get_dp_global_num_tokens", return_value=sizes),
                ):
                    self.assertEqual(dispatcher._live_rows(tokens), expected)
            dispatcher = _dispatcher(
                ep=ep, topk=6, capacity=54, state=state, adaptive=True
            )
            with patch(f"{MODULE}.get_dp_global_num_tokens", return_value=[6] * ep):
                self.assertEqual(dispatcher._live_rows(6), full)

    def test_live_rows_reach_nvfp4_dispatch_and_both_combine_codecs(self):
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        hidden, tokens, rows, full = 64, 2, 12, 64
        for combine in ("bf16", "nvfp4"):
            with self.subTest(combine=combine):
                width, sf_width = hidden // 2, hidden // 16
                counts = torch.tensor([1, 0], dtype=torch.int32)
                state = SimpleNamespace(
                    owner=None,
                    buffer=Mock(),
                    outputs=(),
                    packed=torch.zeros(full, width, dtype=torch.uint8),
                    packed_sf=torch.zeros(full, sf_width, dtype=torch.uint8),
                    ids=torch.zeros(full, 1, dtype=torch.int32),
                    weights=torch.ones(full, 1),
                    slot_map=torch.zeros(full, dtype=torch.int32),
                    compact_output=torch.zeros(full, hidden, dtype=torch.bfloat16),
                    expert_output=torch.zeros(2, 32, hidden, dtype=torch.bfloat16),
                    combine_scales=torch.ones(2, 32, 1),
                )
                dispatcher = _dispatcher(combine=combine, state=state)
                with patch(f"{MODULE}.dist.all_reduce"):
                    dispatcher.set_quant_config({"input_global_scale": torch.ones(1)})
                state.buffer.dispatch.return_value = (
                    None,
                    None,
                    counts,
                    object(),
                    None,
                )
                state.buffer.combine.return_value = (torch.zeros(tokens, hidden), None)
                quantize = Mock(
                    return_value=(
                        torch.zeros(tokens, width, dtype=torch.uint8),
                        torch.zeros(tokens, sf_width, dtype=torch.uint8),
                    )
                )
                interleave = Mock(side_effect=lambda x: x)
                kernels = SimpleNamespace(
                    pack_expert_rows=Mock(), unpack_expert_rows=Mock()
                )
                topk = StandardTopKOutput(
                    torch.ones(tokens, 2),
                    torch.zeros(tokens, 2, dtype=torch.int32),
                    None,
                )
                with (
                    patch(f"{MODULE}.get_is_extend_in_batch", return_value=False),
                    patch(
                        f"{MODULE}.get_dp_global_num_tokens", return_value=[2, 0, 1, 3]
                    ),
                    patch.dict(
                        "sys.modules",
                        {
                            "flashinfer": SimpleNamespace(
                                nvfp4_block_scale_interleave=interleave,
                            ),
                            "sglang.srt.layers.quantization.fp4_utils": SimpleNamespace(
                                fp4_quantize=quantize
                            ),
                            "sglang.srt.layers.moe.token_dispatcher.flashinfer_rdma_kernels": kernels,
                        },
                    ),
                ):
                    output = dispatcher.dispatch(
                        torch.zeros(tokens, hidden, dtype=torch.bfloat16), topk
                    )
                    self.assertEqual(output.hidden_states.shape[0], rows)
                    self.assertEqual(output.topk_output.topk_ids.shape[0], rows)
                    self.assertEqual(output.moe_output.shape[0], rows)
                    for tensor in kernels.pack_expert_rows.call_args.args[3:]:
                        self.assertEqual(tensor.shape[0], rows)
                    self.assertEqual(interleave.call_args.args[0].shape[0], rows)
                    dispatcher.combine(FlashinferCombineInput(output.moe_output))
                    self.assertIs(kernels.unpack_expert_rows.call_args.args[2], counts)
                    self.assertIs(
                        state.buffer.combine.call_args.kwargs["global_scale"],
                        state.combine_scales if combine == "nvfp4" else None,
                    )
                    self.assertIsNone(state.owner)

    def test_topology_requires_matching_token_and_expert_owners(self):
        for ep in (4, 8, 16, 32):
            ranks = list(range(ep, 2 * ep))
            arguments = dict(
                group_ranks=ranks, group_rank=1, tp_ranks=ranks, ep_ranks=ranks
            )
            _validate_parallel_topology(_parallel(ep, 1), **arguments)
            for name, value in (
                ("attn_dp_size", 1),
                ("moe_tp_size", 2),
                ("moe_ep_rank", 0),
            ):
                parallel = _parallel(ep, 1)
                setattr(parallel, name, value)
                with (
                    self.subTest(ep=ep, name=name),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    _validate_parallel_topology(parallel, **arguments)
            with self.assertRaisesRegex(ValueError, "ordered membership"):
                _validate_parallel_topology(
                    _parallel(ep, 1), **{**arguments, "ep_ranks": ranks[::-1]}
                )

    def test_nvfp4_scale_must_be_shared_finite_and_positive(self):
        """A malformed scale on one rank must fail on all ranks without stranding peers."""
        with tempfile.TemporaryDirectory() as tmp:
            fork_ranks(self._check_scales, args=(f"{tmp}/store",), nprocs=2)

    def _check_scales(self, rank, store):
        dist.init_process_group(
            "gloo",
            store=dist.FileStore(store, 2),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=15),
        )
        try:
            dispatcher = _dispatcher(
                ep=2,
                rank=rank,
                group=dist.group.WORLD,
                state=SimpleNamespace(packed=torch.empty(0, dtype=torch.uint8)),
            )
            good = torch.tensor(2.0)
            for bad in (
                None,
                torch.ones(2),
                good.bfloat16(),
                torch.tensor(0.0),
                torch.tensor(-1.0),
                torch.tensor(float("inf")),
                torch.tensor(float("nan")),
            ):
                with self.assertRaisesRegex(ValueError, "static FP32"):
                    dispatcher.set_quant_config(
                        {"input_global_scale": bad if rank else good}
                    )
            with self.assertRaisesRegex(ValueError, "scales disagree"):
                dispatcher.set_quant_config({"input_global_scale": good + rank})
            dispatcher.set_quant_config({"input_global_scale": good})
            self.assertIs(dispatcher.quant_config["input_global_scale"], good)
        finally:
            dist.destroy_process_group()

    def test_prefill_preserves_routes_and_zeros_partial_output(self):
        dispatcher = _dispatcher(rank=1, hidden=16)
        hidden = torch.ones((2, 16), dtype=torch.bfloat16)
        ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        weights = torch.tensor([[0.25, 0.75], [0.6, 0.4]])
        global_hidden = hidden.repeat(4, 1)
        global_ids, global_weights = ids.repeat(4, 1), weights.repeat(4, 1)
        dispatcher.tp_group.all_gatherv.return_value = (
            global_hidden,
            global_ids,
            global_weights,
        )
        dispatcher.tp_group.reduce_scatterv.return_value = hidden
        with (
            patch(
                f"{MODULE}.torch.cuda.is_current_stream_capturing", return_value=False
            ),
            patch(f"{MODULE}.get_dp_global_num_tokens", return_value=[2] * 4),
        ):
            output = dispatcher._prefill_dispatch(hidden, ids, weights)
        self.assertIs(output.topk_output.topk_weights, global_weights)
        self.assertIs(output.topk_output.topk_ids, global_ids)
        self.assertEqual(torch.count_nonzero(output.moe_output).item(), 0)
        result = dispatcher.combine(FlashinferCombineInput(output.moe_output))
        self.assertIs(result, hidden)
        dispatcher.tp_group.reduce_scatterv.assert_called_once_with(
            output.moe_output, sizes=[2] * 4
        )
        self.assertIsNone(dispatcher.state.owner)

    def test_shared_workspace_cannot_interleave_or_close_in_flight(self):
        dispatcher = _dispatcher(state=SimpleNamespace(owner=object(), buffer=Mock()))
        with self.assertRaisesRegex(RuntimeError, "must not interleave"):
            dispatcher.dispatch(None, None)
        with self.assertRaisesRegex(RuntimeError, "preceding dispatch"):
            dispatcher.combine(None)
        resources = SimpleNamespace(
            buffers={("flashinfer_rdma_alltoall", 1): dispatcher.state}
        )
        with (
            patch(f"{MODULE}.get_resources", return_value=resources),
            patch(f"{MODULE}.torch.cuda.synchronize"),
        ):
            with self.assertRaisesRegex(RuntimeError, "during dispatch/combine"):
                close_flashinfer_rdma_buffers()
            dispatcher.state.buffer.close.assert_not_called()
            dispatcher.state.owner = None
            close_flashinfer_rdma_buffers()
            dispatcher.state.buffer.close.assert_called_once()
            self.assertEqual(resources.buffers, {})


if __name__ == "__main__":
    unittest.main()
