"""Invariants for Ascend A2 AllGather SDMA microbatch MoE prefill.

Guards init-static A2 gating, zero-collective planner exclusions and ceiling
chunk sizing, uneven INT8 (non-involution routing permutation, byte-exact scale
and INT8 restoration, finite bit-packed metadata, input-derived padding
sentinels) and BF16 microbatch parity, per-chunk and final ReduceScatter stream
ordering, BaseException unwind stream-join and prev_rs cleanup, real
GroupCoordinator teardown cache eviction, and DeepSeek single-routing peer/hook
veto, nested-hook isolation, and reachable idle-rank collective participation.
"""

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.hardware_backend.npu.moe import allgather_microbatch as am
from sglang.srt.hardware_backend.npu.moe.routing import INT8_QUANT_MODE
from sglang.srt.layers.moe.token_dispatcher import ascend_ops as disp
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_parallel,
    get_resources,
    reset_context,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class _NpuAllocationsOnCpu(TorchFunctionMode):
    """Redirect dispatcher NPU tensor allocations to CPU on CPU-only runners."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") == "npu":
            kwargs["device"] = "cpu"
        return func(*args, **kwargs)


class _FakeEvent:
    def __init__(self, stream):
        self.stream = stream
        self.synced = 0

    def synchronize(self):
        self.synced += 1


class _FakeStream:
    def __init__(self, name: str, *, fail_wait_stream: bool = False):
        self.name = name
        self.fail_wait_stream = fail_wait_stream
        self.recorded_events: list[_FakeEvent] = []
        self.waited_events: list[_FakeEvent] = []
        self.joined_streams: list[_FakeStream] = []

    def record_event(self) -> _FakeEvent:
        ev = _FakeEvent(self)
        self.recorded_events.append(ev)
        return ev

    def wait_event(self, event: _FakeEvent) -> None:
        self.waited_events.append(event)

    def wait_stream(self, other: "_FakeStream") -> None:
        self.joined_streams.append(other)
        if self.fail_wait_stream:
            raise RuntimeError("join boom")


class _FakeNpu:
    def __init__(
        self,
        *,
        capturing: bool = False,
        fail_wait_stream: bool = False,
    ):
        self.capturing = capturing
        self.main_stream = _FakeStream("main", fail_wait_stream=fail_wait_stream)
        self.comm_streams: list[_FakeStream] = []

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def current_stream(self, device=None) -> _FakeStream:
        return self.main_stream

    def Stream(self, device=None) -> _FakeStream:
        s = _FakeStream(f"comm-{len(self.comm_streams)}")
        self.comm_streams.append(s)
        return s

    @contextmanager
    def stream(self, _stream):
        yield


def _parallel(tp_size: int = 2, ep_size: int = 2, tp_group="tp"):
    return SimpleNamespace(
        tp_group=SimpleNamespace(device_group=tp_group),
        moe_ep_group=SimpleNamespace(
            device_group="ep", world_size=ep_size, rank_in_group=0
        ),
        tp_size=tp_size,
        moe_ep_size=ep_size,
    )


def _build_dispatcher(
    *,
    prefill: str = "allgather",
    tp_size: int = 2,
    ep_size: int = 2,
    is_a2: bool = True,
    num_experts: int = 6,
    top_k: int = 2,
    hidden_size: int = 8,
    tp_group="tp",
) -> AscendOpsDispatcher:
    cfg = SimpleNamespace(
        num_experts=num_experts,
        num_local_experts=num_experts // ep_size,
        top_k=top_k,
        hidden_size=hidden_size,
        num_fused_shared_experts=0,
    )
    ops = AscendOpsConfig(prefill=prefill, ll_dispatch_alg="a", ll_combine_alg="b")
    with (
        patch.object(
            disp,
            "get_parallel",
            return_value=_parallel(tp_size=tp_size, ep_size=ep_size, tp_group=tp_group),
        ),
        patch("sglang.srt.hardware_backend.npu.utils.is_npu_a2", return_value=is_a2),
        _NpuAllocationsOnCpu(),
    ):
        return AscendOpsDispatcher(cfg, ops)


class _StubExpertsLayer(torch.nn.Module):
    """Minimal nn.Module layer exercising real nn.Module hooks and run_moe_core."""

    def __init__(self, dispatcher: AscendOpsDispatcher, core_fn):
        super().__init__()
        self.dispatcher = dispatcher
        self._dwdp_bound = False
        self._has_fused_shared = False
        self._use_ascend_fuseep = False
        self.reduce_results = False
        self.runner = SimpleNamespace(
            fused_func=None, runner_core=object(), lora_enabled=False
        )
        self.moe_runner_config = SimpleNamespace(
            no_combine=False, apply_router_weight_on_input=False
        )
        self._core_fn = core_fn
        self.seen_topk_ids: list[torch.Tensor] = []

    def run_moe_core(self, *, dispatch_output):
        return SimpleNamespace(hidden_states=self._core_fn(dispatch_output))

    def forward(self, hidden_states, topk_output):
        self.seen_topk_ids.append(topk_output.topk_ids.clone())
        out = am.try_run_allgather_microbatch(self, hidden_states, topk_output)
        if out is not None:
            return out
        return hidden_states.clone()


def _ref_int8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_f = x.float()
    scale = x_f.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q = torch.round(x_f / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale


def _fake_int8_init_routing_permuted(
    x_i: torch.Tensor,
    zero_idx: torch.Tensor,
    *,
    expert_num: int,
    expert_tokens_num_type: int,
    expert_tokens_num_flag: bool,
    row_idx_type: int,
    active_expert_range: list[int],
    quant_mode: int,
):
    """Quantize per-token and apply a non-involution cycle (perm != inv_perm for n>=3)."""
    if row_idx_type != 0:
        raise AssertionError(f"expected row_idx_type=0, got {row_idx_type}")
    if quant_mode != INT8_QUANT_MODE:
        raise AssertionError(f"expected quant_mode={INT8_QUANT_MODE}, got {quant_mode}")
    n = x_i.shape[0]
    q, scale = _ref_int8_quant(x_i)
    # Cyclic shift [n-1, 0, 1, ...] has distinct inverse [1, 2, ..., 0] for n >= 3,
    # catching both a missing gather and an inverted row_idx.argsort() gather.
    perm = (torch.arange(n, dtype=torch.int64, device=x_i.device) - 1) % n
    inv_perm = torch.argsort(perm)
    return (
        q.index_select(0, perm),
        inv_perm,
        torch.tensor([n], dtype=torch.int32),
        scale.index_select(0, perm),
    )


def _all_reduce_with_peer(
    peer_val: int,
    *,
    sent: list[int] | None = None,
    expected_group=None,
):
    """Simulate a 2-rank all_reduce combining local tensor with peer_val under op."""

    def _fn(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None):
        if expected_group is not None and group is not expected_group:
            raise AssertionError(f"expected group {expected_group!r}, got {group!r}")
        if sent is not None:
            sent.append(int(tensor.item()))
        if op == dist.ReduceOp.MIN:
            tensor.clamp_(max=peer_val)
        elif op == dist.ReduceOp.MAX:
            tensor.clamp_(min=peer_val)
        else:
            raise AssertionError(f"unexpected ReduceOp: {op}")

    return _fn


class _CancelSignal(BaseException):
    """Test-local BaseException subclass (not Exception) to verify unwind scope."""


class TestDispatcherSupportGate(CustomTestCase):
    def test_init_gates_microbatch_support_on_a2_allgather_and_ep(self):
        cases = (
            ("allgather", 2, 2, True, True),
            ("allgather", 2, 2, False, False),
            ("allgather", 1, 1, True, False),
            ("alltoallv", 2, 2, True, False),
        )
        for prefill, tp_size, ep_size, is_a2, expected in cases:
            with self.subTest(
                prefill=prefill, tp_size=tp_size, ep_size=ep_size, is_a2=is_a2
            ):
                dispatcher = _build_dispatcher(
                    prefill=prefill, tp_size=tp_size, ep_size=ep_size, is_a2=is_a2
                )
                self.assertEqual(dispatcher.allgather_microbatch_supported, expected)


class TestPlannerZeroCollectiveGates(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        ov = get_context().override_server_args()
        ov.install()
        self.addCleanup(reset_context)
        self.addCleanup(ov.restore)

    def test_ineligible_batches_bail_out_without_collectives_and_dense_chunks_plan(
        self,
    ):
        dispatcher = _build_dispatcher(tp_size=4, ep_size=4, is_a2=True, num_experts=8)
        layer = _StubExpertsLayer(dispatcher, core_fn=lambda d: d.hidden_states)
        x = torch.zeros(4096, 8, dtype=torch.bfloat16)

        def _forbid_collective(*args, **kwargs):
            raise AssertionError("unexpected collective on zero-collective gate")

        fake_npu = _FakeNpu(capturing=False)
        dense = [4096, 4096, 4096, 4096]
        with (
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am.dist, "get_world_size", return_value=4),
            patch.object(am.dist, "all_reduce", side_effect=_forbid_collective),
        ):
            # Each exclusion must bail out before any collective.
            exclusions = (
                ("decode", dict(extend=False)),
                ("stream_capture", dict(capturing=True)),
                ("prefill_graph", dict(prefill_graph=True)),
                ("breakable_graph", dict(breakable=True)),
                ("piecewise_graph", dict(piecewise=True)),
                ("sbo", dict(sbo=True)),
                ("tbo", dict(tbo=True)),
                ("unknown_rows", dict(row_sizes=None)),
                ("short_stride", dict(row_sizes=[2048, 2048, 2048, 2048])),
                ("sparse_fill", dict(row_sizes=[4096, 4096, 0, 0])),
                ("unsupported_quant", dict(qmode=3)),
            )
            for label, cfg in exclusions:
                fake_npu.capturing = cfg.get("capturing", False)
                with (
                    self.subTest(exclusion=label),
                    patch.object(
                        am,
                        "get_is_extend_in_batch",
                        return_value=cfg.get("extend", True),
                    ),
                    patch.object(
                        am,
                        "is_in_prefill_graph_scope",
                        return_value=cfg.get("prefill_graph", False),
                    ),
                    patch.object(
                        am,
                        "is_in_breakable_cuda_graph",
                        return_value=cfg.get("breakable", False),
                    ),
                    patch.object(
                        am,
                        "is_in_tc_piecewise_cuda_graph",
                        return_value=cfg.get("piecewise", False),
                    ),
                    patch.object(
                        dispatcher,
                        "resolve_allgather_quant_mode",
                        return_value=cfg.get("qmode", INT8_QUANT_MODE),
                    ),
                    get_forward().scoped(
                        ascend_allgather_row_sizes=cfg.get("row_sizes", dense)
                    ),
                    get_exec().overlap.override(
                        enable_single_batch_overlap=cfg.get("sbo", False),
                        enable_two_batch_overlap=cfg.get("tbo", False),
                    ),
                ):
                    self.assertIsNone(am._plan_dense_prefill(layer, x))
            fake_npu.capturing = False

        # Eligible dense layouts: include tightest stride/fill margin and ceiling q_len.
        with (
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am.dist, "get_world_size", return_value=4),
            patch.object(am, "get_is_extend_in_batch", return_value=True),
            patch.object(
                dispatcher, "resolve_allgather_quant_mode", return_value=INT8_QUANT_MODE
            ),
            patch.object(am, "_is_group_sdma_eligible", return_value=True),
            patch.object(am, "is_in_prefill_graph_scope", return_value=False),
            patch.object(am, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(am, "is_in_tc_piecewise_cuda_graph", return_value=False),
        ):
            for row_sizes, expected_k, expected_q in (
                ([2049, 2049, 1, 0], 2, 1025),
                ([8192, 8192, 8192, 8192], 2, 4096),
                ([8194, 8194, 8192, 0], 3, 2732),
                ([20001, 20001, 20001, 20001], 4, 5001),
            ):
                with (
                    self.subTest(row_sizes=row_sizes),
                    get_forward().scoped(ascend_allgather_row_sizes=row_sizes),
                ):
                    planned = am._plan_dense_prefill(layer, x)
                    self.assertIsNotNone(planned)
                    _, plan, got_rows = planned
                    self.assertEqual(got_rows, row_sizes)
                    self.assertEqual(
                        (plan.k_chunks, plan.q_len), (expected_k, expected_q)
                    )


class TestMicrobatchPipelineParity(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()

    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_int8_permuted_and_bf16_uneven_chunks_match_full_batch_reference(self):
        # 2 ranks with lengths [7, 2], k_chunks=3, q_len=3 (non-involution 3-cycle):
        # rank 0 chunks: [3, 3, 1+2pad]; rank 1 chunks: [2+1pad, 0+3pad, 0+3pad].
        num_experts = 6
        top_k = 2
        hidden = 8
        q_len = 3
        k_chunks = 3
        gen = torch.Generator().manual_seed(42)
        expert_scales = torch.linspace(0.5, 2.0, num_experts)

        rank_inputs = [
            (
                torch.randn(7, hidden, generator=gen, dtype=torch.bfloat16)
                * torch.linspace(0.5, 2.5, 7, dtype=torch.bfloat16).unsqueeze(-1),
                torch.tensor(
                    [[0, 3], [1, 4], [2, 5], [5, 0], [3, 2], [4, 1], [0, 5]],
                    dtype=torch.int32,
                ),
                torch.tensor(
                    [
                        [0.6, 0.4],
                        [0.7, 0.3],
                        [0.2, 0.8],
                        [0.5, 0.5],
                        [0.9, 0.1],
                        [0.4, 0.6],
                        [0.8, 0.2],
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                torch.randn(2, hidden, generator=gen, dtype=torch.bfloat16)
                * torch.tensor([[0.7], [1.9]], dtype=torch.bfloat16),
                torch.tensor([[4, 1], [2, 0]], dtype=torch.int32),
                torch.tensor([[0.3, 0.7], [0.8, 0.2]], dtype=torch.float32),
            ),
        ]
        rank_ref_int8 = [_ref_int8_quant(x) for x, _, _ in rank_inputs]

        def _validate_chunk_payload(dispatch_out, chunk_idx: int) -> None:
            ids = dispatch_out.topk_ids
            weights = dispatch_out.topk_weights
            self.assertEqual(ids.dtype, torch.int32)
            start = chunk_idx * q_len

            # Validate exact valid prefix, input-derived padding sentinels, and
            # byte-exact INT8 / bit-exact FP32 scale restoration before BF16 rounding.
            for r in (0, 1):
                r_x, r_ids, r_w = rank_inputs[r]
                valid = max(0, min(r_x.shape[0] - start, q_len))
                base = r * q_len
                if valid > 0:
                    self.assertTrue(
                        torch.equal(
                            ids[base : base + valid], r_ids[start : start + valid]
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            weights[base : base + valid], r_w[start : start + valid]
                        )
                    )
                    if dispatch_out.quant_mode == INT8_QUANT_MODE:
                        ref_q, ref_s = rank_ref_int8[r]
                        self.assertTrue(
                            torch.equal(
                                dispatch_out.hidden_states[base : base + valid],
                                ref_q[start : start + valid],
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                dispatch_out.hidden_states_scale[
                                    base : base + valid
                                ].view(torch.int32),
                                ref_s[start : start + valid].view(torch.int32),
                            )
                        )
                if valid < q_len:
                    pad_ids = ids[base + valid : base + q_len]
                    pad_w = weights[base + valid : base + q_len]
                    self.assertTrue((pad_ids == num_experts).all())
                    self.assertEqual(float(pad_w.abs().sum()), 0.0)

            if dispatch_out.quant_mode == INT8_QUANT_MODE:
                self.assertEqual(dispatch_out.hidden_states.dtype, torch.int8)
            else:
                self.assertIsNone(dispatch_out.hidden_states_scale)

        def _score_chunk(dispatch_out, rank_idx: int) -> torch.Tensor:
            ids = dispatch_out.topk_ids
            weights = dispatch_out.topk_weights
            x_val = dispatch_out.hidden_states.float()
            if dispatch_out.quant_mode == INT8_QUANT_MODE:
                x_val = x_val * dispatch_out.hidden_states_scale.unsqueeze(-1)

            first = rank_idx * (num_experts // 2)
            last = first + (num_experts // 2)
            out = torch.zeros_like(x_val)
            for k in range(top_k):
                ek = ids[:, k]
                owned = (ek >= first) & (ek < last)
                if owned.any():
                    mult = expert_scales[ek[owned].long()].unsqueeze(-1)
                    out[owned] += x_val[owned] * weights[owned, k : k + 1] * mult
            return out.to(dispatch_out.forward_state.input_dtype)

        for quant_mode in (INT8_QUANT_MODE, -1):
            with self.subTest(quant_mode=quant_mode):
                reset_context()
                dispatcher = _build_dispatcher(
                    tp_size=2,
                    ep_size=2,
                    is_a2=True,
                    num_experts=num_experts,
                    top_k=top_k,
                    hidden_size=hidden,
                )
                plan = am._MicrobatchPlan(
                    world_size=2, k_chunks=k_chunks, q_len=q_len, quant_mode=quant_mode
                )
                meta_cols = 2 * top_k + (1 if quant_mode == INT8_QUANT_MODE else 0)
                zero_idx = (
                    torch.zeros((q_len, 1), dtype=torch.int32)
                    if quant_mode == INT8_QUANT_MODE
                    else None
                )
                with patch.object(
                    am.torch.ops.npu,
                    "npu_moe_init_routing_v2",
                    _fake_int8_init_routing_permuted,
                    create=True,
                ):
                    r1_chunks = [
                        am._prep_microbatch(
                            hidden_states=rank_inputs[1][0],
                            topk_weights=rank_inputs[1][2],
                            topk_ids=rank_inputs[1][1],
                            start=i * q_len,
                            q_len=q_len,
                            num_experts=num_experts,
                            quant_mode=quant_mode,
                            zero_idx=zero_idx,
                        )
                        for i in range(k_chunks)
                    ]

                fake_npu = _FakeNpu()
                prev_ev = None
                ag_q_idx = [0]
                ag_p_idx = [0]
                rs_idx = [0]
                core_idx = [0]
                ag_event_indices: list[int] = []
                rs_entry_offsets: list[int] = []
                r1_contribs: list[torch.Tensor] = []

                def _fake_all_gather(dst, src, group=None):
                    # Any prior layer's final RS must drain before new gathers start.
                    if prev_ev is not None:
                        self.assertEqual(prev_ev.synced, 1)
                    comm_s = fake_npu.comm_streams[0]
                    # comm_s must wait on main_s's latest prep event before gathering.
                    self.assertIs(
                        comm_s.waited_events[-1],
                        fake_npu.main_stream.recorded_events[-1],
                    )
                    if dst.dtype == torch.float32 and dst.shape[1] == meta_cols:
                        i = ag_p_idx[0]
                        ag_p_idx[0] += 1
                        peer = r1_chunks[i][1]
                        # Packed fp32 metadata must stay finite (catches pad_id=-1 NaN).
                        self.assertTrue(torch.isfinite(src).all())
                        self.assertTrue(torch.isfinite(peer).all())
                        ag_event_indices.append(len(comm_s.recorded_events))
                    else:
                        i = ag_q_idx[0]
                        ag_q_idx[0] += 1
                        peer = r1_chunks[i][0]
                    dst[:q_len].copy_(src)
                    dst[q_len:].copy_(peer)

                def _fake_reduce_scatter(out, full, group=None):
                    comm_s = fake_npu.comm_streams[0]
                    # comm_s must wait on main_s's latest compute event before scattering.
                    self.assertIs(
                        comm_s.waited_events[-1],
                        fake_npu.main_stream.recorded_events[-1],
                    )
                    rs_entry_offsets.append(len(comm_s.recorded_events))
                    i = rs_idx[0]
                    rs_idx[0] += 1
                    out.copy_(full[:q_len] + r1_contribs[i][:q_len])

                def _core_fn(dispatch_out):
                    i = core_idx[0]
                    core_idx[0] += 1
                    # Compute step i must have waited on ev_ag[i] from comm_s.
                    ev_ag_i = fake_npu.comm_streams[0].recorded_events[
                        ag_event_indices[i]
                    ]
                    self.assertIs(fake_npu.main_stream.waited_events[-1], ev_ag_i)
                    _validate_chunk_payload(dispatch_out, i)
                    r1_contribs.append(_score_chunk(dispatch_out, rank_idx=1))
                    return _score_chunk(dispatch_out, rank_idx=0)

                layer = _StubExpertsLayer(dispatcher, core_fn=_core_fn)
                shared_calls = [0]

                def _shared_fn():
                    shared_calls[0] += 1
                    return torch.ones_like(rank_inputs[0][0])

                with (
                    patch.object(am.torch, "npu", fake_npu, create=True),
                    patch.object(
                        am.torch.ops.npu,
                        "npu_moe_init_routing_v2",
                        _fake_int8_init_routing_permuted,
                        create=True,
                    ),
                    patch.object(
                        am.dist, "all_gather_into_tensor", side_effect=_fake_all_gather
                    ),
                    patch.object(
                        am, "reduce_scatter_single", side_effect=_fake_reduce_scatter
                    ),
                ):
                    got = am._execute_microbatch_pipeline(
                        layer=layer,
                        dispatcher=dispatcher,
                        plan=plan,
                        hidden_states=rank_inputs[0][0],
                        topk_weights=rank_inputs[0][2],
                        topk_ids=rank_inputs[0][1],
                        shared_fn=_shared_fn,
                    )

                    x0, ids0, w0 = rank_inputs[0]
                    if quant_mode == INT8_QUANT_MODE:
                        q0, s0 = rank_ref_int8[0]
                        x0_ref = q0.float() * s0.unsqueeze(-1)
                    else:
                        x0_ref = x0.float()
                    ref = torch.zeros_like(x0_ref)
                    for k in range(top_k):
                        mult = expert_scales[ids0[:, k].long()].unsqueeze(-1)
                        ref += x0_ref * w0[:, k : k + 1] * mult
                    ref = ref.to(torch.bfloat16)

                    self.assertEqual(tuple(got.shape), (7, hidden))
                    self.assertEqual(got.dtype, torch.bfloat16)
                    self.assertEqual(shared_calls[0], 1)
                    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

                    # Current layer must record prev_ev after the final ReduceScatter
                    # enqueue and order main_s after it even with no subsequent layer.
                    comm_s = fake_npu.comm_streams[0]
                    prev_ev = am._get_prev_rs_events().get(0)
                    self.assertIsNotNone(prev_ev)
                    self.assertIs(prev_ev.stream, comm_s)
                    self.assertIn(
                        prev_ev, comm_s.recorded_events[rs_entry_offsets[-1] :]
                    )
                    self.assertIs(prev_ev, comm_s.recorded_events[-1])
                    self.assertIs(fake_npu.main_stream.waited_events[-1], prev_ev)
                    self.assertEqual(prev_ev.synced, 0)

                    # Next eligible layer synchronizes prev_ev before launching chunks.
                    ag_q_idx[0] = ag_p_idx[0] = rs_idx[0] = core_idx[0] = 0
                    ag_event_indices.clear()
                    rs_entry_offsets.clear()
                    r1_contribs.clear()
                    am._execute_microbatch_pipeline(
                        layer=layer,
                        dispatcher=dispatcher,
                        plan=plan,
                        hidden_states=rank_inputs[0][0],
                        topk_weights=rank_inputs[0][2],
                        topk_ids=rank_inputs[0][1],
                        shared_fn=None,
                    )
                    self.assertEqual(prev_ev.synced, 1)

    def test_base_exception_unwind_clears_prev_rs_joins_comm_stream_and_adds_note(
        self,
    ):
        dispatcher = _build_dispatcher(tp_size=2, ep_size=2, is_a2=True)
        plan = am._MicrobatchPlan(world_size=2, k_chunks=2, q_len=2, quant_mode=-1)
        fake_npu = _FakeNpu(fail_wait_stream=True)
        stale_ev = _FakeEvent(fake_npu.main_stream)
        am._get_prev_rs_events()[0] = stale_ev

        def _cancelling_core(_dispatch_out):
            # Seed inside try so clearing proves the except handler itself evicted prev_rs.
            am._get_prev_rs_events()[0] = _FakeEvent(fake_npu.comm_streams[0])
            raise _CancelSignal("moe core cancelled")

        layer = _StubExpertsLayer(dispatcher, core_fn=_cancelling_core)
        x = torch.zeros(4, 8, dtype=torch.bfloat16)
        ids = torch.zeros(4, 2, dtype=torch.int32)
        w = torch.ones(4, 2, dtype=torch.float32)

        with (
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am.dist, "all_gather_into_tensor"),
        ):
            with self.assertRaisesRegex(_CancelSignal, "moe core cancelled") as ctx:
                am._execute_microbatch_pipeline(
                    layer=layer,
                    dispatcher=dispatcher,
                    plan=plan,
                    hidden_states=x,
                    topk_weights=w,
                    topk_ids=ids,
                    shared_fn=None,
                )

        self.assertNotIn(0, am._get_prev_rs_events())
        self.assertEqual(stale_ev.synced, 1)
        self.assertEqual(
            fake_npu.main_stream.joined_streams, [fake_npu.comm_streams[0]]
        )
        notes = ctx.exception.__notes__
        self.assertTrue(
            any("join boom" in note for note in notes),
            f"expected secondary join failure note, got {notes}",
        )


class TestSdmaCacheAndContextLifecycle(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()

    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_group_sdma_cache_evicts_on_destroy_and_reset_context_clears_resources(
        self,
    ):
        created_dist = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo", store=dist.HashStore(), rank=0, world_size=1
            )
            created_dist = True

        coordinator = None
        try:
            with _NpuAllocationsOnCpu():
                coordinator = GroupCoordinator(
                    group_ranks=[[0]],
                    local_rank=0,
                    torch_distributed_backend="gloo",
                    use_pynccl=False,
                    use_mscclpp=False,
                    use_custom_allreduce=False,
                    use_torch_symm_mem_all_reduce=False,
                    use_hpu_communicator=False,
                    use_xpu_communicator=False,
                    group_name="test_allgather_mb_sdma",
                )
            dispatcher = _build_dispatcher(tp_size=2, ep_size=2, is_a2=True)
            dispatcher.tp_coordinator = coordinator
            dispatcher.tp_group = coordinator.device_group

            # Verify MIN reduction uses coordinator.cpu_group and catches peer=0 veto.
            gloo_votes: list[int] = []
            with patch.object(
                am.dist,
                "all_reduce",
                side_effect=_all_reduce_with_peer(
                    0, sent=gloo_votes, expected_group=coordinator.cpu_group
                ),
            ):
                self.assertFalse(
                    am._all_ranks_agree(True, dispatcher, torch.device("cpu"))
                )
            self.assertEqual(gloo_votes, [1])

            with patch.dict(os.environ, {"HCCL_OP_EXPANSION_MODE": "AIV"}):
                self.assertFalse(
                    am._is_group_sdma_eligible(dispatcher, torch.device("cpu"))
                )
            cache = get_context().get_buffer(am._SDMA_ELIGIBLE_BUFFER_KEY, dict)
            key = (id(coordinator.device_group), 0)
            self.assertEqual(cache.get(key), False)

            # Cached value persists until coordinator.destroy() evicts it.
            with patch.dict(os.environ, {"HCCL_OP_EXPANSION_MODE": ""}):
                self.assertFalse(
                    am._is_group_sdma_eligible(dispatcher, torch.device("cpu"))
                )

            coordinator.destroy()
            coordinator = None
            self.assertNotIn(key, cache)

            # reset_context() drops cached comm stream and prev_rs events cleanly.
            fake_npu = _FakeNpu()
            with patch.object(am.torch, "npu", fake_npu, create=True):
                comm = am._get_comm_stream(torch.device("cpu"))
                self.assertIs(comm, am._get_comm_stream(torch.device("cpu")))
                am._get_prev_rs_events()[0] = _FakeEvent(comm)
                self.assertIn(f"{am._COMM_STREAM_PREFIX}:0", get_resources().streams)
                reset_context()
                self.assertNotIn(f"{am._COMM_STREAM_PREFIX}:0", get_resources().streams)
                self.assertEqual(am._get_prev_rs_events(), {})
        finally:
            if coordinator is not None:
                coordinator.destroy()
            if created_dist and dist.is_initialized():
                dist.destroy_process_group()


class _CustomTopKSubclass(TopK):
    pass


class _StubGate(torch.nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.calls = 0

    def forward(self, hidden_states: torch.Tensor, forward_batch=None) -> torch.Tensor:
        self.calls += 1
        return torch.linspace(0.1, 1.0, self.num_experts, dtype=torch.float32).expand(
            hidden_states.shape[0], -1
        )


class _StubDeepSeekMoE:
    """Minimal harness delegating fallback to real DeepseekV2MoE.forward_deepep."""

    forward_deepep = DeepseekV2MoE.forward_deepep

    def __init__(
        self,
        *,
        experts: _StubExpertsLayer,
        topk: TopK,
        gate: _StubGate,
        routed_scaling_factor: float = 2.0,
    ):
        self.experts = experts
        self.topk = topk
        self.gate = gate
        self.alt_stream = None
        self.is_nextn = False
        self.is_hash = False
        self.num_fused_shared_experts = 0
        self._fuse_shared_experts_inside_sbo = False
        self._shared_expert_tp1 = True
        self.shared_experts = object()
        self.routed_scaling_factor = routed_scaling_factor
        self.routed_scaling_factor_fused_in_topk = False
        self.shared_calls = 0

    def _forward_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.shared_calls += 1
        return torch.full_like(hidden_states, 3.0)


class TestDeepSeekShortcutInvariants(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        previous_backend = get_fused_op_backend()
        set_fused_op_backend(KernelBackend.TORCH)
        self.addCleanup(set_fused_op_backend, previous_backend)
        ov = get_context().override_server_args()
        ov.install()
        self.addCleanup(reset_context)
        self.addCleanup(ov.restore)

    def _make_topk(self, cls=TopK) -> TopK:
        return cls(top_k=2, layer_id=0, output_format=TopKOutputFormat.STANDARD)

    def test_peer_and_hook_vetoes_nested_hooks_and_reachable_idle_rank(self):
        dispatcher = _build_dispatcher(tp_size=2, ep_size=2, is_a2=True, num_experts=6)
        plan = am._MicrobatchPlan(world_size=2, k_chunks=2, q_len=2, quant_mode=-1)
        experts = _StubExpertsLayer(dispatcher, core_fn=lambda d: d.hidden_states)
        gate = _StubGate(num_experts=6)
        topk = self._make_topk(TopK)
        moe = _StubDeepSeekMoE(experts=experts, topk=topk, gate=gate)
        x = torch.full((4, 8), 1.5, dtype=torch.bfloat16)
        expected_routes = torch.tensor([[5, 4]], dtype=torch.int32).expand(4, 2)

        def _forbid_pipeline(*args, **kwargs):
            raise AssertionError("microbatch pipeline must not run after veto")

        # 1. Custom TopK subclass must return None before any planner/collective call.
        sub_moe = _StubDeepSeekMoE(
            experts=experts, topk=self._make_topk(_CustomTopKSubclass), gate=gate
        )
        with (
            patch.object(am, "get_is_extend_in_batch", return_value=True),
            patch.object(
                am,
                "_plan_dense_prefill",
                side_effect=AssertionError("planner must not run for TopK subclass"),
            ),
        ):
            self.assertIsNone(am.try_allgather_microbatch_forward(sub_moe, x, None))

        # 2. Local router hook veto AND peer-only veto (real _all_ranks_agree with
        #    dist.all_reduce MIN) both fall back via real DeepseekV2MoE.forward_deepep:
        #    1.5 * 2.0 + 3.0 == 6.0, single routing pass, no redundant planner call.
        for label, use_hook, peer_val in (
            ("local_topk_hook", True, 1),
            ("peer_only_veto", False, 0),
        ):
            with self.subTest(veto=label):
                gate.calls = 0
                moe.shared_calls = 0
                experts.seen_topk_ids.clear()
                planner_calls = [0]
                votes_sent: list[int] = []

                def _counting_plan(layer, hs):
                    planner_calls[0] += 1
                    return dispatcher, plan, [4, 4]

                hook_handle = (
                    topk.register_forward_pre_hook(lambda _m, inp: inp)
                    if use_hook
                    else None
                )
                try:
                    with (
                        patch.object(am, "get_is_extend_in_batch", return_value=True),
                        patch.object(
                            am, "_plan_dense_prefill", side_effect=_counting_plan
                        ),
                        patch.object(am.dist, "get_rank", return_value=0),
                        patch.object(
                            am.dist,
                            "all_reduce",
                            side_effect=_all_reduce_with_peer(
                                peer_val, sent=votes_sent
                            ),
                        ),
                        patch.object(
                            am,
                            "_execute_microbatch_pipeline",
                            side_effect=_forbid_pipeline,
                        ),
                    ):
                        veto_out = am.try_allgather_microbatch_forward(moe, x, None)
                finally:
                    if hook_handle is not None:
                        hook_handle.remove()

                torch.testing.assert_close(veto_out, torch.full_like(x, 6.0))
                self.assertEqual(votes_sent, [0] if use_hook else [1])
                self.assertEqual(gate.calls, 1)
                self.assertEqual(moe.shared_calls, 1)
                self.assertEqual(planner_calls[0], 1)
                self.assertEqual(len(experts.seen_topk_ids), 1)
                self.assertTrue(
                    torch.equal(
                        experts.seen_topk_ids[0].to(torch.int32), expected_routes
                    )
                )

        # 3. Generic FusedMoE entrypoint must also honor peer-only veto via real vote.
        topk_out = topk(x, gate(x))
        with (
            patch.object(
                am, "_plan_dense_prefill", return_value=(dispatcher, plan, [4, 4])
            ),
            patch.object(am.dist, "get_rank", return_value=0),
            patch.object(am.dist, "all_reduce", side_effect=_all_reduce_with_peer(0)),
            patch.object(
                am, "_execute_microbatch_pipeline", side_effect=_forbid_pipeline
            ),
        ):
            self.assertIsNone(am.try_run_allgather_microbatch(experts, x, topk_out))

        # 4. Active rank executes moe.experts(...) with nn.Module hooks intact:
        #    a different layer in a pre-hook cannot claim pending (owner_layer check),
        #    and same-layer post-hook re-entry sees consumed=True (single-use check).
        gate.calls = 0
        moe.shared_calls = 0
        other_experts = _StubExpertsLayer(dispatcher, core_fn=lambda d: d.hidden_states)
        pre_nested_seen = []
        nested_seen = []

        def _pipeline_stub(*, hidden_states, shared_fn, **kwargs):
            if shared_fn is not None:
                shared_fn()
            return torch.full_like(hidden_states, 2.0)

        def _experts_pre_hook(_mod, _args):
            pre_nested_seen.append(
                am.try_run_allgather_microbatch(
                    other_experts, x, topk.empty_topk_output(x.device)
                )
            )

        def _experts_hook(_mod, inp, out):
            nested_seen.append(
                am.try_run_allgather_microbatch(
                    experts, x, topk.empty_topk_output(x.device)
                )
            )
            return out

        pre_handle = experts.register_forward_pre_hook(_experts_pre_hook)
        exp_handle = experts.register_forward_hook(_experts_hook)
        try:
            with (
                get_parallel().override(tp_group=SimpleNamespace(device_group="tp")),
                patch.object(am, "get_is_extend_in_batch", return_value=True),
                patch.object(
                    am,
                    "_plan_dense_prefill",
                    side_effect=[(dispatcher, plan, [4, 4]), None, None],
                ),
                patch.object(am.dist, "get_rank", return_value=0),
                patch.object(
                    am.dist, "all_reduce", side_effect=_all_reduce_with_peer(1)
                ),
                patch.object(
                    am, "_execute_microbatch_pipeline", side_effect=_pipeline_stub
                ),
            ):
                out = am.try_allgather_microbatch_forward(moe, x, None)
        finally:
            pre_handle.remove()
            exp_handle.remove()

        # routed(2.0) * routed_scaling_factor(2.0) + shared(3.0) == 7.0
        self.assertEqual(moe.shared_calls, 1)
        self.assertEqual(pre_nested_seen, [None])
        self.assertEqual(nested_seen, [None])
        torch.testing.assert_close(out, torch.full_like(x, 7.0))

        # 5. Reachable idle rank ([0, 4096, 4096, 4096], 75% fill) runs real planner,
        #    real vote, and real pipeline: skips gate/shared but contributes padded
        #    all-gather payloads and participates in every reduce-scatter.
        idle_disp = _build_dispatcher(
            tp_size=4, ep_size=4, is_a2=True, num_experts=8, top_k=2, hidden_size=8
        )
        idle_experts = _StubExpertsLayer(
            idle_disp,
            core_fn=lambda d: torch.zeros(
                (d.hidden_states.shape[0], 8), dtype=d.forward_state.input_dtype
            ),
        )
        idle_gate = _StubGate(num_experts=8)
        idle_moe = _StubDeepSeekMoE(
            experts=idle_experts, topk=self._make_topk(TopK), gate=idle_gate
        )
        empty_x = torch.empty((0, 8), dtype=torch.bfloat16)
        fake_npu = _FakeNpu()
        ag_q_srcs: list[torch.Tensor] = []
        ag_pack_srcs: list[torch.Tensor] = []
        rs_calls = [0]

        def _idle_ag(dst, src, group=None):
            dst.zero_()
            if src.dtype == torch.int8:
                ag_q_srcs.append(src.clone())
            else:
                ag_pack_srcs.append(src.clone())

        def _idle_rs(out, full, group=None):
            rs_calls[0] += 1
            out.zero_()

        with (
            get_parallel().override(tp_group=SimpleNamespace(device_group="tp")),
            get_forward().scoped(ascend_allgather_row_sizes=[0, 4096, 4096, 4096]),
            patch.object(am.torch, "npu", fake_npu, create=True),
            patch.object(am, "get_is_extend_in_batch", return_value=True),
            patch.object(am.dist, "get_world_size", return_value=4),
            patch.object(am.dist, "get_rank", return_value=0),
            patch.object(am.dist, "all_reduce", side_effect=_all_reduce_with_peer(1)),
            patch.object(am.dist, "all_gather_into_tensor", side_effect=_idle_ag),
            patch.object(am, "reduce_scatter_single", side_effect=_idle_rs),
            patch.object(
                idle_disp, "resolve_allgather_quant_mode", return_value=INT8_QUANT_MODE
            ),
            patch.object(am, "_is_group_sdma_eligible", return_value=True),
            patch.object(am, "is_in_prefill_graph_scope", return_value=False),
            patch.object(am, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(am, "is_in_tc_piecewise_cuda_graph", return_value=False),
        ):
            idle_out = am.try_allgather_microbatch_forward(idle_moe, empty_x, None)

        self.assertEqual(tuple(idle_out.shape), (0, 8))
        self.assertEqual(idle_out.dtype, torch.bfloat16)
        self.assertEqual(idle_gate.calls, 0)
        self.assertEqual(idle_moe.shared_calls, 0)
        self.assertEqual(len(ag_q_srcs), 2)
        self.assertEqual(len(ag_pack_srcs), 2)
        self.assertEqual(rs_calls[0], 2)
        for q_src, pack_src in zip(ag_q_srcs, ag_pack_srcs):
            self.assertEqual(tuple(q_src.shape), (2048, 8))
            self.assertEqual(int(q_src.abs().sum()), 0)
            self.assertTrue(torch.isfinite(pack_src).all())
            w_p, ids_p, s_p = am._unpack_meta(
                pack_src, top_k=2, quant_mode=INT8_QUANT_MODE
            )
            self.assertTrue((ids_p == 8).all())
            self.assertEqual(float(w_p.abs().sum()), 0.0)
            self.assertEqual(float(s_p.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
